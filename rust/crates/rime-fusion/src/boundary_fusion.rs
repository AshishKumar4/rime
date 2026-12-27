//! Cross-template Stage 5/6 boundary fusion (`#![forbid(unsafe_code)]`) for `rime-fusion`.
//!
//! Absorbs surrounding layout transposes, output gates, packed SwiGLU activations, and post-GEMM /
//! post-activation MXFP8/NVFP4 block quantization across `rime.*` composite boundaries so XLA
//! `PriorityFusion` opacity never forces extra transpose, activation, or quantize kernels:
//! 1. **Attention layout + gate fusion (`rime.attention`, `rime.attention_decode_merge`)**:
//!    unwraps `[B, S, H, D] -> Transpose([0, 2, 1, 3]) -> Reshape([BH, S, D])` input/output chains
//!    by switching `layout="bshd"` (`heads=Hq`), and absorbs `O * act(G) [* scale]` (`sigmoid`,
//!    `silu`, `softplus`, `softplus2`, full or per-head, with `keeps_ungated=true` when `O` escapes).
//!    Rounding contract: requires `O` in FP32 and `act(G)` evaluated in FP32 (stripping only lossless
//!    `bf16/f16 -> f32` widening on `G`), matching `attention/surface.rs` exactly.
//! 2. **GEMM / Grouped-GMM post-op fusion (`rime.gemm`, `rime.grouped_gmm`, `Op::Dot`)**:
//!    absorbs downstream packed `rime.swiglu` (`epilogue="swiglu"`, with `round_pre_act=true` for
//!    narrow outputs) and/or `rime.block_quantize` (`output_dtype="mxfp8"|"nvfp4"`, FP32 intermediate
//!    only so no BF16/F16 rounding is skipped before quantization), as well as private 2D/3D weight
//!    transposes on `B` (`b_layout` `"kn"` <-> `"nk"`, sharing `product_fusion`'s `"nk"` default).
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
use crate::product_fusion::{
    DEFAULT_B_LAYOUT_KN, DenseMatmul, match_dense_matmul, match_plain_gemm_composite,
    parse_b_layout_str,
};
use crate::{RewriteOptions, deterministic_splits, dram_bytes_per_sec, kernel_launch_seconds};

fn record_admitted(
    rep: Option<Replacement>,
    admit: &dyn Fn(&Replacement) -> bool,
    claimed: &mut HashSet<NodeId>,
    out: &mut Vec<Replacement>,
) {
    let Some(rep) = rep else { return };
    if admit(&rep) {
        claimed.extend(rep.replaced_nodes.iter().copied());
        out.push(rep);
    }
}

fn bound_slot(graph: &Graph, v: ValueId) -> SlotShape {
    let sh = graph.value_shape(v);
    SlotShape::bound(v, sh.dtype, sh.dims.clone())
}

fn bound_slots(graph: &Graph, vals: &[ValueId]) -> Vec<SlotShape> {
    vals.iter().map(|&v| bound_slot(graph, v)).collect()
}

fn single_unclaimed_composite<'a>(
    graph: &'a Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    fed: ValueId,
    expected_name: &str,
) -> Option<(NodeId, &'a [(String, AttrVal)])> {
    if index.is_graph_output(fed) {
        return None;
    }
    let &[uid] = index.users_of(fed) else { return None };
    if claimed.contains(&uid) {
        return None;
    }
    let Op::Composite { name, version: 1, attrs } = &graph.node(uid).op else {
        return None;
    };
    (name == expected_name).then_some((uid, attrs.as_slice()))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum WalkDir {
    Forward,
    Backward,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BqUpstream {
    Swiglu,
    Prologue,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RecurrenceCastTarget {
    StagedStep,
    ChunkO,
}

/// Runs GEMM/Dot boundary fusions that should claim `Op::Dot` / `rime.gemm` / `rime.grouped_gmm`
/// before generic elementwise `product_fusion`:
/// - `Op::Dot` / `rime.gemm` / `rime.grouped_gmm` + packed `rime.swiglu` (+ optional `rime.block_quantize`),
/// - `Op::Dot` / `rime.gemm` / `rime.grouped_gmm` + `rime.block_quantize` (`mxfp8` / `nvfp4`).
pub fn fuse_product_boundaries(
    graph: &Graph, index: &GraphIndex, target: NvidiaTargetFacts, options: &RewriteOptions,
    admit: &dyn Fn(&Replacement) -> bool, claimed: &mut HashSet<NodeId>,
) -> Vec<Replacement> {
    let mut out = Vec::new();
    for node in &graph.nodes {
        if !claimed.contains(&node.id)
            && let Some(mm) = match_plain_product(graph, node.id)
        {
            let rep = try_fuse_gemm_swiglu_and_quant(graph, index, target, options, claimed, node.id, &mm);
            record_admitted(rep, admit, claimed, &mut out);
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
    graph: &Graph, index: &GraphIndex, target: NvidiaTargetFacts,
    admit: &dyn Fn(&Replacement) -> bool, claimed: &mut HashSet<NodeId>,
) -> Vec<Replacement> {
    let mut out = Vec::new();
    for node in &graph.nodes {
        if claimed.contains(&node.id) {
            continue;
        }
        let Op::Composite { name, version: 1, attrs } = &node.op else { continue };
        let rep = match name.as_str() {
            "rime.attention" => try_fuse_attention_boundary(graph, index, target, claimed, node.id, attrs),
            "rime.attention_decode_merge" => {
                try_fuse_decode_merge_gate(graph, index, target, claimed, node.id, attrs)
            }
            "rime.recurrence_step_staged" => {
                try_fuse_recurrence_step_staged_gated_norm(graph, index, target, claimed, node.id, attrs)
                    .or_else(|| try_fuse_recurrence_trailing_cast(graph, index, target, claimed, node.id, attrs, RecurrenceCastTarget::StagedStep))
            }
            "rime.recurrence_chunk_o" => {
                try_fuse_recurrence_trailing_cast(graph, index, target, claimed, node.id, attrs, RecurrenceCastTarget::ChunkO)
            }
            "rime.gemm" | "rime.grouped_gmm" => {
                try_fuse_gemm_weight_transpose(graph, index, target, claimed, node.id, name.as_str(), attrs)
            }
            "rime.block_quantize" => {
                try_fuse_swiglu_into_block_quantize(graph, index, target, claimed, node.id, attrs)
                    .or_else(|| try_fuse_block_quantize_prologue(graph, index, target, claimed, node.id, attrs))
            }
            _ => None,
        };
        record_admitted(rep, admit, claimed, &mut out);
    }
    out
}

/// Parses row-kernel control attrs shared by `rime.swiglu` and `rime.row_norm_fwd`.
/// Returns `Ok(true)` if consumed, `Ok(false)` if unrecognized, or `Err(())` on wrong value type.
fn parse_common_row_attr(k: &str, v: &AttrVal, accurate: &mut bool) -> Result<bool, ()> {
    match k {
        "accurate" => {
            let AttrVal::Bool(b) = v else { return Err(()) };
            *accurate = *b;
            Ok(true)
        }
        "uses_pdl" => matches!(v, AttrVal::Bool(_)).then_some(true).ok_or(()),
        "threads_per_block" | "row_width_hint" => matches!(v, AttrVal::I64(_)).then_some(true).ok_or(()),
        _ => Ok(false),
    }
}

fn find_attr<'a>(attrs: &'a [(String, AttrVal)], key: &str) -> Option<&'a AttrVal> {
    attrs.iter().find_map(|(k, v)| (k == key).then_some(v))
}

fn attr_str<'a>(attrs: &'a [(String, AttrVal)], key: &str) -> Option<&'a str> {
    match find_attr(attrs, key)? {
        AttrVal::Str(s) => Some(s.as_str()),
        _ => None,
    }
}

fn attr_bool(attrs: &[(String, AttrVal)], key: &str) -> Option<bool> {
    match find_attr(attrs, key)? {
        AttrVal::Bool(b) => Some(*b),
        _ => None,
    }
}

#[cfg(test)]
fn attr_i64(attrs: &[(String, AttrVal)], key: &str) -> Option<i64> {
    match find_attr(attrs, key)? {
        AttrVal::I64(i) => Some(*i),
        _ => None,
    }
}

#[cfg(test)]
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

fn is_empty_slices(v: &AttrVal) -> bool {
    matches!(v, AttrVal::I64List(xs) if xs.is_empty() || xs.as_slice() == [0])
}

/// Typed attribute parser for packed forward `rime.swiglu` (strict allow-list against `SWIGLU_ATTRS`).
fn parse_packed_fwd_swiglu_attrs(attrs: &[(String, AttrVal)]) -> Option<bool> {
    let mut layout_packed = false;
    let mut backward = false;
    let mut accurate = false;
    for (k, v) in attrs {
        match k.as_str() {
            "layout" => {
                let AttrVal::Str(s) = v else { return None };
                if s != "packed" {
                    return None;
                }
                layout_packed = true;
            }
            "backward" => {
                let AttrVal::Bool(b) = v else { return None };
                backward = *b;
            }
            other => {
                if !parse_common_row_attr(other, v, &mut accurate).ok()? {
                    return None;
                }
            }
        }
    }
    if !layout_packed || backward {
        return None;
    }
    Some(accurate)
}

struct PostGemmBqAttrs {
    format: &'static str,
    tiled_scales: bool,
    dynamic_tensor_scale: bool,
    tensor_scale: Option<f64>,
    accurate: bool,
}

/// Strict allow-list parser for `rime.block_quantize` eligible to fold into `rime.gemm`
/// (rebuilds attrs on `rime.gemm`, so any unrecognized or unsupported attr declines cleanly).
fn parse_post_gemm_bq_attrs(attrs: &[(String, AttrVal)]) -> Option<PostGemmBqAttrs> {
    let mut format: Option<&'static str> = None;
    let mut tiled_scales = false;
    let mut dynamic_tensor_scale = false;
    let mut tensor_scale: Option<f64> = None;
    let mut accurate = false;
    for (k, v) in attrs {
        match k.as_str() {
            "format" => {
                let AttrVal::Str(s) = v else { return None };
                format = Some(match s.as_str() {
                    "mxfp8" => "mxfp8",
                    "nvfp4" => "nvfp4",
                    _ => return None,
                });
            }
            "tiled_scales" => {
                let AttrVal::Bool(b) = v else { return None };
                tiled_scales = *b;
            }
            "dynamic_tensor_scale" => {
                let AttrVal::Bool(b) = v else { return None };
                dynamic_tensor_scale = *b;
            }
            "tensor_scale" => {
                let AttrVal::F64(f) = v else { return None };
                tensor_scale = Some(*f);
            }
            "accurate" => {
                let AttrVal::Bool(b) = v else { return None };
                accurate = *b;
            }
            "uses_pdl" => {
                let AttrVal::Bool(_) = v else { return None };
            }
            "threads_per_block" => {
                let AttrVal::I64(_) = v else { return None };
            }
            "transpose" | "dual_orientation" | "tiled_scales_col" | "batched" | "has_live"
            | "fused_gated_swiglu" | "keep_activation" => {
                if *v != AttrVal::Bool(false) {
                    return None;
                }
            }
            "input_parts" | "scale_group_blocks" => {
                if *v != AttrVal::I64(1) {
                    return None;
                }
            }
            "slices" => {
                if !is_empty_slices(v) {
                    return None;
                }
            }
            // Decline `prologue`, `decoded_dtype`, `kept_dtype`, `rounded_to`, and any unknown attr.
            _ => return None,
        }
    }
    Some(PostGemmBqAttrs {
        format: format?,
        tiled_scales,
        dynamic_tensor_scale,
        tensor_scale,
        accurate,
    })
}

/// Shared strict allow-list parser for `rime.block_quantize` absorbing either packed `rime.swiglu`
/// (`BqUpstream::Swiglu`: requires MXFP8 + `transpose=false`) or an elementwise prologue
/// (`BqUpstream::Prologue`: allows any format/transpose, requires `batched=false` and `has_live=false`).
/// Both decline `rounded_to` because the fused kernels round pre-op inputs rather than post-op output.
fn parse_bq_upstream_attrs(attrs: &[(String, AttrVal)], upstream: BqUpstream) -> Option<bool> {
    let for_swiglu = upstream == BqUpstream::Swiglu;
    let mut format_mxfp8 = false;
    let mut accurate = false;
    for (k, v) in attrs {
        match k.as_str() {
            "format" => {
                let AttrVal::Str(s) = v else { return None };
                if for_swiglu && s != "mxfp8" {
                    return None;
                }
                format_mxfp8 = s == "mxfp8";
            }
            "decoded_dtype" | "kept_dtype" if !for_swiglu => {
                let AttrVal::Str(_) = v else { return None };
            }
            "tiled_scales" | "tiled_scales_col" | "dynamic_tensor_scale" | "uses_pdl" => {
                let AttrVal::Bool(_) = v else { return None };
            }
            "batched" | "has_live" => {
                let AttrVal::Bool(b) = v else { return None };
                if !for_swiglu && *b {
                    return None;
                }
            }
            "transpose" => {
                let AttrVal::Bool(b) = v else { return None };
                if for_swiglu && *b {
                    return None;
                }
            }
            "accurate" => {
                let AttrVal::Bool(b) = v else { return None };
                accurate = *b;
            }
            "tensor_scale" => {
                let AttrVal::F64(_) = v else { return None };
            }
            "scale_group_blocks" | "threads_per_block" => {
                let AttrVal::I64(_) = v else { return None };
            }
            "fused_gated_swiglu" | "dual_orientation" | "keep_activation" => {
                if *v != AttrVal::Bool(false) {
                    return None;
                }
            }
            "input_parts" => {
                if *v != AttrVal::I64(1) {
                    return None;
                }
            }
            "slices" => {
                if !is_empty_slices(v) {
                    return None;
                }
            }
            _ => return None,
        }
    }
    if for_swiglu && !format_mxfp8 {
        return None;
    }
    Some(accurate)
}

/// Strict allow-list parser for `rime.gemm` / `rime.grouped_gmm` eligible to flip `b_layout`
/// (`schema.rs`: default `"nk"` -> `false`). Declines any B-axis-dependent or unknown attribute.
fn parse_gemm_transpose_attrs(attrs: &[(String, AttrVal)], grouped: bool) -> Option<bool> {
    let mut b_kn = DEFAULT_B_LAYOUT_KN;
    for (k, v) in attrs {
        match k.as_str() {
            "b_layout" => {
                let AttrVal::Str(s) = v else { return None };
                b_kn = parse_b_layout_str(s)?;
            }
            "scale_mode" => {
                let AttrVal::Str(s) = v else { return None };
                if !matches!(s.as_str(), "none" | "unscaled") {
                    return None;
                }
            }
            "b_parts" => {
                if *v != AttrVal::I64(1) {
                    return None;
                }
            }
            "has_b_tensor_scale" | "has_b_column_scales" => {
                if *v != AttrVal::Bool(false) {
                    return None;
                }
            }
            "hook" | "prologue_a" | "prologue_a_packing" | "output_dtype" | "epilogue"
            | "gather_mode" => {
                let AttrVal::Str(_) = v else { return None };
            }
            "first" | "scatter" | "accumulate" | "inplace" | "tiled_scales" | "persistent"
            | "uses_clc" | "has_a_tensor_scale" | "has_out_tensor_scale_buf" | "round_pre_act"
            | "accurate" | "uses_pdl" => {
                let AttrVal::Bool(_) = v else { return None };
            }
            "requested_tile_m" | "requested_tile_n" | "requested_tile_k" | "requested_stages" => {
                let AttrVal::I64(_) = v else { return None };
            }
            "requested_splits" if !grouped => {
                let AttrVal::I64(_) = v else { return None };
            }
            "out_tensor_scale" if !grouped => {
                let AttrVal::F64(_) = v else { return None };
            }
            // Decline `prologue_b`, `prologue_b_packing`, `input_dtype`, and any unknown attr.
            _ => return None,
        }
    }
    Some(b_kn)
}

#[derive(Clone, Copy)]
struct GatedRmsNormAttrs {
    gate_first: bool,
    norm_rounded: bool,
    gate_activation: &'static str,
    eps: f64,
    accurate: bool,
}

/// Strict allow-list parser for `rime.row_norm_fwd(kind="rmsnorm", ...)` (`ROW_NORM_ATTRS`).
/// When `want_gate` is false, requires `gate_form == "none"`; when true, requires one of the
/// four schema gate forms (`gate_first`, `gate_first_rounded`, `gate_after`, `gate_after_rounded`).
fn parse_rmsnorm_fwd_attrs(
    attrs: &[(String, AttrVal)],
    want_gate: bool,
) -> Option<GatedRmsNormAttrs> {
    let mut kind_ok = false;
    let mut gate_form: Option<(bool, bool)> = None;
    let mut gate_activation: &'static str = "silu";
    let mut eps = 1e-6;
    let mut accurate = false;
    for (k, v) in attrs {
        match k.as_str() {
            "kind" => {
                let AttrVal::Str(s) = v else { return None };
                if s != "rmsnorm" {
                    return None;
                }
                kind_ok = true;
            }
            "residual" => {
                if !matches!(v, AttrVal::Str(s) if s == "none") {
                    return None;
                }
            }
            "epilogue" => {
                if !matches!(v, AttrVal::Str(s) if s == "plain") {
                    return None;
                }
            }
            "gate_form" => {
                let AttrVal::Str(s) = v else { return None };
                match s.as_str() {
                    "none" if !want_gate => {}
                    "gate_first" if want_gate => gate_form = Some((true, false)),
                    "gate_first_rounded" if want_gate => gate_form = Some((true, true)),
                    "gate_after" if want_gate => gate_form = Some((false, false)),
                    "gate_after_rounded" if want_gate => gate_form = Some((false, true)),
                    _ => return None,
                }
            }
            "gate_activation" => {
                let AttrVal::Str(s) = v else { return None };
                gate_activation = match s.as_str() {
                    "silu" => "silu",
                    "sigmoid" => "sigmoid",
                    _ => return None,
                };
            }
            "has_weight" => {
                if *v != AttrVal::Bool(true) {
                    return None;
                }
            }
            "has_bias" | "weight_offset" | "after_cast" | "inverse_rounded" | "weight_first"
            | "has_stream_cotangent" | "has_total" | "emit_msq" => {
                if *v != AttrVal::Bool(false) {
                    return None;
                }
            }
            "weight_period" | "inject_group_size" => {
                if *v != AttrVal::I64(1) {
                    return None;
                }
            }
            "eps" => {
                let AttrVal::F64(f) = v else { return None };
                if !f.is_finite() || *f < 0.0 {
                    return None;
                }
                eps = *f;
            }
            other => {
                if !parse_common_row_attr(other, v, &mut accurate).ok()? {
                    return None;
                }
            }
        }
    }
    if !kind_ok {
        return None;
    }
    let (gate_first, norm_rounded) = if want_gate { gate_form? } else { (false, false) };
    Some(GatedRmsNormAttrs { gate_first, norm_rounded, gate_activation, eps, accurate })
}

/// Strict allow-list check for `rime.attention` attributes eligible for BSHD layout rewriting
/// (`ATTENTION_PREFILL_ATTRS`). Rejects any attribute that introduces additional BHSD-ordered
/// operands or results (`keeps_ungated`, `keeps_prologued`, `initial`/carried, `sinks`, `bias`,
/// `spans`, `runs!=1`, `ids`, `bits`, `query_norm`, `key_norm`, `rope`, `heads` mismatching `hq`).
fn attention_attrs_allow_bshd_rewrite(
    attrs: &[(String, AttrVal)],
    hq: u64,
    allow_gate: bool,
) -> bool {
    for (k, v) in attrs {
        match k.as_str() {
            "direction" | "mask" | "values" | "precision" | "grads" | "swizzle" => {
                if !matches!(v, AttrVal::Str(_)) {
                    return false;
                }
            }
            "layout" => {
                if !matches!(v, AttrVal::Str(s) if s == "bhsd") {
                    return false;
                }
            }
            "heads" => {
                let AttrVal::I64(h) = v else { return false };
                if *h != 0 && *h != hq as i64 {
                    return false;
                }
            }
            "runs" => {
                if *v != AttrVal::I64(1) {
                    return false;
                }
            }
            "gate" if allow_gate => {
                if !matches!(v, AttrVal::Str(_)) {
                    return false;
                }
            }
            "output_scale" if allow_gate => {
                if !matches!(v, AttrVal::F64(_)) {
                    return false;
                }
            }
            "output_dtype" if allow_gate => {
                if !matches!(v, AttrVal::Str(s) if matches!(s.as_str(), "f32" | "bf16" | "f16")) {
                    return false;
                }
            }
            "scale" | "softcap_val" | "fill" | "dropout" | "rounds" => {
                if !matches!(v, AttrVal::F64(_)) {
                    return false;
                }
            }
            "window_size" | "value_dim" | "block_q" | "block_kv" | "head_dim" | "stages"
            | "cluster_ctas" | "gqa_ratio" => {
                if !matches!(v, AttrVal::I64(_)) {
                    return false;
                }
            }
            "softcap" | "accurate" | "deterministic" | "uses_pdl"
            | "allow_nonportable_cluster" | "uses_cta_group_2" => {
                if !matches!(v, AttrVal::Bool(_)) {
                    return false;
                }
            }
            "spans" | "ids" | "bits" | "bias_grads" | "drop_queries" | "drop_keys"
            | "query_scales" | "key_scales" | "keeps_ungated" | "query_norm" | "key_norm"
            | "keeps_prologued" => {
                if *v != AttrVal::Bool(false) {
                    return false;
                }
            }
            // Decline `sinks`, `initial`, `bias`, `rope`, `query_norm_eps`, `delta_form`, and unknown attrs.
            _ => return false,
        }
    }
    true
}

fn saved_kernel_dram_seconds(target: NvidiaTargetFacts, saved_bytes: u64, saved_launches: u32) -> f64 {
    let bw = dram_bytes_per_sec(target);
    let launch = kernel_launch_seconds(target);
    (saved_bytes as f64) / bw + f64::from(saved_launches) * launch
}

/// Unwraps a chain of dtype-preserving `Reshape` / `Bitcast` nodes either forward (single-user,
/// non-escaping) or backward through producers, returning `(terminal_val, view_nodes)`.
fn walk_view_chain(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    mut val: ValueId,
    dir: WalkDir,
) -> (ValueId, Vec<NodeId>) {
    let forward = dir == WalkDir::Forward;
    let mut views = Vec::new();
    let mut seen: HashSet<ValueId> = HashSet::new();
    while seen.insert(val) {
        let next_nid = if forward {
            if index.is_graph_output(val) {
                break;
            }
            let &[u] = index.users_of(val) else { break };
            u
        } else {
            let Some((pid, _)) = index.producer_of(val) else { break };
            pid
        };
        if claimed.contains(&next_nid) {
            break;
        }
        let node = graph.node(next_nid);
        if !matches!(node.op, Op::Reshape | Op::Bitcast) {
            break;
        }
        let next_val = if forward {
            let &[r] = node.results.as_slice() else { break };
            r
        } else {
            let &[o] = node.operands.as_slice() else { break };
            o
        };
        if graph.value_shape(next_val).dtype != graph.value_shape(val).dtype {
            break;
        }
        views.push(next_nid);
        val = next_val;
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
    // Grouped GEMM does not support block-quantized epilogue outputs (`stage4_gemm.rs:444`).
    if is_grouped {
        return None;
    }
    let (fed, views) = walk_view_chain(graph, index, claimed, val, WalkDir::Forward);
    let (bq_id, attrs) = single_unclaimed_composite(graph, index, claimed, fed, "rime.block_quantize")?;
    let node = graph.node(bq_id);
    if node.operands.first() != Some(&fed) || node.results.len() != 2 {
        return None;
    }
    let parsed = parse_post_gemm_bq_attrs(attrs)?;
    let fed_sh = graph.value_shape(fed);
    // `epilogue.rs` quantizes directly from FP32 accumulators (never applying an intermediate
    // BF16/F16 rounding pass), so require FP32 input to preserve exact rounding semantics.
    if fed_sh.dtype != Dtype::F32 || fed_sh.dims.as_slice() != [expected_rows, expected_cols] {
        return None;
    }
    let tensor_scale = if parsed.format == "nvfp4" && !parsed.dynamic_tensor_scale {
        Some(parsed.tensor_scale?)
    } else {
        None
    };
    let scale_operand = if parsed.format == "nvfp4" && parsed.dynamic_tensor_scale {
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
            format: parsed.format,
            tiled_scales: parsed.tiled_scales,
            tensor_scale,
            scale_operand,
            accurate: parsed.accurate,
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
    let (after_dot, dot_views) = walk_view_chain(graph, index, claimed, mm_adj.out_val, WalkDir::Forward);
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
        && let Some(sw_acc) = parse_packed_fwd_swiglu_attrs(attrs)
        && mm_adj.n.is_multiple_of(2)
        // Preserve exact gate/up pairing along the trailing dimension (a reshape changing the last
        // axis would re-pair `(j, j + last/2)` across different columns than `(j, j + n/2)`).
        && graph.value_shape(after_dot).dims.last() == Some(&mm_adj.n)
    {
        let sw_res = graph.node(next_id).results[0];
        let sw_sh = graph.value_shape(sw_res);
        if sw_sh.dtype == graph.value_shape(mm_adj.out_val).dtype
            && sw_sh.dims.last() == Some(&(mm_adj.n / 2))
            && sw_sh.num_elements() == mm_adj.m.checked_mul(mm_adj.n / 2)
        {
            swiglu_id = Some(next_id);
            swiglu_accurate = sw_acc;
            post_val = sw_res;
            post_cols = mm_adj.n / 2;
            replaced_nodes.extend(&dot_views);
            replaced_nodes.push(next_id);
            let inter_bytes = graph.value_shape(mm_adj.out_val).byte_size().unwrap_or(0);
            saved_bytes = saved_bytes.saturating_add(inter_bytes.saturating_mul(2));
            saved_launches += 1;
        }
    }

    // Check optional `rime.block_quantize` after either `rime.swiglu` or directly after the matmul,
    // strictly when the intermediate is FP32 so no intermediate BF16/F16 rounding is dropped.
    let quant_match = if graph.value_shape(mm_adj.out_val).dtype == Dtype::F32 {
        match_post_gemm_block_quantize(
            graph,
            index,
            claimed,
            post_val,
            mm_adj.m,
            post_cols,
            mm_adj.grouped.is_some(),
        )
    } else {
        None
    };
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
    let composite_name = if mm_adj.grouped.is_some() { "rime.grouped_gmm" } else { "rime.gemm" }.to_owned();
    Some(Replacement {
        anchor: anchor_id,
        replaced_nodes,
        composite_name,
        attrs,
        operands,
        results,
        estimated_saved_seconds: saved_seconds,
        model_flops: 0.0,
        hardware_flops: 0.0,
    })
}

fn gemm_b_dims(grouped: Option<u32>, b_kn: bool, k: u64, n: u64) -> Vec<u64> {
    let (d0, d1) = if b_kn { (k, n) } else { (n, k) };
    match grouped {
        Some(g) => vec![u64::from(g), d0, d1],
        None => vec![d0, d1],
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
    claimed: &HashSet<NodeId>,
    anchor_id: NodeId,
    composite_name: &str,
    orig_attrs: &[(String, AttrVal)],
) -> Option<Replacement> {
    let grouped = composite_name == "rime.grouped_gmm";
    let b_kn = parse_gemm_transpose_attrs(orig_attrs, grouped)?;
    let node = graph.node(anchor_id);
    if node.operands.len() < 2 {
        return None;
    }
    let b_val = node.operands[1];
    let (new_b, new_b_kn, Some(tid), bytes) =
        unwrap_gemm_b_transpose(graph, index, claimed, b_val, b_kn, grouped)
    else {
        return None;
    };
    let anchor_set: HashSet<NodeId> = [anchor_id].into_iter().collect();
    if index.escapes(b_val, &anchor_set) {
        // Shared transpose still has to run for another reader; skipping it saves zero DRAM traffic.
        return None;
    }
    let replaced_nodes = vec![anchor_id, tid];

    let operands: Vec<SlotShape> = node
        .operands
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let bound_v = if i == 1 { new_b } else { v };
            let sh = graph.value_shape(bound_v);
            SlotShape::bound(bound_v, sh.dtype, sh.dims.clone())
        })
        .collect();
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

/// Matches exact FP32 gate activation `act(g)` in `sigmoid`, `silu`, `softplus`, or `softplus2`
/// (`attention/surface.rs` widens the gate operand to FP32, computes `act(g)` in FP32, and multiplies
/// FP32 `O`; never strips a narrowing cast on `act(g)` itself).
fn match_gate_activation(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    val: ValueId,
) -> Option<(&'static str, ValueId, Vec<NodeId>)> {
    if graph.value_shape(val).dtype != Dtype::F32 {
        return None;
    }
    // Strip optional per-head broadcast `[..., 1] -> [..., Dv]` on the FP32 activation result.
    let mut cur = val;
    let mut bcast_tail = Vec::new();
    while let Some((bid, _)) = index.producer_of(cur) {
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
    let mut nodes = Vec::new();
    // Strip optional lossless upcast `bf16/f16 -> f32` on gate input `raw_g` (producer-first order).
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
    nodes.extend(act_nodes);
    bcast_tail.reverse();
    nodes.extend(bcast_tail);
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
    let (x, mut nodes) = crate::recognize::match_one_plus_exp(
        graph,
        index,
        claimed,
        denom,
        crate::recognize::ExpSign::Negated,
    )?;
    nodes.push(nid);
    Some((x, nodes))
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
    let (x, mut nodes) = crate::recognize::match_one_plus_exp(
        graph,
        index,
        claimed,
        graph.node(log_id).operands[0],
        crate::recognize::ExpSign::Positive,
    )?;
    nodes.push(log_id);
    Some((x, nodes))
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
    if o_sh.dtype != Dtype::F32 {
        return None;
    }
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

        // Walk consumer-first so removing an escaping helper leaves its upstream producers live too.
        let mut region: HashSet<NodeId> = nodes.iter().copied().collect();
        let mut private_nodes = Vec::new();
        for &nid in nodes.iter().rev() {
            if nid == u
                || graph.node(nid).results[0] == mul_out
                || !index.escapes(graph.node(nid).results[0], &region)
            {
                private_nodes.push(nid);
            } else {
                region.remove(&nid);
            }
        }
        private_nodes.reverse();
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
    claimed: &HashSet<NodeId>,
    anchor_id: NodeId,
    orig_attrs: &[(String, AttrVal)],
) -> Option<Replacement> {
    let direction = attr_str(orig_attrs, "direction").unwrap_or("forward");
    if matches!(direction, "backward" | "bwd") {
        return try_fuse_attention_backward_bshd(
            graph, index, target, claimed, anchor_id, orig_attrs,
        );
    }
    if !matches!(direction, "forward" | "fwd") {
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

    let mut operands = bound_slots(graph, &node.operands);
    let mut results = bound_slots(graph, &node.results);
    let mut attrs = orig_attrs.to_vec();
    let mut replaced_nodes = vec![anchor_id];
    let mut saved_bytes = 0u64;
    let mut saved_launches = 0u32;
    let mut changed = false;

    // Step A: Unwrap BSHD -> BHSD on Q, K, [V], [existing gate] AND BHSD -> BSHD on O.
    // Strict allow-list + exact operand/result slot counts guarantee no additional BHSD-ordered
    // slot (`O_ungated`, `carried.values`, per-query `sinks`, `bias`, etc.) survives untransposed.
    let mut active_o_val = node.results[0];
    let mut active_o_dims = graph.value_shape(active_o_val).dims.clone();
    if is_bhsd
        && node.operands.len() == qkv_count + usize::from(has_gate)
        && matches!(node.results.len(), 1 | 3)
    {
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
            let [b, sq, hq, _dq] = q_ch.dims;
            let [bk, _sk, hkv, _dk] = k_ch.dims;
            let v_ok = v_tr
                .as_ref()
                .is_none_or(|v| v.dims[0] == b && v.dims[2] == hkv && v.dims[1] == k_ch.dims[1]);
            let stats_ok = results
                .iter()
                .skip(1)
                .all(|res_slot| res_slot.composite_dims.as_slice() == [b * hq, sq]);
            let gate_tr = if has_gate {
                unwrap_bshd_to_bhsd(graph, index, claimed, node.operands[qkv_count])
                    .filter(|g| g.dims[0] == b && g.dims[1] == sq && g.dims[2] == hq)
            } else {
                None
            };
            let o_tr = unwrap_bhsd_to_bshd_output(graph, index, claimed, node.results[0], b, hq);
            if b == bk
                && hkv > 0
                && hq.is_multiple_of(hkv)
                && v_ok
                && stats_ok
                && attention_attrs_allow_bshd_rewrite(orig_attrs, hq, true)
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
                for res_slot in results.iter_mut().skip(1) {
                    res_slot.composite_dims = vec![b, hq, sq];
                }
                active_o_val = o_ch.bshd_val;
                active_o_dims = o_ch.dims.to_vec();

                // Absorb output transpose chain unconditionally (private by `unwrap_bhsd_to_bshd_output`).
                replaced_nodes.extend(&o_ch.nodes);
                saved_bytes = saved_bytes.saturating_add(o_ch.bytes.saturating_mul(2));
                saved_launches += 1;

                // Absorb each input transpose chain only if its intermediate values don't escape.
                absorb_private_bshd_chains(
                    graph,
                    index,
                    &mut replaced_nodes,
                    &mut saved_bytes,
                    &mut saved_launches,
                    [Some(&q_ch), Some(&k_ch), v_tr.as_ref(), gate_tr.as_ref()],
                );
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
        active_o_val = gm.out_val;
        changed = true;
    }

    // Step D: Absorb trailing narrowing `Convert(f32 -> Q.dtype)` on prefill forward output `O`
    // into `output_dtype="bf16"|"f16"` (`AttentionSurface::narrow_output`). Declines when
    // `keeps_ungated=true` because `O_ungated` shares `results[0]`'s dtype in the kernel ABI.
    if matches!(q_dtype, Dtype::Bf16 | Dtype::F16)
        && attr_str(&attrs, "output_dtype").is_none()
        && !attr_bool(&attrs, "keeps_ungated").unwrap_or(false)
        && let Some((cast_id, cast_out, cast_dt, o_bytes)) =
            match_trailing_narrow_cast(graph, index, claimed, active_o_val, Some(q_dtype))
    {
        let dt_str = match cast_dt {
            Dtype::Bf16 => "bf16",
            Dtype::F16 => "f16",
            _ => unreachable!(),
        };
        results[0] = SlotShape::bound(cast_out, cast_dt, results[0].composite_dims.clone());
        set_attr(&mut attrs, "output_dtype", AttrVal::Str(dt_str.to_owned()));
        replaced_nodes.push(cast_id);
        saved_bytes = saved_bytes.saturating_add(o_bytes.saturating_mul(2));
        saved_launches += 1;
        changed = true;
    }

    if !changed {
        return None;
    }
    let saved_seconds = saved_kernel_dram_seconds(target, saved_bytes, saved_launches);
    Some(Replacement {
        anchor: anchor_id, replaced_nodes, composite_name: "rime.attention".to_owned(), attrs,
        operands, results, estimated_saved_seconds: saved_seconds, model_flops: 0.0, hardware_flops: 0.0,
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
    // Backward handles exact Q, K, [V], dO, LSE, lse_tail, D, [dQ_zeros] operands and dQ[, dK, dV] results.
    let expected_results = if dq_only { 1 } else { 3 };
    if !(node.operands.len() == d_out_idx + 4 || node.operands.len() == d_out_idx + 5)
        || node.results.len() != expected_results
    {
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
        || !attention_attrs_allow_bshd_rewrite(orig_attrs, hq, false)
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

    let mut operands = bound_slots(graph, &node.operands);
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

    let mut results = bound_slots(graph, &node.results);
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
    absorb_private_bshd_chains(
        graph,
        index,
        &mut replaced_nodes,
        &mut saved_bytes,
        &mut saved_launches,
        [
            Some(&q_ch),
            Some(&k_ch),
            v_ch.as_ref(),
            Some(&do_ch),
            extra_dq_init_ch.as_ref(),
        ],
    );

    let mut attrs = orig_attrs.to_vec();
    set_attr(&mut attrs, "layout", AttrVal::Str("bshd".to_owned()));
    set_attr(&mut attrs, "heads", AttrVal::I64(hq as i64));
    let saved_seconds = saved_kernel_dram_seconds(target, saved_bytes, saved_launches);
    Some(Replacement {
        anchor: anchor_id, replaced_nodes, composite_name: "rime.attention".to_owned(), attrs,
        operands, results, estimated_saved_seconds: saved_seconds, model_flops: 0.0, hardware_flops: 0.0,
    })
}

fn absorb_private_bshd_chains<'a>(
    graph: &Graph,
    index: &GraphIndex,
    replaced_nodes: &mut Vec<NodeId>,
    saved_bytes: &mut u64,
    saved_launches: &mut u32,
    chains: impl IntoIterator<Item = Option<&'a BshdInputChain>>,
) {
    for ch in chains.into_iter().flatten() {
        let mut cand_set: HashSet<NodeId> = replaced_nodes.iter().copied().collect();
        cand_set.extend(&ch.nodes);
        if ch.nodes.iter().all(|&nid| !index.escapes(graph.node(nid).results[0], &cand_set)) {
            replaced_nodes.extend(&ch.nodes);
            *saved_bytes = saved_bytes.saturating_add(ch.bytes.saturating_mul(2));
            *saved_launches += 1;
        }
    }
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
    let (norm_y, view_nodes) = walk_view_chain(graph, index, claimed, q_val, WalkDir::Backward);
    let (norm_id, _) = index.producer_of(norm_y)?;
    if claimed.contains(&norm_id) || existing_replaced.contains(&norm_id) {
        return None;
    }
    let norm = graph.node(norm_id);
    let Op::Composite { name, version: 1, attrs } = &norm.op else {
        return None;
    };
    if name != "rime.row_norm_fwd"
        || norm.operands.len() != 2
        || norm.results.is_empty()
        || norm.results[0] != norm_y
    {
        return None;
    }
    let parsed = parse_rmsnorm_fwd_attrs(attrs, false)?;
    // `rime.attention(query_norm=true)` always uses `rsqrt.approx.f32`, so decline `accurate=true`.
    if parsed.accurate {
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
    let eps = parsed.eps;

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

/// Absorbs a trailing gated RMSNorm (`rime.row_norm_fwd(kind="rmsnorm",
/// gate_form="gate_first"|"gate_first_rounded"|"gate_after"|"gate_after_rounded")`)
/// into `rime.recurrence_step_staged(has_gated_rmsnorm=true, ...)`, appending `z` and `out_weight`
/// to the staged step operands.
#[allow(clippy::too_many_arguments)]
fn try_fuse_recurrence_step_staged_gated_norm(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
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
    let (fed, views) = walk_view_chain(graph, index, claimed, out_val, WalkDir::Forward);
    let (norm_id, norm_attrs) = single_unclaimed_composite(graph, index, claimed, fed, "rime.row_norm_fwd")?;
    let norm = graph.node(norm_id);
    if norm.operands.len() != 3 || norm.operands[0] != fed || norm.results.is_empty() {
        return None;
    }
    let parsed_norm = parse_rmsnorm_fwd_attrs(norm_attrs, true)?;
    if parsed_norm.accurate != attr_bool(orig_attrs, "accurate").unwrap_or(false) {
        return None;
    }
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

    let mut operands = bound_slots(graph, &node.operands);
    operands.push(SlotShape::bound(gate_val, z_sh.dtype, out_sh.dims.clone()));
    operands.push(SlotShape::bound(weight_val, w_sh.dtype, w_sh.dims.clone()));

    let mut results = bound_slots(graph, &node.results);
    results[0] = SlotShape::bound(norm_y, y_sh.dtype, out_sh.dims.clone());

    let mut attrs = orig_attrs.to_vec();
    set_attr(&mut attrs, "has_gated_rmsnorm", AttrVal::Bool(true));
    if out_sh.dtype != Dtype::F32 {
        set_attr(&mut attrs, "norm_round_in", AttrVal::Bool(true));
    }
    if parsed_norm.gate_first {
        set_attr(&mut attrs, "gate_first", AttrVal::Bool(true));
    }
    if parsed_norm.norm_rounded {
        set_attr(&mut attrs, "norm_rounded", AttrVal::Bool(true));
    }
    if parsed_norm.gate_activation != "silu" {
        set_attr(
            &mut attrs,
            "gate_activation",
            AttrVal::Str(parsed_norm.gate_activation.to_owned()),
        );
    }
    set_attr(&mut attrs, "norm_eps", AttrVal::F64(parsed_norm.eps));

    let saved_bytes = out_sh.byte_size().unwrap_or(0).saturating_mul(2);
    let saved_seconds = saved_kernel_dram_seconds(target, saved_bytes, 1);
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

/// Matches a private trailing narrowing `Convert(f32 -> bf16/f16)` on `out_val` (optionally
/// restricted to `expected_narrow`), returning `(cast_node, cast_out, cast_dtype, f32_bytes)`.
fn match_trailing_narrow_cast(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    out_val: ValueId,
    expected_narrow: Option<Dtype>,
) -> Option<(NodeId, ValueId, Dtype, u64)> {
    let out_sh = graph.value_shape(out_val);
    // Only fuse narrowing casts from F32 (never erase BF16/F16 rounding before widening).
    if out_sh.dtype != Dtype::F32 || index.is_graph_output(out_val) {
        return None;
    }
    let &[cast_id] = index.users_of(out_val) else { return None };
    if claimed.contains(&cast_id) || !matches!(graph.node(cast_id).op, Op::Convert) {
        return None;
    }
    let cast_out = graph.node(cast_id).results[0];
    let cast_sh = graph.value_shape(cast_out);
    let dtype_ok = match expected_narrow {
        Some(io_dt) => cast_sh.dtype == io_dt,
        None => matches!(cast_sh.dtype, Dtype::Bf16 | Dtype::F16),
    };
    if !dtype_ok || cast_sh.dims != out_sh.dims {
        return None;
    }
    Some((cast_id, cast_out, cast_sh.dtype, out_sh.byte_size().unwrap_or(0)))
}

/// Absorbs a trailing narrowing `Convert(f32 -> bf16/f16)` on `rime.recurrence_step_staged`
/// (deriving `out_dtype` from `results[0].dtype`) or `rime.recurrence_chunk_o` (flipping
/// `wide=false` when matching `io_dtype`).
#[allow(clippy::too_many_arguments)]
fn try_fuse_recurrence_trailing_cast(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    claimed: &HashSet<NodeId>,
    anchor_id: NodeId,
    orig_attrs: &[(String, AttrVal)],
    cast_target: RecurrenceCastTarget,
) -> Option<Replacement> {
    let node = graph.node(anchor_id);
    if node.results.is_empty() {
        return None;
    }
    let expected_narrow = match cast_target {
        RecurrenceCastTarget::StagedStep => {
            if !attr_bool(orig_attrs, "has_output").unwrap_or(true) {
                return None;
            }
            None
        }
        RecurrenceCastTarget::ChunkO => {
            if !attr_bool(orig_attrs, "wide").unwrap_or(false) || node.operands.is_empty() {
                return None;
            }
            let io_dt = graph.value_shape(node.operands[0]).dtype;
            if !matches!(io_dt, Dtype::Bf16 | Dtype::F16) {
                return None;
            }
            Some(io_dt)
        }
    };
    let (cast_id, cast_out, cast_dt, out_bytes) =
        match_trailing_narrow_cast(graph, index, claimed, node.results[0], expected_narrow)?;
    let operands = bound_slots(graph, &node.operands);
    let mut results = bound_slots(graph, &node.results);
    results[0] = SlotShape::bound(cast_out, cast_dt, results[0].composite_dims.clone());
    let mut attrs = orig_attrs.to_vec();
    let composite_name = match cast_target {
        RecurrenceCastTarget::StagedStep => "rime.recurrence_step_staged",
        RecurrenceCastTarget::ChunkO => {
            set_attr(&mut attrs, "wide", AttrVal::Bool(false));
            "rime.recurrence_chunk_o"
        }
    };
    let saved_bytes = out_bytes.saturating_mul(2);
    let saved_seconds = saved_kernel_dram_seconds(target, saved_bytes, 1);
    Some(Replacement {
        anchor: anchor_id,
        replaced_nodes: vec![anchor_id, cast_id],
        composite_name: composite_name.to_owned(),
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
    claimed: &HashSet<NodeId>,
    bq_id: NodeId,
    bq_attrs: &[(String, AttrVal)],
) -> Option<Replacement> {
    let bq_accurate = parse_bq_upstream_attrs(bq_attrs, BqUpstream::Swiglu)?;
    let bq_node = graph.node(bq_id);
    if bq_node.operands.is_empty() || bq_node.results.len() != 2 {
        return None;
    }
    let x_in = bq_node.operands[0];
    let (sw_val, view_nodes) = walk_view_chain(graph, index, claimed, x_in, WalkDir::Backward);
    let (sw_id, _) = index.producer_of(sw_val)?;
    if claimed.contains(&sw_id) {
        return None;
    }
    let sw_node = graph.node(sw_id);
    let Op::Composite { name, version: 1, attrs: sw_attrs } = &sw_node.op else {
        return None;
    };
    if name != "rime.swiglu" || sw_node.operands.len() != 1 || sw_node.results.len() != 1 {
        return None;
    }
    let sw_accurate = parse_packed_fwd_swiglu_attrs(sw_attrs)?;
    if sw_accurate != bq_accurate {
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

    let operands: Vec<SlotShape> = bq_node
        .operands
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let bound = if i == 0 { packed_in } else { v };
            let sh = graph.value_shape(bound);
            SlotShape::bound(bound, sh.dtype, sh.dims.clone())
        })
        .collect();

    let mut results = bound_slots(graph, &bq_node.results);
    let mut attrs = bq_attrs.to_vec();
    set_attr(&mut attrs, "fused_gated_swiglu", AttrVal::Bool(true));
    set_attr(&mut attrs, "input_parts", AttrVal::I64(2));
    if sw_escapes {
        results.push(bound_slot(graph, sw_val));
        set_attr(&mut attrs, "keep_activation", AttrVal::Bool(true));
    }

    let act_bytes = x_sh.byte_size().unwrap_or(0);
    // If `sw_val` escapes we still write it once (via `keep_activation`), saving 1 read + 1 launch;
    // otherwise we save both the write and the read + 1 launch.
    let saved_bytes = if sw_escapes { act_bytes } else { act_bytes.saturating_mul(2) };
    let saved_seconds = saved_kernel_dram_seconds(target, saved_bytes, 1);
    Some(Replacement {
        anchor: bq_id, replaced_nodes, composite_name: "rime.block_quantize".to_owned(), attrs,
        operands, results, estimated_saved_seconds: saved_seconds, model_flops: 0.0, hardware_flops: 0.0,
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
    claimed: &HashSet<NodeId>,
    bq_id: NodeId,
    bq_attrs: &[(String, AttrVal)],
) -> Option<Replacement> {
    parse_bq_upstream_attrs(bq_attrs, BqUpstream::Prologue)?;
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
    let mut operands = bound_slots(graph, &bq_node.operands);
    operands[0] = bound_slot(graph, root_val);
    let results = bound_slots(graph, &bq_node.results);
    let mut attrs = bq_attrs.to_vec();
    set_attr(&mut attrs, "prologue", AttrVal::Str(compiled.program.canonical()));

    let mut replaced_nodes = visited;
    replaced_nodes.push(bq_id);
    let inter_bytes = x_sh.byte_size().unwrap_or(0);
    let saved_seconds = saved_kernel_dram_seconds(target, inter_bytes.saturating_mul(2), 1);
    Some(Replacement {
        anchor: bq_id, replaced_nodes, composite_name: "rime.block_quantize".to_owned(), attrs,
        operands, results, estimated_saved_seconds: saved_seconds, model_flops: 0.0, hardware_flops: 0.0,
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

    fn bshd_to_bhsd_3d(g: &mut Graph, x: ValueId, dt: Dtype, b: u64, s: u64, h: u64, d: u64) -> ValueId {
        let t = g.add_node(Op::Transpose { perm: vec![0, 2, 1, 3] }, vec![x], vec![Shape::new(dt, [b, h, s, d])])[0];
        g.add_node(Op::Reshape, vec![t], vec![Shape::new(dt, [b * h, s, d])])[0]
    }

    fn bhsd_3d_to_bshd(g: &mut Graph, x: ValueId, dt: Dtype, b: u64, s: u64, h: u64, d: u64) -> ValueId {
        let r = g.add_node(Op::Reshape, vec![x], vec![Shape::new(dt, [b, h, s, d])])[0];
        g.add_node(Op::Transpose { perm: vec![0, 2, 1, 3] }, vec![r], vec![Shape::new(dt, [b, s, h, d])])[0]
    }

    fn add_packed_swiglu_mxfp8(
        g: &mut Graph,
        x: ValueId,
        rows: u64,
        half_cols: u64,
        bq_attrs: Vec<(String, AttrVal)>,
    ) -> (ValueId, Vec<ValueId>) {
        let sw = g.add_node(
            Op::Composite {
                name: "rime.swiglu".into(),
                version: 1,
                attrs: vec![("layout".into(), AttrVal::Str("packed".into()))],
            },
            vec![x],
            vec![Shape::new(Dtype::Bf16, [rows, half_cols])],
        )[0];
        let bq = g.add_node(
            Op::Composite { name: "rime.block_quantize".into(), version: 1, attrs: bq_attrs },
            vec![sw],
            vec![Shape::new(Dtype::F8E4M3Fn, [rows, half_cols]), Shape::new(Dtype::F8E8M0Fnu, [rows, half_cols / 32])],
        );
        (sw, bq)
    }

    fn add_attn(
        g: &mut Graph,
        dir: &str,
        extra: &[(&str, AttrVal)],
        ops: Vec<ValueId>,
        res: Vec<Shape>,
    ) -> Vec<ValueId> {
        let mut attrs = vec![
            ("direction".into(), AttrVal::Str(dir.into())),
            ("mask".into(), AttrVal::Str("causal".into())),
            ("scale".into(), AttrVal::F64(0.125)),
        ];
        attrs.extend(extra.iter().map(|(k, v)| ((*k).into(), v.clone())));
        g.add_node(Op::Composite { name: "rime.attention".into(), version: 1, attrs }, ops, res)
    }

    fn add_bshd_qkvg(g: &mut Graph) -> ([ValueId; 4], [ValueId; 3]) {
        let q = g.add_param(0, Shape::new(Dtype::Bf16, [2, 128, 8, 64]));
        let k = g.add_param(1, Shape::new(Dtype::Bf16, [2, 128, 2, 64]));
        let v = g.add_param(2, Shape::new(Dtype::Bf16, [2, 128, 2, 64]));
        let gate = g.add_param(3, Shape::new(Dtype::Bf16, [2, 128, 8, 64]));
        let qr = bshd_to_bhsd_3d(g, q, Dtype::Bf16, 2, 128, 8, 64);
        let kr = bshd_to_bhsd_3d(g, k, Dtype::Bf16, 2, 128, 2, 64);
        let vr = bshd_to_bhsd_3d(g, v, Dtype::Bf16, 2, 128, 2, 64);
        ([q, k, v, gate], [qr, kr, vr])
    }

    #[test]
    fn fuses_attention_bshd_transposes_and_sigmoid_output_gate() {
        let mut g = Graph::default();
        let ([q, k, v, gate], [qr, kr, vr]) = add_bshd_qkvg(&mut g);

        let attn_res = add_attn(
            &mut g,
            "forward",
            &[],
            vec![qr, kr, vr],
            vec![
                Shape::new(Dtype::F32, [16, 128, 64]),
                Shape::new(Dtype::F32, [16, 128]),
                Shape::new(Dtype::F32, [16, 128]),
            ],
        );
        let o_bshd = bhsd_3d_to_bshd(&mut g, attn_res[0], Dtype::F32, 2, 128, 8, 64);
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
            vec![Shape::new(Dtype::F32, [256, 1024])],
        )[0];
        let sw = g.add_node(
            Op::Composite {
                name: "rime.swiglu".into(),
                version: 1,
                attrs: vec![("layout".into(), AttrVal::Str("packed".into()))],
            },
            vec![dot],
            vec![Shape::new(Dtype::F32, [256, 512])],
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
        let (sw, bq) = add_packed_swiglu_mxfp8(&mut g, x, 128, 256, vec![("format".into(), AttrVal::Str("mxfp8".into()))]);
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

        let qr = bshd_to_bhsd_3d(&mut g, q, Dtype::Bf16, 2, 128, 8, 64);
        let kr = bshd_to_bhsd_3d(&mut g, k, Dtype::Bf16, 2, 128, 2, 64);
        let vr = bshd_to_bhsd_3d(&mut g, v, Dtype::Bf16, 2, 128, 2, 64);
        let dor = bshd_to_bhsd_3d(&mut g, d_o, Dtype::Bf16, 2, 128, 8, 64);

        let bwd = add_attn(
            &mut g,
            "backward",
            &[],
            vec![qr, kr, vr, dor, lse, lse_tail, d_vec, dq_zeros],
            vec![
                Shape::new(Dtype::F32, [16, 128, 64]),
                Shape::new(Dtype::F32, [4, 128, 64]),
                Shape::new(Dtype::F32, [4, 128, 64]),
            ],
        );
        let dq_bshd = bhsd_3d_to_bshd(&mut g, bwd[0], Dtype::F32, 2, 128, 8, 64);
        let dk_bshd = bhsd_3d_to_bshd(&mut g, bwd[1], Dtype::F32, 2, 128, 2, 64);
        let dv_bshd = bhsd_3d_to_bshd(&mut g, bwd[2], Dtype::F32, 2, 128, 2, 64);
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

    #[test]
    fn fuses_composite_gemm_weight_transpose_with_default_nk_layout() {
        // Square 128x128 `rime.gemm` with `b_layout` absent (schema default "nk") and a private
        // `Transpose([1,0])` on B: absorbing the transpose MUST flip `b_layout` to "kn", never "nk".
        for (orig_b_layout, expected_b_layout) in [(None, "kn"), (Some("kn"), "nk")] {
            let mut g = Graph::default();
            let a = g.add_param(0, Shape::new(Dtype::Bf16, [128, 128]));
            let w = g.add_param(1, Shape::new(Dtype::Bf16, [128, 128]));
            let wt = g.add_node(Op::Transpose { perm: vec![1, 0] }, vec![w], vec![Shape::new(Dtype::Bf16, [128, 128])])[0];
            let mut attrs = vec![("epilogue".into(), AttrVal::Str("silu".into()))];
            if let Some(b_lay) = orig_b_layout {
                attrs.push(("b_layout".into(), AttrVal::Str(b_lay.into())));
            }
            let out = g.add_node(
                Op::Composite { name: "rime.gemm".into(), version: 1, attrs },
                vec![a, wt],
                vec![Shape::new(Dtype::Bf16, [128, 128])],
            )[0];
            g.outputs = vec![out];

            let plan = rewrite_graph(&g, b300_facts(), &RewriteOptions::default());
            assert_eq!(plan.replacements.len(), 1);
            let rep = &plan.replacements[0];
            assert_eq!(attr_str(&rep.attrs, "b_layout"), Some(expected_b_layout));
            assert_eq!(rep.operands[1].value, Some(w));
            assert_eq!(rep.replaced_nodes.len(), 2);
        }
    }

    #[test]
    fn declines_attention_bshd_when_keeps_ungated_or_heads_mismatch_or_sinks() {
        // Forward `rime.attention` with `keeps_ungated=true` (extra `[BH, Sq, Dv]` output) or
        // `heads=1` (mismatching `hq=8`) must decline BSHD rewrite rather than leaving extra
        // slots in BHSD order.
        for extra_attr in [
            ("keeps_ungated", AttrVal::Bool(true)),
            ("heads", AttrVal::I64(1)),
            ("sinks", AttrVal::Str("query".into())),
            ("initial", AttrVal::Str("carried_values".into())),
        ] {
            let mut g = Graph::default();
            let ([_, _, _, gate], [qr, kr, vr]) = add_bshd_qkvg(&mut g);
            let gr = bshd_to_bhsd_3d(&mut g, gate, Dtype::Bf16, 2, 128, 8, 64);
            let mut results = vec![
                Shape::new(Dtype::F32, [16, 128, 64]),
                Shape::new(Dtype::F32, [16, 128]),
                Shape::new(Dtype::F32, [16, 128]),
            ];
            if extra_attr.0 == "keeps_ungated" {
                results.push(Shape::new(Dtype::F32, [16, 128, 64]));
            }
            let attn = add_attn(
                &mut g,
                "forward",
                &[("gate", AttrVal::Str("sigmoid".into())), (extra_attr.0, extra_attr.1)],
                vec![qr, kr, vr, gr],
                results,
            );
            let o_b = bhsd_3d_to_bshd(&mut g, attn[0], Dtype::F32, 2, 128, 8, 64);
            let mut outs = vec![o_b, attn[1], attn[2]];
            if attn.len() == 4 {
                outs.push(attn[3]);
            }
            g.outputs = outs;
            let plan = rewrite_graph(&g, b300_facts(), &RewriteOptions::default());
            assert!(
                plan.replacements.is_empty(),
                "expected BSHD rewrite to decline for attr {}",
                extra_attr.0
            );
        }
    }

    #[test]
    fn declines_bf16_gemm_into_block_quantize_and_reshape_breaking_swiglu_last_axis() {
        // 1. BF16 Dot -> MXFP8 block_quantize must NOT fuse into GEMM block_quantize (which skips
        //    the intermediate BF16 rounding), while FP32 Dot -> MXFP8 block_quantize fuses.
        for (dot_dt, expect_fused) in [(Dtype::Bf16, false), (Dtype::F32, true)] {
            let mut g = Graph::default();
            let a = g.add_param(0, Shape::new(Dtype::Bf16, [256, 512]));
            let b = g.add_param(1, Shape::new(Dtype::Bf16, [512, 256]));
            let dot = g.add_node(
                Op::Dot(DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![0] }),
                vec![a, b],
                vec![Shape::new(dot_dt, [256, 256])],
            )[0];
            let bq = g.add_node(
                Op::Composite {
                    name: "rime.block_quantize".into(),
                    version: 1,
                    attrs: vec![("format".into(), AttrVal::Str("mxfp8".into()))],
                },
                vec![dot],
                vec![Shape::new(Dtype::F8E4M3Fn, [256, 256]), Shape::new(Dtype::F8E8M0Fnu, [256, 8])],
            );
            g.outputs = bq;
            let plan = rewrite_graph(&g, b300_facts(), &RewriteOptions::default());
            let fused_bq = plan
                .replacements
                .iter()
                .any(|r| attr_str(&r.attrs, "output_dtype") == Some("mxfp8"));
            assert_eq!(fused_bq, expect_fused, "dot_dt={dot_dt:?} reps={:?}", plan.replacements);
        }

        // 2. `Dot [256, 1024] -> Reshape [512, 512] -> packed swiglu [512, 256]` changes the last
        //    axis and re-pairs columns differently, so Section 1 MUST decline it.
        {
            let mut g = Graph::default();
            let a = g.add_param(0, Shape::new(Dtype::Bf16, [256, 512]));
            let b = g.add_param(1, Shape::new(Dtype::Bf16, [512, 1024]));
            let dot = g.add_node(
                Op::Dot(DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![0] }),
                vec![a, b],
                vec![Shape::new(Dtype::Bf16, [256, 1024])],
            )[0];
            let resh = g.add_node(Op::Reshape, vec![dot], vec![Shape::new(Dtype::Bf16, [512, 512])])[0];
            let sw = g.add_node(
                Op::Composite {
                    name: "rime.swiglu".into(),
                    version: 1,
                    attrs: vec![("layout".into(), AttrVal::Str("packed".into()))],
                },
                vec![resh],
                vec![Shape::new(Dtype::Bf16, [512, 256])],
            )[0];
            g.outputs = vec![sw];
            let plan = rewrite_graph(&g, b300_facts(), &RewriteOptions::default());
            assert!(
                !plan.replacements.iter().any(|r| attr_str(&r.attrs, "epilogue") == Some("swiglu")),
                "unexpected swiglu fusion: {:?}",
                plan.replacements
            );
        }

        // 3. Unknown or unsupported `block_quantize` attr (`tiled_scales_col=true` or future attr)
        //    must be declined rather than silently dropped when rebuilding GEMM attrs.
        for bad_attr in [
            ("tiled_scales_col", AttrVal::Bool(true)),
            ("future_bq_flag", AttrVal::Bool(true)),
        ] {
            let mut g = Graph::default();
            let a = g.add_param(0, Shape::new(Dtype::Bf16, [256, 512]));
            let b = g.add_param(1, Shape::new(Dtype::Bf16, [512, 256]));
            let dot = g.add_node(
                Op::Dot(DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![0] }),
                vec![a, b],
                vec![Shape::new(Dtype::F32, [256, 256])],
            )[0];
            let bq = g.add_node(
                Op::Composite {
                    name: "rime.block_quantize".into(),
                    version: 1,
                    attrs: vec![
                        ("format".into(), AttrVal::Str("mxfp8".into())),
                        (bad_attr.0.into(), bad_attr.1),
                    ],
                },
                vec![dot],
                vec![Shape::new(Dtype::F8E4M3Fn, [256, 256]), Shape::new(Dtype::F8E8M0Fnu, [256, 8])],
            );
            g.outputs = bq;
            let plan = rewrite_graph(&g, b300_facts(), &RewriteOptions::default());
            assert!(
                !plan.replacements.iter().any(|r| attr_str(&r.attrs, "output_dtype") == Some("mxfp8")),
                "expected decline for attr {}",
                bad_attr.0
            );
        }
    }

    #[test]
    fn fuses_gate_first_rounded_staged_norm_and_shared_sigmoid_producer() {
        // 1. `gate_first_rounded` maps to `gate_first=true, norm_rounded=true` on staged step.
        {
            let mut g = Graph::default();
            let q = g.add_param(0, Shape::new(Dtype::Bf16, [2, 4, 4, 64]));
            let z = g.add_param(1, Shape::new(Dtype::Bf16, [2, 4, 4, 64]));
            let w = g.add_param(2, Shape::new(Dtype::F32, [64]));
            let staged = g.add_node(
                Op::Composite {
                    name: "rime.recurrence_step_staged".into(),
                    version: 1,
                    attrs: vec![
                        ("decay".into(), AttrVal::Str("per_head".into())),
                        ("delta_rule".into(), AttrVal::Bool(true)),
                    ],
                },
                vec![q],
                vec![Shape::new(Dtype::Bf16, [2, 4, 4, 64]), Shape::new(Dtype::F32, [2, 4, 64, 64])],
            );
            let out_2d = g.add_node(Op::Reshape, vec![staged[0]], vec![Shape::new(Dtype::Bf16, [32, 64])])[0];
            let z_2d = g.add_node(Op::Reshape, vec![z], vec![Shape::new(Dtype::Bf16, [32, 64])])[0];
            let normed = g.add_node(
                Op::Composite {
                    name: "rime.row_norm_fwd".into(),
                    version: 1,
                    attrs: vec![
                        ("kind".into(), AttrVal::Str("rmsnorm".into())),
                        ("gate_form".into(), AttrVal::Str("gate_first_rounded".into())),
                    ],
                },
                vec![out_2d, w, z_2d],
                vec![Shape::new(Dtype::Bf16, [32, 64]), Shape::new(Dtype::F32, [32])],
            );
            g.outputs = vec![normed[0], staged[1]];
            let plan = rewrite_graph(&g, b300_facts(), &RewriteOptions::default());
            assert_eq!(plan.replacements.len(), 1);
            let rep = &plan.replacements[0];
            assert_eq!(attr_bool(&rep.attrs, "gate_first"), Some(true));
            assert_eq!(attr_bool(&rep.attrs, "norm_rounded"), Some(true));
        }

        // 2. Consumer-first gate privacy walk: when `exp(-g)` escapes, its upstream `neg(g)` must
        //    NOT be marked private so `ContractedDag` still admits the gate fusion cleanly.
        {
            let mut g = Graph::default();
            let q = g.add_param(0, Shape::new(Dtype::Bf16, [16, 128, 64]));
            let k = g.add_param(1, Shape::new(Dtype::Bf16, [4, 128, 64]));
            let v = g.add_param(2, Shape::new(Dtype::Bf16, [4, 128, 64]));
            let gate = g.add_param(3, Shape::new(Dtype::Bf16, [16, 128, 64]));
            let attn = g.add_node(
                Op::Composite {
                    name: "rime.attention".into(),
                    version: 1,
                    attrs: vec![
                        ("direction".into(), AttrVal::Str("fwd".into())),
                        ("mask".into(), AttrVal::Str("causal".into())),
                        ("scale".into(), AttrVal::F64(0.125)),
                    ],
                },
                vec![q, k, v],
                vec![
                    Shape::new(Dtype::F32, [16, 128, 64]),
                    Shape::new(Dtype::F32, [16, 128]),
                    Shape::new(Dtype::F32, [16, 128]),
                ],
            );
            let gf = g.add_node(Op::Convert, vec![gate], vec![Shape::new(Dtype::F32, [16, 128, 64])])[0];
            let neg = g.add_node(Op::Unary(UnaryOp::Neg), vec![gf], vec![Shape::new(Dtype::F32, [16, 128, 64])])[0];
            let exp = g.add_node(Op::Unary(UnaryOp::Exp), vec![neg], vec![Shape::new(Dtype::F32, [16, 128, 64])])[0];
            let one = g.add_node(Op::Constant(ScalarConst::from_f32(1.0)), vec![], vec![Shape::new(Dtype::F32, [])])[0];
            let one_b = g.add_node(Op::Broadcast { dims: vec![] }, vec![one], vec![Shape::new(Dtype::F32, [16, 128, 64])])[0];
            let add = g.add_node(Op::Binary(BinaryOp::Add), vec![one_b, exp], vec![Shape::new(Dtype::F32, [16, 128, 64])])[0];
            let sig = g.add_node(Op::Unary(UnaryOp::Recip), vec![add], vec![Shape::new(Dtype::F32, [16, 128, 64])])[0];
            let gated = g.add_node(Op::Binary(BinaryOp::Mul), vec![attn[0], sig], vec![Shape::new(Dtype::F32, [16, 128, 64])])[0];
            // `exp` escapes as an output, keeping `neg` and `gf` live outside the fused region.
            g.outputs = vec![gated, attn[1], attn[2], exp];
            let plan = rewrite_graph(&g, b300_facts(), &RewriteOptions::default());
            assert_eq!(plan.replacements.len(), 1);
            assert_eq!(attr_str(&plan.replacements[0].attrs, "gate"), Some("sigmoid"));
        }

        // 3. `rounded_to`, `transpose=true`, and non-MXFP8 format decline SwiGLU/prologue folding
        //    into `block_quantize` so pre-op vs post-op rounding and kernel constraints hold.
        for bad_attrs in [
            vec![("format", AttrVal::Str("mxfp8".into())), ("rounded_to", AttrVal::Str("bf16".into()))],
            vec![("format", AttrVal::Str("mxfp8".into())), ("transpose", AttrVal::Bool(true))],
            vec![("format", AttrVal::Str("nvfp4".into())), ("tensor_scale", AttrVal::F64(0.5))],
        ] {
            let mut g = Graph::default();
            let x = g.add_param(0, Shape::new(Dtype::Bf16, [128, 512]));
            let (_, bq) = add_packed_swiglu_mxfp8(
                &mut g,
                x,
                128,
                256,
                bad_attrs.iter().map(|(k, v)| ((*k).into(), v.clone())).collect(),
            );
            g.outputs = bq;
            assert!(rewrite_graph(&g, b300_facts(), &RewriteOptions::default()).replacements.is_empty());
        }
        {
            let build_prologue = |with_rounded_to: bool| {
                let mut g = Graph::default();
                let x = g.add_param(0, Shape::new(Dtype::F32, [128, 256]));
                let three = g.add_node(Op::Constant(ScalarConst::from_f32(3.0)), vec![], vec![Shape::new(Dtype::F32, [])])[0];
                let tb = g.add_node(Op::Broadcast { dims: vec![] }, vec![three], vec![Shape::new(Dtype::F32, [128, 256])])[0];
                let scaled = g.add_node(Op::Binary(BinaryOp::Mul), vec![x, tb], vec![Shape::new(Dtype::F32, [128, 256])])[0];
                let mut attrs = vec![("format".into(), AttrVal::Str("mxfp8".into()))];
                if with_rounded_to {
                    attrs.push(("rounded_to".into(), AttrVal::Str("bf16".into())));
                }
                let bq = g.add_node(
                    Op::Composite { name: "rime.block_quantize".into(), version: 1, attrs },
                    vec![scaled],
                    vec![Shape::new(Dtype::F8E4M3Fn, [128, 256]), Shape::new(Dtype::F8E8M0Fnu, [128, 8])],
                );
                g.outputs = bq;
                g
            };
            // Positive control: identical F32 graph without `rounded_to` fuses the prologue.
            let fused = rewrite_graph(&build_prologue(false), b300_facts(), &RewriteOptions::default());
            assert_eq!(fused.replacements.len(), 1);
            assert!(attr_str(&fused.replacements[0].attrs, "prologue").is_some());
            // Negative: adding `rounded_to` declines because fused prologue rounds pre-op input.
            assert!(rewrite_graph(&build_prologue(true), b300_facts(), &RewriteOptions::default()).replacements.is_empty());
        }
        // 4. `accurate=true` RMSNorm declines absorption into approximate-rsqrt `query_norm`,
        //    while the identical `accurate=false` control fuses.
        {
            let build_qn = |accurate: bool| {
                let mut g = Graph::default();
                let q = g.add_param(0, Shape::new(Dtype::Bf16, [16, 128, 64]));
                let w = g.add_param(1, Shape::new(Dtype::F32, [64]));
                let k = g.add_param(2, Shape::new(Dtype::Bf16, [16, 128, 64]));
                let v = g.add_param(3, Shape::new(Dtype::Bf16, [16, 128, 64]));
                let qn = g.add_node(
                    Op::Composite {
                        name: "rime.row_norm_fwd".into(),
                        version: 1,
                        attrs: vec![
                            ("kind".into(), AttrVal::Str("rmsnorm".into())),
                            ("has_weight".into(), AttrVal::Bool(true)),
                            ("accurate".into(), AttrVal::Bool(accurate)),
                        ],
                    },
                    vec![q, w],
                    vec![Shape::new(Dtype::Bf16, [16, 128, 64])],
                )[0];
                let attn = g.add_node(
                    Op::Composite {
                        name: "rime.attention".into(),
                        version: 1,
                        attrs: vec![("direction".into(), AttrVal::Str("forward".into()))],
                    },
                    vec![qn, k, v],
                    vec![
                        Shape::new(Dtype::F32, [16, 128, 64]),
                        Shape::new(Dtype::F32, [16, 128]),
                        Shape::new(Dtype::F32, [16, 128]),
                    ],
                );
                g.outputs = attn;
                g
            };
            let ok = rewrite_graph(&build_qn(false), b300_facts(), &RewriteOptions::default());
            assert_eq!(ok.replacements.len(), 1);
            assert_eq!(attr_bool(&ok.replacements[0].attrs, "query_norm"), Some(true));
            assert!(rewrite_graph(&build_qn(true), b300_facts(), &RewriteOptions::default()).replacements.is_empty());
        }
        // 5. Prefill forward `rime.attention` folds trailing `Convert(F32 -> Q.dtype)` into
        //    `output_dtype`, declines mismatched target dtype (`F16` on `BF16` Q), and declines
        //    narrowing when `keeps_ungated=true` (where `O_ungated` would remain F32).
        {
            let build_narrow = |q_dt: Dtype, cast_dt: Dtype, keeps_ungated: bool| {
                let mut g = Graph::default();
                let q = g.add_param(0, Shape::new(q_dt, [2, 128, 8, 64]));
                let k = g.add_param(1, Shape::new(q_dt, [2, 128, 2, 64]));
                let v = g.add_param(2, Shape::new(q_dt, [2, 128, 2, 64]));
                let mut attrs = vec![
                    ("direction".into(), AttrVal::Str("forward".into())),
                    ("layout".into(), AttrVal::Str("bshd".into())),
                    ("heads".into(), AttrVal::I64(8)),
                ];
                let mut ops = vec![q, k, v];
                let mut res = vec![
                    Shape::new(Dtype::F32, [2, 128, 8, 64]),
                    Shape::new(Dtype::F32, [2, 8, 128]),
                    Shape::new(Dtype::F32, [2, 8, 128]),
                ];
                if keeps_ungated {
                    let gate = g.add_param(3, Shape::new(q_dt, [2, 128, 8, 64]));
                    ops.push(gate);
                    attrs.push(("gate".into(), AttrVal::Str("sigmoid".into())));
                    attrs.push(("keeps_ungated".into(), AttrVal::Bool(true)));
                    res.push(Shape::new(Dtype::F32, [2, 128, 8, 64]));
                }
                let attn = g.add_node(
                    Op::Composite { name: "rime.attention".into(), version: 1, attrs },
                    ops,
                    res,
                );
                let cast = g.add_node(Op::Convert, vec![attn[0]], vec![Shape::new(cast_dt, [2, 128, 8, 64])])[0];
                g.outputs = if keeps_ungated {
                    vec![cast, attn[1], attn[2], attn[3]]
                } else {
                    vec![cast, attn[1], attn[2]]
                };
                g
            };
            let ok_bf16 = rewrite_graph(&build_narrow(Dtype::Bf16, Dtype::Bf16, false), b300_facts(), &RewriteOptions::default());
            assert_eq!(ok_bf16.replacements.len(), 1);
            assert_eq!(attr_str(&ok_bf16.replacements[0].attrs, "output_dtype"), Some("bf16"));
            assert_eq!(ok_bf16.replacements[0].results[0].dtype, Dtype::Bf16);
            // Mismatched narrow dtype (F16 on BF16 Q) and pre-set `keeps_ungated=true` both decline.
            assert!(rewrite_graph(&build_narrow(Dtype::Bf16, Dtype::F16, false), b300_facts(), &RewriteOptions::default()).replacements.is_empty());
            assert!(rewrite_graph(&build_narrow(Dtype::Bf16, Dtype::Bf16, true), b300_facts(), &RewriteOptions::default()).replacements.is_empty());
            // Step C setting `keeps_ungated=true` (escaping ungated O) + trailing cast on gated O:
            // Step C fuses the gate while Step D declines narrowing so `O_ungated` stays F32.
            {
                let mut g = Graph::default();
                let q = g.add_param(0, Shape::new(Dtype::Bf16, [2, 128, 8, 64]));
                let k = g.add_param(1, Shape::new(Dtype::Bf16, [2, 128, 2, 64]));
                let v = g.add_param(2, Shape::new(Dtype::Bf16, [2, 128, 2, 64]));
                let gate = g.add_param(3, Shape::new(Dtype::Bf16, [2, 128, 8, 64]));
                let attn = g.add_node(
                    Op::Composite {
                        name: "rime.attention".into(),
                        version: 1,
                        attrs: vec![
                            ("direction".into(), AttrVal::Str("forward".into())),
                            ("layout".into(), AttrVal::Str("bshd".into())),
                            ("heads".into(), AttrVal::I64(8)),
                        ],
                    },
                    vec![q, k, v],
                    vec![
                        Shape::new(Dtype::F32, [2, 128, 8, 64]),
                        Shape::new(Dtype::F32, [2, 8, 128]),
                        Shape::new(Dtype::F32, [2, 8, 128]),
                    ],
                );
                let gf = g.add_node(Op::Convert, vec![gate], vec![Shape::new(Dtype::F32, [2, 128, 8, 64])])[0];
                let gs = g.add_node(Op::Unary(UnaryOp::Sigmoid), vec![gf], vec![Shape::new(Dtype::F32, [2, 128, 8, 64])])[0];
                let gated = g.add_node(Op::Binary(BinaryOp::Mul), vec![attn[0], gs], vec![Shape::new(Dtype::F32, [2, 128, 8, 64])])[0];
                let cast = g.add_node(Op::Convert, vec![gated], vec![Shape::new(Dtype::Bf16, [2, 128, 8, 64])])[0];
                g.outputs = vec![cast, attn[0], attn[1], attn[2]];
                let plan = rewrite_graph(&g, b300_facts(), &RewriteOptions::default());
                assert_eq!(plan.replacements.len(), 1);
                let rep = &plan.replacements[0];
                assert_eq!(attr_str(&rep.attrs, "gate"), Some("sigmoid"));
                assert_eq!(attr_bool(&rep.attrs, "keeps_ungated"), Some(true));
                assert_eq!(attr_str(&rep.attrs, "output_dtype"), None);
                assert_eq!(rep.results[0].dtype, Dtype::F32);
            }
        }
    }
}
