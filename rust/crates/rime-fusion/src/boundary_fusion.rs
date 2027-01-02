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

use rime_ptx::codegen::cost::gemm_product_seconds_mode;
use rime_ptx::codegen::gemm::plan::{
    GemmEpilogue, GemmGatherMode, GemmKernelKind, GemmOutputDType, GemmScaleMode,
};
use rime_ptx::codegen::gemm::{GemmEpilogueScales, Hooks, Read};
use rime_ptx::codegen::hooks::{
    Binary as HookBinary, Builder as HookBuilder, Index as HookIndex, Program as HookProgram, Unary as HookUnary,
};
use rime_ptx::codegen::legalize::NvidiaTargetFacts;
use rime_ptx::codegen::reduction::ReductionIoDType;
use rime_ptx::codegen::rows::BlockQuantFormat;
use rime_ptx::codegen::rows::hooked::validate_row_program;

use crate::hook_build::{
    RowPrologueCtx, TileGrid, capture_packed_two_part_row_prologue, capture_row_prologue,
    compile_hook_subgraph, is_region_cycle_free,
};
use crate::ir::{
    AttrVal, BinaryOp, Dtype, Graph, GraphIndex, NodeId, Op, Replacement, SlotShape, UnaryOp,
    ValueId, has_duplicate_attrs, set_attr,
};
use crate::product_fusion::{
    DEFAULT_B_LAYOUT_KN, DenseMatmul, ExistingCommonAttrs, GemmControls, GemmLaunchOptions,
    PrologueCapture, match_dense_matmul, match_plain_gemm_composite, match_swiglu_grouped_gmm,
    owned_prologue_reads, parse_b_layout_str, plan_gemm_launch,
    private_storage_root, resolve_existing_prologues_and_dtype, storage_root_of, wire_to_gemm_out_dtype, zero_copy_view_source,
};
use crate::{RewriteOptions, saved_kernel_dram_seconds};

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
pub(crate) enum SwigluMatchLayout {
    Packed,
    Apart,
}

fn run_composite_boundary_pass(
    graph: &Graph,
    admit: &dyn Fn(&Replacement) -> bool,
    claimed: &mut HashSet<NodeId>,
    mut try_match: impl FnMut(NodeId, &str, &[(String, AttrVal)], &HashSet<NodeId>) -> Option<Replacement>,
) -> Vec<Replacement> {
    let mut out = Vec::new();
    for node in &graph.nodes {
        if claimed.contains(&node.id) {
            continue;
        }
        let Op::Composite { name, version: 1, attrs } = &node.op else { continue };
        let rep = try_match(node.id, name.as_str(), attrs, claimed);
        record_admitted(rep, admit, claimed, &mut out);
    }
    out
}

struct BoundaryBuilder {
    anchor: NodeId,
    operands: Vec<SlotShape>,
    results: Vec<SlotShape>,
    attrs: Vec<(String, AttrVal)>,
    replaced_nodes: Vec<NodeId>,
    saved_bytes: u64,
    saved_launches: u32,
    changed: bool,
}

impl BoundaryBuilder {
    fn new(graph: &Graph, anchor: NodeId, orig_attrs: &[(String, AttrVal)]) -> Self {
        let node = graph.node(anchor);
        Self {
            anchor,
            operands: graph.bound_slots(&node.operands),
            results: graph.bound_slots(&node.results),
            attrs: orig_attrs.to_vec(),
            replaced_nodes: vec![anchor],
            saved_bytes: 0,
            saved_launches: 0,
            changed: false,
        }
    }

    fn finish(mut self, index: &GraphIndex, target: NvidiaTargetFacts, composite_name: &str) -> Option<Replacement> {
        if !self.changed {
            return None;
        }
        self.replaced_nodes
            .sort_by_key(|nid| index.topo_pos.get(nid).copied().unwrap_or(usize::MAX));
        self.replaced_nodes.dedup();
        let saved_seconds = saved_kernel_dram_seconds(target, self.saved_bytes, self.saved_launches);
        Some(Replacement {
            anchor: self.anchor,
            replaced_nodes: self.replaced_nodes,
            composite_name: composite_name.to_owned(),
            attrs: self.attrs,
            operands: self.operands,
            results: self.results,
            estimated_saved_seconds: saved_seconds,
            model_flops: 0.0,
            hardware_flops: 0.0,
        })
    }
}

/// Runs producer-side cross-template boundary fusions BEFORE `product_fusion` so narrowed
/// attention/recurrence/conv outputs reach downstream output projections (`W_o`) cleanly and
/// preserve full hardware TMA:
/// 1. `rime.attention` (forward BSHD + query_norm + gate + narrow `output_dtype`, backward BSHD
///    including gated backward, delta narrow-`O` widening cast strip + BSHD),
/// 2. `rime.attention_decode_merge` output gate + trailing narrow cast absorption,
/// 3. `rime.recurrence_step_staged` chained gated RMSNorm + trailing narrow cast,
/// 4. `rime.recurrence_chunk_o` (`results[0]`) and `rime.recurrence_chunk_bwd_dq_dh` (`results[2]`)
///    trailing narrow cast (`wide=true` -> `wide=false`),
/// 5. `rime.depthwise_conv1d_fwd` chained bias + SiLU + trailing narrow cast.
pub fn fuse_producer_boundaries(
    graph: &Graph, index: &GraphIndex, target: NvidiaTargetFacts,
    admit: &dyn Fn(&Replacement) -> bool, claimed: &mut HashSet<NodeId>,
) -> Vec<Replacement> {
    run_composite_boundary_pass(graph, admit, claimed, |node_id, name, attrs, claimed| match name {
        "rime.attention" => try_fuse_attention_boundary(graph, index, target, claimed, node_id, attrs),
        "rime.attention_decode_merge" => {
            try_fuse_decode_merge(graph, index, target, claimed, node_id, attrs)
        }
        "rime.recurrence_step_staged" => {
            try_fuse_recurrence_step_staged(graph, index, target, claimed, node_id, attrs)
        }
        "rime.recurrence_chunk_o" => try_fuse_recurrence_trailing_cast(
            graph, index, target, claimed, node_id, attrs, "rime.recurrence_chunk_o", 0,
        ),
        "rime.recurrence_chunk_bwd_dq_dh" => try_fuse_recurrence_trailing_cast(
            graph, index, target, claimed, node_id, attrs, "rime.recurrence_chunk_bwd_dq_dh", 2,
        ),
        "rime.depthwise_conv1d_fwd" => {
            try_fuse_depthwise_conv1d_fwd(graph, index, target, claimed, node_id, attrs)
        }
        _ => None,
    })
}

/// Runs GEMM/Dot boundary fusions that should claim `Op::Dot` / `rime.gemm` / `rime.grouped_gmm`
/// before generic elementwise `product_fusion`:
/// - `Op::Dot` / `rime.gemm` / `rime.grouped_gmm` + explicit or raw packed SwiGLU (+ optional
///   narrowing cast or `rime.block_quantize`),
/// - Split `A @ W_gate` + `A @ W_up` -> explicit `rime.swiglu(layout="apart")` or raw
///   `silu(gate) * up` (+ optional narrowing cast or `rime.block_quantize`) into one
///   `b_parts=2, epilogue="swiglu"` `rime.gemm` / `rime.grouped_gmm`,
/// - `Op::Dot` / `rime.gemm` / `rime.grouped_gmm` + `rime.block_quantize` (`mxfp8` / `nvfp4`).
pub fn fuse_product_boundaries(
    graph: &Graph, index: &GraphIndex, target: NvidiaTargetFacts, options: &RewriteOptions,
    admit: &dyn Fn(&Replacement) -> bool, claimed: &mut HashSet<NodeId>,
) -> Vec<Replacement> {
    let mut out = Vec::new();
    for node in &graph.nodes {
        if claimed.contains(&node.id) {
            continue;
        }
        if let Op::Composite { name, version: 1, attrs } = &node.op
            && name == "rime.swiglu"
        {
            let rep = try_fuse_apart_gemm_swiglu_and_quant(
                graph, index, target, options, claimed, node.id, attrs, None, None,
            )
            .and_then(|f| f.gate_and_finish(graph, target, options));
            record_admitted(rep, admit, claimed, &mut out);
            continue;
        }
        if options.recognize_patterns && matches!(node.op, Op::Binary(BinaryOp::Mul)) {
            let rep = try_fuse_raw_swiglu_gemm_and_quant(
                graph, index, target, options, claimed, node.id, None, None,
            )
            .and_then(|f| f.gate_and_finish(graph, target, options));
            record_admitted(rep, admit, claimed, &mut out);
            continue;
        }
        if let Some(mm) = match_plain_product(graph, node.id) {
            let rep = try_fuse_gemm_swiglu_and_quant(
                graph, index, target, options, claimed, node.id, &mm, None,
            )
            .and_then(|f| f.gate_and_finish(graph, target, options));
            record_admitted(rep, admit, claimed, &mut out);
        } else if let Op::Composite { name, version: 1, attrs } = &node.op
            && name == "rime.gemm"
        {
            let rep = try_fuse_prologued_gemm_quant(
                graph, index, target, options, claimed, node.id, attrs,
            );
            record_admitted(rep, admit, claimed, &mut out);
        }
    }
    out
}

/// Runs post-product cross-template boundary fusions on remaining unclaimed composites:
/// 1. Packed `rime.swiglu` -> `rime.block_quantize(fused_gated_swiglu=true)`,
/// 2. Private elementwise prologue (with optional `prologue_sides`) -> `rime.block_quantize(prologue=...)`.
pub fn fuse_post_boundaries(
    graph: &Graph, index: &GraphIndex, target: NvidiaTargetFacts, options: &RewriteOptions,
    admit: &dyn Fn(&Replacement) -> bool, claimed: &mut HashSet<NodeId>,
) -> Vec<Replacement> {
    run_composite_boundary_pass(graph, admit, claimed, |node_id, name, attrs, claimed| match name {
        "rime.gemm" | "rime.grouped_gmm" | "rime.row_norm_bwd" | "rime.gated_read"
        | "rime.mhc_collapsed_norm" => {
            retain_outputs(graph, index, claimed, node_id, name, attrs)?.finish(index, target, name)
        }
        "rime.block_quantize" => {
            try_fuse_swiglu_into_block_quantize(graph, index, target, options, claimed, node_id, attrs)
                .or_else(|| try_fuse_block_quantize_prologue(graph, index, target, options, claimed, node_id, attrs))
        }
        _ => None,
    })
}

/// A private, single-writer source adjoint. The result at `slot` is
/// rounded to its storage type before summing with `prior`. Slots are
/// ABI indices, independent of machine word size and source count.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceSum {
    pub slot: usize,
    pub prior: ValueId,
    pub result: ValueId,
    pub absorbed: Vec<NodeId>,
}

/// Recover private residual additions for any set of source slots. The
/// previous adjoint is a read, never an alias promise or an atomic update.
pub fn source_sums(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    producer: NodeId,
    slots: std::ops::Range<usize>,
) -> Vec<SourceSum> {
    let node = graph.node(producer);
    let mut roots: HashSet<_> = node.operands.iter()
        .map(|&v| storage_root_of(graph, index, v)).collect();
    let mut pairs = Vec::new();
    for (slot, &value) in node.results.iter().enumerate().filter(|(i, _)| slots.contains(i)) {
        let (read, mut path) = walk_view_chain(graph, index, claimed, value, WalkDir::Forward);
        let &[id] = index.users_of(read) else { continue };
        let add = graph.node(id);
        let ([lhs, rhs], [result]) = (add.operands.as_slice(), add.results.as_slice()) else { continue };
        let prior = if *lhs == read { *rhs } else { *lhs };
        let shape = graph.value_shape(read);
        if !matches!(add.op, Op::Binary(BinaryOp::Add))
            || !matches!(shape.dtype, Dtype::Bf16 | Dtype::F16 | Dtype::F32)
            || claimed.contains(&id) || index.is_graph_output(read) || read == prior
            || graph.value_shape(prior) != shape || graph.value_shape(*result) != shape
            || !is_region_cycle_free(graph, index, &[producer], [prior])
        { continue; }
        // A different shape can still be an escaping alias of the same source.
        let Some(root) = private_storage_root(graph, index, prior, &HashSet::from([id])) else { continue };
        if !roots.insert(root) { continue; }
        path.push(id);
        pairs.push(SourceSum { slot, prior, result: *result, absorbed: path });
    }
    pairs
}

/// Gather dead aliases along with a dead output. No surviving consumer
/// may keep a reference to the removed producer slot.
fn unused_views(graph: &Graph, index: &GraphIndex, claimed: &HashSet<NodeId>, value: ValueId) -> Option<Vec<NodeId>> {
    let mut pending = vec![value];
    let mut aliases = Vec::new();
    while let Some(v) = pending.pop() {
        if index.is_graph_output(v) { return None; }
        for &id in index.users_of(v) {
            let view = graph.node(id);
            if claimed.contains(&id) || zero_copy_view_source(graph, view) != Some(v) { return None; }
            aliases.push(id);
            pending.extend(&view.results);
        }
    }
    Some(aliases)
}

/// Project both sides of the hook ABI in one operation. Inlining keeps
/// intermediate narrowing in the graph even when a sum follows a narrow
/// output. A checkpoint and its replay have separate graph values.
fn retain_outputs(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    id: NodeId,
    name: &str,
    attrs: &[(String, AttrVal)],
) -> Option<BoundaryBuilder> {
    if has_duplicate_attrs(attrs) || attr_bool(attrs, "scatter") == Some(true) { return None; }
    let program = HookProgram::parse(attr_str(attrs, "hook")?).ok()?;
    if program.sums_rows() { return None; }
    let product = matches!(name, "rime.gemm" | "rime.grouped_gmm");
    let node = graph.node(id);
    let start = node.results.len().checked_sub(program.outputs().len())?;
    if product && start != 0 { return None; }
    let mut trailing = usize::from(attr_bool(attrs, "first") == Some(true));
    for key in ["prologue_a", "prologue_b", "epilogue_hook"] {
        if let Some(s) = attr_str(attrs, key) && !s.is_empty() && s != "none" {
            trailing += HookProgram::parse(s).ok()?.sides().len();
        }
    }
    let side_end = node.operands.len().checked_sub(trailing)?;
    let side_start = side_end.checked_sub(program.sides().len())?;
    let mut rep = BoundaryBuilder::new(graph, id, attrs);
    let mut sides = rep.operands[side_start..side_end].to_vec();
    let mut builder = HookBuilder::with_lanes(&(0..program.lanes())
        .map(|i| program.lane_kind(i)).collect::<Vec<_>>()).ok()?;
    let lanes = (0..program.lanes()).map(|i| builder.lane(i))
        .collect::<Result<Vec<_>, _>>().ok()?;
    let remap = program.sides().iter()
        .map(|s| builder.declare(s.dtype, s.index).map(|i| (i, None)))
        .collect::<Result<Vec<_>, _>>().ok()?;
    let values = builder.inline_program(&program, &lanes, &remap).ok()?;
    let sums = source_sums(graph, index, claimed, id, start..node.results.len());
    let mut retained = Vec::new();
    let primary_alias = attr_bool(attrs, "accumulate") == Some(true)
        || attr_bool(attrs, "inplace") == Some(true) || find_attr(attrs, "inplace_side").is_some();
    for (i, (&value, output)) in values.iter().zip(program.outputs()).enumerate() {
        let slot = start + i;
        let original = node.results[slot];
        let shape = graph.value_shape(original);
        if shape.dtype.to_hook_dtype()? != output.dtype { return None; }
        if !(primary_alias && i == 0)
            && let Some(views) = unused_views(graph, index, claimed, original)
        {
            rep.replaced_nodes.extend(views);
            rep.changed = true;
            rep.saved_bytes += shape.byte_size()?;
            continue;
        }
        if product && retained.is_empty() && output.dtype != program.outputs()[0].dtype { return None; }
        let mut binding = rep.results[slot].clone();
        let mut emitted = value;
        if let Some(sum) = sums.iter().find(|s| s.slot == slot)
            && !(primary_alias && i == 0)
            && shape.rank() == 2
        {
            let side = builder.side(output.dtype, HookIndex::ELEMENT).ok()?;
            emitted = builder.binary(HookBinary::Add, value, side).ok()?;
            sides.push(SlotShape::bound(sum.prior, shape.dtype, shape.dims.clone()));
            binding.value = Some(sum.result);
            rep.replaced_nodes.extend(&sum.absorbed);
            rep.saved_bytes += 2 * shape.byte_size()?;
            rep.saved_launches += 1;
            rep.changed = true;
        }
        builder.output(emitted, output.dtype).ok()?;
        retained.push(binding);
    }
    if !rep.changed || retained.is_empty() { return None; }
    let mut bindings: Vec<_> = (0..sides.len()).collect();
    let projected = builder.finish_projected(&mut bindings).ok()?;
    if let Some(AttrVal::I64(side)) = find_attr(attrs, "inplace_side") {
        let ordinal = usize::try_from(*side).ok()?;
        let new = bindings.iter().position(|&i| i == ordinal)?;
        set_attr(&mut rep.attrs, "inplace_side", AttrVal::I64(i64::try_from(new).ok()?));
    }
    rep.operands.splice(side_start..side_end, bindings.iter().map(|&i| sides[i].clone()));
    rep.results.splice(start.., retained);
    set_attr(&mut rep.attrs, "hook", AttrVal::Str(projected.canonical()));
    is_region_cycle_free(graph, index, &rep.replaced_nodes, rep.operands.iter().filter_map(|s| s.value))
        .then_some(rep)
}

/// Parses row-kernel control attrs shared by `rime.swiglu` and `rime.row_norm_fwd`.
/// Returns `Ok(true)` if consumed, `Ok(false)` if unrecognized, or `Err(())` on wrong value type.
fn parse_common_row_attr(
    k: &str,
    v: &AttrVal,
    accurate: &mut bool,
    uses_pdl: &mut bool,
) -> Result<bool, ()> {
    match k {
        "accurate" => {
            let AttrVal::Bool(b) = v else { return Err(()) };
            *accurate = *b;
            Ok(true)
        }
        "uses_pdl" => {
            let AttrVal::Bool(b) = v else { return Err(()) };
            *uses_pdl = *b;
            Ok(true)
        }
        "threads_per_block" | "row_width_hint" => matches!(v, AttrVal::I64(_)).then_some(true).ok_or(()),
        _ => Ok(false),
    }
}

pub(crate) fn find_attr<'a>(attrs: &'a [(String, AttrVal)], key: &str) -> Option<&'a AttrVal> {
    attrs.iter().find_map(|(k, v)| (k == key).then_some(v))
}

pub(crate) fn attr_str<'a>(attrs: &'a [(String, AttrVal)], key: &str) -> Option<&'a str> {
    match find_attr(attrs, key)? {
        AttrVal::Str(s) => Some(s.as_str()),
        _ => None,
    }
}

pub(crate) fn attr_bool(attrs: &[(String, AttrVal)], key: &str) -> Option<bool> {
    match find_attr(attrs, key)? {
        AttrVal::Bool(b) => Some(*b),
        _ => None,
    }
}

fn is_empty_slices(v: &AttrVal) -> bool {
    matches!(v, AttrVal::I64List(xs) if xs.is_empty() || xs.as_slice() == [0])
}

/// Typed attribute parser for forward `rime.swiglu` (`packed` or `apart`, strict allow-list against `SWIGLU_ATTRS`).
/// Returns `(accurate, uses_pdl)`.
pub(crate) fn parse_fwd_swiglu_attrs(
    attrs: &[(String, AttrVal)],
    expected: SwigluMatchLayout,
) -> Option<(bool, bool)> {
    let mut layout_ok = false;
    let mut backward = false;
    let mut accurate = false;
    let mut uses_pdl = false;
    let want = match expected {
        SwigluMatchLayout::Packed => "packed",
        SwigluMatchLayout::Apart => "apart",
    };
    for (k, v) in attrs {
        match k.as_str() {
            "layout" => {
                let AttrVal::Str(s) = v else { return None };
                if s != want {
                    return None;
                }
                layout_ok = true;
            }
            "backward" => {
                let AttrVal::Bool(b) = v else { return None };
                backward = *b;
            }
            other => {
                if !parse_common_row_attr(other, v, &mut accurate, &mut uses_pdl).ok()? {
                    return None;
                }
            }
        }
    }
    if !layout_ok || backward {
        return None;
    }
    Some((accurate, uses_pdl))
}

struct PostGemmBqAttrs {
    format: &'static str,
    tiled_scales: bool,
    dynamic_tensor_scale: bool,
    tensor_scale: Option<f64>,
    accurate: bool,
    uses_pdl: bool,
}

/// Strict allow-list parser for `rime.block_quantize` eligible to fold into `rime.gemm`
/// (rebuilds attrs on `rime.gemm`, so any unrecognized or unsupported attr declines cleanly).
fn parse_post_gemm_bq_attrs(attrs: &[(String, AttrVal)]) -> Option<PostGemmBqAttrs> {
    let mut format: Option<&'static str> = None;
    let mut tiled_scales = false;
    let mut dynamic_tensor_scale = false;
    let mut tensor_scale: Option<f64> = None;
    let mut accurate = false;
    let mut uses_pdl = false;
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
                let AttrVal::Bool(b) = v else { return None };
                uses_pdl = *b;
            }
            "threads_per_block" => {
                let AttrVal::I64(_) = v else { return None };
            }
            "transpose" | "dual_orientation" | "tiled_scales_col" | "batched" | "has_live"
            | "fused_gated_swiglu" | "keep_activation" | "slice_planes" | "per_row_46_mae"
            | "ceil_pow2_scale" => {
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
        uses_pdl,
    })
}

/// Parsed strict allow-list attributes for a bare `rime.block_quantize` consumer eligible to
/// absorb an upstream prologue (`rms_split_fusion`, `boundary_fusion`) or packed SwiGLU.
pub(crate) struct ParsedBqAttrs {
    pub(crate) format: BlockQuantFormat,
    pub(crate) transpose: bool,
    pub(crate) batched: bool,
    pub(crate) has_live: bool,
    pub(crate) tiled_scales: bool,
    pub(crate) tiled_scales_col: bool,
    pub(crate) dynamic_tensor_scale: bool,
    pub(crate) accurate: bool,
    pub(crate) uses_pdl: bool,
    pub(crate) threads_per_block: u32,
    pub(crate) scale_group_blocks: u32,
    pub(crate) per_row_46_mae: bool,
    pub(crate) ceil_pow2_scale: bool,
    pub(crate) decoded_dtype: Option<ReductionIoDType>,
    pub(crate) kept_dtype: Option<ReductionIoDType>,
}

/// Shared strict allow-list parser for `rime.block_quantize` absorbing packed `rime.swiglu` or an
/// elementwise/RMSNorm prologue. Declines `rounded_to`, `dual_orientation`, `slices`, and already
/// fused `prologue`/`fused_gated_swiglu`/`keep_activation`/`input_parts != 1` configs.
pub(crate) fn parse_block_quantize_attrs(attrs: &[(String, AttrVal)]) -> Option<ParsedBqAttrs> {
    if crate::ir::has_duplicate_attrs(attrs) {
        return None;
    }
    let parse_io = |s: &str| match s {
        "bf16" => Some(ReductionIoDType::Bf16),
        "f16" => Some(ReductionIoDType::F16),
        "f32" => Some(ReductionIoDType::F32),
        _ => None,
    };
    let mut has_format = false;
    let mut parsed = ParsedBqAttrs {
        format: BlockQuantFormat::MxFp8,
        transpose: false,
        batched: false,
        has_live: false,
        tiled_scales: false,
        tiled_scales_col: false,
        dynamic_tensor_scale: false,
        accurate: false,
        uses_pdl: false,
        threads_per_block: 0,
        scale_group_blocks: 1,
        per_row_46_mae: false,
        ceil_pow2_scale: false,
        decoded_dtype: None,
        kept_dtype: None,
    };
    for (k, v) in attrs {
        match k.as_str() {
            "format" => {
                let AttrVal::Str(s) = v else { return None };
                parsed.format = match s.as_str() {
                    "mxfp8" => BlockQuantFormat::MxFp8,
                    "nvfp4" => BlockQuantFormat::NvFp4,
                    _ => return None,
                };
                has_format = true;
            }
            "decoded_dtype" => {
                let AttrVal::Str(s) = v else { return None };
                parsed.decoded_dtype = Some(parse_io(s)?);
            }
            "kept_dtype" => {
                let AttrVal::Str(s) = v else { return None };
                parsed.kept_dtype = Some(parse_io(s)?);
            }
            "tiled_scales" => {
                let AttrVal::Bool(b) = v else { return None };
                parsed.tiled_scales = *b;
            }
            "tiled_scales_col" => {
                let AttrVal::Bool(b) = v else { return None };
                parsed.tiled_scales_col = *b;
            }
            "dynamic_tensor_scale" => {
                let AttrVal::Bool(b) = v else { return None };
                parsed.dynamic_tensor_scale = *b;
            }
            "uses_pdl" => {
                let AttrVal::Bool(b) = v else { return None };
                parsed.uses_pdl = *b;
            }
            "batched" => {
                let AttrVal::Bool(b) = v else { return None };
                parsed.batched = *b;
            }
            "has_live" => {
                let AttrVal::Bool(b) = v else { return None };
                parsed.has_live = *b;
            }
            "transpose" => {
                let AttrVal::Bool(b) = v else { return None };
                parsed.transpose = *b;
            }
            "accurate" => {
                let AttrVal::Bool(b) = v else { return None };
                parsed.accurate = *b;
            }
            "tensor_scale" => {
                if !matches!(v, AttrVal::F64(_)) {
                    return None;
                }
            }
            "scale_group_blocks" => {
                let AttrVal::I64(x) = v else { return None };
                parsed.scale_group_blocks = u32::try_from(*x).ok()?;
            }
            "per_row_46_mae" => {
                let AttrVal::Bool(b) = v else { return None };
                parsed.per_row_46_mae = *b;
            }
            "ceil_pow2_scale" => {
                let AttrVal::Bool(b) = v else { return None };
                parsed.ceil_pow2_scale = *b;
            }
            "threads_per_block" => {
                let AttrVal::I64(x) = v else { return None };
                parsed.threads_per_block = u32::try_from(*x).ok()?;
            }
            "fused_gated_swiglu" | "dual_orientation" | "keep_activation" | "slice_planes" => {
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
    if parsed.per_row_46_mae
        && (parsed.format != BlockQuantFormat::NvFp4
            || parsed.transpose
            || parsed.batched
            || parsed.dynamic_tensor_scale
            || parsed.scale_group_blocks != 1
            || parsed.decoded_dtype.is_some())
    {
        return None;
    }
    if parsed.ceil_pow2_scale
        && (parsed.format != BlockQuantFormat::MxFp8
            || parsed.scale_group_blocks != 1
            || parsed.per_row_46_mae)
    {
        return None;
    }
    has_format.then_some(parsed)
}

/// Strict allow-list parser for `rime.gemm` / `rime.grouped_gmm` eligible to flip `b_layout`
/// (`schema.rs`: default `"nk"` -> `false`), returning `(b_kn, b_parts)`. Allows `b_parts` in
/// `{1, 2}` and coordinate-free elementwise `prologue_b` (without `prologue_b_packing`), while
/// declining any B-axis-dependent, scaled, or unknown attribute.
fn parse_gemm_transpose_attrs(attrs: &[(String, AttrVal)], grouped: bool) -> Option<(bool, u8)> {
    if crate::ir::has_duplicate_attrs(attrs) {
        return None;
    }
    let mut b_kn = DEFAULT_B_LAYOUT_KN;
    let mut b_parts = 1u8;
    let mut has_prologue_b = false;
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
                let AttrVal::I64(p) = v else { return None };
                b_parts = match *p {
                    1 => 1,
                    2 => 2,
                    _ => return None,
                };
            }
            "prologue_b" => {
                let AttrVal::Str(s) = v else { return None };
                let prog = HookProgram::parse(s).ok()?;
                if !crate::product_fusion::is_coordinate_free_elementwise(&prog) {
                    return None;
                }
                has_prologue_b = true;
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
            "requested_tile_m" | "requested_tile_n" | "requested_tile_k" | "requested_stages"
            | "inplace_side" => {
                let AttrVal::I64(_) = v else { return None };
            }
            "requested_splits" if !grouped => {
                let AttrVal::I64(_) = v else { return None };
            }
            "explicit" | "deterministic" if !grouped => {
                let AttrVal::Bool(_) = v else { return None };
            }
            "out_tensor_scale" if !grouped => {
                let AttrVal::F64(_) = v else { return None };
            }
            // Decline `prologue_b_packing`, `input_dtype`, and any unknown attr.
            _ => return None,
        }
    }
    if b_parts == 2 && has_prologue_b {
        return None;
    }
    Some((b_kn, b_parts))
}

#[derive(Clone, Copy)]
pub(crate) struct GatedRmsNormAttrs {
    pub(crate) gate_first: bool,
    pub(crate) norm_rounded: bool,
    pub(crate) gate_activation: &'static str,
    pub(crate) has_weight: bool,
    pub(crate) eps: f64,
    pub(crate) accurate: bool,
    pub(crate) uses_pdl: bool,
}

/// Strict allow-list parser for `rime.row_norm_fwd(kind="rmsnorm", ...)` (`ROW_NORM_ATTRS`).
/// When `want_gate` is false, requires `gate_form == "none"`; when true, requires one of the
/// four schema gate forms (`gate_first`, `gate_first_rounded`, `gate_after`, `gate_after_rounded`).
/// When `allow_unweighted` is false, requires `has_weight == true` (default `true`).
pub(crate) fn parse_rmsnorm_fwd_attrs(
    attrs: &[(String, AttrVal)],
    want_gate: bool,
    allow_unweighted: bool,
) -> Option<GatedRmsNormAttrs> {
    let mut kind_ok = false;
    let mut gate_form: Option<(bool, bool)> = None;
    let mut gate_activation: &'static str = "silu";
    let mut has_weight = true;
    let mut eps = 1e-6;
    let mut accurate = false;
    let mut uses_pdl = false;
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
                let AttrVal::Bool(b) = v else { return None };
                if !*b && !allow_unweighted {
                    return None;
                }
                has_weight = *b;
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
                if !parse_common_row_attr(other, v, &mut accurate, &mut uses_pdl).ok()? {
                    return None;
                }
            }
        }
    }
    if !kind_ok {
        return None;
    }
    let (gate_first, norm_rounded) = if want_gate { gate_form? } else { (false, false) };
    Some(GatedRmsNormAttrs {
        gate_first,
        norm_rounded,
        gate_activation,
        has_weight,
        eps,
        accurate,
        uses_pdl,
    })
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
            "output_dtype" if allow_gate && matches!(attr_str(attrs, "direction"), None | Some("forward" | "fwd")) => {
                if !matches!(v, AttrVal::Str(s) if matches!(s.as_str(), "f32" | "bf16" | "f16")) {
                    return false;
                }
            }
            "delta_form" if attr_str(attrs, "direction") == Some("delta") => {
                if !matches!(v, AttrVal::Str(s) if s == "output") {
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
            match_swiglu_grouped_gmm(graph, node_id, attrs)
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
    uses_pdl: bool,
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
            uses_pdl: parsed.uses_pdl,
            results,
        },
        views,
    ))
}

/// Synthetic `prologue_a` supplied by `rms_split_fusion` when fusing a split `rime.row_norm_fwd`
/// directly into a packed or split (`b_parts=2`) SwiGLU / block-quantized GEMM or grouped GMM.
pub(crate) struct NormPrologueA<'a> {
    pub(crate) capture: &'a PrologueCapture,
    pub(crate) accurate: bool,
}

/// Complete candidate produced by [`finalize_gemm_swiglu_and_quant`], carrying the exact plan
/// metadata needed to plan and quote the fused product against its unfused baseline (shared by
/// both `fuse_product_boundaries` and `rms_split_fusion`).
pub(crate) struct SwigluQuantFusion {
    pub(crate) replacement: Replacement,
    pub(crate) matmul_nodes: Vec<NodeId>,
    pub(crate) mm: DenseMatmul,
    pub(crate) bare_b_kns: [bool; 2],
    pub(crate) fused_b_kn: bool,
    pub(crate) b_parts: u8,
    pub(crate) swiglu_fused: bool,
    pub(crate) round_pre_act: bool,
    pub(crate) hook_program: Option<HookProgram>,
    pub(crate) output_dtype: GemmOutputDType,
    /// `accurate` flag for the baseline SwiGLU/quant launch without `prologue_a`.
    pub(crate) base_accurate: bool,
    /// `accurate` flag for the fused launch (`base_accurate || norm.accurate`).
    pub(crate) fused_accurate: bool,
    pub(crate) has_out_tensor_scale_buf: bool,
    pub(crate) tiled_scales: bool,
    pub(crate) deterministic: bool,
    /// Estimated time of standalone non-GEMM ops eliminated by this fusion (SwiGLU, block_quantize,
    /// and unwrapped non-escaping B transposes) — excludes the bare product(s) quoted separately.
    pub(crate) standalone_extra_seconds: f64,
}

impl SwigluQuantFusion {
    /// Plans and quotes this fused SwiGLU/quant product schedule with optional `prologue_a` and
    /// `accurate` flag. Returns `None` if planning or pricing errors, or `Some(None)` if the
    /// schedule has no CM02 quote.
    pub(crate) fn plan_and_quote_fused(
        &self,
        target: NvidiaTargetFacts,
        prologue_a: Option<Read<'_>>,
        accurate: bool,
    ) -> Option<Option<f64>> {
        let epilogue = if self.swiglu_fused { GemmEpilogue::SwigluPacked } else { GemmEpilogue::Plain };
        let req = self.mm.plan_request(
            self.output_dtype, epilogue, self.b_parts, self.tiled_scales, accurate,
        )?;
        let hooks = Hooks { epilogue: self.hook_program.as_ref(), a: prologue_a, b: None };
        let launch_opts = GemmLaunchOptions {
            b_kn: self.fused_b_kn,
            b_parts: self.b_parts,
            epilogue_scales: GemmEpilogueScales {
                has_out_tensor_scale_buf: self.has_out_tensor_scale_buf,
                ..GemmEpilogueScales::default()
            },
            input_tiled_scales: false,
            round_pre_act: self.round_pre_act,
            first: self.mm.grouped_extras.first_val.is_some(),
            shared_matrix: self.mm.grouped_extras.shared_matrix,
            scatter: false,
            deterministic: self.deterministic,
            routed_prologue_a: false,
        };
        let (planned, mode) = plan_gemm_launch(target, req, launch_opts, hooks)?;
        gemm_product_seconds_mode(
            &req, planned.launch_plan.as_ref()?, &target, self.fused_b_kn, hooks,
            launch_opts.epilogue_scales, mode,
        )
        .ok()
    }

    /// Quotes the bare unfused product launch(es) replaced by this candidate.
    fn quote_bare_products(
        &self,
        graph: &Graph,
        target: NvidiaTargetFacts,
        options: &RewriteOptions,
    ) -> Option<f64> {
        let bare_out_dtype = wire_to_gemm_out_dtype(graph.value_shape(self.mm.out_val).dtype)?;
        let bare_acc = options.accurate || self.mm.controls.accurate;
        let bare_req = self.mm.plan_request(bare_out_dtype, GemmEpilogue::Plain, 1, false, bare_acc)?;
        let first = self.mm.grouped_extras.first_val.is_some();
        let shared_matrix = self.mm.grouped_extras.shared_matrix;
        let quote_one = |b_kn: bool| -> Option<f64> {
            let opts = GemmLaunchOptions {
                first,
                shared_matrix,
                deterministic: self.deterministic,
                ..GemmLaunchOptions::plain(b_kn)
            };
            let (planned, mode) = plan_gemm_launch(target, bare_req, opts, Hooks::default())?;
            gemm_product_seconds_mode(
                &bare_req, planned.launch_plan.as_ref()?, &target, b_kn, Hooks::default(),
                GemmEpilogueScales::default(), mode,
            )
            .ok()?
        };
        if self.b_parts == 2 {
            let first = quote_one(self.bare_b_kns[0])?;
            let second = if self.bare_b_kns[1] == self.bare_b_kns[0] {
                first
            } else {
                quote_one(self.bare_b_kns[1])?
            };
            Some(first + second)
        } else {
            quote_one(self.bare_b_kns[0])
        }
    }

    /// Estimated total seconds of the unfused baseline (bare product(s) plus eliminated standalone
    /// SwiGLU, block_quantize, and unwrapped B-transpose ops).
    pub(crate) fn unfused_baseline_seconds(
        &self,
        graph: &Graph,
        target: NvidiaTargetFacts,
        options: &RewriteOptions,
    ) -> Option<f64> {
        Some(self.quote_bare_products(graph, target, options)? + self.standalone_extra_seconds)
    }

    /// Baseline seconds without `prologue_a` for `rms_split_fusion`: when `options.use_cost_gate`
    /// is enabled, `boundary_fusion` only claims the SwiGLU/quant launch if it beats the unfused
    /// baseline, so the competing baseline is `min(boundary_fused, unfused)`.
    pub(crate) fn cost_gated_baseline_seconds(
        &self,
        graph: &Graph,
        target: NvidiaTargetFacts,
        options: &RewriteOptions,
    ) -> Option<Option<f64>> {
        let boundary = self.plan_and_quote_fused(target, None, self.base_accurate);
        if !options.use_cost_gate {
            return boundary;
        }
        let unfused = self.unfused_baseline_seconds(graph, target, options)?;
        Some(Some(boundary.flatten().map_or(unfused, |b| b.min(unfused))))
    }

    /// Applies the CM02 baseline-vs-candidate cost gate when `options.use_cost_gate` is enabled,
    /// rejecting candidates whose emitted fused schedule is slower than the bare product(s) plus
    /// eliminated standalone ops before any node is claimed.
    pub(crate) fn gate_and_finish(
        mut self,
        graph: &Graph,
        target: NvidiaTargetFacts,
        options: &RewriteOptions,
    ) -> Option<Replacement> {
        if !options.use_cost_gate {
            return Some(self.replacement);
        }
        let fused_s = self.plan_and_quote_fused(target, None, self.base_accurate)??;
        let unfused_s = self.unfused_baseline_seconds(graph, target, options)?;
        let saved_s = unfused_s - fused_s;
        if saved_s <= 0.0 {
            return None;
        }
        self.replacement.estimated_saved_seconds = saved_s;
        Some(self.replacement)
    }
}

#[allow(clippy::too_many_arguments)]
fn finalize_gemm_swiglu_and_quant(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
    anchor_id: NodeId,
    mm_adj: &DenseMatmul,
    matmul_nodes: Vec<NodeId>,
    b_parts: &[ValueId],
    sfb_parts: &[ValueId],
    bare_b_kns: [bool; 2],
    b_kn: bool,
    swiglu_fused: bool,
    swiglu_accurate: bool,
    swiglu_uses_pdl: bool,
    hook_program: Option<HookProgram>,
    post_val: ValueId,
    post_cols: u64,
    mut replaced_nodes: Vec<NodeId>,
    mut saved_bytes: u64,
    mut saved_launches: u32,
    quant_match: Option<(MatchedBlockQuant, Vec<NodeId>)>,
    b_transposes: &[Option<(NodeId, u64)>],
    prologue_a: Option<NormPrologueA<'_>>,
) -> Option<SwigluQuantFusion> {
    let extras = mm_adj.grouped_extras;
    if prologue_a.is_some() && extras.scale_mode != GemmScaleMode::None {
        return None;
    }
    let mut mm_fused = mm_adj.clone();
    let a_val = prologue_a.as_ref().map_or(mm_fused.a_val, |p| p.capture.root_val);
    let a_rows = mm_fused.a_rows(graph);
    let mut operands = vec![
        SlotShape::bound(a_val, graph.value_shape(a_val).dtype, vec![a_rows, mm_fused.k]),
    ];
    for &bv in b_parts {
        operands.push(graph.bound_slot(bv));
    }
    if let Some((offsets_val, g)) = mm_fused.grouped {
        operands.push(SlotShape::bound(
            offsets_val,
            graph.value_shape(offsets_val).dtype,
            vec![u64::from(g) + 1],
        ));
    }
    for &sfb in sfb_parts {
        operands.push(graph.bound_slot(sfb));
    }
    if let Some(gv) = extras.gather_val {
        operands.push(graph.bound_slot(gv));
    }

    let post_bytes = graph.value_shape(post_val).byte_size().unwrap_or(0);
    let mut standalone_bytes = 0u64;
    let mut standalone_launches = 0u32;
    if swiglu_fused {
        let pre_bytes = graph.value_shape(mm_fused.out_val).byte_size().unwrap_or(0);
        standalone_bytes = standalone_bytes
            .saturating_add(pre_bytes.saturating_mul(b_parts.len() as u64))
            .saturating_add(post_bytes);
        standalone_launches += 1;
    }
    let mut quant_accurate = false;
    let mut quant_uses_pdl = false;
    let mut has_out_tensor_scale_buf = false;
    let mut tiled_scales = false;
    let (results, output_dtype_str, output_dtype, extra_quant_attrs) =
        if let Some((bq, bq_views)) = quant_match {
            replaced_nodes.extend(&bq_views);
            replaced_nodes.push(bq.node_id);
            saved_bytes = saved_bytes.saturating_add(post_bytes.saturating_mul(2));
            saved_launches += 1;
            let quant_out_bytes: u64 = bq
                .results
                .iter()
                .filter_map(|r| r.value)
                .map(|v| graph.value_shape(v).byte_size().unwrap_or(0))
                .sum();
            standalone_bytes = standalone_bytes
                .saturating_add(post_bytes)
                .saturating_add(quant_out_bytes);
            standalone_launches += 1;
            quant_accurate = bq.accurate;
            quant_uses_pdl = bq.uses_pdl;
            tiled_scales = bq.tiled_scales;
            let mut q_attrs = Vec::new();
            if bq.tiled_scales {
                q_attrs.push(("tiled_scales".to_owned(), AttrVal::Bool(true)));
            }
            if let Some(sc_val) = bq.scale_operand {
                let sc_sh = graph.value_shape(sc_val);
                operands.push(SlotShape::bound(sc_val, sc_sh.dtype, sc_sh.dims.clone()));
                has_out_tensor_scale_buf = true;
                q_attrs.push(("has_out_tensor_scale_buf".to_owned(), AttrVal::Bool(true)));
            } else if let Some(ts) = bq.tensor_scale {
                q_attrs.push(("out_tensor_scale".to_owned(), AttrVal::F64(ts)));
            }
            let out_dt = match bq.format {
                "mxfp8" => GemmOutputDType::MxFp8,
                "nvfp4" => GemmOutputDType::NvFp4,
                _ => return None,
            };
            (bq.results, Some(bq.format), out_dt, q_attrs)
        } else {
            let sh = graph.value_shape(post_val);
            let out_dt = wire_to_gemm_out_dtype(sh.dtype)?;
            (
                vec![SlotShape::bound(post_val, sh.dtype, vec![mm_fused.m, post_cols])],
                None,
                out_dt,
                Vec::new(),
            )
        };

    if let Some(pro_a) = &prologue_a {
        operands.extend(pro_a.capture.hook.sides.iter().cloned());
    }
    if let Some(fv) = extras.first_val {
        operands.push(graph.bound_slot(fv));
    }

    // Include each unwrapped B transpose only when it has no surviving external user.
    for &(tid, tbytes) in b_transposes.iter().flatten() {
        let mut cand_set: HashSet<NodeId> = replaced_nodes.iter().copied().collect();
        cand_set.insert(tid);
        let tv = graph.node(tid).results[0];
        if !index.escapes(tv, &cand_set) && !replaced_nodes.contains(&tid) {
            replaced_nodes.push(tid);
            saved_bytes = saved_bytes.saturating_add(tbytes.saturating_mul(2));
            saved_launches += 1;
            standalone_bytes = standalone_bytes.saturating_add(tbytes.saturating_mul(2));
            standalone_launches += 1;
        }
    }
    replaced_nodes.sort_by_key(|nid| index.topo_pos.get(nid).copied().unwrap_or(usize::MAX));
    replaced_nodes.dedup();

    mm_fused.controls.uses_pdl |= swiglu_uses_pdl || quant_uses_pdl;
    let base_accurate = options.accurate
        || mm_fused.controls.accurate
        || swiglu_accurate
        || quant_accurate;
    let fused_accurate = base_accurate || prologue_a.as_ref().is_some_and(|p| p.accurate);
    let mut attrs = vec![
        ("b_layout".to_owned(), AttrVal::Str(if b_kn { "kn" } else { "nk" }.to_owned())),
        ("accurate".to_owned(), AttrVal::Bool(fused_accurate)),
    ];
    if b_parts.len() == 2 {
        attrs.push(("b_parts".to_owned(), AttrVal::I64(2)));
    }
    let effective_det = mm_fused.grouped.is_none()
        && (options.deterministic || mm_fused.controls.deterministic);
    mm_fused.controls.deterministic = effective_det;
    extras.push_attrs(&mut attrs);
    mm_fused.controls.push_attrs(&mut attrs, mm_fused.grouped.is_some());
    let mut round_pre_act = false;
    if swiglu_fused {
        attrs.push(("epilogue".to_owned(), AttrVal::Str("swiglu".to_owned())));
        if let Some(hook_prog) = &hook_program {
            attrs.push(("hook".to_owned(), AttrVal::Str(hook_prog.canonical())));
        } else if output_dtype_str.is_none()
            && matches!(graph.value_shape(mm_fused.out_val).dtype, Dtype::Bf16 | Dtype::F16)
        {
            // `stage4_gemm.rs:427`: `round_pre_act` applies only to f32/bf16/f16 outputs (not block-quant
            // `mxfp8`/`nvfp4` outputs, which quantize directly from the epilogue's f32 registers).
            round_pre_act = true;
            attrs.push(("round_pre_act".to_owned(), AttrVal::Bool(true)));
        }
    }
    if let Some(pro_a) = &prologue_a {
        attrs.push(("prologue_a".to_owned(), AttrVal::Str(pro_a.capture.hook.program.canonical())));
    }
    if let Some(out_dt) = output_dtype_str {
        attrs.push(("output_dtype".to_owned(), AttrVal::Str(out_dt.to_owned())));
    }
    attrs.extend(extra_quant_attrs);

    let saved_seconds = saved_kernel_dram_seconds(target, saved_bytes, saved_launches);
    let standalone_extra_seconds = saved_kernel_dram_seconds(target, standalone_bytes, standalone_launches);
    let composite_name = if mm_fused.grouped.is_some() { "rime.grouped_gmm" } else { "rime.gemm" }.to_owned();
    let replacement = Replacement {
        anchor: anchor_id,
        replaced_nodes,
        composite_name,
        attrs,
        operands,
        results,
        estimated_saved_seconds: saved_seconds,
        model_flops: 0.0,
        hardware_flops: 0.0,
    };
    Some(SwigluQuantFusion {
        replacement,
        matmul_nodes,
        mm: mm_fused,
        bare_b_kns,
        fused_b_kn: b_kn,
        b_parts: b_parts.len() as u8,
        swiglu_fused,
        round_pre_act,
        hook_program,
        output_dtype,
        base_accurate,
        fused_accurate,
        has_out_tensor_scale_buf,
        tiled_scales,
        deterministic: effective_det,
        standalone_extra_seconds,
    })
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
    prologue_a: Option<NormPrologueA<'_>>,
) -> Option<SwigluQuantFusion> {
    let mm_adj = mm.clone();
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
    let mut swiglu_uses_pdl = false;
    let mut post_val = mm_adj.out_val;
    let mut post_cols = mm_adj.n;
    let mut replaced_nodes = vec![anchor_id];
    let mut saved_bytes = 0u64;
    let mut saved_launches = 0u32;

    if let Op::Composite { name, version: 1, attrs } = &graph.node(next_id).op
        && name == "rime.swiglu"
        && graph.node(next_id).operands.as_slice() == [after_dot]
        && graph.node(next_id).results.len() == 1
        && let Some((sw_acc, sw_pdl)) = parse_fwd_swiglu_attrs(attrs, SwigluMatchLayout::Packed)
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
            swiglu_uses_pdl = sw_pdl;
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

    // Also absorb a private/shared weight transpose on unscaled B (`[K, N] <-> [N, K]` or `[G, K, N] <-> [G, N, K]`).
    let (b_val, b_kn, b_transpose_node, b_transpose_bytes) =
        unwrap_unscaled_gemm_b_transpose(graph, index, claimed, &mm_adj);
    let sfb_parts: Vec<ValueId> = mm_adj.grouped_extras.sfb_val.into_iter().collect();
    finalize_gemm_swiglu_and_quant(
        graph, index, target, options, anchor_id, &mm_adj, vec![anchor_id],
        &[b_val], &sfb_parts, [mm_adj.b_kn, mm_adj.b_kn], b_kn, swiglu_id.is_some(), swiglu_accurate, swiglu_uses_pdl, None,
        post_val, post_cols, replaced_nodes, saved_bytes, saved_launches,
        quant_match, &[b_transpose_node.map(|tid| (tid, b_transpose_bytes))], prologue_a,
    )
}

/// Absorbs a trailing `rime.block_quantize` (`mxfp8` / `nvfp4`) into an existing plain-epilogue
/// `rime.gemm` that already carries `prologue_a` and/or `prologue_b`, preserving existing prologue
/// attributes and ordering any dynamic `out_tscale_buf` strictly before the prologue sides.
#[allow(clippy::too_many_arguments)]
fn try_fuse_prologued_gemm_quant(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
    claimed: &HashSet<NodeId>,
    node_id: NodeId,
    attrs: &[(String, AttrVal)],
) -> Option<Replacement> {
    if has_duplicate_attrs(attrs) {
        return None;
    }
    let node = graph.node(node_id);
    if node.operands.len() < 2 || node.results.len() != 1 {
        return None;
    }
    let out_val = node.results[0];
    let out_sh = graph.value_shape(out_val);
    if out_sh.dtype != Dtype::F32 || out_sh.dims.len() != 2 {
        return None;
    }
    let (m, n) = (out_sh.dims[0], out_sh.dims[1]);

    let mut b_kn = DEFAULT_B_LAYOUT_KN;
    let mut controls = GemmControls::default();
    let mut common = ExistingCommonAttrs::new();
    for (k, v) in attrs {
        if controls.parse_attr(k.as_str(), v, true, true)?
            || common.parse_attr(k.as_str(), v, false, true)?
        {
            continue;
        }
        match k.as_str() {
            "b_layout" => {
                let AttrVal::Str(s) = v else { return None };
                b_kn = parse_b_layout_str(s)?;
            }
            "epilogue" => {
                if !matches!(v, AttrVal::Str(s) if s == "plain" || s == "none") {
                    return None;
                }
            }
            "gather_mode" => {
                if !matches!(v, AttrVal::Str(s) if s == "none") {
                    return None;
                }
            }
            "b_parts" => {
                if *v != AttrVal::I64(1) {
                    return None;
                }
            }
            _ => return None,
        }
    }
    if (common.prologue_a.is_none() && common.prologue_b.is_none())
        || common.scale_mode != GemmScaleMode::None
        || common.explicit_input_dtype.is_some()
        || common.tiled_scales_attr
        || matches!(common.explicit_output_dtype, Some(dt) if dt != GemmOutputDType::F32)
    {
        return None;
    }
    let expected_sides = common.prologue_a.as_ref().map_or(0, |p| p.sides().len())
        + common.prologue_b.as_ref().map_or(0, |p| p.sides().len());
    if node.operands.len() != 2 + expected_sides {
        return None;
    }

    let a_sh = graph.value_shape(node.operands[0]);
    let b_sh = graph.value_shape(node.operands[1]);
    if a_sh.dims.len() != 2 || b_sh.dims.len() != 2 || a_sh.dims[0] != m {
        return None;
    }
    let k = a_sh.dims[1];
    let (read_a, read_b, mma_dtype) =
        resolve_existing_prologues_and_dtype(common, a_sh.dtype, b_sh.dtype)?;
    let b_ok = match &read_b {
        Some((rime_ptx::codegen::gemm::hooked::Stored::Packed(pk), _)) => {
            let group = u64::from(pk.group);
            let words = u64::from(pk.words);
            !b_kn
                && group > 0
                && k.is_multiple_of(group)
                && (k / group).checked_mul(words) == Some(b_sh.dims[1])
                && b_sh.dims[0] == n
        }
        _ => {
            if b_kn {
                b_sh.dims[0] == k && b_sh.dims[1] == n
            } else {
                b_sh.dims[0] == n && b_sh.dims[1] == k
            }
        }
    };
    if !b_ok {
        return None;
    }
    let (_, hooks) = owned_prologue_reads(&read_a, &read_b);

    let (bq, bq_views) = match_post_gemm_block_quantize(graph, index, claimed, out_val, m, n, false)?;
    let out_dt = match bq.format {
        "mxfp8" => GemmOutputDType::MxFp8,
        "nvfp4" => GemmOutputDType::NvFp4,
        _ => return None,
    };
    let post_bytes = out_sh.byte_size().unwrap_or(0);
    let quant_out_bytes: u64 = bq
        .results
        .iter()
        .filter_map(|r| r.value)
        .map(|v| graph.value_shape(v).byte_size().unwrap_or(0))
        .sum();
    let standalone_bq_s = saved_kernel_dram_seconds(target, post_bytes.saturating_add(quant_out_bytes), 1);
    let base_acc = options.accurate || controls.accurate;
    let fused_acc = base_acc || bq.accurate;
    let det = options.deterministic || controls.deterministic;

    let req_splits = controls.requested_splits;
    let dims = [u32::try_from(m).ok()?, u32::try_from(n).ok()?, u32::try_from(k).ok()?, 1];
    let base_opts = GemmLaunchOptions {
        deterministic: det,
        ..GemmLaunchOptions::plain(b_kn)
    };
    let mut fused_controls = controls;
    fused_controls.uses_pdl |= bq.uses_pdl;
    let fused_req = fused_controls.build_request(
        GemmKernelKind::Dense,
        mma_dtype,
        out_dt,
        GemmEpilogue::Plain,
        GemmScaleMode::None,
        GemmGatherMode::None,
        dims,
        false,
        bq.tiled_scales,
        fused_acc,
        req_splits,
    );
    let fused_opts = GemmLaunchOptions {
        epilogue_scales: GemmEpilogueScales {
            has_out_tensor_scale_buf: bq.scale_operand.is_some(),
            ..GemmEpilogueScales::default()
        },
        ..base_opts
    };
    let (fused_plan, fused_mode) = plan_gemm_launch(target, fused_req, fused_opts, hooks)?;

    let mut saved_s = saved_kernel_dram_seconds(target, post_bytes.saturating_mul(2), 1);
    if options.use_cost_gate {
        let base_req = controls.build_request(
            GemmKernelKind::Dense,
            mma_dtype,
            GemmOutputDType::F32,
            GemmEpilogue::Plain,
            GemmScaleMode::None,
            GemmGatherMode::None,
            dims,
            false,
            false,
            base_acc,
            req_splits,
        );
        let (base_plan, base_mode) = plan_gemm_launch(target, base_req, base_opts, hooks)?;
        let base_s = gemm_product_seconds_mode(
            &base_req, base_plan.launch_plan.as_ref()?, &target, b_kn, hooks, base_opts.epilogue_scales, base_mode,
        )
        .ok()??;
        let fused_s = gemm_product_seconds_mode(
            &fused_req, fused_plan.launch_plan.as_ref()?, &target, b_kn, hooks, fused_opts.epilogue_scales, fused_mode,
        )
        .ok()??;
        saved_s = (base_s + standalone_bq_s) - fused_s;
        if saved_s <= 0.0 {
            return None;
        }
    }

    let mut operands: Vec<SlotShape> = Vec::with_capacity(node.operands.len() + usize::from(bq.scale_operand.is_some()));
    operands.push(graph.bound_slot(node.operands[0]));
    operands.push(graph.bound_slot(node.operands[1]));
    if let Some(sc_val) = bq.scale_operand {
        operands.push(graph.bound_slot(sc_val));
    }
    for &side in &node.operands[2..] {
        operands.push(graph.bound_slot(side));
    }

    let mut new_attrs = attrs.to_vec();
    set_attr(&mut new_attrs, "output_dtype", AttrVal::Str(bq.format.to_owned()));
    set_attr(&mut new_attrs, "accurate", AttrVal::Bool(fused_acc));
    if controls.uses_pdl || bq.uses_pdl {
        set_attr(&mut new_attrs, "uses_pdl", AttrVal::Bool(true));
    }
    if det {
        set_attr(&mut new_attrs, "deterministic", AttrVal::Bool(true));
    }
    if bq.tiled_scales {
        set_attr(&mut new_attrs, "tiled_scales", AttrVal::Bool(true));
    }
    if bq.scale_operand.is_some() {
        set_attr(&mut new_attrs, "has_out_tensor_scale_buf", AttrVal::Bool(true));
    } else if let Some(ts) = bq.tensor_scale {
        set_attr(&mut new_attrs, "out_tensor_scale", AttrVal::F64(ts));
    }

    let mut replaced_nodes = vec![node_id];
    replaced_nodes.extend(&bq_views);
    replaced_nodes.push(bq.node_id);
    replaced_nodes.sort_by_key(|nid| index.topo_pos.get(nid).copied().unwrap_or(usize::MAX));
    replaced_nodes.dedup();

    Some(Replacement {
        anchor: node_id,
        replaced_nodes,
        composite_name: "rime.gemm".to_owned(),
        attrs: new_attrs,
        operands,
        results: bq.results,
        estimated_saved_seconds: saved_s,
        model_flops: 0.0,
        hardware_flops: 0.0,
    })
}

struct ApartSwigluCandidate {
    anchor: NodeId,
    gate_in: ValueId,
    up_in: ValueId,
    out_val: ValueId,
    swiglu_nodes: Vec<NodeId>,
    accurate: bool,
    uses_pdl: bool,
    raw: bool,
}

fn swiglu_output_dtype_ok(dot_out_dt: Dtype, out_dt: Dtype, allow_f32_narrow: bool) -> bool {
    matches!(dot_out_dt, Dtype::F32 | Dtype::Bf16 | Dtype::F16)
        && (out_dt == dot_out_dt
            || (allow_f32_narrow
                && dot_out_dt == Dtype::F32
                && matches!(out_dt, Dtype::Bf16 | Dtype::F16)))
}

fn internal_results_contained(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    replaced_nodes: &[NodeId],
    out_val: ValueId,
) -> bool {
    let rep_set: HashSet<NodeId> = replaced_nodes.iter().copied().collect();
    replaced_nodes.iter().all(|&nid| {
        !claimed.contains(&nid)
            && graph
                .node(nid)
                .results
                .iter()
                .all(|&r| r == out_val || !index.escapes(r, &rep_set))
    })
}

/// Compiles a raw gated SwiGLU HLO subgraph into a 2-lane `hooks::Program` (`lane 0 = gate`,
/// `lane 1 = up`) so GEMM/GMM epilogue fusion rounds strictly where the HLO does (never inserting
/// `round_pre_act`'s extra intermediate `silu(gate)` rounding).
#[allow(clippy::too_many_arguments)]
fn compile_raw_swiglu_hook(
    graph: &Graph,
    index: &GraphIndex,
    rows: u64,
    cols: u64,
    lane_seeds: [ValueId; 2],
    extra_views: &[&[NodeId]],
    swiglu_nodes: &[NodeId],
    out_val: ValueId,
) -> Option<HookProgram> {
    let mut hook_nodes: Vec<NodeId> = Vec::with_capacity(
        swiglu_nodes.len() + extra_views.iter().map(|vs| vs.len()).sum::<usize>(),
    );
    for vs in extra_views {
        hook_nodes.extend_from_slice(vs);
    }
    hook_nodes.extend_from_slice(swiglu_nodes);
    hook_nodes.sort_by_key(|nid| index.topo_pos.get(nid).copied().unwrap_or(usize::MAX));
    hook_nodes.dedup();
    let grid = TileGrid::from_2d(rows, cols);
    let compiled = compile_hook_subgraph(
        graph,
        index,
        &grid,
        &lane_seeds,
        &hook_nodes,
        &[out_val],
        true,
    )?;
    (compiled.sides.is_empty() && compiled.outputs.len() == 1).then_some(compiled.program)
}

fn step_views_and_optional_f32_upcast(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    v: ValueId,
) -> ValueId {
    let (v, _) = walk_view_chain(graph, index, claimed, v, WalkDir::Forward);
    let v = if matches!(graph.value_shape(v).dtype, Dtype::Bf16 | Dtype::F16)
        && !index.is_graph_output(v)
        && let &[cid] = index.users_of(v)
        && !claimed.contains(&cid)
        && matches!(graph.node(cid).op, Op::Convert)
        && let Some(&dst) = graph.node(cid).results.first()
        && graph.value_shape(dst).dtype == Dtype::F32
    {
        dst
    } else {
        v
    };
    walk_view_chain(graph, index, claimed, v, WalkDir::Forward).0
}

/// Checks if a `Matmul` consumer of a split `rime.row_norm_fwd` pairs with another matmul consumer
/// of the same norm via explicit `rime.swiglu(apart)` or raw `silu(gate) * up` (+ optional
/// `rime.block_quantize`), emitting one `b_parts=2, epilogue="swiglu", prologue_a=...` candidate.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_fuse_norm_apart_swiglu(
    graph: &Graph, index: &GraphIndex, target: NvidiaTargetFacts, options: &RewriteOptions,
    claimed: &HashSet<NodeId>, allowed_matmuls: &HashSet<NodeId>, mm: &DenseMatmul,
    prologue_a: NormPrologueA<'_>,
) -> Option<SwigluQuantFusion> {
    let fed = step_views_and_optional_f32_upcast(graph, index, claimed, mm.out_val);
    if index.is_graph_output(fed) {
        return None;
    }
    let &[uid] = index.users_of(fed) else { return None };
    if claimed.contains(&uid) {
        return None;
    }
    match &graph.node(uid).op {
        Op::Composite { name, version: 1, attrs } if name == "rime.swiglu" => {
            try_fuse_apart_gemm_swiglu_and_quant(
                graph, index, target, options, claimed, uid, attrs,
                Some(allowed_matmuls), Some(prologue_a),
            )
        }
        Op::Binary(BinaryOp::Mul) if options.recognize_patterns => {
            try_fuse_raw_swiglu_gemm_and_quant(
                graph, index, target, options, claimed, uid,
                Some(allowed_matmuls), Some(prologue_a),
            )
            .filter(|f| f.b_parts == 2)
        }
        _ => None,
    }
}

/// Checks if a single `Matmul` consumer of a split `rime.row_norm_fwd` feeds packed `rime.swiglu`,
/// raw half-slice SwiGLU, or `rime.block_quantize`, fusing `prologue_a` + SwiGLU/quant together.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_fuse_norm_packed_swiglu_or_quant(
    graph: &Graph, index: &GraphIndex, target: NvidiaTargetFacts, options: &RewriteOptions,
    claimed: &HashSet<NodeId>, mm_node: NodeId, mm: &DenseMatmul,
    prologue_a: NormPrologueA<'_>,
) -> Option<SwigluQuantFusion> {
    if let Some(f) = try_fuse_gemm_swiglu_and_quant(
        graph, index, target, options, claimed, mm_node, mm,
        Some(NormPrologueA { capture: prologue_a.capture, accurate: prologue_a.accurate }),
    ) {
        return Some(f);
    }
    if !options.recognize_patterns {
        return None;
    }
    let (after_dot, _) = walk_view_chain(graph, index, claimed, mm.out_val, WalkDir::Forward);
    if index.is_graph_output(after_dot) {
        return None;
    }
    let &[s0, s1] = index.users_of(after_dot) else { return None };
    if claimed.contains(&s0)
        || claimed.contains(&s1)
        || !matches!(graph.node(s0).op, Op::Slice { .. })
        || !matches!(graph.node(s1).op, Op::Slice { .. })
    {
        return None;
    }
    for sid in [s0, s1] {
        let fed = step_views_and_optional_f32_upcast(graph, index, claimed, graph.node(sid).results[0]);
        if index.is_graph_output(fed) {
            continue;
        }
        if let &[mul_id] = index.users_of(fed)
            && !claimed.contains(&mul_id)
            && matches!(graph.node(mul_id).op, Op::Binary(BinaryOp::Mul))
            && let Some(raw) = crate::recognize::match_raw_swiglu(graph, index, claimed, mul_id)
            && let Some((packed_val, h0, h1)) = crate::recognize::match_packed_halves(
                graph, index, claimed, raw.gate_val, raw.up_val,
            )
            && let Some(f) = try_fuse_packed_raw_swiglu_gemm(
                graph, index, target, options, claimed, &raw, packed_val, h0, h1,
                Some(NormPrologueA { capture: prologue_a.capture, accurate: prologue_a.accurate }),
            )
            && f.matmul_nodes == [mm_node]
        {
            return Some(f);
        }
    }
    None
}

/// Fuses two split gate/up matmuls (`A @ W_gate` and `A @ W_up`) feeding `rime.swiglu(layout="apart")`
/// (plus optional dense FP32 `rime.block_quantize`) into one `b_parts=2, epilogue="swiglu"`
/// `rime.gemm` or `rime.grouped_gmm` launch, reading `A` once instead of twice.
#[allow(clippy::too_many_arguments)]
fn try_fuse_apart_gemm_swiglu_and_quant(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
    claimed: &HashSet<NodeId>,
    swiglu_id: NodeId,
    sw_attrs: &[(String, AttrVal)],
    allowed_matmuls: Option<&HashSet<NodeId>>,
    prologue_a: Option<NormPrologueA<'_>>,
) -> Option<SwigluQuantFusion> {
    let (sw_acc, sw_pdl) = parse_fwd_swiglu_attrs(sw_attrs, SwigluMatchLayout::Apart)?;
    let sw_node = graph.node(swiglu_id);
    if sw_node.operands.len() != 2 || sw_node.results.len() != 1 {
        return None;
    }
    try_fuse_apart_gemm_swiglu_candidate(
        graph,
        index,
        target,
        options,
        claimed,
        ApartSwigluCandidate {
            anchor: swiglu_id,
            gate_in: sw_node.operands[0],
            up_in: sw_node.operands[1],
            out_val: sw_node.results[0],
            swiglu_nodes: vec![swiglu_id],
            accurate: sw_acc,
            uses_pdl: sw_pdl,
            raw: false,
        },
        allowed_matmuls,
        prologue_a,
    )
}

/// Matches raw `silu(gate) * up` (+ optional `f32 -> bf16|f16` narrowing downcast) feeding off
/// either a single packed matmul (`Slice(0..N)`, `Slice(N..2N)`) or two split gate/up matmuls
/// (`A @ W_gate`, `A @ W_up`) into one hooked 2-lane `epilogue="swiglu"` `rime.gemm` or
/// `rime.grouped_gmm`.
#[allow(clippy::too_many_arguments)]
fn try_fuse_raw_swiglu_gemm_and_quant(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
    claimed: &HashSet<NodeId>,
    mul_id: NodeId,
    allowed_matmuls: Option<&HashSet<NodeId>>,
    prologue_a: Option<NormPrologueA<'_>>,
) -> Option<SwigluQuantFusion> {
    let raw = crate::recognize::match_raw_swiglu(graph, index, claimed, mul_id)?;
    if let Some((packed_val, s0, s1)) =
        crate::recognize::match_packed_halves(graph, index, claimed, raw.gate_val, raw.up_val)
    {
        return try_fuse_packed_raw_swiglu_gemm(
            graph, index, target, options, claimed, &raw, packed_val, s0, s1, prologue_a,
        );
    }
    try_fuse_apart_gemm_swiglu_candidate(
        graph,
        index,
        target,
        options,
        claimed,
        ApartSwigluCandidate {
            anchor: raw.anchor,
            gate_in: raw.gate_val,
            up_in: raw.up_val,
            out_val: raw.out_val,
            swiglu_nodes: raw.nodes,
            accurate: options.accurate,
            uses_pdl: false,
            raw: true,
        },
        allowed_matmuls,
        prologue_a,
    )
}

#[allow(clippy::too_many_arguments)]
fn try_fuse_packed_raw_swiglu_gemm(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
    claimed: &HashSet<NodeId>,
    raw: &crate::recognize::RawSwiglu,
    packed_val: ValueId,
    s0: NodeId,
    s1: NodeId,
    prologue_a: Option<NormPrologueA<'_>>,
) -> Option<SwigluQuantFusion> {
    let (dot_out, dot_views) = walk_view_chain(graph, index, claimed, packed_val, WalkDir::Backward);
    let (dot_id, _) = index.producer_of(dot_out)?;
    if claimed.contains(&dot_id) {
        return None;
    }
    let mm_adj = match_plain_product(graph, dot_id)?;
    if !mm_adj.n.is_multiple_of(2) || graph.value_shape(packed_val).dims.last() != Some(&mm_adj.n) {
        return None;
    }
    let dot_out_dt = graph.value_shape(mm_adj.out_val).dtype;
    let sw_sh = graph.value_shape(raw.out_val);
    let post_cols = mm_adj.n / 2;
    if !swiglu_output_dtype_ok(dot_out_dt, sw_sh.dtype, true)
        || sw_sh.dims.last() != Some(&post_cols)
        || sw_sh.num_elements() != mm_adj.m.checked_mul(post_cols)
    {
        return None;
    }

    let mut replaced_nodes = vec![dot_id, s0, s1];
    replaced_nodes.extend(&dot_views);
    replaced_nodes.extend(&raw.nodes);
    if !internal_results_contained(graph, index, claimed, &replaced_nodes, raw.out_val) {
        return None;
    }

    let hook_prog = compile_raw_swiglu_hook(
        graph,
        index,
        mm_adj.m,
        post_cols,
        [graph.node(s0).results[0], graph.node(s1).results[0]],
        &[],
        &raw.nodes,
        raw.out_val,
    )?;

    let quant_match = if sw_sh.dtype == Dtype::F32 {
        match_post_gemm_block_quantize(
            graph,
            index,
            claimed,
            raw.out_val,
            mm_adj.m,
            post_cols,
            mm_adj.grouped.is_some(),
        )
    } else {
        None
    };
    let inter_bytes = graph.value_shape(mm_adj.out_val).byte_size().unwrap_or(0);
    let (b_val, b_kn, b_transpose_node, b_transpose_bytes) =
        unwrap_unscaled_gemm_b_transpose(graph, index, claimed, &mm_adj);
    let sfb_parts: Vec<ValueId> = mm_adj.grouped_extras.sfb_val.into_iter().collect();
    finalize_gemm_swiglu_and_quant(
        graph, index, target, options, raw.anchor, &mm_adj, vec![dot_id],
        &[b_val], &sfb_parts, [mm_adj.b_kn, mm_adj.b_kn], b_kn, true, options.accurate, false, Some(hook_prog),
        raw.out_val, post_cols, replaced_nodes, inter_bytes.saturating_mul(2), 1,
        quant_match, &[b_transpose_node.map(|tid| (tid, b_transpose_bytes))], prologue_a,
    )
}

#[allow(clippy::too_many_arguments)]
fn try_fuse_apart_gemm_swiglu_candidate(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
    claimed: &HashSet<NodeId>,
    cand: ApartSwigluCandidate,
    allowed_matmuls: Option<&HashSet<NodeId>>,
    prologue_a: Option<NormPrologueA<'_>>,
) -> Option<SwigluQuantFusion> {
    let (gate_dot_out, gate_views) = walk_view_chain(graph, index, claimed, cand.gate_in, WalkDir::Backward);
    let (up_dot_out, up_views) = walk_view_chain(graph, index, claimed, cand.up_in, WalkDir::Backward);
    let (dot_gate, _) = index.producer_of(gate_dot_out)?;
    let (dot_up, _) = index.producer_of(up_dot_out)?;
    if dot_gate == dot_up || claimed.contains(&dot_gate) || claimed.contains(&dot_up) {
        return None;
    }
    if let Some(allowed) = allowed_matmuls
        && (!allowed.contains(&dot_gate) || !allowed.contains(&dot_up))
    {
        return None;
    }
    if index.reaches_any(graph, &[dot_gate], &HashSet::from([dot_up]))
        || index.reaches_any(graph, &[dot_up], &HashSet::from([dot_gate]))
    {
        return None;
    }
    let mm_gate = match_plain_product(graph, dot_gate)?;
    let mm_up = match_plain_product(graph, dot_up)?;
    let same_a = match (&prologue_a, allowed_matmuls) {
        (Some(_), Some(_)) => true,
        (None, _) => mm_gate.a_val == mm_up.a_val,
        (Some(_), None) => return None,
    };
    if !same_a
        || mm_gate.grouped != mm_up.grouped
        || mm_gate.grouped_extras.scale_mode != mm_up.grouped_extras.scale_mode
        || mm_gate.grouped_extras.gather_mode != mm_up.grouped_extras.gather_mode
        || mm_gate.grouped_extras.gather_val != mm_up.grouped_extras.gather_val
        || mm_gate.grouped_extras.first_val != mm_up.grouped_extras.first_val
        || mm_gate.m != mm_up.m
        || mm_gate.n != mm_up.n
        || mm_gate.k != mm_up.k
        || mm_gate.mma_dtype != mm_up.mma_dtype
        || mm_gate.controls != mm_up.controls
    {
        return None;
    }
    let dot_out_dt = graph.value_shape(mm_gate.out_val).dtype;
    if graph.value_shape(mm_up.out_val).dtype != dot_out_dt {
        return None;
    }
    let sw_res = cand.out_val;
    let sw_sh = graph.value_shape(sw_res);
    if !swiglu_output_dtype_ok(dot_out_dt, sw_sh.dtype, cand.raw)
        || sw_sh.dims.last() != Some(&mm_gate.n)
        || sw_sh.num_elements() != mm_gate.m.checked_mul(mm_gate.n)
    {
        return None;
    }

    let mut replaced_nodes = vec![dot_gate, dot_up];
    replaced_nodes.extend(&cand.swiglu_nodes);
    replaced_nodes.extend(&gate_views);
    replaced_nodes.extend(&up_views);
    if !internal_results_contained(graph, index, claimed, &replaced_nodes, sw_res) {
        return None;
    }

    let hook_program = if cand.raw {
        Some(compile_raw_swiglu_hook(
            graph,
            index,
            mm_gate.m,
            mm_gate.n,
            [mm_gate.out_val, mm_up.out_val],
            &[&gate_views, &up_views],
            &cand.swiglu_nodes,
            sw_res,
        )?)
    } else {
        None
    };

    let grouped = mm_gate.grouped.is_some();
    let is_weight_only = mm_gate.grouped_extras.scale_mode.is_weight_only();
    let sfb_parts: Vec<ValueId> = if is_weight_only {
        let sg = mm_gate.grouped_extras.sfb_val?;
        let su = mm_up.grouped_extras.sfb_val?;
        if graph.value_shape(sg) != graph.value_shape(su) {
            return None;
        }
        vec![sg, su]
    } else {
        Vec::new()
    };
    let (bg_u, bg_kn_u, bg_tr, bg_bytes) =
        unwrap_unscaled_gemm_b_transpose(graph, index, claimed, &mm_gate);
    let (bu_u, bu_kn_u, bu_tr, bu_bytes) =
        unwrap_unscaled_gemm_b_transpose(graph, index, claimed, &mm_up);
    let (b_gate, b_up, b_kn, tr_g, tr_u) = if bg_kn_u == bu_kn_u {
        (bg_u, bu_u, bg_kn_u, bg_tr.map(|t| (t, bg_bytes)), bu_tr.map(|t| (t, bu_bytes)))
    } else if mm_gate.b_kn == bu_kn_u {
        (mm_gate.b_val, bu_u, bu_kn_u, None, bu_tr.map(|t| (t, bu_bytes)))
    } else if bg_kn_u == mm_up.b_kn {
        (bg_u, mm_up.b_val, bg_kn_u, bg_tr.map(|t| (t, bg_bytes)), None)
    } else if mm_gate.b_kn == mm_up.b_kn {
        (mm_gate.b_val, mm_up.b_val, mm_gate.b_kn, None, None)
    } else {
        return None;
    };
    let bg_sh = graph.value_shape(b_gate);
    let bu_sh = graph.value_shape(b_up);
    if bg_sh.dtype != bu_sh.dtype || bg_sh.dims != bu_sh.dims {
        return None;
    }

    let quant_match = if sw_sh.dtype == Dtype::F32 {
        match_post_gemm_block_quantize(graph, index, claimed, sw_res, mm_gate.m, mm_gate.n, grouped)
    } else {
        None
    };

    // Merging 2 matmuls + SwiGLU eliminates reading A a second time, writing+reading both pre-act
    // matrices, and 2 kernel launches.
    let a_bytes = mm_gate
        .m
        .saturating_mul(mm_gate.k)
        .saturating_mul(graph.value_shape(mm_gate.a_val).dtype.byte_width() as u64);
    let pre_bytes = graph.value_shape(mm_gate.out_val).byte_size().unwrap_or(0);
    let saved_bytes = a_bytes.saturating_add(pre_bytes.saturating_mul(4));
    finalize_gemm_swiglu_and_quant(
        graph, index, target, options, cand.anchor, &mm_gate, vec![dot_gate, dot_up],
        &[b_gate, b_up], &sfb_parts, [mm_gate.b_kn, mm_up.b_kn], b_kn, true, cand.accurate, cand.uses_pdl, hook_program,
        sw_res, mm_gate.n, replaced_nodes, saved_bytes, 2,
        quant_match, &[tr_g, tr_u], prologue_a,
    )
}

fn unwrap_unscaled_gemm_b_transpose(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    mm: &DenseMatmul,
) -> (ValueId, bool, Option<NodeId>, u64) {
    if mm.grouped_extras.scale_mode == GemmScaleMode::None {
        unwrap_gemm_b_transpose(graph, index, claimed, mm.b_val, mm.b_kn, mm.grouped.is_some())
    } else {
        (mm.b_val, mm.b_kn, None, 0)
    }
}

/// Checks if `b_val` is produced by a pure 2D `[1, 0]` or grouped 3D `[0, 2, 1]` `Op::Transpose`,
/// returning `(new_b_val, flipped_b_kn, Some(transpose_node), byte_size)`.
pub(crate) fn unwrap_gemm_b_transpose(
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

pub(crate) type TransposeGroupCommitFn<'a> =
    dyn Fn(&[(NodeId, ValueId, ValueId)], &[(NodeId, ValueId, ValueId)], &[Replacement]) -> bool + 'a;

/// Flips `"b_layout"` to `new_b_kn`, rechecks epilogue `inplace_side` uniqueness, and rejects the
/// rewrite (`None`) if any native `accumulate`/`inplace` accumulator operand would alias another
/// operand (such as `gemm(A, transpose(W), W)` becoming `gemm(A, W, W)` and overwriting `W`).
fn flip_gemm_b_layout_attrs(
    orig_attrs: &[(String, AttrVal)],
    new_b_kn: bool,
    operands: &[SlotShape],
) -> Option<Vec<(String, AttrVal)>> {
    let hook_sides = |key: &str| {
        orig_attrs
            .iter()
            .find_map(|(k, v)| match (k.as_str(), v) {
                (name, AttrVal::Str(text)) if name == key => {
                    HookProgram::parse(text).ok().map(|p| p.sides().len())
                }
                _ => None,
            })
            .unwrap_or(0)
    };
    let flag = |key: &str| orig_attrs.iter().any(|(k, v)| k == key && *v == AttrVal::Bool(true));
    let ep_sides = hook_sides("hook");
    let trailing = hook_sides("prologue_a")
        + hook_sides("prologue_b")
        + usize::from(flag("first"))
        + usize::from(flag("scatter"));
    if flag("accumulate") || flag("inplace") {
        let acc_idx = operands.len().checked_sub(1 + ep_sides + trailing)?;
        let acc_val = operands[acc_idx].value?;
        if operands.iter().filter(|s| s.value == Some(acc_val)).count() != 1 {
            return None;
        }
    }
    let mut attrs = orig_attrs.to_vec();
    set_attr(
        &mut attrs,
        "b_layout",
        AttrVal::Str(if new_b_kn { "kn" } else { "nk" }.to_owned()),
    );
    crate::product_fusion::retain_unique_inplace_side(
        &mut attrs,
        operands,
        ep_sides,
        trailing,
        true,
    );
    Some(attrs)
}

#[derive(Clone, Copy)]
enum TransposeReader {
    Committed(usize),
    Unclaimed(NodeId),
}

fn lift_transpose_reader(
    graph: &Graph,
    replacements: &[Replacement],
    reader: TransposeReader,
) -> Option<Replacement> {
    match reader {
        TransposeReader::Committed(ri) => Some(replacements[ri].clone()),
        TransposeReader::Unclaimed(uid) => {
            let node = graph.node(uid);
            let Op::Composite { name, version: 1, attrs } = &node.op else {
                return None;
            };
            Some(Replacement::new(
                uid,
                vec![uid],
                name.clone(),
                attrs.clone(),
                graph.bound_slots(&node.operands),
                graph.bound_slots(&node.results),
                0.0,
            ))
        }
    }
}

/// Validates and rewrites B-weight operand slots (`b_pairs`: `(old_t, new_w)` per part) on a
/// normalized `rime.gemm` / `rime.grouped_gmm` replacement, flipping `"b_layout"`, rechecking
/// native accumulator & `inplace_side` aliasing, and gating through `admit`.
#[allow(clippy::too_many_arguments)]
fn rewrite_gemm_b_slots(
    graph: &Graph,
    index: &GraphIndex,
    mut rep: Replacement,
    expected_name: &str,
    grouped: bool,
    b_pairs: &[(ValueId, ValueId)],
    extra_replaced: &[NodeId],
    saved_seconds: f64,
    admit: &dyn Fn(&Replacement) -> bool,
) -> Option<Replacement> {
    if rep.composite_name != expected_name {
        return None;
    }
    let (b_kn, b_parts) = parse_gemm_transpose_attrs(&rep.attrs, grouped)?;
    let n_parts = usize::from(b_parts);
    if b_pairs.len() != n_parts || rep.operands.len() < 1 + n_parts {
        return None;
    }
    if (0..n_parts).any(|k| rep.operands[1 + k].value != Some(b_pairs[k].0))
        || rep.operands.iter().enumerate().any(|(i, s)| {
            !(1..=n_parts).contains(&i)
                && s.value.is_some_and(|v| b_pairs.iter().any(|&(old, _)| old == v))
        })
    {
        return None;
    }
    for (k, &(_, new_w)) in b_pairs.iter().enumerate() {
        rep.operands[1 + k] = graph.bound_slot(new_w);
    }
    rep.attrs = flip_gemm_b_layout_attrs(&rep.attrs, !b_kn, &rep.operands)?;
    if !extra_replaced.is_empty() {
        rep.replaced_nodes.extend_from_slice(extra_replaced);
        rep.replaced_nodes
            .sort_by_key(|nid| index.topo_pos.get(nid).copied().unwrap_or(usize::MAX));
        rep.replaced_nodes.dedup();
    }
    rep.estimated_saved_seconds += saved_seconds;
    admit(&rep).then_some(rep)
}

/// Unwraps single- and multi-consumer weight `Op::Transpose` ops across both already-committed
/// `rime.gemm` / `rime.grouped_gmm` `Replacement`s and remaining unclaimed composites (including
/// `b_parts=2` pairs and coordinate-free `prologue_b` weights), committing each transpose group
/// atomically through `commit_group` only when every live reader of the transpose is rewritten.
pub(crate) fn fuse_gemm_weight_transposes(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    admit: &dyn Fn(&Replacement) -> bool,
    commit_group: &TransposeGroupCommitFn<'_>,
    claimed: &mut HashSet<NodeId>,
    replacements: &mut Vec<Replacement>,
) {
    // Pass 1: `b_parts == 2` composites (committed or unclaimed) reading two DISTINCT private
    // transposes `(b0, b1)`. Shared `b0 == b1` and all single-part transposes run in Pass 2.
    let dual_readers: Vec<TransposeReader> = (0..replacements.len())
        .map(TransposeReader::Committed)
        .chain(
            graph
                .nodes
                .iter()
                .filter(|n| !claimed.contains(&n.id))
                .map(|n| TransposeReader::Unclaimed(n.id)),
        )
        .collect();
    for reader in dual_readers {
        if let TransposeReader::Unclaimed(uid) = reader
            && claimed.contains(&uid)
        {
            continue;
        }
        let Some(rep) = lift_transpose_reader(graph, replacements, reader) else {
            continue;
        };
        let grouped = match rep.composite_name.as_str() {
            "rime.gemm" => false,
            "rime.grouped_gmm" => true,
            _ => continue,
        };
        let Some((b_kn, 2)) = parse_gemm_transpose_attrs(&rep.attrs, grouped) else {
            continue;
        };
        if rep.operands.len() < 3 {
            continue;
        }
        let (Some(b0), Some(b1)) = (rep.operands[1].value, rep.operands[2].value) else {
            continue;
        };
        if b0 == b1 {
            continue;
        }
        let (w0, _, Some(tid0), bytes0) =
            unwrap_gemm_b_transpose(graph, index, claimed, b0, b_kn, grouped)
        else {
            continue;
        };
        let (w1, _, Some(tid1), bytes1) =
            unwrap_gemm_b_transpose(graph, index, claimed, b1, b_kn, grouped)
        else {
            continue;
        };
        let sole_nid = match reader {
            TransposeReader::Unclaimed(uid) => Some(uid),
            TransposeReader::Committed(_) => None,
        };
        let sole_ri = match reader {
            TransposeReader::Committed(ri) => Some(ri),
            TransposeReader::Unclaimed(_) => None,
        };
        let sole_live = |t_val: ValueId| -> bool {
            !index.is_graph_output(t_val)
                && !index
                    .users_of(t_val)
                    .iter()
                    .any(|&u| !claimed.contains(&u) && Some(u) != sole_nid)
                && !replacements.iter().enumerate().any(|(ri, r)| {
                    Some(ri) != sole_ri && r.operands.iter().any(|s| s.value == Some(t_val))
                })
        };
        if w0 == b1 || w1 == b0 || !sole_live(b0) || !sole_live(b1) {
            continue;
        }
        let extra_replaced: &[NodeId] = match reader {
            TransposeReader::Unclaimed(_) => &[tid0, tid1],
            TransposeReader::Committed(_) => &[],
        };
        let expected_name = rep.composite_name.clone();
        let saved_seconds =
            saved_kernel_dram_seconds(target, bytes0.saturating_add(bytes1).saturating_mul(2), 2);
        let Some(cand) = rewrite_gemm_b_slots(
            graph,
            index,
            rep,
            &expected_name,
            grouped,
            &[(b0, w0), (b1, w1)],
            extra_replaced,
            saved_seconds,
            admit,
        ) else {
            continue;
        };
        let erased = [(tid0, b0, w0), (tid1, b1, w1)];
        match reader {
            TransposeReader::Committed(ri) => {
                let rebinds = [(cand.anchor, b0, w0), (cand.anchor, b1, w1)];
                if commit_group(&erased, &rebinds, &[]) {
                    claimed.insert(tid0);
                    claimed.insert(tid1);
                    replacements[ri] = cand;
                }
            }
            TransposeReader::Unclaimed(_) => {
                if commit_group(&erased, &[], std::slice::from_ref(&cand)) {
                    claimed.extend(cand.replaced_nodes.iter().copied());
                    replacements.push(cand);
                }
            }
        }
    }

    // Pass 2: All single- and multi-consumer `Op::Transpose` nodes feeding `rime.gemm` /
    // `rime.grouped_gmm` composites (both already-committed replacements and unclaimed nodes).
    for tr_node in &graph.nodes {
        let tid = tr_node.id;
        if claimed.contains(&tid) {
            continue;
        }
        let Op::Transpose { perm } = &tr_node.op else {
            continue;
        };
        if tr_node.operands.len() != 1 || tr_node.results.len() != 1 {
            continue;
        }
        let grouped_tr = match perm.as_slice() {
            [1, 0] => false,
            [0, 2, 1] => true,
            _ => continue,
        };
        let expected_name = if grouped_tr { "rime.grouped_gmm" } else { "rime.gemm" };
        let t_val = tr_node.results[0];
        let w_val = tr_node.operands[0];
        if index.is_graph_output(t_val) {
            continue;
        }

        let mut readers: Vec<TransposeReader> = replacements
            .iter()
            .enumerate()
            .filter_map(|(ri, rep)| {
                rep.operands
                    .iter()
                    .any(|s| s.value == Some(t_val))
                    .then_some(TransposeReader::Committed(ri))
            })
            .collect();
        let mut unclaimed_nids: Vec<NodeId> = index
            .users_of(t_val)
            .iter()
            .copied()
            .filter(|uid| !claimed.contains(uid))
            .collect();
        unclaimed_nids.sort_by_key(|nid| index.topo_pos.get(nid).copied().unwrap_or(usize::MAX));
        unclaimed_nids.dedup();
        let single_unclaimed = readers.is_empty() && unclaimed_nids.len() == 1;
        readers.extend(unclaimed_nids.into_iter().map(TransposeReader::Unclaimed));
        if readers.is_empty() {
            continue;
        }

        let bytes = graph.value_shape(t_val).byte_size().unwrap_or(0);
        let saved_seconds = saved_kernel_dram_seconds(target, bytes.saturating_mul(2), 1);
        let mut existing_updates: Vec<(usize, Replacement)> = Vec::new();
        let mut new_reps: Vec<Replacement> = Vec::new();
        let mut rebinds: Vec<(NodeId, ValueId, ValueId)> = Vec::new();
        let mut all_ok = true;

        for (idx, reader) in readers.into_iter().enumerate() {
            let Some(rep) = lift_transpose_reader(graph, replacements, reader) else {
                all_ok = false;
                break;
            };
            let Some((_, b_parts)) = parse_gemm_transpose_attrs(&rep.attrs, grouped_tr) else {
                all_ok = false;
                break;
            };
            let pairs: &[(ValueId, ValueId)] = if b_parts == 2 {
                &[(t_val, w_val), (t_val, w_val)]
            } else {
                &[(t_val, w_val)]
            };
            let extra_replaced: &[NodeId] = if single_unclaimed { &[tid] } else { &[] };
            let credit = if idx == 0 { saved_seconds } else { 0.0 };
            let Some(cand) = rewrite_gemm_b_slots(
                graph,
                index,
                rep,
                expected_name,
                grouped_tr,
                pairs,
                extra_replaced,
                credit,
                admit,
            ) else {
                all_ok = false;
                break;
            };
            match reader {
                TransposeReader::Committed(ri) => {
                    rebinds.push((cand.anchor, t_val, w_val));
                    existing_updates.push((ri, cand));
                }
                TransposeReader::Unclaimed(_) => new_reps.push(cand),
            }
        }
        if !all_ok {
            continue;
        }

        let erased = [(tid, t_val, w_val)];
        if commit_group(&erased, &rebinds, &new_reps) {
            claimed.insert(tid);
            for (ri, updated) in existing_updates {
                replacements[ri] = updated;
            }
            for rep in new_reps {
                claimed.extend(rep.replaced_nodes.iter().copied());
                replacements.push(rep);
            }
        }
    }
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

/// Strips optional per-head `[..., 1] -> [..., Dv]` broadcasts on an FP32 value.
fn strip_per_head_bcasts(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    mut cur: ValueId,
) -> (ValueId, Vec<NodeId>) {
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
            && dims.len() == cur_dims.len()
            && dims.iter().enumerate().all(|(i, &d)| d == i)
            && src_dims[..src_dims.len() - 1] == cur_dims[..cur_dims.len() - 1]
            && src_dims.last() == Some(&1);
        if !same_prefix {
            break;
        }
        bcast_tail.push(bid);
        cur = src;
    }
    (cur, bcast_tail)
}

/// Matches exact FP32 gate activation `act(g) [* scale]` in `sigmoid`, `silu`, `softplus`, or
/// `softplus2` (`log2(1 + 2^x)`), preserving the exact `O * (act(G) * scale)` multiply order of
/// `attention/surface.rs` & `attention/decode.rs`.
fn match_gate_activation(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    val: ValueId,
) -> Option<(&'static str, ValueId, Option<f64>, Vec<NodeId>)> {
    if graph.value_shape(val).dtype != Dtype::F32 {
        return None;
    }
    let (mut cur, mut bcast_outer) = strip_per_head_bcasts(graph, index, claimed, val);
    let mut output_scale = None;
    let mut scale_node = None;
    let mut bcast_inner = Vec::new();

    // Optional scalar `output_scale` multiplying `act(g)` directly before multiplying `O`.
    if let Some((mid, _)) = index.producer_of(cur)
        && !claimed.contains(&mid)
        && matches!(graph.node(mid).op, Op::Binary(BinaryOp::Mul))
        && graph.node(mid).operands.len() == 2
    {
        let mn = graph.node(mid);
        let pair = if let Some(sc) = index.scalar_const(graph, mn.operands[1]).and_then(|c| c.as_f64()) {
            Some((mn.operands[0], sc))
        } else {
            index
                .scalar_const(graph, mn.operands[0])
                .and_then(|c| c.as_f64())
                .map(|sc| (mn.operands[1], sc))
        };
        if let Some((inner, sc)) = pair
            && sc.is_finite()
            && graph.value_shape(inner).dtype == Dtype::F32
            && graph.value_shape(inner).dims == graph.value_shape(cur).dims
        {
            output_scale = Some(sc);
            scale_node = Some(mid);
            let (stripped, inner_bcasts) = strip_per_head_bcasts(graph, index, claimed, inner);
            cur = stripped;
            bcast_inner = inner_bcasts;
        }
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
    bcast_inner.reverse();
    nodes.extend(bcast_inner);
    if let Some(mid) = scale_node {
        nodes.push(mid);
    }
    bcast_outer.reverse();
    nodes.extend(bcast_outer);
    Some((act, g, output_scale, nodes))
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
            if let Some((g, mut sn)) = crate::recognize::match_sigmoid(graph, index, claimed, a)
                && g == b
            {
                sn.push(nid);
                return Some(("silu", g, sn));
            }
            if let Some((g, mut sn)) = crate::recognize::match_sigmoid(graph, index, claimed, b)
                && g == a
            {
                sn.push(nid);
                return Some(("silu", g, sn));
            }
            None
        }
        _ => {
            if let Some((g, sn)) = crate::recognize::match_sigmoid(graph, index, claimed, val) {
                return Some(("sigmoid", g, sn));
            }
            if let Some((g, spn)) = match_softplus_val(graph, index, claimed, val, UnaryOp::Log, UnaryOp::Exp) {
                return Some(("softplus", g, spn));
            }
            if let Some((g, sp2n)) = match_softplus_val(graph, index, claimed, val, UnaryOp::Log2, UnaryOp::Exp2) {
                return Some(("softplus2", g, sp2n));
            }
            None
        }
    }
}

/// Matches `log(1 + exp(x))` (`softplus`) or `log2(1 + 2^x)` (`softplus2`).
fn match_softplus_val(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    val: ValueId,
    log_op: UnaryOp,
    exp_op: UnaryOp,
) -> Option<(ValueId, Vec<NodeId>)> {
    let (log_id, _) = index.producer_of(val)?;
    if claimed.contains(&log_id) || graph.node(log_id).op != Op::Unary(log_op) {
        return None;
    }
    let (x, mut nodes) = crate::recognize::match_one_plus_exp(
        graph,
        index,
        claimed,
        graph.node(log_id).operands[0],
        exp_op,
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
        let Some((act, gate_val, output_scale, act_nodes)) =
            match_gate_activation(graph, index, claimed, other)
        else {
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
        let mul_out = un.results[0];
        if graph.value_shape(mul_out).dtype != o_sh.dtype || graph.value_shape(mul_out).dims != expected_dims {
            continue;
        }
        let mut nodes = act_nodes;
        nodes.push(u);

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
    if direction == "delta" {
        return try_fuse_attention_delta(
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

    let mut b = BoundaryBuilder::new(graph, anchor_id, orig_attrs);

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
            let [batch, sq, hq, _dq] = q_ch.dims;
            let [bk, _sk, hkv, _dk] = k_ch.dims;
            let v_ok = v_tr
                .as_ref()
                .is_none_or(|v| v.dims[0] == batch && v.dims[2] == hkv && v.dims[1] == k_ch.dims[1]);
            let stats_ok = b
                .results
                .iter()
                .skip(1)
                .all(|res_slot| res_slot.composite_dims.as_slice() == [batch * hq, sq]);
            let gate_tr = if has_gate {
                unwrap_bshd_to_bhsd(graph, index, claimed, node.operands[qkv_count])
                    .filter(|g| g.dims[0] == batch && g.dims[1] == sq && g.dims[2] == hq)
            } else {
                None
            };
            let o_tr = unwrap_bhsd_to_bshd_output(graph, index, claimed, node.results[0], batch, hq);
            if batch == bk
                && hkv > 0
                && hq.is_multiple_of(hkv)
                && v_ok
                && stats_ok
                && attention_attrs_allow_bshd_rewrite(orig_attrs, hq, true)
                && (!has_gate || gate_tr.is_some())
                && let Some(o_ch) = o_tr
            {
                b.operands[0] = SlotShape::bound(q_ch.bshd_val, graph.value_shape(q_ch.bshd_val).dtype, q_ch.dims.to_vec());
                b.operands[1] = SlotShape::bound(k_ch.bshd_val, graph.value_shape(k_ch.bshd_val).dtype, k_ch.dims.to_vec());
                if let Some(ref v_ch) = v_tr {
                    b.operands[2] = SlotShape::bound(v_ch.bshd_val, graph.value_shape(v_ch.bshd_val).dtype, v_ch.dims.to_vec());
                }
                if let Some(ref g_ch) = gate_tr {
                    b.operands[qkv_count] =
                        SlotShape::bound(g_ch.bshd_val, graph.value_shape(g_ch.bshd_val).dtype, g_ch.dims.to_vec());
                }
                b.results[0] = SlotShape::bound(o_ch.bshd_val, graph.value_shape(o_ch.bshd_val).dtype, o_ch.dims.to_vec());
                // Under `layout="bshd"`, LSE and `lse_tail` carry 3D `[B, Hq, Sq]` shape (`attention/mod.rs:1157`),
                // identical in row-major element order to `[B*Hq, Sq]`.
                for res_slot in b.results.iter_mut().skip(1) {
                    res_slot.composite_dims = vec![batch, hq, sq];
                }
                active_o_val = o_ch.bshd_val;
                active_o_dims = o_ch.dims.to_vec();

                // Absorb output transpose chain unconditionally (private by `unwrap_bhsd_to_bshd_output`).
                b.replaced_nodes.extend(&o_ch.nodes);
                b.saved_bytes = b.saved_bytes.saturating_add(o_ch.bytes.saturating_mul(2));
                b.saved_launches += 1;

                // Absorb each input transpose chain only if its intermediate values don't escape.
                absorb_private_bshd_chains(
                    graph,
                    index,
                    &mut b.replaced_nodes,
                    &mut b.saved_bytes,
                    &mut b.saved_launches,
                    [Some(&q_ch), Some(&k_ch), v_tr.as_ref(), gate_tr.as_ref()],
                );
                set_attr(&mut b.attrs, "layout", AttrVal::Str("bshd".to_owned()));
                set_attr(&mut b.attrs, "heads", AttrVal::I64(hq as i64));
                b.changed = true;
            }
        }
    }

    // Step B: Absorb upstream query RMSNorm (`rime.row_norm_fwd`) into `query_norm=true` when
    // no `query_norm` or `rope` prologue is set yet.
    if !attr_bool(&b.attrs, "query_norm").unwrap_or(false)
        && attr_str(&b.attrs, "rope").is_none()
        && !has_prologue_keeps
        && let Some(qn) = match_attention_query_norm(
            graph,
            index,
            claimed,
            b.operands[0].value?,
            &b.operands[0].composite_dims,
            &b.replaced_nodes,
        )
    {
        b.operands[0] = SlotShape::bound(qn.raw_q, graph.value_shape(qn.raw_q).dtype, b.operands[0].composite_dims.clone());
        let w_sh = graph.value_shape(qn.weight);
        b.operands.push(SlotShape::bound(qn.weight, w_sh.dtype, w_sh.dims.clone()));
        set_attr(&mut b.attrs, "query_norm", AttrVal::Bool(true));
        set_attr(&mut b.attrs, "query_norm_eps", AttrVal::F64(qn.eps));
        if qn.uses_pdl {
            set_attr(&mut b.attrs, "uses_pdl", AttrVal::Bool(true));
        }
        if qn.keeps_prologued {
            b.results.push(SlotShape::bound(
                qn.normed_q,
                graph.value_shape(qn.normed_q).dtype,
                b.operands[0].composite_dims.clone(),
            ));
            set_attr(&mut b.attrs, "keeps_prologued", AttrVal::Bool(true));
        }
        b.replaced_nodes.extend(&qn.nodes);
        let q_bytes = graph.value_shape(qn.raw_q).byte_size().unwrap_or(0);
        let saved_q = if qn.keeps_prologued { q_bytes } else { q_bytes.saturating_mul(2) };
        b.saved_bytes = b.saved_bytes.saturating_add(saved_q);
        b.saved_launches += 1;
        b.changed = true;
    }

    // Step C: Absorb downstream output gate `O * act(G) [* output_scale]` when `gate` is not yet set.
    let q_dtype = b.operands[0].dtype;
    if !has_gate
        && let Some(gm) =
            match_attention_output_gate(graph, index, claimed, active_o_val, &active_o_dims, !has_prologue_keeps)
        && graph.value_shape(gm.gate_val).dtype == q_dtype
    {
        let gate_sh = graph.value_shape(gm.gate_val);
        b.operands.insert(qkv_count, SlotShape::bound(gm.gate_val, gate_sh.dtype, gate_sh.dims.clone()));
        let ungated_slot = b.results[0].clone();
        let out_sh = graph.value_shape(gm.out_val);
        b.results[0] = SlotShape::bound(gm.out_val, out_sh.dtype, out_sh.dims.clone());
        if gm.keeps_ungated {
            // `attention/mod.rs:1194-1201`: `O_ungated` precedes `Q_prologued` when both are kept.
            if attr_bool(&b.attrs, "keeps_prologued").unwrap_or(false) {
                let insert_at = b.results.len() - 1;
                b.results.insert(insert_at, ungated_slot);
            } else {
                b.results.push(ungated_slot);
            }
            set_attr(&mut b.attrs, "keeps_ungated", AttrVal::Bool(true));
        }
        set_attr(&mut b.attrs, "gate", AttrVal::Str(gm.act.to_owned()));
        if let Some(sc) = gm.output_scale {
            set_attr(&mut b.attrs, "output_scale", AttrVal::F64(sc));
        }
        b.replaced_nodes.extend(&gm.nodes);
        let o_bytes = graph.value_shape(active_o_val).byte_size().unwrap_or(0);
        b.saved_bytes = b.saved_bytes.saturating_add(o_bytes.saturating_mul(2));
        b.saved_launches += 1;
        active_o_val = gm.out_val;
        b.changed = true;
    }

    // Step D: Absorb trailing narrowing `Convert(f32 -> Q.dtype)` on prefill forward output `O`
    // into `output_dtype="bf16"|"f16"` (`AttentionSurface::narrow_output`). Declines when
    // `keeps_ungated=true` because `O_ungated` shares `results[0]`'s dtype in the kernel ABI.
    if matches!(q_dtype, Dtype::Bf16 | Dtype::F16)
        && attr_str(&b.attrs, "output_dtype").is_none()
        && !attr_bool(&b.attrs, "keeps_ungated").unwrap_or(false)
        && let Some((cast_id, cast_out, cast_dt, o_bytes)) =
            match_trailing_narrow_cast(graph, index, claimed, active_o_val, Some(q_dtype))
    {
        let dt_str = match cast_dt {
            Dtype::Bf16 => "bf16",
            Dtype::F16 => "f16",
            _ => unreachable!(),
        };
        b.results[0] = SlotShape::bound(cast_out, cast_dt, b.results[0].composite_dims.clone());
        set_attr(&mut b.attrs, "output_dtype", AttrVal::Str(dt_str.to_owned()));
        b.replaced_nodes.push(cast_id);
        b.saved_bytes = b.saved_bytes.saturating_add(o_bytes.saturating_mul(2));
        b.saved_launches += 1;
        b.changed = true;
    }

    b.finish(index, target, "rime.attention")
}

/// Unwraps a lossless widening `Convert(target_dt -> F32)` producer on `val` when `target_dt` is
/// `Bf16` or `F16` and dims match.
fn unwrap_lossless_widen(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    val: ValueId,
    target_dt: Dtype,
) -> Option<(NodeId, ValueId)> {
    if !matches!(target_dt, Dtype::Bf16 | Dtype::F16) || graph.value_shape(val).dtype != Dtype::F32 {
        return None;
    }
    let (cid, _) = index.producer_of(val)?;
    if claimed.contains(&cid) || !matches!(graph.node(cid).op, Op::Convert) {
        return None;
    }
    let src = *graph.node(cid).operands.first()?;
    if graph.value_shape(src).dtype != target_dt
        || graph.value_shape(src).dims != graph.value_shape(val).dims
    {
        return None;
    }
    Some((cid, src))
}

/// Absorbs output-form `rime.attention(direction="delta")` BSHD transposes and/or lossless
/// widening `Convert(Q.dtype -> F32)` on the `O` operand so `stage4_families.rs` activates
/// `narrow_output=true` directly over BF16/F16 `O`.
#[allow(clippy::too_many_arguments)]
fn try_fuse_attention_delta(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    claimed: &HashSet<NodeId>,
    anchor_id: NodeId,
    orig_attrs: &[(String, AttrVal)],
) -> Option<Replacement> {
    let delta_products = match attr_str(orig_attrs, "delta_form") {
        Some("products") => true,
        Some("output") => false,
        None => find_attr(orig_attrs, "dropout").is_some(),
        Some(_) => return None,
    };
    if delta_products {
        return None;
    }
    let values_in_key = attr_str(orig_attrs, "values") == Some("key");
    let has_gate = attr_str(orig_attrs, "gate").is_some();
    let deterministic = attr_bool(orig_attrs, "deterministic").unwrap_or(false);
    let is_bhsd = matches!(attr_str(orig_attrs, "layout"), None | Some("bhsd"));
    let qkv_count = 2 + usize::from(!values_in_key);
    let grads_at = qkv_count + usize::from(has_gate);
    let delta_o_at = grads_at + 3;

    let node = graph.node(anchor_id);
    if node.operands.len() <= delta_o_at || node.results.is_empty() {
        return None;
    }

    let mut b = BoundaryBuilder::new(graph, anchor_id, orig_attrs);

    // Step A: Unwrap BSHD -> BHSD on non-deterministic output-form `delta` (both ungated and gated).
    let expected_results = if has_gate { 3 } else { 1 };
    if is_bhsd
        && !deterministic
        && node.operands.len() == delta_o_at + 2
        && node.results.len() == expected_results
        && let (Some(q_ch), Some(k_ch), Some(do_ch)) = (
            unwrap_bshd_to_bhsd(graph, index, claimed, node.operands[0]),
            unwrap_bshd_to_bhsd(graph, index, claimed, node.operands[1]),
            unwrap_bshd_to_bhsd(graph, index, claimed, node.operands[grads_at]),
        )
    {
        let v_ch = if values_in_key {
            None
        } else {
            unwrap_bshd_to_bhsd(graph, index, claimed, node.operands[2])
        };
        let gate_ch = if has_gate {
            unwrap_bshd_to_bhsd(graph, index, claimed, node.operands[qkv_count])
        } else {
            None
        };
        let q_dt = graph.value_shape(q_ch.bshd_val).dtype;
        // `O` may carry a widening `Convert(Q.dtype -> F32)` either after or before `Transpose -> Reshape`.
        let o_raw = node.operands[delta_o_at];
        let (o_after_cast, o_pre_bshd) = match unwrap_lossless_widen(graph, index, claimed, o_raw, q_dt) {
            Some((cid, src)) => (Some(cid), src),
            None => (None, o_raw),
        };
        let o_tr = unwrap_bshd_to_bhsd(graph, index, claimed, o_pre_bshd).map(|mut ch| {
            if let Some(cid) = o_after_cast {
                ch.nodes.push(cid);
            } else if let Some((cid, narrow_bshd)) = unwrap_lossless_widen(graph, index, claimed, ch.bshd_val, q_dt) {
                ch.bshd_val = narrow_bshd;
                ch.nodes.insert(0, cid);
            }
            ch
        });
        let [batch, sq, hq, _dq] = q_ch.dims;
        let [bk, sk, hkv, _dk] = k_ch.dims;
        let dv = v_ch.as_ref().map_or(do_ch.dims[3], |v| v.dims[3]);
        let gate_outs = if has_gate {
            let do_un = unwrap_bhsd_to_bshd_output(graph, index, claimed, node.results[1], batch, hq);
            let dg = unwrap_bhsd_to_bshd_output(graph, index, claimed, node.results[2], batch, hq);
            do_un.zip(dg)
        } else {
            None
        };
        let gate_ok = match (&gate_ch, &gate_outs) {
            (None, None) if !has_gate => true,
            (Some(g), Some((do_un, dg))) if has_gate => {
                g.dims[0] == batch
                    && g.dims[1] == sq
                    && g.dims[2] == hq
                    && (g.dims[3] == dv || g.dims[3] == 1)
                    && do_un.dims == [batch, sq, hq, dv]
                    && dg.dims == g.dims
            }
            _ => false,
        };
        let stats_ok = b.operands[grads_at + 1].composite_dims.as_slice() == [batch * hq, sq]
            && b.operands[grads_at + 2].composite_dims.as_slice() == [batch * hq, sq]
            && b.operands[delta_o_at + 1].composite_dims.as_slice() == [batch * hq, sq]
            && b.results[0].composite_dims.as_slice() == [batch * hq, sq];
        if (values_in_key || v_ch.is_some())
            && batch == bk
            && hkv > 0
            && hq.is_multiple_of(hkv)
            && stats_ok
            && gate_ok
            && attention_attrs_allow_bshd_rewrite(orig_attrs, hq, true)
            && v_ch.as_ref().is_none_or(|v| v.dims[0] == batch && v.dims[1] == sk && v.dims[2] == hkv)
            && do_ch.dims == [batch, sq, hq, dv]
            && let Some(ref o_ch) = o_tr
            && o_ch.dims == [batch, sq, hq, dv]
        {
            b.operands[0] = SlotShape::bound(q_ch.bshd_val, graph.value_shape(q_ch.bshd_val).dtype, q_ch.dims.to_vec());
            b.operands[1] = SlotShape::bound(k_ch.bshd_val, graph.value_shape(k_ch.bshd_val).dtype, k_ch.dims.to_vec());
            if let Some(ref v) = v_ch {
                b.operands[2] = SlotShape::bound(v.bshd_val, graph.value_shape(v.bshd_val).dtype, v.dims.to_vec());
            }
            if let Some(ref g) = gate_ch {
                b.operands[qkv_count] =
                    SlotShape::bound(g.bshd_val, graph.value_shape(g.bshd_val).dtype, g.dims.to_vec());
            }
            b.operands[grads_at] = SlotShape::bound(do_ch.bshd_val, graph.value_shape(do_ch.bshd_val).dtype, do_ch.dims.to_vec());
            b.operands[grads_at + 1].composite_dims = vec![batch, hq, sq];
            b.operands[grads_at + 2].composite_dims = vec![batch, hq, sq];
            b.operands[delta_o_at] = SlotShape::bound(o_ch.bshd_val, graph.value_shape(o_ch.bshd_val).dtype, o_ch.dims.to_vec());
            b.operands[delta_o_at + 1].composite_dims = vec![batch, hq, sq];
            b.results[0].composite_dims = vec![batch, hq, sq];
            if let Some((do_un, dg)) = gate_outs {
                b.results[1] = SlotShape::bound(do_un.bshd_val, graph.value_shape(do_un.bshd_val).dtype, do_un.dims.to_vec());
                b.results[2] = SlotShape::bound(dg.bshd_val, graph.value_shape(dg.bshd_val).dtype, dg.dims.to_vec());
                b.replaced_nodes.extend(&do_un.nodes);
                b.replaced_nodes.extend(&dg.nodes);
                b.saved_bytes = b
                    .saved_bytes
                    .saturating_add(do_un.bytes.saturating_mul(2))
                    .saturating_add(dg.bytes.saturating_mul(2));
                b.saved_launches += 2;
            }
            absorb_private_bshd_chains(
                graph,
                index,
                &mut b.replaced_nodes,
                &mut b.saved_bytes,
                &mut b.saved_launches,
                [Some(&q_ch), Some(&k_ch), v_ch.as_ref(), gate_ch.as_ref(), Some(&do_ch), Some(o_ch)],
            );
            set_attr(&mut b.attrs, "layout", AttrVal::Str("bshd".to_owned()));
            set_attr(&mut b.attrs, "heads", AttrVal::I64(hq as i64));
            b.changed = true;
        }
    }

    // Step B: Strip lossless widening `Convert(Q.dtype -> F32)` on `O` for any output-form delta
    // (already BSHD, gated, deterministic, spans/bias, etc.).
    let q_dt = b.operands[0].dtype;
    if let Some(o_val) = b.operands[delta_o_at].value
        && let Some((cast_id, narrow_o)) = unwrap_lossless_widen(graph, index, claimed, o_val, q_dt)
    {
        b.operands[delta_o_at] = SlotShape::bound(narrow_o, q_dt, b.operands[delta_o_at].composite_dims.clone());
        let mut cand_set: HashSet<NodeId> = b.replaced_nodes.iter().copied().collect();
        cand_set.insert(cast_id);
        let o_bytes = graph.value_shape(o_val).byte_size().unwrap_or(0);
        if !index.escapes(o_val, &cand_set) {
            b.replaced_nodes.push(cast_id);
            b.saved_bytes = b.saved_bytes.saturating_add(o_bytes.saturating_mul(2));
            b.saved_launches += 1;
        } else {
            // Even when the widened F32 `O` escapes elsewhere, reading narrow BF16/F16 `O` saves half its bandwidth.
            b.saved_bytes = b.saved_bytes.saturating_add(o_bytes / 2);
        }
        b.changed = true;
    }

    b.finish(index, target, "rime.attention")
}

/// Absorbs BSHD<->BHSD input/output transpose chains on `rime.attention(direction="backward")`
/// (`Q`, `K`, `[V]`, `dO` inputs and `dQ`, `[dK, dV]` outputs), updating `LSE`/`lse_tail`/`D`
/// and optional zero-initialized `dQ_zeros` slot dims to the `[B, Hq, Sq]` / `[B, Sq, Hq, D]` BSHD ABI.
/// Note: gated attention routes its gate backward through `direction="delta"` (`attention/mod.rs:1060-1066`).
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

    let mut operands = graph.bound_slots(&node.operands);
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

    let mut results = graph.bound_slots(&node.results);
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
        [Some(&q_ch), Some(&k_ch), v_ch.as_ref(), Some(&do_ch), extra_dq_init_ch.as_ref()],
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
    uses_pdl: bool,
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
    let parsed = parse_rmsnorm_fwd_attrs(attrs, false, false)?;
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
        uses_pdl: parsed.uses_pdl,
        keeps_prologued,
        nodes,
    })
}

/// Chains trailing gated RMSNorm (`rime.row_norm_fwd(kind="rmsnorm", gate_form=...)`) and/or
/// trailing narrowing `Convert(f32 -> bf16|f16)` into `rime.recurrence_step_staged`.
#[allow(clippy::too_many_arguments)]
fn try_fuse_recurrence_step_staged(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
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
    let mut operands = graph.bound_slots(&node.operands);
    let mut results = graph.bound_slots(&node.results);
    let mut attrs = orig_attrs.to_vec();
    let mut replaced_nodes = vec![anchor_id];
    let mut saved_bytes = 0u64;
    let mut saved_launches = 0u32;
    let mut active_out = node.results[0];
    let mut changed = false;

    // Step A: Optional trailing gated RMSNorm.
    // `recurrence/step.rs:3480` rounds pre-norm to `io_dtype` (`operands[0].dtype`), so only
    // absorb a narrow pre-norm readout when it matches `io_dtype` (or is F32).
    let io_dtype = operands.first().map(|s| s.dtype);
    if !attr_bool(&attrs, "has_gated_rmsnorm").unwrap_or(false) {
        let out_sh = graph.value_shape(active_out);
        if out_sh.rank() == 4 && (out_sh.dtype == Dtype::F32 || Some(out_sh.dtype) == io_dtype) {
            let dv = out_sh.dims[3];
            let (fed, views) = walk_view_chain(graph, index, claimed, active_out, WalkDir::Forward);
            if let Some((norm_id, norm_attrs)) =
                single_unclaimed_composite(graph, index, claimed, fed, "rime.row_norm_fwd")
            {
                let norm = graph.node(norm_id);
                if norm.operands.len() == 3
                    && norm.operands[0] == fed
                    && !norm.results.is_empty()
                    && let Some(parsed_norm) = parse_rmsnorm_fwd_attrs(norm_attrs, true, false)
                    && parsed_norm.accurate == attr_bool(&attrs, "accurate").unwrap_or(false)
                {
                    let weight_val = norm.operands[1];
                    let gate_val = norm.operands[2];
                    let w_sh = graph.value_shape(weight_val);
                    let z_sh = graph.value_shape(gate_val);
                    let norm_y = norm.results[0];
                    let y_sh = graph.value_shape(norm_y);
                    let mut cand_nodes = replaced_nodes.clone();
                    cand_nodes.extend(&views);
                    cand_nodes.push(norm_id);
                    let rep_set: HashSet<NodeId> = cand_nodes.iter().copied().collect();
                    if w_sh.dims.as_slice() == [dv]
                        && z_sh.num_elements() == out_sh.num_elements()
                        && y_sh.num_elements() == out_sh.num_elements()
                        && matches!(y_sh.dtype, Dtype::Bf16 | Dtype::F16 | Dtype::F32)
                        && !norm.results.iter().skip(1).any(|&r| index.escapes(r, &rep_set))
                    {
                        replaced_nodes = cand_nodes;
                        operands.push(SlotShape::bound(gate_val, z_sh.dtype, out_sh.dims.clone()));
                        operands.push(SlotShape::bound(weight_val, w_sh.dtype, w_sh.dims.clone()));
                        results[0] = SlotShape::bound(norm_y, y_sh.dtype, out_sh.dims.clone());
                        set_attr(&mut attrs, "has_gated_rmsnorm", AttrVal::Bool(true));
                        // Overwrite all gated-norm attrs explicitly so dormant pre-norm fields never leak.
                        set_attr(&mut attrs, "norm_round_in", AttrVal::Bool(out_sh.dtype != Dtype::F32));
                        set_attr(&mut attrs, "gate_first", AttrVal::Bool(parsed_norm.gate_first));
                        set_attr(&mut attrs, "norm_rounded", AttrVal::Bool(parsed_norm.norm_rounded));
                        set_attr(
                            &mut attrs,
                            "gate_activation",
                            AttrVal::Str(parsed_norm.gate_activation.to_owned()),
                        );
                        set_attr(&mut attrs, "norm_eps", AttrVal::F64(parsed_norm.eps));
                        if parsed_norm.uses_pdl {
                            set_attr(&mut attrs, "uses_pdl", AttrVal::Bool(true));
                        }
                        saved_bytes = saved_bytes.saturating_add(out_sh.byte_size().unwrap_or(0).saturating_mul(2));
                        saved_launches += 1;
                        active_out = norm_y;
                        changed = true;
                    }
                }
            }
        }
    }

    // Step B: Optional trailing narrowing `Convert(f32 -> bf16|f16)` on the active output.
    // Decline whenever `norm_rounded=true` because `recurrence/step.rs:3511-3518` rounds
    // intermediate `y` and `out_weight` to `out_dtype`, so narrowing `results[0]` would alter
    // intermediate rounding semantics.
    if !attr_bool(&attrs, "norm_rounded").unwrap_or(false)
        && let Some((cast_id, cast_out, cast_dt, out_bytes)) =
            match_trailing_narrow_cast(graph, index, claimed, active_out, None)
    {
        results[0] = SlotShape::bound(cast_out, cast_dt, results[0].composite_dims.clone());
        replaced_nodes.push(cast_id);
        saved_bytes = saved_bytes.saturating_add(out_bytes.saturating_mul(2));
        saved_launches += 1;
        changed = true;
    }

    if !changed {
        return None;
    }
    let saved_seconds = saved_kernel_dram_seconds(target, saved_bytes, saved_launches);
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

/// Strict allow-list parser for single-piece unnormalized `rime.depthwise_conv1d_fwd` eligible to
/// absorb bias, SiLU, and/or trailing narrow cast (`conv1d.rs`: `fma -> + bias -> silu -> cast`).
struct Conv1dFwdAttrs {
    has_bias: bool,
    has_silu: bool,
    has_state_out: bool,
    has_valid: bool,
}

fn parse_depthwise_conv1d_fwd_attrs(attrs: &[(String, AttrVal)]) -> Option<Conv1dFwdAttrs> {
    let mut has_bias = false;
    let mut has_silu = false;
    let mut has_state_out = false;
    let mut has_valid = false;
    for (k, v) in attrs {
        match k.as_str() {
            "has_bias" => {
                let AttrVal::Bool(b) = v else { return None };
                has_bias = *b;
            }
            "has_silu" => {
                let AttrVal::Bool(b) = v else { return None };
                has_silu = *b;
            }
            "has_state_out" => {
                let AttrVal::Bool(b) = v else { return None };
                has_state_out = *b;
            }
            "has_valid" => {
                let AttrVal::Bool(b) = v else { return None };
                has_valid = *b;
            }
            "has_state_in" | "has_documents" | "accurate" | "uses_pdl" => {
                if !matches!(v, AttrVal::Bool(_)) {
                    return None;
                }
            }
            "norm_eps" => {
                if !matches!(v, AttrVal::F64(_)) {
                    return None;
                }
            }
            "piece_heads" => {
                // Only unnormalized single-piece outputs (`[]` or `[0]`): per-head L2 norm runs
                // AFTER `has_silu` in `conv1d.rs:854`, so post-norm ops cannot fold before it.
                if !is_empty_slices(v) {
                    return None;
                }
            }
            _ => return None,
        }
    }
    Some(Conv1dFwdAttrs { has_bias, has_silu, has_state_out, has_valid })
}

/// Unwraps a broadcast/reshape + optional lossless widening `Convert(bf16/f16 -> f32)` yielding a
/// `[C]` channel-bias operand for `rime.depthwise_conv1d_fwd` (`conv1d.rs` widens `bias_dtype` to F32).
fn match_conv1d_channel_bias(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    val: ValueId,
    channels: u64,
) -> Option<(ValueId, Vec<NodeId>)> {
    let mut cur = val;
    let mut nodes = Vec::new();
    let mut seen: HashSet<ValueId> = HashSet::new();
    while seen.insert(cur) {
        let cur_sh = graph.value_shape(cur);
        let Some((pid, _)) = index.producer_of(cur) else { break };
        if claimed.contains(&pid) {
            break;
        }
        let pn = graph.node(pid);
        match &pn.op {
            Op::Broadcast { dims } if pn.operands.len() == 1 => {
                let src = pn.operands[0];
                let src_sh = graph.value_shape(src);
                // Only accept channel-axis broadcast (`[C]` -> `[B, T, C]` along dim 2, or `[1, 1, C]` -> `[B, T, C]`).
                let ok = (src_sh.dims.as_slice() == [channels] && dims.as_slice() == [2])
                    || (src_sh.dims.as_slice() == [1, 1, channels] && dims.as_slice() == [0, 1, 2]);
                if !ok {
                    break;
                }
                nodes.push(pid);
                cur = src;
            }
            Op::Reshape if pn.operands.len() == 1 => {
                let src = pn.operands[0];
                if graph.value_shape(src).dims.as_slice() == [channels]
                    && cur_sh.dims.as_slice() == [1, 1, channels]
                {
                    nodes.push(pid);
                    cur = src;
                } else {
                    break;
                }
            }
            Op::Convert if pn.operands.len() == 1 && cur_sh.dtype == Dtype::F32 => {
                let src = pn.operands[0];
                if matches!(graph.value_shape(src).dtype, Dtype::Bf16 | Dtype::F16) {
                    nodes.push(pid);
                    cur = src;
                } else {
                    break;
                }
            }
            _ => break,
        }
    }
    let sh = graph.value_shape(cur);
    if sh.dims.as_slice() == [channels] && matches!(sh.dtype, Dtype::F32 | Dtype::Bf16 | Dtype::F16) {
        nodes.reverse();
        Some((cur, nodes))
    } else {
        None
    }
}

/// Absorbs trailing channel bias (`Add`), `SiLU`, and/or narrowing `Convert(f32 -> bf16|f16)` into
/// single-piece unnormalized FP32 `rime.depthwise_conv1d_fwd`, preserving exact FP32 pre-activation
/// rounding order (`conv_f32 -> + bias -> silu -> cast`).
#[allow(clippy::too_many_arguments)]
fn try_fuse_depthwise_conv1d_fwd(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    claimed: &HashSet<NodeId>,
    anchor_id: NodeId,
    orig_attrs: &[(String, AttrVal)],
) -> Option<Replacement> {
    let parsed = parse_depthwise_conv1d_fwd_attrs(orig_attrs)?;
    let node = graph.node(anchor_id);
    if node.operands.len() < 2 || node.results.len() != 1 + usize::from(parsed.has_state_out) {
        return None;
    }
    let out0 = node.results[0];
    let out0_sh = graph.value_shape(out0);
    // Require FP32 conv output so bias/SiLU/cast never skip an intermediate BF16/F16 rounding step.
    if out0_sh.rank() != 3 || out0_sh.dtype != Dtype::F32 {
        return None;
    }
    let channels = out0_sh.dims[2];

    let mut b = BoundaryBuilder::new(graph, anchor_id, orig_attrs);
    let mut active_val = out0;

    // Step A: Optional channel bias `y + b[C]` (only when `has_bias=false`, `has_silu=false`, and
    // `has_valid=false`: `conv1d.rs:528-530,849-872` adds bias before SiLU and masks invalid
    // tokens to 0 AFTER bias/SiLU, so an external `+ bias` after a masked conv produces `bias`
    // rather than `0` on invalid tokens).
    if !parsed.has_bias
        && !parsed.has_silu
        && !parsed.has_valid
        && !index.is_graph_output(active_val)
        && let &[add_id] = index.users_of(active_val)
        && !claimed.contains(&add_id)
        && matches!(graph.node(add_id).op, Op::Binary(BinaryOp::Add))
        && graph.node(add_id).operands.len() == 2
        && graph.node(add_id).results.len() == 1
    {
        let add_node = graph.node(add_id);
        let other = if add_node.operands[0] == active_val {
            add_node.operands[1]
        } else {
            add_node.operands[0]
        };
        let add_out = add_node.results[0];
        if graph.value_shape(add_out) == out0_sh
            && let Some((bias_val, b_nodes)) =
                match_conv1d_channel_bias(graph, index, claimed, other, channels)
            && index.producer_of(bias_val).is_none_or(|(pid, _)| {
                !index.reaches_any(graph, &b.replaced_nodes, &HashSet::from([pid]))
            })
        {
            // Insert `bias` at operand index 2 (right after `x, weight`, before `state_in`/`valid`/`documents`).
            b.operands.insert(2, graph.bound_slot(bias_val));
            set_attr(&mut b.attrs, "has_bias", AttrVal::Bool(true));
            b.replaced_nodes.push(add_id);
            let mut region: HashSet<NodeId> = b.replaced_nodes.iter().copied().collect();
            for &bn in b_nodes.iter().rev() {
                region.insert(bn);
                if !index.escapes(graph.node(bn).results[0], &region) {
                    b.replaced_nodes.push(bn);
                } else {
                    region.remove(&bn);
                }
            }
            b.saved_bytes = b.saved_bytes.saturating_add(out0_sh.byte_size().unwrap_or(0).saturating_mul(2));
            b.saved_launches += 1;
            active_val = add_out;
            b.results[0] = graph.bound_slot(active_val);
            b.changed = true;
        }
    }

    // Step B: Optional FP32 `SiLU(y)` (reusing `match_gate_act_core`, matching `Silu(y)`,
    // `y * Sigmoid(y)`, and `y * (1 / (1 + exp(-y)))`).
    if !parsed.has_silu && !index.is_graph_output(active_val) {
        let users = index.users_of(active_val);
        let silu_candidate = users.iter().copied().find_map(|u| {
            if claimed.contains(&u) {
                return None;
            }
            let un = graph.node(u);
            if un.results.len() != 1 {
                return None;
            }
            let out_v = un.results[0];
            let (act, src, act_nodes) = match_gate_act_core(graph, index, claimed, out_v)?;
            if act != "silu" || src != active_val || graph.value_shape(out_v) != out0_sh {
                return None;
            }
            let mut region: HashSet<NodeId> = b.replaced_nodes.iter().copied().collect();
            region.extend(&act_nodes);
            if users.iter().any(|&other_u| !region.contains(&other_u)) {
                return None;
            }
            if act_nodes.iter().any(|&nid| {
                let rv = graph.node(nid).results[0];
                rv != out_v && index.escapes(rv, &region)
            }) {
                return None;
            }
            Some((out_v, act_nodes))
        });
        if let Some((silu_out, act_nodes)) = silu_candidate {
            set_attr(&mut b.attrs, "has_silu", AttrVal::Bool(true));
            b.replaced_nodes.extend(&act_nodes);
            b.saved_bytes = b.saved_bytes.saturating_add(out0_sh.byte_size().unwrap_or(0).saturating_mul(2));
            b.saved_launches += 1;
            active_val = silu_out;
            b.results[0] = graph.bound_slot(active_val);
            b.changed = true;
        }
    }

    // Step C: Optional trailing narrowing `Convert(f32 -> bf16|f16)` on the active output.
    if let Some((cast_id, cast_out, cast_dt, out_bytes)) =
        match_trailing_narrow_cast(graph, index, claimed, active_val, None)
    {
        b.results[0] = SlotShape::bound(cast_out, cast_dt, b.results[0].composite_dims.clone());
        b.replaced_nodes.push(cast_id);
        b.saved_bytes = b.saved_bytes.saturating_add(out_bytes.saturating_mul(2));
        b.saved_launches += 1;
        b.changed = true;
    }

    b.finish(index, target, "rime.depthwise_conv1d_fwd")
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

/// Absorbs a trailing narrowing `Convert(f32 -> bf16/f16)` on `rime.recurrence_chunk_o`
/// (`results[0]`) or `rime.recurrence_chunk_bwd_dq_dh` (`results[2]`), flipping `wide=false`
/// when matching `io_dtype`.
#[allow(clippy::too_many_arguments)]
fn try_fuse_recurrence_trailing_cast(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    claimed: &HashSet<NodeId>,
    anchor_id: NodeId,
    orig_attrs: &[(String, AttrVal)],
    composite_name: &str,
    result_idx: usize,
) -> Option<Replacement> {
    let node = graph.node(anchor_id);
    if crate::ir::has_duplicate_attrs(orig_attrs)
        || node.results.len() <= result_idx
        || !attr_bool(orig_attrs, "wide").unwrap_or(false)
        || node.operands.is_empty()
    {
        return None;
    }
    let io_dt = graph.value_shape(node.operands[0]).dtype;
    if !matches!(io_dt, Dtype::Bf16 | Dtype::F16) {
        return None;
    }
    let (cast_id, cast_out, cast_dt, out_bytes) =
        match_trailing_narrow_cast(graph, index, claimed, node.results[result_idx], Some(io_dt))?;
    let operands = graph.bound_slots(&node.operands);
    let mut results = graph.bound_slots(&node.results);
    results[result_idx] = SlotShape::bound(cast_out, cast_dt, results[result_idx].composite_dims.clone());
    let mut attrs = orig_attrs.to_vec();
    set_attr(&mut attrs, "wide", AttrVal::Bool(false));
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

/// Matches a private memory-identical 4D BSHD view `[B, Sq, Hq, Dv]` of `[BH, Sq, Dv]` when
/// `Sq == 1` or `Hq == 1`: either a direct `Reshape([B, Sq, Hq, Dv])` or
/// `Reshape([B, Hq, Sq, Dv]) -> Transpose([0, 2, 1, 3])`.
#[allow(clippy::too_many_arguments)]
fn unwrap_trivial_bhsd_to_bshd(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    val: ValueId,
    bh: u64,
    sq: u64,
    dv: u64,
    known_heads: Option<u64>,
) -> Option<(ValueId, [u64; 4], Vec<NodeId>)> {
    if index.is_graph_output(val) {
        return None;
    }
    let &[resh_id] = index.users_of(val) else { return None };
    if claimed.contains(&resh_id) || !matches!(graph.node(resh_id).op, Op::Reshape) {
        return None;
    }
    let mid = graph.node(resh_id).results[0];
    let mid_sh = graph.value_shape(mid);
    if mid_sh.dtype != Dtype::F32 || mid_sh.rank() != 4 || mid_sh.dims[3] != dv {
        return None;
    }
    // Check the `Reshape([B, Hq, Sq, Dv]) -> Transpose([0, 2, 1, 3]) [B, Sq, Hq, Dv]` chain first
    // so `Sq == Hq == 1` (`[B, 1, 1, Dv]`) unwraps the trailing transpose instead of stopping at `Reshape`.
    if mid_sh.dims[2] == sq
        && mid_sh.dims[0].checked_mul(mid_sh.dims[1]) == Some(bh)
        && (sq == 1 || mid_sh.dims[1] == 1)
        && known_heads.is_none_or(|kh| kh == mid_sh.dims[1])
        && let Some(ch) = unwrap_bhsd_to_bshd_output(graph, index, claimed, val, mid_sh.dims[0], mid_sh.dims[1])
    {
        return Some((ch.bshd_val, ch.dims, ch.nodes));
    }
    // Fallback: direct `Reshape([B, Sq, Hq, Dv])` (memory-identical when `Sq == 1` or `Hq == 1`).
    if mid_sh.dims[1] == sq
        && mid_sh.dims[0].checked_mul(mid_sh.dims[2]) == Some(bh)
        && (sq == 1 || mid_sh.dims[2] == 1)
        && known_heads.is_none_or(|kh| kh == mid_sh.dims[2])
    {
        return Some((mid, [mid_sh.dims[0], sq, mid_sh.dims[2], dv], vec![resh_id]));
    }
    None
}

/// Absorbs output gate `O * act(G) [* scale]` (with valid 4D BSHD `[B, Sq, Hq, Dv|1]` `p_gate`
/// layout matching `io_dtype`, either on rank-3 `O` or through a memory-identical `Sq == 1 || Hq == 1`
/// BSHD reshape/transpose view) and/or trailing narrowing `Convert(f32 -> bf16|f16)` into FP32
/// `rime.attention_decode_merge` without erasing declared intermediate BF16/F16 rounding.
#[allow(clippy::too_many_arguments)]
fn try_fuse_decode_merge(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    claimed: &HashSet<NodeId>,
    anchor_id: NodeId,
    orig_attrs: &[(String, AttrVal)],
) -> Option<Replacement> {
    if crate::ir::has_duplicate_attrs(orig_attrs) || attr_str(orig_attrs, "gate").is_some() {
        return None;
    }
    let node = graph.node(anchor_id);
    if node.operands.len() < 2 || node.results.len() != 2 {
        return None;
    }
    let o_val = node.results[0];
    let o_sh = graph.value_shape(o_val);
    if o_sh.dtype != Dtype::F32 || o_sh.rank() != 3 {
        return None;
    }
    let [bh, sq, dv] = [o_sh.dims[0], o_sh.dims[1], o_sh.dims[2]];
    let known_heads = match (attr_str(orig_attrs, "sinks"), attr_str(orig_attrs, "initial")) {
        (Some("head"), _) => Some(*graph.value_shape(*node.operands.get(2)?).dims.first()?),
        (Some("query"), _) => Some(*graph.value_shape(*node.operands.get(2)?).dims.get(2)?),
        (Some(_), _) => return None,
        (None, Some("carried" | "carried_values")) => {
            Some(*graph.value_shape(*node.operands.get(2)?).dims.get(1)?)
        }
        (None, Some(_)) => return None,
        (None, None) => None,
    };
    if let Some(kh) = known_heads
        && (kh == 0 || !bh.is_multiple_of(kh))
    {
        return None;
    }

    let trivial_bshd = unwrap_trivial_bhsd_to_bshd(graph, index, claimed, o_val, bh, sq, dv, known_heads);

    let finish_gated = |gm: MatchedOutputGate,
                        gate_val: ValueId,
                        gate_dt: Dtype,
                        gate_dims: Vec<u64>,
                        extra_nodes: &[NodeId],
                        bshd_ch: Option<BshdInputChain>,
                        resh_id: Option<NodeId>|
     -> Option<Replacement> {
        let (final_out, final_dt, cast) = match gate_dt {
            Dtype::F32 => (gm.out_val, Dtype::F32, None),
            Dtype::Bf16 | Dtype::F16 => {
                let (cid, cout, cdt, cbytes) =
                    match_trailing_narrow_cast(graph, index, claimed, gm.out_val, Some(gate_dt))?;
                (cout, cdt, Some((cid, cbytes)))
            }
            _ => return None,
        };
        let mut b = BoundaryBuilder::new(graph, anchor_id, orig_attrs);
        b.operands.push(SlotShape::bound(gate_val, gate_dt, gate_dims));
        b.results[0] = SlotShape::bound(final_out, final_dt, o_sh.dims.clone());
        set_attr(&mut b.attrs, "gate", AttrVal::Str(gm.act.to_owned()));
        if let Some(sc) = gm.output_scale {
            set_attr(&mut b.attrs, "output_scale", AttrVal::F64(sc));
        }
        b.replaced_nodes.extend(extra_nodes);
        b.replaced_nodes.extend(&gm.nodes);
        let o_bytes = o_sh.byte_size().unwrap_or(0);
        b.saved_bytes = b.saved_bytes.saturating_add(o_bytes.saturating_mul(2));
        b.saved_launches += 1;
        if let Some((cid, cbytes)) = cast {
            b.replaced_nodes.push(cid);
            b.saved_bytes = b.saved_bytes.saturating_add(cbytes.saturating_mul(2));
            b.saved_launches += 1;
        }
        if let Some(ch) = bshd_ch {
            absorb_private_bshd_chains(
                graph,
                index,
                &mut b.replaced_nodes,
                &mut b.saved_bytes,
                &mut b.saved_launches,
                [Some(&ch)],
            );
        } else if let Some(rid) = resh_id {
            let mut cand_set: HashSet<NodeId> = b.replaced_nodes.iter().copied().collect();
            cand_set.insert(rid);
            if !index.escapes(graph.node(rid).results[0], &cand_set) {
                b.replaced_nodes.push(rid);
            }
        }
        if is_region_cycle_free(
            graph,
            index,
            &b.replaced_nodes,
            b.operands.iter().filter_map(|s| s.value),
        ) {
            b.changed = true;
            return b.finish(index, target, "rime.attention_decode_merge");
        }
        None
    };

    // Step A1: Output gate through a memory-identical 4D BSHD view (`Sq == 1 || Hq == 1`), where
    // `p_gate` is already 4D BSHD `[B, Sq, Hq, Dv|1]`.
    if let Some((o_bshd, dims4, ref view_nodes)) = trivial_bshd
        && let Some(gm) = match_attention_output_gate(graph, index, claimed, o_bshd, &dims4, false)
    {
        let gate_sh = graph.value_shape(gm.gate_val);
        let gate_val = gm.gate_val;
        let gate_dt = gate_sh.dtype;
        let gate_dims = gate_sh.dims.clone();
        if let Some(rep) = finish_gated(gm, gate_val, gate_dt, gate_dims, view_nodes, None, None) {
            return Some(rep);
        }
    }

    // Step A2: Output gate directly on rank-3 `O` (`p_gate` unwrapped to 4D BSHD `[B, Sq, Hq, Dv|1]`).
    if let Some(gm) = match_attention_output_gate(graph, index, claimed, o_val, &o_sh.dims, false) {
        let gate_sh = graph.value_shape(gm.gate_val);
        let gate_dt = gate_sh.dtype;
        let dg = *gate_sh.dims.last()?;
        let gate_4d = if let Some(ch) = unwrap_bshd_to_bhsd(graph, index, claimed, gm.gate_val)
            && ch.dims[1] == sq
            && ch.dims[3] == dg
            && ch.dims[0].checked_mul(ch.dims[2]) == Some(bh)
            && known_heads.is_none_or(|kh| kh == ch.dims[2])
        {
            Some((ch.bshd_val, ch.dims.to_vec(), Some(ch), None))
        } else if sq == 1 || known_heads == Some(1) {
            // Memory order of `[B, Sq, Hq, Dg]` and `[B*Hq, Sq, Dg]` is identical when `Sq == 1`
            // or `Hq == 1`. Unwrap a 4D `Reshape` when present; otherwise rebind 4D dims directly.
            let reshaped = index.producer_of(gm.gate_val).and_then(|(rid, _)| {
                if claimed.contains(&rid) || !matches!(graph.node(rid).op, Op::Reshape) {
                    return None;
                }
                let src = *graph.node(rid).operands.first()?;
                let ssh = graph.value_shape(src);
                if ssh.dtype == gate_dt
                    && ssh.rank() == 4
                    && ssh.dims[1] == sq
                    && ssh.dims[3] == dg
                    && ssh.dims[0].checked_mul(ssh.dims[2]) == Some(bh)
                    && (sq == 1 || ssh.dims[2] == 1)
                    && known_heads.is_none_or(|kh| kh == ssh.dims[2])
                {
                    Some((src, ssh.dims.clone(), rid))
                } else {
                    None
                }
            });
            if let Some((src, dims4, rid)) = reshaped {
                Some((src, dims4, None, Some(rid)))
            } else {
                let hq = known_heads.unwrap_or(1);
                Some((gm.gate_val, vec![bh / hq, sq, hq, dg], None, None))
            }
        } else {
            None
        };
        if let Some((gate_val, gate_dims, bshd_ch, resh_id)) = gate_4d
            && let Some(rep) = finish_gated(gm, gate_val, gate_dt, gate_dims, &[], bshd_ch, resh_id)
        {
            return Some(rep);
        }
    }

    // Step B: Ungated trailing narrowing `Convert(f32 -> bf16|f16)` on `results[0]` (or its
    // memory-identical `Sq == 1 || Hq == 1` BSHD view).
    let (cast_id, cast_out, cast_dt, out_bytes, extra_nodes): (NodeId, ValueId, Dtype, u64, &[NodeId]) =
        if let Some((cid, cout, cdt, cbytes)) = match_trailing_narrow_cast(graph, index, claimed, o_val, None) {
            (cid, cout, cdt, cbytes, &[])
        } else if let Some((o_bshd, _, ref view_nodes)) = trivial_bshd
            && let Some((cid, cout, cdt, cbytes)) = match_trailing_narrow_cast(graph, index, claimed, o_bshd, None)
        {
            (cid, cout, cdt, cbytes, view_nodes.as_slice())
        } else {
            return None;
        };
    let mut b = BoundaryBuilder::new(graph, anchor_id, orig_attrs);
    b.results[0] = SlotShape::bound(cast_out, cast_dt, o_sh.dims.clone());
    b.replaced_nodes.extend(extra_nodes);
    b.replaced_nodes.push(cast_id);
    b.saved_bytes = out_bytes.saturating_mul(2);
    b.saved_launches = 1;
    b.changed = true;
    b.finish(index, target, "rime.attention_decode_merge")
}

// ------------------------------------------------------------------------------------------------
// 3. Packed `rime.swiglu` -> `rime.block_quantize` (native `fused_gated_swiglu` or 2-part prologue)
// ------------------------------------------------------------------------------------------------

/// Builds the 2-lane `hooks::Program` reproducing packed `rime.swiglu` (`round(silu(lane0)) * lane1`
/// rounded to `io_dtype`), used when fusing `rime.swiglu` into NVFP4 / `per_row_46_mae`
/// `rime.block_quantize`.
pub(crate) fn build_swiglu_hook_program(io_dtype: Dtype) -> Option<HookProgram> {
    let hdt = io_dtype.to_hook_dtype()?;
    let mut b = HookBuilder::new(2);
    let g = b.lane(0).ok()?;
    let u = b.lane(1).ok()?;
    let mut act = b.unary(HookUnary::Silu, g).ok()?;
    if matches!(io_dtype, Dtype::Bf16 | Dtype::F16) {
        act = b.round(hdt, act).ok()?;
    }
    let prod = b.binary(HookBinary::Mul, act, u).ok()?;
    b.output(prod, hdt).ok()?;
    b.finish().ok()
}

fn finish_block_quantize_replacement(
    anchor: NodeId,
    replaced_nodes: Vec<NodeId>,
    attrs: Vec<(String, AttrVal)>,
    (operands, results): (Vec<SlotShape>, Vec<SlotShape>),
    target: NvidiaTargetFacts,
    (act_bytes, keeps_act): (u64, bool),
) -> Replacement {
    // Escaping activation writes `p_kept` once (saving 1 read + 1 launch); private saves write + read.
    let saved_bytes = if keeps_act { act_bytes } else { act_bytes.saturating_mul(2) };
    Replacement {
        anchor,
        replaced_nodes,
        composite_name: "rime.block_quantize".to_owned(),
        attrs,
        operands,
        results,
        estimated_saved_seconds: saved_kernel_dram_seconds(target, saved_bytes, 1),
        model_flops: 0.0,
        hardware_flops: 0.0,
    }
}

#[allow(clippy::too_many_arguments)]
fn try_fuse_swiglu_into_block_quantize(
    graph: &Graph, index: &GraphIndex, target: NvidiaTargetFacts, options: &RewriteOptions,
    claimed: &HashSet<NodeId>, bq_id: NodeId, bq_attrs: &[(String, AttrVal)],
) -> Option<Replacement> {
    let parsed = parse_block_quantize_attrs(bq_attrs)?;
    if parsed.transpose || parsed.decoded_dtype.is_some() || parsed.kept_dtype.is_some() {
        return None;
    }
    let expected_results = if parsed.per_row_46_mae { 3 } else { 2 };
    let bq_node = graph.node(bq_id);
    if bq_node.operands.is_empty() || bq_node.results.len() != expected_results {
        return None;
    }
    let x_in = bq_node.operands[0];
    let (sw_val, view_nodes) = walk_view_chain(graph, index, claimed, x_in, WalkDir::Backward);
    let (sw_id, _) = index.producer_of(sw_val)?;
    if claimed.contains(&sw_id) {
        return None;
    }
    let sw_node = graph.node(sw_id);
    let (packed_in, sw_nodes, sw_uses_pdl) =
        if let Op::Composite { name, version: 1, attrs: sw_attrs } = &sw_node.op {
            if name != "rime.swiglu" || sw_node.operands.len() != 1 || sw_node.results.len() != 1 {
                return None;
            }
            let (sw_accurate, sw_uses_pdl) = parse_fwd_swiglu_attrs(sw_attrs, SwigluMatchLayout::Packed)?;
            if sw_accurate != parsed.accurate {
                return None;
            }
            (sw_node.operands[0], vec![sw_id], sw_uses_pdl)
        } else if options.recognize_patterns {
            let mul_id = match &sw_node.op {
                Op::Binary(BinaryOp::Mul) => sw_id,
                Op::Convert => {
                    let &src = sw_node.operands.first()?;
                    let (pid, _) = index.producer_of(src)?;
                    if claimed.contains(&pid) || !matches!(graph.node(pid).op, Op::Binary(BinaryOp::Mul)) {
                        return None;
                    }
                    pid
                }
                _ => return None,
            };
            let raw = crate::recognize::match_raw_swiglu(graph, index, claimed, mul_id)?;
            if raw.out_val != sw_val || !raw.matches_standalone_swiglu {
                return None;
            }
            let (packed, s0, s1) =
                crate::recognize::match_packed_halves(graph, index, claimed, raw.gate_val, raw.up_val)?;
            let mut nodes = raw.nodes;
            nodes.push(s0);
            nodes.push(s1);
            if nodes.iter().any(|n| claimed.contains(n)) {
                return None;
            }
            (packed, nodes, false)
        } else {
            return None;
        };
    let packed_sh = graph.value_shape(packed_in);
    let x_sh = graph.value_shape(x_in);
    x_sh.dtype.to_row_io_dtype()?;
    if packed_sh.dtype != x_sh.dtype || packed_sh.rank() != x_sh.rank() {
        return None;
    }
    let last = packed_sh.rank().checked_sub(1)?;
    if packed_sh.dims[..last] != x_sh.dims[..last]
        || packed_sh.dims[last] != x_sh.dims[last].checked_mul(2)?
    {
        return None;
    }

    let mut replaced_nodes = sw_nodes;
    replaced_nodes.extend(&view_nodes);
    replaced_nodes.push(bq_id);
    let rep_set: HashSet<NodeId> = replaced_nodes.iter().copied().collect();
    // Internal SwiGLU / view nodes must not escape; `sw_val` itself may escape via `keep_activation=true`.
    if replaced_nodes.iter().any(|&nid| {
        nid != bq_id
            && graph
                .node(nid)
                .results
                .iter()
                .any(|&r| r != sw_val && index.escapes(r, &rep_set))
    }) {
        return None;
    }
    let sw_escapes = index.escapes(sw_val, &rep_set);
    // Under `has_live=true`, `block_quantize` zeroes rows `>= live` before writing `p_kept`,
    // which would clobber an escaping `rime.swiglu` activation on inactive rows.
    if parsed.has_live && sw_escapes {
        return None;
    }
    if !is_region_cycle_free(
        graph,
        index,
        &replaced_nodes,
        std::iter::once(packed_in).chain(bq_node.operands[1..].iter().copied()),
    ) {
        return None;
    }

    let mut attrs = bq_attrs.to_vec();
    match parsed.format {
        BlockQuantFormat::MxFp8 => {
            set_attr(&mut attrs, "fused_gated_swiglu", AttrVal::Bool(true));
            set_attr(&mut attrs, "input_parts", AttrVal::I64(2));
        }
        BlockQuantFormat::NvFp4 => {
            if parsed.has_live || parsed.batched || x_sh.rank() != 2 {
                return None;
            }
            let prog = build_swiglu_hook_program(x_sh.dtype)?;
            validate_row_program(&prog, 2, target).ok()?;
            set_attr(&mut attrs, "prologue", AttrVal::Str(prog.canonical()));
            set_attr(&mut attrs, "input_parts", AttrVal::I64(2));
        }
    }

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

    let mut results = graph.bound_slots(&bq_node.results);
    if options.accurate || parsed.accurate {
        set_attr(&mut attrs, "accurate", AttrVal::Bool(true));
    }
    if sw_uses_pdl {
        set_attr(&mut attrs, "uses_pdl", AttrVal::Bool(true));
    }
    if sw_escapes {
        results.push(graph.bound_slot(sw_val));
        set_attr(&mut attrs, "keep_activation", AttrVal::Bool(true));
    }

    Some(finish_block_quantize_replacement(
        bq_id, replaced_nodes, attrs, (operands, results), target, (x_sh.byte_size().unwrap_or(0), sw_escapes),
    ))
}

// ------------------------------------------------------------------------------------------------
// 4. 1-Part & Packed 2-Part Elementwise Prologue -> `rime.block_quantize(prologue=...)`
// ------------------------------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn try_fuse_block_quantize_prologue(
    graph: &Graph, index: &GraphIndex, target: NvidiaTargetFacts, options: &RewriteOptions,
    claimed: &HashSet<NodeId>, bq_id: NodeId, bq_attrs: &[(String, AttrVal)],
) -> Option<Replacement> {
    let parsed = parse_block_quantize_attrs(bq_attrs)?;
    // `has_live` zeroes `x` before running `prologue`, which changes non-zero-preserving prologues
    // (or `0 * NaN` sides) on inactive rows.
    if parsed.has_live {
        return None;
    }
    let expected_results = if parsed.decoded_dtype.is_some() {
        1
    } else if parsed.per_row_46_mae {
        3
    } else {
        2
    };
    let bq_node = graph.node(bq_id);
    if bq_node.operands.is_empty() || bq_node.results.len() != expected_results {
        return None;
    }
    let x_val = bq_node.operands[0];
    let x_sh = graph.value_shape(x_val);
    x_sh.dtype.to_row_io_dtype()?;
    let is_batched = parsed.batched || x_sh.rank() == 3;
    if is_batched {
        if x_sh.rank() != 3 || parsed.per_row_46_mae {
            return None;
        }
    } else if x_sh.rank() != 2 {
        return None;
    }
    let grid = TileGrid::from_shape(x_sh)?;
    let x_escapes = index.is_graph_output(x_val) || index.users_of(x_val) != [bq_id];
    let allow_escape = parsed.decoded_dtype.is_none() && parsed.kept_dtype.is_none();
    if x_escapes && !allow_escape {
        return None;
    }

    let pro_ctx = RowPrologueCtx {
        graph, index, target, claimed, anchor_id: bq_id, grid: &grid, extra_operands: &bq_node.operands[1..],
    };
    let (pro, input_parts) = if !is_batched
        && let Some(two) = capture_packed_two_part_row_prologue(&pro_ctx, x_val, allow_escape)
    {
        (two, 2u32)
    } else {
        let one = capture_row_prologue(&pro_ctx, x_val, allow_escape)?;
        if is_batched && !one.compiled.sides.is_empty() {
            return None;
        }
        (one, 1u32)
    };

    let mut replaced_nodes = pro.nodes;
    replaced_nodes.push(bq_id);
    let mut operands = graph.bound_slots(&bq_node.operands);
    operands[0] = graph.bound_slot(pro.root_val);
    operands.extend(pro.compiled.sides);
    let mut results = graph.bound_slots(&bq_node.results);
    let mut attrs = bq_attrs.to_vec();
    set_attr(&mut attrs, "prologue", AttrVal::Str(pro.compiled.program.canonical()));
    if options.accurate || parsed.accurate {
        set_attr(&mut attrs, "accurate", AttrVal::Bool(true));
    }
    if input_parts > 1 {
        set_attr(&mut attrs, "input_parts", AttrVal::I64(i64::from(input_parts)));
    }
    if x_escapes {
        let root_dt = graph.value_shape(pro.root_val).dtype;
        results.push(graph.bound_slot(x_val));
        set_attr(&mut attrs, "keep_activation", AttrVal::Bool(true));
        if x_sh.dtype != root_dt {
            let tag = x_sh.dtype.to_row_io_dtype()?.tag();
            set_attr(&mut attrs, "kept_dtype", AttrVal::Str(tag.to_owned()));
        }
    }

    Some(finish_block_quantize_replacement(
        bq_id, replaced_nodes, attrs, (operands, results), target, (x_sh.byte_size().unwrap_or(0), x_escapes),
    ))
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
    fn paired_checkpoint_projects_dead_aliases_and_side_bindings() {
        use rime_schedule::hook_ir::{Dtype as H, Index};
        let mut g = Graph::default();
        let shape = Shape::new(Dtype::Bf16, [32, 32]);
        let inputs: Vec<_> = (0..4).map(|i| g.add_param(i, shape.clone())).collect();
        let mut b = HookBuilder::new(2);
        let gate = b.lane(0).unwrap();
        let up = b.lane(1).unwrap();
        let discarded = b.side(H::Bf16, Index::ELEMENT).unwrap();
        let extra = b.side(H::Bf16, Index::ELEMENT).unwrap();
        let x = b.binary(HookBinary::Add, gate, discarded).unwrap();
        let y = b.binary(HookBinary::Mul, gate, up).unwrap();
        let kept = b.binary(HookBinary::Add, y, extra).unwrap();
        b.output(x, H::Bf16).unwrap();
        b.output(up, H::Bf16).unwrap();
        b.output(kept, H::Bf16).unwrap();
        let hook = b.finish().unwrap().canonical();
        let attrs = vec![("hook".into(), AttrVal::Str(hook.clone()))];
        let op = Op::Composite { name: "rime.gemm".into(), version: 1, attrs };
        let first = g.add_node(op.clone(), inputs.clone(), vec![shape.clone(); 3]);
        let (alias, _) = g.push_node(Op::Reshape, vec![first[0]], vec![Shape::new(Dtype::Bf16, [1024])]);
        let replay = g.add_node(op, inputs.clone(), vec![shape; 3]);
        g.outputs = vec![first[2], replay[0], replay[1], replay[2]];
        let rewrites = fuse_post_boundaries(&g, &GraphIndex::build(&g), b300_facts(),
            &RewriteOptions::default(), &|_| true, &mut HashSet::new());
        let [rep] = rewrites.as_slice() else { panic!("only the checkpoint needs projection: {rewrites:?}") };
        assert!(rep.replaced_nodes.contains(&alias));
        assert_eq!(rep.results, g.bound_slots(&[first[2]]));
        assert_eq!(rep.operands, g.bound_slots(&[inputs[0], inputs[1], inputs[3]]));
        let p = HookProgram::parse(attr_str(&rep.attrs, "hook").unwrap()).unwrap();
        assert_eq!((p.lanes(), p.sides().len(), p.outputs().len()), (2, 1, 1));
    }

    #[test]
    fn residual_adjoint_rounds_before_a_private_add_and_respects_aliases() {
        use rime_schedule::hook_ir::{Dtype as H, Node};
        let mut g = Graph::default();
        let shape = Shape::new(Dtype::Bf16, [16,32]);
        let src = g.add_param(0, shape.clone());
        let prior = g.add_param(1, shape.clone());
        let prior_view = g.add_node(Op::Reshape, vec![prior], vec![Shape::new(Dtype::Bf16, [512])])[0];
        let mut b = HookBuilder::new(1);
        let x = b.lane(0).unwrap();
        b.output(x, H::Bf16).unwrap();
        let attrs = vec![("hook".into(), AttrVal::Str(b.finish().unwrap().canonical()))];
        let y = g.add_node(Op::Composite { name: "rime.row_norm_bwd".into(), version: 1, attrs },
            vec![src], vec![shape.clone(), shape]);
        let view = g.add_node(Op::Reshape, vec![y[1]], vec![Shape::new(Dtype::Bf16, [512])])[0];
        let sum = g.add_node(Op::Binary(BinaryOp::Add), vec![view, prior_view], vec![Shape::new(Dtype::Bf16, [512])])[0];
        g.outputs = vec![sum, y[0]];
        let rewrite = |g: &Graph| fuse_post_boundaries(g, &GraphIndex::build(g), b300_facts(),
            &RewriteOptions::default(), &|_| true, &mut HashSet::new());
        let reps = rewrite(&g);
        let [rep] = reps.as_slice() else { panic!("private adjoint was not folded: {reps:?}") };
        assert_eq!(rep.operands[1].value, Some(prior_view));
        assert_eq!(rep.results[0].value, Some(y[0]));
        assert_eq!(rep.results[1].value, Some(sum));
        let p = HookProgram::parse(attr_str(&rep.attrs, "hook").unwrap()).unwrap();
        let Node::Binary(HookBinary::Add, a, b) = p.nodes()[p.outputs()[0].value.index()] else { panic!("missing sum") };
        assert!(matches!((p.nodes()[a.index()], p.nodes()[b.index()]),
            (Node::Round(H::Bf16,_), Node::Side(0)) | (Node::Side(0), Node::Round(H::Bf16,_))));
        g.outputs.push(prior);
        assert!(rewrite(&g).is_empty());
        g.outputs.pop();
        g.outputs.push(y[1]);
        assert!(rewrite(&g).is_empty());
    }

    #[test]
    fn source_sum_slots_are_not_word_sized_masks() {
        let mut g = Graph::default();
        let shape = Shape::new(Dtype::F16, [8,8]);
        let prior = g.add_param(0, shape.clone());
        let (id, values) = g.push_node(Op::Composite { name: "rime.mixed_sources".into(), version: 1, attrs: vec![] },
            vec![], vec![shape.clone(); 67]);
        let (add, sum) = g.push_node(Op::Binary(BinaryOp::Add), vec![values[65], prior], vec![shape]);
        g.outputs = sum.clone();
        let index = GraphIndex::build(&g);
        assert_eq!(source_sums(&g, &index, &HashSet::new(), id, 0..values.len()),
            [SourceSum { slot: 65, prior, result: sum[0], absorbed: vec![add] }]);
        assert!(source_sums(&g, &index, &HashSet::from([add]), id, 0..values.len()).is_empty());
    }

    fn attr_i64(attrs: &[(String, AttrVal)], key: &str) -> Option<i64> {
        match find_attr(attrs, key)? {
            AttrVal::I64(i) => Some(*i),
            _ => None,
        }
    }

    fn attr_f64(attrs: &[(String, AttrVal)], key: &str) -> Option<f64> {
        attrs.iter().find_map(|(k, v)| match (k.as_str(), v) {
            (k0, AttrVal::F64(f)) if k0 == key => Some(*f),
            _ => None,
        })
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

        // 3. `rounded_to` and `transpose=true` decline SwiGLU folding into `block_quantize` so
        //    pre-op vs post-op rounding and kernel constraints hold; NVFP4 fuses via 2-part prologue.
        for bad_attrs in [
            vec![("format", AttrVal::Str("mxfp8".into())), ("rounded_to", AttrVal::Str("bf16".into()))],
            vec![("format", AttrVal::Str("mxfp8".into())), ("transpose", AttrVal::Bool(true))],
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
            let mut g = Graph::default();
            let x = g.add_param(0, Shape::new(Dtype::Bf16, [128, 512]));
            let (_, bq) = add_packed_swiglu_mxfp8(
                &mut g, x, 128, 256,
                vec![("format".into(), AttrVal::Str("nvfp4".into())), ("tensor_scale".into(), AttrVal::F64(0.5))],
            );
            g.outputs = bq;
            let plan = rewrite_graph(&g, b300_facts(), &RewriteOptions::default());
            assert_eq!(plan.replacements.len(), 1);
            assert_eq!(attr_i64(&plan.replacements[0].attrs, "input_parts"), Some(2));
            assert!(attr_str(&plan.replacements[0].attrs, "prologue").is_some());
            assert_eq!(attr_bool(&plan.replacements[0].attrs, "fused_gated_swiglu"), None);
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
            #[derive(Clone, Copy)]
            enum NarrowCase { Plain, PresetKeepsUngated, StepCKeepsUngated }
            let build_narrow = |q_dt: Dtype, cast_dt: Dtype, case: NarrowCase| {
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
                let gate = matches!(case, NarrowCase::PresetKeepsUngated | NarrowCase::StepCKeepsUngated)
                    .then(|| g.add_param(3, Shape::new(q_dt, [2, 128, 8, 64])));
                if matches!(case, NarrowCase::PresetKeepsUngated) {
                    ops.push(gate.unwrap());
                    attrs.push(("gate".into(), AttrVal::Str("sigmoid".into())));
                    attrs.push(("keeps_ungated".into(), AttrVal::Bool(true)));
                    res.push(Shape::new(Dtype::F32, [2, 128, 8, 64]));
                }
                let attn = g.add_node(Op::Composite { name: "rime.attention".into(), version: 1, attrs }, ops, res);
                let out_f32 = if matches!(case, NarrowCase::StepCKeepsUngated) {
                    let gf = g.add_node(Op::Convert, vec![gate.unwrap()], vec![Shape::new(Dtype::F32, [2, 128, 8, 64])])[0];
                    let gs = g.add_node(Op::Unary(UnaryOp::Sigmoid), vec![gf], vec![Shape::new(Dtype::F32, [2, 128, 8, 64])])[0];
                    g.add_node(Op::Binary(BinaryOp::Mul), vec![attn[0], gs], vec![Shape::new(Dtype::F32, [2, 128, 8, 64])])[0]
                } else {
                    attn[0]
                };
                let cast = g.add_node(Op::Convert, vec![out_f32], vec![Shape::new(cast_dt, [2, 128, 8, 64])])[0];
                g.outputs = match case {
                    NarrowCase::Plain => vec![cast, attn[1], attn[2]],
                    NarrowCase::PresetKeepsUngated => vec![cast, attn[1], attn[2], attn[3]],
                    NarrowCase::StepCKeepsUngated => vec![cast, attn[0], attn[1], attn[2]],
                };
                g
            };
            let ok_bf16 = rewrite_graph(&build_narrow(Dtype::Bf16, Dtype::Bf16, NarrowCase::Plain), b300_facts(), &RewriteOptions::default());
            assert_eq!(ok_bf16.replacements.len(), 1);
            assert_eq!(attr_str(&ok_bf16.replacements[0].attrs, "output_dtype"), Some("bf16"));
            assert_eq!(ok_bf16.replacements[0].results[0].dtype, Dtype::Bf16);
            // Mismatched narrow dtype (F16 on BF16 Q) and pre-set `keeps_ungated=true` both decline.
            assert!(rewrite_graph(&build_narrow(Dtype::Bf16, Dtype::F16, NarrowCase::Plain), b300_facts(), &RewriteOptions::default()).replacements.is_empty());
            assert!(rewrite_graph(&build_narrow(Dtype::Bf16, Dtype::Bf16, NarrowCase::PresetKeepsUngated), b300_facts(), &RewriteOptions::default()).replacements.is_empty());
            // Step C setting `keeps_ungated=true` (escaping ungated O) + trailing cast on gated O:
            // Step C fuses the gate while Step D declines narrowing so `O_ungated` stays F32.
            let step_c = rewrite_graph(&build_narrow(Dtype::Bf16, Dtype::Bf16, NarrowCase::StepCKeepsUngated), b300_facts(), &RewriteOptions::default());
            assert_eq!(step_c.replacements.len(), 1);
            let rep = &step_c.replacements[0];
            assert_eq!(attr_str(&rep.attrs, "gate"), Some("sigmoid"));
            assert_eq!(attr_bool(&rep.attrs, "keeps_ungated"), Some(true));
            assert_eq!(attr_str(&rep.attrs, "output_dtype"), None);
            assert_eq!(rep.results[0].dtype, Dtype::F32);
        }
        // 6. Chained `rime.recurrence_step_staged` (gated RMSNorm F32 -> trailing BF16 cast) and
        //    negative guards on `norm_rounded=true` & `depthwise_conv1d_fwd` (`has_valid=true`, `piece_heads`).
        {
            let build_staged = |gate_form: &str, step_out_dt: Dtype, dormant_gate_first: bool| {
                let mut g = Graph::default();
                let q = g.add_param(0, Shape::new(Dtype::Bf16, [2, 1, 4, 64]));
                let k = g.add_param(1, Shape::new(Dtype::Bf16, [2, 1, 4, 64]));
                let v = g.add_param(2, Shape::new(Dtype::Bf16, [2, 1, 4, 64]));
                let st = g.add_param(3, Shape::new(Dtype::F32, [2, 4, 64, 64]));
                let dec = g.add_param(4, Shape::new(Dtype::F32, [2, 1, 4]));
                let beta = g.add_param(5, Shape::new(Dtype::F32, [2, 1, 4]));
                let z = g.add_param(6, Shape::new(Dtype::Bf16, [8, 64]));
                let w = g.add_param(7, Shape::new(Dtype::F32, [64]));
                let mut s_attrs = vec![
                    ("decay".into(), AttrVal::Str("per_head".into())),
                    ("delta_rule".into(), AttrVal::Bool(true)),
                    ("has_output".into(), AttrVal::Bool(true)),
                    ("last_only".into(), AttrVal::Bool(true)),
                ];
                if dormant_gate_first {
                    s_attrs.push(("gate_first".into(), AttrVal::Bool(true)));
                    s_attrs.push(("norm_round_in".into(), AttrVal::Bool(true)));
                }
                let step = g.add_node(
                    Op::Composite { name: "rime.recurrence_step_staged".into(), version: 1, attrs: s_attrs },
                    vec![q, k, v, st, dec, beta],
                    vec![Shape::new(step_out_dt, [2, 1, 4, 64]), Shape::new(Dtype::F32, [2, 4, 64, 64])],
                );
                let flat = g.add_node(Op::Reshape, vec![step[0]], vec![Shape::new(step_out_dt, [8, 64])]);
                let norm = g.add_node(
                    Op::Composite {
                        name: "rime.row_norm_fwd".into(),
                        version: 1,
                        attrs: vec![
                            ("kind".into(), AttrVal::Str("rmsnorm".into())),
                            ("gate_form".into(), AttrVal::Str(gate_form.into())),
                            ("eps".into(), AttrVal::F64(1e-6)),
                        ],
                    },
                    vec![flat[0], w, z],
                    vec![Shape::new(Dtype::F32, [8, 64]), Shape::new(Dtype::F32, [8])],
                );
                let cast = g.add_node(Op::Convert, vec![norm[0]], vec![Shape::new(Dtype::Bf16, [8, 64])]);
                g.outputs = vec![cast[0], step[1]];
                g
            };
            // `gate_after` overwrites dormant `gate_first=true`/`norm_round_in=true` and chains BF16 cast.
            let ok = rewrite_graph(&build_staged("gate_after", Dtype::F32, true), b300_facts(), &RewriteOptions::default());
            assert_eq!(ok.replacements.len(), 1);
            let rep = &ok.replacements[0];
            assert_eq!(rep.composite_name, "rime.recurrence_step_staged");
            assert_eq!(attr_bool(&rep.attrs, "has_gated_rmsnorm"), Some(true));
            assert_eq!(attr_bool(&rep.attrs, "gate_first"), Some(false));
            assert_eq!(attr_bool(&rep.attrs, "norm_round_in"), Some(false));
            assert_eq!(attr_bool(&rep.attrs, "norm_rounded"), Some(false));
            assert_eq!(rep.results[0].dtype, Dtype::Bf16);
            assert_eq!(rep.replaced_nodes.len(), 4);

            // `gate_first_rounded` sets `norm_rounded=true` so Step B declines trailing BF16 narrowing.
            let rounded = rewrite_graph(&build_staged("gate_first_rounded", Dtype::F32, false), b300_facts(), &RewriteOptions::default());
            assert_eq!(rounded.replacements.len(), 1);
            assert_eq!(attr_bool(&rounded.replacements[0].attrs, "norm_rounded"), Some(true));
            assert_eq!(rounded.replacements[0].results[0].dtype, Dtype::F32);
            assert_eq!(rounded.replacements[0].replaced_nodes.len(), 3);

            // BF16 Q/K/V -> F16 readout -> gated norm must decline on `rime.recurrence_step_staged`
            // (`step.rs:3480` rounds to `io_dtype`, not F16); only downstream `row_norm_fwd` cast may run.
            let mismatched = rewrite_graph(
                &build_staged("gate_first", Dtype::F16, false),
                b300_facts(),
                &RewriteOptions::default(),
            );
            assert!(
                !mismatched
                    .replacements
                    .iter()
                    .any(|r| r.composite_name == "rime.recurrence_step_staged"),
                "mismatched F16 readout must not fuse into BF16 recurrence_step_staged: {:?}",
                mismatched.replacements
            );

            // Normalized conv (`piece_heads=[64]`) declines post-conv SiLU fusion.
            let mut gc = Graph::default();
            let x = gc.add_param(0, Shape::new(Dtype::Bf16, [2, 64, 128]));
            let wt = gc.add_param(1, Shape::new(Dtype::F32, [128, 4]));
            let cv = gc.add_node(
                Op::Composite {
                    name: "rime.depthwise_conv1d_fwd".into(),
                    version: 1,
                    attrs: vec![("piece_heads".into(), AttrVal::I64List(vec![64]))],
                },
                vec![x, wt],
                vec![Shape::new(Dtype::F32, [2, 64, 128])],
            );
            let silu = gc.add_node(Op::Unary(UnaryOp::Silu), vec![cv[0]], vec![Shape::new(Dtype::F32, [2, 64, 128])]);
            gc.outputs = silu;
            assert!(rewrite_graph(&gc, b300_facts(), &RewriteOptions::default()).replacements.is_empty());

            // Masked conv (`has_valid=true`) must keep external bias external (mask zeros invalid tokens
            // after bias), while still permitting SiLU (`SiLU(0) == 0`).
            let mut gm = Graph::default();
            let xm = gm.add_param(0, Shape::new(Dtype::Bf16, [2, 64, 128]));
            let wtm = gm.add_param(1, Shape::new(Dtype::F32, [128, 4]));
            let valid = gm.add_param(2, Shape::new(Dtype::S32, [2, 64]));
            let bias = gm.add_param(3, Shape::new(Dtype::F32, [128]));
            let cvm = gm.add_node(
                Op::Composite {
                    name: "rime.depthwise_conv1d_fwd".into(),
                    version: 1,
                    attrs: vec![("has_valid".into(), AttrVal::Bool(true))],
                },
                vec![xm, wtm, valid],
                vec![Shape::new(Dtype::F32, [2, 64, 128])],
            );
            let bb = gm.add_node(Op::Broadcast { dims: vec![2] }, vec![bias], vec![Shape::new(Dtype::F32, [2, 64, 128])]);
            let added = gm.add_node(Op::Binary(BinaryOp::Add), vec![cvm[0], bb[0]], vec![Shape::new(Dtype::F32, [2, 64, 128])]);
            gm.outputs = added;
            assert!(rewrite_graph(&gm, b300_facts(), &RewriteOptions::default()).replacements.is_empty());
        }
    }

    #[test]
    fn fuses_raw_split_and_packed_swiglu_with_optional_narrow_cast() {
        let dot_kn = DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![0] };
        let add_raw_swiglu = |g: &mut Graph, gate: ValueId, up: ValueId, dot_dt: Dtype, narrow_bf16: bool| {
            let (gf, uf) = if dot_dt == Dtype::F32 {
                (gate, up)
            } else {
                (
                    g.add_node(Op::Convert, vec![gate], vec![Shape::new(Dtype::F32, [128, 256])])[0],
                    g.add_node(Op::Convert, vec![up], vec![Shape::new(Dtype::F32, [128, 256])])[0],
                )
            };
            let sig = g.add_node(Op::Unary(UnaryOp::Sigmoid), vec![gf], vec![Shape::new(Dtype::F32, [128, 256])])[0];
            let silu = g.add_node(Op::Binary(BinaryOp::Mul), vec![gf, sig], vec![Shape::new(Dtype::F32, [128, 256])])[0];
            let sw = g.add_node(Op::Binary(BinaryOp::Mul), vec![silu, uf], vec![Shape::new(Dtype::F32, [128, 256])])[0];
            if narrow_bf16 {
                g.add_node(Op::Convert, vec![sw], vec![Shape::new(Dtype::Bf16, [128, 256])])[0]
            } else {
                sw
            }
        };

        // 1. Split `Dot(F32)` and `Dot(Bf16)` -> raw `silu(g) * u` -> `Convert(Bf16)` fuse into
        //    one `rime.gemm(b_parts=2, epilogue="swiglu", hook=...)` with NO `round_pre_act`: the
        //    2-lane hook preserves the exact HLO rounding sequence (rounding `lane 0`/`lane 1`
        //    only when dot outputs were `Bf16`, never rounding intermediate `silu(g)`).
        //    An escaping gate or `recognize_patterns=false` refuses raw SwiGLU fusion.
        let make_split_dots = |dot_dt: Dtype| {
            let mut g = Graph::default();
            let a = g.add_param(0, Shape::new(Dtype::Bf16, [128, 256]));
            let wg = g.add_param(1, Shape::new(Dtype::Bf16, [256, 256]));
            let wu = g.add_param(2, Shape::new(Dtype::Bf16, [256, 256]));
            let dg = g.add_node(Op::Dot(dot_kn.clone()), vec![a, wg], vec![Shape::new(dot_dt, [128, 256])])[0];
            let du = g.add_node(Op::Dot(dot_kn.clone()), vec![a, wu], vec![Shape::new(dot_dt, [128, 256])])[0];
            (g, dg, du)
        };
        let build_split = |dot_dt: Dtype, escape_gate: bool| {
            let (mut g, dg, du) = make_split_dots(dot_dt);
            let out = add_raw_swiglu(&mut g, dg, du, dot_dt, true);
            g.outputs = if escape_gate { vec![out, dg] } else { vec![out] };
            (g, out)
        };
        for (dot_dt, expect_seed_round) in [(Dtype::F32, false), (Dtype::Bf16, true)] {
            let (g, out) = build_split(dot_dt, false);
            let plan = rewrite_graph(&g, b300_facts(), &RewriteOptions::default());
            assert_eq!(plan.replacements.len(), 1, "dot_dt={dot_dt:?}: {plan:?}");
            let rep = &plan.replacements[0];
            assert_eq!(rep.composite_name, "rime.gemm");
            assert_eq!(attr_i64(&rep.attrs, "b_parts"), Some(2));
            assert_eq!(attr_str(&rep.attrs, "epilogue"), Some("swiglu"));
            assert_eq!(attr_bool(&rep.attrs, "round_pre_act"), None);
            let hook = rime_ptx::codegen::hooks::Program::parse(
                attr_str(&rep.attrs, "hook").expect("raw swiglu must emit 2-lane hook"),
            )
            .expect("valid hook");
            assert_eq!(hook.lanes(), 2);
            assert_eq!(
                hook.reads_lane_rounded_alone(0, rime_ptx::codegen::hooks::Dtype::Bf16),
                expect_seed_round
            );
            assert_eq!(
                hook.reads_lane_rounded_alone(1, rime_ptx::codegen::hooks::Dtype::Bf16),
                expect_seed_round
            );
            assert_eq!(rep.results[0].value, Some(out));
            assert_eq!(rep.results[0].dtype, Dtype::Bf16);
        }
        {
            let (g, _) = build_split(Dtype::F32, true);
            let plan = rewrite_graph(&g, b300_facts(), &RewriteOptions::default());
            assert!(
                !plan.replacements.iter().any(|r| attr_str(&r.attrs, "epilogue") == Some("swiglu")),
                "escaping gate must refuse fused swiglu epilogue: {plan:?}"
            );
            let (g_no_rec, _) = build_split(Dtype::F32, false);
            let no_rec = RewriteOptions { recognize_patterns: false, ..RewriteOptions::default() };
            let plan_no_rec = rewrite_graph(&g_no_rec, b300_facts(), &no_rec);
            assert!(
                !plan_no_rec.replacements.iter().any(|r| attr_str(&r.attrs, "epilogue") == Some("swiglu")),
                "recognize_patterns=false must skip raw swiglu boundary fusion: {plan_no_rec:?}"
            );
        }

        // 2. Packed `Dot(F32|Bf16, [128, 512])` -> half-slices -> raw `silu(g) * u` -> `Convert(Bf16)`
        //    fuses into one hooked 2-lane `rime.gemm(epilogue="swiglu")` with `round_pre_act` unset.
        for (dot_dt, expect_seed_round) in [(Dtype::F32, false), (Dtype::Bf16, true)] {
            let mut g = Graph::default();
            let a = g.add_param(0, Shape::new(Dtype::Bf16, [128, 256]));
            let wp = g.add_param(1, Shape::new(Dtype::Bf16, [256, 512]));
            let dp = g.add_node(Op::Dot(dot_kn.clone()), vec![a, wp], vec![Shape::new(dot_dt, [128, 512])])[0];
            let s0 = g.add_node(
                Op::Slice { starts: vec![0, 0], limits: vec![128, 256], strides: vec![1, 1] },
                vec![dp],
                vec![Shape::new(dot_dt, [128, 256])],
            )[0];
            let s1 = g.add_node(
                Op::Slice { starts: vec![0, 256], limits: vec![128, 512], strides: vec![1, 1] },
                vec![dp],
                vec![Shape::new(dot_dt, [128, 256])],
            )[0];
            let out = add_raw_swiglu(&mut g, s0, s1, dot_dt, true);
            g.outputs = vec![out];

            let plan = rewrite_graph(&g, b300_facts(), &RewriteOptions::default());
            assert_eq!(plan.replacements.len(), 1, "packed raw swiglu dot_dt={dot_dt:?}: {plan:?}");
            let rep = &plan.replacements[0];
            assert_eq!(rep.composite_name, "rime.gemm");
            assert_eq!(attr_i64(&rep.attrs, "b_parts"), None);
            assert_eq!(attr_str(&rep.attrs, "epilogue"), Some("swiglu"));
            assert_eq!(attr_bool(&rep.attrs, "round_pre_act"), None);
            let hook = rime_ptx::codegen::hooks::Program::parse(
                attr_str(&rep.attrs, "hook").expect("packed raw swiglu must emit 2-lane hook"),
            )
            .expect("valid hook");
            assert_eq!(hook.lanes(), 2);
            assert_eq!(
                hook.reads_lane_rounded_alone(0, rime_ptx::codegen::hooks::Dtype::Bf16),
                expect_seed_round
            );
            assert_eq!(rep.operands.len(), 2);
            assert_eq!(rep.results[0].value, Some(out));
            assert_eq!(rep.results[0].dtype, Dtype::Bf16);
        }

        // 3. Non-unit or NaN numerators in `g * (c / (1 + exp(-g))) * u` must NOT match sigmoid.
        for bad_num in [1.0000005_f32, f32::NAN] {
            let (mut g, dg, du) = make_split_dots(Dtype::F32);
            let ng = g.add_node(Op::Unary(UnaryOp::Neg), vec![dg], vec![Shape::new(Dtype::F32, [128, 256])])[0];
            let eg = g.add_node(Op::Unary(UnaryOp::Exp), vec![ng], vec![Shape::new(Dtype::F32, [128, 256])])[0];
            let one = g.add_node(Op::Constant(ScalarConst::from_f32(1.0)), vec![], vec![Shape::new(Dtype::F32, [])])[0];
            let denom = g.add_node(Op::Binary(BinaryOp::Add), vec![one, eg], vec![Shape::new(Dtype::F32, [128, 256])])[0];
            let num = g.add_node(Op::Constant(ScalarConst::from_f32(bad_num)), vec![], vec![Shape::new(Dtype::F32, [])])[0];
            let sig = g.add_node(Op::Binary(BinaryOp::Div), vec![num, denom], vec![Shape::new(Dtype::F32, [128, 256])])[0];
            let silu = g.add_node(Op::Binary(BinaryOp::Mul), vec![dg, sig], vec![Shape::new(Dtype::F32, [128, 256])])[0];
            let sw = g.add_node(Op::Binary(BinaryOp::Mul), vec![silu, du], vec![Shape::new(Dtype::F32, [128, 256])])[0];
            g.outputs = vec![sw];

            let plan = rewrite_graph(&g, b300_facts(), &RewriteOptions::default());
            assert!(
                !plan.replacements.iter().any(|r| {
                    r.composite_name == "rime.swiglu"
                        || attr_str(&r.attrs, "epilogue") == Some("swiglu")
                }),
                "non-unit numerator {bad_num:?} must not match SwiGLU: {plan:?}"
            );
        }

        // 4. Standalone BF16 raw SwiGLU without intermediate SiLU rounding (widened F32 silu*up -> Bf16)
        //    or with native BF16 sigmoid rounding must NOT be rewritten to standalone `rime.swiglu`,
        //    which rounds F32 SiLU to BF16 before multiplying `up` (`rows/pointwise.rs:115-117`).
        for native_bf16 in [false, true] {
            let mut g = Graph::default();
            let gate = g.add_param(0, Shape::new(Dtype::Bf16, [128, 256]));
            let up = g.add_param(1, Shape::new(Dtype::Bf16, [128, 256]));
            let out = if native_bf16 {
                let sig = g.add_node(Op::Unary(UnaryOp::Sigmoid), vec![gate], vec![Shape::new(Dtype::Bf16, [128, 256])])[0];
                let silu = g.add_node(Op::Binary(BinaryOp::Mul), vec![gate, sig], vec![Shape::new(Dtype::Bf16, [128, 256])])[0];
                g.add_node(Op::Binary(BinaryOp::Mul), vec![silu, up], vec![Shape::new(Dtype::Bf16, [128, 256])])[0]
            } else {
                add_raw_swiglu(&mut g, gate, up, Dtype::Bf16, true)
            };
            g.outputs = vec![out];
            let plan = rewrite_graph(&g, b300_facts(), &RewriteOptions::default());
            assert!(
                plan.replacements.is_empty(),
                "native_bf16={native_bf16}: standalone raw SwiGLU with incompatible rounding must not become rime.swiglu: {plan:?}"
            );
        }
    }

    #[test]
    fn fuses_recurrence_bwd_dq_dh_cast_decode_merge_and_block_quantize_gaps() {
        // 1. `rime.recurrence_chunk_bwd_dq_dh(wide=true)` trailing BF16 cast on `results[2]` (`dV_new`).
        {
            let mut g = Graph::default();
            let (q, k, do_v) = (
                g.add_param(0, Shape::new(Dtype::Bf16, [1, 64, 2, 64])),
                g.add_param(1, Shape::new(Dtype::Bf16, [1, 64, 2, 64])),
                g.add_param(2, Shape::new(Dtype::Bf16, [1, 64, 2, 64])),
            );
            let dec = g.add_param(3, Shape::new(Dtype::F32, [1, 64, 2]));
            let dhf = g.add_param(4, Shape::new(Dtype::F32, [1, 2, 64, 64]));
            let bwd = g.add_node(
                Op::Composite {
                    name: "rime.recurrence_chunk_bwd_dq_dh".into(),
                    version: 1,
                    attrs: vec![
                        ("decay".into(), AttrVal::Str("per_head".into())), ("delta_rule".into(), AttrVal::Bool(false)),
                        ("has_state_out".into(), AttrVal::Bool(true)), ("wide".into(), AttrVal::Bool(true)),
                    ],
                },
                vec![q, k, do_v, dec, dhf],
                vec![
                    Shape::new(Dtype::F32, [1, 2, 1, 64, 64]), Shape::new(Dtype::F32, [1, 2, 64, 64]),
                    Shape::new(Dtype::F32, [1, 64, 2, 64]),
                ],
            );
            let cast = g.add_node(Op::Convert, vec![bwd[2]], vec![Shape::new(Dtype::Bf16, [1, 64, 2, 64])])[0];
            g.outputs = vec![bwd[0], bwd[1], cast];
            let plan = rewrite_graph(&g, b300_facts(), &RewriteOptions::default());
            assert_eq!(plan.replacements.len(), 1, "dq_dh cast: {plan:?}");
            let rep = &plan.replacements[0];
            assert_eq!(rep.composite_name, "rime.recurrence_chunk_bwd_dq_dh");
            assert_eq!(attr_bool(&rep.attrs, "wide"), Some(false));
            assert_eq!(rep.results[2].value, Some(cast));
            assert_eq!(rep.results[2].dtype, Dtype::Bf16);
        }

        // 2. `rime.attention_decode_merge`:
        //    (a) ungated F32 -> Bf16 narrow cast (direct and through `Sq == Hq == 1` `Reshape+Transpose`),
        //    (b) `Sq=1` (including `Sq == Hq == 1`) F32 merge -> 4D BSHD view (`Reshape+Transpose` and
        //        direct `Reshape`) -> 4D BSHD Bf16 gate -> `Convert(Bf16)` fuses cleanly,
        //    (c) rank-3 `Sq=4` F32 merge with BSHD-transposed Bf16 gate fuses while untransposed
        //        rank-3 `Sq=4` gate declines,
        //    (d) negative guards: already-BF16 merge -> 4D BSHD -> gate MUST decline (never erase
        //        declared BF16 rounding), `Sq=4, Hq=4` BSHD output transpose MUST decline, and
        //        F32 merge + BF16 gate with no trailing cast MUST decline.
        for wrap_sq1_hq1 in [false, true] {
            let mut g = Graph::default();
            let bh = if wrap_sq1_hq1 { 2u64 } else { 8u64 };
            let po = g.add_param(0, Shape::new(Dtype::F32, [bh, 1, 4, 64]));
            let plse = g.add_param(1, Shape::new(Dtype::F32, [bh, 1, 4]));
            let m = g.add_node(
                Op::Composite { name: "rime.attention_decode_merge".into(), version: 1, attrs: vec![] },
                vec![po, plse],
                vec![Shape::new(Dtype::F32, [bh, 1, 64]), Shape::new(Dtype::F32, [bh, 1])],
            );
            let cast = if wrap_sq1_hq1 {
                let r = g.add_node(Op::Reshape, vec![m[0]], vec![Shape::new(Dtype::F32, [2, 1, 1, 64])])[0];
                let t = g.add_node(Op::Transpose { perm: vec![0, 2, 1, 3] }, vec![r], vec![Shape::new(Dtype::F32, [2, 1, 1, 64])])[0];
                g.add_node(Op::Convert, vec![t], vec![Shape::new(Dtype::Bf16, [2, 1, 1, 64])])[0]
            } else {
                g.add_node(Op::Convert, vec![m[0]], vec![Shape::new(Dtype::Bf16, [bh, 1, 64])])[0]
            };
            g.outputs = vec![cast, m[1]];
            let plan = rewrite_graph(&g, b300_facts(), &RewriteOptions::default());
            assert_eq!(plan.replacements.len(), 1, "wrap_sq1_hq1={wrap_sq1_hq1}: {plan:?}");
            assert_eq!(plan.replacements[0].results[0].dtype, Dtype::Bf16);
            assert_eq!(plan.replacements[0].results[0].value, Some(cast));
        }
        for (sq, hq, merge_dt, direct_reshape, with_cast, expect_fuse) in [
            (1u64, 4u64, Dtype::F32, false, true, true),
            (1u64, 1u64, Dtype::F32, false, true, true),
            (1u64, 4u64, Dtype::F32, true, true, true),
            (1u64, 4u64, Dtype::Bf16, false, false, false),
            (4u64, 4u64, Dtype::F32, false, true, false),
            (1u64, 4u64, Dtype::F32, false, false, false),
        ] {
            let mut g = Graph::default();
            let bh = 2 * hq;
            let po = g.add_param(0, Shape::new(Dtype::F32, [bh, sq, 4, 64]));
            let plse = g.add_param(1, Shape::new(Dtype::F32, [bh, sq, 4]));
            let sinks = g.add_param(2, Shape::new(Dtype::F32, [hq]));
            let gate4 = g.add_param(3, Shape::new(Dtype::Bf16, [2, sq, hq, 64]));
            let m = g.add_node(
                Op::Composite {
                    name: "rime.attention_decode_merge".into(),
                    version: 1,
                    attrs: vec![("sinks".into(), AttrVal::Str("head".into()))],
                },
                vec![po, plse, sinks],
                vec![Shape::new(merge_dt, [bh, sq, 64]), Shape::new(Dtype::F32, [bh, sq])],
            );
            let o4 = if direct_reshape {
                g.add_node(Op::Reshape, vec![m[0]], vec![Shape::new(merge_dt, [2, sq, hq, 64])])[0]
            } else {
                let r = g.add_node(Op::Reshape, vec![m[0]], vec![Shape::new(merge_dt, [2, hq, sq, 64])])[0];
                g.add_node(Op::Transpose { perm: vec![0, 2, 1, 3] }, vec![r], vec![Shape::new(merge_dt, [2, sq, hq, 64])])[0]
            };
            let gf = g.add_node(Op::Convert, vec![gate4], vec![Shape::new(Dtype::F32, [2, sq, hq, 64])])[0];
            let gs = g.add_node(Op::Unary(UnaryOp::Sigmoid), vec![gf], vec![Shape::new(Dtype::F32, [2, sq, hq, 64])])[0];
            let out = if merge_dt == Dtype::Bf16 {
                let gs_bf = g.add_node(Op::Convert, vec![gs], vec![Shape::new(Dtype::Bf16, [2, sq, hq, 64])])[0];
                g.add_node(Op::Binary(BinaryOp::Mul), vec![o4, gs_bf], vec![Shape::new(Dtype::Bf16, [2, sq, hq, 64])])[0]
            } else {
                let mul = g.add_node(Op::Binary(BinaryOp::Mul), vec![o4, gs], vec![Shape::new(Dtype::F32, [2, sq, hq, 64])])[0];
                if with_cast {
                    g.add_node(Op::Convert, vec![mul], vec![Shape::new(Dtype::Bf16, [2, sq, hq, 64])])[0]
                } else {
                    mul
                }
            };
            g.outputs = vec![out, m[1]];
            let plan = rewrite_graph(&g, b300_facts(), &RewriteOptions::default());
            if expect_fuse {
                assert_eq!(plan.replacements.len(), 1, "sq={sq} hq={hq} direct={direct_reshape}: {plan:?}");
                let rep = &plan.replacements[0];
                assert_eq!(attr_str(&rep.attrs, "gate"), Some("sigmoid"));
                assert_eq!(rep.operands.len(), 4);
                assert_eq!(rep.operands[3].value, Some(gate4));
                assert_eq!(rep.operands[3].composite_dims, vec![2, sq, hq, 64]);
                assert_eq!(rep.results[0].dtype, Dtype::Bf16);
                assert_eq!(rep.results[0].composite_dims, vec![bh, sq, 64]);
                assert_eq!(rep.results[0].value, Some(out));
            } else {
                assert!(
                    plan.replacements.is_empty(),
                    "sq={sq} hq={hq} merge_dt={merge_dt:?} with_cast={with_cast} must decline: {plan:?}"
                );
            }
        }
        // Step A2 rank-3 `Sq=4`: BSHD-transposed gate fuses, untransposed 3D gate declines.
        for (bshd_gate, expect_fuse) in [(true, true), (false, false)] {
            let mut g = Graph::default();
            let po = g.add_param(0, Shape::new(Dtype::F32, [8, 4, 4, 64]));
            let plse = g.add_param(1, Shape::new(Dtype::F32, [8, 4, 4]));
            let sinks = g.add_param(2, Shape::new(Dtype::F32, [4]));
            let gate4 = g.add_param(3, Shape::new(Dtype::Bf16, [2, 4, 4, 64]));
            let m = g.add_node(
                Op::Composite {
                    name: "rime.attention_decode_merge".into(),
                    version: 1,
                    attrs: vec![("sinks".into(), AttrVal::Str("head".into()))],
                },
                vec![po, plse, sinks],
                vec![Shape::new(Dtype::F32, [8, 4, 64]), Shape::new(Dtype::F32, [8, 4])],
            );
            let gate3 = if bshd_gate {
                bshd_to_bhsd_3d(&mut g, gate4, Dtype::Bf16, 2, 4, 4, 64)
            } else {
                g.add_node(Op::Reshape, vec![gate4], vec![Shape::new(Dtype::Bf16, [8, 4, 64])])[0]
            };
            let gf = g.add_node(Op::Convert, vec![gate3], vec![Shape::new(Dtype::F32, [8, 4, 64])])[0];
            let gs = g.add_node(Op::Unary(UnaryOp::Sigmoid), vec![gf], vec![Shape::new(Dtype::F32, [8, 4, 64])])[0];
            let mul = g.add_node(Op::Binary(BinaryOp::Mul), vec![m[0], gs], vec![Shape::new(Dtype::F32, [8, 4, 64])])[0];
            let out = g.add_node(Op::Convert, vec![mul], vec![Shape::new(Dtype::Bf16, [8, 4, 64])])[0];
            g.outputs = vec![out, m[1]];
            let plan = rewrite_graph(&g, b300_facts(), &RewriteOptions::default());
            if expect_fuse {
                assert_eq!(plan.replacements.len(), 1, "rank-3 sq=4 bshd_gate=true: {plan:?}");
                assert_eq!(plan.replacements[0].operands[3].value, Some(gate4));
                assert_eq!(plan.replacements[0].operands[3].composite_dims, vec![2, 4, 4, 64]);
            } else {
                assert!(plan.replacements.is_empty(), "rank-3 sq=4 direct gate must decline: {plan:?}");
            }
        }

        // 3. `rime.block_quantize`:
        //    (a) `has_live=true` + escaping `rime.swiglu` must decline (inactive rows would write 0 to `p_kept`),
        //    (b) packed `rime.swiglu` -> `nvfp4 per_row_46_mae=true` fuses into `input_parts=2, prologue=...`,
        //    (c) packed `Slice` raw `silu(g)*u * route_weight[M, 1]` -> `nvfp4 per_row_46_mae=true`
        //        and `mxfp8 ceil_pow2_scale=true` (with escaping activation -> `keep_activation=true, kept_dtype="f32"`),
        //    (d) 3D `batched=true` side-free prologue fuses while 3D prologue with side declines.
        let add_swiglu_64 = |g: &mut Graph, x: ValueId| {
            g.add_node(
                Op::Composite { name: "rime.swiglu".into(), version: 1, attrs: vec![("layout".into(), AttrVal::Str("packed".into()))] },
                vec![x],
                vec![Shape::new(Dtype::Bf16, [64, 256])],
            )[0]
        };
        let pr46_shapes = || vec![Shape::new(Dtype::U8, [64, 128]), Shape::new(Dtype::F8E4M3Fn, [64, 16]), Shape::new(Dtype::F32, [64])];
        let pr46_attrs = || vec![("format".into(), AttrVal::Str("nvfp4".into())), ("per_row_46_mae".into(), AttrVal::Bool(true))];
        {
            let mut g = Graph::default();
            let x = g.add_param(0, Shape::new(Dtype::Bf16, [64, 512]));
            let live = g.add_param(1, Shape::new(Dtype::S32, [1]));
            let sw = add_swiglu_64(&mut g, x);
            let bq = g.add_node(
                Op::Composite {
                    name: "rime.block_quantize".into(),
                    version: 1,
                    attrs: vec![("format".into(), AttrVal::Str("mxfp8".into())), ("has_live".into(), AttrVal::Bool(true))],
                },
                vec![sw, live],
                vec![Shape::new(Dtype::F8E4M3Fn, [64, 256]), Shape::new(Dtype::F8E8M0Fnu, [64, 8])],
            );
            g.outputs = vec![bq[0], bq[1], sw];
            assert!(
                rewrite_graph(&g, b300_facts(), &RewriteOptions::default()).replacements.is_empty(),
                "has_live + escaping swiglu must decline"
            );
        }
        {
            let mut g = Graph::default();
            let x = g.add_param(0, Shape::new(Dtype::Bf16, [64, 512]));
            let sw = add_swiglu_64(&mut g, x);
            let bq = g.add_node(
                Op::Composite { name: "rime.block_quantize".into(), version: 1, attrs: pr46_attrs() },
                vec![sw],
                pr46_shapes(),
            );
            g.outputs = bq;
            let plan = rewrite_graph(&g, b300_facts(), &RewriteOptions::default());
            assert_eq!(plan.replacements.len(), 1);
            let rep = &plan.replacements[0];
            assert_eq!(attr_i64(&rep.attrs, "input_parts"), Some(2));
            assert!(attr_str(&rep.attrs, "prologue").is_some());
            assert_eq!(attr_bool(&rep.attrs, "fused_gated_swiglu"), None);
            assert_eq!(rep.operands[0].value, Some(x));
        }
        {
            let mut g = Graph::default();
            let packed = g.add_param(0, Shape::new(Dtype::Bf16, [64, 512]));
            let rw = g.add_param(1, Shape::new(Dtype::F32, [64]));
            let s0 = g.add_node(Op::Slice { starts: vec![0, 0], limits: vec![64, 256], strides: vec![1, 1] }, vec![packed], vec![Shape::new(Dtype::Bf16, [64, 256])])[0];
            let s1 = g.add_node(Op::Slice { starts: vec![0, 256], limits: vec![64, 512], strides: vec![1, 1] }, vec![packed], vec![Shape::new(Dtype::Bf16, [64, 256])])[0];
            let gf = g.add_node(Op::Convert, vec![s0], vec![Shape::new(Dtype::F32, [64, 256])])[0];
            let uf = g.add_node(Op::Convert, vec![s1], vec![Shape::new(Dtype::F32, [64, 256])])[0];
            let silu = g.add_node(Op::Unary(UnaryOp::Silu), vec![gf], vec![Shape::new(Dtype::F32, [64, 256])])[0];
            let prod = g.add_node(Op::Binary(BinaryOp::Mul), vec![silu, uf], vec![Shape::new(Dtype::F32, [64, 256])])[0];
            let rw_b = g.add_node(Op::Broadcast { dims: vec![0] }, vec![rw], vec![Shape::new(Dtype::F32, [64, 256])])[0];
            let act = g.add_node(Op::Binary(BinaryOp::Mul), vec![prod, rw_b], vec![Shape::new(Dtype::F32, [64, 256])])[0];
            let bq = g.add_node(
                Op::Composite { name: "rime.block_quantize".into(), version: 1, attrs: pr46_attrs() },
                vec![act],
                pr46_shapes(),
            );
            g.outputs = vec![bq[0], bq[1], bq[2], act];
            let plan = rewrite_graph(&g, b300_facts(), &RewriteOptions::default());
            assert_eq!(plan.replacements.len(), 1, "2-part routed nvfp4 pr46: {plan:?}");
            let rep = &plan.replacements[0];
            assert_eq!(attr_i64(&rep.attrs, "input_parts"), Some(2));
            assert_eq!(attr_bool(&rep.attrs, "keep_activation"), Some(true));
            assert_eq!(attr_str(&rep.attrs, "kept_dtype"), Some("f32"));
            assert_eq!(rep.operands.len(), 2);
            assert_eq!(rep.operands[0].value, Some(packed));
            assert_eq!(rep.operands[1].value, Some(rw));
            assert_eq!(rep.operands[1].composite_dims, vec![64]);
            assert_eq!(rep.results.len(), 4);
            assert_eq!(rep.results[3].value, Some(act));
        }
        {
            let mut g = Graph::default();
            let x = g.add_param(0, Shape::new(Dtype::Bf16, [2, 32, 128]));
            let y = g.add_node(Op::Unary(UnaryOp::Silu), vec![x], vec![Shape::new(Dtype::Bf16, [2, 32, 128])])[0];
            let bq = g.add_node(
                Op::Composite {
                    name: "rime.block_quantize".into(),
                    version: 1,
                    attrs: vec![("format".into(), AttrVal::Str("mxfp8".into())), ("batched".into(), AttrVal::Bool(true))],
                },
                vec![y],
                vec![Shape::new(Dtype::F8E4M3Fn, [2, 32, 128]), Shape::new(Dtype::F8E8M0Fnu, [2, 32, 4])],
            );
            g.outputs = bq;
            let plan = rewrite_graph(&g, b300_facts(), &RewriteOptions::default());
            assert_eq!(plan.replacements.len(), 1, "batched side-free prologue: {plan:?}");
            assert!(attr_str(&plan.replacements[0].attrs, "prologue").is_some());
            assert_eq!(plan.replacements[0].operands[0].value, Some(x));
        }

        // 4. `softplus2` matches `log2(1 + 2^x)` (NOT `softplus(x)^2`) and `output_scale` matches
        //    `O * (act(G) * scale)` without reassociating `(O * act(G)) * scale`.
        {
            let build_sp = |base2: bool, post_scale: bool, inner_scale: bool| {
                let mut g = Graph::default();
                let po = g.add_param(0, Shape::new(Dtype::F32, [8, 1, 4, 64]));
                let plse = g.add_param(1, Shape::new(Dtype::F32, [8, 1, 4]));
                let gate = g.add_param(2, Shape::new(Dtype::F32, [8, 1, 64]));
                let m = g.add_node(
                    Op::Composite { name: "rime.attention_decode_merge".into(), version: 1, attrs: vec![] },
                    vec![po, plse],
                    vec![Shape::new(Dtype::F32, [8, 1, 64]), Shape::new(Dtype::F32, [8, 1])],
                );
                let one = g.add_node(Op::Constant(ScalarConst::from_f32(1.0)), vec![], vec![Shape::new(Dtype::F32, [])])[0];
                let one_b = g.add_node(Op::Broadcast { dims: vec![] }, vec![one], vec![Shape::new(Dtype::F32, [8, 1, 64])])[0];
                let act = if base2 {
                    let e = g.add_node(Op::Unary(UnaryOp::Exp2), vec![gate], vec![Shape::new(Dtype::F32, [8, 1, 64])])[0];
                    let s = g.add_node(Op::Binary(BinaryOp::Add), vec![one_b, e], vec![Shape::new(Dtype::F32, [8, 1, 64])])[0];
                    g.add_node(Op::Unary(UnaryOp::Log2), vec![s], vec![Shape::new(Dtype::F32, [8, 1, 64])])[0]
                } else {
                    let e = g.add_node(Op::Unary(UnaryOp::Exp), vec![gate], vec![Shape::new(Dtype::F32, [8, 1, 64])])[0];
                    let s = g.add_node(Op::Binary(BinaryOp::Add), vec![one_b, e], vec![Shape::new(Dtype::F32, [8, 1, 64])])[0];
                    let sp = g.add_node(Op::Unary(UnaryOp::Log), vec![s], vec![Shape::new(Dtype::F32, [8, 1, 64])])[0];
                    g.add_node(Op::Binary(BinaryOp::Mul), vec![sp, sp], vec![Shape::new(Dtype::F32, [8, 1, 64])])[0]
                };
                let sc = g.add_node(Op::Constant(ScalarConst::from_f32(0.5)), vec![], vec![Shape::new(Dtype::F32, [])])[0];
                let sc_b = g.add_node(Op::Broadcast { dims: vec![] }, vec![sc], vec![Shape::new(Dtype::F32, [8, 1, 64])])[0];
                let factor = if inner_scale {
                    g.add_node(Op::Binary(BinaryOp::Mul), vec![act, sc_b], vec![Shape::new(Dtype::F32, [8, 1, 64])])[0]
                } else {
                    act
                };
                let mut out = g.add_node(Op::Binary(BinaryOp::Mul), vec![m[0], factor], vec![Shape::new(Dtype::F32, [8, 1, 64])])[0];
                if post_scale {
                    out = g.add_node(Op::Binary(BinaryOp::Mul), vec![out, sc_b], vec![Shape::new(Dtype::F32, [8, 1, 64])])[0];
                }
                g.outputs = vec![out, m[1]];
                g
            };
            // `O * (log2(1 + 2^g) * 0.5)` -> `gate="softplus2", output_scale=0.5`.
            let ok = rewrite_graph(&build_sp(true, false, true), b300_facts(), &RewriteOptions::default());
            assert_eq!(ok.replacements.len(), 1);
            assert_eq!(attr_str(&ok.replacements[0].attrs, "gate"), Some("softplus2"));
            assert_eq!(attr_f64(&ok.replacements[0].attrs, "output_scale"), Some(0.5));
            // `(O * log2(1 + 2^g)) * 0.5` -> fuses gate WITHOUT reassociating `output_scale`.
            let no_reassoc = rewrite_graph(&build_sp(true, true, false), b300_facts(), &RewriteOptions::default());
            assert_eq!(no_reassoc.replacements.len(), 1);
            assert_eq!(attr_str(&no_reassoc.replacements[0].attrs, "gate"), Some("softplus2"));
            assert_eq!(attr_f64(&no_reassoc.replacements[0].attrs, "output_scale"), None);
            // `O * (softplus(g)^2)` must NOT match `softplus2`.
            let sq_sp = rewrite_graph(&build_sp(false, false, false), b300_facts(), &RewriteOptions::default());
            assert!(sq_sp.replacements.is_empty(), "softplus(x)^2 must not match softplus2: {sq_sp:?}");
        }
    }
}
