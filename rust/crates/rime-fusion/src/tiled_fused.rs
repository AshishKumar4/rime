//! Arbitrary cross-template Tile-Graph fusion (`rime.tiled_fused`, `#![forbid(unsafe_code)]`).
//!
//! Recognizes adjacent producer -> [optional elementwise] -> consumer template chains across
//! Stage 5 (`rime-xla`) and Stage 6 (`rime-pjrt`):
//! - `Gemm -> [Elementwise] -> Gemm` (Blackwell TS TMEM or Hopper/Ampere SMEM handoff, optional
//!   intermediate materialization when escaping for backward)
//! - `RowReduce(RmsNorm) -> Gemm` (keeping normalized rows strictly on-chip)
//! - `Attention -> Gemm` (production rank-4 BHSD/BSHD multi-head/GQA/causal/sliding-window
//!   `rime.attention -> [Transpose] -> Reshape -> Gemm(W_o)` via `FlashSoftmaxFinalize`)
//! - `Recurrence -> Gemm` (production `schema.rs` `rime.recurrence_chunk_o -> Reshape -> Gemm(W_o)`
//!   on `[q, k, v_new, h_chunks, decay?, W_o] -> [Y, scores?, qg?]`)
//!
//! Every candidate is validated against `rime_schedule::fused_dag::build_tiled_fused_program`
//! (one single hardware/schedule source of truth) before entering the unified global MILP.

#![forbid(unsafe_code)]

use std::collections::{BTreeSet, HashSet};

use rime_facts::catalog::target_for_sm;
use rime_ptx::codegen::legalize::NvidiaTargetFacts;
use rime_schedule::fused_dag::{
    BridgePlacement, BridgeSpace, FusedBridge, FusedDecayKind, FusedOutputSlot, FusedReadout,
    FusedRecurrenceKind, FusedStage, FusedStageKind, FusedTensorSlot, FusedValueRef,
    TILED_FUSED_DAG_VERSION, TiledFusedDag, build_tiled_fused_program,
};
use rime_schedule::ir::{MemorySpace, ScalarDType, TargetCapabilities};
use rime_schedule::tile_graph::RowReduceMode;

use crate::RewriteOptions;
use crate::boundary_fusion::{attr_bool as opt_attr_bool, attr_str, find_attr};
use crate::hook_build::{TileGrid, compile_hook_subgraph};
use crate::ir::{AttrVal, Dtype, Graph, GraphIndex, NodeId, Op, Replacement, SlotShape, ValueId};

/// Canonical composite name for unified cross-template Tile-Graph fusions.
pub const COMPOSITE_TILED_FUSED_NAME: &str = "rime.tiled_fused";

/// Encodes a canonical [`TiledFusedDag`] (`"RTFD"` v1) as deterministic lowercase hex for
/// StableHLO/wire `String` attributes.
pub fn encode_dag_hex(dag: &TiledFusedDag) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let bytes = dag.encode();
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in &bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Decodes and validates a hex `"RTFD"` [`TiledFusedDag`] attribute.
pub fn decode_dag_hex(hex: &str) -> Result<TiledFusedDag, String> {
    let raw = hex.as_bytes();
    if !raw.len().is_multiple_of(2) || raw.is_empty() {
        return Err("dag_hex must be non-empty even-length hex".into());
    }
    let nibble = |c: u8| -> Result<u8, String> {
        match c {
            b'0'..=b'9' => Ok(c - b'0'),
            b'a'..=b'f' => Ok(c - b'a' + 10),
            b'A'..=b'F' => Ok(c - b'A' + 10),
            _ => Err(format!("invalid hex byte 0x{c:02x}")),
        }
    };
    let mut bytes = Vec::with_capacity(raw.len() / 2);
    for &[hi, lo] in raw.as_chunks::<2>().0 {
        bytes.push((nibble(hi)? << 4) | nibble(lo)?);
    }
    let dag = TiledFusedDag::decode(&bytes)?;
    dag.validate().map_err(|e| format!("{e:?}"))?;
    Ok(dag)
}

/// Derives schedule [`TargetCapabilities`] from catalog + per-device [`NvidiaTargetFacts`].
pub fn target_capabilities_for(facts: NvidiaTargetFacts) -> Option<TargetCapabilities> {
    let spec = target_for_sm(facts.target_sm).ok()?;
    let mut caps = TargetCapabilities::from_target_spec(&spec);
    caps.max_smem_bytes = caps.max_smem_bytes.min(u64::from(facts.max_smem_bytes));
    Some(caps)
}

pub fn fusion_to_scalar_dtype(dt: Dtype) -> Option<ScalarDType> {
    const MAP: &[(Dtype, ScalarDType)] = &[
        (Dtype::F32, ScalarDType::F32),
        (Dtype::F16, ScalarDType::F16),
        (Dtype::Bf16, ScalarDType::Bf16),
        (Dtype::F8E4M3Fn, ScalarDType::F8E4M3),
        (Dtype::F8E5M2, ScalarDType::F8E5M2),
        (Dtype::S32, ScalarDType::I32),
        (Dtype::U32, ScalarDType::U32),
        (Dtype::S8, ScalarDType::I8),
        (Dtype::F64, ScalarDType::F64),
        (Dtype::Pred, ScalarDType::Bool),
    ];
    MAP.iter().find_map(|&(f, s)| (f == dt).then_some(s))
}

fn slot_from_value(graph: &Graph, val: ValueId) -> Option<FusedTensorSlot> {
    let sh = graph.value_shape(val);
    Some(FusedTensorSlot { dtype: fusion_to_scalar_dtype(sh.dtype)?, shape: sh.dims.clone() })
}

/// Shared read-only context for one `fuse_tiled_regions` sweep.
struct TiledFusedCtx<'a> {
    graph: &'a Graph,
    index: &'a GraphIndex,
    target: NvidiaTargetFacts,
    caps: &'a TargetCapabilities,
    options: &'a RewriteOptions,
    admit: &'a dyn Fn(&Replacement) -> bool,
}

/// Parsed plain 2D matrix product (`[M, K] @ [K, N]` or `[M, K] @ [N, K]`).
struct PlainGemm2d {
    node_id: NodeId,
    lhs: ValueId,
    rhs: ValueId,
    out: ValueId,
    m: u64,
    n: u64,
    k: u64,
    transpose_b: bool,
    out_dtype: ScalarDType,
}

fn gemm_stage(
    g: &PlainGemm2d,
    lhs: FusedValueRef,
    rhs: FusedValueRef,
    result_dtype: ScalarDType,
) -> FusedStage {
    FusedStage {
        kind: FusedStageKind::Gemm {
            m: g.m,
            n: g.n,
            k: g.k,
            batch: 1,
            transpose_a: false,
            transpose_b: g.transpose_b,
            accum_dtype: ScalarDType::F32,
            cta_group: 1,
        },
        operands: vec![lhs, rhs],
        result_dtypes: vec![result_dtype],
        result_shapes: vec![vec![g.m, g.n]],
    }
}

fn fused_bridge(
    producer_stage: u32,
    consumer_stage: u32,
    handoff_dtype: ScalarDType,
    placement: BridgePlacement,
    space: BridgeSpace,
) -> FusedBridge {
    FusedBridge {
        producer_stage,
        producer_output: 0,
        consumer_stage,
        consumer_operand: 0,
        handoff_dtype,
        placement,
        space,
    }
}

fn parse_plain_gemm_2d(graph: &Graph, nid: NodeId) -> Option<PlainGemm2d> {
    let node = graph.node(nid);
    if node.operands.len() != 2 || node.results.len() != 1 {
        return None;
    }
    let (lhs, rhs, out) = (node.operands[0], node.operands[1], node.results[0]);
    let (lsh, rsh, osh) = (graph.value_shape(lhs), graph.value_shape(rhs), graph.value_shape(out));
    if lsh.rank() != 2 || rsh.rank() != 2 || osh.rank() != 2 {
        return None;
    }
    let out_dtype = fusion_to_scalar_dtype(osh.dtype)?;
    let transpose_b = match &node.op {
        Op::Dot(d) => {
            if !d.lhs_batch.is_empty() || !d.rhs_batch.is_empty() || d.lhs_contract.as_slice() != [1] {
                return None;
            }
            match d.rhs_contract.as_slice() {
                [0] => false,
                [1] => true,
                _ => return None,
            }
        }
        Op::Composite { name, version: 1, attrs } if name == "rime.gemm" => {
            let mm = crate::product_fusion::match_plain_gemm_composite(graph, nid, attrs, false)?;
            if mm.controls.requested_splits != 0
                || mm.controls.requested_tile_m != 0
                || mm.controls.requested_tile_n != 0
                || mm.controls.requested_tile_k != 0
                || mm.controls.requested_stages != 0
                || mm.controls.uses_clc
                || mm.controls.uses_pdl
                || mm.controls.deterministic
                || mm.controls.accurate
                || mm.controls.explicit
            {
                return None;
            }
            !mm.b_kn
        }
        _ => return None,
    };
    let m = lsh.dims[0];
    let k = lsh.dims[1];
    let n = if transpose_b { rsh.dims[0] } else { rsh.dims[1] };
    let rhs_k = if transpose_b { rsh.dims[1] } else { rsh.dims[0] };
    if rhs_k != k || osh.dims.as_slice() != [m, n] || m == 0 || n == 0 || k == 0 {
        return None;
    }
    Some(PlainGemm2d { node_id: nid, lhs, rhs, out, m, n, k, transpose_b, out_dtype })
}

fn two_stage_dag(
    inputs: Vec<FusedTensorSlot>,
    outputs: Vec<FusedOutputSlot>,
    stages: [FusedStage; 2],
    bridge: (ScalarDType, BridgePlacement, BridgeSpace),
    accurate: bool,
) -> TiledFusedDag {
    let (handoff_dtype, placement, space) = bridge;
    TiledFusedDag {
        version: TILED_FUSED_DAG_VERSION,
        inputs,
        outputs,
        stages: stages.into(),
        bridges: vec![fused_bridge(0, 1, handoff_dtype, placement, space)],
        accurate,
    }
}

fn attr_bool(attrs: &[(String, AttrVal)], key: &str, default: bool) -> bool {
    opt_attr_bool(attrs, key).unwrap_or(default)
}

fn is_bridge_pointwise(op: &Op) -> bool {
    matches!(op, Op::Unary(_) | Op::Binary(_) | Op::Compare(_) | Op::Select | Op::Clamp | Op::Convert | Op::Constant(_) | Op::Broadcast { .. })
}

/// Whether folding `Convert(src -> dst)` directly into an F32-accumulating producer's output
/// rounding (`F32 -> dst`) is bit-identical to emitting `src` and converting to `dst`:
/// holds strictly for identity (`src == dst`) or single narrowing from unrounded `F32`.
const fn is_lossless_f32_accum_convert(src: Dtype, dst: Dtype) -> bool {
    matches!((src, dst), (Dtype::F32, Dtype::Bf16 | Dtype::F16))
        || (src as u8 == dst as u8)
}

/// Whether collapsing a chain of `Op::Convert` dtypes `[d_0, d_1, ..., d_k]` from an
/// F32-accumulating producer (`d_0`) to a consumer (`d_k`) directly into producer output `d_k`
/// preserves exact rounding:
/// - If `d_0 != F32` (already narrowed), every dtype in the chain must equal `d_0`.
/// - If `d_0 == F32`, dtypes must remain `F32` until at most one narrowing transition to `d_k`
///   (`Bf16` or `F16`) and stay `d_k` thereafter (never widening back or crossing half types).
fn is_lossless_f32_accum_convert_chain(dtypes_from_prod: &[Dtype]) -> bool {
    let (Some(&first), Some(&last)) = (dtypes_from_prod.first(), dtypes_from_prod.last()) else {
        return false;
    };
    if !is_lossless_f32_accum_convert(first, last) {
        return false;
    }
    let mut narrowed = false;
    for &dt in dtypes_from_prod {
        if !narrowed {
            if dt == first {
                continue;
            }
            if first == Dtype::F32 && dt == last {
                narrowed = true;
            } else {
                return false;
            }
        } else if dt != last {
            return false;
        }
    }
    true
}

/// Collects a maximal single-root-input elementwise chain strictly between `prod_out` and
/// `cons_in`, returning `(intermediate_nodes, compiled_hook_canonical)` when all intermediate nodes
/// depend only on `prod_out` and private constants (zero side operands).
fn collect_bridge_elementwise(
    graph: &Graph,
    index: &GraphIndex,
    prod_out: ValueId,
    cons_in: ValueId,
    claimed: &HashSet<NodeId>,
) -> Option<(Vec<NodeId>, Option<String>)> {
    if prod_out == cons_in {
        return Some((Vec::new(), None));
    }
    let sh_prod = graph.value_shape(prod_out);
    let sh_cons = graph.value_shape(cons_in);
    if sh_prod.dims != sh_cons.dims {
        return None;
    }
    let mut visited: BTreeSet<NodeId> = BTreeSet::new();
    let mut stack = vec![cons_in];
    let mut touched_prod = false;
    while let Some(v) = stack.pop() {
        if v == prod_out {
            touched_prod = true;
            continue;
        }
        let (nid, _) = index.producer_of(v)?;
        if claimed.contains(&nid) {
            return None;
        }
        let node = graph.node(nid);
        if !is_bridge_pointwise(&node.op) || node.results.len() != 1 {
            return None;
        }
        if visited.insert(nid) {
            stack.extend(node.operands.iter().copied());
        }
    }
    if !touched_prod || visited.is_empty() {
        return None;
    }
    for &nid in &visited {
        let rv = graph.node(nid).results[0];
        if rv == cons_in {
            continue;
        }
        if index.graph_outputs.contains(&rv)
            || index.users[rv.0 as usize].iter().any(|u| !visited.contains(u))
        {
            return None;
        }
    }
    if visited.len() == 1 {
        let only = *visited.iter().next()?;
        let n = graph.node(only);
        if matches!(n.op, Op::Convert)
            && n.operands.as_slice() == [prod_out]
            && is_lossless_f32_accum_convert(sh_prod.dtype, sh_cons.dtype)
        {
            return Some((vec![only], None));
        }
    }
    let mut ordered: Vec<NodeId> = visited.into_iter().collect();
    ordered.sort_by_key(|n| index.topo_pos.get(n).copied().unwrap_or(usize::MAX));
    let grid = TileGrid::from_shape(sh_cons)?;
    let compiled = compile_hook_subgraph(graph, index, &grid, &[prod_out], &ordered, &[cons_in], true)?;
    if !compiled.sides.is_empty() {
        return None;
    }
    Some((ordered, Some(compiled.program.canonical())))
}

/// Validates `dag` against `build_tiled_fused_program`, constructs the `rime.tiled_fused`
/// [`Replacement`], prices it via [`crate::candidate_saved_seconds`], and checks `admit`.
fn finalize_tiled_fused_candidate(
    ctx: &TiledFusedCtx<'_>,
    anchor: NodeId,
    mut replaced_nodes: Vec<NodeId>,
    operand_vals: &[ValueId],
    result_vals: &[ValueId],
    dag: TiledFusedDag,
    deterministic: bool,
) -> Option<Replacement> {
    if operand_vals.len() != dag.inputs.len() || result_vals.len() != dag.outputs.len() {
        return None;
    }
    let prog = build_tiled_fused_program("probe", &dag, ctx.caps).ok()?;
    let gmem_in = prog.schedule.views.iter().filter(|v| v.space == MemorySpace::Gmem && !v.is_output).count();
    let gmem_out = prog.schedule.views.iter().filter(|v| v.space == MemorySpace::Gmem && v.is_output).count();
    if gmem_in != operand_vals.len() || gmem_out != result_vals.len() {
        return None;
    }
    replaced_nodes.sort_by_key(|n| ctx.index.topo_pos.get(n).copied().unwrap_or(usize::MAX));
    replaced_nodes.dedup();
    let replaced_set: HashSet<NodeId> = replaced_nodes.iter().copied().collect();
    let exported: HashSet<ValueId> = result_vals.iter().copied().collect();
    for &nid in &replaced_nodes {
        for &rv in &ctx.graph.node(nid).results {
            if exported.contains(&rv) {
                continue;
            }
            if ctx.index.graph_outputs.contains(&rv)
                || ctx.index.users[rv.0 as usize].iter().any(|u| !replaced_set.contains(u))
            {
                return None;
            }
        }
    }
    let to_slot = |&v: &ValueId| {
        let sh = ctx.graph.value_shape(v);
        SlotShape::bound(v, sh.dtype, sh.dims.clone())
    };
    let mut attrs = vec![("dag_hex".into(), AttrVal::Str(encode_dag_hex(&dag)))];
    if dag.accurate {
        attrs.push(("accurate".into(), AttrVal::Bool(true)));
    }
    if deterministic {
        attrs.push(("deterministic".into(), AttrVal::Bool(true)));
    }
    let mut rep = Replacement::new(
        anchor,
        replaced_nodes,
        COMPOSITE_TILED_FUSED_NAME,
        attrs,
        operand_vals.iter().map(to_slot).collect(),
        result_vals.iter().map(to_slot).collect(),
        0.0,
    );
    let saved = crate::candidate_saved_seconds(ctx.graph, ctx.index, ctx.target, &[&rep], &[]);
    if !saved.is_finite() || (ctx.options.use_cost_gate && saved <= 0.0) {
        return None;
    }
    rep.estimated_saved_seconds = saved;
    (ctx.admit)(&rep).then_some(rep)
}

/// Pattern 1: `Gemm1 -> [optional Elementwise] -> Gemm2` with optional intermediate materialization.
fn try_fuse_gemm_chain(
    ctx: &TiledFusedCtx<'_>,
    claimed: &HashSet<NodeId>,
    g2: &PlainGemm2d,
) -> Option<Replacement> {
    let (graph, index) = (ctx.graph, ctx.index);
    let mut cur = g2.lhs;
    let mut g1_nid = None;
    let mut seen = HashSet::new();
    let mut work = vec![cur];
    while let Some(v) = work.pop() {
        if !seen.insert(v) {
            continue;
        }
        let Some((nid, _)) = index.producer_of(v) else {
            continue;
        };
        if claimed.contains(&nid) {
            continue;
        }
        if parse_plain_gemm_2d(graph, nid).is_some() {
            if g1_nid.is_some() && g1_nid != Some(nid) {
                return None;
            }
            g1_nid = Some(nid);
            cur = v;
        } else if is_bridge_pointwise(&graph.node(nid).op) {
            work.extend(graph.node(nid).operands.iter().copied());
        } else {
            return None;
        }
    }
    let g1 = parse_plain_gemm_2d(graph, g1_nid?)?;
    if g1.node_id == g2.node_id || g1.m != g2.m || g1.n != g2.k || g1.out != cur {
        return None;
    }
    if graph.value_shape(g1.lhs).dtype != graph.value_shape(g1.rhs).dtype
        || graph.value_shape(g2.lhs).dtype != graph.value_shape(g2.rhs).dtype
    {
        return None;
    }
    let (ew_nodes, hook_text) =
        collect_bridge_elementwise(graph, index, g1.out, g2.lhs, claimed)?;
    let mut replaced = Vec::with_capacity(2 + ew_nodes.len());
    replaced.push(g1.node_id);
    replaced.extend(ew_nodes.iter().copied());
    replaced.push(g2.node_id);
    let replaced_set: HashSet<NodeId> = replaced.iter().copied().collect();

    let mid_escapes = index.graph_outputs.contains(&g2.lhs)
        || index.users[g2.lhs.0 as usize].iter().any(|u| !replaced_set.contains(u));
    if g1.out != g2.lhs
        && (index.graph_outputs.contains(&g1.out)
            || index.users[g1.out.0 as usize].iter().any(|u| !replaced_set.contains(u)))
    {
        return None;
    }

    let handoff_dtype = fusion_to_scalar_dtype(graph.value_shape(g2.lhs).dtype)?;
    let inputs = vec![
        slot_from_value(graph, g1.lhs)?,
        slot_from_value(graph, g1.rhs)?,
        slot_from_value(graph, g2.rhs)?,
    ];
    let g1_stage = gemm_stage(
        &g1,
        FusedValueRef::ExternalInput(0),
        FusedValueRef::ExternalInput(1),
        if hook_text.is_none() { handoff_dtype } else { g1.out_dtype },
    );
    let placement = if mid_escapes {
        BridgePlacement::OnChipAndMaterialize
    } else {
        BridgePlacement::OnChipOnly
    };
    let (stages, bridges, mid_src, out_stage_idx) = if let Some(hook) = hook_text {
        let ew_stage = FusedStage {
            kind: FusedStageKind::Elementwise { hook_program: hook },
            operands: vec![FusedValueRef::StageOutput { stage: 0, output: 0 }],
            result_dtypes: vec![handoff_dtype],
            result_shapes: vec![vec![g1.m, g1.n]],
        };
        let g2_stage = gemm_stage(
            g2,
            FusedValueRef::StageOutput { stage: 1, output: 0 },
            FusedValueRef::ExternalInput(2),
            g2.out_dtype,
        );
        (
            vec![g1_stage, ew_stage, g2_stage],
            vec![
                fused_bridge(0, 1, g1.out_dtype, BridgePlacement::OnChipOnly, BridgeSpace::Smem),
                fused_bridge(1, 2, handoff_dtype, placement, BridgeSpace::Auto),
            ],
            FusedValueRef::StageOutput { stage: 1, output: 0 },
            2u32,
        )
    } else {
        let g2_stage = gemm_stage(
            g2,
            FusedValueRef::StageOutput { stage: 0, output: 0 },
            FusedValueRef::ExternalInput(2),
            g2.out_dtype,
        );
        (
            vec![g1_stage, g2_stage],
            vec![fused_bridge(0, 1, handoff_dtype, placement, BridgeSpace::Auto)],
            FusedValueRef::StageOutput { stage: 0, output: 0 },
            1u32,
        )
    };

    let mut outputs = vec![FusedOutputSlot {
        source: FusedValueRef::StageOutput { stage: out_stage_idx, output: 0 },
        dtype: g2.out_dtype,
        shape: vec![g2.m, g2.n],
        escapes: true,
    }];
    let mut result_vals = vec![g2.out];
    if mid_escapes {
        outputs.push(FusedOutputSlot {
            source: mid_src,
            dtype: handoff_dtype,
            shape: vec![g1.m, g1.n],
            escapes: true,
        });
        result_vals.push(g2.lhs);
    }
    let dag = TiledFusedDag {
        version: TILED_FUSED_DAG_VERSION,
        inputs,
        outputs,
        stages,
        bridges,
        accurate: ctx.options.accurate,
    };
    finalize_tiled_fused_candidate(
        ctx,
        g2.node_id,
        replaced,
        &[g1.lhs, g1.rhs, g2.rhs],
        &result_vals,
        dag,
        ctx.options.deterministic,
    )
}

/// Pattern 2: `RowReduce(RmsNorm) -> Gemm` keeping normalized rows strictly on-chip.
fn try_fuse_rmsnorm_gemm(
    ctx: &TiledFusedCtx<'_>,
    claimed: &HashSet<NodeId>,
    gemm: &PlainGemm2d,
) -> Option<Replacement> {
    let (graph, index) = (ctx.graph, ctx.index);
    let MatchedComposite { id: norm_id, node: norm, attrs } =
        match_composite_slot0(graph, index, claimed, gemm.lhs, "rime.row_norm_fwd")?;
    // Strict allow-list parser shared with `boundary_fusion`: rejects `weight_offset=true`
    // (Gemma/Qwen4 `1+w`), `has_bias=true` (bias-only), gated/residual/non-plain norms,
    // `inverse_rounded`, `weight_first`, `weight_period!=1`, `after_cast`, `emit_msq`, and hooks.
    let parsed = crate::boundary_fusion::parse_rmsnorm_fwd_attrs(attrs, false, true)?;
    if parsed.uses_pdl {
        return None;
    }
    let eps = parsed.eps as f32;
    let (x_val, gamma_opt) = match (parsed.has_weight, norm.operands.as_slice()) {
        (false, [x]) => (*x, None),
        (true, [x, g]) => (*x, Some(*g)),
        _ => return None,
    };
    let rep_set: HashSet<NodeId> = [norm_id, gemm.node_id].into_iter().collect();
    if norm.results.iter().skip(1).any(|&res| value_escapes(index, res, &rep_set)) {
        return None;
    }
    let x_sh = graph.value_shape(x_val);
    if x_sh.dims.as_slice() != [gemm.m, gemm.k]
        || graph.value_shape(gemm.rhs).dtype != graph.value_shape(gemm.lhs).dtype
    {
        return None;
    }
    if let Some(g_val) = gamma_opt {
        let g_sh = graph.value_shape(g_val);
        if g_sh.dims.as_slice() != [gemm.k] || g_sh.dtype != x_sh.dtype {
            return None;
        }
    }
    let norm_dt = fusion_to_scalar_dtype(graph.value_shape(gemm.lhs).dtype)?;
    let mut operand_vals = vec![x_val];
    let mut stage0_ops = vec![FusedValueRef::ExternalInput(0)];
    if let Some(g_val) = gamma_opt {
        operand_vals.push(g_val);
        stage0_ops.push(FusedValueRef::ExternalInput(1));
    }
    let w_ext_idx = operand_vals.len() as u32;
    operand_vals.push(gemm.rhs);

    let inputs: Vec<FusedTensorSlot> = operand_vals
        .iter()
        .map(|&v| slot_from_value(graph, v))
        .collect::<Option<_>>()?;
    let dag = two_stage_dag(
        inputs,
        vec![FusedOutputSlot {
            source: FusedValueRef::StageOutput { stage: 1, output: 0 },
            dtype: gemm.out_dtype,
            shape: vec![gemm.m, gemm.n],
            escapes: true,
        }],
        [
            FusedStage {
                kind: FusedStageKind::RowReduce {
                    mode: RowReduceMode::RmsNorm { eps_bits: eps.to_bits() },
                    has_weight: gamma_opt.is_some(),
                },
                operands: stage0_ops,
                result_dtypes: vec![norm_dt],
                result_shapes: vec![vec![gemm.m, gemm.k]],
            },
            gemm_stage(
                gemm,
                FusedValueRef::StageOutput { stage: 0, output: 0 },
                FusedValueRef::ExternalInput(w_ext_idx),
                gemm.out_dtype,
            ),
        ],
        (norm_dt, BridgePlacement::OnChipOnly, BridgeSpace::Smem),
        ctx.options.accurate || parsed.accurate,
    );
    finalize_tiled_fused_candidate(
        ctx,
        gemm.node_id,
        vec![norm_id, gemm.node_id],
        &operand_vals,
        &[gemm.out],
        dag,
        ctx.options.deterministic,
    )
}

fn strip_opt_convert_tracked(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    val: ValueId,
    replaced: &mut Vec<NodeId>,
    dtypes_rev: &mut Vec<Dtype>,
) -> ValueId {
    if let Some((cnid, _)) = index.producer_of(val)
        && !claimed.contains(&cnid)
        && matches!(graph.node(cnid).op, Op::Convert)
        && graph.node(cnid).operands.len() == 1
    {
        replaced.push(cnid);
        let src = graph.node(cnid).operands[0];
        dtypes_rev.push(graph.value_shape(src).dtype);
        return src;
    }
    val
}

fn value_escapes(index: &GraphIndex, val: ValueId, rep_set: &HashSet<NodeId>) -> bool {
    index.graph_outputs.contains(&val)
        || index.users[val.0 as usize].iter().any(|u| !rep_set.contains(u))
}

/// Unwraps `[Convert?] -> Reshape -> [Convert?]` feeding `wo_gemm.lhs`, recording absorbed nodes
/// and the reversed dtype sequence walked toward the producer so callers can verify exact
/// rounding preservation via [`is_lossless_f32_accum_convert_chain`].
fn unwrap_proj_reshape(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    wo_gemm: &PlainGemm2d,
    replaced: &mut Vec<NodeId>,
) -> Option<(ValueId, ScalarDType, Vec<Dtype>)> {
    let lhs_dt = graph.value_shape(wo_gemm.lhs).dtype;
    let handoff_dtype = fusion_to_scalar_dtype(lhs_dt)?;
    let mut dtypes_rev = vec![lhs_dt];
    let cur = strip_opt_convert_tracked(graph, index, claimed, wo_gemm.lhs, replaced, &mut dtypes_rev);
    let (rsh_id, _) = index.producer_of(cur)?;
    if claimed.contains(&rsh_id) || !matches!(graph.node(rsh_id).op, Op::Reshape) {
        return None;
    }
    replaced.push(rsh_id);
    let pre = strip_opt_convert_tracked(
        graph,
        index,
        claimed,
        graph.node(rsh_id).operands[0],
        replaced,
        &mut dtypes_rev,
    );
    Some((pre, handoff_dtype, dtypes_rev))
}

struct MatchedComposite<'a> {
    id: NodeId,
    node: &'a crate::ir::Node,
    attrs: &'a [(String, AttrVal)],
}

/// Matches a version-1 `Op::Composite` producer at result slot `0` with exact `want_name`.
fn match_composite_slot0<'a>(
    graph: &'a Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    val: ValueId,
    want_name: &str,
) -> Option<MatchedComposite<'a>> {
    let (id, slot) = index.producer_of(val)?;
    if slot != 0 || claimed.contains(&id) {
        return None;
    }
    let node = graph.node(id);
    let Op::Composite { name, version: 1, attrs } = &node.op else {
        return None;
    };
    (name == want_name).then_some(MatchedComposite { id, node, attrs: attrs.as_slice() })
}

struct ParsedAttentionAttrs {
    bshd: bool,
    scale_f32: f32,
    causal: bool,
    window_left: Option<u32>,
    softcap_bits: u32,
    heads_attr: u32,
    head_dim_attr: u32,
    value_dim_attr: u32,
    output_dtype: Option<Dtype>,
    accurate: bool,
    deterministic: bool,
}

/// Strict allow-list parser over `ATTENTION_PREFILL_ATTRS` (`schema.rs:525-587`) for
/// `rime.attention -> Gemm(W_o)`: declines any unsupported edge feature, non-zero dropout (`F64`),
/// pinned tile/stage/CTA overrides, `uses_pdl`, or unknown attributes, while forwarding per-op
/// `accurate` and `deterministic` controls.
fn parse_attention_for_tiled_fused(attrs: &[(String, AttrVal)]) -> Option<ParsedAttentionAttrs> {
    let mut dir_ok = false;
    let mut bshd = false;
    let mut mask: Option<&str> = None;
    let mut window_size: Option<u32> = None;
    let mut scale_f32: Option<f32> = None;
    let mut softcap = false;
    let mut softcap_val: Option<f32> = None;
    let mut heads_attr = 0u32;
    let mut head_dim_attr = 0u32;
    let mut value_dim_attr = 0u32;
    let mut output_dtype: Option<Dtype> = None;
    let mut accurate = false;
    let mut deterministic = false;

    for (k, v) in attrs {
        match k.as_str() {
            "direction" => {
                if !matches!(v, AttrVal::Str(s) if matches!(s.as_str(), "forward" | "fwd")) {
                    return None;
                }
                dir_ok = true;
            }
            "layout" => match v {
                AttrVal::Str(s) if s == "bhsd" => bshd = false,
                AttrVal::Str(s) if s == "bshd" => bshd = true,
                _ => return None,
            },
            "mask" => match v {
                AttrVal::Str(s) if matches!(s.as_str(), "full" | "causal" | "sliding_window") => {
                    mask = Some(s.as_str());
                }
                _ => return None,
            },
            "window_size" => match v {
                AttrVal::I64(n) => window_size = Some(u32::try_from(*n).ok()?),
                _ => return None,
            },
            "scale" => match v {
                AttrVal::F64(f) if f.is_finite() && *f > 0.0 => scale_f32 = Some(*f as f32),
                _ => return None,
            },
            "softcap" => match v {
                AttrVal::Bool(b) => softcap = *b,
                _ => return None,
            },
            "softcap_val" => match v {
                AttrVal::F64(f) if f.is_finite() && *f > 0.0 => softcap_val = Some(*f as f32),
                _ => return None,
            },
            "heads" => match v {
                AttrVal::I64(n) => heads_attr = u32::try_from(*n).ok()?,
                _ => return None,
            },
            "head_dim" => match v {
                AttrVal::I64(n) => head_dim_attr = u32::try_from(*n).ok()?,
                _ => return None,
            },
            "value_dim" => match v {
                AttrVal::I64(n) => value_dim_attr = u32::try_from(*n).ok()?,
                _ => return None,
            },
            "output_dtype" => match v {
                AttrVal::Str(s) if s.is_empty() || s == "none" => {}
                AttrVal::Str(s) if s == "bf16" => output_dtype = Some(Dtype::Bf16),
                AttrVal::Str(s) if s == "f16" => output_dtype = Some(Dtype::F16),
                AttrVal::Str(s) if s == "f32" => output_dtype = Some(Dtype::F32),
                _ => return None,
            },
            "accurate" => match v {
                AttrVal::Bool(b) => accurate = *b,
                _ => return None,
            },
            "deterministic" => match v {
                AttrVal::Bool(b) => deterministic = *b,
                _ => return None,
            },
            "runs" => {
                if *v != AttrVal::I64(1) {
                    return None;
                }
            }
            "cluster_ctas" => {
                if !matches!(v, AttrVal::I64(0 | 1)) {
                    return None;
                }
            }
            "block_q" | "block_kv" | "stages" | "gqa_ratio" | "rotary_dim" => {
                if *v != AttrVal::I64(0) {
                    return None;
                }
            }
            "dropout" => match v {
                AttrVal::F64(p) if *p == 0.0 => {}
                _ => return None,
            },
            "values" => {
                if !matches!(v, AttrVal::Str(s) if s == "value") {
                    return None;
                }
            }
            "precision" => {
                if !matches!(v, AttrVal::Str(s) if s == "default") {
                    return None;
                }
            }
            "grads" => {
                if !matches!(v, AttrVal::Str(s) if s == "all") {
                    return None;
                }
            }
            "gate" | "rope" | "bias" | "sinks" | "initial" | "delta_form" | "swizzle"
            | "rope_span" | "prologue_order" => {
                if !matches!(v, AttrVal::Str(s) if s.is_empty() || s == "none") {
                    return None;
                }
            }
            "spans" | "ids" | "bits" | "drop_queries" | "drop_keys" | "query_scales"
            | "key_scales" | "query_norm" | "key_norm" | "keeps_ungated" | "keeps_prologued"
            | "bias_grads" | "output_only" | "allow_nonportable_cluster" | "uses_cta_group_2"
            | "query_rope" | "key_rope" | "uses_pdl" => {
                if *v != AttrVal::Bool(false) {
                    return None;
                }
            }
            _ => return None,
        }
    }
    if !dir_ok {
        return None;
    }
    let scale_f32 = scale_f32?;
    let (causal, window_left) = match mask? {
        "full" => {
            if window_size.is_some_and(|w| w != 0) {
                return None;
            }
            (false, None)
        }
        "causal" => {
            if window_size.is_some_and(|w| w != 0) {
                return None;
            }
            (true, None)
        }
        "sliding_window" => {
            let win = window_size.filter(|&w| w > 0)?;
            // `rime.attention` (`attention/mod.rs`) masks `q_pos - kv_tok < window_size`, while
            // `cute/schedule.rs` masks `q_pos - kv_tok <= window_left`, so `window_left = window_size - 1`.
            (true, Some(win - 1))
        }
        _ => return None,
    };
    let softcap_bits = if softcap {
        softcap_val?.to_bits()
    } else {
        0u32
    };
    Some(ParsedAttentionAttrs {
        bshd,
        scale_f32,
        causal,
        window_left,
        softcap_bits,
        heads_attr,
        head_dim_attr,
        value_dim_attr,
        output_dtype,
        accurate,
        deterministic,
    })
}

/// Pattern 3: production rank-4 BHSD or BSHD `rime.attention` (`direction="forward"|"fwd"`,
/// multi-head/GQA, `full`/`causal`/`sliding_window`, optional `softcap`, non-escaping `lse`)
/// feeding `[Convert?] -> [Transpose(0,2,1,3)?] -> Reshape([B*Sq, Hq*Dv]) -> [Convert?] -> Gemm(W_o)`.
fn try_fuse_attention_gemm(
    ctx: &TiledFusedCtx<'_>,
    claimed: &HashSet<NodeId>,
    wo_gemm: &PlainGemm2d,
) -> Option<Replacement> {
    let (graph, index) = (ctx.graph, ctx.index);
    let mut replaced: Vec<NodeId> = vec![wo_gemm.node_id];
    let (mut cur, handoff_dtype, mut dtypes_rev) =
        unwrap_proj_reshape(graph, index, claimed, wo_gemm, &mut replaced)?;
    if graph.value_shape(cur).rank() != 4 {
        return None;
    }

    // Optional `Transpose { perm: [0, 2, 1, 3] }` converting BHSD `[B, Hq, Sq, Dv]` -> BSHD `[B, Sq, Hq, Dv]`.
    let mut had_bhsd_transpose = false;
    if let Some((tid, _)) = index.producer_of(cur)
        && !claimed.contains(&tid)
        && matches!(&graph.node(tid).op, Op::Transpose { perm } if perm.as_slice() == [0, 2, 1, 3])
    {
        replaced.push(tid);
        cur = strip_opt_convert_tracked(
            graph,
            index,
            claimed,
            graph.node(tid).operands[0],
            &mut replaced,
            &mut dtypes_rev,
        );
        had_bhsd_transpose = true;
    }

    let MatchedComposite { id: att_id, node: att, attrs } =
        match_composite_slot0(graph, index, claimed, cur, "rime.attention")?;
    if att.operands.len() != 3 || att.results.is_empty() {
        return None;
    }
    dtypes_rev.reverse();
    if !is_lossless_f32_accum_convert_chain(&dtypes_rev) {
        return None;
    }
    let parsed = parse_attention_for_tiled_fused(attrs)?;
    if let Some(odt) = parsed.output_dtype
        && odt != graph.value_shape(att.results[0]).dtype
    {
        return None;
    }
    let bshd = parsed.bshd;
    let (q_val, k_val, v_val) = (att.operands[0], att.operands[1], att.operands[2]);
    let (q_sh, k_sh, v_sh) = (
        graph.value_shape(q_val),
        graph.value_shape(k_val),
        graph.value_shape(v_val),
    );
    if q_sh.rank() != 4 || k_sh.rank() != 4 || v_sh.rank() != 4 {
        return None;
    }
    if q_sh.dtype != k_sh.dtype
        || q_sh.dtype != v_sh.dtype
        || graph.value_shape(wo_gemm.rhs).dtype != graph.value_shape(wo_gemm.lhs).dtype
    {
        return None;
    }
    let (batch, heads_q, heads_kv, seq_q, seq_kv, head_dim, value_dim) = if bshd {
        if had_bhsd_transpose {
            return None;
        }
        (
            q_sh.dims[0], q_sh.dims[2], k_sh.dims[2], q_sh.dims[1], k_sh.dims[1],
            q_sh.dims[3], v_sh.dims[3],
        )
    } else {
        let hq = q_sh.dims[1];
        if hq > 1 && !had_bhsd_transpose {
            return None;
        }
        (
            q_sh.dims[0], hq, k_sh.dims[1], q_sh.dims[2], k_sh.dims[2],
            q_sh.dims[3], v_sh.dims[3],
        )
    };
    if k_sh.dims[0] != batch
        || v_sh.dims[0] != batch
        || heads_kv == 0
        || !heads_q.is_multiple_of(heads_kv)
        || (parsed.heads_attr != 0 && u64::from(parsed.heads_attr) != heads_q)
        || (parsed.head_dim_attr != 0 && u64::from(parsed.head_dim_attr) != head_dim)
        || (parsed.value_dim_attr != 0 && u64::from(parsed.value_dim_attr) != value_dim)
        || (if bshd { v_sh.dims[1] != seq_kv || v_sh.dims[2] != heads_kv } else { v_sh.dims[1] != heads_kv || v_sh.dims[2] != seq_kv })
        || k_sh.dims[3] != head_dim
        || batch.checked_mul(seq_q) != Some(wo_gemm.m)
        || heads_q.checked_mul(value_dim) != Some(wo_gemm.k)
    {
        return None;
    }
    let eff_deterministic = ctx.options.deterministic || parsed.deterministic;
    let eff_accurate = ctx.options.accurate || parsed.accurate;
    replaced.push(att_id);
    let rep_set: HashSet<NodeId> = replaced.iter().copied().collect();

    // `rime.attention` exports base-2 `log2` LSE whereas `FlashSoftmaxFinalize` currently emits
    // natural-log `ln` LSE; decline whenever `lse` (or any extra auxiliary result) escapes.
    if att.results.iter().skip(1).any(|&res| value_escapes(index, res, &rep_set)) {
        return None;
    }

    let operand_vals = [q_val, k_val, v_val, wo_gemm.rhs];
    let inputs: Vec<FusedTensorSlot> = operand_vals
        .iter()
        .map(|&v| slot_from_value(graph, v))
        .collect::<Option<_>>()?;
    let out_shape_4d = if bshd {
        vec![batch, seq_q, heads_q, value_dim]
    } else {
        vec![batch, heads_q, seq_q, value_dim]
    };
    let placement = if heads_q > 1 {
        // Multi-head `ReduceAcrossGrid` accumulates heads via unordered `red.global.add.f32`;
        // refuse under global or per-op `deterministic` so runs stay bit-identical.
        if eff_deterministic {
            return None;
        }
        BridgePlacement::ReduceAcrossGrid
    } else {
        BridgePlacement::OnChipOnly
    };
    let dag = two_stage_dag(
        inputs,
        vec![FusedOutputSlot {
            source: FusedValueRef::StageOutput { stage: 1, output: 0 },
            dtype: wo_gemm.out_dtype,
            shape: vec![wo_gemm.m, wo_gemm.n],
            escapes: true,
        }],
        [
            FusedStage {
                kind: FusedStageKind::Attention {
                    heads_q: u32::try_from(heads_q).ok()?,
                    heads_kv: u32::try_from(heads_kv).ok()?,
                    head_dim: u32::try_from(head_dim).ok()?,
                    value_dim: u32::try_from(value_dim).ok()?,
                    scale_bits: parsed.scale_f32.to_bits(),
                    causal: parsed.causal,
                    softcap_bits: parsed.softcap_bits,
                    window_left: parsed.window_left,
                    window_right: None,
                    has_bias: false,
                    has_mask: false,
                    has_sinks: false,
                    has_seg_ids: false,
                    bshd,
                },
                operands: vec![
                    FusedValueRef::ExternalInput(0),
                    FusedValueRef::ExternalInput(1),
                    FusedValueRef::ExternalInput(2),
                ],
                result_dtypes: vec![handoff_dtype],
                result_shapes: vec![out_shape_4d],
            },
            gemm_stage(
                wo_gemm,
                FusedValueRef::StageOutput { stage: 0, output: 0 },
                FusedValueRef::ExternalInput(3),
                wo_gemm.out_dtype,
            ),
        ],
        (handoff_dtype, placement, BridgeSpace::Smem),
        eff_accurate,
    );
    finalize_tiled_fused_candidate(
        ctx,
        wo_gemm.node_id,
        replaced,
        &operand_vals,
        &[wo_gemm.out],
        dag,
        eff_deterministic,
    )
}

struct ParsedChunkOAttrs {
    decay: FusedDecayKind,
    readout: FusedReadout,
    delta_rule: bool,
    score_tape: bool,
    query_tape: bool,
    ranks: u32,
    wide: bool,
    whole: bool,
    step_exponents: bool,
    req_chunk: u32,
    accurate: bool,
}

/// Strict allow-list parser over `RECURRENCE_CHUNK_O_ATTRS` (`schema.rs:861-881`): declines
/// `tapes_only`, `has_write_gate`, `has_state_in`, `has_state_out`, `has_chunks`, `has_own`,
/// explicit `requested_value_block != 0`, `uses_pdl = true`, or unknown attributes, while
/// forwarding per-op `accurate`.
fn parse_chunk_o_for_tiled_fused(attrs: &[(String, AttrVal)]) -> Option<ParsedChunkOAttrs> {
    let mut decay: Option<FusedDecayKind> = None;
    let mut readout = FusedReadout::After;
    let mut delta_rule = true;
    let mut score_tape = false;
    let mut query_tape = false;
    let mut ranks = 1u32;
    let mut wide = false;
    let mut whole = false;
    let mut step_exponents = false;
    let mut req_chunk = 0u32;
    let mut accurate = false;

    for (k, v) in attrs {
        match k.as_str() {
            "decay" => match v {
                AttrVal::Str(s) if s == "none" => decay = Some(FusedDecayKind::None),
                AttrVal::Str(s) if s == "per_head" => decay = Some(FusedDecayKind::PerHead),
                AttrVal::Str(s) if s == "per_key_dim" => decay = Some(FusedDecayKind::PerKeyDim),
                _ => return None,
            },
            "readout" => match v {
                AttrVal::Str(s) if s == "after" => readout = FusedReadout::After,
                AttrVal::Str(s) if s == "before" => readout = FusedReadout::Before,
                AttrVal::Str(s) if s == "apart" => readout = FusedReadout::Apart,
                _ => return None,
            },
            "delta_rule" => match v {
                AttrVal::Bool(b) => delta_rule = *b,
                _ => return None,
            },
            "score_tape" => match v {
                AttrVal::Bool(b) => score_tape = *b,
                _ => return None,
            },
            "query_tape" => match v {
                AttrVal::Bool(b) => query_tape = *b,
                _ => return None,
            },
            "ranks" => match v {
                AttrVal::I64(n) => ranks = u32::try_from(*n).ok()?,
                _ => return None,
            },
            "wide" => match v {
                AttrVal::Bool(b) => wide = *b,
                _ => return None,
            },
            "whole" => match v {
                AttrVal::Bool(b) => whole = *b,
                _ => return None,
            },
            "step_exponents" => match v {
                AttrVal::Bool(b) => step_exponents = *b,
                _ => return None,
            },
            "requested_chunk_size" => match v {
                AttrVal::I64(n) => req_chunk = u32::try_from(*n).ok()?,
                _ => return None,
            },
            "accurate" => match v {
                AttrVal::Bool(b) => accurate = *b,
                _ => return None,
            },
            "requested_value_block" => {
                if *v != AttrVal::I64(0) {
                    return None;
                }
            }
            "tapes_only" | "has_write_gate" | "has_state_in" | "has_state_out" | "has_chunks"
            | "has_own" | "uses_pdl" => {
                if *v != AttrVal::Bool(false) {
                    return None;
                }
            }
            _ => return None,
        }
    }
    Some(ParsedChunkOAttrs {
        decay: decay?,
        readout,
        delta_rule,
        score_tape,
        query_tape,
        ranks,
        wide,
        whole,
        step_exponents,
        req_chunk,
        accurate,
    })
}

/// Pattern 4: production `schema.rs` `rime.recurrence_chunk_o`
/// (`[q, k, v_new, h_chunks, decay?] -> [out, scores?, qg?]`) feeding
/// `[Convert?] -> Reshape([B, T, Hv, Dv] -> [B*T, Hv*Dv]) -> [Convert?] -> Gemm(W_o)`.
fn try_fuse_recurrence_gemm(
    ctx: &TiledFusedCtx<'_>,
    claimed: &HashSet<NodeId>,
    wo_gemm: &PlainGemm2d,
) -> Option<Replacement> {
    let (graph, index) = (ctx.graph, ctx.index);
    let mut replaced: Vec<NodeId> = vec![wo_gemm.node_id];
    let (cur, handoff_dtype, mut dtypes_rev) =
        unwrap_proj_reshape(graph, index, claimed, wo_gemm, &mut replaced)?;
    let MatchedComposite { id: rec_id, node: rec, attrs } =
        match_composite_slot0(graph, index, claimed, cur, "rime.recurrence_chunk_o")?;
    dtypes_rev.reverse();
    if !is_lossless_f32_accum_convert_chain(&dtypes_rev) {
        return None;
    }
    let parsed = parse_chunk_o_for_tiled_fused(attrs)?;
    let decay = parsed.decay;
    let readout = parsed.readout;
    let delta_rule = parsed.delta_rule;
    let has_write_gate = false;
    let has_chunks = false;
    let has_own = false;
    let attr_score_tape = parsed.score_tape;
    let attr_query_tape = parsed.query_tape;
    let wide = parsed.wide;
    let whole = parsed.whole;
    let step_exponents = parsed.step_exponents;
    let ranks = parsed.ranks;
    let req_chunk = parsed.req_chunk;

    // Exact `schema.rs:1765-1774` operand layout: `[q, k, v_new, h_chunks, decay?]` when no
    // beta/own/chunks auxiliary operands are present.
    let gated = decay != FusedDecayKind::None;
    if rec.operands.len() != 4 + usize::from(gated)
        || rec.results.len() != 1 + usize::from(attr_score_tape) + usize::from(attr_query_tape)
    {
        return None;
    }
    let (q_val, k_val, v_val, h_val) = (rec.operands[0], rec.operands[1], rec.operands[2], rec.operands[3]);
    let (q_sh, k_sh, v_sh, h_sh) = (
        graph.value_shape(q_val),
        graph.value_shape(k_val),
        graph.value_shape(v_val),
        graph.value_shape(h_val),
    );
    if q_sh.rank() != 4 || k_sh.rank() != 4 || v_sh.rank() != 4 || h_sh.rank() != 5 {
        return None;
    }
    let io_dt = fusion_to_scalar_dtype(q_sh.dtype)?;
    if k_sh.dtype != q_sh.dtype
        || v_sh.dtype != q_sh.dtype
        || graph.value_shape(wo_gemm.rhs).dtype != graph.value_shape(wo_gemm.lhs).dtype
    {
        return None;
    }
    let (batch, seq_len, heads_k, head_dim) = (q_sh.dims[0], q_sh.dims[1], q_sh.dims[2], q_sh.dims[3]);
    let (heads_v, value_dim) = (v_sh.dims[2], v_sh.dims[3]);
    let num_chunks = h_sh.dims[2];
    // Standalone `rime.recurrence_chunk_o` (`chunk_fwd.rs:488`, `heads.rs:46,62`) always chunks
    // by `RECURRENCE_CHUNK = 64` with `NC = ceil(T / 64)`. Require exact full chunks (`T % 64 == 0`,
    // `NC == T / 64`) so partial tail sequences like `T = 96, NC = 2` never mis-index `H[1]`.
    let chunk_size = rime_ptx::codegen::recurrence::RECURRENCE_CHUNK;
    if (req_chunk != 0 && req_chunk != chunk_size)
        || k_sh.dims != q_sh.dims
        || v_sh.dims[0] != batch
        || v_sh.dims[1] != seq_len
        || heads_k == 0
        || !heads_v.is_multiple_of(heads_k)
        || !seq_len.is_multiple_of(u64::from(chunk_size))
        || num_chunks == 0
        || num_chunks != seq_len / u64::from(chunk_size)
        || h_sh.dims != [batch, heads_v, num_chunks, head_dim, value_dim]
        || batch.checked_mul(seq_len) != Some(wo_gemm.m)
        || heads_v.checked_mul(value_dim) != Some(wo_gemm.k)
    {
        return None;
    }
    if gated {
        let g_sh = graph.value_shape(rec.operands[4]);
        let expected_g = if decay == FusedDecayKind::PerHead {
            vec![batch, seq_len, heads_v]
        } else {
            vec![batch, seq_len, heads_v, head_dim]
        };
        if g_sh.dtype != Dtype::F32 || g_sh.dims != expected_g {
            return None;
        }
    }

    replaced.push(rec_id);
    let rep_set: HashSet<NodeId> = replaced.iter().copied().collect();

    // Build outputs `[Y, scores?, qg?]`, eliding any dead tape writes whose results do not escape.
    let mut rec_res_dtypes = vec![handoff_dtype];
    let mut rec_res_shapes = vec![vec![batch, seq_len, heads_v, value_dim]];
    let mut outputs = vec![FusedOutputSlot {
        source: FusedValueRef::StageOutput { stage: 1, output: 0 },
        dtype: wo_gemm.out_dtype,
        shape: vec![wo_gemm.m, wo_gemm.n],
        escapes: true,
    }];
    let mut result_vals = vec![wo_gemm.out];
    let mut res_cursor = 1usize;
    let mut dag_score_tape = false;
    if attr_score_tape {
        let sc_val = rec.results[res_cursor];
        res_cursor += 1;
        if value_escapes(index, sc_val, &rep_set) {
            let sc_sh = graph.value_shape(sc_val);
            let sc_dt = fusion_to_scalar_dtype(sc_sh.dtype)?;
            let want_sc_dt = if whole { ScalarDType::F32 } else { io_dt };
            if sc_dt != want_sc_dt || sc_sh.dims != [batch, seq_len, heads_v, u64::from(chunk_size)] {
                return None;
            }
            let out_idx = rec_res_dtypes.len() as u32;
            rec_res_dtypes.push(sc_dt);
            rec_res_shapes.push(sc_sh.dims.clone());
            outputs.push(FusedOutputSlot {
                source: FusedValueRef::StageOutput { stage: 0, output: out_idx },
                dtype: sc_dt,
                shape: sc_sh.dims.clone(),
                escapes: true,
            });
            result_vals.push(sc_val);
            dag_score_tape = true;
        }
    }
    let mut dag_query_tape = false;
    if attr_query_tape {
        let qg_val = rec.results[res_cursor];
        if value_escapes(index, qg_val, &rep_set) {
            let qg_sh = graph.value_shape(qg_val);
            let qg_dt = fusion_to_scalar_dtype(qg_sh.dtype)?;
            if qg_dt != io_dt || qg_sh.dims != [batch, seq_len, heads_v, head_dim] {
                return None;
            }
            let out_idx = rec_res_dtypes.len() as u32;
            rec_res_dtypes.push(qg_dt);
            rec_res_shapes.push(qg_sh.dims.clone());
            outputs.push(FusedOutputSlot {
                source: FusedValueRef::StageOutput { stage: 0, output: out_idx },
                dtype: qg_dt,
                shape: qg_sh.dims.clone(),
                escapes: true,
            });
            result_vals.push(qg_val);
            dag_query_tape = true;
        }
    }

    let mut operand_vals = rec.operands.clone();
    let rec_op_refs: Vec<FusedValueRef> = (0..operand_vals.len() as u32)
        .map(FusedValueRef::ExternalInput)
        .collect();
    let w_idx = operand_vals.len() as u32;
    operand_vals.push(wo_gemm.rhs);
    let inputs: Vec<FusedTensorSlot> = operand_vals
        .iter()
        .map(|&v| slot_from_value(graph, v))
        .collect::<Option<_>>()?;
    let placement = if heads_v > 1 {
        // Multi-head `ReduceAcrossGrid` accumulates heads via unordered `red.global.add.f32`;
        // refuse under `deterministic` so runs stay bit-identical.
        if ctx.options.deterministic {
            return None;
        }
        BridgePlacement::ReduceAcrossGrid
    } else {
        BridgePlacement::OnChipOnly
    };
    let dag = two_stage_dag(
        inputs,
        outputs,
        [
            FusedStage {
                kind: FusedStageKind::Recurrence {
                    kind: FusedRecurrenceKind::ChunkO,
                    chunk_size,
                    heads_k: u32::try_from(heads_k).ok()?,
                    heads_v: u32::try_from(heads_v).ok()?,
                    head_dim: u32::try_from(head_dim).ok()?,
                    value_dim: u32::try_from(value_dim).ok()?,
                    decay,
                    delta_rule,
                    has_write_gate,
                    has_chunks,
                    has_own,
                    score_tape: dag_score_tape,
                    query_tape: dag_query_tape,
                    readout,
                    ranks,
                    wide,
                    whole,
                    step_exponents,
                },
                operands: rec_op_refs,
                result_dtypes: rec_res_dtypes,
                result_shapes: rec_res_shapes,
            },
            gemm_stage(
                wo_gemm,
                FusedValueRef::StageOutput { stage: 0, output: 0 },
                FusedValueRef::ExternalInput(w_idx),
                wo_gemm.out_dtype,
            ),
        ],
        (handoff_dtype, placement, BridgeSpace::Smem),
        ctx.options.accurate || parsed.accurate,
    );
    finalize_tiled_fused_candidate(
        ctx,
        wo_gemm.node_id,
        replaced,
        &operand_vals,
        &result_vals,
        dag,
        ctx.options.deterministic,
    )
}

/// Proposes cross-template `rime.tiled_fused` candidates across `graph`, returning every
/// schedule-validated, cost-checked, admitted replacement to compete in the global MILP.
/// Evaluates every anchor against the immutable incoming `claimed` set so overlapping chains
/// (`G1 -> G2 -> G3`) all compete cleanly in the MILP rather than greedily suppressing successors.
pub fn fuse_tiled_regions(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
    admit: &dyn Fn(&Replacement) -> bool,
    claimed: &HashSet<NodeId>,
) -> Vec<Replacement> {
    let Some(caps) = target_capabilities_for(target) else {
        return Vec::new();
    };
    let ctx = TiledFusedCtx { graph, index, target, caps: &caps, options, admit };
    let mut out = Vec::new();
    for node in &graph.nodes {
        if claimed.contains(&node.id) {
            continue;
        }
        let Some(gemm) = parse_plain_gemm_2d(graph, node.id) else {
            continue;
        };
        let matched = try_fuse_attention_gemm(&ctx, claimed, &gemm)
            .or_else(|| try_fuse_recurrence_gemm(&ctx, claimed, &gemm))
            .or_else(|| try_fuse_rmsnorm_gemm(&ctx, claimed, &gemm))
            .or_else(|| try_fuse_gemm_chain(&ctx, claimed, &gemm));
        if let Some(rep) = matched {
            out.push(rep);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use rime_facts::TargetSm;
    use rime_ptx::codegen::legalize::NvidiaTargetFacts;

    use crate::ir::{BinaryOp, DotDims, Shape, UnaryOp};

    fn b300_facts() -> NvidiaTargetFacts {
        NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap()
    }

    #[test]
    fn tiled_fused_recognizes_gemm_chain_rmsnorm_gemm_attention_gemm_and_recurrence_codec() {
        let facts = b300_facts();
        let opts = RewriteOptions { use_cost_gate: false, ..RewriteOptions::default() };

        // 1. `Gemm1 -> Silu -> Gemm2` with escaping intermediate (`OnChipAndMaterialize`).
        {
            let mut g = Graph::default();
            let (_, a) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [128, 64])]);
            let (_, w1) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [64, 64])]);
            let (_, w2) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::Bf16, [64, 64])]);
            let dot_kn = DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![0] };
            let (_, h_f32) = g.push_node(Op::Dot(dot_kn.clone()), vec![a[0], w1[0]], vec![Shape::new(Dtype::F32, [128, 64])]);
            let (_, sig) = g.push_node(Op::Unary(UnaryOp::Sigmoid), vec![h_f32[0]], vec![Shape::new(Dtype::F32, [128, 64])]);
            let (_, silu) = g.push_node(Op::Binary(BinaryOp::Mul), vec![h_f32[0], sig[0]], vec![Shape::new(Dtype::F32, [128, 64])]);
            let (_, h_bf16) = g.push_node(Op::Convert, vec![silu[0]], vec![Shape::new(Dtype::Bf16, [128, 64])]);
            let (_, y) = g.push_node(Op::Dot(dot_kn), vec![h_bf16[0], w2[0]], vec![Shape::new(Dtype::F32, [128, 64])]);
            g.outputs = vec![y[0], h_bf16[0]];

            let idx = GraphIndex::build(&g);
            let claimed = HashSet::new();
            let reps = fuse_tiled_regions(&g, &idx, facts, &opts, &|_| true, &claimed);
            assert_eq!(reps.len(), 1, "Gemm->Silu->Gemm must fuse: {reps:?}");
            assert_eq!(reps[0].composite_name, COMPOSITE_TILED_FUSED_NAME);
            assert_eq!(reps[0].results.len(), 2, "escaping intermediate must materialize as output 1");
            let dag = decode_dag_hex(attr_str(&reps[0].attrs, "dag_hex").unwrap()).unwrap();
            assert_eq!(dag.stages.len(), 3);
            assert_eq!(dag.bridges[1].placement, BridgePlacement::OnChipAndMaterialize);
        }

        // 2. Real production multi-head GQA causal + sliding_window (`window_size=5 -> window_left=4`)
        //    + softcap `rime.attention -> [Transpose] -> Reshape -> Gemm(W_o)` (BHSD & BSHD), plus
        //    escaping-LSE rejection guard.
        for (bshd, export_lse) in [(false, false), (true, false), (false, true)] {
            let mut g = Graph::default();
            let q_sh = if bshd { [2u64, 64, 4, 64] } else { [2, 4, 64, 64] };
            let kv_sh = if bshd { [2u64, 64, 2, 64] } else { [2, 2, 64, 64] };
            let (_, q) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, q_sh)]);
            let (_, k) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, kv_sh)]);
            let (_, v) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::Bf16, kv_sh)]);
            let (_, wo) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(Dtype::Bf16, [256, 64])]);
            let (_, att_out) = g.push_node(
                Op::Composite {
                    name: "rime.attention".into(),
                    version: 1,
                    attrs: vec![
                        ("direction".into(), AttrVal::Str("forward".into())),
                        ("layout".into(), AttrVal::Str(if bshd { "bshd" } else { "bhsd" }.into())),
                        ("mask".into(), AttrVal::Str("sliding_window".into())),
                        ("window_size".into(), AttrVal::I64(5)),
                        ("scale".into(), AttrVal::F64(0.125)),
                        ("softcap".into(), AttrVal::Bool(true)),
                        ("softcap_val".into(), AttrVal::F64(30.0)),
                    ],
                },
                vec![q[0], k[0], v[0]],
                vec![Shape::new(Dtype::Bf16, q_sh), Shape::new(Dtype::F32, [2, 4, 64])],
            );
            let o_bshd = if bshd {
                att_out[0]
            } else {
                g.push_node(
                    Op::Transpose { perm: vec![0, 2, 1, 3] },
                    vec![att_out[0]],
                    vec![Shape::new(Dtype::Bf16, [2, 64, 4, 64])],
                ).1[0]
            };
            let (_, o_2d) = g.push_node(Op::Reshape, vec![o_bshd], vec![Shape::new(Dtype::Bf16, [128, 256])]);
            let (_, y) = g.push_node(
                Op::Composite { name: "rime.gemm".into(), version: 1, attrs: vec![("b_layout".into(), AttrVal::Str("kn".into()))] },
                vec![o_2d[0], wo[0]],
                vec![Shape::new(Dtype::F32, [128, 64])],
            );
            g.outputs = if export_lse { vec![y[0], att_out[1]] } else { vec![y[0]] };
            let idx = GraphIndex::build(&g);
            let claimed = HashSet::new();
            let reps = fuse_tiled_regions(&g, &idx, facts, &opts, &|_| true, &claimed);
            if export_lse {
                assert!(reps.is_empty(), "escaping log2 LSE must decline cleanly");
            } else {
                assert_eq!(reps.len(), 1, "production Attention->Gemm (bshd={bshd}) must fuse: {reps:?}");
                let dag = decode_dag_hex(attr_str(&reps[0].attrs, "dag_hex").unwrap()).unwrap();
                assert!(matches!(
                    dag.stages[0].kind,
                    FusedStageKind::Attention {
                        heads_q: 4, heads_kv: 2, head_dim: 64, causal: true,
                        window_left: Some(4), bshd: got_bshd, ..
                    } if got_bshd == bshd
                ));
                assert_eq!(dag.bridges[0].placement, BridgePlacement::ReduceAcrossGrid);
            }
        }

        // 3. Real production `schema.rs` `rime.recurrence_chunk_o` (`[q, k, v_new, h_chunks, decay] -> [out, scores, qg]`)
        //    multi-head GQA -> `Reshape -> Gemm(W_o)` exporting `[Y, scores, qg]`.
        {
            let mut g = Graph::default();
            let (_, q) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [1, 128, 2, 64])]);
            let (_, k) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [1, 128, 2, 64])]);
            let (_, v) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::Bf16, [1, 128, 4, 64])]);
            let (_, h) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(Dtype::F32, [1, 4, 2, 64, 64])]);
            let (_, decay) = g.push_node(Op::Parameter(4), vec![], vec![Shape::new(Dtype::F32, [1, 128, 4])]);
            let (_, wo) = g.push_node(Op::Parameter(5), vec![], vec![Shape::new(Dtype::Bf16, [256, 64])]);
            let chunk_attrs = vec![
                ("decay".into(), AttrVal::Str("per_head".into())),
                ("delta_rule".into(), AttrVal::Bool(true)),
                ("score_tape".into(), AttrVal::Bool(true)),
                ("query_tape".into(), AttrVal::Bool(true)),
            ];
            let chunk_shapes = vec![Shape::new(Dtype::Bf16, [1, 128, 4, 64]); 3];
            let (_, rec_out) = g.push_node(
                Op::Composite { name: "rime.recurrence_chunk_o".into(), version: 1, attrs: chunk_attrs },
                vec![q[0], k[0], v[0], h[0], decay[0]],
                chunk_shapes,
            );
            let (_, o_2d) = g.push_node(Op::Reshape, vec![rec_out[0]], vec![Shape::new(Dtype::Bf16, [128, 256])]);
            let (_, y) = g.push_node(
                Op::Composite { name: "rime.gemm".into(), version: 1, attrs: vec![("b_layout".into(), AttrVal::Str("kn".into()))] },
                vec![o_2d[0], wo[0]],
                vec![Shape::new(Dtype::F32, [128, 64])],
            );
            g.outputs = vec![y[0], rec_out[1], rec_out[2]];
            let idx = GraphIndex::build(&g);
            let claimed = HashSet::new();
            let reps = fuse_tiled_regions(&g, &idx, facts, &opts, &|_| true, &claimed);
            assert_eq!(reps.len(), 1, "production Recurrence(ChunkO)->Gemm must fuse: {reps:?}");
            let dag = decode_dag_hex(attr_str(&reps[0].attrs, "dag_hex").unwrap()).unwrap();
            assert!(matches!(
                dag.stages[0].kind,
                FusedStageKind::Recurrence {
                    kind: FusedRecurrenceKind::ChunkO,
                    chunk_size: 64,
                    heads_k: 2,
                    heads_v: 4,
                    decay: FusedDecayKind::PerHead,
                    delta_rule: true,
                    score_tape: true,
                    query_tape: true,
                    readout: FusedReadout::After,
                    ..
                }
            ));
            assert_eq!(reps[0].operands.len(), 6);
            assert_eq!(reps[0].results.len(), 3);
            assert_eq!(dag.bridges[0].placement, BridgePlacement::ReduceAcrossGrid);
        }

        // 4. Dew production `rime.gemm` attrs (`epilogue="plain"` + omitted `b_layout` defaulting
        //    to schema default `"nk"` -> `transpose_b=true`) on both rectangular `[64, 256]` and
        //    square `[64, 64]` weights.
        {
            let mut g = Graph::default();
            let (_, x) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [128, 64])]);
            let (_, w1) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [64, 64])]);
            let (_, w2) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::Bf16, [32, 64])]);
            let dew_gemm_attrs = vec![
                ("epilogue".into(), AttrVal::Str("plain".into())),
                ("scale_mode".into(), AttrVal::Str("none".into())),
            ];
            let (_, h) = g.push_node(
                Op::Composite { name: "rime.gemm".into(), version: 1, attrs: dew_gemm_attrs.clone() },
                vec![x[0], w1[0]],
                vec![Shape::new(Dtype::Bf16, [128, 64])],
            );
            let (_, y) = g.push_node(
                Op::Composite { name: "rime.gemm".into(), version: 1, attrs: dew_gemm_attrs },
                vec![h[0], w2[0]],
                vec![Shape::new(Dtype::F32, [128, 32])],
            );
            g.outputs = vec![y[0]];
            let idx = GraphIndex::build(&g);
            let claimed = HashSet::new();
            let reps = fuse_tiled_regions(&g, &idx, facts, &opts, &|_| true, &claimed);
            assert_eq!(reps.len(), 1, "Dew epilogue=plain + omitted b_layout Gemm chain must fuse: {reps:?}");
            let dag = decode_dag_hex(attr_str(&reps[0].attrs, "dag_hex").unwrap()).unwrap();
            assert!(matches!(dag.stages[0].kind, FusedStageKind::Gemm { m: 128, n: 64, k: 64, transpose_b: true, .. }));
            assert!(matches!(dag.stages[1].kind, FusedStageKind::Gemm { m: 128, n: 32, k: 64, transpose_b: true, .. }));
        }

        // 5. RMSNorm -> Gemm strict attribute contract: `weight_offset=true` (Gemma/Qwen4 `1+w`)
        //    and bias-only (`has_weight=false, has_bias=true`) MUST be declined; plain
        //    `weight_offset=false, has_weight=true` fuses cleanly.
        for (label, extra_attrs, want_fused) in [
            ("plain_weighted", vec![("has_weight", AttrVal::Bool(true)), ("weight_offset", AttrVal::Bool(false))], true),
            ("weight_offset_true", vec![("has_weight", AttrVal::Bool(true)), ("weight_offset", AttrVal::Bool(true))], false),
            ("bias_only", vec![("has_weight", AttrVal::Bool(false)), ("has_bias", AttrVal::Bool(true))], false),
        ] {
            let mut g = Graph::default();
            let (_, x) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [128, 64])]);
            let (_, aux) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [64])]);
            let (_, w) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::Bf16, [64, 64])]);
            let mut nattrs = vec![
                ("kind".into(), AttrVal::Str("rmsnorm".into())),
                ("residual".into(), AttrVal::Str("none".into())),
                ("epilogue".into(), AttrVal::Str("plain".into())),
                ("eps".into(), AttrVal::F64(1e-6)),
            ];
            for (k, v) in extra_attrs {
                nattrs.push((k.into(), v));
            }
            let (_, n_out) = g.push_node(
                Op::Composite { name: "rime.row_norm_fwd".into(), version: 1, attrs: nattrs },
                vec![x[0], aux[0]],
                vec![Shape::new(Dtype::Bf16, [128, 64]), Shape::new(Dtype::F32, [128])],
            );
            let (_, y) = g.push_node(
                Op::Dot(DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![0] }),
                vec![n_out[0], w[0]],
                vec![Shape::new(Dtype::F32, [128, 64])],
            );
            g.outputs = vec![y[0]];
            let idx = GraphIndex::build(&g);
            let claimed = HashSet::new();
            let reps = fuse_tiled_regions(&g, &idx, facts, &opts, &|_| true, &claimed);
            assert_eq!(
                reps.len() == 1,
                want_fused,
                "{label}: RMSNorm->Gemm fusion expectation mismatch, got {reps:?}"
            );
        }

        // 6. Deterministic mode refuses multi-head `ReduceAcrossGrid` Attention/Recurrence -> Gemm
        //    while allowing single-head `OnChipOnly` chains and propagating `deterministic=true`.
        {
            let det_opts = RewriteOptions { deterministic: true, ..opts.clone() };
            let check_det = |g: &mut Graph, src: ValueId, wo: ValueId, k_dim: u64, want_fused: bool, label: &str| {
                let (_, rs) = g.push_node(Op::Reshape, vec![src], vec![Shape::new(Dtype::Bf16, [64, k_dim])]);
                let (_, y) = g.push_node(
                    Op::Dot(DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![0] }),
                    vec![rs[0], wo],
                    vec![Shape::new(Dtype::F32, [64, 64])],
                );
                g.outputs = vec![y[0]];
                let idx = GraphIndex::build(g);
                let claimed = HashSet::new();
                let reps = fuse_tiled_regions(g, &idx, facts, &det_opts, &|_| true, &claimed);
                assert_eq!(reps.len() == 1, want_fused, "{label}: {reps:?}");
                if want_fused {
                    assert!(attr_bool(&reps[0].attrs, "deterministic", false));
                }
            };
            for (heads_q, want_fused) in [(4u64, false), (1u64, true)] {
                let mut g = Graph::default();
                let (_, q) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [1, heads_q, 64, 64])]);
                let (_, k) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [1, 1, 64, 64])]);
                let (_, v) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::Bf16, [1, 1, 64, 64])]);
                let (_, wo) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(Dtype::Bf16, [heads_q * 64, 64])]);
                let (_, ao) = g.push_node(
                    Op::Composite {
                        name: "rime.attention".into(),
                        version: 1,
                        attrs: vec![
                            ("direction".into(), AttrVal::Str("forward".into())),
                            ("layout".into(), AttrVal::Str("bhsd".into())),
                            ("mask".into(), AttrVal::Str("causal".into())),
                        ],
                    },
                    vec![q[0], k[0], v[0]],
                    vec![Shape::new(Dtype::Bf16, [1, heads_q, 64, 64]), Shape::new(Dtype::F32, [1, heads_q, 64])],
                );
                let (_, tr) = g.push_node(Op::Transpose { perm: vec![0, 2, 1, 3] }, vec![ao[0]], vec![Shape::new(Dtype::Bf16, [1, 64, heads_q, 64])]);
                check_det(&mut g, tr[0], wo[0], heads_q * 64, want_fused, &format!("det attention heads_q={heads_q}"));
            }
            for (heads_v, want_fused) in [(2u64, false), (1u64, true)] {
                let mut g = Graph::default();
                let (_, q) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [1, 64, 1, 64])]);
                let (_, k) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [1, 64, 1, 64])]);
                let (_, v) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::Bf16, [1, 64, heads_v, 64])]);
                let (_, h) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(Dtype::F32, [1, heads_v, 1, 64, 64])]);
                let (_, wo) = g.push_node(Op::Parameter(4), vec![], vec![Shape::new(Dtype::Bf16, [heads_v * 64, 64])]);
                let (_, ro) = g.push_node(
                    Op::Composite {
                        name: "rime.recurrence_chunk_o".into(),
                        version: 1,
                        attrs: vec![("decay".into(), AttrVal::Str("none".into()))],
                    },
                    vec![q[0], k[0], v[0], h[0]],
                    vec![Shape::new(Dtype::Bf16, [1, 64, heads_v, 64])],
                );
                check_det(&mut g, ro[0], wo[0], heads_v * 64, want_fused, &format!("det recurrence heads_v={heads_v}"));
            }
        }

        // 7. Strict ChunkO chunk-size (`RECURRENCE_CHUNK = 64`): `T = 96, NC = 2` (unpinned)
        //    must decline cleanly rather than mis-inferring `C = T / NC = 48` and reading `H[1]`
        //    at token 48 instead of token 64.
        {
            let mut g = Graph::default();
            let (_, q) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [1, 96, 2, 64])]);
            let (_, k) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [1, 96, 2, 64])]);
            let (_, v) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::Bf16, [1, 96, 4, 64])]);
            let (_, h) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(Dtype::F32, [1, 4, 2, 64, 64])]);
            let (_, wo) = g.push_node(Op::Parameter(4), vec![], vec![Shape::new(Dtype::Bf16, [256, 64])]);
            let (_, ro) = g.push_node(
                Op::Composite {
                    name: "rime.recurrence_chunk_o".into(),
                    version: 1,
                    attrs: vec![("decay".into(), AttrVal::Str("none".into()))],
                },
                vec![q[0], k[0], v[0], h[0]],
                vec![Shape::new(Dtype::Bf16, [1, 96, 4, 64])],
            );
            let (_, o2) = g.push_node(Op::Reshape, vec![ro[0]], vec![Shape::new(Dtype::Bf16, [96, 256])]);
            let (_, y) = g.push_node(
                Op::Dot(DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![0] }),
                vec![o2[0], wo[0]],
                vec![Shape::new(Dtype::F32, [96, 64])],
            );
            g.outputs = vec![y[0]];
            let idx = GraphIndex::build(&g);
            let claimed = HashSet::new();
            let reps = fuse_tiled_regions(&g, &idx, facts, &opts, &|_| true, &claimed);
            assert!(reps.is_empty(), "T=96, NC=2 partial-chunk ChunkO must decline: {reps:?}");
        }

        // 8. Rounding preservation: `BF16 Dot -> Bf16 -> Convert(F32) -> F32 Gemm` must preserve
        //    the intermediate BF16 rounding via an explicit `round bf16` Elementwise hook stage
        //    rather than dropping the Convert and handing off unrounded F32.
        {
            let mut g = Graph::default();
            let dot_kn = DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![0] };
            let (_, a) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [128, 64])]);
            let (_, w1) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [64, 64])]);
            let (_, w2) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::F32, [64, 64])]);
            let (_, h_bf16) = g.push_node(Op::Dot(dot_kn.clone()), vec![a[0], w1[0]], vec![Shape::new(Dtype::Bf16, [128, 64])]);
            let (_, h_f32) = g.push_node(Op::Convert, vec![h_bf16[0]], vec![Shape::new(Dtype::F32, [128, 64])]);
            let (_, y) = g.push_node(Op::Dot(dot_kn), vec![h_f32[0], w2[0]], vec![Shape::new(Dtype::F32, [128, 64])]);
            g.outputs = vec![y[0]];
            let idx = GraphIndex::build(&g);
            let claimed = HashSet::new();
            let reps = fuse_tiled_regions(&g, &idx, facts, &opts, &|_| true, &claimed);
            assert_eq!(reps.len(), 1, "Bf16->F32 Convert chain should fuse via rounding EW hook: {reps:?}");
            let dag = decode_dag_hex(attr_str(&reps[0].attrs, "dag_hex").unwrap()).unwrap();
            assert_eq!(dag.stages.len(), 3, "must preserve BF16 rounding in an explicit Elementwise stage");
            assert!(matches!(
                &dag.stages[1].kind,
                FusedStageKind::Elementwise { hook_program } if hook_program.contains("round bf16")
            ), "Elementwise hook must round to bf16, got {:?}", dag.stages[1].kind);
        }

        // 9. Per-op controls & version enforcement: pinned tiles/stages/CLC/PDL, per-op
        //    `attention(deterministic=true)` multi-head, F64 `dropout > 0`, `requested_value_block`,
        //    and RMSNorm `version != 1` / `uses_pdl=true` must all decline cleanly.
        {
            // (a) `rime.gemm` with pinned tile / stages / CLC / PDL.
            for (k, v) in [
                ("requested_tile_m", AttrVal::I64(64)),
                ("requested_stages", AttrVal::I64(3)),
                ("uses_clc", AttrVal::Bool(true)),
                ("uses_pdl", AttrVal::Bool(true)),
            ] {
                let mut g = Graph::default();
                let (_, x) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [128, 64])]);
                let (_, w1) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [64, 64])]);
                let (_, w2) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::Bf16, [64, 64])]);
                let (_, h) = g.push_node(
                    Op::Composite { name: "rime.gemm".into(), version: 1, attrs: vec![(k.into(), v)] },
                    vec![x[0], w1[0]],
                    vec![Shape::new(Dtype::Bf16, [128, 64])],
                );
                let (_, y) = g.push_node(
                    Op::Composite { name: "rime.gemm".into(), version: 1, attrs: vec![] },
                    vec![h[0], w2[0]],
                    vec![Shape::new(Dtype::F32, [128, 64])],
                );
                g.outputs = vec![y[0]];
                let idx = GraphIndex::build(&g);
                let claimed = HashSet::new();
                assert!(
                    fuse_tiled_regions(&g, &idx, facts, &opts, &|_| true, &claimed).is_empty(),
                    "rime.gemm control {k} must not be silently dropped"
                );
            }

            // (b) `rime.attention` per-op `deterministic=true` (multi-head), F64 `dropout=0.1`,
            //     `block_q=64`, `uses_pdl=true`, and lossy `F32 -> Bf16` Convert around projection.
            for (label, extra_attr) in [
                ("per_op_det", ("deterministic", AttrVal::Bool(true))),
                ("dropout_f64", ("dropout", AttrVal::F64(0.1))),
                ("pinned_block_q", ("block_q", AttrVal::I64(64))),
                ("attn_pdl", ("uses_pdl", AttrVal::Bool(true))),
            ] {
                let mut g = Graph::default();
                let (_, q) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [1, 4, 64, 64])]);
                let (_, k) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [1, 2, 64, 64])]);
                let (_, v) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::Bf16, [1, 2, 64, 64])]);
                let (_, wo) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(Dtype::Bf16, [256, 64])]);
                let (_, ao) = g.push_node(
                    Op::Composite {
                        name: "rime.attention".into(),
                        version: 1,
                        attrs: vec![
                            ("direction".into(), AttrVal::Str("forward".into())),
                            ("layout".into(), AttrVal::Str("bhsd".into())),
                            ("mask".into(), AttrVal::Str("causal".into())),
                            (extra_attr.0.into(), extra_attr.1),
                        ],
                    },
                    vec![q[0], k[0], v[0]],
                    vec![Shape::new(Dtype::Bf16, [1, 4, 64, 64]), Shape::new(Dtype::F32, [1, 4, 64])],
                );
                let (_, tr) = g.push_node(Op::Transpose { perm: vec![0, 2, 1, 3] }, vec![ao[0]], vec![Shape::new(Dtype::Bf16, [1, 64, 4, 64])]);
                let (_, rs) = g.push_node(Op::Reshape, vec![tr[0]], vec![Shape::new(Dtype::Bf16, [64, 256])]);
                let (_, y) = g.push_node(
                    Op::Dot(DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![0] }),
                    vec![rs[0], wo[0]],
                    vec![Shape::new(Dtype::F32, [64, 64])],
                );
                g.outputs = vec![y[0]];
                let idx = GraphIndex::build(&g);
                let claimed = HashSet::new();
                assert!(
                    fuse_tiled_regions(&g, &idx, facts, &opts, &|_| true, &claimed).is_empty(),
                    "attention {label} must decline cleanly"
                );
            }

            // (c) `rime.recurrence_chunk_o` `requested_value_block=32` and `uses_pdl=true`.
            for (k, v) in [("requested_value_block", AttrVal::I64(32)), ("uses_pdl", AttrVal::Bool(true))] {
                let mut g = Graph::default();
                let (_, q) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [1, 64, 1, 64])]);
                let (_, k_in) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [1, 64, 1, 64])]);
                let (_, v_in) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::Bf16, [1, 64, 1, 64])]);
                let (_, h) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(Dtype::F32, [1, 1, 1, 64, 64])]);
                let (_, wo) = g.push_node(Op::Parameter(4), vec![], vec![Shape::new(Dtype::Bf16, [64, 64])]);
                let (_, ro) = g.push_node(
                    Op::Composite {
                        name: "rime.recurrence_chunk_o".into(),
                        version: 1,
                        attrs: vec![("decay".into(), AttrVal::Str("none".into())), (k.into(), v)],
                    },
                    vec![q[0], k_in[0], v_in[0], h[0]],
                    vec![Shape::new(Dtype::Bf16, [1, 64, 1, 64])],
                );
                let (_, rs) = g.push_node(Op::Reshape, vec![ro[0]], vec![Shape::new(Dtype::Bf16, [64, 64])]);
                let (_, y) = g.push_node(
                    Op::Dot(DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![0] }),
                    vec![rs[0], wo[0]],
                    vec![Shape::new(Dtype::F32, [64, 64])],
                );
                g.outputs = vec![y[0]];
                let idx = GraphIndex::build(&g);
                let claimed = HashSet::new();
                assert!(
                    fuse_tiled_regions(&g, &idx, facts, &opts, &|_| true, &claimed).is_empty(),
                    "ChunkO control {k} must decline cleanly"
                );
            }
        }

        // 10. Non-greedy overlapping anchor proposal: `G1 -> G2 -> G3` must propose BOTH
        //     `(G1, G2)` AND `(G2, G3)` into the MILP rather than letting `(G1, G2)` claim `G2`.
        {
            let mut g = Graph::default();
            let dot_kn = DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![0] };
            let (_, x) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [128, 64])]);
            let (_, w1) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [64, 64])]);
            let (_, w2) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::Bf16, [64, 64])]);
            let (_, w3) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(Dtype::Bf16, [64, 64])]);
            let (_, h1) = g.push_node(Op::Dot(dot_kn.clone()), vec![x[0], w1[0]], vec![Shape::new(Dtype::Bf16, [128, 64])]);
            let (g2_id, h2) = g.push_node(Op::Dot(dot_kn.clone()), vec![h1[0], w2[0]], vec![Shape::new(Dtype::Bf16, [128, 64])]);
            let (g3_id, y) = g.push_node(Op::Dot(dot_kn), vec![h2[0], w3[0]], vec![Shape::new(Dtype::F32, [128, 64])]);
            g.outputs = vec![y[0]];
            let idx = GraphIndex::build(&g);
            let claimed = HashSet::new();
            let reps = fuse_tiled_regions(&g, &idx, facts, &opts, &|_| true, &claimed);
            let anchors: Vec<NodeId> = reps.iter().map(|r| r.anchor).collect();
            assert_eq!(anchors, vec![g2_id, g3_id], "G1->G2->G3 must propose both overlapping chains: {reps:?}");
        }
    }
}
