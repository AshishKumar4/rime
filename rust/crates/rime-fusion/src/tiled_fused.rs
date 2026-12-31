//! Arbitrary cross-template Tile-Graph fusion (`rime.tiled_fused`, `#![forbid(unsafe_code)]`).
//!
//! Recognizes adjacent producer -> [optional elementwise] -> consumer template chains across
//! Stage 5 (`rime-xla`) and Stage 6 (`rime-pjrt`):
//! - `Gemm -> [Elementwise] -> Gemm` (Blackwell TS TMEM or Hopper/Ampere SMEM handoff, optional
//!   intermediate materialization when escaping for backward)
//! - `RowReduce(RmsNorm) -> Gemm` (keeping normalized rows strictly on-chip)
//! - `Attention -> Gemm` (single-head FlashAttention -> O-projection on-chip via `FlashSoftmaxFinalize`)
//! - `Recurrence -> Gemm` (canonical `"RTFD"` v1 descriptor; gated by `build_tiled_fused_program`)
//!
//! Every candidate is validated against `rime_schedule::fused_dag::build_tiled_fused_program`
//! (one single hardware/schedule source of truth) before entering the unified global MILP.

#![forbid(unsafe_code)]

use std::collections::{BTreeSet, HashSet};

use rime_facts::catalog::target_for_sm;
use rime_ptx::codegen::legalize::NvidiaTargetFacts;
use rime_schedule::fused_dag::{
    BridgePlacement, BridgeSpace, FusedBridge, FusedDecayKind, FusedOutputSlot,
    FusedRecurrenceKind, FusedStage, FusedStageKind, FusedTensorSlot, FusedValueRef,
    TILED_FUSED_DAG_VERSION, TiledFusedDag, build_tiled_fused_program,
};
use rime_schedule::ir::{MemorySpace, ScalarDType, TargetCapabilities};
use rime_schedule::tile_graph::RowReduceMode;

use crate::RewriteOptions;
use crate::boundary_fusion::{attr_bool as opt_attr_bool, attr_str, find_attr};
use crate::hook_build::{TileGrid, compile_hook_subgraph};
use crate::ir::{
    AttrVal, BinaryOp, Dtype, Graph, GraphIndex, NodeId, Op, ReduceKind, Replacement, SlotShape,
    UnaryOp, ValueId,
};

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
    for pair in raw.chunks_exact(2) {
        bytes.push((nibble(pair[0])? << 4) | nibble(pair[1])?);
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
        Op::Composite { name, attrs, .. } if name == "rime.gemm" => {
            if attrs.iter().any(|(k, v)| match k.as_str() {
                "hook" | "prologue_a" | "epilogue" => !matches!(v, AttrVal::Str(s) if s.is_empty()),
                "accumulate" | "inplace" => matches!(v, AttrVal::Bool(true)),
                "b_parts" => matches!(v, AttrVal::I64(n) if *n > 1),
                "requested_splits" => matches!(v, AttrVal::I64(n) if *n > 0),
                _ => false,
            }) {
                return None;
            }
            match attrs.iter().find(|(k, _)| k == "b_layout").map(|(_, v)| v) {
                Some(AttrVal::Str(s)) if s == "nk" => true,
                Some(AttrVal::Str(s)) if s == "kn" => false,
                None => false,
                _ => return None,
            }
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
    stage0: FusedStage,
    stage1: FusedStage,
    handoff_dtype: ScalarDType,
    placement: BridgePlacement,
    space: BridgeSpace,
    accurate: bool,
) -> TiledFusedDag {
    TiledFusedDag {
        version: TILED_FUSED_DAG_VERSION,
        inputs,
        outputs,
        stages: vec![stage0, stage1],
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
        if matches!(n.op, Op::Convert) && n.operands.as_slice() == [prod_out] {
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
    finalize_tiled_fused_candidate(ctx, g2.node_id, replaced, &[g1.lhs, g1.rhs, g2.rhs], &result_vals, dag)
}

/// Pattern 2: `RowReduce(RmsNorm) -> Gemm` keeping normalized rows strictly on-chip.
fn try_fuse_rmsnorm_gemm(
    ctx: &TiledFusedCtx<'_>,
    claimed: &HashSet<NodeId>,
    gemm: &PlainGemm2d,
) -> Option<Replacement> {
    let (graph, index) = (ctx.graph, ctx.index);
    let (norm_id, norm_slot) = index.producer_of(gemm.lhs)?;
    if norm_slot != 0 || claimed.contains(&norm_id) {
        return None;
    }
    let norm = graph.node(norm_id);
    let Op::Composite { name, attrs, .. } = &norm.op else {
        return None;
    };
    if name != "rime.row_norm_fwd"
        || !matches!(attr_str(attrs, "kind"), None | Some("rmsnorm"))
        || !matches!(attr_str(attrs, "residual"), None | Some("none"))
        || !matches!(attr_str(attrs, "epilogue"), None | Some("plain"))
        || attr_bool(attrs, "emit_msq", false)
        || attr_bool(attrs, "after_cast", false)
    {
        return None;
    }
    let eps = match find_attr(attrs, "eps") {
        Some(AttrVal::F64(f)) => *f as f32,
        _ => 1e-6f32,
    };
    let (x_val, gamma_opt) = match norm.operands.as_slice() {
        [x] => (*x, None),
        [x, g] => (*x, Some(*g)),
        _ => return None,
    };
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
        norm_dt,
        BridgePlacement::OnChipOnly,
        BridgeSpace::Smem,
        ctx.options.accurate,
    );
    finalize_tiled_fused_candidate(ctx, gemm.node_id, vec![norm_id, gemm.node_id], &operand_vals, &[gemm.out], dag)
}

/// Matches `Broadcast(Reduce { dims: [1], kind: want_kind }(want_src))` inside softmax.
fn match_row_bcast_reduce(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    bcast_val: ValueId,
    want_kind: ReduceKind,
    want_src: ValueId,
    replaced: &mut Vec<NodeId>,
) -> Option<()> {
    let (b_id, _) = index.producer_of(bcast_val)?;
    if claimed.contains(&b_id) || !matches!(graph.node(b_id).op, Op::Broadcast { .. }) {
        return None;
    }
    let (r_id, _) = index.producer_of(graph.node(b_id).operands[0])?;
    if claimed.contains(&r_id) {
        return None;
    }
    let Op::Reduce { dims, kind } = &graph.node(r_id).op else {
        return None;
    };
    if *kind != want_kind || dims.as_slice() != [1] || graph.node(r_id).operands.as_slice() != [want_src] {
        return None;
    }
    replaced.push(b_id);
    replaced.push(r_id);
    Some(())
}

/// Matches a real production `rime.attention` (`direction="forward"|"fwd"`, rank-4 BHSD or BSHD,
/// multi-head/GQA, `full`/`causal`/`sliding_window`, optional `softcap`, optional escaping `lse`)
/// feeding `[Transpose(0,2,1,3)?] -> Reshape([B*Sq, Hq*Dv]) -> [Convert?] -> Gemm(W_o)`.
fn try_fuse_production_attention_gemm(
    ctx: &TiledFusedCtx<'_>,
    claimed: &HashSet<NodeId>,
    wo_gemm: &PlainGemm2d,
) -> Option<Replacement> {
    let (graph, index) = (ctx.graph, ctx.index);
    let mut replaced: Vec<NodeId> = vec![wo_gemm.node_id];
    let mut cur = wo_gemm.lhs;
    let handoff_dtype = fusion_to_scalar_dtype(graph.value_shape(cur).dtype)?;

    // Optional narrowing cast before `W_o`.
    if let Some((cnid, _)) = index.producer_of(cur)
        && !claimed.contains(&cnid)
        && matches!(graph.node(cnid).op, Op::Convert)
        && graph.node(cnid).operands.len() == 1
    {
        replaced.push(cnid);
        cur = graph.node(cnid).operands[0];
    }

    // Required `Reshape` flattening `[B, Sq, Hq, Dv]` (or `[B, Hq, Sq, Dv]` when `Hq == 1`) -> `[B*Sq, Hq*Dv]`.
    let (rsh_id, _) = index.producer_of(cur)?;
    if claimed.contains(&rsh_id) || !matches!(graph.node(rsh_id).op, Op::Reshape) {
        return None;
    }
    replaced.push(rsh_id);
    cur = graph.node(rsh_id).operands[0];
    let rsh_in_dims = graph.value_shape(cur).dims.clone();
    if rsh_in_dims.len() != 4 {
        return None;
    }

    // Optional `Transpose { perm: [0, 2, 1, 3] }` converting BHSD `[B, Hq, Sq, Dv]` -> BSHD `[B, Sq, Hq, Dv]`.
    let mut had_bhsd_transpose = false;
    if let Some((tid, _)) = index.producer_of(cur)
        && !claimed.contains(&tid)
        && matches!(&graph.node(tid).op, Op::Transpose { perm } if perm.as_slice() == [0, 2, 1, 3])
    {
        replaced.push(tid);
        cur = graph.node(tid).operands[0];
        had_bhsd_transpose = true;
    }

    // Producer must be `rime.attention` result slot 0 (`out`).
    let (att_id, att_slot) = index.producer_of(cur)?;
    if att_slot != 0 || claimed.contains(&att_id) {
        return None;
    }
    let att = graph.node(att_id);
    let Op::Composite { name, version: 1, attrs } = &att.op else {
        return None;
    };
    if name != "rime.attention" || att.operands.len() != 3 || att.results.is_empty() {
        return None;
    }
    if !matches!(attr_str(attrs, "direction"), Some("forward" | "fwd")) {
        return None;
    }
    // Decline any extra attention edge feature not yet lowered into `TiledFusedDag`.
    let has_unsupported_attr = attrs.iter().any(|(k, v)| match k.as_str() {
        "gate" | "rope" | "bias" | "sinks" | "initial" => !matches!(v, AttrVal::Str(s) if s == "none" || s.is_empty()),
        "values" => matches!(v, AttrVal::Str(s) if s != "value"),
        "precision" => matches!(v, AttrVal::Str(s) if s != "default"),
        "spans" | "ids" | "bits" | "dropout" | "drop_queries" | "drop_keys"
        | "query_scales" | "key_scales" | "query_norm" | "key_norm"
        | "keeps_ungated" | "keeps_prologued" => matches!(v, AttrVal::Bool(true)),
        "output_scale" | "rounds" | "fill" => true,
        _ => false,
    });
    if has_unsupported_attr {
        return None;
    }
    let bshd = match attr_str(attrs, "layout") {
        Some("bshd") => true,
        None | Some("bhsd") => false,
        _ => return None,
    };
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
        || (if bshd { v_sh.dims[1] != seq_kv || v_sh.dims[2] != heads_kv } else { v_sh.dims[1] != heads_kv || v_sh.dims[2] != seq_kv })
        || k_sh.dims[3] != head_dim
        || batch.checked_mul(seq_q) != Some(wo_gemm.m)
        || heads_q.checked_mul(value_dim) != Some(wo_gemm.k)
    {
        return None;
    }
    let scale_f32 = match find_attr(attrs, "scale") {
        Some(AttrVal::F64(f)) if f.is_finite() && *f > 0.0 => *f as f32,
        _ => return None,
    };
    let (causal, window_left) = match attr_str(attrs, "mask") {
        Some("full") => (false, None),
        Some("causal") => (true, None),
        Some("sliding_window") => {
            let win = match find_attr(attrs, "window_size") {
                Some(AttrVal::I64(w)) => u32::try_from(*w).ok().filter(|&w| w > 0)?,
                _ => return None,
            };
            (true, Some(win))
        }
        _ => return None,
    };
    let softcap_bits = if attr_bool(attrs, "softcap", false) {
        match find_attr(attrs, "softcap_val") {
            Some(AttrVal::F64(v)) if v.is_finite() && *v > 0.0 => (*v as f32).to_bits(),
            _ => return None,
        }
    } else {
        0u32
    };
    replaced.push(att_id);
    let rep_set: HashSet<NodeId> = replaced.iter().copied().collect();

    // Export escaping `lse` (result slot 1 of `rime.attention`) when live for backward.
    let mut att_res_dtypes = vec![handoff_dtype];
    let out_shape_4d = if bshd {
        vec![batch, seq_q, heads_q, value_dim]
    } else {
        vec![batch, heads_q, seq_q, value_dim]
    };
    let mut att_res_shapes = vec![out_shape_4d];
    let mut outputs = vec![FusedOutputSlot {
        source: FusedValueRef::StageOutput { stage: 1, output: 0 },
        dtype: wo_gemm.out_dtype,
        shape: vec![wo_gemm.m, wo_gemm.n],
        escapes: true,
    }];
    let mut result_vals = vec![wo_gemm.out];
    if let Some(&lse_val) = att.results.get(1) {
        let lse_escapes = index.graph_outputs.contains(&lse_val)
            || index.users[lse_val.0 as usize].iter().any(|u| !rep_set.contains(u));
        if lse_escapes {
            let lse_sh = graph.value_shape(lse_val);
            let lse_dt = fusion_to_scalar_dtype(lse_sh.dtype)?;
            att_res_dtypes.push(lse_dt);
            att_res_shapes.push(lse_sh.dims.clone());
            outputs.push(FusedOutputSlot {
                source: FusedValueRef::StageOutput { stage: 0, output: 1 },
                dtype: lse_dt,
                shape: lse_sh.dims.clone(),
                escapes: true,
            });
            result_vals.push(lse_val);
        }
    }
    // Reject if a 3rd auxiliary result (e.g. `lse_tail`) escapes.
    for &extra_res in att.results.iter().skip(2) {
        if index.graph_outputs.contains(&extra_res)
            || index.users[extra_res.0 as usize].iter().any(|u| !rep_set.contains(u))
        {
            return None;
        }
    }

    let operand_vals = [q_val, k_val, v_val, wo_gemm.rhs];
    let inputs: Vec<FusedTensorSlot> = operand_vals
        .iter()
        .map(|&v| slot_from_value(graph, v))
        .collect::<Option<_>>()?;
    let placement = if heads_q > 1 {
        BridgePlacement::ReduceAcrossGrid
    } else {
        BridgePlacement::OnChipOnly
    };
    let dag = two_stage_dag(
        inputs,
        outputs,
        FusedStage {
            kind: FusedStageKind::Attention {
                heads_q: u32::try_from(heads_q).ok()?,
                heads_kv: u32::try_from(heads_kv).ok()?,
                head_dim: u32::try_from(head_dim).ok()?,
                value_dim: u32::try_from(value_dim).ok()?,
                scale_bits: scale_f32.to_bits(),
                causal,
                softcap_bits,
                window_left,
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
            result_dtypes: att_res_dtypes,
            result_shapes: att_res_shapes,
        },
        gemm_stage(
            wo_gemm,
            FusedValueRef::StageOutput { stage: 0, output: 0 },
            FusedValueRef::ExternalInput(3),
            wo_gemm.out_dtype,
        ),
        handoff_dtype,
        placement,
        BridgeSpace::Smem,
        ctx.options.accurate,
    );
    finalize_tiled_fused_candidate(ctx, wo_gemm.node_id, replaced, &operand_vals, &result_vals, dag)
}

/// Pattern 3: `Attention -> Gemm` matching EITHER real production multi-head/GQA/causal
/// `rime.attention -> [Transpose?] -> Reshape -> Gemm(W_o)` OR raw 2D single-head
/// `Q @ K^T -> softmax -> @ V -> @ W_o`.
fn try_fuse_attention_gemm(
    ctx: &TiledFusedCtx<'_>,
    claimed: &HashSet<NodeId>,
    wo_gemm: &PlainGemm2d,
) -> Option<Replacement> {
    if let Some(rep) = try_fuse_production_attention_gemm(ctx, claimed, wo_gemm) {
        return Some(rep);
    }
    let (graph, index) = (ctx.graph, ctx.index);
    let mut replaced: Vec<NodeId> = vec![wo_gemm.node_id];
    let mut o_val = wo_gemm.lhs;
    let handoff_dtype = fusion_to_scalar_dtype(graph.value_shape(o_val).dtype)?;

    let strip_opt_convert = |v: ValueId, rep: &mut Vec<NodeId>| -> ValueId {
        if let Some((cnid, _)) = index.producer_of(v)
            && !claimed.contains(&cnid)
            && matches!(graph.node(cnid).op, Op::Convert)
            && graph.node(cnid).operands.len() == 1
        {
            rep.push(cnid);
            return graph.node(cnid).operands[0];
        }
        v
    };
    o_val = strip_opt_convert(o_val, &mut replaced);

    let (pv_id, _) = index.producer_of(o_val)?;
    if claimed.contains(&pv_id) {
        return None;
    }
    let pv = parse_plain_gemm_2d(graph, pv_id)?;
    if pv.transpose_b || pv.m != wo_gemm.m || pv.n != wo_gemm.k {
        return None;
    }
    replaced.push(pv_id);
    let (v_val, seq_q, seq_kv, head_dim) = (pv.rhs, pv.m, pv.k, pv.n);
    let head_dim_u32 = u32::try_from(head_dim).ok()?;

    let prob_val = strip_opt_convert(pv.lhs, &mut replaced);
    let (div_id, _) = index.producer_of(prob_val)?;
    if claimed.contains(&div_id) || !matches!(graph.node(div_id).op, Op::Binary(BinaryOp::Div)) {
        return None;
    }
    replaced.push(div_id);
    let (exp_val, sum_bcast_val) = (graph.node(div_id).operands[0], graph.node(div_id).operands[1]);
    match_row_bcast_reduce(graph, index, claimed, sum_bcast_val, ReduceKind::Sum, exp_val, &mut replaced)?;

    let (exp_id, _) = index.producer_of(exp_val)?;
    if claimed.contains(&exp_id) || !matches!(graph.node(exp_id).op, Op::Unary(UnaryOp::Exp)) {
        return None;
    }
    replaced.push(exp_id);
    let (sub_id, _) = index.producer_of(graph.node(exp_id).operands[0])?;
    if claimed.contains(&sub_id) || !matches!(graph.node(sub_id).op, Op::Binary(BinaryOp::Sub)) {
        return None;
    }
    replaced.push(sub_id);
    let (scores_val, max_bcast_val) = (graph.node(sub_id).operands[0], graph.node(sub_id).operands[1]);
    match_row_bcast_reduce(graph, index, claimed, max_bcast_val, ReduceKind::Max, scores_val, &mut replaced)?;

    let mut qk_val = scores_val;
    let mut scale_f32 = 1.0f32;
    let mut optional_aux: Vec<NodeId> = Vec::new();
    if let Some((mul_id, _)) = index.producer_of(qk_val)
        && !claimed.contains(&mul_id)
        && matches!(graph.node(mul_id).op, Op::Binary(BinaryOp::Mul))
    {
        let (a, b) = (graph.node(mul_id).operands[0], graph.node(mul_id).operands[1]);
        let try_const = |cand: ValueId| -> Option<(f32, Vec<NodeId>)> {
            let mut cur = cand;
            let mut aux = Vec::new();
            while let Some((nid, _)) = index.producer_of(cur) {
                match &graph.node(nid).op {
                    Op::Constant(c) => {
                        aux.push(nid);
                        return c.as_f64().map(|f| (f as f32, aux));
                    }
                    Op::Broadcast { .. } | Op::Reshape => {
                        aux.push(nid);
                        cur = graph.node(nid).operands[0];
                    }
                    _ => return None,
                }
            }
            None
        };
        if let Some((s, aux)) = try_const(b) {
            scale_f32 = s;
            replaced.push(mul_id);
            optional_aux.extend(aux);
            qk_val = a;
        } else if let Some((s, aux)) = try_const(a) {
            scale_f32 = s;
            replaced.push(mul_id);
            optional_aux.extend(aux);
            qk_val = b;
        }
    }

    let (qk_id, _) = index.producer_of(qk_val)?;
    if claimed.contains(&qk_id) {
        return None;
    }
    let qk = parse_plain_gemm_2d(graph, qk_id)?;
    if qk.transpose_b || qk.m != seq_q || qk.k != head_dim || qk.n != seq_kv {
        return None;
    }
    replaced.push(qk_id);
    let (q_val, kt_val) = (qk.lhs, qk.rhs);
    let q_dt = graph.value_shape(q_val).dtype;
    if graph.value_shape(kt_val).dtype != q_dt
        || graph.value_shape(v_val).dtype != q_dt
        || graph.value_shape(wo_gemm.rhs).dtype != graph.value_shape(wo_gemm.lhs).dtype
    {
        return None;
    }
    let mut rep_set: HashSet<NodeId> = replaced.iter().copied().collect();
    loop {
        let mut added = false;
        for &opt in &optional_aux {
            if rep_set.contains(&opt) || claimed.contains(&opt) {
                continue;
            }
            let private = graph.node(opt).results.iter().all(|&rv| {
                !index.graph_outputs.contains(&rv)
                    && index.users[rv.0 as usize].iter().all(|u| rep_set.contains(u))
            });
            if private {
                rep_set.insert(opt);
                replaced.push(opt);
                added = true;
            }
        }
        if !added {
            break;
        }
    }

    let operand_vals = [q_val, kt_val, v_val, wo_gemm.rhs];
    let inputs: Vec<FusedTensorSlot> = operand_vals
        .iter()
        .map(|&v| slot_from_value(graph, v))
        .collect::<Option<_>>()?;
    let dag = two_stage_dag(
        inputs,
        vec![FusedOutputSlot {
            source: FusedValueRef::StageOutput { stage: 1, output: 0 },
            dtype: wo_gemm.out_dtype,
            shape: vec![seq_q, wo_gemm.n],
            escapes: true,
        }],
        FusedStage {
            kind: FusedStageKind::Attention {
                heads_q: 1,
                heads_kv: 1,
                head_dim: head_dim_u32,
                value_dim: head_dim_u32,
                scale_bits: scale_f32.to_bits(),
                causal: false,
                softcap_bits: 0,
                window_left: None,
                window_right: None,
                has_bias: false,
                has_mask: false,
                has_sinks: false,
                has_seg_ids: false,
                bshd: false,
            },
            operands: vec![
                FusedValueRef::ExternalInput(0),
                FusedValueRef::ExternalInput(1),
                FusedValueRef::ExternalInput(2),
            ],
            result_dtypes: vec![handoff_dtype],
            result_shapes: vec![vec![seq_q, head_dim]],
        },
        gemm_stage(
            wo_gemm,
            FusedValueRef::StageOutput { stage: 0, output: 0 },
            FusedValueRef::ExternalInput(3),
            wo_gemm.out_dtype,
        ),
        handoff_dtype,
        BridgePlacement::OnChipOnly,
        BridgeSpace::Smem,
        ctx.options.accurate,
    );
    finalize_tiled_fused_candidate(ctx, wo_gemm.node_id, replaced, &operand_vals, &[wo_gemm.out], dag)
}

/// Builds a canonical `"RTFD"` v1 `Recurrence -> Gemm` [`TiledFusedDag`] from a recognized
/// Stage 4 recurrence producer (`rime.recurrence_chunk_o`, `rime.recurrence_chunk_h`,
/// `rime.recurrence_step_staged`, or `rime.depthwise_conv1d_fwd`) feeding a 2D `Gemm`.
pub fn build_recurrence_gemm_dag(
    graph: &Graph,
    rec_nid: NodeId,
    gemm_nid: NodeId,
    accurate: bool,
) -> Option<(TiledFusedDag, Vec<ValueId>, Vec<ValueId>)> {
    let rec = graph.node(rec_nid);
    let Op::Composite { name, attrs, .. } = &rec.op else {
        return None;
    };
    let kind = match name.as_str() {
        "rime.recurrence_chunk_o" => FusedRecurrenceKind::ChunkO,
        "rime.recurrence_chunk_h" => FusedRecurrenceKind::ChunkH,
        "rime.recurrence_step_staged" => FusedRecurrenceKind::StepStaged,
        "rime.depthwise_conv1d_fwd" => FusedRecurrenceKind::ShortConv,
        _ => return None,
    };
    let gemm = parse_plain_gemm_2d(graph, gemm_nid)?;
    let rec_out = rec.results.first().copied()?;
    if rec_out != gemm.lhs {
        return None;
    }
    let get_u32 = |k: &str| match find_attr(attrs, k) {
        Some(AttrVal::I64(n)) => u32::try_from(*n).ok(),
        _ => None,
    };
    let chunk_size = get_u32("chunk_size").unwrap_or(64);
    let heads = get_u32("heads").or_else(|| get_u32("key_heads")).unwrap_or(1);
    let head_dim = get_u32("head_dim").unwrap_or_else(|| {
        rec.operands
            .first()
            .and_then(|&v| graph.value_shape(v).dims.last().copied())
            .and_then(|d| u32::try_from(d).ok())
            .unwrap_or_else(|| (gemm.k / u64::from(heads.max(1))) as u32)
    });
    let value_dim = get_u32("value_dim").unwrap_or_else(|| (gemm.k / u64::from(heads.max(1))) as u32);
    let delta_rule = attr_bool(attrs, "delta_rule", false);
    let decay_kind = match attr_str(attrs, "decay_kind") {
        Some("per_head") => FusedDecayKind::PerHead,
        Some("per_key_dim") => FusedDecayKind::PerKeyDim,
        _ if rec.operands.len() == 4 => FusedDecayKind::PerHead,
        _ => FusedDecayKind::None,
    };
    let handoff_dtype = fusion_to_scalar_dtype(graph.value_shape(rec_out).dtype)?;
    let mut operand_vals: Vec<ValueId> = rec.operands.clone();
    let rec_op_refs: Vec<FusedValueRef> = (0..operand_vals.len() as u32)
        .map(FusedValueRef::ExternalInput)
        .collect();
    let w_idx = operand_vals.len() as u32;
    operand_vals.push(gemm.rhs);
    let inputs: Vec<FusedTensorSlot> = operand_vals
        .iter()
        .map(|&v| slot_from_value(graph, v))
        .collect::<Option<_>>()?;
    let mut rec_res_dtypes = vec![handoff_dtype];
    let mut rec_res_shapes = vec![vec![gemm.m, gemm.k]];
    let mut outputs = vec![FusedOutputSlot {
        source: FusedValueRef::StageOutput { stage: 1, output: 0 },
        dtype: gemm.out_dtype,
        shape: vec![gemm.m, gemm.n],
        escapes: true,
    }];
    let mut out_vals = vec![gemm.out];
    if let Some(&h_final) = rec.results.get(1) {
        let h_sh = graph.value_shape(h_final);
        let h_dt = fusion_to_scalar_dtype(h_sh.dtype)?;
        rec_res_dtypes.push(h_dt);
        rec_res_shapes.push(h_sh.dims.clone());
        outputs.push(FusedOutputSlot {
            source: FusedValueRef::StageOutput { stage: 0, output: 1 },
            dtype: h_dt,
            shape: h_sh.dims.clone(),
            escapes: true,
        });
        out_vals.push(h_final);
    }
    let dag = two_stage_dag(
        inputs,
        outputs,
        FusedStage {
            kind: FusedStageKind::Recurrence {
                kind,
                chunk_size,
                heads,
                head_dim,
                value_dim,
                decay_kind,
                delta_rule,
            },
            operands: rec_op_refs,
            result_dtypes: rec_res_dtypes,
            result_shapes: rec_res_shapes,
        },
        gemm_stage(
            &gemm,
            FusedValueRef::StageOutput { stage: 0, output: 0 },
            FusedValueRef::ExternalInput(w_idx),
            gemm.out_dtype,
        ),
        handoff_dtype,
        BridgePlacement::OnChipOnly,
        BridgeSpace::Smem,
        accurate,
    );
    Some((dag, operand_vals, out_vals))
}

/// Proposes cross-template `rime.tiled_fused` candidates across `graph`, returning every
/// schedule-validated, cost-checked, admitted replacement to compete in the global MILP.
pub fn fuse_tiled_regions(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
    admit: &dyn Fn(&Replacement) -> bool,
    claimed: &mut HashSet<NodeId>,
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
            .or_else(|| try_fuse_rmsnorm_gemm(&ctx, claimed, &gemm))
            .or_else(|| try_fuse_gemm_chain(&ctx, claimed, &gemm))
            .or_else(|| {
                let (rec_nid, _) = index.producer_of(gemm.lhs)?;
                if claimed.contains(&rec_nid) {
                    return None;
                }
                let (dag, op_vals, out_vals) =
                    build_recurrence_gemm_dag(graph, rec_nid, gemm.node_id, options.accurate)?;
                finalize_tiled_fused_candidate(&ctx, gemm.node_id, vec![rec_nid, gemm.node_id], &op_vals, &out_vals, dag)
            });
        if let Some(rep) = matched {
            claimed.extend(rep.replaced_nodes.iter().copied());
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

    use crate::ir::{DotDims, ScalarConst, Shape};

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
            let mut claimed = HashSet::new();
            let reps = fuse_tiled_regions(&g, &idx, facts, &opts, &|_| true, &mut claimed);
            assert_eq!(reps.len(), 1, "Gemm->Silu->Gemm must fuse: {reps:?}");
            assert_eq!(reps[0].composite_name, COMPOSITE_TILED_FUSED_NAME);
            assert_eq!(reps[0].results.len(), 2, "escaping intermediate must materialize as output 1");
            let dag = decode_dag_hex(attr_str(&reps[0].attrs, "dag_hex").unwrap()).unwrap();
            assert_eq!(dag.stages.len(), 3);
            assert_eq!(dag.bridges[1].placement, BridgePlacement::OnChipAndMaterialize);
        }

        // 2. `Attention(Q, K^T, V) -> Gemm(O @ W_o)` on-chip single-head chain.
        {
            let mut g = Graph::default();
            let (_, q) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [64, 64])]);
            let (_, kt) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [64, 64])]);
            let (_, v) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::Bf16, [64, 64])]);
            let (_, wo) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(Dtype::Bf16, [64, 64])]);
            let dot_kn = DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![0] };
            let (_, qk) = g.push_node(Op::Dot(dot_kn.clone()), vec![q[0], kt[0]], vec![Shape::new(Dtype::F32, [64, 64])]);
            let (_, sc) = g.push_node(Op::Constant(ScalarConst::from_f32(0.125)), vec![], vec![Shape::new(Dtype::F32, [64, 64])]);
            let (_, scores) = g.push_node(Op::Binary(BinaryOp::Mul), vec![qk[0], sc[0]], vec![Shape::new(Dtype::F32, [64, 64])]);
            let (_, mx) = g.push_node(Op::Reduce { dims: vec![1], kind: ReduceKind::Max }, vec![scores[0]], vec![Shape::new(Dtype::F32, [64])]);
            let (_, mxb) = g.push_node(Op::Broadcast { dims: vec![0] }, vec![mx[0]], vec![Shape::new(Dtype::F32, [64, 64])]);
            let (_, shifted) = g.push_node(Op::Binary(BinaryOp::Sub), vec![scores[0], mxb[0]], vec![Shape::new(Dtype::F32, [64, 64])]);
            let (_, ex) = g.push_node(Op::Unary(UnaryOp::Exp), vec![shifted[0]], vec![Shape::new(Dtype::F32, [64, 64])]);
            let (_, sm) = g.push_node(Op::Reduce { dims: vec![1], kind: ReduceKind::Sum }, vec![ex[0]], vec![Shape::new(Dtype::F32, [64])]);
            let (_, smb) = g.push_node(Op::Broadcast { dims: vec![0] }, vec![sm[0]], vec![Shape::new(Dtype::F32, [64, 64])]);
            let (_, p_f32) = g.push_node(Op::Binary(BinaryOp::Div), vec![ex[0], smb[0]], vec![Shape::new(Dtype::F32, [64, 64])]);
            let (_, p_bf16) = g.push_node(Op::Convert, vec![p_f32[0]], vec![Shape::new(Dtype::Bf16, [64, 64])]);
            let (_, o_f32) = g.push_node(Op::Dot(dot_kn.clone()), vec![p_bf16[0], v[0]], vec![Shape::new(Dtype::F32, [64, 64])]);
            let (_, o_bf16) = g.push_node(Op::Convert, vec![o_f32[0]], vec![Shape::new(Dtype::Bf16, [64, 64])]);
            let (_, y) = g.push_node(Op::Dot(dot_kn), vec![o_bf16[0], wo[0]], vec![Shape::new(Dtype::F32, [64, 64])]);
            g.outputs = vec![y[0]];

            let idx = GraphIndex::build(&g);
            let mut claimed = HashSet::new();
            let reps = fuse_tiled_regions(&g, &idx, facts, &opts, &|_| true, &mut claimed);
            assert_eq!(reps.len(), 1, "Attention->Gemm must fuse: {reps:?}");
            let dag = decode_dag_hex(attr_str(&reps[0].attrs, "dag_hex").unwrap()).unwrap();
            assert!(matches!(dag.stages[0].kind, FusedStageKind::Attention { head_dim: 64, .. }));
            assert!(matches!(dag.stages[1].kind, FusedStageKind::Gemm { m: 64, n: 64, k: 64, .. }));
        }

        // 3. `Recurrence(ChunkO) -> Gemm` live on-chip fusion (`[Q, K, V, g, W_o] -> Y`).
        {
            let mut g = Graph::default();
            let (_, q) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [128, 64])]);
            let (_, k) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [128, 64])]);
            let (_, v) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::Bf16, [128, 64])]);
            let (_, decay) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(Dtype::F32, [128])]);
            let (_, wo) = g.push_node(Op::Parameter(4), vec![], vec![Shape::new(Dtype::Bf16, [64, 64])]);
            let (_, rec_o) = g.push_node(
                Op::Composite {
                    name: "rime.recurrence_chunk_o".into(),
                    version: 1,
                    attrs: vec![
                        ("chunk_size".into(), AttrVal::I64(64)),
                        ("heads".into(), AttrVal::I64(1)),
                        ("decay_kind".into(), AttrVal::Str("per_head".into())),
                    ],
                },
                vec![q[0], k[0], v[0], decay[0]],
                vec![Shape::new(Dtype::Bf16, [128, 64])],
            );
            let (_, y) = g.push_node(
                Op::Composite { name: "rime.gemm".into(), version: 1, attrs: vec![("b_layout".into(), AttrVal::Str("kn".into()))] },
                vec![rec_o[0], wo[0]],
                vec![Shape::new(Dtype::F32, [128, 64])],
            );
            g.outputs = vec![y[0]];
            let idx = GraphIndex::build(&g);
            let mut claimed = HashSet::new();
            let reps = fuse_tiled_regions(&g, &idx, facts, &opts, &|_| true, &mut claimed);
            assert_eq!(reps.len(), 1, "Recurrence(ChunkO)->Gemm must fuse: {reps:?}");
            let dag = decode_dag_hex(attr_str(&reps[0].attrs, "dag_hex").unwrap()).unwrap();
            assert!(matches!(dag.stages[0].kind, FusedStageKind::Recurrence { kind: FusedRecurrenceKind::ChunkO, decay_kind: FusedDecayKind::PerHead, .. }));
            assert_eq!(reps[0].operands.len(), 5);
        }
    }
}
