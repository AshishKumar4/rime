//! Arbitrary cross-template Tile-Graph fusion (`rime.tiled_fused`, `#![forbid(unsafe_code)]`).
//!
//! Connected producers share a typed stage per graph value. Consumers can
//! demand independent windows, and each escaping value owns a distinct drain.
//! Head projections retain their physical batch, head and sequence domains.
//!
//! Every candidate is validated against `rime_schedule::fused_dag::build_tiled_fused_program`
//! (one single hardware/schedule source of truth) before entering the unified global MILP.

#![forbid(unsafe_code)]

use std::collections::{BTreeSet, HashMap, HashSet};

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
use crate::hook_build::{TileGrid, compile_hook_subgraph};
use crate::ir::{AttrVal, Dtype, Graph, GraphIndex, NodeId, Op, Replacement, SlotShape, ValueId};

/// Canonical composite name for unified cross-template Tile-Graph fusions.
pub const COMPOSITE_TILED_FUSED_NAME: &str = "rime.tiled_fused";

/// Encodes a canonical [`TiledFusedDag`] (`"RTFD"`) as deterministic lowercase hex for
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
    TiledFusedDag::decode(&bytes)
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

/// A product with contiguous batch dimensions and two contracting axes.
struct MatrixProduct {
    node_id: NodeId,
    lhs: ValueId,
    rhs: ValueId,
    out: ValueId,
    m: u64,
    n: u64,
    k: u64,
    batch: Option<u64>,
    transpose_a: bool,
    transpose_b: bool,
    out_dtype: ScalarDType,
}

fn gemm_stage(
    g: &MatrixProduct,
    lhs: FusedValueRef,
    rhs: FusedValueRef,
    result_dtype: ScalarDType,
) -> FusedStage {
    FusedStage {
        kind: FusedStageKind::Gemm {
            m: g.m,
            n: g.n,
            k: g.k,
            batch: g.batch.unwrap_or(1),
            transpose_a: g.transpose_a,
            transpose_b: g.transpose_b,
            accum_dtype: ScalarDType::F32,
            cta_group: 1,
        },
        operands: vec![lhs, rhs],
        result_dtypes: vec![result_dtype],
        result_shapes: vec![g.batch.map_or_else(|| vec![g.m, g.n], |b| vec![b, g.m, g.n])],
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

fn matrix_product(graph: &Graph, nid: NodeId) -> Option<MatrixProduct> {
    let node = graph.node(nid);
    if node.operands.len() != 2 || node.results.len() != 1 {
        return None;
    }
    let (lhs, rhs, out) = (node.operands[0], node.operands[1], node.results[0]);
    let (lsh, rsh, osh) = (graph.value_shape(lhs), graph.value_shape(rhs), graph.value_shape(out));
    if let Op::Dot(dims) = &node.op && !dims.lhs_batch.is_empty() {
        let mm = crate::product_fusion::match_batched_matmul(graph, nid, dims)?;
        return Some(MatrixProduct {
            node_id: nid, lhs: mm.a_val, rhs: mm.b_val, out: mm.out_val, batch: Some(mm.batch),
            m: mm.m, k: mm.k, n: mm.n, transpose_a: mm.a_km, transpose_b: !mm.b_kn,
            out_dtype: fusion_to_scalar_dtype(osh.dtype)?,
        });
    }
    if lsh.rank() != 2 || rsh.rank() != 2 || osh.rank() != 2 {
        return None;
    }
    let out_dtype = fusion_to_scalar_dtype(osh.dtype)?;
    let mut transpose_a = false;
    let transpose_b = match &node.op {
        Op::Dot(d) => {
            if !d.rhs_batch.is_empty() { return None; }
            transpose_a = match d.lhs_contract.as_slice() {
                [0] => true, [1] => false, _ => return None,
            };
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
    let m = lsh.dims[usize::from(transpose_a)];
    let k = lsh.dims[usize::from(!transpose_a)];
    let n = if transpose_b { rsh.dims[0] } else { rsh.dims[1] };
    let rhs_k = if transpose_b { rsh.dims[1] } else { rsh.dims[0] };
    if rhs_k != k || osh.dims.as_slice() != [m, n] || m == 0 || n == 0 || k == 0 {
        return None;
    }
    Some(MatrixProduct { node_id: nid, lhs, rhs, out, m, n, k, batch: None, transpose_a, transpose_b, out_dtype })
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

fn is_bridge_pointwise(op: &Op) -> bool {
    matches!(op, Op::Unary(_) | Op::Binary(_) | Op::Compare(_) | Op::Select | Op::Clamp | Op::Convert | Op::Constant(_) | Op::Broadcast { .. })
}

/// Restore the original output type at the head boundary. Keep any
/// intermediate narrowing as a typed expression on that tile. The
/// projection's own input edge performs the last storage conversion.
fn projection_conversions(mut dag: TiledFusedDag, types: &[Dtype]) -> Option<TiledFusedDag> {
    use rime_schedule::hook_ir::Builder;
    let first = *types.first()?;
    let source = fusion_to_scalar_dtype(first)?;
    dag.stages[0].result_dtypes[0] = source;
    if types.len() <= 2 { return Some(dag); }
    let mut builder = Builder::new(1);
    let mut lane = builder.lane(0).ok()?;
    for &dt in &types[1..types.len()-1] {
        lane = builder.round(dt.to_hook_dtype()?, lane).ok()?;
    }
    let result = types.last()?.to_hook_dtype()?;
    builder.output(lane, result).ok()?;
    let stage = FusedStage {
        kind: FusedStageKind::Elementwise { hook_program: builder.finish().ok()?.canonical() },
        operands: vec![FusedValueRef::StageOutput { stage: 0, output: 0 }],
        result_dtypes: vec![dag.bridges[0].handoff_dtype],
        result_shapes: vec![dag.stages[0].result_shapes[0].clone()],
    };
    dag.stages.insert(1, stage);
    dag.stages[2].operands[0] = FusedValueRef::StageOutput { stage: 1, output: 0 };
    dag.bridges[0].producer_stage = 1;
    dag.bridges[0].consumer_stage = 2;
    dag.bridges.insert(0, fused_bridge(0, 1, source, BridgePlacement::OnChipOnly, BridgeSpace::Smem));
    for output in &mut dag.outputs {
        if let FusedValueRef::StageOutput { stage: id, .. } = &mut output.source && *id == 1 { *id = 2; }
    }
    Some(dag)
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
) -> Option<(Vec<NodeId>, String)> {
    let sh_prod = graph.value_shape(prod_out);
    let sh_cons = graph.value_shape(cons_in);
    if sh_prod.dims != sh_cons.dims {
        return None;
    }
    let mut visited = HashSet::new();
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
        if index.escapes(rv, &visited)
        {
            return None;
        }
    }
    let mut ordered: Vec<NodeId> = visited.into_iter().collect();
    ordered.sort_by_key(|n| index.topo_pos.get(n).copied().unwrap_or(usize::MAX));
    let grid = TileGrid::from_shape(sh_cons)?;
    let compiled = compile_hook_subgraph(graph, index, &grid, &[prod_out], &ordered, &[cons_in], true)?;
    if !compiled.sides.is_empty() {
        return None;
    }
    Some((ordered, compiled.program.canonical()))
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
    dag.validate().ok()?;
    replaced_nodes.sort_by_key(|n| ctx.index.topo_pos.get(n).copied().unwrap_or(usize::MAX));
    replaced_nodes.dedup();
    let replaced_set: HashSet<NodeId> = replaced_nodes.iter().copied().collect();
    let exported: HashSet<ValueId> = result_vals.iter().copied().collect();
    for &nid in &replaced_nodes {
        for &rv in &ctx.graph.node(nid).results {
            if exported.contains(&rv) {
                continue;
            }
            if ctx.index.escapes(rv, &replaced_set)
            {
                return None;
            }
        }
    }
    if !crate::hook_build::is_region_cycle_free(ctx.graph, ctx.index, &replaced_nodes, operand_vals.iter().copied()) {
        return None;
    }
    let bind = |v, shape: &[u64], dtype| {
        let original = ctx.graph.value_shape(v);
        let elements = shape.iter().try_fold(1u64, |p, &d| p.checked_mul(d))?;
        (original.num_elements()? == elements && fusion_to_scalar_dtype(original.dtype)? == dtype)
            .then(|| SlotShape::bound(v, original.dtype, shape.to_vec()))
    };
    let operands = operand_vals.iter().zip(&dag.inputs).map(|(&v,s)| bind(v, &s.shape, s.dtype)).collect::<Option<_>>()?;
    let results = result_vals.iter().zip(&dag.outputs).map(|(&v,s)| bind(v, &s.shape, s.dtype)).collect::<Option<_>>()?;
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
        operands,
        results,
        0.0,
    );
    let saved = crate::candidate_saved_seconds(ctx.graph, ctx.index, ctx.target, &[&rep], &[]);
    if !saved.is_finite() || (ctx.options.use_cost_gate && saved <= 0.0) {
        return None;
    }
    rep.estimated_saved_seconds = saved;
    if !(ctx.admit)(&rep) { return None; }
    let prog = build_tiled_fused_program("probe", &dag, ctx.caps).ok()?;
    let backing = prog.shared_backing_map().ok()?;
    let gmem_in = prog.schedule.views.iter().filter(|v| v.space == MemorySpace::Gmem && !v.is_output
        && !backing.contains_key(&v.id)).count();
    let gmem_out = prog.schedule.views.iter().filter(|v| v.space == MemorySpace::Gmem && v.is_output).count();
    if gmem_in != operand_vals.len() || gmem_out != result_vals.len() {
        return None;
    }
    Some(rep)
}

/// Bind graph values just once. A value shared by two consumers creates
/// two edges, with the same typed producer and independent tile demands.
struct RegionGraph<'a, 'g> {
    ctx: &'a TiledFusedCtx<'g>,
    claimed: &'a HashSet<NodeId>,
    units: Vec<(ValueId, FusedStage)>,
    bindings: HashMap<ValueId, FusedValueRef>,
    inputs: Vec<ValueId>,
    absorbed: HashSet<NodeId>,
    accurate: bool,
    boundary: Option<usize>,
}

impl<'a, 'g> RegionGraph<'a, 'g> {
    fn build(ctx: &'a TiledFusedCtx<'g>, claimed: &'a HashSet<NodeId>, root: ValueId, boundary: Option<usize>) -> Option<Replacement> {
        let mut region = Self {
            ctx, claimed, boundary, units: Vec::new(), bindings: HashMap::new(),
            inputs: Vec::new(), absorbed: HashSet::new(), accurate: ctx.options.accurate,
        };
        let FusedValueRef::StageOutput { stage, .. } = region.read(root)? else { return None };
        if stage == 0 || !region.units.iter().any(|(_, s)| matches!(s.kind, FusedStageKind::Gemm { .. })) {
            return None;
        }
        let mut outputs = Vec::new();
        let mut results = Vec::new();
        let mut bridges = Vec::new();
        for (index, (value, op)) in region.units.iter().enumerate().rev() {
            if *value == root || ctx.index.escapes(*value, &region.absorbed) {
                outputs.push(FusedOutputSlot {
                    source: region.bindings[value], dtype: op.result_dtypes[0],
                    shape: op.result_shapes[0].clone(), escapes: true,
                });
                results.push(*value);
            }
            for (operand, source) in op.operands.iter().enumerate() {
                if let FusedValueRef::StageOutput { stage: producer, .. } = *source {
                    let (v, p) = &region.units[producer as usize];
                    let placement = if ctx.index.escapes(*v, &region.absorbed) {
                        BridgePlacement::OnChipAndMaterialize
                    } else { BridgePlacement::OnChipOnly };
                    bridges.push(FusedBridge {
                        consumer_operand: operand as u32,
                        ..fused_bridge(producer, index as u32, p.result_dtypes[0], placement, BridgeSpace::Auto)
                    });
                }
            }
        }
        bridges.sort_by_key(|edge| (edge.consumer_stage, edge.consumer_operand));
        // Flatten only contiguous leading batch axes into the physical
        // grid's Z dimension. Stage slots keep the frontend value id.
        let mut inputs = Vec::new();
        for &v in &region.inputs {
            let mut slot = slot_from_value(ctx.graph, v)?;
            if let [batch @ .., m, n] = slot.shape.as_slice() && batch.len() > 1 {
                let b = batch.iter().try_fold(1u64, |p, &d| p.checked_mul(d))?;
                slot.shape = vec![b, *m, *n];
            }
            inputs.push(slot);
        }
        let dag = TiledFusedDag {
            version: TILED_FUSED_DAG_VERSION,
            inputs,
            stages: region.units.into_iter().map(|(_, stage)| stage).collect(),
            outputs, bridges, accurate: region.accurate,
        };
        let (anchor, _) = ctx.index.producer_of(root)?;
        finalize_tiled_fused_candidate(ctx, anchor, region.absorbed.into_iter().collect(),
            &region.inputs, &results, dag, ctx.options.deterministic)
    }

    fn bind(&mut self, value: ValueId, op: FusedStage) -> FusedValueRef {
        let source = FusedValueRef::StageOutput { stage: self.units.len() as u32, output: 0 };
        self.bindings.insert(value, source);
        self.units.push((value, op));
        source
    }

    fn external(&mut self, value: ValueId) -> FusedValueRef {
        *self.bindings.entry(value).or_insert_with(|| {
            let id = self.inputs.len() as u32;
            self.inputs.push(value);
            FusedValueRef::ExternalInput(id)
        })
    }

    fn producer(&self, value: ValueId) -> Option<NodeId> {
        let (node, output) = self.ctx.index.producer_of(value)?;
        (output == 0 && !self.claimed.contains(&node)
            && self.boundary.is_none_or(|b| self.ctx.index.topo_pos[&node] >= b)).then_some(node)
    }

    fn read(&mut self, value: ValueId) -> Option<FusedValueRef> {
        if let Some(bound) = self.bindings.get(&value) { return Some(*bound); }
        let Some(id) = self.producer(value) else { return Some(self.external(value)); };
        let graph = self.ctx.graph;
        let node = graph.node(id);
        let shape = graph.value_shape(value);
        let stage = if let Some(mm) = matrix_product(graph, id) {
            if graph.value_shape(mm.lhs).dtype != graph.value_shape(mm.rhs).dtype { return None; }
            let lhs = self.read(mm.lhs)?;
            let rhs = self.read(mm.rhs)?;
            gemm_stage(&mm, lhs, rhs, mm.out_dtype)
        } else if let Op::Composite { name, version: 1, attrs } = &node.op
            && name == "rime.row_norm_fwd" && shape.rank() == 2
        {
            let norm = crate::boundary_fusion::parse_rmsnorm_fwd_attrs(attrs, false, true)?;
            if norm.uses_pdl || node.operands.len() != 1 + usize::from(norm.has_weight) { return None; }
            let x = node.operands[0];
            let input = graph.value_shape(x);
            if input.dims != shape.dims { return None; }
            let mut operands = vec![self.read(x)?];
            if norm.has_weight {
                let w = node.operands[1];
                if graph.value_shape(w).dims != [shape.dims[1]] || graph.value_shape(w).dtype != input.dtype { return None; }
                operands.push(self.external(w));
            }
            self.accurate |= norm.accurate;
            FusedStage {
                kind: FusedStageKind::RowReduce {
                    mode: RowReduceMode::RmsNorm { eps_bits: (norm.eps as f32).to_bits() },
                    has_weight: norm.has_weight,
                },
                operands, result_dtypes: vec![fusion_to_scalar_dtype(shape.dtype)?],
                result_shapes: vec![shape.dims.clone()],
            }
        } else if let Op::Composite { name, version: 1, attrs } = &node.op
            && name == "rime.swiglu" && shape.rank() == 2
        {
            use crate::boundary_fusion::{SwigluMatchLayout, build_swiglu_hook_program, parse_fwd_swiglu_attrs};
            if crate::ir::has_duplicate_attrs(attrs) { return None; }
            let layout = match node.operands.as_slice() {
                [v] if graph.value_shape(*v).dims == [shape.dims[0], shape.dims[1].checked_mul(2)?]
                    && graph.value_shape(*v).dtype == shape.dtype => SwigluMatchLayout::Packed,
                [gate, up] if graph.value_shape(*gate) == shape && graph.value_shape(*up) == shape => SwigluMatchLayout::Apart,
                _ => return None,
            };
            let (accurate, pdl) = parse_fwd_swiglu_attrs(attrs, layout)?;
            if pdl || attrs.iter().any(|(k,v)| matches!(k.as_str(), "threads_per_block" | "row_width_hint")
                && *v != AttrVal::I64(0)) { return None; }
            self.accurate |= accurate;
            FusedStage {
                kind: FusedStageKind::Elementwise { hook_program: build_swiglu_hook_program(shape.dtype)?.canonical() },
                operands: node.operands.iter().map(|&v| self.read(v)).collect::<Option<_>>()?,
                result_dtypes: vec![fusion_to_scalar_dtype(shape.dtype)?], result_shapes: vec![shape.dims.clone()],
            }
        } else if is_bridge_pointwise(&node.op) && shape.rank() == 2 {
            let mut frontier = vec![value];
            let mut seeds = BTreeSet::new();
            let mut visited = HashSet::new();
            while let Some(v) = frontier.pop() {
                if !visited.insert(v) { continue; }
                if let Some(parent) = self.producer(v)
                    && is_bridge_pointwise(&graph.node(parent).op)
                {
                    frontier.extend(graph.node(parent).operands.iter().copied());
                } else { seeds.insert(v); }
            }
            let (operands, hook_program) = if let Some(&seed) = seeds.first()
                && seeds.len() == 1
                && let Some((nodes, hook)) = collect_bridge_elementwise(
                    graph, self.ctx.index, seed, value, self.claimed)
            {
                self.absorbed.extend(nodes);
                (vec![self.read(seed)?], hook)
            } else {
                use crate::ir::BinaryOp;
                use rime_schedule::hook_ir::{Binary, Builder};
                let ([left,right], Op::Binary(op)) = (node.operands.as_slice(), &node.op) else {
                    let [input] = node.operands.as_slice() else { return None };
                    let grid = TileGrid::from_shape(shape)?;
                    let hook = compile_hook_subgraph(graph, self.ctx.index, &grid, &[*input], &[id], &[value], true)?;
                    if !hook.sides.is_empty() { return None; }
                    let source = self.read(*input)?;
                    self.absorbed.insert(id);
                    return Some(self.bind(value, FusedStage {
                        kind: FusedStageKind::Elementwise { hook_program: hook.program.canonical() },
                        operands: vec![source], result_dtypes: vec![fusion_to_scalar_dtype(shape.dtype)?],
                        result_shapes: vec![shape.dims.clone()],
                    }));
                };
                if graph.value_shape(*left) != shape || graph.value_shape(*right) != shape { return None; }
                let mut b = Builder::new(2);
                let lhs = b.lane(0).ok()?;
                let rhs = b.lane(1).ok()?;
                let op = match op {
                    BinaryOp::Add => Binary::Add,
                    BinaryOp::Sub => Binary::Sub,
                    BinaryOp::Mul => Binary::Mul,
                    _ => return None,
                };
                let result = b.binary(op, lhs, rhs).ok()?;
                b.output(result, shape.dtype.to_hook_dtype()?).ok()?;
                (vec![self.read(*left)?, self.read(*right)?], b.finish().ok()?.canonical())
            };
            FusedStage {
                kind: FusedStageKind::Elementwise { hook_program },
                operands, result_dtypes: vec![fusion_to_scalar_dtype(shape.dtype)?],
                result_shapes: vec![shape.dims.clone()],
            }
        } else { return Some(self.external(value)); };
        self.absorbed.insert(id);
        Some(self.bind(value, stage))
    }
}

fn strip_opt_convert_tracked(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    mut val: ValueId,
    replaced: &mut Vec<NodeId>,
    dtypes_rev: &mut Vec<Dtype>,
) -> ValueId {
    while let Some((cnid, _)) = index.producer_of(val)
        && !claimed.contains(&cnid)
        && matches!(graph.node(cnid).op, Op::Convert)
        && graph.node(cnid).operands.len() == 1
    {
        replaced.push(cnid);
        let src = graph.node(cnid).operands[0];
        dtypes_rev.push(graph.value_shape(src).dtype);
        val = src;
    }
    val
}

/// Unwraps `[Convert?] -> Reshape -> [Convert?]` feeding `wo_gemm.lhs`, recording absorbed nodes
/// and the reversed dtype sequence walked toward the producer so callers can verify exact
/// rounding preservation via [`projection_conversions`].
fn unwrap_proj_reshape(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    wo_gemm: &MatrixProduct,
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
    scale_f32: Option<f32>,
    causal: bool,
    window_left: Option<u32>,
    softcap_bits: u32,
    heads_attr: u32,
    gqa_ratio: u32,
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
    if crate::ir::has_duplicate_attrs(attrs) { return None; }
    let mut dir_ok = false;
    let mut bshd = false;
    let mut mask: Option<&str> = None;
    let mut window_size: Option<u32> = None;
    let mut scale_f32: Option<f32> = None;
    let mut softcap = false;
    let mut softcap_val: Option<f32> = None;
    let mut heads_attr = 0u32;
    let mut gqa_ratio = 0u32;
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
            "gqa_ratio" => match v {
                AttrVal::I64(ratio) => gqa_ratio = u32::try_from(*ratio).ok()?,
                _ => return None,
            },
            "block_q" | "block_kv" | "stages" | "rotary_dim" => {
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
        gqa_ratio,
        head_dim_attr,
        value_dim_attr,
        output_dtype,
        accurate,
        deterministic,
    })
}

/// Project rank-3 and rank-4 BHSD or BSHD `rime.attention` (`direction="forward"|"fwd"`,
/// multi-head/GQA, `full`/`causal`/`sliding_window`, optional `softcap`, optionally escaping base-2 `lse`)
/// feeding `[Convert?] -> [Transpose(0,2,1,3)?] -> Reshape([B*Sq, Hq*Dv]) -> [Convert?] -> Gemm(W_o)`.
fn try_fuse_attention_gemm(
    ctx: &TiledFusedCtx<'_>,
    claimed: &HashSet<NodeId>,
    wo_gemm: &MatrixProduct,
) -> Option<Replacement> {
    let (graph, index) = (ctx.graph, ctx.index);
    let mut replaced: Vec<NodeId> = vec![wo_gemm.node_id];
    let (mut cur, handoff_dtype, mut dtypes_rev) =
        unwrap_proj_reshape(graph, index, claimed, wo_gemm, &mut replaced)?;
    // Optional `Transpose { perm: [0, 2, 1, 3] }` converting BHSD `[B, Hq, Sq, Dv]` -> BSHD `[B, Sq, Hq, Dv]`.
    let mut head_axes = None;
    if let Some((tid, _)) = index.producer_of(cur)
        && !claimed.contains(&tid)
        && matches!(&graph.node(tid).op, Op::Transpose { perm } if matches!(perm.as_slice(), [0, 2, 1, 3] | [1, 0, 2]))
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
        head_axes = Some(graph.value_shape(cur).dims.clone());
    }
    // BHSD may arrive flattened as [B*H,S,D]. A reshape exposing
    // its head axis before the transpose is a view, not a new layout.
    if head_axes.is_some() && let Some((id, _)) = index.producer_of(cur)
        && !claimed.contains(&id) && matches!(graph.node(id).op, Op::Reshape)
        && let [input] = graph.node(id).operands.as_slice()
        && let ([b, h, s, d], [bh, seq, width]) =
            (graph.value_shape(cur).dims.as_slice(), graph.value_shape(*input).dims.as_slice())
        && b.checked_mul(*h) == Some(*bh) && s == seq && d == width
    {
        replaced.push(id);
        cur = strip_opt_convert_tracked(graph, index, claimed, *input, &mut replaced, &mut dtypes_rev);
    }

    let MatchedComposite { id: att_id, node: att, attrs } =
        match_composite_slot0(graph, index, claimed, cur, "rime.attention")?;
    if att.operands.len() != 3 || att.results.is_empty() {
        return None;
    }
    dtypes_rev.reverse();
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
    if q_sh.dtype != k_sh.dtype || q_sh.dtype != v_sh.dtype
        || graph.value_shape(wo_gemm.rhs).dtype != graph.value_shape(wo_gemm.lhs).dtype {
        return None;
    }
    let (batch, heads_q, heads_kv, seq_q, seq_kv, head_dim, value_dim) = match
        (q_sh.dims.as_slice(), k_sh.dims.as_slice(), v_sh.dims.as_slice()) {
        ([b,h,s,d], [bk,hk,sk,dk], [bv,hv,sv,dv]) if !bshd && b == bk && b == bv
            && hk == hv && sk == sv && d == dk => (*b,*h,*hk,*s,*sk,*d,*dv),
        ([b,s,h,d], [bk,sk,hk,dk], [bv,sv,hv,dv]) if bshd && b == bk && b == bv
            && hk == hv && sk == sv && d == dk => (*b,*h,*hk,*s,*sk,*d,*dv),
        ([bh,s,d], [bkh,sk,dk], [bvh,sv,dv]) if !bshd && bkh == bvh && sk == sv
            && d == dk && *s != 0 && wo_gemm.m.is_multiple_of(*s) => {
            let b = wo_gemm.m / s;
            if b == 0 || !bh.is_multiple_of(b) || !bkh.is_multiple_of(b) { return None; }
            (b,bh / b,bkh / b,*s,*sk,*d,*dv)
        }
        _ => return None,
    };
    let valid_axes = match head_axes.as_deref() {
        Some([b,h,s,d]) => !bshd && [*b,*h,*s,*d] == [batch,heads_q,seq_q,value_dim],
        Some([h,s,d]) => !bshd && batch == 1 && [*h,*s,*d] == [heads_q,seq_q,value_dim],
        None => bshd || heads_q == 1 || seq_q == 1,
        _ => false,
    };
    if !valid_axes
        || heads_kv == 0 || !heads_q.is_multiple_of(heads_kv)
        || (parsed.gqa_ratio != 0 && u64::from(parsed.gqa_ratio) != heads_q / heads_kv)
        || (parsed.heads_attr != 0 && u64::from(parsed.heads_attr) != heads_q)
        || (parsed.head_dim_attr != 0 && u64::from(parsed.head_dim_attr) != head_dim)
        || (parsed.value_dim_attr != 0 && u64::from(parsed.value_dim_attr) != value_dim)
        || batch.checked_mul(seq_q) != Some(wo_gemm.m) || heads_q.checked_mul(value_dim) != Some(wo_gemm.k)
    { return None; }
    let scale_f32 = parsed
        .scale_f32
        .unwrap_or_else(|| 1.0 / (head_dim as f32).sqrt());
    if !scale_f32.is_finite() || scale_f32 <= 0.0 {
        return None;
    }
    let eff_deterministic = ctx.options.deterministic || parsed.deterministic;
    let eff_accurate = ctx.options.accurate || parsed.accurate;
    replaced.push(att_id);
    let rep_set: HashSet<NodeId> = replaced.iter().copied().collect();

    // An escaping LSE (a training step keeps it for the backward pass) is a second output, written as
    // `rime.attention` exports it: base 2 (`lse_log2`), `[B, Hq, Sq]` in both layouts. Any other
    // escaping auxiliary result declines.
    if att.results.iter().skip(2).any(|&res| index.escapes(res, &rep_set)) {
        return None;
    }
    let lse = att.results.get(1).copied().filter(|&res| index.escapes(res, &rep_set));
    let lse_shape = vec![batch, heads_q, seq_q];
    if let Some(lse) = lse {
        let sh = graph.value_shape(lse);
        if sh.dtype != Dtype::F32
            || (sh.dims != lse_shape && sh.dims != [batch.checked_mul(heads_q)?, seq_q]) {
            return None;
        }
    }

    let operand_vals = [q_val, k_val, v_val, wo_gemm.rhs];
    let mut inputs: Vec<FusedTensorSlot> = operand_vals.iter()
        .map(|&v| slot_from_value(graph, v)).collect::<Option<_>>()?;
    if q_sh.rank() == 3 {
        for (slot, (heads, seq, d)) in inputs.iter_mut().zip([
            (heads_q,seq_q,head_dim), (heads_kv,seq_kv,head_dim), (heads_kv,seq_kv,value_dim),
        ]) {
            slot.shape = vec![batch, heads, seq, d];
        }
    }
    let out_shape_4d = if bshd {
        vec![batch, seq_q, heads_q, value_dim]
    } else {
        vec![batch, heads_q, seq_q, value_dim]
    };
    let actual = &graph.value_shape(cur).dims;
    if actual != &out_shape_4d && !(q_sh.rank() == 3 && actual.as_slice() == [batch.checked_mul(heads_q)?,seq_q,value_dim]) {
        return None;
    }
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
    let mut outputs = vec![FusedOutputSlot {
        source: FusedValueRef::StageOutput { stage: 1, output: 0 },
        dtype: wo_gemm.out_dtype,
        shape: vec![wo_gemm.m, wo_gemm.n],
        escapes: true,
    }];
    let mut result_vals = vec![wo_gemm.out];
    let (mut result_dtypes, mut result_shapes) = (vec![handoff_dtype], vec![out_shape_4d]);
    if let Some(lse) = lse {
        outputs.push(FusedOutputSlot {
            source: FusedValueRef::StageOutput { stage: 0, output: 1 },
            dtype: ScalarDType::F32,
            shape: lse_shape.clone(),
            escapes: true,
        });
        result_vals.push(lse);
        result_dtypes.push(ScalarDType::F32);
        result_shapes.push(lse_shape);
    }
    let dag = two_stage_dag(
        inputs,
        outputs,
        [
            FusedStage {
                kind: FusedStageKind::Attention {
                    heads_q: u32::try_from(heads_q).ok()?,
                    heads_kv: u32::try_from(heads_kv).ok()?,
                    head_dim: u32::try_from(head_dim).ok()?,
                    value_dim: u32::try_from(value_dim).ok()?,
                    scale_bits: scale_f32.to_bits(),
                    causal: parsed.causal,
                    softcap_bits: parsed.softcap_bits,
                    window_left: parsed.window_left,
                    window_right: None,
                    has_bias: false,
                    has_mask: false,
                    has_sinks: false,
                    has_seg_ids: false,
                    bshd,
                    lse_log2: lse.is_some(),
                },
                operands: vec![
                    FusedValueRef::ExternalInput(0),
                    FusedValueRef::ExternalInput(1),
                    FusedValueRef::ExternalInput(2),
                ],
                result_dtypes,
                result_shapes,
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
        &result_vals,
        projection_conversions(dag, &dtypes_rev)?,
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

/// Project `schema.rs` `rime.recurrence_chunk_o`
/// (`[q, k, v_new, h_chunks, decay?] -> [out, scores?, qg?]`) feeding
/// `[Convert?] -> Reshape([B, T, Hv, Dv] -> [B*T, Hv*Dv]) -> [Convert?] -> Gemm(W_o)`.
fn try_fuse_recurrence_gemm(
    ctx: &TiledFusedCtx<'_>,
    claimed: &HashSet<NodeId>,
    wo_gemm: &MatrixProduct,
) -> Option<Replacement> {
    let (graph, index) = (ctx.graph, ctx.index);
    let mut replaced: Vec<NodeId> = vec![wo_gemm.node_id];
    let (cur, handoff_dtype, mut dtypes_rev) =
        unwrap_proj_reshape(graph, index, claimed, wo_gemm, &mut replaced)?;
    let MatchedComposite { id: rec_id, node: rec, attrs } =
        match_composite_slot0(graph, index, claimed, cur, "rime.recurrence_chunk_o")?;
    dtypes_rev.reverse();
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
    // Standalone `rime.recurrence_chunk_o` (`chunk_fwd.rs:488`, `heads.rs:46,62`) chunks by
    // `RECURRENCE_CHUNK = 64` with `NC = ceil(T / 64)`. Exact tail legality is validated once by
    // `build_tiled_fused_program` so `tiled_fused.rs` never duplicates or drifts from its contract.
    let chunk_size = rime_ptx::codegen::recurrence::RECURRENCE_CHUNK;
    if (req_chunk != 0 && req_chunk != chunk_size)
        || k_sh.dims != q_sh.dims
        || v_sh.dims[0] != batch
        || v_sh.dims[1] != seq_len
        || heads_k == 0
        || !heads_v.is_multiple_of(heads_k)
        || num_chunks == 0
        || num_chunks != seq_len.div_ceil(u64::from(chunk_size))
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
        if index.escapes(sc_val, &rep_set) {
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
        if index.escapes(qg_val, &rep_set) {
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
        projection_conversions(dag, &dtypes_rev)?,
        ctx.options.deterministic,
    )
}

/// Terminal ownership for a rank-two producer. The product and all its
/// hooks use the source extent. Only the final write uses the destination
/// extent. The scatter table contains *flat* route ids, not token ids.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RegionDrain {
    IndexedAdd { ids: ValueId, divisor: u32, destination: ValueId },
    BlockQuantize { block: u32, codes: ValueId, scales: ValueId, tiled: bool },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DrainPlan {
    pub source: ValueId,
    pub absorbed: Vec<NodeId>,
    pub drain: RegionDrain,
}

impl DrainPlan {
    /// The producer has already been priced. These are the marginal
    /// traffic, arithmetic, and required pre-launch zero fills of its drain.
    pub fn work(&self, graph: &Graph) -> Option<(rime_facts::work::Work, Vec<u64>)> {
        let mut work = rime_facts::work::Work::default();
        let mut clears = Vec::new();
        let shape = graph.value_shape(self.source);
        let &[rows, cols] = shape.dims.as_slice() else { return None };
        let elements = shape.num_elements()? as f64;
        match self.drain {
            RegionDrain::IndexedAdd { ids, divisor, destination } => {
                let id_bytes = graph.value_shape(ids).byte_size()?;
                let dst_bytes = graph.value_shape(destination).byte_size()?;
                clears.push(dst_bytes);
                work.device_bytes = id_bytes as f64 + 2.0 * dst_bytes as f64;
                work.l2_bytes = id_bytes as f64 + elements * 8.0;
                work.global_reductions = (rows as f64) * (cols.div_ceil(32) as f64);
                work.integer_operations = rows as f64 * (1.0 + f64::from(u8::from(divisor > 1)));
            }
            RegionDrain::BlockQuantize { block, codes, scales, .. } => {
                work.device_bytes = graph.value_shape(codes).byte_size()?.checked_add(graph.value_shape(scales).byte_size()?)? as f64;
                work.l2_bytes = work.device_bytes;
                let groups = elements / f64::from(block);
                work.shuffles = groups * f64::from(block.ilog2());
                work.operations = elements * 2.0 + groups;
                work.conversions = elements + groups;
            }
        }
        work.compulsory_l2_bytes = work.device_bytes;
        Some((work, clears))
    }
}

/// Recognize typed, private terminal edges independently of the device
/// instruction selected for the drain. A weighted mixture is not an
/// unweighted token sum. Do not invert a gather table into a scatter.
pub fn plan_region_drain(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    producer: NodeId,
    options: &RewriteOptions,
) -> Option<DrainPlan> {
    use crate::boundary_fusion::{attr_bool, attr_str, parse_block_quantize_attrs};
    use crate::ir::{ReduceKind, has_duplicate_attrs};
    use rime_ptx::codegen::rows::BlockQuantFormat;
    let op = graph.node(producer);
    let &[source] = op.results.as_slice() else { return None };
    let shape = graph.value_shape(source);
    let &[rows, cols] = shape.dims.as_slice() else { return None };
    if rows == 0 || cols == 0 || claimed.contains(&producer) { return None; }
    let next = |v| {
        let &[n] = index.users_of(v) else { return None };
        (!claimed.contains(&n) && !index.is_graph_output(v)).then_some(graph.node(n))
    };
    let edge = next(source)?;
    if let Op::Composite { name, attrs, version: 1 } = &edge.op
        && name == "rime.block_quantize"
    {
        let config = parse_block_quantize_attrs(attrs)?;
        let &[codes, scales] = edge.results.as_slice() else { return None };
        if config.format != BlockQuantFormat::MxFp8 || config.transpose || config.batched || config.has_live
            || config.dynamic_tensor_scale || config.scale_group_blocks != 1 || config.per_row_46_mae
            || config.ceil_pow2_scale || config.tiled_scales_col || config.threads_per_block != 0
            || config.uses_pdl || config.accurate || config.decoded_dtype.is_some() || config.kept_dtype.is_some()
            || edge.operands != [source] || !cols.is_multiple_of(32)
            || !matches!(shape.dtype, Dtype::F32 | Dtype::Bf16 | Dtype::F16)
            || graph.value_shape(codes).dtype != Dtype::F8E4M3Fn || graph.value_shape(codes).dims != shape.dims
        { return None; }
        let tiled = config.tiled_scales;
        let blocks = cols / 32;
        let scale = graph.value_shape(scales);
        let dims = if tiled { vec![rows.div_ceil(128), blocks.div_ceil(4), 32, 16] } else { vec![rows, blocks] };
        if scale.dims != dims || !matches!(scale.dtype, Dtype::F8E8M0Fnu | Dtype::S8) { return None; }
        return Some(DrainPlan { source, absorbed: vec![edge.id],
            drain: RegionDrain::BlockQuantize { block: 32, codes, scales, tiled } });
    }
    let Op::Composite { name, version: 1, attrs } = &op.op else { return None };
    if name != "rime.grouped_gmm" || options.deterministic || has_duplicate_attrs(attrs)
        || attr_bool(attrs, "scatter") != Some(true)
        || ["deterministic", "inplace", "accumulate"].iter().any(|k| attr_bool(attrs, k) == Some(true))
        || attrs.iter().any(|(k,_)| k == "inplace_side")
        || attr_str(attrs, "hook").is_some_and(|s| !rime_schedule::hook_ir::Program::parse(s)
            .is_ok_and(|p| !p.sums_rows() && p.outputs().len() == 1))
        || shape.dtype != Dtype::F32 || !matches!(edge.op, Op::Reshape)
    { return None; }
    let ids = *op.operands.last()?;
    let &[view] = edge.results.as_slice() else { return None };
    let exposed = graph.value_shape(view);
    let &[tokens, routes, width] = exposed.dims.as_slice() else { return None };
    let sum = next(view)?;
    let &[destination] = sum.results.as_slice() else { return None };
    if !matches!(&sum.op, Op::Reduce { kind: ReduceKind::Sum, dims } if dims == &[1])
        || rows != tokens.checked_mul(routes)? || routes <= 1 || cols != width
        || graph.value_shape(ids).dtype != Dtype::S32 || graph.value_shape(ids).dims != [rows]
        || graph.value_shape(destination).dims != [tokens, cols] || graph.value_shape(destination).dtype != Dtype::F32
        || exposed.dtype != Dtype::F32
    { return None; }
    Some(DrainPlan { source, absorbed: vec![edge.id, sum.id],
        drain: RegionDrain::IndexedAdd { ids, divisor: u32::try_from(routes).ok()?, destination } })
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
        let [root] = node.results.as_slice() else { continue };
        let gemm = matrix_product(graph, node.id);
        if let Some(mm) = &gemm {
            // Head and sequence domains own their physical projection
            // maps. The remaining domains compose on contraction axes.
            out.extend(try_fuse_attention_gemm(&ctx, claimed, mm));
            out.extend(try_fuse_recurrence_gemm(&ctx, claimed, mm));
        } else if !(is_bridge_pointwise(&node.op)
            || matches!(&node.op, Op::Composite { name, .. } if name == "rime.swiglu"))
            || index.users_of(*root).iter().any(|&u| !claimed.contains(&u)
                && (is_bridge_pointwise(&graph.node(u).op) || matrix_product(graph, u).is_some()))
        {
            continue;
        }
        let Some(full) = RegionGraph::build(&ctx, claimed, *root, None) else { continue };
        // Let the partitioner compare overlapping regions too, including
        // prefix/suffix cuts when replaying an ancestor would be costly.
        let cuts = full.replaced_nodes.iter().filter(|&&n| n != node.id
            && matrix_product(graph, n).is_some()).skip(1);
        for id in cuts {
            let start = index.topo_pos[id];
            if let Some(piece) = RegionGraph::build(&ctx, claimed, *root, Some(start)) {
                out.push(piece);
            }
        }
        out.push(full);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use rime_facts::TargetSm;
    use rime_ptx::codegen::legalize::NvidiaTargetFacts;

    use crate::boundary_fusion::{attr_bool, attr_str};
    use crate::ir::{BinaryOp, DotDims, Shape, UnaryOp};

    fn b300_facts() -> NvidiaTargetFacts {
        NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap()
    }

    #[test]
    fn transposed_batched_contractions_share_a_flattened_batch_axis() {
        let mut g = Graph::default();
        let shape = |m,n| Shape::new(Dtype::Bf16,[2,3,m,n]);
        let (_, lhs) = g.push_node(Op::Parameter(0), vec![], vec![shape(32,64)]);
        let (_, first) = g.push_node(Op::Parameter(1), vec![], vec![shape(128,32)]);
        let (_, second) = g.push_node(Op::Parameter(2), vec![], vec![shape(128,64)]);
        let dot = |i| Op::Dot(DotDims { lhs_batch: vec![0,1], rhs_batch: vec![0,1],
            lhs_contract: vec![i], rhs_contract: vec![5-i] });
        let (_, h) = g.push_node(dot(2),vec![lhs[0],first[0]],vec![shape(64,128)]);
        let (_, y) = g.push_node(dot(3),vec![h[0],second[0]],vec![shape(64,64)]);
        g.outputs = y;
        let opts = RewriteOptions { use_cost_gate: false, ..RewriteOptions::default() };
        let regions = fuse_tiled_regions(&g,&GraphIndex::build(&g),b300_facts(),&opts,&|_| true,&HashSet::new());
        let [rep] = regions.as_slice() else { panic!("missing batched contraction: {regions:?}") };
        let dag = decode_dag_hex(attr_str(&rep.attrs,"dag_hex").unwrap()).unwrap();
        let program = build_tiled_fused_program("batch", &dag, &target_capabilities_for(b300_facts()).unwrap()).unwrap();
        assert_eq!(program.schedule.grid[2], 6);
        assert_eq!(rep.results[0].composite_dims, [6,64,64]);
        assert_eq!(rep.operands[0].composite_dims, [6,32,64]);
        assert!(matches!(dag.stages[0].kind, FusedStageKind::Gemm { transpose_a: true, transpose_b: true, .. }));
    }

    #[test]
    fn connected_norm_gate_and_product_keep_one_logical_abi() {
        let facts = b300_facts();
        for packed in [false, true] {
            let mut g = Graph::default();
            let m = 128;
            let k = 64;
            let n = 4096;
            let sh = |cols| Shape::new(Dtype::Bf16, [m,cols]);
            let (_, x) = g.push_node(Op::Parameter(0), vec![], vec![sh(k)]);
            let (_, gamma) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [k])]);
            let (_, norm) = g.push_node(Op::Composite { name: "rime.row_norm_fwd".into(), version: 1,
                attrs: vec![("kind".into(), AttrVal::Str("rmsnorm".into())), ("has_weight".into(), AttrVal::Bool(true)),
                    ("eps".into(), AttrVal::F64(1.0e-6))] }, vec![x[0], gamma[0]], vec![sh(k)]);
            let dot = Op::Dot(DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![0] });
            let mut args = Vec::new();
            for i in 0..if packed { 1 } else { 2 } {
                let cols = if packed { 2*n } else { n };
                let (_, w) = g.push_node(Op::Parameter(2+i), vec![], vec![Shape::new(Dtype::Bf16, [k, cols])]);
                let (_, h) = g.push_node(dot.clone(), vec![norm[0], w[0]], vec![sh(cols)]);
                args.push(h[0]);
            }
            let layout = if packed { "packed" } else { "apart" };
            let (_, act) = g.push_node(Op::Composite { name: "rime.swiglu".into(), version: 1,
                attrs: vec![("layout".into(), AttrVal::Str(layout.into()))] }, args, vec![sh(n)]);
            let (_, w) = g.push_node(Op::Parameter(4), vec![], vec![Shape::new(Dtype::Bf16,[n,k])]);
            let (_, y) = g.push_node(dot, vec![act[0], w[0]], vec![Shape::new(Dtype::F32, [m,k])]);
            g.outputs = y;
            let opts = RewriteOptions { use_cost_gate: false, ..RewriteOptions::default() };
            let regions = fuse_tiled_regions(&g, &GraphIndex::build(&g), facts, &opts, &|_| true, &HashSet::new());
            let plan = regions.iter().find(|r| r.results[0].value == Some(g.outputs[0])
                && r.operands.iter().any(|s| s.value == Some(x[0]))).expect("norm and final projection in one region");
            let dag = decode_dag_hex(attr_str(&plan.attrs, "dag_hex").unwrap()).unwrap();
            assert_eq!(dag.stages.len(), if packed { 4 } else { 5 });
            assert_eq!(plan.operands.len(), if packed { 4 } else { 5 });
            let caps = target_capabilities_for(facts).unwrap();
            let prog = build_tiled_fused_program("gated", &dag, &caps).unwrap();
            assert!(prog.schedule.checked_total_smem_bytes().unwrap() <= caps.max_smem_bytes);
            assert!(prog.schedule.ops.iter().any(|op| matches!(op, rime_schedule::ir::ScheduleOp::ScanStep { .. })));
        }
    }

    #[test]
    fn flattened_gqa_keeps_live_normalizer_and_prunes_private_tail() {
        let mut graph = Graph::default();
        let mut inputs = Vec::new();
        for (i, h) in [8, 4, 4].into_iter().enumerate() {
            let (_, x) = graph.push_node(Op::Parameter(i as u32), vec![], vec![Shape::new(Dtype::Bf16, [h, 64, 64])]);
            inputs.push(x[0]);
        }
        let attrs = vec![("direction".into(), AttrVal::Str("forward".into())),
            ("mask".into(), AttrVal::Str("full".into())), ("gqa_ratio".into(), AttrVal::I64(2))];
        let (_, att) = graph.push_node(Op::Composite { name: "rime.attention".into(), version: 1, attrs }, inputs,
            vec![Shape::new(Dtype::F32,[8,64,64]), Shape::new(Dtype::F32,[8,64]), Shape::new(Dtype::F32,[8,64])]);
        let (_, heads) = graph.push_node(Op::Reshape, vec![att[0]], vec![Shape::new(Dtype::F32, [2,4,64,64])]);
        let (_, seq) = graph.push_node(Op::Transpose { perm: vec![0,2,1,3] }, heads, vec![Shape::new(Dtype::F32, [2,64,4,64])]);
        let (_, x) = graph.push_node(Op::Reshape, seq, vec![Shape::new(Dtype::F32,[128,256])]);
        let (_, lhs) = graph.push_node(Op::Convert, x, vec![Shape::new(Dtype::Bf16,[128,256])]);
        let (_, w) = graph.push_node(Op::Parameter(3), vec![], vec![Shape::new(Dtype::Bf16,[256,64])]);
        let (_, y) = graph.push_node(Op::Dot(DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![0] }),
            vec![lhs[0], w[0]], vec![Shape::new(Dtype::F32,[128,64])]);
        graph.outputs = vec![y[0], att[1]];
        let opts = RewriteOptions { use_cost_gate: false, ..RewriteOptions::default() };
        let proposals = fuse_tiled_regions(&graph, &GraphIndex::build(&graph), b300_facts(), &opts, &|_| true, &HashSet::new());
        let p = proposals.iter().find(|r| r.results.iter().any(|s| s.value == Some(att[1]))).unwrap();
        assert_eq!(p.operands[0].composite_dims, [2,4,64,64]);
        assert_eq!(p.operands[2].composite_dims, [2,2,64,64]);
        assert_eq!(p.results[1].composite_dims, [2,4,64]);
        let dag = decode_dag_hex(attr_str(&p.attrs,"dag_hex").unwrap()).unwrap();
        assert_eq!(dag.outputs.len(), 2);
        assert_eq!(dag.stages[0].result_dtypes, [ScalarDType::F32, ScalarDType::F32]);
        assert_eq!(dag.bridges[0].handoff_dtype, ScalarDType::Bf16);
    }

    #[test]
    fn routed_token_domain_and_quantized_scale_layout_have_separate_extents() {
        let mut g = Graph::default();
        let mut params = Vec::new();
        for (i, s) in [Shape::new(Dtype::Bf16,[48,64]), Shape::new(Dtype::Bf16,[4,128,64]),
            Shape::new(Dtype::S32,[5]), Shape::new(Dtype::S32,[48])].into_iter().enumerate() {
            params.push(g.push_node(Op::Parameter(i as u32),vec![],vec![s]).1[0]);
        }
        let (producer, slots) = g.push_node(Op::Composite { name: "rime.grouped_gmm".into(), version: 1,
            attrs: vec![("scatter".into(), AttrVal::Bool(true))] }, params.clone(), vec![Shape::new(Dtype::F32, [48,128])]);
        let (_, exposed) = g.push_node(Op::Reshape, slots.clone(), vec![Shape::new(Dtype::F32,[12,4,128])]);
        let (_, tokens) = g.push_node(Op::Reduce { dims: vec![1], kind: crate::ir::ReduceKind::Sum },
            exposed, vec![Shape::new(Dtype::F32,[12,128])]);
        g.outputs = tokens.clone();
        let opts = RewriteOptions { deterministic: false, ..RewriteOptions::default() };
        let pick = |g: &Graph, opts: &RewriteOptions| plan_region_drain(g, &GraphIndex::build(g), &HashSet::new(), producer, opts);
        let plan = pick(&g, &opts).unwrap();
        assert_eq!(plan.drain, RegionDrain::IndexedAdd { ids: params[3], divisor: 4, destination: tokens[0] });
        let (work, clears) = plan.work(&g).unwrap();
        assert_eq!(clears, [12*128*4]);
        assert_eq!(work.l2_bytes, (48*4 + 48*128*8) as f64);
        assert!(pick(&g, &RewriteOptions { deterministic: true, ..opts.clone() }).is_none());
        g.outputs.push(slots[0]);
        assert!(pick(&g, &opts).is_none());

        let (activation, vals) = g.push_node(Op::Unary(UnaryOp::Silu), tokens, vec![Shape::new(Dtype::F32,[12,128])]);
        let (_, quantized) = g.push_node(Op::Composite { name: "rime.block_quantize".into(), version: 1,
            attrs: vec![("format".into(), AttrVal::Str("mxfp8".into())), ("tiled_scales".into(), AttrVal::Bool(true))] },
            vals, vec![Shape::new(Dtype::F8E4M3Fn,[12,128]), Shape::new(Dtype::F8E8M0Fnu,[1,1,32,16])]);
        let q = plan_region_drain(&g, &GraphIndex::build(&g), &HashSet::new(), activation, &opts).unwrap();
        assert_eq!(q.drain, RegionDrain::BlockQuantize { block: 32, codes: quantized[0], scales: quantized[1], tiled: true });
        let (work, clears) = q.work(&g).unwrap();
        assert_eq!(work.device_bytes, (12*128+512) as f64);
        assert!(clears.is_empty());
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
        //    + softcap `rime.attention -> [Transpose] -> Reshape -> Gemm(W_o)` (BHSD & BSHD), with and
        //    without its base-2 LSE escaping (a second result of the fused kernel).
        for (bshd, export_lse) in [(false, false), (true, false), (false, true), (true, true)] {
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
            assert_eq!(reps.len(), 1, "production Attention->Gemm (bshd={bshd}, lse={export_lse}) must fuse: {reps:?}");
            let dag = decode_dag_hex(attr_str(&reps[0].attrs, "dag_hex").unwrap()).unwrap();
            assert!(matches!(
                dag.stages[0].kind,
                FusedStageKind::Attention {
                    heads_q: 4, heads_kv: 2, head_dim: 64, causal: true,
                    window_left: Some(4), bshd: got_bshd, lse_log2, ..
                } if got_bshd == bshd && lse_log2 == export_lse
            ));
            assert_eq!(dag.bridges[0].placement, BridgePlacement::ReduceAcrossGrid);
            // The LSE, where it escapes, is the kernel's second result, from the attention stage.
            let want_results = if export_lse { vec![Some(y[0]), Some(att_out[1])] } else { vec![Some(y[0])] };
            assert_eq!(reps[0].results.iter().map(|r| r.value).collect::<Vec<_>>(), want_results);
            assert_eq!(dag.outputs.len(), want_results.len());
            if export_lse {
                assert_eq!(dag.outputs[1].source, FusedValueRef::StageOutput { stage: 0, output: 1 });
                assert_eq!(dag.outputs[1].dtype, ScalarDType::F32);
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
            let check_proj = |g: &mut Graph, src: ValueId, wo: ValueId, rows: u64, k_dim: u64, o: &RewriteOptions| -> Vec<Replacement> {
                let (_, rs) = g.push_node(Op::Reshape, vec![src], vec![Shape::new(Dtype::Bf16, [rows, k_dim])]);
                let (_, y) = g.push_node(
                    Op::Dot(DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![0] }),
                    vec![rs[0], wo],
                    vec![Shape::new(Dtype::F32, [rows, 64])],
                );
                g.outputs = vec![y[0]];
                let idx = GraphIndex::build(g);
                fuse_tiled_regions(g, &idx, facts, o, &|_| true, &HashSet::new())
            };
            let run_attn_case = |heads_q: u64, heads_kv: u64, extra: Option<(&str, AttrVal)>, o: &RewriteOptions| -> Vec<Replacement> {
                let mut g = Graph::default();
                let (_, q) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [1, heads_q, 64, 64])]);
                let (_, k) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [1, heads_kv, 64, 64])]);
                let (_, v) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::Bf16, [1, heads_kv, 64, 64])]);
                let (_, wo) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(Dtype::Bf16, [heads_q * 64, 64])]);
                let mut attrs = vec![
                    ("direction".into(), AttrVal::Str("forward".into())),
                    ("layout".into(), AttrVal::Str("bhsd".into())),
                    ("mask".into(), AttrVal::Str("causal".into())),
                ];
                if let Some((ek, ev)) = extra {
                    attrs.push((ek.into(), ev));
                }
                let (_, ao) = g.push_node(
                    Op::Composite { name: "rime.attention".into(), version: 1, attrs },
                    vec![q[0], k[0], v[0]],
                    vec![Shape::new(Dtype::Bf16, [1, heads_q, 64, 64]), Shape::new(Dtype::F32, [1, heads_q, 64])],
                );
                let (_, tr) = g.push_node(Op::Transpose { perm: vec![0, 2, 1, 3] }, vec![ao[0]], vec![Shape::new(Dtype::Bf16, [1, 64, heads_q, 64])]);
                check_proj(&mut g, tr[0], wo[0], 64, heads_q * 64, o)
            };
            let run_chunk_o_case = |seq_len: u64, nc: u64, heads_k: u64, heads_v: u64, extra: Option<(&str, AttrVal)>, o: &RewriteOptions| -> Vec<Replacement> {
                let mut g = Graph::default();
                let (_, q) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [1, seq_len, heads_k, 64])]);
                let (_, k) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [1, seq_len, heads_k, 64])]);
                let (_, v) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::Bf16, [1, seq_len, heads_v, 64])]);
                let (_, h) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(Dtype::F32, [1, heads_v, nc, 64, 64])]);
                let (_, wo) = g.push_node(Op::Parameter(4), vec![], vec![Shape::new(Dtype::Bf16, [heads_v * 64, 64])]);
                let mut attrs = vec![("decay".into(), AttrVal::Str("none".into()))];
                if let Some((ek, ev)) = extra {
                    attrs.push((ek.into(), ev));
                }
                let (_, ro) = g.push_node(
                    Op::Composite { name: "rime.recurrence_chunk_o".into(), version: 1, attrs },
                    vec![q[0], k[0], v[0], h[0]],
                    vec![Shape::new(Dtype::Bf16, [1, seq_len, heads_v, 64])],
                );
                check_proj(&mut g, ro[0], wo[0], seq_len, heads_v * 64, o)
            };

            for (heads_q, want_fused) in [(4u64, false), (1u64, true)] {
                let reps = run_attn_case(heads_q, 1, None, &det_opts);
                assert_eq!(reps.len() == 1, want_fused, "det attention heads_q={heads_q}: {reps:?}");
                if want_fused {
                    assert_eq!(attr_bool(&reps[0].attrs, "deterministic"), Some(true));
                }
            }
            for (heads_v, want_fused) in [(2u64, false), (1u64, true)] {
                let reps = run_chunk_o_case(64, 1, 1, heads_v, None, &det_opts);
                assert_eq!(reps.len() == 1, want_fused, "det recurrence heads_v={heads_v}: {reps:?}");
                if want_fused {
                    assert_eq!(attr_bool(&reps[0].attrs, "deterministic"), Some(true));
                }
            }

            // 7. Strict ChunkO chunk-size (`RECURRENCE_CHUNK = 64`): `T = 96, NC = 2` declines.
            let partial_chunk = run_chunk_o_case(96, 2, 2, 4, None, &opts);
            assert!(partial_chunk.is_empty(), "T=96, NC=2 partial-chunk ChunkO must decline: {partial_chunk:?}");

            // 8. Per-op `rime.attention` and `rime.recurrence_chunk_o` controls must not be dropped.
            for (label, extra_attr) in [
                ("per_op_det", ("deterministic", AttrVal::Bool(true))),
                ("dropout_f64", ("dropout", AttrVal::F64(0.1))),
                ("pinned_block_q", ("block_q", AttrVal::I64(64))),
                ("attn_pdl", ("uses_pdl", AttrVal::Bool(true))),
            ] {
                let reps = run_attn_case(4, 2, Some(extra_attr), &opts);
                assert!(reps.is_empty(), "attention {label} must decline cleanly: {reps:?}");
            }
            for (k, v) in [("requested_value_block", AttrVal::I64(32)), ("uses_pdl", AttrVal::Bool(true))] {
                let reps = run_chunk_o_case(64, 1, 1, 1, Some((k, v)), &opts);
                assert!(reps.is_empty(), "ChunkO control {k} must decline cleanly: {reps:?}");
            }
        }

        // 9. Rounding preservation: `BF16 Dot -> Bf16 -> Convert(F32) -> F32 Gemm` preserves
        //    the intermediate BF16 rounding via an explicit `round bf16` Elementwise hook stage.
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
            let reps = fuse_tiled_regions(&g, &idx, facts, &opts, &|_| true, &HashSet::new());
            assert_eq!(reps.len(), 1, "Bf16->F32 Convert chain should fuse via rounding EW hook: {reps:?}");
            let dag = decode_dag_hex(attr_str(&reps[0].attrs, "dag_hex").unwrap()).unwrap();
            assert_eq!(dag.stages.len(), 3, "must preserve BF16 rounding in an explicit Elementwise stage");
            assert!(
                matches!(
                    &dag.stages[1].kind,
                    FusedStageKind::Elementwise { hook_program }
                        if rime_ptx::codegen::hooks::Program::parse(hook_program)
                            .is_ok_and(|p| p.nodes().iter().any(|n| matches!(
                                n,
                                rime_ptx::codegen::hooks::Node::Round(rime_ptx::codegen::hooks::Dtype::Bf16, _)
                            )))
                ),
                "Elementwise hook must round to bf16, got {:?}",
                dag.stages[1].kind
            );
        }

        // 10. `rime.gemm` pinned controls (`requested_tile_m`, `requested_stages`, `uses_clc`, `uses_pdl`).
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
            assert!(
                fuse_tiled_regions(&g, &idx, facts, &opts, &|_| true, &HashSet::new()).is_empty(),
                "rime.gemm control {k} must not be silently dropped"
            );
        }

        // 11. Non-greedy overlapping anchor proposal: `G1 -> G2 -> G3` proposes BOTH `(G1, G2)` & `(G2, G3)`.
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
            let reps = fuse_tiled_regions(&g, &idx, facts, &opts, &|_| true, &HashSet::new());
            let regions: HashSet<_> = reps.iter().map(|r| (r.anchor, r.replaced_nodes.clone())).collect();
            let g1_id = idx.producer_of(h1[0]).unwrap().0;
            assert_eq!(regions, HashSet::from([
                (g2_id, vec![g1_id, g2_id]), (g3_id, vec![g2_id, g3_id]),
                (g3_id, vec![g1_id, g2_id, g3_id]),
            ]));
        }
    }
}
