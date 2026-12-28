//! Post-SPMD whole-`rime.row_norm_fwd` split fusion (`#![forbid(unsafe_code)]`).
//!
//! When a plain `rime.row_norm_fwd` composite's normalized output `y` feeds exclusively fusible
//! consumers (`Op::Dot`, plain `rime.gemm`, plain `rime.grouped_gmm`, or forward `rime.gated_read`,
//! optionally through dtype-preserving `Reshape`/`Bitcast`/identity `Convert` views), splits `rime.row_norm_fwd` into
//! a `stats_only` producer (`emit_msq = true`, keeping `msq` semantics and tuple arity unchanged so
//! every replacement stays independently sound) and absorbs `x * rsqrt(msq) * scale` directly into
//! each consumer's prologue hook:
//! - Dense BF16/FP16 `rime.gemm` / `Op::Dot` (including `f32`-master `B` and epilogue fusion),
//! - Ragged `rime.grouped_gmm` (MoE experts),
//! - Training graphs with in-graph or escaped `msq` consumers (`rime.row_norm_bwd` reads `msq` directly),
//! - Grouped hyper-connection `residual = "injected"` / `"stream"` fan-out into both
//!   `down+inject` `rime.gemm` and `rime.gated_read` (`streams_prologue`).

use std::collections::{HashMap, HashSet, VecDeque};

use rime_ptx::codegen::cost::{
    BlockQuantizePriceOpts, RowPriceSpec, block_quantize_price_opts, gated_read_price_opts,
    gemm_product_seconds, resolve_row_plan_seconds,
};
use rime_ptx::codegen::gemm::epilogue::GemmEpilogueScales;
use rime_ptx::codegen::gemm::grouped::{
    GroupedGemmSpec, plan_grouped_tgmm_called, plan_grouped_tgmm_pair,
};
use rime_ptx::codegen::gemm::hooked::{Hooks, Read, Stored};
use rime_ptx::codegen::gemm::plan::{
    GemmEpilogue, GemmGatherMode, GemmKernelKind, GemmOutputDType, GemmPlanRequest, GemmScaleMode,
};
use rime_ptx::codegen::hooks::{Axis, Binary, Builder, Dtype as HookDtype, Index, Program as HookProgram, Unary};
use rime_ptx::codegen::legalize::NvidiaTargetFacts;
use rime_ptx::codegen::rows::{
    BlockQuantizeOptions, BlockQuantizeSpec, CollapsedHookOut, GateActivation, GateForm,
    GatedReadHooks, GatedReadSpec, ResidualMode, RowNormEpilogue, RowNormKind, RowNormPriceOpts,
    RowNormSpec, plan_block_quantize_with_options, plan_gated_read_with_facts,
    row_norm_fwd_warp_per_row,
};

use crate::RewriteOptions;
use crate::boundary_fusion::{
    NormPrologueA, SwigluQuantFusion, try_fuse_norm_apart_swiglu,
    try_fuse_norm_packed_swiglu_or_quant,
};
use crate::hook_build::CompiledHook;
use crate::ir::{
    AttrVal, Dtype, Graph, GraphIndex, NodeId, Op, Replacement, SlotShape, ValueId,
};
use crate::product_fusion::{
    DenseMatmul, PrologueCapture, match_dense_matmul, match_plain_gemm_composite, plan_gemm_launch,
    try_fuse_matmul_with_synthetic_a,
};

struct SplittableRowNorm {
    node_id: NodeId,
    x_val: ValueId,
    weight_val: Option<ValueId>,
    branch_val: Option<ValueId>,
    inject_val: Option<ValueId>,
    val_y: ValueId,
    val_stream: Option<ValueId>,
    val_msq: ValueId,
    norm_rows: u64,
    norm_cols: u64,
    residual: String,
    has_weight: bool,
    weight_offset: bool,
    after_cast: bool,
    inverse_rounded: bool,
    weight_first: bool,
    weight_period: u32,
    inject_group_size: u32,
    eps: f64,
    accurate: bool,
    uses_pdl: bool,
    threads_per_block: u32,
    row_width_hint: u32,
}

struct GroupedTgmmConsumer {
    /// `true` when the normalized activation is operand 0 (`A`, `prologue_a`); `false` for operand 1 (`B`, `prologue_b`).
    is_a: bool,
    attrs: Vec<(String, AttrVal)>,
    epilogue_hook: Option<HookProgram>,
    epilogue: GemmEpilogue,
    output_dtype: GemmOutputDType,
    scale_mode: GemmScaleMode,
    gather_mode: GemmGatherMode,
    epilogue_scales: GemmEpilogueScales,
    accumulate: bool,
    tiled_scales: bool,
    persistent: bool,
    uses_pdl: bool,
    uses_clc: bool,
    accurate: bool,
    requested_tile_m: u32,
    requested_tile_n: u32,
    requested_tile_k: u32,
    requested_stages: u32,
    requested_splits: u32,
    m: u32,
    n: u32,
    k: u32,
    groups: u32,
    cons_rows: u64,
    cons_cols: u64,
}

enum ConsumerKind {
    Matmul(DenseMatmul),
    GroupedTgmm(GroupedTgmmConsumer),
    GatedRead {
        attrs: Vec<(String, AttrVal)>,
        ways: u32,
        backward: bool,
        run_cols: u32,
        has_other: bool,
        cotangent: Option<(HookProgram, Vec<CollapsedHookOut>)>,
        accurate: bool,
        uses_pdl: bool,
        threads_per_block: u32,
        row_width_hint: u32,
        rows: u64,
        cols: u64,
    },
    BlockQuantize {
        attrs: Vec<(String, AttrVal)>,
        parsed: crate::boundary_fusion::ParsedBqAttrs,
        rows: u64,
        cols: u64,
    },
}

struct NormConsumer {
    node_id: NodeId,
    kind: ConsumerKind,
}

pub type GroupAdmitFn<'a> = dyn Fn(&[Replacement], &Replacement, &[NodeId]) -> bool + 'a;

/// Splits eligible whole `rime.row_norm_fwd` composites whose `y` output is fully absorbed by
/// downstream GEMM / grouped-GEMM / `gated_read` consumers.
pub fn split_row_norms(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
    admit_single: &dyn Fn(&Replacement) -> bool,
    admit_group: &GroupAdmitFn<'_>,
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
        if name != "rime.row_norm_fwd" {
            continue;
        }
        let Some(norm) = match_splittable_row_norm(graph, index, node.id, attrs) else {
            continue;
        };
        let Some((dependents, norm_rep, view_nodes)) =
            try_split_row_norm(graph, index, target, options, admit_single, claimed, &norm)
        else {
            continue;
        };
        if !admit_group(&dependents, &norm_rep, &view_nodes) {
            continue;
        }
        for &nid in &norm_rep.replaced_nodes {
            claimed.insert(nid);
        }
        for &nid in &view_nodes {
            claimed.insert(nid);
        }
        for rep in &dependents {
            for &nid in &rep.replaced_nodes {
                claimed.insert(nid);
            }
        }
        out.push(norm_rep);
        out.extend(dependents);
    }
    out
}

fn match_splittable_row_norm(
    graph: &Graph,
    index: &GraphIndex,
    node_id: NodeId,
    attrs: &[(String, AttrVal)],
) -> Option<SplittableRowNorm> {
    let mut kind = "";
    let mut residual = "none";
    let mut gate_form = "none";
    let mut epilogue = "plain";
    let mut has_weight = true;
    let mut has_bias = false;
    let mut weight_offset = false;
    let mut after_cast = false;
    let mut inverse_rounded = false;
    let mut weight_first = false;
    let mut weight_period = 1u32;
    let mut inject_group_size = 1u32;
    let mut has_total = false;
    let mut emit_msq = false;
    let mut eps = 1e-6_f64;
    let mut accurate = false;
    let mut uses_pdl = false;
    let mut threads_per_block = 0u32;
    let mut row_width_hint = 0u32;

    for (k, v) in attrs {
        match k.as_str() {
            "kind" => {
                let AttrVal::Str(s) = v else { return None };
                kind = s.as_str();
            }
            "residual" => {
                let AttrVal::Str(s) = v else { return None };
                residual = s.as_str();
            }
            "gate_form" => {
                let AttrVal::Str(s) = v else { return None };
                gate_form = s.as_str();
            }
            "gate_activation" => {
                let AttrVal::Str(_) = v else { return None };
            }
            "epilogue" => {
                let AttrVal::Str(s) = v else { return None };
                epilogue = s.as_str();
            }
            "has_weight" => {
                let AttrVal::Bool(b) = v else { return None };
                has_weight = *b;
            }
            "has_bias" => {
                let AttrVal::Bool(b) = v else { return None };
                has_bias = *b;
            }
            "weight_offset" => {
                let AttrVal::Bool(b) = v else { return None };
                weight_offset = *b;
            }
            "after_cast" => {
                let AttrVal::Bool(b) = v else { return None };
                after_cast = *b;
            }
            "inverse_rounded" => {
                let AttrVal::Bool(b) = v else { return None };
                inverse_rounded = *b;
            }
            "weight_first" => {
                let AttrVal::Bool(b) = v else { return None };
                weight_first = *b;
            }
            "weight_period" => {
                let AttrVal::I64(x) = v else { return None };
                weight_period = u32::try_from(*x).ok()?;
            }
            "inject_group_size" => {
                let AttrVal::I64(x) = v else { return None };
                inject_group_size = u32::try_from(*x).ok()?;
            }
            "has_stream_cotangent" => {
                if *v != AttrVal::Bool(false) {
                    return None;
                }
            }
            "has_total" => {
                let AttrVal::Bool(b) = v else { return None };
                has_total = *b;
            }
            "emit_msq" => {
                let AttrVal::Bool(b) = v else { return None };
                emit_msq = *b;
            }
            "hook" => return None,
            "eps" => {
                let AttrVal::F64(f) = v else { return None };
                eps = *f;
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
                let AttrVal::I64(x) = v else { return None };
                threads_per_block = u32::try_from(*x).ok()?;
            }
            "row_width_hint" => {
                let AttrVal::I64(x) = v else { return None };
                row_width_hint = u32::try_from(*x).ok()?;
            }
            _ => return None,
        }
    }

    if kind != "rmsnorm"
        || epilogue != "plain"
        || gate_form != "none"
        || has_bias
        || has_total
        || emit_msq
        || weight_period == 0
    {
        return None;
    }
    let has_stream = match residual {
        "none" => false,
        "add" | "stream" | "injected" => true,
        _ => return None,
    };
    let has_inject = residual == "injected";

    let node = graph.node(node_id);
    let mut op_idx = 0usize;
    let x_val = *node.operands.get(op_idx)?;
    op_idx += 1;
    let weight_val = if has_weight {
        let w = *node.operands.get(op_idx)?;
        op_idx += 1;
        Some(w)
    } else {
        None
    };
    let branch_val = if has_stream {
        let b = *node.operands.get(op_idx)?;
        op_idx += 1;
        Some(b)
    } else {
        None
    };
    let inject_val = if has_inject {
        let inj = *node.operands.get(op_idx)?;
        op_idx += 1;
        Some(inj)
    } else {
        None
    };
    if op_idx != node.operands.len() {
        return None;
    }

    let expected_res = if has_stream { 3 } else { 2 };
    if node.results.len() != expected_res {
        return None;
    }
    let val_y = node.results[0];
    let val_stream = if has_stream { Some(node.results[1]) } else { None };
    let val_msq = node.results[expected_res - 1];
    if index.is_graph_output(val_y) {
        return None;
    }

    let x_shape = graph.value_shape(x_val);
    let y_shape = graph.value_shape(val_y);
    let msq_shape = graph.value_shape(val_msq);
    if x_shape.rank() < 2 || y_shape.rank() < 2 || msq_shape.dtype != Dtype::F32 {
        return None;
    }
    let norm_cols = *x_shape.dims.last()?;
    let norm_rows = x_shape.dims[..x_shape.rank() - 1]
        .iter()
        .try_fold(1u64, |acc, &d| acc.checked_mul(d))?;
    if norm_rows == 0 || norm_cols == 0 {
        return None;
    }
    if y_shape.num_elements() != norm_rows.checked_mul(norm_cols)
        || msq_shape.num_elements() != Some(norm_rows)
    {
        return None;
    }

    Some(SplittableRowNorm {
        node_id,
        x_val,
        weight_val,
        branch_val,
        inject_val,
        val_y,
        val_stream,
        val_msq,
        norm_rows,
        norm_cols,
        residual: residual.to_owned(),
        has_weight,
        weight_offset,
        after_cast,
        inverse_rounded,
        weight_first,
        weight_period,
        inject_group_size,
        eps,
        accurate,
        uses_pdl,
        threads_per_block,
        row_width_hint,
    })
}

fn try_split_row_norm(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
    admit_single: &dyn Fn(&Replacement) -> bool,
    claimed: &HashSet<NodeId>,
    norm: &SplittableRowNorm,
) -> Option<(Vec<Replacement>, Replacement, Vec<NodeId>)> {
    // 1. Collect the entire view tree hanging off `val_y` and verify every leaf consumer is
    //    absorbable (no external/non-fusible users, no escaping view).
    let mut view_nodes: Vec<NodeId> = Vec::new();
    let mut view_set: HashSet<NodeId> = HashSet::new();
    let mut queue: VecDeque<ValueId> = VecDeque::new();
    let mut terminal_pairs: Vec<(NodeId, ValueId)> = Vec::new();
    let mut seen_terminals: HashMap<NodeId, ValueId> = HashMap::new();
    queue.push_back(norm.val_y);

    while let Some(v) = queue.pop_front() {
        let users = index.users_of(v);
        if users.is_empty() {
            return None;
        }
        for &uid in users {
            if claimed.contains(&uid) || uid == norm.node_id {
                return None;
            }
            let u = graph.node(uid);
            let is_view = u.results.len() == 1
                && (matches!(u.op, Op::Reshape)
                    || (matches!(u.op, Op::Bitcast)
                        && graph.value_shape(u.results[0]).dtype == graph.value_shape(v).dtype)
                    || (matches!(u.op, Op::Convert)
                        && u.operands.len() == 1
                        && graph.value_shape(u.results[0]).dtype == graph.value_shape(v).dtype));
            if is_view {
                let res = u.results[0];
                if index.is_graph_output(res) {
                    return None;
                }
                if view_set.insert(uid) {
                    view_nodes.push(uid);
                    queue.push_back(res);
                }
            } else {
                // Decline if one consumer reads `y` (or its views) on multiple operand slots.
                if seen_terminals.insert(uid, v).is_some() {
                    return None;
                }
                terminal_pairs.push((uid, v));
            }
        }
    }
    if terminal_pairs.is_empty() {
        return None;
    }
    view_nodes.sort_by_key(|nid| index.topo_pos.get(nid).copied().unwrap_or(usize::MAX));

    let mut consumers: Vec<NormConsumer> = Vec::with_capacity(terminal_pairs.len());
    for (uid, consumed_val) in terminal_pairs {
        let u = graph.node(uid);
        // Reject if `consumed_val` appears more than once in `u.operands`.
        if u.operands.iter().filter(|&&op| op == consumed_val).count() != 1 {
            return None;
        }
        let kind = match &u.op {
            Op::Dot(dims) => {
                let mm = match_dense_matmul(graph, uid, dims)?;
                if mm.a_val != consumed_val || mm.b_val == consumed_val {
                    return None;
                }
                ConsumerKind::Matmul(mm)
            }
            Op::Composite { name, version: 1, attrs } if name == "rime.gemm" => {
                let mm = match_plain_gemm_composite(graph, uid, attrs, false)?;
                if mm.a_val != consumed_val || mm.b_val == consumed_val {
                    return None;
                }
                ConsumerKind::Matmul(mm)
            }
            Op::Composite { name, version: 1, attrs } if name == "rime.grouped_gmm" => {
                let mm = match_plain_gemm_composite(graph, uid, attrs, true)?;
                if mm.a_val != consumed_val || mm.b_val == consumed_val {
                    return None;
                }
                ConsumerKind::Matmul(mm)
            }
            Op::Composite { name, version: 1, attrs } if name == "rime.grouped_tgmm" => {
                ConsumerKind::GroupedTgmm(match_grouped_tgmm(graph, uid, attrs, consumed_val)?)
            }
            Op::Composite { name, version: 1, attrs } if name == "rime.gated_read" => {
                match_gated_read(graph, uid, attrs, consumed_val)?
            }
            Op::Composite { name, version: 1, attrs } if name == "rime.block_quantize" => {
                match_block_quantize(graph, uid, attrs, consumed_val)?
            }
            _ => return None,
        };
        consumers.push(NormConsumer { node_id: uid, kind });
    }

    // 2. Keep `val_msq`'s exact original `msq = mean(x^2) + eps` semantics via
    //    `row_norm_fwd(epilogue="stats_only", emit_msq=true)` (`results = [stream?, inv(aux), msq]`).
    //    This preserves tuple arity (`>= 2`) and leaves all `msq` consumers (`row_norm_bwd`,
    //    escaped training residuals) untouched and bit-exact even if a backend skips any single
    //    replacement independently. Consumers rematerialize `inv = rsqrt(msq)` under
    //    `options.accurate || norm.accurate || consumer.accurate`.
    let source_val = norm.val_stream.unwrap_or(norm.x_val);
    let source_dtype = graph.value_shape(source_val).dtype;
    let out_dtype = graph.value_shape(norm.val_y).dtype;
    let out_hdt = out_dtype.to_hook_dtype()?;
    let weight_dtype = norm.weight_val.map(|wv| graph.value_shape(wv).dtype);
    let weight_hdt = match weight_dtype {
        Some(dt) => Some(dt.to_hook_dtype()?),
        None => None,
    };

    // 3. Price the full split group ONCE:
    //    `net_saved_s = norm_saved_s - sum_i(consumer_delta_s_i)`.
    let bw = crate::dram_bytes_per_sec(target);
    let (norm_saved_s, stats_threads_per_block) =
        estimate_row_norm_split_saved_seconds(graph, norm, target, options)?;
    let mut dependents: Vec<Replacement> = Vec::with_capacity(consumers.len());
    let mut total_consumer_delta_s = 0.0f64;

    // Mark the norm + views + all other consumers as unavailable to `capture_prologue`/`capture_epilogue`
    // inside each consumer's `try_fuse_matmul_with_synthetic_a`.
    let mut local_claimed = claimed.clone();
    local_claimed.insert(norm.node_id);
    local_claimed.extend(&view_nodes);
    for c in &consumers {
        local_claimed.insert(c.node_id);
    }

    let allowed_matmuls: HashSet<NodeId> = consumers
        .iter()
        .filter(|c| matches!(c.kind, ConsumerKind::Matmul(_)))
        .map(|c| c.node_id)
        .collect();
    let mut handled: HashSet<NodeId> = HashSet::new();
    let make_synth = |m: u64, k: u64| -> Option<PrologueCapture> {
        let root_mma = source_dtype.to_stored_mma_dtype()?;
        let hook = build_norm_prologue_hook(
            norm, m, k, out_dtype, out_hdt, weight_dtype, weight_hdt,
        )?;
        Some(PrologueCapture {
            root_val: source_val,
            root_stored: Stored::Elements(root_mma),
            hook,
            all_nodes: Vec::new(),
        })
    };

    // Pre-pass: pair split gate/up matmul consumers of the same `row_norm_fwd` feeding SwiGLU
    // (+ optional block_quantize) into ONE `b_parts=2, epilogue="swiglu", prologue_a=...` launch
    // so `x`, `msq`, and `w` are read and normalized once instead of twice.
    if allowed_matmuls.len() >= 2 {
        for consumer in &consumers {
            if handled.contains(&consumer.node_id) {
                continue;
            }
            let ConsumerKind::Matmul(mm) = &consumer.kind else { continue };
            let Some(synth) = make_synth(mm.m, mm.k) else { continue };
            let mut pair_claimed = local_claimed.clone();
            for &mid in &allowed_matmuls {
                if !handled.contains(&mid) {
                    pair_claimed.remove(&mid);
                }
            }
            let Some(fusion) = try_fuse_norm_apart_swiglu(
                graph, index, target, options, &pair_claimed, &allowed_matmuls, mm,
                NormPrologueA { capture: &synth, accurate: norm.accurate },
            ) else {
                continue;
            };
            if fusion.matmul_nodes.iter().any(|mid| handled.contains(mid)) {
                continue;
            }
            if let Some((mut rep, delta_s)) =
                price_norm_swiglu_fusion(graph, target, options, admit_single, &synth, fusion)
            {
                rep.estimated_saved_seconds = 0.0;
                total_consumer_delta_s += delta_s;
                for &mid in &rep.replaced_nodes {
                    if allowed_matmuls.contains(&mid) {
                        handled.insert(mid);
                    }
                    local_claimed.insert(mid);
                }
                dependents.push(rep);
            }
        }
    }

    for consumer in &consumers {
        if handled.contains(&consumer.node_id) {
            continue;
        }
        local_claimed.remove(&consumer.node_id);
        let (mut rep, consumer_delta_s) = match &consumer.kind {
            ConsumerKind::Matmul(mm) => {
                let synth = make_synth(mm.m, mm.k)?;
                // First try packed SwiGLU / post-GEMM block_quantize + `prologue_a` so packed
                // MLP projections absorb both the norm prologue and SwiGLU/quant epilogue at once.
                if let Some(fusion) = try_fuse_norm_packed_swiglu_or_quant(
                    graph, index, target, options, &local_claimed, consumer.node_id, mm,
                    NormPrologueA { capture: &synth, accurate: norm.accurate },
                ) && let Some(priced) =
                    price_norm_swiglu_fusion(graph, target, options, admit_single, &synth, fusion)
                {
                    priced
                } else {
                    let mut mm_prec = mm.clone();
                    mm_prec.controls.accurate |= norm.accurate;
                    let cand = try_fuse_matmul_with_synthetic_a(
                        graph, index, target, options, admit_single,
                        &local_claimed, consumer.node_id, &mm_prec, synth,
                    )?;
                    (cand.replacement, cand.cost_delta_seconds)
                }
            }
            ConsumerKind::GroupedTgmm(tgmm) => {
                let source_mma = source_dtype.to_stored_mma_dtype()?;
                let out_mma = out_dtype.to_mma_dtype()?;
                let hook = build_norm_prologue_hook(
                    norm,
                    tgmm.cons_rows,
                    tgmm.cons_cols,
                    out_dtype,
                    out_hdt,
                    weight_dtype,
                    weight_hdt,
                )?;
                let fused_accurate = options.accurate || norm.accurate || tgmm.accurate;
                // Pin deterministic split count identically for bare and fused plans (matching
                // `product_fusion.rs` and PJRT) so neither side prices a fictitious split pair.
                let requested_splits = if options.deterministic {
                    crate::deterministic_splits(tgmm.requested_splits)?
                } else {
                    tgmm.requested_splits
                };
                let bare_req = GemmPlanRequest {
                    kind: GemmKernelKind::GroupedTgmm,
                    dtype: out_mma,
                    output_dtype: tgmm.output_dtype,
                    epilogue: tgmm.epilogue,
                    scale_mode: tgmm.scale_mode,
                    gather_mode: tgmm.gather_mode,
                    m: tgmm.m,
                    n: tgmm.n,
                    k: tgmm.k,
                    groups: tgmm.groups,
                    accumulate: tgmm.accumulate,
                    tiled_scales: tgmm.tiled_scales,
                    persistent: tgmm.persistent,
                    uses_pdl: tgmm.uses_pdl,
                    uses_clc: tgmm.uses_clc,
                    accurate: options.accurate || tgmm.accurate,
                    requested_tile_m: tgmm.requested_tile_m,
                    requested_tile_n: tgmm.requested_tile_n,
                    requested_tile_k: tgmm.requested_tile_k,
                    requested_stages: tgmm.requested_stages,
                    requested_splits,
                };
                let fused_req = GemmPlanRequest {
                    accurate: fused_accurate,
                    ..bare_req
                };
                let make_spec = |req: GemmPlanRequest| GroupedGemmSpec {
                    target_sm: target.target_sm,
                    req,
                    b_kn: false,
                    b_parts: 1,
                    epilogue_scales: tgmm.epilogue_scales,
                    input_tiled_scales: false,
                    round_pre_act: false,
                };
                let plan_tgmm_seconds = |req: GemmPlanRequest, hooks: Hooks<'_>| -> Option<Option<f64>> {
                    let spec = make_spec(req);
                    let (kernel, split) = match plan_grouped_tgmm_pair(spec, target, hooks).ok()? {
                        Some(pair) => (pair.sums, true),
                        None => (plan_grouped_tgmm_called(spec, target, hooks).ok()?, false),
                    };
                    gemm_product_seconds(&req, kernel.launch_plan.as_ref()?, &target, spec.b_kn, hooks, split).ok()
                };
                let read = Read { stored: Stored::Elements(source_mma), program: &hook.program };
                let hooks_fused = Hooks {
                    epilogue: tgmm.epilogue_hook.as_ref(),
                    a: tgmm.is_a.then_some(read),
                    b: (!tgmm.is_a).then_some(read),
                };
                let hooks_bare = Hooks {
                    epilogue: tgmm.epilogue_hook.as_ref(),
                    a: None,
                    b: None,
                };
                let fused_secs = plan_tgmm_seconds(fused_req, hooks_fused)?;
                let bare_secs = plan_tgmm_seconds(bare_req, hooks_bare)?;
                let node = graph.node(consumer.node_id);
                let replace_idx = usize::from(!tgmm.is_a);
                let mut operands: Vec<SlotShape> = node
                    .operands
                    .iter()
                    .enumerate()
                    .map(|(i, &val)| {
                        if i == replace_idx {
                            SlotShape::bound(
                                source_val,
                                source_dtype,
                                vec![tgmm.cons_rows, tgmm.cons_cols],
                            )
                        } else {
                            let sh = graph.value_shape(val);
                            SlotShape::bound(val, sh.dtype, sh.dims.clone())
                        }
                    })
                    .collect();
                operands.extend(hook.sides.iter().cloned());
                let results: Vec<SlotShape> = node
                    .results
                    .iter()
                    .map(|&val| {
                        let sh = graph.value_shape(val);
                        SlotShape::bound(val, sh.dtype, sh.dims.clone())
                    })
                    .collect();
                let mut attrs: Vec<(String, AttrVal)> = tgmm
                    .attrs
                    .iter()
                    .filter(|(k, _)| k != "accurate" && k != "requested_splits")
                    .cloned()
                    .collect();
                attrs.push(("accurate".to_owned(), AttrVal::Bool(fused_accurate)));
                if fused_req.requested_splits > 0 {
                    attrs.push((
                        "requested_splits".to_owned(),
                        AttrVal::I64(i64::from(fused_req.requested_splits)),
                    ));
                }
                attrs.push((
                    if tgmm.is_a { "prologue_a" } else { "prologue_b" }.to_owned(),
                    AttrVal::Str(hook.program.canonical()),
                ));
                let rep = Replacement {
                    anchor: consumer.node_id,
                    replaced_nodes: vec![consumer.node_id],
                    composite_name: "rime.grouped_tgmm".to_owned(),
                    attrs,
                    operands,
                    results,
                    estimated_saved_seconds: 0.0,
                    model_flops: 0.0,
                    hardware_flops: 0.0,
                };
                if !admit_single(&rep) {
                    return None;
                }
                let side_bytes: u64 = hook
                    .sides
                    .iter()
                    .filter_map(|s| s.value)
                    .map(|v| graph.value_shape(v).byte_size().unwrap_or(0))
                    .sum();
                let tgmm_delta_s = match (fused_secs, bare_secs) {
                    (Some(fused_s), Some(bare_s)) => fused_s - bare_s,
                    _ if options.use_cost_gate => return None,
                    _ => (side_bytes as f64) / bw,
                };
                (rep, tgmm_delta_s)
            }
            ConsumerKind::GatedRead {
                attrs: orig_attrs,
                ways,
                backward,
                run_cols,
                has_other,
                cotangent,
                accurate,
                uses_pdl,
                threads_per_block,
                row_width_hint,
                rows,
                cols,
            } => {
                // Backward `GatedReadSpec` ties `other` and `d_streams` storage dtype to `streams` (`arg 1`).
                if *backward && source_dtype != out_dtype {
                    return None;
                }
                let wcols = cols.checked_mul(u64::from(*ways))?;
                let hook = build_norm_prologue_hook(
                    norm,
                    *rows,
                    wcols,
                    out_dtype,
                    out_hdt,
                    weight_dtype,
                    weight_hdt,
                )?;
                let node = graph.node(consumer.node_id);
                let io_dt = source_dtype.to_row_io_dtype()?;
                let up_dt = graph.value_shape(node.operands[0]).dtype.to_row_io_dtype()?;
                let out_io = if *backward {
                    graph.value_shape(node.operands[2]).dtype.to_row_io_dtype()?
                } else {
                    graph.value_shape(node.results[0]).dtype.to_row_io_dtype()?
                };
                let fused_accurate = options.accurate || norm.accurate || *accurate;
                let spec = GatedReadSpec {
                    target_sm: target.target_sm,
                    io_dtype: io_dt,
                    up_dtype: up_dt,
                    out_dtype: out_io,
                    ways: *ways,
                    run_cols: *run_cols,
                    backward: *backward,
                    has_other: *has_other,
                    accurate: fused_accurate,
                    uses_pdl: *uses_pdl,
                    threads_per_block: *threads_per_block,
                    row_width_hint: if *row_width_hint > 0 {
                        *row_width_hint
                    } else {
                        u32::try_from(*cols).ok()?
                    },
                };
                let gr_rows = u32::try_from(*rows).ok()?;
                let gr_cols = u32::try_from(*cols).ok()?;
                let cot_ref = cotangent.as_ref().map(|(p, o)| (p, o.as_slice()));
                let fused_hooks = GatedReadHooks {
                    streams_prologue: Some(&hook.program),
                    cotangent: cot_ref,
                };
                let (fused_chosen, fused_gr_s) = resolve_row_plan_seconds(
                    RowPriceSpec::GatedRead(spec, gated_read_price_opts(fused_hooks, *ways, gr_rows, gr_cols)),
                    gr_rows,
                    gr_cols,
                    &target,
                )
                .ok()?;
                let resolved_fused_spec = GatedReadSpec {
                    threads_per_block: fused_chosen.requested_threads(),
                    ..spec
                };
                plan_gated_read_with_facts(resolved_fused_spec, fused_hooks, target).ok()?;
                let (rep, side_bytes) = build_norm_row_consumer_replacement(
                    graph,
                    consumer.node_id,
                    "rime.gated_read",
                    1,
                    source_val,
                    source_dtype,
                    vec![*rows, wcols],
                    orig_attrs,
                    fused_accurate,
                    "streams_prologue",
                    &hook,
                );
                if !admit_single(&rep) {
                    return None;
                }
                let bare_io_dt = out_dtype.to_row_io_dtype()?;
                let bare_spec = GatedReadSpec {
                    io_dtype: bare_io_dt,
                    accurate: options.accurate || *accurate,
                    ..spec
                };
                let bare_hooks = GatedReadHooks {
                    streams_prologue: None,
                    cotangent: cot_ref,
                };
                let (_, bare_gr_s) = resolve_row_plan_seconds(
                    RowPriceSpec::GatedRead(bare_spec, gated_read_price_opts(bare_hooks, *ways, gr_rows, gr_cols)),
                    gr_rows,
                    gr_cols,
                    &target,
                )
                .ok()?;
                let gr_delta_s = (fused_gr_s - bare_gr_s) + (side_bytes as f64) / bw;
                (rep, gr_delta_s)
            }
            ConsumerKind::BlockQuantize {
                attrs: orig_attrs,
                parsed,
                rows,
                cols,
            } => {
                let hook = build_norm_prologue_hook(
                    norm,
                    *rows,
                    *cols,
                    out_dtype,
                    out_hdt,
                    weight_dtype,
                    weight_hdt,
                )?;
                let src_io = source_dtype.to_row_io_dtype()?;
                let bare_io = out_dtype.to_row_io_dtype()?;
                let fused_accurate = options.accurate || norm.accurate || parsed.accurate;
                let base_spec = BlockQuantizeSpec {
                    target_sm: target.target_sm,
                    io_dtype: src_io,
                    format: parsed.format,
                    transpose: parsed.transpose,
                    tiled_scales: parsed.tiled_scales,
                    dual_orientation: false,
                    tiled_scales_col: parsed.tiled_scales_col,
                    batched: false,
                    has_live: false,
                    rounded_to: None,
                    dynamic_tensor_scale: parsed.dynamic_tensor_scale,
                    fused_gated_swiglu: false,
                    keep_activation: false,
                    accurate: fused_accurate,
                    uses_pdl: parsed.uses_pdl,
                    threads_per_block: parsed.threads_per_block,
                };
                let bq_rows = u32::try_from(*rows).ok()?;
                let bq_cols = u32::try_from(*cols).ok()?;
                let fused_bq_price_opts =
                    block_quantize_price_opts(Some(&hook.program), bq_rows, bq_cols);
                let (fused_chosen, fused_bq_s) = resolve_row_plan_seconds(
                    RowPriceSpec::BlockQuantize {
                        spec: base_spec,
                        input_parts: 1,
                        decoded_dtype: parsed.decoded_dtype,
                        kept_dtype: parsed.kept_dtype,
                        scale_group_blocks: parsed.scale_group_blocks,
                        prologue: fused_bq_price_opts,
                    },
                    bq_rows,
                    bq_cols,
                    &target,
                )
                .ok()?;
                let resolved_fused_spec = BlockQuantizeSpec {
                    threads_per_block: fused_chosen.requested_threads(),
                    ..base_spec
                };
                let bq_opts = BlockQuantizeOptions {
                    prologue: Some(&hook.program),
                    input_parts: 1,
                    decoded_dtype: parsed.decoded_dtype,
                    kept_dtype: parsed.kept_dtype,
                    scale_group_blocks: parsed.scale_group_blocks,
                    slices: &[],
                };
                plan_block_quantize_with_options(resolved_fused_spec, bq_opts, target).ok()?;
                let (rep, _side_bytes) = build_norm_row_consumer_replacement(
                    graph,
                    consumer.node_id,
                    "rime.block_quantize",
                    0,
                    source_val,
                    source_dtype,
                    vec![*rows, *cols],
                    orig_attrs,
                    fused_accurate,
                    "prologue",
                    &hook,
                );
                if !admit_single(&rep) {
                    return None;
                }
                let bare_spec = BlockQuantizeSpec {
                    io_dtype: bare_io,
                    accurate: options.accurate || parsed.accurate,
                    ..base_spec
                };
                let (_, bare_bq_s) = resolve_row_plan_seconds(
                    RowPriceSpec::BlockQuantize {
                        spec: bare_spec,
                        input_parts: 1,
                        decoded_dtype: parsed.decoded_dtype,
                        kept_dtype: parsed.kept_dtype,
                        scale_group_blocks: parsed.scale_group_blocks,
                        prologue: BlockQuantizePriceOpts::default(),
                    },
                    bq_rows,
                    bq_cols,
                    &target,
                )
                .ok()?;
                // `fused_bq_s` already includes both `prologue_side_bytes` and per-element hook work.
                let bq_delta_s = fused_bq_s - bare_bq_s;
                (rep, bq_delta_s)
            }
        };
        rep.estimated_saved_seconds = 0.0;
        total_consumer_delta_s += consumer_delta_s;
        local_claimed.extend(&rep.replaced_nodes);
        dependents.push(rep);
    }

    let net_saved_s = norm_saved_s - total_consumer_delta_s;
    if options.use_cost_gate && (!net_saved_s.is_finite() || net_saved_s <= 0.0) {
        return None;
    }

    // 4. Build the `stats_only` + `emit_msq = true` `rime.row_norm_fwd` replacement (`[stream?,
    //    inv(aux), msq(bound)]`, always >= 2 results), replacing `norm.node_id` plus intermediate
    //    dtype-preserving view nodes of `val_y`.
    let mut norm_operands = vec![SlotShape::bound(
        norm.x_val,
        graph.value_shape(norm.x_val).dtype,
        vec![norm.norm_rows, norm.norm_cols],
    )];
    if let Some(br) = norm.branch_val {
        let bsh = graph.value_shape(br);
        norm_operands.push(SlotShape::bound(br, bsh.dtype, bsh.dims.clone()));
    }
    if let Some(inj) = norm.inject_val {
        let ish = graph.value_shape(inj);
        norm_operands.push(SlotShape::bound(inj, ish.dtype, ish.dims.clone()));
    }
    let mut norm_results = Vec::new();
    if let Some(st) = norm.val_stream {
        norm_results.push(SlotShape::bound(
            st,
            graph.value_shape(st).dtype,
            vec![norm.norm_rows, norm.norm_cols],
        ));
    }
    norm_results.push(SlotShape::auxiliary(Dtype::F32, vec![norm.norm_rows]));
    norm_results.push(SlotShape::bound(norm.val_msq, Dtype::F32, vec![norm.norm_rows]));

    let mut norm_attrs = vec![
        ("kind".to_owned(), AttrVal::Str("rmsnorm".to_owned())),
        ("residual".to_owned(), AttrVal::Str(norm.residual.clone())),
        ("epilogue".to_owned(), AttrVal::Str("stats_only".to_owned())),
        ("has_weight".to_owned(), AttrVal::Bool(false)),
        ("emit_msq".to_owned(), AttrVal::Bool(true)),
        ("eps".to_owned(), AttrVal::F64(norm.eps)),
        ("accurate".to_owned(), AttrVal::Bool(options.accurate || norm.accurate)),
    ];
    if norm.inject_group_size != 1 {
        norm_attrs.push((
            "inject_group_size".to_owned(),
            AttrVal::I64(i64::from(norm.inject_group_size)),
        ));
    }
    if norm.uses_pdl {
        norm_attrs.push(("uses_pdl".to_owned(), AttrVal::Bool(true)));
    }
    if stats_threads_per_block > 0 {
        norm_attrs.push((
            "threads_per_block".to_owned(),
            AttrVal::I64(i64::from(stats_threads_per_block)),
        ));
    }
    if norm.row_width_hint > 0 {
        norm_attrs.push((
            "row_width_hint".to_owned(),
            AttrVal::I64(i64::from(norm.row_width_hint)),
        ));
    }

    // Keep `norm_rep.replaced_nodes` to `[norm.node_id]` alone: intermediate views (including
    // identity `reduce-precision` / `Convert` ops carrying `checkpoint_name` frontend attributes)
    // become dead once `dependents` rewrite every consumer, and are retired via `admit_group`
    // without tripping per-region frontend-attribute matching in XLA's rewriter.
    let norm_rep = Replacement {
        anchor: norm.node_id,
        replaced_nodes: vec![norm.node_id],
        composite_name: "rime.row_norm_fwd".to_owned(),
        attrs: norm_attrs,
        operands: norm_operands,
        results: norm_results,
        estimated_saved_seconds: net_saved_s,
        model_flops: 0.0,
        hardware_flops: 0.0,
    };

    Some((dependents, norm_rep, view_nodes))
}

fn price_norm_swiglu_fusion(
    graph: &Graph,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
    admit_single: &dyn Fn(&Replacement) -> bool,
    synth: &PrologueCapture,
    fusion: SwigluQuantFusion,
) -> Option<(Replacement, f64)> {
    let epilogue = if fusion.swiglu_fused { GemmEpilogue::SwigluPacked } else { GemmEpilogue::Plain };
    let fused_req = fusion.mm.plan_request(
        fusion.output_dtype, epilogue, fusion.b_parts, fusion.tiled_scales, fusion.fused_accurate,
    )?;
    let read_a = Read { stored: synth.root_stored, program: &synth.hook.program };
    let fused_hooks = Hooks { epilogue: fusion.hook_program.as_ref(), a: Some(read_a), b: None };
    let epilogue_scales = GemmEpilogueScales {
        has_out_tensor_scale_buf: fusion.has_out_tensor_scale_buf,
        ..GemmEpilogueScales::default()
    };
    let (fused_planned, fused_is_split) = plan_gemm_launch(
        target, fused_req, fusion.fused_b_kn, fusion.b_parts,
        epilogue_scales, fusion.round_pre_act, fused_hooks,
    )?;
    if !admit_single(&fusion.replacement) {
        return None;
    }

    // Compare strictly against the same boundary-fused SwiGLU/quant launch without `prologue_a`,
    // since `boundary_fusion` already achieves SwiGLU/quant fusion when `split_row_norm` declines.
    let base_req = GemmPlanRequest { accurate: fusion.base_accurate, ..fused_req };
    let base_hooks = Hooks { epilogue: fusion.hook_program.as_ref(), a: None, b: None };
    let (base_planned, base_is_split) = plan_gemm_launch(
        target, base_req, fusion.fused_b_kn, fusion.b_parts,
        epilogue_scales, fusion.round_pre_act, base_hooks,
    )?;
    let fused_secs = gemm_product_seconds(
        &fused_req, fused_planned.launch_plan.as_ref()?, &target,
        fusion.fused_b_kn, fused_hooks, fused_is_split,
    )
    .ok()?;
    let base_secs = gemm_product_seconds(
        &base_req, base_planned.launch_plan.as_ref()?, &target,
        fusion.fused_b_kn, base_hooks, base_is_split,
    )
    .ok()?;
    let delta_s = match (fused_secs, base_secs) {
        (Some(fused_s), Some(base_s)) => fused_s - base_s,
        _ if options.use_cost_gate => return None,
        _ => {
            let side_bytes: u64 = synth
                .hook
                .sides
                .iter()
                .filter_map(|s| s.value)
                .map(|v| graph.value_shape(v).byte_size().unwrap_or(0))
                .sum();
            (side_bytes as f64) / crate::dram_bytes_per_sec(target)
        }
    };
    Some((fusion.replacement, delta_s))
}

fn match_grouped_tgmm(
    graph: &Graph,
    node_id: NodeId,
    attrs: &[(String, AttrVal)],
    consumed_val: ValueId,
) -> Option<GroupedTgmmConsumer> {
    let node = graph.node(node_id);
    if node.operands.len() < 3 || node.results.is_empty() {
        return None;
    }
    let is_a = if node.operands[0] == consumed_val {
        true
    } else if node.operands[1] == consumed_val {
        false
    } else {
        return None;
    };
    let mut epilogue_hook: Option<HookProgram> = None;
    let mut epilogue = GemmEpilogue::Plain;
    let mut explicit_output_dtype: Option<GemmOutputDType> = None;
    let mut scale_mode = GemmScaleMode::None;
    let mut gather_mode = GemmGatherMode::None;
    let mut epilogue_scales = GemmEpilogueScales::default();
    let mut accumulate = false;
    let mut tiled_scales = false;
    let mut persistent = true;
    let mut uses_pdl = false;
    let mut uses_clc = false;
    let mut accurate = false;
    let mut requested_tile_m = 0u32;
    let mut requested_tile_n = 0u32;
    let mut requested_tile_k = 0u32;
    let mut requested_stages = 0u32;
    let mut requested_splits = 0u32;

    let req_u32 = |v: &AttrVal| -> Option<u32> {
        let AttrVal::I64(x) = v else { return None };
        u32::try_from(*x).ok()
    };
    for (k, v) in attrs {
        match k.as_str() {
            "prologue_a" | "prologue_b" | "prologue_a_packing" | "prologue_b_packing"
            | "input_dtype" => return None,
            "hook" => {
                let AttrVal::Str(s) = v else { return None };
                epilogue_hook = Some(HookProgram::parse(s).ok()?);
            }
            "epilogue" => {
                let AttrVal::Str(s) = v else { return None };
                epilogue = GemmEpilogue::from_str_name(s).ok()?;
            }
            "output_dtype" => {
                let AttrVal::Str(s) = v else { return None };
                explicit_output_dtype = Some(GemmOutputDType::from_str_name(s).ok()?);
            }
            "scale_mode" => {
                let AttrVal::Str(s) = v else { return None };
                scale_mode = GemmScaleMode::from_str_name(s).ok()?;
            }
            "gather_mode" => {
                let AttrVal::Str(s) = v else { return None };
                gather_mode = GemmGatherMode::from_str_name(s).ok()?;
            }
            "has_a_tensor_scale" => {
                let AttrVal::Bool(b) = v else { return None };
                epilogue_scales.has_a_tensor_scale = *b;
            }
            "has_b_tensor_scale" => {
                let AttrVal::Bool(b) = v else { return None };
                epilogue_scales.has_b_tensor_scale = *b;
            }
            "has_b_column_scales" => {
                let AttrVal::Bool(b) = v else { return None };
                epilogue_scales.has_b_column_scales = *b;
            }
            "has_out_tensor_scale_buf" => {
                if *v != AttrVal::Bool(false) {
                    return None;
                }
            }
            "accumulate" => {
                let AttrVal::Bool(b) = v else { return None };
                accumulate = *b;
            }
            "tiled_scales" => {
                let AttrVal::Bool(b) = v else { return None };
                tiled_scales = *b;
            }
            "persistent" => {
                let AttrVal::Bool(b) = v else { return None };
                persistent = *b;
            }
            "uses_pdl" => {
                let AttrVal::Bool(b) = v else { return None };
                uses_pdl = *b;
            }
            "uses_clc" => {
                let AttrVal::Bool(b) = v else { return None };
                uses_clc = *b;
            }
            "accurate" => {
                let AttrVal::Bool(b) = v else { return None };
                accurate = *b;
            }
            "requested_tile_m" => requested_tile_m = req_u32(v)?,
            "requested_tile_n" => requested_tile_n = req_u32(v)?,
            "requested_tile_k" => requested_tile_k = req_u32(v)?,
            "requested_stages" => requested_stages = req_u32(v)?,
            "requested_splits" => requested_splits = req_u32(v)?,
            "b_layout" => {
                if *v != AttrVal::Str("nk".to_owned()) {
                    return None;
                }
            }
            "b_parts" => {
                if *v != AttrVal::I64(1) {
                    return None;
                }
            }
            "first" | "scatter" | "round_pre_act" | "inplace" => {
                if *v != AttrVal::Bool(false) {
                    return None;
                }
            }
            _ => return None,
        }
    }
    if matches!(
        scale_mode,
        GemmScaleMode::BlockScaledMxFp8 | GemmScaleMode::BlockScaledNvFp4
    ) {
        return None;
    }
    let a_sh = graph.value_shape(node.operands[0]);
    let b_sh = graph.value_shape(node.operands[1]);
    let off_sh = graph.value_shape(node.operands[2]);
    if a_sh.rank() != 2 || b_sh.rank() != 2 || off_sh.rank() != 1 || off_sh.dims[0] < 2 {
        return None;
    }
    let m_raw = if matches!(
        gather_mode,
        GemmGatherMode::GatheredRows | GemmGatherMode::GatheredBoth
    ) {
        let tbl = graph.value_shape(*node.operands.get(3)?);
        if tbl.rank() != 1 {
            return None;
        }
        tbl.dims[0]
    } else {
        a_sh.dims[0]
    };
    let m = u32::try_from(m_raw).ok().filter(|&x| x > 0)?;
    let n = u32::try_from(a_sh.dims[1]).ok().filter(|&x| x > 0)?;
    let k = u32::try_from(b_sh.dims[1]).ok().filter(|&x| x > 0)?;
    let groups = u32::try_from(off_sh.dims[0] - 1).ok().filter(|&x| x > 0)?;
    let output_dtype = match explicit_output_dtype {
        Some(dt) => dt,
        None => match graph.value_shape(node.results[0]).dtype {
            Dtype::Bf16 => GemmOutputDType::Bf16,
            Dtype::F16 => GemmOutputDType::F16,
            Dtype::F32 => GemmOutputDType::F32,
            _ => return None,
        },
    };
    if tiled_scales && !output_dtype.is_block_quant() {
        return None;
    }
    let (cons_rows, cons_cols) = if is_a {
        (a_sh.dims[0], a_sh.dims[1])
    } else {
        (b_sh.dims[0], b_sh.dims[1])
    };
    Some(GroupedTgmmConsumer {
        is_a,
        attrs: attrs.to_vec(),
        epilogue_hook,
        epilogue,
        output_dtype,
        scale_mode,
        gather_mode,
        epilogue_scales,
        accumulate,
        tiled_scales,
        persistent,
        uses_pdl,
        uses_clc,
        accurate,
        requested_tile_m,
        requested_tile_n,
        requested_tile_k,
        requested_stages,
        requested_splits,
        m,
        n,
        k,
        groups,
        cons_rows,
        cons_cols,
    })
}

fn match_gated_read(
    graph: &Graph,
    node_id: NodeId,
    attrs: &[(String, AttrVal)],
    consumed_val: ValueId,
) -> Option<ConsumerKind> {
    let node = graph.node(node_id);
    if node.operands.len() < 2 || node.results.is_empty() || node.operands[1] != consumed_val {
        return None;
    }
    let mut ways = 0u32;
    let mut backward = false;
    let mut run_cols = 0u32;
    let mut has_other = false;
    let mut hook_text: Option<&str> = None;
    let mut hook_outs_text: Option<&str> = None;
    let mut accurate = false;
    let mut uses_pdl = false;
    let mut threads_per_block = 0u32;
    let mut row_width_hint = 0u32;
    for (k, v) in attrs {
        match k.as_str() {
            "ways" => {
                let AttrVal::I64(x) = v else { return None };
                ways = u32::try_from(*x).ok()?;
            }
            "backward" => {
                let AttrVal::Bool(b) = v else { return None };
                backward = *b;
            }
            "run_cols" => {
                let AttrVal::I64(x) = v else { return None };
                run_cols = u32::try_from(*x).ok()?;
            }
            "has_other" => {
                let AttrVal::Bool(b) = v else { return None };
                has_other = *b;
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
                let AttrVal::I64(x) = v else { return None };
                threads_per_block = u32::try_from(*x).ok()?;
            }
            "row_width_hint" => {
                let AttrVal::I64(x) = v else { return None };
                row_width_hint = u32::try_from(*x).ok()?;
            }
            "hook" => {
                let AttrVal::Str(s) = v else { return None };
                hook_text = Some(s.as_str());
            }
            "hook_outs" => {
                let AttrVal::Str(s) = v else { return None };
                hook_outs_text = Some(s.as_str());
            }
            "streams_prologue" => return None,
            _ => return None,
        }
    }
    if ways == 0 {
        return None;
    }
    let cotangent = match (hook_text, hook_outs_text) {
        (None, None) => None,
        (Some(text), Some(outs_str)) if backward => {
            let prog = HookProgram::parse(text).ok()?;
            let outs = CollapsedHookOut::parse_list(outs_str, &prog, ways).ok()?;
            Some((prog, outs))
        }
        _ => return None,
    };
    if !backward && (has_other || node.operands.len() != 2 || node.results.len() != 1) {
        return None;
    }
    if backward && node.operands.len() < 3 + usize::from(has_other) {
        return None;
    }
    let up_shape = graph.value_shape(node.operands[0]);
    let ref_shape = if backward {
        graph.value_shape(node.operands[2])
    } else {
        graph.value_shape(node.results[0])
    };
    if up_shape.rank() < 2 || ref_shape.rank() < 2 {
        return None;
    }
    let cols = *ref_shape.dims.last()?;
    let rows = ref_shape.dims[..ref_shape.rank() - 1]
        .iter()
        .try_fold(1u64, |acc, &d| acc.checked_mul(d))?;
    let wcols = cols.checked_mul(u64::from(ways))?;
    if rows == 0 || cols == 0 || up_shape.num_elements() != rows.checked_mul(wcols) {
        return None;
    }
    Some(ConsumerKind::GatedRead {
        attrs: attrs.to_vec(),
        ways,
        backward,
        run_cols,
        has_other,
        cotangent,
        accurate,
        uses_pdl,
        threads_per_block,
        row_width_hint,
        rows,
        cols,
    })
}

fn match_block_quantize(
    graph: &Graph,
    node_id: NodeId,
    attrs: &[(String, AttrVal)],
    consumed_val: ValueId,
) -> Option<ConsumerKind> {
    let node = graph.node(node_id);
    if node.operands.is_empty() || node.operands[0] != consumed_val || node.results.is_empty() {
        return None;
    }
    let x_sh = graph.value_shape(consumed_val);
    if x_sh.rank() != 2 {
        return None;
    }
    let rows = x_sh.dims[0];
    let cols = x_sh.dims[1];
    if rows == 0 || cols == 0 {
        return None;
    }
    let parsed = crate::boundary_fusion::parse_block_quantize_attrs(attrs, false)?;
    Some(ConsumerKind::BlockQuantize {
        attrs: attrs.to_vec(),
        parsed,
        rows,
        cols,
    })
}

#[allow(clippy::too_many_arguments)]
fn build_norm_row_consumer_replacement(
    graph: &Graph,
    node_id: NodeId,
    composite_name: &str,
    source_op_idx: usize,
    source_val: ValueId,
    source_dtype: Dtype,
    source_dims: Vec<u64>,
    orig_attrs: &[(String, AttrVal)],
    fused_accurate: bool,
    hook_attr_name: &str,
    hook: &CompiledHook,
) -> (Replacement, u64) {
    let node = graph.node(node_id);
    let side_bytes: u64 = hook
        .sides
        .iter()
        .filter_map(|s| s.value)
        .map(|v| graph.value_shape(v).byte_size().unwrap_or(0))
        .sum();
    let mut operands: Vec<SlotShape> = node
        .operands
        .iter()
        .enumerate()
        .map(|(i, &val)| {
            if i == source_op_idx {
                SlotShape::bound(source_val, source_dtype, source_dims.clone())
            } else {
                let sh = graph.value_shape(val);
                SlotShape::bound(val, sh.dtype, sh.dims.clone())
            }
        })
        .collect();
    operands.extend(hook.sides.iter().cloned());
    let results: Vec<SlotShape> = node
        .results
        .iter()
        .map(|&val| {
            let sh = graph.value_shape(val);
            SlotShape::bound(val, sh.dtype, sh.dims.clone())
        })
        .collect();
    let mut attrs: Vec<(String, AttrVal)> = orig_attrs
        .iter()
        .filter(|(k, _)| k != "accurate")
        .cloned()
        .collect();
    attrs.push(("accurate".to_owned(), AttrVal::Bool(fused_accurate)));
    attrs.push((hook_attr_name.to_owned(), AttrVal::Str(hook.program.canonical())));
    let rep = Replacement {
        anchor: node_id,
        replaced_nodes: vec![node_id],
        composite_name: composite_name.to_owned(),
        attrs,
        operands,
        results,
        estimated_saved_seconds: 0.0,
        model_flops: 0.0,
        hardware_flops: 0.0,
    };
    (rep, side_bytes)
}

/// Builds the exact 1-lane element `hooks::Program` matching `norm.rs::emit_fwd_norm_elem` over
/// consumer grid `[cons_rows, cons_cols]` (supporting both 1:1 and grouped-stream column folding),
/// reading `msq` from `norm.val_msq` and computing `inv = rsqrt(msq)` in registers.
#[allow(clippy::too_many_arguments)]
fn build_norm_prologue_hook(
    norm: &SplittableRowNorm,
    cons_rows: u64,
    cons_cols: u64,
    out_dtype: Dtype,
    out_hdt: HookDtype,
    weight_dtype: Option<Dtype>,
    weight_hdt: Option<HookDtype>,
) -> Option<CompiledHook> {
    if cons_rows == 0 || cons_cols == 0 {
        return None;
    }
    let (stat_idx, stat_dims, weight_spec) =
        if cons_rows == norm.norm_rows && cons_cols == norm.norm_cols {
            let stat_idx = Index { group: false, row: Axis::EACH, col: Axis::Broadcast };
            let stat_dims = vec![norm.norm_rows];
            let w_spec = if norm.has_weight {
                if norm.weight_period == 1 {
                    Some((
                        Index { group: false, row: Axis::Broadcast, col: Axis::EACH },
                        vec![norm.norm_cols],
                    ))
                } else {
                    let per = u16::try_from(norm.weight_period).ok()?;
                    Some((
                        Index { group: false, row: Axis::Periodic(per), col: Axis::EACH },
                        vec![u64::from(norm.weight_period), norm.norm_cols],
                    ))
                }
            } else {
                None
            };
            (stat_idx, stat_dims, w_spec)
        } else if norm.norm_rows.is_multiple_of(cons_rows)
            && cons_cols.is_multiple_of(norm.norm_cols)
        {
            let ways = norm.norm_rows / cons_rows;
            if ways <= 1 || cons_cols / norm.norm_cols != ways {
                return None;
            }
            let span = u16::try_from(norm.norm_cols).ok()?;
            let stat_idx = Index { group: false, row: Axis::EACH, col: Axis::Block(span) };
            let stat_dims = vec![cons_rows, ways];
            let w_spec = if norm.has_weight {
                if norm.weight_period == 1 {
                    Some((
                        Index { group: false, row: Axis::Broadcast, col: Axis::Periodic(span) },
                        vec![norm.norm_cols],
                    ))
                } else if u64::from(norm.weight_period) == ways {
                    Some((
                        Index { group: false, row: Axis::Broadcast, col: Axis::EACH },
                        vec![cons_cols],
                    ))
                } else {
                    return None;
                }
            } else {
                None
            };
            (stat_idx, stat_dims, w_spec)
        } else {
            return None;
        };

    let mut b = Builder::new(1);
    let x = b.lane(0).ok()?;
    let stat = b.side(HookDtype::F32, stat_idx).ok()?;
    let inv = b.unary(Unary::Rsqrt, stat).ok()?;
    let mult = if norm.inverse_rounded { b.round(out_hdt, inv).ok()? } else { inv };

    let mut sides = vec![SlotShape::bound(norm.val_msq, Dtype::F32, stat_dims)];
    let y = if let (Some(wv), Some(w_dt), Some(w_hdt), Some((w_idx, w_dims))) =
        (norm.weight_val, weight_dtype, weight_hdt, weight_spec)
    {
        let w0 = b.side(w_hdt, w_idx).ok()?;
        sides.push(SlotShape::bound(wv, w_dt, w_dims));
        let w = if norm.weight_offset {
            let one = b.constant(1.0).ok()?;
            let wp1 = b.binary(Binary::Add, w0, one).ok()?;
            b.round(w_hdt, wp1).ok()?
        } else {
            w0
        };
        if norm.weight_first && !norm.after_cast {
            let mw = b.binary(Binary::Mul, mult, w).ok()?;
            b.binary(Binary::Mul, x, mw).ok()?
        } else {
            let mut xw = b.binary(Binary::Mul, x, mult).ok()?;
            if norm.after_cast {
                xw = b.round(out_hdt, xw).ok()?;
            }
            b.binary(Binary::Mul, xw, w).ok()?
        }
    } else {
        b.binary(Binary::Mul, x, mult).ok()?
    };

    b.output(y, out_hdt).ok()?;
    let program = b.finish().ok()?;
    Some(CompiledHook {
        program,
        sides,
        outputs: vec![SlotShape::auxiliary(out_dtype, vec![cons_rows, cons_cols])],
    })
}

/// Quotes the unclamped CM02 time delta of replacing `rime.row_norm_fwd(Plain)` with
/// `StatsOnly` + `emit_msq = true` and returns the `threads_per_block` to emit on the
/// `StatsOnly` producer so its CTA-per-row reduction tree stays bit-identical to `Plain`.
fn estimate_row_norm_split_saved_seconds(
    graph: &Graph,
    norm: &SplittableRowNorm,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
) -> Option<(f64, u32)> {
    let rows = u32::try_from(norm.norm_rows).ok()?;
    let cols = u32::try_from(norm.norm_cols).ok()?;
    let io_dtype = graph.value_shape(norm.x_val).dtype.to_row_io_dtype()?;
    let residual = match norm.residual.as_str() {
        "none" => ResidualMode::None,
        "add" | "stream" => ResidualMode::Add,
        "injected" => ResidualMode::Injected,
        _ => return None,
    };
    let hint = if norm.row_width_hint > 0 { norm.row_width_hint } else { cols };
    let plain_spec = RowNormSpec {
        target_sm: target.target_sm,
        kind: RowNormKind::RmsNorm,
        io_dtype,
        residual,
        gate_form: GateForm::None,
        gate_activation: GateActivation::Silu,
        epilogue: RowNormEpilogue::Plain,
        has_weight: norm.has_weight,
        has_bias: false,
        weight_offset: norm.weight_offset,
        after_cast: norm.after_cast,
        inverse_rounded: norm.inverse_rounded,
        weight_first: norm.weight_first,
        weight_period: norm.weight_period,
        inject_group_size: norm.inject_group_size,
        has_stream_cotangent: false,
        accurate: options.accurate || norm.accurate,
        uses_pdl: norm.uses_pdl,
        threads_per_block: norm.threads_per_block,
        row_width_hint: hint,
    };
    let out_dt = graph.value_shape(norm.val_y).dtype.to_row_io_dtype().filter(|&d| d != io_dtype);
    let w_dt = norm
        .weight_val
        .and_then(|v| graph.value_shape(v).dtype.to_row_io_dtype())
        .filter(|&d| d != io_dtype);
    let br_dt = norm
        .branch_val
        .and_then(|v| graph.value_shape(v).dtype.to_row_io_dtype())
        .filter(|&d| d != io_dtype);
    let plain_opts = RowNormPriceOpts {
        out_dtype: out_dt,
        weight_dtype: w_dt,
        branch_dtype: br_dt,
        ..Default::default()
    };
    let stats_opts = RowNormPriceOpts {
        branch_dtype: br_dt,
        emit_msq: true,
        ..Default::default()
    };
    // On warp-per-row (`row_bytes <= 512`), every warp independently reduces one 32-lane row, so
    // `StatsOnly` can pick its own optimal warps-per-CTA without changing any row's reduction
    // order. On CTA-per-row, pin `StatsOnly` to `Plain`'s chosen thread count so `vstride_bytes`
    // and warp reduction tree produce bit-exact `msq`.
    let plain_price = RowPriceSpec::RowNorm {
        spec: plain_spec,
        backward: false,
        fixed_ctas: None,
        opts: plain_opts,
    };
    let (plain_chosen, plain_s) = resolve_row_plan_seconds(plain_price, rows, cols, &target).ok()?;
    let stats_threads_per_block = if norm.threads_per_block > 0 {
        norm.threads_per_block
    } else if row_norm_fwd_warp_per_row(plain_spec, plain_opts) {
        0
    } else {
        plain_chosen.requested_threads()
    };
    let stats_spec = RowNormSpec {
        epilogue: RowNormEpilogue::StatsOnly,
        has_weight: false,
        weight_offset: false,
        after_cast: false,
        inverse_rounded: false,
        weight_first: false,
        weight_period: 1,
        threads_per_block: stats_threads_per_block,
        ..plain_spec
    };
    let stats_price = RowPriceSpec::RowNorm {
        spec: stats_spec,
        backward: false,
        fixed_ctas: None,
        opts: stats_opts,
    };
    let (_, stats_s) = resolve_row_plan_seconds(stats_price, rows, cols, &target).ok()?;
    Some((plain_s - stats_s, stats_threads_per_block))
}
