//! Post-SPMD whole-`rime.row_norm_fwd` split fusion (`#![forbid(unsafe_code)]`).
//!
//! When a plain `rime.row_norm_fwd` composite's normalized output `y` feeds exclusively fusible
//! consumers (`Op::Dot`, plain `rime.gemm`, plain `rime.grouped_gmm`, or forward `rime.gated_read`,
//! optionally through shape-preserving `Reshape`/`Bitcast` views), splits `rime.row_norm_fwd` into
//! a `stats_only` producer (eliminating the materialized `y` DRAM write and consumer reads) and
//! absorbs `x * inv * scale` directly into each consumer's prologue hook:
//! - Dense BF16/FP16 `rime.gemm` / `Op::Dot` (including `f32`-master `B` and epilogue fusion),
//! - Ragged `rime.grouped_gmm` (MoE experts),
//! - Training in-graph `rime.row_norm_bwd` (flips to `stat_is_inv = true` with zero `rsqrt`),
//! - Escaped-`msq` training residuals (`emit_msq = true`, consumers compute `rsqrt(msq)`),
//! - Grouped hyper-connection `residual = "injected"` / `"stream"` fan-out into both
//!   `down+inject` `rime.gemm` and `rime.gated_read` (`streams_prologue`).

use std::collections::{HashMap, HashSet, VecDeque};

use rime_ptx::codegen::cost::{RowPriceSpec, row_plan_seconds};
use rime_ptx::codegen::gemm::hooked::Stored;
use rime_ptx::codegen::hooks::{Axis, Binary, Builder, Dtype as HookDtype, Index, Unary};
use rime_ptx::codegen::legalize::NvidiaTargetFacts;
use rime_ptx::codegen::reduction::ReductionIoDType;
use rime_ptx::codegen::rows::{
    GateActivation, GateForm, GatedReadHooks, GatedReadSpec, ResidualMode, RowNormEpilogue,
    RowNormKind, RowNormPriceOpts, RowNormSpec, plan_gated_read_with_facts,
};

use crate::RewriteOptions;
use crate::hook_build::CompiledHook;
use crate::ir::{
    AttrVal, Dtype, Graph, GraphIndex, NodeId, Op, Replacement, SlotShape, ValueId,
};
use crate::product_fusion::{
    DenseMatmul, PrologueCapture, match_dense_matmul, match_plain_gemm_composite,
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

enum ConsumerKind {
    Matmul(DenseMatmul),
    GatedRead {
        up_val: ValueId,
        out_val: ValueId,
        ways: u32,
        run_cols: u32,
        accurate: bool,
        uses_pdl: bool,
        threads_per_block: u32,
        row_width_hint: u32,
        rows: u64,
        cols: u64,
    },
}

struct NormConsumer {
    node_id: NodeId,
    kind: ConsumerKind,
}

/// Splits eligible whole `rime.row_norm_fwd` composites whose `y` output is fully absorbed by
/// downstream GEMM / grouped-GEMM / `gated_read` consumers.
pub fn split_row_norms(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
    admit_single: &dyn Fn(&Replacement) -> bool,
    admit_group: &dyn Fn(&[Replacement], &Replacement) -> bool,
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
        let Some((dependents, norm_rep)) =
            try_split_row_norm(graph, index, target, options, admit_single, claimed, &norm)
        else {
            continue;
        };
        if !admit_group(&dependents, &norm_rep) {
            continue;
        }
        for &nid in &norm_rep.replaced_nodes {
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
) -> Option<(Vec<Replacement>, Replacement)> {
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
            if matches!(u.op, Op::Reshape | Op::Bitcast) && u.results.len() == 1 {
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
            Op::Composite { name, version: 1, attrs } if name == "rime.gated_read" => {
                match_forward_gated_read(graph, uid, attrs, consumed_val)?
            }
            _ => return None,
        };
        consumers.push(NormConsumer { node_id: uid, kind });
    }

    // 2. Classify `val_msq` (walking transparently through shape-preserving `Reshape`/`Bitcast`
    //    views): rewrite in-graph `rime.row_norm_bwd` users to `stat_is_inv = true` so `stats_only`
    //    emits `inv_rms` directly; if `val_msq` (or any view of it) escapes or has any other user,
    //    emit `msq` (`emit_msq = true`) and compute `rsqrt(msq)` in consumer prologues.
    let mut bwd_reps: Vec<Replacement> = Vec::new();
    let emit_msq = if index.is_graph_output(norm.val_msq) {
        true
    } else {
        let mut all_bwd = true;
        let mut msq_q: VecDeque<ValueId> = VecDeque::new();
        let mut msq_seen_views: HashSet<NodeId> = HashSet::new();
        let mut msq_seen_bwds: HashSet<NodeId> = HashSet::new();
        msq_q.push_back(norm.val_msq);
        while let Some(mv) = msq_q.pop_front() {
            for &uid in index.users_of(mv) {
                if claimed.contains(&uid) || view_set.contains(&uid) {
                    all_bwd = false;
                    break;
                }
                let u = graph.node(uid);
                if matches!(u.op, Op::Reshape | Op::Bitcast) && u.results.len() == 1 {
                    let res = u.results[0];
                    if index.is_graph_output(res) {
                        all_bwd = false;
                        break;
                    }
                    if msq_seen_views.insert(uid) {
                        msq_q.push_back(res);
                    }
                } else if msq_seen_bwds.insert(uid) {
                    if let Some(rep) = try_rewrite_bwd_stat_is_inv(graph, uid, mv) {
                        bwd_reps.push(rep);
                    } else {
                        all_bwd = false;
                        break;
                    }
                } else {
                    all_bwd = false;
                    break;
                }
            }
            if !all_bwd {
                break;
            }
        }
        if !all_bwd {
            bwd_reps.clear();
            true
        } else {
            false
        }
    };

    let source_val = norm.val_stream.unwrap_or(norm.x_val);
    let source_dtype = graph.value_shape(source_val).dtype;
    let out_dtype = graph.value_shape(norm.val_y).dtype;
    let out_hdt = wire_to_hook_dtype(out_dtype)?;
    let weight_hdt = match norm.weight_val {
        Some(wv) => Some(wire_to_hook_dtype(graph.value_shape(wv).dtype)?),
        None => None,
    };

    // 3. Price `row_norm_fwd(Plain)` vs `row_norm_fwd(StatsOnly)` with CM02 (`row_plan_seconds`)
    //    so each absorbed consumer receives its exact share of the eliminated Pass-2 + write(y)
    //    savings (plus avoiding the cold materialized `y` DRAM traffic when `row_plan_seconds`
    //    is unavailable).
    let y_bytes = graph.value_shape(norm.val_y).byte_size().unwrap_or(0);
    let norm_saved_s = estimate_row_norm_split_saved_seconds(graph, norm, target, options);
    let gemm_consumers = consumers
        .iter()
        .filter(|c| matches!(c.kind, ConsumerKind::Matmul(_)))
        .count();
    let share_saved_s = norm_saved_s / (gemm_consumers.max(1) as f64);
    let mut dependents: Vec<Replacement> = Vec::with_capacity(consumers.len() + bwd_reps.len());

    // Mark the norm + views + all other consumers as unavailable to `capture_prologue`/`capture_epilogue`
    // inside each consumer's `try_fuse_matmul_with_synthetic_a`.
    let mut local_claimed = claimed.clone();
    local_claimed.insert(norm.node_id);
    local_claimed.extend(&view_nodes);
    for c in &consumers {
        local_claimed.insert(c.node_id);
    }
    for b in &bwd_reps {
        local_claimed.extend(&b.replaced_nodes);
    }

    for consumer in &consumers {
        local_claimed.remove(&consumer.node_id);
        let rep = match &consumer.kind {
            ConsumerKind::Matmul(mm) => {
                let root_mma = source_dtype.to_stored_mma_dtype()?;
                let hook = build_norm_prologue_hook(
                    norm,
                    mm.m,
                    mm.k,
                    out_dtype,
                    out_hdt,
                    weight_hdt,
                    emit_msq,
                )?;
                let synth = PrologueCapture {
                    root_val: source_val,
                    root_stored: Stored::Elements(root_mma),
                    hook,
                    all_nodes: Vec::new(),
                };
                try_fuse_matmul_with_synthetic_a(
                    graph,
                    index,
                    target,
                    options,
                    admit_single,
                    &local_claimed,
                    consumer.node_id,
                    mm,
                    synth,
                    share_saved_s,
                )?
            }
            ConsumerKind::GatedRead {
                up_val,
                out_val,
                ways,
                run_cols,
                accurate,
                uses_pdl,
                threads_per_block,
                row_width_hint,
                rows,
                cols,
            } => {
                let wcols = cols.checked_mul(u64::from(*ways))?;
                let hook = build_norm_prologue_hook(
                    norm,
                    *rows,
                    wcols,
                    out_dtype,
                    out_hdt,
                    weight_hdt,
                    emit_msq,
                )?;
                let io_dt = wire_to_io_dtype(source_dtype)?;
                let up_dt = wire_to_io_dtype(graph.value_shape(*up_val).dtype)?;
                let out_io = wire_to_io_dtype(graph.value_shape(*out_val).dtype)?;
                let spec = GatedReadSpec {
                    target_sm: target.target_sm,
                    io_dtype: io_dt,
                    up_dtype: up_dt,
                    out_dtype: out_io,
                    ways: *ways,
                    run_cols: *run_cols,
                    backward: false,
                    has_other: false,
                    accurate: options.accurate || *accurate,
                    uses_pdl: *uses_pdl,
                    threads_per_block: *threads_per_block,
                    row_width_hint: if *row_width_hint > 0 {
                        *row_width_hint
                    } else {
                        u32::try_from(*cols).ok()?
                    },
                };
                plan_gated_read_with_facts(
                    spec,
                    GatedReadHooks {
                        streams_prologue: Some(&hook.program),
                        cotangent: None,
                    },
                    target,
                )
                .ok()?;
                let mut operands = vec![
                    SlotShape::bound(*up_val, graph.value_shape(*up_val).dtype, vec![*rows, wcols]),
                    SlotShape::bound(source_val, source_dtype, vec![*rows, wcols]),
                ];
                operands.extend(hook.sides.iter().cloned());
                let results = vec![SlotShape::bound(
                    *out_val,
                    graph.value_shape(*out_val).dtype,
                    vec![*rows, *cols],
                )];
                let mut attrs = vec![
                    ("ways".to_owned(), AttrVal::I64(i64::from(*ways))),
                    ("backward".to_owned(), AttrVal::Bool(false)),
                    ("streams_prologue".to_owned(), AttrVal::Str(hook.program.canonical())),
                    ("accurate".to_owned(), AttrVal::Bool(spec.accurate)),
                ];
                if *run_cols > 0 {
                    attrs.push(("run_cols".to_owned(), AttrVal::I64(i64::from(*run_cols))));
                }
                if *uses_pdl {
                    attrs.push(("uses_pdl".to_owned(), AttrVal::Bool(true)));
                }
                if *threads_per_block > 0 {
                    attrs.push((
                        "threads_per_block".to_owned(),
                        AttrVal::I64(i64::from(*threads_per_block)),
                    ));
                }
                if *row_width_hint > 0 {
                    attrs.push((
                        "row_width_hint".to_owned(),
                        AttrVal::I64(i64::from(*row_width_hint)),
                    ));
                }
                Replacement {
                    anchor: consumer.node_id,
                    replaced_nodes: vec![consumer.node_id],
                    composite_name: "rime.gated_read".to_owned(),
                    attrs,
                    operands,
                    results,
                    estimated_saved_seconds: share_saved_s,
                    model_flops: 0.0,
                    hardware_flops: 0.0,
                }
            }
        };
        local_claimed.extend(&rep.replaced_nodes);
        dependents.push(rep);
    }
    dependents.extend(bwd_reps);

    // 4. Build the `stats_only` `rime.row_norm_fwd` replacement (replacing `norm.node_id` plus
    //    all intermediate reshape/bitcast view nodes of `val_y`).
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
    norm_results.push(SlotShape::bound(norm.val_msq, Dtype::F32, vec![norm.norm_rows]));

    let mut norm_attrs = vec![
        ("kind".to_owned(), AttrVal::Str("rmsnorm".to_owned())),
        ("residual".to_owned(), AttrVal::Str(norm.residual.clone())),
        ("epilogue".to_owned(), AttrVal::Str("stats_only".to_owned())),
        ("has_weight".to_owned(), AttrVal::Bool(false)),
        ("eps".to_owned(), AttrVal::F64(norm.eps)),
        ("accurate".to_owned(), AttrVal::Bool(options.accurate || norm.accurate)),
    ];
    if emit_msq {
        norm_attrs.push(("emit_msq".to_owned(), AttrVal::Bool(true)));
    }
    if norm.inject_group_size != 1 {
        norm_attrs.push((
            "inject_group_size".to_owned(),
            AttrVal::I64(i64::from(norm.inject_group_size)),
        ));
    }
    if norm.uses_pdl {
        norm_attrs.push(("uses_pdl".to_owned(), AttrVal::Bool(true)));
    }
    if norm.threads_per_block > 0 {
        norm_attrs.push((
            "threads_per_block".to_owned(),
            AttrVal::I64(i64::from(norm.threads_per_block)),
        ));
    }
    if norm.row_width_hint > 0 {
        norm_attrs.push((
            "row_width_hint".to_owned(),
            AttrVal::I64(i64::from(norm.row_width_hint)),
        ));
    }

    let mut norm_replaced = Vec::with_capacity(1 + view_nodes.len());
    norm_replaced.push(norm.node_id);
    norm_replaced.extend(view_nodes);
    norm_replaced.sort_by_key(|nid| index.topo_pos.get(nid).copied().unwrap_or(usize::MAX));

    let norm_rep = Replacement {
        anchor: norm.node_id,
        replaced_nodes: norm_replaced,
        composite_name: "rime.row_norm_fwd".to_owned(),
        attrs: norm_attrs,
        operands: norm_operands,
        results: norm_results,
        estimated_saved_seconds: norm_saved_s.max(y_bytes as f64 / crate::dram_bytes_per_sec(target)),
        model_flops: 0.0,
        hardware_flops: 0.0,
    };

    Some((dependents, norm_rep))
}

fn match_forward_gated_read(
    graph: &Graph,
    node_id: NodeId,
    attrs: &[(String, AttrVal)],
    consumed_val: ValueId,
) -> Option<ConsumerKind> {
    let node = graph.node(node_id);
    if node.operands.len() != 2 || node.results.len() != 1 || node.operands[1] != consumed_val {
        return None;
    }
    let mut ways = 0u32;
    let mut backward = false;
    let mut run_cols = 0u32;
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
                if *v != AttrVal::Bool(false) {
                    return None;
                }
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
            "streams_prologue" | "hook" | "hook_outs" => return None,
            _ => return None,
        }
    }
    if backward || ways == 0 {
        return None;
    }
    let up_val = node.operands[0];
    let out_val = node.results[0];
    let up_shape = graph.value_shape(up_val);
    let out_shape = graph.value_shape(out_val);
    if up_shape.rank() < 2 || out_shape.rank() < 2 {
        return None;
    }
    let cols = *out_shape.dims.last()?;
    let rows = out_shape.dims[..out_shape.rank() - 1]
        .iter()
        .try_fold(1u64, |acc, &d| acc.checked_mul(d))?;
    let wcols = cols.checked_mul(u64::from(ways))?;
    if rows == 0 || cols == 0 || up_shape.num_elements() != rows.checked_mul(wcols) {
        return None;
    }
    Some(ConsumerKind::GatedRead {
        up_val,
        out_val,
        ways,
        run_cols,
        accurate,
        uses_pdl,
        threads_per_block,
        row_width_hint,
        rows,
        cols,
    })
}

fn try_rewrite_bwd_stat_is_inv(
    graph: &Graph,
    node_id: NodeId,
    val_msq: ValueId,
) -> Option<Replacement> {
    let node = graph.node(node_id);
    let Op::Composite { name, version: 1, attrs } = &node.op else {
        return None;
    };
    if name != "rime.row_norm_bwd" || node.operands.get(2) != Some(&val_msq) {
        return None;
    }
    if node.operands.iter().filter(|&&op| op == val_msq).count() != 1 {
        return None;
    }
    let mut is_rms = false;
    let mut epilogue_ok = true;
    let mut already_inv = false;
    let mut new_attrs = Vec::with_capacity(attrs.len() + 1);
    for (k, v) in attrs {
        match k.as_str() {
            "kind" => is_rms = matches!(v, AttrVal::Str(s) if s == "rmsnorm"),
            "epilogue" => epilogue_ok = matches!(v, AttrVal::Str(s) if s != "stats_only"),
            "stat_is_inv" => {
                already_inv = matches!(v, AttrVal::Bool(true));
                continue;
            }
            _ => {}
        }
        new_attrs.push((k.clone(), v.clone()));
    }
    if !is_rms || !epilogue_ok || already_inv {
        return None;
    }
    new_attrs.push(("stat_is_inv".to_owned(), AttrVal::Bool(true)));
    let operands = node
        .operands
        .iter()
        .map(|&v| {
            let sh = graph.value_shape(v);
            SlotShape::bound(v, sh.dtype, sh.dims.clone())
        })
        .collect();
    let results = node
        .results
        .iter()
        .map(|&v| {
            let sh = graph.value_shape(v);
            SlotShape::bound(v, sh.dtype, sh.dims.clone())
        })
        .collect();
    Some(Replacement {
        anchor: node_id,
        replaced_nodes: vec![node_id],
        composite_name: "rime.row_norm_bwd".to_owned(),
        attrs: new_attrs,
        operands,
        results,
        estimated_saved_seconds: 0.0,
        model_flops: 0.0,
        hardware_flops: 0.0,
    })
}

/// Builds the exact 1-lane element `hooks::Program` matching `norm.rs::emit_fwd_norm_elem` over
/// consumer grid `[cons_rows, cons_cols]` (supporting both 1:1 and grouped-stream column folding).
fn build_norm_prologue_hook(
    norm: &SplittableRowNorm,
    cons_rows: u64,
    cons_cols: u64,
    out_dtype: Dtype,
    out_hdt: HookDtype,
    weight_hdt: Option<HookDtype>,
    emit_msq: bool,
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
    let inv = if emit_msq { b.unary(Unary::Rsqrt, stat).ok()? } else { stat };
    let mult = if norm.inverse_rounded { b.round(out_hdt, inv).ok()? } else { inv };

    let mut sides = vec![SlotShape::bound(norm.val_msq, Dtype::F32, stat_dims)];
    let y = if let (Some(wv), Some(w_hdt), Some((w_idx, w_dims))) =
        (norm.weight_val, weight_hdt, weight_spec)
    {
        let w0 = b.side(w_hdt, w_idx).ok()?;
        sides.push(SlotShape::bound(wv, hook_to_wire_dtype(w_hdt), w_dims));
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

/// Quotes the CM02 time saved by replacing `rime.row_norm_fwd(Plain)` with `StatsOnly`,
/// plus the avoided cold DRAM write+read traffic of the eliminated `y` activation buffer.
fn estimate_row_norm_split_saved_seconds(
    graph: &Graph,
    norm: &SplittableRowNorm,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
) -> f64 {
    let y_bytes = graph.value_shape(norm.val_y).byte_size().unwrap_or(0) as f64;
    let bw = crate::dram_bytes_per_sec(target);
    let fallback = (2.0 * y_bytes) / bw;
    let (Ok(rows), Ok(cols)) = (u32::try_from(norm.norm_rows), u32::try_from(norm.norm_cols)) else {
        return fallback;
    };
    let Some(io_dtype) = wire_to_io_dtype(graph.value_shape(norm.x_val).dtype) else {
        return fallback;
    };
    let residual = match norm.residual.as_str() {
        "none" => ResidualMode::None,
        "add" | "stream" => ResidualMode::Add,
        "injected" => ResidualMode::Injected,
        _ => return fallback,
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
    let stats_spec = RowNormSpec {
        epilogue: RowNormEpilogue::StatsOnly,
        has_weight: false,
        weight_offset: false,
        after_cast: false,
        inverse_rounded: false,
        weight_first: false,
        weight_period: 1,
        ..plain_spec
    };
    let out_dt = wire_to_io_dtype(graph.value_shape(norm.val_y).dtype).filter(|&d| d != io_dtype);
    let w_dt = norm
        .weight_val
        .and_then(|v| wire_to_io_dtype(graph.value_shape(v).dtype))
        .filter(|&d| d != io_dtype);
    let br_dt = norm
        .branch_val
        .and_then(|v| wire_to_io_dtype(graph.value_shape(v).dtype))
        .filter(|&d| d != io_dtype);
    let plain_opts = RowNormPriceOpts {
        out_dtype: out_dt,
        weight_dtype: w_dt,
        branch_dtype: br_dt,
        ..Default::default()
    };
    let stats_opts = RowNormPriceOpts {
        branch_dtype: br_dt,
        ..Default::default()
    };
    let plain_s = row_plan_seconds(
        RowPriceSpec::RowNorm { spec: plain_spec, backward: false, fixed_ctas: None, opts: plain_opts },
        rows,
        cols,
        &target,
    );
    let stats_s = row_plan_seconds(
        RowPriceSpec::RowNorm { spec: stats_spec, backward: false, fixed_ctas: None, opts: stats_opts },
        rows,
        cols,
        &target,
    );
    match (plain_s, stats_s) {
        // CM02 norm delta covers Pass-2 + write(y); add `y_bytes / bw` for eliminating the
        // separate materialized activation tensor footprint in L2/DRAM.
        (Ok(p), Ok(s)) => (p - s).max(0.0) + (y_bytes / bw),
        _ => fallback,
    }
}

const fn wire_to_hook_dtype(dt: Dtype) -> Option<HookDtype> {
    match dt {
        Dtype::F32 => Some(HookDtype::F32),
        Dtype::Bf16 => Some(HookDtype::Bf16),
        Dtype::F16 => Some(HookDtype::F16),
        Dtype::F8E4M3Fn => Some(HookDtype::F8E4M3),
        Dtype::F8E5M2 => Some(HookDtype::F8E5M2),
        _ => None,
    }
}

const fn hook_to_wire_dtype(dt: HookDtype) -> Dtype {
    match dt {
        HookDtype::F32 => Dtype::F32,
        HookDtype::Bf16 => Dtype::Bf16,
        HookDtype::F16 => Dtype::F16,
        HookDtype::F8E4M3 => Dtype::F8E4M3Fn,
        HookDtype::F8E5M2 => Dtype::F8E5M2,
        HookDtype::F8E8M0 => Dtype::F8E8M0Fnu,
        HookDtype::Pred => Dtype::Pred,
        HookDtype::U8 => Dtype::U8,
        HookDtype::U32 => Dtype::U32,
    }
}

const fn wire_to_io_dtype(dt: Dtype) -> Option<ReductionIoDType> {
    match dt {
        Dtype::Bf16 => Some(ReductionIoDType::Bf16),
        Dtype::F16 => Some(ReductionIoDType::F16),
        Dtype::F32 => Some(ReductionIoDType::F32),
        _ => None,
    }
}
