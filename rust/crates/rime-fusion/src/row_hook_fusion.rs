//! Post-op hook, residual, prologue, and write-statistics fusion for Stage 4 `rows` composites:
//! - `rime.row_norm_bwd` (`dx`) cotangent hooks (`hook=`),
//! - `rime.mhc_collapsed_norm` (`backward=true`, `dstreams`) parted cotangent hooks (`hook=`, `hook_outs=`),
//! - `rime.gated_read` (`backward=true`, native vectorized `has_other=true` fast path on `run_cols=0`
//!   plus parted `hook=` / `hook_outs=`; `backward=false`, `streams_prologue=`),
//! - `rime.row_norm_fwd` (`y`) and `rime.mhc_collapsed_norm` (`backward=false`, `y`) post-norm
//!   epilogue hooks (`hook=` / `epilogue_hook=`, preserving source rounding sites),
//! - `rime.mhc_stream_mix` (`backward=false`, `out`) + next-site sum-of-squares (`emit_squares=true`),
//! - `rime.gather_row` (`kind="gather_sum"`) trailing narrow `output_dtype` & residual `has_initial=true`,
//! - `rime.chunked_prefix_scan` (3D channel scans) `input_scale`, `has_addend=true`, `has_zero_mask=true`.

use std::collections::{HashMap, HashSet};

use rime_ptx::codegen::cost::{RowPriceSpec, gated_read_price_opts, resolve_row_plan_seconds};
use rime_ptx::codegen::hooks::Program as HookProgram;
use rime_ptx::codegen::legalize::NvidiaTargetFacts;
use rime_ptx::codegen::reduction::ReductionIoDType;
use rime_ptx::codegen::rows::hooked::validate_row_program;
use rime_ptx::codegen::rows::scan::{ScanTerms, plan_channel_scan_with_terms};
use rime_ptx::codegen::rows::{
    ChunkedPrefixScanSpec, CollapsedHookOut, CollapsedHooks, GatherRowKind, GatherRowSpec,
    GatedReadHooks, GatedReadSpec, MhcCollapsedNormSpec, MhcCollapsedOptions, MhcStreamMixOptions,
    MhcStreamMixSpec, PrefixScanOp, SinkhornOptions, SinkhornSpec, StreamMixKind,
    plan_gather_row_with_facts, plan_gated_read_with_facts, plan_mhc_collapsed_norm_with_options,
    plan_mhc_stream_mix_with_options, plan_sinkhorn_with_options,
};
use rime_ptx::codegen::tma::KernelParamBinding;

use crate::RewriteOptions;
use crate::hook_build::{
    TileGrid, capture_private_parted_formed, capture_private_row_prologue,
    collect_forward_elementwise_region, collect_forward_elementwise_region_matching,
    compile_hook_subgraph, compile_parted_hook_subgraph, is_pure_view_node, is_region_cycle_free,
    severed_side_materialization_cost,
};
use crate::ir::{
    AttrVal, BinaryOp, CompareOp, Dtype, Graph, GraphIndex, NodeId, Op, ReduceKind, Replacement,
    RowLaunchAttrs, SlotShape, ValueId, has_duplicate_attrs, set_attr, validate_abi_slots,
    validate_abi_slots_with_scalars,
};

#[derive(Clone, Copy)]
struct RowHookCtx<'a> {
    graph: &'a Graph,
    index: &'a GraphIndex,
    target: NvidiaTargetFacts,
    options: &'a RewriteOptions,
    claimed: &'a HashSet<NodeId>,
}

/// Strictly parses an optional typed attribute, returning `None` if `key` is present with a
/// mismatched value type or duplicated (preserving invalid attributes for Stage 4 contract validation).
fn opt_attr<'a, T>(
    attrs: &'a [(String, AttrVal)],
    key: &str,
    default: T,
    parse: impl Fn(&'a AttrVal) -> Option<T>,
) -> Option<T> {
    let mut out = default;
    let mut seen = false;
    for (k, v) in attrs {
        if k == key {
            if seen {
                return None;
            }
            out = parse(v)?;
            seen = true;
        }
    }
    Some(out)
}

fn opt_attr_bool(attrs: &[(String, AttrVal)], key: &str, default: bool) -> Option<bool> {
    opt_attr(attrs, key, default, |v| match v { AttrVal::Bool(b) => Some(*b), _ => None })
}

fn opt_attr_str<'a>(attrs: &'a [(String, AttrVal)], key: &str, default: &'a str) -> Option<&'a str> {
    opt_attr(attrs, key, default, |v| match v { AttrVal::Str(s) => Some(s.as_str()), _ => None })
}

/// Matched pre-norm residual add `sum = x + branch` (either direct IO-dtype `Add` or narrowed
/// `Convert(io_dtype, Add(widen(x), widen(branch)))`) feeding `rime.row_norm_fwd(residual="none")`
/// through zero or more dtype-preserving `Reshape`/`Bitcast` views.
pub(crate) struct UpstreamResidualAdd {
    pub(crate) x_val: ValueId,
    pub(crate) branch_val: ValueId,
    pub(crate) sum_val: ValueId,
    pub(crate) sum_escapes: bool,
    pub(crate) replaced_nodes: Vec<NodeId>,
    pub(crate) sum_bytes: u64,
    pub(crate) severed_bytes: u64,
    pub(crate) severed_cnt: usize,
}

/// Matches an upstream residual `Add` feeding `norm_id`'s operand 0 (`norm_x`, logical `[rows, cols]`)
/// whose arithmetic is bit-identical to `rows/norm.rs`'s `ResidualMode::Add`
/// (`round_to_io(f32(x) + f32(branch))`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn match_upstream_residual_add(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    norm_id: NodeId,
    norm_x: ValueId,
    rows: u64,
    cols: u64,
    other_norm_operands: &[ValueId],
    extra_region_nodes: &[NodeId],
) -> Option<UpstreamResidualAdd> {
    if rows == 0 || cols == 0 {
        return None;
    }
    let total_elems = rows.checked_mul(cols)?;
    let norm_x_sh = graph.value_shape(norm_x);
    let io_dt = norm_x_sh.dtype;
    io_dt.to_row_io_dtype()?;
    if norm_x_sh.num_elements() != Some(total_elems) {
        return None;
    }

    // Walk backward across zero or more dtype-preserving `Reshape`/`Bitcast` bridges from `norm_x`
    // to the candidate `Add` (or narrowed F32 `Add`) output `sum_val`.
    let mut bridge_nodes: Vec<NodeId> = Vec::new();
    let mut seen_vals: HashSet<ValueId> = HashSet::from([norm_x]);
    let mut cur = norm_x;
    loop {
        let (pid, _) = index.producer_of(cur)?;
        if claimed.contains(&pid) || pid == norm_id {
            return None;
        }
        let pnode = graph.node(pid);
        match &pnode.op {
            Op::Reshape | Op::Bitcast if pnode.operands.len() == 1 && pnode.results.len() == 1 => {
                let src = pnode.operands[0];
                let src_sh = graph.value_shape(src);
                if src_sh.dtype != io_dt
                    || src_sh.num_elements() != Some(total_elems)
                    || !seen_vals.insert(src)
                {
                    return None;
                }
                bridge_nodes.push(pid);
                cur = src;
            }
            _ => break,
        }
    }

    let sum_val = cur;
    let sum_sh = graph.value_shape(sum_val);
    let (sum_id, _) = index.producer_of(sum_val)?;
    if claimed.contains(&sum_id) || sum_id == norm_id {
        return None;
    }
    let sum_node = graph.node(sum_id);

    let (x_val, branch_val, mut core_nodes, widen_candidates): (
        ValueId,
        ValueId,
        Vec<NodeId>,
        [Option<NodeId>; 2],
    ) = match &sum_node.op {
        Op::Binary(BinaryOp::Add) if sum_node.operands.len() == 2 && sum_node.results.len() == 1 => {
            let lhs = sum_node.operands[0];
            let rhs = sum_node.operands[1];
            let lhs_sh = graph.value_shape(lhs);
            let rhs_sh = graph.value_shape(rhs);
            if lhs_sh.dtype != io_dt
                || rhs_sh.dtype != io_dt
                || lhs_sh.dims != sum_sh.dims
                || rhs_sh.dims != sum_sh.dims
            {
                return None;
            }
            (lhs, rhs, vec![sum_id], [None, None])
        }
        Op::Convert
            if sum_node.operands.len() == 1
                && sum_node.results.len() == 1
                && matches!(io_dt, Dtype::Bf16 | Dtype::F16) =>
        {
            let f32_add_val = sum_node.operands[0];
            if graph.value_shape(f32_add_val).dtype != Dtype::F32 {
                return None;
            }
            let (add_id, _) = index.producer_of(f32_add_val)?;
            if claimed.contains(&add_id) || add_id == norm_id || add_id == sum_id {
                return None;
            }
            let add_node = graph.node(add_id);
            if !matches!(add_node.op, Op::Binary(BinaryOp::Add))
                || add_node.operands.len() != 2
                || add_node.results.len() != 1
            {
                return None;
            }
            let add_only: HashSet<NodeId> = [add_id, sum_id].into_iter().collect();
            if index.escapes(f32_add_val, &add_only) {
                return None;
            }
            let unwrap_widen = |op_v: ValueId| -> (ValueId, Option<NodeId>) {
                if let Some((wid, _)) = index.producer_of(op_v)
                    && !claimed.contains(&wid)
                    && wid != norm_id
                    && wid != sum_id
                    && wid != add_id
                    && matches!(graph.node(wid).op, Op::Convert)
                    && graph.node(wid).operands.len() == 1
                {
                    let src = graph.node(wid).operands[0];
                    if matches!(graph.value_shape(src).dtype, Dtype::Bf16 | Dtype::F16) {
                        return (src, Some(wid));
                    }
                }
                (op_v, None)
            };
            let (raw0, wid0) = unwrap_widen(add_node.operands[0]);
            let (raw1, wid1) = unwrap_widen(add_node.operands[1]);
            let sh0 = graph.value_shape(raw0);
            let sh1 = graph.value_shape(raw1);
            sh0.dtype.to_row_io_dtype()?;
            sh1.dtype.to_row_io_dtype()?;
            if sh0.dims != sum_sh.dims || sh1.dims != sum_sh.dims {
                return None;
            }
            let (xv, bv) = if sh0.dtype == io_dt {
                (raw0, raw1)
            } else if sh1.dtype == io_dt {
                (raw1, raw0)
            } else {
                return None;
            };
            (xv, bv, vec![add_id, sum_id], [wid0, wid1])
        }
        _ => return None,
    };

    // Absorb private widening converts whose results feed only the replaced region.
    let mut region_set: HashSet<NodeId> = HashSet::with_capacity(core_nodes.len() + bridge_nodes.len() + 4);
    region_set.insert(norm_id);
    region_set.extend(extra_region_nodes.iter().copied());
    region_set.extend(core_nodes.iter().copied());
    for wid in widen_candidates.into_iter().flatten() {
        if region_set.contains(&wid) {
            continue;
        }
        let wres = graph.node(wid).results[0];
        if !index.escapes(wres, &region_set) {
            region_set.insert(wid);
            core_nodes.push(wid);
        }
    }

    // Absorb private Reshape/Bitcast bridges walking from `norm_id` back toward `sum_val`.
    let mut replaced_nodes = core_nodes;
    for &bid in &bridge_nodes {
        let bres = graph.node(bid).results[0];
        if !index.escapes(bres, &region_set) {
            region_set.insert(bid);
            replaced_nodes.push(bid);
        }
    }
    replaced_nodes.sort_by_key(|nid| index.topo_pos.get(nid).copied().unwrap_or(usize::MAX));
    replaced_nodes.dedup();

    // Verify no operand of the fused norm (including `x_val`, `branch_val`, weight, bias, gate, or
    // epilogue sides) transitively depends on any replaced add/bridge node.
    let mut operand_producers: HashSet<NodeId> = HashSet::new();
    for &op_v in [x_val, branch_val].iter().chain(other_norm_operands.iter()) {
        if let Some((pid, _)) = index.producer_of(op_v) {
            if region_set.contains(&pid) {
                return None;
            }
            operand_producers.insert(pid);
        }
    }
    if !operand_producers.is_empty() && index.reaches_any(graph, &replaced_nodes, &operand_producers) {
        return None;
    }

    let sum_escapes = index.escapes(sum_val, &region_set);
    let sum_bytes = sum_sh.byte_size().unwrap_or(0);
    let side_slots = [
        SlotShape::bound(x_val, graph.value_shape(x_val).dtype, vec![rows, cols]),
        SlotShape::bound(branch_val, graph.value_shape(branch_val).dtype, vec![rows, cols]),
    ];
    let mut seen_severed = HashSet::new();
    let mut only_region_memo = std::collections::HashMap::new();
    let (severed_bytes, severed_cnt) = severed_side_materialization_cost(
        graph,
        index,
        &side_slots,
        &region_set,
        &mut seen_severed,
        &mut only_region_memo,
    );

    Some(UpstreamResidualAdd {
        x_val,
        branch_val,
        sum_val,
        sum_escapes,
        replaced_nodes,
        sum_bytes,
        severed_bytes,
        severed_cnt,
    })
}

/// Absorbs fusible elementwise consumers and next-site sum-of-squares reductions into Stage 4
/// `rows` composites.
pub fn fuse_row_hooks(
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
        let Some(&primary_val) = node.results.first() else {
            continue;
        };
        let ctx = RowHookCtx { graph, index, target, options, claimed };
        let rep = match name.as_str() {
            "rime.row_norm_bwd" => {
                if attrs.iter().any(|(k, v)| {
                    k == "hook" || matches!((k.as_str(), v), ("omit_dx", AttrVal::Bool(true)))
                }) {
                    None
                } else {
                    TileGrid::from_shape(graph.value_shape(primary_val)).and_then(|grid| {
                        try_hook_row_norm_bwd(ctx, node.id, attrs, primary_val, &grid)
                    })
                }
            }
            "rime.row_norm_fwd" => try_fuse_row_norm_fwd(ctx, node.id, attrs),
            "rime.mhc_collapsed_norm" => {
                // Candidates are checked against `admit` inside `try_fuse_mhc_collapsed_norm` so
                // single-arm fallbacks run if the outer admission rejects a combined fusion.
                if let Some(rep) = try_fuse_mhc_collapsed_norm(ctx, node.id, attrs, admit) {
                    for &nid in &rep.replaced_nodes {
                        claimed.insert(nid);
                    }
                    out.push(rep);
                }
                continue;
            }
            "rime.gated_read" => try_fuse_gated_read(ctx, node.id, attrs),
            "rime.mhc_stream_mix" => {
                TileGrid::from_shape(graph.value_shape(primary_val)).and_then(|grid| {
                    try_fuse_mhc_stream_mix(ctx, node.id, attrs, primary_val, &grid)
                })
            }
            "rime.sinkhorn" => try_fuse_sinkhorn(ctx, node.id, attrs),
            "rime.gather_row" => try_fuse_gather_row(ctx, node.id, attrs),
            "rime.chunked_prefix_scan" => try_fuse_chunked_prefix_scan(ctx, node.id, attrs),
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

/// Strictly parsed attributes of a `rime.gated_read` composite, shared between `row_hook_fusion`
/// and `rms_split_fusion` so duplicate or invalid attributes never get silently rewritten.
pub(crate) struct ParsedGatedReadAttrs {
    pub(crate) ways: u32,
    pub(crate) backward: bool,
    pub(crate) run_cols: u32,
    pub(crate) has_other: bool,
    pub(crate) streams_prologue: Option<HookProgram>,
    pub(crate) cotangent: Option<(HookProgram, Vec<CollapsedHookOut>)>,
    pub(crate) accurate: bool,
    pub(crate) uses_pdl: bool,
    pub(crate) threads_per_block: u32,
    pub(crate) row_width_hint: u32,
}

impl ParsedGatedReadAttrs {
    fn build_spec(
        &self,
        target: NvidiaTargetFacts,
        dtypes: (ReductionIoDType, ReductionIoDType, ReductionIoDType),
        cols: u32,
        has_other: bool,
        accurate: bool,
    ) -> GatedReadSpec {
        GatedReadSpec {
            target_sm: target.target_sm,
            io_dtype: dtypes.0,
            up_dtype: dtypes.1,
            out_dtype: dtypes.2,
            ways: self.ways,
            run_cols: self.run_cols,
            backward: self.backward,
            has_other,
            accurate,
            uses_pdl: self.uses_pdl,
            threads_per_block: self.threads_per_block,
            row_width_hint: if self.row_width_hint > 0 { self.row_width_hint } else { cols },
        }
    }
}

fn severed_cost_for_nodes(
    graph: &Graph,
    index: &GraphIndex,
    sides: &[SlotShape],
    replaced_nodes: &[NodeId],
) -> (u64, usize) {
    let region_set: HashSet<NodeId> = replaced_nodes.iter().copied().collect();
    let mut seen = HashSet::new();
    let mut memo = HashMap::new();
    severed_side_materialization_cost(graph, index, sides, &region_set, &mut seen, &mut memo)
}

fn validate_bare_gated_read(
    graph: &Graph,
    node: &crate::ir::Node,
    target: NvidiaTargetFacts,
    parsed: &ParsedGatedReadAttrs,
    dtypes: (Dtype, Dtype, Dtype),
    cols: u32,
) -> Option<(GatedReadSpec, Vec<SlotShape>, Vec<SlotShape>)> {
    let bare_spec = parsed.build_spec(
        target,
        (dtypes.0.to_row_io_dtype()?, dtypes.1.to_row_io_dtype()?, dtypes.2.to_row_io_dtype()?),
        cols,
        parsed.has_other,
        parsed.accurate,
    );
    let bare_hooks =
        GatedReadHooks { streams_prologue: parsed.streams_prologue.as_ref(), cotangent: None };
    let bare_plan = plan_gated_read_with_facts(bare_spec, bare_hooks, target).ok()?;
    let orig_ops = graph.bound_slots(&node.operands);
    let orig_rets = graph.bound_slots(&node.results);
    validate_abi_slots(&bare_plan.formal_abi, &orig_ops, &orig_rets, target)
        .then_some((bare_spec, orig_ops, orig_rets))
}

#[allow(clippy::too_many_arguments)]
fn gated_read_cost_delta(
    bare_spec: GatedReadSpec,
    fused_spec: GatedReadSpec,
    fused_hooks: GatedReadHooks<'_>,
    ways: u32,
    rows: u32,
    cols: u32,
    target: NvidiaTargetFacts,
) -> Option<f64> {
    let (_, bare_s) = resolve_row_plan_seconds(
        RowPriceSpec::GatedRead(bare_spec, gated_read_price_opts(GatedReadHooks::default(), ways, rows, cols)),
        rows, cols, &target,
    ).ok()?;
    let (_, fused_s) = resolve_row_plan_seconds(
        RowPriceSpec::GatedRead(fused_spec, gated_read_price_opts(fused_hooks, ways, rows, cols)),
        rows, cols, &target,
    ).ok()?;
    Some(fused_s - bare_s)
}

pub(crate) fn parse_gated_read_attrs(
    attrs: &[(String, AttrVal)],
    allow_streams_prologue: bool,
) -> Option<ParsedGatedReadAttrs> {
    if has_duplicate_attrs(attrs) {
        return None;
    }
    let mut ways = 0u32;
    let mut backward: Option<bool> = None;
    let mut run_cols = 0u32;
    let mut has_other = false;
    let mut streams_prologue: Option<HookProgram> = None;
    let mut hook_text: Option<&str> = None;
    let mut hook_outs_text: Option<&str> = None;
    let mut launch = RowLaunchAttrs::default();
    for (k, v) in attrs {
        match k.as_str() {
            "ways" => {
                let AttrVal::I64(x) = v else { return None };
                ways = u32::try_from(*x).ok()?;
            }
            "backward" => {
                let AttrVal::Bool(b) = v else { return None };
                backward = Some(*b);
            }
            "run_cols" => {
                let AttrVal::I64(x) = v else { return None };
                run_cols = u32::try_from(*x).ok()?;
            }
            "has_other" => {
                let AttrVal::Bool(b) = v else { return None };
                has_other = *b;
            }
            "hook" => {
                let AttrVal::Str(s) = v else { return None };
                hook_text = Some(s.as_str());
            }
            "hook_outs" => {
                let AttrVal::Str(s) = v else { return None };
                hook_outs_text = Some(s.as_str());
            }
            "streams_prologue" => {
                if !allow_streams_prologue {
                    return None;
                }
                let AttrVal::Str(s) = v else { return None };
                streams_prologue = Some(HookProgram::parse(s).ok()?);
            }
            other => {
                if !launch.parse_attr(other, v, true, true)? {
                    return None;
                }
            }
        }
    }
    let backward = backward?;
    if ways == 0 || (has_other && !backward) {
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
    Some(ParsedGatedReadAttrs {
        ways,
        backward,
        run_cols,
        has_other,
        streams_prologue,
        cotangent,
        accurate: launch.accurate,
        uses_pdl: launch.uses_pdl,
        threads_per_block: launch.threads_per_block,
        row_width_hint: launch.row_width_hint,
    })
}

/// Walks forward from `seed_val` across zero or more private dtype-preserving `Reshape`/`Bitcast`
/// views (preserving `expected_dt` and `expected_numel`) to its sole non-view unclaimed user.
fn walk_private_views_forward(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    anchor_id: NodeId,
    seed_val: ValueId,
    expected_dt: Dtype,
    expected_numel: u64,
) -> Option<(ValueId, NodeId, Vec<NodeId>)> {
    let mut views = Vec::new();
    let mut seen: HashSet<NodeId> = HashSet::from([anchor_id]);
    let mut cur = seed_val;
    loop {
        if index.is_graph_output(cur) {
            return None;
        }
        let &[uid] = index.users_of(cur) else { return None };
        if claimed.contains(&uid) || !seen.insert(uid) {
            return None;
        }
        let unode = graph.node(uid);
        match &unode.op {
            Op::Reshape | Op::Bitcast if unode.operands.len() == 1 && unode.results.len() == 1 => {
                let res = unode.results[0];
                let rsh = graph.value_shape(res);
                if rsh.dtype != expected_dt || rsh.num_elements() != Some(expected_numel) {
                    return None;
                }
                views.push(uid);
                cur = res;
            }
            _ => return Some((cur, uid, views)),
        }
    }
}

/// Whether `start_val` feeds privately (across optional dtype-preserving views) into a single
/// unclaimed materialized elementwise op that a parted row hook could extend further.
fn has_private_materialized_consumer(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    anchor_id: NodeId,
    start_val: ValueId,
) -> bool {
    let sh = graph.value_shape(start_val);
    let Some(numel) = sh.num_elements() else { return false };
    let Some((_, uid, _)) =
        walk_private_views_forward(graph, index, claimed, anchor_id, start_val, sh.dtype, numel)
    else {
        return false;
    };
    let unode = graph.node(uid);
    unode.op.is_elementwise() && !is_pure_view_node(graph, uid)
}

fn try_fuse_gated_read(
    ctx: RowHookCtx<'_>,
    anchor_id: NodeId,
    orig_attrs: &[(String, AttrVal)],
) -> Option<Replacement> {
    let parsed = parse_gated_read_attrs(orig_attrs, true)?;
    if parsed.backward {
        if parsed.cotangent.is_some() {
            return None;
        }
        try_fuse_gated_read_bwd_other(ctx, anchor_id, orig_attrs, &parsed)
            .or_else(|| try_hook_gated_read_bwd(ctx, anchor_id, orig_attrs, &parsed))
    } else {
        try_fuse_gated_read_fwd_prologue(ctx, anchor_id, orig_attrs, &parsed)
    }
}

/// Fast path for contiguous (`run_cols=0`) `rime.gated_read(backward=true, has_other=false)`
/// followed privately by a single same-dtype `d_streams + other`: uses native `has_other=true`
/// instead of scalarized `hook=`, preserving exact rounding and 128-bit `v4.b32` vectorization.
fn try_fuse_gated_read_bwd_other(
    ctx: RowHookCtx<'_>,
    anchor_id: NodeId,
    orig_attrs: &[(String, AttrVal)],
    parsed: &ParsedGatedReadAttrs,
) -> Option<Replacement> {
    let RowHookCtx { graph, index, target, options, claimed } = ctx;
    if parsed.run_cols != 0 || parsed.has_other || parsed.streams_prologue.is_some() {
        return None;
    }
    let node = graph.node(anchor_id);
    if node.operands.len() != 3 || node.results.len() != 2 {
        return None;
    }
    let up_sh = graph.value_shape(node.operands[0]);
    let st_sh = graph.value_shape(node.operands[1]);
    let dr_sh = graph.value_shape(node.operands[2]);
    let ds_val = node.results[1];
    let ds_sh = graph.value_shape(ds_val);
    if up_sh.rank() != 2 || st_sh.rank() != 2 || dr_sh.rank() != 2 || ds_sh.rank() != 2 {
        return None;
    }
    let rows = u32::try_from(dr_sh.dims[0]).ok().filter(|&v| v > 0)?;
    let cols = u32::try_from(dr_sh.dims[1]).ok().filter(|&v| v > 0)?;
    let io_dt = st_sh.dtype;
    let (bare_spec, orig_ops, orig_rets) = validate_bare_gated_read(
        graph, node, target, parsed, (io_dt, up_sh.dtype, dr_sh.dtype), cols,
    )?;

    let expected_numel = ds_sh.num_elements()?;
    let (cur_ds, add_id, views) =
        walk_private_views_forward(graph, index, claimed, anchor_id, ds_val, io_dt, expected_numel)?;
    let add_node = graph.node(add_id);
    if !matches!(add_node.op, Op::Binary(BinaryOp::Add))
        || add_node.operands.len() != 2
        || add_node.results.len() != 1
    {
        return None;
    }
    let sum_val = add_node.results[0];
    let other_val = if add_node.operands[0] == cur_ds {
        add_node.operands[1]
    } else if add_node.operands[1] == cur_ds {
        add_node.operands[0]
    } else {
        return None;
    };
    let other_sh = graph.value_shape(other_val);
    let sum_sh = graph.value_shape(sum_val);
    if other_sh.dtype != io_dt
        || sum_sh.dtype != io_dt
        || other_sh.num_elements() != Some(expected_numel)
        || sum_sh.num_elements() != Some(expected_numel)
    {
        return None;
    }
    if has_private_materialized_consumer(graph, index, claimed, add_id, sum_val) {
        return None;
    }

    let mut replaced_nodes = Vec::with_capacity(views.len() + 2);
    replaced_nodes.push(anchor_id);
    replaced_nodes.extend(views);
    replaced_nodes.push(add_id);
    replaced_nodes.sort_by_key(|nid| index.topo_pos.get(nid).copied().unwrap_or(usize::MAX));

    let mut operands = orig_ops;
    operands.push(SlotShape::bound(other_val, io_dt, ds_sh.dims.clone()));
    let mut results = orig_rets;
    results[1] = SlotShape::bound(sum_val, io_dt, ds_sh.dims.clone());
    if !is_region_cycle_free(graph, index, &replaced_nodes, operands.iter().filter_map(|s| s.value)) {
        return None;
    }

    let fused_spec = GatedReadSpec {
        has_other: true,
        accurate: options.accurate || parsed.accurate,
        ..bare_spec
    };
    let fused_plan = plan_gated_read_with_facts(fused_spec, GatedReadHooks::default(), target).ok()?;
    if !validate_abi_slots(&fused_plan.formal_abi, &operands, &results, target) {
        return None;
    }

    let mut saved_seconds = 0.0;
    if options.use_cost_gate {
        let delta_s = gated_read_cost_delta(
            bare_spec, fused_spec, GatedReadHooks::default(), parsed.ways, rows, cols, target,
        )?;
        let (sev_bytes, sev_cnt) = severed_cost_for_nodes(graph, index, &operands[3..], &replaced_nodes);
        let ds_bytes = ds_sh.byte_size().unwrap_or(0);
        let bw = crate::dram_bytes_per_sec(target);
        let launch_s = if sev_cnt == 0 { crate::kernel_launch_seconds(target) } else { 0.0 };
        let unfused_add_s = launch_s + (ds_bytes.saturating_mul(3) as f64 - sev_bytes as f64) / bw;
        saved_seconds = unfused_add_s - delta_s;
        if saved_seconds <= 0.0 {
            return None;
        }
    }

    let mut attrs = orig_attrs.to_vec();
    set_attr(&mut attrs, "has_other", AttrVal::Bool(true));
    if options.accurate {
        set_attr(&mut attrs, "accurate", AttrVal::Bool(true));
    }
    Some(Replacement::new(
        anchor_id, replaced_nodes, "rime.gated_read", attrs, operands, results, saved_seconds,
    ))
}

/// Absorbs a private upstream elementwise/cast/add prologue on `streams` (`operands[1]`) into
/// `rime.gated_read(backward=false, streams_prologue=...)`, priced with CM02 against the
/// vectorized hookless kernel.
fn try_fuse_gated_read_fwd_prologue(
    ctx: RowHookCtx<'_>,
    anchor_id: NodeId,
    orig_attrs: &[(String, AttrVal)],
    parsed: &ParsedGatedReadAttrs,
) -> Option<Replacement> {
    let RowHookCtx { graph, index, target, options, claimed } = ctx;
    if parsed.streams_prologue.is_some() || parsed.has_other {
        return None;
    }
    let node = graph.node(anchor_id);
    if node.operands.len() != 2 || node.results.len() != 1 {
        return None;
    }
    let up_sh = graph.value_shape(node.operands[0]);
    let st_val = node.operands[1];
    let st_sh = graph.value_shape(st_val);
    let out_sh = graph.value_shape(node.results[0]);
    if up_sh.rank() != 2 || st_sh.rank() != 2 || out_sh.rank() != 2 {
        return None;
    }
    let rows = u32::try_from(out_sh.dims[0]).ok().filter(|&v| v > 0)?;
    let cols = u32::try_from(out_sh.dims[1]).ok().filter(|&v| v > 0)?;
    let (bare_spec, orig_ops, orig_rets) = validate_bare_gated_read(
        graph, node, target, parsed, (st_sh.dtype, up_sh.dtype, out_sh.dtype), cols,
    )?;

    let streams_grid = TileGrid::from_shape(st_sh)?;
    let pro = capture_private_row_prologue(
        graph, index, target, claimed, anchor_id, st_val, &streams_grid, &[node.operands[0]],
    )?;
    let root_sh = graph.value_shape(pro.root_val);
    let fused_spec = GatedReadSpec {
        io_dtype: root_sh.dtype.to_row_io_dtype()?,
        accurate: options.accurate || parsed.accurate,
        ..bare_spec
    };
    let fused_hooks = GatedReadHooks { streams_prologue: Some(&pro.compiled.program), cotangent: None };
    let fused_plan = plan_gated_read_with_facts(fused_spec, fused_hooks, target).ok()?;

    let mut operands = orig_ops;
    operands[1] = graph.bound_slot(pro.root_val);
    operands.extend(pro.compiled.sides.iter().cloned());
    if !validate_abi_slots(&fused_plan.formal_abi, &operands, &orig_rets, target) {
        return None;
    }

    let mut replaced_nodes = pro.nodes;
    replaced_nodes.push(anchor_id);
    replaced_nodes.sort_by_key(|nid| index.topo_pos.get(nid).copied().unwrap_or(usize::MAX));

    let mut saved_seconds = 0.0;
    if options.use_cost_gate {
        let delta_s = gated_read_cost_delta(
            bare_spec, fused_spec, fused_hooks, parsed.ways, rows, cols, target,
        )?;
        let (sev_bytes, sev_cnt) = severed_cost_for_nodes(graph, index, &pro.compiled.sides, &replaced_nodes);
        let root_bytes = root_sh.byte_size().unwrap_or(0);
        let st_bytes = st_sh.byte_size().unwrap_or(0);
        let bw = crate::dram_bytes_per_sec(target);
        let launch_s = if sev_cnt == 0 { crate::kernel_launch_seconds(target) } else { 0.0 };
        // `side_bytes / bw` cancels between standalone prologue and fused `streams_prologue`.
        let unfused_pro_s =
            launch_s + (root_bytes.saturating_add(st_bytes) as f64 - sev_bytes as f64) / bw;
        saved_seconds = unfused_pro_s - delta_s;
        if saved_seconds <= 0.0 {
            return None;
        }
    }

    let mut attrs = orig_attrs.to_vec();
    set_attr(&mut attrs, "streams_prologue", AttrVal::Str(pro.compiled.program.canonical()));
    if options.accurate {
        set_attr(&mut attrs, "accurate", AttrVal::Bool(true));
    }
    Some(Replacement::new(
        anchor_id, replaced_nodes, "rime.gated_read", attrs, operands, orig_rets, saved_seconds,
    ))
}

fn try_hook_gated_read_bwd(
    ctx: RowHookCtx<'_>,
    anchor_id: NodeId,
    orig_attrs: &[(String, AttrVal)],
    parsed: &ParsedGatedReadAttrs,
) -> Option<Replacement> {
    let RowHookCtx { graph, index, target, options, claimed } = ctx;
    let ways = parsed.ways;
    let anchor_node = graph.node(anchor_id);
    if anchor_node.operands.len() < 3 || anchor_node.results.len() != 2 {
        return None;
    }
    let up_sh = graph.value_shape(anchor_node.operands[0]);
    let st_sh = graph.value_shape(anchor_node.operands[1]);
    let dr_sh = graph.value_shape(anchor_node.operands[2]);
    let d_up_val = anchor_node.results[0];
    let d_streams_val = anchor_node.results[1];
    let parted_grid = TileGrid::from_shape(graph.value_shape(d_streams_val))?;
    if !parted_grid.cols.is_multiple_of(u64::from(ways)) || dr_sh.rank() != 2 {
        return None;
    }
    let cols = u32::try_from(dr_sh.dims[1]).ok().filter(|&v| v > 0)?;
    let (bare_spec, orig_ops, _) = validate_bare_gated_read(
        graph, anchor_node, target, parsed, (st_sh.dtype, up_sh.dtype, dr_sh.dtype), cols,
    )?;

    let (region, compiled) = compile_parted_row_hook(
        graph,
        index,
        target,
        claimed,
        anchor_id,
        d_streams_val,
        &parted_grid,
        ways,
    )?;

    // Exact `gated_read(backward=true)` ABI (`rows/gated_read.rs:279-309`):
    // `[up, streams, d_read, (other?), cotangent_sides..., streams_prologue_sides...]`.
    let pro_sides = parsed.streams_prologue.as_ref().map_or(0, |p| p.sides().len());
    let insert_at = orig_ops.len().checked_sub(pro_sides)?;
    let mut operands = orig_ops;
    operands.splice(insert_at..insert_at, compiled.sides.iter().cloned());

    // Hooked `rime.gated_read` backward ABI: `[d_up, hook_outs...]`.
    let d_up_sh = graph.value_shape(d_up_val);
    let mut results = vec![SlotShape::bound(d_up_val, d_up_sh.dtype, d_up_sh.dims.clone())];
    results.extend(compiled.outputs.iter().cloned());

    let mut replaced_nodes = vec![anchor_id];
    replaced_nodes.extend(&region.nodes);
    if !is_region_cycle_free(graph, index, &replaced_nodes, operands.iter().filter_map(|s| s.value)) {
        return None;
    }

    let hook_outs = vec!["parted"; compiled.outputs.len()].join(",");
    let cot_outs = CollapsedHookOut::parse_list(&hook_outs, &compiled.program, ways).ok()?;
    let fused_spec = GatedReadSpec {
        accurate: options.accurate || parsed.accurate,
        ..bare_spec
    };
    let fused_hooks = GatedReadHooks {
        streams_prologue: parsed.streams_prologue.as_ref(),
        cotangent: Some((&compiled.program, &cot_outs)),
    };
    let fused_plan = plan_gated_read_with_facts(fused_spec, fused_hooks, target).ok()?;
    if !validate_abi_slots(&fused_plan.formal_abi, &operands, &results, target) {
        return None;
    }

    let mut attrs = orig_attrs.to_vec();
    set_attr(&mut attrs, "hook", AttrVal::Str(compiled.program.canonical()));
    set_attr(&mut attrs, "hook_outs", AttrVal::Str(hook_outs));
    if options.accurate {
        set_attr(&mut attrs, "accurate", AttrVal::Bool(true));
    }

    let estimated_saved_seconds = row_hook_saved_seconds(
        graph,
        index,
        target,
        d_streams_val,
        &compiled.sides,
        &region.region_set,
    );
    if options.use_cost_gate && estimated_saved_seconds <= 0.0 {
        return None;
    }

    Some(Replacement::new(
        anchor_id,
        replaced_nodes,
        "rime.gated_read",
        attrs,
        operands,
        results,
        estimated_saved_seconds,
    ))
}

fn parse_io_dtype_str(s: &str) -> Option<ReductionIoDType> {
    match s {
        "bf16" | "bfloat16" => Some(ReductionIoDType::Bf16),
        "f16" | "float16" => Some(ReductionIoDType::F16),
        "f32" | "float32" => Some(ReductionIoDType::F32),
        _ => None,
    }
}

/// Absorbs trailing FP32 -> BF16/F16 narrowing casts and/or residual/shared-expert additions
/// (`initial + gather_sum`, preserving single-rounding FP32 accumulation) into
/// `rime.gather_row(kind="gather_sum", has_initial=true, output_dtype=...)`.
fn try_fuse_gather_row(
    ctx: RowHookCtx<'_>,
    anchor_id: NodeId,
    orig_attrs: &[(String, AttrVal)],
) -> Option<Replacement> {
    let RowHookCtx { graph, index, target, options, claimed } = ctx;
    if has_duplicate_attrs(orig_attrs) {
        return None;
    }
    let mut kind: Option<GatherRowKind> = None;
    let mut routes = 0u32;
    let mut explicit_out: Option<ReductionIoDType> = None;
    let mut has_weights = true;
    let mut has_initial = false;
    let mut launch = RowLaunchAttrs::default();
    for (k, v) in orig_attrs {
        match k.as_str() {
            "kind" => {
                let AttrVal::Str(s) = v else { return None };
                kind = Some(match s.as_str() {
                    "gather_sum" => GatherRowKind::GatherSum,
                    "gather_dot" => GatherRowKind::GatherDot,
                    _ => return None,
                });
            }
            "routes" => {
                let AttrVal::I64(x) = v else { return None };
                routes = u32::try_from(*x).ok()?;
            }
            "output_dtype" => {
                let AttrVal::Str(s) = v else { return None };
                explicit_out = Some(parse_io_dtype_str(s)?);
            }
            "has_weights" => {
                let AttrVal::Bool(b) = v else { return None };
                has_weights = *b;
            }
            "has_initial" => {
                let AttrVal::Bool(b) = v else { return None };
                has_initial = *b;
            }
            other => {
                if !launch.parse_attr(other, v, false, true)? {
                    return None;
                }
            }
        }
    }
    if kind != Some(GatherRowKind::GatherSum) || routes == 0 || has_initial {
        return None;
    }
    let node = graph.node(anchor_id);
    if node.operands.len() != 2 + usize::from(has_weights) || node.results.len() != 1 {
        return None;
    }
    let rows_sh = graph.value_shape(node.operands[0]);
    let out_val = node.results[0];
    let out_sh = graph.value_shape(out_val);
    if out_sh.rank() != 2 {
        return None;
    }
    let tokens = u32::try_from(out_sh.dims[0]).ok().filter(|&v| v > 0)?;
    let cols = u32::try_from(out_sh.dims[1]).ok().filter(|&v| v > 0)?;
    let bare_out_dt = out_sh.dtype.to_row_io_dtype()?;
    if explicit_out.is_some_and(|dt| dt != bare_out_dt) || bare_out_dt != ReductionIoDType::F32 {
        return None;
    }
    let bare_spec = GatherRowSpec {
        target_sm: target.target_sm,
        io_dtype: rows_sh.dtype.to_row_io_dtype()?,
        out_dtype: bare_out_dt,
        kind: GatherRowKind::GatherSum,
        routes,
        has_weights,
        has_initial: false,
        uses_pdl: launch.uses_pdl,
        threads_per_block: launch.threads_per_block,
        row_width_hint: if launch.row_width_hint > 0 { launch.row_width_hint } else { cols },
    };
    let bare_plan = plan_gather_row_with_facts(bare_spec, target).ok()?;
    let orig_ops = graph.bound_slots(&node.operands);
    let orig_rets = graph.bound_slots(&node.results);
    if !validate_abi_slots(&bare_plan.formal_abi, &orig_ops, &orig_rets, target) {
        return None;
    }

    let numel = out_sh.num_elements()?;
    let (cur_out, uid, mut absorbed) =
        walk_private_views_forward(graph, index, claimed, anchor_id, out_val, Dtype::F32, numel)?;
    let unode = graph.node(uid);
    let (fused_out_dt, init_val, final_val): (ReductionIoDType, Option<ValueId>, ValueId) =
        match &unode.op {
            Op::Convert if unode.operands.len() == 1 && unode.results.len() == 1 => {
                let res = unode.results[0];
                let dst_dt = graph.value_shape(res).dtype;
                if !matches!(dst_dt, Dtype::Bf16 | Dtype::F16) {
                    return None;
                }
                absorbed.push(uid);
                (dst_dt.to_row_io_dtype()?, None, res)
            }
            Op::Binary(BinaryOp::Add) if unode.operands.len() == 2 && unode.results.len() == 1 => {
                let other = if unode.operands[0] == cur_out {
                    unode.operands[1]
                } else if unode.operands[1] == cur_out {
                    unode.operands[0]
                } else {
                    return None;
                };
                let add_res = unode.results[0];
                if graph.value_shape(other).dtype != Dtype::F32
                    || graph.value_shape(other).num_elements() != Some(numel)
                    || graph.value_shape(add_res).dtype != Dtype::F32
                {
                    return None;
                }
                absorbed.push(uid);
                // If `Add(out_f32, Convert(init_narrow -> F32))` privately feeds `Convert(F32 -> narrow)`,
                // fold BOTH the add and matching narrow dtype directly into `has_initial=true`.
                let narrow_match = walk_private_views_forward(
                    graph, index, claimed, uid, add_res, Dtype::F32, numel,
                )
                .and_then(|(_, cid, post_views)| {
                    let cnode = graph.node(cid);
                    if !matches!(cnode.op, Op::Convert)
                        || cnode.operands.len() != 1
                        || cnode.results.len() != 1
                    {
                        return None;
                    }
                    let narrow_res = cnode.results[0];
                    let narrow_dt = graph.value_shape(narrow_res).dtype;
                    if !matches!(narrow_dt, Dtype::Bf16 | Dtype::F16) {
                        return None;
                    }
                    let (wid, _) = index.producer_of(other)?;
                    if claimed.contains(&wid) || wid == anchor_id || wid == uid || wid == cid {
                        return None;
                    }
                    let wnode = graph.node(wid);
                    if !matches!(wnode.op, Op::Convert) || wnode.operands.len() != 1 {
                        return None;
                    }
                    let raw_init = wnode.operands[0];
                    let raw_sh = graph.value_shape(raw_init);
                    if raw_sh.dtype != narrow_dt || raw_sh.num_elements() != Some(numel) {
                        return None;
                    }
                    Some((narrow_dt.to_row_io_dtype()?, raw_init, wid, narrow_res, cid, post_views))
                });
                if let Some((narrow_io, raw_init, wid, narrow_res, cid, post_views)) = narrow_match {
                    absorbed.extend(post_views);
                    absorbed.push(cid);
                    let mut reg: HashSet<NodeId> = absorbed.iter().copied().collect();
                    reg.insert(anchor_id);
                    if !index.escapes(other, &reg) {
                        absorbed.push(wid);
                    }
                    (narrow_io, Some(raw_init), narrow_res)
                } else {
                    (ReductionIoDType::F32, Some(other), add_res)
                }
            }
            _ => return None,
        };

    let mut replaced_nodes = Vec::with_capacity(absorbed.len() + 1);
    replaced_nodes.push(anchor_id);
    replaced_nodes.extend(absorbed);
    replaced_nodes.sort_by_key(|nid| index.topo_pos.get(nid).copied().unwrap_or(usize::MAX));
    replaced_nodes.dedup();

    let mut operands = orig_ops;
    if let Some(iv) = init_val {
        operands.push(SlotShape::bound(iv, graph.value_shape(iv).dtype, out_sh.dims.clone()));
    }
    let results = vec![SlotShape::bound(
        final_val,
        graph.value_shape(final_val).dtype,
        out_sh.dims.clone(),
    )];
    if !is_region_cycle_free(graph, index, &replaced_nodes, operands.iter().filter_map(|s| s.value)) {
        return None;
    }

    let fused_spec = GatherRowSpec {
        out_dtype: fused_out_dt,
        has_initial: init_val.is_some(),
        ..bare_spec
    };
    let fused_plan = plan_gather_row_with_facts(fused_spec, target).ok()?;
    if !validate_abi_slots(&fused_plan.formal_abi, &operands, &results, target) {
        return None;
    }

    let mut saved_seconds = 0.0;
    if options.use_cost_gate {
        let (_, bare_s) =
            resolve_row_plan_seconds(RowPriceSpec::GatherRow(bare_spec), tokens, cols, &target).ok()?;
        let (_, fused_s) =
            resolve_row_plan_seconds(RowPriceSpec::GatherRow(fused_spec), tokens, cols, &target).ok()?;
        let extra_sides = if init_val.is_some() { &operands[operands.len() - 1..] } else { &[] };
        let (sev_bytes, sev_cnt) = severed_cost_for_nodes(graph, index, extra_sides, &replaced_nodes);
        let f32_bytes = out_sh.byte_size().unwrap_or(0);
        let init_bytes = init_val.and_then(|v| graph.value_shape(v).byte_size()).unwrap_or(0);
        let final_bytes = graph.value_shape(final_val).byte_size().unwrap_or(0);
        let bw = crate::dram_bytes_per_sec(target);
        let launch_s = if sev_cnt == 0 { crate::kernel_launch_seconds(target) } else { 0.0 };
        let unfused_extra_s = launch_s
            + (f32_bytes.saturating_add(init_bytes).saturating_add(final_bytes) as f64
                - sev_bytes as f64)
                / bw;
        saved_seconds = unfused_extra_s - (fused_s - bare_s);
        if saved_seconds <= 0.0 {
            return None;
        }
    }

    let mut attrs = orig_attrs.to_vec();
    set_attr(&mut attrs, "output_dtype", AttrVal::Str(fused_out_dt.tag().to_owned()));
    if init_val.is_some() {
        set_attr(&mut attrs, "has_initial", AttrVal::Bool(true));
    }
    Some(Replacement::new(
        anchor_id, replaced_nodes, "rime.gather_row", attrs, operands, results, saved_seconds,
    ))
}

fn is_zero_f32_const(graph: &Graph, index: &GraphIndex, v: ValueId, require_pos_zero: bool) -> bool {
    if graph.value_shape(v).dtype != Dtype::F32 {
        return false;
    }
    let Some(bits) = index.scalar_const(graph, v).and_then(|c| c.as_f32_bits()) else {
        return false;
    };
    if require_pos_zero { bits == 0 } else { f32::from_bits(bits) == 0.0 }
}

/// Unwraps a `[rows, len]` -> `[rows, len, channels]` broadcast (`Broadcast { dims: [0, 1] }` or
/// `Broadcast { dims: [0, 1, 2] }` of `Reshape/Bitcast([rows, len, 1])`), returning `(src_2d, nodes)`.
fn unwrap_2d_to_3d_broadcast(
    graph: &Graph,
    index: &GraphIndex,
    v: ValueId,
    rows: u64,
    len: u64,
) -> Option<(ValueId, Vec<NodeId>)> {
    let (bid, _) = index.producer_of(v)?;
    let bnode = graph.node(bid);
    let Op::Broadcast { dims } = &bnode.op else { return None };
    let &src = bnode.operands.first()?;
    let src_sh = graph.value_shape(src);
    if dims.as_slice() == [0, 1] && src_sh.dims.as_slice() == [rows, len] {
        return Some((src, vec![bid]));
    }
    if dims.as_slice() == [0, 1, 2] && src_sh.dims.as_slice() == [rows, len, 1] {
        let (rid, _) = index.producer_of(src)?;
        let rnode = graph.node(rid);
        if matches!(rnode.op, Op::Reshape | Op::Bitcast)
            && rnode.operands.len() == 1
            && graph.value_shape(rnode.operands[0]).dims.as_slice() == [rows, len]
            && graph.value_shape(rnode.operands[0]).dtype == src_sh.dtype
        {
            return Some((rnode.operands[0], vec![rid, bid]));
        }
    }
    None
}

fn match_zero_compare(
    graph: &Graph,
    index: &GraphIndex,
    cid: NodeId,
    want_op: CompareOp,
) -> Option<ValueId> {
    let cnode = graph.node(cid);
    let Op::Compare(op) = cnode.op else { return None };
    if op != want_op || cnode.operands.len() != 2 {
        return None;
    }
    if is_zero_f32_const(graph, index, cnode.operands[1], false) {
        Some(cnode.operands[0])
    } else if is_zero_f32_const(graph, index, cnode.operands[0], false) {
        Some(cnode.operands[1])
    } else {
        None
    }
}

/// Matches `Select(mask != 0.0, 0.0, data)` (or `Select(mask == 0.0, data, 0.0)`) on
/// `F32[rows, len, channels]`, handling both `Compare(Broadcast(mask), 0)` and
/// `Broadcast(Compare(mask, 0))`. Returns `(data_val, mask_2d_f32, helper_nodes)`.
fn match_zero_mask_select(
    graph: &Graph,
    index: &GraphIndex,
    sel_id: NodeId,
    rows: u64,
    len: u64,
    channels: u64,
) -> Option<(ValueId, ValueId, Vec<NodeId>)> {
    let sel = graph.node(sel_id);
    if !matches!(sel.op, Op::Select) || sel.operands.len() != 3 || sel.results.len() != 1 {
        return None;
    }
    let (cond, t_val, f_val) = (sel.operands[0], sel.operands[1], sel.operands[2]);
    let (data_val, zero_when_true) = if is_zero_f32_const(graph, index, t_val, true) {
        (f_val, true)
    } else if is_zero_f32_const(graph, index, f_val, true) {
        (t_val, false)
    } else {
        return None;
    };
    let d_sh = graph.value_shape(data_val);
    if d_sh.dtype != Dtype::F32 || d_sh.dims.as_slice() != [rows, len, channels] {
        return None;
    }
    let want_op = if zero_when_true { CompareOp::Ne } else { CompareOp::Eq };
    let (cid, _) = index.producer_of(cond)?;
    // Form A: `Compare(want_op, Broadcast(mask_2d), 0.0)`
    if let Some(mask_bc) = match_zero_compare(graph, index, cid, want_op) {
        let (mask_2d, mut helpers) = unwrap_2d_to_3d_broadcast(graph, index, mask_bc, rows, len)?;
        if graph.value_shape(mask_2d).dtype != Dtype::F32 {
            return None;
        }
        helpers.push(cid);
        return Some((data_val, mask_2d, helpers));
    }
    // Form B: `Broadcast(Compare(want_op, mask_2d, 0.0))`
    let (cond_2d, mut helpers) = unwrap_2d_to_3d_broadcast(graph, index, cond, rows, len)?;
    let (cid2, _) = index.producer_of(cond_2d)?;
    let mask_2d = match_zero_compare(graph, index, cid2, want_op)?;
    if graph.value_shape(mask_2d).dtype != Dtype::F32
        || graph.value_shape(mask_2d).dims.as_slice() != [rows, len]
    {
        return None;
    }
    helpers.push(cid2);
    Some((data_val, mask_2d, helpers))
}

/// Absorbs bit-exact IEEE FP32 surrounding ops into 3D channel `rime.chunked_prefix_scan`
/// (`rows/scan.rs:1516-1546`): upstream `(b + addend) * input_scale`, forward upstream
/// `Select(mask != 0, 0, b)`, and reverse downstream `Select(mask != 0, 0, out_b)`.
fn try_fuse_chunked_prefix_scan(
    ctx: RowHookCtx<'_>,
    anchor_id: NodeId,
    orig_attrs: &[(String, AttrVal)],
) -> Option<Replacement> {
    let RowHookCtx { graph, index, target, options, claimed } = ctx;
    if has_duplicate_attrs(orig_attrs) {
        return None;
    }
    let mut op: Option<PrefixScanOp> = None;
    let mut exclusive = false;
    let mut reverse = false;
    let mut emit_chunk_totals = false;
    let mut has_carry_in = false;
    let mut input_scale = 1.0f32;
    let mut has_addend = false;
    let mut has_zero_mask = false;
    let mut launch = RowLaunchAttrs::default();
    for (k, v) in orig_attrs {
        match k.as_str() {
            "op" => {
                let AttrVal::Str(s) = v else { return None };
                op = Some(match s.as_str() {
                    "add" => PrefixScanOp::Add,
                    "mul" => PrefixScanOp::Mul,
                    "logsumexp" | "lse" => PrefixScanOp::LogSumExp,
                    "affine" => PrefixScanOp::Affine,
                    _ => return None,
                });
            }
            "exclusive" => {
                let AttrVal::Bool(b) = v else { return None };
                exclusive = *b;
            }
            "reverse" => {
                let AttrVal::Bool(b) = v else { return None };
                reverse = *b;
            }
            "emit_chunk_totals" => {
                let AttrVal::Bool(b) = v else { return None };
                emit_chunk_totals = *b;
            }
            "has_carry_in" => {
                let AttrVal::Bool(b) = v else { return None };
                has_carry_in = *b;
            }
            "input_scale" => {
                let AttrVal::F64(x) = v else { return None };
                let s = *x as f32;
                if !s.is_finite() {
                    return None;
                }
                input_scale = s;
            }
            "has_addend" => {
                let AttrVal::Bool(b) = v else { return None };
                has_addend = *b;
            }
            "has_zero_mask" => {
                let AttrVal::Bool(b) = v else { return None };
                has_zero_mask = *b;
            }
            other => {
                if !launch.parse_attr(other, v, false, false)? {
                    return None;
                }
            }
        }
    }
    let op = op?;
    let b_slot = usize::from(op == PrefixScanOp::Affine);
    let node = graph.node(anchor_id);
    let &b_val = node.operands.get(b_slot)?;
    let b_sh = graph.value_shape(b_val);
    if b_sh.rank() != 3 || b_sh.dtype != Dtype::F32 {
        return None;
    }
    let [rows, len, channels] = [b_sh.dims[0], b_sh.dims[1], b_sh.dims[2]];
    let spec = ChunkedPrefixScanSpec {
        target_sm: target.target_sm,
        op,
        exclusive,
        reverse,
        emit_chunk_totals,
        has_carry_in,
        uses_pdl: launch.uses_pdl,
        threads_per_block: launch.threads_per_block,
    };
    let bare_terms = ScanTerms::new(input_scale, has_addend, has_zero_mask)
        .ok()?
        .for_channels(channels);
    let bare_plan = plan_channel_scan_with_terms(spec, target, bare_terms).ok()?;
    let orig_ops = graph.bound_slots(&node.operands);
    let orig_rets = graph.bound_slots(&node.results);
    if !validate_abi_slots(&bare_plan.formal_abi, &orig_ops, &orig_rets, target) {
        return None;
    }

    let mut region_set: HashSet<NodeId> = HashSet::from([anchor_id]);
    let mut cur_b = b_val;
    let mut new_scale = input_scale;
    let mut new_addend: Option<ValueId> = None;
    let mut new_mask: Option<ValueId> = None;
    let mut new_out_b: Option<ValueId> = None;
    let mut upstream_absorbed = false;
    let mut downstream_absorbed = false;

    let absorb_private_helpers = |helpers: &[NodeId], reg: &mut HashSet<NodeId>| {
        for &hid in helpers.iter().rev() {
            if !claimed.contains(&hid)
                && !reg.contains(&hid)
                && graph.node(hid).results.iter().all(|&r| !index.escapes(r, reg))
            {
                reg.insert(hid);
            }
        }
    };

    // Walk upstream from `b` in exact reverse PTX evaluation order (`addend -> scale -> fwd mask`):
    // never absorb an outer op ahead of an already-present inner scan term.
    let orig_has_scale = input_scale.to_bits() != 1.0f32.to_bits();
    // 1. Forward zero mask (`!reverse && !has_zero_mask && !orig_has_scale && !has_addend`)
    if !reverse
        && !has_zero_mask
        && !orig_has_scale
        && !has_addend
        && !index.escapes(cur_b, &region_set)
        && let Some((pid, _)) = index.producer_of(cur_b)
        && !claimed.contains(&pid)
        && !region_set.contains(&pid)
        && let Some((inner, mask_2d, helpers)) =
            match_zero_mask_select(graph, index, pid, rows, len, channels)
    {
        region_set.insert(pid);
        absorb_private_helpers(&helpers, &mut region_set);
        cur_b = inner;
        new_mask = Some(mask_2d);
        upstream_absorbed = true;
    }

    // 2. Input scale (`!orig_has_scale && !has_addend`, finite `s != 1.0`)
    if !orig_has_scale
        && !has_addend
        && !index.escapes(cur_b, &region_set)
        && let Some((pid, _)) = index.producer_of(cur_b)
        && !claimed.contains(&pid)
        && !region_set.contains(&pid)
        && matches!(graph.node(pid).op, Op::Binary(BinaryOp::Mul))
        && graph.node(pid).operands.len() == 2
    {
        let pnode = graph.node(pid);
        let const_f32 = |v: ValueId| -> Option<f32> {
            if graph.value_shape(v).dtype != Dtype::F32 {
                return None;
            }
            let bits = index.scalar_const(graph, v)?.as_f32_bits()?;
            let s = f32::from_bits(bits);
            (s.is_finite() && s.to_bits() != 1.0f32.to_bits()).then_some(s)
        };
        let matched = if let Some(s) = const_f32(pnode.operands[1]) {
            Some((pnode.operands[0], s))
        } else {
            const_f32(pnode.operands[0]).map(|s| (pnode.operands[1], s))
        };
        if let Some((inner, s)) = matched
            && graph.value_shape(inner).dtype == Dtype::F32
            && graph.value_shape(inner).dims.as_slice() == [rows, len, channels]
        {
            region_set.insert(pid);
            cur_b = inner;
            new_scale = s;
            upstream_absorbed = true;
        }
    }

    // 3. Addend (`!has_addend`)
    if !has_addend
        && !index.escapes(cur_b, &region_set)
        && let Some((pid, _)) = index.producer_of(cur_b)
        && !claimed.contains(&pid)
        && !region_set.contains(&pid)
        && matches!(graph.node(pid).op, Op::Binary(BinaryOp::Add))
        && graph.node(pid).operands.len() == 2
    {
        let pnode = graph.node(pid);
        let (lhs, rhs) = (pnode.operands[0], pnode.operands[1]);
        if graph.value_shape(lhs).dtype == Dtype::F32
            && graph.value_shape(rhs).dtype == Dtype::F32
            && graph.value_shape(lhs).dims.as_slice() == [rows, len, channels]
            && graph.value_shape(rhs).dims.as_slice() == [rows, len, channels]
        {
            region_set.insert(pid);
            cur_b = lhs;
            new_addend = Some(rhs);
            upstream_absorbed = true;
        }
    }

    // 4. Reverse downstream zero mask (`reverse && !has_zero_mask`)
    let out_b = *node.results.get(b_slot)?;
    if reverse
        && !has_zero_mask
        && new_mask.is_none()
        && !index.is_graph_output(out_b)
        && let &[uid] = index.users_of(out_b)
        && !claimed.contains(&uid)
        && !region_set.contains(&uid)
        && let Some((data_val, mask_2d, helpers)) =
            match_zero_mask_select(graph, index, uid, rows, len, channels)
        && data_val == out_b
    {
        region_set.insert(uid);
        absorb_private_helpers(&helpers, &mut region_set);
        new_mask = Some(mask_2d);
        new_out_b = Some(graph.node(uid).results[0]);
        downstream_absorbed = true;
    }

    if !upstream_absorbed && !downstream_absorbed {
        return None;
    }

    let mut replaced_nodes: Vec<NodeId> = region_set.iter().copied().collect();
    replaced_nodes.sort_by_key(|nid| index.topo_pos.get(nid).copied().unwrap_or(usize::MAX));

    let mut operands = orig_ops;
    operands[b_slot] = graph.bound_slot(cur_b);
    if let Some(add_v) = new_addend {
        let insert_at = operands.len().saturating_sub(usize::from(has_zero_mask));
        operands.insert(insert_at, graph.bound_slot(add_v));
    }
    if let Some(mask_v) = new_mask {
        operands.push(graph.bound_slot(mask_v));
    }
    let mut results = orig_rets;
    if let Some(ob) = new_out_b {
        results[b_slot] = graph.bound_slot(ob);
    }
    if !is_region_cycle_free(graph, index, &replaced_nodes, operands.iter().filter_map(|s| s.value)) {
        return None;
    }

    let fused_terms = ScanTerms::new(
        new_scale,
        has_addend || new_addend.is_some(),
        has_zero_mask || new_mask.is_some(),
    )
    .ok()?
    .for_channels(channels);
    let fused_plan = plan_channel_scan_with_terms(spec, target, fused_terms).ok()?;
    if !validate_abi_slots(&fused_plan.formal_abi, &operands, &results, target) {
        return None;
    }

    let mut saved_seconds = 0.0;
    if options.use_cost_gate {
        let boundaries = u32::from(upstream_absorbed) + u32::from(downstream_absorbed);
        let mut new_sides = Vec::new();
        if upstream_absorbed {
            new_sides.push(graph.bound_slot(cur_b));
        }
        if let Some(v) = new_addend {
            new_sides.push(graph.bound_slot(v));
        }
        if let Some(v) = new_mask {
            new_sides.push(graph.bound_slot(v));
        }
        let (sev_bytes, sev_cnt) = severed_cost_for_nodes(graph, index, &new_sides, &replaced_nodes);
        let b_bytes = b_sh.byte_size().unwrap_or(0);
        let saved_bytes = b_bytes.saturating_mul(2).saturating_mul(u64::from(boundaries));
        let bw = crate::dram_bytes_per_sec(target);
        let launch_s = if sev_cnt == 0 {
            f64::from(boundaries) * crate::kernel_launch_seconds(target)
        } else {
            0.0
        };
        saved_seconds = launch_s + (saved_bytes as f64 - sev_bytes as f64) / bw;
        if saved_seconds <= 0.0 {
            return None;
        }
    }

    let mut attrs = orig_attrs.to_vec();
    if new_scale.to_bits() != input_scale.to_bits() {
        set_attr(&mut attrs, "input_scale", AttrVal::F64(f64::from(new_scale)));
    }
    if new_addend.is_some() {
        set_attr(&mut attrs, "has_addend", AttrVal::Bool(true));
    }
    if new_mask.is_some() {
        set_attr(&mut attrs, "has_zero_mask", AttrVal::Bool(true));
    }
    Some(Replacement::new(
        anchor_id, replaced_nodes, "rime.chunked_prefix_scan", attrs, operands, results, saved_seconds,
    ))
}

/// Compiles a single-output post-norm forward epilogue hook on `y_val`, preserving `y_val`'s
/// source rounding site and enforcing the row-hook validation and cost gates.
fn compile_forward_norm_epilogue(
    ctx: RowHookCtx<'_>,
    anchor_id: NodeId,
    y_val: ValueId,
    grid: &TileGrid,
) -> Option<(crate::hook_build::ForwardElementwiseRegion, crate::hook_build::CompiledHook, f64)> {
    let RowHookCtx { graph, index, target, options, claimed } = ctx;
    let region = collect_row_hook_region(graph, index, claimed, anchor_id, y_val, grid)?;
    // Single-output forward epilogue replaces `results[0]`, so `y_val` must be private to the
    // consumer chain and produce exactly one escaping elementwise output.
    if index.escapes(y_val, &region.region_set) || region.outputs.len() != 1 {
        return None;
    }
    let compiled = compile_hook_subgraph(
        graph,
        index,
        grid,
        &[y_val],
        &region.compile_nodes,
        &region.outputs,
        true,
    )?;
    if compiled.program.outputs().len() != 1
        || validate_row_program(&compiled.program, 1, target).is_err()
    {
        return None;
    }
    let saved_s = row_hook_saved_seconds(
        graph,
        index,
        target,
        y_val,
        &compiled.sides,
        &region.region_set,
    );
    if options.use_cost_gate && saved_s <= 0.0 {
        return None;
    }
    Some((region, compiled, saved_s))
}

/// Absorbs an upstream pre-norm residual `Add` (`residual="none" -> "add"`) and/or a downstream
/// post-norm elementwise epilogue hook (`hook=`) into `rime.row_norm_fwd`.
fn try_fuse_row_norm_fwd(
    ctx: RowHookCtx<'_>,
    anchor_id: NodeId,
    orig_attrs: &[(String, AttrVal)],
) -> Option<Replacement> {
    let RowHookCtx { graph, index, target, options, claimed } = ctx;
    let anchor_node = graph.node(anchor_id);
    let x_val = *anchor_node.operands.first()?;
    let x_grid = TileGrid::from_shape(graph.value_shape(x_val))?;
    let ep = opt_attr_str(orig_attrs, "epilogue", "plain")?;
    let residual = opt_attr_str(orig_attrs, "residual", "none")?;
    let has_total = opt_attr_bool(orig_attrs, "has_total", false)?;
    let has_weight = opt_attr_bool(orig_attrs, "has_weight", true)?;
    let has_bias = opt_attr_bool(orig_attrs, "has_bias", false)?;
    let has_hook = orig_attrs.iter().any(|(k, _)| k == "hook");

    // 1. Check optional downstream post-norm epilogue hook on `y` (`epilogue="plain"`, no hook yet).
    let y_val = *anchor_node.results.first()?;
    let downstream = if ep == "plain" && !has_hook {
        TileGrid::from_shape(graph.value_shape(y_val))
            .and_then(|y_grid| compile_forward_norm_epilogue(ctx, anchor_id, y_val, &y_grid))
    } else {
        None
    };

    // 2. Check optional upstream pre-norm residual `Add` (`residual="none"`, `!has_total`).
    let branch_insert_idx = 1 + usize::from(has_weight) + usize::from(has_bias);
    let upstream_add = if residual == "none" && !has_total && anchor_node.operands.len() >= branch_insert_idx {
        let mut other_ops: Vec<ValueId> = anchor_node.operands[1..].to_vec();
        let mut extra_nodes: Vec<NodeId> = Vec::new();
        if let Some((ref region, ref compiled, _)) = downstream {
            other_ops.extend(compiled.sides.iter().filter_map(|s| s.value));
            extra_nodes.extend(region.nodes.iter().copied());
        }
        match_upstream_residual_add(
            graph,
            index,
            claimed,
            anchor_id,
            x_val,
            x_grid.rows,
            x_grid.cols,
            &other_ops,
            &extra_nodes,
        )
        .and_then(|add| {
            let bw = crate::dram_bytes_per_sec(target);
            let launch_s = if add.severed_cnt == 0 { crate::kernel_launch_seconds(target) } else { 0.0 };
            let add_saved_s = launch_s + (add.sum_bytes as f64 - add.severed_bytes as f64) / bw;
            if options.use_cost_gate && add_saved_s <= 0.0 {
                None
            } else {
                Some((add, add_saved_s))
            }
        })
    } else {
        None
    };

    if downstream.is_none() && upstream_add.is_none() {
        return None;
    }

    let mut operands = graph.bound_slots(&anchor_node.operands);
    let mut results = graph.bound_slots(&anchor_node.results);
    let mut attrs: Vec<(String, AttrVal)> = orig_attrs.to_vec();
    let mut replaced_nodes = vec![anchor_id];
    let mut estimated_saved_seconds = 0.0;

    if let Some((region, compiled, hook_saved_s)) = downstream {
        operands.extend(compiled.sides.iter().cloned());
        results[0] = compiled.outputs[0].clone();
        attrs.push(("hook".to_owned(), AttrVal::Str(compiled.program.canonical())));
        replaced_nodes.extend(&region.nodes);
        estimated_saved_seconds += hook_saved_s;
    }
    if let Some((add, add_saved_s)) = upstream_add {
        let x_dt = graph.value_shape(add.x_val).dtype;
        let br_dt = graph.value_shape(add.branch_val).dtype;
        let sum_dt = graph.value_shape(add.sum_val).dtype;
        operands[0] = SlotShape::bound(add.x_val, x_dt, vec![x_grid.rows, x_grid.cols]);
        operands.insert(
            branch_insert_idx,
            SlotShape::bound(add.branch_val, br_dt, vec![x_grid.rows, x_grid.cols]),
        );
        let stream_slot = if add.sum_escapes {
            SlotShape::bound(add.sum_val, sum_dt, vec![x_grid.rows, x_grid.cols])
        } else {
            SlotShape::auxiliary(sum_dt, vec![x_grid.rows, x_grid.cols])
        };
        let stream_idx = usize::from(ep != "stats_only");
        results.insert(stream_idx, stream_slot);
        attrs.retain(|(k, _)| k != "residual");
        attrs.push(("residual".to_owned(), AttrVal::Str("add".to_owned())));
        replaced_nodes.extend(&add.replaced_nodes);
        estimated_saved_seconds += add_saved_s;
    }

    replaced_nodes.sort_by_key(|nid| index.topo_pos.get(nid).copied().unwrap_or(usize::MAX));
    replaced_nodes.dedup();
    if options.use_cost_gate && estimated_saved_seconds <= 0.0 {
        return None;
    }

    Some(Replacement::new(
        anchor_id,
        replaced_nodes,
        "rime.row_norm_fwd",
        attrs,
        operands,
        results,
        estimated_saved_seconds,
    ))
}

fn hook_dtype_to_row_io(dt: rime_ptx::codegen::hooks::Dtype) -> Option<ReductionIoDType> {
    match dt {
        rime_ptx::codegen::hooks::Dtype::F32 => Some(ReductionIoDType::F32),
        rime_ptx::codegen::hooks::Dtype::Bf16 => Some(ReductionIoDType::Bf16),
        rime_ptx::codegen::hooks::Dtype::F16 => Some(ReductionIoDType::F16),
        _ => None,
    }
}

#[derive(Default)]
struct ParsedMhcCollapsedAttrs {
    streams: u32,
    backward: bool,
    has_weight: bool,
    weight_offset: bool,
    after_cast: bool,
    weight_first: bool,
    inverse_rounded: bool,
    has_read_cotangent: bool,
    formed: Option<HookProgram>,
    epilogue: Option<HookProgram>,
    cotangent: Option<(HookProgram, Vec<CollapsedHookOut>)>,
    explicit_io: Option<ReductionIoDType>,
    explicit_out: Option<ReductionIoDType>,
    explicit_weight: Option<ReductionIoDType>,
    eps_bits: u32,
    launch: RowLaunchAttrs,
}

fn parse_mhc_collapsed_attrs(attrs: &[(String, AttrVal)]) -> Option<ParsedMhcCollapsedAttrs> {
    if has_duplicate_attrs(attrs) {
        return None;
    }
    let mut parsed = ParsedMhcCollapsedAttrs {
        has_weight: true,
        eps_bits: 1e-6f32.to_bits(),
        ..Default::default()
    };
    let mut backward: Option<bool> = None;
    let mut hook_text: Option<&str> = None;
    let mut hook_outs_text: Option<&str> = None;
    for (k, v) in attrs {
        match k.as_str() {
            "streams" => {
                let AttrVal::I64(x) = v else { return None };
                parsed.streams = u32::try_from(*x).ok()?;
            }
            "backward" => {
                let AttrVal::Bool(b) = v else { return None };
                backward = Some(*b);
            }
            "has_weight" => {
                let AttrVal::Bool(b) = v else { return None };
                parsed.has_weight = *b;
            }
            "weight_offset" => {
                let AttrVal::Bool(b) = v else { return None };
                parsed.weight_offset = *b;
            }
            "after_cast" => {
                let AttrVal::Bool(b) = v else { return None };
                parsed.after_cast = *b;
            }
            "weight_first" => {
                let AttrVal::Bool(b) = v else { return None };
                parsed.weight_first = *b;
            }
            "inverse_rounded" => {
                let AttrVal::Bool(b) = v else { return None };
                parsed.inverse_rounded = *b;
            }
            "has_read_cotangent" => {
                let AttrVal::Bool(b) = v else { return None };
                parsed.has_read_cotangent = *b;
            }
            "formed" => {
                let AttrVal::Str(s) = v else { return None };
                parsed.formed = Some(HookProgram::parse(s).ok()?);
            }
            "epilogue_hook" => {
                let AttrVal::Str(s) = v else { return None };
                parsed.epilogue = Some(HookProgram::parse(s).ok()?);
            }
            "hook" => {
                let AttrVal::Str(s) = v else { return None };
                hook_text = Some(s.as_str());
            }
            "hook_outs" => {
                let AttrVal::Str(s) = v else { return None };
                hook_outs_text = Some(s.as_str());
            }
            "io_dtype" => {
                let AttrVal::Str(s) = v else { return None };
                parsed.explicit_io = Some(parse_io_dtype_str(s)?);
            }
            "out_dtype" => {
                let AttrVal::Str(s) = v else { return None };
                parsed.explicit_out = Some(parse_io_dtype_str(s)?);
            }
            "weight_dtype" => {
                let AttrVal::Str(s) = v else { return None };
                parsed.explicit_weight = Some(parse_io_dtype_str(s)?);
            }
            "eps" => {
                let AttrVal::F64(f) = v else { return None };
                let eps = *f as f32;
                if !eps.is_finite() {
                    return None;
                }
                parsed.eps_bits = eps.to_bits();
            }
            other => {
                if !parsed.launch.parse_attr(other, v, true, true)? {
                    return None;
                }
            }
        }
    }
    parsed.backward = backward?;
    if parsed.streams == 0 {
        return None;
    }
    parsed.cotangent = match (hook_text, hook_outs_text) {
        (None, None) => None,
        (Some(text), Some(outs_str)) if parsed.backward => {
            let prog = HookProgram::parse(text).ok()?;
            let outs = CollapsedHookOut::parse_list(outs_str, &prog, parsed.streams).ok()?;
            Some((prog, outs))
        }
        _ => return None,
    };
    Some(parsed)
}

/// Fuses upstream `formed=` stream prologues (private parted elementwise ops / casts / stream-stack
/// `Op::Concatenate`) and downstream forward `epilogue_hook=` or backward parted `hook=`/`hook_outs=`
/// into `rime.mhc_collapsed_norm`, validating both the original and fused contracts against
/// `plan_mhc_collapsed_norm_with_options`.
fn try_fuse_mhc_collapsed_norm(
    ctx: RowHookCtx<'_>,
    anchor_id: NodeId,
    orig_attrs: &[(String, AttrVal)],
    admit: &dyn Fn(&Replacement) -> bool,
) -> Option<Replacement> {
    let RowHookCtx { graph, index, target, options, claimed } = ctx;
    let parsed = parse_mhc_collapsed_attrs(orig_attrs)?;
    let anchor_node = graph.node(anchor_id);
    if anchor_node.operands.is_empty() || anchor_node.results.is_empty() {
        return None;
    }

    let orig_ops = graph.bound_slots(&anchor_node.operands);
    let orig_rets = graph.bound_slots(&anchor_node.results);

    // Resolve `io_dtype`, `out_dtype`, `weight_dtype`, and `row_width_hint` matching `stage4_rows.rs`.
    let has_orig_formed = parsed.formed.is_some();
    let io_dtype = if let Some(dt) = parsed.explicit_io {
        dt
    } else if !has_orig_formed {
        orig_ops.first()?.dtype.to_row_io_dtype()?
    } else if parsed.backward || parsed.has_weight {
        orig_ops.get(1)?.dtype.to_row_io_dtype()?
    } else if let Some(dt) = orig_rets.first().and_then(|t| t.dtype.to_row_io_dtype()) {
        dt
    } else {
        parsed
            .formed
            .as_ref()
            .and_then(|p| p.outputs().first())
            .and_then(|o| hook_dtype_to_row_io(o.dtype))?
    };
    let opt_diff = |slot: Option<&SlotShape>| -> Option<ReductionIoDType> {
        let dt = slot?.dtype.to_row_io_dtype()?;
        (dt != io_dtype).then_some(dt)
    };
    let orig_out_dtype = if let Some(dt) = parsed.explicit_out {
        (dt != io_dtype).then_some(dt)
    } else if parsed.backward {
        let dy_idx = 1 + usize::from(!has_orig_formed);
        opt_diff(orig_ops.get(dy_idx))
    } else {
        opt_diff(orig_rets.first())
    };
    let weight_dtype = if !parsed.has_weight {
        None
    } else if let Some(dt) = parsed.explicit_weight {
        (dt != io_dtype).then_some(dt)
    } else if parsed.backward {
        let w_idx = 3 + usize::from(!has_orig_formed);
        opt_diff(orig_ops.get(w_idx))
    } else {
        let w_idx = 1 + usize::from(!has_orig_formed);
        opt_diff(orig_ops.get(w_idx))
    };

    let hint = if parsed.launch.row_width_hint > 0 {
        parsed.launch.row_width_hint
    } else if !has_orig_formed {
        let total = *orig_ops.first()?.composite_dims.get(1)?;
        let s = u64::from(parsed.streams);
        if !total.is_multiple_of(s) {
            return None;
        }
        u32::try_from(total / s).ok()?
    } else if parsed.backward {
        u32::try_from(*orig_ops.get(1)?.composite_dims.get(1)?).ok()?
    } else if parsed.has_weight {
        u32::try_from(*orig_ops.get(1)?.composite_dims.first()?).ok()?
    } else {
        u32::try_from(*orig_rets.first()?.composite_dims.get(1)?).ok()?
    };

    let orig_spec = MhcCollapsedNormSpec {
        target_sm: target.target_sm,
        io_dtype,
        streams: parsed.streams,
        has_weight: parsed.has_weight,
        weight_offset: parsed.weight_offset,
        after_cast: parsed.after_cast,
        backward: parsed.backward,
        has_read_cotangent: parsed.has_read_cotangent,
        accurate: parsed.launch.accurate,
        uses_pdl: parsed.launch.uses_pdl,
        threads_per_block: parsed.launch.threads_per_block,
        row_width_hint: hint,
    };
    let orig_opts = MhcCollapsedOptions {
        out_dtype: orig_out_dtype,
        weight_dtype,
        weight_first: parsed.weight_first,
        inverse_rounded: parsed.inverse_rounded,
    };
    let orig_hooks = CollapsedHooks {
        formed: parsed.formed.as_ref(),
        cotangent: parsed.cotangent.as_ref().map(|(p, o)| (p, o.as_slice())),
        epilogue: parsed.epilogue.as_ref(),
    };
    let mhc_scalars: &[KernelParamBinding] = if parsed.backward {
        &[]
    } else {
        &[KernelParamBinding::ScalarF32Bits(parsed.eps_bits)]
    };
    let orig_plan =
        plan_mhc_collapsed_norm_with_options(orig_spec, orig_opts, orig_hooks, target).ok()?;
    if !validate_abi_slots_with_scalars(&orig_plan.formal_abi, &orig_ops, &orig_rets, mhc_scalars, target) {
        return None;
    }

    // 1. Optional upstream `formed=` prologue replacing `operands[0]` (`streams[R, S*C]`).
    let new_formed = if !has_orig_formed {
        let streams_val = anchor_node.operands[0];
        let streams_grid = TileGrid::from_shape(graph.value_shape(streams_val))?;
        let extra_ops: Vec<ValueId> = anchor_node.operands[1..].to_vec();
        capture_private_parted_formed(
            graph,
            index,
            target,
            claimed,
            anchor_id,
            streams_val,
            &streams_grid,
            parsed.streams,
            &extra_ops,
        )
        .and_then(|pro| {
            let mut region_set: HashSet<NodeId> = pro.nodes.iter().copied().collect();
            region_set.insert(anchor_id);
            let saved = row_hook_saved_seconds(
                graph,
                index,
                target,
                streams_val,
                &pro.compiled.sides,
                &region_set,
            );
            (!options.use_cost_gate || saved > 0.0).then_some((pro, saved))
        })
    } else {
        None
    };

    // 2. Optional downstream forward `epilogue_hook=` or backward parted `hook=`/`hook_outs=`.
    let new_fwd_ep = if !parsed.backward && parsed.epilogue.is_none() {
        let y_val = anchor_node.results[0];
        let y_dt = graph.value_shape(y_val).dtype;
        TileGrid::from_shape(graph.value_shape(y_val))
            .and_then(|grid| compile_forward_norm_epilogue(ctx, anchor_id, y_val, &grid))
            .filter(|(_, compiled, _)| {
                // `after_cast` and `inverse_rounded` use `out_dtype` BEFORE `epilogue_hook`, so do
                // not silently change `out_dtype` under those modes.
                !(parsed.after_cast || parsed.inverse_rounded)
                    || compiled.outputs[0].dtype == y_dt
            })
    } else {
        None
    };

    let new_bwd_cot = if parsed.backward && parsed.cotangent.is_none() {
        let dstreams_val = anchor_node.results[0];
        TileGrid::from_shape(graph.value_shape(dstreams_val))
            .filter(|g| g.cols.is_multiple_of(u64::from(parsed.streams)))
            .and_then(|grid| {
                let (region, compiled) = compile_parted_row_hook(
                    graph,
                    index,
                    target,
                    claimed,
                    anchor_id,
                    dstreams_val,
                    &grid,
                    parsed.streams,
                )?;
                let saved = row_hook_saved_seconds(
                    graph,
                    index,
                    target,
                    dstreams_val,
                    &compiled.sides,
                    &region.region_set,
                );
                (!options.use_cost_gate || saved > 0.0).then_some((region, compiled, saved))
            })
    } else {
        None
    };

    if new_formed.is_none() && new_fwd_ep.is_none() && new_bwd_cot.is_none() {
        return None;
    }

    // Splice operands in exact `rows/pointwise.rs` ABI order:
    // - fwd: `[streams?, pre, w?, formed_sides..., epilogue_sides...]`
    // - bwd: `[streams?, pre, dy, msq, w?, dread?, formed_sides..., cotangent_sides..., epilogue_sides...]`
    let orig_base_len = if parsed.backward {
        usize::from(!has_orig_formed)
            + 3
            + usize::from(parsed.has_weight)
            + usize::from(parsed.has_read_cotangent)
    } else {
        usize::from(!has_orig_formed) + 1 + usize::from(parsed.has_weight)
    };
    let orig_ep_sides = parsed.epilogue.as_ref().map_or(0, |p| p.sides().len());

    let build_candidate = |use_formed: bool, use_downstream: bool| -> Option<Replacement> {
        let formed_arm = use_formed.then_some(new_formed.as_ref()).flatten();
        let fwd_ep_arm = use_downstream.then_some(new_fwd_ep.as_ref()).flatten();
        let bwd_cot_arm = use_downstream.then_some(new_bwd_cot.as_ref()).flatten();
        if formed_arm.is_none() && fwd_ep_arm.is_none() && bwd_cot_arm.is_none() {
            return None;
        }

        let mut operands = orig_ops.clone();
        let mut results = orig_rets.clone();
        let mut attrs = orig_attrs.to_vec();
        let mut replaced_nodes = vec![anchor_id];
        let mut estimated_saved_seconds = 0.0;

        if let Some((pro, saved)) = formed_arm {
            operands.remove(0);
            let insert_at = orig_base_len.checked_sub(1)?;
            operands.splice(insert_at..insert_at, pro.compiled.sides.iter().cloned());
            set_attr(&mut attrs, "formed", AttrVal::Str(pro.compiled.program.canonical()));
            replaced_nodes.extend(&pro.nodes);
            estimated_saved_seconds += *saved;
        }
        if formed_arm.is_some() || has_orig_formed {
            // Pin `io_dtype` explicitly whenever `formed` is present so removing `streams` or
            // widening `results[0]` on an existing weightless `formed` composite never shifts
            // `stage4_rows.rs` `io_dtype` inference.
            set_attr(&mut attrs, "io_dtype", AttrVal::Str(io_dtype.tag().to_owned()));
        }

        if let Some((region, compiled, saved)) = fwd_ep_arm {
            operands.extend(compiled.sides.iter().cloned());
            results[0] = compiled.outputs[0].clone();
            set_attr(&mut attrs, "epilogue_hook", AttrVal::Str(compiled.program.canonical()));
            replaced_nodes.extend(&region.nodes);
            estimated_saved_seconds += *saved;
        }

        let mut parsed_new_cot_outs: Option<Vec<CollapsedHookOut>> = None;
        if let Some((region, compiled, saved)) = bwd_cot_arm {
            let insert_at = operands.len().checked_sub(orig_ep_sides)?;
            operands.splice(insert_at..insert_at, compiled.sides.iter().cloned());
            // Hooked backward ABI omits `p_dstreams` (slot 0) and appends `hook_outs...`.
            results.remove(0);
            results.extend(compiled.outputs.iter().cloned());
            let hook_outs = vec!["parted"; compiled.outputs.len()].join(",");
            let cot_outs =
                CollapsedHookOut::parse_list(&hook_outs, &compiled.program, parsed.streams).ok()?;
            parsed_new_cot_outs = Some(cot_outs);
            set_attr(&mut attrs, "hook", AttrVal::Str(compiled.program.canonical()));
            set_attr(&mut attrs, "hook_outs", AttrVal::Str(hook_outs));
            replaced_nodes.extend(&region.nodes);
            estimated_saved_seconds += *saved;
        }

        replaced_nodes.sort_by_key(|nid| index.topo_pos.get(nid).copied().unwrap_or(usize::MAX));
        replaced_nodes.dedup();
        if !is_region_cycle_free(
            graph,
            index,
            &replaced_nodes,
            operands.iter().filter_map(|s| s.value),
        ) {
            return None;
        }

        let final_out_dtype = if parsed.backward {
            orig_out_dtype
        } else if let Some(dt) = parsed.explicit_out {
            (dt != io_dtype).then_some(dt)
        } else {
            opt_diff(results.first())
        };
        let fused_spec = MhcCollapsedNormSpec {
            accurate: options.accurate || orig_spec.accurate,
            ..orig_spec
        };
        let fused_opts = MhcCollapsedOptions { out_dtype: final_out_dtype, ..orig_opts };
        let fused_hooks = CollapsedHooks {
            formed: formed_arm.map(|(p, _)| &p.compiled.program).or(parsed.formed.as_ref()),
            cotangent: bwd_cot_arm
                .zip(parsed_new_cot_outs.as_ref())
                .map(|((_, c, _), outs)| (&c.program, outs.as_slice()))
                .or_else(|| parsed.cotangent.as_ref().map(|(p, o)| (p, o.as_slice()))),
            epilogue: fwd_ep_arm.map(|(_, c, _)| &c.program).or(parsed.epilogue.as_ref()),
        };
        let fused_plan =
            plan_mhc_collapsed_norm_with_options(fused_spec, fused_opts, fused_hooks, target).ok()?;
        if !validate_abi_slots_with_scalars(&fused_plan.formal_abi, &operands, &results, mhc_scalars, target) {
            return None;
        }
        if options.accurate {
            set_attr(&mut attrs, "accurate", AttrVal::Bool(true));
        }

        Some(Replacement::new(
            anchor_id,
            replaced_nodes,
            "rime.mhc_collapsed_norm",
            attrs,
            operands,
            results,
            estimated_saved_seconds,
        ))
    };

    let has_formed = new_formed.is_some();
    let has_downstream = new_fwd_ep.is_some() || new_bwd_cot.is_some();
    let order: &[(bool, bool)] = match (has_formed, has_downstream) {
        (true, true) => &[(true, true), (true, false), (false, true)],
        (true, false) => &[(true, false)],
        (false, true) => &[(false, true)],
        (false, false) => &[],
    };
    for &(use_formed, use_downstream) in order {
        if let Some(rep) = build_candidate(use_formed, use_downstream)
            && admit(&rep)
        {
            return Some(rep);
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn compile_parted_row_hook(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    claimed: &HashSet<NodeId>,
    anchor_id: NodeId,
    seed_val: ValueId,
    parted_grid: &TileGrid,
    lanes: u32,
) -> Option<(crate::hook_build::ForwardElementwiseRegion, crate::hook_build::CompiledHook)> {
    let region = collect_forward_elementwise_region_matching(
        graph,
        index,
        claimed,
        anchor_id,
        seed_val,
        |sh| parted_grid.matches_parted_grid(sh, lanes),
        |op| op.is_elementwise() || matches!(op, Op::Reshape),
        true,
    )?;
    if !region.nodes.iter().any(|&nid| !is_pure_view_node(graph, nid)) {
        return None;
    }
    let compiled = compile_parted_hook_subgraph(
        graph,
        index,
        parted_grid,
        lanes,
        seed_val,
        &region.compile_nodes,
        &region.outputs,
    )?;
    let lanes_u8 = u8::try_from(lanes).ok()?;
    if validate_row_program(&compiled.program, lanes_u8, target).is_err() {
        return None;
    }
    Some((region, compiled))
}

fn collect_row_hook_region(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    anchor_id: NodeId,
    seed_val: ValueId,
    grid: &TileGrid,
) -> Option<crate::hook_build::ForwardElementwiseRegion> {
    let region = collect_forward_elementwise_region(
        graph,
        index,
        claimed,
        anchor_id,
        seed_val,
        grid,
        |op| op.is_elementwise() || matches!(op, Op::Reshape),
        false,
    )?;
    region
        .nodes
        .iter()
        .any(|&nid| !is_pure_view_node(graph, nid))
        .then_some(region)
}

/// Returns `true` when `perm` swaps the last two equal `side` axes of `shape` while preserving
/// every leading axis in order (`[..., side, side] -> [..., side, side]`).
fn is_trailing_square_transpose(shape: &crate::ir::Shape, perm: &[usize], side: u64) -> bool {
    let rank = shape.rank();
    if rank < 2 || perm.len() != rank {
        return false;
    }
    if shape.dims[rank - 2] != side || shape.dims[rank - 1] != side {
        return false;
    }
    (0..rank - 2).all(|i| perm[i] == i) && perm[rank - 2] == rank - 1 && perm[rank - 1] == rank - 2
}

/// Walks upstream from `val` through pure `Op::Reshape`s preserving `dtype` and `rows * side * side`
/// elements to locate a trailing `[..., side, side]` `Op::Transpose`. Returns `(src_val, tr_id,
/// private_nodes, byte_size)` where `private_nodes` are the non-escaping path nodes (possibly
/// empty if the transpose is shared by another consumer).
fn match_upstream_square_transpose(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    anchor_id: NodeId,
    val: ValueId,
    rows: u64,
    side: u64,
) -> Option<(ValueId, NodeId, Vec<NodeId>, u64)> {
    let expected_elems = rows.checked_mul(side)?.checked_mul(side)?;
    let expected_dt = graph.value_shape(val).dtype;
    let mut cur = val;
    let mut chain = Vec::new();
    let mut visited = HashSet::new();
    loop {
        let (def_id, _) = index.producer_of(cur)?;
        if claimed.contains(&def_id) || !visited.insert(def_id) {
            return None;
        }
        let node = graph.node(def_id);
        if node.results.len() != 1 || node.operands.len() != 1 {
            return None;
        }
        let in_val = node.operands[0];
        let in_sh = graph.value_shape(in_val);
        if in_sh.dtype != expected_dt || in_sh.num_elements() != Some(expected_elems) {
            return None;
        }
        match &node.op {
            Op::Reshape => {
                chain.push(def_id);
                cur = in_val;
            }
            Op::Transpose { perm } if is_trailing_square_transpose(in_sh, perm, side) => {
                chain.push(def_id);
                let mut replaced_set: HashSet<NodeId> = [anchor_id].into_iter().collect();
                let mut private_nodes = Vec::new();
                for &nid in &chain {
                    let rval = graph.node(nid).results[0];
                    if !index.escapes(rval, &replaced_set) {
                        replaced_set.insert(nid);
                        private_nodes.push(nid);
                    } else {
                        break;
                    }
                }
                let byte_size = in_sh.byte_size().unwrap_or(0);
                return Some((in_val, def_id, private_nodes, byte_size));
            }
            _ => return None,
        }
    }
}

/// Walks downstream from `out_val` through single-consumer `Op::Reshape`s preserving `dtype` and
/// `rows * side * side` elements to locate a trailing `[..., side, side]` `Op::Transpose`. Returns
/// `(tr_out_val, path_nodes, byte_size)` when no intermediate node escapes outside the chain.
fn match_downstream_square_transpose(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    anchor_id: NodeId,
    out_val: ValueId,
    rows: u64,
    side: u64,
) -> Option<(ValueId, Vec<NodeId>, u64)> {
    let expected_elems = rows.checked_mul(side)?.checked_mul(side)?;
    let expected_dt = graph.value_shape(out_val).dtype;
    let mut cur = out_val;
    let mut path = Vec::new();
    let mut region: HashSet<NodeId> = [anchor_id].into_iter().collect();
    loop {
        let users = index.users_of(cur);
        if users.len() != 1 || graph.outputs.contains(&cur) {
            return None;
        }
        let uid = users[0];
        if claimed.contains(&uid) || !region.insert(uid) {
            return None;
        }
        let u = graph.node(uid);
        if u.results.len() != 1 || u.operands.len() != 1 {
            return None;
        }
        let ures = u.results[0];
        let ures_sh = graph.value_shape(ures);
        if ures_sh.dtype != expected_dt || ures_sh.num_elements() != Some(expected_elems) {
            return None;
        }
        match &u.op {
            Op::Reshape => {
                path.push(uid);
                cur = ures;
            }
            Op::Transpose { perm }
                if is_trailing_square_transpose(graph.value_shape(cur), perm, side) =>
            {
                path.push(uid);
                let byte_size = ures_sh.byte_size().unwrap_or(0);
                return Some((ures, path, byte_size));
            }
            _ => return None,
        }
    }
}

/// Absorbs trailing `[..., H, H]` comb transposes downstream of forward `rime.sinkhorn` and
/// upstream of backward `rime.sinkhorn` cotangents via `transpose_output = !orig`.
fn try_fuse_sinkhorn(
    ctx: RowHookCtx<'_>,
    anchor_id: NodeId,
    orig_attrs: &[(String, AttrVal)],
) -> Option<Replacement> {
    if has_duplicate_attrs(orig_attrs) {
        return None;
    }
    let (graph, index, target, options, claimed) =
        (ctx.graph, ctx.index, ctx.target, ctx.options, ctx.claimed);
    let anchor = graph.node(anchor_id);
    let (mut dim, mut iters, mut backward, mut transpose_output) = (None, None, None, false);
    let mut eps = 1e-6_f32;
    let mut launch = RowLaunchAttrs::default();
    for (k, v) in orig_attrs {
        if launch.parse_attr(k, v, true, false)? {
            continue;
        }
        match (k.as_str(), v) {
            ("dim", AttrVal::I64(x)) if *x > 0 => dim = u32::try_from(*x).ok(),
            ("iters", AttrVal::I64(x)) if *x > 0 => iters = u32::try_from(*x).ok(),
            ("backward", AttrVal::Bool(b)) => backward = Some(*b),
            ("transpose_output", AttrVal::Bool(b)) => transpose_output = *b,
            ("eps", AttrVal::F64(e)) => eps = *e as f32,
            _ => return None,
        }
    }
    let (dim, iters, backward) = (dim?, iters?, backward?);
    let hh = u64::from(dim).checked_mul(u64::from(dim))?;
    let expected_ops = if backward { 2 } else { 1 };
    if anchor.operands.len() != expected_ops || anchor.results.len() != 1 {
        return None;
    }
    let out_val = anchor.results[0];
    let out_sh = graph.value_shape(out_val);
    let io_dtype = out_sh.dtype.to_row_io_dtype()?;
    let total_elems = out_sh.num_elements()?;
    if total_elems == 0 || !total_elems.is_multiple_of(hh) {
        return None;
    }
    let rows = total_elems / hh;

    let spec = SinkhornSpec {
        target_sm: target.target_sm,
        io_dtype,
        dim,
        iters,
        backward,
        accurate: launch.accurate,
        uses_pdl: launch.uses_pdl,
        threads_per_block: launch.threads_per_block,
    };
    let orig_opts = SinkhornOptions { transpose_output };
    let new_opts = SinkhornOptions { transpose_output: !transpose_output };

    let (operands, results, replaced_nodes, saved_bytes, eliminated_launch) = if !backward {
        let (tr_out, path, bytes) = match_downstream_square_transpose(
            graph,
            index,
            claimed,
            anchor_id,
            out_val,
            rows,
            u64::from(dim),
        )?;
        let mut replaced = vec![anchor_id];
        replaced.extend(path);
        let ops = vec![SlotShape::bound(anchor.operands[0], out_sh.dtype, vec![rows, hh])];
        let rets = vec![SlotShape::bound(tr_out, out_sh.dtype, vec![rows, hh])];
        (ops, rets, replaced, bytes.saturating_mul(2), true)
    } else {
        let cot_val = anchor.operands[1];
        let (raw_cot, tr_id, private_nodes, bytes) = match_upstream_square_transpose(
            graph,
            index,
            claimed,
            anchor_id,
            cot_val,
            rows,
            u64::from(dim),
        )?;
        let tr_dead = private_nodes.contains(&tr_id);
        let mut replaced = vec![anchor_id];
        replaced.extend(private_nodes);
        let ops = vec![
            SlotShape::bound(anchor.operands[0], out_sh.dtype, vec![rows, hh]),
            SlotShape::bound(raw_cot, out_sh.dtype, vec![rows, hh]),
        ];
        let rets = vec![SlotShape::bound(out_val, out_sh.dtype, vec![rows, hh])];
        (ops, rets, replaced, if tr_dead { bytes.saturating_mul(2) } else { 0 }, tr_dead)
    };

    if !is_region_cycle_free(graph, index, &replaced_nodes, operands.iter().filter_map(|s| s.value)) {
        return None;
    }
    let orig_ops: Vec<SlotShape> = anchor
        .operands
        .iter()
        .map(|&v| SlotShape::bound(v, graph.value_shape(v).dtype, vec![rows, hh]))
        .collect();
    let orig_rets = vec![SlotShape::bound(out_val, out_sh.dtype, vec![rows, hh])];
    let free_scalars = [KernelParamBinding::ScalarF32Bits(eps.to_bits())];
    let orig_planned = plan_sinkhorn_with_options(spec, orig_opts, target).ok()?;
    if !validate_abi_slots_with_scalars(
        &orig_planned.formal_abi,
        &orig_ops,
        &orig_rets,
        &free_scalars,
        target,
    ) {
        return None;
    }
    let fused_planned = plan_sinkhorn_with_options(spec, new_opts, target).ok()?;
    if !validate_abi_slots_with_scalars(
        &fused_planned.formal_abi,
        &operands,
        &results,
        &free_scalars,
        target,
    ) {
        return None;
    }

    let bw = crate::dram_bytes_per_sec(target);
    let estimated_saved_seconds = if eliminated_launch {
        crate::kernel_launch_seconds(target) + saved_bytes as f64 / bw
    } else {
        // Still-live shared transpose: zero direct saving; central neutral admission (`lib.rs`)
        // breaks ties below any real DRAM/launch fusion.
        0.0
    };
    if options.use_cost_gate && estimated_saved_seconds < 0.0 {
        return None;
    }

    let mut attrs = orig_attrs.to_vec();
    set_attr(&mut attrs, "transpose_output", AttrVal::Bool(new_opts.transpose_output));
    Some(Replacement::new(
        anchor_id,
        replaced_nodes,
        "rime.sinkhorn",
        attrs,
        operands,
        results,
        estimated_saved_seconds,
    ))
}

/// Walks upstream from `v` through unclaimed pure `Op::Reshape`s (preserving element count and
/// dtype) and returns `(root, reshape_nodes_downstream_to_upstream)`.
fn strip_reshapes_with_path(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    mut v: ValueId,
) -> (ValueId, Vec<NodeId>) {
    let expected_dt = graph.value_shape(v).dtype;
    let Some(expected_elems) = graph.value_shape(v).num_elements() else {
        return (v, Vec::new());
    };
    let mut path = Vec::new();
    let mut visited = HashSet::new();
    while let Some((def_id, _)) = index.producer_of(v) {
        if claimed.contains(&def_id) || !visited.insert(def_id) {
            break;
        }
        let node = graph.node(def_id);
        if matches!(node.op, Op::Reshape) && node.operands.len() == 1 {
            let src = node.operands[0];
            let sh = graph.value_shape(src);
            if sh.dtype == expected_dt && sh.num_elements() == Some(expected_elems) {
                path.push(def_id);
                v = src;
                continue;
            }
        }
        break;
    }
    (v, path)
}

/// Strips upstream `Op::Reshape` and optional `target_dt -> F32` widening `Op::Convert` nodes from
/// `v`, returning `(raw_val, view_and_convert_nodes)` when the stripped value has `target_dt` and
/// `expected_elems`.
fn strip_reshape_and_widen(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    v: ValueId,
    target_dt: Dtype,
    expected_elems: u64,
) -> Option<(ValueId, Vec<NodeId>)> {
    let mut cur = v;
    let mut path = Vec::new();
    let mut visited = HashSet::new();
    loop {
        let sh = graph.value_shape(cur);
        if sh.num_elements() != Some(expected_elems) {
            return None;
        }
        if sh.dtype == target_dt {
            return Some((cur, path));
        }
        if sh.dtype != Dtype::F32 {
            return None;
        }
        let (def_id, _) = index.producer_of(cur)?;
        if claimed.contains(&def_id) || !visited.insert(def_id) {
            return None;
        }
        let node = graph.node(def_id);
        if node.operands.len() != 1 || node.results.len() != 1 {
            return None;
        }
        match node.op {
            Op::Reshape | Op::Convert => {
                path.push(def_id);
                cur = node.operands[0];
            }
            _ => return None,
        }
    }
}

/// Checks whether `dd` is a batched dot over `rows` leading batch elements contracting `cols`
/// trailing elements, returning `(lhs_free_prod, rhs_free_prod)` when both batch and contract
/// extents match cleanly.
fn match_batched_contract_dot(
    lhs_sh: &crate::ir::Shape,
    rhs_sh: &crate::ir::Shape,
    dd: &crate::ir::DotDims,
    rows: u64,
    cols: u64,
) -> Option<(u64, u64)> {
    if dd.lhs_batch.len() != dd.rhs_batch.len()
        || dd.lhs_contract.len() != dd.rhs_contract.len()
        || dd.lhs_batch.is_empty()
        || dd.lhs_contract.is_empty()
    {
        return None;
    }
    // Batch dims must be a contiguous leading prefix on both sides with matching shapes.
    let mut batch_prod = 1u64;
    for (i, (&lb, &rb)) in dd.lhs_batch.iter().zip(&dd.rhs_batch).enumerate() {
        if lb != i || rb != i {
            return None;
        }
        let d = *lhs_sh.dims.get(lb)?;
        if *rhs_sh.dims.get(rb)? != d {
            return None;
        }
        batch_prod = batch_prod.checked_mul(d)?;
    }
    if batch_prod != rows {
        return None;
    }
    // Contracting dims must be a contiguous trailing suffix on both sides with matching shapes.
    let l_cstart = lhs_sh.rank().checked_sub(dd.lhs_contract.len())?;
    let r_cstart = rhs_sh.rank().checked_sub(dd.rhs_contract.len())?;
    let mut contract_prod = 1u64;
    for (i, (&lc, &rc)) in dd.lhs_contract.iter().zip(&dd.rhs_contract).enumerate() {
        if lc != l_cstart + i || rc != r_cstart + i {
            return None;
        }
        let d = *lhs_sh.dims.get(lc)?;
        if *rhs_sh.dims.get(rc)? != d {
            return None;
        }
        contract_prod = contract_prod.checked_mul(d)?;
    }
    if contract_prod != cols {
        return None;
    }
    let lhs_free = lhs_sh.dims[dd.lhs_batch.len()..l_cstart]
        .iter()
        .try_fold(1u64, |acc, &d| acc.checked_mul(d))?;
    let rhs_free = rhs_sh.dims[dd.rhs_batch.len()..r_cstart]
        .iter()
        .try_fold(1u64, |acc, &d| acc.checked_mul(d))?;
    Some((lhs_free, rhs_free))
}

/// Finds a sole unclaimed `Reduce(Sum)` user of `src_val` (produced by `src_id`) whose F32 result
/// has `expected_elems` and satisfies `check(dims, red_sh)`, ensuring `src_val` does not escape.
fn find_private_f32_sum_reduce(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    src_id: NodeId,
    src_val: ValueId,
    expected_elems: u64,
    check: impl Fn(&[usize], &crate::ir::Shape) -> bool,
) -> Option<(NodeId, ValueId)> {
    for &rid in index.users_of(src_val) {
        if claimed.contains(&rid) {
            continue;
        }
        let rnode = graph.node(rid);
        let Op::Reduce { kind: ReduceKind::Sum, dims } = &rnode.op else {
            continue;
        };
        if rnode.results.len() != 1 {
            continue;
        }
        let red_val = rnode.results[0];
        let red_sh = graph.value_shape(red_val);
        if red_sh.dtype != Dtype::F32
            || red_sh.num_elements() != Some(expected_elems)
            || !check(dims, red_sh)
        {
            continue;
        }
        let pair: HashSet<NodeId> = [src_id, rid].into_iter().collect();
        if !index.escapes(src_val, &pair) {
            return Some((rid, red_val));
        }
    }
    None
}

/// Proves that `reduce_sum(mul(broadcast(bc_src, bc_dims), dv), red_dims)` evaluates
/// `dpost[r, s] = sum_{c=0..cols} raw_output[r, c] * dout[r, s, c]` for flat `[rows, streams, cols]`
/// `dv` and flat `[rows, cols]` `bc_src`, rejecting stream/batch swaps and size-1 batch broadcasts.
#[allow(clippy::too_many_arguments)]
fn match_dpost_broadcast_reduce(
    mul_sh: &crate::ir::Shape,
    bc_src_sh: &crate::ir::Shape,
    bc_dims: &[usize],
    red_dims: &[usize],
    red_sh: &crate::ir::Shape,
    rows: u64,
    streams: u64,
    cols: u64,
) -> bool {
    let k = mul_sh.rank();
    if bc_dims.len() != bc_src_sh.rank()
        || !bc_dims.windows(2).all(|w| w[0] < w[1])
        || bc_dims.last().is_some_and(|&a| a >= k)
    {
        return false;
    }
    let mut axis_read = vec![false; k];
    for (src_idx, &dst_axis) in bc_dims.iter().enumerate() {
        let sd = bc_src_sh.dims[src_idx];
        let md = mul_sh.dims[dst_axis];
        if sd != md && sd != 1 {
            return false;
        }
        if sd > 1 {
            axis_read[dst_axis] = true;
        }
    }
    if !red_dims.windows(2).all(|w| w[0] < w[1]) || red_dims.last().is_some_and(|&a| a >= k) {
        return false;
    }
    let mut axis_reduced = vec![false; k];
    for &a in red_dims {
        axis_reduced[a] = true;
    }
    let expected_red_dims: Vec<u64> = mul_sh
        .dims
        .iter()
        .enumerate()
        .filter_map(|(a, &d)| (!axis_reduced[a]).then_some(d))
        .collect();
    if red_sh.dims != expected_red_dims {
        return false;
    }
    for b_end in 0..=k {
        let Some(b_prod) = mul_sh.dims[..b_end]
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d))
        else {
            continue;
        };
        if b_prod != rows {
            continue;
        }
        if !(0..b_end).all(|a| mul_sh.dims[a] == 1 || (axis_read[a] && !axis_reduced[a])) {
            continue;
        }
        for c_start in b_end..=k {
            let Some(s_prod) = mul_sh.dims[b_end..c_start]
                .iter()
                .try_fold(1u64, |acc, &d| acc.checked_mul(d))
            else {
                continue;
            };
            let Some(c_prod) = mul_sh.dims[c_start..]
                .iter()
                .try_fold(1u64, |acc, &d| acc.checked_mul(d))
            else {
                continue;
            };
            if s_prod != streams || c_prod != cols {
                continue;
            }
            let stream_ok = (b_end..c_start)
                .all(|a| mul_sh.dims[a] == 1 || (!axis_read[a] && !axis_reduced[a]));
            let contract_ok = (c_start..k)
                .all(|a| mul_sh.dims[a] == 1 || (axis_read[a] && axis_reduced[a]));
            if stream_ok && contract_ok {
                return true;
            }
        }
    }
    false
}

/// Collects all `ValueId`s reachable downstream from `root` through `Op::Reshape` and optional
/// `io_dt -> F32` `Op::Convert` nodes (preserving total element count) in deterministic BFS order.
fn collect_dout_views(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    root: ValueId,
    expected_elems: u64,
) -> Vec<(ValueId, Vec<NodeId>)> {
    let mut views: Vec<(ValueId, Vec<NodeId>)> = vec![(root, Vec::new())];
    let mut seen: HashSet<ValueId> = [root].into_iter().collect();
    let mut head = 0usize;
    while head < views.len() {
        let (v, path) = views[head].clone();
        head += 1;
        let v_dt = graph.value_shape(v).dtype;
        for &uid in index.users_of(v) {
            if claimed.contains(&uid) {
                continue;
            }
            let u = graph.node(uid);
            if u.results.len() != 1 || u.operands.len() != 1 {
                continue;
            }
            let ures = u.results[0];
            let ures_sh = graph.value_shape(ures);
            if ures_sh.num_elements() != Some(expected_elems) {
                continue;
            }
            let ok = match u.op {
                Op::Reshape => ures_sh.dtype == v_dt,
                Op::Convert => ures_sh.dtype == Dtype::F32,
                _ => false,
            };
            if ok && seen.insert(ures) {
                let mut next = path.clone();
                next.push(uid);
                views.push((ures, next));
            }
        }
    }
    views
}

/// Fuses `rime.mhc_stream_mix` with:
/// 1. Upstream trailing `[..., S, S]` comb `Op::Transpose` on `p_mix` (`transpose_mix = !orig`),
/// 2. Forward downstream per-row sum-of-squares (`emit_squares = true`),
/// 3. Backward (`kind="mhc_residual_mix"`) sibling `dcomb` and `dpost` contractions into one
///    single-pass `emit_param_grads = true` launch (cutting 2 full `[R, S, D]` HBM reads + launches).
fn try_fuse_mhc_stream_mix(
    ctx: RowHookCtx<'_>,
    anchor_id: NodeId,
    orig_attrs: &[(String, AttrVal)],
    out_val: ValueId,
    grid: &TileGrid,
) -> Option<Replacement> {
    let RowHookCtx { graph, index, target, options, claimed } = ctx;
    if has_duplicate_attrs(orig_attrs) {
        return None;
    }
    let anchor = graph.node(anchor_id);
    let (mut kind, mut streams, mut backward) = (None, None, None);
    let (mut emit_squares, mut transpose_mix, mut emit_param_grads) = (false, false, false);
    let mut launch = RowLaunchAttrs::default();
    for (k, v) in orig_attrs {
        if launch.parse_attr(k, v, false, true)? {
            continue;
        }
        match (k.as_str(), v) {
            ("kind", AttrVal::Str(s)) => {
                kind = match s.as_str() {
                    "memory_blend" => Some(StreamMixKind::MemoryBlend),
                    "mhc_residual_mix" | "mhc" => Some(StreamMixKind::MhcResidualMix),
                    _ => return None,
                };
            }
            ("streams", AttrVal::I64(x)) if *x >= 1 => streams = u32::try_from(*x).ok(),
            ("backward", AttrVal::Bool(b)) => backward = Some(*b),
            ("emit_squares", AttrVal::Bool(b)) => emit_squares = *b,
            ("transpose_mix", AttrVal::Bool(b)) => transpose_mix = *b,
            ("emit_param_grads", AttrVal::Bool(b)) => emit_param_grads = *b,
            _ => return None,
        }
    }
    let (kind, streams, backward) = (kind?, streams?, backward?);
    let s_u64 = u64::from(streams);
    let ss_u64 = s_u64.checked_mul(s_u64)?;
    if !grid.cols.is_multiple_of(s_u64) {
        return None;
    }
    let rows = grid.rows;
    let cols = grid.cols / s_u64;
    let expected_ops = if !backward {
        4
    } else if emit_param_grads {
        5
    } else {
        3
    };
    let expected_rets = if !backward {
        1 + usize::from(emit_squares)
    } else if emit_param_grads {
        4
    } else {
        2
    };
    if anchor.operands.len() != expected_ops || anchor.results.len() != expected_rets {
        return None;
    }

    let io_val = anchor.operands[0];
    let io_dt = graph.value_shape(io_val).dtype;
    let io_dtype = io_dt.to_row_io_dtype()?;
    let br_dt = if backward {
        graph.value_shape(anchor.results[1]).dtype
    } else {
        graph.value_shape(anchor.operands[3]).dtype
    };
    let branch_dtype = br_dt.to_row_io_dtype()?;
    let spec = MhcStreamMixSpec {
        target_sm: target.target_sm,
        io_dtype,
        branch_dtype,
        kind,
        streams,
        backward,
        uses_pdl: launch.uses_pdl,
        threads_per_block: launch.threads_per_block,
        row_width_hint: if launch.row_width_hint > 0 {
            launch.row_width_hint
        } else {
            u32::try_from(cols).unwrap_or(0)
        },
    };
    let orig_opts = MhcStreamMixOptions { emit_squares, transpose_mix, emit_param_grads };

    // 1. Optional upstream `[..., S, S]` transpose unwrap on `p_mix` (operand 1).
    // When backward already emits `dmix` (`emit_param_grads = true`), toggling `transpose_mix`
    // also transposes `p_dmix`, so only unwrap `p_mix` when a matching downstream `[..., S, S]`
    // transpose on `result[2]` (`dmix`) is absorbed in the same rewrite.
    let mix_val = anchor.operands[1];
    let mut dmix_tr_out: Option<ValueId> = None;
    let mut dmix_tr_nodes: Vec<NodeId> = Vec::new();
    let mut dmix_tr_bytes = 0u64;
    let unwrapped_mix = if backward && emit_param_grads {
        if let Some(up) = match_upstream_square_transpose(
            graph, index, claimed, anchor_id, mix_val, rows, s_u64,
        ) && let Some((tr_out, tr_path, tr_bytes)) = match_downstream_square_transpose(
            graph,
            index,
            claimed,
            anchor_id,
            anchor.results[2],
            rows,
            s_u64,
        ) {
            dmix_tr_out = Some(tr_out);
            dmix_tr_nodes = tr_path;
            dmix_tr_bytes = tr_bytes;
            Some(up)
        } else {
            None
        }
    } else {
        match_upstream_square_transpose(
            graph, index, claimed, anchor_id, mix_val, rows, s_u64,
        )
    };
    let (new_mix_val, new_transpose_mix, mix_priv_nodes, mix_tr_dead, mix_tr_bytes) =
        if let Some((raw_mix, tr_id, priv_nodes, bytes)) = unwrapped_mix {
            let dead = priv_nodes.contains(&tr_id);
            (raw_mix, !transpose_mix, priv_nodes, dead, bytes)
        } else {
            (mix_val, transpose_mix, Vec::new(), false, 0)
        };

    let mut replaced_nodes = vec![anchor_id];
    replaced_nodes.extend(&mix_priv_nodes);
    replaced_nodes.extend(&dmix_tr_nodes);
    let mut saved_seconds = if new_transpose_mix != transpose_mix {
        let up_saved = if mix_tr_dead {
            crate::kernel_launch_seconds(target)
                + (mix_tr_bytes.saturating_mul(2) as f64) / crate::dram_bytes_per_sec(target)
        } else {
            0.0
        };
        let dn_saved = if dmix_tr_out.is_some() {
            crate::kernel_launch_seconds(target)
                + (dmix_tr_bytes.saturating_mul(2) as f64) / crate::dram_bytes_per_sec(target)
        } else {
            0.0
        };
        up_saved + dn_saved
    } else {
        0.0
    };

    // 2. Forward path: combine optional `transpose_mix` unwrap with optional `emit_squares` fusion.
    if !backward {
        let mut new_emit_squares = emit_squares;
        let mut results: Vec<SlotShape> = anchor
            .results
            .iter()
            .enumerate()
            .map(|(idx, &v)| {
                let dims = if idx == 0 { vec![rows, grid.cols] } else { vec![rows] };
                SlotShape::bound(v, graph.value_shape(v).dtype, dims)
            })
            .collect();

        if !emit_squares
            && let Some((sq_nodes, red_val, sq_saved)) =
                match_mhc_stream_mix_squares(ctx, anchor_id, out_val, grid)
            && (!options.use_cost_gate || sq_saved > 0.0)
        {
            replaced_nodes.extend(sq_nodes);
            results.push(SlotShape::bound(red_val, Dtype::F32, vec![rows]));
            new_emit_squares = true;
            saved_seconds += sq_saved;
        }
        if new_transpose_mix == transpose_mix && new_emit_squares == emit_squares {
            return None;
        }
        let operands = vec![
            SlotShape::bound(anchor.operands[0], io_dt, vec![rows, grid.cols]),
            SlotShape::bound(new_mix_val, Dtype::F32, vec![rows, ss_u64]),
            SlotShape::bound(anchor.operands[2], Dtype::F32, vec![rows, s_u64]),
            SlotShape::bound(anchor.operands[3], br_dt, vec![rows, cols]),
        ];
        if !is_region_cycle_free(graph, index, &replaced_nodes, operands.iter().filter_map(|s| s.value)) {
            return None;
        }
        let fused_opts = MhcStreamMixOptions {
            emit_squares: new_emit_squares,
            transpose_mix: new_transpose_mix,
            emit_param_grads: false,
        };
        let fused_planned = plan_mhc_stream_mix_with_options(spec, fused_opts, target).ok()?;
        if !validate_abi_slots(&fused_planned.formal_abi, &operands, &results, target) {
            return None;
        }
        if options.use_cost_gate && saved_seconds < 0.0 {
            return None;
        }
        let mut attrs = orig_attrs.to_vec();
        if new_emit_squares {
            set_attr(&mut attrs, "emit_squares", AttrVal::Bool(true));
        }
        if new_transpose_mix != transpose_mix {
            set_attr(&mut attrs, "transpose_mix", AttrVal::Bool(new_transpose_mix));
        }
        return Some(Replacement::new(
            anchor_id,
            replaced_nodes,
            "rime.mhc_stream_mix",
            attrs,
            operands,
            results,
            saved_seconds,
        ));
    }

    // 3. Backward path: combine optional `transpose_mix` unwrap with sibling `dcomb`+`dpost` fusion.

    let mut new_emit_param_grads = emit_param_grads;
    let mut operands = vec![
        SlotShape::bound(anchor.operands[0], io_dt, vec![rows, grid.cols]),
        SlotShape::bound(new_mix_val, Dtype::F32, vec![rows, ss_u64]),
        SlotShape::bound(anchor.operands[2], Dtype::F32, vec![rows, s_u64]),
    ];
    if emit_param_grads {
        operands.push(SlotShape::bound(anchor.operands[3], io_dt, vec![rows, grid.cols]));
        operands.push(SlotShape::bound(anchor.operands[4], br_dt, vec![rows, cols]));
    }
    let mut results = vec![
        SlotShape::bound(anchor.results[0], io_dt, vec![rows, grid.cols]),
        SlotShape::bound(anchor.results[1], br_dt, vec![rows, cols]),
    ];
    if emit_param_grads {
        results.push(SlotShape::bound(
            dmix_tr_out.unwrap_or(anchor.results[2]),
            Dtype::F32,
            vec![rows, ss_u64],
        ));
        results.push(SlotShape::bound(anchor.results[3], Dtype::F32, vec![rows, s_u64]));
    }

    if !emit_param_grads && matches!(kind, StreamMixKind::MhcResidualMix) {
        let total_sd = rows.checked_mul(grid.cols)?;
        let total_d = rows.checked_mul(cols)?;
        let (dout_root, io_reshape_path) = strip_reshapes_with_path(graph, index, claimed, io_val);
        let dout_views = collect_dout_views(graph, index, claimed, dout_root, total_sd);

        struct ParamGradMatch {
            node: NodeId,
            res: ValueId,
            raw_input: ValueId,
            dv_path: Vec<NodeId>,
            other_path: Vec<NodeId>,
        }
        let mut dcomb_match: Option<ParamGradMatch> = None;
        let mut dpost_match: Option<ParamGradMatch> = None;

        for (dv, dv_path) in &dout_views {
            let dv = *dv;
            for &uid in index.users_of(dv) {
                if claimed.contains(&uid) || uid == anchor_id {
                    continue;
                }
                let u = graph.node(uid);
                if u.operands.len() != 2 || u.results.len() != 1 {
                    continue;
                }
                if let Op::Binary(BinaryOp::Mul) = &u.op {
                    // `dpost` lowered as `reduce_sum(mul(broadcast(output), dout), dims=contract)`.
                    if dpost_match.is_some() {
                        continue;
                    }
                    let mul_val = u.results[0];
                    let mul_sh = graph.value_shape(mul_val);
                    if mul_sh.dtype != Dtype::F32 || mul_sh.num_elements() != Some(total_sd) {
                        continue;
                    }
                    let other_op = if u.operands[0] == dv && u.operands[1] != dv {
                        u.operands[1]
                    } else if u.operands[1] == dv && u.operands[0] != dv {
                        u.operands[0]
                    } else {
                        continue;
                    };
                    if graph.value_shape(dv).dims != mul_sh.dims
                        || graph.value_shape(other_op).dims != mul_sh.dims
                    {
                        continue;
                    }
                    let Some((bc_id, _)) = index.producer_of(other_op) else { continue };
                    if claimed.contains(&bc_id) {
                        continue;
                    }
                    let bc_node = graph.node(bc_id);
                    let Op::Broadcast { dims: bc_dims } = &bc_node.op else { continue };
                    if bc_node.operands.len() != 1 {
                        continue;
                    }
                    let bc_src = bc_node.operands[0];
                    let bc_src_sh = graph.value_shape(bc_src);
                    if bc_src_sh.num_elements() != Some(total_d) {
                        continue;
                    }
                    let Some((raw_output, mut out_path)) =
                        strip_reshape_and_widen(graph, index, claimed, bc_src, br_dt, total_d)
                    else {
                        continue;
                    };
                    out_path.push(bc_id);
                    out_path.push(uid);
                    if let Some((rid, red_val)) = find_private_f32_sum_reduce(
                        graph,
                        index,
                        claimed,
                        uid,
                        mul_val,
                        rows * s_u64,
                        |dims, red_sh| {
                            match_dpost_broadcast_reduce(
                                mul_sh, bc_src_sh, bc_dims, dims, red_sh, rows, s_u64, cols,
                            )
                        },
                    ) {
                        dpost_match = Some(ParamGradMatch {
                            node: rid,
                            res: red_val,
                            raw_input: raw_output,
                            dv_path: dv_path.clone(),
                            other_path: out_path,
                        });
                    }
                    continue;
                }
                let Op::Dot(dd) = &u.op else {
                    continue;
                };
                let res_val = u.results[0];
                let res_sh = graph.value_shape(res_val);
                if res_sh.dtype != Dtype::F32 {
                    continue;
                }
                let lhs = u.operands[0];
                let rhs = u.operands[1];
                let Some((lhs_free, rhs_free)) = match_batched_contract_dot(
                    graph.value_shape(lhs),
                    graph.value_shape(rhs),
                    dd,
                    rows,
                    cols,
                ) else {
                    continue;
                };
                if dcomb_match.is_none()
                    && lhs_free == s_u64
                    && rhs_free == s_u64
                    && res_sh.num_elements() == Some(rows * ss_u64)
                {
                    // `dcomb`: `dot(streams, dout)` => `[from, to]` (`transpose_mix == true`),
                    // `dot(dout, streams)` => `[to, from]` (`transpose_mix == false`).
                    let (other_val, dot_is_transposed) = if rhs == dv && lhs != dv {
                        (lhs, true)
                    } else if lhs == dv && rhs != dv {
                        (rhs, false)
                    } else {
                        continue;
                    };
                    if dot_is_transposed != new_transpose_mix {
                        continue;
                    }
                    if let Some((raw_streams, other_path)) = strip_reshape_and_widen(
                        graph,
                        index,
                        claimed,
                        other_val,
                        io_dt,
                        total_sd,
                    ) {
                        dcomb_match = Some(ParamGradMatch {
                            node: uid,
                            res: res_val,
                            raw_input: raw_streams,
                            dv_path: dv_path.clone(),
                            other_path,
                        });
                    }
                } else if dpost_match.is_none()
                    && Some(uid) != dcomb_match.as_ref().map(|m| m.node)
                    && ((lhs_free == 1 && rhs_free == s_u64) || (lhs_free == s_u64 && rhs_free == 1))
                    && res_sh.num_elements() == Some(rows * s_u64)
                {
                    // `dpost`: `dot(output, dout)` or `dot(dout, output)` -> `[..., S]`.
                    let other_val = if rhs == dv && rhs_free == s_u64 && lhs != dv {
                        lhs
                    } else if lhs == dv && lhs_free == s_u64 && rhs != dv {
                        rhs
                    } else {
                        continue;
                    };
                    if let Some((raw_output, other_path)) = strip_reshape_and_widen(
                        graph,
                        index,
                        claimed,
                        other_val,
                        br_dt,
                        total_d,
                    ) {
                        dpost_match = Some(ParamGradMatch {
                            node: uid,
                            res: res_val,
                            raw_input: raw_output,
                            dv_path: dv_path.clone(),
                            other_path,
                        });
                    }
                }
            }
        }

        if let (Some(dc), Some(dp)) = (dcomb_match, dpost_match) {
            let mut cand_replaced = replaced_nodes.clone();
            cand_replaced.push(dc.node);
            cand_replaced.push(dp.node);
            let mut cand_set: HashSet<NodeId> = cand_replaced.iter().copied().collect();
            let mut cand_ops = operands.clone();
            // Bind the stripped `dout_root` directly so private anchor-side reshapes on `dout`
            // (e.g. `dout [R,S,D] -> reshape [R,S*D] -> reshape [R,S,D]`) prune cleanly without
            // dangling operand producers.
            cand_ops[0] = SlotShape::bound(dout_root, io_dt, vec![rows, grid.cols]);
            cand_ops.push(SlotShape::bound(dc.raw_input, io_dt, vec![rows, grid.cols]));
            cand_ops.push(SlotShape::bound(dp.raw_input, br_dt, vec![rows, cols]));
            let bound_inputs: HashSet<ValueId> =
                cand_ops.iter().filter_map(|s| s.value).collect();
            let mut aux_candidates: Vec<NodeId> = Vec::new();
            for path in [&io_reshape_path, &dc.dv_path, &dp.dv_path, &dc.other_path, &dp.other_path]
            {
                for &nid in path {
                    if !cand_set.contains(&nid) && !aux_candidates.contains(&nid) {
                        aux_candidates.push(nid);
                    }
                }
            }
            // Fixed-point dead-view prune: removes dead reshapes/widens in reverse dependency
            // order regardless of path direction while preserving any bound region operand.
            loop {
                let mut added = false;
                for &nid in &aux_candidates {
                    if cand_set.contains(&nid) {
                        continue;
                    }
                    let rval = graph.node(nid).results[0];
                    if !bound_inputs.contains(&rval) && !index.escapes(rval, &cand_set) {
                        cand_set.insert(nid);
                        cand_replaced.push(nid);
                        added = true;
                    }
                }
                if !added {
                    break;
                }
            }
            if is_region_cycle_free(
                graph,
                index,
                &cand_replaced,
                cand_ops.iter().filter_map(|s| s.value),
            ) {
                let mut cand_rets = results.clone();
                cand_rets.push(SlotShape::bound(dc.res, Dtype::F32, vec![rows, ss_u64]));
                cand_rets.push(SlotShape::bound(dp.res, Dtype::F32, vec![rows, s_u64]));
                let fused_opts = MhcStreamMixOptions {
                    emit_squares: false,
                    transpose_mix: new_transpose_mix,
                    emit_param_grads: true,
                };
                if let Ok(fused_planned) = plan_mhc_stream_mix_with_options(spec, fused_opts, target)
                    && validate_abi_slots(&fused_planned.formal_abi, &cand_ops, &cand_rets, target)
                    && let (Ok(rows_u32), Ok(cols_u32)) = (u32::try_from(rows), u32::try_from(cols))
                {
                    let bare_opts = MhcStreamMixOptions {
                        emit_squares: false,
                        transpose_mix: new_transpose_mix,
                        emit_param_grads: false,
                    };
                    let bare_fused_delta = resolve_row_plan_seconds(
                        RowPriceSpec::MhcStreamMix(spec, bare_opts),
                        rows_u32,
                        cols_u32,
                        &target,
                    )
                    .ok()
                    .zip(
                        resolve_row_plan_seconds(
                            RowPriceSpec::MhcStreamMix(spec, fused_opts),
                            rows_u32,
                            cols_u32,
                            &target,
                        )
                        .ok(),
                    );
                    if let Some(((_, bare_s), (_, fused_s))) = bare_fused_delta {
                        let dout_bytes = graph.value_shape(io_val).byte_size().unwrap_or(0);
                        let lanes_bytes = graph.value_shape(dc.raw_input).byte_size().unwrap_or(0);
                        let br_bytes = graph.value_shape(dp.raw_input).byte_size().unwrap_or(0);
                        let bw = crate::dram_bytes_per_sec(target);
                        // Eliminated sibling dot-general launches: 2 launches + 2× `dout` reads +
                        // `lanes` and `fwd_br` reads (charged against the real bare→fused delta).
                        let elim_s = 2.0 * crate::kernel_launch_seconds(target)
                            + (dout_bytes
                                .saturating_mul(2)
                                .saturating_add(lanes_bytes)
                                .saturating_add(br_bytes) as f64)
                                / bw;
                        let pg_saved = (bare_s + elim_s) - fused_s;
                        if !options.use_cost_gate || pg_saved > 0.0 {
                            replaced_nodes = cand_replaced;
                            operands = cand_ops;
                            results = cand_rets;
                            new_emit_param_grads = true;
                            saved_seconds += pg_saved;
                        }
                    }
                }
            }
        }
    }

    if new_transpose_mix == transpose_mix && new_emit_param_grads == emit_param_grads {
        return None;
    }
    if !is_region_cycle_free(graph, index, &replaced_nodes, operands.iter().filter_map(|s| s.value)) {
        return None;
    }
    let fused_opts = MhcStreamMixOptions {
        emit_squares: false,
        transpose_mix: new_transpose_mix,
        emit_param_grads: new_emit_param_grads,
    };
    let orig_planned = plan_mhc_stream_mix_with_options(spec, orig_opts, target).ok()?;
    let orig_ops: Vec<SlotShape> = anchor
        .operands
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let dims = match i {
                0 | 3 => vec![rows, grid.cols],
                1 => vec![rows, ss_u64],
                2 => vec![rows, s_u64],
                _ => vec![rows, cols],
            };
            SlotShape::bound(v, graph.value_shape(v).dtype, dims)
        })
        .collect();
    let orig_rets: Vec<SlotShape> = anchor
        .results
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let dims = match i {
                0 => vec![rows, grid.cols],
                1 => vec![rows, cols],
                2 => vec![rows, ss_u64],
                _ => vec![rows, s_u64],
            };
            SlotShape::bound(v, graph.value_shape(v).dtype, dims)
        })
        .collect();
    if !validate_abi_slots(&orig_planned.formal_abi, &orig_ops, &orig_rets, target) {
        return None;
    }
    let fused_planned = plan_mhc_stream_mix_with_options(spec, fused_opts, target).ok()?;
    if !validate_abi_slots(&fused_planned.formal_abi, &operands, &results, target) {
        return None;
    }
    if options.use_cost_gate && saved_seconds < 0.0 {
        return None;
    }
    let mut attrs = orig_attrs.to_vec();
    if new_transpose_mix != transpose_mix {
        set_attr(&mut attrs, "transpose_mix", AttrVal::Bool(new_transpose_mix));
    }
    if new_emit_param_grads {
        set_attr(&mut attrs, "emit_param_grads", AttrVal::Bool(true));
    }
    Some(Replacement::new(
        anchor_id,
        replaced_nodes,
        "rime.mhc_stream_mix",
        attrs,
        operands,
        results,
        saved_seconds,
    ))
}

/// Matches downstream per-row FP32 sum of squares (`reduce_sum(mul(wide, wide), axis=trailing)`
/// through optional reshapes and F32 cast) of `rime.mhc_stream_mix(backward=false)`.
fn match_mhc_stream_mix_squares(
    ctx: RowHookCtx<'_>,
    anchor_id: NodeId,
    out_val: ValueId,
    grid: &TileGrid,
) -> Option<(Vec<NodeId>, ValueId, f64)> {
    let RowHookCtx { graph, index, target, claimed, .. } = ctx;
    let rows = grid.rows;
    let total_elems = rows.checked_mul(grid.cols)?;

    // BFS forward through reshapes and optional widen-to-F32 to locate `sq = wide * wide` -> `reduce_sum(sq)`.
    // Preserve any intermediate `reshape`/`convert` node that escapes to another consumer (like `dot(flat, fn.T)`).
    let mut stack: Vec<(ValueId, Vec<NodeId>)> = vec![(out_val, Vec::new())];
    let mut seen_vals: HashSet<ValueId> = HashSet::from([out_val]);
    let mut matched: Option<(Vec<NodeId>, NodeId, NodeId, ValueId)> = None;

    'search: while let Some((val, path)) = stack.pop() {
        let val_sh = graph.value_shape(val);
        for &uid in index.users_of(val) {
            if claimed.contains(&uid) {
                continue;
            }
            let u = graph.node(uid);
            if u.results.len() != 1 {
                continue;
            }
            let ures = u.results[0];
            let ures_sh = graph.value_shape(ures);
            match &u.op {
                Op::Reshape if ures_sh.num_elements() == Some(total_elems) && ures_sh.dtype == val_sh.dtype => {
                    if seen_vals.insert(ures) {
                        let mut next = path.clone();
                        next.push(uid);
                        stack.push((ures, next));
                    }
                }
                Op::Convert if ures_sh.dtype == Dtype::F32 && ures_sh.dims == val_sh.dims => {
                    if seen_vals.insert(ures) {
                        let mut next = path.clone();
                        next.push(uid);
                        stack.push((ures, next));
                    }
                }
                Op::Binary(BinaryOp::Mul)
                    if val_sh.dtype == Dtype::F32
                        && u.operands.len() == 2
                        && u.operands[0] == val
                        && u.operands[1] == val =>
                {
                    // Find a `Reduce(Sum)` collapsing the trailing `grid.cols` elements per row.
                    if let Some((rid, red_val)) = find_private_f32_sum_reduce(
                        graph,
                        index,
                        claimed,
                        uid,
                        ures,
                        rows,
                        |dims, _| {
                            let rank = ures_sh.rank();
                            let mut sorted_dims = dims.to_vec();
                            sorted_dims.sort_unstable();
                            sorted_dims.dedup();
                            let expected_start = rank.checked_sub(sorted_dims.len());
                            let is_trailing = expected_start.is_some_and(|st| {
                                sorted_dims.iter().enumerate().all(|(i, &ax)| ax == st + i)
                            });
                            let reduced_prod = sorted_dims
                                .iter()
                                .try_fold(1u64, |acc, &ax| {
                                    ures_sh.dims.get(ax).and_then(|&d| acc.checked_mul(d))
                                });
                            is_trailing && reduced_prod == Some(grid.cols)
                        },
                    ) {
                        matched = Some((path, uid, rid, red_val));
                        break 'search;
                    }
                }
                _ => {}
            }
        }
    }

    let (path, sq_id, red_id, red_val) = matched?;
    // Keep only private path nodes (walking backward from `sq_id` so we don't delete a shared
    // `flat = convert(reshape(out_val))` read by `dot(flat, fn.T)`).
    let mut replaced_set: HashSet<NodeId> = [anchor_id, sq_id, red_id].into_iter().collect();
    let mut extra_nodes = Vec::new();
    let mut private_path = Vec::new();
    for &pid in path.iter().rev() {
        let pval = graph.node(pid).results[0];
        if !index.escapes(pval, &replaced_set) {
            replaced_set.insert(pid);
            private_path.push(pid);
        }
    }
    private_path.reverse();
    extra_nodes.extend(private_path);
    extra_nodes.push(sq_id);
    extra_nodes.push(red_id);

    let out_bytes = graph.value_shape(out_val).byte_size().unwrap_or(0);
    let sq_out_bytes = rows.saturating_mul(4);
    let bw = crate::dram_bytes_per_sec(target);
    let estimated_saved_seconds =
        crate::kernel_launch_seconds(target) + (out_bytes as f64 - sq_out_bytes as f64) / bw;
    Some((extra_nodes, red_val, estimated_saved_seconds))
}

fn try_hook_row_norm_bwd(
    ctx: RowHookCtx<'_>,
    anchor_id: NodeId,
    orig_attrs: &[(String, AttrVal)],
    dx_val: ValueId,
    grid: &TileGrid,
) -> Option<Replacement> {
    let RowHookCtx { graph, index, target, options, claimed } = ctx;
    let region = collect_row_hook_region(graph, index, claimed, anchor_id, dx_val, grid)?;

    // `rows/norm.rs` already rounds `dx` to `io_dtype` before feeding hook lane 0.
    let compiled = compile_hook_subgraph(
        graph,
        index,
        grid,
        &[dx_val],
        &region.compile_nodes,
        &region.outputs,
        false,
    )?;
    // Validate against Rime's real row-hook contract (lane kind, FP8 target support, side rank).
    if validate_row_program(&compiled.program, 1, target).is_err() {
        return None;
    }

    let anchor_node = graph.node(anchor_id);
    let mut operands = graph.bound_slots(&anchor_node.operands);
    operands.extend(compiled.sides.iter().cloned());

    // Exact `rime.row_norm_bwd` hooked ABI (`rows/norm.rs`):
    // - when `dx` escapes: `[dx, original non-dx results..., hook_outs...]`,
    // - when `dx` is private to the hook: `omit_dx = true`, `[original non-dx results..., hook_outs...]`
    //   so no dead `p_dx` buffer is allocated or written.
    let dx_escapes = index.escapes(dx_val, &region.region_set);
    let dx_shape = graph.value_shape(dx_val);
    let mut results = Vec::with_capacity(
        usize::from(dx_escapes) + anchor_node.results.len().saturating_sub(1) + compiled.outputs.len(),
    );
    if dx_escapes {
        results.push(SlotShape::bound(dx_val, dx_shape.dtype, vec![grid.rows, grid.cols]));
    }
    results.extend(graph.bound_slots(&anchor_node.results[1..]));
    results.extend(compiled.outputs.iter().cloned());

    let mut attrs: Vec<(String, AttrVal)> = orig_attrs
        .iter()
        .filter(|(k, _)| k != "omit_dx")
        .cloned()
        .collect();
    attrs.push(("hook".to_owned(), AttrVal::Str(compiled.program.canonical())));
    if !dx_escapes {
        attrs.push(("omit_dx".to_owned(), AttrVal::Bool(true)));
    }

    let mut replaced_nodes = vec![anchor_id];
    replaced_nodes.extend(&region.nodes);

    let estimated_saved_seconds = row_hook_saved_seconds(
        graph,
        index,
        target,
        dx_val,
        &compiled.sides,
        &region.region_set,
    );
    if options.use_cost_gate && estimated_saved_seconds <= 0.0 {
        return None;
    }

    Some(Replacement::new(
        anchor_id,
        replaced_nodes,
        "rime.row_norm_bwd",
        attrs,
        operands,
        results,
        estimated_saved_seconds,
    ))
}

fn row_hook_saved_seconds(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    primary_val: ValueId,
    sides: &[SlotShape],
    region_set: &HashSet<NodeId>,
) -> f64 {
    let primary_bytes = graph.value_shape(primary_val).byte_size().unwrap_or(0);
    let saved_bytes = if !index.escapes(primary_val, region_set) {
        primary_bytes.saturating_mul(2)
    } else {
        primary_bytes
    };
    let mut seen_severed: HashSet<ValueId> = HashSet::new();
    let mut only_region_memo: std::collections::HashMap<ValueId, bool> =
        std::collections::HashMap::new();
    let (severed_bytes, severed_cnt) = severed_side_materialization_cost(
        graph,
        index,
        sides,
        region_set,
        &mut seen_severed,
        &mut only_region_memo,
    );
    let bw = crate::dram_bytes_per_sec(target);
    let launch_s = if severed_cnt == 0 { crate::kernel_launch_seconds(target) } else { 0.0 };
    launch_s + (saved_bytes as f64 - severed_bytes as f64) / bw
}
