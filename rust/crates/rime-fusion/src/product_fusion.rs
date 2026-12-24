//! Product-region prologue and epilogue fusion into hooked `rime.gemm` composites.
//!
//! Replaces Python `src/dew/algebra/fusion.py`:
//! - Anchors on `Op::Dot` (contiguous leading row dims `[*row_dims, K] @ [K, N]` or `[N, K]`).
//! - Walks backwards from A and B to absorb fusible entrywise/cast/broadcast/scale/`inv_rms`
//!   prologues into `prologue_a` / `prologue_b` (`hooks::Program`), keeping shared producers intact
//!   for external readers and marking private producers as replaced.
//! - Walks forwards from the dot result to absorb fusible elementwise/bias/residual/activation/cast
//!   consumers (and multi-output escaping intermediates) into `hook` (`hooks::Program`), with strict
//!   cycle-freedom verification (`GraphIndex::reaches_any`).
//! - Checks real target legality via `plan_stage4_gemm_hooked` and prices fused vs unfused via
//!   `rime_ptx::codegen::cost::gemm_plan_seconds` (CM02) + eliminated intermediate DRAM traffic.

use std::collections::{HashSet, VecDeque};

use rime_ptx::codegen::cost::gemm_plan_seconds;
use rime_ptx::codegen::gemm::epilogue::GemmEpilogueScales;
use rime_ptx::codegen::gemm::hooked::{Hooks, Read, Stored};
use rime_ptx::codegen::gemm::persistent::{Stage4GemmSpec, plan_stage4_gemm_hooked};
use rime_ptx::codegen::gemm::plan::{
    GemmEpilogue, GemmGatherMode, GemmKernelKind, GemmOutputDType, GemmPlanRequest, GemmScaleMode,
};
use rime_ptx::codegen::ir::MmaDType;
use rime_ptx::codegen::legalize::NvidiaTargetFacts;

use crate::RewriteOptions;
use crate::hook_build::{CompiledHook, TileGrid, compile_hook_subgraph};
use crate::ir::{
    AttrVal, DotDims, Dtype, Graph, GraphIndex, NodeId, Op, Replacement, SlotShape, ValueId,
};

/// Maximum prologue or epilogue nodes absorbed into one GEMM hook.
const MAX_HOOK_NODES: usize = 32;

/// Parsed 2D dense matrix multiplication geometry extracted from an `Op::Dot`.
struct DenseMatmul {
    a_val: ValueId,
    b_val: ValueId,
    out_val: ValueId,
    m: u64,
    n: u64,
    k: u64,
    row_dims: Vec<u64>,
    b_kn: bool,
    mma_dtype: MmaDType,
}

/// Fuses eligible `Op::Dot` regions in `graph` into `rime.gemm` replacements.
pub fn fuse_products(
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
        let Op::Dot(dims) = &node.op else {
            continue;
        };
        let Some(mm) = match_dense_matmul(graph, node.id, dims) else {
            continue;
        };
        if let Some(rep) = try_fuse_matmul(graph, index, target, options, admit, claimed, node.id, &mm) {
            for &nid in &rep.replaced_nodes {
                claimed.insert(nid);
            }
            out.push(rep);
        }
    }
    out
}

fn match_dense_matmul(graph: &Graph, dot_id: NodeId, dims: &DotDims) -> Option<DenseMatmul> {
    let node = graph.node(dot_id);
    if node.operands.len() != 2 || node.results.len() != 1 {
        return None;
    }
    if !dims.lhs_batch.is_empty() || !dims.rhs_batch.is_empty() {
        return None;
    }
    let a_val = node.operands[0];
    let b_val = node.operands[1];
    let out_val = node.results[0];
    let a_shape = graph.value_shape(a_val);
    let b_shape = graph.value_shape(b_val);
    let out_shape = graph.value_shape(out_val);

    if a_shape.dtype != b_shape.dtype {
        return None;
    }
    let mma_dtype = a_shape.dtype.to_mma_dtype()?;
    // Support standard contiguous row axes: A = [*row_dims, K], B = [K, N] or [N, K].
    if a_shape.rank() < 2 || b_shape.rank() != 2 {
        return None;
    }
    if dims.lhs_contract.as_slice() != [a_shape.rank() - 1] {
        return None;
    }
    let b_kn = match dims.rhs_contract.as_slice() {
        [0] => true,
        [1] => false,
        _ => return None,
    };
    let k = a_shape.dims[a_shape.rank() - 1];
    let (bk, n) = if b_kn { (b_shape.dims[0], b_shape.dims[1]) } else { (b_shape.dims[1], b_shape.dims[0]) };
    if bk != k || k == 0 || n == 0 {
        return None;
    }
    let row_dims = a_shape.dims[..a_shape.rank() - 1].to_vec();
    let m = row_dims.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d))?;
    if m == 0 {
        return None;
    }
    let expected_out_elems = m.checked_mul(n)?;
    if out_shape.num_elements() != Some(expected_out_elems) {
        return None;
    }
    Some(DenseMatmul { a_val, b_val, out_val, m, n, k, row_dims, b_kn, mma_dtype })
}

struct PrologueCapture {
    root_val: ValueId,
    root_stored: Stored,
    hook: CompiledHook,
    /// Nodes inside the prologue subgraph (subset that is private can be deleted on splice).
    all_nodes: Vec<NodeId>,
    /// Eliminated intermediate bytes (from private nodes only).
    saved_bytes: u64,
}

struct EpilogueCapture {
    hook: CompiledHook,
    nodes: Vec<NodeId>,
    saved_bytes: u64,
}

#[allow(clippy::too_many_arguments)]
fn try_fuse_matmul(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
    admit: &dyn Fn(&Replacement) -> bool,
    claimed: &HashSet<NodeId>,
    dot_id: NodeId,
    mm: &DenseMatmul,
) -> Option<Replacement> {
    let a_grid = TileGrid { rows: mm.m, cols: mm.k, row_dims: mm.row_dims.clone() };
    let b_grid = if mm.b_kn {
        TileGrid::from_2d(mm.k, mm.n)
    } else {
        TileGrid::from_2d(mm.n, mm.k)
    };
    let out_grid = TileGrid { rows: mm.m, cols: mm.n, row_dims: mm.row_dims.clone() };

    let pro_a = capture_prologue(graph, index, claimed, dot_id, mm.a_val, &a_grid, mm.mma_dtype);
    let pro_b = if !mm.b_kn {
        // B prologues require B staged as it lies (K-minor / NK layout).
        capture_prologue(graph, index, claimed, dot_id, mm.b_val, &b_grid, mm.mma_dtype)
    } else {
        None
    };
    let epi = capture_epilogue(graph, index, claimed, dot_id, mm.out_val, &out_grid);

    // Search the cleanest admitted subset (full -> drop pro_b -> drop pro_a -> epilogue only ->
    // prologues only -> bare GEMM), matching `fusion.py`'s variant search.
    let variants: [(bool, bool, bool); 6] = [
        (true, true, true),
        (true, false, true),
        (false, true, true),
        (false, false, true),
        (true, true, false),
        (false, false, false),
    ];

    for (use_a, use_b, use_e) in variants {
        let ca = if use_a { pro_a.as_ref() } else { None };
        let cb = if use_b { pro_b.as_ref() } else { None };
        let ce = if use_e { epi.as_ref() } else { None };
        if use_a && ca.is_none() || use_b && cb.is_none() || use_e && ce.is_none() {
            continue;
        }

        let primary_out_val = ce.and_then(|e| e.hook.outputs[0].value).unwrap_or(mm.out_val);
        let Some(output_dtype) = wire_to_gemm_out_dtype(graph.value_shape(primary_out_val).dtype) else {
            continue;
        };

        let req = GemmPlanRequest {
            kind: GemmKernelKind::Dense,
            dtype: mm.mma_dtype,
            output_dtype,
            epilogue: GemmEpilogue::Plain,
            scale_mode: GemmScaleMode::None,
            gather_mode: GemmGatherMode::None,
            m: mm.m as u32,
            n: mm.n as u32,
            k: mm.k as u32,
            groups: 1,
            accumulate: false,
            tiled_scales: false,
            persistent: false,
            uses_pdl: false,
            uses_clc: false,
            accurate: options.accurate,
            requested_tile_m: 0,
            requested_tile_n: 0,
            requested_tile_k: 0,
            requested_stages: 0,
            requested_splits: 0,
        };

        let hooks = Hooks {
            epilogue: ce.map(|e| &e.hook.program),
            a: ca.map(|a| Read { stored: a.root_stored, program: &a.hook.program }),
            b: cb.map(|b| Read { stored: b.root_stored, program: &b.hook.program }),
        };

        let spec = Stage4GemmSpec {
            target_sm: target.target_sm,
            req,
            b_kn: mm.b_kn,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        };
        if hooks.lies(mm.b_kn).is_err() {
            continue;
        }
        let Ok(fused_planned) = plan_stage4_gemm_hooked(spec, target, hooks) else {
            continue;
        };

        // Verify CM02 cost gate when requested.
        let mut saved_seconds = 0.0;
        if options.use_cost_gate && (ca.is_some() || cb.is_some() || ce.is_some()) {
            let bare_out_dt = wire_to_gemm_out_dtype(graph.value_shape(mm.out_val).dtype)
                .unwrap_or(GemmOutputDType::Bf16);
            let bare_req = GemmPlanRequest { output_dtype: bare_out_dt, ..req };
            let bare_spec = Stage4GemmSpec { req: bare_req, ..spec };
            if let (Ok(bare_planned), Some(fused_lp)) =
                (plan_stage4_gemm_hooked(bare_spec, target, Hooks::default()), fused_planned.launch_plan.as_ref())
                && let (Some(bare_lp), Ok(Some(fused_s))) = (
                    bare_planned.launch_plan.as_ref(),
                    gemm_plan_seconds(&req, fused_lp, &target),
                )
                && let Ok(Some(bare_s)) = gemm_plan_seconds(&bare_req, bare_lp, &target)
            {
                let eliminated_bytes = ca.map_or(0, |a| a.saved_bytes)
                    + cb.map_or(0, |b| b.saved_bytes)
                    + ce.map_or(0, |e| e.saved_bytes);
                let bw_bytes_per_s = crate::dram_bytes_per_sec(target);
                let mem_saved_s = (2.0 * eliminated_bytes as f64) / bw_bytes_per_s;
                saved_seconds = (bare_s + mem_saved_s) - fused_s;
                if saved_seconds < 0.0 {
                    continue;
                }
            }
        }

        // Assemble replaced_nodes: dot + private epilogue nodes + private prologue nodes.
        let mut region_set: HashSet<NodeId> = HashSet::new();
        region_set.insert(dot_id);
        if let Some(e) = ce {
            region_set.extend(&e.nodes);
        }
        if let Some(a) = ca {
            region_set.extend(&a.all_nodes);
        }
        if let Some(b) = cb {
            region_set.extend(&b.all_nodes);
        }

        let mut replaced_nodes = vec![dot_id];
        if let Some(e) = ce {
            replaced_nodes.extend(&e.nodes);
        }
        for pro in [ca, cb].into_iter().flatten() {
            for &nid in &pro.all_nodes {
                // Keep shared prologue producers in the graph if any external node reads them.
                let private = graph
                    .node(nid)
                    .results
                    .iter()
                    .all(|&r| !index.escapes(r, &region_set));
                if private && !replaced_nodes.contains(&nid) {
                    replaced_nodes.push(nid);
                }
            }
        }

        // Exact `rime.gemm` operand order: [A, B, epilogue_sides..., a_sides..., b_sides...].
        let a_val = ca.map_or(mm.a_val, |a| a.root_val);
        let b_val = cb.map_or(mm.b_val, |b| b.root_val);
        let a_operand = SlotShape::bound(a_val, graph.value_shape(a_val).dtype, vec![mm.m, mm.k]);
        let b_operand = SlotShape::bound(
            b_val,
            graph.value_shape(b_val).dtype,
            if mm.b_kn { vec![mm.k, mm.n] } else { vec![mm.n, mm.k] },
        );
        let mut operands = vec![a_operand, b_operand];
        if let Some(e) = ce {
            operands.extend(e.hook.sides.iter().cloned());
        }
        if let Some(a) = ca {
            operands.extend(a.hook.sides.iter().cloned());
        }
        if let Some(b) = cb {
            operands.extend(b.hook.sides.iter().cloned());
        }

        let results = match ce {
            Some(e) => e.hook.outputs.clone(),
            None => vec![SlotShape::bound(
                mm.out_val,
                graph.value_shape(mm.out_val).dtype,
                vec![mm.m, mm.n],
            )],
        };

        let mut attrs = vec![
            ("b_layout".to_owned(), AttrVal::Str(if mm.b_kn { "kn" } else { "nk" }.to_owned())),
            ("accurate".to_owned(), AttrVal::Bool(options.accurate)),
        ];
        if let Some(e) = ce {
            attrs.push(("hook".to_owned(), AttrVal::Str(e.hook.program.canonical())));
        }
        if let Some(a) = ca {
            attrs.push(("prologue_a".to_owned(), AttrVal::Str(a.hook.program.canonical())));
        }
        if let Some(b) = cb {
            attrs.push(("prologue_b".to_owned(), AttrVal::Str(b.hook.program.canonical())));
        }

        let candidate = Replacement {
            anchor: dot_id,
            replaced_nodes,
            composite_name: "rime.gemm".to_owned(),
            attrs,
            operands,
            results,
            estimated_saved_seconds: saved_seconds,
        };
        if admit(&candidate) {
            return Some(candidate);
        }
    }
    None
}

/// Walks backward from a GEMM operand (`target_val`) along a linear chain of entrywise/cast/
/// broadcast/scale operations (such as `x * inv_rms * weight` from `StatsOnly` RMSNorm) to find a
/// primary tensor `root_val` of `grid` shape and compile the intervening ops into a prologue hook.
fn capture_prologue(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    dot_id: NodeId,
    target_val: ValueId,
    grid: &TileGrid,
    target_mma_dtype: MmaDType,
) -> Option<PrologueCapture> {
    let (prod_id, _) = index.producer_of(target_val)?;
    if claimed.contains(&prod_id) || prod_id == dot_id {
        return None;
    }
    let prod = graph.node(prod_id);
    if !is_fusible_prologue_op(&prod.op) {
        return None;
    }

    // Collect backward closure of entrywise nodes sharing `grid`, picking one primary grid-shaped
    // ancestor as `root_val` (lane 0) and treating all other operands as side buffers.
    let mut visited: Vec<NodeId> = Vec::new();
    let mut seen: HashSet<NodeId> = HashSet::new();
    let mut primary_root: Option<ValueId> = None;

    let mut cur = target_val;
    while visited.len() < MAX_HOOK_NODES {
        let Some((nid, _)) = index.producer_of(cur) else {
            primary_root = Some(cur);
            break;
        };
        if claimed.contains(&nid) || nid == dot_id || seen.contains(&nid) {
            primary_root = Some(cur);
            break;
        }
        let node = graph.node(nid);
        if node.results.len() != 1 || !is_fusible_prologue_op(&node.op) {
            primary_root = Some(cur);
            break;
        }
        if !grid.matches_element_grid(graph.value_shape(cur)) {
            return None;
        }
        // Pick the non-side-projection grid-shaped operand (if any) as the continuing primary spine
        // so commuted `inv_rms_repeat * x` or `weight_bcast * x` always walks along `x`.
        let is_side_projection = |v: ValueId| {
            crate::hook_build::resolve_side_index(graph, index, v, grid)
                .is_some_and(|(_, idx, _)| idx != rime_ptx::codegen::hooks::Index::ELEMENT)
        };
        let next_spine = node
            .operands
            .iter()
            .copied()
            .find(|&op| {
                grid.matches_element_grid(graph.value_shape(op))
                    && index.scalar_const(graph, op).is_none()
                    && !is_side_projection(op)
            })
            .or_else(|| {
                node.operands.iter().copied().find(|&op| {
                    grid.matches_element_grid(graph.value_shape(op))
                        && index.scalar_const(graph, op).is_none()
                })
            });
        seen.insert(nid);
        visited.push(nid);
        match next_spine {
            Some(next) => cur = next,
            None => {
                // No grid-shaped operand to carry as lane 0 -> cannot build a 1-lane read prologue.
                return None;
            }
        }
    }

    let root_val = primary_root?;
    if visited.is_empty() || root_val == target_val {
        return None;
    }
    let root_shape = graph.value_shape(root_val);
    if !grid.matches_element_grid(root_shape) {
        return None;
    }
    let root_mma = root_shape.dtype.to_mma_dtype()?;
    let root_stored = Stored::Elements(root_mma);

    // Reverse into topological order (root -> target_val).
    visited.reverse();
    let hook = compile_hook_subgraph(graph, index, grid, &[root_val], &visited, &[target_val])?;
    // Verify the prologue output dtype matches the GEMM's multiplied MMA dtype.
    let expected_hdt = target_mma_to_hook_dtype(target_mma_dtype)?;
    if hook.program.outputs().len() != 1 || hook.program.outputs()[0].dtype != expected_hdt {
        return None;
    }

    let saved_bytes = visited
        .iter()
        .filter_map(|&nid| graph.value_shape(graph.node(nid).results[0]).byte_size())
        .sum();
    Some(PrologueCapture { root_val, root_stored, hook, all_nodes: visited, saved_bytes })
}

/// Walks forward from `dot_out` absorbing fusible elementwise consumers into a single multi-output
/// epilogue `hooks::Program`, rejecting any consumer that would introduce a cycle.
fn capture_epilogue(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    dot_id: NodeId,
    dot_out: ValueId,
    grid: &TileGrid,
) -> Option<EpilogueCapture> {
    let mut region_nodes: Vec<NodeId> = Vec::new();
    let mut region_set: HashSet<NodeId> = HashSet::new();
    region_set.insert(dot_id);

    let mut frontier: VecDeque<NodeId> = VecDeque::new();
    for &u in index.users_of(dot_out) {
        frontier.push_back(u);
    }

    while let Some(cand_id) = frontier.pop_front() {
        if region_nodes.len() >= MAX_HOOK_NODES {
            break;
        }
        if claimed.contains(&cand_id) || region_set.contains(&cand_id) {
            continue;
        }
        let cand = graph.node(cand_id);
        if cand.results.len() != 1 || !is_fusible_epilogue_op(&cand.op) {
            continue;
        }
        let res = cand.results[0];
        if !grid.matches_element_grid(graph.value_shape(res)) {
            continue;
        }

        // Every external operand of `cand` must NOT transitively depend on `region_set` (else
        // fusing `cand` into `dot_id` creates a cycle in the HLO graph!).
        let mut side_producers: Vec<NodeId> = Vec::new();
        let mut ok = true;
        for &op in &cand.operands {
            if let Some((p, _)) = index.producer_of(op)
                && !region_set.contains(&p)
            {
                side_producers.push(p);
            }
        }
        if !side_producers.is_empty() {
            let side_targets: HashSet<NodeId> = side_producers.into_iter().collect();
            let region_vec: Vec<NodeId> = region_set.iter().copied().collect();
            if index.reaches_any(graph, &region_vec, &side_targets) {
                ok = false;
            }
        }
        if !ok {
            continue;
        }

        region_set.insert(cand_id);
        region_nodes.push(cand_id);
        for &u in index.users_of(res) {
            frontier.push_back(u);
        }
    }

    if region_nodes.is_empty() {
        return None;
    }

    // Sort absorbed epilogue nodes in original topological order.
    region_nodes.sort_by_key(|nid| index.topo_pos.get(nid).copied().unwrap_or(usize::MAX));

    // Determine all escaping outputs (last node's result first as primary output if it escapes,
    // followed by any earlier escaping intermediate outputs).
    let mut outputs: Vec<ValueId> = Vec::new();
    let last_res = graph.node(*region_nodes.last()?).results[0];
    if index.escapes(last_res, &region_set) {
        outputs.push(last_res);
    }
    for &nid in &region_nodes {
        let r = graph.node(nid).results[0];
        if r != last_res && index.escapes(r, &region_set) {
            outputs.push(r);
        }
    }
    if index.escapes(dot_out, &region_set) {
        outputs.push(dot_out);
    }
    if outputs.is_empty() {
        return None;
    }

    let hook = compile_hook_subgraph(graph, index, grid, &[dot_out], &region_nodes, &outputs)?;
    // Saved intermediate traffic = every non-escaping value inside the epilogue + dot_out if private.
    let mut saved_bytes = 0u64;
    if !index.escapes(dot_out, &region_set) {
        saved_bytes += graph.value_shape(dot_out).byte_size().unwrap_or(0);
    }
    for &nid in &region_nodes {
        let r = graph.node(nid).results[0];
        if !index.escapes(r, &region_set) {
            saved_bytes += graph.value_shape(r).byte_size().unwrap_or(0);
        }
    }
    Some(EpilogueCapture { hook, nodes: region_nodes, saved_bytes })
}

fn is_fusible_prologue_op(op: &Op) -> bool {
    matches!(
        op,
        Op::Unary(_) | Op::Binary(_) | Op::Compare(_) | Op::Select | Op::Clamp | Op::Convert | Op::Reshape
    )
}

fn is_fusible_epilogue_op(op: &Op) -> bool {
    matches!(
        op,
        Op::Unary(_) | Op::Binary(_) | Op::Compare(_) | Op::Select | Op::Clamp | Op::Convert | Op::Reshape
    )
}

const fn wire_to_gemm_out_dtype(dt: Dtype) -> Option<GemmOutputDType> {
    match dt {
        Dtype::Bf16 => Some(GemmOutputDType::Bf16),
        Dtype::F16 => Some(GemmOutputDType::F16),
        Dtype::F32 => Some(GemmOutputDType::F32),
        Dtype::F8E4M3Fn => Some(GemmOutputDType::F8E4M3),
        _ => None,
    }
}

const fn target_mma_to_hook_dtype(dt: MmaDType) -> Option<rime_ptx::codegen::hooks::Dtype> {
    match dt {
        MmaDType::Bf16 => Some(rime_ptx::codegen::hooks::Dtype::Bf16),
        MmaDType::F16 => Some(rime_ptx::codegen::hooks::Dtype::F16),
        MmaDType::F8E4M3 => Some(rime_ptx::codegen::hooks::Dtype::F8E4M3),
        MmaDType::F8E5M2 => Some(rime_ptx::codegen::hooks::Dtype::F8E5M2),
        _ => None,
    }
}
