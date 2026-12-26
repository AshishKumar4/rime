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
use rime_ptx::codegen::gemm::grouped::{GroupedCall, GroupedGemmSpec, plan_grouped_gmm_called};
use rime_ptx::codegen::gemm::hooked::{Hooks, Read, Stored};
use rime_ptx::codegen::gemm::persistent::{
    Stage4GemmSpec, plan_stage4_gemm_hooked, plan_stage4_gemm_pair,
};
use rime_ptx::codegen::gemm::plan::{
    GemmEpilogue, GemmGatherMode, GemmKernelKind, GemmOutputDType, GemmPlanRequest, GemmReads, GemmScaleMode,
};
use rime_ptx::codegen::hooks::{Node as HookNode, Program as HookProgram};
use rime_ptx::codegen::ir::MmaDType;
use rime_ptx::codegen::legalize::NvidiaTargetFacts;

use crate::hook_build::{
    CompiledHook, TileGrid, collect_forward_elementwise_region, compile_hook_subgraph,
};
use crate::ir::{
    AttrVal, DotDims, Dtype, Graph, GraphIndex, NodeId, Op, Replacement, SlotShape, ValueId,
};
use crate::{RewriteOptions, deterministic_splits};

/// Maximum prologue or epilogue nodes absorbed into one GEMM hook.
/// Schedule and execution controls carried identically through `plan_stage4_gemm_hooked`,
/// CM02 costing, and emitted `rime.gemm` composite attributes (matching `stage4_gemm.rs` defaults).
#[derive(Debug, Clone, Copy)]
pub(crate) struct GemmControls {
    persistent: bool,
    uses_pdl: bool,
    uses_clc: bool,
    pub(crate) accurate: bool,
    requested_tile_m: u32,
    requested_tile_n: u32,
    requested_tile_k: u32,
    requested_stages: u32,
    requested_splits: u32,
}

impl Default for GemmControls {
    fn default() -> Self {
        Self {
            persistent: true,
            uses_pdl: false,
            uses_clc: false,
            accurate: false,
            requested_tile_m: 0,
            requested_tile_n: 0,
            requested_tile_k: 0,
            requested_stages: 0,
            requested_splits: 0,
        }
    }
}

/// Parsed 2D dense or ragged grouped matrix multiplication geometry extracted from `Op::Dot`,
/// plain `rime.gemm`, or plain `rime.grouped_gmm`.
#[derive(Clone)]
pub(crate) struct DenseMatmul {
    pub(crate) a_val: ValueId,
    pub(crate) b_val: ValueId,
    pub(crate) out_val: ValueId,
    /// `(offsets_val, groups)` for `rime.grouped_gmm`, `None` for dense `Op::Dot` / `rime.gemm`.
    pub(crate) grouped: Option<(ValueId, u32)>,
    pub(crate) m: u64,
    pub(crate) n: u64,
    pub(crate) k: u64,
    pub(crate) row_dims: Vec<u64>,
    pub(crate) b_kn: bool,
    pub(crate) mma_dtype: MmaDType,
    pub(crate) controls: GemmControls,
}

fn is_coordinate_free_elementwise(program: &HookProgram) -> bool {
    program.sides().is_empty()
        && !program
            .nodes()
            .iter()
            .any(|n| matches!(n, HookNode::Coordinate(_) | HookNode::Index(_)))
}

/// Fuses eligible `Op::Dot`, plain `rime.gemm`, and plain `rime.grouped_gmm` regions in `graph`
/// into hooked `rime.gemm` / `rime.grouped_gmm` replacements.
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
        let (mut mm, require_hook) = match &node.op {
            Op::Dot(dims) => match match_dense_matmul(graph, node.id, dims) {
                Some(mm) => (mm, false),
                None => continue,
            },
            Op::Composite { name, version: 1, attrs } if name == "rime.gemm" => {
                match match_plain_gemm_composite(graph, node.id, attrs, false) {
                    Some(mm) => (mm, true),
                    None => continue,
                }
            }
            Op::Composite { name, version: 1, attrs } if name == "rime.grouped_gmm" => {
                match match_plain_gemm_composite(graph, node.id, attrs, true) {
                    Some(mm) => (mm, true),
                    None => continue,
                }
            }
            _ => continue,
        };
        // Where runs are to agree, a dense product sums its depth in one part; one that asks for more stays as it is.
        if options.deterministic && mm.grouped.is_none() {
            let Some(splits) = deterministic_splits(mm.controls.requested_splits) else { continue };
            mm.controls.requested_splits = splits;
        }
        if let Some(found) = try_fuse_matmul_inner(
            graph,
            index,
            target,
            options,
            admit,
            claimed,
            node.id,
            &mm,
            require_hook,
            None,
        ) {
            for &nid in &found.replacement.replaced_nodes {
                claimed.insert(nid);
            }
            out.push(found.replacement);
        }
    }
    out
}

/// Extracts dense or grouped matmul geometry from an unhooked, plain `rime.gemm` or
/// `rime.grouped_gmm` composite so surrounding prologues/epilogues fuse through one pipeline.
pub(crate) fn match_plain_gemm_composite(
    graph: &Graph,
    node_id: NodeId,
    attrs: &[(String, AttrVal)],
    grouped: bool,
) -> Option<DenseMatmul> {
    let node = graph.node(node_id);
    let expected_ops = if grouped { 3 } else { 2 };
    if node.operands.len() != expected_ops || node.results.len() != 1 {
        return None;
    }
    let mut b_kn = false; // `rime.gemm` / `rime.grouped_gmm` schema default `b_layout = "nk"`.
    let mut controls = GemmControls::default();
    let req_u32 = |v: &AttrVal| -> Option<u32> {
        let AttrVal::I64(x) = v else { return None };
        u32::try_from(*x).ok()
    };
    for (k, v) in attrs {
        match k.as_str() {
            "accurate" => {
                let AttrVal::Bool(b) = v else { return None };
                controls.accurate = *b;
            }
            "persistent" => {
                let AttrVal::Bool(b) = v else { return None };
                controls.persistent = *b;
            }
            "uses_pdl" => {
                let AttrVal::Bool(b) = v else { return None };
                controls.uses_pdl = *b;
            }
            "uses_clc" => {
                let AttrVal::Bool(b) = v else { return None };
                controls.uses_clc = *b;
            }
            "requested_tile_m" => controls.requested_tile_m = req_u32(v)?,
            "requested_tile_n" => controls.requested_tile_n = req_u32(v)?,
            "requested_tile_k" => controls.requested_tile_k = req_u32(v)?,
            "requested_stages" => controls.requested_stages = req_u32(v)?,
            "requested_splits" if !grouped => controls.requested_splits = req_u32(v)?,
            "b_layout" => {
                let AttrVal::Str(s) = v else { return None };
                b_kn = match s.as_str() {
                    "kn" => true,
                    "nk" => false,
                    _ => return None,
                };
            }
            "output_dtype" => {
                let AttrVal::Str(_) = v else { return None };
            }
            "epilogue" => {
                if !matches!(v, AttrVal::Str(s) if s == "plain" || s == "none") {
                    return None;
                }
            }
            "scale_mode" | "gather_mode" => {
                if !matches!(v, AttrVal::Str(s) if s == "none") {
                    return None;
                }
            }
            "accumulate" | "first" | "scatter" | "has_a_tensor_scale" | "has_b_tensor_scale"
            | "has_b_column_scales" | "has_out_tensor_scale_buf" | "tiled_scales"
            | "round_pre_act" => {
                if *v != AttrVal::Bool(false) {
                    return None;
                }
            }
            // Decline any hooked, packed, scaled, or unrecognized attribute rather than dropping it.
            _ => return None,
        }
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
    if grouped {
        let offsets_val = node.operands[2];
        let offsets_shape = graph.value_shape(offsets_val);
        if a_shape.rank() != 2 || b_shape.rank() != 3 || offsets_shape.rank() != 1 {
            return None;
        }
        let num_offsets = offsets_shape.dims[0];
        if num_offsets < 2 {
            return None;
        }
        let groups_u64 = num_offsets - 1;
        let groups = u32::try_from(groups_u64).ok()?;
        if b_shape.dims[0] != groups_u64 {
            return None;
        }
        let m = a_shape.dims[0];
        let k = a_shape.dims[1];
        let (bk, n) = if b_kn {
            (b_shape.dims[1], b_shape.dims[2])
        } else {
            (b_shape.dims[2], b_shape.dims[1])
        };
        if bk != k || m == 0 || k == 0 || n == 0 {
            return None;
        }
        if out_shape.dims.as_slice() != [m, n] {
            return None;
        }
        return Some(DenseMatmul {
            a_val,
            b_val,
            out_val,
            grouped: Some((offsets_val, groups)),
            m,
            n,
            k,
            row_dims: vec![m],
            b_kn,
            mma_dtype,
            controls,
        });
    }
    if a_shape.rank() < 2 || b_shape.rank() != 2 {
        return None;
    }
    let k = a_shape.dims[a_shape.rank() - 1];
    let (bk, n) = if b_kn { (b_shape.dims[0], b_shape.dims[1]) } else { (b_shape.dims[1], b_shape.dims[0]) };
    if bk != k || k == 0 || n == 0 {
        return None;
    }
    let row_dims = a_shape.dims[..a_shape.rank() - 1].to_vec();
    let m = row_dims.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d))?;
    if m == 0 || out_shape.num_elements() != m.checked_mul(n) {
        return None;
    }
    Some(DenseMatmul { a_val, b_val, out_val, grouped: None, m, n, k, row_dims, b_kn, mma_dtype, controls })
}

pub(crate) fn match_dense_matmul(graph: &Graph, dot_id: NodeId, dims: &DotDims) -> Option<DenseMatmul> {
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
    Some(DenseMatmul {
        a_val,
        b_val,
        out_val,
        grouped: None,
        m,
        n,
        k,
        row_dims,
        b_kn,
        mma_dtype,
        controls: GemmControls::default(),
    })
}

pub(crate) struct PrologueCapture {
    pub(crate) root_val: ValueId,
    pub(crate) root_stored: Stored,
    pub(crate) hook: CompiledHook,
    /// Nodes inside the prologue subgraph (subset that is private can be deleted on splice).
    pub(crate) all_nodes: Vec<NodeId>,
}

struct EpilogueCapture {
    hook: CompiledHook,
    nodes: Vec<NodeId>,
}

/// Result of fusing one dense/grouped matmul with a caller-supplied synthetic `prologue_a`.
pub(crate) struct SyntheticGemmCandidate {
    pub(crate) replacement: Replacement,
    /// Net time delta on this consumer alone (`> 0` slower, `< 0` faster), excluding the
    /// upstream producer's savings so the caller prices the full split group once.
    pub(crate) cost_delta_seconds: f64,
}

/// Fuses one dense/grouped matmul with a caller-supplied synthetic `prologue_a` (such as a split
/// `rime.row_norm_fwd` producer) while still capturing any fusible `prologue_b` and epilogue
/// through the single product-fusion pipeline.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_fuse_matmul_with_synthetic_a(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
    admit: &dyn Fn(&Replacement) -> bool,
    claimed: &HashSet<NodeId>,
    dot_id: NodeId,
    mm: &DenseMatmul,
    synthetic_a: PrologueCapture,
) -> Option<SyntheticGemmCandidate> {
    let mut mm_adj = mm.clone();
    if options.deterministic && mm_adj.grouped.is_none() {
        mm_adj.controls.requested_splits = deterministic_splits(mm_adj.controls.requested_splits)?;
    }
    try_fuse_matmul_inner(
        graph,
        index,
        target,
        options,
        admit,
        claimed,
        dot_id,
        &mm_adj,
        true,
        Some(synthetic_a),
    )
}

#[allow(clippy::too_many_arguments)]
fn try_fuse_matmul_inner(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
    admit: &dyn Fn(&Replacement) -> bool,
    claimed: &HashSet<NodeId>,
    dot_id: NodeId,
    mm: &DenseMatmul,
    require_hook: bool,
    synthetic_a: Option<PrologueCapture>,
) -> Option<SyntheticGemmCandidate> {
    let a_grid = TileGrid { rows: mm.m, cols: mm.k, row_dims: mm.row_dims.clone() };
    let b_grid = match mm.grouped {
        Some((_, groups)) => {
            let g = u64::from(groups);
            if mm.b_kn {
                TileGrid { rows: g.checked_mul(mm.k)?, cols: mm.n, row_dims: vec![g, mm.k] }
            } else {
                TileGrid { rows: g.checked_mul(mm.n)?, cols: mm.k, row_dims: vec![g, mm.n] }
            }
        }
        None => {
            if mm.b_kn {
                TileGrid::from_2d(mm.k, mm.n)
            } else {
                TileGrid::from_2d(mm.n, mm.k)
            }
        }
    };
    let out_grid = TileGrid { rows: mm.m, cols: mm.n, row_dims: mm.row_dims.clone() };

    let has_synthetic_a = synthetic_a.is_some();
    let pro_a = synthetic_a
        .or_else(|| capture_prologue(graph, index, claimed, dot_id, mm.a_val, &a_grid, mm.mma_dtype));
    // Allow elementwise coordinate-free B prologues (such as f32-master -> bf16 casts) on `b_kn`
    // and grouped weights too; `hooks.lies(mm.b_kn)` + the target planner enforce exact legality.
    let pro_b = capture_prologue(graph, index, claimed, dot_id, mm.b_val, &b_grid, mm.mma_dtype)
        .filter(|p| {
            (!mm.b_kn && mm.grouped.is_none()) || is_coordinate_free_elementwise(&p.hook.program)
        });
    let epi = capture_epilogue(graph, index, claimed, dot_id, mm.out_val, &out_grid);

    // Search all 8 subsets in priority order (most-fused first -> epilogue only ->
    // A+B / A-only / B-only prologues -> bare GEMM), matching `fusion.py`'s variant search.
    let variants: [(bool, bool, bool); 8] = [
        (true, true, true),
        (true, false, true),
        (false, true, true),
        (false, false, true),
        (true, true, false),
        (true, false, false),
        (false, true, false),
        (false, false, false),
    ];

    let mut best_synthetic: Option<SyntheticGemmCandidate> = None;
    for (use_a, use_b, use_e) in variants {
        if has_synthetic_a && !use_a {
            continue;
        }
        // Never hijack a bare 1..=16-row decode dot (no prologue/epilogue hooks) away from the
        // per-site best-reference decode route (cuBLASLt / XLA).
        if (require_hook || mm.m <= 16) && !(use_a || use_b || use_e) {
            continue;
        }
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
            kind: if mm.grouped.is_some() { GemmKernelKind::GroupedGmm } else { GemmKernelKind::Dense },
            dtype: mm.mma_dtype,
            output_dtype,
            epilogue: GemmEpilogue::Plain,
            scale_mode: GemmScaleMode::None,
            gather_mode: GemmGatherMode::None,
            m: mm.m as u32,
            n: mm.n as u32,
            k: mm.k as u32,
            groups: mm.grouped.map_or(1, |(_, g)| g),
            accumulate: false,
            tiled_scales: false,
            persistent: mm.controls.persistent,
            uses_pdl: mm.controls.uses_pdl,
            uses_clc: mm.controls.uses_clc,
            accurate: options.accurate || mm.controls.accurate,
            requested_tile_m: mm.controls.requested_tile_m,
            requested_tile_n: mm.controls.requested_tile_n,
            requested_tile_k: mm.controls.requested_tile_k,
            requested_stages: mm.controls.requested_stages,
            requested_splits: if mm.grouped.is_some() { 0 } else { mm.controls.requested_splits },
        };

        let hooks = Hooks {
            epilogue: ce.map(|e| &e.hook.program),
            a: ca.map(|a| Read { stored: a.root_stored, program: &a.hook.program }),
            b: cb.map(|b| Read { stored: b.root_stored, program: &b.hook.program }),
        };

        if hooks.lies(mm.b_kn).is_err() {
            continue;
        }
        let dense_spec = Stage4GemmSpec {
            target_sm: target.target_sm,
            req,
            b_kn: mm.b_kn,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
        };
        let plan_dense_actual = |spec: Stage4GemmSpec, h: Hooks<'_>| match plan_stage4_gemm_pair(spec, target, h) {
            Ok(Some(pair)) => {
                let sums_req = GemmPlanRequest {
                    output_dtype: GemmOutputDType::F32,
                    epilogue: GemmEpilogue::Plain,
                    accumulate: false,
                    tiled_scales: false,
                    ..spec.req
                };
                Ok((pair.sums, sums_req, true))
            }
            Ok(None) => plan_stage4_gemm_hooked(spec, target, h).map(|p| (p, spec.req, false)),
            Err(e) => Err(e),
        };
        let (fused_planned, fused_price_req, fused_is_split) = if mm.grouped.is_some() {
            let gspec = GroupedGemmSpec {
                target_sm: target.target_sm,
                req,
                b_kn: mm.b_kn,
                b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false,
                round_pre_act: false,
            };
            match plan_grouped_gmm_called(
                gspec,
                target,
                GroupedCall { hooks, first: false, scatter: false },
            ) {
                Ok(p) => (p, req, false),
                Err(_) => continue,
            }
        } else {
            match plan_dense_actual(dense_spec, hooks) {
                Ok(v) => v,
                Err(_) => continue,
            }
        };

        // Exact operand order:
        // - `rime.gemm`: [A, B, epilogue_sides..., a_sides..., b_sides...]
        // - `rime.grouped_gmm`: [A, W, offsets, epilogue_sides..., a_sides..., b_sides...]
        let a_val = ca.map_or(mm.a_val, |a| a.root_val);
        let b_val = cb.map_or(mm.b_val, |b| b.root_val);
        let a_operand = SlotShape::bound(a_val, graph.value_shape(a_val).dtype, vec![mm.m, mm.k]);
        let b_dims = match mm.grouped {
            Some((_, g)) => {
                if mm.b_kn {
                    vec![u64::from(g), mm.k, mm.n]
                } else {
                    vec![u64::from(g), mm.n, mm.k]
                }
            }
            None => {
                if mm.b_kn {
                    vec![mm.k, mm.n]
                } else {
                    vec![mm.n, mm.k]
                }
            }
        };
        let b_operand = SlotShape::bound(b_val, graph.value_shape(b_val).dtype, b_dims);
        let mut operands = vec![a_operand, b_operand];
        if let Some((offsets_val, g)) = mm.grouped {
            operands.push(SlotShape::bound(
                offsets_val,
                graph.value_shape(offsets_val).dtype,
                vec![u64::from(g) + 1],
            ));
        }
        if let Some(e) = ce {
            operands.extend(e.hook.sides.iter().cloned());
        }
        if let Some(a) = ca {
            operands.extend(a.hook.sides.iter().cloned());
        }
        if let Some(b) = cb {
            operands.extend(b.hook.sides.iter().cloned());
        }

        // Assemble replaced_nodes by first computing the exact transitive `keep` closure of all
        // prologue nodes needed by external users, graph outputs, OR ANY operand of this
        // replacement (such as an epilogue side reading a prologue intermediate `h = silu(x);
        // dot(h, W) + h`, or an upstream producer `neg(x)` feeding a kept shared `silu(neg(x))`).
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

        let mut keep: HashSet<NodeId> = HashSet::new();
        let mut keep_q: VecDeque<NodeId> = VecDeque::new();
        for op_slot in &operands {
            if let Some(v) = op_slot.value
                && let Some((pid, _)) = index.producer_of(v)
                && region_set.contains(&pid)
                && keep.insert(pid)
            {
                keep_q.push_back(pid);
            }
        }
        for pro in [ca, cb].into_iter().flatten() {
            for &nid in &pro.all_nodes {
                if graph.node(nid).results.iter().any(|&r| index.escapes(r, &region_set))
                    && keep.insert(nid)
                {
                    keep_q.push_back(nid);
                }
            }
        }
        while let Some(nid) = keep_q.pop_front() {
            for &op_v in &graph.node(nid).operands {
                if let Some((pid, _)) = index.producer_of(op_v)
                    && region_set.contains(&pid)
                    && keep.insert(pid)
                {
                    keep_q.push_back(pid);
                }
            }
        }
        if keep.contains(&dot_id) || ce.is_some_and(|e| e.nodes.iter().any(|n| keep.contains(n))) {
            continue;
        }

        let replaced_set: HashSet<NodeId> = region_set
            .iter()
            .copied()
            .filter(|nid| !keep.contains(nid))
            .collect();
        let mut replaced_nodes: Vec<NodeId> = replaced_set.iter().copied().collect();
        replaced_nodes.sort_by_key(|nid| index.topo_pos.get(nid).copied().unwrap_or(usize::MAX));

        // Verify CM02 cost gate strictly over boundary DRAM traffic of ACTUALLY REMOVED regions:
        // XLA fuses an elementwise epilogue/prologue chain into one kernel (so intermediate ops
        // inside the chain never touch DRAM), while any unabsorbed private elementwise/broadcast
        // side operand severed across the opaque hook boundary forces an extra DRAM round-trip.
        let is_materialized_op = |op: &Op| {
            !matches!(op, Op::Reshape | Op::Bitcast | Op::Broadcast { .. } | Op::Constant(_))
        };
        let mut saved_seconds = 0.0;
        let mut cost_delta_seconds = 0.0;
        if (options.use_cost_gate || has_synthetic_a) && (ca.is_some() || cb.is_some() || ce.is_some()) {
            let ce_materialized = ce.is_some_and(|e| {
                e.nodes.iter().any(|&nid| is_materialized_op(&graph.node(nid).op))
            });
            let mut boundary_saved_bytes = 0u64;
            let mut severed_bytes = 0u64;
            let mut net_eliminated_kernels: f64 = 0.0;
            let mut seen_severed: HashSet<ValueId> = HashSet::new();
            let mut only_region_memo: std::collections::HashMap<ValueId, bool> =
                std::collections::HashMap::new();
            if let Some(e) = ce
                && ce_materialized
            {
                let out_bytes = graph.value_shape(mm.out_val).byte_size().unwrap_or(0);
                // Both `bare_lp` and `fused_lp` are quoted on `bare_price_req` below so `bare_s - fused_s`
                // measures only tile/stage/split differences (zero spurious GBDT step-function
                // drift from `output_dtype`). Eliminating the intermediate `mm.out_val` buffer
                // saves `2 * bytes(mm.out_val)` when private (write + read) or `bytes(mm.out_val)`
                // when escaping (read only).
                boundary_saved_bytes = boundary_saved_bytes.saturating_add(
                    if !index.escapes(mm.out_val, &replaced_set) {
                        out_bytes.saturating_mul(2)
                    } else {
                        out_bytes
                    },
                );
                let (s_bytes, s_cnt) = crate::hook_build::severed_side_materialization_cost(
                    graph,
                    index,
                    &e.hook.sides,
                    &replaced_set,
                    &mut seen_severed,
                    &mut only_region_memo,
                );
                severed_bytes = severed_bytes.saturating_add(s_bytes);
                if s_cnt == 0 {
                    net_eliminated_kernels += 1.0;
                }
            }
            // Count distinct eliminated standalone prologue launches and boundary traffic
            // (deduplicating shared prologues like `h = silu(x); h @ h.T`, and skipping pure-view
            // prologues).
            let mut credited_pro_nodes: HashSet<NodeId> = HashSet::new();
            let mut any_pro_materialized = false;
            let mut replayed_bytes = 0u64;
            let mut synthetic_side_bytes = 0u64;
            for (is_a, pro, target_val) in [(true, ca, mm.a_val), (false, cb, mm.b_val)] {
                let Some(pro) = pro else {
                    continue;
                };
                if is_a && has_synthetic_a {
                    any_pro_materialized = true;
                    for side in &pro.hook.sides {
                        if let Some(sv) = side.value {
                            synthetic_side_bytes = synthetic_side_bytes
                                .saturating_add(graph.value_shape(sv).byte_size().unwrap_or(0));
                        }
                    }
                    continue;
                }
                let mat_nodes: Vec<NodeId> = pro
                    .all_nodes
                    .iter()
                    .copied()
                    .filter(|&n| is_materialized_op(&graph.node(n).op))
                    .collect();
                if mat_nodes.is_empty() {
                    continue;
                }
                any_pro_materialized = true;
                let any_kept = mat_nodes.iter().any(|n| keep.contains(n));
                if any_kept {
                    replayed_bytes = replayed_bytes
                        .saturating_add(graph.value_shape(pro.root_val).byte_size().unwrap_or(0));
                    for side in &pro.hook.sides {
                        if let Some(sv) = side.value {
                            replayed_bytes = replayed_bytes
                                .saturating_add(graph.value_shape(sv).byte_size().unwrap_or(0));
                        }
                    }
                } else if mat_nodes.iter().any(|&n| credited_pro_nodes.insert(n)) {
                    for &n in &mat_nodes {
                        credited_pro_nodes.insert(n);
                    }
                    // The eliminated intermediate buffer is `target_val` (written by the standalone
                    // prologue and read by the bare GEMM); both paths still read `pro.root_val`, while
                    // `bare_s` and `fused_s` both price the operand's device bytes at the MMA dtype (the
                    // fused one its staged rows as they lie, `GemmReads`).
                    let target_bytes = graph.value_shape(target_val).byte_size().unwrap_or(0);
                    boundary_saved_bytes =
                        boundary_saved_bytes.saturating_add(target_bytes.saturating_mul(2));
                    let (s_bytes, s_cnt) = crate::hook_build::severed_side_materialization_cost(
                        graph,
                        index,
                        &pro.hook.sides,
                        &replaced_set,
                        &mut seen_severed,
                        &mut only_region_memo,
                    );
                    severed_bytes = severed_bytes.saturating_add(s_bytes);
                    if s_cnt == 0 {
                        net_eliminated_kernels += 1.0;
                    }
                }
            }
            if !ce_materialized && !any_pro_materialized {
                continue;
            }
            let bw_bytes_per_s = crate::dram_bytes_per_sec(target);
            let launch_s = crate::kernel_launch_seconds(target);
            let unfused_extra_s = net_eliminated_kernels * launch_s
                + (boundary_saved_bytes as f64
                    - replayed_bytes as f64
                    - severed_bytes as f64
                    - synthetic_side_bytes as f64)
                    / bw_bytes_per_s;

            let bare_out_dt = wire_to_gemm_out_dtype(graph.value_shape(mm.out_val).dtype)
                .unwrap_or(GemmOutputDType::Bf16);
            let bare_req = GemmPlanRequest { output_dtype: bare_out_dt, ..req };
            let bare_planned_res = if mm.grouped.is_some() {
                let bare_gspec = GroupedGemmSpec {
                    target_sm: target.target_sm,
                    req: bare_req,
                    b_kn: mm.b_kn,
                    b_parts: 1,
                    epilogue_scales: GemmEpilogueScales::default(),
                    input_tiled_scales: false,
                    round_pre_act: false,
                };
                plan_grouped_gmm_called(
                    bare_gspec,
                    target,
                    GroupedCall { hooks: Hooks::default(), first: false, scatter: false },
                )
                .ok()
                .map(|p| (p, bare_req, false))
            } else {
                let bare_spec = Stage4GemmSpec { req: bare_req, ..dense_spec };
                plan_dense_actual(bare_spec, Hooks::default()).ok()
            };
            let quoted = bare_planned_res.and_then(|(bare_planned, bare_price_req, bare_is_split)| {
                let fused_lp = fused_planned.launch_plan.as_ref()?;
                let bare_lp = bare_planned.launch_plan.as_ref()?;
                let (q_fused_req, finish_delta) = if fused_is_split == bare_is_split {
                    (bare_price_req, 0.0)
                } else {
                    let sum_elem = if req.epilogue.is_gated_packed() { 8.0 } else { 4.0 };
                    let (out_elem, ep_side_bytes) = if fused_is_split {
                        let sb: u64 = ce.map_or(0, |e| {
                            e.hook
                                .sides
                                .iter()
                                .filter_map(|s| s.value)
                                .map(|v| graph.value_shape(v).byte_size().unwrap_or(0))
                                .sum()
                        });
                        (f64::from(req.output_dtype.element_bytes()), sb as f64)
                    } else {
                        (f64::from(bare_out_dt.element_bytes()), 0.0)
                    };
                    let finish_s = launch_s
                        + (mm.m as f64 * mm.n as f64 * (sum_elem + out_elem) + ep_side_bytes)
                            / bw_bytes_per_s;
                    (fused_price_req, if fused_is_split { finish_s } else { -finish_s })
                };
                let fused_s = gemm_plan_seconds(&q_fused_req, fused_lp, &target, hooks.reads()).ok()??
                    + finish_delta;
                let bare_s = gemm_plan_seconds(&bare_price_req, bare_lp, &target, GemmReads::NONE).ok()??;
                Some((fused_s - bare_s) - unfused_extra_s)
            });
            match quoted {
                Some(delta_s) => {
                    cost_delta_seconds = delta_s;
                    saved_seconds = -delta_s;
                }
                None => {
                    if options.use_cost_gate {
                        continue;
                    }
                    cost_delta_seconds = -unfused_extra_s;
                    saved_seconds = unfused_extra_s;
                }
            }
            if !has_synthetic_a && options.use_cost_gate && saved_seconds <= 0.0 {
                continue;
            }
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
            ("accurate".to_owned(), AttrVal::Bool(options.accurate || mm.controls.accurate)),
            ("persistent".to_owned(), AttrVal::Bool(mm.controls.persistent)),
        ];
        if mm.controls.uses_pdl {
            attrs.push(("uses_pdl".to_owned(), AttrVal::Bool(true)));
        }
        if mm.controls.uses_clc {
            attrs.push(("uses_clc".to_owned(), AttrVal::Bool(true)));
        }
        if mm.controls.requested_tile_m > 0 {
            attrs.push(("requested_tile_m".to_owned(), AttrVal::I64(i64::from(mm.controls.requested_tile_m))));
        }
        if mm.controls.requested_tile_n > 0 {
            attrs.push(("requested_tile_n".to_owned(), AttrVal::I64(i64::from(mm.controls.requested_tile_n))));
        }
        if mm.controls.requested_tile_k > 0 {
            attrs.push(("requested_tile_k".to_owned(), AttrVal::I64(i64::from(mm.controls.requested_tile_k))));
        }
        if mm.controls.requested_stages > 0 {
            attrs.push(("requested_stages".to_owned(), AttrVal::I64(i64::from(mm.controls.requested_stages))));
        }
        if mm.grouped.is_none() && mm.controls.requested_splits > 0 {
            attrs.push(("requested_splits".to_owned(), AttrVal::I64(i64::from(mm.controls.requested_splits))));
        }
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
            composite_name: if mm.grouped.is_some() {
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
        };
        if admit(&candidate) {
            if !has_synthetic_a {
                return Some(SyntheticGemmCandidate {
                    replacement: candidate,
                    cost_delta_seconds,
                });
            }
            if best_synthetic
                .as_ref()
                .is_none_or(|b| cost_delta_seconds < b.cost_delta_seconds)
            {
                best_synthetic = Some(SyntheticGemmCandidate {
                    replacement: candidate,
                    cost_delta_seconds,
                });
            }
        }
    }
    best_synthetic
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

    let mut cur = target_val;
    let root_val = loop {
        let Some((nid, _)) = index.producer_of(cur) else {
            break cur;
        };
        if claimed.contains(&nid) || nid == dot_id || seen.contains(&nid) {
            break cur;
        }
        let node = graph.node(nid);
        if node.results.len() != 1 || !is_fusible_prologue_op(&node.op) {
            break cur;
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
    };

    if visited.is_empty() || root_val == target_val {
        return None;
    }
    let root_shape = graph.value_shape(root_val);
    if !grid.matches_element_grid(root_shape) {
        return None;
    }
    let root_mma = root_shape.dtype.to_stored_mma_dtype()?;
    let root_stored = Stored::Elements(root_mma);

    // Reverse into topological order (root -> target_val).
    visited.reverse();
    // Prologue lane 0 reads the already-rounded stored tensor (`root_stored`).
    let hook = compile_hook_subgraph(graph, index, grid, &[root_val], &visited, &[target_val], false)?;
    // Verify the prologue output dtype matches the GEMM's multiplied MMA dtype.
    let expected_hdt = target_mma_to_hook_dtype(target_mma_dtype)?;
    if hook.program.outputs().len() != 1 || hook.program.outputs()[0].dtype != expected_hdt {
        return None;
    }

    Some(PrologueCapture { root_val, root_stored, hook, all_nodes: visited })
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
    let region = collect_forward_elementwise_region(
        graph,
        index,
        claimed,
        dot_id,
        dot_out,
        grid,
        is_fusible_epilogue_op,
        true,
    )?;

    // GEMM epilogue lane 0 is the unrounded F32 MMA accumulator, so non-F32 `Dot` outputs
    // (`bf16`/`f16`) must round to `dot_out`'s dtype before downstream epilogue consumers.
    let hook = compile_hook_subgraph(
        graph,
        index,
        grid,
        &[dot_out],
        &region.nodes,
        &region.outputs,
        true,
    )?;
    Some(EpilogueCapture { hook, nodes: region.nodes })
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
