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
//!   `rime_ptx::codegen::cost::gemm_product_seconds` (CM02) + eliminated intermediate DRAM traffic.

use std::collections::{HashMap, HashSet, VecDeque};

use rime_ptx::codegen::cost::{
    GemmQuotedLaunch, PairMode, bare_dense_product_seconds_mode, defers_hooked_bf16_dense_fusion,
    defers_hopper_bf16_batched_gemm, defers_hopper_bf16_syrk, gemm_product_delta_seconds,
    gemm_product_seconds_mode, is_plain_bf16_dense_deferred_request,
};
use rime_ptx::codegen::gemm::epilogue::{GemmEpilogueScales, PlannedGemmKernel};
use rime_ptx::codegen::gemm::grouped::{
    GroupedCall, GroupedGemmSpec, plan_grouped_gmm_called, plan_grouped_tgmm_called,
    plan_grouped_tgmm_pair,
};
use rime_ptx::codegen::gemm::hooked::{
    Hooks, Packing, Read, Stored, infer_output_dtype as infer_gemm_output_dtype, multiplied_as,
};
use rime_ptx::codegen::gemm::persistent::{
    SplitPair, Stage4GemmSpec, plan_stage4_gemm_hooked, plan_stage4_gemm_pair_for,
};
use rime_ptx::codegen::gemm::plan::{
    GemmEpilogue, GemmGatherMode, GemmKernelKind, GemmOutputDType, GemmPlanRequest, GemmScaleMode,
    weight_only_codes,
};
use rime_ptx::codegen::gemm::specialized::{
    BatchedGemmSpec, SyrkSpec, plan_batched_gemm_with_facts, plan_syrk_with_facts,
};
use rime_ptx::codegen::hooks::{
    Axis as HookAxis, Binary as HookBinary, Index as HookIndex, Node as HookNode,
    Program as HookProgram,
};
use rime_ptx::codegen::ir::MmaDType;
use rime_ptx::codegen::legalize::NvidiaTargetFacts;
use rime_ptx::codegen::tma::{BufferContract, KernelParamBinding};

use crate::hook_build::{
    CompiledHook, TileGrid, collect_forward_elementwise_region, compile_hook_subgraph,
    is_region_cycle_free,
};
use crate::ir::{
    AttrVal, BinaryOp, DotDims, Dtype, Graph, GraphIndex, NodeId, Op, Replacement, SlotShape,
    UnaryOp, ValueId, has_duplicate_attrs, validate_abi_slots,
};
use crate::{RewriteOptions, deterministic_splits};

/// Schedule and execution controls carried identically through `plan_stage4_gemm_hooked`,
/// CM02 costing, and emitted `rime.gemm` composite attributes (matching `stage4_gemm.rs` defaults).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct GemmControls {
    pub(crate) persistent: bool,
    pub(crate) uses_pdl: bool,
    pub(crate) uses_clc: bool,
    pub(crate) accurate: bool,
    pub(crate) requested_tile_m: u32,
    pub(crate) requested_tile_n: u32,
    pub(crate) requested_tile_k: u32,
    pub(crate) requested_stages: u32,
    pub(crate) requested_splits: u32,
    pub(crate) explicit: bool,
    pub(crate) deterministic: bool,
}

impl GemmControls {
    /// Parses one schedule/execution control attribute, returning `Some(true)` if consumed,
    /// `Some(false)` if `key` is not a control attribute, or `None` on invalid value type/scope.
    pub(crate) fn parse_attr(
        &mut self,
        key: &str,
        val: &AttrVal,
        allow_splits: bool,
        allow_dense_only: bool,
    ) -> Option<bool> {
        let req_u32 = |v: &AttrVal| -> Option<u32> {
            let AttrVal::I64(x) = v else { return None };
            u32::try_from(*x).ok()
        };
        match key {
            "accurate" => {
                let AttrVal::Bool(b) = val else { return None };
                self.accurate = *b;
            }
            "persistent" => {
                let AttrVal::Bool(b) = val else { return None };
                self.persistent = *b;
            }
            "uses_pdl" => {
                let AttrVal::Bool(b) = val else { return None };
                self.uses_pdl = *b;
            }
            "uses_clc" => {
                let AttrVal::Bool(b) = val else { return None };
                self.uses_clc = *b;
            }
            "requested_tile_m" => self.requested_tile_m = req_u32(val)?,
            "requested_tile_n" => self.requested_tile_n = req_u32(val)?,
            "requested_tile_k" => self.requested_tile_k = req_u32(val)?,
            "requested_stages" => self.requested_stages = req_u32(val)?,
            "requested_splits" if allow_splits => self.requested_splits = req_u32(val)?,
            "explicit" if allow_dense_only => {
                let AttrVal::Bool(b) = val else { return None };
                self.explicit = *b;
            }
            "deterministic" if allow_dense_only => {
                let AttrVal::Bool(b) = val else { return None };
                self.deterministic = *b;
            }
            _ => return Some(false),
        }
        Some(true)
    }

    /// Builds a [`GemmPlanRequest`] carrying these schedule/execution controls.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_request(
        &self,
        kind: GemmKernelKind,
        dtype: MmaDType,
        output_dtype: GemmOutputDType,
        epilogue: GemmEpilogue,
        scale_mode: GemmScaleMode,
        gather_mode: GemmGatherMode,
        dims: [u32; 4],
        accumulate: bool,
        tiled_scales: bool,
        accurate: bool,
        requested_splits: u32,
    ) -> GemmPlanRequest {
        GemmPlanRequest {
            kind,
            dtype,
            output_dtype,
            epilogue,
            scale_mode,
            gather_mode,
            m: dims[0],
            n: dims[1],
            k: dims[2],
            groups: dims[3],
            accumulate,
            tiled_scales,
            persistent: self.persistent,
            uses_pdl: self.uses_pdl,
            uses_clc: self.uses_clc,
            accurate,
            requested_tile_m: self.requested_tile_m,
            requested_tile_n: self.requested_tile_n,
            requested_tile_k: self.requested_tile_k,
            requested_stages: self.requested_stages,
            requested_splits,
        }
    }

    /// Appends canonical schedule/execution control attributes for `rime.gemm` / `rime.grouped_gmm`.
    pub(crate) fn push_attrs(&self, attrs: &mut Vec<(String, AttrVal)>, grouped: bool) {
        attrs.push(("persistent".to_owned(), AttrVal::Bool(self.persistent)));
        if !grouped && self.explicit {
            attrs.push(("explicit".to_owned(), AttrVal::Bool(true)));
        }
        if !grouped && self.deterministic {
            attrs.push(("deterministic".to_owned(), AttrVal::Bool(true)));
        }
        if self.uses_pdl {
            attrs.push(("uses_pdl".to_owned(), AttrVal::Bool(true)));
        }
        if self.uses_clc {
            attrs.push(("uses_clc".to_owned(), AttrVal::Bool(true)));
        }
        if self.requested_tile_m > 0 {
            attrs.push(("requested_tile_m".to_owned(), AttrVal::I64(i64::from(self.requested_tile_m))));
        }
        if self.requested_tile_n > 0 {
            attrs.push(("requested_tile_n".to_owned(), AttrVal::I64(i64::from(self.requested_tile_n))));
        }
        if self.requested_tile_k > 0 {
            attrs.push(("requested_tile_k".to_owned(), AttrVal::I64(i64::from(self.requested_tile_k))));
        }
        if self.requested_stages > 0 {
            attrs.push(("requested_stages".to_owned(), AttrVal::I64(i64::from(self.requested_stages))));
        }
        if !grouped && self.requested_splits > 0 {
            attrs.push(("requested_splits".to_owned(), AttrVal::I64(i64::from(self.requested_splits))));
        }
    }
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
            explicit: false,
            deterministic: false,
        }
    }
}

/// Optional grouped-GEMM call operands beyond `(A, B, offsets)`: weight-only block scales (`sfb`),
/// gathered-row index table (`gather`), and matrix-bank start offset (`first`).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct GroupedMatmulExtras {
    pub(crate) scale_mode: GemmScaleMode,
    pub(crate) sfb_val: Option<ValueId>,
    pub(crate) gather_mode: GemmGatherMode,
    pub(crate) gather_val: Option<ValueId>,
    pub(crate) first_val: Option<ValueId>,
    pub(crate) shared_matrix: bool,
}

impl Default for GroupedMatmulExtras {
    fn default() -> Self {
        Self {
            scale_mode: GemmScaleMode::None,
            sfb_val: None,
            gather_mode: GemmGatherMode::None,
            gather_val: None,
            first_val: None,
            shared_matrix: false,
        }
    }
}

impl GroupedMatmulExtras {
    pub(crate) fn push_attrs(&self, attrs: &mut Vec<(String, AttrVal)>) {
        if self.scale_mode != GemmScaleMode::None {
            attrs.push(("scale_mode".to_owned(), AttrVal::Str(self.scale_mode.tag().to_owned())));
        }
        if self.gather_mode != GemmGatherMode::None {
            attrs.push((
                "gather_mode".to_owned(),
                AttrVal::Str(gather_mode_wire_name(self.gather_mode).to_owned()),
            ));
        }
        if self.first_val.is_some() {
            attrs.push(("first".to_owned(), AttrVal::Bool(true)));
        }
    }
}

/// Parsed 2D dense or ragged grouped matrix multiplication geometry extracted from `Op::Dot`,
/// plain `rime.gemm`, or plain / weight-only / gathered `rime.grouped_gmm`.
#[derive(Clone)]
pub(crate) struct DenseMatmul {
    pub(crate) a_val: ValueId,
    pub(crate) b_val: ValueId,
    pub(crate) out_val: ValueId,
    /// `(offsets_val, groups)` for `rime.grouped_gmm`, `None` for dense `Op::Dot` / `rime.gemm`.
    pub(crate) grouped: Option<(ValueId, u32)>,
    pub(crate) grouped_extras: GroupedMatmulExtras,
    pub(crate) m: u64,
    pub(crate) n: u64,
    pub(crate) k: u64,
    pub(crate) row_dims: Vec<u64>,
    pub(crate) b_kn: bool,
    pub(crate) mma_dtype: MmaDType,
    pub(crate) controls: GemmControls,
}

impl DenseMatmul {
    #[allow(clippy::too_many_arguments)]
    fn dense(
        a_val: ValueId,
        b_val: ValueId,
        out_val: ValueId,
        m: u64,
        n: u64,
        k: u64,
        row_dims: Vec<u64>,
        b_kn: bool,
        mma_dtype: MmaDType,
        controls: GemmControls,
    ) -> Self {
        Self {
            a_val, b_val, out_val, grouped: None, grouped_extras: GroupedMatmulExtras::default(),
            m, n, k, row_dims, b_kn, mma_dtype, controls,
        }
    }

    pub(crate) fn a_rows(&self, graph: &Graph) -> u64 {
        if self.grouped_extras.gather_mode == GemmGatherMode::GatheredRows {
            graph.value_shape(self.a_val).dims[0]
        } else {
            self.m
        }
    }

    pub(crate) fn plan_request(
        &self,
        output_dtype: GemmOutputDType,
        epilogue: GemmEpilogue,
        b_parts: u8,
        tiled_scales: bool,
        accurate: bool,
    ) -> Option<GemmPlanRequest> {
        let grouped = self.grouped.is_some();
        Some(GemmPlanRequest {
            kind: if grouped { GemmKernelKind::GroupedGmm } else { GemmKernelKind::Dense },
            dtype: self.mma_dtype,
            output_dtype,
            epilogue,
            scale_mode: self.grouped_extras.scale_mode,
            gather_mode: self.grouped_extras.gather_mode,
            m: u32::try_from(self.m).ok()?,
            n: u32::try_from(self.n.checked_mul(u64::from(b_parts))?).ok()?,
            k: u32::try_from(self.k).ok()?,
            groups: self.grouped.map_or(1, |(_, g)| g),
            accumulate: false,
            tiled_scales,
            persistent: self.controls.persistent,
            uses_pdl: self.controls.uses_pdl,
            uses_clc: self.controls.uses_clc,
            accurate,
            requested_tile_m: self.controls.requested_tile_m,
            requested_tile_n: self.controls.requested_tile_n,
            requested_tile_k: self.controls.requested_tile_k,
            requested_stages: self.controls.requested_stages,
            requested_splits: if grouped { 0 } else { self.controls.requested_splits },
        })
    }
}

/// Parsed 3D batched matrix multiplication geometry extracted from a batched `Op::Dot`.
struct BatchedMatmul {
    a_val: ValueId,
    b_val: ValueId,
    out_val: ValueId,
    b_rank: usize,
    batch: u64,
    m: u64,
    n: u64,
    k: u64,
    a_km: bool,
    b_kn: bool,
    mma_dtype: MmaDType,
}

const fn is_materialized_op(op: &Op) -> bool {
    !matches!(op, Op::Reshape | Op::Bitcast | Op::Broadcast { .. } | Op::Constant(_))
}

/// Whether every consumer of `val` (walking through zero-cost `Reshape`/`Bitcast` layout views)
/// is a typed fusible consumer that absorbs a bare `Op::Convert` directly without launching a
/// standalone cast kernel.
fn downstream_absorbs_cast(graph: &Graph, index: &GraphIndex, val: ValueId) -> bool {
    let mut stack = vec![val];
    let mut seen = HashSet::new();
    let mut saw_consumer = false;
    while let Some(v) = stack.pop() {
        if !seen.insert(v) {
            continue;
        }
        if index.is_graph_output(v) {
            return false;
        }
        let users = index.users_of(v);
        if users.is_empty() {
            return false;
        }
        for &u in users {
            let node = graph.node(u);
            match &node.op {
                Op::Reshape | Op::Bitcast | Op::Broadcast { .. } => {
                    for &res in &node.results {
                        stack.push(res);
                    }
                }
                Op::Reduce { .. }
                | Op::Transpose { .. }
                | Op::Concatenate { .. }
                | Op::Slice { .. } => {
                    saw_consumer = true;
                }
                // XLA `PriorityFusion` / PJRT loop fusion absorbs bare casts into `dynamic-slice`,
                // `pad`, and the update slice (`operand 1`, not the aliased base `operand 0`) of
                // `dynamic-update-slice` (e.g., scanned layer gradient stacks).
                Op::Opaque { opcode }
                    if matches!(opcode.as_str(), "dynamic-slice" | "pad")
                        || (opcode == "dynamic-update-slice"
                            && node.operands.get(1) == Some(&v)
                            && node.operands.first() != Some(&v)) =>
                {
                    saw_consumer = true;
                }
                op if op.is_elementwise() => {
                    saw_consumer = true;
                }
                _ => return false,
            }
        }
    }
    saw_consumer
}

/// Parses one epilogue tensor/column scale boolean flag, returning `Some(true)` if matched,
/// `Some(false)` if `key` is another attribute, or `None` on non-bool value.
pub(crate) fn parse_epilogue_scale_attr(
    scales: &mut GemmEpilogueScales,
    key: &str,
    val: &AttrVal,
) -> Option<bool> {
    let slot = match key {
        "has_a_tensor_scale" => &mut scales.has_a_tensor_scale,
        "has_b_tensor_scale" => &mut scales.has_b_tensor_scale,
        "has_b_column_scales" => &mut scales.has_b_column_scales,
        _ => return Some(false),
    };
    let AttrVal::Bool(b) = val else { return None };
    *slot = *b;
    Some(true)
}

/// Computes `(boundary_saved_bytes, severed_bytes, net_eliminated_kernels)` for absorbing
/// `epilogue` into a product producing `out_val`.
fn epilogue_standalone_cost(
    graph: &Graph,
    index: &GraphIndex,
    out_val: ValueId,
    epilogue: &EpilogueCapture,
    replaced_set: &HashSet<NodeId>,
    seen_severed: &mut HashSet<ValueId>,
    only_region_memo: &mut HashMap<ValueId, bool>,
) -> (u64, u64, f64) {
    let out_bytes = graph.value_shape(out_val).byte_size().unwrap_or(0);
    let (severed_bytes, s_cnt) = crate::hook_build::severed_side_materialization_cost(
        graph,
        index,
        &epilogue.hook.sides,
        replaced_set,
        seen_severed,
        only_region_memo,
    );
    // A bare `Convert` whose sole consumers are fusible ops (e.g. `Reduce`/`Transpose`/`Slice`)
    // never launches a standalone cast kernel: hoisting it into the producer eliminates 0 launches
    // and changes consumer read traffic by `out_bytes - primary_bytes` (saving traffic when
    // narrowing, increasing traffic when widening).
    if epilogue.hook.sides.is_empty()
        && epilogue.hook.outputs.len() == 1
        && epilogue
            .nodes
            .iter()
            .all(|&nid| matches!(graph.node(nid).op, Op::Convert | Op::Reshape | Op::Bitcast))
        && let Some(primary_val) = epilogue.hook.outputs[0].value
        && downstream_absorbs_cast(graph, index, primary_val)
    {
        let primary_bytes = graph.value_shape(primary_val).byte_size().unwrap_or(0);
        return (out_bytes, severed_bytes.saturating_add(primary_bytes), 0.0);
    }
    // The two launch prices account for their own operands and outputs. Add the standalone
    // element kernel's inputs and newly materialized results to the bare path.
    let boundary_saved_bytes = out_bytes
        + epilogue
            .hook
            .outputs
            .iter()
            .chain(&epilogue.hook.sides)
            .filter_map(|s| s.value)
            .filter(|&v| v != out_val)
            .filter_map(|v| graph.value_shape(v).byte_size())
            .sum::<u64>();
    let net_eliminated_kernels = if s_cnt == 0 { 1.0 } else { 0.0 };
    (boundary_saved_bytes, severed_bytes, net_eliminated_kernels)
}

/// Appends `"hook"` and optional `"inplace_side"` attributes for an epilogue hook onto `attrs`.
#[allow(clippy::too_many_arguments)]
fn push_epilogue_hook_attrs(
    attrs: &mut Vec<(String, AttrVal)>,
    index: &GraphIndex,
    epi: &EpilogueCapture,
    expected_dims: &[u64],
    output_dtype: GemmOutputDType,
    fused_planned: &PlannedGemmKernel,
    fused_is_split: bool,
    operands: &[SlotShape],
    replaced_set: &HashSet<NodeId>,
) {
    attrs.push(("hook".to_owned(), AttrVal::Str(epi.hook.program.canonical())));
    let allows_raw_alias = fused_is_split
        || fused_planned
            .formal_abi
            .param_roles
            .contains(&rime_ptx::codegen::abi::FormalParamRole::DeviceRet(0));
    if allows_raw_alias
        && let Some(side) = match_inplace_hook_side(
            index,
            epi,
            HookIndex::ELEMENT,
            expected_dims,
            output_dtype,
            operands,
            replaced_set,
        )
    {
        attrs.push(("inplace_side".to_owned(), AttrVal::I64(i64::from(side))));
    }
}

pub(crate) fn is_coordinate_free_elementwise(program: &HookProgram) -> bool {
    program.sides().is_empty()
        && !program
            .nodes()
            .iter()
            .any(|n| matches!(n, HookNode::Coordinate(_) | HookNode::Index(_)))
}

/// Fuses eligible `Op::Dot` (dense or batched), plain `rime.gemm`, and plain `rime.grouped_gmm`
/// regions in `graph` into hooked `rime.gemm` / `rime.grouped_gmm` / `rime.batched_gemm` replacements.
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
        if let Op::Dot(dims) = &node.op
            && let Some(bm) = match_batched_matmul(graph, node.id, dims)
        {
            if let Some(rep) = try_fuse_batched_matmul(graph, index, target, options, admit, claimed, node.id, &bm) {
                for &nid in &rep.replaced_nodes {
                    claimed.insert(nid);
                }
                out.push(rep);
            }
            continue;
        }
        if let Some(rep) = reuse_add_operand(graph, index, node, options)
            && admit(&rep)
        {
            claimed.insert(node.id);
            out.push(rep);
            continue;
        }
        let (mm, require_hook) = match &node.op {
            Op::Dot(dims) => match match_dense_matmul(graph, node.id, dims) {
                Some(mm) => (mm, false),
                None => continue,
            },
            Op::Composite { name, version: 1, attrs } if name == "rime.gemm" => {
                match match_plain_gemm_composite(graph, node.id, attrs, false) {
                    Some(mm) => (mm, true),
                    None => {
                        if let Some(rep) = try_fuse_existing_product(
                            graph, index, target, options, admit, claimed, node.id,
                            GemmKernelKind::Dense, attrs,
                        ) {
                            for &nid in &rep.replaced_nodes {
                                claimed.insert(nid);
                            }
                            out.push(rep);
                        }
                        continue;
                    }
                }
            }
            Op::Composite { name, version: 1, attrs } if name == "rime.grouped_gmm" => {
                match match_plain_gemm_composite(graph, node.id, attrs, true) {
                    Some(mm) => (mm, true),
                    None => {
                        if let Some(rep) = try_fuse_existing_product(
                            graph, index, target, options, admit, claimed, node.id,
                            GemmKernelKind::GroupedGmm, attrs,
                        ) {
                            for &nid in &rep.replaced_nodes {
                                claimed.insert(nid);
                            }
                            out.push(rep);
                        }
                        continue;
                    }
                }
            }
            Op::Composite { name, version: 1, attrs } if name == "rime.grouped_tgmm" => {
                if let Some(rep) = try_fuse_grouped_tgmm(graph, index, target, options, admit, claimed, node.id, attrs) {
                    for &nid in &rep.replaced_nodes {
                        claimed.insert(nid);
                    }
                    out.push(rep);
                }
                continue;
            }
            _ => continue,
        };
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

fn match_batched_matmul(graph: &Graph, dot_id: NodeId, dims: &DotDims) -> Option<BatchedMatmul> {
    let node = graph.node(dot_id);
    if node.operands.len() != 2 || node.results.len() != 1 {
        return None;
    }
    let b_rank = dims.lhs_batch.len();
    if b_rank == 0 || dims.lhs_batch != dims.rhs_batch {
        return None;
    }
    // Require contiguous leading batch axes `[0..b_rank]` with any combination of `mk`/`km` and `nk`/`kn`.
    if !dims.lhs_batch.iter().enumerate().all(|(i, &ax)| ax == i) {
        return None;
    }
    let a_val = node.operands[0];
    let b_val = node.operands[1];
    let out_val = node.results[0];
    let a_shape = graph.value_shape(a_val);
    let b_shape = graph.value_shape(b_val);
    let out_shape = graph.value_shape(out_val);
    if a_shape.dtype != b_shape.dtype
        || a_shape.rank() != b_rank + 2
        || b_shape.rank() != b_rank + 2
        || a_shape.dims[..b_rank] != b_shape.dims[..b_rank]
    {
        return None;
    }
    let a_km = match dims.lhs_contract.as_slice() {
        [ax] if *ax == b_rank + 1 => false,
        [ax] if *ax == b_rank => true,
        _ => return None,
    };
    let b_kn = match dims.rhs_contract.as_slice() {
        [ax] if *ax == b_rank + 1 => false,
        [ax] if *ax == b_rank => true,
        _ => return None,
    };
    let mma_dtype = a_shape.dtype.to_mma_dtype()?;
    let batch = a_shape.dims[..b_rank].iter().try_fold(1u64, |acc, &d| acc.checked_mul(d))?;
    let (m, k) = if a_km {
        (a_shape.dims[b_rank + 1], a_shape.dims[b_rank])
    } else {
        (a_shape.dims[b_rank], a_shape.dims[b_rank + 1])
    };
    let (n, bk) = if b_kn {
        (b_shape.dims[b_rank + 1], b_shape.dims[b_rank])
    } else {
        (b_shape.dims[b_rank], b_shape.dims[b_rank + 1])
    };
    if batch == 0 || m == 0 || n == 0 || k == 0 || bk != k {
        return None;
    }
    if out_shape.dims.len() != b_rank + 2
        || out_shape.dims[..b_rank] != a_shape.dims[..b_rank]
        || out_shape.dims[b_rank] != m
        || out_shape.dims[b_rank + 1] != n
    {
        return None;
    }
    Some(BatchedMatmul { a_val, b_val, out_val, b_rank, batch, m, n, k, a_km, b_kn, mma_dtype })
}

/// Checks if a batched `Op::Dot` operand comes from an unclaimed trailing-2-axis `Op::Transpose`
/// (`[0, ..., b_rank-1, b_rank+1, b_rank]`), returning `(src, !flipped, Some((tid, bytes)))`.
fn unwrap_batched_transpose(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    val: ValueId,
    flipped: bool,
    b_rank: usize,
) -> (ValueId, bool, Option<(NodeId, u64)>) {
    let Some((pid, _)) = index.producer_of(val) else {
        return (val, flipped, None);
    };
    if claimed.contains(&pid) {
        return (val, flipped, None);
    }
    let node = graph.node(pid);
    let Op::Transpose { perm } = &node.op else {
        return (val, flipped, None);
    };
    if node.operands.len() != 1
        || perm.len() != b_rank + 2
        || !perm[..b_rank].iter().enumerate().all(|(i, &ax)| ax == i)
        || perm[b_rank] != b_rank + 1
        || perm[b_rank + 1] != b_rank
    {
        return (val, flipped, None);
    }
    let bytes = graph.value_shape(val).byte_size().unwrap_or(0);
    (node.operands[0], !flipped, Some((pid, bytes)))
}

struct BatchedLayout {
    a_val: ValueId,
    b_val: ValueId,
    a_km: bool,
    b_kn: bool,
    trs: Vec<(NodeId, ValueId, u64)>,
}

struct BatchedOutcome {
    epilogue: GemmEpilogue,
    bias_op: Option<SlotShape>,
    res_op: Option<SlotShape>,
    acc_op: Option<SlotShape>,
    out_val: ValueId,
    nodes: Vec<NodeId>,
    helpers: Vec<NodeId>,
    saved_s: f64,
}

const fn batched_epilogue_wire_name(ep: GemmEpilogue) -> &'static str {
    match ep {
        GemmEpilogue::Plain => "plain",
        GemmEpilogue::Bias => "bias",
        GemmEpilogue::ResidualAdd => "residual",
        GemmEpilogue::BiasResidualAdd => "bias_residual",
        GemmEpilogue::Silu => "silu",
        GemmEpilogue::Gelu => "gelu",
        GemmEpilogue::ReluSq => "relu_sq",
        GemmEpilogue::SwigluPacked => "swiglu",
        GemmEpilogue::GegluPacked => "geglu",
    }
}

/// Matches an unclaimed F32 broadcast `[...batch_dims, N] -> [...batch_dims, M, N]` (or `[N]`
/// when `batch == 1`), optionally preceded by an unclaimed `Reshape`, returning `(bias_val, helpers)`.
fn match_batched_bias(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    val: ValueId,
    bm: &BatchedMatmul,
) -> Option<(ValueId, Vec<NodeId>)> {
    let out_dims = &graph.value_shape(bm.out_val).dims;
    let (bc_id, _) = index.producer_of(val)?;
    if claimed.contains(&bc_id) {
        return None;
    }
    let bc_node = graph.node(bc_id);
    let Op::Broadcast { dims } = &bc_node.op else {
        return None;
    };
    if bc_node.operands.len() != 1 {
        return None;
    }
    let src = bc_node.operands[0];
    let src_sh = graph.value_shape(src);
    if src_sh.dtype != Dtype::F32 {
        return None;
    }
    let col_axis = bm.b_rank + 1;
    let full_batch_bias = dims.len() == bm.b_rank + 1
        && dims[..bm.b_rank].iter().enumerate().all(|(i, &ax)| ax == i)
        && dims[bm.b_rank] == col_axis
        && src_sh.dims.len() == bm.b_rank + 1
        && src_sh.dims[..bm.b_rank] == out_dims[..bm.b_rank]
        && src_sh.dims[bm.b_rank] == bm.n;
    let unit_batch_bias = bm.batch == 1
        && dims.as_slice() == [col_axis]
        && src_sh.dims.as_slice() == [bm.n];
    if !full_batch_bias && !unit_batch_bias {
        return None;
    }
    let mut helpers = vec![bc_id];
    let mut bias_val = src;
    if let Some((rs_id, _)) = index.producer_of(src)
        && !claimed.contains(&rs_id)
        && matches!(graph.node(rs_id).op, Op::Reshape | Op::Bitcast)
        && graph.node(rs_id).operands.len() == 1
    {
        let inner = graph.node(rs_id).operands[0];
        let inner_sh = graph.value_shape(inner);
        if inner_sh.dtype == Dtype::F32 && inner_sh.num_elements() == bm.batch.checked_mul(bm.n) {
            bias_val = inner;
            helpers.push(rs_id);
        }
    }
    Some((bias_val, helpers))
}

/// Matches a fusible FP32 batched activation (`UnaryOp::Silu`, `GeluTanh`, or
/// `ReluSq` = `Max(x, 0)^2`) consuming `cur_val` exclusively.
///
/// Expanded `x * sigmoid(x)` is intentionally NOT folded into `GemmEpilogue::Silu` because
/// `hooks::emit::emit_unary(Unary::Silu)` clamps `x <= -88` to `+0.0` (avoiding `-inf * 0 = NaN`),
/// which differs from raw IEEE multiplication at `-inf`.
fn match_batched_activation(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    cur_val: ValueId,
) -> Option<(GemmEpilogue, ValueId, Vec<NodeId>, Vec<NodeId>)> {
    if index.is_graph_output(cur_val) || graph.value_shape(cur_val).dtype != Dtype::F32 {
        return None;
    }
    let cur_numel = graph.value_shape(cur_val).num_elements()?;
    let &[uid] = index.users_of(cur_val) else {
        return None;
    };
    if claimed.contains(&uid) {
        return None;
    }
    let u = graph.node(uid);
    if u.results.len() != 1 {
        return None;
    }
    let uout = u.results[0];
    let ush = graph.value_shape(uout);
    if ush.dtype != Dtype::F32 || ush.num_elements() != Some(cur_numel) {
        return None;
    }
    match u.op {
        Op::Unary(UnaryOp::Silu) if u.operands.as_slice() == [cur_val] => {
            return Some((GemmEpilogue::Silu, uout, vec![uid], Vec::new()));
        }
        Op::Unary(UnaryOp::GeluTanh) if u.operands.as_slice() == [cur_val] => {
            return Some((GemmEpilogue::Gelu, uout, vec![uid], Vec::new()));
        }
        Op::Binary(BinaryOp::Max) if u.operands.len() == 2 => {
            let z = if u.operands[0] == cur_val {
                u.operands[1]
            } else if u.operands[1] == cur_val {
                u.operands[0]
            } else {
                return None;
            };
            if graph.value_shape(z).dtype != Dtype::F32
                || index.scalar_const(graph, z).and_then(|c| c.as_f32_bits())
                    != Some(0.0f32.to_bits())
            {
                return None;
            }
            if index.is_graph_output(uout) {
                return None;
            }
            let &[sq_id] = index.users_of(uout) else {
                return None;
            };
            if claimed.contains(&sq_id) {
                return None;
            }
            let sq = graph.node(sq_id);
            if matches!(sq.op, Op::Binary(BinaryOp::Mul))
                && sq.operands.as_slice() == [uout, uout]
                && sq.results.len() == 1
            {
                let mut helpers = Vec::new();
                let mut cur_z = z;
                let mut seen = HashSet::new();
                while seen.insert(cur_z)
                    && let Some((zid, _)) = index.producer_of(cur_z)
                    && !claimed.contains(&zid)
                {
                    let zn = graph.node(zid);
                    match zn.op {
                        Op::Constant(_) => {
                            helpers.push(zid);
                            break;
                        }
                        Op::Broadcast { .. } | Op::Reshape | Op::Bitcast | Op::Convert => {
                            helpers.push(zid);
                            let Some(&next) = zn.operands.first() else {
                                break;
                            };
                            cur_z = next;
                        }
                        _ => break,
                    }
                }
                return Some((GemmEpilogue::ReluSq, sq.results[0], vec![uid, sq_id], helpers));
            }
        }
        _ => {}
    }
    None
}

/// Appends downstream narrow-cast and trailing-add (`ResidualAdd`, `BiasResidualAdd`, or
/// `accumulate=true`) outcomes from an intermediate FP32 stage `cur_val`.
struct BatchedStage<'a> {
    epilogue: GemmEpilogue,
    cur_val: ValueId,
    bias_op: Option<SlotShape>,
    nodes: Vec<NodeId>,
    helpers: Vec<NodeId>,
    saved_s: f64,
    bm: &'a BatchedMatmul,
}

fn collect_batched_trailing_outcomes(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    target: NvidiaTargetFacts,
    stage: BatchedStage<'_>,
    outcomes: &mut Vec<BatchedOutcome>,
) {
    let bw = crate::dram_bytes_per_sec(target);
    let launch_s = crate::kernel_launch_seconds(target);
    let cur_bytes = graph.value_shape(stage.cur_val).byte_size().unwrap_or(0);
    let out_numel = graph.value_shape(stage.bm.out_val).num_elements();
    let res_dims = vec![stage.bm.batch, stage.bm.m, stage.bm.n];

    // Push the FP32 stage itself (for bare `Plain`, `saved_s = 0.0`).
    outcomes.push(BatchedOutcome {
        epilogue: stage.epilogue,
        bias_op: stage.bias_op.clone(),
        res_op: None,
        acc_op: None,
        out_val: stage.cur_val,
        nodes: stage.nodes.clone(),
        helpers: stage.helpers.clone(),
        saved_s: stage.saved_s,
    });

    if index.is_graph_output(stage.cur_val) || graph.value_shape(stage.cur_val).dtype != Dtype::F32 {
        return;
    }
    let &[user_id] = index.users_of(stage.cur_val) else {
        return;
    };
    if claimed.contains(&user_id) || stage.nodes.contains(&user_id) {
        return;
    }
    let user = graph.node(user_id);

    // A. Trailing narrowing cast `Convert(F32 -> Bf16/F16)` directly from FP32 accumulators.
    if matches!(user.op, Op::Convert)
        && user.operands.as_slice() == [stage.cur_val]
        && user.results.len() == 1
    {
        let conv_out = user.results[0];
        let conv_sh = graph.value_shape(conv_out);
        if matches!(conv_sh.dtype, Dtype::Bf16 | Dtype::F16) && conv_sh.num_elements() == out_numel {
            let mut nodes = stage.nodes.clone();
            nodes.push(user_id);
            outcomes.push(BatchedOutcome {
                epilogue: stage.epilogue,
                bias_op: stage.bias_op.clone(),
                res_op: None,
                acc_op: None,
                out_val: conv_out,
                nodes,
                helpers: stage.helpers.clone(),
                saved_s: stage.saved_s + launch_s + cur_bytes.saturating_mul(2) as f64 / bw,
            });
        }
        return;
    }

    // B. Trailing `Add(cur_val, other_f32)` + optional single-rounding narrow cast
    //    `Convert(Bf16/F16, cur_val + Convert(F32, res_narrow))`.
    if !matches!(user.op, Op::Binary(BinaryOp::Add))
        || user.operands.len() != 2
        || user.results.len() != 1
    {
        return;
    }
    let other = if user.operands[0] == stage.cur_val {
        user.operands[1]
    } else if user.operands[1] == stage.cur_val {
        user.operands[0]
    } else {
        return;
    };
    let add_out = user.results[0];
    let add_shape = graph.value_shape(add_out);
    let other_shape = graph.value_shape(other);
    if other_shape.dtype != Dtype::F32
        || add_shape.dtype != Dtype::F32
        || other_shape.num_elements() != out_numel
        || add_shape.num_elements() != out_numel
    {
        return;
    }

    struct BatchedAddForm {
        res_val: ValueId,
        res_dt: Dtype,
        out_val: ValueId,
        nodes: Vec<NodeId>,
        helpers: Vec<NodeId>,
        saved_s: f64,
    }
    let mut add_forms: Vec<BatchedAddForm> = Vec::new();
    // Narrowed form: `Convert(Bf16/F16, cur_val + Convert(F32, res_narrow))`.
    if !index.is_graph_output(add_out)
        && let &[conv_id] = index.users_of(add_out)
        && !claimed.contains(&conv_id)
        && !stage.nodes.contains(&conv_id)
        && matches!(graph.node(conv_id).op, Op::Convert)
        && graph.node(conv_id).operands.as_slice() == [add_out]
        && graph.node(conv_id).results.len() == 1
        && let Some((widen_id, _)) = index.producer_of(other)
        && !claimed.contains(&widen_id)
        && !stage.nodes.contains(&widen_id)
        && matches!(graph.node(widen_id).op, Op::Convert)
        && graph.node(widen_id).operands.len() == 1
    {
        let conv_out = graph.node(conv_id).results[0];
        let conv_sh = graph.value_shape(conv_out);
        let res_narrow = graph.node(widen_id).operands[0];
        let res_sh = graph.value_shape(res_narrow);
        if matches!(conv_sh.dtype, Dtype::Bf16 | Dtype::F16)
            && res_sh.dtype == conv_sh.dtype
            && res_sh.num_elements() == out_numel
        {
            let mut nodes = stage.nodes.clone();
            nodes.extend([user_id, conv_id]);
            let mut helpers = stage.helpers.clone();
            helpers.push(widen_id);
            let extra_s = 2.0 * launch_s + cur_bytes.saturating_mul(4) as f64 / bw;
            add_forms.push(BatchedAddForm {
                res_val: res_narrow,
                res_dt: res_sh.dtype,
                out_val: conv_out,
                nodes,
                helpers,
                saved_s: stage.saved_s + extra_s,
            });
        }
    }
    // FP32 form: `cur_val + other_f32`.
    {
        let mut nodes = stage.nodes.clone();
        nodes.push(user_id);
        let extra_s = launch_s + cur_bytes.saturating_mul(2) as f64 / bw;
        add_forms.push(BatchedAddForm {
            res_val: other,
            res_dt: Dtype::F32,
            out_val: add_out,
            nodes,
            helpers: stage.helpers.clone(),
            saved_s: stage.saved_s + extra_s,
        });
    }

    for BatchedAddForm { res_val, res_dt, out_val, nodes, helpers, saved_s } in add_forms {
        let slot = SlotShape::bound(res_val, res_dt, res_dims.clone());
        match stage.epilogue {
            GemmEpilogue::Plain | GemmEpilogue::Bias => {
                // Emit both `accumulate=true` (syrk + dead in-place batched_gemm) and out-of-place
                // `ResidualAdd` / `BiasResidualAdd`.
                let res_ep = if matches!(stage.epilogue, GemmEpilogue::Bias) {
                    GemmEpilogue::BiasResidualAdd
                } else {
                    GemmEpilogue::ResidualAdd
                };
                outcomes.push(BatchedOutcome {
                    epilogue: stage.epilogue,
                    bias_op: stage.bias_op.clone(),
                    res_op: None,
                    acc_op: Some(slot.clone()),
                    out_val,
                    nodes: nodes.clone(),
                    helpers: helpers.clone(),
                    saved_s,
                });
                outcomes.push(BatchedOutcome {
                    epilogue: res_ep,
                    bias_op: stage.bias_op.clone(),
                    res_op: Some(slot),
                    acc_op: None,
                    out_val,
                    nodes,
                    helpers,
                    saved_s,
                });
            }
            GemmEpilogue::Silu | GemmEpilogue::Gelu | GemmEpilogue::ReluSq => {
                // `emit_epilogue_elem_f32` applies `emit_accumulated` AFTER activation (`act(dot) + acc`).
                outcomes.push(BatchedOutcome {
                    epilogue: stage.epilogue,
                    bias_op: None,
                    res_op: None,
                    acc_op: Some(slot),
                    out_val,
                    nodes,
                    helpers,
                    saved_s,
                });
            }
            _ => {}
        }
    }
}

/// True iff `op` is guaranteed to allocate a fresh, non-aliasing, writable materialized buffer
/// (excluding parameters, constants, broadcasts, slices, composites, and opaque ops).
fn produces_fresh_writable_buffer(op: &Op) -> bool {
    (!matches!(op, Op::Constant(_) | Op::Bitcast) && op.is_elementwise())
        || matches!(
            op,
            Op::Transpose { .. }
                | Op::Concatenate { .. }
                | Op::Dot(_)
                | Op::Reduce { .. }
                | Op::Iota { .. }
        )
}

/// If `node` can lower as a zero-copy buffer alias of one operand (`Reshape`, `Bitcast`,
/// same-dtype `Convert`, `Concatenate` with a single non-empty operand, or a `Transpose` keeping
/// all non-unit axes in ascending order), returns that operand.
fn zero_copy_view_source(graph: &Graph, node: &crate::ir::Node) -> Option<ValueId> {
    if node.results.len() != 1 {
        return None;
    }
    if matches!(node.op, Op::Concatenate { .. }) {
        let mut non_empty = node
            .operands
            .iter()
            .copied()
            .filter(|&op| graph.value_shape(op).num_elements() != Some(0));
        let first = non_empty.next()?;
        return non_empty.next().is_none().then_some(first);
    }
    if node.operands.len() != 1 {
        return None;
    }
    let src = node.operands[0];
    let res = node.results[0];
    let is_view = match &node.op {
        Op::Reshape | Op::Bitcast => true,
        Op::Convert => graph.value_shape(src).dtype == graph.value_shape(res).dtype,
        Op::Transpose { perm } => {
            let src_dims = &graph.value_shape(src).dims;
            let mut prev_non_unit: Option<usize> = None;
            perm.iter().all(|&ax| {
                if src_dims.get(ax).copied().unwrap_or(0) <= 1 {
                    true
                } else {
                    let ok = prev_non_unit.is_none_or(|p| ax > p);
                    prev_non_unit = Some(ax);
                    ok
                }
            })
        }
        _ => false,
    };
    is_view.then_some(src)
}

/// Strips zero-copy view ops (`zero_copy_view_source`) to find the underlying storage root of `val`.
fn storage_root_of(graph: &Graph, index: &GraphIndex, mut val: ValueId) -> ValueId {
    let mut seen = HashSet::new();
    while seen.insert(val)
        && let Some((pid, _)) = index.producer_of(val)
        && let Some(src) = zero_copy_view_source(graph, graph.node(pid))
    {
        val = src;
    }
    val
}

/// True iff `val` (tracing through zero-copy views) is backed by a proven freshly-allocated,
/// non-aliasing, dead materialized intermediate whose storage does not escape `rep_set` and does
/// not alias any other operand of the replacement.
fn is_dead_non_param_acc(
    graph: &Graph,
    index: &GraphIndex,
    val: ValueId,
    rep_set: &HashSet<NodeId>,
    other_operands: &[SlotShape],
) -> bool {
    let other_roots: HashSet<ValueId> = other_operands
        .iter()
        .filter_map(|s| s.value)
        .map(|v| storage_root_of(graph, index, v))
        .collect();
    let mut dead_nodes = rep_set.clone();
    let mut cur = val;
    let mut seen = HashSet::new();
    while seen.insert(cur) {
        if index.escapes(cur, &dead_nodes) {
            return false;
        }
        let Some((pid, _)) = index.producer_of(cur) else {
            return false;
        };
        let node = graph.node(pid);
        if let Some(src) = zero_copy_view_source(graph, node) {
            dead_nodes.insert(pid);
            cur = src;
        } else {
            return produces_fresh_writable_buffer(&node.op) && !other_roots.contains(&cur);
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn try_fuse_batched_matmul(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
    admit: &dyn Fn(&Replacement) -> bool,
    claimed: &HashSet<NodeId>,
    dot_id: NodeId,
    bm: &BatchedMatmul,
) -> Option<Replacement> {
    let (Ok(batch), Ok(m), Ok(n), Ok(k)) = (
        u32::try_from(bm.batch),
        u32::try_from(bm.m),
        u32::try_from(bm.n),
        u32::try_from(bm.k),
    ) else {
        return None;
    };
    let bw = crate::dram_bytes_per_sec(target);
    let launch_s = crate::kernel_launch_seconds(target);

    // Collect deduplicated layout options, preferring unwrapped trailing-axis A/B transposes only
    // when every unwrapped transpose is eliminated.
    let (ua, ua_km, a_tr) = unwrap_batched_transpose(graph, index, claimed, bm.a_val, bm.a_km, bm.b_rank);
    let (ub, ub_kn, b_tr) = unwrap_batched_transpose(graph, index, claimed, bm.b_val, bm.b_kn, bm.b_rank);
    let mut layouts: Vec<BatchedLayout> = Vec::with_capacity(4);
    let mut push_layout = |a_val: ValueId, b_val: ValueId, a_km: bool, b_kn: bool, trs: Vec<(NodeId, ValueId, u64)>| {
        if !layouts.iter().any(|l| l.a_val == a_val && l.b_val == b_val && l.a_km == a_km && l.b_kn == b_kn) {
            layouts.push(BatchedLayout { a_val, b_val, a_km, b_kn, trs });
        }
    };
    if let (Some((ta, ab)), Some((tb, bb))) = (a_tr, b_tr) {
        let mut trs = vec![(ta, bm.a_val, ab)];
        if tb != ta {
            trs.push((tb, bm.b_val, bb));
        }
        push_layout(ua, ub, ua_km, ub_kn, trs);
    }
    if let Some((ta, ab)) = a_tr {
        push_layout(ua, bm.b_val, ua_km, bm.b_kn, vec![(ta, bm.a_val, ab)]);
    }
    if let Some((tb, bb)) = b_tr {
        push_layout(bm.a_val, ub, bm.a_km, ub_kn, vec![(tb, bm.b_val, bb)]);
    }
    push_layout(bm.a_val, bm.b_val, bm.a_km, bm.b_kn, Vec::new());

    // Downstream epilogue forms preserving exact `emit_epilogue_elem_f32` FP32 semantics:
    // 1. Plain (+ optional narrow cast / residual add / accumulate)
    // 2. Bias (`dot_f32 + broadcast(bias_f32[B, N])`, + optional narrow cast / residual add / accumulate)
    // 3. Activation (`Silu` / `x*sigmoid(x)` / `Gelu` / `ReluSq`, + optional narrow cast / accumulate)
    let mut outcomes: Vec<BatchedOutcome> = Vec::new();
    let dot_bytes = graph.value_shape(bm.out_val).byte_size().unwrap_or(0);
    collect_batched_trailing_outcomes(
        graph,
        index,
        claimed,
        target,
        BatchedStage {
            epilogue: GemmEpilogue::Plain,
            cur_val: bm.out_val,
            bias_op: None,
            nodes: vec![dot_id],
            helpers: Vec::new(),
            saved_s: 0.0,
            bm,
        },
        &mut outcomes,
    );

    if graph.value_shape(bm.out_val).dtype == Dtype::F32 && !index.is_graph_output(bm.out_val) {
        // Stage 2: Bias `Add(dot_f32, Broadcast(bias_f32[B, N]))`.
        if let &[uid] = index.users_of(bm.out_val)
            && !claimed.contains(&uid)
            && matches!(graph.node(uid).op, Op::Binary(BinaryOp::Add))
            && graph.node(uid).operands.len() == 2
            && graph.node(uid).results.len() == 1
        {
            let add = graph.node(uid);
            let other = if add.operands[0] == bm.out_val { add.operands[1] } else { add.operands[0] };
            let add_out = add.results[0];
            if graph.value_shape(add_out).dtype == Dtype::F32
                && graph.value_shape(add_out).num_elements() == graph.value_shape(bm.out_val).num_elements()
                && let Some((bias_val, bias_helpers)) = match_batched_bias(graph, index, claimed, other, bm)
            {
                let bias_slot = SlotShape::bound(bias_val, Dtype::F32, vec![bm.batch, bm.n]);
                let bias_bytes = graph.value_shape(bias_val).byte_size().unwrap_or(0);
                let bias_saved_s = launch_s
                    + dot_bytes.saturating_mul(2).saturating_add(dot_bytes.saturating_sub(bias_bytes)) as f64 / bw;
                collect_batched_trailing_outcomes(
                    graph,
                    index,
                    claimed,
                    target,
                    BatchedStage {
                        epilogue: GemmEpilogue::Bias,
                        cur_val: add_out,
                        bias_op: Some(bias_slot),
                        nodes: vec![dot_id, uid],
                        helpers: bias_helpers,
                        saved_s: bias_saved_s,
                        bm,
                    },
                    &mut outcomes,
                );
            }
        }

        // Stage 3: Activation (`Silu` / `x*sigmoid(x)` / `Gelu` / `ReluSq`).
        if let Some((act_ep, act_out, act_nodes, act_helpers)) =
            match_batched_activation(graph, index, claimed, bm.out_val)
        {
            let mut nodes = vec![dot_id];
            nodes.extend(&act_nodes);
            let act_saved_s = (act_nodes.len() as f64) * launch_s
                + dot_bytes.saturating_mul((act_nodes.len() as u64).saturating_mul(2)) as f64 / bw;
            collect_batched_trailing_outcomes(
                graph,
                index,
                claimed,
                target,
                BatchedStage {
                    epilogue: act_ep,
                    cur_val: act_out,
                    bias_op: None,
                    nodes,
                    helpers: act_helpers,
                    saved_s: act_saved_s,
                    bm,
                },
                &mut outcomes,
            );
        }
    }

    // Rank key: `(saved_s, rep_nodes.len(), is_syrk, ord)`.
    let mut candidates: Vec<(f64, usize, bool, usize, Replacement)> = Vec::new();
    for layout in &layouts {
        let (a_val, b_val, a_km, b_kn) = (layout.a_val, layout.b_val, layout.a_km, layout.b_kn);
        for outcome in &outcomes {
            let (epilogue, out_val) = (outcome.epilogue, outcome.out_val);
            let mut rep_set: HashSet<NodeId> = outcome.nodes.iter().copied().collect();
            let mut saved_s = outcome.saved_s;

            let extra_slots: Vec<SlotShape> = outcome
                .bias_op
                .iter()
                .chain(outcome.res_op.iter())
                .chain(outcome.acc_op.iter())
                .cloned()
                .collect();

            // Absorb private helpers (bias broadcast/reshape, narrow-res widen, ReluSq zero const)
            // in dependency order only when their results neither feed an operand of this
            // replacement nor escape `rep_set`.
            for &hid in &outcome.helpers {
                if rep_set.contains(&hid) {
                    continue;
                }
                let hres = graph.node(hid).results[0];
                if hres == a_val
                    || hres == b_val
                    || extra_slots.iter().any(|s| s.value == Some(hres))
                {
                    continue;
                }
                let mut probe = rep_set.clone();
                probe.insert(hid);
                if !index.escapes(hres, &probe) {
                    rep_set.insert(hid);
                    if is_materialized_op(&graph.node(hid).op) {
                        let hb = graph.value_shape(hres).byte_size().unwrap_or(0);
                        saved_s += launch_s + hb.saturating_mul(2) as f64 / bw;
                    }
                }
            }

            if !layout.trs.is_empty() {
                let mut check_set = rep_set.clone();
                for &(tid, _, _) in &layout.trs {
                    check_set.insert(tid);
                }
                // Only unwrap a batched transpose when every unwrapped transpose in this layout
                // variant is actually eliminated (neither read by `a_val`/`b_val`/`extra_slots` nor escaping).
                let all_dead = layout.trs.iter().all(|&(_, tv, _)| {
                    tv != a_val
                        && tv != b_val
                        && !extra_slots.iter().any(|s| s.value == Some(tv))
                        && !index.escapes(tv, &check_set)
                });
                if !all_dead {
                    continue;
                }
                for &(tid, _, tbytes) in &layout.trs {
                    rep_set.insert(tid);
                    saved_s += launch_s + tbytes.saturating_mul(2) as f64 / bw;
                }
            }

            let mut rep_nodes: Vec<NodeId> = rep_set.iter().copied().collect();
            rep_nodes.sort_by_key(|nid| index.topo_pos.get(nid).copied().unwrap_or(usize::MAX));

            let out_shape = graph.value_shape(out_val);
            let Some(output_dtype) = wire_to_gemm_out_dtype(out_shape.dtype) else {
                continue;
            };
            if !matches!(output_dtype, GemmOutputDType::F32 | GemmOutputDType::Bf16 | GemmOutputDType::F16) {
                continue;
            }
            let a_dims = if a_km { vec![bm.batch, bm.k, bm.m] } else { vec![bm.batch, bm.m, bm.k] };
            let b_dims = if b_kn { vec![bm.batch, bm.k, bm.n] } else { vec![bm.batch, bm.n, bm.k] };
            let a_slot = SlotShape::bound(a_val, graph.value_shape(a_val).dtype, a_dims);
            let b_slot = SlotShape::bound(b_val, graph.value_shape(b_val).dtype, b_dims);
            let out_bytes = out_shape.byte_size().unwrap_or(0);

            // Symmetric `rime.syrk` halves FLOPs & TMA reads on `X @ X^T` / `X^T @ X` (including
            // trailing narrow cast, unwrapped self-transpose, and exact per-element `accumulate=true`!).
            if matches!(epilogue, GemmEpilogue::Plain)
                && outcome.bias_op.is_none()
                && outcome.res_op.is_none()
                && a_val == b_val
                && a_km == b_kn
                && m == n
                && !options.accurate
            {
                let syrk_acc = outcome.acc_op.is_some();
                let mut syrk_ops = vec![a_slot.clone()];
                let syrk_inplace = outcome.acc_op.as_ref().is_some_and(|acc| {
                    acc.value.is_some_and(|av| is_dead_non_param_acc(graph, index, av, &rep_set, &syrk_ops))
                });
                if let Some(ref acc) = outcome.acc_op {
                    syrk_ops.push(acc.clone());
                }
                let syrk_rets = vec![SlotShape::bound(out_val, out_shape.dtype, vec![bm.batch, bm.m, bm.m])];
                let syrk_spec = SyrkSpec {
                    target_sm: target.target_sm,
                    dtype: bm.mma_dtype,
                    output_dtype,
                    batch: Some(batch),
                    m,
                    k,
                    a_km,
                    accumulate: syrk_acc,
                    uses_pdl: false,
                    requested_tile: 0,
                };
                if !(options.use_cost_gate && defers_hopper_bf16_syrk(&syrk_spec, &target))
                    && is_region_cycle_free(graph, index, &rep_nodes, syrk_ops.iter().filter_map(|s| s.value))
                    && let Ok(planned) = plan_syrk_with_facts(syrk_spec, target)
                    && validate_abi_slots(&planned.formal_abi, &syrk_ops, &syrk_rets, target)
                {
                    let mut attrs = vec![("output_dtype".to_owned(), AttrVal::Str(out_shape.dtype.wire_tag().to_owned()))];
                    if a_km {
                        attrs.push(("a_layout".to_owned(), AttrVal::Str("km".to_owned())));
                    }
                    if syrk_acc {
                        attrs.push(("accumulate".to_owned(), AttrVal::Bool(true)));
                        if syrk_inplace {
                            attrs.push(("inplace".to_owned(), AttrVal::Bool(true)));
                        }
                    }
                    let syrk_saved = saved_s + if syrk_inplace { out_bytes as f64 / bw } else { 0.0 };
                    let ord = candidates.len();
                    candidates.push((
                        syrk_saved,
                        rep_nodes.len(),
                        true,
                        ord,
                        Replacement::new(
                            dot_id,
                            rep_nodes.clone(),
                            "rime.syrk",
                            attrs,
                            syrk_ops,
                            syrk_rets,
                            syrk_saved,
                        ),
                    ));
                }
            }

            let accumulate = outcome.acc_op.is_some();
            let mut base_ops = vec![a_slot, b_slot];
            if let Some(ref bias) = outcome.bias_op {
                base_ops.push(bias.clone());
            }
            if let Some(ref res) = outcome.res_op {
                base_ops.push(res.clone());
            }
            let bgemm_inplace = outcome.acc_op.as_ref().is_some_and(|acc| {
                acc.value.is_some_and(|av| is_dead_non_param_acc(graph, index, av, &rep_set, &base_ops))
            });
            // For `Plain` / `Bias`, prefer `ResidualAdd` / `BiasResidualAdd` when `acc` is live or an
            // undonated parameter; reserve `accumulate=true, inplace=true` for dead intermediates.
            if accumulate
                && matches!(epilogue, GemmEpilogue::Plain | GemmEpilogue::Bias)
                && !bgemm_inplace
            {
                continue;
            }
            let mut operands = base_ops;
            if let Some(ref acc) = outcome.acc_op {
                operands.push(acc.clone());
            }
            let results = vec![SlotShape::bound(out_val, out_shape.dtype, vec![bm.batch, bm.m, bm.n])];
            if !is_region_cycle_free(graph, index, &rep_nodes, operands.iter().filter_map(|s| s.value)) {
                continue;
            }
            let spec = BatchedGemmSpec {
                target_sm: target.target_sm,
                dtype: bm.mma_dtype,
                output_dtype,
                epilogue,
                batch,
                b_batch: 0,
                m,
                n,
                k,
                a_km,
                b_kn,
                accumulate,
                uses_pdl: false,
                accurate: options.accurate,
                deterministic: options.deterministic,
            };
            if options.use_cost_gate && defers_hopper_bf16_batched_gemm(&spec, &target) {
                continue;
            }
            let Ok(planned) = plan_batched_gemm_with_facts(spec, target) else {
                continue;
            };
            if !validate_abi_slots(&planned.formal_abi, &operands, &results, target) {
                continue;
            }
            let mut attrs = vec![
                ("epilogue".to_owned(), AttrVal::Str(batched_epilogue_wire_name(epilogue).to_owned())),
                ("accurate".to_owned(), AttrVal::Bool(options.accurate)),
                ("output_dtype".to_owned(), AttrVal::Str(out_shape.dtype.wire_tag().to_owned())),
            ];
            if options.deterministic {
                attrs.push(("deterministic".to_owned(), AttrVal::Bool(true)));
            }
            if a_km {
                attrs.push(("a_layout".to_owned(), AttrVal::Str("km".to_owned())));
            }
            if b_kn {
                attrs.push(("b_layout".to_owned(), AttrVal::Str("kn".to_owned())));
            }
            if accumulate {
                attrs.push(("accumulate".to_owned(), AttrVal::Bool(true)));
                if bgemm_inplace {
                    attrs.push(("inplace".to_owned(), AttrVal::Bool(true)));
                }
            }
            let bgemm_saved = saved_s + if bgemm_inplace { out_bytes as f64 / bw } else { 0.0 };
            let ord = candidates.len();
            candidates.push((
                bgemm_saved,
                rep_nodes.len(),
                false,
                ord,
                Replacement::new(
                    dot_id,
                    rep_nodes,
                    "rime.batched_gemm",
                    attrs,
                    operands,
                    results,
                    bgemm_saved,
                ),
            ));
        }
    }
    candidates.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| b.2.cmp(&a.2))
            .then_with(|| a.3.cmp(&b.3))
    });
    candidates.into_iter().map(|(_, _, _, _, rep)| rep).find(|rep| admit(rep))
}

/// Schema default for `b_layout` on `rime.gemm` / `rime.grouped_gmm` (`schema.rs`: `"nk"` -> `false`).
pub(crate) const DEFAULT_B_LAYOUT_KN: bool = false;

/// Parses a `b_layout` attribute string (`"kn"` -> `true`, `"nk"` -> `false`).
pub(crate) fn parse_b_layout_str(s: &str) -> Option<bool> {
    match s {
        "kn" => Some(true),
        "nk" => Some(false),
        _ => None,
    }
}

struct PlainProductAttrs {
    b_kn: bool,
    gather_mode: GemmGatherMode,
    scale_mode: GemmScaleMode,
    first: bool,
    explicit_output_dtype: Option<GemmOutputDType>,
    controls: GemmControls,
}

fn validate_explicit_output_dtype(
    explicit: Option<GemmOutputDType>,
    actual: Dtype,
) -> Option<GemmOutputDType> {
    let bare = wire_to_gemm_out_dtype(actual)?;
    if explicit.is_some_and(|dt| dt != bare) {
        return None;
    }
    Some(bare)
}

/// Validates a grouped composite's `offsets` (`S32[groups + 1]` with `groups >= 1`) and, when
/// `bank_opt = Some((bank, first))`, enforces `bank >= groups` (`first=true`) or
/// `bank == groups || (bank == 1 && groups > 1)` (`shared_matrix`).
fn validated_group_count(
    graph: &Graph,
    offsets_val: ValueId,
    bank_opt: Option<(u64, bool)>,
) -> Option<u64> {
    let off_sh = graph.value_shape(offsets_val);
    if off_sh.rank() != 1 || off_sh.dtype != Dtype::S32 || off_sh.dims[0] < 2 {
        return None;
    }
    let groups = off_sh.dims[0] - 1;
    if let Some((bank, first)) = bank_opt
        && (if first { bank < groups } else { bank != groups && !(bank == 1 && groups > 1) })
    {
        return None;
    }
    Some(groups)
}

/// Parses common unhooked composite controls shared across `rime.gemm` and `rime.grouped_gmm`.
/// When `allow_grouped_extras` is true (for `rime.grouped_gmm` SwiGLU fusion), also admits
/// weight-only scale modes, `gather_mode="gathered_rows"`, `first`, and `b_parts=1`.
fn parse_plain_product_attrs(
    attrs: &[(String, AttrVal)],
    allow_splits: bool,
    allow_grouped_extras: bool,
) -> Option<PlainProductAttrs> {
    if has_duplicate_attrs(attrs) {
        return None;
    }
    let mut b_kn = DEFAULT_B_LAYOUT_KN;
    let mut gather_mode = GemmGatherMode::None;
    let mut scale_mode = GemmScaleMode::None;
    let mut first = false;
    let mut explicit_output_dtype: Option<GemmOutputDType> = None;
    let mut controls = GemmControls::default();
    for (k, v) in attrs {
        if controls.parse_attr(k.as_str(), v, allow_splits, allow_splits)? {
            continue;
        }
        match k.as_str() {
            "b_layout" => {
                let AttrVal::Str(s) = v else { return None };
                b_kn = parse_b_layout_str(s)?;
            }
            "output_dtype" => {
                let AttrVal::Str(s) = v else { return None };
                explicit_output_dtype = Some(GemmOutputDType::from_str_name(s).ok()?);
            }
            "epilogue" => {
                if !matches!(v, AttrVal::Str(s) if s == "plain" || s == "none") {
                    return None;
                }
            }
            "scale_mode" => {
                let AttrVal::Str(s) = v else { return None };
                scale_mode = GemmScaleMode::from_str_name(s).ok()?;
                if scale_mode != GemmScaleMode::None
                    && !(allow_grouped_extras && scale_mode.is_weight_only())
                {
                    return None;
                }
            }
            "gather_mode" => {
                let AttrVal::Str(s) = v else { return None };
                gather_mode = GemmGatherMode::from_str_name(s).ok()?;
                let gather_ok = gather_mode == GemmGatherMode::None
                    || (allow_grouped_extras && gather_mode == GemmGatherMode::GatheredRows);
                if !gather_ok {
                    return None;
                }
            }
            "first" if allow_grouped_extras => {
                let AttrVal::Bool(b) = v else { return None };
                first = *b;
            }
            "b_parts" if allow_grouped_extras => {
                if *v != AttrVal::I64(1) {
                    return None;
                }
            }
            "accumulate" | "inplace" | "first" | "scatter" | "has_a_tensor_scale" | "has_b_tensor_scale"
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
    if scale_mode.is_weight_only() && b_kn {
        return None;
    }
    Some(PlainProductAttrs {
        b_kn,
        gather_mode,
        scale_mode,
        first,
        explicit_output_dtype,
        controls,
    })
}

const fn gather_mode_wire_name(mode: GemmGatherMode) -> &'static str {
    match mode {
        GemmGatherMode::None => "none",
        GemmGatherMode::GatheredRows => "gathered_rows",
        GemmGatherMode::GatheredSteps => "gathered_steps",
        GemmGatherMode::GatheredBoth => "gathered_both",
    }
}

/// Validates weight-only `W` (`b_shape`) and scale operand(s) (`sfb0`, plus `sfb1` when
/// `b_parts == 2`) using `plan::weight_only_codes`, enforcing `K % 32 == 0` (`plan.rs:812-822`).
/// Returns `(per_part_n, sfb0_val, next_idx)`.
#[allow(clippy::too_many_arguments)]
fn parse_weight_only_b_and_scales(
    graph: &Graph,
    scale_mode: GemmScaleMode,
    mma_dtype: MmaDType,
    b_shape: &crate::ir::Shape,
    k: u64,
    operands: &[ValueId],
    idx: usize,
    b_parts: u8,
) -> Option<(u64, ValueId, usize)> {
    if !matches!(mma_dtype, MmaDType::Bf16 | MmaDType::F16) || k == 0 || !k.is_multiple_of(32) {
        return None;
    }
    let (code_bits, scale_block) = weight_only_codes(scale_mode);
    let packed_k_div = u64::from(8 / code_bits);
    let scale_blk = u64::from(scale_block);
    let sv0 = *operands.get(idx)?;
    let s0_sh = graph.value_shape(sv0);
    let (w_dt_ok, sfb_dt_ok) = match scale_mode {
        GemmScaleMode::WeightOnlyMxFp8 => (
            matches!(b_shape.dtype, Dtype::F8E4M3Fn | Dtype::U8),
            matches!(s0_sh.dtype, Dtype::F8E8M0Fnu | Dtype::U8),
        ),
        GemmScaleMode::WeightOnlyNvFp4 => (
            b_shape.dtype == Dtype::U8,
            matches!(s0_sh.dtype, Dtype::F8E4M3Fn | Dtype::U8),
        ),
        _ => return None,
    };
    let n = b_shape.dims[1];
    if !w_dt_ok
        || !sfb_dt_ok
        || b_shape.dims[2].checked_mul(packed_k_div) != Some(k)
        || s0_sh.dims.as_slice() != [b_shape.dims[0], n, k / scale_blk]
    {
        return None;
    }
    if b_parts == 2 {
        let sv1 = *operands.get(idx + 1)?;
        if graph.value_shape(sv1) != s0_sh {
            return None;
        }
    }
    Some((n, sv0, idx + usize::from(b_parts)))
}

/// Validates an optional `gather_mode="gathered_rows"` `S32` rank-1 operand at `operands[idx]`.
fn parse_grouped_gather(
    graph: &Graph,
    operands: &[ValueId],
    idx: usize,
    gather_mode: GemmGatherMode,
    a_rows: u64,
) -> Option<(Option<ValueId>, u64, usize)> {
    if gather_mode == GemmGatherMode::GatheredRows {
        let gv = *operands.get(idx)?;
        let g_sh = graph.value_shape(gv);
        if g_sh.rank() != 1 || g_sh.dtype != Dtype::S32 {
            return None;
        }
        Some((Some(gv), g_sh.dims[0], idx + 1))
    } else {
        Some((None, a_rows, idx))
    }
}

/// Validates an optional `first=true` `S32[1]` bank-offset operand at `operands[idx]`.
fn parse_grouped_first(
    graph: &Graph,
    operands: &[ValueId],
    idx: usize,
    first: bool,
) -> Option<(Option<ValueId>, usize)> {
    if first {
        let fv = *operands.get(idx)?;
        let f_sh = graph.value_shape(fv);
        if f_sh.dims.as_slice() != [1] || f_sh.dtype != Dtype::S32 {
            return None;
        }
        Some((Some(fv), idx + 1))
    } else {
        Some((None, idx))
    }
}

/// Extracts dense or grouped matmul geometry from an unhooked, plain `rime.gemm` or
/// `rime.grouped_gmm` composite so surrounding prologues/epilogues fuse through one pipeline.
pub(crate) fn match_plain_gemm_composite(
    graph: &Graph,
    node_id: NodeId,
    attrs: &[(String, AttrVal)],
    grouped: bool,
) -> Option<DenseMatmul> {
    match_gemm_composite_inner(graph, node_id, attrs, grouped, false)
}

/// Extracts `rime.grouped_gmm` geometry eligible for packed or split (`b_parts=2`) SwiGLU fusion,
/// including weight-only MXFP8/NVFP4 scales (`sfb`), `gather_mode="gathered_rows"`, and `first`.
pub(crate) fn match_swiglu_grouped_gmm(
    graph: &Graph,
    node_id: NodeId,
    attrs: &[(String, AttrVal)],
) -> Option<DenseMatmul> {
    match_gemm_composite_inner(graph, node_id, attrs, true, true)
}

fn match_gemm_composite_inner(
    graph: &Graph,
    node_id: NodeId,
    attrs: &[(String, AttrVal)],
    grouped: bool,
    allow_grouped_extras: bool,
) -> Option<DenseMatmul> {
    let node = graph.node(node_id);
    let min_ops = if grouped { 3 } else { 2 };
    if node.operands.len() < min_ops || node.results.len() != 1 {
        return None;
    }
    let PlainProductAttrs {
        b_kn,
        gather_mode,
        scale_mode,
        first,
        explicit_output_dtype,
        controls,
    } = parse_plain_product_attrs(attrs, !grouped, allow_grouped_extras)?;
    let a_val = node.operands[0];
    let b_val = node.operands[1];
    let out_val = node.results[0];
    let a_shape = graph.value_shape(a_val);
    let b_shape = graph.value_shape(b_val);
    let out_shape = graph.value_shape(out_val);
    validate_explicit_output_dtype(explicit_output_dtype, out_shape.dtype)?;
    let mma_dtype = a_shape.dtype.to_mma_dtype()?;
    if grouped {
        let offsets_val = node.operands[2];
        if a_shape.rank() != 2 || b_shape.rank() != 3 {
            return None;
        }
        let groups_u64 = validated_group_count(graph, offsets_val, Some((b_shape.dims[0], first)))?;
        let groups = u32::try_from(groups_u64).ok()?;
        let k = a_shape.dims[1];
        let (n, sfb_val, idx) = if scale_mode.is_weight_only() {
            let (n, sv, next_idx) = parse_weight_only_b_and_scales(
                graph, scale_mode, mma_dtype, b_shape, k, &node.operands, 3, 1,
            )?;
            (n, Some(sv), next_idx)
        } else {
            if a_shape.dtype != b_shape.dtype {
                return None;
            }
            let (bk, n) = if b_kn {
                (b_shape.dims[1], b_shape.dims[2])
            } else {
                (b_shape.dims[2], b_shape.dims[1])
            };
            if bk != k {
                return None;
            }
            (n, None, 3usize)
        };
        let (gather_val, m, idx) =
            parse_grouped_gather(graph, &node.operands, idx, gather_mode, a_shape.dims[0])?;
        let (first_val, idx) = parse_grouped_first(graph, &node.operands, idx, first)?;
        if idx != node.operands.len()
            || a_shape.dims[0] == 0
            || m == 0
            || k == 0
            || n == 0
            || out_shape.dims.as_slice() != [m, n]
        {
            return None;
        }
        return Some(DenseMatmul {
            a_val,
            b_val,
            out_val,
            grouped: Some((offsets_val, groups)),
            grouped_extras: GroupedMatmulExtras {
                scale_mode,
                sfb_val,
                gather_mode,
                gather_val,
                first_val,
                shared_matrix: !first && b_shape.dims[0] == 1 && groups > 1,
            },
            m,
            n,
            k,
            row_dims: vec![m],
            b_kn,
            mma_dtype,
            controls,
        });
    }
    if node.operands.len() != 2 || a_shape.dtype != b_shape.dtype || a_shape.rank() < 2 || b_shape.rank() != 2 {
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
    Some(DenseMatmul::dense(a_val, b_val, out_val, m, n, k, row_dims, b_kn, mma_dtype, controls))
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
    Some(DenseMatmul::dense(
        a_val, b_val, out_val, m, n, k, row_dims, b_kn, mma_dtype, GemmControls::default(),
    ))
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
    let mm_adj = mm.clone();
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

const HOOK_SUBSETS: [(bool, bool, bool); 8] = [
    (true, true, true),
    (true, false, true),
    (false, true, true),
    (false, false, true),
    (true, true, false),
    (true, false, false),
    (false, true, false),
    (false, false, false),
];

/// Builds B's tile grid (dense 2D or grouped 3D bank) and captures a fusible `prologue_b` hook,
/// restricting `b_kn` and grouped weights to coordinate-free elementwise programs.
#[allow(clippy::too_many_arguments)]
fn capture_b_prologue(
    graph: &Graph,
    index: &GraphIndex,
    claimed: &HashSet<NodeId>,
    anchor: NodeId,
    b_val: ValueId,
    bank: Option<u64>,
    n: u64,
    k: u64,
    b_kn: bool,
    mma_dtype: MmaDType,
) -> Option<PrologueCapture> {
    let b_grid = match bank {
        Some(b) if b_kn => TileGrid { groups: None, rows: b.checked_mul(k)?, cols: n, row_dims: vec![b, k] },
        Some(b) => TileGrid { groups: None, rows: b.checked_mul(n)?, cols: k, row_dims: vec![b, n] },
        None if b_kn => TileGrid::from_2d(k, n),
        None => TileGrid::from_2d(n, k),
    };
    capture_prologue(graph, index, claimed, anchor, b_val, &b_grid, mma_dtype)
        .filter(|p| (!b_kn && bank.is_none()) || is_coordinate_free_elementwise(&p.hook.program))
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
    let a_rows = mm.a_rows(graph);
    let out_grid = TileGrid { groups: None, rows: mm.m, cols: mm.n, row_dims: mm.row_dims.clone() };

    let has_synthetic_a = synthetic_a.is_some();
    let pro_a = synthetic_a.or_else(|| {
        let a_grid = if mm.grouped_extras.gather_mode == GemmGatherMode::GatheredRows {
            TileGrid::from_2d(a_rows, mm.k)
        } else {
            TileGrid { groups: None, rows: mm.m, cols: mm.k, row_dims: mm.row_dims.clone() }
        };
        capture_prologue(graph, index, claimed, dot_id, mm.a_val, &a_grid, mm.mma_dtype)
    });
    let pro_b = capture_b_prologue(
        graph, index, claimed, dot_id, mm.b_val,
        mm.grouped.map(|_| graph.value_shape(mm.b_val).dims[0]), mm.n, mm.k, mm.b_kn, mm.mma_dtype,
    );
    let epi = capture_epilogue(graph, index, claimed, dot_id, mm.out_val, &out_grid);

    // Collect all feasible `(use_a, use_b, use_e)` hook subsets WITHOUT committing to the
    // contracted DAG yet, rank them globally by CM02 whole-region savings (`estimated_saved_seconds`,
    // breaking ties by most absorbed nodes), and commit the highest-scoring admissible candidate.
    let mut candidates: Vec<(f64, usize, u8, usize, f64, Replacement)> = Vec::new();
    for (variant_ord, (use_a, use_b, use_e)) in HOOK_SUBSETS.into_iter().enumerate() {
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

        // Detect pure dead-accumulator residual add (`out = dot(A, B) + acc_in`, e.g. MoE
        // `dX_gate + dX_up`) and lower it through native in-place `accumulate: true` +
        // `output_aliases` instead of an out-of-place epilogue hook, saving a full `[M, N]`
        // buffer allocation (2-4 GiB on 40L MoE).
        let mut acc_region: HashSet<NodeId> = HashSet::new();
        acc_region.insert(dot_id);
        if let Some(e) = ce {
            acc_region.extend(&e.nodes);
        }
        let acc_blocked: [Option<ValueId>; 5] = [
            Some(ca.map_or(mm.a_val, |a| a.root_val)),
            Some(cb.map_or(mm.b_val, |b| b.root_val)),
            mm.grouped.map(|(off, _)| off),
            mm.grouped_extras.gather_val,
            mm.grouped_extras.first_val,
        ];
        let inplace_acc_slot = ce.and_then(|e| {
            match_inplace_accumulate(
                graph,
                index,
                mm.out_val,
                &[mm.m, mm.n],
                HookIndex::ELEMENT,
                e,
                &acc_region,
                &acc_blocked,
                [ca, cb],
            )
        });

        let Some(base_req) = mm.plan_request(
            output_dtype,
            GemmEpilogue::Plain,
            1,
            false,
            options.accurate || mm.controls.accurate,
        ) else {
            continue;
        };

        let a_is_identity = ca.is_some_and(|a| is_identity_prologue(a, mm.mma_dtype));
        let b_is_identity = cb.is_some_and(|b| is_identity_prologue(b, mm.mma_dtype));
        let read_a = ca
            .filter(|_| !a_is_identity)
            .map(|a| Read { stored: a.root_stored, program: &a.hook.program });
        let read_b = cb
            .filter(|_| !b_is_identity)
            .map(|b| Read { stored: b.root_stored, program: &b.hook.program });
        // When B has no prologue, or only a coordinate-free elementwise prologue (such as an
        // f32-master -> bf16 cast), absorb a private 2D `[1, 0]` or grouped 3D `[0, 2, 1]` weight
        // `Op::Transpose` by flipping `b_layout`, so post-product boundary fusion does not miss
        // transposed weights on GEMMs claimed by `rms_split_fusion` or `product_fusion`.
        let b_root = cb.map_or(mm.b_val, |b| b.root_val);
        let can_unwrap_b_tr = cb.is_none_or(|b| {
            matches!(b.root_stored, Stored::Elements(_))
                && is_coordinate_free_elementwise(&b.hook.program)
        });
        let (eff_b_val, eff_b_kn, b_tr_node) = if can_unwrap_b_tr {
            let (ub_val, ub_kn, ub_tid, ub_bytes) = crate::boundary_fusion::unwrap_gemm_b_transpose(
                graph, index, claimed, b_root, mm.b_kn, mm.grouped.is_some(),
            );
            if let Some(tid) = ub_tid {
                let mut check_set = acc_region.clone();
                if let Some(a) = ca {
                    check_set.extend(&a.all_nodes);
                }
                if let Some(b) = cb {
                    check_set.extend(&b.all_nodes);
                }
                check_set.insert(tid);
                let a_root = ca.map_or(mm.a_val, |a| a.root_val);
                let aliased = b_root == a_root
                    || inplace_acc_slot.as_ref().is_some_and(|s| s.value == Some(ub_val))
                    || mm.grouped.is_some_and(|(off, _)| off == b_root)
                    || mm.grouped_extras.gather_val == Some(b_root)
                    || mm.grouped_extras.first_val == Some(b_root)
                    || ce.is_some_and(|e| e.hook.sides.iter().any(|s| s.value == Some(b_root)))
                    || ca.is_some_and(|a| a.hook.sides.iter().any(|s| s.value == Some(b_root)));
                if !aliased && !index.escapes(b_root, &check_set) {
                    (ub_val, ub_kn, Some((tid, ub_bytes)))
                } else {
                    (b_root, mm.b_kn, None)
                }
            } else {
                (b_root, mm.b_kn, None)
            }
        } else {
            (b_root, mm.b_kn, None)
        };

        let first = mm.grouped_extras.first_val.is_some();
        let shared_matrix = mm.grouped_extras.shared_matrix;
        let effective_det = mm.grouped.is_none() && (options.deterministic || mm.controls.deterministic);
        let launch_opts = |plan_b_kn: bool| GemmLaunchOptions {
            first,
            shared_matrix,
            deterministic: effective_det,
            ..GemmLaunchOptions::plain(plan_b_kn)
        };
        let try_plan = |plan_req: GemmPlanRequest, plan_b_kn: bool, plan_hooks: Hooks<'_>| {
            plan_gemm_launch(target, plan_req, launch_opts(plan_b_kn), plan_hooks)
        };

        let Some(PlannedHookedGemm {
            req,
            hooks,
            planned: fused_planned,
            mode: fused_mode,
            use_inplace_acc,
        }) = plan_hooked_or_acc_gemm(
            target,
            base_req,
            launch_opts(eff_b_kn),
            read_a,
            read_b,
            ce,
            inplace_acc_slot.is_some(),
        )
        else {
            continue;
        };

        // Exact operand order:
        // - `rime.gemm`: [A, B, epilogue_sides..., a_sides..., b_sides...]
        // - `rime.grouped_gmm`: [A, W, offsets, (gather?), epilogue_sides..., a_sides..., b_sides..., (first?)]
        let a_val = ca.map_or(mm.a_val, |a| a.root_val);
        let b_val = eff_b_val;
        let a_operand = SlotShape::bound(a_val, graph.value_shape(a_val).dtype, vec![a_rows, mm.k]);
        let b_dims = match mm.grouped {
            Some(_) => {
                let bank = graph.value_shape(mm.b_val).dims[0];
                if eff_b_kn {
                    vec![bank, mm.k, mm.n]
                } else {
                    vec![bank, mm.n, mm.k]
                }
            }
            None => {
                if eff_b_kn {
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
        if let Some(gv) = mm.grouped_extras.gather_val {
            operands.push(graph.bound_slot(gv));
        }
        if let Some(acc_slot) = inplace_acc_slot.as_ref().filter(|_| use_inplace_acc) {
            operands.push(acc_slot.clone());
        } else if let Some(e) = ce {
            operands.extend(e.hook.sides.iter().cloned());
        }
        if let Some(a) = ca {
            operands.extend(a.hook.sides.iter().cloned());
        }
        if let Some(b) = cb {
            operands.extend(b.hook.sides.iter().cloned());
        }
        if let Some(fv) = mm.grouped_extras.first_val {
            operands.push(graph.bound_slot(fv));
        }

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
        if let Some((tid, _)) = b_tr_node {
            region_set.insert(tid);
        }
        let Some((keep, replaced_set, replaced_nodes)) = resolve_hooked_region_nodes(
            graph, index, dot_id, ce, &region_set, &operands, [ca, cb],
        ) else {
            continue;
        };

        // Verify CM02 cost gate strictly over boundary DRAM traffic of ACTUALLY REMOVED regions.
        let mut saved_seconds = 0.0;
        let mut cost_delta_seconds = 0.0;
        if (options.use_cost_gate || has_synthetic_a)
            && (ca.is_some() || cb.is_some() || ce.is_some() || b_tr_node.is_some())
        {
            let Some((unfused_extra_s, epilogue_eliminated_launch)) =
                score_hooked_unfused_extra_seconds(
                    graph,
                    index,
                    target,
                    options,
                    has_synthetic_a,
                    mm.out_val,
                    ce,
                    [(true, ca, mm.a_val), (false, cb, mm.b_val)],
                    b_tr_node,
                    &keep,
                    &replaced_set,
                )
            else {
                continue;
            };
            let Some(output_dtype) = wire_to_gemm_out_dtype(graph.value_shape(mm.out_val).dtype) else { continue };
            let bare_req = GemmPlanRequest { output_dtype, ..base_req };
            if !has_synthetic_a
                && options.use_cost_gate
                && !req.output_dtype.is_block_quant()
                && defers_hooked_bf16_dense_fusion(&bare_req, &target)
            {
                continue;
            }
            let quoted = try_plan(bare_req, mm.b_kn, Hooks::default()).and_then(|(bare, bare_mode)| {
                if is_plain_bf16_dense_deferred_request(&bare_req, &target) {
                    let fused_s = gemm_product_seconds_mode(
                        &req,
                        fused_planned.launch_plan.as_ref()?,
                        &target,
                        eff_b_kn,
                        hooks,
                        GemmEpilogueScales::default(),
                        fused_mode,
                    )
                    .ok()??;
                    let bare_s = bare_dense_product_seconds_mode(
                        &bare_req,
                        bare.launch_plan.as_ref()?,
                        &target,
                        mm.b_kn,
                        Hooks::default(),
                        GemmEpilogueScales::default(),
                        bare_mode,
                    )
                    .ok()??;
                    Some((fused_s - bare_s) - unfused_extra_s)
                } else {
                    let delta = gemm_product_delta_seconds(
                        GemmQuotedLaunch {
                            req: &bare_req, plan: bare.launch_plan.as_ref()?, b_kn: mm.b_kn,
                            hooks: Hooks::default(), mode: bare_mode,
                        },
                        GemmQuotedLaunch {
                            req: &req, plan: fused_planned.launch_plan.as_ref()?, b_kn: eff_b_kn,
                            hooks, mode: fused_mode,
                        },
                        &target,
                        GemmEpilogueScales::default(),
                    )
                    .ok()??;
                    let extra_s = unfused_extra_s
                        + pair_finish_launch_clock_align(
                            target,
                            bare_mode,
                            fused_mode,
                            epilogue_eliminated_launch,
                        );
                    Some(delta - extra_s)
                }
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
            ("b_layout".to_owned(), AttrVal::Str(if eff_b_kn { "kn" } else { "nk" }.to_owned())),
            ("accurate".to_owned(), AttrVal::Bool(options.accurate || mm.controls.accurate)),
        ];
        mm.grouped_extras.push_attrs(&mut attrs);
        GemmControls { deterministic: effective_det, ..mm.controls }
            .push_attrs(&mut attrs, mm.grouped.is_some());
        push_product_hook_attrs(
            &mut attrs, index, use_inplace_acc, ce, ca, a_is_identity, cb, b_is_identity,
            &[mm.m, mm.n], req.output_dtype, &fused_planned, fused_mode.is_pair(), &operands, &replaced_set,
        );

        let n_rep = replaced_nodes.len();
        let hook_count = u8::from(use_a) + u8::from(use_b) + u8::from(use_e);
        let candidate = Replacement::new(
            dot_id,
            replaced_nodes,
            if mm.grouped.is_some() { "rime.grouped_gmm" } else { "rime.gemm" },
            attrs,
            operands,
            results,
            saved_seconds,
        );
        candidates.push((saved_seconds, n_rep, hook_count, variant_ord, cost_delta_seconds, candidate));
    }
    candidates.sort_by(|a, b| {
        let primary = if has_synthetic_a {
            a.4.total_cmp(&b.4)
        } else {
            b.0.total_cmp(&a.0)
        };
        primary
            .then_with(|| b.0.total_cmp(&a.0))
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.3.cmp(&b.3))
    });
    candidates
        .into_iter()
        .find(|(_, _, _, _, _, rep)| admit(rep))
        .map(|(_, _, _, _, cost_delta_seconds, replacement)| SyntheticGemmCandidate {
            replacement,
            cost_delta_seconds,
        })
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
    if !is_fusible_hook_op(&prod.op) {
        return None;
    }

    // Collect backward closure of entrywise nodes sharing `grid`, picking one primary grid-shaped
    // ancestor as `root_val` (lane 0) and treating all other operands as side buffers.
    let mut visited: Vec<NodeId> = Vec::new();
    let mut seen: HashSet<NodeId> = HashSet::new();

    let mut cur = target_val;
    let root_val = loop {
        // Stop at the kept frontier: if an upstream intermediate escapes to another consumer or
        // graph output (and its producer is not a widening cast from a strictly narrower stored
        // dtype), keep that intermediate outside and fuse the private suffix cleanly.
        if cur != target_val {
            let escapes = index.is_graph_output(cur)
                || index
                    .users_of(cur)
                    .iter()
                    .any(|&u| u != dot_id && !seen.contains(&u));
            if escapes {
                let narrows = index.producer_of(cur).is_some_and(|(pid, _)| {
                    let p = graph.node(pid);
                    p.operands.len() == 1
                        && graph.value_shape(p.operands[0]).byte_size()
                            < graph.value_shape(cur).byte_size()
                });
                if !narrows {
                    break cur;
                }
            }
        }
        let Some((nid, _)) = index.producer_of(cur) else {
            break cur;
        };
        if claimed.contains(&nid) || nid == dot_id || seen.contains(&nid) {
            break cur;
        }
        let node = graph.node(nid);
        if node.results.len() != 1 || !is_fusible_hook_op(&node.op) {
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
        is_fusible_hook_op,
        true,
    )?;

    // GEMM epilogue lane 0 is the unrounded F32 MMA accumulator, so non-F32 `Dot` outputs
    // (`bf16`/`f16`) must round to `dot_out`'s dtype before downstream epilogue consumers.
    let hook = compile_hook_subgraph(
        graph,
        index,
        grid,
        &[dot_out],
        &region.compile_nodes,
        &region.outputs,
        true,
    )?;
    Some(EpilogueCapture { hook, nodes: region.nodes })
}

/// Returns the `[M, N]` accumulator operand when `ce` is a pure dead-buffer residual add
/// `out = dot(A, B) + acc_in` eligible for native in-place `accumulate: true` + `output_aliases`.
#[allow(clippy::too_many_arguments)]
fn match_inplace_accumulate(
    graph: &Graph,
    index: &GraphIndex,
    base_out_val: ValueId,
    out_dims: &[u64],
    expected_index: HookIndex,
    ce: &EpilogueCapture,
    region_set: &HashSet<NodeId>,
    blocked_inputs: &[Option<ValueId>],
    prologues: [Option<&PrologueCapture>; 2],
) -> Option<SlotShape> {
    if ce.hook.outputs.len() != 1 || ce.hook.sides.len() != 1 {
        return None;
    }
    let primary_out_val = ce.hook.outputs[0].value?;
    let acc_slot = &ce.hook.sides[0];
    let acc_val = acc_slot.value?;
    let dims_ok = acc_slot.composite_dims.as_slice() == out_dims
        || (out_dims.len() == 3
            && out_dims[0] == 1
            && acc_slot.composite_dims.as_slice() == &out_dims[1..]);
    if !dims_ok {
        return None;
    }
    let out_dtype = graph.value_shape(primary_out_val).dtype;
    if graph.value_shape(base_out_val).dtype != out_dtype || graph.value_shape(acc_val).dtype != out_dtype {
        return None;
    }
    if blocked_inputs.iter().flatten().any(|&v| v == acc_val)
        || prologues
            .into_iter()
            .flatten()
            .any(|p| p.hook.sides.iter().filter_map(|s| s.value).any(|v| v == acc_val))
    {
        return None;
    }
    // Only alias when `acc_val` has no users outside the replaced region (zero XLA copy needed).
    if index.escapes(acc_val, region_set) {
        return None;
    }
    if !element_add(&ce.hook.program, out_dtype, expected_index) {
        return None;
    }
    Some(SlotShape::bound(acc_val, out_dtype, out_dims.to_vec()))
}

/// Both a captured Add and a product supplied with its own epilogue
/// must read the same single element and round only after adding it.
fn element_add(prog: &HookProgram, dtype: Dtype, expected_index: HookIndex) -> bool {
    let ([out], [side]) = (prog.outputs(), prog.sides()) else { return false };
    if prog.lanes() != 1 || prog.lane_kind(0) != rime_ptx::codegen::hooks::Kind::F32
        || out.summed.is_some() || side.index != expected_index
        || side.dtype != out.dtype || Some(out.dtype) != dtype.to_hook_dtype()
    {
        return false;
    }
    let nodes = prog.nodes();
    let mut root = out.value;
    if let HookNode::Round(dt, inner) = nodes[root.index()]
        && dt == out.dtype
    {
        root = inner;
    }
    let HookNode::Binary(HookBinary::Add, lhs, rhs) = nodes[root.index()] else {
        return false;
    };
    matches!((nodes[lhs.index()], nodes[rhs.index()]),
        (HookNode::Lane(0), HookNode::Side(0)) | (HookNode::Side(0), HookNode::Lane(0)))
}

/// Returns the first dead epilogue side index `s` that maps 1:1 to output 0 with identical rank,
/// dimensions, and dtype, and appears uniquely among `operands` (safe for zero-copy `output_aliases`).
fn match_inplace_hook_side(
    index: &GraphIndex,
    epi: &EpilogueCapture,
    expected_index: HookIndex,
    expected_dims: &[u64],
    output_dtype: GemmOutputDType,
    operands: &[SlotShape],
    replaced_set: &HashSet<NodeId>,
) -> Option<u32> {
    if output_dtype.is_block_quant() {
        return None;
    }
    let out0 = epi.hook.program.outputs().first()?;
    if out0.summed.is_some() {
        return None;
    }
    epi.hook
        .program
        .sides()
        .iter()
        .enumerate()
        .find_map(|(s, side)| {
            if side.index != expected_index || side.dtype != out0.dtype {
                return None;
            }
            let slot = epi.hook.sides.get(s)?;
            let side_val = slot.value?;
            if slot.composite_dims.as_slice() != expected_dims {
                return None;
            }
            if index.escapes(side_val, replaced_set) {
                return None;
            }
            if operands.iter().filter(|op| op.value == Some(side_val)).count() != 1 {
                return None;
            }
            u32::try_from(s).ok()
        })
}

/// Strips `"inplace_side"` from `attrs` if operand rewriting (such as RMS prologue splicing or
/// weight-transpose unwrapping) caused the aliased epilogue side value to appear more than once
/// in `operands` or if the planned launch uses a TMA output descriptor incompatible with raw
/// epilogue side aliasing.
pub(crate) fn retain_unique_inplace_side(
    attrs: &mut Vec<(String, AttrVal)>,
    operands: &[SlotShape],
    epilogue_sides: usize,
    trailing_operands: usize,
    allows_raw_alias: bool,
) {
    let Some(side) = attrs.iter().find_map(|(k, v)| match (k.as_str(), v) {
        ("inplace_side", AttrVal::I64(s)) => usize::try_from(*s).ok().filter(|&i| i < epilogue_sides),
        _ => None,
    }) else {
        // Leave missing or out-of-range `inplace_side` untouched for normal contract validation.
        return;
    };
    let valid = allows_raw_alias
        && operands
            .len()
            .checked_sub(epilogue_sides + trailing_operands)
            .and_then(|base| operands.get(base + side))
            .and_then(|slot| slot.value)
            .is_some_and(|val| operands.iter().filter(|op| op.value == Some(val)).count() == 1);
    if !valid {
        attrs.retain(|(k, _)| k != "inplace_side");
    }
}

fn accumulate_in_place(attrs: &mut Vec<(String, AttrVal)>) {
    attrs.push(("accumulate".to_owned(), AttrVal::Bool(true)));
    attrs.push(("inplace".to_owned(), AttrVal::Bool(true)));
}

/// A frontend can already have folded the Add into a product hook.
/// Its one side occupies the native accumulator's place, before the
/// operand programs' sides and any bank selector. A scatter reads
/// hooks by source row but updates accumulators by destination row.
fn reuse_add_operand(
    graph: &Graph,
    index: &GraphIndex,
    node: &crate::ir::Node,
    options: &RewriteOptions,
) -> Option<Replacement> {
    let Op::Composite { name, version: 1, attrs } = &node.op else { return None };
    let [result] = node.results[..] else { return None };
    if !matches!(name.as_str(), "rime.gemm" | "rime.grouped_gmm") || has_duplicate_attrs(attrs) {
        return None;
    }
    let shape = graph.value_shape(result);
    let text = attrs.iter().find_map(|(key, value)| match (key.as_str(), value) {
        ("hook", AttrVal::Str(text)) => Some(text),
        _ => None,
    })?;
    let program = HookProgram::parse(text).ok()?;
    if !element_add(&program, shape.dtype, HookIndex::ELEMENT) { return None; }

    let mut kept = Vec::with_capacity(attrs.len() + 2);
    let mut trailing = 0;
    let mut det_in = false;
    for (key, value) in attrs {
        match (key.as_str(), value) {
            ("hook", _)
            | ("inplace_side", AttrVal::I64(0))
            | ("accumulate", AttrVal::Bool(false)) => continue,
            ("accumulate" | "inplace" | "inplace_side", _) | ("scatter", AttrVal::Bool(true)) => {
                return None;
            }
            ("epilogue", AttrVal::Str(kind)) if !matches!(kind.as_str(), "none" | "plain") => return None,
            ("first", AttrVal::Bool(true)) => trailing += 1,
            ("prologue_a" | "prologue_b", AttrVal::Str(text)) => {
                trailing += HookProgram::parse(text).ok()?.sides().len();
            }
            ("deterministic", AttrVal::Bool(b)) if name == "rime.gemm" => {
                det_in |= *b;
                continue;
            }
            ("deterministic", _) => return None,
            ("accurate", _) if options.accurate => continue,
            _ => {}
        }
        kept.push((key.clone(), value.clone()));
    }
    let deterministic = name == "rime.gemm" && (options.deterministic || det_in);
    let side_at = node.operands.len().checked_sub(1 + trailing)?;
    let acc = node.operands[side_at];
    if graph.value_shape(acc) != shape || index.is_graph_output(acc)
        || index.users_of(acc) != [node.id]
        || node.operands.iter().filter(|&&v| v == acc).count() != 1
    {
        return None;
    }
    if deterministic {
        kept.push(("deterministic".to_owned(), AttrVal::Bool(true)));
    }
    if options.accurate {
        kept.push(("accurate".to_owned(), AttrVal::Bool(true)));
    }
    accumulate_in_place(&mut kept);
    let bind = |&v| {
        let shape = graph.value_shape(v);
        SlotShape::bound(v, shape.dtype, shape.dims.clone())
    };
    Some(Replacement {
        anchor: node.id,
        replaced_nodes: vec![node.id],
        composite_name: name.clone(),
        attrs: kept,
        operands: node.operands.iter().map(bind).collect(),
        results: vec![bind(&result)],
        estimated_saved_seconds: 0.0,
        model_flops: 0.0,
        hardware_flops: 0.0,
    })
}

const fn is_fusible_hook_op(op: &Op) -> bool {
    matches!(
        op,
        Op::Unary(_)
            | Op::Binary(_)
            | Op::Compare(_)
            | Op::Select
            | Op::Clamp
            | Op::Convert
            | Op::Reshape
            | Op::Bitcast
    )
}

/// Computes the transitive keep closure of `region_set` and returns `(keep, replaced_set,
/// topo_sorted_replaced_nodes)` when neither `anchor` nor any epilogue node is forced live.
fn resolve_hooked_region_nodes(
    graph: &Graph,
    index: &GraphIndex,
    anchor: NodeId,
    ce: Option<&EpilogueCapture>,
    region_set: &HashSet<NodeId>,
    operands: &[SlotShape],
    prologues: [Option<&PrologueCapture>; 2],
) -> Option<(HashSet<NodeId>, HashSet<NodeId>, Vec<NodeId>)> {
    let mut keep: HashSet<NodeId> = HashSet::new();
    let mut keep_q: VecDeque<NodeId> = VecDeque::new();
    for op_slot in operands {
        if let Some(v) = op_slot.value
            && let Some((pid, _)) = index.producer_of(v)
            && region_set.contains(&pid)
            && keep.insert(pid)
        {
            keep_q.push_back(pid);
        }
    }
    for pro in prologues.into_iter().flatten() {
        for &nid in &pro.all_nodes {
            if graph.node(nid).results.iter().any(|&r| index.escapes(r, region_set))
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
    if keep.contains(&anchor) || ce.is_some_and(|e| e.nodes.iter().any(|n| keep.contains(n))) {
        return None;
    }
    let replaced_set: HashSet<NodeId> = region_set
        .iter()
        .copied()
        .filter(|nid| !keep.contains(nid))
        .collect();
    let mut replaced_nodes: Vec<NodeId> = replaced_set.iter().copied().collect();
    replaced_nodes.sort_by_key(|nid| index.topo_pos.get(nid).copied().unwrap_or(usize::MAX));
    Some((keep, replaced_set, replaced_nodes))
}

struct PlannedHookedGemm<'a> {
    req: GemmPlanRequest,
    hooks: Hooks<'a>,
    planned: PlannedGemmKernel,
    mode: PairMode,
    use_inplace_acc: bool,
}

fn plan_hooked_or_acc_gemm<'a>(
    target: NvidiaTargetFacts,
    base_req: GemmPlanRequest,
    launch_opts: GemmLaunchOptions,
    read_a: Option<Read<'a>>,
    read_b: Option<Read<'a>>,
    ce: Option<&'a EpilogueCapture>,
    try_inplace_acc: bool,
) -> Option<PlannedHookedGemm<'a>> {
    if try_inplace_acc {
        let acc_req = GemmPlanRequest { accumulate: true, ..base_req };
        let acc_hooks = Hooks { epilogue: None, a: read_a, b: read_b };
        if let Some((planned, mode)) = plan_gemm_launch(target, acc_req, launch_opts, acc_hooks) {
            return Some(PlannedHookedGemm {
                req: acc_req,
                hooks: acc_hooks,
                planned,
                mode,
                use_inplace_acc: true,
            });
        }
    }
    let hooks = Hooks { epilogue: ce.map(|e| &e.hook.program), a: read_a, b: read_b };
    let (planned, mode) = plan_gemm_launch(target, base_req, launch_opts, hooks)?;
    Some(PlannedHookedGemm { req: base_req, hooks, planned, mode, use_inplace_acc: false })
}

fn push_prologue_attrs(
    attrs: &mut Vec<(String, AttrVal)>,
    ca: Option<&PrologueCapture>,
    a_is_identity: bool,
    cb: Option<&PrologueCapture>,
    b_is_identity: bool,
) {
    if let Some(a) = ca.filter(|_| !a_is_identity) {
        attrs.push(("prologue_a".to_owned(), AttrVal::Str(a.hook.program.canonical())));
    }
    if let Some(b) = cb.filter(|_| !b_is_identity) {
        attrs.push(("prologue_b".to_owned(), AttrVal::Str(b.hook.program.canonical())));
    }
}

#[allow(clippy::too_many_arguments)]
fn push_product_hook_attrs(
    attrs: &mut Vec<(String, AttrVal)>,
    index: &GraphIndex,
    use_inplace_acc: bool,
    ce: Option<&EpilogueCapture>,
    ca: Option<&PrologueCapture>,
    a_is_identity: bool,
    cb: Option<&PrologueCapture>,
    b_is_identity: bool,
    out_dims: &[u64],
    out_dtype: GemmOutputDType,
    fused_planned: &PlannedGemmKernel,
    fused_is_split: bool,
    operands: &[SlotShape],
    replaced_set: &HashSet<NodeId>,
) {
    if use_inplace_acc {
        accumulate_in_place(attrs);
    } else if let Some(e) = ce {
        push_epilogue_hook_attrs(
            attrs, index, e, out_dims, out_dtype, fused_planned, fused_is_split, operands, replaced_set,
        );
    }
    push_prologue_attrs(attrs, ca, a_is_identity, cb, b_is_identity);
}

/// Computes the net standalone time (launch + boundary DRAM minus severed side penalties) saved
/// by absorbing prologues, epilogue, and optional B transpose. Returns `None` when no materialized
/// work is absorbed or a kept shared prologue would strictly increase read traffic.
/// When epilogue fusion promotes an unpaired split-K product into a `SplitPair`, `cost.rs`
/// bills the new finish launch at `extra_kernel_launch_seconds` while
/// `score_hooked_unfused_extra_seconds` credited the replaced standalone epilogue launch at
/// `kernel_launch_seconds`. Align that single replaced epilogue launch onto `cost.rs`'s clock.
fn pair_finish_launch_clock_align(
    target: NvidiaTargetFacts,
    bare_mode: PairMode,
    fused_mode: PairMode,
    epilogue_eliminated_launch: bool,
) -> f64 {
    if epilogue_eliminated_launch && fused_mode.is_pair() && !bare_mode.is_pair() {
        let pair_launch = rime_ptx::codegen::cost::extra_kernel_launch_seconds(target);
        let fusion_launch = crate::kernel_launch_seconds(target);
        pair_launch - fusion_launch
    } else {
        0.0
    }
}

#[allow(clippy::too_many_arguments)]
fn score_hooked_unfused_extra_seconds(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
    has_synthetic_a: bool,
    out_val: ValueId,
    ce: Option<&EpilogueCapture>,
    pro_pairs: [(bool, Option<&PrologueCapture>, ValueId); 2],
    b_tr_node: Option<(NodeId, u64)>,
    keep: &HashSet<NodeId>,
    replaced_set: &HashSet<NodeId>,
) -> Option<(f64, bool)> {
    let ce_materialized = ce.is_some_and(|e| {
        e.nodes.iter().any(|&nid| is_materialized_op(&graph.node(nid).op))
    });
    let mut boundary_saved_bytes = 0u64;
    let mut severed_bytes = 0u64;
    let mut net_eliminated_kernels: f64 = 0.0;
    let mut epilogue_eliminated_launch = false;
    let mut seen_severed: HashSet<ValueId> = HashSet::new();
    let mut only_region_memo: HashMap<ValueId, bool> = HashMap::new();
    if let Some(e) = ce
        && ce_materialized
    {
        let (e_saved, e_sev, e_kern) = epilogue_standalone_cost(
            graph,
            index,
            out_val,
            e,
            replaced_set,
            &mut seen_severed,
            &mut only_region_memo,
        );
        boundary_saved_bytes += e_saved;
        severed_bytes = severed_bytes.saturating_add(e_sev);
        net_eliminated_kernels += e_kern;
        epilogue_eliminated_launch = e_kern > 0.0;
    }
    let mut credited_pro_nodes: HashSet<NodeId> = HashSet::new();
    let mut any_pro_materialized = false;
    for (is_a, pro, target_val) in pro_pairs {
        let Some(pro) = pro else {
            continue;
        };
        if is_a && has_synthetic_a {
            any_pro_materialized = true;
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
        if !has_synthetic_a && options.use_cost_gate && mat_nodes.iter().all(|n| keep.contains(n)) {
            let target_b = graph.value_shape(target_val).byte_size().unwrap_or(0);
            let replay_b = graph.value_shape(pro.root_val).byte_size().unwrap_or(0)
                + pro
                    .hook
                    .sides
                    .iter()
                    .filter_map(|s| s.value)
                    .filter_map(|v| graph.value_shape(v).byte_size())
                    .sum::<u64>();
            if replay_b >= target_b {
                return None;
            }
        }
        if mat_nodes.iter().any(|&n| !keep.contains(&n) && credited_pro_nodes.insert(n)) {
            for &n in &mat_nodes {
                if !keep.contains(&n) {
                    credited_pro_nodes.insert(n);
                }
            }
            boundary_saved_bytes += graph.value_shape(target_val).byte_size().unwrap_or(0);
            if !any_kept {
                boundary_saved_bytes += graph.value_shape(pro.root_val).byte_size().unwrap_or(0);
                boundary_saved_bytes += pro
                    .hook
                    .sides
                    .iter()
                    .filter_map(|s| s.value)
                    .filter_map(|v| graph.value_shape(v).byte_size())
                    .sum::<u64>();
            }
            let (s_bytes, s_cnt) = crate::hook_build::severed_side_materialization_cost(
                graph,
                index,
                &pro.hook.sides,
                replaced_set,
                &mut seen_severed,
                &mut only_region_memo,
            );
            severed_bytes = severed_bytes.saturating_add(s_bytes);
            if s_cnt == 0 && !any_kept {
                net_eliminated_kernels += 1.0;
            }
        }
    }
    if let Some((tid, tbytes)) = b_tr_node
        && replaced_set.contains(&tid)
    {
        boundary_saved_bytes = boundary_saved_bytes.saturating_add(tbytes.saturating_mul(2));
        net_eliminated_kernels += 1.0;
        any_pro_materialized = true;
    }
    if !ce_materialized && !any_pro_materialized {
        return None;
    }
    let bw = crate::dram_bytes_per_sec(target);
    let launch_s = crate::kernel_launch_seconds(target);
    Some((
        net_eliminated_kernels * launch_s + (boundary_saved_bytes as f64 - severed_bytes as f64) / bw,
        epilogue_eliminated_launch,
    ))
}

pub(crate) type OwnedPrologue = (Stored, HookProgram);

/// Common attributes shared by `try_fuse_existing_product`, `try_fuse_grouped_tgmm`, and
/// `try_fuse_prologued_gemm_quant`.
pub(crate) struct ExistingCommonAttrs<'a> {
    pub(crate) prologue_a: Option<HookProgram>,
    pub(crate) prologue_b: Option<HookProgram>,
    pub(crate) prologue_b_packing: Option<&'a str>,
    pub(crate) scale_mode: GemmScaleMode,
    pub(crate) explicit_input_dtype: Option<MmaDType>,
    pub(crate) explicit_output_dtype: Option<GemmOutputDType>,
    pub(crate) tiled_scales_attr: bool,
}

impl<'a> ExistingCommonAttrs<'a> {
    pub(crate) fn new() -> Self {
        Self {
            prologue_a: None,
            prologue_b: None,
            prologue_b_packing: None,
            scale_mode: GemmScaleMode::None,
            explicit_input_dtype: None,
            explicit_output_dtype: None,
            tiled_scales_attr: false,
        }
    }

    /// Consumes one common attribute, returning `Some(true)` if handled, `Some(false)` if
    /// unrecognized here, or `None` on invalid value or disallowed mode.
    pub(crate) fn parse_attr(
        &mut self,
        k: &str,
        v: &'a AttrVal,
        allow_weight_only: bool,
        allow_b_packing: bool,
    ) -> Option<bool> {
        match k {
            "prologue_a" => {
                let AttrVal::Str(s) = v else { return None };
                self.prologue_a = Some(HookProgram::parse(s).ok()?);
            }
            "prologue_b" => {
                let AttrVal::Str(s) = v else { return None };
                self.prologue_b = Some(HookProgram::parse(s).ok()?);
            }
            "prologue_b_packing" if allow_b_packing => {
                let AttrVal::Str(s) = v else { return None };
                self.prologue_b_packing = Some(s.as_str());
            }
            "scale_mode" => {
                let AttrVal::Str(s) = v else { return None };
                self.scale_mode = GemmScaleMode::from_str_name(s).ok()?;
                if !allow_weight_only && self.scale_mode.is_weight_only() {
                    return None;
                }
            }
            "input_dtype" => {
                let AttrVal::Str(s) = v else { return None };
                self.explicit_input_dtype = Some(match s.as_str() {
                    "nvfp4" => MmaDType::NvFp4,
                    "mxfp4" => MmaDType::MxFp4,
                    _ => return None,
                });
            }
            "output_dtype" => {
                let AttrVal::Str(s) = v else { return None };
                self.explicit_output_dtype = Some(GemmOutputDType::from_str_name(s).ok()?);
            }
            "tiled_scales" => {
                let AttrVal::Bool(b) = v else { return None };
                self.tiled_scales_attr = *b;
            }
            _ => return Some(false),
        }
        Some(true)
    }
}

/// Parses pre-existing `prologue_a`/`prologue_b` hooks and resolves the multiplied `MmaDType`,
/// verifying unprologued operands on unscaled composites match the multiplied type.
pub(crate) fn resolve_existing_prologues_and_dtype(
    common: ExistingCommonAttrs<'_>,
    a_dt: Dtype,
    b_dt: Dtype,
) -> Option<(Option<OwnedPrologue>, Option<OwnedPrologue>, MmaDType)> {
    let read_a = match common.prologue_a {
        None => None,
        Some(prog) => {
            multiplied_as(&prog)?;
            Some((Stored::Elements(a_dt.to_stored_mma_dtype()?), prog))
        }
    };
    let read_b = match (common.prologue_b, common.prologue_b_packing) {
        (None, Some(_)) => return None,
        (None, None) => None,
        (Some(prog), packing) => {
            multiplied_as(&prog)?;
            let stored = match (packing, b_dt) {
                (Some(text), Dtype::U32) => Stored::Packed(Packing::parse(text)?),
                (None, dt) => Stored::Elements(dt.to_stored_mma_dtype()?),
                _ => return None,
            };
            Some((stored, prog))
        }
    };
    if let (Some((_, pa)), Some((_, pb))) = (&read_a, &read_b)
        && multiplied_as(pa) != multiplied_as(pb)
    {
        return None;
    }
    let mma_dtype = match read_a
        .iter()
        .chain(read_b.iter())
        .find_map(|(_, prog)| multiplied_as(prog))
    {
        Some(dt) => dt,
        None => match (a_dt, common.explicit_input_dtype, common.scale_mode) {
            (Dtype::U8, Some(fp4), _) => fp4,
            (Dtype::U8, None, GemmScaleMode::BlockScaledNvFp4) => MmaDType::NvFp4,
            (op_dt, None, _) => op_dt.to_mma_dtype()?,
            _ => return None,
        },
    };
    if common.scale_mode == GemmScaleMode::None {
        if read_a.is_none() && a_dt.to_mma_dtype() != Some(mma_dtype) {
            return None;
        }
        if read_b.is_none() && b_dt.to_mma_dtype() != Some(mma_dtype) {
            return None;
        }
    }
    Some((read_a, read_b, mma_dtype))
}

pub(crate) fn owned_prologue_reads<'a>(
    read_a: &'a Option<OwnedPrologue>,
    read_b: &'a Option<OwnedPrologue>,
) -> ([Option<Read<'a>>; 2], Hooks<'a>) {
    let ra = read_a.as_ref().map(|(stored, prog)| Read { stored: *stored, program: prog });
    let rb = read_b.as_ref().map(|(stored, prog)| Read { stored: *stored, program: prog });
    ([ra, rb], Hooks { epilogue: None, a: ra, b: rb })
}

#[allow(clippy::too_many_arguments)]
fn score_existing_saved_seconds(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
    opts: GemmLaunchOptions,
    io: (ValueId, ValueId, ValueId),
    cand: &ExistingHookCandidate<'_>,
    bare: (&GemmPlanRequest, &PlannedGemmKernel, Hooks<'_>, PairMode),
    fused: (&GemmPlanRequest, &PlannedGemmKernel, Hooks<'_>, PairMode),
) -> Option<f64> {
    let (unfused_extra_s, epilogue_eliminated_launch) = score_hooked_unfused_extra_seconds(
        graph,
        index,
        target,
        options,
        false,
        io.2,
        cand.ce,
        [(true, cand.ca, io.0), (false, cand.cb, io.1)],
        None,
        &cand.keep,
        &cand.replaced_set,
    )?;
    if !options.use_cost_gate {
        return Some(0.0);
    }
    if !fused.0.output_dtype.is_block_quant()
        && defers_hooked_bf16_dense_fusion(bare.0, &target)
    {
        return None;
    }
    let saved = if opts.b_parts == 1 && is_plain_bf16_dense_deferred_request(bare.0, &target) {
        let fused_s = quote_existing_gemm(fused.0, fused.1, &target, opts, fused.2, fused.3)?;
        let bare_s = bare_dense_product_seconds_mode(
            bare.0,
            bare.1.launch_plan.as_ref()?,
            &target,
            opts.b_kn,
            bare.2,
            opts.epilogue_scales,
            bare.3,
        )
        .ok()??;
        unfused_extra_s - (fused_s - bare_s)
    } else {
        let delta_s = gemm_product_delta_seconds(
            GemmQuotedLaunch {
                req: bare.0, plan: bare.1.launch_plan.as_ref()?, b_kn: opts.b_kn,
                hooks: bare.2, mode: bare.3,
            },
            GemmQuotedLaunch {
                req: fused.0, plan: fused.1.launch_plan.as_ref()?, b_kn: opts.b_kn,
                hooks: fused.2, mode: fused.3,
            },
            &target,
            opts.epilogue_scales,
        )
        .ok()??;
        let extra_s = unfused_extra_s
            + pair_finish_launch_clock_align(target, bare.3, fused.3, epilogue_eliminated_launch);
        extra_s - delta_s
    };
    (saved > 0.0).then_some(saved)
}

/// Validates block-scaled `(sfa, sfb0, [sfb1])` operands starting at `operands[idx]`, returning
/// `(input_tiled_scales, next_idx)`.
fn parse_block_scaled_operands(
    graph: &Graph,
    operands: &[ValueId],
    idx: usize,
    scale_mode: GemmScaleMode,
    sfb_rank_delta: usize,
    b_parts: u8,
) -> Option<(bool, usize)> {
    let sfa_sh = graph.value_shape(*operands.get(idx)?);
    let sfb_sh = graph.value_shape(*operands.get(idx + 1)?);
    let sf_ok = |dt: Dtype| match scale_mode {
        GemmScaleMode::BlockScaledNvFp4 => matches!(dt, Dtype::F8E4M3Fn | Dtype::U8),
        GemmScaleMode::BlockScaledMxFp8 => matches!(dt, Dtype::F8E8M0Fnu | Dtype::U8),
        _ => false,
    };
    if !sf_ok(sfa_sh.dtype) || !sf_ok(sfb_sh.dtype) {
        return None;
    }
    let tiled = sfa_sh.rank() == 4;
    let expected_sfa_rank = if tiled { 4 } else { 2 };
    if sfa_sh.rank() != expected_sfa_rank || sfb_sh.rank() != expected_sfa_rank + sfb_rank_delta {
        return None;
    }
    if b_parts == 2 && graph.value_shape(*operands.get(idx + 2)?) != sfb_sh {
        return None;
    }
    Some((tiled, idx + 1 + usize::from(b_parts)))
}

/// Validates optional epilogue tensor/column scale operands at `operands[idx..]`, returning `next_idx`.
fn parse_epilogue_scale_operands(
    graph: &Graph,
    operands: &[ValueId],
    mut idx: usize,
    scales: GemmEpilogueScales,
    b_col_dims: &[u64],
) -> Option<usize> {
    if scales.has_a_tensor_scale {
        let sc_sh = graph.value_shape(*operands.get(idx)?);
        if sc_sh.dtype != Dtype::F32 || sc_sh.dims.as_slice() != [1] {
            return None;
        }
        idx += 1;
    }
    if scales.has_b_tensor_scale {
        let sc_sh = graph.value_shape(*operands.get(idx)?);
        if sc_sh.dtype != Dtype::F32 || sc_sh.dims.as_slice() != [1] {
            return None;
        }
        idx += 1;
    }
    if scales.has_b_column_scales {
        let sc_sh = graph.value_shape(*operands.get(idx)?);
        if sc_sh.dtype != Dtype::F32 || sc_sh.dims.as_slice() != b_col_dims {
            return None;
        }
        idx += 1;
    }
    if scales.has_out_tensor_scale_buf {
        let sc_sh = graph.value_shape(*operands.get(idx)?);
        if sc_sh.dtype != Dtype::F32 || sc_sh.dims.as_slice() != [1] {
            return None;
        }
        idx += 1;
    }
    Some(idx)
}

struct ExistingHookCandidate<'a> {
    ca: Option<&'a PrologueCapture>,
    cb: Option<&'a PrologueCapture>,
    ce: Option<&'a EpilogueCapture>,
    a_is_identity: bool,
    b_is_identity: bool,
    read_a: Option<Read<'a>>,
    read_b: Option<Read<'a>>,
    primary_out_val: ValueId,
    primary_out_dtype: GemmOutputDType,
    base_operands: Vec<SlotShape>,
    keep: HashSet<NodeId>,
    replaced_set: HashSet<NodeId>,
    replaced_nodes: Vec<NodeId>,
    inplace_acc_slot: Option<SlotShape>,
}

#[allow(clippy::too_many_arguments)]
fn prepare_existing_hook_candidate<'a>(
    graph: &Graph,
    index: &GraphIndex,
    node_id: NodeId,
    out_val: ValueId,
    out_dims: &[u64],
    bare_out_dtype: GemmOutputDType,
    elem_idx: HookIndex,
    mma_dtype: MmaDType,
    insert_at: [usize; 3],
    orig_reads: [Option<Read<'a>>; 2],
    captures: (Option<&'a PrologueCapture>, Option<&'a PrologueCapture>, Option<&'a EpilogueCapture>),
    use_flags: (bool, bool, bool),
) -> Option<ExistingHookCandidate<'a>> {
    let (use_a, use_b, use_e) = use_flags;
    let ca = use_a.then_some(captures.0).flatten();
    let cb = use_b.then_some(captures.1).flatten();
    let ce = use_e.then_some(captures.2).flatten();
    if (use_a && ca.is_none()) || (use_b && cb.is_none()) || (use_e && ce.is_none()) {
        return None;
    }
    let a_is_identity = ca.is_some_and(|a| is_identity_prologue(a, mma_dtype));
    let b_is_identity = cb.is_some_and(|b| is_identity_prologue(b, mma_dtype));
    let read_a = orig_reads[0].or_else(|| {
        ca.filter(|_| !a_is_identity)
            .map(|a| Read { stored: a.root_stored, program: &a.hook.program })
    });
    let read_b = orig_reads[1].or_else(|| {
        cb.filter(|_| !b_is_identity)
            .map(|b| Read { stored: b.root_stored, program: &b.hook.program })
    });

    let primary_out_val = ce.and_then(|e| e.hook.outputs[0].value).unwrap_or(out_val);
    let primary_out_dtype = match ce {
        Some(_) => wire_to_gemm_out_dtype(graph.value_shape(primary_out_val).dtype)?,
        None => bare_out_dtype,
    };

    let mut region_set: HashSet<NodeId> = HashSet::new();
    region_set.insert(node_id);
    if let Some(e) = ce {
        region_set.extend(&e.nodes);
    }
    if let Some(a) = ca {
        region_set.extend(&a.all_nodes);
    }
    if let Some(b) = cb {
        region_set.extend(&b.all_nodes);
    }

    let node = graph.node(node_id);
    let a_dims = graph.value_shape(node.operands[0]).dims.clone();
    let b_dims = graph.value_shape(node.operands[1]).dims.clone();
    let [epilogue_insert_at, pro_a_insert_at, pro_b_insert_at] = insert_at;
    let mut base_operands = graph.bound_slots(&node.operands);
    if let Some(b) = cb {
        base_operands[1] = SlotShape::bound(b.root_val, graph.value_shape(b.root_val).dtype, b_dims);
        base_operands.splice(pro_b_insert_at..pro_b_insert_at, b.hook.sides.iter().cloned());
    }
    if let Some(a) = ca {
        base_operands[0] = SlotShape::bound(a.root_val, graph.value_shape(a.root_val).dtype, a_dims);
        base_operands.splice(pro_a_insert_at..pro_a_insert_at, a.hook.sides.iter().cloned());
    }
    let probe_operands = if let Some(e) = ce {
        let mut ops = base_operands.clone();
        ops.splice(epilogue_insert_at..epilogue_insert_at, e.hook.sides.iter().cloned());
        ops
    } else {
        base_operands.clone()
    };
    let (keep, replaced_set, replaced_nodes) = resolve_hooked_region_nodes(
        graph, index, node_id, ce, &region_set, &probe_operands, [ca, cb],
    )?;

    let blocked_vals: Vec<Option<ValueId>> = base_operands.iter().map(|s| s.value).collect();
    let inplace_acc_slot = ce.and_then(|e| {
        match_inplace_accumulate(
            graph, index, out_val, out_dims, elem_idx, e, &replaced_set, &blocked_vals, [ca, cb],
        )
    });
    Some(ExistingHookCandidate {
        ca, cb, ce, a_is_identity, b_is_identity, read_a, read_b, primary_out_val,
        primary_out_dtype, base_operands, keep, replaced_set, replaced_nodes, inplace_acc_slot,
    })
}

fn splice_existing_epilogue_operands(
    mut base_operands: Vec<SlotShape>,
    epilogue_insert_at: usize,
    inplace_acc_slot: Option<SlotShape>,
    use_inplace_acc: bool,
    ce: Option<&EpilogueCapture>,
) -> Vec<SlotShape> {
    if let Some(acc_slot) = inplace_acc_slot.filter(|_| use_inplace_acc) {
        base_operands.insert(epilogue_insert_at, acc_slot);
    } else if let Some(e) = ce {
        base_operands.splice(epilogue_insert_at..epilogue_insert_at, e.hook.sides.iter().cloned());
    }
    base_operands
}

fn filter_existing_base_attrs(
    orig_attrs: &[(String, AttrVal)],
    has_epilogue: bool,
    out_dtype_tag: &str,
    accurate: bool,
    requested_splits: u32,
    deterministic: bool,
) -> Vec<(String, AttrVal)> {
    let mut attrs: Vec<(String, AttrVal)> = orig_attrs
        .iter()
        .filter(|(k, _)| {
            !matches!(k.as_str(), "output_dtype" | "accurate" | "requested_splits" | "deterministic")
                && !(has_epilogue && matches!(k.as_str(), "epilogue" | "accumulate" | "inplace"))
        })
        .cloned()
        .collect();
    attrs.push(("output_dtype".to_owned(), AttrVal::Str(out_dtype_tag.to_owned())));
    attrs.push(("accurate".to_owned(), AttrVal::Bool(accurate)));
    if deterministic {
        attrs.push(("deterministic".to_owned(), AttrVal::Bool(true)));
    }
    if requested_splits > 0 {
        attrs.push(("requested_splits".to_owned(), AttrVal::I64(i64::from(requested_splits))));
    }
    attrs
}

#[allow(clippy::too_many_arguments)]
fn record_existing_candidate(
    candidates: &mut Vec<(f64, usize, u8, usize, Replacement)>,
    node_id: NodeId,
    replaced_nodes: Vec<NodeId>,
    composite_name: &str,
    attrs: Vec<(String, AttrVal)>,
    operands: Vec<SlotShape>,
    results: Vec<SlotShape>,
    saved_seconds: f64,
    use_flags: (bool, bool, bool),
    variant_ord: usize,
) {
    let n_rep = replaced_nodes.len();
    let hook_count = u8::from(use_flags.0) + u8::from(use_flags.1) + u8::from(use_flags.2);
    let candidate = Replacement::new(
        node_id,
        replaced_nodes,
        composite_name,
        attrs,
        operands,
        results,
        saved_seconds,
    );
    candidates.push((saved_seconds, n_rep, hook_count, variant_ord, candidate));
}

fn quote_existing_gemm(
    req: &GemmPlanRequest,
    planned: &PlannedGemmKernel,
    target: &NvidiaTargetFacts,
    opts: GemmLaunchOptions,
    hooks: Hooks<'_>,
    mode: PairMode,
) -> Option<f64> {
    gemm_product_seconds_mode(
        req,
        planned.launch_plan.as_ref()?,
        target,
        opts.b_kn,
        hooks,
        opts.epilogue_scales,
        mode,
    )
    .ok()?
}

fn plan_and_validate_existing_gemm(
    graph: &Graph,
    node: &crate::ir::Node,
    target: NvidiaTargetFacts,
    req: GemmPlanRequest,
    opts: GemmLaunchOptions,
    hooks: Hooks<'_>,
    out_tensor_scale_bits: Option<u32>,
) -> Option<(PlannedGemmKernel, PairMode)> {
    let planned = plan_gemm_launch_full(target, req, opts, hooks)?;
    planned
        .validate_node(graph, node, target, out_tensor_scale_bits)
        .then(|| planned.into_launch())
}

struct PlannedPairFinish {
    finish: PlannedGemmKernel,
    sums_operands: Vec<u32>,
    finish_operands: Vec<u32>,
}

struct PlannedGemm {
    launch: PlannedGemmKernel,
    pair: Option<Box<PlannedPairFinish>>,
    mode: PairMode,
}

impl PlannedGemm {
    fn single(launch: PlannedGemmKernel) -> Self {
        Self { launch, pair: None, mode: PairMode::Whole }
    }

    fn from_pair(pair: SplitPair<PlannedGemmKernel>) -> Self {
        let mode = pair.pair_mode();
        Self {
            launch: pair.sums,
            pair: Some(Box::new(PlannedPairFinish {
                finish: pair.finish,
                sums_operands: pair.sums_operands,
                finish_operands: pair.finish_operands,
            })),
            mode,
        }
    }

    fn into_launch(self) -> (PlannedGemmKernel, PairMode) {
        (self.launch, self.mode)
    }

    /// Validates an existing composite `node`'s operands and results directly against the planned
    /// [`FormalKernelAbi`] (`eval_launch`), checking exact buffer dtypes/shapes, scale and hook
    /// side contracts, free output tensor-scale scalar bindings, full operand coverage across
    /// split-K pairs, launch grid, and TMA specs.
    fn validate_node(
        &self,
        graph: &Graph,
        node: &crate::ir::Node,
        target: NvidiaTargetFacts,
        out_tensor_scale_bits: Option<u32>,
    ) -> bool {
        let Some(args) = node
            .operands
            .iter()
            .map(|&v| graph.value_shape(v).to_buffer_contract())
            .collect::<Option<Vec<_>>>()
        else {
            return false;
        };
        let Some(rets) = node
            .results
            .iter()
            .map(|&v| graph.value_shape(v).to_buffer_contract())
            .collect::<Option<Vec<_>>>()
        else {
            return false;
        };
        let sm = target.target_sm;
        let finish_scale = out_tensor_scale_bits.map(KernelParamBinding::ScalarF32Bits);
        let finish_scalars = finish_scale.as_slice();
        if let Some(pair) = &self.pair {
            let mut covered = vec![false; args.len()];
            let mut select = |indices: &[u32]| -> Option<Vec<BufferContract>> {
                indices
                    .iter()
                    .map(|&i| {
                        let slot = usize::try_from(i).ok()?;
                        let buf = *args.get(slot)?;
                        covered[slot] = true;
                        Some(buf)
                    })
                    .collect()
            };
            let Some(sums_args) = select(&pair.sums_operands) else {
                return false;
            };
            let Some(finish_args) = select(&pair.finish_operands) else {
                return false;
            };
            covered.into_iter().all(|c| c)
                && self.launch.formal_abi.eval_launch(sm, &sums_args, &[], &[], Some(&[])).is_ok()
                && pair
                    .finish
                    .formal_abi
                    .eval_launch(sm, &finish_args, &rets, finish_scalars, Some(&[]))
                    .is_ok()
        } else {
            self.launch
                .formal_abi
                .eval_launch(sm, &args, &rets, finish_scalars, Some(&[]))
                .is_ok()
        }
    }
}

fn pick_best_existing_candidate(
    mut candidates: Vec<(f64, usize, u8, usize, Replacement)>,
    admit: &dyn Fn(&Replacement) -> bool,
) -> Option<Replacement> {
    candidates.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.3.cmp(&b.3))
    });
    candidates.into_iter().map(|(_, _, _, _, rep)| rep).find(|rep| admit(rep))
}

/// Fuses downstream elementwise epilogues and/or upstream unscaled `prologue_a`/`prologue_b`
/// chains (such as FP32-master -> BF16 weight casts) onto existing unhooked `rime.gemm` and
/// `rime.grouped_gmm` composites (including gathered, banked `first`, `scatter`, `swiglu`/`geglu`,
/// scaled, or already-single-prologue composites). Epilogue capture stays disabled on `scatter=true`
/// and gated-packed composites, and `prologue_b` stays disabled on `b_parts=2` or scaled modes.
#[allow(clippy::too_many_arguments)]
fn try_fuse_existing_product(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
    admit: &dyn Fn(&Replacement) -> bool,
    claimed: &HashSet<NodeId>,
    node_id: NodeId,
    kind: GemmKernelKind,
    orig_attrs: &[(String, AttrVal)],
) -> Option<Replacement> {
    let grouped = matches!(kind, GemmKernelKind::GroupedGmm);
    let node = graph.node(node_id);
    if !(1..=2).contains(&node.results.len()) || has_duplicate_attrs(orig_attrs) {
        return None;
    }

    let mut common = ExistingCommonAttrs::new();
    let mut epilogue = GemmEpilogue::Plain;
    let mut gather_mode = GemmGatherMode::None;
    let mut launch_opts = GemmLaunchOptions::plain(DEFAULT_B_LAYOUT_KN);
    let mut controls = GemmControls::default();
    let mut out_tensor_scale_bits: Option<u32> = None;

    for (k, v) in orig_attrs {
        if controls.parse_attr(k.as_str(), v, !grouped, !grouped)?
            || parse_epilogue_scale_attr(&mut launch_opts.epilogue_scales, k.as_str(), v)?
            || common.parse_attr(k.as_str(), v, true, true)?
        {
            continue;
        }
        match k.as_str() {
            "hook" | "prologue_a_packing" | "inplace_side" => return None,
            "out_tensor_scale" => {
                let AttrVal::F64(f) = v else { return None };
                let f32_val = *f as f32;
                if grouped || !f32_val.is_finite() || f32_val <= 0.0 {
                    return None;
                }
                out_tensor_scale_bits = Some(f32_val.to_bits());
            }
            "has_out_tensor_scale_buf" => {
                let AttrVal::Bool(b) = v else { return None };
                if *b && grouped {
                    return None;
                }
                launch_opts.epilogue_scales.has_out_tensor_scale_buf = *b;
            }
            "epilogue" => {
                let AttrVal::Str(s) = v else { return None };
                epilogue = GemmEpilogue::from_str_name(s).ok()?;
                if !matches!(
                    epilogue,
                    GemmEpilogue::Plain | GemmEpilogue::SwigluPacked | GemmEpilogue::GegluPacked
                ) {
                    return None;
                }
            }
            "b_parts" => {
                let AttrVal::I64(p) = v else { return None };
                launch_opts.b_parts = match *p {
                    1 => 1,
                    2 => 2,
                    _ => return None,
                };
            }
            "accumulate" | "inplace" => {
                if *v != AttrVal::Bool(false) {
                    return None;
                }
            }
            "scatter" => {
                let AttrVal::Bool(b) = v else { return None };
                if *b && !grouped {
                    return None;
                }
                launch_opts.scatter = *b;
            }
            "round_pre_act" => {
                let AttrVal::Bool(b) = v else { return None };
                launch_opts.round_pre_act = *b;
            }
            "gather_mode" => {
                let AttrVal::Str(s) = v else { return None };
                gather_mode = GemmGatherMode::from_str_name(s).ok()?;
                if (!grouped && gather_mode != GemmGatherMode::None)
                    || !matches!(gather_mode, GemmGatherMode::None | GemmGatherMode::GatheredRows)
                {
                    return None;
                }
            }
            "b_layout" => {
                let AttrVal::Str(s) = v else { return None };
                launch_opts.b_kn = parse_b_layout_str(s)?;
            }
            "first" => {
                let AttrVal::Bool(b) = v else { return None };
                if *b && !grouped {
                    return None;
                }
                launch_opts.first = *b;
            }
            "routed_prologue_a" => {
                let AttrVal::Bool(b) = v else { return None };
                if *b && !grouped {
                    return None;
                }
                launch_opts.routed_prologue_a = *b;
            }
            _ => return None,
        }
    }
    let scale_mode = common.scale_mode;
    let tiled_scales_attr = common.tiled_scales_attr;
    let is_bs_in = matches!(
        scale_mode,
        GemmScaleMode::BlockScaledMxFp8 | GemmScaleMode::BlockScaledNvFp4
    );
    if launch_opts.b_parts == 2
        && !epilogue.is_gated_packed()
        && !(grouped && matches!(epilogue, GemmEpilogue::Plain) && is_bs_in)
    {
        return None;
    }
    let past = usize::from(launch_opts.b_parts) - 1;
    let min_ops = past + if grouped { 3usize } else { 2usize };
    if node.operands.len() < min_ops {
        return None;
    }
    if launch_opts.b_parts == 2 && graph.value_shape(node.operands[2]) != graph.value_shape(node.operands[1]) {
        return None;
    }
    launch_opts.deterministic = !grouped && (options.deterministic || controls.deterministic);

    let a_sh = graph.value_shape(node.operands[0]);
    let b_sh = graph.value_shape(node.operands[1]);
    let out_val = node.results[0];
    let out_sh = graph.value_shape(out_val);
    let explicit_output_dtype = common.explicit_output_dtype;
    let (read_a_owned, read_b_owned, mma_dtype) =
        resolve_existing_prologues_and_dtype(common, a_sh.dtype, b_sh.dtype)?;
    if launch_opts.routed_prologue_a
        && (gather_mode != GemmGatherMode::GatheredRows || read_a_owned.is_none())
    {
        return None;
    }
    let raw_k = if mma_dtype.is_block_scaled_fp4() && a_sh.dtype == Dtype::U8 {
        a_sh.dims.get(1)?.checked_mul(2)?
    } else {
        *a_sh.dims.get(1)?
    };
    if a_sh.rank() != 2 || a_sh.dims[0] == 0 {
        return None;
    }
    if grouped && (b_sh.rank() != 3 || b_sh.dims[0] == 0)
        || !grouped && b_sh.rank() != 2
    {
        return None;
    }
    // Walk operand spans sequentially in exact ABI order so no operand slot can overlap or be
    // skipped (`[A, B0, (B1?), (offsets?), (input_scales?), (gather?), (epilogue_scales?),
    //  (prologue_a_sides?), (prologue_b_sides?), (first?), (scatter?)]`).
    let mut idx = 2 + past;
    let g_raw = if grouped {
        let g_val = validated_group_count(
            graph,
            *node.operands.get(idx)?,
            Some((b_sh.dims[0], launch_opts.first)),
        )?;
        launch_opts.shared_matrix = !launch_opts.first && b_sh.dims[0] == 1 && g_val > 1;
        idx += 1;
        g_val
    } else {
        1u64
    };
    let n_per_part = if scale_mode.is_weight_only() {
        if !grouped || launch_opts.b_kn {
            return None;
        }
        let (w_n, _, next_idx) = parse_weight_only_b_and_scales(
            graph, scale_mode, mma_dtype, b_sh, raw_k, &node.operands, idx, launch_opts.b_parts,
        )?;
        idx = next_idx;
        w_n
    } else {
        b_sh.dims[usize::from(grouped) + usize::from(launch_opts.b_kn)]
    };
    let n_raw = n_per_part.checked_mul(u64::from(launch_opts.b_parts))?;
    if matches!(scale_mode, GemmScaleMode::StepScales1x128) {
        let sfa_sh = graph.value_shape(*node.operands.get(idx)?);
        let sfb_sh = graph.value_shape(*node.operands.get(idx + 1)?);
        idx += 2;
        if sfa_sh.dtype != Dtype::F32
            || sfb_sh.dtype != Dtype::F32
            || sfa_sh.rank() != 2
            || sfb_sh.rank() != 2 + usize::from(grouped)
        {
            return None;
        }
        launch_opts.input_tiled_scales = sfb_sh
            .dims
            .last()
            .copied()
            .is_some_and(|cols| cols != n_raw && cols == n_raw.div_ceil(128));
    } else if is_bs_in {
        let (tiled, next_idx) = parse_block_scaled_operands(
            graph, &node.operands, idx, scale_mode, usize::from(grouped), launch_opts.b_parts,
        )?;
        launch_opts.input_tiled_scales = tiled;
        idx = next_idx;
    }
    let (_, m_raw, next_idx) =
        parse_grouped_gather(graph, &node.operands, idx, gather_mode, a_sh.dims[0])?;
    idx = next_idx;
    let b_col_dims: Vec<u64> = if grouped { vec![b_sh.dims[0], n_raw] } else { vec![n_raw] };
    idx = parse_epilogue_scale_operands(
        graph, &node.operands, idx, launch_opts.epilogue_scales, &b_col_dims,
    )?;
    let epilogue_insert_at = idx;
    idx += read_a_owned.as_ref().map_or(0, |(_, p)| p.sides().len());
    let pro_a_insert_at = idx;
    idx += read_b_owned.as_ref().map_or(0, |(_, p)| p.sides().len());
    let pro_b_insert_at = idx;
    let (_, next_idx) = parse_grouped_first(graph, &node.operands, idx, launch_opts.first)?;
    idx = next_idx;
    if launch_opts.scatter {
        let s_sh = graph.value_shape(*node.operands.get(idx)?);
        if s_sh.dtype != Dtype::S32 || s_sh.dims.as_slice() != [m_raw] {
            return None;
        }
        idx += 1;
    }
    if idx != node.operands.len() {
        return None;
    }

    let k_raw = raw_k;
    let m = u32::try_from(m_raw).ok().filter(|&v| v > 0)?;
    let n = u32::try_from(n_raw).ok().filter(|&v| v > 0)?;
    let k = u32::try_from(k_raw).ok().filter(|&v| v > 0)?;
    let groups = u32::try_from(g_raw).ok().filter(|&v| v > 0)?;
    if epilogue.is_gated_packed() && !n_raw.is_multiple_of(2) {
        return None;
    }
    let bare_out_dtype = match explicit_output_dtype {
        Some(dt) => dt,
        None => infer_gemm_output_dtype(
            out_sh.dtype.to_buffer_dtype()?,
            &out_sh.dims,
            node.results.len(),
            n,
            epilogue,
        )?,
    };
    let expected_results = if bare_out_dtype.is_block_quant() { 2 } else { 1 };
    if node.results.len() != expected_results {
        return None;
    }
    let is_nvfp4_out = matches!(bare_out_dtype, GemmOutputDType::NvFp4);
    if out_tensor_scale_bits.is_some()
        && (!is_nvfp4_out || launch_opts.epilogue_scales.has_out_tensor_scale_buf)
    {
        return None;
    }
    if launch_opts.epilogue_scales.has_out_tensor_scale_buf && !is_nvfp4_out {
        return None;
    }
    if is_nvfp4_out
        && !grouped
        && out_tensor_scale_bits.is_none()
        && !launch_opts.epilogue_scales.has_out_tensor_scale_buf
    {
        return None;
    }
    let out_tiled_scales = if bare_out_dtype.is_block_quant() {
        tiled_scales_attr
    } else {
        if tiled_scales_attr && !(launch_opts.input_tiled_scales && is_bs_in) {
            return None;
        }
        false
    };
    let out_n = if epilogue.is_gated_packed() { n_raw / 2 } else { n_raw };
    let expected_out_elems = if is_nvfp4_out {
        if !out_n.is_multiple_of(2) {
            return None;
        }
        m_raw.checked_mul(out_n / 2)
    } else {
        m_raw.checked_mul(out_n)
    };
    if out_sh.num_elements() != expected_out_elems {
        return None;
    }

    let unscaled = scale_mode == GemmScaleMode::None;
    let pro_a = if unscaled && read_a_owned.is_none() {
        let a_grid = TileGrid::from_2d(a_sh.dims[0], k_raw);
        capture_prologue(graph, index, claimed, node_id, node.operands[0], &a_grid, mma_dtype)
    } else {
        None
    };
    let pro_b = if unscaled && read_b_owned.is_none() && launch_opts.b_parts == 1 {
        capture_b_prologue(
            graph, index, claimed, node_id, node.operands[1],
            grouped.then_some(b_sh.dims[0]), n_raw, k_raw, launch_opts.b_kn, mma_dtype,
        )
    } else {
        None
    };
    let epi = if !bare_out_dtype.is_block_quant()
        && matches!(epilogue, GemmEpilogue::Plain)
        && !launch_opts.scatter
    {
        let out_grid = TileGrid::from_2d(m_raw, n_raw);
        capture_epilogue(graph, index, claimed, node_id, out_val, &out_grid)
            .filter(|e| e.nodes.iter().any(|&nid| is_materialized_op(&graph.node(nid).op)))
    } else {
        None
    };
    if pro_a.is_none() && pro_b.is_none() && epi.is_none() {
        return None;
    }
    let (orig_reads, bare_hooks) = owned_prologue_reads(&read_a_owned, &read_b_owned);
    let bare_req = controls.build_request(
        kind,
        mma_dtype,
        bare_out_dtype,
        epilogue,
        scale_mode,
        gather_mode,
        [m, n, k, groups],
        false,
        out_tiled_scales,
        options.accurate || controls.accurate,
        if grouped { 0 } else { controls.requested_splits },
    );
    let (bare_planned, bare_mode) = plan_and_validate_existing_gemm(
        graph,
        node,
        target,
        bare_req,
        launch_opts,
        bare_hooks,
        out_tensor_scale_bits,
    )?;

    let mut candidates: Vec<(f64, usize, u8, usize, Replacement)> = Vec::new();
    for (variant_ord, use_flags) in HOOK_SUBSETS[..7].iter().copied().enumerate() {
        let Some(cand) = prepare_existing_hook_candidate(
            graph,
            index,
            node_id,
            out_val,
            &[m_raw, n_raw],
            bare_out_dtype,
            HookIndex::ELEMENT,
            mma_dtype,
            [epilogue_insert_at, pro_a_insert_at, pro_b_insert_at],
            orig_reads,
            (pro_a.as_ref(), pro_b.as_ref(), epi.as_ref()),
            use_flags,
        ) else {
            continue;
        };

        let base_req = GemmPlanRequest { output_dtype: cand.primary_out_dtype, ..bare_req };
        let Some(PlannedHookedGemm {
            req: fused_req,
            hooks: fused_hooks,
            planned: fused_planned,
            mode: fused_mode,
            use_inplace_acc,
        }) = plan_hooked_or_acc_gemm(
            target,
            base_req,
            launch_opts,
            cand.read_a,
            cand.read_b,
            cand.ce,
            cand.inplace_acc_slot.is_some(),
        )
        else {
            continue;
        };

        let Some(saved_seconds) = score_existing_saved_seconds(
            graph, index, target, options, launch_opts,
            (node.operands[0], node.operands[1], out_val), &cand,
            (&bare_req, &bare_planned, bare_hooks, bare_mode),
            (&fused_req, &fused_planned, fused_hooks, fused_mode),
        ) else {
            continue;
        };

        let operands = splice_existing_epilogue_operands(
            cand.base_operands, epilogue_insert_at, cand.inplace_acc_slot, use_inplace_acc, cand.ce,
        );
        let results = cand
            .ce
            .map(|e| e.hook.outputs.clone())
            .unwrap_or_else(|| graph.bound_slots(&node.results));

        let mut attrs = filter_existing_base_attrs(
            orig_attrs,
            cand.ce.is_some(),
            cand.primary_out_dtype.tag(),
            options.accurate || controls.accurate,
            if grouped { 0 } else { controls.requested_splits },
            !grouped && launch_opts.deterministic,
        );
        push_product_hook_attrs(
            &mut attrs, index, use_inplace_acc, cand.ce, cand.ca, cand.a_is_identity,
            cand.cb, cand.b_is_identity, &[m_raw, n_raw], cand.primary_out_dtype,
            &fused_planned, fused_mode.is_pair(), &operands, &cand.replaced_set,
        );
        record_existing_candidate(
            &mut candidates,
            node_id,
            cand.replaced_nodes,
            if grouped { "rime.grouped_gmm" } else { "rime.gemm" },
            attrs,
            operands,
            results,
            saved_seconds,
            use_flags,
            variant_ord,
        );
    }
    pick_best_existing_candidate(candidates, admit)
}

/// Fuses upstream unscaled `prologue_a`/`prologue_b` chains (on `dY`/`X`) and/or a single-output
/// epilogue consumer chain (including multi-group `[G, N, K]` elementwise adds/converts/scales and
/// dead-accumulator native in-place `accumulate=true`) onto an existing unhooked `rime.grouped_tgmm`
/// composite (plain, gathered, pre-prologued, `StepScales1x128`, or block-scaled), priced with CM02
/// across single-launch and split-K pairs.
#[allow(clippy::too_many_arguments)]
fn try_fuse_grouped_tgmm(
    graph: &Graph,
    index: &GraphIndex,
    target: NvidiaTargetFacts,
    options: &RewriteOptions,
    admit: &dyn Fn(&Replacement) -> bool,
    claimed: &HashSet<NodeId>,
    node_id: NodeId,
    orig_attrs: &[(String, AttrVal)],
) -> Option<Replacement> {
    let node = graph.node(node_id);
    if node.operands.len() < 3 || node.results.len() != 1 || has_duplicate_attrs(orig_attrs) {
        return None;
    }

    let mut common = ExistingCommonAttrs::new();
    let mut gather_mode = GemmGatherMode::None;
    let mut epilogue_scales = GemmEpilogueScales::default();
    let mut controls = GemmControls::default();

    for (k, v) in orig_attrs {
        if controls.parse_attr(k.as_str(), v, true, false)?
            || parse_epilogue_scale_attr(&mut epilogue_scales, k.as_str(), v)?
            || common.parse_attr(k.as_str(), v, false, false)?
        {
            continue;
        }
        match k.as_str() {
            "hook" | "inplace_side" | "prologue_a_packing" | "prologue_b_packing"
            | "out_tensor_scale" => return None,
            "epilogue" => {
                if !matches!(v, AttrVal::Str(s) if s == "plain" || s == "none") {
                    return None;
                }
            }
            "b_layout" => {
                if !matches!(v, AttrVal::Str(s) if s == "nk") {
                    return None;
                }
            }
            "b_parts" => {
                if *v != AttrVal::I64(1) {
                    return None;
                }
            }
            "accumulate" | "inplace" | "first" | "scatter" | "round_pre_act"
            | "has_out_tensor_scale_buf" => {
                if *v != AttrVal::Bool(false) {
                    return None;
                }
            }
            "gather_mode" => {
                let AttrVal::Str(s) = v else { return None };
                gather_mode = GemmGatherMode::from_str_name(s).ok()?;
            }
            _ => return None,
        }
    }
    let scale_mode = common.scale_mode;
    let tiled_scales_attr = common.tiled_scales_attr;
    if scale_mode != GemmScaleMode::None && gather_mode != GemmGatherMode::None {
        return None;
    }
    if options.deterministic {
        controls.requested_splits = deterministic_splits(controls.requested_splits)?;
    }

    let (a_val, b_val, offsets_val) = (node.operands[0], node.operands[1], node.operands[2]);
    let out_val = node.results[0];
    let (a_sh, b_sh, out_sh) = (
        graph.value_shape(a_val),
        graph.value_shape(b_val),
        graph.value_shape(out_val),
    );
    if a_sh.rank() != 2 || b_sh.rank() != 2 || out_sh.rank() != 3 {
        return None;
    }
    let groups_u64 = validated_group_count(graph, offsets_val, None)?;
    let bare_out_dtype = validate_explicit_output_dtype(common.explicit_output_dtype, out_sh.dtype)?;
    let (read_a_owned, read_b_owned, mma_dtype) =
        resolve_existing_prologues_and_dtype(common, a_sh.dtype, b_sh.dtype)?;

    let is_bs_in = matches!(
        scale_mode,
        GemmScaleMode::BlockScaledMxFp8 | GemmScaleMode::BlockScaledNvFp4
    );
    let mut idx = 3usize;
    let mut input_tiled_scales = false;
    let (m_raw, n_raw, k_raw) = if is_bs_in {
        if a_sh.dims[1] != b_sh.dims[1] {
            return None;
        }
        let m_val = if mma_dtype.is_block_scaled_fp4() && a_sh.dtype == Dtype::U8 {
            a_sh.dims[1].checked_mul(2)?
        } else {
            a_sh.dims[1]
        };
        let (tiled, next_idx) = parse_block_scaled_operands(graph, &node.operands, idx, scale_mode, 0, 1)?;
        input_tiled_scales = tiled;
        idx = next_idx;
        (m_val, a_sh.dims[0], b_sh.dims[0])
    } else {
        let (n_val, k_val) = (a_sh.dims[1], b_sh.dims[1]);
        if matches!(scale_mode, GemmScaleMode::StepScales1x128) {
            if a_sh.dims[0] != b_sh.dims[0] || a_sh.dims[0] == 0 || !a_sh.dims[0].is_multiple_of(128) {
                return None;
            }
            let steps = a_sh.dims[0] / 128;
            let sfa_sh = graph.value_shape(*node.operands.get(idx)?);
            let sfb_sh = graph.value_shape(*node.operands.get(idx + 1)?);
            idx += 2;
            if sfa_sh.dtype != Dtype::F32
                || sfb_sh.dtype != Dtype::F32
                || sfa_sh.dims.as_slice() != [steps, n_val]
                || sfb_sh.dims.as_slice() != [steps, k_val]
            {
                return None;
            }
        }
        let m_val = match gather_mode {
            GemmGatherMode::None => {
                if b_sh.dims[0] != a_sh.dims[0] {
                    return None;
                }
                a_sh.dims[0]
            }
            GemmGatherMode::GatheredSteps => {
                let g_sh = graph.value_shape(*node.operands.get(idx)?);
                idx += 1;
                if g_sh.dtype != Dtype::S32 || g_sh.rank() != 1 || g_sh.dims[0] != a_sh.dims[0] {
                    return None;
                }
                a_sh.dims[0]
            }
            GemmGatherMode::GatheredRows => {
                let ga_sh = graph.value_shape(*node.operands.get(idx)?);
                idx += 1;
                if ga_sh.dtype != Dtype::S32 || ga_sh.rank() != 1 || ga_sh.dims[0] != b_sh.dims[0] {
                    return None;
                }
                ga_sh.dims[0]
            }
            GemmGatherMode::GatheredBoth => {
                let ga_sh = graph.value_shape(*node.operands.get(idx)?);
                let gb_sh = graph.value_shape(*node.operands.get(idx + 1)?);
                idx += 2;
                if ga_sh.dtype != Dtype::S32
                    || gb_sh.dtype != Dtype::S32
                    || ga_sh.rank() != 1
                    || gb_sh.rank() != 1
                    || ga_sh.dims[0] != gb_sh.dims[0]
                {
                    return None;
                }
                ga_sh.dims[0]
            }
        };
        (m_val, n_val, k_val)
    };
    if tiled_scales_attr && !(input_tiled_scales && is_bs_in) {
        return None;
    }
    idx = parse_epilogue_scale_operands(graph, &node.operands, idx, epilogue_scales, &[groups_u64, k_raw])?;
    let epilogue_insert_at = idx;
    idx += read_a_owned.as_ref().map_or(0, |(_, p)| p.sides().len());
    let pro_a_insert_at = idx;
    idx += read_b_owned.as_ref().map_or(0, |(_, p)| p.sides().len());
    let pro_b_insert_at = idx;
    if idx != node.operands.len() {
        return None;
    }

    let m = u32::try_from(m_raw).ok().filter(|&v| v > 0)?;
    let n = u32::try_from(n_raw).ok().filter(|&v| v > 0)?;
    let k = u32::try_from(k_raw).ok().filter(|&v| v > 0)?;
    let groups = u32::try_from(groups_u64).ok().filter(|&v| v > 0)?;
    if a_sh.dims[0] == 0
        || b_sh.dims[0] == 0
        || out_sh.dims.as_slice() != [groups_u64, n_raw, k_raw]
    {
        return None;
    }

    let unscaled = scale_mode == GemmScaleMode::None;
    let pro_a = if unscaled && read_a_owned.is_none() {
        let a_grid = TileGrid::from_2d(a_sh.dims[0], n_raw);
        capture_prologue(graph, index, claimed, node_id, a_val, &a_grid, mma_dtype)
    } else {
        None
    };
    let pro_b = if unscaled && read_b_owned.is_none() {
        let b_grid = TileGrid::from_2d(b_sh.dims[0], k_raw);
        capture_prologue(graph, index, claimed, node_id, b_val, &b_grid, mma_dtype)
    } else {
        None
    };
    let out_grid = if groups_u64 > 1 {
        TileGrid::grouped(groups_u64, n_raw, k_raw)
    } else {
        TileGrid { groups: None, rows: n_raw, cols: k_raw, row_dims: vec![1, n_raw] }
    };
    let epi = capture_epilogue(graph, index, claimed, node_id, out_val, &out_grid).filter(|e| {
        e.hook.outputs.len() == 1
            && !e.hook.program.sums_rows()
            && e.nodes.iter().any(|&nid| is_materialized_op(&graph.node(nid).op))
    });
    if pro_a.is_none() && pro_b.is_none() && epi.is_none() {
        return None;
    }
    let (orig_reads, bare_hooks) = owned_prologue_reads(&read_a_owned, &read_b_owned);
    let make_req = |output_dtype, accumulate, requested_splits| {
        controls.build_request(
            GemmKernelKind::GroupedTgmm,
            mma_dtype,
            output_dtype,
            GemmEpilogue::Plain,
            scale_mode,
            gather_mode,
            [m, n, k, groups],
            accumulate,
            false,
            options.accurate || controls.accurate,
            requested_splits,
        )
    };
    let launch_opts = GemmLaunchOptions {
        epilogue_scales,
        input_tiled_scales,
        ..GemmLaunchOptions::plain(false)
    };
    let make_spec = |req| GroupedGemmSpec {
        target_sm: target.target_sm,
        req,
        b_kn: false,
        b_parts: 1,
        epilogue_scales,
        input_tiled_scales,
        round_pre_act: false,
    };
    let bare_req = make_req(bare_out_dtype, false, controls.requested_splits);
    let (bare_planned, bare_mode) = plan_and_validate_existing_gemm(
        graph,
        node,
        target,
        bare_req,
        launch_opts,
        bare_hooks,
        None,
    )?;
    let bare_splits = bare_planned.launch_plan.as_ref()?.splits;
    let elem_idx = if groups_u64 > 1 {
        HookIndex { group: true, row: HookAxis::EACH, col: HookAxis::EACH }
    } else {
        HookIndex::ELEMENT
    };

    let mut candidates: Vec<(f64, usize, u8, usize, Replacement)> = Vec::new();
    for (variant_ord, use_flags) in HOOK_SUBSETS[..7].iter().copied().enumerate() {
        let Some(cand) = prepare_existing_hook_candidate(
            graph,
            index,
            node_id,
            out_val,
            &[groups_u64, n_raw, k_raw],
            bare_out_dtype,
            elem_idx,
            mma_dtype,
            [epilogue_insert_at, pro_a_insert_at, pro_b_insert_at],
            orig_reads,
            (pro_a.as_ref(), pro_b.as_ref(), epi.as_ref()),
            use_flags,
        ) else {
            continue;
        };
        let epilogue_is_identity = cand.ce.is_some_and(|e| {
            e.hook.sides.is_empty()
                && graph
                    .value_shape(cand.primary_out_val)
                    .dtype
                    .to_hook_dtype()
                    .is_some_and(|dt| e.hook.program.is_lane_identity(dt))
        });

        let acc_chosen = cand.inplace_acc_slot.as_ref().and_then(|_| {
            let acc_req = make_req(cand.primary_out_dtype, true, controls.requested_splits);
            let acc_hooks = Hooks { epilogue: None, a: cand.read_a, b: cand.read_b };
            plan_gemm_launch(target, acc_req, launch_opts, acc_hooks)
                .map(|(planned, mode)| (acc_req, planned, acc_hooks, mode, true, false))
        });
        let (fused_req, fused_planned, fused_hooks, fused_mode, use_inplace_acc, pin_single_split) =
            if let Some(chosen) = acc_chosen {
                chosen
            } else if let Some(e) = cand.ce {
                let hooks = Hooks {
                    epilogue: (!epilogue_is_identity).then_some(&e.hook.program),
                    a: cand.read_a,
                    b: cand.read_b,
                };
                let single_cand = if controls.requested_splits <= 1 && (bare_splits == 1 || options.use_cost_gate) {
                    let single_req = make_req(cand.primary_out_dtype, false, 1);
                    plan_grouped_tgmm_called(make_spec(single_req), target, hooks)
                        .ok()
                        .filter(|p| p.launch_plan.as_ref().is_some_and(|lp| lp.splits == 1))
                        .map(|p| (single_req, p, PairMode::Whole, true))
                } else {
                    None
                };
                let pair_cand = if controls.requested_splits != 1
                    && !options.deterministic
                    && (bare_splits > 1 || controls.requested_splits > 1 || options.use_cost_gate)
                {
                    let pair_req = make_req(cand.primary_out_dtype, false, controls.requested_splits);
                    plan_grouped_tgmm_pair(make_spec(pair_req), target, hooks)
                        .ok()
                        .flatten()
                        .map(|pair| {
                            let mode = pair.pair_mode();
                            (pair_req, pair.sums, mode, false)
                        })
                } else {
                    None
                };
                let Some(chosen) = (match (single_cand, pair_cand) {
                    (Some(s), Some(p)) => {
                        match (
                            quote_existing_gemm(&s.0, &s.1, &target, launch_opts, hooks, s.2),
                            quote_existing_gemm(&p.0, &p.1, &target, launch_opts, hooks, p.2),
                        ) {
                            (Some(ss), Some(ps)) if ps < ss => Some(p),
                            (None, Some(_)) => Some(p),
                            _ => Some(s),
                        }
                    }
                    (Some(s), None) => Some(s),
                    (None, Some(p)) => Some(p),
                    (None, None) => None,
                }) else {
                    continue;
                };
                (chosen.0, chosen.1, hooks, chosen.2, false, chosen.3)
            } else {
                let pro_req = make_req(cand.primary_out_dtype, false, controls.requested_splits);
                let pro_hooks = Hooks { epilogue: None, a: cand.read_a, b: cand.read_b };
                let Some((pro_planned, pro_mode)) =
                    plan_gemm_launch(target, pro_req, launch_opts, pro_hooks)
                else {
                    continue;
                };
                (pro_req, pro_planned, pro_hooks, pro_mode, false, false)
            };

        let Some(saved_seconds) = score_existing_saved_seconds(
            graph, index, target, options, launch_opts,
            (a_val, b_val, out_val), &cand,
            (&bare_req, &bare_planned, bare_hooks, bare_mode),
            (&fused_req, &fused_planned, fused_hooks, fused_mode),
        ) else {
            continue;
        };

        let operands = splice_existing_epilogue_operands(
            cand.base_operands, epilogue_insert_at, cand.inplace_acc_slot, use_inplace_acc, cand.ce,
        );
        let results = vec![SlotShape::bound(
            cand.primary_out_val,
            graph.value_shape(cand.primary_out_val).dtype,
            vec![groups_u64, n_raw, k_raw],
        )];
        let eff_splits = if pin_single_split { 1 } else { controls.requested_splits };
        let mut out_attrs = filter_existing_base_attrs(
            orig_attrs,
            cand.ce.is_some(),
            cand.primary_out_dtype.tag(),
            options.accurate || controls.accurate,
            eff_splits,
            false,
        );
        if use_inplace_acc {
            accumulate_in_place(&mut out_attrs);
        } else if let Some(e) = cand.ce.filter(|_| !epilogue_is_identity) {
            out_attrs.push(("hook".to_owned(), AttrVal::Str(e.hook.program.canonical())));
            if groups_u64 > 1
                && let Some(side) = match_inplace_hook_side(
                    index,
                    e,
                    elem_idx,
                    &[groups_u64, n_raw, k_raw],
                    cand.primary_out_dtype,
                    &operands,
                    &cand.replaced_set,
                )
            {
                out_attrs.push(("inplace_side".to_owned(), AttrVal::I64(i64::from(side))));
            }
        }
        push_prologue_attrs(&mut out_attrs, cand.ca, cand.a_is_identity, cand.cb, cand.b_is_identity);
        record_existing_candidate(
            &mut candidates,
            node_id,
            cand.replaced_nodes,
            "rime.grouped_tgmm",
            out_attrs,
            operands,
            results,
            saved_seconds,
            use_flags,
            variant_ord,
        );
    }
    pick_best_existing_candidate(candidates, admit)
}

/// Extra layout, split-weight, and grouped-call options shared across `Dense`, `GroupedGmm`,
/// and `GroupedTgmm` planning in [`plan_gemm_launch`].
#[derive(Clone, Copy)]
pub(crate) struct GemmLaunchOptions {
    pub(crate) b_kn: bool,
    pub(crate) b_parts: u8,
    pub(crate) epilogue_scales: GemmEpilogueScales,
    pub(crate) input_tiled_scales: bool,
    pub(crate) round_pre_act: bool,
    pub(crate) first: bool,
    pub(crate) shared_matrix: bool,
    pub(crate) scatter: bool,
    pub(crate) deterministic: bool,
    pub(crate) routed_prologue_a: bool,
}

impl GemmLaunchOptions {
    pub(crate) fn plain(b_kn: bool) -> Self {
        Self {
            b_kn,
            b_parts: 1,
            epilogue_scales: GemmEpilogueScales::default(),
            input_tiled_scales: false,
            round_pre_act: false,
            first: false,
            shared_matrix: false,
            scatter: false,
            deterministic: false,
            routed_prologue_a: false,
        }
    }
}

/// Plans a `Dense` (`rime.gemm`), `GroupedGmm` (`rime.grouped_gmm`), or `GroupedTgmm`
/// (`rime.grouped_tgmm`) launch (including split-K pairs) against `target`, returning the full
/// single launch or `SplitPair` so callers can both price and validate against `FormalKernelAbi`.
fn plan_gemm_launch_full(
    target: NvidiaTargetFacts,
    req: GemmPlanRequest,
    opts: GemmLaunchOptions,
    hooks: Hooks<'_>,
) -> Option<PlannedGemm> {
    if hooks.lies(opts.b_kn).is_err() {
        return None;
    }
    match req.kind {
        GemmKernelKind::GroupedGmm => {
            let gspec = GroupedGemmSpec {
                target_sm: target.target_sm, req, b_kn: opts.b_kn, b_parts: opts.b_parts,
                epilogue_scales: opts.epilogue_scales, input_tiled_scales: opts.input_tiled_scales,
                round_pre_act: opts.round_pre_act,
            };
            plan_grouped_gmm_called(
                gspec,
                target,
                GroupedCall {
                    hooks,
                    first: opts.first,
                    scatter: opts.scatter,
                    shared_matrix: opts.shared_matrix,
                    b_tiled_scales: false,
                    routed_prologue_a: opts.routed_prologue_a,
                    k_parted: false,
                },
            )
            .ok()
            .map(PlannedGemm::single)
        }
        GemmKernelKind::GroupedTgmm => {
            let gspec = GroupedGemmSpec {
                target_sm: target.target_sm, req, b_kn: opts.b_kn, b_parts: opts.b_parts,
                epilogue_scales: opts.epilogue_scales, input_tiled_scales: opts.input_tiled_scales,
                round_pre_act: opts.round_pre_act,
            };
            match plan_grouped_tgmm_pair(gspec, target, hooks) {
                Ok(Some(pair)) => Some(PlannedGemm::from_pair(pair)),
                Ok(None) => plan_grouped_tgmm_called(gspec, target, hooks).ok().map(PlannedGemm::single),
                Err(_) => None,
            }
        }
        GemmKernelKind::Dense => {
            let mut dense_spec = Stage4GemmSpec {
                target_sm: target.target_sm, req, b_kn: opts.b_kn, b_parts: opts.b_parts,
                epilogue_scales: opts.epilogue_scales, input_tiled_scales: opts.input_tiled_scales,
                round_pre_act: opts.round_pre_act,
            };
            match plan_stage4_gemm_pair_for(dense_spec, target, hooks, opts.deterministic) {
                Ok(Some(pair)) => Some(PlannedGemm::from_pair(pair)),
                Ok(None) => {
                    if opts.deterministic {
                        if dense_spec.req.requested_splits > 1 {
                            return None;
                        }
                        dense_spec.req.requested_splits = 1;
                    }
                    plan_stage4_gemm_hooked(dense_spec, target, hooks)
                        .ok()
                        .map(PlannedGemm::single)
                }
                Err(_) => None,
            }
        }
        _ => None,
    }
}

/// Plans a `Dense` (`rime.gemm`), `GroupedGmm` (`rime.grouped_gmm`), or `GroupedTgmm`
/// (`rime.grouped_tgmm`) launch (including split-K pairs) against `target`, returning
/// `(planned_kernel, pair_mode)` when admitted.
pub(crate) fn plan_gemm_launch(
    target: NvidiaTargetFacts,
    req: GemmPlanRequest,
    opts: GemmLaunchOptions,
    hooks: Hooks<'_>,
) -> Option<(PlannedGemmKernel, PairMode)> {
    plan_gemm_launch_full(target, req, opts, hooks).map(PlannedGemm::into_launch)
}

pub(crate) const fn wire_to_gemm_out_dtype(dt: Dtype) -> Option<GemmOutputDType> {
    match dt {
        Dtype::Bf16 => Some(GemmOutputDType::Bf16),
        Dtype::F16 => Some(GemmOutputDType::F16),
        Dtype::F32 => Some(GemmOutputDType::F32),
        Dtype::F8E4M3Fn => Some(GemmOutputDType::F8E4M3),
        _ => None,
    }
}

/// Whether `pro` is a no-op identity on a tensor already stored in `target_mma` (for example a
/// `bf16 -> f32 -> bf16` cast round-trip with no sides), so the GEMM should consume `pro.root_val`
/// directly over hardware TMA instead of emitting a software-staged prologue hook.
fn is_identity_prologue(pro: &PrologueCapture, target_mma: MmaDType) -> bool {
    if pro.root_stored != Stored::Elements(target_mma) || !pro.hook.sides.is_empty() {
        return false;
    }
    let Some(expected_hdt) = target_mma_to_hook_dtype(target_mma) else {
        return false;
    };
    pro.hook.program.is_lane_identity(expected_hdt)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{ReduceKind, ScalarConst, Shape};
    use rime_facts::TargetSm;

    #[test]
    fn lossless_cast_roundtrip_prologues_strip_without_disabling_tma() {
        let mut g = Graph::default();
        let (_, x) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [256, 4096])]);
        let (_, w) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [4096, 2048])]);
        let (xw_n, xw) = g.push_node(Op::Convert, vec![x[0]], vec![Shape::new(Dtype::F32, [256, 4096])]);
        let (ww_n, ww) = g.push_node(Op::Convert, vec![w[0]], vec![Shape::new(Dtype::F32, [4096, 2048])]);
        let (xn_n, xn) = g.push_node(Op::Convert, vec![xw[0]], vec![Shape::new(Dtype::Bf16, [256, 4096])]);
        let (wn_n, wn) = g.push_node(Op::Convert, vec![ww[0]], vec![Shape::new(Dtype::Bf16, [4096, 2048])]);
        let (dot_n, out) = g.push_node(
            Op::Dot(DotDims {
                lhs_batch: vec![],
                rhs_batch: vec![],
                lhs_contract: vec![1],
                rhs_contract: vec![0],
            }),
            vec![xn[0], wn[0]],
            vec![Shape::new(Dtype::F32, [256, 2048])],
        );
        g.outputs = vec![out[0]];
        let facts = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).expect("sm_103a facts");
        let plan = crate::rewrite_graph(&g, facts, &RewriteOptions::default());
        assert_eq!(plan.replacements.len(), 1);
        let rep = &plan.replacements[0];
        assert_eq!(rep.composite_name, "rime.gemm");
        assert_eq!(rep.operands[0].value, Some(x[0]));
        assert_eq!(rep.operands[1].value, Some(w[0]));
        assert!(!rep.attrs.iter().any(|(k, _)| k == "prologue_a" || k == "prologue_b"));
        for nid in [xw_n, ww_n, xn_n, wn_n, dot_n] {
            assert!(rep.replaced_nodes.contains(&nid));
        }
    }

    #[test]
    fn row_factorized_residual_and_single_group_tgmm_scale_cast_fuse() {
        // 1. Plain 2D `rime.gemm` `[2048, 2560]` reshaped to `[1, 2048, 2560]` and added to a
        // `[1, 2048, 2560]` residual fuses the residual add into `rime.gemm`'s epilogue.
        let mut g = Graph::default();
        let (_, a) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [2048, 9216])]);
        let (_, b) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [9216, 2560])]);
        let (_, res) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::Bf16, [1, 2048, 2560])]);
        let (gemm_n, gemm_out) = g.push_node(
            Op::Composite {
                name: "rime.gemm".into(),
                version: 1,
                attrs: vec![
                    ("b_layout".into(), AttrVal::Str("kn".into())),
                    ("epilogue".into(), AttrVal::Str("plain".into())),
                    ("output_dtype".into(), AttrVal::Str("bf16".into())),
                    ("persistent".into(), AttrVal::Bool(true)),
                ],
            },
            vec![a[0], b[0]],
            vec![Shape::new(Dtype::Bf16, [2048, 2560])],
        );
        let (rsh_n, rsh) = g.push_node(Op::Reshape, vec![gemm_out[0]], vec![Shape::new(Dtype::Bf16, [1, 2048, 2560])]);
        let (add_n, sum) = g.push_node(
            Op::Binary(BinaryOp::Add),
            vec![res[0], rsh[0]],
            vec![Shape::new(Dtype::Bf16, [1, 2048, 2560])],
        );
        g.outputs = vec![sum[0]];
        let b300 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).expect("sm_103a facts");
        let plan = crate::rewrite_graph(&g, b300, &RewriteOptions::default());
        assert_eq!(plan.replacements.len(), 1, "expected row-factorized residual add to fuse on sm_103a");
        let rep = &plan.replacements[0];
        assert_eq!(rep.composite_name, "rime.gemm");
        assert!(rep.attrs.iter().any(|(k, _)| k == "hook"), "expected hooked epilogue: {:?}", rep.attrs);
        for nid in [gemm_n, rsh_n, add_n] {
            assert!(rep.replaced_nodes.contains(&nid));
        }
        // Hopper compute-bound BF16 dense defers hooked fusion to keep cuBLASLt instead of Hopper WGMMA.
        let h100 = NvidiaTargetFacts::for_sm(TargetSm::Sm90a).expect("sm_90a facts");
        let h100_plan = crate::rewrite_graph(&g, h100, &RewriteOptions::default());
        assert!(h100_plan.replacements.is_empty(), "expected Hopper compute-bound BF16 dense residual add to stay on cuBLASLt");

        // 2. Single-group `rime.grouped_tgmm` `[2048, 248320]^T @ [2048, 2560] -> [1, 248320, 2560] f32`
        // followed by `reshape -> add(0.0) -> mul(broadcast(scalar)) -> convert(bf16)` fuses into
        // one hooked `rime.grouped_tgmm` writing `bf16` directly.
        let mut tg = Graph::default();
        let (_, dy) = tg.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [2048, 248320])]);
        let (_, h) = tg.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [2048, 2560])]);
        let (_, offs) = tg.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::S32, [2])]);
        let (_, inv) = tg.push_node(Op::Parameter(3), vec![], vec![Shape::new(Dtype::F32, [])]);
        let (tgmm_n, dw3) = tg.push_node(
            Op::Composite { name: "rime.grouped_tgmm".into(), version: 1, attrs: vec![] },
            vec![dy[0], h[0], offs[0]],
            vec![Shape::new(Dtype::F32, [1, 248320, 2560])],
        );
        let (dw2_n, dw2) = tg.push_node(Op::Reshape, vec![dw3[0]], vec![Shape::new(Dtype::F32, [248320, 2560])]);
        let (_, z0) = tg.push_node(
            Op::Constant(ScalarConst::F32(0.0f32.to_bits())),
            vec![],
            vec![Shape::new(Dtype::F32, [248320, 2560])],
        );
        let (zadd_n, zadd) = tg.push_node(
            Op::Binary(BinaryOp::Add),
            vec![z0[0], dw2[0]],
            vec![Shape::new(Dtype::F32, [248320, 2560])],
        );
        let (_, inv_b) = tg.push_node(
            Op::Broadcast { dims: vec![] },
            vec![inv[0]],
            vec![Shape::new(Dtype::F32, [248320, 2560])],
        );
        let (mul_n, scaled) = tg.push_node(
            Op::Binary(BinaryOp::Mul),
            vec![inv_b[0], zadd[0]],
            vec![Shape::new(Dtype::F32, [248320, 2560])],
        );
        let (cvt_n, narrow) = tg.push_node(Op::Convert, vec![scaled[0]], vec![Shape::new(Dtype::Bf16, [248320, 2560])]);
        tg.outputs = vec![narrow[0]];
        let tplan = crate::rewrite_graph(&tg, h100, &RewriteOptions::default());
        assert_eq!(tplan.replacements.len(), 1, "expected vocab TGMM scale+cast epilogue to fuse");
        let trep = &tplan.replacements[0];
        assert_eq!(trep.composite_name, "rime.grouped_tgmm");
        assert!(trep.attrs.iter().any(|(k, v)| k == "output_dtype" && *v == AttrVal::Str("bf16".into())));
        assert!(trep.attrs.iter().any(|(k, _)| k == "hook"));
        for nid in [tgmm_n, dw2_n, zadd_n, mul_n, cvt_n] {
            assert!(trep.replaced_nodes.contains(&nid));
        }

        // 3. Pure narrowing `rime.grouped_tgmm(f32) -> Convert(bf16)` drops the no-op identity
        //    `"hook"` attribute so Stage 4 narrows directly in `stmatrix` / `Finish`.
        let mut narrow_g = Graph::default();
        let (_, ndy) = narrow_g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [2048, 2048])]);
        let (_, nx) = narrow_g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [2048, 2048])]);
        let (_, noffs) = narrow_g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::S32, [2])]);
        let (ntgmm, ndw) = narrow_g.push_node(
            Op::Composite {
                name: "rime.grouped_tgmm".into(),
                version: 1,
                attrs: vec![("output_dtype".into(), AttrVal::Str("f32".into()))],
            },
            vec![ndy[0], nx[0], noffs[0]],
            vec![Shape::new(Dtype::F32, [1, 2048, 2048])],
        );
        let (ncvt, nout) = narrow_g.push_node(Op::Convert, vec![ndw[0]], vec![Shape::new(Dtype::Bf16, [1, 2048, 2048])]);
        narrow_g.outputs = vec![nout[0]];
        let nplan = crate::rewrite_graph(&narrow_g, h100, &RewriteOptions::default());
        assert_eq!(nplan.replacements.len(), 1, "expected pure narrowing TGMM cast to fuse");
        let nrep = &nplan.replacements[0];
        assert!(nrep.attrs.iter().any(|(k, v)| k == "output_dtype" && *v == AttrVal::Str("bf16".into())));
        assert!(
            !nrep.attrs.iter().any(|(k, _)| k == "hook"),
            "pure narrowing cast must elide redundant identity hook, got {:?}",
            nrep.attrs
        );
        assert!(nrep.replaced_nodes.contains(&ntgmm) && nrep.replaced_nodes.contains(&ncvt));

        // 4. Widening `rime.grouped_tgmm(bf16) -> Convert(f32)` feeding a fusible consumer
        //    (`Reduce` or scanned `dynamic-update-slice` update operand 1) is declined under CM02
        //    because the consumer absorbs the cast without doubling HBM traffic, whereas feeding
        //    the aliased DUS base (operand 0) or narrowing `f32 -> bf16` still fuses.
        for (bare_dt, cast_dt, consumer, expect_fused) in [
            (Dtype::Bf16, Dtype::F32, "reduce", false),
            (Dtype::Bf16, Dtype::F32, "dus_update", false),
            (Dtype::Bf16, Dtype::F32, "dus_base", true),
            (Dtype::F32, Dtype::Bf16, "reduce", true),
        ] {
            let mut cg = Graph::default();
            let (_, cdy) = cg.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [4096, 1024])]);
            let (_, cx) = cg.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [4096, 2816])]);
            let (_, coffs) = cg.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::S32, [2])]);
            let (_, cdw) = cg.push_node(
                Op::Composite {
                    name: "rime.grouped_tgmm".into(),
                    version: 1,
                    attrs: vec![("output_dtype".into(), AttrVal::Str(bare_dt.wire_tag().into()))],
                },
                vec![cdy[0], cx[0], coffs[0]],
                vec![Shape::new(bare_dt, [1, 1024, 2816])],
            );
            let (_, crsh) = cg.push_node(Op::Reshape, vec![cdw[0]], vec![Shape::new(bare_dt, [1024, 2816])]);
            let (_, ccast) = cg.push_node(Op::Convert, vec![crsh[0]], vec![Shape::new(cast_dt, [1024, 2816])]);
            let out = match consumer {
                "dus_update" => {
                    let (_, stack) = cg.push_node(Op::Parameter(3), vec![], vec![Shape::new(cast_dt, [24, 1024, 2816])]);
                    let (_, idx) = cg.push_node(Op::Parameter(4), vec![], vec![Shape::new(Dtype::S32, [])]);
                    let (_, zero) = cg.push_node(Op::Parameter(5), vec![], vec![Shape::new(Dtype::S32, [])]);
                    let (_, c3d) = cg.push_node(Op::Reshape, vec![ccast[0]], vec![Shape::new(cast_dt, [1, 1024, 2816])]);
                    let (_, cdus) = cg.push_node(
                        Op::Opaque { opcode: "dynamic-update-slice".into() },
                        vec![stack[0], c3d[0], idx[0], zero[0], zero[0]],
                        vec![Shape::new(cast_dt, [24, 1024, 2816])],
                    );
                    cdus[0]
                }
                "dus_base" => {
                    let (_, patch) = cg.push_node(Op::Parameter(3), vec![], vec![Shape::new(cast_dt, [16, 2816])]);
                    let (_, zero) = cg.push_node(Op::Parameter(4), vec![], vec![Shape::new(Dtype::S32, [])]);
                    let (_, cdus) = cg.push_node(
                        Op::Opaque { opcode: "dynamic-update-slice".into() },
                        vec![ccast[0], patch[0], zero[0], zero[0]],
                        vec![Shape::new(cast_dt, [1024, 2816])],
                    );
                    cdus[0]
                }
                _ => {
                    let (_, cred) = cg.push_node(
                        Op::Reduce { dims: vec![1], kind: ReduceKind::Sum },
                        vec![ccast[0]],
                        vec![Shape::new(cast_dt, [1024])],
                    );
                    cred[0]
                }
            };
            cg.outputs = vec![out];
            let cplan = crate::rewrite_graph(&cg, h100, &RewriteOptions::default());
            assert_eq!(
                !cplan.replacements.is_empty(),
                expect_fused,
                "bare={bare_dt:?} -> cast={cast_dt:?} consumer={consumer}: unexpected fusion decision {:?}",
                cplan.replacements
            );
        }
    }

    #[test]
    fn existing_grouped_gmm_preserves_routed_prologue_a_when_fusing_epilogue() {
        let b300 = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let mut hb = rime_ptx::codegen::hooks::Builder::new(1);
        let lx = hb.lane(0).unwrap();
        let ls = hb
            .side(
                rime_ptx::codegen::hooks::Dtype::F32,
                rime_ptx::codegen::hooks::Index::ROW,
            )
            .unwrap();
        let ly = hb.binary(rime_ptx::codegen::hooks::Binary::Mul, lx, ls).unwrap();
        hb.output(ly, rime_ptx::codegen::hooks::Dtype::Bf16).unwrap();
        let pro_a = hb.finish().unwrap().canonical();

        let mut g = Graph::default();
        let (_, a) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(Dtype::Bf16, [32, 128])]);
        let (_, w) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(Dtype::Bf16, [4, 128, 128])]);
        let (_, offs) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(Dtype::S32, [5])]);
        let (_, gath) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(Dtype::S32, [64])]);
        let (_, pro_sc) = g.push_node(Op::Parameter(4), vec![], vec![Shape::new(Dtype::F32, [64])]);
        let (_, bias) = g.push_node(Op::Parameter(5), vec![], vec![Shape::new(Dtype::Bf16, [64, 128])]);
        let (_, gmm) = g.push_node(
            Op::Composite {
                name: "rime.grouped_gmm".into(),
                version: 1,
                attrs: vec![
                    ("gather_mode".into(), AttrVal::Str("gathered_rows".into())),
                    ("prologue_a".into(), AttrVal::Str(pro_a)),
                    ("routed_prologue_a".into(), AttrVal::Bool(true)),
                ],
            },
            vec![a[0], w[0], offs[0], gath[0], pro_sc[0]],
            vec![Shape::new(Dtype::Bf16, [64, 128])],
        );
        let (_, add) = g.push_node(
            Op::Binary(BinaryOp::Add),
            vec![gmm[0], bias[0]],
            vec![Shape::new(Dtype::Bf16, [64, 128])],
        );
        g.outputs = vec![add[0]];

        let plan = crate::rewrite_graph(&g, b300, &RewriteOptions { use_cost_gate: false, ..RewriteOptions::default() });
        assert_eq!(plan.replacements.len(), 1, "expected epilogue fused onto routed_prologue_a grouped_gmm: {plan:?}");
        let rep = &plan.replacements[0];
        assert_eq!(rep.composite_name, "rime.grouped_gmm");
        assert!(
            rep.attrs.iter().any(|(k, v)| k == "routed_prologue_a" && *v == AttrVal::Bool(true)),
            "replacement must preserve routed_prologue_a=true: {:?}",
            rep.attrs
        );
        assert!(rep.attrs.iter().any(|(k, _)| k == "hook"), "replacement must attach epilogue hook: {:?}", rep.attrs);
        assert_eq!(rep.operands.len(), 6, "expected [A, W, offs, gath, ep_bias, pro_sc]");
    }
}
