//! Bounded little-endian binary wire codec and Stage 5 computation-rewrite bridge connecting
//! XLA:GPU's HLO pass (`rime_xla_rewrite_computation`) to the shared `rime-fusion` recognizer and
//! product/row hook fuser (`#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use rime_fusion::{AdmitOutcome, RewriteOptions};
use rime_fusion::ir::{
    AttrVal, BinaryOp, CompareOp, DotDims, Dtype as FusionDtype, GatherDims, Graph, Node, NodeId,
    Op, ReduceKind, Replacement, RewritePlan, ScalarConst, Shape, SlotShape, UnaryOp, ValueId,
};

use crate::XlaError;
use crate::plan::{
    PlanOutcome, driver_ptx_supports_target, plan_region_standalone_with_output_dims,
    plan_region_with_output_dims,
};
use crate::stage4_bridge::{device_facts, row_major_layout};
use crate::wire::{
    AttrValue, DeviceTarget, Dtype as WireDtype, RegionPlanRequest, RegionPlanResponse,
    TensorDesc, WireReader, WireWriter,
};

pub const MAGIC_GRAPH_REQ: &[u8; 4] = b"RXGW";
pub const MAGIC_GRAPH_RESP: &[u8; 4] = b"RXGR";

/// Stage 5 request: rewrite one XLA `HloComputation` serialized as a [`Graph`].
#[derive(Debug, Clone)]
pub struct GraphRewriteRequest {
    pub target: DeviceTarget,
    pub options: RewriteOptions,
    pub graph: Graph,
}

/// Stage 5 response: disjoint `rime.*` composite replacements for the computation.
#[derive(Debug, Clone)]
pub struct GraphRewriteResponse {
    pub plan: RewritePlan,
}

fn fusion_dtype_to_wire(dt: FusionDtype) -> Option<WireDtype> {
    match dt {
        FusionDtype::Bf16 => Some(WireDtype::Bf16),
        FusionDtype::F16 => Some(WireDtype::F16),
        FusionDtype::F32 => Some(WireDtype::F32),
        FusionDtype::F64 => Some(WireDtype::F64),
        FusionDtype::F8E4M3Fn => Some(WireDtype::F8E4M3Fn),
        FusionDtype::F8E5M2 => Some(WireDtype::F8E5M2),
        FusionDtype::S32 => Some(WireDtype::S32),
        FusionDtype::U32 => Some(WireDtype::U32),
        FusionDtype::S64 => Some(WireDtype::S64),
        FusionDtype::U64 => Some(WireDtype::U64),
        FusionDtype::Pred => Some(WireDtype::Pred),
        FusionDtype::U8 => Some(WireDtype::U8),
        FusionDtype::S8 => Some(WireDtype::S8),
        FusionDtype::F8E8M0Fnu => Some(WireDtype::F8E8M0Fnu),
    }
}

fn fusion_attr_to_wire(v: &AttrVal) -> AttrValue {
    match v {
        AttrVal::Bool(b) => AttrValue::Bool(*b),
        AttrVal::I64(i) => AttrValue::I64(*i),
        AttrVal::F64(f) => AttrValue::F64(*f),
        AttrVal::Str(s) => AttrValue::Str(s.clone()),
        AttrVal::I64List(xs) => AttrValue::I64List(xs.clone()),
    }
}

/// Selects whether [`rewrite_graph_unified`] plans candidates against XLA's reference policy
/// (Stage 5 `librime_xla.so`) or standalone native lowering (Stage 6 `rime-pjrt`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FusionMode {
    Xla,
    Standalone,
}

/// Returns the active native HiGHS MILP oracle (`rime_highs::HighsOracle::global()`) when compiled
/// with the `highs` feature outside Miri, or `None` (exact branch-and-bound fallback) otherwise.
pub fn default_milp_oracle() -> Option<&'static dyn rime_algebra::milp::MilpOracle> {
    #[cfg(all(feature = "highs", not(miri)))]
    {
        Some(rime_highs::HighsOracle::global())
    }
    #[cfg(not(all(feature = "highs", not(miri))))]
    {
        None
    }
}

/// Converts a candidate [`Replacement`] into a [`RegionPlanRequest`] and plans it through
/// [`plan_region_with_output_dims`] (Stage 5 `Xla`) or [`plan_region_standalone_with_output_dims`]
/// (Stage 6 `Standalone`) at those exact shapes, attributes, and hardware target, returning
/// `Ok(Some((plan, timing)))` iff accepted, `Ok(None)` iff declined (or unsupported dtype),
/// and propagating real planning or contract errors as `Err`.
pub fn plan_replacement_timing_for(
    target: DeviceTarget,
    rep: &Replacement,
    mode: FusionMode,
) -> Result<Option<(RegionPlanResponse, Option<rime_fusion::LaunchTiming>)>, XlaError> {
    let Some(request) = replacement_request(target, rep) else {
        return Ok(None);
    };
    let result = match mode {
        FusionMode::Standalone => plan_region_standalone_with_output_dims(&request)?,
        FusionMode::Xla => plan_region_with_output_dims(&request)?,
    };
    let timing = result.plan_timing()?;
    match result.outcome {
        PlanOutcome::Accepted(plan) => Ok(Some((plan, timing))),
        PlanOutcome::Declined(_) | PlanOutcome::Reference(_) => Ok(None),
    }
}

pub fn plan_replacement_detailed_for(
    target: DeviceTarget,
    rep: &Replacement,
    mode: FusionMode,
) -> Result<Option<(RegionPlanResponse, Option<f64>)>, XlaError> {
    Ok(plan_replacement_timing_for(target, rep, mode)?
        .map(|(plan, t)| (plan, t.map(rime_fusion::LaunchTiming::calibrated_seconds))))
}

pub fn plan_replacement_for(
    target: DeviceTarget,
    rep: &Replacement,
    mode: FusionMode,
) -> Result<Option<RegionPlanResponse>, XlaError> {
    Ok(plan_replacement_detailed_for(target, rep, mode)?.map(|(plan, _)| plan))
}

pub fn plan_replacement(target: DeviceTarget, rep: &Replacement) -> Result<Option<RegionPlanResponse>, XlaError> {
    plan_replacement_for(target, rep, FusionMode::Xla)
}

pub fn replacement_request(target: DeviceTarget, rep: &Replacement) -> Option<RegionPlanRequest> {
    let tensors = |slots: &[SlotShape]| {
        slots.iter().map(|s| Some(TensorDesc {
            dtype: fusion_dtype_to_wire(s.dtype)?,
            dims: s.composite_dims.clone(),
            minor_to_major: row_major_layout(s.composite_dims.len()),
        })).collect::<Option<Vec<_>>>()
    };
    let has_inplace_accumulator = rep.attrs.iter().any(|(k, v)| {
        matches!((k.as_str(), v), ("inplace", AttrVal::Bool(true)))
    });
    Some(RegionPlanRequest {
        target,
        composite_name: rep.composite_name.clone(),
        composite_version: 1,
        operands: tensors(&rep.operands)?,
        results: tensors(&rep.results)?,
        attrs: rep.attrs.iter().map(|(key, value)| (key.clone(), fusion_attr_to_wire(value))).collect(),
        has_inplace_accumulator,
    })
}

/// Returns whether [`plan_region`] accepts `rep` at its exact shapes, attributes, and `target`,
/// propagating real planning/contract errors instead of swallowing them.
pub fn replacement_is_admitted(target: DeviceTarget, rep: &Replacement) -> Result<bool, XlaError> {
    Ok(plan_replacement(target, rep)?.is_some())
}

/// Shared Stage 5 + Stage 6 unified fusion driver competing all `rime-fusion` template proposals
/// against optional `extra_candidates` (`RegionKind::TileLoop`) via one MILP oracle (defaulting
/// to [`default_milp_oracle`]), evaluating cheap `pre_check(rep)` before Stage 4 `admit_plan(rep)`.
#[allow(clippy::too_many_arguments)]
pub fn rewrite_graph_unified<E>(
    graph: &Graph,
    target: DeviceTarget,
    options: &RewriteOptions,
    oracle: Option<&dyn rime_algebra::milp::MilpOracle>,
    extra_candidates: &[rime_fusion::partition_milp::FusedRegionCandidate],
    pre_check: impl Fn(&Replacement) -> bool,
    admit_plan: impl Fn(&Replacement) -> Result<AdmitOutcome, E>,
    map_xla_err: impl Fn(XlaError) -> E,
) -> Result<rime_fusion::UnifiedRewritePlan, E> {
    graph.validate().map_err(|why| map_xla_err(XlaError::Wire(why)))?;
    // Unsupported CUDA SMs (e.g. sm_75, base sm_90) or drivers below a target's minimum PTX ISA
    // cleanly emit zero rewrites rather than turning plain XLA computations into errors.
    let Some(sm) = target.to_target_sm().filter(|sm| {
        driver_ptx_supports_target(*sm, target.driver_ptx_major, target.driver_ptx_minor)
    }) else {
        return Ok(rime_fusion::UnifiedRewritePlan::default());
    };
    let Ok(facts) = device_facts(sm, target.smem_per_block_optin, target.sm_count) else {
        return Ok(rime_fusion::UnifiedRewritePlan::default());
    };
    let failure: std::cell::RefCell<Option<E>> = std::cell::RefCell::new(None);
    let unified = rime_fusion::rewrite_graph_with_tile_loops_priced(
        graph,
        facts,
        options,
        oracle,
        extra_candidates,
        |rep| {
            if failure.borrow().is_some() || !pre_check(rep) {
                return AdmitOutcome::Reject;
            }
            match admit_plan(rep) {
                Ok(outcome) => outcome,
                Err(err) => {
                    *failure.borrow_mut() = Some(err);
                    AdmitOutcome::Reject
                }
            }
        },
        // Best-effort standalone baseline runtime quote for existing composites/dots in `graph`:
        // never poisons `failure` on legacy omitted attrs, and prices plain `rime.gemm` honestly
        // even when `FusionMode::Xla` defers plain dense GEMMs to `PlanOutcome::Reference`.
        |base_rep| {
            plan_replacement_timing_for(target, base_rep, FusionMode::Standalone)
                .ok()
                .flatten()
                .and_then(|(_, timing)| timing)
        },
    );
    if let Some(err) = failure.into_inner() {
        return Err(err);
    }
    Ok(unified)
}

fn rewrite_graph_admitted_mode(
    graph: &Graph,
    target: DeviceTarget,
    options: &RewriteOptions,
    mode: FusionMode,
    also: impl Fn(&Replacement, &RegionPlanResponse) -> bool,
) -> Result<RewritePlan, XlaError> {
    Ok(rewrite_graph_unified(
        graph,
        target,
        options,
        default_milp_oracle(),
        &[],
        |_| true,
        |rep| {
            Ok(match plan_replacement_timing_for(target, rep, mode)? {
                Some((plan, timing)) if also(rep, &plan) => AdmitOutcome::admitted_timing(timing),
                _ => AdmitOutcome::Reject,
            })
        },
        |err| err,
    )?
    .plan)
}

/// Runs `rime_fusion::rewrite_graph_with_admission` gated by BOTH [`plan_region`] AND a caller
/// predicate `also(rep, plan)`, leaving declined candidates' nodes unclaimed while surfacing any
/// real planning or contract error.
pub fn rewrite_graph_admitted_with(
    graph: &Graph,
    target: DeviceTarget,
    options: &RewriteOptions,
    also: impl Fn(&Replacement, &RegionPlanResponse) -> bool,
) -> Result<RewritePlan, XlaError> {
    rewrite_graph_admitted_mode(graph, target, options, FusionMode::Xla, also)
}

/// Standalone equivalent of [`rewrite_graph_admitted_with`] for `rime-pjrt`, using
/// [`plan_region_standalone`] so plain dense BF16 products still lower natively.
pub fn rewrite_graph_admitted_standalone_with(
    graph: &Graph,
    target: DeviceTarget,
    options: &RewriteOptions,
    also: impl Fn(&Replacement, &RegionPlanResponse) -> bool,
) -> Result<RewritePlan, XlaError> {
    rewrite_graph_admitted_mode(graph, target, options, FusionMode::Standalone, also)
}

/// Runs [`rewrite_graph_admitted_with`] accepting every [`plan_region`]-admitted composite.
pub fn rewrite_graph_admitted(
    graph: &Graph,
    target: DeviceTarget,
    options: &RewriteOptions,
) -> Result<RewritePlan, XlaError> {
    rewrite_graph_admitted_with(graph, target, options, |_, _| true)
}

/// Runs [`rewrite_graph_admitted`] on a validated [`GraphRewriteRequest`].
pub fn rewrite_computation(req: &GraphRewriteRequest) -> Result<GraphRewriteResponse, XlaError> {
    let plan = rewrite_graph_admitted(&req.graph, req.target, &req.options)?;
    Ok(GraphRewriteResponse { plan })
}

impl GraphRewriteRequest {
    pub fn encode(&self) -> Result<Vec<u8>, XlaError> {
        let mut w = WireWriter::new(MAGIC_GRAPH_REQ);
        w.write_device_target(self.target);
        let flags = u8::from(self.options.accurate)
            | (u8::from(self.options.fuse_products) << 1)
            | (u8::from(self.options.fuse_row_hooks) << 2)
            | (u8::from(self.options.recognize_patterns) << 3)
            | (u8::from(self.options.use_cost_gate) << 4)
            | (u8::from(self.options.deterministic) << 5);
        w.write_u8(flags);

        // Values
        w.write_u32(u32::try_from(self.graph.values.len()).map_err(|_| XlaError::Wire("too many values".into()))?);
        for sh in &self.graph.values {
            w.write_u8(encode_dtype(sh.dtype));
            w.write_u32(u32::try_from(sh.dims.len()).map_err(|_| XlaError::Wire("rank overflow".into()))?);
            for &d in &sh.dims {
                w.write_u64(d);
            }
        }

        // Nodes
        w.write_u32(u32::try_from(self.graph.nodes.len()).map_err(|_| XlaError::Wire("too many nodes".into()))?);
        for node in &self.graph.nodes {
            w.write_u32(node.id.0);
            encode_op(&mut w, &node.op)?;
            w.write_u32(u32::try_from(node.operands.len()).map_err(|_| XlaError::Wire("operand count overflow".into()))?);
            for &v in &node.operands {
                w.write_u32(v.0);
            }
            w.write_u32(u32::try_from(node.results.len()).map_err(|_| XlaError::Wire("result count overflow".into()))?);
            for &v in &node.results {
                w.write_u32(v.0);
            }
        }

        // Outputs
        w.write_u32(u32::try_from(self.graph.outputs.len()).map_err(|_| XlaError::Wire("output count overflow".into()))?);
        for &v in &self.graph.outputs {
            w.write_u32(v.0);
        }
        w.finish()
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, XlaError> {
        let mut r = WireReader::new(bytes, MAGIC_GRAPH_REQ)?;
        let target = r.read_device_target()?;
        let flags = r.read_u8()?;
        if flags & !0x3f != 0 {
            return Err(XlaError::Wire(format!("unknown RewriteOptions flags 0x{flags:02x}")));
        }
        let options = RewriteOptions {
            accurate: (flags & 0x01) != 0,
            fuse_products: (flags & 0x02) != 0,
            fuse_row_hooks: (flags & 0x04) != 0,
            recognize_patterns: (flags & 0x08) != 0,
            use_cost_gate: (flags & 0x10) != 0,
            deterministic: (flags & 0x20) != 0,
        };

        let val_count = r.read_remaining_bounded_count(5, "graph values")?;
        let mut values = Vec::with_capacity(val_count);
        for _ in 0..val_count {
            let dtype = decode_dtype(r.read_u8()?)?;
            let rank = r.read_remaining_bounded_count(8, "value rank")?;
            let mut dims = Vec::with_capacity(rank);
            for _ in 0..rank {
                dims.push(r.read_u64()?);
            }
            values.push(Shape { dtype, dims });
        }

        let node_count = r.read_remaining_bounded_count(13, "graph nodes")?;
        let mut nodes = Vec::with_capacity(node_count);
        for expected_idx in 0..node_count {
            let id = NodeId(r.read_u32()?);
            if id.0 as usize != expected_idx {
                return Err(XlaError::Wire(format!(
                    "node id {} must match sequential index {expected_idx}",
                    id.0
                )));
            }
            let op = decode_op(&mut r)?;
            let op_count = r.read_remaining_bounded_count(4, "node operands")?;
            let mut operands = Vec::with_capacity(op_count);
            for _ in 0..op_count {
                let vid = r.read_u32()?;
                if (vid as usize) >= values.len() {
                    return Err(XlaError::Wire(format!("operand ValueId {vid} out of range")));
                }
                operands.push(ValueId(vid));
            }
            let res_count = r.read_remaining_bounded_count(4, "node results")?;
            let mut results = Vec::with_capacity(res_count);
            for _ in 0..res_count {
                let vid = r.read_u32()?;
                if (vid as usize) >= values.len() {
                    return Err(XlaError::Wire(format!("result ValueId {vid} out of range")));
                }
                results.push(ValueId(vid));
            }
            nodes.push(Node { id, op, operands, results });
        }

        let out_count = r.read_remaining_bounded_count(4, "graph outputs")?;
        let mut outputs = Vec::with_capacity(out_count);
        for _ in 0..out_count {
            let vid = r.read_u32()?;
            if (vid as usize) >= values.len() {
                return Err(XlaError::Wire(format!("output ValueId {vid} out of range")));
            }
            outputs.push(ValueId(vid));
        }
        r.finish()?;
        let graph = Graph { values, nodes, outputs };
        graph.validate().map_err(XlaError::Wire)?;
        Ok(Self { target, options, graph })
    }
}

impl GraphRewriteResponse {
    pub fn encode(&self) -> Result<Vec<u8>, XlaError> {
        let mut w = WireWriter::new(MAGIC_GRAPH_RESP);
        w.write_u32(
            u32::try_from(self.plan.replacements.len())
                .map_err(|_| XlaError::Wire("too many replacements".into()))?,
        );
        for rep in &self.plan.replacements {
            w.write_u32(rep.anchor.0);
            w.write_u32(u32::try_from(rep.replaced_nodes.len()).map_err(|_| XlaError::Wire("too many replaced nodes".into()))?);
            for &nid in &rep.replaced_nodes {
                w.write_u32(nid.0);
            }
            w.write_str(&rep.composite_name)?;
            encode_attrs(&mut w, &rep.attrs)?;
            encode_slots(&mut w, &rep.operands)?;
            encode_slots(&mut w, &rep.results)?;
            w.write_f64(rep.estimated_saved_seconds);
            w.write_f64(rep.model_flops);
            w.write_f64(rep.hardware_flops);
        }
        w.finish()
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, XlaError> {
        let mut r = WireReader::new(bytes, MAGIC_GRAPH_RESP)?;
        let count = r.read_remaining_bounded_count(24, "replacements")?;
        let mut replacements = Vec::with_capacity(count);
        for _ in 0..count {
            let anchor = NodeId(r.read_u32()?);
            let rep_n = r.read_remaining_bounded_count(4, "replaced_nodes")?;
            let mut replaced_nodes = Vec::with_capacity(rep_n);
            for _ in 0..rep_n {
                replaced_nodes.push(NodeId(r.read_u32()?));
            }
            let composite_name = r.read_str("composite_name")?;
            let attrs = decode_attrs(&mut r)?;
            let operands = decode_slots(&mut r)?;
            let results = decode_slots(&mut r)?;
            let estimated_saved_seconds = r.read_f64()?;
            let model_flops = r.read_f64()?;
            let hardware_flops = r.read_f64()?;
            replacements.push(Replacement {
                anchor,
                replaced_nodes,
                composite_name,
                attrs,
                operands,
                results,
                estimated_saved_seconds,
                model_flops,
                hardware_flops,
            });
        }
        r.finish()?;
        Ok(Self { plan: RewritePlan { replacements } })
    }
}

fn encode_slots(w: &mut WireWriter, slots: &[SlotShape]) -> Result<(), XlaError> {
    w.write_u32(u32::try_from(slots.len()).map_err(|_| XlaError::Wire("slot count overflow".into()))?);
    for s in slots {
        match s.value {
            Some(v) => {
                w.write_bool(true);
                w.write_u32(v.0);
            }
            None => w.write_bool(false),
        }
        w.write_u8(encode_dtype(s.dtype));
        w.write_u32(u32::try_from(s.composite_dims.len()).map_err(|_| XlaError::Wire("slot rank overflow".into()))?);
        for &d in &s.composite_dims {
            w.write_u64(d);
        }
    }
    Ok(())
}

fn decode_slots(r: &mut WireReader<'_>) -> Result<Vec<SlotShape>, XlaError> {
    let n = r.read_remaining_bounded_count(6, "slots")?;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let value = if r.read_bool()? { Some(ValueId(r.read_u32()?)) } else { None };
        let dtype = decode_dtype(r.read_u8()?)?;
        let rank = r.read_remaining_bounded_count(8, "slot rank")?;
        let mut composite_dims = Vec::with_capacity(rank);
        for _ in 0..rank {
            composite_dims.push(r.read_u64()?);
        }
        out.push(SlotShape { value, dtype, composite_dims });
    }
    Ok(out)
}

fn encode_attrs(w: &mut WireWriter, attrs: &[(String, AttrVal)]) -> Result<(), XlaError> {
    w.write_u32(u32::try_from(attrs.len()).map_err(|_| XlaError::Wire("attr count overflow".into()))?);
    for (k, v) in attrs {
        w.write_str(k)?;
        match v {
            AttrVal::Bool(b) => {
                w.write_u8(0);
                w.write_bool(*b);
            }
            AttrVal::I64(i) => {
                w.write_u8(1);
                w.write_i64(*i);
            }
            AttrVal::F64(f) => {
                w.write_u8(2);
                w.write_f64(*f);
            }
            AttrVal::Str(s) => {
                w.write_u8(3);
                w.write_str(s)?;
            }
            AttrVal::I64List(xs) => {
                w.write_u8(4);
                w.write_u32(u32::try_from(xs.len()).map_err(|_| XlaError::Wire("attr list overflow".into()))?);
                for &x in xs {
                    w.write_i64(x);
                }
            }
        }
    }
    Ok(())
}

fn decode_attrs(r: &mut WireReader<'_>) -> Result<Vec<(String, AttrVal)>, XlaError> {
    let n = r.read_remaining_bounded_count(6, "attrs")?;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let k = r.read_str("attr key")?;
        let v = match r.read_u8()? {
            0 => AttrVal::Bool(r.read_bool()?),
            1 => AttrVal::I64(r.read_i64()?),
            2 => AttrVal::F64(r.read_f64()?),
            3 => AttrVal::Str(r.read_str("attr str")?),
            4 => {
                let len = r.read_remaining_bounded_count(8, "attr i64 list")?;
                let mut xs = Vec::with_capacity(len);
                for _ in 0..len {
                    xs.push(r.read_i64()?);
                }
                AttrVal::I64List(xs)
            }
            tag => return Err(XlaError::Wire(format!("unknown attr tag {tag}"))),
        };
        out.push((k, v));
    }
    Ok(out)
}

const fn encode_dtype(dt: FusionDtype) -> u8 {
    match dt {
        FusionDtype::Bf16 => 1,
        FusionDtype::F16 => 2,
        FusionDtype::F32 => 3,
        FusionDtype::F64 => 4,
        FusionDtype::F8E4M3Fn => 5,
        FusionDtype::F8E5M2 => 6,
        FusionDtype::S32 => 7,
        FusionDtype::U32 => 8,
        FusionDtype::S64 => 9,
        FusionDtype::U64 => 10,
        FusionDtype::Pred => 11,
        FusionDtype::U8 => 12,
        FusionDtype::S8 => 13,
        FusionDtype::F8E8M0Fnu => 14,
    }
}

fn decode_dtype(tag: u8) -> Result<FusionDtype, XlaError> {
    Ok(match tag {
        1 => FusionDtype::Bf16,
        2 => FusionDtype::F16,
        3 => FusionDtype::F32,
        4 => FusionDtype::F64,
        5 => FusionDtype::F8E4M3Fn,
        6 => FusionDtype::F8E5M2,
        7 => FusionDtype::S32,
        8 => FusionDtype::U32,
        9 => FusionDtype::S64,
        10 => FusionDtype::U64,
        11 => FusionDtype::Pred,
        12 => FusionDtype::U8,
        13 => FusionDtype::S8,
        14 => FusionDtype::F8E8M0Fnu,
        _ => return Err(XlaError::Wire(format!("unknown fusion Dtype tag {tag}"))),
    })
}

fn encode_usize_vec(w: &mut WireWriter, xs: &[usize]) -> Result<(), XlaError> {
    w.write_u32(u32::try_from(xs.len()).map_err(|_| XlaError::Wire("axis list overflow".into()))?);
    for &x in xs {
        w.write_u32(u32::try_from(x).map_err(|_| XlaError::Wire("axis overflow".into()))?);
    }
    Ok(())
}

fn decode_usize_vec(r: &mut WireReader<'_>, label: &'static str) -> Result<Vec<usize>, XlaError> {
    let n = r.read_remaining_bounded_count(4, label)?;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push(r.read_u32()? as usize);
    }
    Ok(out)
}

fn encode_op(w: &mut WireWriter, op: &Op) -> Result<(), XlaError> {
    match op {
        Op::Parameter(idx) => {
            w.write_u8(1);
            w.write_u32(*idx);
        }
        Op::Constant(c) => {
            w.write_u8(2);
            match *c {
                ScalarConst::F32(b) => {
                    w.write_u8(1);
                    w.write_u32(b);
                }
                ScalarConst::F64(b) => {
                    w.write_u8(2);
                    w.write_u64(b);
                }
                ScalarConst::I64(v) => {
                    w.write_u8(3);
                    w.write_i64(v);
                }
                ScalarConst::U32(v) => {
                    w.write_u8(4);
                    w.write_u32(v);
                }
                ScalarConst::Bool(b) => {
                    w.write_u8(5);
                    w.write_bool(b);
                }
            }
        }
        Op::Unary(u) => {
            w.write_u8(3);
            w.write_u8(*u as u8);
        }
        Op::Binary(b) => {
            w.write_u8(4);
            w.write_u8(*b as u8);
        }
        Op::Compare(c) => {
            w.write_u8(5);
            w.write_u8(*c as u8);
        }
        Op::Select => w.write_u8(6),
        Op::Clamp => w.write_u8(7),
        Op::Convert => w.write_u8(8),
        Op::Bitcast => w.write_u8(9),
        Op::Broadcast { dims } => {
            w.write_u8(10);
            encode_usize_vec(w, dims)?;
        }
        Op::Reshape => w.write_u8(11),
        Op::Transpose { perm } => {
            w.write_u8(12);
            encode_usize_vec(w, perm)?;
        }
        Op::Slice { starts, limits, strides } => {
            w.write_u8(13);
            if starts.len() != limits.len() || starts.len() != strides.len() {
                return Err(XlaError::Wire("slice bounds length mismatch".into()));
            }
            w.write_u32(u32::try_from(starts.len()).map_err(|_| XlaError::Wire("slice rank overflow".into()))?);
            for i in 0..starts.len() {
                w.write_u64(starts[i]);
                w.write_u64(limits[i]);
                w.write_u64(strides[i]);
            }
        }
        Op::Concatenate { dim } => {
            w.write_u8(14);
            w.write_u32(u32::try_from(*dim).map_err(|_| XlaError::Wire("concat dim overflow".into()))?);
        }
        Op::Dot(d) => {
            w.write_u8(15);
            encode_usize_vec(w, &d.lhs_batch)?;
            encode_usize_vec(w, &d.rhs_batch)?;
            encode_usize_vec(w, &d.lhs_contract)?;
            encode_usize_vec(w, &d.rhs_contract)?;
        }
        Op::Reduce { dims, kind } => {
            w.write_u8(16);
            encode_usize_vec(w, dims)?;
            w.write_u8(*kind as u8);
        }
        Op::Composite { name, version, attrs } => {
            w.write_u8(17);
            w.write_str(name)?;
            w.write_u32(*version);
            encode_attrs(w, attrs)?;
        }
        Op::Opaque { opcode } => {
            w.write_u8(18);
            w.write_str(opcode)?;
        }
        Op::Iota { dim } => {
            w.write_u8(19);
            w.write_u32(u32::try_from(*dim).map_err(|_| XlaError::Wire("iota dim overflow".into()))?);
        }
        Op::Gather(g) => {
            w.write_u8(20);
            encode_usize_vec(w, &g.offset_dims)?;
            encode_usize_vec(w, &g.collapsed_slice_dims)?;
            encode_usize_vec(w, &g.start_index_map)?;
            w.write_u32(
                u32::try_from(g.index_vector_dim)
                    .map_err(|_| XlaError::Wire("gather index_vector_dim overflow".into()))?,
            );
            w.write_u32(
                u32::try_from(g.slice_sizes.len())
                    .map_err(|_| XlaError::Wire("gather slice_sizes overflow".into()))?,
            );
            for &s in &g.slice_sizes {
                w.write_u64(s);
            }
        }
    }
    Ok(())
}

fn decode_op(r: &mut WireReader<'_>) -> Result<Op, XlaError> {
    Ok(match r.read_u8()? {
        1 => Op::Parameter(r.read_u32()?),
        2 => {
            let c = match r.read_u8()? {
                1 => ScalarConst::F32(r.read_u32()?),
                2 => ScalarConst::F64(r.read_u64()?),
                3 => ScalarConst::I64(r.read_i64()?),
                4 => ScalarConst::U32(r.read_u32()?),
                5 => ScalarConst::Bool(r.read_bool()?),
                tag => return Err(XlaError::Wire(format!("unknown ScalarConst tag {tag}"))),
            };
            Op::Constant(c)
        }
        3 => Op::Unary(decode_unary(r.read_u8()?)?),
        4 => Op::Binary(decode_binary(r.read_u8()?)?),
        5 => Op::Compare(decode_compare(r.read_u8()?)?),
        6 => Op::Select,
        7 => Op::Clamp,
        8 => Op::Convert,
        9 => Op::Bitcast,
        10 => Op::Broadcast { dims: decode_usize_vec(r, "broadcast dims")? },
        11 => Op::Reshape,
        12 => Op::Transpose { perm: decode_usize_vec(r, "transpose perm")? },
        13 => {
            let rank = r.read_remaining_bounded_count(24, "slice rank")?;
            let (mut starts, mut limits, mut strides) =
                (Vec::with_capacity(rank), Vec::with_capacity(rank), Vec::with_capacity(rank));
            for _ in 0..rank {
                starts.push(r.read_u64()?);
                limits.push(r.read_u64()?);
                strides.push(r.read_u64()?);
            }
            Op::Slice { starts, limits, strides }
        }
        14 => Op::Concatenate { dim: r.read_u32()? as usize },
        15 => Op::Dot(DotDims {
            lhs_batch: decode_usize_vec(r, "lhs_batch")?,
            rhs_batch: decode_usize_vec(r, "rhs_batch")?,
            lhs_contract: decode_usize_vec(r, "lhs_contract")?,
            rhs_contract: decode_usize_vec(r, "rhs_contract")?,
        }),
        16 => {
            let dims = decode_usize_vec(r, "reduce dims")?;
            let kind = decode_reduce_kind(r.read_u8()?)?;
            Op::Reduce { dims, kind }
        }
        17 => {
            let name = r.read_str("composite name")?;
            let version = r.read_u32()?;
            let attrs = decode_attrs(r)?;
            Op::Composite { name, version, attrs }
        }
        18 => Op::Opaque { opcode: r.read_str("opaque opcode")? },
        19 => Op::Iota { dim: r.read_u32()? as usize },
        20 => {
            let offset_dims = decode_usize_vec(r, "gather offset_dims")?;
            let collapsed_slice_dims = decode_usize_vec(r, "gather collapsed_slice_dims")?;
            let start_index_map = decode_usize_vec(r, "gather start_index_map")?;
            let index_vector_dim = r.read_u32()? as usize;
            let slice_rank = r.read_remaining_bounded_count(8, "gather slice_sizes")?;
            let mut slice_sizes = Vec::with_capacity(slice_rank);
            for _ in 0..slice_rank {
                slice_sizes.push(r.read_u64()?);
            }
            Op::Gather(GatherDims {
                offset_dims,
                collapsed_slice_dims,
                start_index_map,
                index_vector_dim,
                slice_sizes,
            })
        }
        tag => return Err(XlaError::Wire(format!("unknown Op tag {tag}"))),
    })
}

fn decode_unary(tag: u8) -> Result<UnaryOp, XlaError> {
    const ALL: [UnaryOp; 19] = [
        UnaryOp::Neg,
        UnaryOp::Abs,
        UnaryOp::Exp,
        UnaryOp::Exp2,
        UnaryOp::Log,
        UnaryOp::Log2,
        UnaryOp::Sqrt,
        UnaryOp::Rsqrt,
        UnaryOp::Recip,
        UnaryOp::Tanh,
        UnaryOp::Sigmoid,
        UnaryOp::Silu,
        UnaryOp::GeluTanh,
        UnaryOp::Erf,
        UnaryOp::Floor,
        UnaryOp::Ceil,
        UnaryOp::RoundEven,
        UnaryOp::Trunc,
        UnaryOp::Not,
    ];
    ALL.get(tag as usize)
        .copied()
        .ok_or_else(|| XlaError::Wire(format!("unknown UnaryOp tag {tag}")))
}

fn decode_binary(tag: u8) -> Result<BinaryOp, XlaError> {
    const ALL: [BinaryOp; 11] = [
        BinaryOp::Add,
        BinaryOp::Sub,
        BinaryOp::Mul,
        BinaryOp::Div,
        BinaryOp::Max,
        BinaryOp::Min,
        BinaryOp::And,
        BinaryOp::Or,
        BinaryOp::Xor,
        BinaryOp::Shl,
        BinaryOp::Shr,
    ];
    ALL.get(tag as usize)
        .copied()
        .ok_or_else(|| XlaError::Wire(format!("unknown BinaryOp tag {tag}")))
}

fn decode_compare(tag: u8) -> Result<CompareOp, XlaError> {
    const ALL: [CompareOp; 6] = [
        CompareOp::Lt,
        CompareOp::Le,
        CompareOp::Gt,
        CompareOp::Ge,
        CompareOp::Eq,
        CompareOp::Ne,
    ];
    ALL.get(tag as usize)
        .copied()
        .ok_or_else(|| XlaError::Wire(format!("unknown CompareOp tag {tag}")))
}

fn decode_reduce_kind(tag: u8) -> Result<ReduceKind, XlaError> {
    const ALL: [ReduceKind; 5] = [
        ReduceKind::Sum,
        ReduceKind::Max,
        ReduceKind::Min,
        ReduceKind::Prod,
        ReduceKind::Other,
    ];
    ALL.get(tag as usize)
        .copied()
        .ok_or_else(|| XlaError::Wire(format!("unknown ReduceKind tag {tag}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(not(miri))]
    use crate::compile::compile_kernel;
    use crate::plan::plan_region;
    use crate::wire::{ArchSuffix, OutputAlias};
    #[cfg(not(miri))]
    use crate::wire::CompileKernelRequest;

    fn sm103_target() -> DeviceTarget {
        DeviceTarget {
            sm_major: 10,
            sm_minor: 3,
            arch_suffix: ArchSuffix::Accelerated,
            sm_count: 148,
            clock_mhz: 2032,
            smem_per_block_optin: 227 * 1024,
            l2_bytes: 128 * 1024 * 1024,
            driver_ptx_major: 9,
            driver_ptx_minor: 0,
        }
    }

    fn sm90_target() -> DeviceTarget {
        DeviceTarget {
            sm_major: 9,
            sm_minor: 0,
            arch_suffix: ArchSuffix::Accelerated,
            sm_count: 132,
            clock_mhz: 1980,
            smem_per_block_optin: 227 * 1024,
            l2_bytes: 50 * 1024 * 1024,
            driver_ptx_major: 9,
            driver_ptx_minor: 0,
        }
    }

    fn a100_target() -> DeviceTarget {
        DeviceTarget {
            sm_major: 8,
            sm_minor: 0,
            arch_suffix: ArchSuffix::Base,
            sm_count: 108,
            smem_per_block_optin: 163 * 1024,
            l2_bytes: 40 * 1024 * 1024,
            clock_mhz: 1410,
            driver_ptx_major: 8,
            driver_ptx_minor: 7,
        }
    }

    #[cfg(not(miri))]
    fn compile_admitted(
        dev: DeviceTarget,
        rep: &rime_fusion::ir::Replacement,
    ) -> (RegionPlanRequest, crate::wire::RegionPlanResponse, crate::wire::CompileKernelResponse) {
        let plan_req = replacement_request(dev, rep).unwrap();
        let planned = plan_replacement_for(dev, rep, FusionMode::Xla).unwrap().unwrap();
        let compiled = compile_kernel(&CompileKernelRequest {
            target: dev,
            backend_config: planned.backend_config.clone(),
            operands: plan_req.operands.clone(),
            results: plan_req.results.clone(),
            output_aliases: planned.output_aliases.clone(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .expect("admitted replacement must compile");
        (plan_req, planned, compiled)
    }

    /// XLA rewrites the very product its post-fusion planner admits.
    /// A reference choice cannot hide an unsupported contract.
    fn check_product_selection(target: DeviceTarget, native: &Replacement, xla: &RewritePlan) {
        let request = replacement_request(target, native).unwrap();
        let products: Vec<_> = xla.replacements.iter()
            .filter(|r| r.composite_name == native.composite_name)
            .collect();
        match plan_region(&request).unwrap() {
            PlanOutcome::Reference(_) => assert!(products.is_empty()),
            PlanOutcome::Declined(why) => panic!("valid product declined: {why}"),
            PlanOutcome::Accepted(accepted) => {
                assert_eq!(products.len(), 1);
                assert_eq!(accepted, plan_replacement(target, products[0]).unwrap().unwrap());
            }
        }
    }

    #[test]
    fn wire_roundtrip_and_ssa_validation() {
        let target = sm103_target();
        let mut g = Graph::default();
        let (_, a) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [16, 32])]);
        let (_, idx) = g.push_node(Op::Iota { dim: 0 }, vec![], vec![Shape::new(FusionDtype::S32, [16])]);
        let (_, neg) = g.push_node(Op::Unary(UnaryOp::Neg), vec![a[0]], vec![Shape::new(FusionDtype::Bf16, [16, 32])]);
        g.outputs = vec![neg[0], idx[0]];

        let req = GraphRewriteRequest { target, options: RewriteOptions::default(), graph: g };
        let req_bytes = req.encode().expect("encode RXGW");
        let req_rt = GraphRewriteRequest::decode(&req_bytes).expect("decode RXGW");
        assert_eq!(req_rt.graph.nodes.len(), 3);
        assert_eq!(req_rt.graph.outputs.len(), 2);

        let resp = GraphRewriteResponse {
            plan: RewritePlan {
                replacements: vec![Replacement {
                    anchor: NodeId(2),
                    replaced_nodes: vec![NodeId(2)],
                    composite_name: "rime.gemm".into(),
                    attrs: Vec::new(),
                    operands: vec![SlotShape::bound(a[0], FusionDtype::Bf16, vec![16, 32])],
                    results: vec![SlotShape::bound(neg[0], FusionDtype::Bf16, vec![16, 32])],
                    estimated_saved_seconds: 1.5e-5,
                    model_flops: 65536.0,
                    hardware_flops: 65536.0,
                }],
            },
        };
        let resp_bytes = resp.encode().expect("encode RXGR");
        let resp_rt = GraphRewriteResponse::decode(&resp_bytes).expect("decode RXGR");
        assert_eq!(resp_rt.plan.replacements.len(), 1);
        assert_eq!(resp_rt.plan.replacements[0].model_flops, 65536.0);
        assert_eq!(resp_rt.plan.replacements[0].hardware_flops, 65536.0);

        // Verify dot FLOP computation on a real Stage 5 GEMM graph.
        let mut g_dot = Graph::default();
        let (_, ga) = g_dot.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [128, 256])]);
        let (_, gb) = g_dot.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::Bf16, [256, 512])]);
        let (dot_id, gd) = g_dot.push_node(
            Op::Dot(DotDims {
                lhs_batch: vec![],
                rhs_batch: vec![],
                lhs_contract: vec![1],
                rhs_contract: vec![0],
            }),
            vec![ga[0], gb[0]],
            vec![Shape::new(FusionDtype::Bf16, [128, 512])],
        );
        g_dot.outputs = vec![gd[0]];
        assert_eq!(g_dot.replaced_dot_flops(&[dot_id]), 2.0 * 128.0 * 256.0 * 512.0);
        let plan_dot_xla = rewrite_graph_admitted(&g_dot, target, &RewriteOptions::default()).expect("rewrite dot xla");
        let plan_dot = rewrite_graph_admitted_standalone_with(&g_dot, target, &RewriteOptions::default(), |_, _| true)
            .expect("rewrite dot standalone");
        assert_eq!(plan_dot.replacements.len(), 1);
        check_product_selection(target, &plan_dot.replacements[0], &plan_dot_xla);
        assert_eq!(plan_dot.replacements[0].model_flops, 2.0 * 128.0 * 256.0 * 512.0);
        assert_eq!(plan_dot.replacements[0].hardware_flops, 2.0 * 128.0 * 256.0 * 512.0);

        let mut bad_g = Graph::default();
        let (_, p) = bad_g.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::F32, [4])]);
        bad_g.nodes.push(Node {
            id: NodeId(1),
            op: Op::Convert,
            operands: vec![ValueId(1)],
            results: vec![ValueId(1)],
        });
        bad_g.values.push(Shape::new(FusionDtype::F32, [4]));
        bad_g.outputs = vec![p[0]];
        let bad_bytes = GraphRewriteRequest {
            target,
            options: RewriteOptions::default(),
            graph: bad_g,
        }
        .encode()
        .expect("encode cyclic RXGW");
        assert!(GraphRewriteRequest::decode(&bad_bytes).is_err());

        // Unsupported SM (sm_75) and below-minimum driver PTX ceiling (sm_103a with PTX 8.4)
        // must cleanly return an empty RewritePlan (zero rewrites, no error).
        let sm75 = DeviceTarget { sm_major: 7, sm_minor: 5, arch_suffix: ArchSuffix::Base, ..target };
        let old_drv = DeviceTarget { driver_ptx_major: 8, driver_ptx_minor: 4, ..target };
        for unavailable in [sm75, old_drv] {
            let resp = rewrite_computation(&GraphRewriteRequest {
                target: unavailable,
                options: RewriteOptions::default(),
                graph: req_rt.graph.clone(),
            })
            .expect("unavailable target cleanly returns empty plan");
            assert!(resp.plan.replacements.is_empty());
        }
    }

    #[cfg(not(miri))]
    #[test]
    fn wire_roundtrip_and_end_to_end_plan_plus_compile_to_ptx() {
        // Build a graph with a StatsOnly-RMSNorm-prologued + bias-SiLU-epilogued GEMM and a packed SwiGLU.
        let mut g = Graph::default();
        let (_, stream) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [2, 64, 256])]);
        let (_, inv) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::F32, [2, 64, 4])]);
        let (_, w_gemm) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::Bf16, [256, 512])]);
        let (_, bias) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(FusionDtype::Bf16, [512])]);

        let (_, s32) = g.push_node(Op::Convert, vec![stream[0]], vec![Shape::new(FusionDtype::F32, [2, 64, 256])]);
        let (_, scaled) = g.push_node(
            Op::Binary(BinaryOp::Mul),
            vec![s32[0], inv[0]],
            vec![Shape::new(FusionDtype::F32, [2, 64, 256])],
        );
        let (_, a_bf16) = g.push_node(Op::Convert, vec![scaled[0]], vec![Shape::new(FusionDtype::Bf16, [2, 64, 256])]);
        let (_, dot) = g.push_node(
            Op::Dot(DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![2], rhs_contract: vec![0] }),
            vec![a_bf16[0], w_gemm[0]],
            vec![Shape::new(FusionDtype::F32, [2, 64, 512])],
        );
        let (_, bias_b) = g.push_node(Op::Broadcast { dims: vec![2] }, vec![bias[0]], vec![Shape::new(FusionDtype::Bf16, [2, 64, 512])]);
        let (_, biased) = g.push_node(Op::Binary(BinaryOp::Add), vec![dot[0], bias_b[0]], vec![Shape::new(FusionDtype::F32, [2, 64, 512])]);
        let (_, act) = g.push_node(Op::Unary(UnaryOp::Silu), vec![biased[0]], vec![Shape::new(FusionDtype::F32, [2, 64, 512])]);
        let (_, y) = g.push_node(Op::Convert, vec![act[0]], vec![Shape::new(FusionDtype::Bf16, [2, 64, 512])]);

        // Also include a plain HLO LayerNorm and packed SwiGLU in the same computation!
        let (_, ln_x) = g.push_node(Op::Parameter(4), vec![], vec![Shape::new(FusionDtype::Bf16, [64, 256])]);
        let (_, ln_w) = g.push_node(Op::Parameter(5), vec![], vec![Shape::new(FusionDtype::Bf16, [256])]);
        let (_, ln_b) = g.push_node(Op::Parameter(6), vec![], vec![Shape::new(FusionDtype::Bf16, [256])]);
        let (_, x32) = g.push_node(Op::Convert, vec![ln_x[0]], vec![Shape::new(FusionDtype::F32, [64, 256])]);
        let (_, sx) = g.push_node(Op::Reduce { dims: vec![1], kind: ReduceKind::Sum }, vec![x32[0]], vec![Shape::new(FusionDtype::F32, [64])]);
        let (_, c256) = g.push_node(Op::Constant(ScalarConst::from_f32(256.0)), vec![], vec![Shape::new(FusionDtype::F32, [])]);
        let (_, mu) = g.push_node(Op::Binary(BinaryOp::Div), vec![sx[0], c256[0]], vec![Shape::new(FusionDtype::F32, [64])]);
        let (_, mub) = g.push_node(Op::Broadcast { dims: vec![0] }, vec![mu[0]], vec![Shape::new(FusionDtype::F32, [64, 256])]);
        let (_, diff) = g.push_node(Op::Binary(BinaryOp::Sub), vec![x32[0], mub[0]], vec![Shape::new(FusionDtype::F32, [64, 256])]);
        let (_, sq) = g.push_node(Op::Binary(BinaryOp::Mul), vec![diff[0], diff[0]], vec![Shape::new(FusionDtype::F32, [64, 256])]);
        let (_, ssq) = g.push_node(Op::Reduce { dims: vec![1], kind: ReduceKind::Sum }, vec![sq[0]], vec![Shape::new(FusionDtype::F32, [64])]);
        let (_, var) = g.push_node(Op::Binary(BinaryOp::Div), vec![ssq[0], c256[0]], vec![Shape::new(FusionDtype::F32, [64])]);
        let (_, ceps) = g.push_node(Op::Constant(ScalarConst::from_f32(1e-5)), vec![], vec![Shape::new(FusionDtype::F32, [])]);
        let (_, ve) = g.push_node(Op::Binary(BinaryOp::Add), vec![var[0], ceps[0]], vec![Shape::new(FusionDtype::F32, [64])]);
        let (_, inv_v) = g.push_node(Op::Unary(UnaryOp::Rsqrt), vec![ve[0]], vec![Shape::new(FusionDtype::F32, [64])]);
        let (_, inv_b) = g.push_node(Op::Broadcast { dims: vec![0] }, vec![inv_v[0]], vec![Shape::new(FusionDtype::F32, [64, 256])]);
        let (_, norm) = g.push_node(Op::Binary(BinaryOp::Mul), vec![diff[0], inv_b[0]], vec![Shape::new(FusionDtype::F32, [64, 256])]);
        let (_, w32) = g.push_node(Op::Convert, vec![ln_w[0]], vec![Shape::new(FusionDtype::F32, [256])]);
        let (_, wb) = g.push_node(Op::Broadcast { dims: vec![1] }, vec![w32[0]], vec![Shape::new(FusionDtype::F32, [64, 256])]);
        let (_, nw) = g.push_node(Op::Binary(BinaryOp::Mul), vec![norm[0], wb[0]], vec![Shape::new(FusionDtype::F32, [64, 256])]);
        let (_, b32) = g.push_node(Op::Convert, vec![ln_b[0]], vec![Shape::new(FusionDtype::F32, [256])]);
        let (_, bb) = g.push_node(Op::Broadcast { dims: vec![1] }, vec![b32[0]], vec![Shape::new(FusionDtype::F32, [64, 256])]);
        let (_, nwb) = g.push_node(Op::Binary(BinaryOp::Add), vec![nw[0], bb[0]], vec![Shape::new(FusionDtype::F32, [64, 256])]);
        let (_, ln_y) = g.push_node(Op::Convert, vec![nwb[0]], vec![Shape::new(FusionDtype::Bf16, [64, 256])]);

        // Also include plain HLO Scaled Dot-Product Attention (`softmax(0.125 * (Q @ K^T)) @ V`).
        let (_, q) = g.push_node(Op::Parameter(7), vec![], vec![Shape::new(FusionDtype::Bf16, [4, 256, 64])]);
        let (_, k) = g.push_node(Op::Parameter(8), vec![], vec![Shape::new(FusionDtype::Bf16, [4, 256, 64])]);
        let (_, v) = g.push_node(Op::Parameter(9), vec![], vec![Shape::new(FusionDtype::Bf16, [4, 256, 64])]);
        let (_, qk) = g.push_node(
            Op::Dot(DotDims { lhs_batch: vec![0], rhs_batch: vec![0], lhs_contract: vec![2], rhs_contract: vec![2] }),
            vec![q[0], k[0]],
            vec![Shape::new(FusionDtype::F32, [4, 256, 256])],
        );
        let (_, cscale) = g.push_node(Op::Constant(ScalarConst::from_f32(0.125)), vec![], vec![Shape::new(FusionDtype::F32, [])]);
        let (_, sc) = g.push_node(Op::Binary(BinaryOp::Mul), vec![qk[0], cscale[0]], vec![Shape::new(FusionDtype::F32, [4, 256, 256])]);
        let (_, smax) = g.push_node(Op::Reduce { dims: vec![2], kind: ReduceKind::Max }, vec![sc[0]], vec![Shape::new(FusionDtype::F32, [4, 256])]);
        let (_, smax_b) = g.push_node(Op::Broadcast { dims: vec![0, 1] }, vec![smax[0]], vec![Shape::new(FusionDtype::F32, [4, 256, 256])]);
        let (_, sdiff) = g.push_node(Op::Binary(BinaryOp::Sub), vec![sc[0], smax_b[0]], vec![Shape::new(FusionDtype::F32, [4, 256, 256])]);
        let (_, sexp) = g.push_node(Op::Unary(UnaryOp::Exp), vec![sdiff[0]], vec![Shape::new(FusionDtype::F32, [4, 256, 256])]);
        let (_, ssum) = g.push_node(Op::Reduce { dims: vec![2], kind: ReduceKind::Sum }, vec![sexp[0]], vec![Shape::new(FusionDtype::F32, [4, 256])]);
        let (_, ssum_b) = g.push_node(Op::Broadcast { dims: vec![0, 1] }, vec![ssum[0]], vec![Shape::new(FusionDtype::F32, [4, 256, 256])]);
        let (_, probs32) = g.push_node(Op::Binary(BinaryOp::Div), vec![sexp[0], ssum_b[0]], vec![Shape::new(FusionDtype::F32, [4, 256, 256])]);
        let (_, probs16) = g.push_node(Op::Convert, vec![probs32[0]], vec![Shape::new(FusionDtype::Bf16, [4, 256, 256])]);
        let (_, attn_o) = g.push_node(
            Op::Dot(DotDims { lhs_batch: vec![0], rhs_batch: vec![0], lhs_contract: vec![2], rhs_contract: vec![1] }),
            vec![probs16[0], v[0]],
            vec![Shape::new(FusionDtype::F32, [4, 256, 64])],
        );

        g.outputs = vec![y[0], ln_y[0], attn_o[0]];

        let target = sm103_target();
        let req = GraphRewriteRequest { target, options: RewriteOptions::default(), graph: g };
        let encoded = req.encode().expect("encode RXGW");
        let decoded = GraphRewriteRequest::decode(&encoded).expect("decode RXGW");
        let resp = rewrite_computation(&decoded).expect("rewrite_computation");
        let resp_bytes = resp.encode().expect("encode RXGR");
        let resp_rt = GraphRewriteResponse::decode(&resp_bytes).expect("decode RXGR");

        assert_eq!(resp_rt.plan.replacements.len(), 3);
        let names: Vec<&str> = resp_rt.plan.replacements.iter().map(|r| r.composite_name.as_str()).collect();
        assert_eq!(names, vec!["rime.gemm", "rime.row_norm_fwd", "rime.attention"]);

        // Feed every replacement straight into Stage 5 `plan_region` + `compile_kernel` -> real PTX!
        for rep in &resp_rt.plan.replacements {
            let operands = slot_descs(&rep.operands);
            let results = slot_descs(&rep.results);
            let attrs = rep.attrs.iter().map(|(k, v)| (k.clone(), fusion_attr_to_wire(v))).collect();

            let has_inplace_accumulator = rep.attrs.iter().any(|(k, v)| {
                matches!((k.as_str(), v), ("inplace", AttrVal::Bool(true)))
            });
            let plan_req = RegionPlanRequest {
                target,
                composite_name: rep.composite_name.clone(),
                composite_version: 1,
                operands: operands.clone(),
                results: results.clone(),
                attrs,
                has_inplace_accumulator,
            };
            let PlanOutcome::Accepted(plan_resp) = plan_region(&plan_req).expect("plan_region ok") else {
                panic!("expected plan_region to admit {}", rep.composite_name);
            };
            let compile_req = CompileKernelRequest {
                target,
                backend_config: plan_resp.backend_config,
                operands,
                results,
                output_aliases: plan_resp.output_aliases,
                ptxas_path: None,
                scratch_dir: None,
            };
            let compiled = compile_kernel(&compile_req).expect("compile_kernel to real verified PTX");
            assert!(!compiled.launches.is_empty());
            assert!(!compiled.launches[0].entry_symbol.is_empty());
            match &compiled.launches[0].payload {
                crate::wire::CompiledKernelPayload::Ptx(ptx) => assert!(ptx.contains(".visible .entry")),
                crate::wire::CompiledKernelPayload::Cubin(bytes) => assert!(!bytes.is_empty()),
            }
        }
    }

    #[cfg(not(miri))]
    #[test]
    fn rewrite_graph_admitted_skips_declined_composites_without_refusal() {
        let target = sm103_target();
        let mut g = Graph::default();

        // 1. Valid `rime.row_norm_bwd` (4 operands: dy, x, stats, weight; 2 results: dx, dw) + residual add -> ADMITTED.
        let (_, dy) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [32, 256])]);
        let (_, x) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::Bf16, [32, 256])]);
        let (_, stats) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::F32, [32])]);
        let (_, w) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(FusionDtype::Bf16, [256])]);
        let (_, d_res) = g.push_node(Op::Parameter(4), vec![], vec![Shape::new(FusionDtype::Bf16, [32, 256])]);
        let (good_bwd_id, good_bwd) = g.push_node(
            Op::Composite {
                name: "rime.row_norm_bwd".into(),
                version: 1,
                attrs: vec![
                    ("kind".into(), AttrVal::Str("rmsnorm".into())),
                    ("has_weight".into(), AttrVal::Bool(true)),
                ],
            },
            vec![dy[0], x[0], stats[0], w[0]],
            vec![Shape::new(FusionDtype::Bf16, [32, 256]), Shape::new(FusionDtype::F32, [32, 256])],
        );
        let (_, good_sum) = g.push_node(
            Op::Binary(BinaryOp::Add),
            vec![good_bwd[0], d_res[0]],
            vec![Shape::new(FusionDtype::Bf16, [32, 256])],
        );

        // 2. Malformed `rime.row_norm_bwd` (missing stats/weight operands for has_weight=true) + add:
        //    unadmitted `rewrite_graph` would hook it, whereas `rewrite_graph_admitted` MUST decline
        //    it cleanly via `plan_region` so downstream `rime-pjrt`/`rime-xla` never refuses it.
        let (bad_bwd_id, bad_bwd) = g.push_node(
            Op::Composite {
                name: "rime.row_norm_bwd".into(),
                version: 1,
                attrs: vec![
                    ("kind".into(), AttrVal::Str("rmsnorm".into())),
                    ("has_weight".into(), AttrVal::Bool(true)),
                ],
            },
            vec![dy[0], x[0]],
            vec![Shape::new(FusionDtype::Bf16, [32, 256]), Shape::new(FusionDtype::F32, [256])],
        );
        let (_, bad_sum) = g.push_node(
            Op::Binary(BinaryOp::Add),
            vec![bad_bwd[0], d_res[0]],
            vec![Shape::new(FusionDtype::Bf16, [32, 256])],
        );

        g.outputs = vec![good_sum[0], good_bwd[1], bad_sum[0], bad_bwd[1]];

        let facts = device_facts(
            target.to_target_sm().unwrap(),
            target.smem_per_block_optin,
            target.sm_count,
        )
        .unwrap();
        let unadmitted = rime_fusion::rewrite_graph(&g, facts, &RewriteOptions::default());
        assert_eq!(unadmitted.replacements.len(), 2, "unadmitted pass sees both bwd anchors");
        assert!(unadmitted.replacements.iter().any(|r| r.anchor == bad_bwd_id));

        let admitted = rewrite_graph_admitted(&g, target, &RewriteOptions::default()).unwrap();
        assert_eq!(admitted.replacements.len(), 1, "admitted pass keeps only plan_region-accepted composite");
        assert_eq!(admitted.replacements[0].anchor, good_bwd_id);
        assert!(replacement_is_admitted(target, &admitted.replacements[0]).unwrap());

        // Verify `rewrite_graph_admitted_with` passes the planned `RegionPlanResponse` directly
        // and leaves nodes unclaimed when `also` rejects a plan.
        let saw_plan = std::cell::Cell::new(false);
        let filtered = rewrite_graph_admitted_with(&g, target, &RewriteOptions::default(), |_rep, plan| {
            saw_plan.set(!plan.operand_layouts.is_empty() && !plan.result_layouts.is_empty());
            false
        })
        .unwrap();
        assert!(saw_plan.get(), "caller predicate receives the exact RegionPlanResponse");
        assert!(filtered.replacements.is_empty());

        // Verify RXGW decode rejects SSA cycles / arity mismatches cleanly.
        let mut bad_g = Graph::default();
        let (_, p) = bad_g.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::F32, [4])]);
        bad_g.nodes.push(Node {
            id: NodeId(1),
            op: Op::Convert,
            operands: vec![ValueId(1)], // self-cycle
            results: vec![ValueId(1)],
        });
        bad_g.values.push(Shape::new(FusionDtype::F32, [4]));
        bad_g.outputs = vec![p[0]];
        let bad_bytes = GraphRewriteRequest {
            target,
            options: RewriteOptions::default(),
            graph: bad_g,
        }
        .encode()
        .unwrap();
        assert!(GraphRewriteRequest::decode(&bad_bytes).is_err());

        // Verify existing plain `rime.gemm` composite absorbs surrounding bias+SiLU into `hook=`
        // and passes real `plan_region` + `compile_kernel` -> PTX.
        let mut cg = Graph::default();
        let (_, ca) = cg.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [128, 256])]);
        let (_, cb) = cg.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::Bf16, [256, 256])]);
        let (_, cbias) = cg.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::Bf16, [256])]);
        let (_, cgemm) = cg.push_node(
            Op::Composite {
                name: "rime.gemm".into(),
                version: 1,
                attrs: vec![
                    ("b_layout".into(), AttrVal::Str("kn".into())),
                    ("epilogue".into(), AttrVal::Str("plain".into())),
                ],
            },
            vec![ca[0], cb[0]],
            vec![Shape::new(FusionDtype::F32, [128, 256])],
        );
        let (_, cb_b) = cg.push_node(Op::Broadcast { dims: vec![1] }, vec![cbias[0]], vec![Shape::new(FusionDtype::Bf16, [128, 256])]);
        let (_, cb_f) = cg.push_node(Op::Convert, vec![cb_b[0]], vec![Shape::new(FusionDtype::F32, [128, 256])]);
        let (_, cadd) = cg.push_node(Op::Binary(BinaryOp::Add), vec![cgemm[0], cb_f[0]], vec![Shape::new(FusionDtype::F32, [128, 256])]);
        let (_, csilu) = cg.push_node(Op::Unary(UnaryOp::Silu), vec![cadd[0]], vec![Shape::new(FusionDtype::F32, [128, 256])]);
        let (_, cout) = cg.push_node(Op::Convert, vec![csilu[0]], vec![Shape::new(FusionDtype::Bf16, [128, 256])]);
        cg.outputs = vec![cout[0]];
        let cplan = rewrite_graph_admitted(&cg, target, &RewriteOptions::default()).unwrap();
        assert_eq!(cplan.replacements.len(), 1);
        assert!(cplan.replacements[0].attrs.iter().any(|(k, _)| k == "hook"));
        assert!(plan_replacement(target, &cplan.replacements[0]).unwrap().is_some());

        // Row 20026: `rime.mhc_collapsed_norm(backward=true)` + reshaped residual cotangent add
        // fuses into one hooked `rime.mhc_collapsed_norm`, plans cleanly, and compiles to PTX.
        let mut mg = Graph::default();
        let (_, mst) = mg.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [32, 512])]);
        let (_, mpre) = mg.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::F32, [32, 2])]);
        let (_, mdy) = mg.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::Bf16, [32, 256])]);
        let (_, mmsq) = mg.push_node(Op::Parameter(3), vec![], vec![Shape::new(FusionDtype::F32, [32])]);
        let (_, mw) = mg.push_node(Op::Parameter(4), vec![], vec![Shape::new(FusionDtype::Bf16, [256])]);
        let (_, mdres) = mg.push_node(Op::Parameter(5), vec![], vec![Shape::new(FusionDtype::Bf16, [2, 16, 2, 256])]);
        let (_, mbwd) = mg.push_node(
            Op::Composite {
                name: "rime.mhc_collapsed_norm".into(),
                version: 1,
                attrs: vec![
                    ("streams".into(), AttrVal::I64(2)),
                    ("backward".into(), AttrVal::Bool(true)),
                    ("has_weight".into(), AttrVal::Bool(true)),
                ],
            },
            vec![mst[0], mpre[0], mdy[0], mmsq[0], mw[0]],
            vec![
                Shape::new(FusionDtype::Bf16, [32, 512]),
                Shape::new(FusionDtype::F32, [32, 2]),
                Shape::new(FusionDtype::F32, [32, 256]),
            ],
        );
        let (_, mdst4) = mg.push_node(Op::Reshape, vec![mbwd[0]], vec![Shape::new(FusionDtype::Bf16, [2, 16, 2, 256])]);
        let (_, msum) = mg.push_node(Op::Binary(BinaryOp::Add), vec![mdst4[0], mdres[0]], vec![Shape::new(FusionDtype::Bf16, [2, 16, 2, 256])]);
        mg.outputs = vec![msum[0], mbwd[1], mbwd[2]];
        let mplan = rewrite_graph_admitted(&mg, target, &RewriteOptions::default()).unwrap();
        assert_eq!(mplan.replacements.len(), 1);
        let mrep = &mplan.replacements[0];
        assert_eq!(mrep.composite_name, "rime.mhc_collapsed_norm");
        assert!(mrep.attrs.iter().any(|(k, v)| k == "hook_outs" && v == &AttrVal::Str("parted".into())));
        let m_plan_resp = plan_replacement(target, mrep).unwrap().expect("hooked mhc_collapsed_norm must plan");
        #[cfg(not(miri))]
        {
            let creq = CompileKernelRequest {
                target,
                backend_config: m_plan_resp.backend_config,
                operands: mrep
                    .operands
                    .iter()
                    .map(|s| TensorDesc {
                        dtype: fusion_dtype_to_wire(s.dtype).unwrap(),
                        dims: s.composite_dims.clone(),
                        minor_to_major: row_major_layout(s.composite_dims.len()),
                    })
                    .collect(),
                results: mrep
                    .results
                    .iter()
                    .map(|s| TensorDesc {
                        dtype: fusion_dtype_to_wire(s.dtype).unwrap(),
                        dims: s.composite_dims.clone(),
                        minor_to_major: row_major_layout(s.composite_dims.len()),
                    })
                    .collect(),
                output_aliases: Vec::new(),
                ptxas_path: None,
                scratch_dir: None,
            };
            let compiled = compile_kernel(&creq).expect("hooked mhc_collapsed_norm must emit PTX");
            assert_eq!(compiled.launches.len(), 1);
        }

        // An unrelated rank-17 tensor/broadcast/slice in the same computation must
        // decode over RXGW without hitting a static rank-16 cap and still rewrite the GEMM.
        let mut hg = Graph::default();
        let rank17_dims = vec![1u64; 17];
        let (_, r17_p) = hg.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::F32, rank17_dims.clone())]);
        let (_, r17_b) = hg.push_node(
            Op::Broadcast { dims: (0..17).collect() },
            vec![r17_p[0]],
            vec![Shape::new(FusionDtype::F32, rank17_dims.clone())],
        );
        let (_, r17_s) = hg.push_node(
            Op::Slice { starts: vec![0; 17], limits: vec![1; 17], strides: vec![1; 17] },
            vec![r17_b[0]],
            vec![Shape::new(FusionDtype::F32, rank17_dims)],
        );
        let (_, ha) = hg.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::Bf16, [128, 256])]);
        let (_, hb) = hg.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::Bf16, [256, 256])]);
        let (_, hdot) = hg.push_node(
            Op::Dot(DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![0] }),
            vec![ha[0], hb[0]],
            vec![Shape::new(FusionDtype::Bf16, [128, 256])],
        );
        hg.outputs = vec![r17_s[0], hdot[0]];
        // Both targets price the same dot after the rank-17 round trip.
        let hreq_b300 = GraphRewriteRequest { target, options: RewriteOptions::default(), graph: hg.clone() };
        let henc = hreq_b300.encode().expect("encode rank-17 RXGW");
        let hdec = GraphRewriteRequest::decode(&henc).expect("decode rank-17 RXGW without static cap");
        let hresp_b300 = rewrite_computation(&hdec).expect("rewrite rank-17 computation on sm_103a");
        let native = rewrite_graph_admitted_standalone_with(&hg, target, &RewriteOptions::default(), |_, _| true).unwrap();
        assert_eq!(native.replacements.len(), 1);
        check_product_selection(target, &native.replacements[0], &hresp_b300.plan);

        let hresp = rewrite_computation(&GraphRewriteRequest {
            target: sm90_target(),
            options: RewriteOptions::default(),
            graph: hg,
        })
        .expect("rewrite rank-17 computation on sm_90a");
        assert_eq!(native.replacements[0].composite_name, "rime.gemm");
        check_product_selection(sm90_target(), &native.replacements[0], &hresp.plan);

        // End-to-end `rewrite_graph_admitted` -> `plan_replacement` -> `compile_kernel`
        // for gated_read bwd hook, row_norm_fwd epilogue hook, mhc_collapsed_norm fwd epilogue hook,
        // and mhc_stream_mix + sum-of-squares (`emit_squares=true`).
        let assert_plans_and_compiles = |g: &Graph, want_name: &str| {
            let plan = rewrite_graph_admitted(g, target, &RewriteOptions::default()).unwrap();
            assert_eq!(plan.replacements.len(), 1, "expected 1 replacement for {want_name}: {plan:?}");
            let rep = &plan.replacements[0];
            assert_eq!(rep.composite_name, want_name);
            let plan_resp = plan_replacement(target, rep).unwrap().expect("admitted replacement must plan");
            #[cfg(not(miri))]
            {
                let creq = CompileKernelRequest {
                    target,
                    backend_config: plan_resp.backend_config,
                    operands: rep
                        .operands
                        .iter()
                        .map(|s| TensorDesc {
                            dtype: fusion_dtype_to_wire(s.dtype).unwrap(),
                            dims: s.composite_dims.clone(),
                            minor_to_major: row_major_layout(s.composite_dims.len()),
                        })
                        .collect(),
                    results: rep
                        .results
                        .iter()
                        .map(|s| TensorDesc {
                            dtype: fusion_dtype_to_wire(s.dtype).unwrap(),
                            dims: s.composite_dims.clone(),
                            minor_to_major: row_major_layout(s.composite_dims.len()),
                        })
                        .collect(),
                    output_aliases: Vec::new(),
                    ptxas_path: None,
                    scratch_dir: None,
                };
                let compiled = compile_kernel(&creq).expect("admitted replacement must compile PTX");
                assert!(
                    (1..=2).contains(&compiled.launches.len()),
                    "unexpected launch count {} for {want_name}",
                    compiled.launches.len()
                );
            }
            let _ = plan_resp;
        };

        // 2a. gated_read(backward=true) parted stream-cotangent sum hook.
        let mut grg = Graph::default();
        let (_, gr_up) = grg.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [32, 4 * 256])]);
        let (_, gr_st) = grg.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::Bf16, [32, 4 * 256])]);
        let (_, gr_dr) = grg.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::Bf16, [32, 256])]);
        let (_, gr_res) = grg.push_node(Op::Parameter(3), vec![], vec![Shape::new(FusionDtype::Bf16, [32, 4, 256])]);
        let (_, gr_c) = grg.push_node(
            Op::Composite {
                name: "rime.gated_read".into(),
                version: 1,
                attrs: vec![
                    ("ways".into(), AttrVal::I64(4)),
                    ("backward".into(), AttrVal::Bool(true)),
                    ("run_cols".into(), AttrVal::I64(16)),
                ],
            },
            vec![gr_up[0], gr_st[0], gr_dr[0]],
            vec![
                Shape::new(FusionDtype::Bf16, [32, 4 * 256]),
                Shape::new(FusionDtype::Bf16, [32, 4 * 256]),
            ],
        );
        let (_, gr_ds3) = grg.push_node(Op::Reshape, vec![gr_c[1]], vec![Shape::new(FusionDtype::Bf16, [32, 4, 256])]);
        let (_, gr_sum) = grg.push_node(Op::Binary(BinaryOp::Add), vec![gr_ds3[0], gr_res[0]], vec![Shape::new(FusionDtype::Bf16, [32, 4, 256])]);
        grg.outputs = vec![gr_c[0], gr_sum[0]];
        assert_plans_and_compiles(&grg, "rime.gated_read");

        // 2b. row_norm_fwd epilogue hook.
        let mut rng = Graph::default();
        let (_, rn_x) = rng.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [32, 256])]);
        let (_, rn_w) = rng.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::F32, [256])]);
        let (_, rn_b) = rng.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::F32, [256])]);
        let (_, rn_c) = rng.push_node(
            Op::Composite {
                name: "rime.row_norm_fwd".into(),
                version: 1,
                attrs: vec![
                    ("kind".into(), AttrVal::Str("rmsnorm".into())),
                    ("has_weight".into(), AttrVal::Bool(true)),
                ],
            },
            vec![rn_x[0], rn_w[0]],
            vec![Shape::new(FusionDtype::Bf16, [32, 256]), Shape::new(FusionDtype::F32, [32])],
        );
        let (_, rn_f) = rng.push_node(Op::Convert, vec![rn_c[0]], vec![Shape::new(FusionDtype::F32, [32, 256])]);
        let (_, rn_bc) = rng.push_node(Op::Broadcast { dims: vec![1] }, vec![rn_b[0]], vec![Shape::new(FusionDtype::F32, [32, 256])]);
        let (_, rn_o) = rng.push_node(Op::Binary(BinaryOp::Add), vec![rn_f[0], rn_bc[0]], vec![Shape::new(FusionDtype::F32, [32, 256])]);
        rng.outputs = vec![rn_o[0], rn_c[1]];
        assert_plans_and_compiles(&rng, "rime.row_norm_fwd");

        // 2c. mhc_collapsed_norm(backward=false) epilogue hook.
        let mut mfg = Graph::default();
        let (_, mf_st) = mfg.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [32, 4 * 256])]);
        let (_, mf_pre) = mfg.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::F32, [32, 4])]);
        let (_, mf_w) = mfg.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::F32, [256])]);
        let (_, mf_side) = mfg.push_node(Op::Parameter(3), vec![], vec![Shape::new(FusionDtype::F32, [32, 256])]);
        let (_, mf_c) = mfg.push_node(
            Op::Composite {
                name: "rime.mhc_collapsed_norm".into(),
                version: 1,
                attrs: vec![
                    ("streams".into(), AttrVal::I64(4)),
                    ("backward".into(), AttrVal::Bool(false)),
                    ("has_weight".into(), AttrVal::Bool(true)),
                ],
            },
            vec![mf_st[0], mf_pre[0], mf_w[0]],
            vec![
                Shape::new(FusionDtype::Bf16, [32, 256]),
                Shape::new(FusionDtype::Bf16, [32, 256]),
                Shape::new(FusionDtype::F32, [32]),
            ],
        );
        let (_, mf_f) = mfg.push_node(Op::Convert, vec![mf_c[0]], vec![Shape::new(FusionDtype::F32, [32, 256])]);
        let (_, mf_o) = mfg.push_node(Op::Binary(BinaryOp::Add), vec![mf_f[0], mf_side[0]], vec![Shape::new(FusionDtype::F32, [32, 256])]);
        mfg.outputs = vec![mf_o[0], mf_c[1], mf_c[2]];
        assert_plans_and_compiles(&mfg, "rime.mhc_collapsed_norm");

        // 2d. mhc_stream_mix + next-site sum-of-squares (`emit_squares=true`).
        let mut smg = Graph::default();
        let (_, sm_l) = smg.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [32, 4 * 256])]);
        let (_, sm_m) = smg.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::F32, [32, 16])]);
        let (_, sm_r) = smg.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::F32, [32, 4])]);
        let (_, sm_b) = smg.push_node(Op::Parameter(3), vec![], vec![Shape::new(FusionDtype::Bf16, [32, 256])]);
        let (_, sm_c) = smg.push_node(
            Op::Composite {
                name: "rime.mhc_stream_mix".into(),
                version: 1,
                attrs: vec![
                    ("kind".into(), AttrVal::Str("mhc_residual_mix".into())),
                    ("streams".into(), AttrVal::I64(4)),
                    ("backward".into(), AttrVal::Bool(false)),
                ],
            },
            vec![sm_l[0], sm_m[0], sm_r[0], sm_b[0]],
            vec![Shape::new(FusionDtype::Bf16, [32, 4 * 256])],
        );
        let (_, sm_w) = smg.push_node(Op::Convert, vec![sm_c[0]], vec![Shape::new(FusionDtype::F32, [32, 4 * 256])]);
        let (_, sm_sq) = smg.push_node(Op::Binary(BinaryOp::Mul), vec![sm_w[0], sm_w[0]], vec![Shape::new(FusionDtype::F32, [32, 4 * 256])]);
        let (_, sm_red) = smg.push_node(
            Op::Reduce { kind: ReduceKind::Sum, dims: vec![1] },
            vec![sm_sq[0]],
            vec![Shape::new(FusionDtype::F32, [32])],
        );
        smg.outputs = vec![sm_c[0], sm_red[0]];
        assert_plans_and_compiles(&smg, "rime.mhc_stream_mix");

        // 2d-ii. Sinkhorn fwd + trailing [H, H] swapaxes -> transpose_output=true,
        //        Sinkhorn bwd + upstream swapaxes -> transpose_output=true, and
        //        mhc_stream_mix bwd + upstream comb swapaxes + sibling dcomb & dpost ->
        //        single launch (transpose_mix=true, emit_param_grads=true).
        let mut skg = Graph::default();
        let (_, sk_in) = skg.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::F32, [64, 16])]);
        let (_, sk_c) = skg.push_node(
            Op::Composite {
                name: "rime.sinkhorn".into(),
                version: 1,
                attrs: vec![
                    ("dim".into(), AttrVal::I64(4)),
                    ("iters".into(), AttrVal::I64(20)),
                    ("backward".into(), AttrVal::Bool(false)),
                ],
            },
            vec![sk_in[0]],
            vec![Shape::new(FusionDtype::F32, [64, 16])],
        );
        let (_, sk_r) = skg.push_node(Op::Reshape, vec![sk_c[0]], vec![Shape::new(FusionDtype::F32, [64, 4, 4])]);
        let (_, sk_t) = skg.push_node(
            Op::Transpose { perm: vec![0, 2, 1] },
            vec![sk_r[0]],
            vec![Shape::new(FusionDtype::F32, [64, 4, 4])],
        );
        skg.outputs = vec![sk_t[0]];
        assert_plans_and_compiles(&skg, "rime.sinkhorn");

        let mut skbg = Graph::default();
        let (_, skb_l) = skbg.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::F32, [64, 16])]);
        let (_, skb_dc) = skbg.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::F32, [64, 4, 4])]);
        let (_, skb_t) = skbg.push_node(
            Op::Transpose { perm: vec![0, 2, 1] },
            vec![skb_dc[0]],
            vec![Shape::new(FusionDtype::F32, [64, 4, 4])],
        );
        let (_, skb_f) = skbg.push_node(Op::Reshape, vec![skb_t[0]], vec![Shape::new(FusionDtype::F32, [64, 16])]);
        let (_, skb_out) = skbg.push_node(
            Op::Composite {
                name: "rime.sinkhorn".into(),
                version: 1,
                attrs: vec![
                    ("dim".into(), AttrVal::I64(4)),
                    ("iters".into(), AttrVal::I64(20)),
                    ("backward".into(), AttrVal::Bool(true)),
                ],
            },
            vec![skb_l[0], skb_f[0]],
            vec![Shape::new(FusionDtype::F32, [64, 16])],
        );
        skbg.outputs = vec![skb_out[0]];
        assert_plans_and_compiles(&skbg, "rime.sinkhorn");

        let push_mhc_bwd = |g: &mut Graph, ops: Vec<ValueId>, rows: u64, cols: u64, emit_pg: bool| {
            let mut attrs = vec![
                ("kind".into(), AttrVal::Str("mhc_residual_mix".into())),
                ("streams".into(), AttrVal::I64(4)),
                ("backward".into(), AttrVal::Bool(true)),
            ];
            let mut rets = vec![
                Shape::new(FusionDtype::Bf16, [rows, 4 * cols]),
                Shape::new(FusionDtype::Bf16, [rows, cols]),
            ];
            if emit_pg {
                attrs.push(("emit_param_grads".into(), AttrVal::Bool(true)));
                rets.push(Shape::new(FusionDtype::F32, [rows, 16]));
                rets.push(Shape::new(FusionDtype::F32, [rows, 4]));
            }
            g.push_node(
                Op::Composite { name: "rime.mhc_stream_mix".into(), version: 1, attrs },
                ops,
                rets,
            )
            .1
        };
        let build_mhc_bwd_graph = |use_reduce_dpost: bool| {
            let mut g = Graph::default();
            let (_, dout3) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [64, 4, 256])]);
            let (_, comb) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::F32, [64, 4, 4])]);
            let (_, post) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::F32, [64, 4])]);
            let (_, streams) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(FusionDtype::Bf16, [64, 4, 256])]);
            let (_, out) = g.push_node(Op::Parameter(4), vec![], vec![Shape::new(FusionDtype::Bf16, [64, 256])]);
            let (_, dout2) = g.push_node(Op::Reshape, vec![dout3[0]], vec![Shape::new(FusionDtype::Bf16, [64, 4 * 256])]);
            let (_, comb_t) = g.push_node(Op::Transpose { perm: vec![0, 2, 1] }, vec![comb[0]], vec![Shape::new(FusionDtype::F32, [64, 4, 4])]);
            let (_, mix2) = g.push_node(Op::Reshape, vec![comb_t[0]], vec![Shape::new(FusionDtype::F32, [64, 16])]);
            let bwd = push_mhc_bwd(&mut g, vec![dout2[0], mix2[0], post[0]], 64, 256, false);
            let (_, dout_f32) = g.push_node(Op::Convert, vec![dout3[0]], vec![Shape::new(FusionDtype::F32, [64, 4, 256])]);
            let (_, str_f32) = g.push_node(Op::Convert, vec![streams[0]], vec![Shape::new(FusionDtype::F32, [64, 4, 256])]);
            let (_, out_f32) = g.push_node(Op::Convert, vec![out[0]], vec![Shape::new(FusionDtype::F32, [64, 256])]);
            let (_, dcomb) = g.push_node(
                Op::Dot(DotDims {
                    lhs_batch: vec![0],
                    rhs_batch: vec![0],
                    lhs_contract: vec![2],
                    rhs_contract: vec![2],
                }),
                vec![str_f32[0], dout_f32[0]],
                vec![Shape::new(FusionDtype::F32, [64, 4, 4])],
            );
            let dpost = if use_reduce_dpost {
                let (_, out_bc) = g.push_node(Op::Broadcast { dims: vec![0, 2] }, vec![out_f32[0]], vec![Shape::new(FusionDtype::F32, [64, 4, 256])]);
                let (_, mul) = g.push_node(Op::Binary(BinaryOp::Mul), vec![out_bc[0], dout_f32[0]], vec![Shape::new(FusionDtype::F32, [64, 4, 256])]);
                g.push_node(Op::Reduce { kind: ReduceKind::Sum, dims: vec![2] }, vec![mul[0]], vec![Shape::new(FusionDtype::F32, [64, 4])]).1[0]
            } else {
                g.push_node(
                    Op::Dot(DotDims {
                        lhs_batch: vec![0],
                        rhs_batch: vec![0],
                        lhs_contract: vec![1],
                        rhs_contract: vec![2],
                    }),
                    vec![out_f32[0], dout_f32[0]],
                    vec![Shape::new(FusionDtype::F32, [64, 4])],
                ).1[0]
            };
            g.outputs = vec![bwd[0], bwd[1], dcomb[0], dpost];
            g
        };
        for use_reduce_dpost in [false, true] {
            let pg_g = build_mhc_bwd_graph(use_reduce_dpost);
            assert_plans_and_compiles(&pg_g, "rime.mhc_stream_mix");
            let pg_resp = rewrite_computation(&GraphRewriteRequest {
                target: sm103_target(),
                options: RewriteOptions::default(),
                graph: pg_g,
            })
            .unwrap();
            let pg_rep = pg_resp
                .plan
                .replacements
                .iter()
                .find(|r| r.composite_name == "rime.mhc_stream_mix")
                .expect("fused mhc_stream_mix bwd replacement");
            assert!(pg_rep.attrs.iter().any(|(k, v)| k == "transpose_mix" && *v == AttrVal::Bool(true)));
            assert!(pg_rep.attrs.iter().any(|(k, v)| k == "emit_param_grads" && *v == AttrVal::Bool(true)));
            assert_eq!(pg_rep.operands.len(), 5);
            assert_eq!(pg_rep.results.len(), 4);
        }

        // 2d-iii. Negative & positive graph witnesses for `mhc_stream_mix` backward:
        // (a) existing `emit_param_grads=true` + upstream `p_mix` transpose WITHOUT downstream
        //     `dmix` transpose must NOT toggle `transpose_mix` (would return dM^T);
        // (b) WITH matching downstream `dmix` transpose, absorbs both and flips `transpose_mix`;
        // (c) `dpost` broadcast swapping batch/stream (`bc_dims=[1,2]`) or size-1 batch broadcast
        //     (`[1,4,64] -> [4,4,64]` with `bc_dims=[0,1,2]`) must NOT fuse `emit_param_grads`;
        // (d) valid size-1 stream broadcast (`[4,1,64] -> [4,4,64]` with `bc_dims=[0,1,2]`) and
        //     composed `dout -> reshape [R,S*D] -> reshape [R,S,D]` + `streams -> convert -> reshape`
        //     must fuse cleanly and prune all private views/converts.
        for with_dmix_tr in [false, true] {
            let mut g = Graph::default();
            let (_, dout) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [16, 4 * 64])]);
            let (_, comb) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::F32, [16, 4, 4])]);
            let (_, rate) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::F32, [16, 4])]);
            let (_, lanes) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(FusionDtype::Bf16, [16, 4 * 64])]);
            let (_, branch) = g.push_node(Op::Parameter(4), vec![], vec![Shape::new(FusionDtype::Bf16, [16, 64])]);
            let (_, comb_t) = g.push_node(Op::Transpose { perm: vec![0, 2, 1] }, vec![comb[0]], vec![Shape::new(FusionDtype::F32, [16, 4, 4])]);
            let (_, mix2) = g.push_node(Op::Reshape, vec![comb_t[0]], vec![Shape::new(FusionDtype::F32, [16, 16])]);
            let bwd = push_mhc_bwd(&mut g, vec![dout[0], mix2[0], rate[0], lanes[0], branch[0]], 16, 64, true);
            let dmix_out = if with_dmix_tr {
                let (_, dm3) = g.push_node(Op::Reshape, vec![bwd[2]], vec![Shape::new(FusionDtype::F32, [16, 4, 4])]);
                g.push_node(Op::Transpose { perm: vec![0, 2, 1] }, vec![dm3[0]], vec![Shape::new(FusionDtype::F32, [16, 4, 4])]).1[0]
            } else {
                bwd[2]
            };
            g.outputs = vec![bwd[0], bwd[1], dmix_out, bwd[3]];
            let plan = rewrite_graph_admitted(&g, target, &RewriteOptions::default()).unwrap();
            if with_dmix_tr {
                assert_eq!(plan.replacements.len(), 1, "expected paired p_mix+dmix transpose fusion");
                let rep = &plan.replacements[0];
                assert!(rep.attrs.iter().any(|(k, v)| k == "transpose_mix" && *v == AttrVal::Bool(true)));
                assert_eq!(rep.operands[1].value, Some(comb[0]));
                assert_eq!(rep.results[2].value, Some(dmix_out));
                assert_plans_and_compiles(&g, "rime.mhc_stream_mix");
            } else {
                assert!(
                    plan.replacements.is_empty(),
                    "must NOT toggle transpose_mix when emit_param_grads=true without downstream dmix transpose: {plan:?}"
                );
            }
        }

        // `dpost` broadcast alignment witnesses (R=4, S=4, D=64 so R==S exposes axis-swap bugs).
        for (tag, bc_src_dims, bc_dims, should_fuse) in [
            ("swap_stream_batch", vec![4u64, 64], vec![1usize, 2], false),
            ("size1_batch_broadcast", vec![1u64, 4, 64], vec![0usize, 1, 2], false),
            ("size1_stream_broadcast", vec![4u64, 1, 64], vec![0usize, 1, 2], true),
        ] {
            let mut g = Graph::default();
            let (_, dout3) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [4, 4, 64])]);
            let (_, mix2) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::F32, [4, 16])]);
            let (_, post) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::F32, [4, 4])]);
            let (_, streams) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(FusionDtype::Bf16, [4, 4, 64])]);
            let (_, out) = g.push_node(Op::Parameter(4), vec![], vec![Shape::new(FusionDtype::Bf16, [4, 64])]);
            // Composed view: `dout3 -> dout2 [4, 256]` (anchor) -> `dout_back [4, 4, 64]` (dots).
            let (r1_id, dout2) = g.push_node(Op::Reshape, vec![dout3[0]], vec![Shape::new(FusionDtype::Bf16, [4, 4 * 64])]);
            let (r2_id, dout_back) = g.push_node(Op::Reshape, vec![dout2[0]], vec![Shape::new(FusionDtype::Bf16, [4, 4, 64])]);
            let bwd = push_mhc_bwd(&mut g, vec![dout2[0], mix2[0], post[0]], 4, 64, false);
            let (_, dout_f32) = g.push_node(Op::Convert, vec![dout_back[0]], vec![Shape::new(FusionDtype::F32, [4, 4, 64])]);
            // `streams -> convert F32 -> reshape [4, 4, 64]` exercises upstream convert pruning.
            let (sc_id, str_f32) = g.push_node(Op::Convert, vec![streams[0]], vec![Shape::new(FusionDtype::F32, [4, 4, 64])]);
            let (sr_id, str_r) = g.push_node(Op::Reshape, vec![str_f32[0]], vec![Shape::new(FusionDtype::F32, [4, 4, 64])]);
            let (_, dcomb) = g.push_node(
                Op::Dot(DotDims {
                    lhs_batch: vec![0],
                    rhs_batch: vec![0],
                    lhs_contract: vec![2],
                    rhs_contract: vec![2],
                }),
                vec![dout_f32[0], str_r[0]],
                vec![Shape::new(FusionDtype::F32, [4, 4, 4])],
            );
            let (_, out_f32) = g.push_node(Op::Convert, vec![out[0]], vec![Shape::new(FusionDtype::F32, [4, 64])]);
            let (_, out_src) = g.push_node(Op::Reshape, vec![out_f32[0]], vec![Shape::new(FusionDtype::F32, bc_src_dims)]);
            let (_, out_bc) = g.push_node(Op::Broadcast { dims: bc_dims }, vec![out_src[0]], vec![Shape::new(FusionDtype::F32, [4, 4, 64])]);
            let (_, mul) = g.push_node(Op::Binary(BinaryOp::Mul), vec![out_bc[0], dout_f32[0]], vec![Shape::new(FusionDtype::F32, [4, 4, 64])]);
            let (_, dpost) = g.push_node(Op::Reduce { kind: ReduceKind::Sum, dims: vec![2] }, vec![mul[0]], vec![Shape::new(FusionDtype::F32, [4, 4])]);
            g.outputs = vec![bwd[0], bwd[1], dcomb[0], dpost[0]];
            let plan = rewrite_graph_admitted(&g, target, &RewriteOptions::default()).unwrap();
            if should_fuse {
                assert_eq!(plan.replacements.len(), 1, "{tag}: expected fused mhc_stream_mix");
                let rep = &plan.replacements[0];
                assert!(rep.attrs.iter().any(|(k, v)| k == "emit_param_grads" && *v == AttrVal::Bool(true)), "{tag}");
                assert_eq!(rep.operands[0].value, Some(dout3[0]), "{tag}: must bind stripped dout root");
                assert!(rep.replaced_nodes.contains(&r1_id) && rep.replaced_nodes.contains(&r2_id), "{tag}: must prune composed dout reshapes");
                assert!(rep.replaced_nodes.contains(&sc_id) && rep.replaced_nodes.contains(&sr_id), "{tag}: must prune upstream streams convert+reshape");
                assert_plans_and_compiles(&g, "rime.mhc_stream_mix");
            } else {
                assert!(
                    plan.replacements.is_empty(),
                    "{tag}: must reject mis-aligned dpost broadcast: {plan:?}"
                );
            }
        }

        // 2e. plain rime.gemm (b_layout="kn") with f32-master B cast absorbed into prologue_b.
        let mut bkn = Graph::default();
        let (_, bkn_a) = bkn.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [64, 2048])]);
        let (_, bkn_bf32) = bkn.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::F32, [2048, 4096])]);
        let (_, bkn_bbf16) = bkn.push_node(Op::Convert, vec![bkn_bf32[0]], vec![Shape::new(FusionDtype::Bf16, [2048, 4096])]);
        let (_, bkn_g) = bkn.push_node(
            Op::Composite {
                name: "rime.gemm".into(),
                version: 1,
                attrs: vec![
                    ("b_layout".into(), AttrVal::Str("kn".into())),
                    ("output_dtype".into(), AttrVal::Str("bf16".into())),
                ],
            },
            vec![bkn_a[0], bkn_bbf16[0]],
            vec![Shape::new(FusionDtype::Bf16, [64, 4096])],
        );
        bkn.outputs = vec![bkn_g[0]];
        assert_plans_and_compiles(&bkn, "rime.gemm");

        // 2f. plain rime.grouped_gmm with RMSNorm prologue_a, f32-master W prologue_b, and SiLU epilogue.
        let mut gmmg = Graph::default();
        let (_, gx) = gmmg.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [128, 256])]);
        let (_, ginv) = gmmg.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::F32, [128])]);
        let (_, gsc) = gmmg.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::Bf16, [256])]);
        let (_, gwf) = gmmg.push_node(Op::Parameter(3), vec![], vec![Shape::new(FusionDtype::F32, [4, 256, 256])]);
        let (_, goff) = gmmg.push_node(Op::Parameter(4), vec![], vec![Shape::new(FusionDtype::S32, [5])]);
        let (_, gxf) = gmmg.push_node(Op::Convert, vec![gx[0]], vec![Shape::new(FusionDtype::F32, [128, 256])]);
        let (_, ginv_b) = gmmg.push_node(Op::Broadcast { dims: vec![0] }, vec![ginv[0]], vec![Shape::new(FusionDtype::F32, [128, 256])]);
        let (_, gsc_f) = gmmg.push_node(Op::Convert, vec![gsc[0]], vec![Shape::new(FusionDtype::F32, [256])]);
        let (_, gsc_b) = gmmg.push_node(Op::Broadcast { dims: vec![1] }, vec![gsc_f[0]], vec![Shape::new(FusionDtype::F32, [128, 256])]);
        let (_, gp1) = gmmg.push_node(Op::Binary(BinaryOp::Mul), vec![gxf[0], ginv_b[0]], vec![Shape::new(FusionDtype::F32, [128, 256])]);
        let (_, gp2) = gmmg.push_node(Op::Binary(BinaryOp::Mul), vec![gp1[0], gsc_b[0]], vec![Shape::new(FusionDtype::F32, [128, 256])]);
        let (_, ga) = gmmg.push_node(Op::Convert, vec![gp2[0]], vec![Shape::new(FusionDtype::Bf16, [128, 256])]);
        let (_, gwb) = gmmg.push_node(Op::Convert, vec![gwf[0]], vec![Shape::new(FusionDtype::Bf16, [4, 256, 256])]);
        let (_, gcall) = gmmg.push_node(
            Op::Composite {
                name: "rime.grouped_gmm".into(),
                version: 1,
                attrs: vec![
                    ("b_layout".into(), AttrVal::Str("nk".into())),
                    ("output_dtype".into(), AttrVal::Str("bf16".into())),
                ],
            },
            vec![ga[0], gwb[0], goff[0]],
            vec![Shape::new(FusionDtype::Bf16, [128, 256])],
        );
        let (_, gyf) = gmmg.push_node(Op::Convert, vec![gcall[0]], vec![Shape::new(FusionDtype::F32, [128, 256])]);
        let (_, gsig) = gmmg.push_node(Op::Unary(UnaryOp::Sigmoid), vec![gyf[0]], vec![Shape::new(FusionDtype::F32, [128, 256])]);
        let (_, gsilu) = gmmg.push_node(Op::Binary(BinaryOp::Mul), vec![gyf[0], gsig[0]], vec![Shape::new(FusionDtype::F32, [128, 256])]);
        let (_, gout) = gmmg.push_node(Op::Convert, vec![gsilu[0]], vec![Shape::new(FusionDtype::Bf16, [128, 256])]);
        gmmg.outputs = vec![gout[0]];
        assert_plans_and_compiles(&gmmg, "rime.grouped_gmm");

        // 2g. Post-SPMD whole `rime.row_norm_fwd` split across all 6 producer shapes:
        // dense bf16, f32-master B, grouped experts, in-graph training (`stat_is_inv=true`),
        // escaped-`msq` training (`emit_msq=true`), and HC `residual="injected"` fan-out into
        // both `down+inject` `rime.gemm` and `rime.gated_read(streams_prologue=...)`.
        let assert_all_plan_and_compile_with = |label: &str, graph: &Graph, want_names: &[&str], use_cost_gate: bool| -> RewritePlan {
            // Prove structural legality without a separate library selecting away
            // an otherwise valid product. Exercise the fusion cost gate itself.
            let run = |gate| rewrite_graph_admitted_standalone_with(
                graph, target, &RewriteOptions { use_cost_gate: gate, ..RewriteOptions::default() },
                |_, _| true,
            ).expect("rms split rewrite");
            let plan = run(false);
            if use_cost_gate {
                let actual = run(true);
                let split = plan.replacements.iter().find(|r| r.composite_name == "rime.row_norm_fwd").unwrap();
                let saved: f64 = actual.replacements.iter().map(|r| r.estimated_saved_seconds).sum();
                assert!(saved >= split.estimated_saved_seconds.max(0.0), "{label}: saved {saved} vs {}", split.estimated_saved_seconds);
            }
            for &name in want_names {
                if !plan.replacements.iter().any(|r| r.composite_name == name) {
                    let nogate = rewrite_graph_admitted(
                        graph,
                        target,
                        &RewriteOptions { use_cost_gate: false, ..RewriteOptions::default() },
                    )
                    .expect("nogate rms split rewrite");
                    let saved = nogate
                        .replacements
                        .iter()
                        .find(|r| r.composite_name == "rime.row_norm_fwd")
                        .map(|r| r.estimated_saved_seconds);
                    panic!(
                        "[{label}] expected replacement {name}, got {:?} (use_cost_gate=false -> {:?}, net_saved_s={saved:?})",
                        plan.replacements.iter().map(|r| &r.composite_name).collect::<Vec<_>>(),
                        nogate.replacements.iter().map(|r| &r.composite_name).collect::<Vec<_>>(),
                    );
                }
            }
            for rep in &plan.replacements {
                let plan_resp = plan_replacement_for(target, rep, FusionMode::Standalone).unwrap().expect("rms split replacement must plan");
                #[cfg(not(miri))]
                {
                    let creq = CompileKernelRequest {
                        target,
                        backend_config: plan_resp.backend_config,
                        operands: rep
                            .operands
                            .iter()
                            .map(|s| TensorDesc {
                                dtype: fusion_dtype_to_wire(s.dtype).unwrap(),
                                dims: s.composite_dims.clone(),
                                minor_to_major: row_major_layout(s.composite_dims.len()),
                            })
                            .collect(),
                        results: rep
                            .results
                            .iter()
                            .map(|s| TensorDesc {
                                dtype: fusion_dtype_to_wire(s.dtype).unwrap(),
                                dims: s.composite_dims.clone(),
                                minor_to_major: row_major_layout(s.composite_dims.len()),
                            })
                            .collect(),
                        output_aliases: Vec::new(),
                        ptxas_path: None,
                        scratch_dir: None,
                    };
                    let compiled = compile_kernel(&creq)
                        .expect("rms split replacement must compile cleanly to certified PTX");
                    assert!(!compiled.launches.is_empty());
                }
            }
            plan
        };
        let assert_all_plan_and_compile = |label: &str, graph: &Graph, want_names: &[&str]| -> RewritePlan {
            assert_all_plan_and_compile_with(label, graph, want_names, true)
        };
        fn rep_by_anchor<'a>(plan: &'a RewritePlan, anchor: NodeId, want_name: &str) -> &'a Replacement {
            let matches: Vec<&Replacement> =
                plan.replacements.iter().filter(|r| r.anchor == anchor).collect();
            assert_eq!(
                matches.len(),
                1,
                "expected exactly 1 replacement anchored at {anchor:?} ({want_name}), got {:?}",
                plan.replacements
                    .iter()
                    .map(|r| (r.anchor, &r.composite_name))
                    .collect::<Vec<_>>()
            );
            assert_eq!(matches[0].composite_name, want_name);
            matches[0]
        }
        let assert_all_plan_and_compile_declined =
            |label: &str, graph: &Graph, want_ungated: &[&str], want_gated: &[&str]| -> RewritePlan {
                let gated = rewrite_graph_admitted(graph, target, &RewriteOptions::default())
                    .expect("gated rms split rewrite");
                let mut got_gated: Vec<&str> = gated
                    .replacements
                    .iter()
                    .map(|r| r.composite_name.as_str())
                    .collect();
                let mut exp_gated = want_gated.to_vec();
                got_gated.sort_unstable();
                exp_gated.sort_unstable();
                assert_eq!(got_gated, exp_gated, "[{label}] default cost-gated admission mismatch");
                let ungated = assert_all_plan_and_compile_with(label, graph, want_ungated, false);
                let saved = ungated
                    .replacements
                    .iter()
                    .find(|r| r.composite_name == "rime.row_norm_fwd")
                    .expect("ungated split must emit rime.row_norm_fwd")
                    .estimated_saved_seconds;
                assert!(
                    saved.is_finite() && saved < 0.0,
                    "[{label}] declined split must carry finite negative measured net_saved_s, got {saved:?}"
                );
                ungated
            };

        // (i) Dense bf16 + f32-master B + grouped experts + in-graph training + escaped-msq.
        // Single N-tile `n = 128` over `18944` rows (`2 × 148 × 64`, 2 full waves on B300's 148 SMs)
        // avoids wave quantization and N-tile replay; wider multi-N-tile projections (`dense_wide`,
        // `n = 1536`) decline once compulsory L2 bounds stop hiding the replay cost.
        let split_rows = 18944u64;
        let split_n = 128u64;
        let push_rms_norm = |graph: &mut Graph, x: ValueId, sc: ValueId, eps: f64| {
            graph.push_node(
                Op::Composite {
                    name: "rime.row_norm_fwd".into(),
                    version: 1,
                    attrs: vec![
                        ("kind".into(), AttrVal::Str("rmsnorm".into())),
                        ("after_cast".into(), AttrVal::Bool(true)),
                        ("eps".into(), AttrVal::F64(eps)),
                    ],
                },
                vec![x, sc],
                vec![Shape::new(FusionDtype::Bf16, [split_rows, 1024]), Shape::new(FusionDtype::F32, [split_rows])],
            )
        };
        let push_dense_gemm = |graph: &mut Graph, lhs: ValueId, w: ValueId, n: u64| {
            graph.push_node(
                Op::Composite {
                    name: "rime.gemm".into(),
                    version: 1,
                    attrs: vec![("b_layout".into(), AttrVal::Str("kn".into()))],
                },
                vec![lhs, w],
                vec![Shape::new(FusionDtype::Bf16, [split_rows, n])],
            )
        };
        for kind in ["dense", "dense_wide", "master", "experts", "train", "train_escaped"] {
            let mut g = Graph::default();
            let (_, x) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [split_rows, 1024])]);
            let (_, sc) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::F32, [1024])]);
            let (norm_id, norm_res) = push_rms_norm(&mut g, x[0], sc[0], 1e-6);
            let y_val = norm_res[0];
            let msq_val = norm_res[1];
            match kind {
                "dense" => {
                    let (_, w) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::Bf16, [1024, split_n])]);
                    let (gemm_id, out_vals) = push_dense_gemm(&mut g, y_val, w[0], split_n);
                    let out = out_vals[0];
                    g.outputs = vec![out];
                    let p = assert_all_plan_and_compile(kind, &g, &["rime.row_norm_fwd", "rime.gemm"]);
                    assert_eq!(p.replacements.len(), 2);
                    let rn_rep = rep_by_anchor(&p, norm_id, "rime.row_norm_fwd");
                    let mm_rep = rep_by_anchor(&p, gemm_id, "rime.gemm");
                    assert!(rn_rep.attrs.iter().any(|(k, v)| k == "epilogue" && *v == AttrVal::Str("stats_only".into())));
                    assert!(rn_rep.attrs.iter().any(|(k, v)| k == "emit_msq" && *v == AttrVal::Bool(true)));
                    assert_eq!(rn_rep.results.len(), 2);
                    assert_eq!(mm_rep.operands.len(), 4);

                    // Pre-normed `checkpoint_name` path: `row_norm_fwd -> Reshape -> identity Convert(bf16->bf16) -> Reshape -> rime.gemm`
                    // must still split/fuse while keeping `norm_rep.replaced_nodes` strictly to the norm node
                    // (so `checkpoint_name` frontend attributes on the identity op never fail XLA region matching).
                    let mut cg = Graph::default();
                    let (_, cx) = cg.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [split_rows, 1024])]);
                    let (_, csc) = cg.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::F32, [1024])]);
                    let (_, cw) = cg.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::Bf16, [1024, split_n])]);
                    let (cnorm_id, cnorm_res) = push_rms_norm(&mut cg, cx[0], csc[0], 1e-5);
                    let (_, r3d) = cg.push_node(Op::Reshape, vec![cnorm_res[0]], vec![Shape::new(FusionDtype::Bf16, [2, split_rows / 2, 1024])]);
                    let (_, ckpt) = cg.push_node(Op::Convert, vec![r3d[0]], vec![Shape::new(FusionDtype::Bf16, [2, split_rows / 2, 1024])]);
                    let (_, r2d) = cg.push_node(Op::Reshape, vec![ckpt[0]], vec![Shape::new(FusionDtype::Bf16, [split_rows, 1024])]);
                    let (cgemm_id, cout_vals) = push_dense_gemm(&mut cg, r2d[0], cw[0], split_n);
                    let cout = cout_vals[0];
                    cg.outputs = vec![cout];
                    let cp = assert_all_plan_and_compile("dense_ckpt", &cg, &["rime.row_norm_fwd", "rime.gemm"]);
                    assert_eq!(cp.replacements.len(), 2);
                    assert_eq!(rep_by_anchor(&cp, cnorm_id, "rime.row_norm_fwd").replaced_nodes, vec![cnorm_id]);
                    assert_eq!(rep_by_anchor(&cp, cgemm_id, "rime.gemm").operands.len(), 4);

                    // When the checkpointed view itself escapes as a saved graph output, splitting MUST decline
                    // so the checkpointed normalized activation is preserved intact.
                    let mut saved_cg = cg.clone();
                    saved_cg.outputs = vec![cout, ckpt[0]];
                    let saved_plan = rewrite_graph_admitted(&saved_cg, target, &RewriteOptions::default())
                        .expect("saved checkpoint rewrite");
                    assert!(
                        !saved_plan.replacements.iter().any(|r| r.anchor == cnorm_id),
                        "escaping checkpoint_name view must prevent splitting row_norm_fwd"
                    );
                }
                "dense_wide" => {
                    // Multi-N-tile `[16384, 1024] @ [1024, 1536]` replays the norm across 6 N tiles
                    // without removing a launch, so the cost gate declines.
                    let (_, w) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::Bf16, [1024, 1536])]);
                    let (_, out_vals) = push_dense_gemm(&mut g, y_val, w[0], 1536);
                    g.outputs = vec![out_vals[0]];
                    let wide_plan = rewrite_graph_admitted(&g, target, &RewriteOptions::default())
                        .expect("wide dense split-norm rewrite");
                    assert!(
                        wide_plan.replacements.is_empty(),
                        "6-N-tile [{split_rows},1024]@[1024,1536] split-norm must decline: {:?}",
                        wide_plan.replacements.iter().map(|r| &r.composite_name).collect::<Vec<_>>()
                    );
                }
                "master" => {
                    // Dual-prologue composition (`prologue_a` split RMSNorm + `prologue_b`
                    // f32-master B cast) on single M-tile (`256`, zero B-replay) over deep `K=32768`
                    // wins the default cost gate and compiles to certified PTX.
                    let mut mg = Graph::default();
                    let (_, mx) = mg.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [256, 32768])]);
                    let (_, msc) = mg.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::F32, [32768])]);
                    let (mnorm_id, mnorm) = mg.push_node(
                        Op::Composite {
                            name: "rime.row_norm_fwd".into(),
                            version: 1,
                            attrs: vec![
                                ("kind".into(), AttrVal::Str("rmsnorm".into())),
                                ("after_cast".into(), AttrVal::Bool(true)),
                                ("eps".into(), AttrVal::F64(1e-6)),
                            ],
                        },
                        vec![mx[0], msc[0]],
                        vec![Shape::new(FusionDtype::Bf16, [256, 32768]), Shape::new(FusionDtype::F32, [256])],
                    );
                    let (_, wf) = mg.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::F32, [32768, split_n])]);
                    let (_, wb) = mg.push_node(Op::Convert, vec![wf[0]], vec![Shape::new(FusionDtype::Bf16, [32768, split_n])]);
                    let (mm_id, mout) = mg.push_node(
                        Op::Composite {
                            name: "rime.gemm".into(),
                            version: 1,
                            attrs: vec![("b_layout".into(), AttrVal::Str("kn".into()))],
                        },
                        vec![mnorm[0], wb[0]],
                        vec![Shape::new(FusionDtype::Bf16, [256, split_n])],
                    );
                    mg.outputs = vec![mout[0]];
                    let p = assert_all_plan_and_compile(
                        kind,
                        &mg,
                        &["rime.row_norm_fwd", "rime.gemm"],
                    );
                    assert_eq!(p.replacements.len(), 2);
                    let _ = rep_by_anchor(&p, mnorm_id, "rime.row_norm_fwd");
                    let mm_rep = rep_by_anchor(&p, mm_id, "rime.gemm");
                    assert!(mm_rep.attrs.iter().any(|(k, _)| k == "prologue_a"));
                    assert!(mm_rep.attrs.iter().any(|(k, _)| k == "prologue_b"));
                }
                "experts" => {
                    let (_, w) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::Bf16, [4, 1024, split_n])]);
                    let (_, offs) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(FusionDtype::S32, [5])]);
                    let (gmm_id, out) = g.push_node(
                        Op::Composite {
                            name: "rime.grouped_gmm".into(),
                            version: 1,
                            attrs: vec![("b_layout".into(), AttrVal::Str("kn".into()))],
                        },
                        vec![y_val, w[0], offs[0]],
                        vec![Shape::new(FusionDtype::Bf16, [split_rows, split_n])],
                    );
                    g.outputs = vec![out[0]];
                    // With CM02 tile search on `grouped_gmm`, single-N-tile `[16384, 1024] @ [4, 1024, 128]`
                    // beats standalone `row_norm_fwd` + TMA `grouped_gmm` and fuses cleanly under the cost gate.
                    let p = assert_all_plan_and_compile(
                        "experts",
                        &g,
                        &["rime.row_norm_fwd", "rime.grouped_gmm"],
                    );
                    assert_eq!(p.replacements.len(), 2);
                    let _ = rep_by_anchor(&p, norm_id, "rime.row_norm_fwd");
                    assert_eq!(rep_by_anchor(&p, gmm_id, "rime.grouped_gmm").operands.len(), 5);
                }
                "train" => {
                    let (_, w) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::Bf16, [1024, split_n])]);
                    let (_, dy) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(FusionDtype::Bf16, [split_rows, 1024])]);
                    let (gemm_id, out_vals) = push_dense_gemm(&mut g, y_val, w[0], split_n);
                    let (_, msq_2d) = g.push_node(Op::Reshape, vec![msq_val], vec![Shape::new(FusionDtype::F32, [2, split_rows / 2])]);
                    let (_, msq_1d) = g.push_node(Op::Reshape, vec![msq_2d[0]], vec![Shape::new(FusionDtype::F32, [split_rows])]);
                    let (_, bwd) = g.push_node(
                        Op::Composite {
                            name: "rime.row_norm_bwd".into(),
                            version: 1,
                            attrs: vec![
                                ("kind".into(), AttrVal::Str("rmsnorm".into())),
                                ("after_cast".into(), AttrVal::Bool(true)),
                                ("eps".into(), AttrVal::F64(1e-6)),
                            ],
                        },
                        vec![x[0], dy[0], msq_1d[0], sc[0]],
                        vec![
                            Shape::new(FusionDtype::Bf16, [split_rows, 1024]),
                            Shape::new(FusionDtype::F32, [128, 1024]),
                        ],
                    );
                    g.outputs = vec![out_vals[0], bwd[0], bwd[1]];
                    let p = assert_all_plan_and_compile(
                        "train",
                        &g,
                        &["rime.row_norm_fwd", "rime.gemm"],
                    );
                    assert_eq!(p.replacements.len(), 2);
                    let rn_rep = rep_by_anchor(&p, norm_id, "rime.row_norm_fwd");
                    let _ = rep_by_anchor(&p, gemm_id, "rime.gemm");
                    assert!(rn_rep.attrs.iter().any(|(k, v)| k == "emit_msq" && *v == AttrVal::Bool(true)));
                    assert_eq!(rn_rep.results.len(), 2);
                    assert!(rn_rep.results[0].value.is_none());
                    assert_eq!(rn_rep.results[1].value, Some(msq_val));
                }
                "train_escaped" => {
                    let (_, w) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::Bf16, [1024, split_n])]);
                    let (gemm_id, out_vals) = push_dense_gemm(&mut g, y_val, w[0], split_n);
                    g.outputs = vec![out_vals[0], msq_val];
                    let p = assert_all_plan_and_compile(kind, &g, &["rime.row_norm_fwd", "rime.gemm"]);
                    assert_eq!(p.replacements.len(), 2);
                    let rn_rep = rep_by_anchor(&p, norm_id, "rime.row_norm_fwd");
                    let _ = rep_by_anchor(&p, gemm_id, "rime.gemm");
                    assert!(rn_rep.attrs.iter().any(|(k, v)| k == "emit_msq" && *v == AttrVal::Bool(true)));
                    assert_eq!(rn_rep.results.len(), 2);
                }
                _ => unreachable!(),
            }
        }

        // (ii) HC `GatedResidual` fan-out: `row_norm_fwd(residual="injected", weight_offset=true,
        // weight_period=4)` -> shared reshape `[2048, 2048] -> [512, 8192]` feeding BOTH
        // `down+inject` `rime.gemm` AND `rime.gated_read`:
        // - On H100 (`sm_90a`, 96 settle threads, 3.35 TB/s HBM), single-N-tile `N=128` wins the
        //   cost gate (2x norm replay beats writing `[2048, 2048]`).
        // - On B300 (`sm_103a`), two-N-tile `N=260` replays the norm 3x and declines under CM02
        //   while `use_cost_gate=false` still plans and compiles all 3 kernels to B300 PTX.
        let sm90_target = sm90_target();
        let build_hc_fwd = |hc_rows: u64, down_n: u64| {
            let flat_rows = hc_rows / 4;
            let mut hcg = Graph::default();
            let (_, hc_x) = hcg.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [hc_rows, 2048])]);
            let (_, hc_w) = hcg.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::Bf16, [4, 2048])]);
            let (_, hc_br) = hcg.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::Bf16, [flat_rows, 2048])]);
            let (_, hc_inj) = hcg.push_node(Op::Parameter(3), vec![], vec![Shape::new(FusionDtype::F32, [hc_rows])]);
            let (_, hc_dw) = hcg.push_node(Op::Parameter(4), vec![], vec![Shape::new(FusionDtype::Bf16, [8192, down_n])]);
            let (_, hc_up) = hcg.push_node(Op::Parameter(5), vec![], vec![Shape::new(FusionDtype::Bf16, [flat_rows, 8192])]);
            let (hc_norm_id, hc_norm) = hcg.push_node(
                Op::Composite {
                    name: "rime.row_norm_fwd".into(),
                    version: 1,
                    attrs: vec![
                        ("kind".into(), AttrVal::Str("rmsnorm".into())),
                        ("residual".into(), AttrVal::Str("injected".into())),
                        ("weight_offset".into(), AttrVal::Bool(true)),
                        ("weight_period".into(), AttrVal::I64(4)),
                        ("inject_group_size".into(), AttrVal::I64(4)),
                        ("eps".into(), AttrVal::F64(1e-6)),
                    ],
                },
                vec![hc_x[0], hc_w[0], hc_br[0], hc_inj[0]],
                vec![
                    Shape::new(FusionDtype::Bf16, [hc_rows, 2048]),
                    Shape::new(FusionDtype::Bf16, [hc_rows, 2048]),
                    Shape::new(FusionDtype::F32, [hc_rows]),
                ],
            );
            let (_, hc_flat) = hcg.push_node(Op::Reshape, vec![hc_norm[0]], vec![Shape::new(FusionDtype::Bf16, [flat_rows, 8192])]);
            let (hc_down_id, hc_down) = hcg.push_node(
                Op::Composite {
                    name: "rime.gemm".into(),
                    version: 1,
                    attrs: vec![("b_layout".into(), AttrVal::Str("kn".into()))],
                },
                vec![hc_flat[0], hc_dw[0]],
                vec![Shape::new(FusionDtype::Bf16, [flat_rows, down_n])],
            );
            let (hc_read_id, hc_read) = hcg.push_node(
                Op::Composite {
                    name: "rime.gated_read".into(),
                    version: 1,
                    attrs: vec![
                        ("ways".into(), AttrVal::I64(4)),
                        ("backward".into(), AttrVal::Bool(false)),
                    ],
                },
                vec![hc_up[0], hc_flat[0]],
                vec![Shape::new(FusionDtype::Bf16, [flat_rows, 2048])],
            );
            hcg.outputs = vec![hc_down[0], hc_read[0], hc_norm[1]];
            (hcg, hc_norm_id, hc_down_id, hc_read_id)
        };
        let (hcg, hc_norm_id, hc_down_id, hc_read_id) = build_hc_fwd(16896, 128);
        let hc_plan = rewrite_graph_admitted(&hcg, sm90_target, &RewriteOptions::default())
            .expect("sm90 hc_fwd rms split rewrite");
        if hc_plan.replacements.len() != 3 {
            let nogate = rewrite_graph_admitted(
                &hcg,
                sm90_target,
                &RewriteOptions { use_cost_gate: false, ..RewriteOptions::default() },
            )
            .unwrap();
            let saved = nogate
                .replacements
                .iter()
                .find(|r| r.composite_name == "rime.row_norm_fwd")
                .map(|r| r.estimated_saved_seconds);
            panic!(
                "[hc_fwd sm90] expected 3 replacements, got {:?} (nogate={:?}, net_saved_s={saved:?})",
                hc_plan.replacements.iter().map(|r| &r.composite_name).collect::<Vec<_>>(),
                nogate.replacements.iter().map(|r| &r.composite_name).collect::<Vec<_>>(),
            );
        }
        for rep in &hc_plan.replacements {
            let plan_resp = plan_replacement(sm90_target, rep).unwrap().expect("sm90 hc_fwd must plan");
            #[cfg(not(miri))]
            {
                let creq = CompileKernelRequest {
                    target: sm90_target,
                    backend_config: plan_resp.backend_config,
                    operands: rep.operands.iter().map(|s| TensorDesc {
                        dtype: fusion_dtype_to_wire(s.dtype).unwrap(),
                        dims: s.composite_dims.clone(),
                        minor_to_major: row_major_layout(s.composite_dims.len()),
                    }).collect(),
                    results: rep.results.iter().map(|s| TensorDesc {
                        dtype: fusion_dtype_to_wire(s.dtype).unwrap(),
                        dims: s.composite_dims.clone(),
                        minor_to_major: row_major_layout(s.composite_dims.len()),
                    }).collect(),
                    output_aliases: Vec::new(),
                    ptxas_path: None,
                    scratch_dir: None,
                };
                assert!(!compile_kernel(&creq).expect("sm90 hc_fwd PTX").launches.is_empty());
            }
        }
        let hc_norm_rep = rep_by_anchor(&hc_plan, hc_norm_id, "rime.row_norm_fwd");
        let hc_down_rep = rep_by_anchor(&hc_plan, hc_down_id, "rime.gemm");
        let hc_read_rep = rep_by_anchor(&hc_plan, hc_read_id, "rime.gated_read");
        assert_eq!(hc_norm_rep.results.len(), 3);
        assert!(hc_norm_rep.attrs.iter().any(|(k, v)| k == "emit_msq" && *v == AttrVal::Bool(true)));
        assert!(hc_read_rep.attrs.iter().any(|(k, _)| k == "streams_prologue"));
        assert!(hc_down_rep.operands.iter().any(|s| s.composite_dims == [4224, 4]));
        assert!(hc_read_rep.operands.iter().any(|s| s.composite_dims == [4224, 4]));
        let (hcg_b300, _, _, _) = build_hc_fwd(2048, 128);
        let hc_b300_ungated = assert_all_plan_and_compile_with(
            "hc_fwd_b300",
            &hcg_b300,
            &["rime.row_norm_fwd", "rime.gemm", "rime.gated_read"],
            false,
        );
        assert_eq!(hc_b300_ungated.replacements.len(), 3);
        let (hcg_wide, _, _, _) = build_hc_fwd(2048, 260);
        let hc_wide_plan = assert_all_plan_and_compile_declined(
            "hc_fwd_2ntile",
            &hcg_wide,
            &["rime.row_norm_fwd", "rime.gemm", "rime.gated_read"],
            &[],
        );
        assert_eq!(hc_wide_plan.replacements.len(), 3);

        // (iib) Training HC fan-out (real `[2048, 2048] -> [512, 8192]` width matching `hc_fwd`
        // above) with backward `rime.gated_read` and weight-gradient `rime.grouped_tgmm`
        // (operand 0 `prologue_a` + separate operand 1 `prologue_b` check): all 4 readers absorb
        // `x * rsqrt(msq) * scale` so `row_norm_fwd` splits to `stats_only`.
        let mut tcg = Graph::default();
        let (_, tc_x) = tcg.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [2048, 2048])]);
        let (_, tc_w) = tcg.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::Bf16, [4, 2048])]);
        let (_, tc_br) = tcg.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::Bf16, [512, 2048])]);
        let (_, tc_inj) = tcg.push_node(Op::Parameter(3), vec![], vec![Shape::new(FusionDtype::F32, [2048])]);
        let (_, tc_dw) = tcg.push_node(Op::Parameter(4), vec![], vec![Shape::new(FusionDtype::Bf16, [8192, 260])]);
        let (_, tc_up) = tcg.push_node(Op::Parameter(5), vec![], vec![Shape::new(FusionDtype::Bf16, [512, 8192])]);
        let (_, tc_dr) = tcg.push_node(Op::Parameter(6), vec![], vec![Shape::new(FusionDtype::Bf16, [512, 2048])]);
        let (_, tc_ddown) = tcg.push_node(Op::Parameter(7), vec![], vec![Shape::new(FusionDtype::Bf16, [512, 260])]);
        let (_, tc_offs) = tcg.push_node(Op::Parameter(8), vec![], vec![Shape::new(FusionDtype::S32, [2])]);
        let (tc_norm_id, tc_norm) = tcg.push_node(
            Op::Composite {
                name: "rime.row_norm_fwd".into(),
                version: 1,
                attrs: vec![
                    ("kind".into(), AttrVal::Str("rmsnorm".into())),
                    ("residual".into(), AttrVal::Str("injected".into())),
                    ("weight_offset".into(), AttrVal::Bool(true)),
                    ("weight_period".into(), AttrVal::I64(4)),
                    ("inject_group_size".into(), AttrVal::I64(4)),
                    ("eps".into(), AttrVal::F64(1e-6)),
                ],
            },
            vec![tc_x[0], tc_w[0], tc_br[0], tc_inj[0]],
            vec![
                Shape::new(FusionDtype::Bf16, [2048, 2048]),
                Shape::new(FusionDtype::Bf16, [2048, 2048]),
                Shape::new(FusionDtype::F32, [2048]),
            ],
        );
        let (_, tc_flat) = tcg.push_node(Op::Bitcast, vec![tc_norm[0]], vec![Shape::new(FusionDtype::Bf16, [512, 8192])]);
        let (tc_down_id, tc_down) = tcg.push_node(
            Op::Composite {
                name: "rime.gemm".into(),
                version: 1,
                attrs: vec![("b_layout".into(), AttrVal::Str("kn".into()))],
            },
            vec![tc_flat[0], tc_dw[0]],
            vec![Shape::new(FusionDtype::Bf16, [512, 260])],
        );
        let (tc_read_id, tc_read) = tcg.push_node(
            Op::Composite {
                name: "rime.gated_read".into(),
                version: 1,
                attrs: vec![
                    ("ways".into(), AttrVal::I64(4)),
                    ("backward".into(), AttrVal::Bool(false)),
                ],
            },
            vec![tc_up[0], tc_flat[0]],
            vec![Shape::new(FusionDtype::Bf16, [512, 2048])],
        );
        let (tc_read_bwd_id, tc_read_bwd) = tcg.push_node(
            Op::Composite {
                name: "rime.gated_read".into(),
                version: 1,
                attrs: vec![
                    ("ways".into(), AttrVal::I64(4)),
                    ("backward".into(), AttrVal::Bool(true)),
                ],
            },
            vec![tc_up[0], tc_flat[0], tc_dr[0]],
            vec![
                Shape::new(FusionDtype::Bf16, [512, 8192]),
                Shape::new(FusionDtype::Bf16, [512, 8192]),
            ],
        );
        let (tc_tgmm_id, tc_tgmm) = tcg.push_node(
            Op::Composite {
                name: "rime.grouped_tgmm".into(),
                version: 1,
                attrs: vec![("output_dtype".into(), AttrVal::Str("f32".into()))],
            },
            vec![tc_flat[0], tc_ddown[0], tc_offs[0]],
            vec![Shape::new(FusionDtype::F32, [1, 8192, 260])],
        );
        tcg.outputs = vec![tc_down[0], tc_read[0], tc_read_bwd[0], tc_read_bwd[1], tc_tgmm[0], tc_norm[1], tc_norm[2]];
        let tc_plan = assert_all_plan_and_compile_declined(
            "hc_train_tgmm",
            &tcg,
            &["rime.row_norm_fwd", "rime.gemm", "rime.gated_read", "rime.gated_read", "rime.grouped_tgmm"],
            &[],
        );
        assert_eq!(tc_plan.replacements.len(), 5);
        let _ = rep_by_anchor(&tc_plan, tc_norm_id, "rime.row_norm_fwd");
        let _ = rep_by_anchor(&tc_plan, tc_down_id, "rime.gemm");
        assert!(rep_by_anchor(&tc_plan, tc_read_id, "rime.gated_read").attrs.iter().any(|(k, _)| k == "streams_prologue"));
        assert!(rep_by_anchor(&tc_plan, tc_read_bwd_id, "rime.gated_read").attrs.iter().any(|(k, _)| k == "streams_prologue"));
        assert!(rep_by_anchor(&tc_plan, tc_tgmm_id, "rime.grouped_tgmm").attrs.iter().any(|(k, _)| k == "prologue_a"));

        // Operand-1 (`prologue_b`) `rime.grouped_tgmm` weight-gradient reader.
        let mut tbg = Graph::default();
        let (_, tb_x) = tbg.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [16384, 1024])]);
        let (_, tb_w) = tbg.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::F32, [1024])]);
        let (_, tb_dy) = tbg.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::Bf16, [16384, 64])]);
        let (_, tb_offs) = tbg.push_node(Op::Parameter(3), vec![], vec![Shape::new(FusionDtype::S32, [33])]);
        let (tb_norm_id, tb_norm) = tbg.push_node(
            Op::Composite {
                name: "rime.row_norm_fwd".into(),
                version: 1,
                attrs: vec![
                    ("kind".into(), AttrVal::Str("rmsnorm".into())),
                    ("eps".into(), AttrVal::F64(1e-6)),
                ],
            },
            vec![tb_x[0], tb_w[0]],
            vec![
                Shape::new(FusionDtype::Bf16, [16384, 1024]),
                Shape::new(FusionDtype::F32, [16384]),
            ],
        );
        let (tb_tgmm_id, tb_tgmm) = tbg.push_node(
            Op::Composite {
                name: "rime.grouped_tgmm".into(),
                version: 1,
                attrs: vec![("output_dtype".into(), AttrVal::Str("f32".into()))],
            },
            vec![tb_dy[0], tb_norm[0], tb_offs[0]],
            vec![Shape::new(FusionDtype::F32, [32, 64, 1024])],
        );
        tbg.outputs = vec![tb_tgmm[0], tb_norm[1]];
        // Single-M-tile (`M=64`) 32-group `[16384, 64]^T @ [16384, 1024]` fills two full waves
        // across H100 (`32 * 8 = 256` tiles, 8 K-steps/tile) with zero replay, so absorbing
        // `row_norm_fwd` into `grouped_tgmm` `prologue_b` wins the cost gate on H100 (`sm_90a`)
        // and compiles cleanly to B300 PTX (`use_cost_gate=false`).
        let tb_plan = rewrite_graph_admitted(&tbg, sm90_target, &RewriteOptions::default())
            .expect("sm90 tgmm_prologue_b rewrite");
        assert_eq!(tb_plan.replacements.len(), 2, "[tgmm_prologue_b sm90] got {:?}", tb_plan.replacements.iter().map(|r| &r.composite_name).collect::<Vec<_>>());
        let _ = rep_by_anchor(&tb_plan, tb_norm_id, "rime.row_norm_fwd");
        assert!(rep_by_anchor(&tb_plan, tb_tgmm_id, "rime.grouped_tgmm").attrs.iter().any(|(k, _)| k == "prologue_b"));
        let tb_b300 = assert_all_plan_and_compile_with(
            "tgmm_prologue_b_b300",
            &tbg,
            &["rime.row_norm_fwd", "rime.grouped_tgmm"],
            false,
        );
        assert_eq!(tb_b300.replacements.len(), 2);

        // Dense forward + weight-gradient `rime.grouped_tgmm` training fan-out (`[18944, 1024] ->
        // [18944, split_n]`): replaying RMSNorm through both `rime.gemm` and software-staged
        // `grouped_tgmm` loses TMA on the weight gradient and declines under default cost gating,
        // while ungated planning emits all three replacements and compiles cleanly to B300 PTX.
        let mut wg = Graph::default();
        let (_, wx) = wg.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [split_rows, 1024])]);
        let (_, wsc) = wg.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::F32, [1024])]);
        let (_, ww) = wg.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::Bf16, [1024, split_n])]);
        let (_, wdy) = wg.push_node(Op::Parameter(3), vec![], vec![Shape::new(FusionDtype::Bf16, [split_rows, split_n])]);
        let (_, woffs) = wg.push_node(Op::Parameter(4), vec![], vec![Shape::new(FusionDtype::S32, [2])]);
        let (wnorm_id, wnorm) = push_rms_norm(&mut wg, wx[0], wsc[0], 1e-6);
        let (wfwd_id, wfwd_vals) = push_dense_gemm(&mut wg, wnorm[0], ww[0], split_n);
        let (wtgmm_id, wtgmm) = wg.push_node(
            Op::Composite {
                name: "rime.grouped_tgmm".into(),
                version: 1,
                attrs: vec![("output_dtype".into(), AttrVal::Str("f32".into()))],
            },
            vec![wnorm[0], wdy[0], woffs[0]],
            vec![Shape::new(FusionDtype::F32, [1, 1024, split_n])],
        );
        wg.outputs = vec![wfwd_vals[0], wtgmm[0], wnorm[1]];
        let w_plan = assert_all_plan_and_compile_declined(
            "weights_gemm_tgmm",
            &wg,
            &["rime.row_norm_fwd", "rime.gemm", "rime.grouped_tgmm"],
            &[],
        );
        assert_eq!(w_plan.replacements.len(), 3);
        let _ = rep_by_anchor(&w_plan, wnorm_id, "rime.row_norm_fwd");
        let _ = rep_by_anchor(&w_plan, wfwd_id, "rime.gemm");
        assert!(rep_by_anchor(&w_plan, wtgmm_id, "rime.grouped_tgmm").attrs.iter().any(|(k, _)| k == "prologue_a"));

        // Gated-read quoted-vs-emitted parity on B300 BF16 `[512, 256]` (4 streams) for both
        // bare and cotangent-hooked backward consumers: `rms_split_fusion` must quote the exact
        // Stage-4-emitted thread geometry (1 warp for bare hookless BF16; ranked multi-warp when
        // hooked) and account for pre-existing backward cotangent hooks on the baseline.
        {
            use crate::stage4_rows::Stage4RowsPlan;
            use rime_facts::TargetSm;
            use rime_ptx::codegen::cost::{
                RowPriceSpec, gated_read_price_opts, resolve_row_plan_seconds, row_plan_seconds,
            };
            use rime_ptx::codegen::hooks::{Binary, Builder, Dtype as HookDtype};
            use rime_ptx::codegen::legalize::NvidiaTargetFacts;
            use rime_ptx::codegen::reduction::ReductionIoDType;
            use rime_ptx::codegen::rows::{
                GateActivation, GateForm, GatedReadHooks, GatedReadSpec, ResidualMode,
                RowNormEpilogue, RowNormKind, RowNormPriceOpts, RowNormSpec,
            };

            let facts = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
            let cot_prog = {
                let mut hb = Builder::new(4);
                let l0 = hb.lane(0).unwrap();
                let l1 = hb.lane(1).unwrap();
                let l2 = hb.lane(2).unwrap();
                let l3 = hb.lane(3).unwrap();
                let s01 = hb.binary(Binary::Add, l0, l1).unwrap();
                let s23 = hb.binary(Binary::Add, l2, l3).unwrap();
                let sum = hb.binary(Binary::Add, s01, s23).unwrap();
                hb.output(sum, HookDtype::Bf16).unwrap();
                hb.finish().unwrap()
            };

            let base_norm_spec = RowNormSpec {
                target_sm: TargetSm::Sm103a, kind: RowNormKind::RmsNorm, io_dtype: ReductionIoDType::Bf16,
                residual: ResidualMode::None, gate_form: GateForm::None, gate_activation: GateActivation::Silu,
                epilogue: RowNormEpilogue::Plain, has_weight: true, has_bias: false, weight_offset: false,
                after_cast: false, inverse_rounded: false, weight_first: false, weight_period: 4,
                inject_group_size: 1, has_stream_cotangent: false, accurate: false, uses_pdl: false,
                threads_per_block: 0, row_width_hint: 256,
            };
            let (_, plain_norm_s) = resolve_row_plan_seconds(
                RowPriceSpec::RowNorm {
                    spec: base_norm_spec,
                    backward: false,
                    fixed_ctas: None,
                    opts: RowNormPriceOpts::default(),
                },
                2048,
                256,
                &facts,
            )
            .unwrap();
            let (_, stats_norm_s) = resolve_row_plan_seconds(
                RowPriceSpec::RowNorm {
                    spec: RowNormSpec {
                        epilogue: RowNormEpilogue::StatsOnly,
                        has_weight: false,
                        weight_period: 1,
                        ..base_norm_spec
                    },
                    backward: false,
                    fixed_ctas: None,
                    opts: RowNormPriceOpts { emit_msq: true, ..Default::default() },
                },
                2048,
                256,
                &facts,
            )
            .unwrap();

            let mut decoded_bare_threads = Vec::new();
            for with_cotangent in [false, true] {
                let mut bg = Graph::default();
                let (_, bx) = bg.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [2048, 256])]);
                let (_, bw_w) = bg.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::Bf16, [4, 256])]);
                let (_, bup) = bg.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::Bf16, [512, 1024])]);
                let (_, bdr) = bg.push_node(Op::Parameter(3), vec![], vec![Shape::new(FusionDtype::Bf16, [512, 256])]);
                let (bnorm_id, bnorm) = bg.push_node(
                    Op::Composite {
                        name: "rime.row_norm_fwd".into(),
                        version: 1,
                        attrs: vec![
                            ("kind".into(), AttrVal::Str("rmsnorm".into())),
                            ("weight_period".into(), AttrVal::I64(4)),
                            ("eps".into(), AttrVal::F64(1e-6)),
                        ],
                    },
                    vec![bx[0], bw_w[0]],
                    vec![
                        Shape::new(FusionDtype::Bf16, [2048, 256]),
                        Shape::new(FusionDtype::F32, [2048]),
                    ],
                );
                let (_, bflat) = bg.push_node(Op::Bitcast, vec![bnorm[0]], vec![Shape::new(FusionDtype::Bf16, [512, 1024])]);
                let mut gr_attrs = vec![
                    ("ways".into(), AttrVal::I64(4)),
                    ("backward".into(), AttrVal::Bool(true)),
                ];
                let gr_res_shapes = if with_cotangent {
                    gr_attrs.push(("hook".into(), AttrVal::Str(cot_prog.canonical())));
                    gr_attrs.push(("hook_outs".into(), AttrVal::Str("row".into())));
                    vec![
                        Shape::new(FusionDtype::Bf16, [512, 1024]),
                        Shape::new(FusionDtype::Bf16, [512, 256]),
                    ]
                } else {
                    vec![
                        Shape::new(FusionDtype::Bf16, [512, 1024]),
                        Shape::new(FusionDtype::Bf16, [512, 1024]),
                    ]
                };
                let (bgr_id, bgr) = bg.push_node(
                    Op::Composite {
                        name: "rime.gated_read".into(),
                        version: 1,
                        attrs: gr_attrs.clone(),
                    },
                    vec![bup[0], bflat[0], bdr[0]],
                    gr_res_shapes.clone(),
                );
                bg.outputs = vec![bgr[0], bgr[1], bnorm[1]];

                // 1. Stage 4 emitted geometry for the bare consumer before split-norm fusion.
                let bare_rep = Replacement {
                    anchor: bgr_id,
                    replaced_nodes: vec![bgr_id],
                    composite_name: "rime.gated_read".into(),
                    attrs: gr_attrs,
                    operands: vec![
                        SlotShape::bound(bup[0], FusionDtype::Bf16, vec![512, 1024]),
                        SlotShape::bound(bflat[0], FusionDtype::Bf16, vec![512, 1024]),
                        SlotShape::bound(bdr[0], FusionDtype::Bf16, vec![512, 256]),
                    ],
                    results: bgr
                        .iter()
                        .zip(&gr_res_shapes)
                        .map(|(&v, s)| SlotShape::bound(v, s.dtype, s.dims.clone()))
                        .collect(),
                    estimated_saved_seconds: 0.0,
                    model_flops: 0.0,
                    hardware_flops: 0.0,
                };
                let bare_resp = plan_replacement(target, &bare_rep)
                    .unwrap()
                    .expect("bare gated_read backward must plan");
                let (Stage4RowsPlan::GatedRead { spec: bare_emitted, cotangent: bare_cot, .. }, _, _) =
                    Stage4RowsPlan::decode(&bare_resp.backend_config).unwrap()
                else {
                    panic!("expected Stage4RowsPlan::GatedRead for bare consumer");
                };
                assert_eq!(bare_cot.is_some(), with_cotangent);
                if !with_cotangent {
                    assert_eq!(bare_emitted.threads_per_block, 32, "bare hookless BF16 D=256 must emit 1 warp");
                }
                decoded_bare_threads.push(bare_emitted.threads_per_block);

                // 2. Stage 5 rewrite + Stage 4 emitted geometry for the fused consumer.
                let plan = assert_all_plan_and_compile_with(
                    if with_cotangent { "gated_read_bwd_hooked_256" } else { "gated_read_bwd_bare_256" },
                    &bg,
                    &["rime.row_norm_fwd", "rime.gated_read"],
                    false,
                );
                assert_eq!(plan.replacements.len(), 2);
                let norm_rep = rep_by_anchor(&plan, bnorm_id, "rime.row_norm_fwd");
                let gr_rep = rep_by_anchor(&plan, bgr_id, "rime.gated_read");
                let fused_resp = plan_replacement(target, gr_rep)
                    .unwrap()
                    .expect("fused gated_read backward must plan");
                let (Stage4RowsPlan::GatedRead { spec: fused_emitted, streams_prologue, cotangent: fused_cot }, _, _) =
                    Stage4RowsPlan::decode(&fused_resp.backend_config).unwrap()
                else {
                    panic!("expected Stage4RowsPlan::GatedRead for fused consumer");
                };
                assert!(streams_prologue.is_some());
                assert_eq!(fused_cot.is_some(), with_cotangent);

                // 3. Quoted plans (from unresolved threads=0) must match Stage 4 emitted geometry
                //    and reproduce `rms_split_fusion`'s reported `estimated_saved_seconds` exactly,
                //    pricing the actual cotangent hook output bytes rather than a full `d_streams` store.
                let unpinned = GatedReadSpec { threads_per_block: 0, ..bare_emitted };
                let bare_opts = gated_read_price_opts(
                    GatedReadHooks {
                        streams_prologue: None,
                        cotangent: bare_cot.as_ref().map(|(p, o)| (p, o.as_slice())),
                    },
                    4,
                    512,
                    256,
                );
                let fused_opts = gated_read_price_opts(
                    GatedReadHooks {
                        streams_prologue: streams_prologue.as_ref(),
                        cotangent: fused_cot.as_ref().map(|(p, o)| (p, o.as_slice())),
                    },
                    4,
                    512,
                    256,
                );
                if with_cotangent {
                    assert_eq!(bare_opts.cotangent_out_bytes_per_elem, Some(2));
                    assert_eq!(fused_opts.cotangent_out_bytes_per_elem, Some(2));
                } else {
                    assert_eq!(bare_opts.cotangent_out_bytes_per_elem, None);
                }
                let (q_bare, q_bare_s) = resolve_row_plan_seconds(
                    RowPriceSpec::GatedRead(unpinned, bare_opts),
                    512,
                    256,
                    &facts,
                )
                .unwrap();
                let (q_fused, q_fused_s) = resolve_row_plan_seconds(
                    RowPriceSpec::GatedRead(unpinned, fused_opts),
                    512,
                    256,
                    &facts,
                )
                .unwrap();
                assert_eq!(q_bare.requested_threads(), bare_emitted.threads_per_block);
                assert_eq!(q_fused.requested_threads(), fused_emitted.threads_per_block);
                assert_eq!(
                    q_bare_s,
                    row_plan_seconds(RowPriceSpec::GatedRead(bare_emitted, bare_opts), 512, 256, &facts).unwrap()
                );
                assert_eq!(
                    q_fused_s,
                    row_plan_seconds(RowPriceSpec::GatedRead(fused_emitted, fused_opts), 512, 256, &facts).unwrap()
                );
                if with_cotangent {
                    let full_dstreams_s = row_plan_seconds(
                        RowPriceSpec::GatedRead(
                            bare_emitted,
                            rime_ptx::codegen::rows::GatedReadPriceOpts {
                                has_hooks: true,
                                ..Default::default()
                            },
                        ),
                        512,
                        256,
                        &facts,
                    )
                    .unwrap();
                    assert!(
                        q_bare_s < full_dstreams_s,
                        "BF16 Row cotangent hook must quote strictly cheaper than full 4-way d_streams ({q_bare_s} vs {full_dstreams_s})"
                    );
                }
                let expected_net_saved = (plain_norm_s - stats_norm_s) - (q_fused_s - q_bare_s);
                assert!(
                    (norm_rep.estimated_saved_seconds - expected_net_saved).abs() < 1e-12,
                    "with_cotangent={with_cotangent}: quoted net_saved_s {} != Stage-4 reconciled quote {expected_net_saved}",
                    norm_rep.estimated_saved_seconds
                );
            }
            assert_eq!(decoded_bare_threads.len(), 2);
        }

        // TGMM prologue planning & pricing check: threading `hooks.reads()` disables TMA on both
        // operands for single and split-pair sums, and quotes strictly higher latency as tile
        // replay grows; deterministic split pinning applies equally to bare and fused plans.
        {
            use rime_ptx::codegen::cost::gemm_product_seconds;
            use rime_ptx::codegen::gemm::epilogue::GemmEpilogueScales;
            use rime_ptx::codegen::gemm::grouped::{
                GroupedGemmSpec, plan_grouped_tgmm_called, plan_grouped_tgmm_pair,
            };
            use rime_ptx::codegen::gemm::hooked::{Hooks, Read, Stored};
            use rime_ptx::codegen::gemm::plan::{
                GemmEpilogue, GemmGatherMode, GemmKernelKind, GemmOutputDType, GemmPlanRequest,
                GemmScaleMode,
            };
            use rime_ptx::codegen::hooks::{Axis, Binary, Builder, Dtype as HookDtype, Index};
            use rime_ptx::codegen::ir::MmaDType;
            use rime_ptx::codegen::legalize::NvidiaTargetFacts;
            use rime_facts::TargetSm;

            let facts = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
            let pro = {
                let mut pb = Builder::new(1);
                let l0 = pb.lane(0).unwrap();
                let s0 = pb
                    .side(HookDtype::F32, Index { group: false, row: Axis::EACH, col: Axis::Broadcast })
                    .unwrap();
                let y = pb.binary(Binary::Mul, l0, s0).unwrap();
                pb.output(y, HookDtype::Bf16).unwrap();
                pb.finish().unwrap()
            };
            let ep = {
                let mut eb = Builder::new(1);
                let l0 = eb.lane(0).unwrap();
                let half = eb.constant(0.5).unwrap();
                let y = eb.binary(Binary::Mul, l0, half).unwrap();
                eb.output(y, HookDtype::Bf16).unwrap();
                eb.finish().unwrap()
            };
            let read_a = Read { stored: Stored::Elements(MmaDType::Bf16), program: &pro };
            let make_req = |k: u32, gather_mode: GemmGatherMode| GemmPlanRequest {
                kind: GemmKernelKind::GroupedTgmm,
                dtype: MmaDType::Bf16,
                output_dtype: GemmOutputDType::Bf16,
                epilogue: GemmEpilogue::Plain,
                scale_mode: GemmScaleMode::None,
                gather_mode,
                m: 4096,
                n: 128,
                k,
                groups: 4,
                accumulate: false,
                tiled_scales: false,
                persistent: true,
                uses_pdl: false,
                uses_clc: false,
                accurate: false,
                requested_tile_m: 0,
                requested_tile_n: 0,
                requested_tile_k: 0,
                requested_stages: 0,
                requested_splits: 0,
            };
            let make_spec = |req: GemmPlanRequest| GroupedGemmSpec {
                target_sm: TargetSm::Sm103a,
                req,
                b_kn: false,
                b_parts: 1,
                epilogue_scales: GemmEpilogueScales::default(),
                input_tiled_scales: false,
                round_pre_act: false,
            };
            // Size above B300's 321 FLOPs/B ridge point and wave width (`M=16384, N=4096`, `K=512` vs `K=1024`)
            // so quotes are compute/schedule-bound rather than DRAM-tail-bound and replay grows across waves.
            let req_small = GemmPlanRequest { m: 16384, n: 4096, ..make_req(512, GemmGatherMode::None) };
            let req_wide = GemmPlanRequest { m: 16384, n: 4096, ..make_req(1024, GemmGatherMode::None) };
            let hooks_a = Hooks { epilogue: None, a: Some(read_a), b: None };
            let bare_s_p = plan_grouped_tgmm_called(make_spec(req_small), facts, Hooks::default()).unwrap();
            let hook_s_p = plan_grouped_tgmm_called(make_spec(req_small), facts, hooks_a).unwrap();
            let bare_w_p = plan_grouped_tgmm_called(make_spec(req_wide), facts, Hooks::default()).unwrap();
            let hook_w_p = plan_grouped_tgmm_called(make_spec(req_wide), facts, hooks_a).unwrap();
            // Hooked A stages MN-major (`uses_tma == false`) while unhooked B retains hardware TMA (`b_uses_tma == true`).
            assert!(!hook_s_p.launch_plan.unwrap().uses_tma && hook_s_p.launch_plan.unwrap().b_uses_tma);
            assert!(bare_s_p.launch_plan.unwrap().uses_tma && bare_s_p.launch_plan.unwrap().b_uses_tma);
            let d_small = gemm_product_seconds(
                &req_small,
                &hook_s_p.launch_plan.unwrap(),
                &facts,
                false,
                hooks_a,
                false,
            )
            .unwrap()
            .unwrap()
                - gemm_product_seconds(&req_small, &bare_s_p.launch_plan.unwrap(), &facts, false, Hooks::default(), false).unwrap().unwrap();
            let d_wide = gemm_product_seconds(
                &req_wide,
                &hook_w_p.launch_plan.unwrap(),
                &facts,
                false,
                hooks_a,
                false,
            )
            .unwrap()
            .unwrap()
                - gemm_product_seconds(&req_wide, &bare_w_p.launch_plan.unwrap(), &facts, false, Hooks::default(), false).unwrap().unwrap();
            assert!(d_small > 0.0, "hooked TGMM MN-major hook quote must exceed bare TMA: {d_small}");
            assert!(d_wide > d_small, "hooked TGMM replay penalty must grow with tiles_n: {d_wide} vs {d_small}");

            // Hooked B element count (`valid_b`) scales with `ceil(N / tile_m)`, not `G * ceil(N / tile_m)`:
            // each token belongs to one group, so at fixed `M, N=128, K=128` increasing `G` from 1 to 64
            // must not inflate the B-hooked quote delta by 64x.
            let hooks_b = Hooks { epilogue: None, a: None, b: Some(read_a) };
            let req_g1 = GemmPlanRequest { groups: 1, ..req_small };
            let req_g64 = GemmPlanRequest { groups: 64, ..req_small };
            let bare_g1 = plan_grouped_tgmm_called(make_spec(req_g1), facts, Hooks::default()).unwrap();
            let hook_g1 = plan_grouped_tgmm_called(make_spec(req_g1), facts, hooks_b).unwrap();
            let bare_g64 = plan_grouped_tgmm_called(make_spec(req_g64), facts, Hooks::default()).unwrap();
            let hook_g64 = plan_grouped_tgmm_called(make_spec(req_g64), facts, hooks_b).unwrap();
            assert!(hook_g1.launch_plan.unwrap().uses_tma && !hook_g1.launch_plan.unwrap().b_uses_tma);
            assert!(hook_g64.launch_plan.unwrap().uses_tma && !hook_g64.launch_plan.unwrap().b_uses_tma);
            let db_g1 = gemm_product_seconds(
                &req_g1,
                &hook_g1.launch_plan.unwrap(),
                &facts,
                false,
                hooks_b,
                false,
            )
            .unwrap()
            .unwrap()
                - gemm_product_seconds(&req_g1, &bare_g1.launch_plan.unwrap(), &facts, false, Hooks::default(), false).unwrap().unwrap();
            let db_g64 = gemm_product_seconds(
                &req_g64,
                &hook_g64.launch_plan.unwrap(),
                &facts,
                false,
                hooks_b,
                false,
            )
            .unwrap()
            .unwrap()
                - gemm_product_seconds(&req_g64, &bare_g64.launch_plan.unwrap(), &facts, false, Hooks::default(), false).unwrap().unwrap();
            assert!(db_g1 > 0.0 && db_g64 > 0.0 && db_g64 <= db_g1 * 2.0,
                "B-hooked quote delta must not multiply by G=64: g1={db_g1} g64={db_g64}");

            // Split-K pair sums with hooked A and gathered B (`GatheredSteps`) keep hooked A off
            // TMA (`uses_tma == false`) while unhooked gathered B uses hardware `TMA gather4` (`b_uses_tma == true`).
            let req_pair = GemmPlanRequest { groups: 1, ..make_req(128, GemmGatherMode::GatheredSteps) };
            let pair = plan_grouped_tgmm_pair(
                make_spec(req_pair),
                facts,
                Hooks { epilogue: Some(&ep), a: Some(read_a), b: None },
            )
            .unwrap()
            .expect("GatheredSteps M=4096 N=K=128 G=1 epilogue auto-splits into pair");
            assert!(!pair.sums.launch_plan.unwrap().uses_tma && pair.sums.launch_plan.unwrap().b_uses_tma);

            // Deterministic split pinning must pin BOTH bare and fused (no fictitious bare pair):
            // an omitted `requested_splits` under `deterministic=true` must produce the exact same
            // decision and saved-seconds estimate as an explicit `requested_splits=1`.
            let make_det_graph = |explicit_split_1: bool| {
                let mut dg = Graph::default();
                let (_, dx) = dg.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [4096, 128])]);
                let (_, dw) = dg.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::F32, [128])]);
                let (_, db) = dg.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::Bf16, [4096, 128])]);
                let (_, doffs) = dg.push_node(Op::Parameter(3), vec![], vec![Shape::new(FusionDtype::S32, [5])]);
                let (_, dgath) = dg.push_node(Op::Parameter(4), vec![], vec![Shape::new(FusionDtype::S32, [4096])]);
                let (_, dnorm) = dg.push_node(
                    Op::Composite {
                        name: "rime.row_norm_fwd".into(),
                        version: 1,
                        attrs: vec![
                            ("kind".into(), AttrVal::Str("rmsnorm".into())),
                            ("eps".into(), AttrVal::F64(1e-6)),
                        ],
                    },
                    vec![dx[0], dw[0]],
                    vec![Shape::new(FusionDtype::Bf16, [4096, 128]), Shape::new(FusionDtype::F32, [4096])],
                );
                let mut tattrs = vec![
                    ("gather_mode".into(), AttrVal::Str("gathered_steps".into())),
                    ("hook".into(), AttrVal::Str(ep.canonical())),
                ];
                if explicit_split_1 {
                    tattrs.push(("requested_splits".into(), AttrVal::I64(1)));
                }
                let (_, dtgmm) = dg.push_node(
                    Op::Composite { name: "rime.grouped_tgmm".into(), version: 1, attrs: tattrs },
                    vec![dnorm[0], db[0], doffs[0], dgath[0]],
                    vec![Shape::new(FusionDtype::Bf16, [4, 128, 128])],
                );
                dg.outputs = vec![dtgmm[0], dnorm[1]];
                dg
            };
            let det_opts = RewriteOptions {
                deterministic: true,
                use_cost_gate: false,
                ..RewriteOptions::default()
            };
            let det_auto = rewrite_graph_admitted(&make_det_graph(false), target, &det_opts).unwrap();
            let det_explicit = rewrite_graph_admitted(&make_det_graph(true), target, &det_opts).unwrap();
            assert_eq!(det_auto.replacements.len(), 2);
            assert_eq!(det_explicit.replacements.len(), 2);
            let auto_saved = det_auto
                .replacements
                .iter()
                .find(|r| r.composite_name == "rime.row_norm_fwd")
                .unwrap()
                .estimated_saved_seconds;
            let explicit_saved = det_explicit
                .replacements
                .iter()
                .find(|r| r.composite_name == "rime.row_norm_fwd")
                .unwrap()
                .estimated_saved_seconds;
            assert!(
                (auto_saved - explicit_saved).abs() < 1e-12,
                "deterministic TGMM bare vs fused must both pin splits=1: auto={auto_saved} vs explicit={explicit_saved}",
            );
            let det_tgmm = det_auto
                .replacements
                .iter()
                .find(|r| r.composite_name == "rime.grouped_tgmm")
                .unwrap();
            assert!(
                det_tgmm
                    .attrs
                    .iter()
                    .any(|(k, v)| k == "requested_splits" && *v == AttrVal::I64(1)),
                "deterministic TGMM split replacement must pin requested_splits=1"
            );
        }

        // (iii) Precision preservation: `accurate=true` RMSNorm must propagate `accurate=true` to
        // consumers rematerializing `rsqrt(msq)`.
        let mut ag = Graph::default();
        let (_, ax) = ag.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [split_rows, 1024])]);
        let (_, asc) = ag.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::F32, [1024])]);
        let (_, aw) = ag.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::Bf16, [1024, split_n])]);
        let (_, anorm) = ag.push_node(
            Op::Composite {
                name: "rime.row_norm_fwd".into(),
                version: 1,
                attrs: vec![
                    ("kind".into(), AttrVal::Str("rmsnorm".into())),
                    ("accurate".into(), AttrVal::Bool(true)),
                    ("eps".into(), AttrVal::F64(1e-6)),
                ],
            },
            vec![ax[0], asc[0]],
            vec![
                Shape::new(FusionDtype::Bf16, [split_rows, 1024]),
                Shape::new(FusionDtype::F32, [split_rows]),
            ],
        );
        let (_, aout) = ag.push_node(
            Op::Composite {
                name: "rime.gemm".into(),
                version: 1,
                attrs: vec![
                    ("b_layout".into(), AttrVal::Str("kn".into())),
                    ("accurate".into(), AttrVal::Bool(false)),
                ],
            },
            vec![anorm[0], aw[0]],
            vec![Shape::new(FusionDtype::Bf16, [split_rows, split_n])],
        );
        ag.outputs = vec![aout[0]];
        let aplan = assert_all_plan_and_compile("accurate", &ag, &["rime.row_norm_fwd", "rime.gemm"]);
        assert!(
            aplan.replacements[1]
                .attrs
                .iter()
                .any(|(k, v)| k == "accurate" && *v == AttrVal::Bool(true)),
            "accurate=true RMSNorm must propagate accurate=true to consumer GEMM: {:?}",
            aplan.replacements[1].attrs
        );

        // (iv) Dtype-changing `Op::Bitcast` (`bf16 -> f16`) is NOT a shape-only view and must NOT
        // be traversed or deleted by `rms_split_fusion`.
        let mut bg = Graph::default();
        let (_, bx) = bg.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [512, 1024])]);
        let (_, bsc) = bg.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::Bf16, [1024])]);
        let (_, bw) = bg.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::F16, [1024, split_n])]);
        let (_, bnorm) = bg.push_node(
            Op::Composite {
                name: "rime.row_norm_fwd".into(),
                version: 1,
                attrs: vec![
                    ("kind".into(), AttrVal::Str("rmsnorm".into())),
                    ("eps".into(), AttrVal::F64(1e-6)),
                ],
            },
            vec![bx[0], bsc[0]],
            vec![
                Shape::new(FusionDtype::Bf16, [512, 1024]),
                Shape::new(FusionDtype::F32, [512]),
            ],
        );
        let (_, bcast) = bg.push_node(Op::Bitcast, vec![bnorm[0]], vec![Shape::new(FusionDtype::F16, [512, 1024])]);
        let (_, bout) = bg.push_node(
            Op::Composite {
                name: "rime.gemm".into(),
                version: 1,
                attrs: vec![("b_layout".into(), AttrVal::Str("kn".into()))],
            },
            vec![bcast[0], bw[0]],
            vec![Shape::new(FusionDtype::F16, [512, split_n])],
        );
        bg.outputs = vec![bout[0]];
        let bplan = rewrite_graph_admitted(&bg, target, &RewriteOptions::default()).unwrap();
        assert!(
            bplan.replacements.is_empty(),
            "dtype-changing Bitcast must block rms_split, got {:?}",
            bplan.replacements
        );

        // (v) Cost-gate losing case: 4-way wide GEMM fan-out (`[512, 1024] @ [1024, 4096]` x 4)
        // sharing one `row_norm_fwd`. Pricing the full group ONCE sums all 4 consumers' non-TMA
        // staging penalties against the single eliminated `y` write (`net_saved <= 0`, rejected
        // under `use_cost_gate = true`, while `use_cost_gate = false` splits all 5 composites).
        let mut lg = Graph::default();
        let (_, lx) = lg.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [512, 1024])]);
        let (_, lsc) = lg.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::Bf16, [1024])]);
        let (_, lnorm) = lg.push_node(
            Op::Composite {
                name: "rime.row_norm_fwd".into(),
                version: 1,
                attrs: vec![
                    ("kind".into(), AttrVal::Str("rmsnorm".into())),
                    ("eps".into(), AttrVal::F64(1e-6)),
                ],
            },
            vec![lx[0], lsc[0]],
            vec![
                Shape::new(FusionDtype::Bf16, [512, 1024]),
                Shape::new(FusionDtype::F32, [512]),
            ],
        );
        let mut louts = Vec::with_capacity(4);
        for p_idx in 0..4u32 {
            let (_, lw) = lg.push_node(
                Op::Parameter(2 + p_idx),
                vec![],
                vec![Shape::new(FusionDtype::Bf16, [1024, 4096])],
            );
            let (_, lout) = lg.push_node(
                Op::Composite {
                    name: "rime.gemm".into(),
                    version: 1,
                    attrs: vec![("b_layout".into(), AttrVal::Str("kn".into()))],
                },
                vec![lnorm[0], lw[0]],
                vec![Shape::new(FusionDtype::Bf16, [512, 4096])],
            );
            louts.push(lout[0]);
        }
        lg.outputs = louts;
        let lplan_gated = rewrite_graph_admitted(&lg, target, &RewriteOptions::default()).unwrap();
        assert!(
            lplan_gated.replacements.is_empty(),
            "unprofitable 4-way wide-GEMM fan-out split must be rejected by whole-group cost gate: {:?}",
            lplan_gated.replacements
        );
        // Isolate the group cost gate. Standalone admission has no
        // independent library deferral that could hide a legal fusion.
        let structural = |graph: &Graph, device, use_cost_gate| {
            rewrite_graph_admitted_standalone_with(
                graph, device, &RewriteOptions { use_cost_gate, ..RewriteOptions::default() },
                |_, _| true,
            ).unwrap()
        };
        assert!(structural(&lg, target, true).replacements.is_empty());
        let lplan_ungated = structural(&lg, target, false);
        assert_eq!(lplan_ungated.replacements.len(), 5);

        // (vi) Row 20591: wide Hopper 32768x2560x4096 RMSNorm (`weight_offset=true`,
        // `after_cast=false`, `x` bf16, `scale` f32) feeding forward `rime.gemm` + backward
        // `rime.grouped_tgmm` MUST be rejected by the cost gate on H100 (`sm_90a`) so wide
        // training layers stay on bare hardware TMA + standalone RMSNorm.
        let h100_target = DeviceTarget {
            sm_major: 9,
            sm_minor: 0,
            arch_suffix: ArchSuffix::Accelerated,
            sm_count: 132,
            clock_mhz: 1980,
            smem_per_block_optin: 227 * 1024,
            l2_bytes: 50 * 1024 * 1024,
            driver_ptx_major: 8,
            driver_ptx_minor: 6,
        };
        let mut hg = Graph::default();
        let (_, hx) = hg.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [32768, 2560])]);
        let (_, hsc) = hg.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::F32, [2560])]);
        let (_, hw) = hg.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::Bf16, [2560, 4096])]);
        let (_, hdy) = hg.push_node(Op::Parameter(3), vec![], vec![Shape::new(FusionDtype::Bf16, [32768, 4096])]);
        let (_, hoff) = hg.push_node(Op::Parameter(4), vec![], vec![Shape::new(FusionDtype::S32, [2])]);
        let (_, hnorm) = hg.push_node(
            Op::Composite {
                name: "rime.row_norm_fwd".into(),
                version: 1,
                attrs: vec![
                    ("kind".into(), AttrVal::Str("rmsnorm".into())),
                    ("weight_offset".into(), AttrVal::Bool(true)),
                    ("after_cast".into(), AttrVal::Bool(false)),
                    ("eps".into(), AttrVal::F64(1e-6)),
                ],
            },
            vec![hx[0], hsc[0]],
            vec![
                Shape::new(FusionDtype::Bf16, [32768, 2560]),
                Shape::new(FusionDtype::F32, [32768]),
            ],
        );
        let (_, hfwd) = hg.push_node(
            Op::Composite {
                name: "rime.gemm".into(),
                version: 1,
                attrs: vec![("b_layout".into(), AttrVal::Str("kn".into()))],
            },
            vec![hnorm[0], hw[0]],
            vec![Shape::new(FusionDtype::Bf16, [32768, 4096])],
        );
        let (_, hdw) = hg.push_node(
            Op::Composite {
                name: "rime.grouped_tgmm".into(),
                version: 1,
                attrs: vec![],
            },
            vec![hnorm[0], hdy[0], hoff[0]],
            vec![Shape::new(FusionDtype::Bf16, [1, 2560, 4096])],
        );
        hg.outputs = vec![hfwd[0], hdw[0], hnorm[1]];
        let hplan = rewrite_graph_admitted(&hg, h100_target, &RewriteOptions::default()).unwrap();
        assert!(
            hplan.replacements.is_empty(),
            "wide Hopper 32768x2560x4096 RMS split must be declined by cost gate, got {:?}",
            hplan.replacements
        );
        // Paired ungated positive proves the wide Hopper graph is structurally admissible and
        // rejected specifically by the cost gate.
        assert!(structural(&hg, h100_target, true).replacements.is_empty());
        let hplan_ungated = structural(&hg, h100_target, false);
        let ungated_names: Vec<&str> = hplan_ungated
            .replacements
            .iter()
            .map(|r| r.composite_name.as_str())
            .collect();
        assert!(
            ungated_names.contains(&"rime.row_norm_fwd")
                && ungated_names.contains(&"rime.gemm")
                && ungated_names.contains(&"rime.grouped_tgmm"),
            "wide Hopper graph must be structurally admissible without cost gate, got {ungated_names:?}"
        );
    }

    #[test]
    fn bound_add_keeps_the_split_sums_and_updates_only_in_the_finish() {
        let target = sm103_target();
        let mut graph = Graph::default();
        let operands: Vec<_> = [[64, 32768], [2048, 32768], [64, 2048]].into_iter().enumerate()
            .map(|(i, dims)| graph.push_node(Op::Parameter(i as u32), vec![], vec![Shape::new(FusionDtype::Bf16, dims)]).1[0])
            .collect();
        let attrs = vec![("hook".into(), AttrVal::Str("h1 l1;s bf16 * *;side 0;lane 0;add 0 1;o 2 bf16".into()))];
        let op = Op::Composite { name: "rime.gemm".into(), version: 1, attrs };
        let (_, y) = graph.push_node(op, operands, vec![Shape::new(FusionDtype::Bf16, [64, 2048])]);
        graph.outputs = y;
        let planned = |g: &Graph, deterministic| {
            let options = RewriteOptions { deterministic, ..RewriteOptions::default() };
            let replacements = rewrite_graph_admitted(g, target, &options).unwrap().replacements;
            let request = replacement_request(target, replacements.first()?)?;
            Some(crate::plan::plan_region_with_output_dims(&request).unwrap())
        };
        let auto = planned(&graph, false).unwrap();
        let auto_splits = auto.splits.unwrap();
        assert!(auto_splits > 1);
        let PlanOutcome::Accepted(plan) = auto.outcome else { panic!("unadmitted product") };
        assert_eq!(plan.output_aliases, vec![OutputAlias { result_index: 0, operand_index: 2 }]);
        assert_eq!(plan.scratch_buffers[0].size_bytes, u64::from(auto_splits) * 64 * 2048 * 4);
        let det = planned(&graph, true).unwrap();
        let det_splits = det.splits.unwrap();
        assert!(det_splits > 1, "deterministic dense product splits via ordered partial planes");
        let PlanOutcome::Accepted(det_plan) = det.outcome else { panic!("unadmitted deterministic product") };
        assert_eq!(det_plan.output_aliases, vec![OutputAlias { result_index: 0, operand_index: 2 }]);
        assert_eq!(det_plan.scratch_buffers[0].size_bytes, u64::from(det_splits) * 64 * 2048 * 4);
        let Op::Composite { attrs, .. } = &mut graph.nodes.last_mut().unwrap().op else { unreachable!() };
        attrs.push(("requested_splits".into(), AttrVal::I64(3)));
        assert_eq!(planned(&graph, false).unwrap().splits, Some(3));
        let det3 = planned(&graph, true).unwrap();
        assert_eq!(det3.splits, Some(3));
        let PlanOutcome::Accepted(det3_plan) = det3.outcome else { panic!("unadmitted deterministic requested_splits=3") };
        assert_eq!(det3_plan.scratch_buffers[0].size_bytes, 3 * 64 * 2048 * 4);
    }

    /// Low-rank `K=16, N=2048, b_layout="kn"` BF16 products (`rime.gemm` and `rime.grouped_gmm`)
    /// with a hooked elementwise add onto a dead prior rewrite to native in-place
    /// `accumulate=true, inplace=true` with output aliasing across both Blackwell (`sm_103a`) and
    /// Hopper (`sm_90a`, exercising raw `DeviceRet(0)` in-place accumulate through Stage 4), and
    /// stay out-of-place when the prior escapes.
    #[test]
    fn skinny_lora_b_hooked_add_reuses_dead_bf16_operand_in_place() {
        let sm103 = sm103_target();
        let h100 = DeviceTarget {
            sm_major: 9,
            sm_minor: 0,
            sm_count: 132,
            ..sm103
        };
        let hook = "h1 l1;s bf16 * *;lane 0;side 0;add 0 1;o 2 bf16";
        let base_attrs = || vec![
            ("b_layout".into(), AttrVal::Str("kn".into())),
            ("output_dtype".into(), AttrVal::Str("bf16".into())),
            ("hook".into(), AttrVal::Str(hook.into())),
        ];
        for (arch, target) in [("sm103a", sm103), ("sm90a", h100)] {
            let run_rewrite = |graph: Graph| {
                let request = GraphRewriteRequest { target, graph, options: RewriteOptions::default() };
                let received = GraphRewriteRequest::decode(&request.encode().unwrap()).unwrap();
                rewrite_computation(&received).unwrap().plan.replacements
            };
            let verify = |label: &str, mut g: Graph, prior_val, alias_op: u32| {
                let reps = run_rewrite(g.clone());
                let [rep] = &reps[..] else {
                    panic!("{arch} {label} skinny K=16 hooked add must rewrite: {reps:?}");
                };
                assert!(
                    rep.attrs.iter().any(|(k, v)| k == "accumulate" && *v == AttrVal::Bool(true))
                        && rep.attrs.iter().any(|(k, v)| k == "inplace" && *v == AttrVal::Bool(true))
                        && !rep.attrs.iter().any(|(k, _)| k == "hook"),
                    "{arch} {label} rewrite attrs: {:?}", rep.attrs
                );
                let admitted = plan_replacement(target, rep)
                    .unwrap()
                    .unwrap_or_else(|| panic!("{arch} {label} K=16 inplace must admit"));
                assert_eq!(admitted.output_aliases, vec![OutputAlias { result_index: 0, operand_index: alias_op }]);
                #[cfg(not(miri))]
                {
                    let (_, _, compiled) = compile_admitted(target, rep);
                    assert!(
                        !compiled.launches[0].tma_descriptors.iter().any(|d| d.is_result),
                        "{arch} {label} in-place accumulate must use raw DeviceRet(0), not TmaOutput(0)"
                    );
                }
                g.outputs.push(prior_val);
                assert!(run_rewrite(g).is_empty(), "{arch} {label} escaping prior must not alias in place");
            };

            // 1. Dense `rime.gemm`: `[262144, 16] @ [16, 2048]`.
            let mut g_dense = Graph::default();
            let (_, a) = g_dense.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [262_144, 16])]);
            let (_, b) = g_dense.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::Bf16, [16, 2048])]);
            let (_, prior) = g_dense.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::Bf16, [262_144, 2048])]);
            let (_, y) = g_dense.push_node(
                Op::Composite { name: "rime.gemm".into(), version: 1, attrs: base_attrs() },
                vec![a[0], b[0], prior[0]],
                vec![Shape::new(FusionDtype::Bf16, [262_144, 2048])],
            );
            g_dense.outputs = vec![y[0]];
            verify("dense", g_dense, prior[0], 2);

            // 2. Grouped `rime.grouped_gmm`: `[262144, 16] @ [256, 16, 2048]`.
            let mut g_grp = Graph::default();
            let (_, ga) = g_grp.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [262_144, 16])]);
            let (_, gb) = g_grp.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::Bf16, [256, 16, 2048])]);
            let (_, goff) = g_grp.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::S32, [257])]);
            let (_, gprior) = g_grp.push_node(Op::Parameter(3), vec![], vec![Shape::new(FusionDtype::Bf16, [262_144, 2048])]);
            let (_, gy) = g_grp.push_node(
                Op::Composite { name: "rime.grouped_gmm".into(), version: 1, attrs: base_attrs() },
                vec![ga[0], gb[0], goff[0], gprior[0]],
                vec![Shape::new(FusionDtype::Bf16, [262_144, 2048])],
            );
            g_grp.outputs = vec![gy[0]];
            verify("grouped", g_grp, gprior[0], 3);
        }
    }

    /// MoE `dX_gate + dX_up` (`rime.grouped_gmm` f32 + dead `dX_gate` f32) lowers to
    /// native in-place `accumulate=true` with `output_aliases = [0 -> 3]` (saving a full `[M, N]`
    /// buffer allocation), while a live/escaping `dX_gate` stays on an out-of-place epilogue hook.
    #[test]
    fn moe_dx_gate_plus_up_uses_inplace_accumulate_and_aliases_dead_buffer() {
        let target = sm103_target();
        let build_moe_add = |escape_gate: bool| {
            let mut g = Graph::default();
            let (_, dh_up) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [4096, 1024])]);
            let (_, w_up) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::Bf16, [4, 2048, 1024])]);
            let (_, offsets) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::S32, [5])]);
            let (_, dx_gate) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(FusionDtype::F32, [4096, 2048])]);
            let (_, dx_up) = g.push_node(
                Op::Composite {
                    name: "rime.grouped_gmm".into(),
                    version: 1,
                    attrs: vec![
                        ("output_dtype".into(), AttrVal::Str("f32".into())),
                        ("b_layout".into(), AttrVal::Str("nk".into())),
                    ],
                },
                vec![dh_up[0], w_up[0], offsets[0]],
                vec![Shape::new(FusionDtype::F32, [4096, 2048])],
            );
            let (_, dx_sum) = g.push_node(
                Op::Binary(BinaryOp::Add),
                vec![dx_gate[0], dx_up[0]],
                vec![Shape::new(FusionDtype::F32, [4096, 2048])],
            );
            g.outputs = if escape_gate { vec![dx_sum[0], dx_gate[0]] } else { vec![dx_sum[0]] };
            g
        };

        // Dead `dX_gate`: native in-place `accumulate=true` + output alias `0 -> 3`, no `hook`.
        let g_dead = build_moe_add(false);
        // The routed pullback can already have encoded the addition
        // inside the second product. Pass it across the rewrite wire
        // with its first product as the actual accumulator operand.
        let mut bound = g_dead.clone();
        let first = bound.nodes[4].clone();
        let mut next = first.op.clone();
        let Op::Composite { attrs, .. } = &mut next else { unreachable!() };
        attrs.extend([
            ("hook".into(), AttrVal::Str("h1 l1;s f32 * *;lane 0;side 0;add 0 1;o 2 f32".into())),
            ("accumulate".into(), AttrVal::Bool(false)),
        ]);
        let sum = bound.nodes.last_mut().unwrap();
        sum.op = next;
        sum.operands = first.operands;
        sum.operands.push(first.results[0]);
        let check = |graph: Graph| {
            let request = GraphRewriteRequest { target, graph, options: RewriteOptions::default() };
            let received = GraphRewriteRequest::decode(&request.encode().unwrap()).unwrap();
            rewrite_computation(&received).unwrap().plan.replacements
        };
        let replacements = check(bound.clone());
        let [addition] = &replacements[..] else { panic!("{replacements:?}") };
        let admitted = plan_replacement(target, addition).unwrap().unwrap();
        let [alias] = &admitted.output_aliases[..] else { panic!("no accumulator") };
        assert_eq!(addition.operands[alias.operand_index as usize].value, Some(first.results[0]));
        assert_eq!(addition.results[alias.result_index as usize].value, Some(bound.outputs[0]));
        bound.outputs.push(first.results[0]);
        assert!(check(bound).is_empty());

        let plan_dead = rewrite_graph_admitted(&g_dead, target, &RewriteOptions::default()).unwrap();
        assert_eq!(plan_dead.replacements.len(), 1);
        let rep = &plan_dead.replacements[0];
        assert_eq!(rep.composite_name, "rime.grouped_gmm");
        assert!(
            rep.attrs.iter().any(|(k, v)| k == "accumulate" && *v == AttrVal::Bool(true))
                && rep.attrs.iter().any(|(k, v)| k == "inplace" && *v == AttrVal::Bool(true)),
            "expected accumulate=true and inplace=true, got {:?}",
            rep.attrs
        );
        assert!(
            !rep.attrs.iter().any(|(k, _)| k == "hook"),
            "in-place accumulate must not emit an epilogue hook: {:?}",
            rep.attrs
        );
        let request = replacement_request(target, rep).unwrap();
        let rep_wire_attrs = request.attrs.clone();
        let make_plan_req = |attrs, has_inplace_accumulator| RegionPlanRequest {
            attrs, has_inplace_accumulator, ..request.clone()
        };
        // With explicit `inplace=true`, `plan_region` emits `output_aliases = [0 -> 3]` whether
        // the caller also sets `has_inplace_accumulator` or passes only `attrs` (e.g. PJRT).
        for has_inplace in [false, true] {
            let PlanOutcome::Accepted(resp) = plan_region(&make_plan_req(rep_wire_attrs.clone(), has_inplace)).unwrap() else {
                panic!("expected inplace accumulate grouped_gmm accepted (has_inplace={has_inplace})");
            };
            assert_eq!(
                resp.output_aliases,
                vec![OutputAlias { result_index: 0, operand_index: 3 }],
                "has_inplace={has_inplace}: must alias output 0 onto dX_gate operand 3"
            );
        }
        // Ordinary out-of-place `accumulate=true` caller (no `inplace=true`, `has_inplace=false`)
        // must remain valid with `output_aliases == []`.
        let out_of_place_attrs: Vec<_> = rep_wire_attrs
            .iter()
            .filter(|(k, _)| k != "inplace")
            .cloned()
            .collect();
        let PlanOutcome::Accepted(oop_resp) = plan_region(&make_plan_req(out_of_place_attrs, false)).unwrap() else {
            panic!("ordinary out-of-place accumulate=true grouped_gmm must remain accepted");
        };
        assert!(
            oop_resp.output_aliases.is_empty(),
            "ordinary out-of-place accumulate=true must not force aliasing, got {:?}",
            oop_resp.output_aliases
        );

        // Direct `plan_region` with `inplace=true`, `accumulate` omitted, and `has_inplace=false`
        // normalizes identically in the GEMM planner (no divergence between direct and PJRT callers).
        let inplace_only_attrs: Vec<_> = rep_wire_attrs
            .iter()
            .filter(|(k, _)| k != "accumulate")
            .cloned()
            .collect();
        let PlanOutcome::Accepted(inplace_only_resp) =
            plan_region(&make_plan_req(inplace_only_attrs, false)).unwrap()
        else {
            panic!("direct plan_region with inplace=true and omitted accumulate must succeed");
        };
        assert_eq!(
            inplace_only_resp.output_aliases,
            vec![OutputAlias { result_index: 0, operand_index: 3 }]
        );

        // Escaping `dX_gate`: must stay out-of-place (`hook`), NOT `accumulate=true`.
        let g_live = build_moe_add(true);
        let plan_live = rewrite_graph_admitted(&g_live, target, &RewriteOptions::default()).unwrap();
        assert_eq!(plan_live.replacements.len(), 1);
        let rep_live = &plan_live.replacements[0];
        assert!(
            !rep_live.attrs.iter().any(|(k, v)| k == "accumulate" && *v == AttrVal::Bool(true)),
            "live escaping dX_gate must not alias in-place: {:?}",
            rep_live.attrs
        );
        assert!(
            rep_live.attrs.iter().any(|(k, _)| k == "hook"),
            "live escaping dX_gate should still fuse via epilogue hook: {:?}",
            rep_live.attrs
        );

        // BF16 cancellation witness: `bf16(dot) + dead_bf16_residual` must NEVER erase the
        // pre-add BF16 `Round(Lane(0))` into native FP32 `accumulate=true` in either mode.
        // Exercise both `DeviceRet(0)` (`sm80` `[256, 256]` and `sm103a` unaligned `[256, 260]`,
        // which emit `inplace_side=0` + `output_alias 0 -> 2`) and `TmaOutput(0)` (`sm103a`
        // `[256, 256]`, which upgrades to 2D TMA store and cleanly omits `inplace_side`).
        let a100 = a100_target();
        for (label, dev, n_cols, expect_alias) in [
            ("sm80_raw", a100, 256u64, true),
            ("sm103a_raw_unaligned", target, 260u64, true),
            ("sm103a_tma", target, 256u64, false),
        ] {
            for accurate in [false, true] {
                let mut gb = Graph::default();
                let (_, a) = gb.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [256, 256])]);
                let (_, b) = gb.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::Bf16, [n_cols, 256])]);
                let (_, res) = gb.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::Bf16, [256, n_cols])]);
                let (_, dot) = gb.push_node(
                    Op::Dot(DotDims {
                        lhs_batch: vec![],
                        rhs_batch: vec![],
                        lhs_contract: vec![1],
                        rhs_contract: vec![1],
                    }),
                    vec![a[0], b[0]],
                    vec![Shape::new(FusionDtype::Bf16, [256, n_cols])],
                );
                let (_, sum) = gb.push_node(
                    Op::Binary(BinaryOp::Add),
                    vec![dot[0], res[0]],
                    vec![Shape::new(FusionDtype::Bf16, [256, n_cols])],
                );
                gb.outputs = vec![sum[0]];
                let p = rewrite_graph_admitted(
                    &gb,
                    dev,
                    &RewriteOptions { accurate, ..RewriteOptions::default() },
                )
                .unwrap();
                assert_eq!(p.replacements.len(), 1, "{label} accurate={accurate}");
                let r = &p.replacements[0];
                assert!(
                    !r.attrs.iter().any(|(k, v)| matches!((k.as_str(), v), ("accumulate" | "inplace", AttrVal::Bool(true)))),
                    "{label} accurate={accurate}: BF16 dot+residual must preserve pre-add BF16 rounding, got {:?}",
                    r.attrs
                );
                let hook_str = r
                    .attrs
                    .iter()
                    .find_map(|(k, v)| match (k.as_str(), v) {
                        ("hook", AttrVal::Str(s)) => Some(s.as_str()),
                        _ => None,
                    })
                    .expect("BF16 dot+residual must emit epilogue hook");
                let prog = rime_ptx::codegen::hooks::Program::parse(hook_str)
                    .expect("emitted hook must parse");
                let nodes = prog.nodes();
                let has_rounded_lane = nodes.iter().any(|n| {
                    matches!(
                        *n,
                        rime_ptx::codegen::hooks::Node::Round(rime_ptx::codegen::hooks::Dtype::Bf16, inner)
                            if matches!(nodes[inner.index()], rime_ptx::codegen::hooks::Node::Lane(0))
                    )
                });
                assert!(
                    has_rounded_lane,
                    "{label} accurate={accurate}: BF16 residual hook must explicitly preserve Round(Bf16, Lane(0)): {hook_str}"
                );
                let has_inplace = r.attrs.iter().any(|(k, v)| k == "inplace_side" && *v == AttrVal::I64(0));
                assert_eq!(
                    has_inplace, expect_alias,
                    "{label} accurate={accurate}: unexpected inplace_side: {:?}",
                    r.attrs
                );
                let planned_bf16 = plan_replacement_for(dev, r, FusionMode::Xla).unwrap().unwrap();
                let want_aliases = if expect_alias {
                    vec![crate::wire::OutputAlias { result_index: 0, operand_index: 2 }]
                } else {
                    Vec::new()
                };
                assert_eq!(
                    planned_bf16.output_aliases, want_aliases,
                    "{label} accurate={accurate}: unexpected output_aliases"
                );
                #[cfg(not(miri))]
                {
                    let (_, _, compiled_bf16) = compile_admitted(dev, r);
                    let has_tma_output = compiled_bf16.launches[0]
                        .tma_descriptors
                        .iter()
                        .any(|d| d.is_result);
                    assert_eq!(
                        has_tma_output, !expect_alias,
                        "{label} accurate={accurate}: expected TmaOutput(0)={}",
                        !expect_alias
                    );
                }
            }
        }
    }

    #[cfg(not(miri))]
    #[test]
    fn hooked_inplace_side_selects_dead_element_side_and_declines_unsafe_cases() {
        let target = sm103_target();
        let a100 = a100_target();

        // 1. Multi-side hook on `DeviceRet(0)` (`sm80` `[256, 256]`): side 0 is `Index::COL` bias
        //    `[N]`, side 1 is dead `Index::ELEMENT` residual `[M, N]` -> must select
        //    `inplace_side = 1`, alias `0 -> 3`, and decline `0`.
        let mut g = Graph::default();
        let (_, a) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [256, 256])]);
        let (_, b) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::Bf16, [256, 256])]);
        let (_, bias) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::Bf16, [256])]);
        let (_, res) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(FusionDtype::Bf16, [256, 256])]);
        let (_, dot) = g.push_node(
            Op::Dot(DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![1] }),
            vec![a[0], b[0]],
            vec![Shape::new(FusionDtype::Bf16, [256, 256])],
        );
        let (_, bcast) = g.push_node(
            Op::Broadcast { dims: vec![1] },
            vec![bias[0]],
            vec![Shape::new(FusionDtype::Bf16, [256, 256])],
        );
        let (_, with_bias) = g.push_node(
            Op::Binary(BinaryOp::Add),
            vec![dot[0], bcast[0]],
            vec![Shape::new(FusionDtype::Bf16, [256, 256])],
        );
        let (_, sum) = g.push_node(
            Op::Binary(BinaryOp::Add),
            vec![with_bias[0], res[0]],
            vec![Shape::new(FusionDtype::Bf16, [256, 256])],
        );
        g.outputs = vec![sum[0]];
        let plan = rewrite_graph_admitted(&g, a100, &RewriteOptions::default()).unwrap();
        assert_eq!(plan.replacements.len(), 1);
        let rep = &plan.replacements[0];
        assert!(
            rep.attrs.iter().any(|(k, v)| k == "inplace_side" && *v == AttrVal::I64(1)),
            "must skip COL side 0 and select ELEMENT side 1: {:?}",
            rep.attrs
        );
        let (_, planned, _) = compile_admitted(a100, rep);
        assert_eq!(planned.output_aliases, vec![crate::wire::OutputAlias { result_index: 0, operand_index: 3 }]);

        let mut bad_col_req = replacement_request(a100, rep).unwrap();
        for (k, v) in &mut bad_col_req.attrs {
            if k == "inplace_side" {
                *v = AttrValue::I64(0);
            }
        }
        let col_outcome = plan_region(&bad_col_req).unwrap();
        assert!(
            matches!(col_outcome, PlanOutcome::Declined(_)),
            "aliasing COL bias side 0 must be declined, got {col_outcome:?}"
        );

        // 2. Live escaping residual (`res` also returned) must NOT emit `inplace_side`.
        let mut g_live = g.clone();
        g_live.outputs = vec![sum[0], res[0]];
        let live_plan = rewrite_graph_admitted(&g_live, a100, &RewriteOptions::default()).unwrap();
        assert_eq!(live_plan.replacements.len(), 1);
        assert!(
            !live_plan.replacements[0].attrs.iter().any(|(k, _)| k == "inplace_side"),
            "escaping residual must not set inplace_side: {:?}",
            live_plan.replacements[0].attrs
        );

        // 3. Self-aliased `A + dot(A, B)` must NOT emit `inplace_side` (`A` appears twice).
        let mut g_self = Graph::default();
        let (_, sa) = g_self.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [256, 256])]);
        let (_, sb) = g_self.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::Bf16, [256, 256])]);
        let (_, sdot) = g_self.push_node(
            Op::Dot(DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![1] }),
            vec![sa[0], sb[0]],
            vec![Shape::new(FusionDtype::Bf16, [256, 256])],
        );
        let (_, ssum) = g_self.push_node(
            Op::Binary(BinaryOp::Add),
            vec![sdot[0], sa[0]],
            vec![Shape::new(FusionDtype::Bf16, [256, 256])],
        );
        g_self.outputs = vec![ssum[0]];
        let self_plan = rewrite_graph_admitted(&g_self, a100, &RewriteOptions::default()).unwrap();
        assert_eq!(self_plan.replacements.len(), 1);
        assert!(
            !self_plan.replacements[0].attrs.iter().any(|(k, _)| k == "inplace_side"),
            "self-aliased A + dot(A, B) must not set inplace_side: {:?}",
            self_plan.replacements[0].attrs
        );

        // 4. Scattered `rime.grouped_gmm` must decline `inplace_side=0`.
        use rime_ptx::codegen::hooks::{Binary, Builder, Dtype as HookDtype, Index};
        let mut hb = Builder::new(1);
        let l0 = hb.lane(0).unwrap();
        let r0 = hb.round(HookDtype::Bf16, l0).unwrap();
        let s0 = hb.side(HookDtype::Bf16, Index::ELEMENT).unwrap();
        let add0 = hb.binary(Binary::Add, r0, s0).unwrap();
        hb.output(add0, HookDtype::Bf16).unwrap();
        let scatter_hook = hb.finish().unwrap().canonical();
        let scatter_outcome = plan_region(&RegionPlanRequest {
            composite_name: "rime.grouped_gmm".into(),
            composite_version: 1,
            target,
            operands: vec![
                TensorDesc { dtype: WireDtype::Bf16, dims: vec![128, 128], minor_to_major: vec![1, 0] },
                TensorDesc { dtype: WireDtype::Bf16, dims: vec![4, 128, 128], minor_to_major: vec![2, 1, 0] },
                TensorDesc { dtype: WireDtype::S32, dims: vec![5], minor_to_major: vec![0] },
                TensorDesc { dtype: WireDtype::Bf16, dims: vec![128, 128], minor_to_major: vec![1, 0] },
                TensorDesc { dtype: WireDtype::S32, dims: vec![128], minor_to_major: vec![0] },
            ],
            results: vec![TensorDesc { dtype: WireDtype::Bf16, dims: vec![128, 128], minor_to_major: vec![1, 0] }],
            attrs: vec![
                ("hook".into(), AttrValue::Str(scatter_hook.clone())),
                ("scatter".into(), AttrValue::Bool(true)),
                ("inplace_side".into(), AttrValue::I64(0)),
            ],
            has_inplace_accumulator: false,
        })
        .unwrap();
        assert!(
            matches!(scatter_outcome, PlanOutcome::Declined(_)),
            "scattered grouped_gmm must decline inplace_side=0, got {scatter_outcome:?}"
        );

        // 5. Hopper (`sm_90a`) and Blackwell (`sm_103a`) dense hooked BF16 residuals whose launch
        //    binds `ret[0]` as `TmaOutput(0)` (`4096x1024x4096`): fusion must keep `TmaOutput(0)`
        //    cleanly without emitting `inplace_side`, plan + compile cleanly with `is_result` TMA,
        //    and explicitly passing `inplace_side=0` on that `TmaOutput` launch must decline
        //    cleanly rather than hitting `binds one buffer two ways` verification failure.
        let h100 = DeviceTarget {
            sm_major: 9,
            sm_minor: 0,
            sm_count: 132,
            ..target
        };
        for (tag, dev) in [("sm103a", target), ("sm90a", h100)] {
            let mut gt = Graph::default();
            let (_, ta) = gt.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [4096, 1024])]);
            let (_, tb) = gt.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::Bf16, [4096, 1024])]);
            let (_, tres) = gt.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::Bf16, [4096, 4096])]);
            let (_, tdot) = gt.push_node(
                Op::Dot(DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![1] }),
                vec![ta[0], tb[0]],
                vec![Shape::new(FusionDtype::Bf16, [4096, 4096])],
            );
            let (_, tsum) = gt.push_node(
                Op::Binary(BinaryOp::Add),
                vec![tdot[0], tres[0]],
                vec![Shape::new(FusionDtype::Bf16, [4096, 4096])],
            );
            gt.outputs = vec![tsum[0]];
            let tplan = rewrite_graph_admitted(&gt, dev, &RewriteOptions::default()).unwrap();
            assert_eq!(tplan.replacements.len(), 1, "{tag}: dense TMA residual must fuse");
            let trep = &tplan.replacements[0];
            assert!(
                !trep.attrs.iter().any(|(k, _)| k == "inplace_side"),
                "{tag}: TmaOutput dense residual must not set inplace_side: {:?}",
                trep.attrs
            );
            let (mut forced, tpl, tcomp) = compile_admitted(dev, trep);
            assert!(tpl.output_aliases.is_empty(), "{tag}");
            assert!(
                tcomp.launches[0].tma_descriptors.iter().any(|d| d.is_result),
                "{tag}: expected TmaOutput(0) descriptor in {:?}",
                tcomp.launches[0].tma_descriptors
            );
            forced.attrs.push(("inplace_side".into(), AttrValue::I64(0)));
            let forced_out = plan_region(&forced).unwrap();
            assert!(
                matches!(forced_out, PlanOutcome::Declined(_)),
                "{tag}: explicit inplace_side=0 on TmaOutput must decline cleanly, got {forced_out:?}"
            );
        }

        // 6. `boundary_fusion` weight-transpose unwrapping (`gemm(A, transpose(B), B)` with
        //    `inplace_side=0`) must strip `inplace_side` when unwrapping creates duplicate `B`.
        let mut g_tr = Graph::default();
        let (_, ta) = g_tr.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [256, 256])]);
        let (_, tb) = g_tr.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::Bf16, [256, 256])]);
        let (_, tb_t) = g_tr.push_node(
            Op::Transpose { perm: vec![1, 0] },
            vec![tb[0]],
            vec![Shape::new(FusionDtype::Bf16, [256, 256])],
        );
        let (_, tgm) = g_tr.push_node(
            Op::Composite {
                name: "rime.gemm".into(),
                version: 1,
                attrs: vec![
                    ("b_layout".into(), AttrVal::Str("kn".into())),
                    ("hook".into(), AttrVal::Str(scatter_hook.clone())),
                    ("inplace_side".into(), AttrVal::I64(0)),
                ],
            },
            vec![ta[0], tb_t[0], tb[0]],
            vec![Shape::new(FusionDtype::Bf16, [256, 256])],
        );
        g_tr.outputs = vec![tgm[0]];
        let tr_plan = rewrite_graph_admitted(&g_tr, a100, &RewriteOptions::default()).unwrap();
        assert_eq!(tr_plan.replacements.len(), 1);
        let tr_rep = &tr_plan.replacements[0];
        assert!(tr_rep.attrs.iter().any(|(k, v)| k == "b_layout" && *v == AttrVal::Str("nk".into())));
        assert!(
            !tr_rep.attrs.iter().any(|(k, _)| k == "inplace_side"),
            "gemm(A, transpose(B), B) -> gemm(A, B, B) must strip inplace_side: {:?}",
            tr_rep.attrs
        );

        // 7. `rms_split_fusion` on existing hooked GEMM carrying `inplace_side=0`: preserves
        //    `inplace_side=0` when side != norm_input, and strips it when side == norm_input.
        for self_residual in [false, true] {
            let mut g_rms = Graph::default();
            let (_, rx) = g_rms.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [256, 256])]);
            let (_, rw) = g_rms.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::Bf16, [256])]);
            let (_, rb) = g_rms.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::Bf16, [256, 256])]);
            let (_, rres) = g_rms.push_node(Op::Parameter(3), vec![], vec![Shape::new(FusionDtype::Bf16, [256, 256])]);
            let (_, rnorm) = g_rms.push_node(
                Op::Composite {
                    name: "rime.row_norm_fwd".into(),
                    version: 1,
                    attrs: vec![
                        ("kind".into(), AttrVal::Str("rmsnorm".into())),
                        ("has_weight".into(), AttrVal::Bool(true)),
                        ("eps".into(), AttrVal::F64(1e-6)),
                    ],
                },
                vec![rx[0], rw[0]],
                vec![Shape::new(FusionDtype::Bf16, [256, 256]), Shape::new(FusionDtype::F32, [256])],
            );
            let side_val = if self_residual { rx[0] } else { rres[0] };
            let (_, rgm) = g_rms.push_node(
                Op::Composite {
                    name: "rime.gemm".into(),
                    version: 1,
                    attrs: vec![
                        ("b_layout".into(), AttrVal::Str("nk".into())),
                        ("hook".into(), AttrVal::Str(scatter_hook.clone())),
                        ("inplace_side".into(), AttrVal::I64(0)),
                    ],
                },
                vec![rnorm[0], rb[0], side_val],
                vec![Shape::new(FusionDtype::Bf16, [256, 256])],
            );
            g_rms.outputs = vec![rgm[0], rnorm[1]];
            let rms_plan = rewrite_graph_admitted(
                &g_rms,
                a100,
                &RewriteOptions { use_cost_gate: false, ..RewriteOptions::default() },
            )
            .unwrap();
            let gm_rep = rms_plan
                .replacements
                .iter()
                .find(|r| r.composite_name == "rime.gemm")
                .expect("rms_split_fusion must fuse hooked GEMM carrying inplace_side");
            assert!(gm_rep.attrs.iter().any(|(k, _)| k == "prologue_a"));
            assert_eq!(
                gm_rep.attrs.iter().any(|(k, v)| k == "inplace_side" && *v == AttrVal::I64(0)),
                !self_residual,
                "self_residual={self_residual}: {:?}",
                gm_rep.attrs
            );
        }

        // 8. `reuse_add_operand` must NOT silently rewrite invalid `inplace_side` (`1` or `-1`)
        //    into accumulator 0; leave it for normal contract validation.
        for bad_side in [1i64, -1i64] {
            let mut g_bad = Graph::default();
            let (_, ba) = g_bad.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [256, 256])]);
            let (_, bb) = g_bad.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::Bf16, [256, 256])]);
            let (_, bacc) = g_bad.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::F32, [256, 256])]);
            let (_, bgm) = g_bad.push_node(
                Op::Composite {
                    name: "rime.gemm".into(),
                    version: 1,
                    attrs: vec![
                        ("b_layout".into(), AttrVal::Str("nk".into())),
                        ("output_dtype".into(), AttrVal::Str("f32".into())),
                        ("hook".into(), AttrVal::Str("h1 l1;s f32 * *;lane 0;side 0;add 0 1;o 2 f32".into())),
                        ("inplace_side".into(), AttrVal::I64(bad_side)),
                    ],
                },
                vec![ba[0], bb[0], bacc[0]],
                vec![Shape::new(FusionDtype::F32, [256, 256])],
            );
            g_bad.outputs = vec![bgm[0]];
            let bad_plan = rewrite_graph_admitted(&g_bad, target, &RewriteOptions::default()).unwrap();
            assert!(
                bad_plan.replacements.is_empty(),
                "invalid inplace_side={bad_side} must not be silently rewritten to accumulate=true: {bad_plan:?}"
            );
            let bad_err = plan_region(&RegionPlanRequest {
                composite_name: "rime.gemm".into(),
                composite_version: 1,
                target,
                operands: vec![
                    TensorDesc { dtype: WireDtype::Bf16, dims: vec![256, 256], minor_to_major: vec![1, 0] },
                    TensorDesc { dtype: WireDtype::Bf16, dims: vec![256, 256], minor_to_major: vec![1, 0] },
                    TensorDesc { dtype: WireDtype::F32, dims: vec![256, 256], minor_to_major: vec![1, 0] },
                ],
                results: vec![TensorDesc { dtype: WireDtype::F32, dims: vec![256, 256], minor_to_major: vec![1, 0] }],
                attrs: vec![
                    ("b_layout".into(), AttrValue::Str("nk".into())),
                    ("output_dtype".into(), AttrValue::Str("f32".into())),
                    ("hook".into(), AttrValue::Str("h1 l1;s f32 * *;lane 0;side 0;add 0 1;o 2 f32".into())),
                    ("inplace_side".into(), AttrValue::I64(bad_side)),
                ],
                has_inplace_accumulator: false,
            });
            assert!(
                matches!(bad_err, Err(XlaError::InvalidContract { .. })),
                "invalid inplace_side={bad_side} must fail contract validation, got {bad_err:?}"
            );
        }
    }

    /// Hooked single-launch `rime.grouped_tgmm` epilogue fusion pins `requested_splits = 1` so
    /// Stage 4's `plan_tgmm_pair` does not replan an auto-split FP32 sums pair + scratch buffer
    /// on a bare BF16 TGMM (e.g. Sm80 `M=1024, N=K=128, G=2`), while explicit `requested_splits > 1`
    /// is declined.
    #[cfg(not(miri))]
    #[test]
    fn grouped_tgmm_epilogue_pins_single_split_across_stage4_planning() {
        let sm80 = a100_target();
        let build_tgmm_graph = |out_dt: FusionDtype, req_splits: Option<i64>| {
            let mut g = Graph::default();
            let (_, dy) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [1024, 128])]);
            let (_, x) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::Bf16, [1024, 128])]);
            let (_, offs) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::S32, [3])]);
            let (_, scale) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(FusionDtype::F32, [0u64; 0])]);
            let mut attrs = vec![("output_dtype".into(), AttrVal::Str(out_dt.wire_tag().into()))];
            if let Some(s) = req_splits {
                attrs.push(("requested_splits".into(), AttrVal::I64(s)));
            }
            let (_, dw) = g.push_node(
                Op::Composite { name: "rime.grouped_tgmm".into(), version: 1, attrs },
                vec![dy[0], x[0], offs[0]],
                vec![Shape::new(out_dt, [2, 128, 128])],
            );
            let dw_f32 = if out_dt == FusionDtype::F32 {
                dw[0]
            } else {
                g.push_node(Op::Convert, vec![dw[0]], vec![Shape::new(FusionDtype::F32, [2, 128, 128])]).1[0]
            };
            let (_, sb) = g.push_node(
                Op::Broadcast { dims: vec![] },
                vec![scale[0]],
                vec![Shape::new(FusionDtype::F32, [2, 128, 128])],
            );
            let (_, scaled) = g.push_node(
                Op::Binary(BinaryOp::Mul),
                vec![dw_f32, sb[0]],
                vec![Shape::new(FusionDtype::F32, [2, 128, 128])],
            );
            let (_, out) = g.push_node(Op::Convert, vec![scaled[0]], vec![Shape::new(FusionDtype::Bf16, [2, 128, 128])]);
            g.outputs = vec![out[0]];
            g
        };

        let plan_and_compile_tgmm = |rep: &rime_fusion::ir::Replacement| {
            let plan_req = replacement_request(sm80, rep).expect("replacement_request");
            let PlanOutcome::Accepted(stage4) = plan_region(&plan_req).expect("stage4 plan") else {
                panic!("admitted replacement must plan");
            };
            let compiled = compile_kernel(&CompileKernelRequest {
                target: sm80,
                backend_config: stage4.backend_config.clone(),
                operands: plan_req.operands,
                results: plan_req.results,
                output_aliases: stage4.output_aliases.clone(),
                ptxas_path: None,
                scratch_dir: None,
            })
            .expect("compile TGMM replacement");
            (stage4, compiled)
        };

        // Auto and deterministic modes on bare BF16 TGMM both admit a single-launch zero-scratch plan.
        for deterministic in [false, true] {
            let g = build_tgmm_graph(FusionDtype::Bf16, None);
            let opts = RewriteOptions { deterministic, use_cost_gate: false, ..RewriteOptions::default() };
            let plan = rewrite_graph_admitted(&g, sm80, &opts).expect("rewrite sm80 tgmm");
            assert_eq!(plan.replacements.len(), 1, "deterministic={deterministic}");
            let rep = &plan.replacements[0];
            assert_eq!(rep.composite_name, "rime.grouped_tgmm");
            assert!(
                rep.attrs.iter().any(|(k, v)| k == "requested_splits" && *v == AttrVal::I64(1)),
                "deterministic={deterministic}: fused TGMM must pin requested_splits=1, got {:?}",
                rep.attrs
            );
            let (stage4, compiled) = plan_and_compile_tgmm(rep);
            assert!(
                stage4.scratch_buffers.is_empty(),
                "deterministic={deterministic}: single-split TGMM must allocate zero scratch, got {:?}",
                stage4.scratch_buffers
            );
            assert_eq!(
                compiled.launches.len(),
                1,
                "deterministic={deterministic}: pinned single-split TGMM must emit 1 launch (no split pair)"
            );
        }

        // Explicit `requested_splits > 1` must never be serialized to 1 launch by epilogue fusion:
        // both F32 and BF16 (generalized TGMM split-K pairs) emit a 2-launch hooked pair preserving
        // `requested_splits=2`, while `deterministic=true` cleanly declines `requested_splits > 1`.
        for out_dt in [FusionDtype::F32, FusionDtype::Bf16] {
            let g_split = build_tgmm_graph(out_dt, Some(2));
            let opts = RewriteOptions { use_cost_gate: false, ..RewriteOptions::default() };
            let plan = rewrite_graph_admitted(&g_split, sm80, &opts).expect("rewrite explicit splits=2");
            assert_eq!(plan.replacements.len(), 1, "explicit {out_dt:?} requested_splits=2 should emit split pair: {plan:?}");
            let rep = &plan.replacements[0];
            assert!(
                rep.attrs.iter().any(|(k, v)| k == "requested_splits" && *v == AttrVal::I64(2)),
                "explicit {out_dt:?} requested_splits=2 must be preserved, got {:?}",
                rep.attrs
            );
            let (stage4, compiled) = plan_and_compile_tgmm(rep);
            assert!(!stage4.scratch_buffers.is_empty(), "{out_dt:?} split-K hooked pair needs FP32 sums scratch");
            assert_eq!(compiled.launches.len(), 2, "{out_dt:?} split-K hooked TGMM must emit 2-launch pair");

            let det_opts = RewriteOptions { deterministic: true, use_cost_gate: false, ..RewriteOptions::default() };
            let plan_det = rewrite_graph_admitted(&g_split, sm80, &det_opts).expect("rewrite deterministic splits=2");
            assert!(
                plan_det.replacements.is_empty(),
                "{out_dt:?} explicit requested_splits=2 under deterministic=true must be declined, got {:?}",
                plan_det.replacements
            );
        }
    }

    fn slot_descs(slots: &[rime_fusion::ir::SlotShape]) -> Vec<TensorDesc> {
        slots
            .iter()
            .map(|s| TensorDesc {
                dtype: fusion_dtype_to_wire(s.dtype).expect("admitted wire dtype"),
                dims: s.composite_dims.clone(),
                minor_to_major: row_major_layout(s.composite_dims.len()),
            })
            .collect()
    }

    #[cfg(not(miri))]
    #[test]
    fn stage5_cross_template_boundary_fusion_complete_e2e() {
        use rime_fusion::ir::{AttrVal, BinaryOp, DotDims, Dtype as FusionDtype, Graph, Op, Shape, UnaryOp};
        use rime_fusion::RewriteOptions;

        let target = sm103_target();
        let opts = RewriteOptions::default();
        let compile_rep_mode = |rep: &rime_fusion::ir::Replacement, standalone: bool| {
            let mode = if standalone { FusionMode::Standalone } else { FusionMode::Xla };
            let plan = plan_replacement_for(target, rep, mode)
                .expect("Stage 4 plan_replacement must not error")
                .expect("Stage 4 must admit replacement");
            let compiled = compile_kernel(&CompileKernelRequest {
                target,
                backend_config: plan.backend_config.clone(),
                operands: slot_descs(&rep.operands),
                results: slot_descs(&rep.results),
                output_aliases: plan.output_aliases.clone(),
                ptxas_path: None,
                scratch_dir: None,
            })
            .expect("Stage 4 PTX codegen must succeed");
            assert!(!compiled.launches.is_empty());
            (plan, compiled)
        };
        let compile_rep = |rep: &rime_fusion::ir::Replacement| compile_rep_mode(rep, false);

        // 1. Pass ordering: `rime.attention(O_f32) -> Convert(bf16) -> Reshape -> Op::Dot(W_o)`
        //    must narrow `O` in `rime.attention` FIRST so `W_o` receives pure BF16 with NO
        //    `prologue_a` and full hardware TMA.
        {
            let mut g = Graph::default();
            let (_, q) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [2, 128, 8, 64])]);
            let (_, k) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::Bf16, [2, 128, 2, 64])]);
            let (_, v) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::Bf16, [2, 128, 2, 64])]);
            let (_, wo) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(FusionDtype::Bf16, [512, 512])]);
            let (_, attn) = g.push_node(
                Op::Composite {
                    name: "rime.attention".into(),
                    version: 1,
                    attrs: vec![
                        ("direction".into(), AttrVal::Str("forward".into())),
                        ("mask".into(), AttrVal::Str("causal".into())),
                        ("scale".into(), AttrVal::F64(0.125)),
                        ("layout".into(), AttrVal::Str("bshd".into())),
                        ("heads".into(), AttrVal::I64(8)),
                    ],
                },
                vec![q[0], k[0], v[0]],
                vec![
                    Shape::new(FusionDtype::F32, [2, 128, 8, 64]),
                    Shape::new(FusionDtype::F32, [2, 8, 128]),
                    Shape::new(FusionDtype::F32, [2, 8, 128]),
                ],
            );
            let (_, cast_o) = g.push_node(Op::Convert, vec![attn[0]], vec![Shape::new(FusionDtype::Bf16, [2, 128, 8, 64])]);
            let (_, flat_o) = g.push_node(Op::Reshape, vec![cast_o[0]], vec![Shape::new(FusionDtype::Bf16, [256, 512])]);
            let (_, proj) = g.push_node(
                Op::Dot(DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![1] }),
                vec![flat_o[0], wo[0]],
                vec![Shape::new(FusionDtype::Bf16, [256, 512])],
            );
            g.outputs = vec![proj[0], attn[1], attn[2]];
            let plan = rewrite_graph_admitted(&g, target, &opts).unwrap();
            let attn_rep = plan.replacements.iter().find(|r| r.composite_name == "rime.attention").expect("fused attention");
            assert!(attn_rep.attrs.iter().any(|(k, v)| k == "output_dtype" && *v == AttrVal::Str("bf16".into())));
            assert_eq!(attn_rep.results[0].dtype, FusionDtype::Bf16);
            let standalone = rewrite_graph_admitted_standalone_with(&g, target, &opts, |_, _| true).unwrap();
            let gemm_rep = standalone.replacements.iter().find(|r| r.composite_name == "rime.gemm").expect("standalone W_o gemm");
            check_product_selection(target, gemm_rep, &plan);
            assert!(!gemm_rep.attrs.iter().any(|(k, _)| k == "prologue_a"), "W_o must stay TMA-clean without prologue_a");
            let (_, gemm_k) = compile_rep_mode(gemm_rep, true);
            assert!(
                gemm_k.launches[0].tma_descriptors.iter().any(|d| !d.is_result && d.buffer_index == 0)
                    && gemm_k.launches[0].tma_descriptors.iter().any(|d| !d.is_result && d.buffer_index == 1),
                "W_o must keep hardware TMA on BOTH A (buffer 0) and B (buffer 1)"
            );
            compile_rep(attn_rep);
        }

        // 2 & 3. Attention `direction="delta"` (ungated and gated `gate="sigmoid"`, `attention/mod.rs:1060-1066`)
        //    BSHD unwrap + narrow-O widening cast strip, plus ungated `direction="backward"` BSHD unwrap.
        {
            let bshd_to_bhsd = |g: &mut Graph, v: rime_fusion::ir::ValueId, h: u64| {
                let dt = g.value_shape(v).dtype;
                let (_, tr) = g.push_node(Op::Transpose { perm: vec![0, 2, 1, 3] }, vec![v], vec![Shape::new(dt, [2, h, 128, 64])]);
                g.push_node(Op::Reshape, vec![tr[0]], vec![Shape::new(dt, [2 * h, 128, 64])]).1[0]
            };
            let bhsd_to_bshd = |g: &mut Graph, v: rime_fusion::ir::ValueId, h: u64| {
                let dt = g.value_shape(v).dtype;
                let (_, rs) = g.push_node(Op::Reshape, vec![v], vec![Shape::new(dt, [2, h, 128, 64])]);
                g.push_node(Op::Transpose { perm: vec![0, 2, 1, 3] }, vec![rs[0]], vec![Shape::new(dt, [2, 128, h, 64])]).1[0]
            };
            let add_qkv_do_stats = |g: &mut Graph, has_gate: bool| {
                let mut idx = 0u32;
                let mut param = |g: &mut Graph, sh: Shape| {
                    let i = idx;
                    idx += 1;
                    g.push_node(Op::Parameter(i), vec![], vec![sh]).1[0]
                };
                let q = param(g, Shape::new(FusionDtype::Bf16, [2, 128, 4, 64]));
                let k = param(g, Shape::new(FusionDtype::Bf16, [2, 128, 2, 64]));
                let v = param(g, Shape::new(FusionDtype::Bf16, [2, 128, 2, 64]));
                let gate = has_gate.then(|| param(g, Shape::new(FusionDtype::Bf16, [2, 128, 4, 64])));
                let dout = param(g, Shape::new(FusionDtype::Bf16, [2, 128, 4, 64]));
                let lse = param(g, Shape::new(FusionDtype::F32, [8, 128]));
                let lse_tail = param(g, Shape::new(FusionDtype::F32, [8, 128]));
                let mut ops = vec![bshd_to_bhsd(g, q, 4), bshd_to_bhsd(g, k, 2), bshd_to_bhsd(g, v, 2)];
                if let Some(gv) = gate {
                    ops.push(bshd_to_bhsd(g, gv, 4));
                }
                ops.push(bshd_to_bhsd(g, dout, 4));
                ops.push(lse);
                ops.push(lse_tail);
                (ops, gate, idx)
            };

            for has_gate in [false, true] {
                let mut g = Graph::default();
                let (mut ops, gate_v, next_idx) = add_qkv_do_stats(&mut g, has_gate);
                let o_bf16 = g.push_node(Op::Parameter(next_idx), vec![], vec![Shape::new(FusionDtype::Bf16, [2, 128, 4, 64])]).1[0];
                let d_init = g.push_node(Op::Parameter(next_idx + 1), vec![], vec![Shape::new(FusionDtype::F32, [8, 128])]).1[0];
                let o_f32 = g.push_node(Op::Convert, vec![o_bf16], vec![Shape::new(FusionDtype::F32, [2, 128, 4, 64])]).1[0];
                ops.push(bshd_to_bhsd(&mut g, o_f32, 4));
                ops.push(d_init);
                let mut attrs = vec![
                    ("direction".into(), AttrVal::Str("delta".into())),
                    ("mask".into(), AttrVal::Str("causal".into())),
                    ("scale".into(), AttrVal::F64(0.125)),
                    ("delta_form".into(), AttrVal::Str("output".into())),
                ];
                let mut res_shapes = vec![Shape::new(FusionDtype::F32, [8, 128])];
                if has_gate {
                    attrs.push(("gate".into(), AttrVal::Str("sigmoid".into())));
                    res_shapes.push(Shape::new(FusionDtype::Bf16, [8, 128, 64]));
                    res_shapes.push(Shape::new(FusionDtype::Bf16, [8, 128, 64]));
                }
                let (_, delta) = g.push_node(
                    Op::Composite { name: "rime.attention".into(), version: 1, attrs },
                    ops,
                    res_shapes,
                );
                g.outputs = if has_gate {
                    vec![delta[0], bhsd_to_bshd(&mut g, delta[1], 4), bhsd_to_bshd(&mut g, delta[2], 4)]
                } else {
                    vec![delta[0]]
                };
                let plan = rewrite_graph_admitted(&g, target, &opts).unwrap();
                assert_eq!(plan.replacements.len(), 1, "delta has_gate={has_gate}");
                let rep = &plan.replacements[0];
                assert!(rep.attrs.iter().any(|(k, v)| k == "layout" && *v == AttrVal::Str("bshd".into())));
                let o_slot = 6 + usize::from(has_gate);
                assert_eq!(rep.operands[o_slot].dtype, FusionDtype::Bf16);
                assert_eq!(rep.operands[o_slot].value, Some(o_bf16));
                if let Some(gv) = gate_v {
                    assert_eq!(rep.operands[3].value, Some(gv));
                }
                compile_rep(rep);
            }

            let mut gb = Graph::default();
            let (mut bops, _, next_idx) = add_qkv_do_stats(&mut gb, false);
            let d_val = gb.push_node(Op::Parameter(next_idx), vec![], vec![Shape::new(FusionDtype::F32, [8, 128])]).1[0];
            let dq_z = gb.push_node(Op::Constant(rime_fusion::ir::ScalarConst::F64(0.0f64.to_bits())), vec![], vec![Shape::new(FusionDtype::F32, [8, 128, 64])]).1[0];
            bops.push(d_val);
            bops.push(dq_z);
            let (_, bwd) = gb.push_node(
                Op::Composite {
                    name: "rime.attention".into(),
                    version: 1,
                    attrs: vec![
                        ("direction".into(), AttrVal::Str("backward".into())),
                        ("mask".into(), AttrVal::Str("causal".into())),
                        ("scale".into(), AttrVal::F64(0.125)),
                    ],
                },
                bops,
                vec![
                    Shape::new(FusionDtype::F32, [8, 128, 64]),
                    Shape::new(FusionDtype::F32, [4, 128, 64]),
                    Shape::new(FusionDtype::F32, [4, 128, 64]),
                ],
            );
            gb.outputs = vec![bhsd_to_bshd(&mut gb, bwd[0], 4), bhsd_to_bshd(&mut gb, bwd[1], 2), bhsd_to_bshd(&mut gb, bwd[2], 2)];
            let bplan = rewrite_graph_admitted(&gb, target, &opts).unwrap();
            assert_eq!(bplan.replacements.len(), 1);
            let brep = &bplan.replacements[0];
            assert!(brep.attrs.iter().any(|(k, v)| k == "layout" && *v == AttrVal::Str("bshd".into())));
            compile_rep(brep);
        }

        // 4. `rime.depthwise_conv1d_fwd` absorbs channel bias + FP32 SiLU + trailing BF16 cast.
        {
            let mut g = Graph::default();
            let (_, x) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [2, 128, 256])]);
            let (_, w) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::F32, [256, 4])]);
            let (_, bias) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::F32, [256])]);
            let (_, conv) = g.push_node(
                Op::Composite { name: "rime.depthwise_conv1d_fwd".into(), version: 1, attrs: vec![] },
                vec![x[0], w[0]],
                vec![Shape::new(FusionDtype::F32, [2, 128, 256])],
            );
            let (_, bcast_b) = g.push_node(Op::Broadcast { dims: vec![2] }, vec![bias[0]], vec![Shape::new(FusionDtype::F32, [2, 128, 256])]);
            let (_, biased) = g.push_node(Op::Binary(BinaryOp::Add), vec![conv[0], bcast_b[0]], vec![Shape::new(FusionDtype::F32, [2, 128, 256])]);
            let (_, sig) = g.push_node(Op::Unary(UnaryOp::Sigmoid), vec![biased[0]], vec![Shape::new(FusionDtype::F32, [2, 128, 256])]);
            let (_, silu) = g.push_node(Op::Binary(BinaryOp::Mul), vec![biased[0], sig[0]], vec![Shape::new(FusionDtype::F32, [2, 128, 256])]);
            let (_, cast) = g.push_node(Op::Convert, vec![silu[0]], vec![Shape::new(FusionDtype::Bf16, [2, 128, 256])]);
            g.outputs = vec![cast[0]];
            let plan = rewrite_graph_admitted(&g, target, &opts).unwrap();
            assert_eq!(plan.replacements.len(), 1);
            let rep = &plan.replacements[0];
            assert_eq!(rep.composite_name, "rime.depthwise_conv1d_fwd");
            assert!(rep.attrs.iter().any(|(k, v)| k == "has_bias" && *v == AttrVal::Bool(true)));
            assert!(rep.attrs.iter().any(|(k, v)| k == "has_silu" && *v == AttrVal::Bool(true)));
            assert_eq!(rep.operands[2].value, Some(bias[0]));
            assert_eq!(rep.results[0].dtype, FusionDtype::Bf16);
            compile_rep(rep);
        }

        // 5. Split gate/up `A @ W_gate` + `A @ W_up` -> `rime.swiglu(layout="apart")` ->
        //    `rime.block_quantize(mxfp8)` fuses into ONE `rime.gemm(b_parts=2, epilogue="swiglu", output_dtype="mxfp8")`.
        {
            let mut g = Graph::default();
            let (_, a) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [256, 256])]);
            let (_, wg) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::Bf16, [256, 256])]);
            let (_, wu) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::Bf16, [256, 256])]);
            let dot_dims = DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![1] };
            let (_, dg) = g.push_node(Op::Dot(dot_dims.clone()), vec![a[0], wg[0]], vec![Shape::new(FusionDtype::F32, [256, 256])]);
            let (_, du) = g.push_node(Op::Dot(dot_dims), vec![a[0], wu[0]], vec![Shape::new(FusionDtype::F32, [256, 256])]);
            let (_, sw) = g.push_node(
                Op::Composite {
                    name: "rime.swiglu".into(),
                    version: 1,
                    attrs: vec![("layout".into(), AttrVal::Str("apart".into())), ("backward".into(), AttrVal::Bool(false))],
                },
                vec![dg[0], du[0]],
                vec![Shape::new(FusionDtype::F32, [256, 256])],
            );
            let (_, bq) = g.push_node(
                Op::Composite {
                    name: "rime.block_quantize".into(),
                    version: 1,
                    attrs: vec![("format".into(), AttrVal::Str("mxfp8".into()))],
                },
                vec![sw[0]],
                vec![Shape::new(FusionDtype::F8E4M3Fn, [256, 256]), Shape::new(FusionDtype::F8E8M0Fnu, [256, 8])],
            );
            g.outputs = bq;
            let plan = rewrite_graph_admitted(&g, target, &opts).unwrap();
            assert_eq!(plan.replacements.len(), 1);
            let rep = &plan.replacements[0];
            assert_eq!(rep.composite_name, "rime.gemm");
            assert!(rep.attrs.iter().any(|(k, v)| k == "b_parts" && *v == AttrVal::I64(2)));
            assert!(rep.attrs.iter().any(|(k, v)| k == "epilogue" && *v == AttrVal::Str("swiglu".into())));
            assert!(rep.attrs.iter().any(|(k, v)| k == "output_dtype" && *v == AttrVal::Str("mxfp8".into())));
            assert_eq!(rep.operands.len(), 3);
            compile_rep(rep);

            // 5a-neg. `ceil_pow2_scale=true` must NOT be absorbed into OCP GEMM `output_dtype="mxfp8"`.
            let mut g_cp2 = g.clone();
            if let Some(Op::Composite { attrs, .. }) = g_cp2.nodes.last_mut().map(|n| &mut n.op) {
                attrs.push(("ceil_pow2_scale".into(), AttrVal::Bool(true)));
            }
            let plan_cp2 = rewrite_graph_admitted(&g_cp2, target, &opts).unwrap();
            assert!(
                !plan_cp2.replacements.iter().any(|r| r.composite_name == "rime.gemm"
                    && r.attrs.iter().any(|(k, v)| k == "output_dtype" && *v == AttrVal::Str("mxfp8".into()))),
                "GEMM MXFP8 epilogue must not absorb ceil_pow2_scale=true"
            );

            // 5b. Grouped split gate/up `rime.grouped_gmm` + `rime.swiglu(layout="apart")` ->
            //     ONE `rime.grouped_gmm(b_parts=2, epilogue="swiglu")` compiled to B300 PTX.
            let mut gg = Graph::default();
            let (_, ga) = gg.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [256, 256])]);
            let (_, gwg) = gg.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::Bf16, [4, 256, 256])]);
            let (_, gwu) = gg.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::Bf16, [4, 256, 256])]);
            let (_, goff) = gg.push_node(Op::Parameter(3), vec![], vec![Shape::new(FusionDtype::S32, [5])]);
            let (_, gdg) = gg.push_node(
                Op::Composite { name: "rime.grouped_gmm".into(), version: 1, attrs: vec![] },
                vec![ga[0], gwg[0], goff[0]],
                vec![Shape::new(FusionDtype::Bf16, [256, 256])],
            );
            let (_, gdu) = gg.push_node(
                Op::Composite { name: "rime.grouped_gmm".into(), version: 1, attrs: vec![] },
                vec![ga[0], gwu[0], goff[0]],
                vec![Shape::new(FusionDtype::Bf16, [256, 256])],
            );
            let (_, gsw) = gg.push_node(
                Op::Composite {
                    name: "rime.swiglu".into(),
                    version: 1,
                    attrs: vec![("layout".into(), AttrVal::Str("apart".into())), ("backward".into(), AttrVal::Bool(false))],
                },
                vec![gdg[0], gdu[0]],
                vec![Shape::new(FusionDtype::Bf16, [256, 256])],
            );
            gg.outputs = gsw;
            let gplan = rewrite_graph_admitted(&gg, target, &opts).unwrap();
            assert_eq!(gplan.replacements.len(), 1);
            let grep = &gplan.replacements[0];
            assert_eq!(grep.composite_name, "rime.grouped_gmm");
            assert!(grep.attrs.iter().any(|(k, v)| k == "b_parts" && *v == AttrVal::I64(2)));
            assert!(grep.attrs.iter().any(|(k, v)| k == "epilogue" && *v == AttrVal::Str("swiglu".into())));
            assert_eq!(grep.operands.len(), 4, "grouped b_parts=2 must carry [A, B_gate, B_up, offsets]");
            compile_rep(grep);
        }

        // 6. `rime.block_quantize(prologue=...)` with `prologue_sides` (`x * inv_rms * weight`).
        {
            let mut g = Graph::default();
            let (_, x) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [128, 256])]);
            let (_, inv_rms) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::F32, [128, 1])]);
            let (_, w) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::F32, [256])]);
            let (_, xf) = g.push_node(Op::Convert, vec![x[0]], vec![Shape::new(FusionDtype::F32, [128, 256])]);
            let (_, b_inv) = g.push_node(Op::Broadcast { dims: vec![0, 1] }, vec![inv_rms[0]], vec![Shape::new(FusionDtype::F32, [128, 256])]);
            let (_, scaled) = g.push_node(Op::Binary(BinaryOp::Mul), vec![xf[0], b_inv[0]], vec![Shape::new(FusionDtype::F32, [128, 256])]);
            let (_, b_w) = g.push_node(Op::Broadcast { dims: vec![1] }, vec![w[0]], vec![Shape::new(FusionDtype::F32, [128, 256])]);
            let (_, normed) = g.push_node(Op::Binary(BinaryOp::Mul), vec![scaled[0], b_w[0]], vec![Shape::new(FusionDtype::F32, [128, 256])]);
            let (_, bq) = g.push_node(
                Op::Composite {
                    name: "rime.block_quantize".into(),
                    version: 1,
                    attrs: vec![("format".into(), AttrVal::Str("mxfp8".into()))],
                },
                vec![normed[0]],
                vec![Shape::new(FusionDtype::F8E4M3Fn, [128, 256]), Shape::new(FusionDtype::F8E8M0Fnu, [128, 8])],
            );
            g.outputs = bq;
            let plan = rewrite_graph_admitted(&g, target, &opts).unwrap();
            assert_eq!(plan.replacements.len(), 1);
            let rep = &plan.replacements[0];
            assert_eq!(rep.composite_name, "rime.block_quantize");
            assert!(rep.attrs.iter().any(|(k, _)| k == "prologue"));
            assert_eq!(rep.operands.len(), 3, "must carry [x, inv_rms, weight] prologue_sides");
            assert_eq!(rep.operands[0].value, Some(x[0]));
            compile_rep(rep);
        }

        // 7. Split RMSNorm -> `rime.block_quantize(mxfp8)` fuses into `stats_only` +
        //    `rime.block_quantize(prologue=...)` with `[x, msq, weight]`.
        {
            let mut g = Graph::default();
            let (_, x) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [512, 1024])]);
            let (_, w) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::F32, [1024])]);
            let (_, norm) = g.push_node(
                Op::Composite {
                    name: "rime.row_norm_fwd".into(),
                    version: 1,
                    attrs: vec![
                        ("kind".into(), AttrVal::Str("rmsnorm".into())),
                        ("has_weight".into(), AttrVal::Bool(true)),
                        ("eps".into(), AttrVal::F64(1e-6)),
                    ],
                },
                vec![x[0], w[0]],
                vec![
                    Shape::new(FusionDtype::Bf16, [512, 1024]),
                    Shape::new(FusionDtype::F32, [512]),
                ],
            );
            let (_, bq) = g.push_node(
                Op::Composite {
                    name: "rime.block_quantize".into(),
                    version: 1,
                    attrs: vec![("format".into(), AttrVal::Str("mxfp8".into()))],
                },
                vec![norm[0]],
                vec![
                    Shape::new(FusionDtype::F8E4M3Fn, [512, 1024]),
                    Shape::new(FusionDtype::F8E8M0Fnu, [512, 32]),
                ],
            );
            g.outputs = vec![bq[0], bq[1], norm[1]];
            let plan = rewrite_graph_admitted(&g, target, &opts).unwrap();
            let norm_rep = plan.replacements.iter().find(|r| r.composite_name == "rime.row_norm_fwd").expect("split stats_only norm");
            assert!(norm_rep.attrs.iter().any(|(k, v)| k == "epilogue" && *v == AttrVal::Str("stats_only".into())));
            let bq_rep = plan.replacements.iter().find(|r| r.composite_name == "rime.block_quantize").expect("fused block_quantize");
            assert!(bq_rep.attrs.iter().any(|(k, _)| k == "prologue"));
            assert_eq!(bq_rep.operands[0].value, Some(x[0]));
            assert_eq!(bq_rep.operands.len(), 3, "must carry [x, msq, weight]");
            compile_rep(norm_rep);
            compile_rep(bq_rep);
        }

        // 8. Real admitted E2E `rime.recurrence_step_staged` -> `rime.row_norm_fwd(gate_form="gate_first")`
        //    -> `Convert(bf16)` compiled to B300 PTX, plus `gate_first_rounded` keeping F32 output.
        {
            let build_staged = |gate_form: &str| {
                let mut g = Graph::default();
                let (_, q) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [2, 1, 4, 64])]);
                let (_, k) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::Bf16, [2, 1, 4, 64])]);
                let (_, v) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::Bf16, [2, 1, 4, 64])]);
                let (_, st) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(FusionDtype::F32, [2, 4, 64, 64])]);
                let (_, dec) = g.push_node(Op::Parameter(4), vec![], vec![Shape::new(FusionDtype::F32, [2, 1, 4])]);
                let (_, beta) = g.push_node(Op::Parameter(5), vec![], vec![Shape::new(FusionDtype::F32, [2, 1, 4])]);
                let (_, z) = g.push_node(Op::Parameter(6), vec![], vec![Shape::new(FusionDtype::Bf16, [8, 64])]);
                let (_, w) = g.push_node(Op::Parameter(7), vec![], vec![Shape::new(FusionDtype::F32, [64])]);
                let (_, step) = g.push_node(
                    Op::Composite {
                        name: "rime.recurrence_step_staged".into(),
                        version: 1,
                        attrs: vec![
                            ("decay".into(), AttrVal::Str("per_head".into())),
                            ("delta_rule".into(), AttrVal::Bool(true)),
                            ("has_output".into(), AttrVal::Bool(true)),
                            ("last_only".into(), AttrVal::Bool(true)),
                        ],
                    },
                    vec![q[0], k[0], v[0], st[0], dec[0], beta[0]],
                    vec![Shape::new(FusionDtype::F32, [2, 1, 4, 64]), Shape::new(FusionDtype::F32, [2, 4, 64, 64])],
                );
                let (_, flat) = g.push_node(Op::Reshape, vec![step[0]], vec![Shape::new(FusionDtype::F32, [8, 64])]);
                let (_, norm) = g.push_node(
                    Op::Composite {
                        name: "rime.row_norm_fwd".into(),
                        version: 1,
                        attrs: vec![
                            ("kind".into(), AttrVal::Str("rmsnorm".into())),
                            ("gate_form".into(), AttrVal::Str(gate_form.into())),
                            ("eps".into(), AttrVal::F64(1e-6)),
                        ],
                    },
                    vec![flat[0], w[0], z[0]],
                    vec![Shape::new(FusionDtype::F32, [8, 64]), Shape::new(FusionDtype::F32, [8])],
                );
                let (_, cast) = g.push_node(Op::Convert, vec![norm[0]], vec![Shape::new(FusionDtype::Bf16, [8, 64])]);
                g.outputs = vec![cast[0], step[1]];
                g
            };
            let ok = rewrite_graph_admitted(&build_staged("gate_first"), target, &opts).unwrap();
            assert_eq!(ok.replacements.len(), 1);
            let rep = &ok.replacements[0];
            assert_eq!(rep.composite_name, "rime.recurrence_step_staged");
            assert_eq!(rep.results[0].dtype, FusionDtype::Bf16);
            compile_rep(rep);

            let rounded = rewrite_graph_admitted(&build_staged("gate_first_rounded"), target, &opts).unwrap();
            assert_eq!(rounded.replacements.len(), 1);
            assert_eq!(rounded.replacements[0].results[0].dtype, FusionDtype::F32);
            compile_rep(&rounded.replacements[0]);
        }

        // 9. Split `rime.row_norm_fwd` directly into packed/split (`b_parts=2`) SwiGLU GEMM/GMM
        //    (+ optional `mxfp8` block_quantize), compiling every emitted kernel to B300 PTX,
        //    verifying CM02 single-N-tile admission vs wide-N decline, `norm.accurate` &
        //    `uses_pdl` propagation, escaping-gate fallback, and explicit split-K preservation.
        {
            let sm90 = sm90_target();
            let opts_nogate = RewriteOptions { use_cost_gate: false, ..opts };
            // Separate ungated B300 PTX legality check (used for shapes whose default CM02 win lives
            // on H100 while B300's 64-thread settle declines narrow single-consumer projections).
            let compile_b300_split_norm_legality = |g: &Graph, tag: &str| {
                let b300_plan = rewrite_graph_admitted(g, target, &opts_nogate).unwrap();
                let b300_norm = b300_plan
                    .replacements
                    .iter()
                    .find(|r| r.composite_name == "rime.row_norm_fwd")
                    .unwrap_or_else(|| panic!("{tag}: b300 ungated stats_only norm missing: {b300_plan:?}"));
                assert!(
                    b300_norm.attrs.iter().any(|(k, v)| k == "epilogue" && *v == AttrVal::Str("stats_only".into())),
                    "{tag}: b300 norm must be stats_only"
                );
                let b300_gemm = b300_plan
                    .replacements
                    .iter()
                    .find(|r| r.composite_name == "rime.gemm")
                    .unwrap_or_else(|| panic!("{tag}: b300 ungated prologue_a gemm missing: {b300_plan:?}"));
                assert!(
                    b300_gemm.attrs.iter().any(|(k, _)| k == "prologue_a"),
                    "{tag}: b300 gemm missing prologue_a"
                );
                compile_rep(b300_norm);
                compile_rep(b300_gemm);
            };
            // A structurally valid split can lose to an unsplit product.
            // Check the gate against its saving before examining the full
            // split dataflow and compiling each emitted kernel.
            let qualify_split = |g: &Graph, device, tag: &str| {
                let run = |options| rewrite_graph_admitted_standalone_with(g, device, options, |_, _| true).unwrap();
                let default = run(&opts);
                let plan = run(&opts_nogate);
                let split = plan.replacements.iter().find(|r| r.composite_name == "rime.row_norm_fwd")
                    .expect("RMSNorm split must be structurally feasible");
                let saved: f64 = default.replacements.iter().map(|r| r.estimated_saved_seconds).sum();
                assert!(saved >= split.estimated_saved_seconds.max(0.0),
                    "{tag}: {saved} must at least match the feasible split's saving {}", split.estimated_saved_seconds);
                plan
            };
            let qualify_b300_split_norm_default = |g: &Graph, tag: &str, msq_val: rime_fusion::ir::ValueId, expected_operands: &[Option<rime_fusion::ir::ValueId>], expected_b_parts: u8, expect_hook: bool| {
                let plan = qualify_split(g, target, tag);
                let norm_rep = plan.replacements.iter().find(|r| r.composite_name == "rime.row_norm_fwd").unwrap();
                assert!(norm_rep.attrs.iter().any(|(k, v)| k == "epilogue" && *v == AttrVal::Str("stats_only".into())));
                assert!(norm_rep.attrs.iter().any(|(k, v)| k == "emit_msq" && *v == AttrVal::Bool(true)));
                assert_eq!(norm_rep.results.len(), 2, "{tag}: stats_only norm must emit only [inv(aux), msq]");
                assert!(norm_rep.results[0].value.is_none(), "{tag}: inv slot must remain auxiliary");
                assert_eq!(norm_rep.results[1].value, Some(msq_val), "{tag}: msq slot must bind original msq");
                let gemm_rep = plan
                    .replacements
                    .iter()
                    .find(|r| r.composite_name == "rime.gemm")
                    .unwrap_or_else(|| panic!("{tag}: B300 default-cost SwiGLU gemm missing: {plan:?}"));
                assert!(gemm_rep.attrs.iter().any(|(k, v)| k == "epilogue" && *v == AttrVal::Str("swiglu".into())));
                assert!(gemm_rep.attrs.iter().any(|(k, _)| k == "prologue_a"));
                assert_eq!(gemm_rep.attrs.iter().any(|(k, _)| k == "hook"), expect_hook, "{tag}: hook attr mismatch");
                assert_eq!(
                    gemm_rep.operands.iter().map(|s| s.value).collect::<Vec<_>>(),
                    expected_operands,
                    "{tag}: B300 default-cost gemm must consume raw x and norm's msq directly"
                );
                let _ = compile_rep_mode(norm_rep, true);
                let (admitted_gemm, _) = compile_rep_mode(gemm_rep, true);
                let dec = crate::stage4_gemm::Stage4GemmPlan::decode(&admitted_gemm.backend_config).unwrap();
                assert_eq!(dec.target_sm, rime_facts::TargetSm::Sm103a);
                assert_eq!(dec.req.epilogue, rime_ptx::codegen::gemm::plan::GemmEpilogue::SwigluPacked);
                assert_eq!(dec.b_parts, expected_b_parts);
                assert!(dec.hooks.a.is_some(), "{tag}: compiled B300 GEMM plan must carry prologue_a");
                assert_eq!(dec.hooks.epilogue.is_some(), expect_hook, "{tag}: compiled B300 GEMM plan hook mismatch");
            };
            let add_norm_shaped = |g: &mut Graph, x: rime_fusion::ir::ValueId, w: rime_fusion::ir::ValueId, rows: u64, cols: u64, acc: bool| {
                let mut attrs = vec![
                    ("kind".into(), AttrVal::Str("rmsnorm".into())),
                    ("has_weight".into(), AttrVal::Bool(true)),
                    ("eps".into(), AttrVal::F64(1e-6)),
                ];
                if acc {
                    attrs.push(("accurate".into(), AttrVal::Bool(true)));
                }
                g.push_node(
                    Op::Composite { name: "rime.row_norm_fwd".into(), version: 1, attrs },
                    vec![x, w],
                    vec![
                        Shape::new(FusionDtype::Bf16, [rows, cols]),
                        Shape::new(FusionDtype::F32, [rows]),
                    ],
                )
                .1
            };
            let add_norm = |g: &mut Graph, x: rime_fusion::ir::ValueId, w: rime_fusion::ir::ValueId, rows: u64, acc: bool| {
                add_norm_shaped(g, x, w, rows, 1024, acc)
            };
            let add_raw_sw = |g: &mut Graph, gate: rime_fusion::ir::ValueId, up: rime_fusion::ir::ValueId, rows: u64, cols: u64| {
                let (_, sig) = g.push_node(Op::Unary(UnaryOp::Sigmoid), vec![gate], vec![Shape::new(FusionDtype::F32, [rows, cols])]);
                let (_, silu) = g.push_node(Op::Binary(BinaryOp::Mul), vec![gate, sig[0]], vec![Shape::new(FusionDtype::F32, [rows, cols])]);
                let (_, sw) = g.push_node(Op::Binary(BinaryOp::Mul), vec![silu[0], up], vec![Shape::new(FusionDtype::F32, [rows, cols])]);
                g.push_node(Op::Convert, vec![sw[0]], vec![Shape::new(FusionDtype::Bf16, [rows, cols])]).1[0]
            };
            let dot_nk = DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![1] };
            let make_dense_split_shaped = |rows: u64, cols: u64, n_half: u64, acc: bool| {
                let mut g = Graph::default();
                let (_, x) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [rows, cols])]);
                let (_, nw) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::F32, [cols])]);
                let (_, wg) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::Bf16, [n_half, cols])]);
                let (_, wu) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(FusionDtype::Bf16, [n_half, cols])]);
                let norm = add_norm_shaped(&mut g, x[0], nw[0], rows, cols, acc);
                let (_, dg) = g.push_node(Op::Dot(dot_nk.clone()), vec![norm[0], wg[0]], vec![Shape::new(FusionDtype::F32, [rows, n_half])]);
                let (_, du) = g.push_node(Op::Dot(dot_nk.clone()), vec![norm[0], wu[0]], vec![Shape::new(FusionDtype::F32, [rows, n_half])]);
                (g, [x[0], nw[0], wg[0], wu[0]], norm, dg[0], du[0])
            };
            let make_dense_split = |rows: u64, n_half: u64, acc: bool| {
                make_dense_split_shaped(rows, 1024, n_half, acc)
            };

            // 9a. Single-N-tile (`16384x1024`, `n_half=64`, logical `N=128`) admits under default
            //     CM02 cost gate on H100 (`sm_90a`, 96 settle threads) with separate ungated B300
            //     PTX legality, while matched full-wave Blackwell B300 (`18944x1024`, `n_half=128`,
            //     logical `N=256`) qualifies default-cost B300 admission + compiled dataflow;
            //     wide-N (`512x1024`, `n_half=1024`, 16 N-tiles) declines norm split (no
            //     double-counting SwiGLU savings) while still emitting TMA `b_parts=2`; escaping
            //     gate falls back to 2 `prologue_a` launches.
            {
                let (mut g, _, norm, dg, du) = make_dense_split(16384, 64, false);
                let out = add_raw_sw(&mut g, dg, du, 16384, 64);
                g.outputs = vec![out, norm[1]];
                let plan = rewrite_graph_admitted(&g, sm90, &opts).unwrap();
                let norm_rep = plan.replacements.iter().find(|r| r.composite_name == "rime.row_norm_fwd").expect("stats_only norm");
                assert!(norm_rep.attrs.iter().any(|(k, v)| k == "epilogue" && *v == AttrVal::Str("stats_only".into())));
                let gemms: Vec<&Replacement> = plan.replacements.iter().filter(|r| r.composite_name == "rime.gemm").collect();
                assert_eq!(gemms.len(), 1, "RMSNorm -> split SwiGLU must fuse into 1 gemm: {plan:?}");
                let rep = gemms[0];
                assert!(rep.attrs.iter().any(|(k, v)| k == "b_parts" && *v == AttrVal::I64(2)));
                assert!(rep.attrs.iter().any(|(k, v)| k == "epilogue" && *v == AttrVal::Str("swiglu".into())));
                assert!(rep.attrs.iter().any(|(k, _)| k == "prologue_a"));
                assert!(rep.attrs.iter().any(|(k, _)| k == "hook"));
                assert_eq!(rep.operands.len(), 5, "must carry [x, wg, wu, msq, nw]");
                compile_b300_split_norm_legality(&g, "9a_legality");

                // Matched Blackwell B300 default-cost (`use_cost_gate: true`) witness: full-wave
                // `18944x1024` (`2 × 148 × 64`) × single Blackwell N-tile `n_half=128` (`logical N=256`).
                let (mut gb, [bx, bnw, bwg, bwu], bnorm, bdg, bdu) = make_dense_split(18944, 128, false);
                let bout = add_raw_sw(&mut gb, bdg, bdu, 18944, 128);
                gb.outputs = vec![bout, bnorm[1]];
                qualify_b300_split_norm_default(
                    &gb, "9a_b300_default", bnorm[1],
                    &[Some(bx), Some(bwg), Some(bwu), Some(bnorm[1]), Some(bnw)], 2, true,
                );

                // Wide-N (`logical_N=2048`, 16 N-tiles) must decline splitting RMSNorm under CM02
                // while boundary_fusion still fuses `b_parts=2` SwiGLU with TMA A.
                let (mut gw, _, wnorm, wdg, wdu) = make_dense_split(512, 1024, false);
                let wout = add_raw_sw(&mut gw, wdg, wdu, 512, 1024);
                gw.outputs = vec![wout, wnorm[1]];
                let wplan = rewrite_graph_admitted(&gw, target, &opts).unwrap();
                assert!(
                    !wplan.replacements.iter().any(|r| r.composite_name == "rime.row_norm_fwd"),
                    "wide-N 16-tile split-norm must decline under CM02: {wplan:?}"
                );
                let wgemm = wplan.replacements.iter().find(|r| r.composite_name == "rime.gemm").expect("TMA b_parts=2 gemm");
                assert!(wgemm.attrs.iter().any(|(k, v)| k == "b_parts" && *v == AttrVal::I64(2)));
                assert!(!wgemm.attrs.iter().any(|(k, _)| k == "prologue_a"));

                // Escaping gate must decline `b_parts=2` and fall back to 2 `prologue_a` launches.
                let (mut ge, _, enorm, edg, edu) = make_dense_split(16384, 64, false);
                let eout = add_raw_sw(&mut ge, edg, edu, 16384, 64);
                ge.outputs = vec![eout, edg, enorm[1]];
                let eplan = rewrite_graph_admitted(&ge, target, &opts_nogate).unwrap();
                let egemms: Vec<&Replacement> = eplan.replacements.iter().filter(|r| r.composite_name == "rime.gemm").collect();
                assert_eq!(egemms.len(), 2, "escaping gate must fall back to 2 prologue_a gemms: {eplan:?}");
                assert!(egemms.iter().all(|r| r.attrs.iter().any(|(k, _)| k == "prologue_a")));
            }

            // 9b. Dense packed `Dot` -> half-slices -> raw SwiGLU -> `Bf16` (cost-gated on H100
            //     with separate B300 legality at `N=128`, plus matched default-cost B300 at `N=256`).
            {
                let build_packed = |rows: u64, n_half: u64| {
                    let n_full = n_half * 2;
                    let mut g = Graph::default();
                    let (_, x) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [rows, 1024])]);
                    let (_, nw) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::F32, [1024])]);
                    let (_, wp) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::Bf16, [n_full, 1024])]);
                    let norm = add_norm(&mut g, x[0], nw[0], rows, false);
                    let (_, dp) = g.push_node(Op::Dot(dot_nk.clone()), vec![norm[0], wp[0]], vec![Shape::new(FusionDtype::F32, [rows, n_full])]);
                    let (_, s0) = g.push_node(Op::Slice { starts: vec![0, 0], limits: vec![rows, n_half], strides: vec![1, 1] }, vec![dp[0]], vec![Shape::new(FusionDtype::F32, [rows, n_half])]);
                    let (_, s1) = g.push_node(Op::Slice { starts: vec![0, n_half], limits: vec![rows, n_full], strides: vec![1, 1] }, vec![dp[0]], vec![Shape::new(FusionDtype::F32, [rows, n_half])]);
                    let out = add_raw_sw(&mut g, s0[0], s1[0], rows, n_half);
                    g.outputs = vec![out, norm[1]];
                    (g, [x[0], nw[0], wp[0]], norm[1])
                };
                let (g, _, _) = build_packed(16384, 64);
                let plan = rewrite_graph_admitted(&g, sm90, &opts).unwrap();
                let rep = plan.replacements.iter().find(|r| r.composite_name == "rime.gemm").expect("fused packed gemm");
                assert!(rep.attrs.iter().any(|(k, v)| k == "epilogue" && *v == AttrVal::Str("swiglu".into())));
                assert!(rep.attrs.iter().any(|(k, _)| k == "prologue_a"));
                assert!(rep.attrs.iter().any(|(k, _)| k == "hook"));
                assert_eq!(rep.operands.len(), 4, "must carry [x, wp, msq, nw]");
                compile_b300_split_norm_legality(&g, "9b_legality");

                let (gb, [bx, bnw, bwp], bmsq) = build_packed(18944, 128);
                qualify_b300_split_norm_default(
                    &gb, "9b_b300_default", bmsq,
                    &[Some(bx), Some(bwp), Some(bmsq), Some(bnw)], 1, true,
                );
            }

            // 9c. MoE split `rime.grouped_gmm` + `rime.grouped_gmm` -> raw SwiGLU -> `Bf16`
            //     (structural composition with `opts_nogate`, matching 2g's `experts` arm).
            {
                let mut g = Graph::default();
                let (_, x) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [512, 1024])]);
                let (_, nw) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::Bf16, [1024])]);
                let (_, wg) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::Bf16, [4, 1024, 1024])]);
                let (_, wu) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(FusionDtype::Bf16, [4, 1024, 1024])]);
                let (_, offs) = g.push_node(Op::Parameter(4), vec![], vec![Shape::new(FusionDtype::S32, [5])]);
                let norm = add_norm(&mut g, x[0], nw[0], 512, false);
                let gmm_op = Op::Composite { name: "rime.grouped_gmm".into(), version: 1, attrs: vec![("b_layout".into(), AttrVal::Str("kn".into()))] };
                let (_, dg) = g.push_node(gmm_op.clone(), vec![norm[0], wg[0], offs[0]], vec![Shape::new(FusionDtype::F32, [512, 1024])]);
                let (_, du) = g.push_node(gmm_op, vec![norm[0], wu[0], offs[0]], vec![Shape::new(FusionDtype::F32, [512, 1024])]);
                let out = add_raw_sw(&mut g, dg[0], du[0], 512, 1024);
                g.outputs = vec![out, norm[1]];
                let plan = rewrite_graph_admitted(&g, target, &opts_nogate).unwrap();
                let rep = plan.replacements.iter().find(|r| r.composite_name == "rime.grouped_gmm").expect("fused moe gmm");
                assert!(rep.attrs.iter().any(|(k, v)| k == "b_parts" && *v == AttrVal::I64(2)));
                assert!(rep.attrs.iter().any(|(k, v)| k == "epilogue" && *v == AttrVal::Str("swiglu".into())));
                assert!(rep.attrs.iter().any(|(k, _)| k == "prologue_a"));
                assert!(rep.attrs.iter().any(|(k, _)| k == "hook"));
                assert_eq!(rep.operands.len(), 6, "must carry [x, wg, wu, offs, msq, nw]");
                compile_rep(rep);
            }

            // 9d. Dense split `Dot` + `Dot` -> `rime.swiglu(apart, backward=false, uses_pdl=true)`
            //     -> `rime.block_quantize(mxfp8)` with `accurate = true` propagated from norm and
            //     `uses_pdl = true` preserved on H100/B300 (declined on Ampere where PDL is unsupported).
            {
                let build_mxfp8_swiglu = |rows: u64, n_half: u64| {
                    let (mut g, ids, norm, dg, du) = make_dense_split(rows, n_half, true);
                    let (_, sw) = g.push_node(
                        Op::Composite {
                            name: "rime.swiglu".into(),
                            version: 1,
                            attrs: vec![
                                ("layout".into(), AttrVal::Str("apart".into())),
                                ("backward".into(), AttrVal::Bool(false)),
                                ("uses_pdl".into(), AttrVal::Bool(true)),
                            ],
                        },
                        vec![dg, du],
                        vec![Shape::new(FusionDtype::F32, [rows, n_half])],
                    );
                    let (_, bq) = g.push_node(
                        Op::Composite { name: "rime.block_quantize".into(), version: 1, attrs: vec![("format".into(), AttrVal::Str("mxfp8".into()))] },
                        vec![sw[0]],
                        vec![Shape::new(FusionDtype::F8E4M3Fn, [rows, n_half]), Shape::new(FusionDtype::F8E8M0Fnu, [rows, n_half / 32])],
                    );
                    g.outputs = vec![bq[0], bq[1], norm[1]];
                    (g, ids, norm[1])
                };
                let (g, _, _) = build_mxfp8_swiglu(16384, 64);
                let plan = rewrite_graph_admitted(&g, sm90, &opts).unwrap();
                let rep = plan.replacements.iter().find(|r| r.composite_name == "rime.gemm").expect("fused mxfp8 swiglu gemm");
                assert!(rep.attrs.iter().any(|(k, v)| k == "b_parts" && *v == AttrVal::I64(2)));
                assert!(rep.attrs.iter().any(|(k, v)| k == "epilogue" && *v == AttrVal::Str("swiglu".into())));
                assert!(rep.attrs.iter().any(|(k, v)| k == "output_dtype" && *v == AttrVal::Str("mxfp8".into())));
                assert!(rep.attrs.iter().any(|(k, v)| k == "accurate" && *v == AttrVal::Bool(true)));
                assert!(rep.attrs.iter().any(|(k, v)| k == "uses_pdl" && *v == AttrVal::Bool(true)));
                assert!(rep.attrs.iter().any(|(k, _)| k == "prologue_a"));
                assert_eq!(rep.operands.len(), 5, "must carry [x, wg, wu, msq, nw]");
                compile_b300_split_norm_legality(&g, "9d_legality");

                let (gb, [bx, bnw, bwg, bwu], bmsq) = build_mxfp8_swiglu(18944, 128);
                qualify_b300_split_norm_default(
                    &gb, "9d_b300_default", bmsq,
                    &[Some(bx), Some(bwg), Some(bwu), Some(bmsq), Some(bnw)], 2, false,
                );

                // On Ampere (no PDL), absorbing `uses_pdl=true` from `rime.swiglu` must be declined
                // rather than silently dropping `uses_pdl`.
                let sm80 = DeviceTarget {
                    sm_major: 8, sm_minor: 0, arch_suffix: ArchSuffix::Base, sm_count: 108,
                    smem_per_block_optin: 163 * 1024, l2_bytes: 40 * 1024 * 1024, clock_mhz: 1410,
                    driver_ptx_major: 8, driver_ptx_minor: 7,
                };
                let (mut ga, _, _, dga, dua) = make_dense_split(512, 1024, false);
                let (_, swa) = ga.push_node(
                    Op::Composite {
                        name: "rime.swiglu".into(),
                        version: 1,
                        attrs: vec![
                            ("layout".into(), AttrVal::Str("apart".into())),
                            ("backward".into(), AttrVal::Bool(false)),
                            ("uses_pdl".into(), AttrVal::Bool(true)),
                        ],
                    },
                    vec![dga, dua],
                    vec![Shape::new(FusionDtype::F32, [512, 1024])],
                );
                ga.outputs = vec![swa[0]];
                let sm80_plan = rewrite_graph_admitted(&ga, sm80, &opts).unwrap();
                assert!(
                    !sm80_plan.replacements.iter().any(|r| r.attrs.iter().any(|(k, v)| k == "epilogue" && *v == AttrVal::Str("swiglu".into()))),
                    "SM80 must not drop uses_pdl=true from rime.swiglu: {sm80_plan:?}"
                );
            }

            // 9e. Explicit `requested_splits = 2` on two plain FP32 dense `rime.gemm` consumers
            //     of `rime.row_norm_fwd` feeding raw `silu(gate) * up` must NOT silently downgrade
            //     to 1-split `b_parts=2`: direct Stage 4 admission rejects `b_parts=2 + hook +
            //     requested_splits=2`, and rewriting preserves two `requested_splits=2` launches
            //     whose actual planned launch geometry keeps `splits == 2`.
            {
                let mut g = Graph::default();
                let (_, x) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [512, 1024])]);
                let (_, nw) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::Bf16, [1024])]);
                let (_, wg) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::Bf16, [1024, 1024])]);
                let (_, wu) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(FusionDtype::Bf16, [1024, 1024])]);
                let norm = add_norm(&mut g, x[0], nw[0], 512, false);
                let gemm_sp2 = Op::Composite {
                    name: "rime.gemm".into(),
                    version: 1,
                    attrs: vec![
                        ("b_layout".into(), AttrVal::Str("nk".into())),
                        ("requested_splits".into(), AttrVal::I64(2)),
                    ],
                };
                let (_, dg) = g.push_node(gemm_sp2.clone(), vec![norm[0], wg[0]], vec![Shape::new(FusionDtype::F32, [512, 1024])]);
                let (_, du) = g.push_node(gemm_sp2, vec![norm[0], wu[0]], vec![Shape::new(FusionDtype::F32, [512, 1024])]);
                let out = add_raw_sw(&mut g, dg[0], du[0], 512, 1024);
                g.outputs = vec![out, norm[1]];

                // Direct Stage 4 admission: the exact same `b_parts=2 + hook` request must be
                // accepted with `requested_splits=1` and declined with `requested_splits=2`.
                let mut sp_req = RegionPlanRequest {
                    target,
                    composite_name: "rime.gemm".into(),
                    composite_version: 1,
                    attrs: vec![
                        ("b_layout".into(), crate::wire::AttrValue::Str("nk".into())),
                        ("b_parts".into(), crate::wire::AttrValue::I64(2)),
                        ("epilogue".into(), crate::wire::AttrValue::Str("swiglu".into())),
                        ("hook".into(), crate::wire::AttrValue::Str(
                            "h1 l2;lane 0;lane 1;sigmoid 0;mul 0 2;mul 3 1;o 4 bf16".into(),
                        )),
                        ("requested_splits".into(), crate::wire::AttrValue::I64(1)),
                    ],
                    operands: vec![
                        TensorDesc { dtype: WireDtype::Bf16, dims: vec![512, 1024], minor_to_major: vec![] },
                        TensorDesc { dtype: WireDtype::Bf16, dims: vec![1024, 1024], minor_to_major: vec![] },
                        TensorDesc { dtype: WireDtype::Bf16, dims: vec![1024, 1024], minor_to_major: vec![] },
                    ],
                    results: vec![TensorDesc { dtype: WireDtype::Bf16, dims: vec![512, 1024], minor_to_major: vec![] }],
                    has_inplace_accumulator: false,
                };
                assert!(
                    matches!(plan_region(&sp_req).unwrap(), PlanOutcome::Accepted(_)),
                    "b_parts=2 + valid SwiGLU hook + requested_splits=1 must be accepted"
                );
                sp_req.attrs.last_mut().unwrap().1 = crate::wire::AttrValue::I64(2);
                assert!(
                    matches!(plan_region(&sp_req).unwrap(), PlanOutcome::Declined(_)),
                    "b_parts=2 + epilogue hook + requested_splits=2 must be declined, not downgraded to 1"
                );

                let plan = rewrite_graph_admitted(&g, target, &opts_nogate).unwrap();
                let gemms: Vec<&Replacement> = plan.replacements.iter().filter(|r| r.composite_name == "rime.gemm").collect();
                assert_eq!(gemms.len(), 2, "split-K pin must decline b_parts=2 merge and keep 2 split products: {plan:?}");
                for rep in gemms {
                    assert!(!rep.attrs.iter().any(|(k, v)| k == "b_parts" && *v == AttrVal::I64(2)));
                    assert!(rep.attrs.iter().any(|(k, v)| k == "requested_splits" && *v == AttrVal::I64(2)));
                    assert!(rep.attrs.iter().any(|(k, _)| k == "prologue_a"));
                    let (admitted, _) = compile_rep(rep);
                    let dec = crate::stage4_gemm::Stage4GemmPlan::decode(&admitted.backend_config).unwrap();
                    let actual_splits = match dec.plan_pair().unwrap() {
                        Some(pair) => pair.sums.launch_plan.unwrap().splits,
                        None => dec.plan_kernel().unwrap().launch_plan.unwrap().splits,
                    };
                    assert_eq!(actual_splits, 2, "planned launch geometry must preserve splits == 2");
                }
            }

            // 10. Split `rime.row_norm_fwd` directly into pre-existing Dew `GatedMLP` / 256-expert
            //     MoE `rime.gemm` & `rime.grouped_gmm` composites carrying `b_parts=2`,
            //     `epilogue="swiglu"`, `hook`, `gather_mode="gathered_rows"`, `first=true`,
            //     `scatter=true`, and `prologue_b` — verifying exact `a_sides` placement strictly
            //     before `b_sides`, `first`, and `scatter`, plus B300 PTX compilation.
            {
                let sw_hook = "h1 l2;lane 0;lane 1;sigmoid 0;mul 0 2;mul 3 1;o 4 bf16";
                let sw_gemm_op = Op::Composite {
                    name: "rime.gemm".into(),
                    version: 1,
                    attrs: vec![
                        ("b_layout".into(), AttrVal::Str("nk".into())),
                        ("b_parts".into(), AttrVal::I64(2)),
                        ("epilogue".into(), AttrVal::Str("swiglu".into())),
                        ("hook".into(), AttrVal::Str(sw_hook.into())),
                    ],
                };
                // 10a. Dew `GatedMLP`: `row_norm_fwd -> rime.gemm(b_parts=2, epilogue="swiglu", hook)`
                //      under H100 CM02 + separate B300 legality at `N=128`, plus matched default-cost
                //      Blackwell B300 admission + compiled dataflow at `18944x1024`, `n_half=128` (`N=256`).
                {
                    let build_mlp = |rows: u64, n_half: u64, nw_dt: FusionDtype| {
                        let mut g = Graph::default();
                        let (_, x) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [rows, 1024])]);
                        let (_, nw) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(nw_dt, [1024])]);
                        let (_, wg) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::Bf16, [n_half, 1024])]);
                        let (_, wu) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(FusionDtype::Bf16, [n_half, 1024])]);
                        let norm = add_norm(&mut g, x[0], nw[0], rows, false);
                        let (_, mlp) = g.push_node(
                            sw_gemm_op.clone(),
                            vec![norm[0], wg[0], wu[0]],
                            vec![Shape::new(FusionDtype::Bf16, [rows, n_half])],
                        );
                        g.outputs = vec![mlp[0], norm[1]];
                        (g, [x[0], nw[0], wg[0], wu[0]], norm[1])
                    };
                    let (g, [x, nw, wg, wu], msq) = build_mlp(16384, 64, FusionDtype::Bf16);
                    let plan = rewrite_graph_admitted(&g, sm90, &opts).unwrap();
                    let _ = plan.replacements.iter().find(|r| r.composite_name == "rime.row_norm_fwd").expect("stats_only norm");
                    let rep = plan.replacements.iter().find(|r| r.composite_name == "rime.gemm").expect("pre-hooked GatedMLP");
                    assert!(rep.attrs.iter().any(|(k, v)| k == "b_parts" && *v == AttrVal::I64(2)));
                    assert!(rep.attrs.iter().any(|(k, v)| k == "hook" && *v == AttrVal::Str(sw_hook.into())));
                    assert!(rep.attrs.iter().any(|(k, _)| k == "prologue_a"));
                    assert_eq!(rep.operands.iter().map(|s| s.value).collect::<Vec<_>>(), vec![Some(x), Some(wg), Some(wu), Some(msq), Some(nw)]);
                    compile_b300_split_norm_legality(&g, "10a_legality");

                    let (gb, [bx, bnw, bwg, bwu], bmsq) = build_mlp(18944, 128, FusionDtype::F32);
                    qualify_b300_split_norm_default(
                        &gb, "10a_b300_default", bmsq,
                        &[Some(bx), Some(bwg), Some(bwu), Some(bmsq), Some(bnw)], 2, true,
                    );
                }

                // 10b. Dew MoE block: `row_norm_fwd -> [router rime.gemm, expert rime.grouped_gmm(gather_mode="gathered_rows", b_parts=2, epilogue="swiglu", hook, first=true), shared_expert rime.gemm(b_parts=2, epilogue="swiglu", hook)]`
                //      (structural composition with `opts_nogate`, matching 2g's `experts` arm).
                {
                    let mut g = Graph::default();
                    let (_, x) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [512, 1024])]);
                    let (_, nw) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::Bf16, [1024])]);
                    let (_, wr) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::Bf16, [128, 1024])]);
                    let (_, wg) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(FusionDtype::Bf16, [8, 1024, 1024])]);
                    let (_, wu) = g.push_node(Op::Parameter(4), vec![], vec![Shape::new(FusionDtype::Bf16, [8, 1024, 1024])]);
                    let (_, offs) = g.push_node(Op::Parameter(5), vec![], vec![Shape::new(FusionDtype::S32, [5])]);
                    let (_, gath) = g.push_node(Op::Parameter(6), vec![], vec![Shape::new(FusionDtype::S32, [2048])]);
                    let (_, first_id) = g.push_node(Op::Parameter(7), vec![], vec![Shape::new(FusionDtype::S32, [1])]);
                    let (_, shg) = g.push_node(Op::Parameter(8), vec![], vec![Shape::new(FusionDtype::Bf16, [1024, 1024])]);
                    let (_, shu) = g.push_node(Op::Parameter(9), vec![], vec![Shape::new(FusionDtype::Bf16, [1024, 1024])]);
                    let norm = add_norm(&mut g, x[0], nw[0], 512, false);
                    let (_, router) = g.push_node(
                        Op::Composite { name: "rime.gemm".into(), version: 1, attrs: vec![("b_layout".into(), AttrVal::Str("nk".into()))] },
                        vec![norm[0], wr[0]],
                        vec![Shape::new(FusionDtype::F32, [512, 128])],
                    );
                    let (_, moe) = g.push_node(
                        Op::Composite {
                            name: "rime.grouped_gmm".into(),
                            version: 1,
                            attrs: vec![
                                ("b_layout".into(), AttrVal::Str("kn".into())),
                                ("b_parts".into(), AttrVal::I64(2)),
                                ("epilogue".into(), AttrVal::Str("swiglu".into())),
                                ("hook".into(), AttrVal::Str(sw_hook.into())),
                                ("gather_mode".into(), AttrVal::Str("gathered_rows".into())),
                                ("first".into(), AttrVal::Bool(true)),
                            ],
                        },
                        vec![norm[0], wg[0], wu[0], offs[0], gath[0], first_id[0]],
                        vec![Shape::new(FusionDtype::Bf16, [2048, 1024])],
                    );
                    let (_, shared) = g.push_node(
                        sw_gemm_op,
                        vec![norm[0], shg[0], shu[0]],
                        vec![Shape::new(FusionDtype::Bf16, [512, 1024])],
                    );
                    g.outputs = vec![router[0], moe[0], shared[0], norm[1]];
                    let plan = rewrite_graph_admitted(&g, target, &opts_nogate).unwrap();
                    assert_eq!(plan.replacements.len(), 4, "norm + router + moe + shared must all fuse: {plan:?}");
                    let moe_rep = plan.replacements.iter().find(|r| r.composite_name == "rime.grouped_gmm").expect("moe gmm");
                    assert!(moe_rep.attrs.iter().any(|(k, _)| k == "prologue_a"));
                    assert_eq!(
                        moe_rep.operands.iter().map(|s| s.value).collect::<Vec<_>>(),
                        vec![Some(x[0]), Some(wg[0]), Some(wu[0]), Some(offs[0]), Some(gath[0]), Some(norm[1]), Some(nw[0]), Some(first_id[0])],
                        "a_sides [msq, nw] must sit strictly before trailing `first` operand"
                    );
                    for rep in &plan.replacements {
                        compile_rep(rep);
                    }
                }

                // 10c. Pre-existing `rime.grouped_gmm(scatter=true, prologue_b=f32->bf16)` with
                //      1 b_side + `scatter`: `a_sides` must sit strictly before `b_sides` and `scatter`
                //      (dual-prologue structural check with `opts_nogate`, matching 2g's `master` arm).
                {
                    let mut g = Graph::default();
                    let (_, x) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [512, 1024])]);
                    let (_, nw) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::Bf16, [1024])]);
                    let (_, w) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::F32, [4, 1024, 1024])]);
                    let (_, offs) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(FusionDtype::S32, [5])]);
                    let (_, bscale) = g.push_node(Op::Parameter(4), vec![], vec![Shape::new(FusionDtype::F32, [4, 1024])]);
                    let (_, scat) = g.push_node(Op::Parameter(5), vec![], vec![Shape::new(FusionDtype::S32, [512])]);
                    let norm = add_norm(&mut g, x[0], nw[0], 512, false);
                    let prob = "h1 l1;s f32 g* -;lane 0;side 0;mul 0 1;o 2 bf16";
                    let (_, down) = g.push_node(
                        Op::Composite {
                            name: "rime.grouped_gmm".into(),
                            version: 1,
                            attrs: vec![
                                ("b_layout".into(), AttrVal::Str("nk".into())),
                                ("prologue_b".into(), AttrVal::Str(prob.into())),
                                ("scatter".into(), AttrVal::Bool(true)),
                            ],
                        },
                        vec![norm[0], w[0], offs[0], bscale[0], scat[0]],
                        vec![Shape::new(FusionDtype::Bf16, [512, 1024])],
                    );
                    g.outputs = vec![down[0], norm[1]];
                    let plan = rewrite_graph_admitted(&g, target, &opts_nogate).unwrap();
                    let rep = plan.replacements.iter().find(|r| r.composite_name == "rime.grouped_gmm").expect("scattered prologue_b gmm");
                    assert!(rep.attrs.iter().any(|(k, _)| k == "prologue_a"));
                    assert!(rep.attrs.iter().any(|(k, v)| k == "prologue_b" && *v == AttrVal::Str(prob.into())));
                    assert_eq!(
                        rep.operands.iter().map(|s| s.value).collect::<Vec<_>>(),
                        vec![Some(x[0]), Some(w[0]), Some(offs[0]), Some(norm[1]), Some(nw[0]), Some(bscale[0]), Some(scat[0])],
                        "a_sides [msq, nw] must sit strictly before b_sides [bscale] and trailing `scatter`"
                    );
                    compile_rep(rep);
                }

                // 10d. Omitted `output_dtype` with U8-coded `(codes, scales)` outputs (MXFP8 plain,
                //      MXFP8 gated `b_parts=2`, and NVFP4 packed `U8` codes + `U8` scales) infer
                //      identically to Stage 4 and split `rime.row_norm_fwd` cleanly under default
                //      CM02 (`16384x1024`, single N-tile `logical_N=128`), while existing
                //      `prologue_a` declines split.
                for (tag, b_parts, epilogue, w_n, code_cols, scale_cols, out_scale, gate_dev, rows, cols, w_dt) in [
                    ("mxfp8_u8_plain", 1i64, "plain", 128u64, 128u64, 4u64, None, sm90, 16384u64, 1024u64, FusionDtype::Bf16),
                    ("mxfp8_u8_swiglu", 2i64, "swiglu", 64u64, 64u64, 2u64, None, sm90, 16384u64, 1024u64, FusionDtype::Bf16),
                    ("nvfp4_u8_plain", 1i64, "plain", 128u64, 64u64, 8u64, Some(1.0f64), target, 18944u64, 2048u64, FusionDtype::F32),
                ] {
                    let mut g = Graph::default();
                    let (_, x) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [rows, cols])]);
                    let (_, nw) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(w_dt, [cols])]);
                    let (_, wg) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::Bf16, [w_n, cols])]);
                    let norm = add_norm_shaped(&mut g, x[0], nw[0], rows, cols, false);
                    let mut ops = vec![norm[0], wg[0]];
                    let norm_msq = norm[1];
                    let mut attrs = vec![("b_layout".into(), AttrVal::Str("nk".into()))];
                    if b_parts == 2 {
                        let (_, wu) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(FusionDtype::Bf16, [w_n, cols])]);
                        ops.push(wu[0]);
                        attrs.push(("b_parts".into(), AttrVal::I64(2)));
                        attrs.push(("epilogue".into(), AttrVal::Str(epilogue.into())));
                    }
                    if let Some(ts) = out_scale {
                        attrs.push(("out_tensor_scale".into(), AttrVal::F64(ts)));
                    }
                    let (_, qg) = g.push_node(
                        Op::Composite { name: "rime.gemm".into(), version: 1, attrs },
                        ops,
                        vec![Shape::new(FusionDtype::U8, [rows, code_cols]), Shape::new(FusionDtype::U8, [rows, scale_cols])],
                    );
                    g.outputs = vec![qg[0], qg[1], norm_msq];
                    let plan = qualify_split(&g, gate_dev, tag);
                    let rep = plan
                        .replacements
                        .iter()
                        .find(|r| r.composite_name == "rime.gemm")
                        .unwrap_or_else(|| panic!("{tag}: omitted output_dtype U8 block-quant gemm must split norm: {plan:?}"));
                    assert!(rep.attrs.iter().any(|(k, _)| k == "prologue_a"), "{tag}");
                    compile_b300_split_norm_legality(&g, tag);
                }
                {
                    let mut g = Graph::default();
                    let (_, x) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [16384, 1024])]);
                    let (_, nw) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::Bf16, [1024])]);
                    let (_, w) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::Bf16, [128, 1024])]);
                    let norm = add_norm(&mut g, x[0], nw[0], 16384, false);
                    let (_, already) = g.push_node(
                        Op::Composite {
                            name: "rime.gemm".into(),
                            version: 1,
                            attrs: vec![
                                ("b_layout".into(), AttrVal::Str("nk".into())),
                                ("prologue_a".into(), AttrVal::Str("h1 l1;lane 0;neg 0;o 1 bf16".into())),
                            ],
                        },
                        vec![norm[0], w[0]],
                        vec![Shape::new(FusionDtype::Bf16, [16384, 128])],
                    );
                    g.outputs = vec![already[0], norm[1]];
                    let plan = rewrite_graph_admitted(&g, target, &opts).unwrap();
                    assert!(
                        !plan.replacements.iter().any(|r| r.composite_name == "rime.row_norm_fwd"),
                        "existing prologue_a consumer must decline norm split: {plan:?}"
                    );
                }

                // 10e. A norm prologue and a bare dot have different materialization costs.
                // Only the post-fusion comparison selects between the native and library schedules.
                {
                    let mut g = Graph::default();
                    let (_, x) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [18944, 1024])]);
                    let (_, nw) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::F32, [1024])]);
                    let (_, w) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::Bf16, [128, 1024])]);
                    let norm = add_norm(&mut g, x[0], nw[0], 18944, false);
                    let (_, proj) = g.push_node(
                        Op::Composite {
                            name: "rime.gemm".into(),
                            version: 1,
                            attrs: vec![
                                ("b_layout".into(), AttrVal::Str("nk".into())),
                                ("output_dtype".into(), AttrVal::Str("bf16".into())),
                            ],
                        },
                        vec![norm[0], w[0]],
                        vec![Shape::new(FusionDtype::Bf16, [18944, 128])],
                    );
                    g.outputs = vec![proj[0], norm[1]];
                    let fused = qualify_split(&g, target, "norm to plain product");
                    let gemm_rep = fused
                        .replacements
                        .iter()
                        .find(|r| r.composite_name == "rime.gemm")
                        .unwrap_or_else(|| panic!("norm + plain BF16 rime.gemm must fuse on sm_103a: {fused:?}"));
                    assert!(gemm_rep.attrs.iter().any(|(k, _)| k == "prologue_a"));
                    assert!(fused.replacements.iter().any(|r| r.composite_name == "rime.row_norm_fwd"));
                    compile_rep_mode(gemm_rep, true);

                    // Check the library decision for the bare product as well.
                    let mut g_dot = Graph::default();
                    let (_, a) = g_dot.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [16384, 1024])]);
                    let (_, b) = g_dot.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::Bf16, [128, 1024])]);
                    let (_, dot) = g_dot.push_node(
                        Op::Dot(DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![1] }),
                        vec![a[0], b[0]],
                        vec![Shape::new(FusionDtype::Bf16, [16384, 128])],
                    );
                    g_dot.outputs = vec![dot[0]];
                    let plain_plan = rewrite_graph_admitted(&g_dot, target, &opts).unwrap();
                    let native = rewrite_graph_admitted_standalone_with(&g_dot, target, &opts, |_, _| true).unwrap();
                    assert_eq!(native.replacements.len(), 1);
                    check_product_selection(target, &native.replacements[0], &plain_plan);

                    // The same direct request must follow the selected rewrite unless pinned.
                    let standalone_req = |explicit: bool| RegionPlanRequest {
                        composite_name: "rime.gemm".into(),
                        composite_version: 1,
                        target,
                        operands: vec![
                            TensorDesc { dtype: WireDtype::Bf16, dims: vec![16384, 1024], minor_to_major: vec![1, 0] },
                            TensorDesc { dtype: WireDtype::Bf16, dims: vec![128, 1024], minor_to_major: vec![1, 0] },
                        ],
                        results: vec![TensorDesc { dtype: WireDtype::Bf16, dims: vec![16384, 128], minor_to_major: vec![1, 0] }],
                        attrs: if explicit {
                            vec![("explicit".into(), AttrValue::Bool(true))]
                        } else {
                            vec![]
                        },
                        has_inplace_accumulator: false,
                    };
                    assert_eq!(
                        plan_region(&standalone_req(false)).unwrap(),
                        plan_region(&replacement_request(target, &native.replacements[0]).unwrap()).unwrap()
                    );
                    assert!(
                        matches!(plan_region(&standalone_req(true)).unwrap(), PlanOutcome::Accepted(_)),
                        "explicit=true plain BF16 rime.gemm must stay on Rime on sm_103a"
                    );
                }
            }

            // 11. Multi-group gathered `rime.grouped_tgmm` (`G=32, N=2048, K=512`, `gathered_steps`):
            //     (a) BF16 `grouped_tgmm` -> `Convert(f32)` -> `Add(acc_f32)` fuses into hooked
            //         `rime.grouped_tgmm` with `group=true` `[G, N, K]` side and exact BF16 seed
            //         rounding (`round(bf16, lane0) + side0`), compiling cleanly to B300 PTX.
            //     (b) F32 `grouped_tgmm` -> dead-accumulator `Add(acc_f32)` lowers to native
            //         in-place `accumulate=true, inplace=true` preserving parallel split-K (`splits > 1`)
            //         and emitting `OutputAlias { result_index: 0, operand_index: 4 }`.
            {
                let build_tgmm_add_shape = |tgmm_dt: FusionDtype, m_tok: u64, m_src: u64, g_cnt: u64, n: u64, k: u64| {
                    let mut g = Graph::default();
                    let (_, dy) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [m_tok, n])]);
                    let (_, x) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::Bf16, [m_src, k])]);
                    let (_, offs) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::S32, [g_cnt + 1])]);
                    let (_, gath) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(FusionDtype::S32, [m_tok])]);
                    let (_, acc) = g.push_node(Op::Parameter(4), vec![], vec![Shape::new(FusionDtype::F32, [g_cnt, n, k])]);
                    let (_, tgmm) = g.push_node(
                        Op::Composite {
                            name: "rime.grouped_tgmm".into(),
                            version: 1,
                            attrs: vec![
                                ("gather_mode".into(), AttrVal::Str("gathered_steps".into())),
                                ("output_dtype".into(), AttrVal::Str(tgmm_dt.wire_tag().into())),
                            ],
                        },
                        vec![dy[0], x[0], offs[0], gath[0]],
                        vec![Shape::new(tgmm_dt, [g_cnt, n, k])],
                    );
                    let widened = if tgmm_dt == FusionDtype::F32 {
                        tgmm[0]
                    } else {
                        g.push_node(Op::Convert, vec![tgmm[0]], vec![Shape::new(FusionDtype::F32, [g_cnt, n, k])]).1[0]
                    };
                    let (_, sum) = g.push_node(
                        Op::Binary(BinaryOp::Add),
                        vec![acc[0], widened],
                        vec![Shape::new(FusionDtype::F32, [g_cnt, n, k])],
                    );
                    g.outputs = vec![sum[0]];
                    (g, dy[0], x[0], offs[0], gath[0], acc[0], sum[0])
                };

                // 11a: BF16 -> Convert(F32) -> Add(acc_f32): exact hooked grouped TGMM.
                let (g_bf16, dy, x, offs, gath, acc, sum) = build_tgmm_add_shape(FusionDtype::Bf16, 8192, 1024, 32, 2048, 512);
                let plan_bf16 = rewrite_graph_admitted(&g_bf16, target, &opts).unwrap();
                assert_eq!(plan_bf16.replacements.len(), 1, "bf16 tgmm+convert+add must fuse: {plan_bf16:?}");
                let rep_bf16 = &plan_bf16.replacements[0];
                assert_eq!(rep_bf16.composite_name, "rime.grouped_tgmm");
                assert!(rep_bf16.attrs.iter().any(|(k, v)| k == "gather_mode" && *v == AttrVal::Str("gathered_steps".into())));
                assert!(rep_bf16.attrs.iter().any(|(k, v)| k == "output_dtype" && *v == AttrVal::Str("f32".into())));
                let hook_str = rep_bf16.attrs.iter().find_map(|(k, v)| match (k.as_str(), v) {
                    ("hook", AttrVal::Str(s)) => Some(s.as_str()),
                    _ => None,
                }).expect("bf16 tgmm+convert+add must emit exact-rounding hook");
                let hook = rime_ptx::codegen::hooks::Program::parse(hook_str).expect("valid grouped hook");
                assert_eq!(hook.sides().len(), 1);
                assert!(hook.sides()[0].index.group, "side must use group=true for [G, N, K]");
                assert!(
                    hook.reads_lane_rounded_alone(0, rime_ptx::codegen::hooks::Dtype::Bf16),
                    "bf16 tgmm+convert+add hook must preserve BF16 seed rounding: {hook_str}"
                );
                assert!(
                    rep_bf16.attrs.iter().any(|(k, v)| k == "inplace_side" && *v == AttrVal::I64(0)),
                    "dead acc_f32 hook side must set inplace_side=0: {:?}",
                    rep_bf16.attrs
                );
                assert_eq!(
                    rep_bf16.operands.iter().map(|s| s.value).collect::<Vec<_>>(),
                    vec![Some(dy), Some(x), Some(offs), Some(gath), Some(acc)]
                );
                assert_eq!(rep_bf16.results[0].value, Some(sum));
                let (bf16_stage4, bf16_compiled) = compile_rep(rep_bf16);
                assert_eq!(
                    bf16_stage4.output_aliases,
                    vec![crate::wire::OutputAlias { result_index: 0, operand_index: 4 }],
                    "hooked BF16 TGMM must alias result 0 -> dead acc operand 4"
                );
                assert!(bf16_stage4.scratch_buffers.is_empty(), "single-split bf16 hooked TGMM must use zero scratch");
                assert_eq!(bf16_compiled.launches.len(), 1, "single-split bf16 hooked TGMM must emit 1 launch");

                // 11a-split: Split-K `SplitPair` BF16 -> Convert(F32) -> Add(acc_f32) must also
                // map `inplace_side=0` through `pair.finish_operands` to `OutputAlias { 0 -> 4 }`.
                let (g_bf16_sp, _, _, _, _, _, _) = build_tgmm_add_shape(FusionDtype::Bf16, 16384, 8192, 4, 128, 128);
                let plan_bf16_sp = rewrite_graph_admitted(&g_bf16_sp, target, &opts).unwrap();
                assert_eq!(plan_bf16_sp.replacements.len(), 1, "split-K bf16 tgmm+convert+add must fuse: {plan_bf16_sp:?}");
                let rep_bf16_sp = &plan_bf16_sp.replacements[0];
                assert!(
                    rep_bf16_sp.attrs.iter().any(|(k, v)| k == "inplace_side" && *v == AttrVal::I64(0)),
                    "split-K hooked BF16 TGMM must set inplace_side=0: {:?}",
                    rep_bf16_sp.attrs
                );
                let (sp_stage4, sp_compiled) = compile_rep(rep_bf16_sp);
                assert_eq!(
                    sp_stage4.output_aliases,
                    vec![crate::wire::OutputAlias { result_index: 0, operand_index: 4 }],
                    "split-K hooked BF16 TGMM must alias result 0 -> dead acc operand 4 across finish_operands"
                );
                assert_eq!(sp_compiled.launches.len(), 2, "split-K hooked BF16 TGMM must emit 2-launch SplitPair");

                // 11b: F32 -> dead-accumulator Add(acc_f32): native in-place accumulate=true on both
                //      saturated (G=32, splits=1) and parallel split-K (G=4, M=16384, splits>1) shapes.
                for (m_tok, m_src, g_cnt, n, k, expect_split) in [
                    (8192u64, 1024u64, 32u64, 2048u64, 512u64, false),
                    (16384, 8192, 4, 128, 128, true),
                ] {
                    let (g_f32, dy, x, offs, gath, acc, sum) = build_tgmm_add_shape(FusionDtype::F32, m_tok, m_src, g_cnt, n, k);
                    let plan_f32 = rewrite_graph_admitted(&g_f32, target, &opts).unwrap();
                    assert_eq!(plan_f32.replacements.len(), 1, "f32 tgmm+add must fuse in-place: {plan_f32:?}");
                    let rep_f32 = &plan_f32.replacements[0];
                    assert_eq!(rep_f32.composite_name, "rime.grouped_tgmm");
                    assert!(rep_f32.attrs.iter().any(|(k, v)| k == "accumulate" && *v == AttrVal::Bool(true)));
                    assert!(rep_f32.attrs.iter().any(|(k, v)| k == "inplace" && *v == AttrVal::Bool(true)));
                    assert!(!rep_f32.attrs.iter().any(|(k, _)| k == "hook"));
                    assert_eq!(
                        rep_f32.operands.iter().map(|s| s.value).collect::<Vec<_>>(),
                        vec![Some(dy), Some(x), Some(offs), Some(gath), Some(acc)]
                    );
                    assert_eq!(rep_f32.results[0].value, Some(sum));
                    let (f32_stage4, f32_compiled) = compile_rep(rep_f32);
                    assert_eq!(
                        f32_stage4.output_aliases,
                        vec![crate::wire::OutputAlias { result_index: 0, operand_index: 4 }],
                        "in-place TGMM accumulate must alias result 0 -> acc operand 4"
                    );
                    assert!(f32_stage4.scratch_buffers.is_empty(), "in-place TGMM accumulate uses zero scratch");
                    assert_eq!(f32_compiled.launches.len(), 1);
                    assert!(f32_compiled.launches[0].zeroed_output_indices.is_empty());
                    let dec_f32 = crate::stage4_gemm::Stage4GemmPlan::decode(&f32_stage4.backend_config).unwrap();
                    let splits = dec_f32.plan_kernel().unwrap().launch_plan.unwrap().splits;
                    if expect_split {
                        assert!(splits > 1, "in-place F32 TGMM accumulate must preserve parallel split-K, got {splits}");
                    } else {
                        assert_eq!(splits, 1);
                    }
                }
            }

            // 12. Weight `Op::Transpose([1, 0])` unwrapped on GEMMs claimed by BOTH
            //     `PlainProduct` (`try_fuse_matmul_inner`) AND `ExistingProduct` (`rms_split_fusion`).
            for existing_hook in [false, true] {
                let mut g = Graph::default();
                let (_, x) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [18944, 1024])]);
                let (_, nw) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::F32, [1024])]);
                let (_, w_nk) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::Bf16, [128, 1024])]);
                let norm = add_norm(&mut g, x[0], nw[0], 18944, false);
                let (tr_id, w_kn) = g.push_node(
                    Op::Transpose { perm: vec![1, 0] },
                    vec![w_nk[0]],
                    vec![Shape::new(FusionDtype::Bf16, [1024, 128])],
                );
                let mut gm_attrs = vec![("b_layout".into(), AttrVal::Str("kn".into()))];
                if existing_hook {
                    gm_attrs.push(("hook".into(), AttrVal::Str("h1 l1;lane 0;neg 0;round bf16 1;o 2 bf16".into())));
                }
                let (_, gm) = g.push_node(
                    Op::Composite { name: "rime.gemm".into(), version: 1, attrs: gm_attrs },
                    vec![norm[0], w_kn[0]],
                    vec![Shape::new(FusionDtype::Bf16, [18944, 128])],
                );
                g.outputs = vec![gm[0], norm[1]];
                let plan = qualify_split(&g, target, "transposed weight");
                let rep = plan.replacements.iter().find(|r| r.composite_name == "rime.gemm").expect("fused gemm");
                assert!(rep.attrs.iter().any(|(k, _)| k == "prologue_a"), "existing_hook={existing_hook}");
                assert!(rep.attrs.iter().any(|(k, v)| k == "b_layout" && *v == AttrVal::Str("nk".into())), "existing_hook={existing_hook}");
                assert!(rep.replaced_nodes.contains(&tr_id), "existing_hook={existing_hook}: must absorb weight transpose: {rep:?}");
                assert_eq!(rep.operands[1].value, Some(w_nk[0]), "existing_hook={existing_hook}");
                compile_rep_mode(rep, true);
            }

            // 13. P0 product-boundary & RMSNorm-split CM02 cost gate (`use_cost_gate=true`):
            //     A deep-K small-M/N split-weight (`b_parts=2`) `Dot(Bf16 -> F32)` pair
            //     (`M=64, n_half=64, K=32768`) -> `silu(gate) * up` loses parallel Split-K when
            //     fused into a single-CTA `b_parts=2` `epilogue="swiglu"` launch (`split_sums`
            //     requires `b_parts == 1`). `use_cost_gate=false` fuses it, whereas
            //     `use_cost_gate=true` rejects the slower fused schedule both standalone and
            //     behind an upstream `rime.row_norm_fwd`, while admitting profitable `[1024, 1024]`.
            {
                let build_swiglu = |m: u64, n_half: u64, k: u64, with_norm: bool| {
                    let mut g = Graph::default();
                    let (_, a) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [m, k])]);
                    let (_, wg) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::Bf16, [n_half, k])]);
                    let (_, wu) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::Bf16, [n_half, k])]);
                    let (dot_in, extra_out) = if with_norm {
                        let (_, nw) = g.push_node(Op::Parameter(3), vec![], vec![Shape::new(FusionDtype::Bf16, [k])]);
                        let norm = add_norm_shaped(&mut g, a[0], nw[0], m, k, false);
                        (norm[0], Some(norm[1]))
                    } else {
                        (a[0], None)
                    };
                    let (_, dg) = g.push_node(
                        Op::Dot(dot_nk.clone()),
                        vec![dot_in, wg[0]],
                        vec![Shape::new(FusionDtype::F32, [m, n_half])],
                    );
                    let (_, du) = g.push_node(
                        Op::Dot(dot_nk.clone()),
                        vec![dot_in, wu[0]],
                        vec![Shape::new(FusionDtype::F32, [m, n_half])],
                    );
                    let sw = add_raw_sw(&mut g, dg[0], du[0], m, n_half);
                    g.outputs = match extra_out {
                        Some(msq) => vec![sw, msq],
                        None => vec![sw],
                    };
                    g
                };

                for with_norm in [false, true] {
                    let g_deep_k = build_swiglu(64, 64, 32768, with_norm);
                    let plan_nogate = rewrite_graph_admitted(&g_deep_k, target, &opts_nogate).unwrap();
                    assert!(
                        plan_nogate.replacements.iter().any(|r| {
                            r.composite_name == "rime.gemm"
                                && r.attrs.iter().any(|(k, v)| k == "epilogue" && *v == AttrVal::Str("swiglu".into()))
                                && (!with_norm || r.attrs.iter().any(|(k, _)| k == "prologue_a"))
                        }),
                        "with_norm={with_norm}: use_cost_gate=false must still emit legal fused swiglu: {plan_nogate:?}"
                    );
                    let plan_gated = rewrite_graph_admitted(&g_deep_k, target, &opts).unwrap();
                    assert!(
                        !plan_gated.replacements.iter().any(|r| {
                            r.composite_name == "rime.gemm"
                                && r.attrs.iter().any(|(k, v)| k == "epilogue" && *v == AttrVal::Str("swiglu".into()))
                        }),
                        "with_norm={with_norm}: use_cost_gate=true must reject 1-CTA fused swiglu that sacrifices parallel split-K: {plan_gated:?}"
                    );
                }

                let g_good = build_swiglu(1024, 1024, 1024, false);
                let plan_good = rewrite_graph_admitted(&g_good, target, &opts).unwrap();
                let rep_good = plan_good
                    .replacements
                    .iter()
                    .find(|r| {
                        r.composite_name == "rime.gemm"
                            && r.attrs.iter().any(|(k, v)| k == "epilogue" && *v == AttrVal::Str("swiglu".into()))
                    })
                    .expect("use_cost_gate=true must admit profitable packed swiglu");
                assert!(rep_good.estimated_saved_seconds > 0.0);
                compile_rep(rep_good);
            }

            // 14. Typed `Op::Gather(GatherDims)` wire round-trip + Stage 5 `rime.gather_row`
            //     recognition covering BOTH:
            //     (a) Form B (`loop_reduce_fusion.35` MoE slot-sums pattern: `Concat([bf16, 0])`
            //         gathered by flattened `s32[T*K]` proven non-negative via `Iota -> sort ->
            //         Select`, reshaped `[T, K, D]`, widened, weighted, summed, narrowed to bf16),
            //     (b) Form A (explicit two-sided `(idx >= 0) & (idx < N)` `Select`, composing in
            //         Round 1 with `row_hook_fusion` `Add(initial) -> Convert(bf16)` into ONE
            //         `rime.gather_row(has_initial=true, output_dtype="bf16")`), and
            //     (c) negative controls: unconstrained `Parameter` indices in Form B (preserves
            //         negative clamping) and `accurate=true` weighted gather (preserves mul+add).
            {
                let (rows, tokens, k, cols) = (1024u64, 512u64, 8u64, 256u64);
                let tk = tokens * k;
                let g1d = GatherDims {
                    offset_dims: vec![1],
                    collapsed_slice_dims: vec![0],
                    start_index_map: vec![0],
                    index_vector_dim: 1,
                    slice_sizes: vec![1, cols],
                };
                // 14a. Form B (`Concat([rows, zeros])[table]` * `Concat([weights, 0.0])[table]`,
                //      exact MoE `_slot_sums_meaning` / `loop_reduce_fusion.35` pattern with
                //      `Iota -> sort -> Select` non-neg `table` and provably zero sentinel weights).
                let mut gb = Graph::default();
                let (_, x_rows) = gb.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [rows, cols])]);
                let (_, keys) = gb.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::S32, [tk])]);
                let (_, keep) = gb.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::Pred, [tk])]);
                let (_, w_slots) = gb.push_node(Op::Parameter(3), vec![], vec![Shape::new(FusionDtype::F32, [rows])]);
                let (_, iota) = gb.push_node(Op::Iota { dim: 0 }, vec![], vec![Shape::new(FusionDtype::S32, [tk])]);
                let (_, sorted) = gb.push_node(
                    Op::Opaque { opcode: "sort".into() },
                    vec![keys[0], iota[0]],
                    vec![Shape::new(FusionDtype::S32, [tk]), Shape::new(FusionDtype::S32, [tk])],
                );
                let (_, sent_c) = gb.push_node(
                    Op::Constant(ScalarConst::I64(rows as i64)),
                    vec![],
                    vec![Shape::new(FusionDtype::S32, [tk])],
                );
                let (_, tbl_1d) = gb.push_node(
                    Op::Select,
                    vec![keep[0], sorted[1], sent_c[0]],
                    vec![Shape::new(FusionDtype::S32, [tk])],
                );
                let (_, z_pad) = gb.push_node(
                    Op::Constant(ScalarConst::from_f32(0.0)),
                    vec![],
                    vec![Shape::new(FusionDtype::Bf16, [1, cols])],
                );
                let (cat_id, padded) = gb.push_node(
                    Op::Concatenate { dim: 0 },
                    vec![x_rows[0], z_pad[0]],
                    vec![Shape::new(FusionDtype::Bf16, [rows + 1, cols])],
                );
                let (_, g_flat) = gb.push_node(
                    Op::Gather(g1d.clone()),
                    vec![padded[0], tbl_1d[0]],
                    vec![Shape::new(FusionDtype::Bf16, [tk, cols])],
                );
                let (_, g_3d) = gb.push_node(Op::Reshape, vec![g_flat[0]], vec![Shape::new(FusionDtype::Bf16, [tokens, k, cols])]);
                let (_, g_f32) = gb.push_node(Op::Convert, vec![g_3d[0]], vec![Shape::new(FusionDtype::F32, [tokens, k, cols])]);
                let (_, wz) = gb.push_node(Op::Constant(ScalarConst::from_f32(0.0)), vec![], vec![Shape::new(FusionDtype::F32, [1])]);
                let (_, wcat) = gb.push_node(Op::Concatenate { dim: 0 }, vec![w_slots[0], wz[0]], vec![Shape::new(FusionDtype::F32, [rows + 1])]);
                let (_, wg_flat) = gb.push_node(
                    Op::Gather(GatherDims {
                        offset_dims: vec![],
                        collapsed_slice_dims: vec![0],
                        start_index_map: vec![0],
                        index_vector_dim: 1,
                        slice_sizes: vec![1],
                    }),
                    vec![wcat[0], tbl_1d[0]],
                    vec![Shape::new(FusionDtype::F32, [tk])],
                );
                let (_, w_tk) = gb.push_node(Op::Reshape, vec![wg_flat[0]], vec![Shape::new(FusionDtype::F32, [tokens, k])]);
                let (_, w_bcast) = gb.push_node(
                    Op::Broadcast { dims: vec![0, 1] },
                    vec![w_tk[0]],
                    vec![Shape::new(FusionDtype::F32, [tokens, k, cols])],
                );
                let (_, prod) = gb.push_node(
                    Op::Binary(BinaryOp::Mul),
                    vec![g_f32[0], w_bcast[0]],
                    vec![Shape::new(FusionDtype::F32, [tokens, k, cols])],
                );
                let (_, sum) = gb.push_node(
                    Op::Reduce { dims: vec![1], kind: ReduceKind::Sum },
                    vec![prod[0]],
                    vec![Shape::new(FusionDtype::F32, [tokens, cols])],
                );
                let (_, out_bf) = gb.push_node(Op::Convert, vec![sum[0]], vec![Shape::new(FusionDtype::Bf16, [tokens, cols])]);
                gb.outputs = vec![out_bf[0]];

                // Verify RXGW wire round-trip of `Op::Gather(GatherDims)`.
                let req_bytes = GraphRewriteRequest { target, options: opts.clone(), graph: gb.clone() }
                    .encode()
                    .expect("encode gather graph");
                let req_rt = GraphRewriteRequest::decode(&req_bytes).expect("decode gather graph");
                assert!(req_rt.graph.nodes.iter().any(|n| matches!(&n.op, Op::Gather(d) if d == &g1d)));

                let plan_b = rewrite_graph_admitted(&req_rt.graph, target, &opts).unwrap();
                assert_eq!(plan_b.replacements.len(), 1, "Form B must fold into 1 rime.gather_row: {plan_b:?}");
                let rep_b = &plan_b.replacements[0];
                assert_eq!(rep_b.composite_name, "rime.gather_row");
                assert!(rep_b.replaced_nodes.contains(&cat_id), "private padded Concat must be absorbed");
                assert!(rep_b.attrs.iter().any(|(k, v)| k == "routes" && *v == AttrVal::I64(8)));
                assert!(rep_b.attrs.iter().any(|(k, v)| k == "output_dtype" && *v == AttrVal::Str("bf16".into())));
                let (_, compiled_b) = compile_rep(rep_b);
                assert!(
                    matches!(
                        &compiled_b.launches[0].payload,
                        crate::wire::CompiledKernelPayload::Ptx(ptx) if ptx.contains("ld.global.v4.b32")
                    ),
                    "compiled gather_row must emit predicated v4 PTX loads"
                );

                // Negative control: `accurate=true` must decline weighted FMA fusion.
                let acc_opts = RewriteOptions { accurate: true, ..opts.clone() };
                assert!(rewrite_graph_admitted(&gb, target, &acc_opts).unwrap().replacements.is_empty());

                // Negative control: Form B with unconstrained Parameter index must NOT match.
                let mut g_neg = Graph::default();
                let (_, nr) = g_neg.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [rows, cols])]);
                let (_, ni) = g_neg.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::S32, [tk])]);
                let (_, nz) = g_neg.push_node(Op::Constant(ScalarConst::from_f32(0.0)), vec![], vec![Shape::new(FusionDtype::Bf16, [1, cols])]);
                let (_, np) = g_neg.push_node(Op::Concatenate { dim: 0 }, vec![nr[0], nz[0]], vec![Shape::new(FusionDtype::Bf16, [rows + 1, cols])]);
                let (_, ng) = g_neg.push_node(Op::Gather(g1d), vec![np[0], ni[0]], vec![Shape::new(FusionDtype::Bf16, [tk, cols])]);
                let (_, n3) = g_neg.push_node(Op::Reshape, vec![ng[0]], vec![Shape::new(FusionDtype::Bf16, [tokens, k, cols])]);
                let (_, nf) = g_neg.push_node(Op::Convert, vec![n3[0]], vec![Shape::new(FusionDtype::F32, [tokens, k, cols])]);
                let (_, ns) = g_neg.push_node(Op::Reduce { dims: vec![1], kind: ReduceKind::Sum }, vec![nf[0]], vec![Shape::new(FusionDtype::F32, [tokens, cols])]);
                g_neg.outputs = vec![ns[0]];
                assert!(
                    rewrite_graph_admitted(&g_neg, target, &opts).unwrap().replacements.is_empty(),
                    "Form B must reject unconstrained S32 Parameter index to preserve negative clamping"
                );

                // 14b. Form A (outer `Select(in_bounds, Mul(Gather, w), 0.0)`) + residual `Add(init)`
                //      -> `Convert(bf16)` composes across Round 0 + Round 1 into ONE `has_initial=true`.
                //      Also verify unconstrained `Parameter` weight multiplied OUTSIDE `Select` is
                //      rejected (preserves `0.0 * NaN -> NaN` on invalid routes).
                let g2d = GatherDims {
                    offset_dims: vec![2],
                    collapsed_slice_dims: vec![0],
                    start_index_map: vec![0],
                    index_vector_dim: 2,
                    slice_sizes: vec![1, cols],
                };
                for (select_outside_mul, expect_fused) in [(true, true), (false, false)] {
                    let mut ga = Graph::default();
                    let (_, ar) = ga.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [rows, cols])]);
                    let (_, ai) = ga.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::S32, [tokens, k])]);
                    let (_, aw) = ga.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::F32, [tokens, k])]);
                    let (_, ainit) = ga.push_node(Op::Parameter(3), vec![], vec![Shape::new(FusionDtype::Bf16, [tokens, cols])]);
                    let (_, c0) = ga.push_node(Op::Constant(ScalarConst::I64(0)), vec![], vec![Shape::new(FusionDtype::S32, [tokens, k])]);
                    let (_, cn) = ga.push_node(Op::Constant(ScalarConst::I64(rows as i64)), vec![], vec![Shape::new(FusionDtype::S32, [tokens, k])]);
                    let (_, ge0) = ga.push_node(Op::Compare(CompareOp::Ge), vec![ai[0], c0[0]], vec![Shape::new(FusionDtype::Pred, [tokens, k])]);
                    let (_, ltn) = ga.push_node(Op::Compare(CompareOp::Lt), vec![ai[0], cn[0]], vec![Shape::new(FusionDtype::Pred, [tokens, k])]);
                    let (_, ok) = ga.push_node(Op::Binary(BinaryOp::And), vec![ge0[0], ltn[0]], vec![Shape::new(FusionDtype::Pred, [tokens, k])]);
                    let (_, okb) = ga.push_node(Op::Broadcast { dims: vec![0, 1] }, vec![ok[0]], vec![Shape::new(FusionDtype::Pred, [tokens, k, cols])]);
                    let (_, ag) = ga.push_node(Op::Gather(g2d.clone()), vec![ar[0], ai[0]], vec![Shape::new(FusionDtype::Bf16, [tokens, k, cols])]);
                    let (_, agf) = ga.push_node(Op::Convert, vec![ag[0]], vec![Shape::new(FusionDtype::F32, [tokens, k, cols])]);
                    let (_, zf) = ga.push_node(Op::Constant(ScalarConst::from_f32(0.0)), vec![], vec![Shape::new(FusionDtype::F32, [tokens, k, cols])]);
                    let (_, awb) = ga.push_node(Op::Broadcast { dims: vec![0, 1] }, vec![aw[0]], vec![Shape::new(FusionDtype::F32, [tokens, k, cols])]);
                    let red_in = if select_outside_mul {
                        let (_, ap) = ga.push_node(Op::Binary(BinaryOp::Mul), vec![agf[0], awb[0]], vec![Shape::new(FusionDtype::F32, [tokens, k, cols])]);
                        ga.push_node(Op::Select, vec![okb[0], ap[0], zf[0]], vec![Shape::new(FusionDtype::F32, [tokens, k, cols])]).1[0]
                    } else {
                        let (_, am) = ga.push_node(Op::Select, vec![okb[0], agf[0], zf[0]], vec![Shape::new(FusionDtype::F32, [tokens, k, cols])]);
                        ga.push_node(Op::Binary(BinaryOp::Mul), vec![am[0], awb[0]], vec![Shape::new(FusionDtype::F32, [tokens, k, cols])]).1[0]
                    };
                    let (_, asum) = ga.push_node(Op::Reduce { dims: vec![1], kind: ReduceKind::Sum }, vec![red_in], vec![Shape::new(FusionDtype::F32, [tokens, cols])]);
                    let (_, initf) = ga.push_node(Op::Convert, vec![ainit[0]], vec![Shape::new(FusionDtype::F32, [tokens, cols])]);
                    let (_, aadd) = ga.push_node(Op::Binary(BinaryOp::Add), vec![asum[0], initf[0]], vec![Shape::new(FusionDtype::F32, [tokens, cols])]);
                    let (_, aout) = ga.push_node(Op::Convert, vec![aadd[0]], vec![Shape::new(FusionDtype::Bf16, [tokens, cols])]);
                    ga.outputs = vec![aout[0]];
                    let plan_a = rewrite_graph_admitted(&ga, target, &opts).unwrap();
                    if expect_fused {
                        assert_eq!(plan_a.replacements.len(), 1, "Form A + residual must compose into 1 gather_row: {plan_a:?}");
                        let rep_a = &plan_a.replacements[0];
                        assert_eq!(rep_a.composite_name, "rime.gather_row");
                        assert!(rep_a.attrs.iter().any(|(k, v)| k == "has_initial" && *v == AttrVal::Bool(true)));
                        assert!(rep_a.attrs.iter().any(|(k, v)| k == "output_dtype" && *v == AttrVal::Str("bf16".into())));
                        compile_rep(rep_a);
                    } else {
                        assert!(
                            plan_a.replacements.is_empty(),
                            "unconstrained Parameter weight multiplied outside Select must not drop 0*NaN: {plan_a:?}"
                        );
                    }
                }

                // 14c. Negative P0 regressions:
                //   - `broadcast(valid(idx), dims=[0, 2])` masks features (not routes!) when K == D == 2;
                //     must NOT match either for broadcast-around-compare or compare-inside-broadcast.
                //   - `Clamp(0, x, hi)` with unconstrained `hi` (can be `-1` when empty) must NOT pass
                //     `nonneg_s32`, whereas `Clamp(0, x, const_pos)` DOES pass.
                {
                    let (t2, k2, d2) = (4u64, 2u64, 2u64);
                    let g_kd = GatherDims {
                        offset_dims: vec![2],
                        collapsed_slice_dims: vec![0],
                        start_index_map: vec![0],
                        index_vector_dim: 2,
                        slice_sizes: vec![1, d2],
                    };
                    for (bcast_dims, compare_inside, expect_match) in [
                        (vec![0, 2], false, false), // feature-axis mask! must reject
                        (vec![0, 2], true, false),  // compare-inside feature broadcast! must reject
                        (vec![0, 1], true, true),   // valid route-axis compare-inside-broadcast
                    ] {
                        let mut gm = Graph::default();
                        let (_, mr) = gm.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::F32, [4, d2])]);
                        let (_, mi) = gm.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::S32, [t2, k2])]);
                        let ok_full = if compare_inside {
                            let (_, ib) = gm.push_node(Op::Broadcast { dims: bcast_dims.clone() }, vec![mi[0]], vec![Shape::new(FusionDtype::S32, [t2, k2, d2])]);
                            let (_, c0) = gm.push_node(Op::Constant(ScalarConst::I64(0)), vec![], vec![Shape::new(FusionDtype::S32, [t2, k2, d2])]);
                            let (_, c4) = gm.push_node(Op::Constant(ScalarConst::I64(4)), vec![], vec![Shape::new(FusionDtype::S32, [t2, k2, d2])]);
                            let (_, ge) = gm.push_node(Op::Compare(CompareOp::Ge), vec![ib[0], c0[0]], vec![Shape::new(FusionDtype::Pred, [t2, k2, d2])]);
                            let (_, lt) = gm.push_node(Op::Compare(CompareOp::Lt), vec![ib[0], c4[0]], vec![Shape::new(FusionDtype::Pred, [t2, k2, d2])]);
                            gm.push_node(Op::Binary(BinaryOp::And), vec![ge[0], lt[0]], vec![Shape::new(FusionDtype::Pred, [t2, k2, d2])]).1[0]
                        } else {
                            let (_, c0) = gm.push_node(Op::Constant(ScalarConst::I64(0)), vec![], vec![Shape::new(FusionDtype::S32, [t2, k2])]);
                            let (_, c4) = gm.push_node(Op::Constant(ScalarConst::I64(4)), vec![], vec![Shape::new(FusionDtype::S32, [t2, k2])]);
                            let (_, ge) = gm.push_node(Op::Compare(CompareOp::Ge), vec![mi[0], c0[0]], vec![Shape::new(FusionDtype::Pred, [t2, k2])]);
                            let (_, lt) = gm.push_node(Op::Compare(CompareOp::Lt), vec![mi[0], c4[0]], vec![Shape::new(FusionDtype::Pred, [t2, k2])]);
                            let (_, ok2) = gm.push_node(Op::Binary(BinaryOp::And), vec![ge[0], lt[0]], vec![Shape::new(FusionDtype::Pred, [t2, k2])]);
                            gm.push_node(Op::Broadcast { dims: bcast_dims.clone() }, vec![ok2[0]], vec![Shape::new(FusionDtype::Pred, [t2, k2, d2])]).1[0]
                        };
                        let (_, mg) = gm.push_node(Op::Gather(g_kd.clone()), vec![mr[0], mi[0]], vec![Shape::new(FusionDtype::F32, [t2, k2, d2])]);
                        let (_, mz) = gm.push_node(Op::Constant(ScalarConst::from_f32(0.0)), vec![], vec![Shape::new(FusionDtype::F32, [t2, k2, d2])]);
                        let (_, ms) = gm.push_node(Op::Select, vec![ok_full, mg[0], mz[0]], vec![Shape::new(FusionDtype::F32, [t2, k2, d2])]);
                        let (_, msum) = gm.push_node(Op::Reduce { dims: vec![1], kind: ReduceKind::Sum }, vec![ms[0]], vec![Shape::new(FusionDtype::F32, [t2, d2])]);
                        gm.outputs = vec![msum[0]];
                        let got = rewrite_graph_admitted(&gm, target, &opts).unwrap();
                        assert_eq!(
                            !got.replacements.is_empty(),
                            expect_match,
                            "bcast_dims={bcast_dims:?} compare_inside={compare_inside}: {got:?}"
                        );
                    }

                    // Clamp(0, x, hi): unconstrained `hi` must be rejected; non-negative const `hi` accepted.
                    for (hi_is_const_pos, expect_match) in [(false, false), (true, true)] {
                        let mut gc = Graph::default();
                        let (_, cr) = gc.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [rows, cols])]);
                        let (_, cx) = gc.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::S32, [tokens, k])]);
                        let (_, chi_p) = gc.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::S32, [tokens, k])]);
                        let (_, clo) = gc.push_node(Op::Constant(ScalarConst::I64(0)), vec![], vec![Shape::new(FusionDtype::S32, [tokens, k])]);
                        let chi = if hi_is_const_pos {
                            gc.push_node(Op::Constant(ScalarConst::I64(rows as i64)), vec![], vec![Shape::new(FusionDtype::S32, [tokens, k])]).1[0]
                        } else {
                            chi_p[0]
                        };
                        let (_, cl) = gc.push_node(Op::Clamp, vec![clo[0], cx[0], chi], vec![Shape::new(FusionDtype::S32, [tokens, k])]);
                        let (_, cz) = gc.push_node(Op::Constant(ScalarConst::from_f32(0.0)), vec![], vec![Shape::new(FusionDtype::Bf16, [1, cols])]);
                        let (_, ccat) = gc.push_node(Op::Concatenate { dim: 0 }, vec![cr[0], cz[0]], vec![Shape::new(FusionDtype::Bf16, [rows + 1, cols])]);
                        let (_, cg) = gc.push_node(
                            Op::Gather(GatherDims {
                                offset_dims: vec![2],
                                collapsed_slice_dims: vec![0],
                                start_index_map: vec![0],
                                index_vector_dim: 2,
                                slice_sizes: vec![1, cols],
                            }),
                            vec![ccat[0], cl[0]],
                            vec![Shape::new(FusionDtype::Bf16, [tokens, k, cols])],
                        );
                        let (_, cf) = gc.push_node(Op::Convert, vec![cg[0]], vec![Shape::new(FusionDtype::F32, [tokens, k, cols])]);
                        let (_, csum) = gc.push_node(Op::Reduce { dims: vec![1], kind: ReduceKind::Sum }, vec![cf[0]], vec![Shape::new(FusionDtype::F32, [tokens, cols])]);
                        gc.outputs = vec![csum[0]];
                        let got = rewrite_graph_admitted(&gc, target, &opts).unwrap();
                        assert_eq!(
                            !got.replacements.is_empty(),
                            expect_match,
                            "Clamp hi_is_const_pos={hi_is_const_pos}: {got:?}"
                        );
                    }

                    // Bound-operand producer preservation: `idx_flat [T*K] -> Reshape [T, K]`
                    // feeding BOTH Gather and Compare must not absorb the Reshape when `final_table`
                    // stays bound to the reshaped `[T, K]` value.
                    {
                        let mut gr = Graph::default();
                        let (_, rr) = gr.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [rows, cols])]);
                        let (_, flat_i) = gr.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::S32, [tk])]);
                        let (rsh_id, rsh_i) = gr.push_node(Op::Reshape, vec![flat_i[0]], vec![Shape::new(FusionDtype::S32, [tokens, k])]);
                        let (_, c0) = gr.push_node(Op::Constant(ScalarConst::I64(0)), vec![], vec![Shape::new(FusionDtype::S32, [tokens, k])]);
                        let (_, cn) = gr.push_node(Op::Constant(ScalarConst::I64(rows as i64)), vec![], vec![Shape::new(FusionDtype::S32, [tokens, k])]);
                        let (_, ge) = gr.push_node(Op::Compare(CompareOp::Ge), vec![rsh_i[0], c0[0]], vec![Shape::new(FusionDtype::Pred, [tokens, k])]);
                        let (_, lt) = gr.push_node(Op::Compare(CompareOp::Lt), vec![rsh_i[0], cn[0]], vec![Shape::new(FusionDtype::Pred, [tokens, k])]);
                        let (_, ok) = gr.push_node(Op::Binary(BinaryOp::And), vec![ge[0], lt[0]], vec![Shape::new(FusionDtype::Pred, [tokens, k])]);
                        let (_, okb) = gr.push_node(Op::Broadcast { dims: vec![0, 1] }, vec![ok[0]], vec![Shape::new(FusionDtype::Pred, [tokens, k, cols])]);
                        let (_, rg) = gr.push_node(
                            Op::Gather(GatherDims {
                                offset_dims: vec![2],
                                collapsed_slice_dims: vec![0],
                                start_index_map: vec![0],
                                index_vector_dim: 2,
                                slice_sizes: vec![1, cols],
                            }),
                            vec![rr[0], rsh_i[0]],
                            vec![Shape::new(FusionDtype::Bf16, [tokens, k, cols])],
                        );
                        let (_, rgf) = gr.push_node(Op::Convert, vec![rg[0]], vec![Shape::new(FusionDtype::F32, [tokens, k, cols])]);
                        let (_, rz) = gr.push_node(Op::Constant(ScalarConst::from_f32(0.0)), vec![], vec![Shape::new(FusionDtype::F32, [tokens, k, cols])]);
                        let (_, rsel) = gr.push_node(Op::Select, vec![okb[0], rgf[0], rz[0]], vec![Shape::new(FusionDtype::F32, [tokens, k, cols])]);
                        let (_, rsum) = gr.push_node(Op::Reduce { dims: vec![1], kind: ReduceKind::Sum }, vec![rsel[0]], vec![Shape::new(FusionDtype::F32, [tokens, cols])]);
                        gr.outputs = vec![rsum[0]];
                        let p_rsh = rewrite_graph_admitted(&gr, target, &opts).unwrap();
                        assert_eq!(p_rsh.replacements.len(), 1, "reshaped [T*K]->[T,K] table must commit cleanly: {p_rsh:?}");
                        assert!(!p_rsh.replacements[0].replaced_nodes.contains(&rsh_id), "bound operand producer must not be absorbed");
                    }
                }
            }
        }
    }

    /// Stage 5 end-to-end cross-template fusion (`rime.tiled_fused`): `rewrite_graph_admitted`
    /// recognizes `Gemm1 -> Silu -> Gemm2` (with escaping intermediate), real production multi-head
    /// GQA causal/sliding-window/softcap `rime.attention -> [Transpose] -> Reshape -> Gemm(W_o)`
    /// (BHSD & BSHD, refusing escaping `log2` LSE), and real production `schema.rs`
    /// `rime.recurrence_chunk_o([q, k, v_new, h_chunks, decay]) -> Reshape -> Gemm(W_o)` (with
    /// escaping `scores`/`qg` tapes), admitting and compiling each into one certified launch.
    #[test]
    fn stage5_rewrite_admits_and_compiles_tiled_fused_cross_template_chains() {
        let target = sm103_target();
        let dot = || DotDims { lhs_batch: vec![], rhs_batch: vec![], lhs_contract: vec![1], rhs_contract: vec![0] };
        let sh = |dt, r, c| vec![Shape::new(dt, [r, c])];
        let opt_in = RewriteOptions { use_cost_gate: false, ..RewriteOptions::default() };
        let verify = |label: &str, g: &Graph, opts: &RewriteOptions, tiled_only: bool, want_rets: usize, want_zeroed: &[u32]| {
            let plan = if tiled_only {
                // Default calibrated cost gate must keep ByteLoop-bound schedules off-default.
                let def_plan = rewrite_graph_admitted(g, target, &RewriteOptions::default()).unwrap();
                assert!(
                    !def_plan.replacements.iter().any(|r| r.composite_name == crate::schema::COMPOSITE_TILED_FUSED),
                    "{label}: slower ByteLoop tiled_fused must not win under default cost gate: {def_plan:?}"
                );
                rewrite_graph_admitted_with(g, target, opts, |rep, _| {
                    rep.composite_name == crate::schema::COMPOSITE_TILED_FUSED
                })
                .unwrap()
            } else {
                rewrite_graph_admitted(g, target, opts).unwrap()
            };
            let rep = plan
                .replacements
                .iter()
                .find(|r| r.composite_name == crate::schema::COMPOSITE_TILED_FUSED)
                .unwrap_or_else(|| panic!("{label}: expected rime.tiled_fused, got {plan:?}"));
            assert_eq!(rep.results.len(), want_rets, "{label}: result count");
            let admitted = plan_replacement(target, rep).unwrap().unwrap();
            assert_eq!(admitted.result_layouts.len(), want_rets, "{label}: layout count");
            #[cfg(not(miri))]
            {
                let comp = compile_admitted(target, rep).2;
                assert_eq!(comp.launches.len(), 1, "{label}: single launch");
                assert_eq!(comp.launches[0].zeroed_output_indices, want_zeroed, "{label}: zeroed outputs");
            }
        };

        // 0. Blackwell TS TMEM `Gemm1 -> Gemm2` (`128x64 -> 128x64 -> 128x64`) auto-fuses under
        //    default `RewriteOptions::default()` (`use_cost_gate: true`).
        {
            let mut tmem = Graph::default();
            let a = tmem.push_node(Op::Parameter(0), vec![], sh(FusionDtype::Bf16, 128, 64)).1[0];
            let w1 = tmem.push_node(Op::Parameter(1), vec![], sh(FusionDtype::Bf16, 64, 64)).1[0];
            let w2 = tmem.push_node(Op::Parameter(2), vec![], sh(FusionDtype::Bf16, 64, 64)).1[0];
            let h = tmem.push_node(Op::Dot(dot()), vec![a, w1], sh(FusionDtype::Bf16, 128, 64)).1[0];
            let out = tmem.push_node(Op::Dot(dot()), vec![h, w2], sh(FusionDtype::F32, 128, 64)).1[0];
            tmem.outputs = vec![out];
            verify("tmem_gemm_chain_default", &tmem, &RewriteOptions::default(), false, 1, &[]);
        }

        // 1. Blackwell TS TMEM `Gemm1 -> Silu -> Gemm2` (`128x64 -> 128x64 -> 128x64`) with
        //    materialized intermediate auto-fuses under default `RewriteOptions::default()`.
        let mut mlp = Graph::default();
        let a = mlp.push_node(Op::Parameter(0), vec![], sh(FusionDtype::Bf16, 128, 64)).1[0];
        let w1 = mlp.push_node(Op::Parameter(1), vec![], sh(FusionDtype::Bf16, 64, 64)).1[0];
        let w2 = mlp.push_node(Op::Parameter(2), vec![], sh(FusionDtype::Bf16, 64, 64)).1[0];
        let h = mlp.push_node(Op::Dot(dot()), vec![a, w1], sh(FusionDtype::F32, 128, 64)).1[0];
        let s = mlp.push_node(Op::Unary(UnaryOp::Sigmoid), vec![h], sh(FusionDtype::F32, 128, 64)).1[0];
        let m = mlp.push_node(Op::Binary(BinaryOp::Mul), vec![h, s], sh(FusionDtype::F32, 128, 64)).1[0];
        let hb = mlp.push_node(Op::Convert, vec![m], sh(FusionDtype::Bf16, 128, 64)).1[0];
        let out = mlp.push_node(Op::Dot(dot()), vec![hb, w2], sh(FusionDtype::F32, 128, 64)).1[0];
        mlp.outputs = vec![out, hb];
        verify("gemm_silu_gemm", &mlp, &RewriteOptions::default(), false, 2, &[]);

        // 2. Real production multi-head GQA causal + sliding_window + softcap `rime.attention -> Gemm(W_o)`
        //    (BOTH BHSD with `Transpose(0,2,1,3)` and BSHD direct `Reshape`), its base-2 LSE escaping or not: an
        //    escaping one is the fused kernel's second result (`lse_log2`), as `rime.attention` writes it.
        for (bshd, export_lse) in [(false, false), (true, false), (false, true), (true, true)] {
            let mut att = Graph::default();
            let q_sh = if bshd { [2u64, 64, 4, 64] } else { [2, 4, 64, 64] };
            let kv_sh = if bshd { [2u64, 64, 2, 64] } else { [2, 2, 64, 64] };
            let q = att.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, q_sh)]).1[0];
            let k = att.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::Bf16, kv_sh)]).1[0];
            let v = att.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::Bf16, kv_sh)]).1[0];
            let wo = att.push_node(Op::Parameter(3), vec![], sh(FusionDtype::Bf16, 256, 64)).1[0];
            let att_res = att.push_node(
                Op::Composite {
                    name: "rime.attention".into(),
                    version: 1,
                    attrs: vec![
                        ("direction".into(), AttrVal::Str("forward".into())),
                        ("layout".into(), AttrVal::Str(if bshd { "bshd" } else { "bhsd" }.into())),
                        ("mask".into(), AttrVal::Str("sliding_window".into())),
                        ("window_size".into(), AttrVal::I64(32)),
                        ("scale".into(), AttrVal::F64(0.125)),
                        ("softcap".into(), AttrVal::Bool(true)),
                        ("softcap_val".into(), AttrVal::F64(30.0)),
                    ],
                },
                vec![q, k, v],
                vec![Shape::new(FusionDtype::Bf16, q_sh), Shape::new(FusionDtype::F32, [2, 4, 64])],
            ).1;
            let o_bshd = if bshd {
                att_res[0]
            } else {
                att.push_node(
                    Op::Transpose { perm: vec![0, 2, 1, 3] },
                    vec![att_res[0]],
                    vec![Shape::new(FusionDtype::Bf16, [2, 64, 4, 64])],
                ).1[0]
            };
            let o_2d = att.push_node(Op::Reshape, vec![o_bshd], sh(FusionDtype::Bf16, 128, 256)).1[0];
            let ya = att.push_node(Op::Dot(dot()), vec![o_2d, wo], sh(FusionDtype::F32, 128, 64)).1[0];
            att.outputs = if export_lse { vec![ya, att_res[1]] } else { vec![ya] };
            let label = format!("{}_gqa_attention_gemm{}", if bshd { "bshd" } else { "bhsd" }, if export_lse { "_lse" } else { "" });
            // `Y` sums the heads' products into zeros; the LSE each writes whole.
            verify(&label, &att, &opt_in, true, 1 + usize::from(export_lse), &[0]);
        }

        // 3. Real production `schema.rs` `rime.recurrence_chunk_o` (`[q, k, v_new, h_chunks, decay] -> [out, scores, qg]`,
        //    GQA `Hk=2, Hv=4`, `decay="per_head"`, `delta_rule=true`) -> `Reshape -> rime.gemm(epilogue="plain", default NK)`.
        let mut rec = Graph::default();
        let rq = rec.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [1, 128, 2, 64])]).1[0];
        let rk = rec.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::Bf16, [1, 128, 2, 64])]).1[0];
        let rv = rec.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::Bf16, [1, 128, 4, 64])]).1[0];
        let rh = rec.push_node(Op::Parameter(3), vec![], vec![Shape::new(FusionDtype::F32, [1, 4, 2, 64, 64])]).1[0];
        let rg = rec.push_node(Op::Parameter(4), vec![], vec![Shape::new(FusionDtype::F32, [1, 128, 4])]).1[0];
        let rwo = rec.push_node(Op::Parameter(5), vec![], sh(FusionDtype::Bf16, 64, 256)).1[0];
        let r_res = rec.push_node(
            Op::Composite {
                name: "rime.recurrence_chunk_o".into(),
                version: 1,
                attrs: vec![
                    ("decay".into(), AttrVal::Str("per_head".into())),
                    ("delta_rule".into(), AttrVal::Bool(true)),
                    ("score_tape".into(), AttrVal::Bool(true)),
                    ("query_tape".into(), AttrVal::Bool(true)),
                ],
            },
            vec![rq, rk, rv, rh, rg],
            vec![
                Shape::new(FusionDtype::Bf16, [1, 128, 4, 64]),
                Shape::new(FusionDtype::Bf16, [1, 128, 4, 64]),
                Shape::new(FusionDtype::Bf16, [1, 128, 4, 64]),
            ],
        ).1;
        let ro_2d = rec.push_node(Op::Reshape, vec![r_res[0]], sh(FusionDtype::Bf16, 128, 256)).1[0];
        let ry = rec.push_node(
            Op::Composite {
                name: "rime.gemm".into(),
                version: 1,
                attrs: vec![("epilogue".into(), AttrVal::Str("plain".into()))],
            },
            vec![ro_2d, rwo],
            sh(FusionDtype::F32, 128, 64),
        ).1[0];
        rec.outputs = vec![ry, r_res[1], r_res[2]];
        verify("production_recurrence_chunk_o_gemm", &rec, &opt_in, true, 3, &[0]);
    }

    /// Stage 5 `rewrite_graph_admitted` threads real Stage 4 `PlanResult::plan_seconds()` from
    /// `plan_replacement_detailed_for` into the unified MILP objective so a competing
    /// `GEMM_1 -> Silu -> GEMM_2` chain compares exact planned execution times across both
    /// producer epilogue and consumer prologue candidates.
    #[test]
    fn stage5_rewrite_threads_real_plan_seconds_into_competing_gemm_chain() {
        let target = sm103_target();
        let mut g = Graph::default();
        let (_, x) = g.push_node(Op::Parameter(0), vec![], vec![Shape::new(FusionDtype::Bf16, [1024, 1024])]);
        let (_, w1) = g.push_node(Op::Parameter(1), vec![], vec![Shape::new(FusionDtype::Bf16, [1024, 1024])]);
        let (_, w2) = g.push_node(Op::Parameter(2), vec![], vec![Shape::new(FusionDtype::Bf16, [1024, 1024])]);
        let (_, y1) = g.push_node(
            Op::Composite {
                name: "rime.gemm".into(),
                version: 1,
                attrs: vec![
                    ("b_layout".into(), AttrVal::Str("kn".into())),
                    ("output_dtype".into(), AttrVal::Str("bf16".into())),
                ],
            },
            vec![x[0], w1[0]],
            vec![Shape::new(FusionDtype::Bf16, [1024, 1024])],
        );
        let (_, y1_f32) = g.push_node(Op::Convert, vec![y1[0]], vec![Shape::new(FusionDtype::F32, [1024, 1024])]);
        let (_, sig) = g.push_node(Op::Unary(UnaryOp::Sigmoid), vec![y1_f32[0]], vec![Shape::new(FusionDtype::F32, [1024, 1024])]);
        let (_, silu_f32) = g.push_node(Op::Binary(BinaryOp::Mul), vec![y1_f32[0], sig[0]], vec![Shape::new(FusionDtype::F32, [1024, 1024])]);
        let (_, silu_bf16) = g.push_node(Op::Convert, vec![silu_f32[0]], vec![Shape::new(FusionDtype::Bf16, [1024, 1024])]);
        let (_, y2) = g.push_node(
            Op::Composite {
                name: "rime.gemm".into(),
                version: 1,
                attrs: vec![
                    ("b_layout".into(), AttrVal::Str("kn".into())),
                    ("output_dtype".into(), AttrVal::Str("bf16".into())),
                ],
            },
            vec![silu_bf16[0], w2[0]],
            vec![Shape::new(FusionDtype::Bf16, [1024, 1024])],
        );
        g.outputs = vec![y2[0]];

        let plan = rewrite_graph_admitted(&g, target, &RewriteOptions::default()).unwrap();
        assert_eq!(plan.replacements.len(), 1, "exactly one GEMM must absorb Silu: {plan:?}");
        let rep = &plan.replacements[0];
        let detailed = plan_replacement_detailed_for(target, rep, FusionMode::Xla)
            .unwrap()
            .expect("winning replacement must admit cleanly");
        assert!(
            detailed.1.is_some_and(|s| s.is_finite() && s > 0.0),
            "Stage 4 planner must report positive finite plan_seconds(): {:?}",
            detailed.1
        );
        assert!(
            rep.estimated_saved_seconds.is_finite() && rep.estimated_saved_seconds > 0.0,
            "Stage 5 MILP must propagate positive savings: {}",
            rep.estimated_saved_seconds
        );
    }
}
