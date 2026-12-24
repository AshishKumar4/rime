//! Stage 5.2 in-process XLA:GPU bridge for Stage 4 channel walks: the diagonal recurrence's forward
//! (`rime.diagonal_scan`) and backward (`rime.diagonal_scan_bwd`), each its launches through its scratch
//! (`rime_ptx::codegen::recurrence::walk`), `#![forbid(unsafe_code)]`.
//!
//! `rime.diagonal_scan` takes `x [B, T, C]`, `g [B, T, C]`, `state [B, C]` fp32 and, where a call packs
//! documents, `starts [B, T]` S32, and returns `y [B, T, C]` in `x`'s dtype and `final [B, C]` fp32.
//! `rime.diagonal_scan_bwd` takes those operands, `dy [B, T, C]` in `x`'s dtype and `dfinal [B, C]` fp32, and
//! returns `dx [B, T, C]` in `x`'s dtype, `dg [B, T, C]` in `g`'s and `dstate [B, C]` fp32. Whether the call
//! packs documents is its operands' count; its one attribute, `uses_pdl`, is optional.

#![forbid(unsafe_code)]

use rime_facts::TargetSm;
use rime_ptx::codegen::certify::EmitError;
use rime_ptx::codegen::recurrence::walk::{
    ChannelWalkSpec, WalkKind, derive_walk_layout, emit_channel_walk_with_facts, plan_channel_walk_with_facts,
};

use crate::compile::CompiledKernel;
use crate::plan::{PlanOutcome, PlanResult};
use crate::stage4_bridge::{
    AttrMap, PlanCursor, Stage4LaunchInput, Stage4LaunchPlan, check_compile_target, check_plan_target,
    device_facts, emission_failure, emit_reason, finalize_stage4_compile_launches, finalize_stage4_plan_launches,
    io_dtype_from_u8, io_dtype_to_u8, positive_u32_dim, wire_dtype_to_io_dtype,
};
use crate::wire::{CompileKernelRequest, Dtype, RegionPlanRequest, ScratchBufferSpec, TensorDesc};
use crate::{RIME_XLA_ABI_VERSION, XlaError};

pub use crate::schema::{COMPOSITE_DIAGONAL_SCAN, COMPOSITE_DIAGONAL_SCAN_BWD};

/// Binary magic header for encoded Stage 4 channel-walk plans (`"RXW4"`).
pub const MAGIC_STAGE4_WALK_PLAN: &[u8; 4] = b"RXW4";

/// Whether `composite_name` is a channel walk's.
pub fn is_stage4_walk_composite(composite_name: &str) -> bool {
    matches!(composite_name, COMPOSITE_DIAGONAL_SCAN | COMPOSITE_DIAGONAL_SCAN_BWD)
}

/// A planned channel walk, as its `backend_config` carries it from plan to compile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct WalkPlan {
    spec: ChannelWalkSpec,
    backward: bool,
    max_smem_bytes: u32,
    sm_count: u32,
}

impl WalkPlan {
    const fn composite_name(&self) -> &'static str {
        if self.backward { COMPOSITE_DIAGONAL_SCAN_BWD } else { COMPOSITE_DIAGONAL_SCAN }
    }

    fn encode(&self) -> Vec<u8> {
        let spec = &self.spec;
        let mut out = Vec::with_capacity(44);
        out.extend_from_slice(MAGIC_STAGE4_WALK_PLAN);
        out.extend_from_slice(&RIME_XLA_ABI_VERSION.to_le_bytes());
        out.extend_from_slice(&spec.target_sm.as_u16().to_le_bytes());
        out.push(u8::from(self.backward));
        out.push(io_dtype_to_u8(spec.io_dtype));
        out.push(io_dtype_to_u8(spec.gate_dtype));
        out.push(u8::from(spec.has_starts));
        out.push(u8::from(spec.uses_pdl));
        let sizes = [spec.batch, spec.seq_len, spec.channels, spec.gate_group, spec.span_tokens];
        for value in sizes.into_iter().chain([self.max_smem_bytes, self.sm_count]) {
            out.extend_from_slice(&value.to_le_bytes());
        }
        out
    }

    fn decode(bytes: &[u8]) -> Result<Self, XlaError> {
        let mut cur = PlanCursor::new(bytes, MAGIC_STAGE4_WALK_PLAN, "Stage4WalkPlan")?;
        let sm_code = cur.read_u16()?;
        let target_sm =
            TargetSm::from_u16(sm_code).ok_or_else(|| XlaError::Wire(format!("unknown TargetSm code {sm_code}")))?;
        let backward = cur.read_bool()?;
        let io_dtype = io_dtype_from_u8(cur.read_u8()?)?;
        let gate_dtype = io_dtype_from_u8(cur.read_u8()?)?;
        let has_starts = cur.read_bool()?;
        let uses_pdl = cur.read_bool()?;
        let (batch, seq_len, channels, gate_group) = (cur.read_u32()?, cur.read_u32()?, cur.read_u32()?, cur.read_u32()?);
        let span_tokens = cur.read_u32()?;
        let (max_smem_bytes, sm_count) = (cur.read_u32()?, cur.read_u32()?);
        if cur.remaining() != 0 {
            return Err(XlaError::Wire("trailing bytes after Stage4WalkPlan".into()));
        }
        let spec = ChannelWalkSpec {
            target_sm,
            kind: WalkKind::Diagonal,
            io_dtype,
            gate_dtype,
            gate_group,
            batch,
            seq_len,
            channels,
            has_starts,
            uses_pdl,
            span_tokens,
        };
        Ok(Self { spec, backward, max_smem_bytes, sm_count })
    }
}

/// The walk `req` asks for on `target_sm`, its operands and results checked against the composite's contract
/// (its operands alone where it states no results, `inferred`); `Err` a reason to decline it. `g`'s width names
/// the channels a log decay serves (`ChannelWalkSpec::gate_group`); `span_tokens` the tokens of the spans its
/// entering states (`entering [B, spans, C]`) lie at, zero those the walk's layout on the target derives, the plan
/// pinned at the layout's (`ChannelWalkSpec::span_tokens`).
fn build_walk_plan(
    req: &RegionPlanRequest,
    target_sm: TargetSm,
    inferred: bool,
) -> Result<Result<WalkPlan, String>, XlaError> {
    let backward = req.composite_name == COMPOSITE_DIAGONAL_SCAN_BWD;
    let mut attrs = AttrMap::build(&req.composite_name, &req.attrs)?;
    let uses_pdl = attrs.take_bool("uses_pdl", false)?;
    let span_tokens = attrs.take_u32("span_tokens", 0)?;
    if let Err(reason) = attrs.ensure_empty() {
        return Ok(Err(reason));
    }
    let tokened = if backward { [5, 6] } else { [3, 4] };
    let Some(has_starts) = tokened.iter().position(|count| *count == req.operands.len()).map(|at| at == 1) else {
        return Ok(Err(format!("{} takes {} or {} operands, not {}", req.composite_name, tokened[0], tokened[1], req.operands.len())));
    };
    let (x, g) = (&req.operands[0], &req.operands[1]);
    let (Some(io_dtype), Some(gate_dtype)) = (wire_dtype_to_io_dtype(x.dtype), wire_dtype_to_io_dtype(g.dtype)) else {
        return Ok(Err(format!("{}: unsupported x or g dtype", req.composite_name)));
    };
    if x.dims.len() != 3 || g.dims.len() != 3 {
        return Ok(Err(format!("{}: x and g must be [B, T, C] and [B, T, C / G]", req.composite_name)));
    }
    let (Ok(batch), Ok(seq_len), Ok(channels), Ok(decays)) = (
        positive_u32_dim(x.dims[0], "batch"),
        positive_u32_dim(x.dims[1], "seq_len"),
        positive_u32_dim(x.dims[2], "channels"),
        positive_u32_dim(g.dims[2], "decays"),
    ) else {
        return Ok(Err(format!("{}: dimensions exceed u32 or are zero", req.composite_name)));
    };
    if !channels.is_multiple_of(decays) {
        return Ok(Err(format!("{}: {decays} decays serve no whole group of {channels} channels", req.composite_name)));
    }
    let mut spec = ChannelWalkSpec {
        target_sm,
        kind: WalkKind::Diagonal,
        io_dtype,
        gate_dtype,
        gate_group: channels / decays,
        batch,
        seq_len,
        channels,
        has_starts,
        uses_pdl,
        span_tokens,
    };
    let (max_smem_bytes, sm_count) = (req.target.smem_per_block_optin, req.target.sm_count);
    let layout = match device_facts(target_sm, max_smem_bytes, sm_count)
        .and_then(|facts| derive_walk_layout(&spec, facts, false).map_err(|reason| format!("{reason:?}")))
    {
        Ok(layout) => layout,
        Err(reason) => return Ok(Err(format!("{}: span_tokens {span_tokens}: {reason}", req.composite_name))),
    };
    spec.span_tokens = layout.tokens;
    let tokens = |dtype: Dtype, width: u64| TensorDesc {
        dtype,
        dims: vec![x.dims[0], x.dims[1], width],
        minor_to_major: Vec::new(),
    };
    let row = TensorDesc { dtype: Dtype::F32, dims: vec![x.dims[0], x.dims[2]], minor_to_major: Vec::new() };
    let entering = TensorDesc {
        dtype: Dtype::F32,
        dims: vec![x.dims[0], u64::from(layout.spans), x.dims[2]],
        minor_to_major: Vec::new(),
    };
    let mut operands = vec![tokens(x.dtype, x.dims[2]), tokens(g.dtype, g.dims[2])];
    operands.push(if backward { entering.clone() } else { row.clone() });
    if has_starts {
        operands.push(TensorDesc { dtype: Dtype::S32, dims: vec![x.dims[0], x.dims[1]], minor_to_major: Vec::new() });
    }
    let results = if backward {
        operands.extend([tokens(x.dtype, x.dims[2]), row.clone()]);
        vec![tokens(x.dtype, x.dims[2]), tokens(g.dtype, x.dims[2]), row]
    } else {
        vec![tokens(x.dtype, x.dims[2]), row, entering]
    };
    let shaped = |given: &[TensorDesc], wanted: &[TensorDesc]| {
        given.len() == wanted.len() && given.iter().zip(wanted).all(|(g, w)| g.dtype == w.dtype && g.dims == w.dims)
    };
    if !shaped(&req.operands, &operands) || !(inferred || shaped(&req.results, &results)) {
        return Ok(Err(format!(
            "{}: operands and results must be x [B, T, C], g [B, T, C / G], {}{}{} and {}",
            req.composite_name,
            if backward { "entering [B, spans, C] f32" } else { "state [B, C] f32" },
            if has_starts { ", starts [B, T] s32" } else { "" },
            if backward { ", dy [B, T, C] in x's dtype, dfinal [B, C] f32" } else { "" },
            if backward { "dx, dg [B, T, C], dstate" } else { "y, final, entering [B, spans, C] f32" }
        )));
    }
    Ok(Ok(WalkPlan { spec, backward, max_smem_bytes, sm_count }))
}

/// A walk's scratch buffers as XLA allocates them.
fn scratch_buffers(bytes: &[u64]) -> Vec<ScratchBufferSpec> {
    bytes.iter().map(|size_bytes| ScratchBufferSpec { size_bytes: *size_bytes, align_bytes: 16 }).collect()
}

/// Plans one channel-walk `stablehlo.composite` request: its launches, legalized, through its scratch.
pub fn plan_stage4_walk_composite(req: &RegionPlanRequest) -> Result<PlanOutcome, XlaError> {
    Ok(plan_stage4_walk_composite_detailed(req, false)?.outcome)
}

/// `plan_stage4_walk_composite`, a request stating no results (`results_optional`) given its results' dims
/// from its launches' formal ABIs.
pub(crate) fn plan_stage4_walk_composite_detailed(
    req: &RegionPlanRequest,
    results_optional: bool,
) -> Result<PlanResult, XlaError> {
    let target_sm = match check_plan_target(req) {
        Ok(sm) => sm,
        Err(reason) => return Ok(PlanResult::declined(reason)),
    };
    if req.has_inplace_accumulator {
        return Ok(PlanResult::declined(format!("{} aliases no operand", req.composite_name)));
    }
    let plan = match build_walk_plan(req, target_sm, results_optional && req.results.is_empty())? {
        Ok(plan) => plan,
        Err(reason) => return Ok(PlanResult::declined(reason)),
    };
    let facts = match device_facts(target_sm, plan.max_smem_bytes, plan.sm_count) {
        Ok(facts) => facts,
        Err(reason) => return Ok(PlanResult::declined(reason)),
    };
    let walk = match plan_channel_walk_with_facts(plan.spec, facts, plan.backward) {
        Ok(walk) => walk,
        Err(reason) => {
            return Ok(PlanResult::declined(format!("Stage 4 {} rejected: {reason:?}", plan.composite_name())));
        }
    };
    let bindings: Vec<Vec<(u32, u64)>> =
        walk.launches.iter().map(|launch| launch.scratch.iter().map(|index| (*index, 0)).collect()).collect();
    let launch_plans: Vec<Stage4LaunchPlan<'_>> = walk
        .launches
        .iter()
        .zip(&bindings)
        .map(|(launch, scratch)| Stage4LaunchPlan {
            formal_abi: &launch.kernel.formal_abi,
            ptx_version: launch.kernel.isa_plan.ptx_version,
            operand_indices: &launch.operands,
            result_indices: &launch.results,
            scratch_bindings: scratch,
            free_scalars: &[],
            zeroed_scratch_regions: &[],
        })
        .collect();
    finalize_stage4_plan_launches(
        req,
        target_sm,
        Vec::new(),
        scratch_buffers(&walk.scratch.buffers()),
        &launch_plans,
        plan.encode(),
        b"rime.xla.plan.stage4_walk.v1",
        plan.composite_name(),
        results_optional,
    )
}

/// Compiles a planned channel-walk `"__rime$kernel"` custom call: its launches, emitted and certified.
pub fn compile_stage4_walk_kernel(req: &CompileKernelRequest) -> Result<CompiledKernel, XlaError> {
    let plan = WalkPlan::decode(&req.backend_config)?;
    let target_sm = check_compile_target(req, plan.spec.target_sm, plan.composite_name())?;
    let facts = device_facts(target_sm, plan.max_smem_bytes, plan.sm_count)
        .map_err(|reason| emission_failure(plan.composite_name(), EmitError::Internal(reason)))?;
    let walk = emit_channel_walk_with_facts(plan.spec, facts, plan.backward)
        .map_err(|err| emission_failure(plan.composite_name(), emit_reason(err)))?;
    let scratch = scratch_buffers(&walk.scratch.buffers());
    let inputs = walk
        .launches
        .into_iter()
        .map(|launch| Stage4LaunchInput {
            emitted: launch.kernel,
            operand_indices: launch.operands,
            result_indices: launch.results,
            scratch_bindings: launch.scratch.iter().map(|index| (*index, 0)).collect(),
            free_scalars: Vec::new(),
            zeroed_scratch_regions: Vec::new(),
            use_pdl: plan.spec.uses_pdl,
        })
        .collect();
    finalize_stage4_compile_launches(req, target_sm, scratch, inputs, plan.composite_name())
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::compile::compile_kernel;
    use crate::plan::plan_region;
    use crate::wire::{ArchSuffix, AttrValue, DeviceTarget, KernelArgBinding};
    use rime_ptx::codegen::reduction::ReductionIoDType;

    fn b300() -> DeviceTarget {
        DeviceTarget {
            sm_major: 10,
            sm_minor: 3,
            arch_suffix: ArchSuffix::Accelerated,
            sm_count: 148,
            clock_mhz: 2032,
            smem_per_block_optin: 232_448,
            l2_bytes: 132_120_576,
            driver_ptx_major: 0,
            driver_ptx_minor: 0,
        }
    }

    fn tensor(dtype: Dtype, dims: &[u64]) -> TensorDesc {
        TensorDesc { dtype, dims: dims.to_vec(), minor_to_major: Vec::new() }
    }

    fn laid(tensors: &[TensorDesc], layouts: &[Vec<u32>]) -> Vec<TensorDesc> {
        tensors.iter().zip(layouts).map(|(t, l)| TensorDesc { minor_to_major: l.clone(), ..t.clone() }).collect()
    }

    #[test]
    fn a_diagonal_scan_and_its_backward_plan_and_compile_through_their_scratch() {
        // RG-LRU's carry over 2048-token rows of 2560 channels with packed documents, and a preconditioned key
        // moment's, a log decay a head of 128 channels: each composite planned at the span its layout derives (or
        // stated, whole turns), its plan round-tripped, and compiled to its launches, the walk's grid fixed and its
        // scratch the plan's; the backward reads the forward's entering states.
        let (rows, length, channels) = (4u64, 2048u64, 2560u64);
        let facts = device_facts(TargetSm::Sm103a, b300().smem_per_block_optin, b300().sm_count).unwrap();
        for group in [1u64, 128] {
            let spec = ChannelWalkSpec {
                target_sm: TargetSm::Sm103a,
                kind: WalkKind::Diagonal,
                io_dtype: ReductionIoDType::Bf16,
                gate_dtype: ReductionIoDType::Bf16,
                gate_group: group as u32,
                batch: rows as u32,
                seq_len: length as u32,
                channels: channels as u32,
                has_starts: true,
                uses_pdl: false,
                span_tokens: 0,
            };
            let layout = derive_walk_layout(&spec, facts, false).unwrap();
            let tokens = |dtype, width| tensor(dtype, &[rows, length, width]);
            let row = tensor(Dtype::F32, &[rows, channels]);
            let entering = tensor(Dtype::F32, &[rows, u64::from(layout.spans), channels]);
            let starts = tensor(Dtype::S32, &[rows, length]);
            let gates = tokens(Dtype::Bf16, channels / group);
            let forward = RegionPlanRequest {
                composite_name: COMPOSITE_DIAGONAL_SCAN.into(),
                composite_version: 1,
                target: b300(),
                operands: vec![tokens(Dtype::Bf16, channels), gates.clone(), row.clone(), starts.clone()],
                results: vec![tokens(Dtype::Bf16, channels), row.clone(), entering.clone()],
                attrs: vec![("span_tokens".into(), AttrValue::I64(i64::from(layout.tokens)))],
                has_inplace_accumulator: false,
            };
            let backward = RegionPlanRequest {
                composite_name: COMPOSITE_DIAGONAL_SCAN_BWD.into(),
                operands: vec![
                    tokens(Dtype::Bf16, channels),
                    gates,
                    entering,
                    starts,
                    tokens(Dtype::Bf16, channels),
                    row.clone(),
                ],
                results: vec![tokens(Dtype::Bf16, channels), tokens(Dtype::Bf16, channels), row],
                ..forward.clone()
            };
            planned_and_compiled(&forward, &backward, rows);
            // Stating no span plans the one the layout derives, the same plan.
            let derived = RegionPlanRequest { attrs: Vec::new(), ..forward.clone() };
            assert_eq!(accepted(&derived), accepted(&forward));
            // A span of another layout's, whole turns, is planned as stated, its entering states its spans; the
            // backward reading the derived span's is declined, as is a span not whole turns.
            let wider = 2 * layout.tokens;
            let spread = tensor(Dtype::F32, &[rows, length.div_ceil(u64::from(wider)), channels]);
            let at = vec![("span_tokens".into(), AttrValue::I64(i64::from(wider)))];
            let mut stated = RegionPlanRequest { attrs: at.clone(), ..forward.clone() };
            stated.results[2] = spread.clone();
            let mut stated_backward = RegionPlanRequest { attrs: at, ..backward.clone() };
            stated_backward.operands[2] = spread;
            planned_and_compiled(&stated, &stated_backward, rows);
            let misread = RegionPlanRequest { operands: backward.operands.clone(), ..stated_backward };
            let unturned = vec![("span_tokens".into(), AttrValue::I64(i64::from(layout.tokens) + 1))];
            for declined in [misread, RegionPlanRequest { attrs: unturned, ..backward.clone() }] {
                assert!(matches!(plan_region(&declined).unwrap(), PlanOutcome::Declined(_)));
            }
            // A call of the wrong operands is declined.
            let mut bare = forward.clone();
            bare.operands.truncate(2);
            assert!(matches!(plan_region(&bare).unwrap(), PlanOutcome::Declined(_)));
        }
    }

    fn accepted(req: &RegionPlanRequest) -> Vec<u8> {
        let PlanOutcome::Accepted(plan) = plan_region(req).unwrap() else {
            panic!("{} must be accepted", req.composite_name);
        };
        plan.backend_config
    }

    fn planned_and_compiled(forward: &RegionPlanRequest, backward: &RegionPlanRequest, rows: u64) {
        for req in [forward, backward] {
            let PlanOutcome::Accepted(plan) = plan_region(req).unwrap() else {
                panic!("{} must be accepted", req.composite_name);
            };
            let decoded = WalkPlan::decode(&plan.backend_config).unwrap();
            assert_eq!(decoded.encode(), crate::stage4_bridge::decode_scratch_envelope(&plan.backend_config)
                .unwrap()
                .map_or(plan.backend_config.clone(), |envelope| envelope.inner_config.to_vec()));
            let compiled = compile_kernel(&CompileKernelRequest {
                backend_config: plan.backend_config.clone(),
                target: b300(),
                // Laid as the plan lays them, which the compiler reads back.
                operands: laid(&req.operands, &plan.operand_layouts),
                results: laid(&req.results, &plan.result_layouts),
                output_aliases: Vec::new(),
                ptxas_path: None,
                scratch_dir: None,
            })
            .unwrap();
            assert_eq!(compiled.scratch_buffers, plan.scratch_buffers);
            assert_eq!(compiled.launches.len(), 3, "{}: a summary, a join and a walk", req.composite_name);
            let summary = &compiled.launches[0];
            assert_eq!(summary.grid_dims[0], rows as u32, "the rows lie along x");
            assert!(summary.arg_bindings.contains(&KernelArgBinding::Scratch { index: 0, byte_offset: 0 }));
        }
    }
}
