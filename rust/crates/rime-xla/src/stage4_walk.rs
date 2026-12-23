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
    ChannelWalkSpec, WalkKind, emit_channel_walk_with_facts, plan_channel_walk_with_facts,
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
        let mut out = Vec::with_capacity(40);
        out.extend_from_slice(MAGIC_STAGE4_WALK_PLAN);
        out.extend_from_slice(&RIME_XLA_ABI_VERSION.to_le_bytes());
        out.extend_from_slice(&spec.target_sm.as_u16().to_le_bytes());
        out.push(u8::from(self.backward));
        out.push(io_dtype_to_u8(spec.io_dtype));
        out.push(io_dtype_to_u8(spec.gate_dtype));
        out.push(u8::from(spec.has_starts));
        out.push(u8::from(spec.uses_pdl));
        for value in [spec.batch, spec.seq_len, spec.channels, self.max_smem_bytes, self.sm_count] {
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
        let (batch, seq_len, channels) = (cur.read_u32()?, cur.read_u32()?, cur.read_u32()?);
        let (max_smem_bytes, sm_count) = (cur.read_u32()?, cur.read_u32()?);
        if cur.remaining() != 0 {
            return Err(XlaError::Wire("trailing bytes after Stage4WalkPlan".into()));
        }
        let spec = ChannelWalkSpec {
            target_sm,
            kind: WalkKind::Diagonal,
            io_dtype,
            gate_dtype,
            batch,
            seq_len,
            channels,
            has_starts,
            uses_pdl,
        };
        Ok(Self { spec, backward, max_smem_bytes, sm_count })
    }
}

/// The walk `req` asks for on `target_sm`, its operands and results checked against the composite's contract
/// (its operands alone where it states no results, `inferred`); `Err` a reason to decline it.
fn build_walk_plan(
    req: &RegionPlanRequest,
    target_sm: TargetSm,
    inferred: bool,
) -> Result<Result<WalkPlan, String>, XlaError> {
    let backward = req.composite_name == COMPOSITE_DIAGONAL_SCAN_BWD;
    let mut attrs = AttrMap::build(&req.composite_name, &req.attrs)?;
    let uses_pdl = attrs.take_bool("uses_pdl", false)?;
    if let Err(reason) = attrs.ensure_empty() {
        return Ok(Err(reason));
    }
    let tokened = if backward { [5, 6] } else { [3, 4] };
    let Some(has_starts) = tokened.iter().position(|count| *count == req.operands.len()).map(|at| at == 1) else {
        return Ok(Err(format!("{} takes {} or {} operands, not {}", req.composite_name, tokened[0], tokened[1], req.operands.len())));
    };
    let x = &req.operands[0];
    let (Some(io_dtype), Some(gate_dtype)) =
        (wire_dtype_to_io_dtype(x.dtype), wire_dtype_to_io_dtype(req.operands[1].dtype))
    else {
        return Ok(Err(format!("{}: unsupported x or g dtype", req.composite_name)));
    };
    if x.dims.len() != 3 {
        return Ok(Err(format!("{}: x must be [B, T, C]", req.composite_name)));
    }
    let (Ok(batch), Ok(seq_len), Ok(channels)) = (
        positive_u32_dim(x.dims[0], "batch"),
        positive_u32_dim(x.dims[1], "seq_len"),
        positive_u32_dim(x.dims[2], "channels"),
    ) else {
        return Ok(Err(format!("{}: dimensions exceed u32 or are zero", req.composite_name)));
    };
    let starts = usize::from(has_starts);
    let tokens = |dtype: Dtype| TensorDesc { dtype, dims: x.dims.clone(), minor_to_major: Vec::new() };
    let row = TensorDesc { dtype: Dtype::F32, dims: vec![x.dims[0], x.dims[2]], minor_to_major: Vec::new() };
    let mut operands = vec![tokens(x.dtype), tokens(req.operands[1].dtype), row.clone()];
    if has_starts {
        operands.push(TensorDesc { dtype: Dtype::S32, dims: vec![x.dims[0], x.dims[1]], minor_to_major: Vec::new() });
    }
    let results = if backward {
        operands.extend([tokens(x.dtype), row.clone()]);
        vec![tokens(x.dtype), tokens(req.operands[1].dtype), row]
    } else {
        vec![tokens(x.dtype), row]
    };
    let shaped = |given: &[TensorDesc], wanted: &[TensorDesc]| {
        given.len() == wanted.len() && given.iter().zip(wanted).all(|(g, w)| g.dtype == w.dtype && g.dims == w.dims)
    };
    if !shaped(&req.operands, &operands) || !(inferred || shaped(&req.results, &results)) {
        return Ok(Err(format!(
            "{}: operands and results must be x, g [B, T, C], state [B, C] f32{}{} and {}",
            req.composite_name,
            if starts == 1 { ", starts [B, T] s32" } else { "" },
            if backward { ", dy [B, T, C] in x's dtype, dfinal [B, C] f32" } else { "" },
            if backward { "dx, dg, dstate" } else { "y, final" }
        )));
    }
    let spec = ChannelWalkSpec {
        target_sm,
        kind: WalkKind::Diagonal,
        io_dtype,
        gate_dtype,
        batch,
        seq_len,
        channels,
        has_starts,
        uses_pdl,
    };
    Ok(Ok(WalkPlan { spec, backward, max_smem_bytes: req.target.smem_per_block_optin, sm_count: req.target.sm_count }))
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
    use crate::wire::{ArchSuffix, DeviceTarget, KernelArgBinding};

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

    #[test]
    fn a_diagonal_scan_and_its_backward_plan_and_compile_through_their_scratch() {
        // RG-LRU's carry over 2048-token rows of 2560 channels with packed documents: each composite planned,
        // its plan round-tripped, and compiled to its launches, the walk's grid fixed and its scratch the plan's.
        let (rows, length, channels) = (4u64, 2048u64, 2560u64);
        let tokens = |dtype| tensor(dtype, &[rows, length, channels]);
        let row = tensor(Dtype::F32, &[rows, channels]);
        let starts = tensor(Dtype::S32, &[rows, length]);
        let forward = RegionPlanRequest {
            composite_name: COMPOSITE_DIAGONAL_SCAN.into(),
            composite_version: 1,
            target: b300(),
            operands: vec![tokens(Dtype::Bf16), tokens(Dtype::Bf16), row.clone(), starts.clone()],
            results: vec![tokens(Dtype::Bf16), row.clone()],
            attrs: Vec::new(),
            has_inplace_accumulator: false,
        };
        let backward = RegionPlanRequest {
            composite_name: COMPOSITE_DIAGONAL_SCAN_BWD.into(),
            operands: vec![tokens(Dtype::Bf16), tokens(Dtype::Bf16), row.clone(), starts, tokens(Dtype::Bf16), row.clone()],
            results: vec![tokens(Dtype::Bf16), tokens(Dtype::Bf16), row],
            ..forward.clone()
        };
        for req in [&forward, &backward] {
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
                operands: req.operands.clone(),
                results: req.results.clone(),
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
        // A call of the wrong operands is declined.
        let mut bare = forward.clone();
        bare.operands.truncate(2);
        assert!(matches!(plan_region(&bare).unwrap(), PlanOutcome::Declined(_)));
    }
}
