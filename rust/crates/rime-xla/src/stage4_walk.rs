//! Stage 5.2 in-process XLA:GPU bridge for Stage 4 channel walks: the diagonal recurrence's forward
//! (`rime.diagonal_scan`) and backward (`rime.diagonal_scan_bwd`), and Mamba's selective scan's
//! (`rime.selective_scan`, `rime.selective_scan_bwd`), each its launches through its scratch
//! (`rime_ptx::codegen::recurrence::walk`), `#![forbid(unsafe_code)]`.
//!
//! `rime.diagonal_scan` takes `x [B, T, C]`, `g [B, T, C / G]` (a log decay a group of `G` adjacent channels),
//! `state [B, C]` fp32 and, where a call packs documents, `starts [B, T]` S32, and returns `y [B, T, C]` in `x`'s
//! dtype and `final [B, C]` fp32. `rime.diagonal_scan_bwd` takes those operands, `dy [B, T, C]` in `x`'s dtype and
//! `dfinal [B, C]` fp32, and returns `dx [B, T, C]` in `x`'s dtype, `dg [B, T, C / G]` in `g`'s (each decay's
//! gradient, its group's channels' shares summed) and `dstate [B, C]` fp32. Whether the call packs documents is
//! its operands' count; its one attribute, `uses_pdl`, is optional.
//!
//! `rime.selective_scan` takes `x [B, T, C]`, `dt [B, T, C]`, `A [C, N]` fp32, `B` and `C [B, T, N]` (one dtype),
//! `D [C]` fp32, `state [B, C, N]` fp32, `bias [C]` fp32 where its `biased` attribute states one (its step
//! `softplus(dt + bias)`, else `dt`) and the optional `starts`; it returns `y`, `final [B, C, N]` and `entering [B,
//! spans, C, N]` fp32. `rime.selective_scan_bwd` takes the forward's entering states in the state's place, then
//! `dy` and `dfinal [B, C, N]`, and returns `dx`, `ddt` in `dt`'s dtype, each span's share of `dA [B, spans, C,
//! N]`, `dB` and `dC` in their dtype, each span's share of `dD [B, spans, C]`, `dstate` and, biased, each span's
//! share of `dbias [B, spans, C]`, all fp32 but the tokens' and the rows'.
//!
//! A forked selective scan (`slots_given` past zero, `slots_held`: `WalkSlots`) walks each row's documents in place
//! in one span: its `state` the given states `[B, given, N, C]`, its forks table `[B, T, 2]` S32 after the starts,
//! each token's table slot loaded and held slot stored; its forward returns its held states `[B, held, N, C]` in
//! the entering states' place (where it holds any), which its backward reads after the given ones, and its
//! backward the given states' gradient in `dstate`'s place and the held ones' last.
//!
//! `rime.wkv4` reads keys and values in their own dtypes, a decay and bonus
//! per channel, and a normalized fp32 state `[B, 4, C]` (`[num, den, origin, age_bits]`
//! with `age_bits` the exact `u32` token count bitcast into `f32`). It returns the same
//! `[B, 4, C]` final carry and checkpoints it every turn (`[B, turns, 4, C]`,
//! `ChannelWalkSpec::checkpoint_cells`). The reverse takes `[B, 4, C]` `dfinal` and
//! returns parameter gradients per row and `[B, 4, C]` `dstate` (zero in cell 3).

#![forbid(unsafe_code)]

use rime_facts::TargetSm;
use rime_ptx::codegen::certify::EmitError;
use rime_ptx::codegen::recurrence::walk::{
    ChannelWalkSpec, WalkKind, WalkSlots, derive_walk_layout, emit_channel_walk_with_facts,
    plan_channel_walk_with_facts,
};

use crate::compile::CompiledKernel;
use crate::plan::{PlanOutcome, PlanResult};
use crate::stage4_bridge::{
    AttrMap, PlanCursor, Stage4LaunchInput, Stage4LaunchPlan, check_compile_target, check_plan_target,
    device_facts, emission_failure, emit_reason, finalize_stage4_compile_launches, finalize_stage4_plan_launches,
    io_dtype_from_u8, io_dtype_to_u8, positive_u32_dim, wire_dtype_to_io_dtype,
};
use crate::wire::{CompileKernelRequest, RegionPlanRequest, ScratchBufferSpec};
use crate::{RIME_XLA_ABI_VERSION, XlaError};

pub use crate::schema::{
    COMPOSITE_DIAGONAL_SCAN, COMPOSITE_DIAGONAL_SCAN_BWD, COMPOSITE_SELECTIVE_SCAN, COMPOSITE_SELECTIVE_SCAN_BWD,
    COMPOSITE_WKV4, COMPOSITE_WKV4_BWD,
};

/// Binary magic header for encoded Stage 4 channel-walk plans (`"RXW4"`).
pub const MAGIC_STAGE4_WALK_PLAN: &[u8; 4] = b"RXW4";

/// Whether `composite_name` is a channel walk's.
pub fn is_stage4_walk_composite(composite_name: &str) -> bool {
    matches!(
        composite_name,
        COMPOSITE_DIAGONAL_SCAN | COMPOSITE_DIAGONAL_SCAN_BWD | COMPOSITE_SELECTIVE_SCAN | COMPOSITE_SELECTIVE_SCAN_BWD
            | COMPOSITE_WKV4 | COMPOSITE_WKV4_BWD
    )
}

/// A planned channel walk, as its `backend_config` carries it from plan to compile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct WalkPlan {
    spec: ChannelWalkSpec,
    backward: bool,
    max_smem_bytes: u32,
    sm_count: u32,
}

impl WalkPlan {
    const fn composite_name(&self) -> &'static str {
        match (self.spec.kind, self.backward) {
            (WalkKind::Diagonal, false) => COMPOSITE_DIAGONAL_SCAN,
            (WalkKind::Diagonal, true) => COMPOSITE_DIAGONAL_SCAN_BWD,
            (WalkKind::Wkv4, false) => COMPOSITE_WKV4,
            (WalkKind::Wkv4, true) => COMPOSITE_WKV4_BWD,
            (WalkKind::Selective { .. }, false) => COMPOSITE_SELECTIVE_SCAN,
            (WalkKind::Selective { .. }, true) => COMPOSITE_SELECTIVE_SCAN_BWD,
        }
    }

    fn encode(&self) -> Vec<u8> {
        let spec = &self.spec;
        let mut out = Vec::with_capacity(56);
        out.extend_from_slice(MAGIC_STAGE4_WALK_PLAN);
        out.extend_from_slice(&RIME_XLA_ABI_VERSION.to_le_bytes());
        out.extend_from_slice(&spec.target_sm.as_u16().to_le_bytes());
        out.push(u8::from(self.backward));
        out.push(io_dtype_to_u8(spec.io_dtype));
        out.push(io_dtype_to_u8(spec.gate_dtype));
        out.push(u8::from(spec.has_starts));
        out.push(u8::from(spec.uses_pdl));
        let (kind, biased, rows_dtype) = match spec.kind {
            WalkKind::Diagonal => (0, false, spec.io_dtype),
            WalkKind::Selective { biased, rows_dtype, .. } => (1, biased, rows_dtype),
            WalkKind::Wkv4 => (2, false, spec.io_dtype),
        };
        out.extend([kind, u8::from(biased), io_dtype_to_u8(rows_dtype)]);
        let WalkSlots { given, held } = spec.slots().unwrap_or(WalkSlots { given: 0, held: 0 });
        let sizes = [spec.batch, spec.seq_len, spec.channels, spec.gate_group, spec.span_tokens, spec.width(), given, held];
        for value in sizes.into_iter().chain([self.max_smem_bytes, self.sm_count]) {
            out.extend_from_slice(&value.to_le_bytes());
        }
        out
    }

    pub(crate) fn decode(bytes: &[u8]) -> Result<Self, XlaError> {
        let mut cur = PlanCursor::new(bytes, MAGIC_STAGE4_WALK_PLAN, "Stage4WalkPlan")?;
        let sm_code = cur.read_u16()?;
        let target_sm =
            TargetSm::from_u16(sm_code).ok_or_else(|| XlaError::Wire(format!("unknown TargetSm code {sm_code}")))?;
        let backward = cur.read_bool()?;
        let io_dtype = io_dtype_from_u8(cur.read_u8()?)?;
        let gate_dtype = io_dtype_from_u8(cur.read_u8()?)?;
        let has_starts = cur.read_bool()?;
        let uses_pdl = cur.read_bool()?;
        let (tag, biased, rows_dtype) = (cur.read_u8()?, cur.read_bool()?, io_dtype_from_u8(cur.read_u8()?)?);
        let (batch, seq_len, channels, gate_group) = (cur.read_u32()?, cur.read_u32()?, cur.read_u32()?, cur.read_u32()?);
        let (span_tokens, states) = (cur.read_u32()?, cur.read_u32()?);
        let (given, held) = (cur.read_u32()?, cur.read_u32()?);
        let (max_smem_bytes, sm_count) = (cur.read_u32()?, cur.read_u32()?);
        if cur.remaining() != 0 {
            return Err(XlaError::Wire("trailing bytes after Stage4WalkPlan".into()));
        }
        let slots = (given > 0 || held > 0).then_some(WalkSlots { given, held });
        let kind = match tag {
            0 => {
                if states != 1 {
                    return Err(XlaError::Wire(format!("noncanonical diagonal walk state width {states}")));
                }
                WalkKind::Diagonal
            }
            1 => WalkKind::Selective { states, biased, rows_dtype, slots },
            2 => {
                if states != 4 {
                    return Err(XlaError::Wire(format!("noncanonical wkv4 walk state width {states} (expected 4)")));
                }
                WalkKind::Wkv4
            }
            _ => return Err(XlaError::Wire(format!("unknown channel walk kind {tag}"))),
        };
        let spec = ChannelWalkSpec {
            target_sm,
            kind,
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

/// The walk `req` asks for on `target_sm`, `Err` a reason to decline it: its spec from what the composite's
/// operands state (their count, dtypes and shapes) and its attributes, the span at `span_tokens` where stated
/// (another target's layout, whole turns of this one's) or the layout's on the target. Every operand's and
/// result's shape the launches' ABIs check (`finalize_stage4_plan_launches`).
///
/// The diagonal recurrence's `g`'s width names the channels a log decay serves (`ChannelWalkSpec::gate_group`).
/// A selective scan's `A [C, N]` names its states, its B its rows' dtype, its `biased` attribute its bias operand
/// and its `slots_given` and `slots_held` its table (`WalkSlots`: forked where either is past zero), whose forks
/// table follows the starts and whose backward reads the held states after the given ones.
fn build_walk_plan(req: &RegionPlanRequest, target_sm: TargetSm) -> Result<Result<WalkPlan, String>, XlaError> {
    let name = req.composite_name.as_str();
    let selective = matches!(name, COMPOSITE_SELECTIVE_SCAN | COMPOSITE_SELECTIVE_SCAN_BWD);
    let normalized = matches!(name, COMPOSITE_WKV4 | COMPOSITE_WKV4_BWD);
    let backward = matches!(name, COMPOSITE_DIAGONAL_SCAN_BWD | COMPOSITE_SELECTIVE_SCAN_BWD | COMPOSITE_WKV4_BWD);
    let mut attrs = AttrMap::build(name, &req.attrs)?;
    let uses_pdl = attrs.take_bool("uses_pdl", false)?;
    let span_tokens = attrs.take_u32("span_tokens", 0)?;
    let biased = selective && attrs.take_bool("biased", false)?;
    let (given, held) =
        if selective { (attrs.take_u32("slots_given", 0)?, attrs.take_u32("slots_held", 0)?) } else { (0, 0) };
    if let Err(reason) = attrs.ensure_empty() {
        return Ok(Err(reason));
    }
    let slots = (given > 0 || held > 0).then_some(WalkSlots { given, held });
    // The operands but the starts: `x`, `g` and the entering state, a selective scan's rates, rows, skip and
    // bias among them, a forked one's forks table and its backward's held states, and the backward's two
    // cotangents.
    let forked = slots.map_or(0, |slots| 1 + usize::from(backward && slots.held > 0));
    let inputs = if selective { 7 + usize::from(biased) + forked } else if normalized { 5 } else { 3 };
    let fixed = inputs + if backward { 2 } else { 0 };
    let has_starts = match req.operands.len() {
        n if n == fixed => false,
        n if n == fixed + 1 => true,
        n => return Ok(Err(format!("{name} takes {fixed} or {} operands, not {n}", fixed + 1))),
    };
    let (x, g) = (&req.operands[0], &req.operands[1]);
    let (Some(io_dtype), Some(gate_dtype)) = (wire_dtype_to_io_dtype(x.dtype), wire_dtype_to_io_dtype(g.dtype)) else {
        return Ok(Err(format!("{name}: unsupported x or g dtype")));
    };
    if x.dims.len() != 3 || g.dims.len() != 3 {
        return Ok(Err(format!("{name}: x and g must be [B, T, C] and [B, T, C / G]")));
    }
    let (Ok(batch), Ok(seq_len), Ok(channels), Ok(decays)) = (
        positive_u32_dim(x.dims[0], "batch"),
        positive_u32_dim(x.dims[1], "seq_len"),
        positive_u32_dim(x.dims[2], "channels"),
        positive_u32_dim(g.dims[2], "decays"),
    ) else {
        return Ok(Err(format!("{name}: dimensions exceed u32 or are zero")));
    };
    if !channels.is_multiple_of(decays) {
        return Ok(Err(format!("{name}: {decays} decays serve no whole group of {channels} channels")));
    }
    let kind = if selective {
        let (rates, rows) = (&req.operands[2], &req.operands[3]);
        let Some(rows_dtype) = wire_dtype_to_io_dtype(rows.dtype) else {
            return Ok(Err(format!("{name}: unsupported B dtype")));
        };
        let Some(Ok(states)) = (rates.dims.len() == 2).then(|| positive_u32_dim(rates.dims[1], "states")) else {
            return Ok(Err(format!("{name}: A must be [C, N]")));
        };
        WalkKind::Selective { states, biased, rows_dtype, slots }
    } else if normalized {
        WalkKind::Wkv4
    } else {
        WalkKind::Diagonal
    };
    let mut spec = ChannelWalkSpec {
        target_sm,
        kind,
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
    match device_facts(target_sm, max_smem_bytes, sm_count)
        .and_then(|facts| derive_walk_layout(&spec, facts, false).map_err(|reason| format!("{reason:?}")))
    {
        Ok(layout) => spec.span_tokens = if normalized { layout.turn } else { layout.tokens },
        Err(reason) => return Ok(Err(format!("{name}: span_tokens {span_tokens}: {reason}"))),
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
    let plan = match build_walk_plan(req, target_sm)? {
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
    use crate::wire::{AttrValue, DeviceTarget, Dtype, KernelArgBinding, TensorDesc};
    use rime_ptx::codegen::reduction::ReductionIoDType;

    fn b300() -> DeviceTarget {
        DeviceTarget::B300
    }

    fn tensor(dtype: Dtype, dims: &[u64]) -> TensorDesc {
        TensorDesc { dtype, dims: dims.to_vec(), minor_to_major: Vec::new() }
    }

    fn laid(tensors: &[TensorDesc], layouts: &[Vec<u32>]) -> Vec<TensorDesc> {
        tensors.iter().zip(layouts).map(|(t, l)| TensorDesc { minor_to_major: l.clone(), ..t.clone() }).collect()
    }

    #[test]
    fn a_normalized_walk_and_its_reverse_share_the_checkpoint_layout() {
        let (rows, length, channels) = (2u64, 301u64, 128u64);
        let facts = device_facts(TargetSm::Sm103a, b300().smem_per_block_optin, b300().sm_count).unwrap();
        let spec = ChannelWalkSpec {
            target_sm: TargetSm::Sm103a,
            kind: WalkKind::Wkv4,
            io_dtype: ReductionIoDType::Bf16,
            gate_dtype: ReductionIoDType::F32,
            gate_group: 1,
            batch: rows as u32,
            seq_len: length as u32,
            channels: channels as u32,
            has_starts: true,
            uses_pdl: false,
            span_tokens: 0,
        };
        let layout = derive_walk_layout(&spec, facts, false).unwrap();
        let k = tensor(Dtype::Bf16, &[rows, length, channels]);
        let v = tensor(Dtype::F32, &[rows, length, channels]);
        let param = tensor(Dtype::F32, &[channels]);
        let row = tensor(Dtype::F32, &[rows, channels]);
        let state = tensor(Dtype::F32, &[rows, u64::from(spec.width()), channels]);
        let entering =
            tensor(Dtype::F32, &[rows, u64::from(layout.turns), u64::from(spec.checkpoint_cells()), channels]);
        let starts = tensor(Dtype::S32, &[rows, length]);
        let forward = RegionPlanRequest {
            composite_name: COMPOSITE_WKV4.into(),
            composite_version: 1,
            target: b300(),
            operands: vec![k.clone(), v.clone(), param.clone(), param.clone(), state.clone(), starts.clone()],
            results: vec![v.clone(), state.clone(), entering.clone()],
            attrs: vec![("span_tokens".into(), AttrValue::I64(i64::from(layout.turn)))],
            has_inplace_accumulator: false,
        };
        let backward = RegionPlanRequest {
            composite_name: COMPOSITE_WKV4_BWD.into(),
            operands: vec![k.clone(), v.clone(), param.clone(), param, entering, starts, v.clone(), state.clone()],
            results: vec![k, v, row.clone(), row, state],
            ..forward.clone()
        };
        planned_and_compiled(&forward, &backward, rows, [1, 1]);
        // Reject legacy 3-cell WKV4 backend plans at decode instead of silently misinterpreting width.
        let mut stale = accepted(&forward);
        let width_off = 4 + 4 + 2 + 5 + 3 + 5 * 4;
        assert_eq!(u32::from_le_bytes(stale[width_off..width_off + 4].try_into().unwrap()), 4);
        stale[width_off..width_off + 4].copy_from_slice(&3u32.to_le_bytes());
        assert!(matches!(WalkPlan::decode(&stale), Err(XlaError::Wire(_))));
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
                results: vec![tokens(Dtype::Bf16, channels), tokens(Dtype::Bf16, channels / group), row],
                ..forward.clone()
            };
            planned_and_compiled(&forward, &backward, rows, [3, 3]);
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
            planned_and_compiled(&stated, &stated_backward, rows, [3, 3]);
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

    #[test]
    fn a_selective_scan_and_its_backward_plan_and_compile_through_their_scratch() {
        // Mamba-1 2.8B's scan (5120 channels, 16 states) over one 4096-token row, its step biased and its documents
        // packed: planned in the spans its layout derives, its plans round-tripped and compiled, the backward
        // reading the forward's entering states and summing B's and C's gradients in a reduction of its own. A call
        // whose operands its `biased` attribute does not name is declined.
        let (rows, length, channels, states) = (1u64, 4096u64, 5120u64, 16u64);
        let facts = device_facts(TargetSm::Sm103a, b300().smem_per_block_optin, b300().sm_count).unwrap();
        let spec = ChannelWalkSpec {
            target_sm: TargetSm::Sm103a,
            kind: WalkKind::Selective {
                states: states as u32,
                biased: true,
                rows_dtype: ReductionIoDType::Bf16,
                slots: None,
            },
            io_dtype: ReductionIoDType::Bf16,
            gate_dtype: ReductionIoDType::Bf16,
            gate_group: 1,
            batch: rows as u32,
            seq_len: length as u32,
            channels: channels as u32,
            has_starts: true,
            uses_pdl: false,
            span_tokens: 0,
        };
        let layout = derive_walk_layout(&spec, facts, false).unwrap();
        assert!(layout.spans > 1, "{layout:?}");
        let spans = u64::from(layout.spans);
        let tokens = tensor(Dtype::Bf16, &[rows, length, channels]);
        let laid = tensor(Dtype::Bf16, &[rows, length, states]);
        let cells = tensor(Dtype::F32, &[rows, channels, states]);
        let spanned = tensor(Dtype::F32, &[rows, spans, channels, states]);
        let (channel, shares) = (tensor(Dtype::F32, &[channels]), tensor(Dtype::F32, &[rows, spans, channels]));
        let starts = tensor(Dtype::S32, &[rows, length]);
        let rates = tensor(Dtype::F32, &[channels, states]);
        let head = [tokens.clone(), tokens.clone(), rates, laid.clone(), laid.clone(), channel.clone()];
        let attrs = vec![
            ("span_tokens".into(), AttrValue::I64(i64::from(layout.tokens))),
            ("biased".into(), AttrValue::Bool(true)),
        ];
        let forward = RegionPlanRequest {
            composite_name: COMPOSITE_SELECTIVE_SCAN.into(),
            composite_version: 1,
            target: b300(),
            operands: head.iter().cloned().chain([cells.clone(), channel.clone(), starts.clone()]).collect(),
            results: vec![tokens.clone(), cells.clone(), spanned.clone()],
            attrs,
            has_inplace_accumulator: false,
        };
        let backward = RegionPlanRequest {
            composite_name: COMPOSITE_SELECTIVE_SCAN_BWD.into(),
            operands: head
                .iter()
                .cloned()
                .chain([spanned.clone(), channel, starts, tokens.clone(), cells.clone()])
                .collect(),
            results: vec![tokens.clone(), tokens, spanned, laid.clone(), laid, shares.clone(), cells, shares],
            ..forward.clone()
        };
        planned_and_compiled(&forward, &backward, rows, [3, 4]);
        let unbiased = RegionPlanRequest { attrs: forward.attrs[..1].to_vec(), ..forward };
        assert!(matches!(plan_region(&unbiased).unwrap(), PlanOutcome::Declined(_)));
    }

    #[test]
    fn a_forked_selective_scan_and_its_backward_plan_and_compile_in_one_span() {
        // Mamba-1 2.8B's scan over two 2048-token rows of a decision tree's documents: a given state each and
        // eight held (`slots_given`, `slots_held`), its forks table after the bias. Planned in one span a row, its
        // plans round-tripped and compiled: the forward a walk leaving the held states, the backward reading them
        // after the given ones and returning their gradient last, then its reduction. A call naming no table, or
        // stating held slots its operands do not carry, is declined.
        let (rows, length, channels, states, held) = (2u64, 2048u64, 5120u64, 16u64, 8u64);
        let tokens = tensor(Dtype::Bf16, &[rows, length, channels]);
        let laid = tensor(Dtype::Bf16, &[rows, length, states]);
        let cells = tensor(Dtype::F32, &[rows, channels, states]);
        let (given, kept) = (tensor(Dtype::F32, &[rows, 1, states, channels]), tensor(Dtype::F32, &[rows, held, states, channels]));
        let (channel, shares) = (tensor(Dtype::F32, &[channels]), tensor(Dtype::F32, &[rows, 1, channels]));
        let forks = tensor(Dtype::S32, &[rows, length, 2]);
        let head = [
            tokens.clone(),
            tokens.clone(),
            tensor(Dtype::F32, &[channels, states]),
            laid.clone(),
            laid.clone(),
            channel.clone(),
            given.clone(),
        ];
        let attrs = vec![
            ("biased".into(), AttrValue::Bool(true)),
            ("slots_given".into(), AttrValue::I64(1)),
            ("slots_held".into(), AttrValue::I64(held as i64)),
        ];
        let forward = RegionPlanRequest {
            composite_name: COMPOSITE_SELECTIVE_SCAN.into(),
            composite_version: 1,
            target: b300(),
            operands: head.iter().cloned().chain([channel.clone(), forks.clone()]).collect(),
            results: vec![tokens.clone(), cells.clone(), kept.clone()],
            attrs,
            has_inplace_accumulator: false,
        };
        let backward = RegionPlanRequest {
            composite_name: COMPOSITE_SELECTIVE_SCAN_BWD.into(),
            operands: head
                .iter()
                .cloned()
                .chain([kept.clone(), channel, forks, tokens.clone(), cells])
                .collect(),
            results: vec![
                tokens.clone(),
                tokens,
                tensor(Dtype::F32, &[rows, 1, channels, states]),
                laid.clone(),
                laid,
                shares.clone(),
                given,
                shares,
                kept,
            ],
            ..forward.clone()
        };
        planned_and_compiled(&forward, &backward, rows, [1, 2]);
        let unforked = RegionPlanRequest { attrs: forward.attrs[..1].to_vec(), ..forward.clone() };
        let unheld = RegionPlanRequest { attrs: backward.attrs[..2].to_vec(), ..backward.clone() };
        for declined in [unforked, unheld] {
            assert!(matches!(plan_region(&declined).unwrap(), PlanOutcome::Declined(_)), "{}", declined.composite_name);
        }
    }

    fn accepted(req: &RegionPlanRequest) -> Vec<u8> {
        let PlanOutcome::Accepted(plan) = plan_region(req).unwrap() else {
            panic!("{} must be accepted", req.composite_name);
        };
        plan.backend_config
    }

    /// Each of `forward` and `backward` planned, its plan round-tripped, and compiled to its `launches` through the
    /// plan's scratch, which its first launch reads where it takes any.
    fn planned_and_compiled(forward: &RegionPlanRequest, backward: &RegionPlanRequest, rows: u64, launches: [usize; 2]) {
        for (req, launches) in [(forward, launches[0]), (backward, launches[1])] {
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
            assert_eq!(compiled.launches.len(), launches, "{}", req.composite_name);
            let first = &compiled.launches[0];
            assert_eq!(first.grid_dims[0], rows as u32, "the rows lie along x");
            if !plan.scratch_buffers.is_empty() {
                assert!(first.arg_bindings.contains(&KernelArgBinding::Scratch { index: 0, byte_offset: 0 }));
            }
        }
    }
}
