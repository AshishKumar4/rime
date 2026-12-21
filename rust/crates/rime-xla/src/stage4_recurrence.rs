//! Stage 5.2 in-process XLA:GPU bridge for Stage 4 single-step recurrent decode
//! (`rime.recurrence_step`, `rime.recurrence_step_pool`), reverse state-carry backward
//! (`rime.recurrence_bwd`), chunked GDN/KDA/SSD backward (`rime.recurrence_chunk_bwd_dq_dh`,
//! `rime.recurrence_chunk_bwd_wy_key`), and zero-atomic causal depthwise Conv1D forward/backward
//! (`rime.depthwise_conv1d_fwd`, `rime.depthwise_conv1d_bwd`), `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use rime_facts::TargetSm;
use rime_ptx::codegen::recurrence::{
    ChunkRecurrenceBwdSpec, DecayKind, DepthwiseConv1dSpec, RecurrenceKernelKind,
    RecurrencePlanRequest, RecurrenceStepSpec, emit_depthwise_conv1d_bwd_ptx_with_facts,
    emit_depthwise_conv1d_fwd_ptx_with_facts, emit_recurrence_bwd_ptx_with_facts,
    emit_recurrence_chunk_bwd_dq_dh_ptx_with_facts, emit_recurrence_chunk_bwd_wy_key_ptx_with_facts,
    emit_recurrence_step_pool_ptx_with_facts, emit_recurrence_step_ptx_with_facts,
};
use rime_ptx::codegen::reduction::ReductionIoDType;

use crate::plan::PlanOutcome;
use crate::stage4_bridge::{
    AttrMap, EmittedStage4Kernel, PlanCursor, check_compile_target, check_plan_target,
    decay_kind_from_u8, decay_kind_to_u8, effective_recurrence_facts, finalize_stage4_compile,
    finalize_stage4_plan, io_dtype_from_u8, io_dtype_to_u8, parse_recurrence_decay_attr,
    positive_u32_dim, wire_dtype_to_io_dtype,
};
use crate::wire::{CompileKernelRequest, CompileKernelResponse, OutputAlias, RegionPlanRequest};
use crate::{RIME_XLA_ABI_VERSION, XlaError};

/// Binary magic header for encoded Stage 4 recurrence step/backward/conv1d plans (`"RXR4"`).
pub const MAGIC_STAGE4_RECURRENCE_PLAN: &[u8; 4] = b"RXR4";

pub const COMPOSITE_RECURRENCE_STEP: &str = "rime.recurrence_step";
pub const COMPOSITE_RECURRENCE_STEP_POOL: &str = "rime.recurrence_step_pool";
pub const COMPOSITE_RECURRENCE_BWD: &str = "rime.recurrence_bwd";
pub const COMPOSITE_RECURRENCE_CHUNK_BWD_DQ_DH: &str = "rime.recurrence_chunk_bwd_dq_dh";
pub const COMPOSITE_RECURRENCE_CHUNK_BWD_WY_KEY: &str = "rime.recurrence_chunk_bwd_wy_key";
pub const COMPOSITE_DEPTHWISE_CONV1D_FWD: &str = "rime.depthwise_conv1d_fwd";
pub const COMPOSITE_DEPTHWISE_CONV1D_BWD: &str = "rime.depthwise_conv1d_bwd";

/// Returns whether `composite_name` belongs to the Stage 4 recurrence step/backward/conv1d family.
pub fn is_stage4_recurrence_composite(composite_name: &str) -> bool {
    matches!(
        composite_name,
        COMPOSITE_RECURRENCE_STEP
            | COMPOSITE_RECURRENCE_STEP_POOL
            | COMPOSITE_RECURRENCE_BWD
            | COMPOSITE_RECURRENCE_CHUNK_BWD_DQ_DH
            | COMPOSITE_RECURRENCE_CHUNK_BWD_WY_KEY
            | COMPOSITE_DEPTHWISE_CONV1D_FWD
            | COMPOSITE_DEPTHWISE_CONV1D_BWD
    )
}

/// Canonical schedule kinds carried by `RXR4` (`Stage4RecurrencePlan`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage4RecurrenceKind {
    RecurrentStep,
    RecurrentBackward,
    DepthwiseConv1dFwd,
    DepthwiseConv1dBwd,
    RecurrentStepPool,
    ChunkBwdDqDh,
    ChunkBwdWyKey,
}

impl Stage4RecurrenceKind {
    const fn to_kernel_kind(self) -> RecurrenceKernelKind {
        match self {
            Self::RecurrentStep => RecurrenceKernelKind::RecurrentStep,
            Self::RecurrentBackward => RecurrenceKernelKind::RecurrentBackward,
            Self::DepthwiseConv1dFwd => RecurrenceKernelKind::DepthwiseConv1dFwd,
            Self::DepthwiseConv1dBwd => RecurrenceKernelKind::DepthwiseConv1dBwd,
            Self::RecurrentStepPool => RecurrenceKernelKind::RecurrentStepPool,
            Self::ChunkBwdDqDh => RecurrenceKernelKind::ChunkBwdDqDh,
            Self::ChunkBwdWyKey => RecurrenceKernelKind::ChunkBwdWyKey,
        }
    }

    const fn composite_name(self) -> &'static str {
        match self {
            Self::RecurrentStep => COMPOSITE_RECURRENCE_STEP,
            Self::RecurrentBackward => COMPOSITE_RECURRENCE_BWD,
            Self::DepthwiseConv1dFwd => COMPOSITE_DEPTHWISE_CONV1D_FWD,
            Self::DepthwiseConv1dBwd => COMPOSITE_DEPTHWISE_CONV1D_BWD,
            Self::RecurrentStepPool => COMPOSITE_RECURRENCE_STEP_POOL,
            Self::ChunkBwdDqDh => COMPOSITE_RECURRENCE_CHUNK_BWD_DQ_DH,
            Self::ChunkBwdWyKey => COMPOSITE_RECURRENCE_CHUNK_BWD_WY_KEY,
        }
    }

    const fn to_u8(self) -> u8 {
        match self {
            Self::RecurrentStep => 0,
            Self::RecurrentBackward => 1,
            Self::DepthwiseConv1dFwd => 2,
            Self::DepthwiseConv1dBwd => 3,
            Self::RecurrentStepPool => 4,
            Self::ChunkBwdDqDh => 5,
            Self::ChunkBwdWyKey => 6,
        }
    }

    fn from_u8(tag: u8) -> Result<Self, XlaError> {
        match tag {
            0 => Ok(Self::RecurrentStep),
            1 => Ok(Self::RecurrentBackward),
            2 => Ok(Self::DepthwiseConv1dFwd),
            3 => Ok(Self::DepthwiseConv1dBwd),
            4 => Ok(Self::RecurrentStepPool),
            5 => Ok(Self::ChunkBwdDqDh),
            6 => Ok(Self::ChunkBwdWyKey),
            other => Err(XlaError::Wire(format!(
                "unknown Stage4RecurrenceKind tag {other}"
            ))),
        }
    }
}

/// Canonical lossless plan record persisted in `RXR4` backend configs (every field is encoded
/// and round-trips byte-for-byte with zero silently dropped fields).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Stage4RecurrencePlan {
    pub target_sm: TargetSm,
    pub kind: Stage4RecurrenceKind,
    pub io_dtype: ReductionIoDType,
    pub decay: DecayKind,
    pub delta_rule: bool,
    pub batch: u32,
    pub seq_len: u32,
    pub num_heads: u32,
    pub key_dim: u32,
    pub value_dim: u32,
    pub conv_width: u32,
    pub has_skip: bool,
    pub has_state_in: bool,
    pub has_state_out: bool,
    pub has_silu: bool,
    pub has_bias: bool,
    pub accurate: bool,
    pub uses_pdl: bool,
    pub requested_chunk_size: u32,
    pub requested_value_block: u32,
    pub max_smem_bytes: u32,
    pub sm_count: u32,
}

impl Stage4RecurrencePlan {
    pub const fn composite_name(&self) -> &'static str {
        self.kind.composite_name()
    }

    fn validate_self(&self) -> Result<(), String> {
        if self.batch == 0 || self.seq_len == 0 || self.value_dim == 0 {
            return Err("batch, seq_len, and value_dim must be positive".into());
        }
        match self.kind {
            Stage4RecurrenceKind::RecurrentStep => {
                if self.seq_len != 1
                    || self.num_heads == 0
                    || self.key_dim == 0
                    || self.conv_width != 0
                    || self.has_silu
                    || self.has_bias
                    || self.requested_chunk_size != 0
                    || self.requested_value_block != 0
                {
                    return Err("invalid RecurrentStep plan invariants".into());
                }
            }
            Stage4RecurrenceKind::RecurrentStepPool => {
                if self.seq_len != 1
                    || self.num_heads == 0
                    || self.key_dim == 0
                    || self.conv_width != 0
                    || !self.has_state_in
                    || !self.has_state_out
                    || self.has_silu
                    || self.has_bias
                    || self.requested_chunk_size != 0
                    || self.requested_value_block != 0
                {
                    return Err("invalid RecurrentStepPool plan invariants".into());
                }
            }
            Stage4RecurrenceKind::RecurrentBackward => {
                if self.num_heads == 0
                    || self.key_dim == 0
                    || self.conv_width != 0
                    || !self.has_state_in
                    || self.has_silu
                    || self.has_bias
                    || self.requested_chunk_size != 0
                    || self.requested_value_block != 0
                {
                    return Err("invalid RecurrentBackward plan invariants".into());
                }
            }
            Stage4RecurrenceKind::ChunkBwdDqDh => {
                if self.num_heads != 1
                    || self.key_dim == 0
                    || self.conv_width != 0
                    || self.has_skip
                    || self.has_state_in
                    || self.has_silu
                    || self.has_bias
                {
                    return Err("invalid ChunkBwdDqDh plan invariants".into());
                }
            }
            Stage4RecurrenceKind::ChunkBwdWyKey => {
                if self.num_heads != 1
                    || self.key_dim == 0
                    || self.conv_width != 0
                    || self.has_skip
                    || self.has_state_in
                    || self.has_state_out
                    || self.has_silu
                    || self.has_bias
                {
                    return Err("invalid ChunkBwdWyKey plan invariants".into());
                }
            }
            Stage4RecurrenceKind::DepthwiseConv1dFwd
            | Stage4RecurrenceKind::DepthwiseConv1dBwd => {
                if self.num_heads != 1
                    || self.key_dim != 1
                    || self.conv_width == 0
                    || self.delta_rule
                    || !matches!(self.decay, DecayKind::None)
                    || self.has_skip
                    || self.requested_chunk_size != 0
                    || self.requested_value_block != 0
                {
                    return Err("invalid DepthwiseConv1d plan invariants".into());
                }
                if self.conv_width == 1 && (self.has_state_in || self.has_state_out) {
                    return Err("DepthwiseConv1d W=1 cannot carry state_in or state_out".into());
                }
            }
        }
        Ok(())
    }

    fn to_plan_request(&self) -> RecurrencePlanRequest {
        RecurrencePlanRequest {
            kind: self.kind.to_kernel_kind(),
            dtype: self.io_dtype.to_mma_dtype(),
            decay: self.decay,
            delta_rule: self.delta_rule,
            batch: self.batch,
            seq_len: self.seq_len,
            num_heads: self.num_heads,
            key_dim: self.key_dim,
            value_dim: self.value_dim,
            conv_width: self.conv_width,
            has_skip: self.has_skip,
            has_state_in: self.has_state_in,
            has_state_out: self.has_state_out,
            has_silu: self.has_silu,
            has_bias: self.has_bias,
            accurate: self.accurate,
            uses_pdl: self.uses_pdl,
            requested_chunk_size: self.requested_chunk_size,
            requested_value_block: self.requested_value_block,
        }
    }

    fn emit_kernel(&self) -> Result<EmittedStage4Kernel, String> {
        let facts =
            effective_recurrence_facts(self.target_sm, self.max_smem_bytes, self.sm_count)?;
        let req = self.to_plan_request();
        let res = match self.kind {
            Stage4RecurrenceKind::RecurrentStep => emit_recurrence_step_ptx_with_facts(
                RecurrenceStepSpec {
                    target_sm: self.target_sm,
                    io_dtype: self.io_dtype,
                    req,
                },
                facts,
            ),
            Stage4RecurrenceKind::RecurrentStepPool => emit_recurrence_step_pool_ptx_with_facts(
                RecurrenceStepSpec {
                    target_sm: self.target_sm,
                    io_dtype: self.io_dtype,
                    req,
                },
                facts,
            ),
            Stage4RecurrenceKind::RecurrentBackward => emit_recurrence_bwd_ptx_with_facts(
                RecurrenceStepSpec {
                    target_sm: self.target_sm,
                    io_dtype: self.io_dtype,
                    req,
                },
                facts,
            ),
            Stage4RecurrenceKind::ChunkBwdDqDh => emit_recurrence_chunk_bwd_dq_dh_ptx_with_facts(
                ChunkRecurrenceBwdSpec {
                    target_sm: self.target_sm,
                    io_dtype: self.io_dtype,
                    req,
                },
                facts,
            ),
            Stage4RecurrenceKind::ChunkBwdWyKey => emit_recurrence_chunk_bwd_wy_key_ptx_with_facts(
                ChunkRecurrenceBwdSpec {
                    target_sm: self.target_sm,
                    io_dtype: self.io_dtype,
                    req,
                },
                facts,
            ),
            Stage4RecurrenceKind::DepthwiseConv1dFwd => emit_depthwise_conv1d_fwd_ptx_with_facts(
                DepthwiseConv1dSpec {
                    target_sm: self.target_sm,
                    io_dtype: self.io_dtype,
                    req,
                },
                facts,
            ),
            Stage4RecurrenceKind::DepthwiseConv1dBwd => emit_depthwise_conv1d_bwd_ptx_with_facts(
                DepthwiseConv1dSpec {
                    target_sm: self.target_sm,
                    io_dtype: self.io_dtype,
                    req,
                },
                facts,
            ),
        };
        let generated = res.map_err(|err| format!("{err:?}"))?;
        EmittedStage4Kernel::from_generated(generated, self.composite_name())
    }

    pub fn encode(&self) -> Result<Vec<u8>, XlaError> {
        self.validate_self().map_err(XlaError::Wire)?;
        let mut out = Vec::with_capacity(72);
        out.extend_from_slice(MAGIC_STAGE4_RECURRENCE_PLAN);
        out.extend_from_slice(&RIME_XLA_ABI_VERSION.to_le_bytes());
        out.extend_from_slice(&self.target_sm.as_u16().to_le_bytes());
        out.push(self.kind.to_u8());
        out.push(io_dtype_to_u8(self.io_dtype));
        out.push(decay_kind_to_u8(self.decay));
        out.push(u8::from(self.delta_rule));
        out.extend_from_slice(&self.batch.to_le_bytes());
        out.extend_from_slice(&self.seq_len.to_le_bytes());
        out.extend_from_slice(&self.num_heads.to_le_bytes());
        out.extend_from_slice(&self.key_dim.to_le_bytes());
        out.extend_from_slice(&self.value_dim.to_le_bytes());
        out.extend_from_slice(&self.conv_width.to_le_bytes());
        out.push(u8::from(self.has_skip));
        out.push(u8::from(self.has_state_in));
        out.push(u8::from(self.has_state_out));
        out.push(u8::from(self.has_silu));
        out.push(u8::from(self.has_bias));
        out.push(u8::from(self.accurate));
        out.push(u8::from(self.uses_pdl));
        out.extend_from_slice(&self.max_smem_bytes.to_le_bytes());
        out.extend_from_slice(&self.sm_count.to_le_bytes());
        if matches!(
            self.kind,
            Stage4RecurrenceKind::ChunkBwdDqDh | Stage4RecurrenceKind::ChunkBwdWyKey
        ) {
            out.extend_from_slice(&self.requested_chunk_size.to_le_bytes());
            out.extend_from_slice(&self.requested_value_block.to_le_bytes());
        }
        Ok(out)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, XlaError> {
        let mut cur = PlanCursor::new(bytes, MAGIC_STAGE4_RECURRENCE_PLAN, "Stage4RecurrencePlan")?;
        let sm_code = cur.read_u16()?;
        let target_sm = TargetSm::from_u16(sm_code)
            .ok_or_else(|| XlaError::Wire(format!("unknown TargetSm code {sm_code}")))?;
        let kind = Stage4RecurrenceKind::from_u8(cur.read_u8()?)?;
        let io_dtype = io_dtype_from_u8(cur.read_u8()?)?;
        let decay = decay_kind_from_u8(cur.read_u8()?)?;
        let delta_rule = cur.read_bool()?;
        let batch = cur.read_u32()?;
        let seq_len = cur.read_u32()?;
        let num_heads = cur.read_u32()?;
        let key_dim = cur.read_u32()?;
        let value_dim = cur.read_u32()?;
        let conv_width = cur.read_u32()?;
        let has_skip = cur.read_bool()?;
        let has_state_in = cur.read_bool()?;
        let has_state_out = cur.read_bool()?;
        let has_silu = cur.read_bool()?;
        let has_bias = cur.read_bool()?;
        let accurate = cur.read_bool()?;
        let uses_pdl = cur.read_bool()?;
        let max_smem_bytes = cur.read_u32()?;
        let sm_count = cur.read_u32()?;
        let (requested_chunk_size, requested_value_block) = if matches!(
            kind,
            Stage4RecurrenceKind::ChunkBwdDqDh | Stage4RecurrenceKind::ChunkBwdWyKey
        ) {
            (cur.read_u32()?, cur.read_u32()?)
        } else {
            (0, 0)
        };
        cur.finish()?;
        let plan = Self {
            target_sm,
            kind,
            io_dtype,
            decay,
            delta_rule,
            batch,
            seq_len,
            num_heads,
            key_dim,
            value_dim,
            conv_width,
            has_skip,
            has_state_in,
            has_state_out,
            has_silu,
            has_bias,
            accurate,
            uses_pdl,
            requested_chunk_size,
            requested_value_block,
            max_smem_bytes,
            sm_count,
        };
        plan.validate_self().map_err(XlaError::Wire)?;
        Ok(plan)
    }
}

fn build_recurrence_plan(
    req: &RegionPlanRequest,
    target_sm: TargetSm,
) -> Result<Result<Stage4RecurrencePlan, String>, XlaError> {
    let mut attrs = AttrMap::build(&req.composite_name, &req.attrs)?;
    let kind = match req.composite_name.as_str() {
        COMPOSITE_RECURRENCE_STEP => Stage4RecurrenceKind::RecurrentStep,
        COMPOSITE_RECURRENCE_STEP_POOL => Stage4RecurrenceKind::RecurrentStepPool,
        COMPOSITE_RECURRENCE_BWD => Stage4RecurrenceKind::RecurrentBackward,
        COMPOSITE_RECURRENCE_CHUNK_BWD_DQ_DH => Stage4RecurrenceKind::ChunkBwdDqDh,
        COMPOSITE_RECURRENCE_CHUNK_BWD_WY_KEY => Stage4RecurrenceKind::ChunkBwdWyKey,
        COMPOSITE_DEPTHWISE_CONV1D_FWD => Stage4RecurrenceKind::DepthwiseConv1dFwd,
        COMPOSITE_DEPTHWISE_CONV1D_BWD => Stage4RecurrenceKind::DepthwiseConv1dBwd,
        other => {
            return Ok(Err(format!(
                "unsupported Stage 4 recurrence composite {other:?}"
            )));
        }
    };
    let Some(io_dtype) = req.operands.first().and_then(|t| wire_dtype_to_io_dtype(t.dtype)) else {
        return Ok(Err(format!(
            "unsupported operand 0 dtype for {}",
            req.composite_name
        )));
    };
    let accurate = attrs.take_bool("accurate", false)?;
    let uses_pdl = attrs.take_bool("uses_pdl", false)?;

    let plan = match kind {
        Stage4RecurrenceKind::RecurrentStep | Stage4RecurrenceKind::RecurrentStepPool => {
            let is_pool = matches!(kind, Stage4RecurrenceKind::RecurrentStepPool);
            let min_ops = if is_pool { 6 } else { 3 };
            if req.operands.len() < min_ops
                || req.operands[0].dims.len() != 3
                || req.operands[1].dims.len() != 3
                || req.operands[2].dims.len() != 3
            {
                return Err(XlaError::InvalidContract {
                    composite: req.composite_name.clone(),
                    detail: format!(
                        "{} requires rank-3 Q[B,H,Dk], K[B,H,Dk], V[B,H,Dv]{}",
                        req.composite_name,
                        if is_pool {
                            " plus state_pool, src_slots, dst_slots"
                        } else {
                            ""
                        }
                    ),
                });
            }
            let decay = match parse_recurrence_decay_attr(attrs.take_req_str("decay")?) {
                Ok(d) => d,
                Err(reason) => return Ok(Err(reason)),
            };
            let delta_rule = attrs.take_req_bool("delta_rule")?;
            let has_skip = attrs.take_bool("has_skip", false)?;
            let (has_state_in, has_state_out) = if is_pool {
                (true, true)
            } else {
                let sin = attrs.take_bool("has_state_in", true)?;
                let sout = attrs.take_bool("has_state_out", sin)?;
                (sin, sout)
            };
            if let Err(reason) = attrs.ensure_empty() {
                return Ok(Err(reason));
            }
            let (Ok(batch), Ok(num_heads), Ok(key_dim), Ok(value_dim)) = (
                positive_u32_dim(req.operands[0].dims[0], "batch"),
                positive_u32_dim(req.operands[0].dims[1], "num_heads"),
                positive_u32_dim(req.operands[0].dims[2], "key_dim"),
                positive_u32_dim(req.operands[2].dims[2], "value_dim"),
            ) else {
                return Ok(Err(format!(
                    "{} dimensions exceed u32 or are zero",
                    req.composite_name
                )));
            };
            Stage4RecurrencePlan {
                target_sm,
                kind,
                io_dtype,
                decay,
                delta_rule,
                batch,
                seq_len: 1,
                num_heads,
                key_dim,
                value_dim,
                conv_width: 0,
                has_skip,
                has_state_in,
                has_state_out,
                has_silu: false,
                has_bias: false,
                accurate,
                uses_pdl,
                requested_chunk_size: 0,
                requested_value_block: 0,
                max_smem_bytes: req.target.smem_per_block_optin,
                sm_count: req.target.sm_count,
            }
        }
        Stage4RecurrenceKind::ChunkBwdDqDh | Stage4RecurrenceKind::ChunkBwdWyKey => {
            let is_wy_key = matches!(kind, Stage4RecurrenceKind::ChunkBwdWyKey);
            let min_ops = if is_wy_key { 6 } else { 3 };
            if req.operands.len() < min_ops
                || req.operands[0].dims.len() != 3
                || req.operands[1].dims.len() != 3
                || req.operands[2].dims.len() != 3
            {
                return Err(XlaError::InvalidContract {
                    composite: req.composite_name.clone(),
                    detail: format!(
                        "{} requires at least {min_ops} operands starting with rank-3 Q/K/V_or_dO",
                        req.composite_name
                    ),
                });
            }
            let decay = match parse_recurrence_decay_attr(attrs.take_req_str("decay")?) {
                Ok(d) => d,
                Err(reason) => return Ok(Err(reason)),
            };
            let delta_rule = attrs.take_req_bool("delta_rule")?;
            let has_state_out = if is_wy_key {
                false
            } else {
                attrs.take_bool("has_state_out", false)?
            };
            let requested_chunk_size = attrs.take_u32("requested_chunk_size", 0)?;
            let requested_value_block = attrs.take_u32("requested_value_block", 0)?;
            if let Err(reason) = attrs.ensure_empty() {
                return Ok(Err(reason));
            }
            let (Ok(bh), Ok(seq_len), Ok(key_dim), Ok(value_dim)) = (
                positive_u32_dim(req.operands[0].dims[0], "bh"),
                positive_u32_dim(req.operands[0].dims[1], "seq_len"),
                positive_u32_dim(req.operands[0].dims[2], "key_dim"),
                positive_u32_dim(req.operands[2].dims[2], "value_dim"),
            ) else {
                return Ok(Err(format!(
                    "{} dimensions exceed u32 or are zero",
                    req.composite_name
                )));
            };
            Stage4RecurrencePlan {
                target_sm,
                kind,
                io_dtype,
                decay,
                delta_rule,
                batch: bh,
                seq_len,
                num_heads: 1,
                key_dim,
                value_dim,
                conv_width: 0,
                has_skip: false,
                has_state_in: false,
                has_state_out,
                has_silu: false,
                has_bias: false,
                accurate,
                uses_pdl,
                requested_chunk_size,
                requested_value_block,
                max_smem_bytes: req.target.smem_per_block_optin,
                sm_count: req.target.sm_count,
            }
        }
        Stage4RecurrenceKind::RecurrentBackward => {
            if req.operands.len() < 5
                || req.operands[0].dims.len() != 3
                || req.operands[1].dims.len() != 3
                || req.operands[2].dims.len() != 3
                || req.operands[3].dims.len() != 3
                || req.operands[4].dims.len() != 3
            {
                return Err(XlaError::InvalidContract {
                    composite: req.composite_name.clone(),
                    detail: "rime.recurrence_bwd requires rank-3 Q, K, V, dO, and H_states".into(),
                });
            }
            let decay = match parse_recurrence_decay_attr(attrs.take_req_str("decay")?) {
                Ok(d) => d,
                Err(reason) => return Ok(Err(reason)),
            };
            let delta_rule = attrs.take_req_bool("delta_rule")?;
            let has_skip = attrs.take_bool("has_skip", false)?;
            let has_state_in = attrs.take_bool("has_state_in", true)?;
            if !has_state_in {
                return Ok(Err(
                    "rime.recurrence_bwd requires has_state_in=true (consumes p_h_states)".into(),
                ));
            }
            let has_state_out = attrs.take_bool("has_state_out", false)?;
            let req_num_heads = attrs.take_u32("num_heads", 0)?;
            if let Err(reason) = attrs.ensure_empty() {
                return Ok(Err(reason));
            }
            let (Ok(bh), Ok(seq_len), Ok(key_dim), Ok(value_dim)) = (
                positive_u32_dim(req.operands[0].dims[0], "bh"),
                positive_u32_dim(req.operands[0].dims[1], "seq_len"),
                positive_u32_dim(req.operands[0].dims[2], "key_dim"),
                positive_u32_dim(req.operands[2].dims[2], "value_dim"),
            ) else {
                return Ok(Err("rime.recurrence_bwd dimensions exceed u32 or are zero".into()));
            };
            let num_heads = if has_skip {
                let skip_op = req.operands.last().ok_or_else(|| XlaError::InvalidContract {
                    composite: req.composite_name.clone(),
                    detail: "rime.recurrence_bwd has_skip=true missing skip[H] operand".into(),
                })?;
                if skip_op.dims.len() != 1 {
                    return Err(XlaError::InvalidContract {
                        composite: req.composite_name.clone(),
                        detail: "rime.recurrence_bwd skip operand must be rank 1 [H]".into(),
                    });
                }
                let Ok(h) = positive_u32_dim(skip_op.dims[0], "skip_heads") else {
                    return Ok(Err("rime.recurrence_bwd skip head count invalid".into()));
                };
                if req_num_heads > 0 && req_num_heads != h {
                    return Ok(Err(format!(
                        "rime.recurrence_bwd num_heads={req_num_heads} != skip operand dim {h}"
                    )));
                }
                h
            } else if req_num_heads > 0 {
                req_num_heads
            } else {
                1
            };
            if !bh.is_multiple_of(num_heads) {
                return Ok(Err(format!(
                    "rime.recurrence_bwd BH={bh} is not divisible by num_heads={num_heads}"
                )));
            }
            let batch = bh / num_heads;
            Stage4RecurrencePlan {
                target_sm,
                kind,
                io_dtype,
                decay,
                delta_rule,
                batch,
                seq_len,
                num_heads,
                key_dim,
                value_dim,
                conv_width: 0,
                has_skip,
                has_state_in: true,
                has_state_out,
                has_silu: false,
                has_bias: false,
                accurate,
                uses_pdl,
                requested_chunk_size: 0,
                requested_value_block: 0,
                max_smem_bytes: req.target.smem_per_block_optin,
                sm_count: req.target.sm_count,
            }
        }
        Stage4RecurrenceKind::DepthwiseConv1dFwd | Stage4RecurrenceKind::DepthwiseConv1dBwd => {
            let min_ops = if matches!(kind, Stage4RecurrenceKind::DepthwiseConv1dBwd) {
                3
            } else {
                2
            };
            if req.operands.len() < min_ops
                || req.operands[0].dims.len() != 3
                || req.operands[1].dims.len() != 2
                || (min_ops == 3 && req.operands[2].dims.len() != 3)
            {
                return Err(XlaError::InvalidContract {
                    composite: req.composite_name.clone(),
                    detail: format!(
                        "{} requires rank-3 x[B,T,C] and rank-2 weight[C,W]{}",
                        req.composite_name,
                        if min_ops == 3 { " and rank-3 dy[B,T,C]" } else { "" }
                    ),
                });
            }
            let has_bias = attrs.take_bool("has_bias", false)?;
            let has_silu = attrs.take_bool("has_silu", false)?;
            let has_state_in = attrs.take_bool("has_state_in", false)?;
            let has_state_out = attrs.take_bool("has_state_out", false)?;
            if let Err(reason) = attrs.ensure_empty() {
                return Ok(Err(reason));
            }
            let (Ok(batch), Ok(seq_len), Ok(channels), Ok(conv_width)) = (
                positive_u32_dim(req.operands[0].dims[0], "batch"),
                positive_u32_dim(req.operands[0].dims[1], "seq_len"),
                positive_u32_dim(req.operands[0].dims[2], "channels"),
                positive_u32_dim(req.operands[1].dims[1], "conv_width"),
            ) else {
                return Ok(Err(format!(
                    "{} dimensions exceed u32 or are zero",
                    req.composite_name
                )));
            };
            Stage4RecurrencePlan {
                target_sm,
                kind,
                io_dtype,
                decay: DecayKind::None,
                delta_rule: false,
                batch,
                seq_len,
                num_heads: 1,
                key_dim: 1,
                value_dim: channels,
                conv_width,
                has_skip: false,
                has_state_in,
                has_state_out,
                has_silu,
                has_bias,
                accurate,
                uses_pdl,
                requested_chunk_size: 0,
                requested_value_block: 0,
                max_smem_bytes: req.target.smem_per_block_optin,
                sm_count: req.target.sm_count,
            }
        }
    };
    if let Err(reason) = plan.validate_self() {
        return Ok(Err(reason));
    }
    Ok(Ok(plan))
}

/// Plans one Stage 4 recurrence step, reverse backward, or causal depthwise conv1d composite
/// inside XLA:GPU's HLO pass.
pub fn plan_stage4_recurrence_composite(req: &RegionPlanRequest) -> Result<PlanOutcome, XlaError> {
    let target_sm = match check_plan_target(req) {
        Ok(sm) => sm,
        Err(reason) => return Ok(PlanOutcome::Declined(reason)),
    };
    let plan = match build_recurrence_plan(req, target_sm)? {
        Ok(p) => p,
        Err(reason) => return Ok(PlanOutcome::Declined(reason)),
    };
    let emitted = match plan.emit_kernel() {
        Ok(k) => k,
        Err(reason) => {
            return Ok(PlanOutcome::Declined(format!(
                "Stage 4 {} kernel rejected: {reason}",
                plan.composite_name()
            )));
        }
    };
    let mut output_aliases = Vec::new();
    for rule in &emitted.formal_abi.allowed_aliases {
        if rule.required || req.has_inplace_accumulator {
            output_aliases.push(OutputAlias {
                result_index: u32::from(rule.ret_index),
                operand_index: u32::from(rule.arg_index),
            });
        }
    }
    if req.has_inplace_accumulator && output_aliases.is_empty() {
        return Ok(PlanOutcome::Declined(format!(
            "in-place state aliasing unsupported for {} with current launch plan",
            plan.composite_name()
        )));
    }
    let backend_config = plan.encode()?;
    finalize_stage4_plan(
        req,
        target_sm,
        &emitted,
        output_aliases,
        &[],
        backend_config,
        b"rime.xla.plan.stage4_recurrence.v1",
        plan.composite_name(),
    )
}

/// Compiles a planned Stage 4 recurrence step/backward/conv1d `"__rime$kernel"` custom call after
/// XLA `LayoutAssignment` and `BufferAssignment`.
pub fn compile_stage4_recurrence_kernel(
    req: &CompileKernelRequest,
) -> Result<CompileKernelResponse, XlaError> {
    let plan = Stage4RecurrencePlan::decode(&req.backend_config)?;
    let target_sm = check_compile_target(req, plan.target_sm, plan.composite_name())?;
    let emitted = plan.emit_kernel().map_err(|reason| {
        XlaError::Verification(format!(
            "Stage 4 {} PTX emission failed: {reason}",
            plan.composite_name()
        ))
    })?;
    finalize_stage4_compile(
        req,
        target_sm,
        emitted,
        &[],
        plan.uses_pdl,
        plan.composite_name(),
    )
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::compile::compile_kernel;
    use crate::plan::plan_region;
    use crate::wire::{
        ArchSuffix, AttrValue, CompiledKernelPayload, DeviceTarget, Dtype, KernelArgBinding,
        TensorDesc,
    };

    fn b300_target(smem: u32) -> DeviceTarget {
        DeviceTarget {
            sm_major: 10,
            sm_minor: 3,
            arch_suffix: ArchSuffix::Accelerated,
            sm_count: 148,
            clock_mhz: 2032,
            smem_per_block_optin: smem,
            l2_bytes: 132_120_576,
            driver_ptx_major: 0,
            driver_ptx_minor: 0,
        }
    }

    fn tensor(dtype: Dtype, dims: &[u64]) -> TensorDesc {
        TensorDesc {
            dtype,
            dims: dims.to_vec(),
            minor_to_major: Vec::new(),
        }
    }

    fn compile_planned(
        plan_req: &RegionPlanRequest,
        plan: &crate::wire::RegionPlanResponse,
    ) -> CompileKernelResponse {
        let fin_ops = plan_req
            .operands
            .iter()
            .zip(plan.operand_layouts.iter())
            .map(|(t, l)| TensorDesc {
                dtype: t.dtype,
                dims: t.dims.clone(),
                minor_to_major: l.clone(),
            })
            .collect();
        let fin_rets = plan_req
            .results
            .iter()
            .zip(plan.result_layouts.iter())
            .map(|(t, l)| TensorDesc {
                dtype: t.dtype,
                dims: t.dims.clone(),
                minor_to_major: l.clone(),
            })
            .collect();
        compile_kernel(&CompileKernelRequest {
            backend_config: plan.backend_config.clone(),
            target: plan_req.target,
            operands: fin_ops,
            results: fin_rets,
            output_aliases: plan.output_aliases.clone(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .expect("compile_kernel should succeed")
    }

    #[test]
    fn stage4_recurrence_step_and_inplace_alias_roundtrip() {
        let b300 = b300_target(232_448);
        let req = RegionPlanRequest {
            composite_name: COMPOSITE_RECURRENCE_STEP.into(),
            composite_version: 1,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[2, 4, 64]),
                tensor(Dtype::Bf16, &[2, 4, 64]),
                tensor(Dtype::Bf16, &[2, 4, 128]),
                tensor(Dtype::F32, &[2, 4, 64, 128]),
                tensor(Dtype::F32, &[2, 4, 64]),
                tensor(Dtype::F32, &[2, 4]),
                tensor(Dtype::F32, &[4]),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[2, 4, 128]),
                tensor(Dtype::F32, &[2, 4, 64, 128]),
            ],
            attrs: vec![
                ("decay".into(), AttrValue::Str("per_key_dim".into())),
                ("delta_rule".into(), AttrValue::Bool(true)),
                ("has_skip".into(), AttrValue::Bool(true)),
                ("has_state_in".into(), AttrValue::Bool(true)),
                ("has_state_out".into(), AttrValue::Bool(true)),
                ("uses_pdl".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: true,
        };
        let PlanOutcome::Accepted(plan) = plan_region(&req).unwrap() else {
            panic!("expected recurrence_step accepted");
        };
        assert_eq!(
            plan.output_aliases,
            vec![OutputAlias {
                result_index: 1,
                operand_index: 3,
            }]
        );
        let decoded = Stage4RecurrencePlan::decode(&plan.backend_config).unwrap();
        assert_eq!(decoded.encode().unwrap(), plan.backend_config);
        let compiled = compile_planned(&req, &plan);
        assert!(compiled.use_pdl);
        assert_eq!(compiled.grid_dims, [8, 1, 1]);
        assert!(matches!(compiled.payload, CompiledKernelPayload::Ptx(_)));
        assert_eq!(compiled.arg_bindings.last(), Some(&KernelArgBinding::ScalarU32(2)));

        // Tight SMEM limit smaller than step SMEM (128 + 12*64 = 896 -> 1024 B) is declined cleanly.
        let mut tight = req;
        tight.target = b300_target(512);
        assert!(matches!(plan_region(&tight).unwrap(), PlanOutcome::Declined(_)));
    }

    #[test]
    fn stage4_recurrence_bwd_and_conv1d_fwd_bwd_roundtrip() {
        let b300 = b300_target(232_448);

        // 1. Reverse state-carry backward with dH_final alias + skip + PerKeyDim + delta_rule.
        let bwd_req = RegionPlanRequest {
            composite_name: COMPOSITE_RECURRENCE_BWD.into(),
            composite_version: 1,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[8, 32, 64]),
                tensor(Dtype::Bf16, &[8, 32, 64]),
                tensor(Dtype::Bf16, &[8, 32, 64]),
                tensor(Dtype::Bf16, &[8, 32, 64]),
                tensor(Dtype::F32, &[8, 32, 4096]),
                tensor(Dtype::F32, &[8, 4096]),
                tensor(Dtype::F32, &[8, 32, 64]),
                tensor(Dtype::F32, &[8, 32]),
                tensor(Dtype::F32, &[4]),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[8, 32, 64]),
                tensor(Dtype::Bf16, &[8, 32, 64]),
                tensor(Dtype::Bf16, &[8, 32, 64]),
                tensor(Dtype::F32, &[8, 4096]),
                tensor(Dtype::F32, &[8, 32, 64]),
                tensor(Dtype::F32, &[8, 32]),
                tensor(Dtype::F32, &[8]),
            ],
            attrs: vec![
                ("decay".into(), AttrValue::Str("per_key_dim".into())),
                ("delta_rule".into(), AttrValue::Bool(true)),
                ("has_skip".into(), AttrValue::Bool(true)),
                ("has_state_out".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: true,
        };
        let PlanOutcome::Accepted(bwd_plan) = plan_region(&bwd_req).unwrap() else {
            panic!("expected recurrence_bwd accepted");
        };
        assert_eq!(
            bwd_plan.output_aliases,
            vec![OutputAlias {
                result_index: 3,
                operand_index: 5,
            }]
        );
        let bwd_compiled = compile_planned(&bwd_req, &bwd_plan);
        assert_eq!(bwd_compiled.grid_dims, [8, 1, 1]);

        // Reusing a planned H=4, BH=8 backward RXR4 against BH=7 buffers + skip[4] must fail
        // compile-time ABI validation via `MultipleOf(heads)`.
        let bad_bh_ops = vec![
            TensorDesc { dtype: Dtype::Bf16, dims: vec![7, 32, 64], minor_to_major: vec![2, 1, 0] },
            TensorDesc { dtype: Dtype::Bf16, dims: vec![7, 32, 64], minor_to_major: vec![2, 1, 0] },
            TensorDesc { dtype: Dtype::Bf16, dims: vec![7, 32, 64], minor_to_major: vec![2, 1, 0] },
            TensorDesc { dtype: Dtype::Bf16, dims: vec![7, 32, 64], minor_to_major: vec![2, 1, 0] },
            TensorDesc { dtype: Dtype::F32, dims: vec![7, 32, 4096], minor_to_major: vec![2, 1, 0] },
            TensorDesc { dtype: Dtype::F32, dims: vec![7, 4096], minor_to_major: vec![1, 0] },
            TensorDesc { dtype: Dtype::F32, dims: vec![7, 32, 64], minor_to_major: vec![2, 1, 0] },
            TensorDesc { dtype: Dtype::F32, dims: vec![7, 32], minor_to_major: vec![1, 0] },
            TensorDesc { dtype: Dtype::F32, dims: vec![4], minor_to_major: vec![0] },
        ];
        let bad_bh_rets = vec![
            TensorDesc { dtype: Dtype::Bf16, dims: vec![7, 32, 64], minor_to_major: vec![2, 1, 0] },
            TensorDesc { dtype: Dtype::Bf16, dims: vec![7, 32, 64], minor_to_major: vec![2, 1, 0] },
            TensorDesc { dtype: Dtype::Bf16, dims: vec![7, 32, 64], minor_to_major: vec![2, 1, 0] },
            TensorDesc { dtype: Dtype::F32, dims: vec![7, 4096], minor_to_major: vec![1, 0] },
            TensorDesc { dtype: Dtype::F32, dims: vec![7, 32, 64], minor_to_major: vec![2, 1, 0] },
            TensorDesc { dtype: Dtype::F32, dims: vec![7, 32], minor_to_major: vec![1, 0] },
            TensorDesc { dtype: Dtype::F32, dims: vec![7], minor_to_major: vec![0] },
        ];
        assert!(compile_kernel(&CompileKernelRequest {
            backend_config: bwd_plan.backend_config.clone(),
            target: b300,
            operands: bad_bh_ops,
            results: bad_bh_rets,
            output_aliases: bwd_plan.output_aliases.clone(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .is_err());

        // Rejects has_state_in=false explicitly.
        let mut bad_bwd = bwd_req;
        bad_bwd.attrs.push(("has_state_in".into(), AttrValue::Bool(false)));
        assert!(matches!(plan_region(&bad_bwd).unwrap(), PlanOutcome::Declined(_)));

        // 2. Causal depthwise conv1d forward (W=4, bias, SiLU, state_in, state_out).
        let c_fwd_req = RegionPlanRequest {
            composite_name: COMPOSITE_DEPTHWISE_CONV1D_FWD.into(),
            composite_version: 1,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[2, 64, 256]),
                tensor(Dtype::F32, &[256, 4]),
                tensor(Dtype::F32, &[256]),
                tensor(Dtype::Bf16, &[2, 3, 256]),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[2, 64, 256]),
                tensor(Dtype::Bf16, &[2, 3, 256]),
            ],
            attrs: vec![
                ("has_bias".into(), AttrValue::Bool(true)),
                ("has_silu".into(), AttrValue::Bool(true)),
                ("has_state_in".into(), AttrValue::Bool(true)),
                ("has_state_out".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(c_fwd_plan) = plan_region(&c_fwd_req).unwrap() else {
            panic!("expected depthwise_conv1d_fwd accepted");
        };
        let c_fwd_compiled = compile_planned(&c_fwd_req, &c_fwd_plan);
        assert_eq!(c_fwd_compiled.grid_dims, [2, 1, 1]);

        // 3. Causal depthwise conv1d backward (W=24 streaming loop + bias + SiLU + state_in + dstate_out).
        let c_bwd_req = RegionPlanRequest {
            composite_name: COMPOSITE_DEPTHWISE_CONV1D_BWD.into(),
            composite_version: 1,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[2, 64, 256]),
                tensor(Dtype::F32, &[256, 24]),
                tensor(Dtype::Bf16, &[2, 64, 256]),
                tensor(Dtype::F32, &[256]),
                tensor(Dtype::Bf16, &[2, 23, 256]),
                tensor(Dtype::Bf16, &[2, 23, 256]),
            ],
            results: vec![
                tensor(Dtype::F32, &[2, 64, 256]),
                tensor(Dtype::F32, &[256, 24]),
                tensor(Dtype::F32, &[256]),
                tensor(Dtype::F32, &[2, 23, 256]),
            ],
            attrs: vec![
                ("has_bias".into(), AttrValue::Bool(true)),
                ("has_silu".into(), AttrValue::Bool(true)),
                ("has_state_in".into(), AttrValue::Bool(true)),
                ("has_state_out".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(c_bwd_plan) = plan_region(&c_bwd_req).unwrap() else {
            panic!("expected depthwise_conv1d_bwd accepted");
        };
        let c_bwd_compiled = compile_planned(&c_bwd_req, &c_bwd_plan);
        assert_eq!(c_bwd_compiled.grid_dims, [1, 1, 1]);

        // Mismatched `facts.target_sm != spec.target_sm` is rejected across all 4 `*_with_facts` entry points.
        let h100_facts = effective_recurrence_facts(TargetSm::Sm90a, 0, 0).unwrap();
        let b300_step_plan = Stage4RecurrencePlan::decode(&bwd_plan.backend_config).unwrap();
        assert!(emit_recurrence_bwd_ptx_with_facts(
            RecurrenceStepSpec {
                target_sm: TargetSm::Sm103a,
                io_dtype: ReductionIoDType::Bf16,
                req: b300_step_plan.to_plan_request(),
            },
            h100_facts,
        )
        .is_err());
        let b300_conv_plan = Stage4RecurrencePlan::decode(&c_fwd_plan.backend_config).unwrap();
        assert!(emit_depthwise_conv1d_fwd_ptx_with_facts(
            DepthwiseConv1dSpec {
                target_sm: TargetSm::Sm103a,
                io_dtype: ReductionIoDType::Bf16,
                req: b300_conv_plan.to_plan_request(),
            },
            h100_facts,
        )
        .is_err());
    }

    #[test]
    fn stage4_step_pool_and_chunk_bwd_roundtrip_aliasing_and_wire_rejections() {
        let b300 = b300_target(232_448);

        // 1. State-pool decode with in-place pool aliasing (`ret 1 -> op 3`) and `p_num_slots`.
        let pool_req = RegionPlanRequest {
            composite_name: COMPOSITE_RECURRENCE_STEP_POOL.into(),
            composite_version: 1,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[2, 4, 64]),
                tensor(Dtype::Bf16, &[2, 4, 64]),
                tensor(Dtype::Bf16, &[2, 4, 128]),
                tensor(Dtype::F32, &[16, 4, 64, 128]),
                tensor(Dtype::S32, &[2]),
                tensor(Dtype::S32, &[2]),
                tensor(Dtype::F32, &[2, 4, 64]),
                tensor(Dtype::F32, &[2, 4]),
                tensor(Dtype::F32, &[4]),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[2, 4, 128]),
                tensor(Dtype::F32, &[16, 4, 64, 128]),
            ],
            attrs: vec![
                ("decay".into(), AttrValue::Str("per_key_dim".into())),
                ("delta_rule".into(), AttrValue::Bool(true)),
                ("has_skip".into(), AttrValue::Bool(true)),
                ("uses_pdl".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(pool_plan) = plan_region(&pool_req).unwrap() else {
            panic!("expected recurrence_step_pool accepted out-of-place");
        };
        assert!(pool_plan.output_aliases.is_empty());
        let pool_compiled = compile_planned(&pool_req, &pool_plan);
        assert!(pool_compiled.use_pdl);
        assert_eq!(pool_compiled.grid_dims, [4, 1, 1]);
        assert_eq!(
            &pool_compiled.arg_bindings[pool_compiled.arg_bindings.len() - 2..],
            &[KernelArgBinding::ScalarU32(2), KernelArgBinding::ScalarU32(16)]
        );
        let mut bad_pool_alias = pool_req.clone();
        bad_pool_alias.has_inplace_accumulator = true;
        assert!(matches!(plan_region(&bad_pool_alias).unwrap(), PlanOutcome::Declined(_)));

        // 2. ChunkBwdDqDh with `dH_final` aliased into `dH_0` (`ret 1 -> op 5`) + ChunkBwdWyKey.
        let dqdh_req = RegionPlanRequest {
            composite_name: COMPOSITE_RECURRENCE_CHUNK_BWD_DQ_DH.into(),
            composite_version: 1,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[4, 256, 64]),
                tensor(Dtype::Bf16, &[4, 256, 64]),
                tensor(Dtype::Bf16, &[4, 256, 128]),
                tensor(Dtype::Bf16, &[4, 256, 64]),
                tensor(Dtype::F32, &[4, 256]),
                tensor(Dtype::F32, &[4, 64, 128]),
            ],
            results: vec![
                tensor(Dtype::F32, &[4, 4, 64, 128]),
                tensor(Dtype::F32, &[4, 64, 128]),
                tensor(Dtype::Bf16, &[4, 256, 128]),
            ],
            attrs: vec![
                ("decay".into(), AttrValue::Str("per_head".into())),
                ("delta_rule".into(), AttrValue::Bool(true)),
                ("has_state_out".into(), AttrValue::Bool(true)),
                ("uses_pdl".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: true,
        };
        let PlanOutcome::Accepted(dqdh_plan) = plan_region(&dqdh_req).unwrap() else {
            panic!("expected recurrence_chunk_bwd_dq_dh accepted");
        };
        assert_eq!(
            dqdh_plan.output_aliases,
            vec![OutputAlias {
                result_index: 1,
                operand_index: 5,
            }]
        );
        assert_eq!(
            Stage4RecurrencePlan::decode(&dqdh_plan.backend_config)
                .unwrap()
                .encode()
                .unwrap(),
            dqdh_plan.backend_config
        );
        let dqdh_compiled = compile_planned(&dqdh_req, &dqdh_plan);
        assert_eq!(dqdh_compiled.grid_dims, [4, 1, 1]);
        assert!(dqdh_compiled.use_pdl);

        // Explicit `requested_value_block = 64` splits Dv=128 into 2 CTAs along grid.y (`[4, 2, 1]`)
        // and survives RXR4 encode/decode round-trip.
        let mut dqdh_vb64_req = dqdh_req;
        dqdh_vb64_req
            .attrs
            .push(("requested_value_block".into(), AttrValue::I64(64)));
        let PlanOutcome::Accepted(dqdh_vb64_plan) = plan_region(&dqdh_vb64_req).unwrap() else {
            panic!("expected recurrence_chunk_bwd_dq_dh with vb=64 accepted");
        };
        let dec_vb64 = Stage4RecurrencePlan::decode(&dqdh_vb64_plan.backend_config).unwrap();
        assert_eq!(dec_vb64.requested_value_block, 64);
        assert_eq!(dec_vb64.encode().unwrap(), dqdh_vb64_plan.backend_config);
        let dqdh_vb64_compiled = compile_planned(&dqdh_vb64_req, &dqdh_vb64_plan);
        assert_eq!(dqdh_vb64_compiled.grid_dims, [4, 2, 1]);

        let wy_req = RegionPlanRequest {
            composite_name: COMPOSITE_RECURRENCE_CHUNK_BWD_WY_KEY.into(),
            composite_version: 1,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[4, 256, 64]),
                tensor(Dtype::Bf16, &[4, 256, 64]),
                tensor(Dtype::Bf16, &[4, 256, 128]),
                tensor(Dtype::Bf16, &[4, 256, 128]),
                tensor(Dtype::F32, &[4, 4, 64, 128]),
                tensor(Dtype::F32, &[4, 4, 64, 128]),
                tensor(Dtype::Bf16, &[4, 256, 128]),
                tensor(Dtype::F32, &[4, 256]),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[4, 256, 64]),
                tensor(Dtype::Bf16, &[4, 256, 64]),
                tensor(Dtype::Bf16, &[4, 256, 64]),
                tensor(Dtype::F32, &[4, 256]),
            ],
            attrs: vec![
                ("decay".into(), AttrValue::Str("per_head".into())),
                ("delta_rule".into(), AttrValue::Bool(true)),
                ("uses_pdl".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(wy_plan) = plan_region(&wy_req).unwrap() else {
            panic!("expected recurrence_chunk_bwd_wy_key accepted");
        };
        assert_eq!(
            Stage4RecurrencePlan::decode(&wy_plan.backend_config)
                .unwrap()
                .encode()
                .unwrap(),
            wy_plan.backend_config
        );
        let wy_compiled = compile_planned(&wy_req, &wy_plan);
        assert_eq!(wy_compiled.grid_dims, [4, 4, 1]);
        assert!(wy_compiled.use_pdl);

        // 3. Reject dead attrs (`has_state_in` on step_pool, `has_state_out` on chunk_bwd_wy_key),
        //    invalid typed encodes (including non-zero chunk/value_block on non-chunk kinds),
        //    and malformed raw RXR4 wire bytes independently.
        let mut bad_pool = pool_req;
        bad_pool.attrs.push(("has_state_in".into(), AttrValue::Bool(false)));
        assert!(matches!(plan_region(&bad_pool).unwrap(), PlanOutcome::Declined(_)));

        let mut bad_wy = wy_req;
        bad_wy.attrs.push(("has_state_out".into(), AttrValue::Bool(true)));
        assert!(matches!(plan_region(&bad_wy).unwrap(), PlanOutcome::Declined(_)));

        let mut bad_wy_wire = Stage4RecurrencePlan::decode(&wy_plan.backend_config).unwrap();
        bad_wy_wire.has_state_out = true;
        assert!(bad_wy_wire.encode().is_err());

        let mut bad_pool_wire = Stage4RecurrencePlan::decode(&pool_plan.backend_config).unwrap();
        bad_pool_wire.has_state_in = false;
        assert!(bad_pool_wire.encode().is_err());

        let mut bad_pool_vb = Stage4RecurrencePlan::decode(&pool_plan.backend_config).unwrap();
        bad_pool_vb.requested_value_block = 64;
        assert!(bad_pool_vb.encode().is_err());

        let mut bad_pool_cs = Stage4RecurrencePlan::decode(&pool_plan.backend_config).unwrap();
        bad_pool_cs.requested_chunk_size = 64;
        assert!(bad_pool_cs.encode().is_err());

        // Malformed raw RXR4 wire bytes: flip `has_state_out` (offset 40) to 1 on wy_key,
        // and flip `has_state_in` (offset 39) to 0 on step_pool.
        let mut raw_wy = wy_plan.backend_config.clone();
        raw_wy[40] = 1;
        assert!(Stage4RecurrencePlan::decode(&raw_wy).is_err());

        let mut raw_pool = pool_plan.backend_config.clone();
        raw_pool[39] = 0;
        assert!(Stage4RecurrencePlan::decode(&raw_pool).is_err());
    }
}
