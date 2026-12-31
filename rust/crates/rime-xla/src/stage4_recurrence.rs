//! Stage 5.2 in-process XLA:GPU bridge for Stage 4 single-step recurrent decode
//! (`rime.recurrence_step`, `rime.recurrence_step_pool`), reverse state-carry backward
//! (`rime.recurrence_bwd`), chunked GDN/KDA/SSD backward (`rime.recurrence_chunk_bwd_dq_dh`,
//! `rime.recurrence_chunk_bwd_wy_key`), and zero-atomic causal depthwise Conv1D forward/backward
//! (`rime.depthwise_conv1d_fwd`, `rime.depthwise_conv1d_bwd`), `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use rime_facts::TargetSm;
use rime_ptx::codegen::certify::EmitError;
use rime_ptx::codegen::ir::GeneratedKernel;
use rime_ptx::codegen::recurrence::gates::{GateLaw, StepGates};
use rime_ptx::codegen::recurrence::step::{
    ConvChannelOrder, RecurrenceStagedStepSpec, StagedReadout,
    emit_recurrence_step_staged_ptx_with_facts,
    plan_recurrence_step_staged_with_facts,
};
use rime_ptx::codegen::recurrence::chunk_fwd::{
    emit_recurrence_chunk_fwd_h_ptx_with_facts, emit_recurrence_chunk_fwd_o_ptx_with_facts,
    emit_recurrence_chunk_fwd_wu_ptx_with_facts, emit_recurrence_chunk_wu_bwd_ptx_with_facts,
    plan_recurrence_chunk_fwd_h_with_facts, plan_recurrence_chunk_fwd_o_with_facts,
    plan_recurrence_chunk_fwd_wu_with_facts, plan_recurrence_chunk_wu_bwd_with_facts,
};
use rime_ptx::codegen::recurrence::conv1d::{
    ConvPiece, ConvScratch, conv1d_scratch, derive_conv1d_layout,
    emit_depthwise_conv1d_bwd_sums_ptx_with_facts, plan_depthwise_conv1d_bwd_sums_with_facts,
};
use rime_ptx::codegen::recurrence::ring_step::{
    ShortConvRingStepSpec, emit_short_conv_ring_step_ptx_with_facts,
    plan_short_conv_ring_step_with_facts,
};
use rime_ptx::codegen::recurrence::{
    CHUNK_TABLE_WORDS, ChunkReadout, ChunkRecurrenceBwdSpec, ChunkSlots, DecayKind, DepthwiseConv1dSpec, PlannedRecurrenceKernel,
    RecurrenceKernelKind, RecurrencePlanRequest, RecurrenceStepSpec,
    emit_depthwise_conv1d_bwd_ptx_with_facts, emit_depthwise_conv1d_fwd_ptx_with_facts,
    chunk_bwd::emit_scaled_query_adjoint, emit_recurrence_bwd_ptx_with_facts,
    emit_recurrence_chunk_bwd_wy_key_ptx_with_facts, emit_recurrence_step_pool_ptx_with_facts,
    emit_recurrence_step_ptx_with_facts, plan_depthwise_conv1d_bwd_with_facts,
    plan_depthwise_conv1d_fwd_with_facts, plan_recurrence_bwd_with_facts,
    plan_recurrence_chunk_bwd_dq_dh_with_facts, plan_recurrence_chunk_bwd_wy_key_with_facts,
    plan_recurrence_step_pool_with_facts, plan_recurrence_step_with_facts,
};
use rime_ptx::codegen::legalize::NvidiaTargetFacts;
use rime_ptx::codegen::reduction::ReductionIoDType;
use rime_ptx::codegen::rows::plan::GateActivation;

use crate::plan::{PlanOutcome, PlanResult};
use crate::compile::CompiledKernel;
use crate::stage4_bridge::{
    AttrMap, PlanCursor, Stage4LaunchInput, Stage4LaunchPlan, check_compile_target,
    check_plan_target, device_facts, emission_failure, emit_reason, finalize_stage4_compile,
    finalize_stage4_compile_launches, finalize_stage4_plan_abi, finalize_stage4_plan_launches,
    io_dtype_from_u8, io_dtype_to_u8, pack_flags_u8, parse_recurrence_decay_attr,
    positive_u32_dim, wire_dtype_to_io_dtype, wire_enum, write_wire,
};
use crate::wire::{CompileKernelRequest, Dtype, OutputAlias, RegionPlanRequest, ScratchBufferSpec};
use crate::{RIME_XLA_ABI_VERSION, XlaError};

/// Binary magic header for encoded Stage 4 recurrence step/backward/conv1d plans (`"RXR4"`).
pub const MAGIC_STAGE4_RECURRENCE_PLAN: &[u8; 4] = b"RXR4";

pub use crate::schema::{
    COMPOSITE_DEPTHWISE_CONV1D_BWD, COMPOSITE_DEPTHWISE_CONV1D_FWD, COMPOSITE_RECURRENCE_BWD,
    COMPOSITE_RECURRENCE_CHUNK_BWD_DQ_DH, COMPOSITE_RECURRENCE_CHUNK_BWD_WY_KEY, COMPOSITE_RECURRENCE_CHUNK_H,
    COMPOSITE_RECURRENCE_CHUNK_O, COMPOSITE_RECURRENCE_CHUNK_WU, COMPOSITE_RECURRENCE_CHUNK_WU_BWD,
    COMPOSITE_RECURRENCE_STEP, COMPOSITE_RECURRENCE_STEP_POOL, COMPOSITE_RECURRENCE_STEP_STAGED,
    COMPOSITE_SHORT_CONV_RING_STEP,
};

/// Returns whether `composite_name` belongs to the Stage 4 recurrence step/backward/conv1d family.
pub fn is_stage4_recurrence_composite(composite_name: &str) -> bool {
    crate::schema::schema_for(composite_name)
        .is_some_and(|s| s.family == crate::schema::CompositeFamily::RecurrenceStep)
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
    RecurrentStepStaged,
    /// The delta rule's chunked WY form (`rime.recurrence_chunk_wu`).
    ChunkFwdWu,
    /// The delta rule's chunked states with `V_new` (`rime.recurrence_chunk_h`).
    ChunkFwdH,
    /// The delta rule's chunked output (`rime.recurrence_chunk_o`).
    ChunkFwdO,
    /// The chunked WY form's backward (`rime.recurrence_chunk_wu_bwd`).
    ChunkWuBwd,
    /// Fused decode short-conv ring step (`rime.short_conv_ring_step`).
    ShortConvRingStep,
}

impl Stage4RecurrenceKind {
    const fn to_kernel_kind(self) -> RecurrenceKernelKind {
        match self {
            Self::RecurrentStep => RecurrenceKernelKind::RecurrentStep,
            Self::RecurrentBackward => RecurrenceKernelKind::RecurrentBackward,
            Self::DepthwiseConv1dFwd | Self::ShortConvRingStep => RecurrenceKernelKind::DepthwiseConv1dFwd,
            Self::DepthwiseConv1dBwd => RecurrenceKernelKind::DepthwiseConv1dBwd,
            Self::RecurrentStepPool => RecurrenceKernelKind::RecurrentStepPool,
            Self::ChunkBwdDqDh => RecurrenceKernelKind::ChunkBwdDqDh,
            Self::ChunkBwdWyKey => RecurrenceKernelKind::ChunkBwdWyKey,
            Self::RecurrentStepStaged => RecurrenceKernelKind::RecurrentStepStaged,
            Self::ChunkFwdWu | Self::ChunkWuBwd => RecurrenceKernelKind::ChunkIntra,
            Self::ChunkFwdH => RecurrenceKernelKind::ChunkState,
            Self::ChunkFwdO => RecurrenceKernelKind::ChunkOutput,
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
            Self::RecurrentStepStaged => COMPOSITE_RECURRENCE_STEP_STAGED,
            Self::ChunkFwdWu => COMPOSITE_RECURRENCE_CHUNK_WU,
            Self::ChunkFwdH => COMPOSITE_RECURRENCE_CHUNK_H,
            Self::ChunkFwdO => COMPOSITE_RECURRENCE_CHUNK_O,
            Self::ChunkWuBwd => COMPOSITE_RECURRENCE_CHUNK_WU_BWD,
            Self::ShortConvRingStep => COMPOSITE_SHORT_CONV_RING_STEP,
        }
    }

    /// Whether it is a chunked stage, whose plan carries the requested chunk size and value block and states its
    /// keys' heads (`Stage4RecurrencePlan::key_heads`): each reads the layer's `[B, T, H, D]` operands and grouped
    /// keys in place.
    const fn chunked(self) -> bool {
        matches!(
            self,
            Self::ChunkBwdDqDh | Self::ChunkBwdWyKey | Self::ChunkFwdWu | Self::ChunkFwdH | Self::ChunkFwdO
                | Self::ChunkWuBwd
        )
    }
}

wire_enum!(Stage4RecurrenceKind, "Stage4RecurrenceKind" => {
    0 => Stage4RecurrenceKind::RecurrentStep,
    1 => Stage4RecurrenceKind::RecurrentBackward,
    2 => Stage4RecurrenceKind::DepthwiseConv1dFwd,
    3 => Stage4RecurrenceKind::DepthwiseConv1dBwd,
    4 => Stage4RecurrenceKind::RecurrentStepPool,
    5 => Stage4RecurrenceKind::ChunkBwdDqDh,
    6 => Stage4RecurrenceKind::ChunkBwdWyKey,
    7 => Stage4RecurrenceKind::RecurrentStepStaged,
    8 => Stage4RecurrenceKind::ChunkFwdWu,
    9 => Stage4RecurrenceKind::ChunkFwdH,
    10 => Stage4RecurrenceKind::ChunkFwdO,
    11 => Stage4RecurrenceKind::ChunkWuBwd,
    12 => Stage4RecurrenceKind::ShortConvRingStep,
});

/// Extra fields carried exclusively by `Stage4RecurrenceKind::ShortConvRingStep`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RingStepExtra {
    pub slots: u32,
    pub dynamic_heads: u32,
    pub has_places: bool,
    pub has_valid: bool,
    pub scale_bits: u32,
    pub taps_dtype: ReductionIoDType,
    pub own_dtype: ReductionIoDType,
}

/// Extra fields carried exclusively by `Stage4RecurrenceKind::RecurrentStepStaged`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StagedStepExtra {
    pub state_dtype: ReductionIoDType,
    pub hist_dtype: ReductionIoDType,
    pub taps_dtype: ReductionIoDType,
    pub cbias_dtype: ReductionIoDType,
    pub out_weight_dtype: ReductionIoDType,
    pub key_heads: u32,
    pub conv_order: ConvChannelOrder,
    pub has_active: bool,
    pub qk_l2norm: bool,
    pub q_scale_bits: u32,
    pub has_gated_rmsnorm: bool,
    pub gate_first: bool,
    pub norm_eps_bits: u32,
    pub norm_round_in: bool,
    pub stochastic_bf16_state: bool,
    /// The state and history written once, after the last token (`RecurrenceStagedStepSpec::last_only`).
    pub last_only: bool,
    /// The output written and normed (`RecurrenceStagedStepSpec::has_output`); a fold's writes none.
    pub has_output: bool,
    /// The output's dtype (`RecurrenceStagedStepSpec::out_dtype`), the plan's `io_dtype` where it writes none.
    pub out_dtype: ReductionIoDType,
    /// A write gate read without the delta rule (`RecurrenceStagedStepSpec::has_write_gate`).
    pub has_write_gate: bool,
    pub readout: StagedReadout,
    /// The own write's weight read (`RecurrenceStagedStepSpec::has_own`).
    pub has_own: bool,
    pub gate_activation: GateActivation,
    pub norm_rounded: bool,
    /// Where the decay and the write gate come from (`RecurrenceStagedStepSpec::gates`).
    pub gates: StepGates,
}

impl StagedStepExtra {
    /// The trailer byte of the options past the flags byte (`encode`'s, zero where every one is its default):
    /// bit 0 the write gate, bit 1 the own weight, bit 2 a sigmoid gate, bit 3 the rounded norm, bits 4-5 the
    /// readout, bit 6 a gates trailer (`encode_gates`) after the output's dtype.
    fn options(&self) -> u8 {
        let readout = match self.readout {
            StagedReadout::After => 0u8,
            StagedReadout::Before => 1,
            StagedReadout::Apart => 2,
        };
        u8::from(self.has_write_gate)
            | (u8::from(self.has_own) << 1)
            | (u8::from(self.gate_activation == GateActivation::Sigmoid) << 2)
            | (u8::from(self.norm_rounded) << 3)
            | (readout << 4)
            | (u8::from(self.gates != StepGates::Given) << 6)
    }

    /// The gates trailer: its form (1 a law, 2 rated) and a law's flags (bit 0 a bound, bit 1 a lower limit, bit 2
    /// its step the write gate, bit 3 an upper limit), its pre-activations' dtype and those bits in turn.
    fn encode_gates(&self, out: &mut Vec<u8>) {
        match self.gates {
            StepGates::Given => {}
            StepGates::Rated => out.push(2),
            StepGates::Law(law) => {
                out.push(1);
                out.push(
                    u8::from(law.bound_bits.is_some())
                        | (u8::from(law.lower_bits.is_some()) << 1)
                        | (u8::from(law.write_step) << 2)
                        | (u8::from(law.upper_bits.is_some()) << 3),
                );
                out.push(io_dtype_to_u8(law.dtype));
                for bits in [law.bound_bits, law.lower_bits, law.upper_bits].into_iter().flatten() {
                    out.extend_from_slice(&bits.to_le_bytes());
                }
            }
        }
    }

    fn decode_gates(cur: &mut PlanCursor<'_>) -> Result<StepGates, XlaError> {
        match cur.read_u8()? {
            2 => Ok(StepGates::Rated),
            1 => {
                let flags = cur.read_u8()?;
                if flags & !15 != 0 {
                    return Err(XlaError::Wire(format!("unknown RecurrentStepStaged gate-law flags {flags:#x}")));
                }
                let dtype = io_dtype_from_u8(cur.read_u8()?)?;
                let mut read = |bit: u8| -> Result<Option<u32>, XlaError> {
                    if flags & bit != 0 { cur.read_u32().map(Some) } else { Ok(None) }
                };
                let (bound_bits, lower_bits, upper_bits) = (read(1)?, read(2)?, read(8)?);
                Ok(StepGates::Law(GateLaw { bound_bits, lower_bits, upper_bits, write_step: flags & 4 != 0, dtype }))
            }
            other => Err(XlaError::Wire(format!("unknown RecurrentStepStaged gates form {other}"))),
        }
    }
}

wire_enum!(ConvChannelOrder, "ConvChannelOrder" => {
    0 => ConvChannelOrder::Qkv,
    1 => ConvChannelOrder::Vqk,
    2 => ConvChannelOrder::Kqv,
    3 => ConvChannelOrder::Qvk,
    4 => ConvChannelOrder::Kvq,
    5 => ConvChannelOrder::Vkq,
});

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
    pub has_active: bool,
    pub has_state_in: bool,
    pub has_state_out: bool,
    pub has_silu: bool,
    pub has_bias: bool,
    pub accurate: bool,
    pub uses_pdl: bool,
    pub requested_chunk_size: u32,
    pub requested_value_block: u32,
    /// A chunked plan's keys' heads, each read by `num_heads / key_heads` value heads; zero, the value heads'.
    pub key_heads: u32,
    /// A chunked plan's packed row table's chunks (its last operand, `S32 [B, NC, 4]`); zero, a row's tokens in
    /// turn (`ChunkRecurrenceBwdSpec::requested_chunks`).
    pub chunks: u32,
    /// Whether a chunked plan's WY launch or its backward reads reads of its own, its operand after the decays
    /// (`has_reads`, `ChunkRecurrenceBwdSpec::reads`).
    pub reads: bool,
    /// A forked chunked plan's table of memories (`slots_given`, `slots_held`, `ChunkRecurrenceBwdSpec::slots`):
    /// the states' walk and its gradient's; none elsewhere.
    pub slots: ChunkSlots,
    /// The linear rule's states launch's write gate (`has_write_gate`, `ChunkRecurrenceBwdSpec::gated`); false
    /// elsewhere.
    pub gated: bool,
    /// The state a chunked plan's queries read (`readout`, `ranks`; `ChunkRecurrenceBwdSpec::readout`): the
    /// output's launch's and its two backward launches'; after the update elsewhere.
    pub readout: ChunkReadout,
    /// Output (`ChunkFwdO` `p_out`, `ChunkBwdDqDh` `p_dv_new`) in fp32 (`ChunkRecurrenceBwdSpec::wide`); false elsewhere.
    pub wide: bool,
    /// The tape of states and adjoints in the tokens' dtype (`ChunkRecurrenceBwdSpec::token_tape`): H's result
    /// and O's operand, the adjoint walk's result and the WY-key backward's operands, as their types say.
    pub token_tape: bool,
    /// The output's extra score result or the reverse state's matching operand.
    pub score_tape: bool,
    /// Pre-scaled keywise tapes (`kg = K * 2^(g_last - g)`, `qg = Q * 2^g_q`) carried between
    /// `ChunkFwdWu`/`ChunkFwdO` and `ChunkFwdH`/`ChunkBwdDqDh`.
    pub prescaled: PrescaledTapes,
    /// Emit only score/query tapes from `ChunkFwdO`, omitting `v_new`, `h_chunks`, `out`, and
    /// both readout contractions (`ChunkRecurrenceBwdSpec::tapes_only`).
    pub tapes_only: bool,
    /// The output launch's weight of each token's own write (`has_own`, its operand after the decays;
    /// `ChunkRecurrenceBwdSpec::own`); false elsewhere.
    pub own: bool,
    /// Emit per-token natural-log step decay gradients directly (`step_decay`, `PerHead`
    /// `ChunkBwdWyKey` and `ChunkWuBwd`); false emits cumulative-exponent gradients.
    pub step_decay: bool,
    /// Keep shared tiles, state/score tapes, and contractions in FP32 while global token I/O
    /// stays in `io_dtype` (`ChunkFwdH`, `ChunkFwdO`, `ChunkBwdDqDh`, `ChunkBwdWyKey`).
    pub whole: bool,
    /// Interpret `p_g` as natural-log per-token decay steps `a_t <= 0` (`PerHead` only), forming
    /// intra-chunk exponents as zero-subtraction sums of steps inside each chunk.
    pub step_exponents: bool,
    /// Scale the unrounded bf16 query with its per-head gate in the state adjoint.
    pub query_scale_bits: u32,
    pub max_smem_bytes: u32,
    pub sm_count: u32,
    pub staged: Option<StagedStepExtra>,
    /// A conv's pieces, masks and norm, None for one plain piece of every channel.
    pub conv: Option<ConvExtra>,
    /// Fused decode short-conv ring step metadata (`ShortConvRingStep`).
    pub ring_step: Option<RingStepExtra>,
}

/// Optional pre-scaled keywise (`PerKeyDim`) tapes carried across chunked recurrence stages.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrescaledTapes {
    pub key: bool,
    pub query: bool,
}

impl PrescaledTapes {
    pub const NONE: Self = Self { key: false, query: false };
}

/// A conv's options past one plain piece of every channel (`DepthwiseConv1dSpec`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConvExtra {
    pub pieces: Vec<ConvPiece>,
    pub has_valid: bool,
    pub has_documents: bool,
    pub norm_eps_bits: u32,
    /// The taps' and bias's dtypes as they are held (`DepthwiseConv1dSpec::taps_dtype`, `bias_dtype`).
    pub taps_dtype: ReductionIoDType,
    pub bias_dtype: ReductionIoDType,
}

impl ConvExtra {
    /// `spec`'s options.
    fn of(spec: &DepthwiseConv1dSpec) -> Self {
        Self {
            pieces: spec.pieces.clone(),
            has_valid: spec.has_valid,
            has_documents: spec.has_documents,
            norm_eps_bits: spec.norm_eps_bits,
            taps_dtype: spec.taps_dtype,
            bias_dtype: spec.bias_dtype,
        }
    }

    /// Whether its taps or bias are held in another dtype than fp32: the plan's options trailer then states both.
    fn typed_params(&self) -> bool {
        self.taps_dtype != ReductionIoDType::F32 || self.bias_dtype != ReductionIoDType::F32
    }
}

/// A conv backward's launches (`rime.depthwise_conv1d_bwd`), planned or emitted: its walk of every operand to `dx`
/// and `dstate_in` (`emit_depthwise_conv1d_bwd_ptx`), then the sum of its programs' tap and bias sums to `dw` and
/// `db` (`emit_depthwise_conv1d_bwd_sums_ptx_with_facts`), through one scratch buffer (`ConvScratch`).
struct ConvBackward<K> {
    walk: K,
    sums: K,
    scratch: ConvScratch,
}

/// A conv backward launch's composite operands and results, its scratch views (buffer, byte offset), and
/// whether it waits on its predecessor (PDL).
struct ConvLaunch {
    operands: Vec<u32>,
    results: Vec<u32>,
    scratch: Vec<(u32, u64)>,
    pdl: bool,
}

/// A conv backward's scratch buffers: its sums, and a streamed walk's slab apart.
fn conv_scratch_buffers(scratch: ConvScratch) -> Vec<ScratchBufferSpec> {
    [scratch.sums_bytes, scratch.slab_bytes]
        .into_iter()
        .filter(|bytes| *bytes != 0)
        .map(|size_bytes| ScratchBufferSpec { size_bytes, align_bytes: 16 })
        .collect()
}

/// That a conv backward's walk reads every operand of the call (`operands`), its `arguments` the call's own:
/// a call of more would leave its last unread.
fn walked_whole(plan: &Stage4RecurrencePlan, arguments: usize, operands: usize) -> Result<(), XlaError> {
    if arguments == operands {
        return Ok(());
    }
    Err(XlaError::Verification(format!(
        "{}: the backward's walk reads {arguments} operands of the call's {operands}",
        plan.composite_name()
    )))
}

impl Stage4RecurrencePlan {
    #[allow(clippy::too_many_arguments)]
    fn from_limits(
        target_sm: TargetSm,
        kind: Stage4RecurrenceKind,
        io_dtype: ReductionIoDType,
        dims: [u32; 5],
        accurate: bool,
        uses_pdl: bool,
        max_smem_bytes: u32,
        sm_count: u32,
    ) -> Self {
        let [batch, seq_len, num_heads, key_dim, value_dim] = dims;
        Self {
            target_sm,
            kind,
            io_dtype,
            decay: DecayKind::None,
            delta_rule: false,
            batch,
            seq_len,
            num_heads,
            key_dim,
            value_dim,
            conv_width: 0,
            has_skip: false,
            has_active: false,
            has_state_in: false,
            has_state_out: false,
            has_silu: false,
            has_bias: false,
            accurate,
            uses_pdl,
            requested_chunk_size: 0,
            requested_value_block: 0,
            key_heads: 0,
            chunks: 0,
            reads: false,
            slots: ChunkSlots::NONE,
            gated: false,
            readout: ChunkReadout::After,
            token_tape: false,
            score_tape: false,
            prescaled: PrescaledTapes::NONE,
            tapes_only: false,
            wide: false,
            own: false,
            step_decay: false,
            whole: false,
            step_exponents: false,
            query_scale_bits: 1.0f32.to_bits(),
            max_smem_bytes,
            sm_count,
            staged: None,
            conv: None,
            ring_step: None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn base(
        target_sm: TargetSm,
        kind: Stage4RecurrenceKind,
        io_dtype: ReductionIoDType,
        dims: [u32; 5],
        accurate: bool,
        uses_pdl: bool,
        target: crate::wire::DeviceTarget,
    ) -> Self {
        Self::from_limits(
            target_sm, kind, io_dtype, dims, accurate, uses_pdl, target.smem_per_block_optin, target.sm_count,
        )
    }
    pub const fn composite_name(&self) -> &'static str {
        self.kind.composite_name()
    }

    pub fn chunk_spec(&self) -> ChunkRecurrenceBwdSpec {
        ChunkRecurrenceBwdSpec {
            target_sm: self.target_sm,
            io_dtype: self.io_dtype,
            requested_key_heads: self.key_heads,
            requested_chunks: self.chunks,
            reads: self.reads,
            slots: self.slots,
            gated: self.gated,
            readout: self.readout,
            wide: self.wide,
            token_tape: self.token_tape,
            score_tape: self.score_tape,
            key_tape: self.prescaled.key,
            query_tape: self.prescaled.query,
            tapes_only: self.tapes_only,
            own: self.own,
            step_decay: self.step_decay,
            step_exponents: self.step_exponents,
            req: self.to_plan_request(),
        }
    }

    fn validate_self(&self) -> Result<(), String> {
        if self.whole
            && (!matches!(
                self.kind,
                Stage4RecurrenceKind::ChunkFwdH
                    | Stage4RecurrenceKind::ChunkFwdO
                    | Stage4RecurrenceKind::ChunkBwdDqDh
                    | Stage4RecurrenceKind::ChunkBwdWyKey
            ) || matches!(self.decay, DecayKind::PerKeyDim)
                || self.token_tape
                || matches!(self.io_dtype, ReductionIoDType::F32))
        {
            return Err(format!("whole fp32 intermediates unsupported for {:?}", self.kind));
        }
        if self.step_exponents
            && (!self.kind.chunked()
                || !matches!(self.decay, DecayKind::PerHead)
                || (matches!(self.kind, Stage4RecurrenceKind::ChunkBwdWyKey | Stage4RecurrenceKind::ChunkWuBwd)
                    && !self.step_decay))
        {
            return Err(format!("step_exponents unsupported for {:?}", self.kind));
        }
        if !self.chunk_spec().options_taken()
            || (self.step_decay && matches!(self.kind, Stage4RecurrenceKind::ChunkFwdWu))
        {
            return Err(format!("invalid chunk operands for {:?}", self.kind));
        }
        if !f32::from_bits(self.query_scale_bits).is_finite() {
            return Err("query scale must be finite".into());
        }
        if self.query_scale_bits != 1.0f32.to_bits()
            && (self.kind != Stage4RecurrenceKind::ChunkBwdDqDh || !self.chunk_spec().split_head_gate())
        {
            return Err("only the per-head bf16 state adjoint reads an unscaled query".into());
        }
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
            Stage4RecurrenceKind::ChunkBwdDqDh | Stage4RecurrenceKind::ChunkBwdWyKey => {
                // The final state's adjoint enters the state carry alone; the entering state's is its output.
                let carries = matches!(self.kind, Stage4RecurrenceKind::ChunkBwdDqDh);
                if self.num_heads == 0
                    || self.key_heads == 0
                    || !self.num_heads.is_multiple_of(self.key_heads)
                    || self.key_dim == 0
                    || self.conv_width != 0
                    || self.has_skip
                    || self.has_state_in
                    || (!carries && self.has_state_out)
                    || self.has_silu
                    || self.has_bias
                {
                    return Err(format!("invalid {:?} plan invariants", self.kind));
                }
            }
            Stage4RecurrenceKind::ChunkFwdWu
            | Stage4RecurrenceKind::ChunkFwdH
            | Stage4RecurrenceKind::ChunkFwdO
            | Stage4RecurrenceKind::ChunkWuBwd => {
                // The linear rule (`delta_rule` false) and its write gate (`gated`) belong to the states and
                // output launches; only `ChunkFwdH` takes external state in/out.
                let states = matches!(self.kind, Stage4RecurrenceKind::ChunkFwdH);
                let allows_linear = states || matches!(self.kind, Stage4RecurrenceKind::ChunkFwdO);
                if self.num_heads == 0
                    || self.key_heads == 0
                    || !self.num_heads.is_multiple_of(self.key_heads)
                    || self.key_dim == 0
                    || (!allows_linear && !self.delta_rule)
                    || self.conv_width != 0
                    || self.has_skip
                    || self.has_silu
                    || self.has_bias
                    || (!states && (self.has_state_in || self.has_state_out))
                {
                    return Err(format!("invalid {:?} plan invariants", self.kind));
                }
            }
            Stage4RecurrenceKind::RecurrentStepStaged => {
                let Some(st) = self.staged else {
                    return Err("RecurrentStepStaged plan missing staged metadata".into());
                };
                if self.num_heads == 0
                    || self.key_dim == 0
                    || st.key_heads == 0
                    || !self.num_heads.is_multiple_of(st.key_heads)
                    || !self.has_state_in
                    || !self.has_state_out
                    || self.conv_width == 1
                    || (self.conv_width == 0 && (self.has_silu || self.has_bias))
                    || (st.has_gated_rmsnorm && !st.has_output)
                    || (!st.has_gated_rmsnorm
                        && (st.gate_activation != GateActivation::Silu || st.norm_rounded))
                    || (!st.has_output && st.out_dtype != self.io_dtype)
                    || (st.has_write_gate && self.delta_rule)
                {
                    return Err("invalid RecurrentStepStaged plan invariants".into());
                }
            }
            Stage4RecurrenceKind::DepthwiseConv1dFwd
            | Stage4RecurrenceKind::DepthwiseConv1dBwd => {
                if let Some(conv) = &self.conv {
                    let total = conv.pieces.iter().try_fold(0u32, |sum, piece| sum.checked_add(piece.width));
                    if total != Some(self.value_dim)
                        || conv == &ConvExtra::of(&DepthwiseConv1dSpec::whole(
                            self.target_sm,
                            self.io_dtype,
                            self.to_plan_request(),
                        ))
                    {
                        return Err("invalid DepthwiseConv1d options".into());
                    }
                }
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
            Stage4RecurrenceKind::ShortConvRingStep => {
                let Some(rs) = self.ring_step else {
                    return Err("ShortConvRingStep plan missing ring_step metadata".into());
                };
                let scale = f32::from_bits(rs.scale_bits);
                if self.conv_width < 2
                    || self.conv_width > 8
                    || rs.slots < self.conv_width
                    || self.value_dim == 0
                    || (rs.dynamic_heads > 0 && !self.value_dim.is_multiple_of(rs.dynamic_heads))
                    || !scale.is_finite()
                    || scale <= 0.0
                {
                    return Err("invalid ShortConvRingStep plan invariants".into());
                }
            }
        }
        Ok(())
    }

    fn to_plan_request(&self) -> RecurrencePlanRequest {
        RecurrencePlanRequest {
            kind: self.kind.to_kernel_kind(),
            dtype: if self.whole {
                rime_ptx::codegen::ir::MmaDType::Tf32
            } else {
                self.io_dtype.to_mma_dtype()
            },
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

    /// The conv's spec (`DepthwiseConv1dSpec`): one plain piece of every channel, or its options'.
    fn conv_spec(&self) -> DepthwiseConv1dSpec {
        let mut spec = DepthwiseConv1dSpec::whole(self.target_sm, self.io_dtype, self.to_plan_request());
        if let Some(conv) = &self.conv {
            spec.pieces.clone_from(&conv.pieces);
            spec.has_valid = conv.has_valid;
            spec.has_documents = conv.has_documents;
            spec.norm_eps_bits = conv.norm_eps_bits;
            spec.taps_dtype = conv.taps_dtype;
            spec.bias_dtype = conv.bias_dtype;
        }
        spec
    }

    /// A conv backward's spec, the target's facts and its launches' scratch (`ConvScratch`).
    fn conv_backward_parts(&self) -> Result<(DepthwiseConv1dSpec, NvidiaTargetFacts, ConvScratch), EmitError<String>> {
        let facts = device_facts(self.target_sm, self.max_smem_bytes, self.sm_count)?;
        let spec = self.conv_spec();
        let planned = |err| emit_reason(EmitError::Plan(err));
        let layout = derive_conv1d_layout(&spec, facts, true).map_err(planned)?;
        let scratch = conv1d_scratch(spec.req, &layout).map_err(planned)?;
        Ok((spec, facts, scratch))
    }

    /// A conv backward's two launches planned, no PTX emitted (`ConvBackward`).
    fn plan_conv_backward(&self) -> Result<ConvBackward<PlannedRecurrenceKernel>, EmitError<String>> {
        let (spec, facts, scratch) = self.conv_backward_parts()?;
        let planned = |err| emit_reason(EmitError::Plan(err));
        let walk = plan_depthwise_conv1d_bwd_with_facts(spec.clone(), facts).map_err(planned)?;
        let sums = plan_depthwise_conv1d_bwd_sums_with_facts(spec, facts).map_err(planned)?;
        Ok(ConvBackward { walk, sums, scratch })
    }

    /// A conv backward's two launches emitted (`ConvBackward`).
    fn emit_conv_backward(&self) -> Result<ConvBackward<GeneratedKernel>, EmitError<String>> {
        let (spec, facts, scratch) = self.conv_backward_parts()?;
        let walk = emit_depthwise_conv1d_bwd_ptx_with_facts(spec.clone(), facts).map_err(emit_reason)?;
        let sums = emit_depthwise_conv1d_bwd_sums_ptx_with_facts(spec, facts).map_err(emit_reason)?;
        Ok(ConvBackward { walk, sums, scratch })
    }

    /// A conv backward's launches in order (`ConvLaunch`): its walk of every operand (`operands` of them, each its
    /// walk's argument) to `dx` (result 0) and `dstate_in` (its last), writing the sums (scratch 0) and a
    /// streamed walk's slab (scratch 1); then its sums of none, reading the sums, to `dw` (result 1) and `db`
    /// (result 2).
    fn conv_backward_bindings(&self, operands: usize, scratch: ConvScratch) -> [ConvLaunch; 2] {
        let mut walked = vec![0];
        if self.has_state_in {
            walked.push(2 + u32::from(self.has_bias));
        }
        let mut summed = vec![1];
        if self.has_bias {
            summed.push(2);
        }
        let mut views = vec![(0, 0)];
        if scratch.slab_bytes != 0 {
            views.push((1, 0));
        }
        [
            ConvLaunch {
                operands: (0..operands as u32).collect(),
                results: walked,
                scratch: views,
                pdl: self.uses_pdl,
            },
            ConvLaunch { operands: Vec::new(), results: summed, scratch: vec![(0, 0)], pdl: false },
        ]
    }

    /// A conv backward's emitted launches (`conv_backward_bindings`) over a call of `operands`.
    fn conv_backward_launches(
        &self,
        operands: usize,
        emitted: ConvBackward<GeneratedKernel>,
    ) -> Result<Vec<Stage4LaunchInput>, XlaError> {
        walked_whole(self, emitted.walk.formal_abi.arg_specs.len(), operands)?;
        let [walk, sums] = self.conv_backward_bindings(operands, emitted.scratch);
        Ok([(emitted.walk, walk), (emitted.sums, sums)]
            .into_iter()
            .map(|(emitted, launch)| Stage4LaunchInput {
                emitted,
                operand_indices: launch.operands,
                result_indices: launch.results,
                scratch_bindings: launch.scratch,
                free_scalars: Vec::new(),
                zeroed_scratch_regions: Vec::new(),
                use_pdl: launch.pdl,
            })
            .collect())
    }

    fn to_spec_and_facts(&self) -> Result<(Stage4RecurrenceSpec, NvidiaTargetFacts), EmitError<String>> {
        let facts = device_facts(self.target_sm, self.max_smem_bytes, self.sm_count)?;
        let req = self.to_plan_request();
        let spec = match self.kind {
            Stage4RecurrenceKind::RecurrentStep => Stage4RecurrenceSpec::Step(RecurrenceStepSpec {
                target_sm: self.target_sm,
                io_dtype: self.io_dtype,
                req,
                has_active: self.has_active,
            }),
            Stage4RecurrenceKind::RecurrentStepPool => {
                Stage4RecurrenceSpec::StepPool(RecurrenceStepSpec {
                    target_sm: self.target_sm,
                    io_dtype: self.io_dtype,
                    req,
                    has_active: false,
                })
            }
            Stage4RecurrenceKind::RecurrentStepStaged => {
                let st = self.staged.ok_or_else(|| {
                    EmitError::Internal("RecurrentStepStaged plan missing staged metadata".into())
                })?;
                Stage4RecurrenceSpec::StepStaged(RecurrenceStagedStepSpec {
                    target_sm: self.target_sm,
                    io_dtype: self.io_dtype,
                    state_dtype: st.state_dtype,
                    hist_dtype: st.hist_dtype,
                    taps_dtype: st.taps_dtype,
                    cbias_dtype: st.cbias_dtype,
                    out_weight_dtype: st.out_weight_dtype,
                    req,
                    key_heads: st.key_heads,
                    conv_order: st.conv_order,
                    has_active: st.has_active,
                    qk_l2norm: st.qk_l2norm,
                    q_scale_bits: st.q_scale_bits,
                    has_gated_rmsnorm: st.has_gated_rmsnorm,
                    gate_first: st.gate_first,
                    norm_eps_bits: st.norm_eps_bits,
                    norm_round_in: st.norm_round_in,
                    stochastic_bf16_state: st.stochastic_bf16_state,
                    last_only: st.last_only,
                    has_output: st.has_output,
                    out_dtype: st.out_dtype,
                    has_write_gate: st.has_write_gate,
                    readout: st.readout,
                    has_own: st.has_own,
                    gate_activation: st.gate_activation,
                    norm_rounded: st.norm_rounded,
                    gates: st.gates,
                })
            }
            Stage4RecurrenceKind::RecurrentBackward => {
                Stage4RecurrenceSpec::Backward(RecurrenceStepSpec {
                    target_sm: self.target_sm,
                    io_dtype: self.io_dtype,
                    req,
                    has_active: false,
                })
            }
            Stage4RecurrenceKind::ChunkBwdDqDh => Stage4RecurrenceSpec::ChunkBwdDqDh(self.chunk_spec()),
            Stage4RecurrenceKind::ChunkBwdWyKey => Stage4RecurrenceSpec::ChunkBwdWyKey(self.chunk_spec()),
            Stage4RecurrenceKind::ChunkFwdWu
            | Stage4RecurrenceKind::ChunkFwdH
            | Stage4RecurrenceKind::ChunkFwdO
            | Stage4RecurrenceKind::ChunkWuBwd => Stage4RecurrenceSpec::ChunkFwd(self.kind, self.chunk_spec()),
            Stage4RecurrenceKind::DepthwiseConv1dFwd => Stage4RecurrenceSpec::Conv1dFwd(self.conv_spec()),
            Stage4RecurrenceKind::ShortConvRingStep => {
                let rs = self.ring_step.ok_or_else(|| {
                    EmitError::Internal("ShortConvRingStep plan missing ring_step metadata".into())
                })?;
                Stage4RecurrenceSpec::ShortConvRing(ShortConvRingStepSpec {
                    target_sm: self.target_sm,
                    io_dtype: self.io_dtype,
                    taps_dtype: rs.taps_dtype,
                    own_dtype: rs.own_dtype,
                    kernel_size: self.conv_width,
                    slots: rs.slots,
                    channels: self.value_dim,
                    dynamic_heads: rs.dynamic_heads,
                    has_places: rs.has_places,
                    has_valid: rs.has_valid,
                    scale_bits: rs.scale_bits,
                    uses_pdl: self.uses_pdl,
                })
            }
            Stage4RecurrenceKind::DepthwiseConv1dBwd => {
                return Err(EmitError::Internal("a conv backward is two launches (`plan_conv_backward`)".into()));
            }
        };
        Ok((spec, facts))
    }

    fn plan_kernel(&self) -> Result<PlannedRecurrenceKernel, EmitError<String>> {
        let (spec, facts) = self.to_spec_and_facts()?;
        let res = match spec {
            Stage4RecurrenceSpec::Step(s) => plan_recurrence_step_with_facts(s, facts),
            Stage4RecurrenceSpec::StepPool(s) => plan_recurrence_step_pool_with_facts(s, facts),
            Stage4RecurrenceSpec::StepStaged(s) => plan_recurrence_step_staged_with_facts(s, facts),
            Stage4RecurrenceSpec::Backward(s) => plan_recurrence_bwd_with_facts(s, facts),
            Stage4RecurrenceSpec::ChunkBwdDqDh(s) => {
                plan_recurrence_chunk_bwd_dq_dh_with_facts(s, facts)
            }
            Stage4RecurrenceSpec::ChunkBwdWyKey(s) => {
                plan_recurrence_chunk_bwd_wy_key_with_facts(s, facts)
            }
            Stage4RecurrenceSpec::ChunkFwd(kind, s) => match kind {
                Stage4RecurrenceKind::ChunkFwdH => plan_recurrence_chunk_fwd_h_with_facts(s, facts),
                Stage4RecurrenceKind::ChunkFwdO => plan_recurrence_chunk_fwd_o_with_facts(s, facts),
                Stage4RecurrenceKind::ChunkWuBwd => plan_recurrence_chunk_wu_bwd_with_facts(s, facts),
                _ => plan_recurrence_chunk_fwd_wu_with_facts(s, facts),
            },
            Stage4RecurrenceSpec::Conv1dFwd(s) => plan_depthwise_conv1d_fwd_with_facts(s, facts),
            Stage4RecurrenceSpec::ShortConvRing(s) => plan_short_conv_ring_step_with_facts(s, facts),
        };
        res.map_err(|reason| EmitError::Plan(format!("{reason:?}")))
    }

    fn emit_kernel(&self) -> Result<GeneratedKernel, EmitError<String>> {
        let (spec, facts) = self.to_spec_and_facts()?;
        let res = match spec {
            Stage4RecurrenceSpec::Step(s) => emit_recurrence_step_ptx_with_facts(s, facts),
            Stage4RecurrenceSpec::StepPool(s) => emit_recurrence_step_pool_ptx_with_facts(s, facts),
            Stage4RecurrenceSpec::StepStaged(s) => {
                emit_recurrence_step_staged_ptx_with_facts(s, facts)
            }
            Stage4RecurrenceSpec::Backward(s) => emit_recurrence_bwd_ptx_with_facts(s, facts),
            Stage4RecurrenceSpec::ChunkBwdDqDh(s) => {
                emit_scaled_query_adjoint(s, facts, f32::from_bits(self.query_scale_bits))
            }
            Stage4RecurrenceSpec::ChunkBwdWyKey(s) => {
                emit_recurrence_chunk_bwd_wy_key_ptx_with_facts(s, facts)
            }
            Stage4RecurrenceSpec::ChunkFwd(kind, s) => match kind {
                Stage4RecurrenceKind::ChunkFwdH => emit_recurrence_chunk_fwd_h_ptx_with_facts(s, facts),
                Stage4RecurrenceKind::ChunkFwdO => emit_recurrence_chunk_fwd_o_ptx_with_facts(s, facts),
                Stage4RecurrenceKind::ChunkWuBwd => emit_recurrence_chunk_wu_bwd_ptx_with_facts(s, facts),
                _ => emit_recurrence_chunk_fwd_wu_ptx_with_facts(s, facts),
            },
            Stage4RecurrenceSpec::Conv1dFwd(s) => emit_depthwise_conv1d_fwd_ptx_with_facts(s, facts),
            Stage4RecurrenceSpec::ShortConvRing(s) => emit_short_conv_ring_step_ptx_with_facts(s, facts),
        };
        res.map_err(emit_reason)
    }

    pub fn encode(&self) -> Result<Vec<u8>, XlaError> {
        self.validate_self().map_err(XlaError::Wire)?;
        let mut out = Vec::with_capacity(72);
        out.extend_from_slice(MAGIC_STAGE4_RECURRENCE_PLAN);
        write_wire(&mut out, &RIME_XLA_ABI_VERSION)?;
        write_wire(&mut out, &self.target_sm)?;
        write_wire(&mut out, &self.kind)?;
        write_wire(&mut out, &self.io_dtype)?;
        write_wire(&mut out, &self.decay)?;
        write_wire(&mut out, &self.delta_rule)?;
        write_wire(&mut out, &self.batch)?;
        write_wire(&mut out, &self.seq_len)?;
        write_wire(&mut out, &self.num_heads)?;
        write_wire(&mut out, &self.key_dim)?;
        write_wire(&mut out, &self.value_dim)?;
        write_wire(&mut out, &self.conv_width)?;
        write_wire(&mut out, &self.has_skip)?;
        write_wire(&mut out, &self.has_state_in)?;
        write_wire(&mut out, &self.has_state_out)?;
        write_wire(&mut out, &self.has_silu)?;
        write_wire(&mut out, &self.has_bias)?;
        write_wire(&mut out, &self.accurate)?;
        write_wire(&mut out, &self.uses_pdl)?;
        write_wire(&mut out, &self.max_smem_bytes)?;
        write_wire(&mut out, &self.sm_count)?;
        if matches!(self.kind, Stage4RecurrenceKind::RecurrentStep) {
            // Preserve ABI v3 wire compatibility for unmasked `RecurrentStep` plans (absent trailer
            // means `has_active = false`); append `1u8` only when `has_active = true`.
            if self.has_active {
                out.push(1u8);
            }
        } else if self.kind.chunked() {
            write_wire(&mut out, &self.requested_chunk_size)?;
            write_wire(&mut out, &self.requested_value_block)?;
            write_wire(&mut out, &self.key_heads)?;
            write_wire(&mut out, &self.chunks)?;
            write_wire(&mut out, &self.reads)?;
            write_wire(&mut out, &self.slots.given)?;
            write_wire(&mut out, &self.slots.held)?;
            write_wire(&mut out, &self.slots.entries)?;
            out.push(pack_flags_u8(&[
                self.gated, self.slots.independent, self.slots.turns > 0, self.token_tape, self.score_tape,
                self.prescaled.key, self.prescaled.query, self.step_decay,
            ]));
            if self.slots.turns > 0 {
                write_wire(&mut out, &self.slots.turns)?;
            }
            let (form, ranks) = match self.readout {
                ChunkReadout::After => (0u8, 1u32),
                ChunkReadout::Before => (1, 1),
                ChunkReadout::Apart { ranks } => (2, ranks),
            };
            out.push(form);
            write_wire(&mut out, &ranks)?;
            write_wire(&mut out, &self.wide)?;
            write_wire(&mut out, &self.own)?;
            let extra = u8::from(self.whole)
                | (u8::from(self.step_exponents) << 1)
                | (u8::from(self.tapes_only) << 2);
            if extra != 0 {
                out.push(extra);
            }
            if self.query_scale_bits != 1.0f32.to_bits() {
                write_wire(&mut out, &self.query_scale_bits)?;
            }
        } else if matches!(self.kind, Stage4RecurrenceKind::RecurrentStepStaged) {
            let st = self.staged.ok_or_else(|| {
                XlaError::Wire("RecurrentStepStaged missing staged metadata".into())
            })?;
            write_wire(&mut out, &st.state_dtype)?;
            write_wire(&mut out, &st.hist_dtype)?;
            write_wire(&mut out, &st.taps_dtype)?;
            write_wire(&mut out, &st.cbias_dtype)?;
            write_wire(&mut out, &st.out_weight_dtype)?;
            write_wire(&mut out, &st.key_heads)?;
            write_wire(&mut out, &st.conv_order)?;
            out.push(pack_flags_u8(&[
                st.has_active,
                st.qk_l2norm,
                st.has_gated_rmsnorm,
                st.gate_first,
                st.norm_round_in,
                st.stochastic_bf16_state,
                st.last_only,
                !st.has_output,
            ]));
            write_wire(&mut out, &st.q_scale_bits)?;
            write_wire(&mut out, &st.norm_eps_bits)?;
            // The options past the flags byte, a trailer of their own where any is not its default (a plan
            // of none ends as one before them did).
            if st.options() != 0 || st.out_dtype != self.io_dtype {
                out.push(st.options());
                write_wire(&mut out, &st.out_dtype)?;
                st.encode_gates(&mut out);
            }
        } else if matches!(self.kind, Stage4RecurrenceKind::ShortConvRingStep) {
            let rs = self.ring_step.ok_or_else(|| {
                XlaError::Wire("ShortConvRingStep missing ring_step metadata".into())
            })?;
            write_wire(&mut out, &rs.slots)?;
            write_wire(&mut out, &rs.dynamic_heads)?;
            out.push(pack_flags_u8(&[rs.has_places, rs.has_valid]));
            write_wire(&mut out, &rs.scale_bits)?;
            write_wire(&mut out, &rs.taps_dtype)?;
            write_wire(&mut out, &rs.own_dtype)?;
        } else if let Some(conv) = &self.conv {
            // A conv's options, a trailer where it has any (a plain conv's plan ends as before): its taps' and
            // bias's dtypes after its eps where either is not fp32 (bit 2).
            out.push(pack_flags_u8(&[conv.has_valid, conv.has_documents, conv.typed_params()]));
            write_wire(&mut out, &conv.norm_eps_bits)?;
            if conv.typed_params() {
                write_wire(&mut out, &conv.taps_dtype)?;
                write_wire(&mut out, &conv.bias_dtype)?;
            }
            let count = u32::try_from(conv.pieces.len())
                .map_err(|_| XlaError::Wire("DepthwiseConv1d piece count exceeds u32".into()))?;
            write_wire(&mut out, &count)?;
            for piece in &conv.pieces {
                write_wire(&mut out, &piece.width)?;
                write_wire(&mut out, &piece.head)?;
                write_wire(&mut out, &piece.out_dtype)?;
            }
        }
        Ok(out)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, XlaError> {
        let mut cur = PlanCursor::new(bytes, MAGIC_STAGE4_RECURRENCE_PLAN, "Stage4RecurrencePlan")?;
        let target_sm: TargetSm = cur.read_wire()?;
        let kind: Stage4RecurrenceKind = cur.read_wire()?;
        let io_dtype: ReductionIoDType = cur.read_wire()?;
        let decay: DecayKind = cur.read_wire()?;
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
        let mut plan = Self {
            decay,
            delta_rule,
            conv_width,
            has_skip,
            has_state_in,
            has_state_out,
            has_silu,
            has_bias,
            ..Self::from_limits(
                target_sm, kind, io_dtype, [batch, seq_len, num_heads, key_dim, value_dim],
                accurate, uses_pdl, max_smem_bytes, sm_count,
            )
        };
        if matches!(kind, Stage4RecurrenceKind::RecurrentStep) {
            if cur.remaining() > 0 {
                if !cur.read_bool()? {
                    return Err(XlaError::Wire(
                        "non-canonical false has_active trailer in RecurrentStep RXR4 plan".into(),
                    ));
                }
                plan.has_active = true;
            }
        } else if kind.chunked() {
            plan.requested_chunk_size = cur.read_u32()?;
            plan.requested_value_block = cur.read_u32()?;
            plan.key_heads = cur.read_u32()?;
            plan.chunks = cur.read_u32()?;
            plan.reads = cur.read_bool()?;
            let (given, held, entries) = (cur.read_u32()?, cur.read_u32()?, cur.read_u32()?);
            let flags = cur.read_flags_u8(8, "chunk state")?;
            let turns = if flags & 4 == 0 {
                0
            } else {
                match cur.read_u32()? {
                    0 => return Err(XlaError::Wire("empty slot rotation in a chunked plan".into())),
                    pairs => pairs,
                }
            };
            plan.slots = ChunkSlots { given, held, entries, turns, independent: flags & 2 != 0 };
            plan.gated = flags & 1 != 0;
            plan.token_tape = flags & 8 != 0;
            plan.score_tape = flags & 16 != 0;
            plan.prescaled = PrescaledTapes { key: flags & 32 != 0, query: flags & 64 != 0 };
            plan.step_decay = flags & 128 != 0;
            let (form, ranks) = (cur.read_u8()?, cur.read_u32()?);
            plan.readout = match form {
                0 => {
                    if ranks != 1 {
                        return Err(XlaError::Wire(format!(
                            "non-canonical chunk readout After ranks {ranks} (expected 1)"
                        )));
                    }
                    ChunkReadout::After
                }
                1 => {
                    if ranks != 1 {
                        return Err(XlaError::Wire(format!(
                            "non-canonical chunk readout Before ranks {ranks} (expected 1)"
                        )));
                    }
                    ChunkReadout::Before
                }
                2 => ChunkReadout::Apart { ranks },
                _ => return Err(XlaError::Wire(format!("unknown chunk readout {form}"))),
            };
            plan.wide = cur.read_bool()?;
            plan.own = cur.read_bool()?;
            let read_extra = |cur: &mut PlanCursor<'_>, plan: &mut Self| -> Result<(), XlaError> {
                let extra = cur.read_flags_u8(3, "chunk extra")?;
                if extra == 0 {
                    return Err(XlaError::Wire("non-canonical zero chunk extra trailer in RXR4 plan".into()));
                }
                plan.whole = extra & 1 != 0;
                plan.step_exponents = extra & 2 != 0;
                plan.tapes_only = extra & 4 != 0;
                Ok(())
            };
            let read_qscale = |cur: &mut PlanCursor<'_>, plan: &mut Self| -> Result<(), XlaError> {
                let scale = f32::from_bits(cur.read_u32()?);
                if scale == 1.0 {
                    return Err(XlaError::Wire(
                        "non-canonical query scale trailer in ChunkBwdDqDh RXR4 plan".into(),
                    ));
                }
                plan.query_scale_bits = scale.to_bits();
                Ok(())
            };
            match cur.remaining() {
                0 => {}
                1 => read_extra(&mut cur, &mut plan)?,
                4 if kind == Stage4RecurrenceKind::ChunkBwdDqDh => read_qscale(&mut cur, &mut plan)?,
                5 if kind == Stage4RecurrenceKind::ChunkBwdDqDh => {
                    read_extra(&mut cur, &mut plan)?;
                    read_qscale(&mut cur, &mut plan)?;
                }
                rem => {
                    return Err(XlaError::Wire(format!("unexpected {rem}-byte chunked trailer in RXR4 plan")));
                }
            }
        } else if matches!(kind, Stage4RecurrenceKind::RecurrentStepStaged) {
            let state_dtype = cur.read_wire()?;
            let hist_dtype = cur.read_wire()?;
            let taps_dtype = cur.read_wire()?;
            let cbias_dtype = cur.read_wire()?;
            let out_weight_dtype = cur.read_wire()?;
            let key_heads = cur.read_u32()?;
            let conv_order = cur.read_wire()?;
            let flags = cur.read_u8()?;
            let q_scale_bits = cur.read_u32()?;
            let norm_eps_bits = cur.read_u32()?;
            let (options, out_dtype) = if cur.remaining() > 0 {
                let options = cur.read_flags_u8(7, "RecurrentStepStaged option")?;
                let out_dtype: ReductionIoDType = cur.read_wire()?;
                if options == 0 && out_dtype == io_dtype {
                    return Err(XlaError::Wire(
                        "non-canonical default options trailer in RecurrentStepStaged plan".into(),
                    ));
                }
                (options, out_dtype)
            } else {
                (0, io_dtype)
            };
            let gates = if options & 0x40 != 0 { StagedStepExtra::decode_gates(&mut cur)? } else { StepGates::Given };
            let readout = match (options >> 4) & 3 {
                0 => StagedReadout::After,
                1 => StagedReadout::Before,
                2 => StagedReadout::Apart,
                other => {
                    return Err(XlaError::Wire(format!("unknown RecurrentStepStaged readout {other}")));
                }
            };
            plan.staged = Some(StagedStepExtra {
                state_dtype,
                hist_dtype,
                taps_dtype,
                cbias_dtype,
                out_weight_dtype,
                key_heads,
                conv_order,
                has_active: (flags & 1) != 0,
                qk_l2norm: (flags & 2) != 0,
                q_scale_bits,
                has_gated_rmsnorm: (flags & 4) != 0,
                gate_first: (flags & 8) != 0,
                norm_eps_bits,
                norm_round_in: (flags & 16) != 0,
                stochastic_bf16_state: (flags & 32) != 0,
                last_only: (flags & 64) != 0,
                has_output: (flags & 128) == 0,
                out_dtype,
                has_write_gate: (options & 1) != 0,
                readout,
                has_own: (options & 2) != 0,
                gate_activation: if (options & 4) != 0 {
                    GateActivation::Sigmoid
                } else {
                    GateActivation::Silu
                },
                norm_rounded: (options & 8) != 0,
                gates,
            });
        } else if matches!(kind, Stage4RecurrenceKind::ShortConvRingStep) {
            let slots = cur.read_u32()?;
            let dynamic_heads = cur.read_u32()?;
            let flags = cur.read_flags_u8(2, "ShortConvRingStep option")?;
            let scale_bits = cur.read_u32()?;
            let taps_dtype = cur.read_wire()?;
            let own_dtype = cur.read_wire()?;
            plan.ring_step = Some(RingStepExtra {
                slots,
                dynamic_heads,
                has_places: (flags & 1) != 0,
                has_valid: (flags & 2) != 0,
                scale_bits,
                taps_dtype,
                own_dtype,
            });
        } else if matches!(kind, Stage4RecurrenceKind::DepthwiseConv1dFwd | Stage4RecurrenceKind::DepthwiseConv1dBwd)
            && cur.remaining() > 0
        {
            let flags = cur.read_flags_u8(3, "DepthwiseConv1d option")?;
            let norm_eps_bits = cur.read_u32()?;
            let (taps_dtype, bias_dtype) = if flags & 4 != 0 {
                (cur.read_wire()?, cur.read_wire()?)
            } else {
                (ReductionIoDType::F32, ReductionIoDType::F32)
            };
            let count = cur.read_u32()?;
            // Each piece is nine bytes of the plan's own: a count past them is no plan's.
            if count as usize > cur.remaining() / 9 {
                return Err(XlaError::Wire(format!("DepthwiseConv1d piece count {count} past the plan")));
            }
            let mut pieces = Vec::with_capacity(count as usize);
            for _ in 0..count {
                let width = cur.read_u32()?;
                let head = cur.read_u32()?;
                pieces.push(ConvPiece { width, head, out_dtype: cur.read_wire()? });
            }
            let conv = ConvExtra {
                pieces,
                has_valid: flags & 1 != 0,
                has_documents: flags & 2 != 0,
                norm_eps_bits,
                taps_dtype,
                bias_dtype,
            };
            if flags & 4 != 0 && !conv.typed_params() {
                return Err(XlaError::Wire("non-canonical DepthwiseConv1d parameter dtypes, both fp32".into()));
            }
            plan.conv = Some(conv);
        }
        cur.finish()?;
        plan.validate_self().map_err(XlaError::Wire)?;
        Ok(plan)
    }
}

/// A chunked composite's packed row table (`has_chunks`, its last operand `S32 [B, NC, 4]`, `CHUNK_TABLE_WORDS`): its
/// chunks a row, `NC`; zero without one.
fn chunk_table(req: &RegionPlanRequest, has_chunks: bool, slots: ChunkSlots, states: bool) -> Result<u32, String> {
    if !has_chunks {
        return Ok(0);
    }
    // A forked call's forks table follows it (`ChunkSlots`), and the states' walk's documents' entry writes that.
    let after = usize::from(slots.forked()) + usize::from(slots.turns > 0) + usize::from(states && slots.entries > 0);
    match req.operands.len().checked_sub(1 + after).map(|at| &req.operands[at]) {
        Some(table)
            if table.dtype == Dtype::S32 && table.dims.len() == 3 && table.dims[2] == u64::from(CHUNK_TABLE_WORDS) =>
        {
            positive_u32_dim(table.dims[1], "chunks")
        }
        _ => Err(format!(
            "{}'s chunk table is its last operand, S32 [B, NC, {CHUNK_TABLE_WORDS}], a forked call's forks table \
             after it",
            req.composite_name
        )),
    }
}

/// A chunked plan's readout (`readout`: 'after', 'before', or 'apart' from each group of `ranks` tokens' writes;
/// `ChunkRecurrenceBwdSpec::readout`), after the update where it names none; another form the reason it is none.
fn readout_of(attrs: &mut AttrMap) -> Result<Result<ChunkReadout, String>, XlaError> {
    let form = if attrs.declares("readout") { attrs.take_str("readout")?.unwrap_or("after") } else { "after" };
    let ranks = if attrs.declares("ranks") { attrs.take_u32("ranks", 1)? } else { 1 };
    Ok(match (form, ranks) {
        ("after", 1) => Ok(ChunkReadout::After),
        ("before", 1) => Ok(ChunkReadout::Before),
        ("apart", ranks) => Ok(ChunkReadout::Apart { ranks }),
        (form, ranks) => Err(format!("no chunk readout {form:?} of {ranks} ranks")),
    })
}

/// A forked chunked composite's table of memories (`slots_given`, `slots_held`) and its documents' entry writes
/// (`slots_entries`) where its schema declares them, else none.
fn slots_of(attrs: &mut AttrMap) -> Result<ChunkSlots, XlaError> {
    let independent = attrs.declares("independent") && attrs.take_bool("independent", false)?;
    let mut count = |key: &str| if attrs.declares(key) { attrs.take_u32(key, 0) } else { Ok(0) };
    Ok(ChunkSlots {
        given: count("slots_given")?, held: count("slots_held")?, entries: count("slots_entries")?,
        turns: count("slots_turns")?, independent,
    })
}

/// Whether a chunked launch's tape is in the tokens' dtype, as its type says: the states H returns and O and the
/// WY-key backward read, the adjoints the reverse walk returns and the WY-key backward reads beside them (its formal
/// operands hold the two alike). A query for shapes alone asks for the fp32 tape.
fn token_tape(kind: Stage4RecurrenceKind, req: &RegionPlanRequest) -> bool {
    let tape = match kind {
        Stage4RecurrenceKind::ChunkFwdH | Stage4RecurrenceKind::ChunkBwdDqDh => req.results.first(),
        Stage4RecurrenceKind::ChunkFwdO => req.operands.get(3),
        Stage4RecurrenceKind::ChunkBwdWyKey => req.operands.get(4),
        _ => None,
    };
    tape.is_some_and(|t| t.dtype != Dtype::F32 && t.dtype == req.operands[0].dtype)
}

/// `req`'s plan and whether its caller lets it write a state over its own input (`inplace`, a caller's
/// that donates the state: its kernel's allowed aliases then taken, as an in-place accumulator's are).
fn build_recurrence_plan(
    req: &RegionPlanRequest,
    target_sm: TargetSm,
    results_optional: bool,
) -> Result<Result<(Stage4RecurrencePlan, bool), String>, XlaError> {
    let mut attrs = AttrMap::build(&req.composite_name, &req.attrs)?;
    let kind = match req.composite_name.as_str() {
        COMPOSITE_RECURRENCE_STEP => Stage4RecurrenceKind::RecurrentStep,
        COMPOSITE_RECURRENCE_STEP_POOL => Stage4RecurrenceKind::RecurrentStepPool,
        COMPOSITE_RECURRENCE_STEP_STAGED => Stage4RecurrenceKind::RecurrentStepStaged,
        COMPOSITE_RECURRENCE_BWD => Stage4RecurrenceKind::RecurrentBackward,
        COMPOSITE_RECURRENCE_CHUNK_BWD_DQ_DH => Stage4RecurrenceKind::ChunkBwdDqDh,
        COMPOSITE_RECURRENCE_CHUNK_BWD_WY_KEY => Stage4RecurrenceKind::ChunkBwdWyKey,
        COMPOSITE_RECURRENCE_CHUNK_WU => Stage4RecurrenceKind::ChunkFwdWu,
        COMPOSITE_RECURRENCE_CHUNK_H => Stage4RecurrenceKind::ChunkFwdH,
        COMPOSITE_RECURRENCE_CHUNK_O => Stage4RecurrenceKind::ChunkFwdO,
        COMPOSITE_RECURRENCE_CHUNK_WU_BWD => Stage4RecurrenceKind::ChunkWuBwd,
        COMPOSITE_DEPTHWISE_CONV1D_FWD => Stage4RecurrenceKind::DepthwiseConv1dFwd,
        COMPOSITE_DEPTHWISE_CONV1D_BWD => Stage4RecurrenceKind::DepthwiseConv1dBwd,
        COMPOSITE_SHORT_CONV_RING_STEP => Stage4RecurrenceKind::ShortConvRingStep,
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
    // Only the composites that declare it update their state in place; another's `inplace` is refused, not dropped.
    let inplace = attrs.declares("inplace") && attrs.take_bool("inplace", false)?;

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
            let has_active = if is_pool {
                false
            } else {
                attrs.take_bool("has_active", false)?
            };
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
                decay,
                delta_rule,
                has_skip,
                has_active,
                has_state_in,
                has_state_out,
                ..Stage4RecurrencePlan::base(
                    target_sm, kind, io_dtype, [batch, 1, num_heads, key_dim, value_dim],
                    accurate, uses_pdl, req.target,
                )
            }
        }
        Stage4RecurrenceKind::RecurrentStepStaged => {
            let decay = match parse_recurrence_decay_attr(attrs.take_req_str("decay")?) {
                Ok(d) => d,
                Err(reason) => return Ok(Err(reason)),
            };
            let delta_rule = attrs.take_req_bool("delta_rule")?;
            let conv_width = attrs.take_u32("conv_width", 0)?;
            let has_conv = conv_width >= 2;
            if conv_width == 1 {
                return Ok(Err("rime.recurrence_step_staged conv_width cannot be 1".into()));
            }
            let has_bias = attrs.take_bool("has_bias", false)?;
            let has_silu = attrs.take_bool("has_silu", false)?;
            let has_skip = attrs.take_bool("has_skip", false)?;
            let has_active = attrs.take_bool("has_active", false)?;
            let qk_l2norm = attrs.take_bool("qk_l2norm", false)?;
            let q_scale_bits = attrs.take_f32("q_scale", 1.0)?.to_bits();
            let has_gated_rmsnorm = attrs.take_bool("has_gated_rmsnorm", false)?;
            let gate_first = attrs.take_bool("gate_first", false)?;
            let norm_eps_bits = attrs.take_f32("norm_eps", 1e-6)?.to_bits();
            let norm_round_in = attrs.take_bool("norm_round_in", false)?;
            let stochastic_bf16_state = attrs.take_bool("stochastic_bf16_state", false)?;
            let last_only = attrs.take_bool("last_only", false)?;
            let has_output = attrs.take_bool("has_output", true)?;
            let has_write_gate = attrs.take_bool("has_write_gate", false)?;
            let has_own = attrs.take_bool("has_own", false)?;
            let norm_rounded = attrs.take_bool("norm_rounded", false)?;
            // The decay and write gate: given, rated, or formed in the launch by the gate law from their
            // pre-activations (`gate_bound`, `gate_limit_lo` and `_hi` each where its end is closed, `write_step`),
            // read in the first gate operand's dtype (`StepGates::from_options`, past the state below).
            let gates_form = attrs.take_str("gates")?.unwrap_or("given").to_owned();
            let gate_bound = attrs.take_opt_f32("gate_bound")?;
            let gate_lower = attrs.take_opt_f32("gate_limit_lo")?;
            let gate_upper = attrs.take_opt_f32("gate_limit_hi")?;
            let write_step = attrs.take_bool("write_step", false)?;
            let readout = match StagedReadout::from_str_name(attrs.take_str("readout")?.unwrap_or("after")) {
                Ok(readout) => readout,
                Err(reason) => return Ok(Err(reason)),
            };
            let gate_activation =
                match GateActivation::from_str_name(attrs.take_str("gate_activation")?.unwrap_or("silu")) {
                    Ok(activation) => activation,
                    Err(reason) => return Ok(Err(reason)),
                };
            if has_gated_rmsnorm && !has_output {
                return Err(XlaError::InvalidContract {
                    composite: req.composite_name.clone(),
                    detail: "rime.recurrence_step_staged has_gated_rmsnorm needs has_output".into(),
                });
            }
            let conv_order = match attrs.take_str("conv_order")? {
                Some(s) => match ConvChannelOrder::from_str_name(s) {
                    Ok(o) => o,
                    Err(reason) => return Ok(Err(reason)),
                },
                None => ConvChannelOrder::Vqk,
            };
            let key_heads_attr = attrs.take_u32("key_heads", 0)?;
            if let Err(reason) = attrs.ensure_empty() {
                return Ok(Err(reason));
            }
            let state_idx = if has_conv {
                3usize + usize::from(has_bias)
            } else {
                3usize
            };
            let Some(st_op) = req.operands.get(state_idx) else {
                return Err(XlaError::InvalidContract {
                    composite: req.composite_name.clone(),
                    detail: format!(
                        "rime.recurrence_step_staged missing state_in operand at index {state_idx}"
                    ),
                });
            };
            if st_op.dims.len() != 4 || req.operands[0].dims.len() < 3 {
                return Err(XlaError::InvalidContract {
                    composite: req.composite_name.clone(),
                    detail: "rime.recurrence_step_staged requires rank-4 state_in [B,Hv,Dk,Dv]".into(),
                });
            }
            let Some(state_dtype) = wire_dtype_to_io_dtype(st_op.dtype) else {
                return Ok(Err("unsupported state_in dtype for rime.recurrence_step_staged".into()));
            };
            // A law's pre-activations, the first operand past the state (its decay's, else its write gate's).
            let preact = (gates_form == "law")
                .then(|| req.operands.get(state_idx + 1).and_then(|t| wire_dtype_to_io_dtype(t.dtype)))
                .flatten();
            let gates = match StepGates::from_options(
                &gates_form,
                gate_bound,
                gate_lower,
                gate_upper,
                write_step,
                preact,
                io_dtype,
            ) {
                Ok(gates) => gates,
                Err(reason) => return Ok(Err(format!("rime.recurrence_step_staged: {reason}"))),
            };
            let hist_dtype = if has_conv {
                let Some(hd) = req.operands.get(1).and_then(|t| wire_dtype_to_io_dtype(t.dtype))
                else {
                    return Ok(Err("unsupported held_in dtype for rime.recurrence_step_staged".into()));
                };
                hd
            } else {
                io_dtype
            };
            let parse_weight_dtype = |idx: usize, name: &str| -> Result<ReductionIoDType, String> {
                let Some(dt) = req.operands.get(idx).and_then(|t| wire_dtype_to_io_dtype(t.dtype))
                else {
                    return Err(format!("unsupported {name} dtype for rime.recurrence_step_staged"));
                };
                if dt != io_dtype && !matches!(dt, ReductionIoDType::F32) {
                    return Err(format!(
                        "{name} dtype must match io_dtype or F32 for rime.recurrence_step_staged"
                    ));
                }
                Ok(dt)
            };
            let taps_dtype = if has_conv {
                match parse_weight_dtype(2, "taps") {
                    Ok(dt) => dt,
                    Err(reason) => return Ok(Err(reason)),
                }
            } else {
                io_dtype
            };
            let cbias_dtype = if has_conv && has_bias {
                match parse_weight_dtype(3, "conv_bias") {
                    Ok(dt) => dt,
                    Err(reason) => return Ok(Err(reason)),
                }
            } else {
                io_dtype
            };
            let ow_idx = state_idx
                + 1
                + gates.operands(!matches!(decay, DecayKind::None), delta_rule || has_write_gate)
                + usize::from(has_skip)
                + usize::from(has_own)
                + usize::from(has_active)
                + 1;
            let out_weight_dtype = if has_gated_rmsnorm {
                match parse_weight_dtype(ow_idx, "out_weight") {
                    Ok(dt) => dt,
                    Err(reason) => return Ok(Err(reason)),
                }
            } else {
                io_dtype
            };
            if !has_gated_rmsnorm && (gate_activation != GateActivation::Silu || norm_rounded) {
                return Err(XlaError::InvalidContract {
                    composite: req.composite_name.clone(),
                    detail: "rime.recurrence_step_staged gate_activation and norm_rounded are its gated \
                             norm's"
                        .into(),
                });
            }
            let out_dtype = if has_output {
                if results_optional && req.results.is_empty() {
                    io_dtype
                } else {
                    let Some(dt) = req.results.first().and_then(|t| wire_dtype_to_io_dtype(t.dtype)) else {
                        return Ok(Err("unsupported out dtype for rime.recurrence_step_staged".into()));
                    };
                    dt
                }
            } else {
                io_dtype
            };
            let (Ok(batch), Ok(seq_len), Ok(num_heads), Ok(key_dim), Ok(value_dim)) = (
                positive_u32_dim(req.operands[0].dims[0], "batch"),
                positive_u32_dim(req.operands[0].dims[1], "seq_len"),
                positive_u32_dim(st_op.dims[1], "num_heads"),
                positive_u32_dim(st_op.dims[2], "key_dim"),
                positive_u32_dim(st_op.dims[3], "value_dim"),
            ) else {
                return Ok(Err("rime.recurrence_step_staged dimensions exceed u32 or are zero".into()));
            };
            let key_heads = if has_conv {
                if key_heads_attr == 0 { num_heads } else { key_heads_attr }
            } else if req.operands[0].dims.len() == 4 {
                if let Err(reason) = crate::stage4_families::validate_rank4_key_heads(
                    &req.composite_name,
                    u64::from(key_heads_attr),
                    &req.operands[0].dims,
                ) {
                    return Ok(Err(reason));
                }
                let Ok(hk) = positive_u32_dim(req.operands[0].dims[2], "key_heads") else {
                    return Ok(Err("invalid key_heads dim".into()));
                };
                hk
            } else {
                return Err(XlaError::InvalidContract {
                    composite: req.composite_name.clone(),
                    detail: "rime.recurrence_step_staged without conv requires rank-4 Q [B,S,Hk,Dk]".into(),
                });
            };
            Stage4RecurrencePlan {
                decay,
                delta_rule,
                conv_width,
                has_skip,
                has_state_in: true,
                has_state_out: true,
                has_silu,
                has_bias,
                staged: Some(StagedStepExtra {
                    state_dtype,
                    hist_dtype,
                    taps_dtype,
                    cbias_dtype,
                    out_weight_dtype,
                    key_heads,
                    conv_order,
                    has_active,
                    qk_l2norm,
                    q_scale_bits,
                    has_gated_rmsnorm,
                    gate_first,
                    norm_eps_bits,
                    norm_round_in,
                    stochastic_bf16_state,
                    last_only,
                    has_output,
                    out_dtype,
                    has_write_gate: has_write_gate && !delta_rule,
                    readout,
                    has_own,
                    gate_activation,
                    norm_rounded,
                    gates,
                }),
                ..Stage4RecurrencePlan::base(
                    target_sm, kind, io_dtype, [batch, seq_len, num_heads, key_dim, value_dim],
                    accurate, uses_pdl, req.target,
                )
            }
        }
        Stage4RecurrenceKind::ChunkBwdDqDh | Stage4RecurrenceKind::ChunkBwdWyKey => {
            let is_wy_key = matches!(kind, Stage4RecurrenceKind::ChunkBwdWyKey);
            let score_tape = attrs.declares("score_tape") && attrs.take_bool("score_tape", false)?;
            let key_tape = !is_wy_key && attrs.declares("key_tape") && attrs.take_bool("key_tape", false)?;
            let query_tape = !is_wy_key && attrs.declares("query_tape") && attrs.take_bool("query_tape", false)?;
            let query_scale_bits = if is_wy_key { 1.0 } else { attrs.take_f32("q_scale", 1.0)? }.to_bits();
            let min_ops = if is_wy_key { 6 } else { 3 };
            if req.operands.len() < min_ops || req.operands[0].dims.len() != 4 || req.operands[2].dims.len() != 4 {
                return Err(XlaError::InvalidContract {
                    composite: req.composite_name.clone(),
                    detail: format!(
                        "{} requires at least {min_ops} operands, Q [B, T, Hk, Dk] first and V_new or dO [B, T, Hv, \
                         Dv] third",
                        req.composite_name
                    ),
                });
            }
            let decay = match parse_recurrence_decay_attr(attrs.take_req_str("decay")?) {
                Ok(d) => d,
                Err(reason) => return Ok(Err(reason)),
            };
            let delta_rule = attrs.take_req_bool("delta_rule")?;
            let gated = is_wy_key && attrs.declares("has_write_gate") && attrs.take_bool("has_write_gate", false)?;
            let has_state_out = if is_wy_key {
                false
            } else {
                attrs.take_bool("has_state_out", false)?
            };
            let requested_chunk_size = attrs.take_u32("requested_chunk_size", 0)?;
            let requested_value_block = attrs.take_u32("requested_value_block", 0)?;
            let has_chunks = attrs.take_bool("has_chunks", false)?;
            let slots = slots_of(&mut attrs)?;
            let readout = match readout_of(&mut attrs)? {
                Ok(readout) => readout,
                Err(reason) => return Ok(Err(reason)),
            };
            let wide = !is_wy_key && attrs.declares("wide") && attrs.take_bool("wide", false)?;
            let step_decay = is_wy_key && attrs.declares("step_decay") && attrs.take_bool("step_decay", false)?;
            let whole = attrs.declares("whole")
                && attrs.take_bool("whole", false)?
                && !matches!(io_dtype, ReductionIoDType::F32);
            let step_exponents = attrs.declares("step_exponents") && attrs.take_bool("step_exponents", false)?;
            if let Err(reason) = attrs.ensure_empty() {
                return Ok(Err(reason));
            }
            let chunks = match chunk_table(req, has_chunks, slots, false) {
                Ok(chunks) => chunks,
                Err(reason) => return Ok(Err(reason)),
            };
            let (keys, held) = (&req.operands[0].dims, &req.operands[2].dims);
            let (Ok(batch), Ok(seq_len), Ok(key_heads), Ok(key_dim), Ok(num_heads), Ok(value_dim)) = (
                positive_u32_dim(keys[0], "batch"),
                positive_u32_dim(keys[1], "seq_len"),
                positive_u32_dim(keys[2], "key_heads"),
                positive_u32_dim(keys[3], "key_dim"),
                positive_u32_dim(held[2], "value_heads"),
                positive_u32_dim(held[3], "value_dim"),
            ) else {
                return Ok(Err(format!(
                    "{} dimensions exceed u32 or are zero",
                    req.composite_name
                )));
            };
            Stage4RecurrencePlan {
                decay,
                delta_rule,
                has_state_out,
                requested_chunk_size,
                requested_value_block,
                key_heads,
                chunks,
                slots,
                gated,
                readout,
                wide,
                token_tape: token_tape(kind, req),
                score_tape,
                prescaled: PrescaledTapes { key: key_tape, query: query_tape },
                step_decay,
                whole,
                step_exponents,
                query_scale_bits,
                ..Stage4RecurrencePlan::base(
                    target_sm, kind, io_dtype, [batch, seq_len, num_heads, key_dim, value_dim],
                    accurate, uses_pdl, req.target,
                )
            }
        }
        Stage4RecurrenceKind::ChunkFwdWu
        | Stage4RecurrenceKind::ChunkFwdH
        | Stage4RecurrenceKind::ChunkFwdO
        | Stage4RecurrenceKind::ChunkWuBwd => {
            // The states' launch of the delta rule (its WY form's `W` beside its keys) or the linear rule's (its
            // values as they come, `delta_rule` false); every other chunked launch the delta rule's.
            let delta_rule = !attrs.declares("delta_rule") || attrs.take_bool("delta_rule", true)?;
            let tapes_only = matches!(kind, Stage4RecurrenceKind::ChunkFwdO)
                && attrs.declares("tapes_only")
                && attrs.take_bool("tapes_only", false)?;
            // The operand whose last dimension is the values': `V` (the WY form's and its backward's), `U` (the
            // states', after `W` under the delta rule) or `V_new` (the output's, absent when `tapes_only=true`).
            let values = match kind {
                Stage4RecurrenceKind::ChunkFwdH => 1 + usize::from(delta_rule),
                Stage4RecurrenceKind::ChunkFwdO => 2,
                _ => 1,
            };
            if tapes_only {
                if req.operands.len() < 2 || req.operands[0].dims.len() != 4 || req.operands[1].dims.len() != 4 {
                    return Err(XlaError::InvalidContract {
                        composite: req.composite_name.clone(),
                        detail: format!(
                            "{} with tapes_only=true requires rank-4 [B, T, Hk, Dk] Q and K operands",
                            req.composite_name
                        ),
                    });
                }
            } else if req.operands.len() <= values
                || req.operands[0].dims.len() != 4
                || req.operands[values].dims.len() != 4
            {
                return Err(XlaError::InvalidContract {
                    composite: req.composite_name.clone(),
                    detail: format!(
                        "{} requires rank-4 [B, T, Hk, Dk] operand 0 and [B, T, Hv, Dv] operand {values}",
                        req.composite_name
                    ),
                });
            }
            let decay = match parse_recurrence_decay_attr(attrs.take_req_str("decay")?) {
                Ok(d) => d,
                Err(reason) => return Ok(Err(reason)),
            };
            let has_state_in = attrs.take_bool("has_state_in", false)?;
            let has_state_out = attrs.take_bool("has_state_out", false)?;
            let requested_chunk_size = attrs.take_u32("requested_chunk_size", 0)?;
            let requested_value_block = attrs.take_u32("requested_value_block", 0)?;
            let has_chunks = attrs.take_bool("has_chunks", false)?;
            // The WY launch's and its backward's reads of their own; the states' and outputs' launches read `W`.
            let reads = attrs.declares("has_reads") && attrs.take_bool("has_reads", false)?;
            let slots = slots_of(&mut attrs)?;
            // The linear rule's states launch's write gate, its operand after `U`.
            let gated = attrs.declares("has_write_gate") && attrs.take_bool("has_write_gate", false)?;
            let token_tape = !tapes_only && token_tape(kind, req);
            let score_tape = attrs.declares("score_tape") && attrs.take_bool("score_tape", false)?;
            let key_tape = matches!(kind, Stage4RecurrenceKind::ChunkFwdWu | Stage4RecurrenceKind::ChunkFwdH)
                && attrs.declares("key_tape")
                && attrs.take_bool("key_tape", false)?;
            let query_tape = matches!(kind, Stage4RecurrenceKind::ChunkFwdO)
                && attrs.declares("query_tape")
                && attrs.take_bool("query_tape", false)?;
            // The output launch's output in fp32, its caller reading it wider than the tokens, and its weight of
            // each token's own write, its operand after the decays.
            let wide = attrs.declares("wide") && attrs.take_bool("wide", false)?;
            let own = attrs.declares("has_own") && attrs.take_bool("has_own", false)?;
            let step_decay = matches!(kind, Stage4RecurrenceKind::ChunkWuBwd)
                && attrs.declares("step_decay")
                && attrs.take_bool("step_decay", false)?;
            let whole = matches!(kind, Stage4RecurrenceKind::ChunkFwdH | Stage4RecurrenceKind::ChunkFwdO)
                && attrs.declares("whole")
                && attrs.take_bool("whole", false)?
                && !matches!(io_dtype, ReductionIoDType::F32);
            let step_exponents = attrs.declares("step_exponents") && attrs.take_bool("step_exponents", false)?;
            let readout = match readout_of(&mut attrs)? {
                Ok(readout) => readout,
                Err(reason) => return Ok(Err(reason)),
            };
            if let Err(reason) = attrs.ensure_empty() {
                return Ok(Err(reason));
            }
            let chunks = match chunk_table(req, has_chunks, slots, matches!(kind, Stage4RecurrenceKind::ChunkFwdH)) {
                Ok(chunks) => chunks,
                Err(reason) => return Ok(Err(reason)),
            };
            let keys = &req.operands[0].dims;
            let (hv_dim, dv_dim) = if tapes_only {
                let hv = req
                    .results
                    .first()
                    .and_then(|r| r.dims.get(2).copied())
                    .or_else(|| {
                        (!matches!(decay, DecayKind::None))
                            .then(|| req.operands.get(2).and_then(|g| g.dims.get(2).copied()))
                            .flatten()
                    })
                    .unwrap_or(keys[2]);
                (hv, keys[3])
            } else {
                let held = &req.operands[values].dims;
                (held[2], held[3])
            };
            let (Ok(batch), Ok(seq_len), Ok(key_heads), Ok(key_dim), Ok(num_heads), Ok(value_dim)) = (
                positive_u32_dim(keys[0], "batch"),
                positive_u32_dim(keys[1], "seq_len"),
                positive_u32_dim(keys[2], "key_heads"),
                positive_u32_dim(keys[3], "key_dim"),
                positive_u32_dim(hv_dim, "value_heads"),
                positive_u32_dim(dv_dim, "value_dim"),
            ) else {
                return Ok(Err(format!("{} dimensions exceed u32 or are zero", req.composite_name)));
            };
            Stage4RecurrencePlan {
                decay,
                delta_rule,
                has_state_in,
                has_state_out,
                requested_chunk_size,
                requested_value_block,
                key_heads,
                chunks,
                reads,
                slots,
                gated,
                readout,
                wide,
                token_tape,
                score_tape,
                prescaled: PrescaledTapes { key: key_tape, query: query_tape },
                tapes_only,
                own,
                step_decay,
                whole,
                step_exponents,
                ..Stage4RecurrencePlan::base(
                    target_sm, kind, io_dtype, [batch, seq_len, num_heads, key_dim, value_dim],
                    accurate, uses_pdl, req.target,
                )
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
                decay,
                delta_rule,
                has_skip,
                has_state_in: true,
                has_state_out,
                ..Stage4RecurrencePlan::base(
                    target_sm, kind, io_dtype, [batch, seq_len, num_heads, key_dim, value_dim],
                    accurate, uses_pdl, req.target,
                )
            }
        }
        Stage4RecurrenceKind::DepthwiseConv1dFwd | Stage4RecurrenceKind::DepthwiseConv1dBwd => {
            if req.operands.len() < 2 || req.operands[0].dims.len() != 3 || req.operands[1].dims.len() != 2 {
                return Err(XlaError::InvalidContract {
                    composite: req.composite_name.clone(),
                    detail: format!("{} requires rank-3 x[B,T,C] and rank-2 weight[C,W]", req.composite_name),
                });
            }
            let has_bias = attrs.take_bool("has_bias", false)?;
            let has_silu = attrs.take_bool("has_silu", false)?;
            let has_state_in = attrs.take_bool("has_state_in", false)?;
            let has_state_out = attrs.take_bool("has_state_out", false)?;
            // A conv's pieces are its forward's results before `state_out`, or its backward's output gradients
            // after the taps, each its width and dtype, normalized over `piece_heads` (zero: not; one plain
            // piece of every channel where it names none); `valid` and `documents` its operands last.
            let forward = matches!(kind, Stage4RecurrenceKind::DepthwiseConv1dFwd);
            let has_valid = attrs.take_bool("has_valid", false)?;
            let has_documents = attrs.take_bool("has_documents", false)?;
            let norm_eps_bits = attrs.take_f32("norm_eps", 1e-6)?.to_bits();
            let heads = attrs.take_u32_list("piece_heads")?;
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
            // A forward stating no results (their dims inferred, `results_optional`) is one piece of every channel,
            // normalized over its one `piece_heads` where it names one. Else a conv's pieces are its forward's
            // results before `state_out`, or its backward's output gradients after the taps (every operand between
            // the taps and its options: bias, `state_in`, the `state_out` cotangent, `valid`, `documents`), each
            // its width and dtype, however many it names.
            let pieces = if forward && results_optional && req.results.is_empty() {
                match heads.as_deref() {
                    None => vec![ConvPiece { width: channels, head: 0, out_dtype: io_dtype }],
                    Some(&[head]) => vec![ConvPiece { width: channels, head, out_dtype: io_dtype }],
                    Some(heads) => {
                        return Ok(Err(format!(
                            "rime.depthwise_conv1d_fwd with {} piece_heads requires explicit results",
                            heads.len()
                        )));
                    }
                }
            } else {
                let options = [has_bias, has_state_in, has_state_out, has_valid, has_documents];
                let options = options.into_iter().filter(|on| *on).count();
                let outputs = if forward {
                    req.results.get(..req.results.len().saturating_sub(usize::from(has_state_out)))
                } else {
                    req.operands.len().checked_sub(2 + options).and_then(|count| req.operands.get(2..2 + count))
                };
                let outputs = outputs.unwrap_or_default();
                let heads = heads.unwrap_or_else(|| vec![0; outputs.len()]);
                if outputs.is_empty() || heads.len() != outputs.len() {
                    return Err(XlaError::InvalidContract {
                        composite: req.composite_name.clone(),
                        detail: format!("{} pieces of {} piece_heads", outputs.len(), heads.len()),
                    });
                }
                let mut pieces = Vec::with_capacity(outputs.len());
                for (output, head) in outputs.iter().zip(heads) {
                    let (3, Some(out_dtype)) = (output.dims.len(), wire_dtype_to_io_dtype(output.dtype)) else {
                        return Ok(Err(format!("{} piece {output:?} is no [B, T, width] tensor", req.composite_name)));
                    };
                    let Ok(width) = positive_u32_dim(output.dims[2], "piece width") else {
                        return Ok(Err(format!("{} piece width exceeds u32 or is zero", req.composite_name)));
                    };
                    pieces.push(ConvPiece { width, head, out_dtype });
                }
                pieces
            };
            // The taps and bias as they are held, widened in the launch: the taps the second operand, the bias the
            // first after a backward's output gradients.
            let dtype_at = |at: usize| req.operands.get(at).and_then(|tensor| wire_dtype_to_io_dtype(tensor.dtype));
            let bias_at = 2 + if forward { 0 } else { pieces.len() };
            let (Some(taps_dtype), Some(bias_dtype)) =
                (dtype_at(1), if has_bias { dtype_at(bias_at) } else { Some(ReductionIoDType::F32) })
            else {
                return Ok(Err(format!("{} taps or bias of no float dtype", req.composite_name)));
            };
            let conv = Some(ConvExtra { pieces, has_valid, has_documents, norm_eps_bits, taps_dtype, bias_dtype });
            let mut plan = Stage4RecurrencePlan {
                conv_width,
                has_state_in,
                has_state_out,
                has_silu,
                has_bias,
                conv,
                ..Stage4RecurrencePlan::base(
                    target_sm, kind, io_dtype, [batch, seq_len, 1, 1, channels],
                    accurate, uses_pdl, req.target,
                )
            };
            // A plain conv's options are the plan's without them.
            let whole = ConvExtra::of(&DepthwiseConv1dSpec::whole(target_sm, io_dtype, plan.to_plan_request()));
            if plan.conv.as_ref() == Some(&whole) {
                plan.conv = None;
            }
            plan
        }
        Stage4RecurrenceKind::ShortConvRingStep => {
            if req.operands.len() < 5
                || req.operands[0].dims.len() != 3
                || req.operands[1].dims.len() != 4
                || req.operands[2].dims.len() != 2
                || req.operands[3].dims.len() != 1
                || req.operands[4].dims.len() != 1
            {
                return Err(XlaError::InvalidContract {
                    composite: req.composite_name.clone(),
                    detail: "rime.short_conv_ring_step requires x[B,S,D], ring[L,B,slots,D], taps[D,K], before[B], layer[1]".into(),
                });
            }
            let has_places = attrs.take_bool("has_places", false)?;
            let has_valid = attrs.take_bool("has_valid", false)?;
            let has_own = attrs.take_bool("has_own", false)?;
            let dynamic_heads = attrs.take_u32("dynamic_heads", 0)?;
            let scale = attrs.take_req_f32("scale")?;
            if let Err(reason) = attrs.ensure_empty() {
                return Ok(Err(reason));
            }
            if has_own != (dynamic_heads > 0) {
                return Ok(Err("rime.short_conv_ring_step has_own must match dynamic_heads > 0".into()));
            }
            let expected_ops = 5 + usize::from(has_places) + usize::from(has_valid) + usize::from(has_own);
            if req.operands.len() != expected_ops {
                return Err(XlaError::InvalidContract {
                    composite: req.composite_name.clone(),
                    detail: format!("rime.short_conv_ring_step expected {expected_ops} operands, got {}", req.operands.len()),
                });
            }
            let (Ok(batch), Ok(seq_len), Ok(channels), Ok(slots), Ok(kernel_size)) = (
                positive_u32_dim(req.operands[0].dims[0], "batch"),
                positive_u32_dim(req.operands[0].dims[1], "seq_len"),
                positive_u32_dim(req.operands[0].dims[2], "channels"),
                positive_u32_dim(req.operands[1].dims[2], "slots"),
                positive_u32_dim(req.operands[2].dims[1], "kernel_size"),
            ) else {
                return Ok(Err("rime.short_conv_ring_step dimensions invalid".into()));
            };
            let Some(taps_dtype) = wire_dtype_to_io_dtype(req.operands[2].dtype) else {
                return Ok(Err("rime.short_conv_ring_step unsupported taps dtype".into()));
            };
            let own_idx = 5 + usize::from(has_places) + usize::from(has_valid);
            let own_dtype = if has_own {
                let Some(dt) = req.operands.get(own_idx).and_then(|t| wire_dtype_to_io_dtype(t.dtype)) else {
                    return Ok(Err("rime.short_conv_ring_step unsupported own dtype".into()));
                };
                dt
            } else {
                io_dtype
            };
            Stage4RecurrencePlan {
                conv_width: kernel_size,
                ring_step: Some(RingStepExtra {
                    slots,
                    dynamic_heads,
                    has_places,
                    has_valid,
                    scale_bits: scale.to_bits(),
                    taps_dtype,
                    own_dtype,
                }),
                ..Stage4RecurrencePlan::base(
                    target_sm, kind, io_dtype, [batch, seq_len, 1, 1, channels],
                    accurate, uses_pdl, req.target,
                )
            }
        }
    };
    if let Err(reason) = plan.validate_self() {
        return Ok(Err(reason));
    }
    Ok(Ok((plan, inplace)))
}

enum Stage4RecurrenceSpec {
    Step(RecurrenceStepSpec),
    StepPool(RecurrenceStepSpec),
    StepStaged(RecurrenceStagedStepSpec),
    Backward(RecurrenceStepSpec),
    ChunkBwdDqDh(ChunkRecurrenceBwdSpec),
    ChunkBwdWyKey(ChunkRecurrenceBwdSpec),
    /// A delta rule's chunked forward launch or its WY form's backward, by its kind.
    ChunkFwd(Stage4RecurrenceKind, ChunkRecurrenceBwdSpec),
    Conv1dFwd(DepthwiseConv1dSpec),
    ShortConvRing(ShortConvRingStepSpec),
}

/// Plans one Stage 4 recurrence step, reverse backward, or causal depthwise conv1d composite
/// inside XLA:GPU's HLO pass without emitting PTX or running `audit_protocol`.
pub fn plan_stage4_recurrence_composite(req: &RegionPlanRequest) -> Result<PlanOutcome, XlaError> {
    Ok(plan_stage4_recurrence_composite_detailed(req, false)?.outcome)
}

/// The plan declining `req` where it asks for an in-place accumulator its launches alias no operand for
/// (`output_aliases` empty), the one statement every recurrence launch plan reads; None where it plans on.
fn inplace_declined(req: &RegionPlanRequest, output_aliases: &[OutputAlias], name: &str) -> Option<PlanResult> {
    (req.has_inplace_accumulator && output_aliases.is_empty()).then(|| {
        PlanResult::declined(format!("in-place state aliasing unsupported for {name} with current launch plan"))
    })
}

pub(crate) fn plan_stage4_recurrence_composite_detailed(
    req: &RegionPlanRequest,
    results_optional: bool,
) -> Result<PlanResult, XlaError> {
    let target_sm = match check_plan_target(req) {
        Ok(sm) => sm,
        Err(reason) => return Ok(PlanResult::declined(reason)),
    };
    let (plan, inplace) = match build_recurrence_plan(req, target_sm, results_optional)? {
        Ok(planned) => planned,
        Err(reason) => return Ok(PlanResult::declined(reason)),
    };
    if matches!(plan.kind, Stage4RecurrenceKind::DepthwiseConv1dBwd) {
        let planned = match plan.plan_conv_backward() {
            Ok(planned) => planned,
            Err(EmitError::Plan(reason)) => {
                return Ok(PlanResult::declined(format!(
                    "Stage 4 {} kernel rejected: {reason}",
                    plan.composite_name()
                )));
            }
            Err(internal) => return Err(emission_failure(plan.composite_name(), internal)),
        };
        walked_whole(&plan, planned.walk.formal_abi.arg_specs.len(), req.operands.len())?;
        // Its two launches write fresh gradients, no operand aliased: an in-place request declined as any other
        // kernel's without the alias it asks for (`inplace_declined`).
        if let Some(declined) = inplace_declined(req, &[], plan.composite_name()) {
            return Ok(declined);
        }
        let bindings = plan.conv_backward_bindings(req.operands.len(), planned.scratch);
        let launch_plans: Vec<Stage4LaunchPlan<'_>> = [&planned.walk, &planned.sums]
            .into_iter()
            .zip(&bindings)
            .map(|(kernel, launch)| Stage4LaunchPlan {
                formal_abi: &kernel.formal_abi,
                ptx_version: kernel.isa_plan.ptx_version,
                operand_indices: &launch.operands,
                result_indices: &launch.results,
                scratch_bindings: &launch.scratch,
                free_scalars: &[],
                zeroed_scratch_regions: &[],
            })
            .collect();
        return finalize_stage4_plan_launches(
            req,
            target_sm,
            Vec::new(),
            conv_scratch_buffers(planned.scratch),
            &launch_plans,
            plan.encode()?,
            b"rime.xla.plan.stage4_recurrence.v1",
            plan.composite_name(),
            results_optional,
        );
    }
    let planned = match plan.plan_kernel() {
        Ok(p) => p,
        Err(EmitError::Plan(reason)) => {
            return Ok(PlanResult::declined(format!(
                "Stage 4 {} kernel rejected: {reason}",
                plan.composite_name()
            )));
        }
        Err(internal) => return Err(emission_failure(plan.composite_name(), internal)),
    };
    let mut output_aliases = Vec::new();
    for rule in &planned.formal_abi.allowed_aliases {
        if rule.required || req.has_inplace_accumulator || inplace {
            output_aliases.push(OutputAlias {
                result_index: u32::from(rule.ret_index),
                operand_index: u32::from(rule.arg_index),
            });
        }
    }
    if let Some(declined) = inplace_declined(req, &output_aliases, plan.composite_name()) {
        return Ok(declined);
    }
    let backend_config = plan.encode()?;
    finalize_stage4_plan_abi(
        req,
        target_sm,
        &planned.formal_abi,
        planned.isa_plan.ptx_version,
        output_aliases,
        &[],
        backend_config,
        b"rime.xla.plan.stage4_recurrence.v1",
        plan.composite_name(),
        results_optional,
    )
}

/// Compiles a planned Stage 4 recurrence step/backward/conv1d `"__rime$kernel"` custom call after
/// XLA `LayoutAssignment` and `BufferAssignment`.
pub fn compile_stage4_recurrence_kernel(
    req: &CompileKernelRequest,
) -> Result<CompiledKernel, XlaError> {
    let plan = Stage4RecurrencePlan::decode(&req.backend_config)?;
    let target_sm = check_compile_target(req, plan.target_sm, plan.composite_name())?;
    if matches!(plan.kind, Stage4RecurrenceKind::DepthwiseConv1dBwd) {
        let emitted = plan.emit_conv_backward().map_err(|err| emission_failure(plan.composite_name(), err))?;
        let scratch = conv_scratch_buffers(emitted.scratch);
        let launches = plan.conv_backward_launches(req.operands.len(), emitted)?;
        return finalize_stage4_compile_launches(req, target_sm, scratch, launches, plan.composite_name());
    }
    let emitted = plan
        .emit_kernel()
        .map_err(|err| emission_failure(plan.composite_name(), err))?;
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
        AttrValue, CompiledKernelPayload, DeviceTarget, Dtype, KernelArgBinding, TensorDesc,
    };

    fn b300_target(smem: u32) -> DeviceTarget {
        DeviceTarget { smem_per_block_optin: smem, ..DeviceTarget::B300 }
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
    ) -> crate::wire::KernelLaunchSpec {
        let mut launches = compile_planned_launches(plan_req, plan);
        assert_eq!(launches.len(), 1);
        launches.remove(0)
    }

    fn compile_planned_launches(
        plan_req: &RegionPlanRequest,
        plan: &crate::wire::RegionPlanResponse,
    ) -> Vec<crate::wire::KernelLaunchSpec> {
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
        let resp = compile_kernel(&CompileKernelRequest {
            backend_config: plan.backend_config.clone(),
            target: plan_req.target,
            operands: fin_ops,
            results: fin_rets,
            output_aliases: plan.output_aliases.clone(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .expect("compile_kernel should succeed");
        assert_eq!(resp.scratch_buffers, plan.scratch_buffers);
        resp.launches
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
        assert_eq!(compiled.grid_dims, [8, 4, 1]);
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
        // A span of each row's tokens a program: its rows the grid's first axis.
        assert_eq!((c_fwd_compiled.grid_dims[0], c_fwd_compiled.grid_dims[2]), (2, 1));

        // A gated delta rule's conv: its queries and keys normalized over their 128-channel heads in bf16,
        // its values written in fp32, packed documents and a valid mask; a plain conv's plan has no options.
        assert!(Stage4RecurrencePlan::decode(&c_fwd_plan.backend_config).unwrap().conv.is_none());
        let pieces_req = RegionPlanRequest {
            composite_name: COMPOSITE_DEPTHWISE_CONV1D_FWD.into(),
            composite_version: 1,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[2, 64, 1024]),
                tensor(Dtype::F32, &[1024, 4]),
                tensor(Dtype::S32, &[2, 64]),
                tensor(Dtype::S32, &[2, 64]),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[2, 64, 256]),
                tensor(Dtype::Bf16, &[2, 64, 256]),
                tensor(Dtype::F32, &[2, 64, 512]),
            ],
            attrs: vec![
                ("has_silu".into(), AttrValue::Bool(true)),
                ("has_valid".into(), AttrValue::Bool(true)),
                ("has_documents".into(), AttrValue::Bool(true)),
                ("piece_heads".into(), AttrValue::I64List(vec![128, 128, 0])),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(pieces_plan) = plan_region(&pieces_req).unwrap() else {
            panic!("a conv of pieces must be accepted");
        };
        let pieces_decoded = Stage4RecurrencePlan::decode(&pieces_plan.backend_config).unwrap();
        assert_eq!(pieces_decoded.encode().unwrap(), pieces_plan.backend_config);
        let conv = pieces_decoded.conv.as_ref().unwrap();
        assert_eq!(conv.pieces.iter().map(|piece| (piece.width, piece.head)).collect::<Vec<_>>(),
                   [(256, 128), (256, 128), (512, 0)]);
        assert!(conv.has_valid && conv.has_documents);
        let pieces_compiled = compile_planned(&pieces_req, &pieces_plan);
        assert!(pieces_compiled.entry_symbol.starts_with("rime_rec_conv1d_fwd_bf16_"), "{}", pieces_compiled.entry_symbol);
        let mut misheaded = pieces_req.clone();
        misheaded.attrs[3] = ("piece_heads".into(), AttrValue::I64List(vec![128, 0]));
        assert!(matches!(plan_region(&misheaded), Err(XlaError::InvalidContract { .. })));

        // 3. Causal depthwise conv1d backward (W=24 + bias + SiLU + state_in + dstate_out): its walk to `dx` and
        // `dstate_in`, then its sums to `dw` and `db`, through one scratch the plan declares.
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
                tensor(Dtype::Bf16, &[2, 64, 256]),     // dx, the input's dtype
                tensor(Dtype::F32, &[256, 24]),
                tensor(Dtype::F32, &[256]),
                tensor(Dtype::Bf16, &[2, 23, 256]),     // dstate_in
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
        // Its launches alias no operand: an in-place request is declined, as every recurrence kernel's.
        let mut c_bwd_inplace = c_bwd_req.clone();
        c_bwd_inplace.has_inplace_accumulator = true;
        assert!(matches!(plan_region(&c_bwd_inplace).unwrap(), PlanOutcome::Declined(_)));
        assert_eq!(c_bwd_plan.scratch_buffers.len(), 1);
        let c_bwd_launches = compile_planned_launches(&c_bwd_req, &c_bwd_plan);
        assert_eq!(c_bwd_launches.len(), 2);
        let scratch = KernelArgBinding::Scratch { index: 0, byte_offset: 0 };
        assert!(c_bwd_launches[0].arg_bindings.contains(&scratch) && c_bwd_launches[1].arg_bindings.contains(&scratch));
        assert_eq!(c_bwd_launches[0].grid_dims[0], 2, "the walk's rows lie along x");
        assert_eq!(c_bwd_launches[1].grid_dims[1..], [25, 1], "the sums: a channel block's each tap and the bias");
        assert!(c_bwd_launches[1].arg_bindings.ends_with(&[KernelArgBinding::Result(1), KernelArgBinding::Result(2)]));
        // Its taps and bias held in bf16: read widened, their gradients written in bf16, each stated in the plan.
        let mut typed_req = c_bwd_req.clone();
        for at in [1, 3] {
            typed_req.operands[at].dtype = Dtype::Bf16;
        }
        for at in [1, 2] {
            typed_req.results[at].dtype = Dtype::Bf16;
        }
        let PlanOutcome::Accepted(typed_plan) = plan_region(&typed_req).unwrap() else {
            panic!("expected depthwise_conv1d_bwd of bf16 taps accepted");
        };
        let typed = Stage4RecurrencePlan::decode(&typed_plan.backend_config).unwrap();
        let envelope = crate::stage4_bridge::decode_scratch_envelope(&typed_plan.backend_config).unwrap();
        assert_eq!(typed.encode().unwrap(), envelope.map_or(&typed_plan.backend_config[..], |e| e.inner_config));
        let conv = typed.conv.as_ref().unwrap();
        assert_eq!((conv.taps_dtype, conv.bias_dtype), (ReductionIoDType::Bf16, ReductionIoDType::Bf16));
        let typed_launches = compile_planned_launches(&typed_req, &typed_plan);
        assert!(typed_launches[0].entry_symbol.starts_with("rime_rec_conv1d_bwd_bf16_"));
        assert!(typed_launches[1].entry_symbol.starts_with("rime_rec_conv1d_bwd_sums_"));
        assert_ne!(typed_launches[0].entry_symbol, c_bwd_launches[0].entry_symbol);
        assert_ne!(typed_launches[1].entry_symbol, c_bwd_launches[1].entry_symbol);
        let mut mistyped = typed_req.clone();
        mistyped.results[1].dtype = Dtype::F32;
        assert!(!matches!(plan_region(&mistyped), Ok(PlanOutcome::Accepted(_))));

        // Mismatched `facts.target_sm != spec.target_sm` is rejected across all 4 `*_with_facts` entry points.
        let h100_facts = device_facts(TargetSm::Sm90a, 0, 0).unwrap();
        let b300_step_plan = Stage4RecurrencePlan::decode(&bwd_plan.backend_config).unwrap();
        assert!(emit_recurrence_bwd_ptx_with_facts(
            RecurrenceStepSpec {
                target_sm: TargetSm::Sm103a,
                io_dtype: ReductionIoDType::Bf16,
                req: b300_step_plan.to_plan_request(),
                has_active: false,
            },
            h100_facts,
        )
        .is_err());
        let b300_conv_plan = Stage4RecurrencePlan::decode(&c_fwd_plan.backend_config).unwrap();
        assert!(emit_depthwise_conv1d_fwd_ptx_with_facts(
            DepthwiseConv1dSpec::whole(TargetSm::Sm103a, ReductionIoDType::Bf16, b300_conv_plan.to_plan_request()),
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
        assert_eq!(pool_compiled.grid_dims, [4, 4, 1]);
        assert_eq!(
            &pool_compiled.arg_bindings[pool_compiled.arg_bindings.len() - 2..],
            &[KernelArgBinding::ScalarU32(2), KernelArgBinding::ScalarU32(16)]
        );
        let mut bad_pool_alias = pool_req.clone();
        bad_pool_alias.has_inplace_accumulator = true;
        assert!(matches!(plan_region(&bad_pool_alias).unwrap(), PlanOutcome::Declined(_)));

        // 2. ChunkBwdDqDh with `dH_final` aliased into `dH_0` (`ret 1 -> op 5`) + ChunkBwdWyKey, over the layer's
        //    `[B, T, H, D]` operands: two rows of two value heads, the queries and keys one key head's.
        let dqdh_req = RegionPlanRequest {
            composite_name: COMPOSITE_RECURRENCE_CHUNK_BWD_DQ_DH.into(),
            composite_version: 1,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[2, 256, 1, 64]),
                tensor(Dtype::Bf16, &[2, 256, 1, 64]),
                tensor(Dtype::Bf16, &[2, 256, 2, 128]),
                tensor(Dtype::Bf16, &[2, 256, 2, 64]),
                tensor(Dtype::F32, &[2, 256, 2]),
                tensor(Dtype::F32, &[2, 2, 64, 128]),
            ],
            results: vec![
                tensor(Dtype::F32, &[2, 2, 4, 64, 128]),
                tensor(Dtype::F32, &[2, 2, 64, 128]),
                tensor(Dtype::Bf16, &[2, 256, 2, 128]),
            ],
            attrs: vec![
                ("decay".into(), AttrValue::Str("per_head".into())),
                ("delta_rule".into(), AttrValue::Bool(true)),
                ("has_state_out".into(), AttrValue::Bool(true)),
                ("q_scale".into(), AttrValue::F64(0.125)),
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
        let decoded = Stage4RecurrencePlan::decode(&dqdh_plan.backend_config).unwrap();
        assert_eq!(decoded.encode().unwrap(), dqdh_plan.backend_config);
        let dqdh_compiled = compile_planned(&dqdh_req, &dqdh_plan);
        // The grid must cover every value column of each head exactly once,
        // including when the device has room for several CTAs per head.
        let tile = decoded.plan_kernel().unwrap().launch_plan.unwrap();
        let [blocks, heads, depth] = dqdh_compiled.grid_dims;
        assert_eq!([blocks * tile.value_block, heads, depth], [128, 4, 1]);
        assert!(dqdh_compiled.use_pdl);

        // Explicit `requested_value_block = 64` splits Dv=128 into 2 CTAs along grid.x (`[2, 4, 1]`)
        // so adjacent value blocks of one head stay co-resident in L2, and survives RXR4 round-trip.
        let mut dqdh_vb64_req = dqdh_req.clone();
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
        assert_eq!(dqdh_vb64_compiled.grid_dims, [2, 4, 1]);

        let wy_req = RegionPlanRequest {
            composite_name: COMPOSITE_RECURRENCE_CHUNK_BWD_WY_KEY.into(),
            composite_version: 1,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[2, 256, 1, 64]),
                tensor(Dtype::Bf16, &[2, 256, 1, 64]),
                tensor(Dtype::Bf16, &[2, 256, 2, 128]),
                tensor(Dtype::Bf16, &[2, 256, 2, 128]),
                tensor(Dtype::F32, &[2, 2, 4, 64, 128]),
                tensor(Dtype::F32, &[2, 2, 4, 64, 128]),
                tensor(Dtype::Bf16, &[2, 256, 2, 128]),
                tensor(Dtype::F32, &[2, 256, 2]),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[2, 256, 2, 64]),
                tensor(Dtype::Bf16, &[2, 256, 2, 64]),
                tensor(Dtype::Bf16, &[2, 256, 2, 64]),
                tensor(Dtype::F32, &[2, 256, 2]),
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

        // Direct step-decay gradient (`step_decay=true`): accepted on PerHead WyKey & WuBwd with
        // lossless RXR4 round-trip and distinct symbol, declined on PerKeyDim and ChunkFwdWu.
        let mut wy_sd_req = wy_req.clone();
        wy_sd_req.attrs.push(("step_decay".into(), AttrValue::Bool(true)));
        let PlanOutcome::Accepted(wy_sd_plan) = plan_region(&wy_sd_req).unwrap() else {
            panic!("expected recurrence_chunk_bwd_wy_key step_decay=true accepted");
        };
        let wy_sd_dec = Stage4RecurrencePlan::decode(&wy_sd_plan.backend_config).unwrap();
        assert!(wy_sd_dec.step_decay);
        assert_eq!(wy_sd_dec.encode().unwrap(), wy_sd_plan.backend_config);
        let wy_sd_sym = compile_planned(&wy_sd_req, &wy_sd_plan).entry_symbol;
        assert_ne!(wy_sd_sym, wy_compiled.entry_symbol);

        let mut wy_sd_pkd = wy_sd_req.clone();
        wy_sd_pkd.operands[7] = tensor(Dtype::F32, &[2, 256, 2, 64]);
        wy_sd_pkd.results[3] = tensor(Dtype::F32, &[2, 256, 2, 64]);
        wy_sd_pkd.attrs[0] = ("decay".into(), AttrValue::Str("per_key_dim".into()));
        assert!(matches!(plan_region(&wy_sd_pkd).unwrap(), PlanOutcome::Declined(_)));

        let wub_sd_req = RegionPlanRequest {
            composite_name: COMPOSITE_RECURRENCE_CHUNK_WU_BWD.into(),
            composite_version: 1,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[2, 256, 1, 64]),
                tensor(Dtype::Bf16, &[2, 256, 2, 64]),
                tensor(Dtype::F32, &[2, 256, 2]),
                tensor(Dtype::F32, &[2, 256, 2]),
                tensor(Dtype::Bf16, &[2, 256, 2, 64]),
                tensor(Dtype::Bf16, &[2, 256, 2, 64]),
                tensor(Dtype::Bf16, &[2, 256, 2, 64]),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[2, 256, 2, 64]),
                tensor(Dtype::Bf16, &[2, 256, 2, 64]),
                tensor(Dtype::F32, &[2, 256, 2]),
                tensor(Dtype::F32, &[2, 256, 2]),
            ],
            attrs: vec![
                ("decay".into(), AttrValue::Str("per_head".into())),
                ("step_decay".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(wub_sd_plan) = plan_region(&wub_sd_req).unwrap() else {
            panic!("expected recurrence_chunk_wu_bwd step_decay=true accepted");
        };
        let wub_sd_dec = Stage4RecurrencePlan::decode(&wub_sd_plan.backend_config).unwrap();
        assert!(wub_sd_dec.step_decay);
        assert_eq!(wub_sd_dec.encode().unwrap(), wub_sd_plan.backend_config);
        let wub_sd_sym = compile_planned(&wub_sd_req, &wub_sd_plan).entry_symbol;
        let mut wub_base_req = wub_sd_req.clone();
        wub_base_req.attrs.pop();
        let PlanOutcome::Accepted(wub_base_plan) = plan_region(&wub_base_req).unwrap() else {
            panic!("expected recurrence_chunk_wu_bwd baseline accepted");
        };
        assert_ne!(wub_sd_sym, compile_planned(&wub_base_req, &wub_base_plan).entry_symbol);

        // Each readout the queries read (`ChunkReadout`) on both backward launches, before the update and apart
        // from each group of two tokens' writes: round-tripped and compiled to its own kernel.
        for (form, ranks) in [("before", 1), ("apart", 2)] {
            for (base, base_sym) in [(&dqdh_vb64_req, &dqdh_vb64_compiled.entry_symbol), (&wy_req, &wy_compiled.entry_symbol)] {
                let mut req = base.clone();
                req.attrs.extend([
                    ("readout".into(), AttrValue::Str(form.into())),
                    ("ranks".into(), AttrValue::I64(ranks)),
                ]);
                let PlanOutcome::Accepted(plan) = plan_region(&req).unwrap() else {
                    panic!("{} reading {form} must be accepted", req.composite_name);
                };
                let decoded = Stage4RecurrencePlan::decode(&plan.backend_config).unwrap();
                assert_eq!(decoded.encode().unwrap(), plan.backend_config);
                let symbol = compile_planned(&req, &plan).entry_symbol;
                assert_ne!(&symbol, base_sym, "{symbol}");
            }
        }

        // Both phases over 101 tokens, a chunk of 64 and a tail of 37: two chunks of states and of their
        // adjoints, planned and compiled through the ABI (row 19716).
        let tailed = |tensors: &[TensorDesc]| -> Vec<TensorDesc> {
            tensors
                .iter()
                .map(|each| {
                    let dims = match each.dims.as_slice() {
                        [b, 256, rest @ ..] => [&[*b, 101][..], rest].concat(),
                        [b, h, 4, rest @ ..] => [&[*b, *h, 2][..], rest].concat(),
                        dims => dims.to_vec(),
                    };
                    tensor(each.dtype, &dims)
                })
                .collect()
        };
        let dqdh_tail = RegionPlanRequest {
            operands: tailed(&dqdh_req.operands),
            results: tailed(&dqdh_req.results),
            ..dqdh_req
        };
        let wy_tail = RegionPlanRequest {
            operands: tailed(&wy_req.operands),
            results: tailed(&wy_req.results),
            ..wy_req.clone()
        };
        // Shortening the walk changes the chunk count, not its independent
        // columns. The WY/key grid instead launches each chunk separately.
        for (req, grid) in [(&dqdh_tail, dqdh_compiled.grid_dims), (&wy_tail, [2, 4, 1])] {
            let PlanOutcome::Accepted(plan) = plan_region(req).unwrap() else {
                panic!("expected {} over a tail accepted", req.composite_name);
            };
            assert_eq!(compile_planned(req, &plan).grid_dims, grid, "{}", req.composite_name);
        }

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

        // 4. Single-launch multi-token speculative GDN verify (`rime.recurrence_step_staged`).
        let staged_c = 2 * 2 * 128 + 4 * 128;
        let staged_req = RegionPlanRequest {
            composite_name: COMPOSITE_RECURRENCE_STEP_STAGED.into(),
            composite_version: 1,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[2, 4, staged_c]), // token [B, S, C]
                tensor(Dtype::Bf16, &[2, 3, staged_c]), // held_in [B, K-1, C]
                tensor(Dtype::F32, &[staged_c, 4]),     // taps [C, K] (mixed F32 weights)
                tensor(Dtype::F32, &[staged_c]),        // conv_bias [C] (mixed F32 bias)
                tensor(Dtype::Bf16, &[2, 4, 128, 128]), // state_in [B, Hv, Dk, Dv]
                tensor(Dtype::F32, &[2, 4, 4]),         // log_g [B, S, Hv]
                tensor(Dtype::F32, &[2, 4, 4]),         // beta [B, S, Hv]
                tensor(Dtype::S32, &[2, 4]),            // active [B, S]
                tensor(Dtype::Bf16, &[2, 4, 4, 128]),   // z [B, S, Hv, Dv]
                tensor(Dtype::F32, &[128]),             // out_weight [Dv] (mixed F32 norm weight)
            ],
            results: vec![
                tensor(Dtype::Bf16, &[2, 4, 4, 128]),      // out [B, S, Hv, Dv]
                tensor(Dtype::Bf16, &[4, 2, 4, 128, 128]), // state_out [S, B, Hv, Dk, Dv]
                tensor(Dtype::Bf16, &[4, 2, 3, staged_c]), // held_out [S, B, K-1, C]
            ],
            attrs: vec![
                ("decay".into(), AttrValue::Str("per_head".into())),
                ("delta_rule".into(), AttrValue::Bool(true)),
                ("conv_width".into(), AttrValue::I64(4)),
                ("conv_order".into(), AttrValue::Str("vqk".into())),
                ("key_heads".into(), AttrValue::I64(2)),
                ("has_bias".into(), AttrValue::Bool(true)),
                ("has_silu".into(), AttrValue::Bool(true)),
                ("has_active".into(), AttrValue::Bool(true)),
                ("qk_l2norm".into(), AttrValue::Bool(true)),
                ("has_gated_rmsnorm".into(), AttrValue::Bool(true)),
                ("stochastic_bf16_state".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(staged_plan) = plan_region(&staged_req).unwrap() else {
            panic!("rime.recurrence_step_staged must be accepted");
        };
        let decoded_staged = Stage4RecurrencePlan::decode(&staged_plan.backend_config).unwrap();
        assert_eq!(decoded_staged.encode().unwrap(), staged_plan.backend_config);
        let staged_compiled = compile_planned(&staged_req, &staged_plan);
        assert!(staged_compiled.entry_symbol.starts_with("rime_rec_staged_bf16_"));
        assert_eq!(staged_compiled.grid_dims, [8, 1, 1]);

        // The verify's form keeps the last token's state and history alone (`last_only`), and a commit's
        // fold writes no output: each round-trips its flag bits and lowers to its own kernel.
        let mut verify_req = staged_req.clone();
        verify_req.results[1] = tensor(Dtype::Bf16, &[2, 4, 128, 128]); // state_out [B, Hv, Dk, Dv]
        verify_req.results[2] = tensor(Dtype::Bf16, &[2, 3, staged_c]); // held_out [B, K-1, C]
        verify_req.attrs.push(("last_only".into(), AttrValue::Bool(true)));
        let mut fold_req = verify_req.clone();
        fold_req.operands.truncate(8); // no z, no out_weight
        fold_req.results.remove(0);
        fold_req.attrs.retain(|(name, _)| name != "has_gated_rmsnorm");
        fold_req.attrs.push(("has_output".into(), AttrValue::Bool(false)));
        let mut prev_sym = staged_compiled.entry_symbol.clone();
        for (req, label, outputs) in [(&verify_req, "last", true), (&fold_req, "last_so", false)] {
            let PlanOutcome::Accepted(plan) = plan_region(req).unwrap() else {
                panic!("rime.recurrence_step_staged {label} must be accepted");
            };
            let decoded = Stage4RecurrencePlan::decode(&plan.backend_config).unwrap();
            let extra = decoded.staged.unwrap();
            assert!(extra.last_only);
            assert_eq!(extra.has_output, outputs);
            assert_eq!(decoded.encode().unwrap(), plan.backend_config);
            let compiled = compile_planned(req, &plan);
            assert!(compiled.entry_symbol.starts_with("rime_rec_staged_bf16_"), "{}", compiled.entry_symbol);
            assert_ne!(compiled.entry_symbol, prev_sym);
            prev_sym = compiled.entry_symbol.clone();
            // A caller donating its state (`inplace`) has it written over its input (`state_in`, operand 4),
            // the history apart; the same kernel, none aliased without it.
            assert!(plan.output_aliases.is_empty());
            let mut donated = req.clone();
            donated.attrs.push(("inplace".into(), AttrValue::Bool(true)));
            let PlanOutcome::Accepted(aliased) = plan_region(&donated).unwrap() else {
                panic!("rime.recurrence_step_staged {label} in place must be accepted");
            };
            assert_eq!(aliased.output_aliases,
                       vec![OutputAlias { result_index: u32::from(outputs), operand_index: 4 }]);
            assert_eq!(aliased.backend_config, plan.backend_config);
            assert_eq!(compile_planned(&donated, &aliased).entry_symbol, compiled.entry_symbol);
        }
        // Each token's state written apart takes no alias, in place or not.
        let mut each_donated = staged_req.clone();
        each_donated.attrs.push(("inplace".into(), AttrValue::Bool(true)));
        let PlanOutcome::Accepted(each_plan) = plan_region(&each_donated).unwrap() else {
            panic!("rime.recurrence_step_staged in place must be accepted");
        };
        assert!(each_plan.output_aliases.is_empty());
        let mut normed_fold = fold_req.clone();
        normed_fold.attrs.push(("has_gated_rmsnorm".into(), AttrValue::Bool(true)));
        assert!(matches!(plan_region(&normed_fold), Err(XlaError::InvalidContract { .. })));

        // Mamba-2's step (its conv `vkq`, a write gate without the delta rule, a rounded norm, gate first,
        // read out in fp32) and RWKV6's (read before the update, its own write's weight `u`), each option in
        // the trailer past the flags byte.
        let mut mamba2_req = staged_req.clone();
        mamba2_req.attrs.retain(|(name, _)| !matches!(name.as_str(), "delta_rule" | "conv_order" | "qk_l2norm"));
        mamba2_req.attrs.extend([
            ("delta_rule".into(), AttrValue::Bool(false)),
            ("conv_order".into(), AttrValue::Str("vkq".into())),
            ("has_write_gate".into(), AttrValue::Bool(true)),
            ("gate_first".into(), AttrValue::Bool(true)),
            ("norm_rounded".into(), AttrValue::Bool(true)),
            // Its gates formed in the launch: the softplus step of `dt + dt_bias` held above its lower limit (its
            // upper open, Mamba-2's default), its write gate.
            ("gates".into(), AttrValue::Str("law".into())),
            ("gate_limit_lo".into(), AttrValue::F64(0.001)),
            ("write_step".into(), AttrValue::Bool(true)),
        ]);
        // `dt`'s pre-activation in the tokens' dtype, `A_log` and `dt_bias` a head's, no write gate apart.
        mamba2_req.operands.splice(5..7, [
            tensor(Dtype::Bf16, &[2, 4, 4]),
            tensor(Dtype::F32, &[4]),
            tensor(Dtype::F32, &[4]),
        ]);
        mamba2_req.results[0] = tensor(Dtype::F32, &[2, 4, 4, 128]);
        let rwkv6_req = RegionPlanRequest {
            composite_name: COMPOSITE_RECURRENCE_STEP_STAGED.into(),
            composite_version: 1,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[2, 4, 4, 64]),    // q [B, S, Hk, Dk]
                tensor(Dtype::Bf16, &[2, 4, 4, 64]),    // k
                tensor(Dtype::Bf16, &[2, 4, 4, 64]),    // v [B, S, Hv, Dv]
                tensor(Dtype::F32, &[2, 4, 64, 64]),    // state_in
                tensor(Dtype::F32, &[2, 4, 4, 64]),     // log_g [B, S, Hv, Dk]
                tensor(Dtype::F32, &[4, 64]),           // own [Hv, Dk]
            ],
            results: vec![
                tensor(Dtype::F32, &[2, 4, 4, 64]),     // out, fp32 of bf16 tokens
                tensor(Dtype::F32, &[2, 4, 64, 64]),    // state_out, the last token's
            ],
            attrs: vec![
                ("decay".into(), AttrValue::Str("per_key_dim".into())),
                ("delta_rule".into(), AttrValue::Bool(false)),
                ("readout".into(), AttrValue::Str("before".into())),
                ("has_own".into(), AttrValue::Bool(true)),
                ("last_only".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
        };
        let mut staged_syms = std::collections::BTreeSet::new();
        for (req, label) in [(&mamba2_req, "mamba2"), (&rwkv6_req, "rwkv6")] {
            let PlanOutcome::Accepted(plan) = plan_region(req).unwrap() else {
                panic!("rime.recurrence_step_staged {label} must be accepted");
            };
            let decoded = Stage4RecurrencePlan::decode(&plan.backend_config).unwrap();
            assert_eq!(decoded.encode().unwrap(), plan.backend_config);
            let compiled = compile_planned(req, &plan);
            assert!(compiled.entry_symbol.starts_with("rime_rec_staged_bf16_"), "{}", compiled.entry_symbol);
            assert_ne!(compiled.entry_symbol, staged_compiled.entry_symbol);
            assert!(staged_syms.insert(compiled.entry_symbol));
        }
        // No-conv staged steps validate explicit `key_heads` against rank-4 `Q[2]` (matching Stage 6).
        let mut ok_kh = rwkv6_req.clone();
        ok_kh.attrs.push(("key_heads".into(), AttrValue::I64(4)));
        assert!(matches!(plan_region(&ok_kh).unwrap(), PlanOutcome::Accepted(_)));
        let mut bad_kh = rwkv6_req.clone();
        bad_kh.attrs.push(("key_heads".into(), AttrValue::I64(2)));
        assert!(matches!(plan_region(&bad_kh).unwrap(), PlanOutcome::Declined(_)));
        // A given decay stating a law's options at their defaults is accepted, and one stating a law's bound
        // refused, as every entry reads them (`StepGates::from_options`).
        let mut stated = staged_req.clone();
        stated.attrs.extend([
            ("gates".into(), AttrValue::Str("given".into())),
            ("write_step".into(), AttrValue::Bool(false)),
        ]);
        assert!(matches!(plan_region(&stated).unwrap(), PlanOutcome::Accepted(_)));
        let mut lawless = stated.clone();
        lawless.attrs.push(("gate_bound".into(), AttrValue::F64(-5.0)));
        assert!(matches!(plan_region(&lawless).unwrap(), PlanOutcome::Declined(_)));
        // A plan whose options are all their defaults ends at the flags' trailer, as one before them did.
        assert_eq!(decoded_staged.staged.unwrap().out_dtype, decoded_staged.io_dtype);
        let mut defaulted = staged_plan.backend_config.clone();
        defaulted.extend([0u8, io_dtype_to_u8(decoded_staged.io_dtype)]);
        assert!(Stage4RecurrencePlan::decode(&defaulted).is_err());

        // Single-step `rime.recurrence_step` with `has_active=true` (`Pred` [B] mask) roundtrips
        // cleanly and preserves optional in-place state aliasing (`ret 1 -> op 3`).
        let act_step_req = RegionPlanRequest {
            composite_name: COMPOSITE_RECURRENCE_STEP.into(),
            composite_version: 1,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[2, 4, 64]),        // Q
                tensor(Dtype::Bf16, &[2, 4, 64]),        // K
                tensor(Dtype::Bf16, &[2, 4, 64]),        // V
                tensor(Dtype::F32, &[2, 4, 64, 64]),     // state_in
                tensor(Dtype::F32, &[2, 4]),             // g
                tensor(Dtype::F32, &[2, 4]),             // beta
                tensor(Dtype::U8, &[2]),                 // active [B]
            ],
            results: vec![
                tensor(Dtype::Bf16, &[2, 4, 64]),        // out
                tensor(Dtype::F32, &[2, 4, 64, 64]),     // state_out
            ],
            attrs: vec![
                ("decay".into(), AttrValue::Str("per_head".into())),
                ("delta_rule".into(), AttrValue::Bool(true)),
                ("has_state_in".into(), AttrValue::Bool(true)),
                ("has_state_out".into(), AttrValue::Bool(true)),
                ("has_active".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(act_plan) = plan_region(&act_step_req).unwrap() else {
            panic!("masked rime.recurrence_step must be accepted");
        };
        let decoded_act = Stage4RecurrencePlan::decode(&act_plan.backend_config).unwrap();
        assert!(decoded_act.has_active);
        assert_eq!(decoded_act.encode().unwrap(), act_plan.backend_config);
        let act_compiled = compile_planned(&act_step_req, &act_plan);
        assert!(act_compiled.entry_symbol.starts_with("rime_rec_step_bf16_"));
        assert_eq!(act_compiled.grid_dims, [8, 2, 1]);

        // Legacy ABI v3 unmasked RecurrentStep RXR4 plans end immediately after `sm_count` with
        // no `has_active` trailer byte; verify both round-trip and legacy decoding.
        let mut unmasked_plan = decoded_act.clone();
        unmasked_plan.has_active = false;
        let legacy_bytes = unmasked_plan.encode().unwrap();
        assert_eq!(legacy_bytes.len() + 1, act_plan.backend_config.len());
        let decoded_legacy = Stage4RecurrencePlan::decode(&legacy_bytes).unwrap();
        assert!(!decoded_legacy.has_active);
    }

    /// The delta rule's chunked forward and its WY form's backward, each planned at a gated delta net's shape (two
    /// batch rows of two value heads reading one key head, 128-wide keys and values over 100 tokens, a chunk and a
    /// tail of 36, a head's decay), its operands as the layer holds them (`[B, T, H, D]`), its plan round-tripped and
    /// compiled to its own kernel; the states launch's entering and final states each where stated, and the WY
    /// launch and its backward reading reads of their own beside, the states' launch refusing them. The linear
    /// rule's states launch (`delta_rule` false: no `W`, no `V_new`) alike, with its write gate after `U` and
    /// without.
    #[test]
    fn the_delta_rules_chunked_forward_and_wy_backward_plan_and_compile() {
        let b300 = b300_target(232_448);
        let (b, t, d, hv, hk) = (2u64, 100u64, 128u64, 2u64, 1u64);
        let nc = t.div_ceil(64);
        let read = |name: &str, operands: Vec<TensorDesc>, results: Vec<TensorDesc>, states: bool, reads: bool| {
            RegionPlanRequest {
                composite_name: name.into(),
                composite_version: 1,
                target: b300,
                operands,
                results,
                attrs: [
                    Some(("decay".into(), AttrValue::Str("per_head".into()))),
                    states.then(|| ("has_state_in".into(), AttrValue::Bool(true))),
                    states.then(|| ("has_state_out".into(), AttrValue::Bool(true))),
                    reads.then(|| ("has_reads".into(), AttrValue::Bool(true))),
                ]
                .into_iter()
                .flatten()
                .collect(),
                has_inplace_accumulator: false,
            }
        };
        let request = |name: &str, operands, results, states| read(name, operands, results, states, false);
        // Keys and queries a key head's, `[B, T, Hk, D]`; the rest a value head's, `[B, T, Hv, ..]`.
        let keys = || tensor(Dtype::Bf16, &[b, t, hk, d]);
        let tokens = |width: u64| tensor(Dtype::Bf16, &[b, t, hv, width]);
        let gates = || tensor(Dtype::F32, &[b, t, hv]);
        let state = || tensor(Dtype::F32, &[b, hv, d, d]);
        let chunks = || tensor(Dtype::F32, &[b, hv, nc, d, d]);
        let cases = [
            (request(COMPOSITE_RECURRENCE_CHUNK_WU, vec![keys(), tokens(d), gates(), gates()],
                     vec![tokens(d), tokens(d), tokens(64)], false), "rime_rec_cfwd_wu_"),
            (request(COMPOSITE_RECURRENCE_CHUNK_H, vec![keys(), tokens(d), tokens(d), gates(), state()],
                     vec![chunks(), tokens(d), state()], true), "rime_rec_cfwd_h_"),
            (request(COMPOSITE_RECURRENCE_CHUNK_O, vec![keys(), keys(), tokens(d), chunks(), gates()],
                     vec![tokens(d)], false), "rime_rec_cfwd_o_"),
            (request(COMPOSITE_RECURRENCE_CHUNK_WU_BWD,
                     vec![keys(), tokens(d), gates(), gates(), tokens(64), tokens(d), tokens(d)],
                     vec![tokens(d), tokens(d), gates(), gates()], false), "rime_rec_cwu_bwd_"),
            // The reads a key head's as the keys, after the decays; their gradient a value head's, after the decays'.
            (read(COMPOSITE_RECURRENCE_CHUNK_WU, vec![keys(), tokens(d), gates(), gates(), keys()],
                  vec![tokens(d), tokens(d), tokens(64)], false, true), "rime_rec_cfwd_wu_"),
            (read(COMPOSITE_RECURRENCE_CHUNK_WU_BWD,
                  vec![keys(), tokens(d), gates(), gates(), keys(), tokens(64), tokens(d), tokens(d)],
                  vec![tokens(d), tokens(d), gates(), gates(), tokens(d)], false, true), "rime_rec_cwu_bwd_"),
        ];
        for (req, symbol) in cases {
            let PlanOutcome::Accepted(plan) = plan_region(&req).unwrap() else {
                panic!("{} must be accepted", req.composite_name);
            };
            // Chunked wire decode must reject non-boolean reads/wide/own bytes and non-canonical
            // ranks != 1 on After/Before readouts rather than normalizing malformed inputs.
            let n = plan.backend_config.len();
            for bad_off in [n - 1, n - 2, n - 21] {
                let mut bad = plan.backend_config.clone();
                bad[bad_off] = 2;
                assert!(Stage4RecurrencePlan::decode(&bad).is_err(), "offset {bad_off} should reject byte 2");
            }
            let mut bad_ranks = plan.backend_config.clone();
            bad_ranks[n - 6..n - 2].copy_from_slice(&2u32.to_le_bytes());
            assert!(Stage4RecurrencePlan::decode(&bad_ranks).is_err(), "After with ranks=2 must fail");
            let decoded = Stage4RecurrencePlan::decode(&plan.backend_config).unwrap();
            assert_eq!(decoded.encode().unwrap(), plan.backend_config);
            let compiled = compile_planned(&req, &plan);
            assert!(compiled.entry_symbol.starts_with(symbol), "{}", compiled.entry_symbol);
        }
        // A saved readout must fit its consumer without a reshape or a cast.
        let mut readout = request(COMPOSITE_RECURRENCE_CHUNK_O,
            vec![keys(), keys(), tokens(d), chunks(), gates()], vec![tokens(d), tokens(64)], false);
        let mut reverse = request(COMPOSITE_RECURRENCE_CHUNK_BWD_DQ_DH,
            vec![keys(), keys(), tokens(d), tokens(d), gates(), readout.results[1].clone()],
            vec![chunks(), state(), tokens(d)], false);
        reverse.attrs.push(("delta_rule".into(), AttrValue::Bool(true)));
        for req in [&mut readout, &mut reverse] {
            req.attrs.push(("score_tape".into(), AttrValue::Bool(true)));
            let PlanOutcome::Accepted(plan) = plan_region(req).unwrap() else { panic!("readout scores") };
            let decoded = Stage4RecurrencePlan::decode(&plan.backend_config).unwrap();
            assert_eq!(decoded.encode().unwrap(), plan.backend_config);
            compile_planned(req, &plan);
        }
        reverse.operands[5].dtype = Dtype::F32;
        assert!(!matches!(plan_region(&reverse), Ok(PlanOutcome::Accepted(_))));

        // Keywise (`per_key_dim`) pre-scaled `key_tape` + `query_tape` + `score_tape` round-trip
        // through RXR4 wire encoding, compile cleanly, and reject invalid combinations.
        let g_pkd = || tensor(Dtype::F32, &[b, t, hv, d]);
        let pkd_req = |name: &str, operands, results, state_io: bool, extra: &[(&str, AttrValue)]| {
            let mut attrs: Vec<(String, AttrValue)> = vec![("decay".into(), AttrValue::Str("per_key_dim".into()))];
            if state_io {
                attrs.push(("has_state_in".into(), AttrValue::Bool(true)));
                attrs.push(("has_state_out".into(), AttrValue::Bool(true)));
            }
            attrs.extend(extra.iter().map(|(k, v)| ((*k).into(), v.clone())));
            RegionPlanRequest {
                composite_name: name.into(),
                composite_version: 1,
                target: b300,
                operands,
                results,
                attrs,
                has_inplace_accumulator: false,
            }
        };
        let kda_taped_cases = [
            pkd_req(
                COMPOSITE_RECURRENCE_CHUNK_WU,
                vec![keys(), tokens(d), gates(), g_pkd()],
                vec![tokens(d), tokens(d), tokens(64), tokens(d)],
                false,
                &[("key_tape", AttrValue::Bool(true))],
            ),
            pkd_req(
                COMPOSITE_RECURRENCE_CHUNK_H,
                vec![tokens(d), tokens(d), tokens(d), g_pkd(), state()],
                vec![chunks(), tokens(d), state()],
                true,
                &[("key_tape", AttrValue::Bool(true))],
            ),
            pkd_req(
                COMPOSITE_RECURRENCE_CHUNK_O,
                vec![keys(), keys(), tokens(d), chunks(), g_pkd()],
                vec![tokens(d), tokens(64), tokens(d)],
                false,
                &[("score_tape", AttrValue::Bool(true)), ("query_tape", AttrValue::Bool(true))],
            ),
            pkd_req(
                COMPOSITE_RECURRENCE_CHUNK_BWD_DQ_DH,
                vec![tokens(d), tokens(d), tokens(d), tokens(d), g_pkd(), tokens(64)],
                vec![chunks(), state(), tokens(d)],
                false,
                &[
                    ("delta_rule", AttrValue::Bool(true)),
                    ("score_tape", AttrValue::Bool(true)),
                    ("key_tape", AttrValue::Bool(true)),
                    ("query_tape", AttrValue::Bool(true)),
                ],
            ),
        ];
        for req in &kda_taped_cases {
            let PlanOutcome::Accepted(plan) = plan_region(req).unwrap() else {
                panic!("KDA taped {} must be accepted", req.composite_name);
            };
            let decoded = Stage4RecurrencePlan::decode(&plan.backend_config).unwrap();
            assert_eq!(decoded.encode().unwrap(), plan.backend_config);
            compile_planned(req, &plan);
        }
        // Invalid tape combinations: key_tape on per_head or ChunkBwdDqDh missing query_tape.
        let mut bad_per_head = request(
            COMPOSITE_RECURRENCE_CHUNK_H,
            vec![keys(), tokens(d), tokens(d), gates(), state()],
            vec![chunks(), tokens(d), state()],
            true,
        );
        bad_per_head.attrs.push(("key_tape".into(), AttrValue::Bool(true)));
        assert!(!matches!(plan_region(&bad_per_head), Ok(PlanOutcome::Accepted(_))));
        let mut bad_dqdh = kda_taped_cases[3].clone();
        bad_dqdh.attrs.retain(|(k, _)| k != "query_tape");
        assert!(!matches!(plan_region(&bad_dqdh), Ok(PlanOutcome::Accepted(_))));

        // The edge type alone selects compact storage. It must survive
        // serialization, compilation and an independent read of the plan.
        let compact = || tensor(Dtype::Bf16, &[b, hv, nc, d, d]);
        // The adjoints' tape is the reverse walk's result and, beside the states', the WY-key backward's operand.
        let backward = |name, operands, results| {
            let mut req = request(name, operands, results, false);
            req.attrs.push(("delta_rule".into(), AttrValue::Bool(true)));
            req
        };
        for mut req in [
            request(COMPOSITE_RECURRENCE_CHUNK_H, vec![keys(), tokens(d), tokens(d), gates(), state()],
                    vec![compact(), tokens(d), state()], true),
            request(COMPOSITE_RECURRENCE_CHUNK_O, vec![keys(), keys(), tokens(d), compact(), gates()],
                    vec![tokens(d)], false),
            backward(COMPOSITE_RECURRENCE_CHUNK_BWD_DQ_DH, vec![keys(), keys(), tokens(d), tokens(d), gates()],
                     vec![compact(), state(), tokens(d)]),
            backward(COMPOSITE_RECURRENCE_CHUNK_BWD_WY_KEY,
                     vec![keys(), keys(), tokens(d), tokens(d), compact(), compact(), tokens(d), gates()],
                     vec![tokens(d), tokens(d), tokens(d), gates()]),
        ] {
            let PlanOutcome::Accepted(plan) = plan_region(&req).unwrap() else { panic!("compact state edge") };
            let decoded = Stage4RecurrencePlan::decode(&plan.backend_config).unwrap();
            assert!(decoded.token_tape);
            compile_planned(&req, &plan);
            match decoded.kind {
                Stage4RecurrenceKind::ChunkFwdH | Stage4RecurrenceKind::ChunkBwdDqDh => req.results[0].dtype = Dtype::F16,
                Stage4RecurrenceKind::ChunkFwdO => req.operands[3].dtype = Dtype::F16,
                // The adjoints' tape alone apart from the states' is no tape the launch reads.
                _ => req.operands[5].dtype = Dtype::F32,
            }
            assert!(!matches!(plan_region(&req), Ok(PlanOutcome::Accepted(_))));
        }
        let h = read(COMPOSITE_RECURRENCE_CHUNK_H, vec![keys(), tokens(d), tokens(d), gates(), state()],
                     vec![chunks(), tokens(d), state()], true, true);
        assert!(!matches!(plan_region(&h).unwrap(), PlanOutcome::Accepted(_)), "the states' launch reads `W` alone");
        let mut lin_syms = Vec::new();
        for gated in [false, true] {
            let gate = if gated { vec![gates()] } else { vec![] };
            let operands = [vec![keys(), tokens(d)], gate, vec![gates(), state()]].concat();
            let mut linear = request(COMPOSITE_RECURRENCE_CHUNK_H, operands, vec![chunks(), state()], true);
            linear.attrs.push(("delta_rule".into(), AttrValue::Bool(false)));
            if gated {
                linear.attrs.push(("has_write_gate".into(), AttrValue::Bool(true)));
            }
            let PlanOutcome::Accepted(plan) = plan_region(&linear).unwrap() else {
                panic!("the linear rule's states launch (gated {gated}) must be accepted");
            };
            let decoded = Stage4RecurrencePlan::decode(&plan.backend_config).unwrap();
            assert_eq!(decoded.encode().unwrap(), plan.backend_config);
            assert!(!decoded.delta_rule && decoded.gated == gated);
            let compiled = compile_planned(&linear, &plan);
            assert!(compiled.entry_symbol.starts_with("rime_rec_cfwd_h_bf16_"), "{}", compiled.entry_symbol);
            lin_syms.push(compiled.entry_symbol);
        }
        assert_ne!(lin_syms[0], lin_syms[1]);
        // A forked call's states' walk and its gradient's over a packed row's table of three chunks, two given
        // memories and one held, each of its two documents adding an entry write (`slots_entries`): the entries an
        // operand after the forks table, their gradients a result after the held ones'; planned, round-tripped and
        // compiled.
        let table = 3u64;
        let slots = |count: u64| tensor(Dtype::F32, &[b, count, hv, d, d]);
        // The chunk table's words, and the forks table's (each chunk's slot entered, held slot left and the
        // document whose entry write it adds).
        let words = || tensor(Dtype::S32, &[b, table, u64::from(CHUNK_TABLE_WORDS)]);
        let forks = || tensor(Dtype::S32, &[b, table, 3]);
        let frames = || tensor(Dtype::F32, &[b, table, hv, d / 4, 2]);
        let forked_attrs = |states: bool| -> Vec<(String, AttrValue)> {
            // The states' walk takes its given memories in the entering state's place; its gradient's states its
            // rule.
            let flag = if states { "has_state_in" } else { "delta_rule" };
            vec![
                ("decay".into(), AttrValue::Str("per_head".into())),
                (flag.into(), AttrValue::Bool(true)),
                ("has_state_out".into(), AttrValue::Bool(true)),
                ("has_chunks".into(), AttrValue::Bool(true)),
                ("slots_given".into(), AttrValue::I64(2)),
                ("slots_held".into(), AttrValue::I64(1)),
                ("slots_entries".into(), AttrValue::I64(2)),
                ("slots_turns".into(), AttrValue::I64((d / 4) as i64)),
            ]
        };
        let entered = [
            RegionPlanRequest {
                composite_name: COMPOSITE_RECURRENCE_CHUNK_H.into(),
                composite_version: 1,
                target: b300,
                operands: vec![keys(), tokens(d), tokens(d), gates(), slots(2), words(), forks(), frames(), slots(2)],
                results: vec![tensor(Dtype::F32, &[b, hv, table, d, d]), tokens(d), state(), slots(1)],
                attrs: forked_attrs(true),
                has_inplace_accumulator: false,
            },
            RegionPlanRequest {
                composite_name: COMPOSITE_RECURRENCE_CHUNK_BWD_DQ_DH.into(),
                composite_version: 1,
                target: b300,
                operands: vec![keys(), keys(), tokens(d), tokens(d), gates(), state(), words(), forks(), frames()],
                results: vec![tensor(Dtype::F32, &[b, hv, table, d, d]), slots(2), tokens(d), slots(1), slots(2)],
                attrs: forked_attrs(false),
                has_inplace_accumulator: false,
            },
        ];
        let mut independent = entered[0].clone();
        independent.attrs.retain(|(attr, _)| attr != "slots_held");
        independent.attrs.push(("slots_held".into(), AttrValue::I64(table as i64)));
        independent.attrs.push(("independent".into(), AttrValue::Bool(true)));
        independent.results[3] = slots(table);
        let PlanOutcome::Accepted(plan) = plan_region(&independent).unwrap() else {
            panic!("an independent document walk must be accepted");
        };
        let decoded = Stage4RecurrencePlan::decode(&plan.backend_config).unwrap();
        assert_eq!(decoded.encode().unwrap(), plan.backend_config);
        let grid = compile_planned(&independent, &plan).grid_dims;
        assert_eq!(grid[..2], [table as u32, (b * hv) as u32]);

        for req in entered {
            let PlanOutcome::Accepted(plan) = plan_region(&req).unwrap() else {
                panic!("{} with entry writes must be accepted", req.composite_name);
            };
            let decoded = Stage4RecurrencePlan::decode(&plan.backend_config).unwrap();
            assert_eq!(decoded.encode().unwrap(), plan.backend_config);
            assert_eq!(decoded.slots, ChunkSlots { entries: 2, turns: (d / 4) as u32, ..ChunkSlots::of(2, 1) });
            compile_planned(&req, &plan);

            // The optional pair count precedes readout, ranks, wide and own.
            let end = plan.backend_config.len() - 7;
            for pairs in [0u32, decoded.key_dim / 2 + 1] {
                let mut wire = plan.backend_config.clone();
                wire[end - 4..end].copy_from_slice(&pairs.to_le_bytes());
                assert!(Stage4RecurrencePlan::decode(&wire).is_err());
            }
            let mut no_slots = decoded;
            no_slots.slots = ChunkSlots { turns: 1, ..ChunkSlots::NONE };
            assert!(no_slots.encode().is_err());
        }
        // The output launch reads each readout (`ChunkReadout`), before the update and apart from each group of
        // two tokens' writes; the states' launch reads after the update alone.
        let mut readout_syms = Vec::new();
        for (form, ranks) in [("before", 1), ("apart", 2)] {
            let readout = [("readout".into(), AttrValue::Str(form.into())), ("ranks".into(), AttrValue::I64(ranks))];
            let mut output = request(COMPOSITE_RECURRENCE_CHUNK_O, vec![keys(), keys(), tokens(d), chunks(), gates()],
                                     vec![tokens(d)], false);
            output.attrs.extend(readout.clone());
            let PlanOutcome::Accepted(plan) = plan_region(&output).unwrap() else {
                panic!("the output launch reading {form} must be accepted");
            };
            let decoded = Stage4RecurrencePlan::decode(&plan.backend_config).unwrap();
            assert_eq!(decoded.encode().unwrap(), plan.backend_config);
            let symbol = compile_planned(&output, &plan).entry_symbol;
            assert!(symbol.starts_with("rime_rec_cfwd_o_bf16_"), "{symbol}");
            readout_syms.push(symbol);
            let mut states = request(COMPOSITE_RECURRENCE_CHUNK_H, vec![keys(), tokens(d), tokens(d), gates(), state()],
                                     vec![chunks(), tokens(d), state()], true);
            states.attrs.extend(readout);
            assert!(!matches!(plan_region(&states), Ok(PlanOutcome::Accepted(_))), "the states read {form}");
        }
        assert_ne!(readout_syms[0], readout_syms[1]);
        // The output launch's output in fp32 where its caller reads it wide (`wide`): planned, round-tripped and
        // compiled to its own kernel; an output in the tokens' dtype it declines, as the states' launch declines
        // the flag.
        let wide = ("wide".to_string(), AttrValue::Bool(true));
        let mut output = request(COMPOSITE_RECURRENCE_CHUNK_O, vec![keys(), keys(), tokens(d), chunks(), gates()],
                                 vec![tensor(Dtype::F32, &[b, t, hv, d])], false);
        output.attrs.push(wide.clone());
        let PlanOutcome::Accepted(plan) = plan_region(&output).unwrap() else {
            panic!("the wide output launch must be accepted");
        };
        let decoded = Stage4RecurrencePlan::decode(&plan.backend_config).unwrap();
        assert_eq!(decoded.encode().unwrap(), plan.backend_config);
        assert!(decoded.wide);
        let wide_symbol = compile_planned(&output, &plan).entry_symbol;
        assert!(wide_symbol.starts_with("rime_rec_cfwd_o_bf16_"), "{wide_symbol}");
        assert_ne!(wide_symbol, readout_syms[0]);
        let narrow = RegionPlanRequest { results: vec![tokens(d)], ..output };
        assert!(!matches!(plan_region(&narrow), Ok(PlanOutcome::Accepted(_))), "a wide output is fp32");
        let mut states = request(COMPOSITE_RECURRENCE_CHUNK_H, vec![keys(), tokens(d), tokens(d), gates(), state()],
                                 vec![chunks(), tokens(d), state()], true);
        states.attrs.push(wide.clone());
        assert!(!matches!(plan_region(&states), Ok(PlanOutcome::Accepted(_))), "the states' launch writes no output");
        // Wide `dV_new` in fp32 on `ChunkBwdDqDh` (unrounded for fp32 skip-connection adjoints):
        // planned, wire-round-tripped, distinct symbol, and declines narrow `dV_new` when `wide=true`.
        let mut bwd_narrow = request(
            COMPOSITE_RECURRENCE_CHUNK_BWD_DQ_DH,
            vec![keys(), keys(), tokens(d), gates()],
            vec![chunks(), state(), tokens(d)],
            false,
        );
        bwd_narrow.attrs.push(("delta_rule".into(), AttrValue::Bool(false)));
        let PlanOutcome::Accepted(bwd_nplan) = plan_region(&bwd_narrow).unwrap() else {
            panic!("narrow bwd_dq_dh must be accepted");
        };
        let bwd_nsym = compile_planned(&bwd_narrow, &bwd_nplan).entry_symbol;
        let mut bwd_wide = RegionPlanRequest {
            results: vec![chunks(), state(), tensor(Dtype::F32, &[b, t, hv, d])],
            ..bwd_narrow.clone()
        };
        bwd_wide.attrs.push(wide.clone());
        let PlanOutcome::Accepted(bwd_wplan) = plan_region(&bwd_wide).unwrap() else {
            panic!("wide bwd_dq_dh must be accepted");
        };
        let bwd_decoded = Stage4RecurrencePlan::decode(&bwd_wplan.backend_config).unwrap();
        assert_eq!(bwd_decoded.encode().unwrap(), bwd_wplan.backend_config);
        assert!(bwd_decoded.wide);
        let bwd_wsym = compile_planned(&bwd_wide, &bwd_wplan).entry_symbol;
        assert!(bwd_wsym.starts_with("rime_rec_cbwd_dqdh_bf16_"), "{bwd_wsym}");
        assert_ne!(bwd_wsym, bwd_nsym);
        let mut bwd_bad = bwd_narrow;
        bwd_bad.attrs.push(wide);
        assert!(!matches!(plan_region(&bwd_bad), Ok(PlanOutcome::Accepted(_))), "wide bwd_dq_dh requires fp32 dV_new");

        // Accurate-forms fp32 linear scan (`accurate=true`, IEEE FP32 FMA + accurate exp2) across all four
        // launches (`ChunkFwdH`, `ChunkFwdO`, `ChunkBwdDqDh`, `ChunkBwdWyKey`): planned, RXR4 round-tripped,
        // distinct symbols from TF32 (`accurate=false`), while bf16 accurate forward launches stay declined.
        {
            type AccCase<'a> = (&'a str, Vec<TensorDesc>, Vec<TensorDesc>, Vec<(&'a str, AttrValue)>);
            let f32_k = || tensor(Dtype::F32, &[b, t, hk, d]);
            let f32_v = || tensor(Dtype::F32, &[b, t, hv, d]);
            let acc_cases: [AccCase<'_>; 4] = [
                (
                    COMPOSITE_RECURRENCE_CHUNK_H,
                    vec![f32_k(), f32_v(), gates(), gates(), state()],
                    vec![chunks(), state()],
                    vec![
                        ("delta_rule", AttrValue::Bool(false)),
                        ("has_write_gate", AttrValue::Bool(true)),
                        ("has_state_in", AttrValue::Bool(true)),
                        ("has_state_out", AttrValue::Bool(true)),
                    ],
                ),
                (
                    COMPOSITE_RECURRENCE_CHUNK_O,
                    vec![f32_k(), f32_k(), f32_v(), chunks(), gates()],
                    vec![f32_v()],
                    vec![],
                ),
                (
                    COMPOSITE_RECURRENCE_CHUNK_BWD_DQ_DH,
                    vec![f32_k(), f32_k(), f32_v(), gates()],
                    vec![chunks(), state(), f32_v()],
                    vec![("delta_rule", AttrValue::Bool(false))],
                ),
                (
                    COMPOSITE_RECURRENCE_CHUNK_BWD_WY_KEY,
                    vec![f32_k(), f32_k(), f32_v(), f32_v(), chunks(), chunks(), gates()],
                    vec![f32_v(), f32_v(), gates()],
                    vec![("delta_rule", AttrValue::Bool(false))],
                ),
            ];
            for (name, ops, rets, extra) in acc_cases {
                let mut fast = request(name, ops, rets, false);
                fast.attrs.extend(extra.into_iter().map(|(k, v)| (k.into(), v)));
                let PlanOutcome::Accepted(fast_plan) = plan_region(&fast).unwrap() else {
                    panic!("fast f32 {name} must be accepted");
                };
                let fast_sym = compile_planned(&fast, &fast_plan).entry_symbol;
                let mut acc = fast;
                acc.attrs.push(("accurate".into(), AttrValue::Bool(true)));
                let PlanOutcome::Accepted(acc_plan) = plan_region(&acc).unwrap() else {
                    panic!("accurate f32 {name} must be accepted");
                };
                let decoded = Stage4RecurrencePlan::decode(&acc_plan.backend_config).unwrap();
                assert_eq!(decoded.encode().unwrap(), acc_plan.backend_config);
                assert!(decoded.accurate);
                let acc_sym = compile_planned(&acc, &acc_plan).entry_symbol;
                assert_ne!(acc_sym, fast_sym, "{name} accurate symbol must differ from fast TF32");
            }
            let mut bf16_acc = request(
                COMPOSITE_RECURRENCE_CHUNK_O,
                vec![keys(), keys(), tokens(d), chunks(), gates()],
                vec![tokens(d)],
                false,
            );
            bf16_acc.attrs.push(("accurate".into(), AttrValue::Bool(true)));
            assert!(!matches!(plan_region(&bf16_acc), Ok(PlanOutcome::Accepted(_))), "bf16 accurate ChunkFwdO declined");
        }
        // The output launch weighing each token's own write before its update (`has_own`, `F32 [Hv, Dk]` after the
        // decays; RWKV6's bonus): planned, round-tripped and compiled to its own kernel; after the update, whose
        // scores' diagonal is the token's write itself, it declines the weight.
        let owned = |readout: &str| {
            let mut output = request(
                COMPOSITE_RECURRENCE_CHUNK_O,
                vec![keys(), keys(), tokens(d), chunks(), gates(), tensor(Dtype::F32, &[hv, d])],
                vec![tokens(d)],
                false,
            );
            output.attrs.extend([
                ("has_own".to_string(), AttrValue::Bool(true)),
                ("readout".to_string(), AttrValue::Str(readout.into())),
            ]);
            output
        };
        let output = owned("before");
        let PlanOutcome::Accepted(plan) = plan_region(&output).unwrap() else {
            panic!("the output launch weighing its own writes must be accepted");
        };
        let decoded = Stage4RecurrencePlan::decode(&plan.backend_config).unwrap();
        assert_eq!(decoded.encode().unwrap(), plan.backend_config);
        assert!(decoded.own);
        let own_symbol = compile_planned(&output, &plan).entry_symbol;
        assert!(own_symbol.starts_with("rime_rec_cfwd_o_bf16_"), "{own_symbol}");
        assert_ne!(own_symbol, readout_syms[0]);
        assert!(!matches!(plan_region(&owned("after")), Ok(PlanOutcome::Accepted(_))), "after the update");

        // Hopper (`sm_90a`): dense chunk launches emit rank-4 TMA descriptors with `BFloat16` on
        // data operands and exact `Float32` (never `TFloat32`) on `PerKeyDim` `G` (except `cwu_bwd`,
        // which stages keywise `G` via `cp.async` to keep 2 CTAs/SM, and `cbwd_wykey` without TMA).
        let h100 = DeviceTarget {
            sm_major: 9,
            sm_minor: 0,
            sm_count: 132,
            clock_mhz: 1980,
            smem_per_block_optin: 232_448,
            l2_bytes: 52_428_800,
            ..DeviceTarget::B300
        };
        let bf16_tma = rime_ptx::codegen::tma::TmaDataType::BFloat16 as u8;
        let f32_tma = rime_ptx::codegen::tma::TmaDataType::Float32 as u8;
        for (decay, g_shape, g_expect) in [
            ("per_head", &[b, t, hv][..], None),
            ("per_key_dim", &[b, t, hv, d][..], Some(f32_tma)),
        ] {
            let g_desc = || tensor(Dtype::F32, g_shape);
            let h100_req = |name: &str, operands: Vec<TensorDesc>, results: Vec<TensorDesc>, delta: bool, states: bool| {
                RegionPlanRequest {
                    composite_name: name.into(),
                    composite_version: 1,
                    target: h100,
                    operands,
                    results,
                    attrs: [
                        Some(("decay".into(), AttrValue::Str(decay.into()))),
                        delta.then(|| ("delta_rule".into(), AttrValue::Bool(true))),
                        states.then(|| ("has_state_in".into(), AttrValue::Bool(true))),
                        states.then(|| ("has_state_out".into(), AttrValue::Bool(true))),
                    ]
                    .into_iter()
                    .flatten()
                    .collect(),
                    has_inplace_accumulator: false,
                }
            };
            let h100_cases = [
                (
                    "cfwd_wu",
                    h100_req(COMPOSITE_RECURRENCE_CHUNK_WU, vec![keys(), tokens(d), gates(), g_desc()],
                             vec![tokens(d), tokens(d), tokens(64)], false, false),
                    [Some((0, bf16_tma)), Some((1, bf16_tma)), g_expect.map(|dt| (3, dt))]
                        .into_iter().flatten().collect(),
                ),
                (
                    "cfwd_h",
                    h100_req(COMPOSITE_RECURRENCE_CHUNK_H, vec![keys(), tokens(d), tokens(d), g_desc(), state()],
                             vec![chunks(), tokens(d), state()], true, true),
                    [Some((0, bf16_tma)), Some((1, bf16_tma)), Some((2, bf16_tma)), g_expect.map(|dt| (3, dt))]
                        .into_iter().flatten().collect(),
                ),
                (
                    "cfwd_o",
                    h100_req(COMPOSITE_RECURRENCE_CHUNK_O, vec![keys(), keys(), tokens(d), chunks(), g_desc()],
                             vec![tokens(d)], false, false),
                    [Some((0, bf16_tma)), Some((1, bf16_tma)), Some((2, bf16_tma)), g_expect.map(|dt| (4, dt))]
                        .into_iter().flatten().collect(),
                ),
                (
                    "cwu_bwd",
                    h100_req(COMPOSITE_RECURRENCE_CHUNK_WU_BWD,
                             vec![keys(), tokens(d), gates(), g_desc(), tokens(64), tokens(d), tokens(d)],
                             vec![tokens(d), tokens(d), gates(), g_desc()], false, false),
                    vec![(0, bf16_tma), (1, bf16_tma), (4, bf16_tma), (5, bf16_tma), (6, bf16_tma)],
                ),
                (
                    "cbwd_dqdh",
                    h100_req(COMPOSITE_RECURRENCE_CHUNK_BWD_DQ_DH,
                             vec![keys(), keys(), tokens(d), tokens(d), g_desc()],
                             vec![chunks(), state(), tokens(d)], true, false),
                    [Some((0, bf16_tma)), Some((1, bf16_tma)), Some((2, bf16_tma)), Some((3, bf16_tma)), g_expect.map(|dt| (4, dt))]
                        .into_iter().flatten().collect(),
                ),
                (
                    "cbwd_wykey",
                    h100_req(COMPOSITE_RECURRENCE_CHUNK_BWD_WY_KEY,
                             vec![keys(), keys(), tokens(d), tokens(d), chunks(), chunks(), tokens(d), g_desc()],
                             vec![tokens(d), tokens(d), tokens(d), g_desc()], true, false),
                    Vec::new(),
                ),
            ];
            for (tag, req, expected_tma) in h100_cases {
                let PlanOutcome::Accepted(plan) = plan_region(&req).unwrap() else {
                    panic!("Hopper {decay} {tag} must be accepted");
                };
                let compiled = compile_planned(&req, &plan);
                let actual: Vec<(u32, u8)> = compiled
                    .tma_descriptors
                    .iter()
                    .map(|d| {
                        assert!(!d.is_result, "Hopper {decay} {tag} unexpected result TMA");
                        assert_eq!(d.rank, 4, "Hopper {decay} {tag} arg {} must be 4D TMA", d.buffer_index);
                        (d.buffer_index, d.data_type)
                    })
                    .collect();
                assert_eq!(actual, expected_tma, "Hopper {decay} {tag} TMA descriptors mismatch");
            }
        }

        // FP32 linear chunked recurrence (SSD) plans, round-trips (`token_tape == false`), and
        // compiles across both Hopper (`sm_90a`, zero TMA descriptors) and 99 KiB `sm_89` at `Dk=256`.
        let ada89 = DeviceTarget {
            sm_major: 8,
            sm_minor: 9,
            arch_suffix: crate::wire::ArchSuffix::Base,
            sm_count: 128,
            clock_mhz: 2520,
            smem_per_block_optin: 101_376,
            l2_bytes: 75_497_472,
            ..DeviceTarget::B300
        };
        for (target, dk) in [(h100, 64u64), (ada89, 256u64)] {
            let f32_k = || tensor(Dtype::F32, &[b, t, hk, dk]);
            let f32_v = || tensor(Dtype::F32, &[b, t, hv, d]);
            let f32_dk = || tensor(Dtype::F32, &[b, t, hv, dk]);
            let f32_hc = || tensor(Dtype::F32, &[b, hv, 2, dk, d]);
            let f32_h = || tensor(Dtype::F32, &[b, hv, dk, d]);
            let f32_req = |name: &str, operands: Vec<TensorDesc>, results: Vec<TensorDesc>, extra_attrs: Vec<(&str, AttrValue)>| {
                let mut attrs = vec![("decay".into(), AttrValue::Str("per_head".into()))];
                if name != COMPOSITE_RECURRENCE_CHUNK_O {
                    attrs.push(("delta_rule".into(), AttrValue::Bool(false)));
                }
                attrs.extend(extra_attrs.into_iter().map(|(k, v)| (k.into(), v)));
                RegionPlanRequest {
                    composite_name: name.into(),
                    composite_version: 1,
                    target,
                    operands,
                    results,
                    attrs,
                    has_inplace_accumulator: false,
                }
            };
            let f32_cases = [
                f32_req(
                    COMPOSITE_RECURRENCE_CHUNK_H,
                    vec![f32_k(), f32_v(), gates(), gates(), f32_h()],
                    vec![f32_hc(), f32_h()],
                    vec![
                        ("has_write_gate", AttrValue::Bool(true)),
                        ("has_state_in", AttrValue::Bool(true)),
                        ("has_state_out", AttrValue::Bool(true)),
                    ],
                ),
                f32_req(
                    COMPOSITE_RECURRENCE_CHUNK_O,
                    vec![f32_k(), f32_k(), f32_v(), f32_hc(), gates()],
                    vec![f32_v()],
                    vec![],
                ),
                f32_req(
                    COMPOSITE_RECURRENCE_CHUNK_BWD_DQ_DH,
                    vec![f32_k(), f32_k(), f32_v(), gates(), f32_h()],
                    vec![f32_hc(), f32_h(), f32_v()],
                    vec![("has_state_out", AttrValue::Bool(true))],
                ),
                f32_req(
                    COMPOSITE_RECURRENCE_CHUNK_BWD_WY_KEY,
                    vec![f32_k(), f32_k(), f32_v(), f32_v(), f32_hc(), f32_hc(), gates()],
                    vec![f32_dk(), f32_dk(), gates()],
                    vec![],
                ),
            ];
            for req in f32_cases {
                let outcome = plan_region(&req).unwrap();
                let PlanOutcome::Accepted(plan) = outcome else {
                    panic!(
                        "FP32 {} sm_{}{} dk={dk} was not accepted: {outcome:?}",
                        req.composite_name, target.sm_major, target.sm_minor
                    );
                };
                let decoded = Stage4RecurrencePlan::decode(&plan.backend_config).unwrap();
                assert_eq!(decoded.encode().unwrap(), plan.backend_config);
                assert!(!decoded.token_tape, "F32 state tape must not set token_tape");
                let compiled = compile_planned(&req, &plan);
                assert!(compiled.tma_descriptors.is_empty(), "TF32 chunk launch uses mma.sync without TMA");
            }
        }

        // Native mixed-IO `whole=true` (BF16/F16 global tokens -> FP32 SMEM/tapes/contractions,
        // F32 `scores` under `score_tape`) across `ChunkFwdH`, `ChunkFwdO`, `ChunkBwdDqDh`, and
        // `ChunkBwdWyKey` (both fast TF32 and `accurate=true` IEEE FP32), plus wire round-trip
        // and canonical trailer rejection.
        let scores_f32 = || tensor(Dtype::F32, &[b, t, hv, 64]);
        let scores_bf16 = || tensor(Dtype::Bf16, &[b, t, hv, 64]);
        for accurate in [false, true] {
            let whole_cases = [
                (
                    COMPOSITE_RECURRENCE_CHUNK_H,
                    vec![keys(), tokens(d), gates(), gates(), state()],
                    vec![chunks(), state()],
                    vec![
                        ("delta_rule", AttrValue::Bool(false)),
                        ("has_write_gate", AttrValue::Bool(true)),
                        ("has_state_in", AttrValue::Bool(true)),
                        ("has_state_out", AttrValue::Bool(true)),
                    ],
                ),
                (
                    COMPOSITE_RECURRENCE_CHUNK_O,
                    vec![keys(), keys(), tokens(d), chunks(), gates()],
                    vec![tokens(d), scores_f32()],
                    vec![("score_tape", AttrValue::Bool(true))],
                ),
                (
                    COMPOSITE_RECURRENCE_CHUNK_BWD_DQ_DH,
                    vec![keys(), keys(), tokens(d), gates(), state(), scores_f32()],
                    vec![chunks(), state(), tokens(d)],
                    vec![
                        ("delta_rule", AttrValue::Bool(false)),
                        ("has_state_out", AttrValue::Bool(true)),
                        ("score_tape", AttrValue::Bool(true)),
                    ],
                ),
                (
                    COMPOSITE_RECURRENCE_CHUNK_BWD_WY_KEY,
                    vec![keys(), keys(), tokens(d), tokens(d), chunks(), chunks(), gates()],
                    vec![tokens(d), tokens(d), gates()],
                    vec![
                        ("delta_rule", AttrValue::Bool(false)),
                        ("step_decay", AttrValue::Bool(true)),
                    ],
                ),
            ];
            for (name, operands, results, extra) in whole_cases {
                let mut req = request(name, operands, results, false);
                req.attrs.extend(extra.into_iter().map(|(k, v)| (k.into(), v)));
                req.attrs.push(("whole".into(), AttrValue::Bool(true)));
                if accurate {
                    req.attrs.push(("accurate".into(), AttrValue::Bool(true)));
                }
                let PlanOutcome::Accepted(plan) = plan_region(&req).unwrap() else {
                    panic!("whole=true accurate={accurate} {name} must be accepted");
                };
                let decoded = Stage4RecurrencePlan::decode(&plan.backend_config).unwrap();
                assert!(decoded.whole && decoded.accurate == accurate);
                assert_eq!(decoded.encode().unwrap(), plan.backend_config);
                let compiled = compile_planned(&req, &plan);
                assert!(compiled.tma_descriptors.is_empty(), "{name} whole uses mma.sync/fp32 without TMA");
                // Non-canonical extra trailer bytes (`0u8`, unused bit `8u8`, extra trailing byte) must fail decode.
                let base_len = plan.backend_config.len() - 1;
                for bad_tail in [&[0u8][..], &[8u8][..], &[1u8, 0u8][..]] {
                    let mut bad = plan.backend_config[..base_len].to_vec();
                    bad.extend_from_slice(bad_tail);
                    assert!(Stage4RecurrencePlan::decode(&bad).is_err(), "{name} tail {bad_tail:?} must fail");
                }
                if !accurate && name != COMPOSITE_RECURRENCE_CHUNK_O && name != COMPOSITE_RECURRENCE_CHUNK_BWD_DQ_DH {
                    let mut plain = req.clone();
                    plain.attrs.retain(|(k, _)| k != "whole");
                    let PlanOutcome::Accepted(p_plan) = plan_region(&plain).unwrap() else {
                        panic!("plain {name} must be accepted");
                    };
                    assert_ne!(
                        compiled.entry_symbol,
                        compile_planned(&plain, &p_plan).entry_symbol,
                        "{name} whole=true must have a distinct entry symbol"
                    );
                }
            }
        }
        // Negative `whole` contracts: bf16 `p_scores`, bf16 `token_tape`, `per_key_dim`, `q_scale != 1.0`.
        let mut bad_scores = request(
            COMPOSITE_RECURRENCE_CHUNK_O,
            vec![keys(), keys(), tokens(d), chunks(), gates()],
            vec![tokens(d), scores_bf16()],
            false,
        );
        bad_scores.attrs.extend([
            ("score_tape".into(), AttrValue::Bool(true)),
            ("whole".into(), AttrValue::Bool(true)),
        ]);
        assert!(!matches!(plan_region(&bad_scores), Ok(PlanOutcome::Accepted(_))), "whole score_tape requires F32 scores");
        let mut bad_scores_bwd = request(
            COMPOSITE_RECURRENCE_CHUNK_BWD_DQ_DH,
            vec![keys(), keys(), tokens(d), gates(), state(), scores_bf16()],
            vec![chunks(), state(), tokens(d)],
            false,
        );
        bad_scores_bwd.attrs.extend([
            ("delta_rule".into(), AttrValue::Bool(false)),
            ("has_state_out".into(), AttrValue::Bool(true)),
            ("score_tape".into(), AttrValue::Bool(true)),
            ("whole".into(), AttrValue::Bool(true)),
        ]);
        assert!(
            !matches!(plan_region(&bad_scores_bwd), Ok(PlanOutcome::Accepted(_))),
            "whole bwd_dq_dh score_tape requires F32 scores"
        );
        let mut bad_tape = request(
            COMPOSITE_RECURRENCE_CHUNK_H,
            vec![keys(), tokens(d), gates(), state()],
            vec![tensor(Dtype::Bf16, &[b, hv, nc, d, d]), state()],
            true,
        );
        bad_tape.attrs.extend([
            ("delta_rule".into(), AttrValue::Bool(false)),
            ("whole".into(), AttrValue::Bool(true)),
        ]);
        assert!(!matches!(plan_region(&bad_tape), Ok(PlanOutcome::Accepted(_))), "whole rejects 16-bit token_tape");
        let mut bad_qscale = request(
            COMPOSITE_RECURRENCE_CHUNK_BWD_DQ_DH,
            vec![keys(), keys(), tokens(d), gates()],
            vec![chunks(), state(), tokens(d)],
            false,
        );
        bad_qscale.attrs.extend([
            ("delta_rule".into(), AttrValue::Bool(false)),
            ("whole".into(), AttrValue::Bool(true)),
            ("q_scale".into(), AttrValue::F64(0.5)),
        ]);
        assert!(!matches!(plan_region(&bad_qscale), Ok(PlanOutcome::Accepted(_))), "whole rejects q_scale != 1.0");
        // F32 inputs already use FP32 intermediates: `whole=true` canonicalizes to the single
        // `whole=false` RXR4 encoding, and a manual `whole=true` trailer on F32 is rejected.
        let mut f32_whole = request(
            COMPOSITE_RECURRENCE_CHUNK_O,
            vec![
                tensor(Dtype::F32, &[b, t, hk, d]),
                tensor(Dtype::F32, &[b, t, hk, d]),
                tensor(Dtype::F32, &[b, t, hv, d]),
                chunks(),
                gates(),
            ],
            vec![tensor(Dtype::F32, &[b, t, hv, d])],
            false,
        );
        let PlanOutcome::Accepted(f32_plain) = plan_region(&f32_whole).unwrap() else {
            panic!("plain f32 ChunkFwdO must be accepted");
        };
        f32_whole.attrs.push(("whole".into(), AttrValue::Bool(true)));
        let PlanOutcome::Accepted(f32_with_whole) = plan_region(&f32_whole).unwrap() else {
            panic!("f32 ChunkFwdO with whole=true must canonicalize and be accepted");
        };
        assert_eq!(f32_with_whole.backend_config, f32_plain.backend_config);
        let mut bad_f32_wire = f32_plain.backend_config.clone();
        bad_f32_wire.push(1u8);
        assert!(Stage4RecurrencePlan::decode(&bad_f32_wire).is_err(), "F32 RXR4 must reject redundant whole trailer");

        // `step_exponents=true` across all 6 chunked launches (`PerHead` only, requiring
        // `step_decay=true` on `ChunkBwdWyKey` and `ChunkWuBwd`), including combined `whole + step_exponents`
        // (1-byte `extra=3`) and `step_exponents + q_scale` (5-byte trailer) round-trips.
        let se_cases = [
            (
                COMPOSITE_RECURRENCE_CHUNK_WU,
                vec![keys(), tokens(d), gates(), gates()],
                vec![tokens(d), tokens(d), tokens(64)],
                vec![],
            ),
            (
                COMPOSITE_RECURRENCE_CHUNK_H,
                vec![keys(), tokens(d), tokens(d), gates(), state()],
                vec![chunks(), tokens(d), state()],
                vec![("has_state_in", AttrValue::Bool(true)), ("has_state_out", AttrValue::Bool(true))],
            ),
            (
                COMPOSITE_RECURRENCE_CHUNK_O,
                vec![keys(), keys(), tokens(d), chunks(), gates()],
                vec![tokens(d)],
                vec![],
            ),
            (
                COMPOSITE_RECURRENCE_CHUNK_WU_BWD,
                vec![keys(), tokens(d), gates(), gates(), tokens(64), tokens(d), tokens(d)],
                vec![tokens(d), tokens(d), gates(), gates()],
                vec![("step_decay", AttrValue::Bool(true))],
            ),
            (
                COMPOSITE_RECURRENCE_CHUNK_BWD_DQ_DH,
                vec![keys(), keys(), tokens(d), tokens(d), gates()],
                vec![chunks(), state(), tokens(d)],
                vec![("delta_rule", AttrValue::Bool(true)), ("q_scale", AttrValue::F64(0.5))],
            ),
            (
                COMPOSITE_RECURRENCE_CHUNK_BWD_WY_KEY,
                vec![keys(), keys(), tokens(d), tokens(d), chunks(), chunks(), tokens(d), gates()],
                vec![tokens(d), tokens(d), tokens(d), gates()],
                vec![("delta_rule", AttrValue::Bool(true)), ("step_decay", AttrValue::Bool(true))],
            ),
        ];
        for (name, operands, results, extra) in se_cases {
            let mut req = request(name, operands, results, false);
            req.attrs.extend(extra.into_iter().map(|(k, v)| (k.into(), v)));
            req.attrs.push(("step_exponents".into(), AttrValue::Bool(true)));
            let PlanOutcome::Accepted(plan) = plan_region(&req).unwrap() else {
                panic!("step_exponents=true {name} must be accepted");
            };
            let decoded = Stage4RecurrencePlan::decode(&plan.backend_config).unwrap();
            assert!(decoded.step_exponents);
            assert_eq!(decoded.encode().unwrap(), plan.backend_config);
            let sym_se = compile_planned(&req, &plan).entry_symbol;
            let mut plain = req.clone();
            plain.attrs.retain(|(k, _)| k != "step_exponents");
            let PlanOutcome::Accepted(p_plan) = plan_region(&plain).unwrap() else {
                panic!("plain {name} must be accepted");
            };
            assert_ne!(sym_se, compile_planned(&plain, &p_plan).entry_symbol, "{name} _se symbol must differ");
        }
        // Combined `whole=true` + `step_exponents=true` (`extra == 3`).
        let mut both = request(
            COMPOSITE_RECURRENCE_CHUNK_O,
            vec![keys(), keys(), tokens(d), chunks(), gates()],
            vec![tokens(d), scores_f32()],
            false,
        );
        both.attrs.extend([
            ("score_tape".into(), AttrValue::Bool(true)),
            ("whole".into(), AttrValue::Bool(true)),
            ("step_exponents".into(), AttrValue::Bool(true)),
        ]);
        let PlanOutcome::Accepted(both_plan) = plan_region(&both).unwrap() else {
            panic!("whole + step_exponents ChunkFwdO must be accepted");
        };
        let both_dec = Stage4RecurrencePlan::decode(&both_plan.backend_config).unwrap();
        assert!(both_dec.whole && both_dec.step_exponents);
        assert_eq!(both_dec.encode().unwrap(), both_plan.backend_config);
        compile_planned(&both, &both_plan);
        // Reject `step_exponents=true` without `step_decay=true` on `ChunkBwdWyKey` and `ChunkWuBwd`,
        // and reject `step_exponents=true` on `per_key_dim`.
        let mut bad_wy = request(
            COMPOSITE_RECURRENCE_CHUNK_BWD_WY_KEY,
            vec![keys(), keys(), tokens(d), tokens(d), chunks(), chunks(), gates()],
            vec![tokens(d), tokens(d), gates()],
            false,
        );
        bad_wy.attrs.extend([
            ("delta_rule".into(), AttrValue::Bool(false)),
            ("step_exponents".into(), AttrValue::Bool(true)),
        ]);
        assert!(!matches!(plan_region(&bad_wy), Ok(PlanOutcome::Accepted(_))), "wy_key step_exponents requires step_decay");
        let mut bad_wub = request(
            COMPOSITE_RECURRENCE_CHUNK_WU_BWD,
            vec![keys(), tokens(d), gates(), gates(), tokens(64), tokens(d), tokens(d)],
            vec![tokens(d), tokens(d), gates(), gates()],
            false,
        );
        bad_wub.attrs.push(("step_exponents".into(), AttrValue::Bool(true)));
        assert!(!matches!(plan_region(&bad_wub), Ok(PlanOutcome::Accepted(_))), "wu_bwd step_exponents requires step_decay");
        let mut bad_pkd = pkd_req(
            COMPOSITE_RECURRENCE_CHUNK_O,
            vec![keys(), keys(), tokens(d), chunks(), g_pkd()],
            vec![tokens(d)],
            false,
            &[("step_exponents", AttrValue::Bool(true))],
        );
        assert!(!matches!(plan_region(&bad_pkd), Ok(PlanOutcome::Accepted(_))), "step_exponents rejects per_key_dim");
        bad_pkd.attrs[0] = ("decay".into(), AttrValue::Str("none".into()));
        bad_pkd.operands.pop();
        assert!(!matches!(plan_region(&bad_pkd), Ok(PlanOutcome::Accepted(_))), "step_exponents rejects decay=none");

        // Linear-rule `has_write_gate=true` on `ChunkFwdO` and `ChunkBwdWyKey` (both BF16 and
        // `whole=true`, with `step_exponents=true` + `step_decay=true`), wire round-trip, and
        // symbol disambiguation from ungated launches.
        for whole in [false, true] {
            let mut o_g = request(
                COMPOSITE_RECURRENCE_CHUNK_O,
                vec![keys(), keys(), tokens(d), chunks(), gates(), gates()],
                vec![tokens(d)],
                false,
            );
            o_g.attrs.extend([
                ("delta_rule".into(), AttrValue::Bool(false)),
                ("has_write_gate".into(), AttrValue::Bool(true)),
                ("step_exponents".into(), AttrValue::Bool(true)),
                ("whole".into(), AttrValue::Bool(whole)),
            ]);
            let PlanOutcome::Accepted(o_plan) = plan_region(&o_g).unwrap() else {
                panic!("gated ChunkFwdO whole={whole} must be accepted");
            };
            let o_dec = Stage4RecurrencePlan::decode(&o_plan.backend_config).unwrap();
            assert!(o_dec.gated && !o_dec.delta_rule && o_dec.whole == whole && o_dec.step_exponents);
            assert_eq!(o_dec.encode().unwrap(), o_plan.backend_config);
            compile_planned(&o_g, &o_plan);

            let mut wy_g = request(
                COMPOSITE_RECURRENCE_CHUNK_BWD_WY_KEY,
                vec![keys(), keys(), tokens(d), tokens(d), chunks(), chunks(), gates(), gates()],
                vec![tokens(d), tokens(d), gates()],
                false,
            );
            wy_g.attrs.extend([
                ("delta_rule".into(), AttrValue::Bool(false)),
                ("has_write_gate".into(), AttrValue::Bool(true)),
                ("step_decay".into(), AttrValue::Bool(true)),
                ("step_exponents".into(), AttrValue::Bool(true)),
                ("whole".into(), AttrValue::Bool(whole)),
            ]);
            let PlanOutcome::Accepted(wy_plan) = plan_region(&wy_g).unwrap() else {
                panic!("gated ChunkBwdWyKey whole={whole} must be accepted");
            };
            let wy_dec = Stage4RecurrencePlan::decode(&wy_plan.backend_config).unwrap();
            assert!(wy_dec.gated && !wy_dec.delta_rule && wy_dec.whole == whole && wy_dec.step_decay && wy_dec.step_exponents);
            assert_eq!(wy_dec.encode().unwrap(), wy_plan.backend_config);
            let sym_gated = compile_planned(&wy_g, &wy_plan).entry_symbol;
            let mut wy_plain = wy_g.clone();
            wy_plain.attrs.retain(|(k, _)| k != "has_write_gate");
            wy_plain.operands.remove(6);
            let PlanOutcome::Accepted(wy_pplan) = plan_region(&wy_plain).unwrap() else {
                panic!("ungated ChunkBwdWyKey whole={whole} must be accepted");
            };
            assert_ne!(sym_gated, compile_planned(&wy_plain, &wy_pplan).entry_symbol, "gated wy_key symbol must differ");
        }

        // P0 21586: `tapes_only=true` on `rime.recurrence_chunk_o` (KDA `per_key_dim` `(scores, qg)`
        // and `per_head` `scores` only): omits `v_new`, `h_chunks`, `out`, round-trips RXR4 bit 2,
        // and declines invalid flag combinations.
        let o_tapes_kda = pkd_req(
            COMPOSITE_RECURRENCE_CHUNK_O,
            vec![keys(), keys(), g_pkd()],
            vec![tokens(64), tokens(d)],
            false,
            &[
                ("score_tape", AttrValue::Bool(true)),
                ("query_tape", AttrValue::Bool(true)),
                ("tapes_only", AttrValue::Bool(true)),
            ],
        );
        let PlanOutcome::Accepted(tk_plan) = plan_region(&o_tapes_kda).unwrap() else {
            panic!("tapes_only KDA ChunkFwdO must be accepted");
        };
        let tk_dec = Stage4RecurrencePlan::decode(&tk_plan.backend_config).unwrap();
        assert!(tk_dec.tapes_only && tk_dec.score_tape && tk_dec.prescaled.query && !tk_dec.token_tape);
        assert_eq!(tk_dec.encode().unwrap(), tk_plan.backend_config);
        let tk_comp = compile_planned(&o_tapes_kda, &tk_plan);
        assert_eq!(tk_comp.grid_dims[2], 1, "tapes_only must never split value stripes");

        let mut o_tapes_ph = request(
            COMPOSITE_RECURRENCE_CHUNK_O,
            vec![keys(), keys(), gates()],
            vec![tokens(64)],
            false,
        );
        o_tapes_ph.attrs.extend([
            ("score_tape".into(), AttrValue::Bool(true)),
            ("tapes_only".into(), AttrValue::Bool(true)),
        ]);
        let PlanOutcome::Accepted(tph_plan) = plan_region(&o_tapes_ph).unwrap() else {
            panic!("tapes_only PerHead ChunkFwdO must be accepted");
        };
        compile_planned(&o_tapes_ph, &tph_plan);

        let mut bad_tapes = o_tapes_ph.clone();
        bad_tapes.attrs.retain(|(k, _)| k != "score_tape");
        assert!(!matches!(plan_region(&bad_tapes), Ok(PlanOutcome::Accepted(_))), "tapes_only requires score_tape");
    }
}
