//! Stage 5.2 in-process XLA:GPU bridge for the Stage 4 `rows` direct PTX kernel family
//! (`#![forbid(unsafe_code)]`).
//!
//! Routes `stablehlo.composite` calls (`rime.row_norm_fwd`, `rime.row_norm_bwd`, `rime.swiglu`,
//! `rime.mhc_collapsed_norm`, `rime.mhc_stream_mix`, `rime.sinkhorn`, `rime.mixed_sources`,
//! `rime.block_quantize`, `rime.router`, `rime.gather_row`) through `rime-ptx`'s hardware-derived
//! `rows` emitters and certifies every operand, result, scalar parameter, alias, and launch
//! geometry against the emitted `FormalKernelAbi` (`FormalKernelAbi::eval_launch`)
//! before returning a [`CompileKernelResponse`] for `xla::gpu::CustomKernelThunk`.

#![forbid(unsafe_code)]

use rime_facts::TargetSm;
use rime_ptx::codegen::certify::EmitError;
use rime_ptx::codegen::cost::{
    RowPriceSpec, block_quantize_price_opts, cheapest_row_spec, gated_read_price_opts,
    row_norm_price_opts, row_plan_seconds,
};
use rime_ptx::codegen::hooks::{Dtype as HookDtype, Program};
use rime_ptx::codegen::ir::GeneratedKernel;
use rime_ptx::codegen::legalize::NvidiaTargetFacts;
use rime_ptx::codegen::reduction::ReductionIoDType;
use rime_ptx::codegen::rows::scan::{
    ScanDType, ScanExtOp, ScanMode, ScanTerms, emit_channel_scan_with_mode,
    plan_channel_scan_with_mode, validate_scan_mode,
};
use rime_ptx::codegen::rows::{
    BlockQuantFormat, BlockQuantizeOptions, BlockQuantizeSpec, ChunkedPrefixScanSpec,
    CollapsedHookOut, CollapsedHooks, CrossPassBlendSpec, DepthReadSpec, ExpertOrderSpec,
    GateActivation, GateForm, GatedReadHooks, GatedReadSpec, GatherRowKind, GatherRowSpec,
    L2ClipSpec, MhcCollapsedNormSpec, MhcCollapsedOptions, MhcStreamMixOptions, MhcStreamMixSpec,
    MixedSourcesKind, MixedSourcesOptions, MixedSourcesSpec, PagedKvWriteSpec, PairRmsNormSpec,
    PlannedRowKernel, PrefixScanOp, ResidualMode, RouterGroupScore, RouterOptions, RouterScore,
    RouterSpec, RowChainOp, RowChainReduce, RowChainSpec, RowMapOut, RowMapSpec, RowNormEpilogue,
    RowNormKind, RowNormOperands, RowNormPriceOpts, RowNormSpec, RowSpecError, SinkhornSpec,
    StreamMixKind, SwigluLayout, SwigluSpec, TopKMaskSpec, cross_pass_blend_layout,
    depth_read_layout, emit_block_quantize_ptx_with_options,
    emit_chunked_prefix_scan_ptx_with_mode, emit_cross_pass_blend_ptx_with_facts,
    emit_depth_read_ptx_with_facts, emit_expert_order_ptx_with_facts,
    emit_gated_read_ptx_with_facts, emit_gather_row_ptx_with_facts, emit_l2_clip_ptx_with_facts,
    emit_mhc_collapsed_norm_ptx_with_options, emit_mhc_stream_mix_ptx_with_options,
    emit_mixed_sources_ptx_with_options, emit_paged_kv_write_ptx_with_facts,
    emit_pair_rms_norm_ptx_with_facts, emit_router_ptx_with_options, emit_row_chain_ptx_with_facts,
    emit_row_map_ptx_with_facts, emit_row_norm_bwd_ptx_with_operands,
    emit_row_norm_fwd_ptx_with_operands, emit_sinkhorn_ptx_with_facts, emit_swiglu_ptx_with_facts,
    emit_top_k_mask_ptx_with_facts, expert_order_layout, l2_clip_layout, paged_kv_write_layout,
    pair_rms_norm_layout, parse_row_chain_ops, plan_block_quantize_with_options,
    plan_chunked_prefix_scan_with_mode, plan_cross_pass_blend_with_facts,
    plan_depth_read_with_facts, plan_expert_order_with_facts, plan_gated_read_with_facts,
    plan_gather_row_with_facts, plan_l2_clip_with_facts, plan_mhc_collapsed_norm_with_options,
    plan_mhc_stream_mix_with_options, plan_mixed_sources_with_options,
    plan_paged_kv_write_with_facts, plan_pair_rms_norm_with_facts, plan_router_with_options,
    plan_row_chain_with_facts, plan_row_map_with_facts, plan_row_norm_bwd_with_operands,
    plan_row_norm_fwd_with_operands, plan_sinkhorn_with_facts, plan_swiglu_with_facts,
    plan_top_k_mask_with_facts, row_map_price_opts, validate_row_chain_ops,
    validate_row_chain_spec,
};

use crate::plan::{PlanOutcome, PlanResult};
use crate::compile::CompiledKernel;
use crate::stage4_bridge::{
    AttrMap, PlanCursor, WireCodec, check_compile_target, check_plan_target, device_facts,
    emission_failure, emit_reason, finalize_stage4_compile, finalize_stage4_plan_abi,
    pack_flags_u8, pack_flags_u16, read_plan_header, wire_dtype_to_io_dtype, wire_enum,
    write_plan_header, write_wire,
};
use crate::wire::{CompileKernelRequest, OutputAlias, RegionPlanRequest, TensorDesc};
use crate::XlaError;

/// Binary magic header for encoded Stage 4 `rows` kernel plans in `HloCustomCallInstruction`.
pub const MAGIC_STAGE4_ROWS_PLAN: &[u8; 4] = b"RXS4";

pub use crate::schema::{
    COMPOSITE_BLOCK_QUANTIZE, COMPOSITE_CHUNKED_PREFIX_SCAN, COMPOSITE_CROSS_PASS_BLEND,
    COMPOSITE_DEPTH_READ, COMPOSITE_EXPERT_ORDER, COMPOSITE_GATED_READ, COMPOSITE_GATHER_ROW,
    COMPOSITE_L2_CLIP, COMPOSITE_MHC_COLLAPSED_NORM, COMPOSITE_MHC_STREAM_MIX,
    COMPOSITE_MIXED_SOURCES, COMPOSITE_PAGED_KV_WRITE, COMPOSITE_PAIR_RMS_NORM, COMPOSITE_ROUTER,
    COMPOSITE_ROW_CHAIN, COMPOSITE_ROW_MAP, COMPOSITE_ROW_NORM_BWD, COMPOSITE_ROW_NORM_FWD,
    COMPOSITE_SINKHORN, COMPOSITE_SWIGLU, COMPOSITE_TOP_K_MASK,
};

/// Returns whether `composite_name` belongs to the Stage 4 `rows` XLA composite family.
pub fn is_rows_composite(composite_name: &str) -> bool {
    crate::schema::schema_for(composite_name)
        .is_some_and(|s| s.family == crate::schema::CompositeFamily::Rows)
}

fn parse_io_dtype_attr(s: &str) -> Result<ReductionIoDType, String> {
    match s {
        "bf16" | "bfloat16" => Ok(ReductionIoDType::Bf16),
        "f16" | "float16" => Ok(ReductionIoDType::F16),
        "f32" | "float32" => Ok(ReductionIoDType::F32),
        other => Err(format!("unsupported row_chain dtype {other:?}")),
    }
}

wire_enum!(RowNormKind, "RowNormKind" => {
    0 => RowNormKind::RmsNorm,
    1 => RowNormKind::LayerNorm,
});
wire_enum!(ResidualMode, "ResidualMode" => {
    0 => ResidualMode::None,
    1 => ResidualMode::Add,
    2 => ResidualMode::Injected,
});
wire_enum!(GateForm, "GateForm" => {
    0 => GateForm::None,
    1 => GateForm::GateAfter,
    2 => GateForm::GateAfterRounded,
    3 => GateForm::GateFirst,
    4 => GateForm::GateFirstRounded,
});
wire_enum!(GateActivation, "GateActivation" => {
    0 => GateActivation::Silu,
    1 => GateActivation::Sigmoid,
});
wire_enum!(RowNormEpilogue, "RowNormEpilogue" => {
    0 => RowNormEpilogue::Plain,
    1 => RowNormEpilogue::RowQuantizeFp8E4M3,
    2 => RowNormEpilogue::StatsOnly,
});
wire_enum!(SwigluLayout, "SwigluLayout" => {
    0 => SwigluLayout::Apart,
    1 => SwigluLayout::Packed,
});
wire_enum!(StreamMixKind, "StreamMixKind" => {
    0 => StreamMixKind::MemoryBlend,
    1 => StreamMixKind::MhcResidualMix,
});
wire_enum!(MixedSourcesKind, "MixedSourcesKind" => {
    0 => MixedSourcesKind::Anchored,
    1 => MixedSourcesKind::Mixture,
});
wire_enum!(RouterScore, "RouterScore" => {
    0 => RouterScore::Softmax,
    1 => RouterScore::Sigmoid,
    2 => RouterScore::SqrtSoftplus,
});
wire_enum!(GatherRowKind, "GatherRowKind" => {
    0 => GatherRowKind::GatherSum,
    1 => GatherRowKind::GatherDot,
});
wire_enum!(BlockQuantFormat, "BlockQuantFormat" => {
    0 => BlockQuantFormat::MxFp8,
    1 => BlockQuantFormat::NvFp4,
});
wire_enum!(PrefixScanOp, "PrefixScanOp" => {
    0 => PrefixScanOp::Add,
    1 => PrefixScanOp::Mul,
    2 => PrefixScanOp::LogSumExp,
    3 => PrefixScanOp::Affine,
});

macro_rules! row_chain_op_codec {
    (
        unit: { $($utag:literal => $uvar:ident),+ $(,)? },
        u8_arg: { $($btag:literal => $bvar:ident),+ $(,)? },
        u32_arg: { $($wtag:literal => $wvar:ident),+ $(,)? },
        clamp: $ctag:literal => $cvar:ident,
    ) => {
        impl WireCodec for RowChainOp {
            fn wire_encode(&self, out: &mut Vec<u8>) -> Result<(), XlaError> {
                match *self {
                    $(RowChainOp::$uvar => out.push($utag),)+
                    $(RowChainOp::$bvar(v) => {
                        out.push($btag);
                        write_wire(out, &v)?;
                    })+
                    $(RowChainOp::$wvar(v) => {
                        out.push($wtag);
                        write_wire(out, &v)?;
                    })+
                    RowChainOp::$cvar { lo_bits, hi_bits } => {
                        out.push($ctag);
                        write_wire(out, &lo_bits)?;
                        write_wire(out, &hi_bits)?;
                    }
                }
                Ok(())
            }

            fn wire_decode(cur: &mut PlanCursor<'_>) -> Result<Self, XlaError> {
                match cur.read_u8()? {
                    $($utag => Ok(RowChainOp::$uvar),)+
                    $($btag => Ok(RowChainOp::$bvar(cur.read_u8()?)),)+
                    $($wtag => Ok(RowChainOp::$wvar(cur.read_u32()?)),)+
                    $ctag => Ok(RowChainOp::$cvar {
                        lo_bits: cur.read_u32()?,
                        hi_bits: cur.read_u32()?,
                    }),
                    other => Err(XlaError::Wire(format!("unknown RowChainOp tag {other}"))),
                }
            }
        }
    };
}

row_chain_op_codec!(
    unit: {
        5 => Silu,
        6 => Sigmoid,
        7 => Gelu,
        8 => Tanh,
        9 => ReluSq,
        10 => Neg,
        11 => Abs,
        12 => Exp2,
        14 => CastRoundIo,
        16 => PreSubRed,
        17 => PreDivRed,
    },
    u8_arg: {
        0 => AddSide,
        1 => SubSide,
        2 => MulSide,
        15 => TeeAuxOut,
    },
    u32_arg: {
        3 => ScaleConst,
        4 => BiasConst,
    },
    clamp: 13 => Clamp,
);

fn encode_row_chain_ops(out: &mut Vec<u8>, ops: &[RowChainOp]) -> Result<(), XlaError> {
    let count = u16::try_from(ops.len())
        .map_err(|_| XlaError::Wire(format!("RowChain op count {} exceeds u16::MAX", ops.len())))?;
    write_wire(out, &count)?;
    for op in ops {
        write_wire(out, op)?;
    }
    Ok(())
}

/// Structurally decodes a wire `RowChainOp` sequence without allocating from an untrusted count.
/// Semantic invariants are enforced once via `validate_row_chain_ops`.
fn decode_row_chain_ops(cur: &mut PlanCursor<'_>) -> Result<Vec<RowChainOp>, XlaError> {
    let count = usize::from(cur.read_u16()?);
    if count > cur.remaining() {
        return Err(XlaError::Wire(format!(
            "RowChain op count {count} exceeds remaining {} bytes",
            cur.remaining()
        )));
    }
    let mut ops = Vec::with_capacity(count);
    for _ in 0..count {
        ops.push(cur.read_wire()?);
    }
    Ok(ops)
}

fn encode_collapsed_cotangent(
    out: &mut Vec<u8>,
    prog: &Program,
    outs: &[CollapsedHookOut],
    label: &str,
) -> Result<(), XlaError> {
    write_wire(out, prog)?;
    let n_outs = u8::try_from(outs.len())
        .map_err(|_| XlaError::Wire(format!("{label} hook_outs count exceeds u8")))?;
    out.push(n_outs);
    for o in outs {
        out.push(collapsed_hook_out_tag(*o));
    }
    Ok(())
}

fn decode_collapsed_cotangent(
    cur: &mut PlanCursor<'_>,
    streams_or_ways: u32,
    label: &str,
) -> Result<(Program, Vec<CollapsedHookOut>), XlaError> {
    let prog: Program = cur.read_wire()?;
    let n_outs = usize::from(cur.read_u8()?);
    let tags = cur.read_bytes_bounded(n_outs, label)?;
    let outs = CollapsedHookOut::from_tags(&tags, &prog, streams_or_ways).map_err(XlaError::Wire)?;
    Ok((prog, outs))
}

const TAG_ROW_NORM: u8 = 1;
const TAG_SWIGLU: u8 = 2;
const TAG_MHC_COLLAPSED: u8 = 3;
const TAG_MHC_STREAM_MIX: u8 = 4;
const TAG_SINKHORN: u8 = 5;
const TAG_MIXED_SOURCES: u8 = 6;
const TAG_ROUTER: u8 = 7;
const TAG_GATHER_ROW: u8 = 8;
const TAG_BLOCK_QUANTIZE: u8 = 9;
const TAG_TOP_K_MASK: u8 = 10;
const TAG_CHUNKED_PREFIX_SCAN: u8 = 11;
const TAG_ROW_CHAIN: u8 = 12;
const TAG_GATED_READ: u8 = 13;
const TAG_ROW_MAP: u8 = 14;
const TAG_EXPERT_ORDER: u8 = 15;
const TAG_L2_CLIP: u8 = 16;
const TAG_PAGED_KV_WRITE: u8 = 17;
const TAG_DEPTH_READ: u8 = 18;
const TAG_PAIR_RMS_NORM: u8 = 19;
const TAG_CROSS_PASS_BLEND: u8 = 20;

fn hook_dtype_to_io_dtype(dt: HookDtype) -> Option<ReductionIoDType> {
    match dt {
        HookDtype::Bf16 => Some(ReductionIoDType::Bf16),
        HookDtype::F16 => Some(ReductionIoDType::F16),
        HookDtype::F32 => Some(ReductionIoDType::F32),
        HookDtype::F8E4M3
        | HookDtype::F8E5M2
        | HookDtype::F8E8M0
        | HookDtype::Pred
        | HookDtype::U8
        | HookDtype::U32 => None,
    }
}

fn collapsed_hook_out_tag(out: CollapsedHookOut) -> u8 {
    match out {
        CollapsedHookOut::Row(_) => 0,
        CollapsedHookOut::Parted(_) => 1,
        CollapsedHookOut::RowSums(_) => 2,
    }
}

/// Owned operand/hook modifiers carried inside [`Stage4RowsPlan::RowNorm`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RowNormPlanOpts {
    pub out_dtype: Option<ReductionIoDType>,
    pub weight_dtype: Option<ReductionIoDType>,
    pub gate_dtype: Option<ReductionIoDType>,
    pub branch_dtype: Option<ReductionIoDType>,
    pub has_total: bool,
    pub emit_msq: bool,
    pub stat_is_inv: bool,
    pub epilogue_hook: Option<Program>,
    pub cotangent: Option<Program>,
    pub omit_dx: bool,
}

/// Owned option modifiers carried inside [`Stage4RowsPlan::BlockQuantize`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockQuantizePlanOpts {
    pub prologue: Option<Program>,
    pub input_parts: u32,
    pub decoded_dtype: Option<ReductionIoDType>,
    pub kept_dtype: Option<ReductionIoDType>,
    pub scale_group_blocks: u32,
    pub slices: Vec<u8>,
    pub slice_planes: bool,
    pub per_row_46_mae: bool,
    pub row_width_hint: u32,
    pub ceil_pow2_scale: bool,
}

impl Default for BlockQuantizePlanOpts {
    fn default() -> Self {
        Self {
            prologue: None,
            input_parts: 1,
            decoded_dtype: None,
            kept_dtype: None,
            scale_group_blocks: 1,
            slices: Vec::new(),
            slice_planes: false,
            per_row_46_mae: false,
            row_width_hint: 0,
            ceil_pow2_scale: false,
        }
    }
}

/// Canonical serialized Stage 4 `rows` kernel plan carried inside `backend_config` (`"RXS4"`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Stage4RowsPlan {
    RowNorm {
        spec: RowNormSpec,
        backward: bool,
        eps_bits: u32,
        opts: RowNormPlanOpts,
    },
    Swiglu {
        spec: SwigluSpec,
    },
    MhcCollapsedNorm {
        spec: MhcCollapsedNormSpec,
        opts: MhcCollapsedOptions,
        eps_bits: u32,
        formed: Option<Program>,
        epilogue: Option<Program>,
        cotangent: Option<(Program, Vec<CollapsedHookOut>)>,
    },
    MhcStreamMix {
        spec: MhcStreamMixSpec,
        emit_squares: bool,
    },
    Sinkhorn {
        spec: SinkhornSpec,
        eps_bits: u32,
    },
    MixedSources {
        spec: MixedSourcesSpec,
        opts: MixedSourcesOptions,
        eps_bits: u32,
    },
    GatedRead {
        spec: GatedReadSpec,
        streams_prologue: Option<Program>,
        cotangent: Option<(Program, Vec<CollapsedHookOut>)>,
    },
    BlockQuantize {
        spec: BlockQuantizeSpec,
        tensor_scale_bits: Option<u32>,
        opts: BlockQuantizePlanOpts,
    },
    Router {
        spec: RouterSpec,
        opts: RouterOptions,
    },
    ExpertOrder {
        spec: ExpertOrderSpec,
    },
    L2Clip {
        spec: L2ClipSpec,
        threshold_bits: u32,
        eps_bits: u32,
    },
    PagedKvWrite {
        spec: PagedKvWriteSpec,
    },
    DepthRead {
        spec: DepthReadSpec,
        eps_bits: u32,
    },
    PairRmsNorm {
        spec: PairRmsNormSpec,
        eps_bits: u32,
    },
    CrossPassBlend {
        spec: CrossPassBlendSpec,
        eps_bits: u32,
    },
    GatherRow {
        spec: GatherRowSpec,
    },
    TopKMask {
        spec: TopKMaskSpec,
    },
    ChunkedPrefixScan {
        spec: ChunkedPrefixScanSpec,
        mode: ScanMode,
        channels: Option<ScanTerms>,
    },
    RowChain {
        spec: RowChainSpec,
        pre_ops: Vec<RowChainOp>,
        post_ops: Vec<RowChainOp>,
    },
    RowMap {
        spec: RowMapSpec,
        program: Program,
        outputs: Vec<RowMapOut>,
    },
}

enum RowsDispatch<'a> {
    RowNormFwd(RowNormSpec, RowNormOperands<'a>),
    RowNormBwd(RowNormSpec, RowNormOperands<'a>),
    Swiglu(SwigluSpec),
    MhcCollapsedNorm(MhcCollapsedNormSpec, MhcCollapsedOptions, CollapsedHooks<'a>),
    MhcStreamMix(MhcStreamMixSpec, MhcStreamMixOptions),
    Sinkhorn(SinkhornSpec),
    MixedSources(MixedSourcesSpec, MixedSourcesOptions),
    GatedRead(GatedReadSpec, GatedReadHooks<'a>),
    BlockQuantize(BlockQuantizeSpec, BlockQuantizeOptions<'a>),
    Router(RouterSpec, RouterOptions),
    ExpertOrder(ExpertOrderSpec),
    L2Clip(L2ClipSpec),
    PagedKvWrite(PagedKvWriteSpec),
    DepthRead(DepthReadSpec),
    PairRmsNorm(PairRmsNormSpec),
    CrossPassBlend(CrossPassBlendSpec),
    GatherRow(GatherRowSpec),
    TopKMask(TopKMaskSpec),
    ChannelScan(ChunkedPrefixScanSpec, ScanMode, ScanTerms),
    ChunkedPrefixScan(ChunkedPrefixScanSpec, ScanMode),
    RowChain(RowChainSpec, &'a [RowChainOp], &'a [RowChainOp]),
    RowMap(RowMapSpec, &'a Program, &'a [RowMapOut]),
}

impl Stage4RowsPlan {
    pub const fn composite_name(&self) -> &'static str {
        match self {
            Self::RowNorm { backward: false, .. } => COMPOSITE_ROW_NORM_FWD,
            Self::RowNorm { backward: true, .. } => COMPOSITE_ROW_NORM_BWD,
            Self::Swiglu { .. } => COMPOSITE_SWIGLU,
            Self::MhcCollapsedNorm { .. } => COMPOSITE_MHC_COLLAPSED_NORM,
            Self::MhcStreamMix { .. } => COMPOSITE_MHC_STREAM_MIX,
            Self::Sinkhorn { .. } => COMPOSITE_SINKHORN,
            Self::MixedSources { .. } => COMPOSITE_MIXED_SOURCES,
            Self::GatedRead { .. } => COMPOSITE_GATED_READ,
            Self::BlockQuantize { .. } => COMPOSITE_BLOCK_QUANTIZE,
            Self::Router { .. } => COMPOSITE_ROUTER,
            Self::ExpertOrder { .. } => COMPOSITE_EXPERT_ORDER,
            Self::L2Clip { .. } => COMPOSITE_L2_CLIP,
            Self::PagedKvWrite { .. } => COMPOSITE_PAGED_KV_WRITE,
            Self::DepthRead { .. } => COMPOSITE_DEPTH_READ,
            Self::PairRmsNorm { .. } => COMPOSITE_PAIR_RMS_NORM,
            Self::CrossPassBlend { .. } => COMPOSITE_CROSS_PASS_BLEND,
            Self::GatherRow { .. } => COMPOSITE_GATHER_ROW,
            Self::TopKMask { .. } => COMPOSITE_TOP_K_MASK,
            Self::ChunkedPrefixScan { .. } => COMPOSITE_CHUNKED_PREFIX_SCAN,
            Self::RowChain { .. } => COMPOSITE_ROW_CHAIN,
            Self::RowMap { .. } => COMPOSITE_ROW_MAP,
        }
    }

    pub const fn target_sm(&self) -> TargetSm {
        match self {
            Self::RowNorm { spec, .. } => spec.target_sm,
            Self::Swiglu { spec } => spec.target_sm,
            Self::MhcCollapsedNorm { spec, .. } => spec.target_sm,
            Self::MhcStreamMix { spec, .. } => spec.target_sm,
            Self::Sinkhorn { spec, .. } => spec.target_sm,
            Self::MixedSources { spec, .. } => spec.target_sm,
            Self::GatedRead { spec, .. } => spec.target_sm,
            Self::BlockQuantize { spec, .. } => spec.target_sm,
            Self::Router { spec, .. } => spec.target_sm,
            Self::ExpertOrder { spec } => spec.target_sm,
            Self::L2Clip { spec, .. } => spec.target_sm,
            Self::PagedKvWrite { spec } => spec.target_sm,
            Self::DepthRead { spec, .. } => spec.target_sm,
            Self::PairRmsNorm { spec, .. } => spec.target_sm,
            Self::CrossPassBlend { spec, .. } => spec.target_sm,
            Self::GatherRow { spec } => spec.target_sm,
            Self::TopKMask { spec } => spec.target_sm,
            Self::ChunkedPrefixScan { spec, .. } => spec.target_sm,
            Self::RowChain { spec, .. } => spec.target_sm,
            Self::RowMap { spec, .. } => spec.target_sm,
        }
    }

    pub const fn uses_pdl(&self) -> bool {
        match self {
            Self::RowNorm { spec, .. } => spec.uses_pdl,
            Self::Swiglu { spec } => spec.uses_pdl,
            Self::MhcCollapsedNorm { spec, .. } => spec.uses_pdl,
            Self::MhcStreamMix { spec, .. } => spec.uses_pdl,
            Self::Sinkhorn { spec, .. } => spec.uses_pdl,
            Self::MixedSources { spec, .. } => spec.uses_pdl,
            Self::GatedRead { spec, .. } => spec.uses_pdl,
            Self::BlockQuantize { spec, .. } => spec.uses_pdl,
            Self::Router { spec, .. } => spec.uses_pdl,
            Self::ExpertOrder { spec } => spec.uses_pdl,
            Self::L2Clip { spec, .. } => spec.uses_pdl,
            Self::PagedKvWrite { spec } => spec.uses_pdl,
            Self::DepthRead { spec, .. } => spec.uses_pdl,
            Self::PairRmsNorm { spec, .. } => spec.uses_pdl,
            Self::CrossPassBlend { spec, .. } => spec.uses_pdl,
            Self::GatherRow { spec } => spec.uses_pdl,
            Self::TopKMask { spec } => spec.uses_pdl,
            Self::ChunkedPrefixScan { spec, .. } => spec.uses_pdl,
            Self::RowChain { spec, .. } => spec.uses_pdl,
            Self::RowMap { spec, .. } => spec.uses_pdl,
        }
    }

    pub fn scalar_f32_bits(&self) -> Vec<u32> {
        match self {
            Self::RowNorm {
                backward: false,
                eps_bits,
                ..
            }
            | Self::MhcCollapsedNorm {
                spec: MhcCollapsedNormSpec { backward: false, .. },
                eps_bits,
                ..
            }
            | Self::Sinkhorn { eps_bits, .. }
            | Self::MixedSources { eps_bits, .. }
            | Self::DepthRead { eps_bits, .. }
            | Self::PairRmsNorm { eps_bits, .. }
            | Self::CrossPassBlend { eps_bits, .. } => vec![*eps_bits],
            Self::L2Clip { threshold_bits, eps_bits, .. } => vec![*threshold_bits, *eps_bits],
            Self::BlockQuantize {
                tensor_scale_bits, ..
            } => tensor_scale_bits.into_iter().copied().collect(),
            _ => Vec::new(),
        }
    }

    /// Returns `(spec, backward, RowNormOperands)` when `self` is a `RowNorm` plan.
    fn row_norm_operands(&self) -> Option<(RowNormSpec, bool, RowNormOperands<'_>)> {
        let Self::RowNorm { spec, backward, opts, .. } = self else {
            return None;
        };
        Some((
            *spec,
            *backward,
            RowNormOperands {
                out_dtype: opts.out_dtype,
                weight_dtype: opts.weight_dtype,
                gate_dtype: opts.gate_dtype,
                branch_dtype: opts.branch_dtype,
                has_total: !*backward && opts.has_total,
                emit_msq: !*backward && opts.emit_msq,
                stat_is_inv: *backward && opts.stat_is_inv,
                epilogue_hook: opts.epilogue_hook.as_ref(),
                cotangent_hook: backward.then_some(opts.cotangent.as_ref()).flatten(),
                omit_dx: opts.omit_dx,
            },
        ))
    }

    /// Returns `(spec, backward, RowNormPriceOpts)` when `self` is a `RowNorm` plan.
    pub(crate) fn row_norm_price_opts(
        &self,
        rows: u32,
        cols: u32,
    ) -> Option<(RowNormSpec, bool, RowNormPriceOpts)> {
        self.row_norm_operands()
            .map(|(spec, backward, ops)| (spec, backward, row_norm_price_opts(ops, rows, cols)))
    }

    fn threads_per_block_mut(&mut self) -> &mut u32 {
        match self {
            Self::RowNorm { spec, .. } => &mut spec.threads_per_block,
            Self::Swiglu { spec } => &mut spec.threads_per_block,
            Self::MhcCollapsedNorm { spec, .. } => &mut spec.threads_per_block,
            Self::MhcStreamMix { spec, .. } => &mut spec.threads_per_block,
            Self::Sinkhorn { spec, .. } => &mut spec.threads_per_block,
            Self::MixedSources { spec, .. } => &mut spec.threads_per_block,
            Self::GatedRead { spec, .. } => &mut spec.threads_per_block,
            Self::BlockQuantize { spec, .. } => &mut spec.threads_per_block,
            Self::Router { spec, .. } => &mut spec.threads_per_block,
            Self::ExpertOrder { spec } => &mut spec.threads_per_block,
            Self::L2Clip { spec, .. } => &mut spec.threads_per_block,
            Self::PagedKvWrite { spec } => &mut spec.threads_per_block,
            Self::DepthRead { spec, .. } => &mut spec.threads_per_block,
            Self::PairRmsNorm { spec, .. } => &mut spec.threads_per_block,
            Self::CrossPassBlend { spec, .. } => &mut spec.threads_per_block,
            Self::GatherRow { spec } => &mut spec.threads_per_block,
            Self::TopKMask { spec } => &mut spec.threads_per_block,
            Self::ChunkedPrefixScan { spec, .. } => &mut spec.threads_per_block,
            Self::RowChain { spec, .. } => &mut spec.threads_per_block,
            Self::RowMap { spec, .. } => &mut spec.threads_per_block,
        }
    }

    fn price_spec(&self, operands: &[TensorDesc], results: &[TensorDesc]) -> Option<(RowPriceSpec, u32, u32)> {
        let dim_u32 = |t: Option<&TensorDesc>, axis: usize| -> Option<u32> {
            u32::try_from(*t?.dims.get(axis)?).ok().filter(|&v| v > 0)
        };
        let div_u32 = |t: Option<&TensorDesc>, axis: usize, div: u32| -> Option<u32> {
            let d = u64::from(div.max(1));
            let v = *t?.dims.get(axis)?;
            if v == 0 || !v.is_multiple_of(d) {
                return None;
            }
            u32::try_from(v / d).ok().filter(|&q| q > 0)
        };
        let op0 = operands.first();
        let op1 = operands.get(1);
        if matches!(self, Self::RowNorm { .. }) {
            let rows = dim_u32(op0, 0)?;
            let cols = dim_u32(op0, 1)?;
            let (spec, backward, opts) = self.row_norm_price_opts(rows, cols)?;
            let fixed_ctas = if backward && (spec.has_weight || spec.has_bias) {
                let partial_idx = usize::from(!opts.omit_dx)
                    + usize::from(spec.gate_form.is_gated())
                    + usize::from(matches!(spec.residual, ResidualMode::Injected));
                dim_u32(results.get(partial_idx), 0)
            } else {
                None
            };
            return Some((
                RowPriceSpec::RowNorm { spec, backward, fixed_ctas, opts },
                rows,
                cols,
            ));
        }
        match self {
            Self::Swiglu { spec } => {
                let div = if matches!(spec.layout, SwigluLayout::Packed) { 2 } else { 1 };
                Some((RowPriceSpec::Swiglu(*spec), dim_u32(op0, 0)?, div_u32(op0, 1, div)?))
            }
            Self::MhcCollapsedNorm { spec, opts, formed, .. } => {
                let cols = if formed.is_none() {
                    div_u32(op0, 1, spec.streams)?
                } else if spec.backward {
                    dim_u32(op1, 1)?
                } else if spec.has_weight {
                    dim_u32(op1, 0)?
                } else if spec.row_width_hint > 0 {
                    spec.row_width_hint
                } else {
                    return None;
                };
                Some((RowPriceSpec::MhcCollapsedNorm(*spec, *opts), dim_u32(op0, 0)?, cols))
            }
            Self::MhcStreamMix { spec, emit_squares } => Some((
                RowPriceSpec::MhcStreamMix(*spec, MhcStreamMixOptions { emit_squares: *emit_squares }),
                dim_u32(op0, 0)?,
                div_u32(op0, 1, spec.streams)?,
            )),
            Self::Sinkhorn { spec, .. } => Some((
                RowPriceSpec::Sinkhorn(*spec),
                dim_u32(op0, 0)?,
                spec.dim.saturating_mul(spec.dim),
            )),
            Self::MixedSources { spec, opts, .. } => {
                let explicit_n = spec.sources.saturating_sub(u32::from(opts.last_partial));
                let (rows, cols) = if explicit_n > 0 {
                    (dim_u32(op0, 0)?, div_u32(op0, 1, explicit_n)?)
                } else if !opts.is_table_folded() {
                    (dim_u32(op0, 0)?, dim_u32(op0, 1)?)
                } else {
                    let st_idx = 3
                        + usize::from(matches!(spec.kind, MixedSourcesKind::Anchored))
                        + usize::from(spec.has_known)
                        + usize::from(spec.has_valid);
                    let st = operands.get(st_idx);
                    (dim_u32(st, 0)?, dim_u32(st, 1)?)
                };
                Some((RowPriceSpec::MixedSources(*spec, *opts), rows, cols))
            }
            Self::GatedRead {
                spec,
                streams_prologue,
                cotangent,
            } => {
                let rows = dim_u32(op0, 0)?;
                let cols = div_u32(op0, 1, spec.ways)?;
                let hooks = GatedReadHooks {
                    streams_prologue: streams_prologue.as_ref(),
                    cotangent: cotangent.as_ref().map(|(p, o)| (p, o.as_slice())),
                };
                Some((
                    RowPriceSpec::GatedRead(*spec, gated_read_price_opts(hooks, spec.ways, rows, cols)),
                    rows,
                    cols,
                ))
            }
            Self::BlockQuantize { spec, opts, .. } => {
                let (batch, rows, raw_cols) = if spec.batched {
                    (dim_u32(op0, 0)?, dim_u32(op0, 1)?, *op0?.dims.get(2)?)
                } else {
                    (1, dim_u32(op0, 0)?, *op0?.dims.get(1)?)
                };
                let parts = if spec.fused_gated_swiglu { 2u64 } else { u64::from(opts.input_parts.max(1)) };
                if raw_cols == 0 || !raw_cols.is_multiple_of(parts) {
                    return None;
                }
                let cols = u32::try_from(raw_cols / parts).ok()?;
                Some((
                    RowPriceSpec::BlockQuantize {
                        spec: *spec,
                        input_parts: opts.input_parts,
                        decoded_dtype: opts.decoded_dtype,
                        kept_dtype: opts.kept_dtype,
                        scale_group_blocks: opts.scale_group_blocks,
                        prologue: block_quantize_price_opts(opts.prologue.as_ref(), rows, cols)
                            .with_batch_and_slices(batch, &opts.slices)
                            .with_per_row_46(opts.per_row_46_mae, opts.row_width_hint),
                    },
                    rows,
                    cols,
                ))
            }
            Self::Router { spec, opts } => {
                Some((RowPriceSpec::Router(*spec, *opts), dim_u32(op0, 0)?, dim_u32(op0, 1)?))
            }
            Self::ExpertOrder { spec } => {
                Some((RowPriceSpec::ExpertOrder(*spec), spec.slots, spec.experts))
            }
            Self::L2Clip { spec, .. } => {
                Some((RowPriceSpec::L2Clip(*spec), dim_u32(op0, 0)?, dim_u32(op0, 1)?))
            }
            Self::PagedKvWrite { spec } => {
                let n = dim_u32(operands.get(2), 0)?;
                Some((RowPriceSpec::PagedKvWrite(*spec), n, spec.head_dim.max(spec.value_dim)))
            }
            Self::DepthRead { spec, .. } => {
                Some((RowPriceSpec::DepthRead(*spec), dim_u32(op0, 0)?, dim_u32(op0, 2)?))
            }
            Self::PairRmsNorm { spec, .. } => {
                Some((RowPriceSpec::PairRmsNorm(*spec), dim_u32(op0, 1)?, dim_u32(op0, 2)?))
            }
            Self::CrossPassBlend { spec, .. } => {
                Some((RowPriceSpec::CrossPassBlend(*spec), dim_u32(op0, 1)?, dim_u32(op0, 2)?))
            }
            Self::GatherRow { spec } => {
                Some((RowPriceSpec::GatherRow(*spec), dim_u32(op1, 0)?, dim_u32(op0, 1)?))
            }
            Self::TopKMask { spec } => {
                Some((RowPriceSpec::TopKMask(*spec), dim_u32(op0, 0)?, dim_u32(op0, 1)?))
            }
            Self::ChunkedPrefixScan { spec, channels, .. } => {
                let rows = dim_u32(op0, 0)?;
                let cols = dim_u32(op0, 1)?;
                match *channels {
                    Some(terms) => Some((
                        RowPriceSpec::ChannelScan { spec: *spec, terms, channels: dim_u32(op0, 2)? },
                        rows,
                        cols,
                    )),
                    None => Some((RowPriceSpec::ChunkedPrefixScan(*spec), rows, cols)),
                }
            }
            Self::RowChain { spec, .. } => {
                Some((RowPriceSpec::RowChain(*spec), dim_u32(op0, 0)?, dim_u32(op0, 1)?))
            }
            Self::RowMap { spec, program, outputs } => {
                use rime_ptx::codegen::hooks::Axis;
                let mut rows_opt = None;
                let mut cols_opt = None;
                for (side, op) in program.sides().iter().zip(operands.iter()) {
                    if rows_opt.is_none() {
                        rows_opt = match side.index.row {
                            Axis::Block(1) => dim_u32(Some(op), 0),
                            Axis::Part { count, .. } | Axis::Parts(count) => {
                                div_u32(Some(op), 0, u32::from(count))
                            }
                            _ => None,
                        };
                    }
                    if cols_opt.is_none()
                        && let Some(col_ax) = side.index.rank().checked_sub(1)
                    {
                        cols_opt = match side.index.col {
                            Axis::Block(1) => dim_u32(Some(op), col_ax),
                            Axis::Part { count, .. } | Axis::Parts(count) => {
                                div_u32(Some(op), col_ax, u32::from(count))
                            }
                            _ => None,
                        };
                    }
                }
                Some((
                    RowPriceSpec::RowMap {
                        spec: *spec,
                        opts: row_map_price_opts(program, outputs),
                    },
                    rows_opt?,
                    cols_opt?,
                ))
            }
            Self::RowNorm { .. } => None,
        }
    }

    fn select_ranked_threads(
        &mut self,
        operands: &[TensorDesc],
        results: &[TensorDesc],
        facts: &NvidiaTargetFacts,
    ) {
        // `ChunkedPrefixScan` chunk boundaries equal `4 * threads_per_block`; keep default.
        if matches!(self, Self::ChunkedPrefixScan { .. }) || *self.threads_per_block_mut() != 0 {
            return;
        }
        let Some((price_spec, rows, cols)) = self.price_spec(operands, results) else {
            return;
        };
        let Ok(chosen) = cheapest_row_spec(price_spec, rows, cols, facts) else {
            return;
        };
        *self.threads_per_block_mut() = chosen.requested_threads();
    }

    fn quote_seconds(
        &self,
        operands: &[TensorDesc],
        results: &[TensorDesc],
        facts: &NvidiaTargetFacts,
        emitted_threads: u32,
    ) -> Result<Option<f64>, XlaError> {
        let Some((mut price_spec, rows, cols)) = self.price_spec(operands, results) else {
            return Ok(None);
        };
        match &mut price_spec {
            RowPriceSpec::ChunkedPrefixScan(spec) | RowPriceSpec::ChannelScan { spec, .. }
                if spec.threads_per_block == 0 =>
            {
                spec.threads_per_block = emitted_threads;
            }
            _ => {}
        }
        match row_plan_seconds(price_spec, rows, cols, facts) {
            Ok(secs) => Ok(Some(secs)),
            Err(RowSpecError::Legalize(rime_ptx::codegen::legalize::IsaLegalityError::CatalogFactUnavailable)) => {
                Ok(None)
            }
            Err(err) => Err(XlaError::Verification(format!(
                "Stage 4 {} cost quote failed: {err:?}",
                self.composite_name()
            ))),
        }
    }

    fn plan_kernel_with_facts(
        &self,
        facts: NvidiaTargetFacts,
    ) -> Result<PlannedRowKernel, RowSpecError> {
        match self.dispatch() {
            RowsDispatch::RowNormFwd(spec, ops) => plan_row_norm_fwd_with_operands(spec, ops, facts),
            RowsDispatch::RowNormBwd(spec, ops) => plan_row_norm_bwd_with_operands(spec, ops, facts),
            RowsDispatch::Swiglu(spec) => plan_swiglu_with_facts(spec, facts),
            RowsDispatch::MhcCollapsedNorm(spec, opts, hooks) => {
                plan_mhc_collapsed_norm_with_options(spec, opts, hooks, facts)
            }
            RowsDispatch::MhcStreamMix(spec, opts) => {
                plan_mhc_stream_mix_with_options(spec, opts, facts)
            }
            RowsDispatch::Sinkhorn(spec) => plan_sinkhorn_with_facts(spec, facts),
            RowsDispatch::MixedSources(spec, opts) => {
                plan_mixed_sources_with_options(spec, opts, facts)
            }
            RowsDispatch::GatedRead(spec, hooks) => plan_gated_read_with_facts(spec, hooks, facts),
            RowsDispatch::BlockQuantize(spec, opts) => {
                plan_block_quantize_with_options(spec, opts, facts)
            }
            RowsDispatch::Router(spec, opts) => plan_router_with_options(spec, opts, facts),
            RowsDispatch::ExpertOrder(spec) => plan_expert_order_with_facts(spec, facts),
            RowsDispatch::L2Clip(spec) => plan_l2_clip_with_facts(spec, facts),
            RowsDispatch::PagedKvWrite(spec) => plan_paged_kv_write_with_facts(spec, facts),
            RowsDispatch::DepthRead(spec) => plan_depth_read_with_facts(spec, facts),
            RowsDispatch::PairRmsNorm(spec) => plan_pair_rms_norm_with_facts(spec, facts),
            RowsDispatch::CrossPassBlend(spec) => plan_cross_pass_blend_with_facts(spec, facts),
            RowsDispatch::GatherRow(spec) => plan_gather_row_with_facts(spec, facts),
            RowsDispatch::TopKMask(spec) => plan_top_k_mask_with_facts(spec, facts),
            RowsDispatch::ChannelScan(spec, mode, terms) => {
                plan_channel_scan_with_mode(spec, mode, terms, facts)
            }
            RowsDispatch::ChunkedPrefixScan(spec, mode) => {
                plan_chunked_prefix_scan_with_mode(spec, mode, facts)
            }
            RowsDispatch::RowChain(spec, pre, post) => plan_row_chain_with_facts(spec, pre, post, facts),
            RowsDispatch::RowMap(spec, prog, outs) => plan_row_map_with_facts(spec, prog, outs, facts),
        }
    }

    fn emit_kernel_with_facts(
        &self,
        facts: NvidiaTargetFacts,
    ) -> Result<GeneratedKernel, EmitError<RowSpecError>> {
        match self.dispatch() {
            RowsDispatch::RowNormFwd(spec, ops) => emit_row_norm_fwd_ptx_with_operands(spec, ops, facts),
            RowsDispatch::RowNormBwd(spec, ops) => emit_row_norm_bwd_ptx_with_operands(spec, ops, facts),
            RowsDispatch::Swiglu(spec) => emit_swiglu_ptx_with_facts(spec, facts),
            RowsDispatch::MhcCollapsedNorm(spec, opts, hooks) => {
                emit_mhc_collapsed_norm_ptx_with_options(spec, opts, hooks, facts)
            }
            RowsDispatch::MhcStreamMix(spec, opts) => {
                emit_mhc_stream_mix_ptx_with_options(spec, opts, facts)
            }
            RowsDispatch::Sinkhorn(spec) => emit_sinkhorn_ptx_with_facts(spec, facts),
            RowsDispatch::MixedSources(spec, opts) => {
                emit_mixed_sources_ptx_with_options(spec, opts, facts)
            }
            RowsDispatch::GatedRead(spec, hooks) => emit_gated_read_ptx_with_facts(spec, hooks, facts),
            RowsDispatch::BlockQuantize(spec, opts) => {
                emit_block_quantize_ptx_with_options(spec, opts, facts)
            }
            RowsDispatch::Router(spec, opts) => emit_router_ptx_with_options(spec, opts, facts),
            RowsDispatch::ExpertOrder(spec) => emit_expert_order_ptx_with_facts(spec, facts),
            RowsDispatch::L2Clip(spec) => emit_l2_clip_ptx_with_facts(spec, facts),
            RowsDispatch::PagedKvWrite(spec) => emit_paged_kv_write_ptx_with_facts(spec, facts),
            RowsDispatch::DepthRead(spec) => emit_depth_read_ptx_with_facts(spec, facts),
            RowsDispatch::PairRmsNorm(spec) => emit_pair_rms_norm_ptx_with_facts(spec, facts),
            RowsDispatch::CrossPassBlend(spec) => emit_cross_pass_blend_ptx_with_facts(spec, facts),
            RowsDispatch::GatherRow(spec) => emit_gather_row_ptx_with_facts(spec, facts),
            RowsDispatch::TopKMask(spec) => emit_top_k_mask_ptx_with_facts(spec, facts),
            RowsDispatch::ChannelScan(spec, mode, terms) => {
                emit_channel_scan_with_mode(spec, mode, terms, facts)
            }
            RowsDispatch::ChunkedPrefixScan(spec, mode) => {
                emit_chunked_prefix_scan_ptx_with_mode(spec, mode, facts)
            }
            RowsDispatch::RowChain(spec, pre, post) => emit_row_chain_ptx_with_facts(spec, pre, post, facts),
            RowsDispatch::RowMap(spec, prog, outs) => emit_row_map_ptx_with_facts(spec, prog, outs, facts),
        }
    }

    fn dispatch(&self) -> RowsDispatch<'_> {
        if let Some((spec, backward, ops)) = self.row_norm_operands() {
            return if backward {
                RowsDispatch::RowNormBwd(spec, ops)
            } else {
                RowsDispatch::RowNormFwd(spec, ops)
            };
        }
        match self {
            Self::RowNorm { .. } => unreachable!(),
            Self::Swiglu { spec } => RowsDispatch::Swiglu(*spec),
            Self::MhcCollapsedNorm { spec, opts, formed, epilogue, cotangent, .. } => {
                RowsDispatch::MhcCollapsedNorm(
                    *spec,
                    *opts,
                    CollapsedHooks {
                        formed: formed.as_ref(),
                        epilogue: epilogue.as_ref(),
                        cotangent: cotangent.as_ref().map(|(p, o)| (p, o.as_slice())),
                    },
                )
            }
            Self::MhcStreamMix { spec, emit_squares } => {
                RowsDispatch::MhcStreamMix(*spec, MhcStreamMixOptions { emit_squares: *emit_squares })
            }
            Self::Sinkhorn { spec, .. } => RowsDispatch::Sinkhorn(*spec),
            Self::MixedSources { spec, opts, .. } => RowsDispatch::MixedSources(*spec, *opts),
            Self::GatedRead { spec, streams_prologue, cotangent } => RowsDispatch::GatedRead(
                *spec,
                GatedReadHooks {
                    streams_prologue: streams_prologue.as_ref(),
                    cotangent: cotangent.as_ref().map(|(p, o)| (p, o.as_slice())),
                },
            ),
            Self::BlockQuantize { spec, opts, .. } => RowsDispatch::BlockQuantize(
                *spec,
                BlockQuantizeOptions {
                    prologue: opts.prologue.as_ref(),
                    input_parts: opts.input_parts,
                    decoded_dtype: opts.decoded_dtype,
                    kept_dtype: opts.kept_dtype,
                    scale_group_blocks: opts.scale_group_blocks,
                    slices: opts.slices.as_slice(),
                    slice_planes: opts.slice_planes,
                    per_row_46_mae: opts.per_row_46_mae,
                    row_width_hint: opts.row_width_hint,
                    ceil_pow2_scale: opts.ceil_pow2_scale,
                },
            ),
            Self::Router { spec, opts } => RowsDispatch::Router(*spec, *opts),
            Self::ExpertOrder { spec } => RowsDispatch::ExpertOrder(*spec),
            Self::L2Clip { spec, .. } => RowsDispatch::L2Clip(*spec),
            Self::PagedKvWrite { spec } => RowsDispatch::PagedKvWrite(*spec),
            Self::DepthRead { spec, .. } => RowsDispatch::DepthRead(*spec),
            Self::PairRmsNorm { spec, .. } => RowsDispatch::PairRmsNorm(*spec),
            Self::CrossPassBlend { spec, .. } => RowsDispatch::CrossPassBlend(*spec),
            Self::GatherRow { spec } => RowsDispatch::GatherRow(*spec),
            Self::TopKMask { spec } => RowsDispatch::TopKMask(*spec),
            Self::ChunkedPrefixScan { spec, mode, channels } => match *channels {
                Some(terms) => RowsDispatch::ChannelScan(*spec, *mode, terms),
                None => RowsDispatch::ChunkedPrefixScan(*spec, *mode),
            },
            Self::RowChain { spec, pre_ops, post_ops } => RowsDispatch::RowChain(*spec, pre_ops, post_ops),
            Self::RowMap { spec, program, outputs } => RowsDispatch::RowMap(*spec, program, outputs),
        }
    }

    fn validate_self(&self) -> Result<(), String> {
        match self {
            Self::RowNorm { backward, eps_bits, opts, .. } => {
                if !f32::from_bits(*eps_bits).is_finite() {
                    return Err("rows plan eps must be finite f32".into());
                }
                if opts.has_total && *backward {
                    return Err("RowNorm has_total is valid on forward only".into());
                }
                if opts.emit_msq && *backward {
                    return Err("RowNorm emit_msq is valid on forward only".into());
                }
                if opts.stat_is_inv && !*backward {
                    return Err("RowNorm stat_is_inv is valid on backward only".into());
                }
                if opts.cotangent.is_some() && !*backward {
                    return Err("RowNorm cotangent hook is valid on backward only".into());
                }
                if opts.omit_dx && (!*backward || opts.cotangent.is_none()) {
                    return Err("RowNorm omit_dx requires backward with a cotangent hook".into());
                }
            }
            Self::GatedRead {
                spec,
                cotangent,
                ..
            } => {
                if cotangent.is_some() && !spec.backward {
                    return Err("GatedRead cotangent hook is valid on backward only".into());
                }
            }
            Self::MhcCollapsedNorm {
                spec,
                eps_bits,
                cotangent,
                ..
            } => {
                if !f32::from_bits(*eps_bits).is_finite() {
                    return Err("rows plan eps must be finite f32".into());
                }
                if cotangent.is_some() && !spec.backward {
                    return Err("MhcCollapsedNorm cotangent hook is valid on backward only".into());
                }
            }
            Self::Sinkhorn { eps_bits, .. } => {
                if !f32::from_bits(*eps_bits).is_finite() {
                    return Err("rows plan eps must be finite f32".into());
                }
            }
            Self::MixedSources { opts, eps_bits, .. } => {
                if !f32::from_bits(*eps_bits).is_finite() {
                    return Err("rows plan eps must be finite f32".into());
                }
                if opts.want_dweights && (!opts.backward || opts.table_rows == 0) {
                    return Err("MixedSources want_dweights requires backward and table_rows > 0".into());
                }
            }
            Self::BlockQuantize { spec, tensor_scale_bits, opts } => {
                let needs_scalar = matches!(spec.format, BlockQuantFormat::NvFp4)
                    && !spec.dynamic_tensor_scale
                    && !opts.per_row_46_mae;
                if tensor_scale_bits.is_some() != needs_scalar {
                    return Err(
                        "BlockQuantize tensor_scale presence disagrees with format/dynamic_tensor_scale".into(),
                    );
                }
                if let Some(bits) = tensor_scale_bits
                    && !f32::from_bits(*bits).is_finite()
                {
                    return Err("BlockQuantize tensor_scale must be finite f32".into());
                }
                if spec.fused_gated_swiglu && !matches!(opts.input_parts.max(1), 1 | 2) {
                    return Err(format!(
                        "BlockQuantize fused_gated_swiglu requires input_parts in 1..=2 (got {})",
                        opts.input_parts
                    ));
                }
                if u8::try_from(opts.input_parts.max(1)).is_err() {
                    return Err(format!("BlockQuantize input_parts {} exceeds u8", opts.input_parts));
                }
                let gb = if opts.scale_group_blocks == 0 { 1 } else { opts.scale_group_blocks };
                if gb != 1 && gb != 4 {
                    return Err("BlockQuantize scale_group_blocks must be 1 or 4".into());
                }
                if opts.ceil_pow2_scale
                    && (!matches!(spec.format, BlockQuantFormat::MxFp8)
                        || gb != 1
                        || opts.per_row_46_mae)
                {
                    return Err(
                        "BlockQuantize ceil_pow2_scale requires mxfp8 with scale_group_blocks == 1"
                            .into(),
                    );
                }
                if opts.slice_planes && (opts.slices.is_empty() || opts.slices.as_slice() == [0]) {
                    return Err("BlockQuantize slice_planes requires non-empty slices".into());
                }
            }
            Self::Router { spec, opts } => {
                if spec.top_k == 0 {
                    return Err("Router top_k must be positive".into());
                }
                if opts.bias_in_weights && !opts.has_bias {
                    return Err("Router bias_in_weights requires has_bias".into());
                }
                if opts.expert_groups == 0 {
                    return Err("Router expert_groups must be positive".into());
                }
                if opts.expert_groups > 1
                    && (opts.groups_per_token == 0 || opts.groups_per_token > opts.expert_groups)
                {
                    return Err("Router groups_per_token out of range".into());
                }
                let weps = f32::from_bits(opts.weight_sum_epsilon_bits);
                let wmin = f32::from_bits(opts.weight_sum_min_bits);
                if !weps.is_finite() || weps < 0.0 || !wmin.is_finite() || wmin < 0.0 {
                    return Err("Router weight_sum_epsilon/min must be finite non-negative".into());
                }
                if let Some(bits) = opts.excluded_group_score_bits
                    && f32::from_bits(bits).is_nan()
                {
                    return Err("Router excluded_group_score must not be NaN".into());
                }
            }
            Self::TopKMask { spec } => {
                if spec.top_k == 0 {
                    return Err("TopKMask top_k must be positive".into());
                }
            }
            Self::RowChain {
                spec,
                pre_ops,
                post_ops,
            } => {
                if matches!(
                    spec.reduce,
                    RowChainReduce::RmsNorm { .. } | RowChainReduce::LayerNorm { .. }
                ) {
                    let eps = f32::from_bits(spec.eps_bits);
                    if !eps.is_finite() || eps < 0.0 {
                        return Err("RowChain norm eps must be finite and non-negative".into());
                    }
                } else if spec.eps_bits != 0 {
                    return Err(
                        "RowChain non-norm reduce must carry canonical eps_bits == 0".into(),
                    );
                }
                if u16::try_from(pre_ops.len()).is_err() || u16::try_from(post_ops.len()).is_err() {
                    return Err("RowChain op count exceeds u16::MAX".into());
                }
                let facts = NvidiaTargetFacts::for_sm(spec.target_sm)
                    .map_err(|err| format!("RowChain target unsupported: {err:?}"))?;
                validate_row_chain_spec(*spec, facts)
                    .map_err(|err| format!("RowChain spec validation failed: {err:?}"))?;
                validate_row_chain_ops(pre_ops, post_ops, *spec)
                    .map_err(|err| format!("RowChain op validation failed: {err:?}"))?;
            }
            Self::ExpertOrder { spec } => {
                let facts = NvidiaTargetFacts::for_sm(spec.target_sm)
                    .map_err(|err| format!("ExpertOrder target unsupported: {err:?}"))?;
                expert_order_layout(*spec, facts).map_err(|err| format!("ExpertOrder: {err:?}"))?;
            }
            Self::L2Clip { spec, threshold_bits, eps_bits } => {
                let (thr, eps) = (f32::from_bits(*threshold_bits), f32::from_bits(*eps_bits));
                if !thr.is_finite() || thr <= 0.0 || !eps.is_finite() || eps <= 0.0 {
                    return Err("L2Clip threshold and eps must be finite positive floats".into());
                }
                let facts = NvidiaTargetFacts::for_sm(spec.target_sm)
                    .map_err(|err| format!("L2Clip target unsupported: {err:?}"))?;
                l2_clip_layout(*spec, facts).map_err(|err| format!("L2Clip: {err:?}"))?;
            }
            Self::PagedKvWrite { spec } => {
                let facts = NvidiaTargetFacts::for_sm(spec.target_sm)
                    .map_err(|err| format!("PagedKvWrite target unsupported: {err:?}"))?;
                paged_kv_write_layout(*spec, facts).map_err(|err| format!("PagedKvWrite: {err:?}"))?;
            }
            Self::DepthRead { spec, eps_bits } => {
                let eps = f32::from_bits(*eps_bits);
                if !eps.is_finite() || eps <= 0.0 {
                    return Err("DepthRead norm_eps must be finite positive float".into());
                }
                let facts = NvidiaTargetFacts::for_sm(spec.target_sm)
                    .map_err(|err| format!("DepthRead target unsupported: {err:?}"))?;
                depth_read_layout(*spec, facts).map_err(|err| format!("DepthRead: {err:?}"))?;
            }
            Self::PairRmsNorm { spec, eps_bits } => {
                let eps = f32::from_bits(*eps_bits);
                if !eps.is_finite() || eps <= 0.0 {
                    return Err("PairRmsNorm eps must be finite positive float".into());
                }
                let facts = NvidiaTargetFacts::for_sm(spec.target_sm)
                    .map_err(|err| format!("PairRmsNorm target unsupported: {err:?}"))?;
                pair_rms_norm_layout(*spec, facts).map_err(|err| format!("PairRmsNorm: {err:?}"))?;
            }
            Self::CrossPassBlend { spec, eps_bits } => {
                let eps = f32::from_bits(*eps_bits);
                if !eps.is_finite() || eps <= 0.0 {
                    return Err("CrossPassBlend norm_eps must be finite positive float".into());
                }
                let facts = NvidiaTargetFacts::for_sm(spec.target_sm)
                    .map_err(|err| format!("CrossPassBlend target unsupported: {err:?}"))?;
                cross_pass_blend_layout(*spec, facts).map_err(|err| format!("CrossPassBlend: {err:?}"))?;
            }
            Self::GatherRow { spec } => {
                if matches!(spec.kind, GatherRowKind::GatherDot)
                    && spec.out_dtype != ReductionIoDType::F32
                {
                    return Err("GatherDot requires f32 out_dtype".into());
                }
            }
            Self::RowMap { outputs, .. } => {
                if outputs.is_empty() {
                    return Err("RowMap requires at least one output".into());
                }
            }
            Self::MhcStreamMix { spec, emit_squares } => {
                if *emit_squares && spec.backward {
                    return Err("MhcStreamMix emit_squares is valid on forward only".into());
                }
            }
            Self::ChunkedPrefixScan { spec, mode, channels } => {
                validate_scan_mode(spec.op, *mode, channels.unwrap_or_default())
                    .map_err(|_| "invalid chunked_prefix_scan (op, dtype, terms) combination".to_owned())?;
            }
            Self::Swiglu { .. } => {}
        }
        Ok(())
    }

    pub fn encode(&self, max_smem_bytes: u32, sm_count: u32) -> Result<Vec<u8>, XlaError> {
        self.validate_self().map_err(XlaError::Wire)?;
        let mut out = write_plan_header(MAGIC_STAGE4_ROWS_PLAN, self.target_sm(), max_smem_bytes, sm_count);
        match self {
            Self::RowNorm { spec, backward, eps_bits, opts } => {
                out.push(TAG_ROW_NORM);
                write_wire(&mut out, backward)?;
                write_wire(&mut out, &spec.kind)?;
                write_wire(&mut out, &spec.io_dtype)?;
                write_wire(&mut out, &spec.residual)?;
                write_wire(&mut out, &spec.gate_form)?;
                write_wire(&mut out, &spec.gate_activation)?;
                write_wire(&mut out, &spec.epilogue)?;
                let has_mixed = opts.out_dtype.is_some()
                    || opts.weight_dtype.is_some()
                    || opts.gate_dtype.is_some()
                    || opts.branch_dtype.is_some();
                let flags = pack_flags_u16(&[
                    spec.has_weight,
                    spec.has_bias,
                    spec.weight_offset,
                    spec.after_cast,
                    spec.inverse_rounded,
                    spec.weight_first,
                    spec.has_stream_cotangent,
                    spec.accurate,
                    spec.uses_pdl,
                    opts.cotangent.is_some(),
                    opts.has_total,
                    opts.epilogue_hook.is_some(),
                    has_mixed,
                    opts.stat_is_inv,
                    opts.emit_msq,
                    opts.omit_dx,
                ]);
                write_wire(&mut out, &flags)?;
                write_wire(&mut out, &spec.weight_period)?;
                write_wire(&mut out, &spec.inject_group_size)?;
                write_wire(&mut out, &spec.threads_per_block)?;
                write_wire(&mut out, &spec.row_width_hint)?;
                write_wire(&mut out, eps_bits)?;
                if let Some(prog) = &opts.cotangent {
                    write_wire(&mut out, prog)?;
                }
                if let Some(ep) = &opts.epilogue_hook {
                    write_wire(&mut out, ep)?;
                }
                if has_mixed {
                    write_wire(&mut out, &opts.out_dtype)?;
                    write_wire(&mut out, &opts.weight_dtype)?;
                    write_wire(&mut out, &opts.gate_dtype)?;
                    write_wire(&mut out, &opts.branch_dtype)?;
                }
            }
            Self::Swiglu { spec } => {
                out.push(TAG_SWIGLU);
                write_wire(&mut out, &spec.io_dtype)?;
                write_wire(&mut out, &spec.layout)?;
                let mixed = spec.is_mixed();
                out.push(pack_flags_u8(&[spec.backward, spec.accurate, spec.uses_pdl, mixed]));
                write_wire(&mut out, &spec.threads_per_block)?;
                write_wire(&mut out, &spec.row_width_hint)?;
                if mixed {
                    write_wire(&mut out, &spec.up_dtype)?;
                }
            }
            Self::MhcCollapsedNorm {
                spec,
                opts,
                eps_bits,
                formed,
                epilogue,
                cotangent,
            } => {
                out.push(TAG_MHC_COLLAPSED);
                write_wire(&mut out, &spec.io_dtype)?;
                let has_opts = opts.out_dtype.is_some()
                    || opts.weight_dtype.is_some()
                    || opts.weight_first
                    || opts.inverse_rounded;
                let has_ext = formed.is_some() || cotangent.is_some() || epilogue.is_some() || has_opts;
                out.push(pack_flags_u8(&[
                    spec.has_weight,
                    spec.weight_offset,
                    spec.after_cast,
                    spec.backward,
                    spec.has_read_cotangent,
                    spec.accurate,
                    spec.uses_pdl,
                    has_ext,
                ]));
                write_wire(&mut out, &spec.streams)?;
                write_wire(&mut out, &spec.threads_per_block)?;
                write_wire(&mut out, &spec.row_width_hint)?;
                write_wire(&mut out, eps_bits)?;
                if has_ext {
                    out.push(pack_flags_u8(&[
                        formed.is_some(),
                        cotangent.is_some(),
                        epilogue.is_some(),
                        has_opts,
                    ]));
                    if let Some(prog) = formed {
                        write_wire(&mut out, prog)?;
                    }
                    if let Some((prog, outs)) = cotangent {
                        encode_collapsed_cotangent(&mut out, prog, outs, "mhc_collapsed_norm")?;
                    }
                    if let Some(ep) = epilogue {
                        write_wire(&mut out, ep)?;
                    }
                    if has_opts {
                        write_wire(&mut out, &opts.out_dtype)?;
                        write_wire(&mut out, &opts.weight_dtype)?;
                        out.push(pack_flags_u8(&[opts.weight_first, opts.inverse_rounded]));
                    }
                }
            }
            Self::MhcStreamMix { spec, emit_squares } => {
                out.push(TAG_MHC_STREAM_MIX);
                write_wire(&mut out, &spec.io_dtype)?;
                write_wire(&mut out, &spec.kind)?;
                let mixed_br = spec.branch_dtype != spec.io_dtype;
                out.push(pack_flags_u8(&[spec.backward, spec.uses_pdl, mixed_br, *emit_squares]));
                write_wire(&mut out, &spec.streams)?;
                write_wire(&mut out, &spec.threads_per_block)?;
                write_wire(&mut out, &spec.row_width_hint)?;
                if mixed_br {
                    write_wire(&mut out, &spec.branch_dtype)?;
                }
            }
            Self::Sinkhorn { spec, eps_bits } => {
                out.push(TAG_SINKHORN);
                write_wire(&mut out, &spec.io_dtype)?;
                out.push(pack_flags_u8(&[spec.backward, spec.accurate, spec.uses_pdl]));
                write_wire(&mut out, &spec.dim)?;
                write_wire(&mut out, &spec.iters)?;
                write_wire(&mut out, &spec.threads_per_block)?;
                write_wire(&mut out, eps_bits)?;
            }
            Self::MixedSources { spec, opts, eps_bits } => {
                out.push(TAG_MIXED_SOURCES);
                write_wire(&mut out, &spec.io_dtype)?;
                write_wire(&mut out, &spec.kind)?;
                let opts_byte = pack_flags_u8(&[
                    opts.backward,
                    opts.last_partial,
                    opts.emit_stream,
                    opts.table_rows > 0,
                    opts.want_dweights,
                ]);
                out.push(pack_flags_u8(&[
                    spec.scaled,
                    spec.has_known,
                    spec.has_valid,
                    spec.shifted,
                    spec.accurate,
                    spec.uses_pdl,
                    opts_byte != 0,
                ]));
                write_wire(&mut out, &spec.sources)?;
                write_wire(&mut out, &spec.threads_per_block)?;
                write_wire(&mut out, &spec.row_width_hint)?;
                write_wire(&mut out, eps_bits)?;
                if opts_byte != 0 {
                    out.push(opts_byte);
                    if opts.table_rows > 0 {
                        write_wire(&mut out, &opts.table_rows)?;
                    }
                }
            }
            Self::GatedRead {
                spec,
                streams_prologue,
                cotangent,
            } => {
                out.push(TAG_GATED_READ);
                write_wire(&mut out, &spec.io_dtype)?;
                write_wire(&mut out, &spec.up_dtype)?;
                write_wire(&mut out, &spec.out_dtype)?;
                out.push(pack_flags_u8(&[
                    spec.backward,
                    spec.has_other,
                    spec.accurate,
                    spec.uses_pdl,
                    cotangent.is_some(),
                    streams_prologue.is_some(),
                ]));
                write_wire(&mut out, &spec.ways)?;
                write_wire(&mut out, &spec.run_cols)?;
                write_wire(&mut out, &spec.threads_per_block)?;
                write_wire(&mut out, &spec.row_width_hint)?;
                if let Some(prog) = streams_prologue {
                    write_wire(&mut out, prog)?;
                }
                if let Some((prog, outs)) = cotangent {
                    encode_collapsed_cotangent(&mut out, prog, outs, "gated_read")?;
                }
            }
            Self::Router { spec, opts } => {
                out.push(TAG_ROUTER);
                let has_ext = !opts.is_default();
                out.push(pack_flags_u8(&[
                    spec.renormalize,
                    spec.emit_counts,
                    spec.accurate,
                    spec.uses_pdl,
                    has_ext,
                ]));
                write_wire(&mut out, &spec.top_k)?;
                write_wire(&mut out, &spec.threads_per_block)?;
                if has_ext {
                    write_wire(&mut out, &opts.score_function)?;
                    out.push(pack_flags_u8(&[
                        opts.has_bias,
                        opts.bias_in_weights,
                        matches!(opts.group_score, RouterGroupScore::Max),
                        opts.excluded_group_score_bits.is_some(),
                        opts.atomic_counts,
                    ]));
                    write_wire(&mut out, &opts.expert_groups)?;
                    write_wire(&mut out, &opts.groups_per_token)?;
                    if let Some(bits) = opts.excluded_group_score_bits {
                        write_wire(&mut out, &bits)?;
                    }
                    write_wire(&mut out, &opts.weight_sum_epsilon_bits)?;
                    write_wire(&mut out, &opts.weight_sum_min_bits)?;
                }
            }
            Self::ExpertOrder { spec } => {
                out.push(TAG_EXPERT_ORDER);
                out.push(pack_flags_u8(&[spec.uses_pdl]));
                write_wire(&mut out, &spec.experts)?;
                write_wire(&mut out, &spec.slots)?;
                write_wire(&mut out, &spec.threads_per_block)?;
            }
            Self::L2Clip { spec, threshold_bits, eps_bits } => {
                out.push(TAG_L2_CLIP);
                write_wire(&mut out, &spec.io_dtype)?;
                write_wire(&mut out, &spec.scale_dtype)?;
                out.push(pack_flags_u8(&[spec.has_scale, spec.uses_pdl]));
                write_wire(&mut out, &spec.scale_period)?;
                write_wire(&mut out, &spec.row_width_hint)?;
                write_wire(&mut out, &spec.threads_per_block)?;
                write_wire(&mut out, threshold_bits)?;
                write_wire(&mut out, eps_bits)?;
            }
            Self::PagedKvWrite { spec } => {
                out.push(TAG_PAGED_KV_WRITE);
                write_wire(&mut out, &spec.io_dtype)?;
                out.push(pack_flags_u8(&[spec.uses_pdl]));
                write_wire(&mut out, &spec.layers)?;
                write_wire(&mut out, &spec.num_kv_heads)?;
                write_wire(&mut out, &spec.num_pages)?;
                write_wire(&mut out, &spec.page_size)?;
                write_wire(&mut out, &spec.head_dim)?;
                write_wire(&mut out, &spec.value_dim)?;
                write_wire(&mut out, &spec.table_rows)?;
                write_wire(&mut out, &spec.max_pages)?;
                write_wire(&mut out, &spec.threads_per_block)?;
            }
            Self::DepthRead { spec, eps_bits } => {
                out.push(TAG_DEPTH_READ);
                write_wire(&mut out, &spec.io_dtype)?;
                write_wire(&mut out, &spec.query_dtype)?;
                out.push(pack_flags_u8(&[
                    spec.has_extra,
                    spec.normalize_values,
                    spec.scaled,
                    spec.uses_pdl,
                ]));
                write_wire(&mut out, &spec.sources)?;
                write_wire(&mut out, &spec.num_queries)?;
                write_wire(&mut out, &spec.row_width_hint)?;
                write_wire(&mut out, &spec.threads_per_block)?;
                write_wire(&mut out, eps_bits)?;
            }
            Self::PairRmsNorm { spec, eps_bits } => {
                out.push(TAG_PAIR_RMS_NORM);
                write_wire(&mut out, &spec.u_dtype)?;
                write_wire(&mut out, &spec.raw_dtype)?;
                write_wire(&mut out, &spec.out_dtype)?;
                out.push(pack_flags_u8(&[
                    spec.shared_u,
                    spec.raw_site_inner,
                    spec.emit_sigma,
                    spec.uses_pdl,
                ]));
                write_wire(&mut out, &spec.sites)?;
                write_wire(&mut out, &spec.raw_total_sites)?;
                write_wire(&mut out, &spec.raw_site_offset)?;
                write_wire(&mut out, &spec.row_width_hint)?;
                write_wire(&mut out, &spec.threads_per_block)?;
                write_wire(&mut out, eps_bits)?;
            }
            Self::CrossPassBlend { spec, eps_bits } => {
                out.push(TAG_CROSS_PASS_BLEND);
                write_wire(&mut out, &spec.u_dtype)?;
                write_wire(&mut out, &spec.raw_dtype)?;
                write_wire(&mut out, &spec.gates_dtype)?;
                write_wire(&mut out, &spec.norm_weight_dtype)?;
                write_wire(&mut out, &spec.out_dtype)?;
                write_wire(
                    &mut out,
                    &pack_flags_u16(&[
                        spec.shared_u,
                        spec.raw_site_inner,
                        spec.additive,
                        spec.has_sigma,
                        spec.has_norm,
                        spec.shared_norm_weight,
                        spec.scale_offset,
                        spec.scale_after_cast,
                        spec.round_before_norm,
                        spec.uses_pdl,
                    ]),
                )?;
                write_wire(&mut out, &spec.sites)?;
                write_wire(&mut out, &spec.raw_total_sites)?;
                write_wire(&mut out, &spec.raw_site_offset)?;
                write_wire(&mut out, &spec.row_width_hint)?;
                write_wire(&mut out, &spec.threads_per_block)?;
                write_wire(&mut out, eps_bits)?;
            }
            Self::GatherRow { spec } => {
                out.push(TAG_GATHER_ROW);
                write_wire(&mut out, &spec.io_dtype)?;
                write_wire(&mut out, &spec.kind)?;
                let default_out_dtype = match spec.kind {
                    GatherRowKind::GatherDot => ReductionIoDType::F32,
                    GatherRowKind::GatherSum => spec.io_dtype,
                };
                let has_explicit_out = spec.out_dtype != default_out_dtype;
                out.push(pack_flags_u8(&[
                    spec.has_weights,
                    spec.has_initial,
                    spec.uses_pdl,
                    has_explicit_out,
                ]));
                write_wire(&mut out, &spec.routes)?;
                write_wire(&mut out, &spec.threads_per_block)?;
                write_wire(&mut out, &spec.row_width_hint)?;
                if has_explicit_out {
                    write_wire(&mut out, &spec.out_dtype)?;
                }
            }
            Self::BlockQuantize { spec, tensor_scale_bits, opts } => {
                let BlockQuantizePlanOpts {
                    prologue, input_parts, decoded_dtype, kept_dtype,
                    scale_group_blocks, slices, slice_planes, per_row_46_mae, row_width_hint,
                    ceil_pow2_scale,
                } = opts;
                out.push(TAG_BLOCK_QUANTIZE);
                write_wire(&mut out, &spec.io_dtype)?;
                write_wire(&mut out, &spec.format)?;
                let has_bq_opts = prologue.is_some()
                    || *input_parts > 1
                    || decoded_dtype.is_some()
                    || kept_dtype.is_some()
                    || *scale_group_blocks > 1;
                let has_slices = !(slices.is_empty() || slices.as_slice() == [0]);
                if *slice_planes && !has_slices {
                    return Err(XlaError::Wire(
                        "BlockQuantize slice_planes requires non-empty slices".into(),
                    ));
                }
                if *per_row_46_mae && (*slice_planes || has_slices) {
                    return Err(XlaError::Wire(
                        "BlockQuantize per_row_46_mae is incompatible with slices".into(),
                    ));
                }
                if *per_row_46_mae && !matches!(spec.format, BlockQuantFormat::NvFp4) {
                    return Err(XlaError::Wire(
                        "BlockQuantize per_row_46_mae requires nvfp4 format".into(),
                    ));
                }
                if *ceil_pow2_scale
                    && (!matches!(spec.format, BlockQuantFormat::MxFp8)
                        || *scale_group_blocks > 1
                        || *per_row_46_mae
                        || *slice_planes
                        || has_slices)
                {
                    return Err(XlaError::Wire(
                        "BlockQuantize ceil_pow2_scale requires mxfp8 with scale_group_blocks == 1"
                            .into(),
                    ));
                }
                let ext_flags = pack_flags_u8(&[
                    spec.dual_orientation,
                    spec.tiled_scales_col,
                    spec.batched,
                    spec.has_live,
                    spec.dynamic_tensor_scale,
                    has_bq_opts,
                    has_slices,
                    *slice_planes,
                ]);
                let has_ext = ext_flags != 0 || spec.rounded_to.is_some();
                out.push(pack_flags_u8(&[
                    spec.transpose,
                    spec.tiled_scales,
                    spec.fused_gated_swiglu,
                    spec.keep_activation,
                    spec.accurate,
                    spec.uses_pdl,
                    has_ext,
                    *per_row_46_mae || *ceil_pow2_scale,
                ]));
                write_wire(&mut out, &spec.threads_per_block)?;
                write_wire(&mut out, &tensor_scale_bits.is_some())?;
                if let Some(bits) = tensor_scale_bits {
                    write_wire(&mut out, bits)?;
                }
                if has_ext {
                    out.push(ext_flags);
                    write_wire(&mut out, &spec.rounded_to)?;
                    if has_bq_opts {
                        write_wire(&mut out, &prologue.is_some())?;
                        let ip = u8::try_from((*input_parts).max(1))
                            .map_err(|_| XlaError::Wire(format!("BlockQuantize input_parts {input_parts} exceeds u8")))?;
                        let sgb = u8::try_from((*scale_group_blocks).max(1)).map_err(|_| {
                            XlaError::Wire(format!(
                                "BlockQuantize scale_group_blocks {scale_group_blocks} exceeds u8"
                            ))
                        })?;
                        out.push(ip);
                        write_wire(&mut out, decoded_dtype)?;
                        write_wire(&mut out, kept_dtype)?;
                        out.push(sgb);
                        if let Some(prog) = prologue {
                            write_wire(&mut out, prog)?;
                        }
                    }
                    if has_slices {
                        let n = u16::try_from(slices.len())
                            .map_err(|_| XlaError::Wire("BlockQuantize slices length overflow".into()))?;
                        write_wire(&mut out, &n)?;
                        out.extend_from_slice(slices);
                    }
                }
                if *per_row_46_mae {
                    write_wire(&mut out, row_width_hint)?;
                }
            }
            Self::TopKMask { spec } => {
                out.push(TAG_TOP_K_MASK);
                write_wire(&mut out, &spec.io_dtype)?;
                out.push(pack_flags_u8(&[
                    spec.emit_indices,
                    spec.emit_values,
                    spec.uses_pdl,
                    spec.has_keep,
                    spec.mask_output,
                ]));
                write_wire(&mut out, &spec.top_k)?;
                write_wire(&mut out, &spec.threads_per_block)?;
            }
            Self::ChunkedPrefixScan { spec, mode, channels } => {
                let terms = channels.unwrap_or_default();
                out.push(TAG_CHUNKED_PREFIX_SCAN);
                write_wire(&mut out, &spec.op)?;
                out.push(pack_flags_u8(&[
                    spec.exclusive,
                    spec.reverse,
                    spec.emit_chunk_totals,
                    spec.has_carry_in,
                    spec.uses_pdl,
                    channels.is_some(),
                    terms.addend,
                    terms.masked,
                ]));
                write_wire(&mut out, &spec.threads_per_block)?;
                if let Some(terms) = channels {
                    if let Some(mode_byte) = mode.encode_byte() {
                        out.push(terms.vec_lanes());
                        out.push(mode_byte);
                    } else {
                        if terms.scale_bits() != 1.0f32.to_bits() {
                            write_wire(&mut out, &terms.scale_bits())?;
                        }
                        if terms.vec_lanes() > 1 {
                            out.push(terms.vec_lanes());
                        }
                    }
                } else if let Some(mode_byte) = mode.encode_byte() {
                    out.push(mode_byte);
                }
            }
            Self::RowChain {
                spec,
                pre_ops,
                post_ops,
            } => {
                out.push(TAG_ROW_CHAIN);
                write_wire(&mut out, &spec.io_dtype)?;
                write_wire(&mut out, &spec.out_dtype)?;
                let (red_tag, red_flags): (u8, u8) = match spec.reduce {
                    RowChainReduce::None => (0, 0),
                    RowChainReduce::Sum => (1, 0),
                    RowChainReduce::Max => (2, 0),
                    RowChainReduce::Mean => (3, 0),
                    RowChainReduce::RmsNorm {
                        has_weight,
                        weight_offset,
                    } => (4, pack_flags_u8(&[has_weight, weight_offset])),
                    RowChainReduce::LayerNorm {
                        has_weight,
                        has_bias,
                    } => (5, pack_flags_u8(&[has_weight, has_bias])),
                    RowChainReduce::Softmax => (6, 0),
                };
                out.push(red_tag);
                out.push(red_flags);
                out.push(pack_flags_u8(&[spec.accurate, spec.uses_pdl]));
                write_wire(&mut out, &spec.num_sides)?;
                write_wire(&mut out, &spec.num_aux_outs)?;
                write_wire(&mut out, &spec.eps_bits)?;
                write_wire(&mut out, &spec.threads_per_block)?;
                write_wire(&mut out, &spec.row_width_hint)?;
                encode_row_chain_ops(&mut out, pre_ops)?;
                encode_row_chain_ops(&mut out, post_ops)?;
            }
            Self::RowMap {
                spec,
                program,
                outputs,
            } => {
                out.push(TAG_ROW_MAP);
                out.push(pack_flags_u8(&[spec.accurate, spec.uses_pdl]));
                write_wire(&mut out, &spec.threads_per_block)?;
                write_wire(&mut out, &spec.row_width_hint)?;
                write_wire(&mut out, program)?;
                let n_outs = u8::try_from(outputs.len())
                    .map_err(|_| XlaError::Wire("row_map outputs count exceeds u8".into()))?;
                out.push(n_outs);
                for &o in outputs {
                    let (otag, cnt) = match o {
                        RowMapOut::Row(_) => (0u8, 1u16),
                        RowMapOut::Parted { parts, .. } => (1u8, parts),
                        RowMapOut::RowSums { count, .. } => (2u8, count),
                    };
                    out.push(otag);
                    write_wire(&mut out, &cnt)?;
                }
            }
        }
        Ok(out)
    }

    pub fn decode(bytes: &[u8]) -> Result<(Self, u32, u32), XlaError> {
        let (mut cur, target_sm, max_smem_bytes, sm_count) =
            read_plan_header(bytes, MAGIC_STAGE4_ROWS_PLAN, "Stage4RowsPlan")?;
        let tag = cur.read_u8()?;
        let plan = match tag {
            TAG_ROW_NORM => {
                let backward = cur.read_bool()?;
                let kind: RowNormKind = cur.read_wire()?;
                let io_dtype: ReductionIoDType = cur.read_wire()?;
                let residual: ResidualMode = cur.read_wire()?;
                let gate_form: GateForm = cur.read_wire()?;
                let gate_activation: GateActivation = cur.read_wire()?;
                let epilogue: RowNormEpilogue = cur.read_wire()?;
                let flags = cur.read_flags_u16(16, "RowNorm")?;
                let weight_period = cur.read_u32()?;
                let inject_group_size = cur.read_u32()?;
                let threads_per_block = cur.read_u32()?;
                let row_width_hint = cur.read_u32()?;
                let eps_bits = cur.read_u32()?;
                let cotangent = if (flags & (1 << 9)) != 0 {
                    if !backward {
                        return Err(XlaError::Wire(
                            "RowNorm cotangent hook flag set on forward plan".into(),
                        ));
                    }
                    Some(cur.read_wire()?)
                } else {
                    None
                };
                let has_total = (flags & (1 << 10)) != 0;
                let stat_is_inv = (flags & (1 << 13)) != 0;
                let emit_msq = (flags & (1 << 14)) != 0;
                let omit_dx = (flags & (1 << 15)) != 0;
                if stat_is_inv && !backward {
                    return Err(XlaError::Wire(
                        "RowNorm stat_is_inv flag set on forward plan".into(),
                    ));
                }
                if emit_msq && backward {
                    return Err(XlaError::Wire(
                        "RowNorm emit_msq flag set on backward plan".into(),
                    ));
                }
                if omit_dx && (!backward || cotangent.is_none()) {
                    return Err(XlaError::Wire(
                        "RowNorm omit_dx flag requires backward plan with cotangent hook".into(),
                    ));
                }
                let mut opts = RowNormPlanOpts {
                    has_total,
                    emit_msq,
                    stat_is_inv,
                    epilogue_hook: if (flags & (1 << 11)) != 0 {
                        Some(cur.read_wire()?)
                    } else {
                        None
                    },
                    cotangent,
                    omit_dx,
                    ..Default::default()
                };
                if (flags & (1 << 12)) != 0 {
                    opts.out_dtype = cur.read_wire()?;
                    opts.weight_dtype = cur.read_wire()?;
                    opts.gate_dtype = cur.read_wire()?;
                    opts.branch_dtype = cur.read_wire()?;
                }
                Self::RowNorm {
                    spec: RowNormSpec {
                        target_sm,
                        kind,
                        io_dtype,
                        residual,
                        gate_form,
                        gate_activation,
                        epilogue,
                        has_weight: (flags & 1) != 0,
                        has_bias: (flags & (1 << 1)) != 0,
                        weight_offset: (flags & (1 << 2)) != 0,
                        after_cast: (flags & (1 << 3)) != 0,
                        inverse_rounded: (flags & (1 << 4)) != 0,
                        weight_first: (flags & (1 << 5)) != 0,
                        has_stream_cotangent: (flags & (1 << 6)) != 0,
                        accurate: (flags & (1 << 7)) != 0,
                        uses_pdl: (flags & (1 << 8)) != 0,
                        weight_period,
                        inject_group_size,
                        threads_per_block,
                        row_width_hint,
                    },
                    backward,
                    eps_bits,
                    opts,
                }
            }
            TAG_SWIGLU => {
                let io_dtype: ReductionIoDType = cur.read_wire()?;
                let layout: SwigluLayout = cur.read_wire()?;
                let flags = cur.read_flags_u8(4, "Swiglu")?;
                let threads_per_block = cur.read_u32()?;
                let row_width_hint = cur.read_u32()?;
                let has_mixed_up = (flags & (1 << 3)) != 0;
                let up_dtype = if has_mixed_up {
                    let dt: ReductionIoDType = cur.read_wire()?;
                    if dt == io_dtype {
                        return Err(XlaError::Wire(
                            "non-canonical Swiglu mixed flag with equal up_dtype".into(),
                        ));
                    }
                    if matches!(layout, SwigluLayout::Packed) {
                        return Err(XlaError::Wire(
                            "Swiglu packed layout cannot carry mixed up_dtype".into(),
                        ));
                    }
                    dt
                } else {
                    io_dtype
                };
                Self::Swiglu {
                    spec: SwigluSpec {
                        target_sm,
                        io_dtype,
                        up_dtype,
                        layout,
                        backward: (flags & 1) != 0,
                        accurate: (flags & (1 << 1)) != 0,
                        uses_pdl: (flags & (1 << 2)) != 0,
                        threads_per_block,
                        row_width_hint,
                    },
                }
            }
            TAG_MHC_COLLAPSED => {
                let io_dtype: ReductionIoDType = cur.read_wire()?;
                let flags = cur.read_u8()?;
                let streams = cur.read_u32()?;
                let threads_per_block = cur.read_u32()?;
                let row_width_hint = cur.read_u32()?;
                let eps_bits = cur.read_u32()?;
                let backward = (flags & (1 << 3)) != 0;
                let (formed, cotangent, epilogue, opts) = if (flags & (1 << 7)) != 0 {
                    let ext_mask = cur.read_flags_u8(4, "MhcCollapsed ext")?;
                    if ext_mask == 0 {
                        return Err(XlaError::Wire(format!(
                            "invalid MhcCollapsed ext mask {ext_mask:#x}"
                        )));
                    }
                    let formed = if (ext_mask & 1) != 0 {
                        Some(cur.read_wire()?)
                    } else {
                        None
                    };
                    let cotangent = if (ext_mask & 2) != 0 {
                        if !backward {
                            return Err(XlaError::Wire(
                                "MhcCollapsed cotangent hook flag set on forward plan".into(),
                            ));
                        }
                        Some(decode_collapsed_cotangent(&mut cur, streams, "MhcCollapsed hook_outs")?)
                    } else {
                        None
                    };
                    let epilogue = if (ext_mask & 4) != 0 {
                        Some(cur.read_wire()?)
                    } else {
                        None
                    };
                    let opts = if (ext_mask & 8) != 0 {
                        let out_dtype = cur.read_wire()?;
                        let weight_dtype = cur.read_wire()?;
                        let of = cur.read_flags_u8(2, "MhcCollapsed opt")?;
                        MhcCollapsedOptions {
                            out_dtype,
                            weight_dtype,
                            weight_first: (of & 1) != 0,
                            inverse_rounded: (of & 2) != 0,
                        }
                    } else {
                        MhcCollapsedOptions::default()
                    };
                    (formed, cotangent, epilogue, opts)
                } else {
                    (None, None, None, MhcCollapsedOptions::default())
                };
                Self::MhcCollapsedNorm {
                    spec: MhcCollapsedNormSpec {
                        target_sm,
                        io_dtype,
                        streams,
                        has_weight: (flags & 1) != 0,
                        weight_offset: (flags & (1 << 1)) != 0,
                        after_cast: (flags & (1 << 2)) != 0,
                        backward,
                        has_read_cotangent: (flags & (1 << 4)) != 0,
                        accurate: (flags & (1 << 5)) != 0,
                        uses_pdl: (flags & (1 << 6)) != 0,
                        threads_per_block,
                        row_width_hint,
                    },
                    opts,
                    eps_bits,
                    formed,
                    epilogue,
                    cotangent,
                }
            }
            TAG_MHC_STREAM_MIX => {
                let io_dtype: ReductionIoDType = cur.read_wire()?;
                let kind: StreamMixKind = cur.read_wire()?;
                let flags = cur.read_flags_u8(4, "MhcStreamMix")?;
                let streams = cur.read_u32()?;
                let threads_per_block = cur.read_u32()?;
                let row_width_hint = cur.read_u32()?;
                let branch_dtype = if (flags & (1 << 2)) != 0 {
                    let dt: ReductionIoDType = cur.read_wire()?;
                    if dt == io_dtype {
                        return Err(XlaError::Wire(
                            "non-canonical MhcStreamMix mixed branch flag with equal branch_dtype"
                                .into(),
                        ));
                    }
                    dt
                } else {
                    io_dtype
                };
                Self::MhcStreamMix {
                    spec: MhcStreamMixSpec {
                        target_sm,
                        io_dtype,
                        branch_dtype,
                        kind,
                        streams,
                        backward: (flags & 1) != 0,
                        uses_pdl: (flags & (1 << 1)) != 0,
                        threads_per_block,
                        row_width_hint,
                    },
                    emit_squares: (flags & (1 << 3)) != 0,
                }
            }
            TAG_SINKHORN => {
                let io_dtype: ReductionIoDType = cur.read_wire()?;
                let flags = cur.read_flags_u8(3, "Sinkhorn")?;
                let dim = cur.read_u32()?;
                let iters = cur.read_u32()?;
                let threads_per_block = cur.read_u32()?;
                let eps_bits = cur.read_u32()?;
                Self::Sinkhorn {
                    spec: SinkhornSpec {
                        target_sm,
                        io_dtype,
                        dim,
                        iters,
                        backward: (flags & 1) != 0,
                        accurate: (flags & (1 << 1)) != 0,
                        uses_pdl: (flags & (1 << 2)) != 0,
                        threads_per_block,
                    },
                    eps_bits,
                }
            }
            TAG_MIXED_SOURCES => {
                let io_dtype: ReductionIoDType = cur.read_wire()?;
                let kind: MixedSourcesKind = cur.read_wire()?;
                let flags = cur.read_flags_u8(7, "MixedSources")?;
                let sources = cur.read_u32()?;
                let threads_per_block = cur.read_u32()?;
                let row_width_hint = cur.read_u32()?;
                let eps_bits = cur.read_u32()?;
                let opts = if (flags & (1 << 6)) != 0 {
                    let ob = cur.read_flags_u8(5, "MixedSources opts")?;
                    if ob == 0 {
                        return Err(XlaError::Wire(format!("invalid MixedSources opts {ob:#x}")));
                    }
                    let table_rows = if (ob & (1 << 3)) != 0 {
                        let tr = cur.read_u32()?;
                        if tr == 0 {
                            return Err(XlaError::Wire("MixedSources table_rows flag set with 0".into()));
                        }
                        tr
                    } else {
                        0
                    };
                    MixedSourcesOptions {
                        backward: (ob & 1) != 0,
                        last_partial: (ob & (1 << 1)) != 0,
                        emit_stream: (ob & (1 << 2)) != 0,
                        table_rows,
                        want_dweights: (ob & (1 << 4)) != 0,
                    }
                } else {
                    MixedSourcesOptions::default()
                };
                Self::MixedSources {
                    spec: MixedSourcesSpec {
                        target_sm,
                        io_dtype,
                        kind,
                        sources,
                        scaled: (flags & 1) != 0,
                        has_known: (flags & (1 << 1)) != 0,
                        has_valid: (flags & (1 << 2)) != 0,
                        shifted: (flags & (1 << 3)) != 0,
                        accurate: (flags & (1 << 4)) != 0,
                        uses_pdl: (flags & (1 << 5)) != 0,
                        threads_per_block,
                        row_width_hint,
                    },
                    opts,
                    eps_bits,
                }
            }
            TAG_ROUTER => {
                let flags = cur.read_flags_u8(5, "Router")?;
                let top_k = cur.read_u32()?;
                let threads_per_block = cur.read_u32()?;
                let opts = if (flags & (1 << 4)) != 0 {
                    let score_function: RouterScore = cur.read_wire()?;
                    let opt_flags = cur.read_flags_u8(5, "Router opt_flags")?;
                    let expert_groups = cur.read_u32()?;
                    let groups_per_token = cur.read_u32()?;
                    let excluded_group_score_bits = if (opt_flags & (1 << 3)) != 0 {
                        Some(cur.read_u32()?)
                    } else {
                        None
                    };
                    let weight_sum_epsilon_bits = cur.read_u32()?;
                    let weight_sum_min_bits = cur.read_u32()?;
                    let decoded = RouterOptions {
                        score_function,
                        has_bias: (opt_flags & 1) != 0,
                        bias_in_weights: (opt_flags & (1 << 1)) != 0,
                        expert_groups,
                        groups_per_token,
                        group_score: if (opt_flags & (1 << 2)) != 0 {
                            RouterGroupScore::Max
                        } else {
                            RouterGroupScore::Top2
                        },
                        excluded_group_score_bits,
                        weight_sum_epsilon_bits,
                        weight_sum_min_bits,
                        atomic_counts: (opt_flags & (1 << 4)) != 0,
                    };
                    if decoded.is_default() {
                        return Err(XlaError::Wire(
                            "non-canonical Router extension block with default options".into(),
                        ));
                    }
                    decoded
                } else {
                    RouterOptions::default()
                };
                Self::Router {
                    spec: RouterSpec {
                        target_sm,
                        top_k,
                        renormalize: (flags & 1) != 0,
                        emit_counts: (flags & (1 << 1)) != 0,
                        accurate: (flags & (1 << 2)) != 0,
                        uses_pdl: (flags & (1 << 3)) != 0,
                        threads_per_block,
                    },
                    opts,
                }
            }
            TAG_EXPERT_ORDER => {
                let flags = cur.read_flags_u8(1, "ExpertOrder")?;
                let experts = cur.read_u32()?;
                let slots = cur.read_u32()?;
                let threads_per_block = cur.read_u32()?;
                Self::ExpertOrder {
                    spec: ExpertOrderSpec {
                        target_sm,
                        experts,
                        slots,
                        uses_pdl: (flags & 1) != 0,
                        threads_per_block,
                    },
                }
            }
            TAG_L2_CLIP => {
                let io_dtype: ReductionIoDType = cur.read_wire()?;
                let scale_dtype: ReductionIoDType = cur.read_wire()?;
                let flags = cur.read_flags_u8(2, "L2Clip")?;
                let scale_period = cur.read_u32()?;
                let row_width_hint = cur.read_u32()?;
                let threads_per_block = cur.read_u32()?;
                let threshold_bits = cur.read_u32()?;
                let eps_bits = cur.read_u32()?;
                Self::L2Clip {
                    spec: L2ClipSpec {
                        target_sm,
                        io_dtype,
                        has_scale: (flags & 1) != 0,
                        scale_dtype,
                        scale_period,
                        row_width_hint,
                        uses_pdl: (flags & 2) != 0,
                        threads_per_block,
                    },
                    threshold_bits,
                    eps_bits,
                }
            }
            TAG_PAGED_KV_WRITE => {
                let io_dtype: ReductionIoDType = cur.read_wire()?;
                let flags = cur.read_flags_u8(1, "PagedKvWrite")?;
                let layers = cur.read_u32()?;
                let num_kv_heads = cur.read_u32()?;
                let num_pages = cur.read_u32()?;
                let page_size = cur.read_u32()?;
                let head_dim = cur.read_u32()?;
                let value_dim = cur.read_u32()?;
                let table_rows = cur.read_u32()?;
                let max_pages = cur.read_u32()?;
                let threads_per_block = cur.read_u32()?;
                Self::PagedKvWrite {
                    spec: PagedKvWriteSpec {
                        target_sm,
                        io_dtype,
                        layers,
                        num_kv_heads,
                        num_pages,
                        page_size,
                        head_dim,
                        value_dim,
                        table_rows,
                        max_pages,
                        uses_pdl: (flags & 1) != 0,
                        threads_per_block,
                    },
                }
            }
            TAG_DEPTH_READ => {
                let io_dtype: ReductionIoDType = cur.read_wire()?;
                let query_dtype: ReductionIoDType = cur.read_wire()?;
                let flags = cur.read_flags_u8(4, "DepthRead")?;
                let sources = cur.read_u32()?;
                let num_queries = cur.read_u32()?;
                let row_width_hint = cur.read_u32()?;
                let threads_per_block = cur.read_u32()?;
                let eps_bits = cur.read_u32()?;
                Self::DepthRead {
                    spec: DepthReadSpec {
                        target_sm,
                        io_dtype,
                        query_dtype,
                        sources,
                        num_queries,
                        has_extra: (flags & 1) != 0,
                        normalize_values: (flags & 2) != 0,
                        scaled: (flags & 4) != 0,
                        row_width_hint,
                        uses_pdl: (flags & 8) != 0,
                        threads_per_block,
                    },
                    eps_bits,
                }
            }
            TAG_PAIR_RMS_NORM => {
                let u_dtype: ReductionIoDType = cur.read_wire()?;
                let raw_dtype: ReductionIoDType = cur.read_wire()?;
                let out_dtype: ReductionIoDType = cur.read_wire()?;
                let flags = cur.read_flags_u8(4, "PairRmsNorm")?;
                let sites = cur.read_u32()?;
                let raw_total_sites = cur.read_u32()?;
                let raw_site_offset = cur.read_u32()?;
                let row_width_hint = cur.read_u32()?;
                let threads_per_block = cur.read_u32()?;
                let eps_bits = cur.read_u32()?;
                Self::PairRmsNorm {
                    spec: PairRmsNormSpec {
                        target_sm,
                        u_dtype,
                        raw_dtype,
                        out_dtype,
                        sites,
                        raw_total_sites,
                        raw_site_offset,
                        shared_u: (flags & 1) != 0,
                        raw_site_inner: (flags & 2) != 0,
                        emit_sigma: (flags & 4) != 0,
                        row_width_hint,
                        uses_pdl: (flags & 8) != 0,
                        threads_per_block,
                    },
                    eps_bits,
                }
            }
            TAG_CROSS_PASS_BLEND => {
                let u_dtype: ReductionIoDType = cur.read_wire()?;
                let raw_dtype: ReductionIoDType = cur.read_wire()?;
                let gates_dtype: ReductionIoDType = cur.read_wire()?;
                let norm_weight_dtype: ReductionIoDType = cur.read_wire()?;
                let out_dtype: ReductionIoDType = cur.read_wire()?;
                let flags = cur.read_flags_u16(10, "CrossPassBlend")?;
                let sites = cur.read_u32()?;
                let raw_total_sites = cur.read_u32()?;
                let raw_site_offset = cur.read_u32()?;
                let row_width_hint = cur.read_u32()?;
                let threads_per_block = cur.read_u32()?;
                let eps_bits = cur.read_u32()?;
                Self::CrossPassBlend {
                    spec: CrossPassBlendSpec {
                        target_sm,
                        u_dtype,
                        raw_dtype,
                        gates_dtype,
                        norm_weight_dtype,
                        out_dtype,
                        sites,
                        raw_total_sites,
                        raw_site_offset,
                        shared_u: (flags & 1) != 0,
                        raw_site_inner: (flags & 2) != 0,
                        additive: (flags & 4) != 0,
                        has_sigma: (flags & 8) != 0,
                        has_norm: (flags & 16) != 0,
                        shared_norm_weight: (flags & 32) != 0,
                        scale_offset: (flags & 64) != 0,
                        scale_after_cast: (flags & 128) != 0,
                        round_before_norm: (flags & 256) != 0,
                        row_width_hint,
                        uses_pdl: (flags & 512) != 0,
                        threads_per_block,
                    },
                    eps_bits,
                }
            }
            TAG_GATHER_ROW => {
                let io_dtype: ReductionIoDType = cur.read_wire()?;
                let kind: GatherRowKind = cur.read_wire()?;
                let flags = cur.read_flags_u8(4, "GatherRow")?;
                let routes = cur.read_u32()?;
                let threads_per_block = cur.read_u32()?;
                let row_width_hint = cur.read_u32()?;
                let default_out_dtype = match kind {
                    GatherRowKind::GatherDot => ReductionIoDType::F32,
                    GatherRowKind::GatherSum => io_dtype,
                };
                let out_dtype = if (flags & (1 << 3)) != 0 {
                    let dt: ReductionIoDType = cur.read_wire()?;
                    if dt == default_out_dtype {
                        return Err(XlaError::Wire(
                            "non-canonical GatherRow explicit out_dtype == default".into(),
                        ));
                    }
                    dt
                } else {
                    default_out_dtype
                };
                Self::GatherRow {
                    spec: GatherRowSpec {
                        target_sm,
                        io_dtype,
                        out_dtype,
                        kind,
                        routes,
                        has_weights: (flags & 1) != 0,
                        has_initial: (flags & (1 << 1)) != 0,
                        uses_pdl: (flags & (1 << 2)) != 0,
                        threads_per_block,
                        row_width_hint,
                    },
                }
            }
            TAG_BLOCK_QUANTIZE => {
                let io_dtype: ReductionIoDType = cur.read_wire()?;
                let format: BlockQuantFormat = cur.read_wire()?;
                let flags = cur.read_flags_u8(8, "BlockQuantize")?;
                let threads_per_block = cur.read_u32()?;
                let has_tscale = cur.read_bool()?;
                let tensor_scale_bits = if has_tscale {
                    let bits = cur.read_u32()?;
                    if !f32::from_bits(bits).is_finite() {
                        return Err(XlaError::Wire(
                            "BlockQuantize tensor_scale must be finite f32".into(),
                        ));
                    }
                    Some(bits)
                } else {
                    None
                };
                let (ext_flags, rounded_to, prologue, input_parts, decoded_dtype, kept_dtype, scale_group_blocks, slices, slice_planes) =
                    if (flags & (1 << 6)) != 0 {
                        let ef = cur.read_flags_u8(8, "BlockQuantize ext_flags")?;
                        let rt: Option<ReductionIoDType> = cur.read_wire()?;
                        if ef == 0 && rt.is_none() {
                            return Err(XlaError::Wire(
                                "non-canonical empty BlockQuantize extension".into(),
                            ));
                        }
                        let (prog, ip, dec_dt, kept_dt, sgb) = if (ef & (1 << 5)) != 0 {
                            let has_prog = cur.read_bool()?;
                            let ip = u32::from(cur.read_u8()?);
                            let dec_dt: Option<ReductionIoDType> = cur.read_wire()?;
                            let kept_dt: Option<ReductionIoDType> = cur.read_wire()?;
                            let sgb = u32::from(cur.read_u8()?);
                            if ip == 0 || sgb == 0 {
                                return Err(XlaError::Wire(
                                    "non-canonical zero BlockQuantize input_parts or scale_group_blocks".into(),
                                ));
                            }
                            if !has_prog && ip == 1 && dec_dt.is_none() && kept_dt.is_none() && sgb == 1 {
                                return Err(XlaError::Wire(
                                    "non-canonical empty BlockQuantize option record".into(),
                                ));
                            }
                            let prog = if has_prog {
                                Some(cur.read_wire()?)
                            } else {
                                None
                            };
                            (prog, ip, dec_dt, kept_dt, sgb)
                        } else {
                            (None, 1u32, None, None, 1u32)
                        };
                        let slices = if (ef & (1 << 6)) != 0 {
                            let n = usize::from(cur.read_u16()?);
                            if n == 0 {
                                return Err(XlaError::Wire(
                                    "non-canonical empty BlockQuantize slices".into(),
                                ));
                            }
                            let sl = cur.read_bytes_bounded(n, "BlockQuantize slices")?;
                            if sl.as_slice() == [0] {
                                return Err(XlaError::Wire(
                                    "non-canonical default BlockQuantize slices [0]".into(),
                                ));
                            }
                            sl
                        } else {
                            Vec::new()
                        };
                        let slice_planes = (ef & (1 << 7)) != 0;
                        if slice_planes && slices.is_empty() {
                            return Err(XlaError::Wire(
                                "non-canonical BlockQuantize slice_planes without slices".into(),
                            ));
                        }
                        (ef, rt, prog, ip, dec_dt, kept_dt, sgb, slices, slice_planes)
                    } else {
                        (0u8, None, None, 1u32, None, None, 1u32, Vec::new(), false)
                    };
                let dynamic_tensor_scale = (ext_flags & (1 << 4)) != 0;
                let fmt_flag = (flags & (1 << 7)) != 0;
                let per_row_46_mae = fmt_flag && matches!(format, BlockQuantFormat::NvFp4);
                let ceil_pow2_scale = fmt_flag && matches!(format, BlockQuantFormat::MxFp8);
                let row_width_hint = if per_row_46_mae { cur.read_u32()? } else { 0u32 };
                if per_row_46_mae && (slice_planes || !slices.is_empty()) {
                    return Err(XlaError::Wire(
                        "non-canonical BlockQuantize per_row_46_mae with slices".into(),
                    ));
                }
                if ceil_pow2_scale
                    && (scale_group_blocks != 1
                        || slice_planes
                        || !slices.is_empty())
                {
                    return Err(XlaError::Wire(
                        "non-canonical BlockQuantize ceil_pow2_scale config".into(),
                    ));
                }
                let needs_scalar = matches!(format, BlockQuantFormat::NvFp4)
                    && !dynamic_tensor_scale
                    && !per_row_46_mae;
                if has_tscale != needs_scalar {
                    return Err(XlaError::Wire(
                        "BlockQuantize tensor_scale presence disagrees with format/dynamic_tensor_scale".into(),
                    ));
                }
                Self::BlockQuantize {
                    spec: BlockQuantizeSpec {
                        target_sm,
                        io_dtype,
                        format,
                        transpose: (flags & 1) != 0,
                        tiled_scales: (flags & (1 << 1)) != 0,
                        dual_orientation: (ext_flags & 1) != 0,
                        tiled_scales_col: (ext_flags & (1 << 1)) != 0,
                        batched: (ext_flags & (1 << 2)) != 0,
                        has_live: (ext_flags & (1 << 3)) != 0,
                        rounded_to,
                        dynamic_tensor_scale,
                        fused_gated_swiglu: (flags & (1 << 2)) != 0,
                        keep_activation: (flags & (1 << 3)) != 0,
                        accurate: (flags & (1 << 4)) != 0,
                        uses_pdl: (flags & (1 << 5)) != 0,
                        threads_per_block,
                    },
                    tensor_scale_bits,
                    opts: BlockQuantizePlanOpts {
                        prologue, input_parts, decoded_dtype, kept_dtype,
                        scale_group_blocks, slices, slice_planes, per_row_46_mae, row_width_hint,
                        ceil_pow2_scale,
                    },
                }
            }
            TAG_TOP_K_MASK => {
                let io_dtype: ReductionIoDType = cur.read_wire()?;
                let flags = cur.read_flags_u8(5, "TopKMask")?;
                let top_k = cur.read_u32()?;
                let threads_per_block = cur.read_u32()?;
                Self::TopKMask {
                    spec: TopKMaskSpec {
                        target_sm,
                        io_dtype,
                        top_k,
                        emit_indices: (flags & 1) != 0,
                        emit_values: (flags & (1 << 1)) != 0,
                        has_keep: (flags & (1 << 3)) != 0,
                        mask_output: (flags & (1 << 4)) != 0,
                        uses_pdl: (flags & (1 << 2)) != 0,
                        threads_per_block,
                    },
                }
            }
            TAG_CHUNKED_PREFIX_SCAN => {
                let op: PrefixScanOp = cur.read_wire()?;
                let flags = cur.read_u8()?;
                let threads_per_block = cur.read_u32()?;
                let (channels, mode) = if flags & (1 << 5) != 0 {
                    // Canonical trailer layout after `threads_per_block`:
                    // - 0 bytes: unit scale, scalar (`vec_lanes = 1`), default F32/Spec (legacy RXS4 v6)
                    // - 1 byte:  unit scale, specialized `vec_lanes` in `{2, 4}`, default F32/Spec
                    // - 2 bytes: `[vec_lanes in {1, 2, 4}, mode_byte in 1..=8]` (non-default ScanMode)
                    // - 4 bytes: non-unit f32 scale, scalar (`vec_lanes = 1`), default F32/Spec (legacy RXS4 v6)
                    // - 5 bytes: non-unit f32 scale + specialized `vec_lanes` in `{2, 4}`, default F32/Spec
                    let read_wide_lanes = |cur: &mut PlanCursor<'_>| -> Result<u8, XlaError> {
                        let lanes = cur.read_u8()?;
                        if !matches!(lanes, 2 | 4) {
                            return Err(XlaError::Wire(format!(
                                "non-canonical channel scan vector width {lanes}"
                            )));
                        }
                        Ok(lanes)
                    };
                    let (scale, vec_lanes, mode) = match cur.remaining() {
                        0 => (1.0f32, 1u8, ScanMode::default()),
                        1 => (1.0f32, read_wide_lanes(&mut cur)?, ScanMode::default()),
                        2 => {
                            let lanes = cur.read_u8()?;
                            if !matches!(lanes, 1 | 2 | 4) {
                                return Err(XlaError::Wire(format!(
                                    "invalid channel scan vector width {lanes}"
                                )));
                            }
                            let mode = ScanMode::decode_byte(cur.read_u8()?).ok_or_else(|| {
                                XlaError::Wire("invalid channel scan mode byte".into())
                            })?;
                            (1.0f32, lanes, mode)
                        }
                        4 | 5 => {
                            let scale = f32::from_bits(cur.read_u32()?);
                            if scale == 1.0 {
                                return Err(XlaError::Wire(
                                    "non-canonical unit channel scan scale".into(),
                                ));
                            }
                            let lanes = if cur.remaining() == 1 {
                                read_wide_lanes(&mut cur)?
                            } else {
                                1u8
                            };
                            (scale, lanes, ScanMode::default())
                        }
                        n => {
                            return Err(XlaError::Wire(format!(
                                "unexpected channel scan trailer length {n}"
                            )));
                        }
                    };
                    (
                        Some(
                            ScanTerms::new(scale, flags & (1 << 6) != 0, flags & (1 << 7) != 0)
                                .and_then(|t| t.with_vec_lanes(vec_lanes))
                                .map_err(|e| XlaError::Wire(e.into()))?,
                        ),
                        mode,
                    )
                } else if flags >> 6 != 0 {
                    return Err(XlaError::Wire("channel operands on a row scan".into()));
                } else {
                    let mode = match cur.remaining() {
                        0 => ScanMode::default(),
                        1 => ScanMode::decode_byte(cur.read_u8()?).ok_or_else(|| {
                            XlaError::Wire("invalid row scan mode byte".into())
                        })?,
                        n => {
                            return Err(XlaError::Wire(format!(
                                "unexpected row scan trailer length {n}"
                            )));
                        }
                    };
                    (None, mode)
                };
                Self::ChunkedPrefixScan {
                    channels,
                    mode,
                    spec: ChunkedPrefixScanSpec {
                        target_sm,
                        op,
                        exclusive: (flags & 1) != 0,
                        reverse: (flags & (1 << 1)) != 0,
                        emit_chunk_totals: (flags & (1 << 2)) != 0,
                        has_carry_in: (flags & (1 << 3)) != 0,
                        uses_pdl: (flags & (1 << 4)) != 0,
                        threads_per_block,
                    },
                }
            }
            TAG_ROW_CHAIN => {
                let io_dtype: ReductionIoDType = cur.read_wire()?;
                let out_dtype: ReductionIoDType = cur.read_wire()?;
                let red_tag = cur.read_u8()?;
                let red_flags = cur.read_u8()?;
                let reduce = match red_tag {
                    0 => {
                        if red_flags != 0 {
                            return Err(XlaError::Wire("RowChain None has nonzero reduce flags".into()));
                        }
                        RowChainReduce::None
                    }
                    1 => {
                        if red_flags != 0 {
                            return Err(XlaError::Wire("RowChain Sum has nonzero reduce flags".into()));
                        }
                        RowChainReduce::Sum
                    }
                    2 => {
                        if red_flags != 0 {
                            return Err(XlaError::Wire("RowChain Max has nonzero reduce flags".into()));
                        }
                        RowChainReduce::Max
                    }
                    3 => {
                        if red_flags != 0 {
                            return Err(XlaError::Wire("RowChain Mean has nonzero reduce flags".into()));
                        }
                        RowChainReduce::Mean
                    }
                    4 => {
                        if (red_flags >> 2) != 0 {
                            return Err(XlaError::Wire(format!(
                                "unknown RowChain RmsNorm flags {red_flags:#x}"
                            )));
                        }
                        let has_weight = (red_flags & 1) != 0;
                        let weight_offset = (red_flags & (1 << 1)) != 0;
                        if weight_offset && !has_weight {
                            return Err(XlaError::Wire(
                                "RowChain RmsNorm weight_offset requires has_weight".into(),
                            ));
                        }
                        RowChainReduce::RmsNorm {
                            has_weight,
                            weight_offset,
                        }
                    }
                    5 => {
                        if (red_flags >> 2) != 0 {
                            return Err(XlaError::Wire(format!(
                                "unknown RowChain LayerNorm flags {red_flags:#x}"
                            )));
                        }
                        RowChainReduce::LayerNorm {
                            has_weight: (red_flags & 1) != 0,
                            has_bias: (red_flags & (1 << 1)) != 0,
                        }
                    }
                    6 => {
                        if red_flags != 0 {
                            return Err(XlaError::Wire(
                                "RowChain Softmax has nonzero reduce flags".into(),
                            ));
                        }
                        RowChainReduce::Softmax
                    }
                    v => return Err(XlaError::Wire(format!("unknown RowChainReduce tag {v}"))),
                };
                let flags = cur.read_flags_u8(2, "RowChain")?;
                let num_sides = cur.read_u32()?;
                let num_aux_outs = cur.read_u32()?;
                let eps_bits = cur.read_u32()?;
                let threads_per_block = cur.read_u32()?;
                let row_width_hint = cur.read_u32()?;
                let pre_ops = decode_row_chain_ops(&mut cur)?;
                let post_ops = decode_row_chain_ops(&mut cur)?;
                Self::RowChain {
                    spec: RowChainSpec {
                        target_sm,
                        io_dtype,
                        out_dtype,
                        reduce,
                        num_sides,
                        num_aux_outs,
                        eps_bits,
                        accurate: (flags & 1) != 0,
                        uses_pdl: (flags & (1 << 1)) != 0,
                        threads_per_block,
                        row_width_hint,
                    },
                    pre_ops,
                    post_ops,
                }
            }
            TAG_GATED_READ => {
                let io_dtype: ReductionIoDType = cur.read_wire()?;
                let up_dtype: ReductionIoDType = cur.read_wire()?;
                let out_dtype: ReductionIoDType = cur.read_wire()?;
                let flags = cur.read_flags_u8(6, "GatedRead")?;
                let ways = cur.read_u32()?;
                let run_cols = cur.read_u32()?;
                let threads_per_block = cur.read_u32()?;
                let row_width_hint = cur.read_u32()?;
                let backward = (flags & 1) != 0;
                let streams_prologue = if (flags & (1 << 5)) != 0 {
                    Some(cur.read_wire()?)
                } else {
                    None
                };
                let cotangent = if (flags & (1 << 4)) != 0 {
                    if !backward {
                        return Err(XlaError::Wire(
                            "GatedRead cotangent hook flag set on forward plan".into(),
                        ));
                    }
                    Some(decode_collapsed_cotangent(&mut cur, ways, "GatedRead hook_outs")?)
                } else {
                    None
                };
                Self::GatedRead {
                    spec: GatedReadSpec {
                        target_sm,
                        io_dtype,
                        up_dtype,
                        out_dtype,
                        ways,
                        run_cols,
                        backward,
                        has_other: (flags & (1 << 1)) != 0,
                        accurate: (flags & (1 << 2)) != 0,
                        uses_pdl: (flags & (1 << 3)) != 0,
                        threads_per_block,
                        row_width_hint,
                    },
                    streams_prologue,
                    cotangent,
                }
            }
            TAG_ROW_MAP => {
                let flags = cur.read_flags_u8(2, "RowMap")?;
                let threads_per_block = cur.read_u32()?;
                let row_width_hint = cur.read_u32()?;
                let program: Program = cur.read_wire()?;
                let n_outs = usize::from(cur.read_u8()?);
                if n_outs.saturating_mul(3) > cur.remaining() {
                    return Err(XlaError::Wire(format!(
                        "RowMap outputs count {n_outs} exceeds remaining {} bytes",
                        cur.remaining()
                    )));
                }
                let mut entries = Vec::with_capacity(n_outs);
                for _ in 0..n_outs {
                    let otag = cur.read_u8()?;
                    let cnt = cur.read_u16()?;
                    entries.push((otag, cnt));
                }
                let outputs = RowMapOut::from_wire(&entries, &program).map_err(XlaError::Wire)?;
                Self::RowMap {
                    spec: RowMapSpec {
                        target_sm,
                        accurate: (flags & 1) != 0,
                        uses_pdl: (flags & (1 << 1)) != 0,
                        threads_per_block,
                        row_width_hint,
                    },
                    program,
                    outputs,
                }
            }
            v => return Err(XlaError::Wire(format!("unknown Stage4RowsPlan tag {v}"))),
        };
        cur.finish()?;
        plan.validate_self().map_err(XlaError::Wire)?;
        Ok((plan, max_smem_bytes, sm_count))
    }
}

fn width_hint_from(operands: &[TensorDesc], divisor: u64, explicit: u32) -> u32 {
    if explicit > 0 {
        return explicit;
    }
    let cols = operands
        .first()
        .and_then(|t| t.dims.get(1).copied())
        .unwrap_or(0);
    let logical = if divisor > 1 { cols / divisor } else { cols };
    logical.min(u32::MAX as u64) as u32
}

fn parse_row_map_aliases(raw: Option<&str>) -> Result<Vec<OutputAlias>, String> {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(Vec::new());
    };
    let mut aliases = Vec::new();
    for entry in s.split(',') {
        let entry = entry.trim();
        let Some((ret_s, arg_s)) = entry.split_once(':') else {
            return Err(format!("invalid row_map alias {entry:?} (expected 'ret_idx:arg_idx')"));
        };
        let result_index: u32 = ret_s
            .trim()
            .parse()
            .map_err(|_| format!("invalid row_map alias result index in {entry:?}"))?;
        let operand_index: u32 = arg_s
            .trim()
            .parse()
            .map_err(|_| format!("invalid row_map alias operand index in {entry:?}"))?;
        if aliases.iter().any(|a: &OutputAlias| {
            a.result_index == result_index || a.operand_index == operand_index
        }) {
            return Err(format!(
                "duplicate result or operand index in row_map aliases ({result_index}:{operand_index})"
            ));
        }
        aliases.push(OutputAlias {
            result_index,
            operand_index,
        });
    }
    Ok(aliases)
}

fn validate_row_map_aliases(
    req: &RegionPlanRequest,
    allowed: &[rime_ptx::codegen::abi::AliasRule],
    aliases: &[OutputAlias],
    results_optional: bool,
) -> Result<(), String> {
    for &OutputAlias {
        result_index,
        operand_index,
    } in aliases
    {
        let permitted = allowed.iter().any(|rule| {
            u32::from(rule.ret_index) == result_index && u32::from(rule.arg_index) == operand_index
        });
        if !permitted {
            return Err(format!(
                "row_map alias ({result_index} -> {operand_index}) is not allowed by kernel ABI"
            ));
        }
        let Some(op) = req.operands.get(operand_index as usize) else {
            return Err(format!(
                "row_map alias operand {operand_index} out of range ({})",
                req.operands.len()
            ));
        };
        if !results_optional || !req.results.is_empty() {
            let Some(res) = req.results.get(result_index as usize) else {
                return Err(format!(
                    "row_map alias result {result_index} out of range ({})",
                    req.results.len()
                ));
            };
            if op.dtype != res.dtype || op.dims != res.dims {
                return Err(format!(
                    "row_map alias ({result_index} -> {operand_index}) shape/dtype mismatch"
                ));
            }
        }
    }
    Ok(())
}

fn build_rows_plan(
    req: &RegionPlanRequest,
    target_sm: TargetSm,
) -> Result<Result<(Stage4RowsPlan, Vec<OutputAlias>), String>, XlaError> {
    let mut attrs = AttrMap::build(&req.composite_name, &req.attrs)?;
    let first_io = req
        .operands
        .first()
        .and_then(|t| wire_dtype_to_io_dtype(t.dtype));
    let threads = attrs.take_u32("threads_per_block", 0)?;
    let uses_pdl = attrs.take_bool("uses_pdl", false)?;

    let plan = match req.composite_name.as_str() {
        COMPOSITE_ROW_NORM_FWD | COMPOSITE_ROW_NORM_BWD => {
            let Some(io_dtype) = first_io else {
                return Ok(Err("unsupported operand 0 dtype for row_norm".into()));
            };
            let backward = req.composite_name == COMPOSITE_ROW_NORM_BWD;
            let kind = match attrs.take_req_str("kind")? {
                "rmsnorm" => RowNormKind::RmsNorm,
                "layernorm" => RowNormKind::LayerNorm,
                other => return Ok(Err(format!("unsupported row_norm kind {other:?}"))),
            };
            let residual = match attrs.take_str("residual")?.unwrap_or("none") {
                "none" => ResidualMode::None,
                "add" | "stream" => ResidualMode::Add,
                "injected" => ResidualMode::Injected,
                other => return Ok(Err(format!("unsupported residual mode {other:?}"))),
            };
            let gate_form = match attrs.take_str("gate_form")?.unwrap_or("none") {
                "none" => GateForm::None,
                "gate_after" => GateForm::GateAfter,
                "gate_after_rounded" => GateForm::GateAfterRounded,
                "gate_first" => GateForm::GateFirst,
                "gate_first_rounded" => GateForm::GateFirstRounded,
                other => return Ok(Err(format!("unsupported gate_form {other:?}"))),
            };
            let gate_activation =
                match GateActivation::from_str_name(attrs.take_str("gate_activation")?.unwrap_or("silu")) {
                    Ok(activation) => activation,
                    Err(reason) => return Ok(Err(reason)),
                };
            let epilogue = match attrs.take_str("epilogue")?.unwrap_or("plain") {
                "plain" => RowNormEpilogue::Plain,
                "fp8_e4m3" | "row_quantize_fp8_e4m3" => RowNormEpilogue::RowQuantizeFp8E4M3,
                "stats_only" => RowNormEpilogue::StatsOnly,
                other => return Ok(Err(format!("unsupported epilogue {other:?}"))),
            };
            let hint = width_hint_from(&req.operands, 1, attrs.take_u32("row_width_hint", 0)?);
            let spec = RowNormSpec {
                target_sm,
                kind,
                io_dtype,
                residual,
                gate_form,
                gate_activation,
                epilogue,
                has_weight: attrs.take_bool("has_weight", true)?,
                has_bias: attrs.take_bool("has_bias", false)?,
                weight_offset: attrs.take_bool("weight_offset", false)?,
                after_cast: attrs.take_bool("after_cast", false)?,
                inverse_rounded: attrs.take_bool("inverse_rounded", false)?,
                weight_first: attrs.take_bool("weight_first", false)?,
                weight_period: attrs.take_u32("weight_period", 1)?,
                inject_group_size: attrs.take_u32("inject_group_size", 1)?,
                has_stream_cotangent: attrs.take_bool("has_stream_cotangent", false)?,
                accurate: attrs.take_bool("accurate", false)?,
                uses_pdl,
                threads_per_block: threads,
                row_width_hint: hint,
            };
            let eps = attrs.take_f32("eps", 1e-6)?;
            let has_total = if backward {
                false
            } else {
                attrs.take_bool("has_total", false)?
            };
            let emit_msq = if backward {
                false
            } else {
                attrs.take_bool("emit_msq", false)?
            };
            let stat_is_inv = if backward {
                attrs.take_bool("stat_is_inv", false)?
            } else {
                false
            };
            let epilogue_hook = if backward {
                match attrs.take_str("epilogue_hook")? {
                    None => None,
                    Some(text) => match Program::parse(text) {
                        Ok(prog) => Some(prog),
                        Err(err) => {
                            return Ok(Err(format!("invalid row_norm_bwd epilogue_hook: {err}")));
                        }
                    },
                }
            } else {
                match attrs.take_str("hook")? {
                    None => None,
                    Some(text) => match Program::parse(text) {
                        Ok(prog) => Some(prog),
                        Err(err) => {
                            return Ok(Err(format!("invalid row_norm_fwd hook program: {err}")));
                        }
                    },
                }
            };
            let cotangent = if backward {
                match attrs.take_str("hook")? {
                    None => None,
                    Some(text) => match Program::parse(text) {
                        Ok(prog) => Some(prog),
                        Err(err) => return Ok(Err(format!("invalid row_norm_bwd hook program: {err}"))),
                    },
                }
            } else {
                None
            };
            let omit_dx = if backward {
                attrs.take_bool("omit_dx", false)?
            } else {
                false
            };
            // Infer per-operand storage dtypes from actual composite operands & results.
            let opt_diff = |t: Option<&TensorDesc>| -> Option<ReductionIoDType> {
                let dt = wire_dtype_to_io_dtype(t?.dtype)?;
                (dt != io_dtype).then_some(dt)
            };
            let is_stats_only = matches!(spec.epilogue, RowNormEpilogue::StatsOnly);
            let is_fp8 = matches!(spec.epilogue, RowNormEpilogue::RowQuantizeFp8E4M3);
            let is_ln = matches!(spec.kind, RowNormKind::LayerNorm);
            let is_gated = spec.gate_form.is_gated();
            let has_stream = !matches!(spec.residual, ResidualMode::None);
            let has_inject = matches!(spec.residual, ResidualMode::Injected);
            let (out_dtype, weight_dtype, gate_dtype, branch_dtype) = if !backward {
                let out_dt = if !is_stats_only && !is_fp8 {
                    opt_diff(req.results.first())
                } else {
                    None
                };
                let mut idx = 1usize;
                let mut w_dt = None;
                if spec.has_weight {
                    w_dt = opt_diff(req.operands.get(idx));
                    idx += 1;
                }
                if spec.has_bias {
                    if w_dt.is_none() {
                        w_dt = opt_diff(req.operands.get(idx));
                    }
                    idx += 1;
                }
                let br_dt = if has_stream {
                    let dt = opt_diff(req.operands.get(idx));
                    idx += 1;
                    dt
                } else {
                    None
                };
                if has_inject {
                    idx += 1;
                }
                let g_dt = if is_gated {
                    opt_diff(req.operands.get(idx))
                } else {
                    None
                };
                (out_dt, w_dt, g_dt, br_dt)
            } else {
                let out_dt = if !is_stats_only {
                    opt_diff(req.operands.get(1))
                } else {
                    None
                };
                let mut idx = 3usize + usize::from(is_ln);
                let mut w_dt = None;
                if spec.has_weight {
                    w_dt = opt_diff(req.operands.get(idx));
                    idx += 1;
                }
                if spec.has_bias && epilogue_hook.is_some() {
                    if w_dt.is_none() {
                        w_dt = opt_diff(req.operands.get(idx));
                    }
                    idx += 1;
                }
                let g_dt = if is_gated {
                    let dt = opt_diff(req.operands.get(idx));
                    idx += 1;
                    dt
                } else {
                    None
                };
                if spec.has_stream_cotangent {
                    idx += 1;
                }
                let br_dt = if has_inject {
                    opt_diff(req.operands.get(idx))
                } else {
                    None
                };
                (out_dt, w_dt, g_dt, br_dt)
            };
            Stage4RowsPlan::RowNorm {
                spec,
                backward,
                eps_bits: eps.to_bits(),
                opts: RowNormPlanOpts {
                    out_dtype,
                    weight_dtype,
                    gate_dtype,
                    branch_dtype,
                    has_total,
                    emit_msq,
                    stat_is_inv,
                    epilogue_hook,
                    cotangent,
                    omit_dx,
                },
            }
        }
        COMPOSITE_SWIGLU => {
            let Some(io_dtype) = first_io else {
                return Ok(Err("unsupported operand 0 dtype for swiglu".into()));
            };
            let layout = match attrs.take_req_str("layout")? {
                "apart" => SwigluLayout::Apart,
                "packed" => SwigluLayout::Packed,
                other => return Ok(Err(format!("unsupported swiglu layout {other:?}"))),
            };
            let up_dtype = match layout {
                SwigluLayout::Packed => io_dtype,
                SwigluLayout::Apart => match req.operands.get(1).and_then(|t| wire_dtype_to_io_dtype(t.dtype)) {
                    Some(dt) => dt,
                    None => return Ok(Err("unsupported operand 1 dtype for swiglu".into())),
                },
            };
            let backward = attrs.take_req_bool("backward")?;
            let div = if matches!(layout, SwigluLayout::Packed) { 2 } else { 1 };
            let hint = width_hint_from(&req.operands, div, attrs.take_u32("row_width_hint", 0)?);
            Stage4RowsPlan::Swiglu {
                spec: SwigluSpec {
                    target_sm,
                    io_dtype,
                    up_dtype,
                    layout,
                    backward,
                    accurate: attrs.take_bool("accurate", false)?,
                    uses_pdl,
                    threads_per_block: threads,
                    row_width_hint: hint,
                },
            }
        }
        COMPOSITE_MHC_COLLAPSED_NORM => {
            let streams = attrs.take_req_u32("streams")?;
            let backward = attrs.take_req_bool("backward")?;
            let has_weight = attrs.take_bool("has_weight", true)?;
            let formed = match attrs.take_str("formed")? {
                None => None,
                Some(text) => match Program::parse(text) {
                    Ok(prog) => Some(prog),
                    Err(err) => {
                        return Ok(Err(format!(
                            "invalid mhc_collapsed_norm formed program: {err}"
                        )));
                    }
                },
            };
            let epilogue = match attrs.take_str("epilogue_hook")? {
                None => None,
                Some(text) => match Program::parse(text) {
                    Ok(prog) => Some(prog),
                    Err(err) => {
                        return Ok(Err(format!(
                            "invalid mhc_collapsed_norm epilogue_hook program: {err}"
                        )));
                    }
                },
            };
            let hook_attr = attrs.take_str("hook")?;
            let hook_outs_attr = attrs.take_str("hook_outs")?;
            let cotangent = match (hook_attr, hook_outs_attr) {
                (None, None) => None,
                (None, Some(_)) => {
                    return Ok(Err(
                        "mhc_collapsed_norm hook_outs requires hook attribute".into(),
                    ));
                }
                (Some(_), None) => {
                    return Ok(Err(
                        "mhc_collapsed_norm hook requires hook_outs attribute".into(),
                    ));
                }
                (Some(_), Some(_)) if !backward => {
                    return Ok(Err(
                        "mhc_collapsed_norm cotangent hook is valid on backward only".into(),
                    ));
                }
                (Some(text), Some(outs_str)) => {
                    let prog = match Program::parse(text) {
                        Ok(p) => p,
                        Err(err) => {
                            return Ok(Err(format!(
                                "invalid mhc_collapsed_norm hook program: {err}"
                            )));
                        }
                    };
                    let outs = match CollapsedHookOut::parse_list(outs_str, &prog, streams) {
                        Ok(o) => o,
                        Err(reason) => return Ok(Err(reason)),
                    };
                    Some((prog, outs))
                }
            };
            let explicit_io = match attrs.take_str("io_dtype")? {
                None => None,
                Some(s) => match parse_io_dtype_attr(s) {
                    Ok(dt) => Some(dt),
                    Err(reason) => return Ok(Err(reason)),
                },
            };
            let explicit_out = match attrs.take_str("out_dtype")? {
                None => None,
                Some(s) => match parse_io_dtype_attr(s) {
                    Ok(dt) => Some(dt),
                    Err(reason) => return Ok(Err(reason)),
                },
            };
            let explicit_weight = match attrs.take_str("weight_dtype")? {
                None => None,
                Some(s) => match parse_io_dtype_attr(s) {
                    Ok(dt) => Some(dt),
                    Err(reason) => return Ok(Err(reason)),
                },
            };
            let io_dtype = if let Some(dt) = explicit_io {
                dt
            } else if formed.is_none() {
                let Some(dt) = first_io else {
                    return Ok(Err("unsupported operand 0 dtype for mhc_collapsed_norm".into()));
                };
                dt
            } else if backward || has_weight {
                match req.operands.get(1).and_then(|t| wire_dtype_to_io_dtype(t.dtype)) {
                    Some(dt) => dt,
                    None => {
                        return Ok(Err(
                            "unsupported operand 1 dtype for formed mhc_collapsed_norm".into(),
                        ));
                    }
                }
            } else if let Some(dt) = req.results.first().and_then(|t| wire_dtype_to_io_dtype(t.dtype)) {
                dt
            } else if let Some(dt) = formed
                .as_ref()
                .and_then(|p| p.outputs().first())
                .and_then(|o| hook_dtype_to_io_dtype(o.dtype))
            {
                dt
            } else {
                return Ok(Err(
                    "formed weightless mhc_collapsed_norm requires io_dtype or IO-typed result"
                        .into(),
                ));
            };
            let opt_diff = |t: Option<&TensorDesc>| -> Option<ReductionIoDType> {
                let dt = wire_dtype_to_io_dtype(t?.dtype)?;
                (dt != io_dtype).then_some(dt)
            };
            let out_dtype = if let Some(dt) = explicit_out {
                (dt != io_dtype).then_some(dt)
            } else if backward {
                let dy_idx = 1 + usize::from(formed.is_none());
                opt_diff(req.operands.get(dy_idx))
            } else {
                opt_diff(req.results.first())
            };
            let weight_dtype = if !has_weight {
                None
            } else if let Some(dt) = explicit_weight {
                (dt != io_dtype).then_some(dt)
            } else if backward {
                let w_idx = 3 + usize::from(formed.is_none());
                opt_diff(req.operands.get(w_idx))
            } else {
                let w_idx = 1 + usize::from(formed.is_none());
                opt_diff(req.operands.get(w_idx))
            };
            let weight_first = attrs.take_bool("weight_first", false)?;
            let inverse_rounded = attrs.take_bool("inverse_rounded", false)?;
            let explicit_hint = attrs.take_u32("row_width_hint", 0)?;
            let hint = if formed.is_none() {
                width_hint_from(&req.operands, u64::from(streams.max(1)), explicit_hint)
            } else if explicit_hint > 0 {
                explicit_hint
            } else if backward {
                req.operands
                    .get(1)
                    .and_then(|t| t.dims.get(1).copied())
                    .unwrap_or(0)
                    .min(u32::MAX as u64) as u32
            } else if has_weight {
                req.operands
                    .get(1)
                    .and_then(|t| t.dims.first().copied())
                    .unwrap_or(0)
                    .min(u32::MAX as u64) as u32
            } else {
                req.results
                    .first()
                    .and_then(|t| t.dims.get(1).copied())
                    .unwrap_or(0)
                    .min(u32::MAX as u64) as u32
            };
            let spec = MhcCollapsedNormSpec {
                target_sm,
                io_dtype,
                streams,
                has_weight,
                weight_offset: attrs.take_bool("weight_offset", false)?,
                after_cast: attrs.take_bool("after_cast", false)?,
                backward,
                has_read_cotangent: attrs.take_bool("has_read_cotangent", false)?,
                accurate: attrs.take_bool("accurate", false)?,
                uses_pdl,
                threads_per_block: threads,
                row_width_hint: hint,
            };
            let eps = attrs.take_f32("eps", 1e-6)?;
            Stage4RowsPlan::MhcCollapsedNorm {
                spec,
                opts: MhcCollapsedOptions {
                    out_dtype,
                    weight_dtype,
                    weight_first,
                    inverse_rounded,
                },
                eps_bits: eps.to_bits(),
                formed,
                epilogue,
                cotangent,
            }
        }
        COMPOSITE_MHC_STREAM_MIX => {
            let Some(io_dtype) = first_io else {
                return Ok(Err("unsupported operand 0 dtype for mhc_stream_mix".into()));
            };
            let kind = match attrs.take_req_str("kind")? {
                "memory_blend" => StreamMixKind::MemoryBlend,
                "mhc_residual_mix" | "mhc" => StreamMixKind::MhcResidualMix,
                other => return Ok(Err(format!("unsupported mhc_stream_mix kind {other:?}"))),
            };
            let streams = attrs.take_req_u32("streams")?;
            let backward = attrs.take_req_bool("backward")?;
            let branch_dtype = if backward {
                if req.results.is_empty() {
                    io_dtype
                } else {
                    match req.results.get(1).and_then(|t| wire_dtype_to_io_dtype(t.dtype)) {
                        Some(dt) => dt,
                        None => return Ok(Err("unsupported result 1 dtype for mhc_stream_mix".into())),
                    }
                }
            } else {
                match req.operands.get(3).and_then(|t| wire_dtype_to_io_dtype(t.dtype)) {
                    Some(dt) => dt,
                    None => return Ok(Err("unsupported operand 3 dtype for mhc_stream_mix".into())),
                }
            };
            let hint = width_hint_from(
                &req.operands,
                u64::from(streams.max(1)),
                attrs.take_u32("row_width_hint", 0)?,
            );
            let emit_squares = attrs.take_bool("emit_squares", false)?;
            Stage4RowsPlan::MhcStreamMix {
                spec: MhcStreamMixSpec {
                    target_sm,
                    io_dtype,
                    branch_dtype,
                    kind,
                    streams,
                    backward,
                    uses_pdl,
                    threads_per_block: threads,
                    row_width_hint: hint,
                },
                emit_squares,
            }
        }
        COMPOSITE_SINKHORN => {
            let Some(io_dtype) = first_io else {
                return Ok(Err("unsupported operand 0 dtype for sinkhorn".into()));
            };
            let spec = SinkhornSpec {
                target_sm,
                io_dtype,
                dim: attrs.take_req_u32("dim")?,
                iters: attrs.take_req_u32("iters")?,
                backward: attrs.take_req_bool("backward")?,
                accurate: attrs.take_bool("accurate", false)?,
                uses_pdl,
                threads_per_block: threads,
            };
            let eps = attrs.take_f32("eps", 1e-6)?;
            Stage4RowsPlan::Sinkhorn {
                spec,
                eps_bits: eps.to_bits(),
            }
        }
        COMPOSITE_MIXED_SOURCES => {
            let kind = match attrs.take_req_str("kind")? {
                "anchored" => MixedSourcesKind::Anchored,
                "mixture" => MixedSourcesKind::Mixture,
                other => return Ok(Err(format!("unsupported mixed_sources kind {other:?}"))),
            };
            let sources = attrs.take_req_u32("sources")?;
            let scaled = attrs.take_req_bool("scaled")?;
            let backward = attrs.take_bool("backward", false)?;
            let last_partial = attrs.take_bool("last_partial", false)?;
            let emit_stream = attrs.take_bool("emit_stream", false)?;
            let table_rows = attrs.take_u32("table_rows", 0)?;
            let want_dweights = attrs.take_bool("want_dweights", false)?;
            let has_known = attrs.take_bool("has_known", false)?;
            let has_valid = attrs.take_bool("has_valid", false)?;
            let shifted = attrs.take_bool("shifted", false)?;
            let explicit_n = if last_partial { sources.saturating_sub(1) } else { sources };
            let state_idx = 2
                + usize::from(table_rows > 0)
                + usize::from(matches!(kind, MixedSourcesKind::Anchored))
                + usize::from(has_known)
                + usize::from(has_valid);
            let io_dtype = if explicit_n > 0 {
                let Some(dt) = first_io else {
                    return Ok(Err("unsupported operand 0 dtype for mixed_sources".into()));
                };
                dt
            } else {
                // `last_partial && sources == 1`: `p_sources` is omitted; infer IO dtype from `p_state`.
                match req.operands.get(state_idx).and_then(|t| wire_dtype_to_io_dtype(t.dtype)) {
                    Some(dt) => dt,
                    None => {
                        return Ok(Err(
                            "unsupported state operand dtype for single-partial mixed_sources".into(),
                        ));
                    }
                }
            };
            let explicit_hint = attrs.take_u32("row_width_hint", 0)?;
            let hint = if explicit_hint > 0 {
                explicit_hint
            } else if explicit_n > 0 {
                width_hint_from(&req.operands, u64::from(explicit_n), 0)
            } else if table_rows > 0 {
                req.operands
                    .get(state_idx)
                    .and_then(|t| t.dims.get(1).copied())
                    .unwrap_or(0)
                    .min(u32::MAX as u64) as u32
            } else {
                width_hint_from(&req.operands, 1, 0)
            };
            let spec = MixedSourcesSpec {
                target_sm,
                io_dtype,
                kind,
                sources,
                scaled,
                has_known,
                has_valid,
                shifted,
                accurate: attrs.take_bool("accurate", false)?,
                uses_pdl,
                threads_per_block: threads,
                row_width_hint: hint,
            };
            let opts = MixedSourcesOptions {
                backward,
                last_partial,
                emit_stream,
                table_rows,
                want_dweights,
            };
            let eps = attrs.take_f32("eps", 1e-6)?;
            Stage4RowsPlan::MixedSources {
                spec,
                opts,
                eps_bits: eps.to_bits(),
            }
        }
        COMPOSITE_GATED_READ => {
            let Some(up_dtype) = first_io else {
                return Ok(Err("unsupported operand 0 (up) dtype for gated_read".into()));
            };
            let Some(io_dtype) = req.operands.get(1).and_then(|t| wire_dtype_to_io_dtype(t.dtype)) else {
                return Ok(Err("unsupported operand 1 (streams) dtype for gated_read".into()));
            };
            let ways = attrs.take_req_u32("ways")?;
            let backward = attrs.take_req_bool("backward")?;
            let run_cols = attrs.take_u32("run_cols", 0)?;
            let has_other = attrs.take_bool("has_other", false)?;
            let out_dtype = if backward {
                match req.operands.get(2).and_then(|t| wire_dtype_to_io_dtype(t.dtype)) {
                    Some(dt) => dt,
                    None => return Ok(Err("unsupported operand 2 (d_read) dtype for gated_read".into())),
                }
            } else {
                req.results
                    .first()
                    .and_then(|t| wire_dtype_to_io_dtype(t.dtype))
                    .unwrap_or(io_dtype)
            };
            let streams_prologue = match attrs.take_str("streams_prologue")? {
                None => None,
                Some(text) => match Program::parse(text) {
                    Ok(p) => Some(p),
                    Err(err) => {
                        return Ok(Err(format!("invalid gated_read streams_prologue: {err}")));
                    }
                },
            };
            let hook_attr = attrs.take_str("hook")?;
            let hook_outs_attr = attrs.take_str("hook_outs")?;
            let cotangent = match (hook_attr, hook_outs_attr) {
                (None, None) => None,
                (None, Some(_)) => return Ok(Err("gated_read hook_outs requires hook attribute".into())),
                (Some(_), None) => return Ok(Err("gated_read hook requires hook_outs attribute".into())),
                (Some(_), Some(_)) if !backward => {
                    return Ok(Err("gated_read cotangent hook is valid on backward only".into()));
                }
                (Some(text), Some(outs_str)) => {
                    let prog = match Program::parse(text) {
                        Ok(p) => p,
                        Err(err) => return Ok(Err(format!("invalid gated_read hook program: {err}"))),
                    };
                    let outs = match CollapsedHookOut::parse_list(outs_str, &prog, ways) {
                        Ok(o) => o,
                        Err(reason) => return Ok(Err(reason)),
                    };
                    Some((prog, outs))
                }
            };
            let hint = width_hint_from(
                &req.operands,
                u64::from(ways.max(1)),
                attrs.take_u32("row_width_hint", 0)?,
            );
            Stage4RowsPlan::GatedRead {
                spec: GatedReadSpec {
                    target_sm,
                    io_dtype,
                    up_dtype,
                    out_dtype,
                    ways,
                    run_cols,
                    backward,
                    has_other,
                    accurate: attrs.take_bool("accurate", false)?,
                    uses_pdl,
                    threads_per_block: threads,
                    row_width_hint: hint,
                },
                streams_prologue,
                cotangent,
            }
        }
        COMPOSITE_BLOCK_QUANTIZE => {
            let Some(io_dtype) = first_io else {
                return Ok(Err("unsupported operand 0 dtype for block_quantize".into()));
            };
            let format = match attrs.take_req_str("format")? {
                "mxfp8" => BlockQuantFormat::MxFp8,
                "nvfp4" => BlockQuantFormat::NvFp4,
                other => return Ok(Err(format!("unsupported block_quantize format {other:?}"))),
            };
            let inferred_batched = req.operands.first().is_some_and(|t| t.dims.len() == 3);
            let batched = attrs.take_bool("batched", inferred_batched)?;
            let dual_orientation = attrs.take_bool("dual_orientation", false)?;
            let tiled_scales = attrs.take_bool("tiled_scales", false)?;
            let tiled_scales_col = attrs.take_bool("tiled_scales_col", false)?;
            let has_live = attrs.take_bool("has_live", false)?;
            let rounded_to = match attrs.take_str("rounded_to")? {
                Some(s) => match parse_io_dtype_attr(s) {
                    Ok(dt) => Some(dt),
                    Err(msg) => return Ok(Err(msg)),
                },
                None => None,
            };
            let dynamic_tensor_scale = attrs.take_bool("dynamic_tensor_scale", false)?;
            let per_row_46_mae = attrs.take_bool("per_row_46_mae", false)?;
            let tensor_scale_bits = match (format, dynamic_tensor_scale, per_row_46_mae) {
                (BlockQuantFormat::NvFp4, false, false) => {
                    Some(attrs.take_req_f32("tensor_scale")?.to_bits())
                }
                _ => None,
            };
            let prologue = match attrs.take_str("prologue")? {
                None => None,
                Some(text) => match Program::parse(text) {
                    Ok(p) => Some(p),
                    Err(err) => return Ok(Err(format!("invalid block_quantize prologue: {err}"))),
                },
            };
            let fused_gated_swiglu = attrs.take_bool("fused_gated_swiglu", false)?;
            let keep_activation = attrs.take_bool("keep_activation", false)?;
            let raw_input_parts = attrs.take_u32("input_parts", 1)?;
            let input_parts = if fused_gated_swiglu {
                match raw_input_parts {
                    1 | 2 => 2,
                    other => {
                        return Ok(Err(format!(
                            "block_quantize fused_gated_swiglu requires input_parts == 2 (got {other})"
                        )));
                    }
                }
            } else {
                raw_input_parts
            };
            let decoded_dtype = match attrs.take_str("decoded_dtype")? {
                None => None,
                Some(s) => match parse_io_dtype_attr(s) {
                    Ok(dt) => Some(dt),
                    Err(msg) => return Ok(Err(msg)),
                },
            };
            let kept_dtype = match attrs.take_str("kept_dtype")? {
                None => None,
                Some(s) => match parse_io_dtype_attr(s) {
                    Ok(dt) => Some(dt),
                    Err(msg) => return Ok(Err(msg)),
                },
            };
            let scale_group_blocks = attrs.take_u32("scale_group_blocks", 1)?;
            let ceil_pow2_scale = attrs.take_bool("ceil_pow2_scale", false)?;
            let slices = match attrs.take_u32_list("slices")? {
                None => Vec::new(),
                Some(raw) if raw.is_empty() || raw.as_slice() == [0] => Vec::new(),
                Some(raw) => {
                    let mut out = Vec::with_capacity(raw.len());
                    for v in raw {
                        let Ok(b) = u8::try_from(v) else {
                            return Ok(Err(format!("block_quantize slice term {v} exceeds u8")));
                        };
                        out.push(b);
                    }
                    out
                }
            };
            let slice_planes = attrs.take_bool("slice_planes", false)?;
            let row_width_hint = if per_row_46_mae {
                let parts_u64 = u64::from(input_parts.max(1));
                req.operands
                    .first()
                    .and_then(|t| t.dims.get(1).copied())
                    .filter(|&w| w > 0 && w.is_multiple_of(parts_u64))
                    .and_then(|w| u32::try_from(w / parts_u64).ok())
                    .unwrap_or(0)
            } else {
                0
            };
            Stage4RowsPlan::BlockQuantize {
                spec: BlockQuantizeSpec {
                    target_sm,
                    io_dtype,
                    format,
                    transpose: attrs.take_bool("transpose", false)?,
                    tiled_scales,
                    dual_orientation,
                    tiled_scales_col,
                    batched,
                    has_live,
                    rounded_to,
                    dynamic_tensor_scale,
                    fused_gated_swiglu,
                    keep_activation,
                    accurate: attrs.take_bool("accurate", false)?,
                    uses_pdl,
                    threads_per_block: threads,
                },
                tensor_scale_bits,
                opts: BlockQuantizePlanOpts {
                    prologue, input_parts, decoded_dtype, kept_dtype,
                    scale_group_blocks, slices, slice_planes, per_row_46_mae, row_width_hint,
                    ceil_pow2_scale,
                },
            }
        }
        COMPOSITE_ROUTER => {
            let top_k = attrs.take_req_u32("top_k")?;
            let renormalize = attrs.take_req_bool("renormalize")?;
            let emit_counts = attrs.take_bool("emit_counts", false)?;
            let accurate = attrs.take_bool("accurate", false)?;
            let score_function = match attrs.take_str("score_function")?.unwrap_or("softmax") {
                "softmax" => RouterScore::Softmax,
                "sigmoid" => RouterScore::Sigmoid,
                "sqrtsoftplus" => RouterScore::SqrtSoftplus,
                other => return Ok(Err(format!("unsupported router score_function {other:?}"))),
            };
            let has_bias = attrs.take_bool("has_bias", false)?;
            let bias_in_weights = attrs.take_bool("bias_in_weights", false)?;
            let expert_groups = attrs.take_u32("expert_groups", 1)?;
            let groups_per_token = attrs.take_u32("groups_per_token", 1)?;
            let group_score = match attrs.take_str("group_score")?.unwrap_or("top2") {
                "top2" => RouterGroupScore::Top2,
                "max" => RouterGroupScore::Max,
                other => return Ok(Err(format!("unsupported router group_score {other:?}"))),
            };
            let excluded_group_score_bits = match attrs.take_opt_f64("excluded_group_score")? {
                Some(v) => {
                    let f = v as f32;
                    if f.is_nan() {
                        return Ok(Err("router excluded_group_score must not be NaN".into()));
                    }
                    Some(f.to_bits())
                }
                None => None,
            };
            let weps = attrs.take_opt_f64("weight_sum_epsilon")?.unwrap_or(0.0) as f32;
            let wmin = attrs.take_opt_f64("weight_sum_min")?.unwrap_or(0.0) as f32;
            if !weps.is_finite() || weps < 0.0 || !wmin.is_finite() || wmin < 0.0 {
                return Ok(Err(
                    "router weight_sum_epsilon and weight_sum_min must be finite non-negative".into(),
                ));
            }
            if expert_groups > 1 {
                if groups_per_token == 0 || groups_per_token > expert_groups {
                    return Ok(Err(format!(
                        "router groups_per_token ({groups_per_token}) must be in 1..={expert_groups}"
                    )));
                }
                if let Some(op0) = req.operands.first()
                    && op0.dims.len() == 2
                {
                    let experts = op0.dims[1];
                    if experts < u64::from(top_k) {
                        return Ok(Err(format!(
                            "router experts ({experts}) must be >= top_k ({top_k})"
                        )));
                    }
                    if !experts.is_multiple_of(u64::from(expert_groups)) {
                        return Ok(Err(format!(
                            "router experts ({experts}) must be divisible by expert_groups ({expert_groups})"
                        )));
                    }
                    let per_group = experts / u64::from(expert_groups);
                    if matches!(group_score, RouterGroupScore::Top2) && per_group < 2 {
                        return Ok(Err(format!(
                            "router top2 group_score needs >= 2 experts per group, got {per_group}"
                        )));
                    }
                    if u64::from(groups_per_token) * per_group < u64::from(top_k) {
                        return Ok(Err(format!(
                            "router {groups_per_token} groups of {per_group} hold fewer than top_k ({top_k})"
                        )));
                    }
                }
            }
            let atomic_counts = emit_counts
                && req.operands.first().is_some_and(|op0| op0.dims.first().copied().unwrap_or(1) > 1);
            Stage4RowsPlan::Router {
                spec: RouterSpec {
                    target_sm,
                    top_k,
                    renormalize,
                    emit_counts,
                    accurate,
                    uses_pdl,
                    threads_per_block: threads,
                },
                opts: RouterOptions {
                    score_function,
                    has_bias,
                    bias_in_weights,
                    expert_groups,
                    groups_per_token,
                    group_score,
                    excluded_group_score_bits,
                    weight_sum_epsilon_bits: weps.to_bits(),
                    weight_sum_min_bits: wmin.to_bits(),
                    atomic_counts,
                },
            }
        }
        COMPOSITE_EXPERT_ORDER => {
            let Some(op0) = req.operands.first() else {
                return Ok(Err("expert_order requires operand 0 (indices)".into()));
            };
            if op0.dtype != crate::wire::Dtype::S32 || op0.dims.len() != 1 {
                return Ok(Err("expert_order requires 1D s32 indices".into()));
            }
            let Some(slots) = u32::try_from(op0.dims[0]).ok().filter(|&n| n > 0) else {
                return Ok(Err("expert_order requires positive 1D slots extent".into()));
            };
            let experts = attrs.take_req_u32("experts")?;
            if experts == 0 {
                return Ok(Err("expert_order requires positive experts".into()));
            }
            Stage4RowsPlan::ExpertOrder {
                spec: ExpertOrderSpec {
                    target_sm,
                    experts,
                    slots,
                    uses_pdl,
                    threads_per_block: threads,
                },
            }
        }
        COMPOSITE_L2_CLIP => {
            let Some(io_dtype) = first_io else {
                return Ok(Err("unsupported operand 0 dtype for l2_clip".into()));
            };
            let Some(op0) = req.operands.first().filter(|t| t.dims.len() == 2) else {
                return Ok(Err("l2_clip requires 2D [R, C] operand 0".into()));
            };
            let Some(cols) = u32::try_from(op0.dims[1]).ok().filter(|&c| c > 0) else {
                return Ok(Err("l2_clip requires positive cols extent".into()));
            };
            let thr = attrs.take_req_f64("threshold")? as f32;
            let eps = attrs.take_opt_f64("eps")?.unwrap_or(1e-6) as f32;
            if !thr.is_finite() || thr <= 0.0 || !eps.is_finite() || eps <= 0.0 {
                return Ok(Err("l2_clip requires finite positive threshold and eps".into()));
            }
            let has_scale = attrs.take_bool("has_scale", false)?;
            let (scale_dtype, scale_period) = if has_scale {
                let Some(op1) = req.operands.get(1).filter(|t| t.dims.len() == 2) else {
                    return Ok(Err("l2_clip with has_scale=true requires 2D [P, C] operand 1".into()));
                };
                let Some(s_dt) = wire_dtype_to_io_dtype(op1.dtype) else {
                    return Ok(Err("unsupported scale dtype for l2_clip".into()));
                };
                let Some(period) = u32::try_from(op1.dims[0]).ok().filter(|&p| p > 0) else {
                    return Ok(Err("l2_clip requires positive scale period".into()));
                };
                (s_dt, period)
            } else {
                (io_dtype, 1)
            };
            Stage4RowsPlan::L2Clip {
                spec: L2ClipSpec {
                    target_sm,
                    io_dtype,
                    has_scale,
                    scale_dtype,
                    scale_period,
                    row_width_hint: cols,
                    uses_pdl,
                    threads_per_block: threads,
                },
                threshold_bits: thr.to_bits(),
                eps_bits: eps.to_bits(),
            }
        }
        COMPOSITE_DEPTH_READ => {
            let Some(io_dtype) = first_io else {
                return Ok(Err("unsupported operand 0 dtype for depth_read".into()));
            };
            let Some(op0) = req.operands.first().filter(|t| t.dims.len() == 3) else {
                return Ok(Err("depth_read requires 3D [R, N, D] operand 0".into()));
            };
            let Some(op1) = req.operands.get(1).filter(|t| t.dims.len() == 2) else {
                return Ok(Err("depth_read requires 2D [Q, D] operand 1".into()));
            };
            let Some(query_dtype) = wire_dtype_to_io_dtype(op1.dtype) else {
                return Ok(Err("unsupported query dtype for depth_read".into()));
            };
            let u32_pos = |v: u64| u32::try_from(v).ok().filter(|&x| x > 0);
            let (Some(base_sources), Some(cols), Some(num_queries)) = (
                u32_pos(op0.dims[1]),
                u32_pos(op0.dims[2]),
                u32_pos(op1.dims[0]),
            ) else {
                return Ok(Err("depth_read requires positive sources/queries/cols".into()));
            };
            let has_extra = attrs.take_bool("has_extra", false)?;
            let normalize_values = attrs.take_bool("normalize_values", false)?;
            let scaled = attrs.take_bool("scaled", false)?;
            let eps = attrs.take_opt_f64("norm_eps")?.unwrap_or(1e-6) as f32;
            if !eps.is_finite() || eps <= 0.0 {
                return Ok(Err("depth_read requires finite positive norm_eps".into()));
            }
            Stage4RowsPlan::DepthRead {
                spec: DepthReadSpec {
                    target_sm,
                    io_dtype,
                    query_dtype,
                    sources: base_sources.saturating_add(u32::from(has_extra)),
                    num_queries,
                    has_extra,
                    normalize_values,
                    scaled,
                    row_width_hint: cols,
                    uses_pdl,
                    threads_per_block: threads,
                },
                eps_bits: eps.to_bits(),
            }
        }
        COMPOSITE_PAIR_RMS_NORM => {
            let Some(u_dtype) = first_io else {
                return Ok(Err("unsupported operand 0 dtype for pair_rms_norm".into()));
            };
            let Some(op0) = req.operands.first().filter(|t| t.dims.len() == 3) else {
                return Ok(Err("pair_rms_norm requires 3D [S_u, R, D] operand 0".into()));
            };
            let Some(op1) = req.operands.get(1).filter(|t| t.dims.len() == 3) else {
                return Ok(Err("pair_rms_norm requires 3D operand 1".into()));
            };
            let Some(raw_dtype) = wire_dtype_to_io_dtype(op1.dtype) else {
                return Ok(Err("unsupported raw dtype for pair_rms_norm".into()));
            };
            let out_dtype = req
                .results
                .first()
                .and_then(|r| wire_dtype_to_io_dtype(r.dtype))
                .unwrap_or(u_dtype);
            let raw_site_inner = attrs.take_bool("raw_site_inner", false)?;
            let raw_site_offset = attrs.take_u32("raw_site_offset", 0)?;
            let emit_sigma = attrs.take_bool("emit_sigma", false)?;
            let eps = attrs.take_opt_f64("eps")?.unwrap_or(1e-6) as f32;
            if !eps.is_finite() || eps <= 0.0 {
                return Ok(Err("pair_rms_norm requires finite positive eps".into()));
            }
            let u32_pos = |v: u64| u32::try_from(v).ok().filter(|&x| x > 0);
            let Some(u_sites) = u32_pos(op0.dims[0]) else {
                return Ok(Err("pair_rms_norm requires positive u sites".into()));
            };
            let Some(cols) = u32_pos(op0.dims[2]) else {
                return Ok(Err("pair_rms_norm requires positive cols".into()));
            };
            let sites = req
                .results
                .first()
                .and_then(|r| r.dims.first().copied())
                .and_then(u32_pos)
                .unwrap_or_else(|| if raw_site_inner { u_sites } else { op1.dims[0] as u32 });
            let raw_total_sites = if raw_site_inner {
                let Some(rt) = u32_pos(op1.dims[1]) else {
                    return Ok(Err("pair_rms_norm requires positive raw_total_sites".into()));
                };
                rt
            } else {
                sites
            };
            if u_sites != 1 && u_sites != sites {
                return Ok(Err("pair_rms_norm u sites must be 1 or match output sites".into()));
            }
            Stage4RowsPlan::PairRmsNorm {
                spec: PairRmsNormSpec {
                    target_sm,
                    u_dtype,
                    raw_dtype,
                    out_dtype,
                    sites,
                    raw_total_sites,
                    raw_site_offset,
                    shared_u: u_sites == 1,
                    raw_site_inner,
                    emit_sigma,
                    row_width_hint: cols,
                    uses_pdl,
                    threads_per_block: threads,
                },
                eps_bits: eps.to_bits(),
            }
        }
        COMPOSITE_CROSS_PASS_BLEND => {
            let Some(u_dtype) = first_io else {
                return Ok(Err("unsupported operand 0 dtype for cross_pass_blend".into()));
            };
            let Some(op0) = req.operands.first().filter(|t| t.dims.len() == 3) else {
                return Ok(Err("cross_pass_blend requires 3D [S_u, R, D] operand 0".into()));
            };
            let Some(op1) = req.operands.get(1).filter(|t| t.dims.len() == 3) else {
                return Ok(Err("cross_pass_blend requires 3D operand 1".into()));
            };
            let Some(op2) = req.operands.get(2).filter(|t| t.dims.len() == 3) else {
                return Ok(Err("cross_pass_blend requires 3D [S, R, G*D] gates operand 2".into()));
            };
            let (Some(raw_dtype), Some(gates_dtype)) = (
                wire_dtype_to_io_dtype(op1.dtype),
                wire_dtype_to_io_dtype(op2.dtype),
            ) else {
                return Ok(Err("unsupported raw or gates dtype for cross_pass_blend".into()));
            };
            let out_dtype = req
                .results
                .first()
                .and_then(|r| wire_dtype_to_io_dtype(r.dtype))
                .unwrap_or(u_dtype);
            let raw_site_inner = attrs.take_bool("raw_site_inner", false)?;
            let raw_site_offset = attrs.take_u32("raw_site_offset", 0)?;
            let additive = attrs.take_bool("additive", false)?;
            let has_sigma = attrs.take_bool("has_sigma", false)?;
            let has_norm = attrs.take_bool("has_norm", false)?;
            let scale_offset = attrs.take_bool("scale_offset", false)?;
            let scale_after_cast = attrs.take_bool("scale_after_cast", false)?;
            let round_before_norm = attrs.take_bool("round_before_norm", false)?;
            let eps = attrs.take_opt_f64("norm_eps")?.unwrap_or(1e-6) as f32;
            if !eps.is_finite() || eps <= 0.0 {
                return Ok(Err("cross_pass_blend requires finite positive norm_eps".into()));
            }
            let u32_pos = |v: u64| u32::try_from(v).ok().filter(|&x| x > 0);
            let (Some(u_sites), Some(cols), Some(sites)) = (
                u32_pos(op0.dims[0]),
                u32_pos(op0.dims[2]),
                u32_pos(op2.dims[0]),
            ) else {
                return Ok(Err("cross_pass_blend requires positive u_sites, sites, cols".into()));
            };
            if u_sites != 1 && u_sites != sites {
                return Ok(Err("cross_pass_blend u sites must be 1 or match gates sites".into()));
            }
            let raw_total_sites = if raw_site_inner {
                let Some(rt) = u32_pos(op1.dims[1]) else {
                    return Ok(Err("cross_pass_blend requires positive raw_total_sites".into()));
                };
                rt
            } else {
                sites
            };
            let (norm_weight_dtype, shared_norm_weight) = if has_norm {
                let nw_idx = 3 + usize::from(has_sigma);
                let Some(nw) = req.operands.get(nw_idx).filter(|t| t.dims.len() == 2) else {
                    return Ok(Err("cross_pass_blend with has_norm=true requires 2D norm_weight".into()));
                };
                let Some(nw_dt) = wire_dtype_to_io_dtype(nw.dtype) else {
                    return Ok(Err("unsupported norm_weight dtype for cross_pass_blend".into()));
                };
                let Some(nw_sites) = u32_pos(nw.dims[0]) else {
                    return Ok(Err("cross_pass_blend requires positive norm_weight sites".into()));
                };
                if nw_sites != 1 && nw_sites != sites {
                    return Ok(Err("cross_pass_blend norm_weight sites must be 1 or match sites".into()));
                }
                (nw_dt, nw_sites == 1)
            } else {
                (out_dtype, true)
            };
            Stage4RowsPlan::CrossPassBlend {
                spec: CrossPassBlendSpec {
                    target_sm,
                    u_dtype,
                    raw_dtype,
                    gates_dtype,
                    norm_weight_dtype,
                    out_dtype,
                    sites,
                    raw_total_sites,
                    raw_site_offset,
                    shared_u: u_sites == 1,
                    raw_site_inner,
                    additive,
                    has_sigma,
                    has_norm,
                    shared_norm_weight,
                    scale_offset,
                    scale_after_cast,
                    round_before_norm,
                    row_width_hint: cols,
                    uses_pdl,
                    threads_per_block: threads,
                },
                eps_bits: eps.to_bits(),
            }
        }
        COMPOSITE_PAGED_KV_WRITE => {
            let Some(io_dtype) = first_io else {
                return Ok(Err("unsupported operand 0 dtype for paged_kv_write".into()));
            };
            if req.operands.len() != 8 {
                return Ok(Err("paged_kv_write requires 8 operands".into()));
            }
            let kp = &req.operands[0];
            let vp = &req.operands[1];
            let tbl = &req.operands[4];
            if kp.dims.len() != 5 || vp.dims.len() != 5 || tbl.dims.len() != 2 {
                return Ok(Err("paged_kv_write expects rank-5 pools and rank-2 page table".into()));
            }
            let u32_pos = |v: u64| u32::try_from(v).ok().filter(|&x| x > 0);
            let (Some(layers), Some(num_kv_heads), Some(num_pages), Some(page_size), Some(head_dim)) = (
                u32_pos(kp.dims[0]),
                u32_pos(kp.dims[1]),
                u32_pos(kp.dims[2]),
                u32_pos(kp.dims[3]),
                u32_pos(kp.dims[4]),
            ) else {
                return Ok(Err("paged_kv_write requires positive k_pool dims".into()));
            };
            let Some(value_dim) = u32_pos(vp.dims[4]) else {
                return Ok(Err("paged_kv_write requires positive value_dim".into()));
            };
            let (Some(table_rows), Some(max_pages)) = (u32_pos(tbl.dims[0]), u32_pos(tbl.dims[1])) else {
                return Ok(Err("paged_kv_write requires positive table dims".into()));
            };
            let plan = Stage4RowsPlan::PagedKvWrite {
                spec: PagedKvWriteSpec {
                    target_sm,
                    io_dtype,
                    layers,
                    num_kv_heads,
                    num_pages,
                    page_size,
                    head_dim,
                    value_dim,
                    table_rows,
                    max_pages,
                    uses_pdl,
                    threads_per_block: threads,
                },
            };
            if let Err(reason) = attrs.ensure_empty() {
                return Ok(Err(reason));
            }
            return Ok(Ok((
                plan,
                vec![
                    OutputAlias { result_index: 0, operand_index: 0 },
                    OutputAlias { result_index: 1, operand_index: 1 },
                ],
            )));
        }
        COMPOSITE_GATHER_ROW => {
            let Some(io_dtype) = first_io else {
                return Ok(Err("unsupported operand 0 dtype for gather_row".into()));
            };
            let kind = match attrs.take_req_str("kind")? {
                "gather_sum" => GatherRowKind::GatherSum,
                "gather_dot" => GatherRowKind::GatherDot,
                other => return Ok(Err(format!("unsupported gather_row kind {other:?}"))),
            };
            let has_weights = attrs.take_bool("has_weights", true)?;
            let has_initial = attrs.take_bool("has_initial", false)?;
            let out_dtype = match attrs.take_str("output_dtype")? {
                Some(s) => match parse_io_dtype_attr(s) {
                    Ok(dt) => dt,
                    Err(msg) => return Ok(Err(msg)),
                },
                None => {
                    if matches!(kind, GatherRowKind::GatherSum) {
                        let init_idx = 2 + usize::from(has_weights);
                        req.results
                            .first()
                            .and_then(|r| wire_dtype_to_io_dtype(r.dtype))
                            .or_else(|| {
                                has_initial
                                    .then(|| req.operands.get(init_idx))
                                    .flatten()
                                    .and_then(|t| wire_dtype_to_io_dtype(t.dtype))
                            })
                            .unwrap_or(io_dtype)
                    } else {
                        ReductionIoDType::F32
                    }
                }
            };
            if matches!(kind, GatherRowKind::GatherDot) && out_dtype != ReductionIoDType::F32 {
                return Ok(Err("gather_dot requires f32 output_dtype".into()));
            }
            let routes = attrs.take_req_u32("routes")?;
            let hint = width_hint_from(&req.operands, 1, attrs.take_u32("row_width_hint", 0)?);
            Stage4RowsPlan::GatherRow {
                spec: GatherRowSpec {
                    target_sm,
                    io_dtype,
                    out_dtype,
                    kind,
                    routes,
                    has_weights,
                    has_initial,
                    uses_pdl,
                    threads_per_block: threads,
                    row_width_hint: hint,
                },
            }
        }
        COMPOSITE_TOP_K_MASK => {
            let Some(io_dtype) = first_io else {
                return Ok(Err("unsupported operand 0 dtype for top_k_mask".into()));
            };
            let has_keep = attrs.take_bool("has_keep", req.operands.len() == 2)?;
            let mask_output = attrs.take_bool(
                "mask_output",
                req.results
                    .first()
                    .is_some_and(|r| r.dtype == crate::wire::Dtype::U8),
            )?;
            Stage4RowsPlan::TopKMask {
                spec: TopKMaskSpec {
                    target_sm,
                    io_dtype,
                    top_k: attrs.take_req_u32("top_k")?,
                    emit_indices: attrs.take_bool("emit_indices", false)?,
                    emit_values: attrs.take_bool("emit_values", false)?,
                    has_keep,
                    mask_output,
                    uses_pdl,
                    threads_per_block: threads,
                },
            }
        }
        COMPOSITE_CHUNKED_PREFIX_SCAN => {
            let (op, ext) = match attrs.take_req_str("op")? {
                "add" => (PrefixScanOp::Add, ScanExtOp::Spec),
                "mul" => (PrefixScanOp::Mul, ScanExtOp::Spec),
                "max" => (PrefixScanOp::Add, ScanExtOp::Max),
                "min" => (PrefixScanOp::Add, ScanExtOp::Min),
                "logsumexp" | "lse" => (PrefixScanOp::LogSumExp, ScanExtOp::Spec),
                "affine" => (PrefixScanOp::Affine, ScanExtOp::Spec),
                other => return Ok(Err(format!("unsupported chunked_prefix_scan op {other:?}"))),
            };
            let dtype = match req.operands.first().map(|t| t.dtype) {
                Some(crate::wire::Dtype::F32) => ScanDType::F32,
                Some(crate::wire::Dtype::S32) => ScanDType::S32,
                Some(crate::wire::Dtype::U32) => ScanDType::U32,
                _ => return Ok(Err("unsupported operand 0 dtype for chunked_prefix_scan".into())),
            };
            let mode = ScanMode { dtype, ext };
            let terms = ScanTerms::new(
                attrs.take_f32("input_scale", 1.0)?,
                attrs.take_bool("has_addend", false)?,
                attrs.take_bool("has_zero_mask", false)?,
            ).map_err(|e| XlaError::InvalidContract { composite: req.composite_name.clone(), detail: e.into() })?;
            let channels = req
                .operands
                .first()
                .filter(|t| t.dims.len() == 3)
                .map(|t| terms.for_channels(t.dims[2]));
            if channels.is_none() && terms.has_terms() {
                return Ok(Err("channel scan terms require a trailing channel axis".into()));
            }
            if validate_scan_mode(op, mode, terms).is_err() {
                return Ok(Err("unsupported chunked_prefix_scan (op, dtype, terms) combination".into()));
            }
            Stage4RowsPlan::ChunkedPrefixScan {
                channels,
                mode,
                spec: ChunkedPrefixScanSpec {
                    target_sm,
                    op,
                    exclusive: attrs.take_bool("exclusive", false)?,
                    reverse: attrs.take_bool("reverse", false)?,
                    emit_chunk_totals: attrs.take_bool("emit_chunk_totals", false)?,
                    has_carry_in: attrs.take_bool("has_carry_in", false)?,
                    uses_pdl,
                    threads_per_block: threads,
                },
            }
        }
        COMPOSITE_ROW_CHAIN => {
            let Some(io_dtype) = first_io else {
                return Ok(Err("unsupported operand 0 dtype for row_chain".into()));
            };
            let out_dtype = match attrs.take_str("out_dtype")? {
                Some(s) => match parse_io_dtype_attr(s) {
                    Ok(dt) => dt,
                    Err(reason) => return Ok(Err(reason)),
                },
                None => match req.results.first().and_then(|t| wire_dtype_to_io_dtype(t.dtype)) {
                    Some(dt) => dt,
                    None => io_dtype,
                },
            };
            let (reduce, has_weight, has_bias, eps_bits) = match attrs
                .take_str("reduce")?
                .unwrap_or("none")
            {
                "none" => (RowChainReduce::None, false, false, 0u32),
                "sum" => (RowChainReduce::Sum, false, false, 0u32),
                "max" => (RowChainReduce::Max, false, false, 0u32),
                "mean" => (RowChainReduce::Mean, false, false, 0u32),
                "softmax" => (RowChainReduce::Softmax, false, false, 0u32),
                "rmsnorm" => {
                    let hw = attrs.take_bool("has_weight", true)?;
                    let wo = attrs.take_bool("weight_offset", false)?;
                    if wo && !hw {
                        return Ok(Err("row_chain rmsnorm weight_offset requires has_weight=true".into()));
                    }
                    let eps = attrs.take_f32("eps", 1e-6)?;
                    if eps < 0.0 {
                        return Ok(Err("row_chain rmsnorm eps must be non-negative".into()));
                    }
                    (
                        RowChainReduce::RmsNorm {
                            has_weight: hw,
                            weight_offset: wo,
                        },
                        hw,
                        false,
                        eps.to_bits(),
                    )
                }
                "layernorm" => {
                    let hw = attrs.take_bool("has_weight", true)?;
                    let hb = attrs.take_bool("has_bias", false)?;
                    let eps = attrs.take_f32("eps", 1e-6)?;
                    if eps < 0.0 {
                        return Ok(Err("row_chain layernorm eps must be non-negative".into()));
                    }
                    (
                        RowChainReduce::LayerNorm {
                            has_weight: hw,
                            has_bias: hb,
                        },
                        hw,
                        hb,
                        eps.to_bits(),
                    )
                }
                other => return Ok(Err(format!("unsupported row_chain reduce {other:?}"))),
            };
            let fixed_ops = 1usize + usize::from(has_weight) + usize::from(has_bias);
            let inferred_sides = req.operands.len().saturating_sub(fixed_ops) as u32;
            let pre_ops = match attrs.take_str("pre_ops")? {
                Some(s) => match parse_row_chain_ops(s) {
                    Ok(ops) => ops,
                    Err(reason) => return Ok(Err(reason)),
                },
                None => Vec::new(),
            };
            let post_ops = match attrs.take_str("post_ops")? {
                Some(s) => match parse_row_chain_ops(s) {
                    Ok(ops) => ops,
                    Err(reason) => return Ok(Err(reason)),
                },
                None => Vec::new(),
            };
            let inferred_aux = if req.results.is_empty() {
                pre_ops
                    .iter()
                    .chain(&post_ops)
                    .filter_map(|op| match *op {
                        RowChainOp::TeeAuxOut(idx) => Some(u32::from(idx) + 1),
                        _ => None,
                    })
                    .max()
                    .unwrap_or(0)
            } else {
                req.results.len().saturating_sub(1) as u32
            };
            let num_sides = attrs.take_u32("num_sides", inferred_sides)?;
            let num_aux_outs = attrs.take_u32("num_aux_outs", inferred_aux)?;
            let hint = width_hint_from(&req.operands, 1, attrs.take_u32("row_width_hint", 0)?);
            Stage4RowsPlan::RowChain {
                spec: RowChainSpec {
                    target_sm,
                    io_dtype,
                    out_dtype,
                    reduce,
                    num_sides,
                    num_aux_outs,
                    eps_bits,
                    accurate: attrs.take_bool("accurate", false)?,
                    uses_pdl,
                    threads_per_block: threads,
                    row_width_hint: hint,
                },
                pre_ops,
                post_ops,
            }
        }
        COMPOSITE_ROW_MAP => {
            let prog_str = attrs.take_req_str("program")?;
            let program = match Program::parse(prog_str) {
                Ok(p) => p,
                Err(err) => return Ok(Err(format!("invalid row_map program: {err}"))),
            };
            let outs_str = attrs.take_str("outputs")?;
            let outputs = match RowMapOut::parse_list(outs_str, &program) {
                Ok(o) => o,
                Err(reason) => return Ok(Err(reason)),
            };
            let aliases_str = attrs.take_str("aliases")?;
            let output_aliases = match parse_row_map_aliases(aliases_str) {
                Ok(a) => a,
                Err(reason) => return Ok(Err(reason)),
            };
            let explicit_hint = attrs.take_u32("row_width_hint", 0)?;
            let hint = if explicit_hint > 0 {
                explicit_hint
            } else {
                use rime_ptx::codegen::hooks::Axis;
                program
                    .sides()
                    .iter()
                    .zip(req.operands.iter())
                    .find_map(|(side, op)| {
                        let col_ax = side.index.rank().checked_sub(1)?;
                        let raw = *op.dims.get(col_ax)?;
                        let parts = match side.index.col {
                            Axis::Block(1) => 1u64,
                            Axis::Part { count, .. } | Axis::Parts(count) => u64::from(count),
                            _ => return None,
                        };
                        Some((raw / parts).min(u32::MAX as u64) as u32)
                    })
                    .unwrap_or(0)
            };
            let plan = Stage4RowsPlan::RowMap {
                spec: RowMapSpec {
                    target_sm,
                    accurate: attrs.take_bool("accurate", false)?,
                    uses_pdl,
                    threads_per_block: threads,
                    row_width_hint: hint,
                },
                program,
                outputs,
            };
            if let Err(reason) = attrs.ensure_empty() {
                return Ok(Err(reason));
            }
            return Ok(Ok((plan, output_aliases)));
        }
        other => return Ok(Err(format!("unsupported rows composite {other:?}"))),
    };
    if let Err(reason) = attrs.ensure_empty() {
        return Ok(Err(reason));
    }
    Ok(Ok((plan, Vec::new())))
}

/// Plans one Stage 4 `rows` `stablehlo.composite` request inside XLA:GPU's HLO pass.
pub fn plan_rows_composite(req: &RegionPlanRequest) -> Result<PlanOutcome, XlaError> {
    Ok(plan_rows_composite_detailed(req, false)?.outcome)
}

pub(crate) fn plan_rows_composite_detailed(
    req: &RegionPlanRequest,
    results_optional: bool,
) -> Result<PlanResult, XlaError> {
    if req.has_inplace_accumulator {
        return Ok(PlanResult::declined(
            "Stage 4 rows composites do not accept an external in-place accumulator".into(),
        ));
    }
    let target_sm = match check_plan_target(req) {
        Ok(sm) => sm,
        Err(reason) => return Ok(PlanResult::declined(reason)),
    };
    let facts = match device_facts(
        target_sm,
        req.target.smem_per_block_optin,
        req.target.sm_count,
    ) {
        Ok(facts) => facts,
        Err(reason) => return Ok(PlanResult::declined(reason)),
    };

    let (mut plan, output_aliases) = match build_rows_plan(req, target_sm)? {
        Ok(p) => p,
        Err(reason) => return Ok(PlanResult::declined(reason)),
    };
    plan.select_ranked_threads(&req.operands, &req.results, &facts);
    let planned = match plan.plan_kernel_with_facts(facts) {
        Ok(planned) => planned,
        Err(reason) => {
            return Ok(PlanResult::declined(format!(
                "Stage 4 {} kernel rejected: {reason:?}",
                plan.composite_name()
            )));
        }
    };
    if let Err(reason) = validate_row_map_aliases(
        req,
        &planned.formal_abi.allowed_aliases,
        &output_aliases,
        results_optional,
    ) {
        return Ok(PlanResult::declined(reason));
    }
    let f32_bits = plan.scalar_f32_bits();
    let seconds = plan.quote_seconds(&req.operands, &req.results, &facts, planned.formal_abi.required_block[0])?;
    let backend_config = plan.encode(facts.max_smem_bytes, facts.multiprocessors)?;
    Ok(finalize_stage4_plan_abi(
        req,
        target_sm,
        &planned.formal_abi,
        planned.isa_plan.ptx_version,
        output_aliases,
        &f32_bits,
        backend_config,
        b"rime.xla.plan.stage4_rows.v1",
        plan.composite_name(),
        results_optional,
    )?
    .with_seconds(seconds))
}

/// Compiles a planned Stage 4 `rows` `"__rime$kernel"` custom call after XLA `LayoutAssignment`.
pub fn compile_rows_kernel(req: &CompileKernelRequest) -> Result<CompiledKernel, XlaError> {
    let (plan, planned_max_smem, planned_sm_count) = Stage4RowsPlan::decode(&req.backend_config)?;
    let target_sm = check_compile_target(req, plan.target_sm(), plan.composite_name())?;
    let mut facts = NvidiaTargetFacts::for_sm(target_sm).map_err(|err| {
        XlaError::Verification(format!(
            "target {target_sm} unsupported by Stage 4 rows: {err:?}"
        ))
    })?;
    if planned_max_smem == 0 || planned_max_smem > facts.max_smem_bytes {
        return Err(XlaError::Verification(format!(
            "planned max_smem_bytes {planned_max_smem} outside [1, {}] for {target_sm}",
            facts.max_smem_bytes
        )));
    }
    facts.max_smem_bytes = planned_max_smem;
    if planned_sm_count == 0 {
        return Err(XlaError::Verification(format!(
            "planned sm_count must be positive for {target_sm}"
        )));
    }
    facts.multiprocessors = planned_sm_count;
    let emitted = plan
        .emit_kernel_with_facts(facts)
        .map_err(|err| emission_failure(plan.composite_name(), emit_reason(err)))?;
    let f32_bits = plan.scalar_f32_bits();
    finalize_stage4_compile(
        req,
        target_sm,
        emitted,
        &f32_bits,
        plan.uses_pdl(),
        plan.composite_name(),
    )
}

// Pure-safe (`#![forbid(unsafe_code)]`) PTX emission unit tests run in `cargo test`;
// skip under Miri so `rime-xla` Miri UB checks focus on the `c_api`/`wire` boundary within CI budget.
#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::wire::CompileKernelResponse;
    use crate::compile::compile_kernel;
    use crate::plan::plan_region;
    use crate::stage4_bridge::{io_dtype_to_u8, row_major_layout};
    use crate::wire::{
        ArchSuffix, AttrValue, CompiledKernelPayload, DeviceTarget, Dtype, KernelArgBinding,
    };

    fn b300_target() -> DeviceTarget {
        DeviceTarget { driver_ptx_major: 8, driver_ptx_minor: 8, ..DeviceTarget::B300 }
    }

    fn tensor(dtype: Dtype, dims: &[u64], with_layout: bool) -> TensorDesc {
        TensorDesc {
            dtype,
            dims: dims.to_vec(),
            minor_to_major: if with_layout {
                row_major_layout(dims.len())
            } else {
                Vec::new()
            },
        }
    }

    fn plan_and_compile(
        name: &str,
        operands: Vec<TensorDesc>,
        results: Vec<TensorDesc>,
        attrs: Vec<(&str, AttrValue)>,
    ) -> crate::wire::KernelLaunchSpec {
        let target = b300_target();
        let req = RegionPlanRequest {
            composite_name: name.into(),
            composite_version: 1,
            target,
            operands: operands.clone(),
            results: results.clone(),
            attrs: attrs.into_iter().map(|(k, v)| (k.into(), v)).collect(),
            has_inplace_accumulator: false,
        };
        let plan = match plan_region(&req).expect("plan_region ok") {
            PlanOutcome::Accepted(plan) => plan,
            other => panic!("expected {name} to be accepted, declined: {other:?}"),
        };
        let fin_ops = operands
            .into_iter()
            .zip(&plan.operand_layouts)
            .map(|(mut t, l)| {
                t.minor_to_major = l.clone();
                t
            })
            .collect();
        let fin_rets = results
            .into_iter()
            .zip(&plan.result_layouts)
            .map(|(mut t, l)| {
                t.minor_to_major = l.clone();
                t
            })
            .collect();
        let creq = CompileKernelRequest {
            backend_config: plan.backend_config,
            target,
            operands: fin_ops,
            results: fin_rets,
            output_aliases: plan.output_aliases,
            ptxas_path: None,
            scratch_dir: None,
        };
        let mut resp = compile_kernel(&creq).expect("compile_kernel ok");
        assert_eq!(resp.launches.len(), 1);
        resp.launches.remove(0)
    }

    #[test]
    fn stage4_rows_composites_plan_verify_abi_and_emit_ptx_with_scalar_args() {
        // 1. RMSNorm forward (BF16 [512, 2560], weight BF16 [2560] -> y BF16 [512, 2560], rstd F32 [512])
        let norm = plan_and_compile(
            COMPOSITE_ROW_NORM_FWD,
            vec![tensor(Dtype::Bf16, &[512, 2560], false), tensor(Dtype::Bf16, &[2560], false)],
            vec![tensor(Dtype::Bf16, &[512, 2560], false), tensor(Dtype::F32, &[512], false)],
            vec![("kind", AttrValue::Str("rmsnorm".into())), ("eps", AttrValue::F64(1e-6))],
        );
        assert!(norm.entry_symbol.starts_with("rime_rows_rmsnorm_fwd_bf16"));
        assert_eq!(norm.grid_dims, [512, 1, 1]);
        assert!(norm.arg_bindings.contains(&KernelArgBinding::ScalarU32(512)));
        assert!(norm.arg_bindings.contains(&KernelArgBinding::ScalarU32(2560)));
        assert!(norm.arg_bindings.contains(&KernelArgBinding::ScalarF32Bits(1e-6f32.to_bits())));
        assert!(matches!(norm.payload, CompiledKernelPayload::Ptx(ref p) if p.contains(&norm.entry_symbol)));

        // 1b. Narrow gated RMSNorm forward (BF16 [133120, 128], weight BF16 [128], gate BF16 [133120, 128])
        //     must lower to the zero-SMEM multi-row warp-per-row kernel (64..=512 threads, zero bar.sync).
        let narrow_gated = plan_and_compile(
            COMPOSITE_ROW_NORM_FWD,
            vec![
                tensor(Dtype::Bf16, &[133_120, 128], false),
                tensor(Dtype::Bf16, &[128], false),
                tensor(Dtype::Bf16, &[133_120, 128], false),
            ],
            vec![
                tensor(Dtype::Bf16, &[133_120, 128], false),
                tensor(Dtype::F32, &[133_120], false),
            ],
            vec![
                ("kind", AttrValue::Str("rmsnorm".into())),
                ("gate_form", AttrValue::Str("gate_after".into())),
                ("gate_activation", AttrValue::Str("silu".into())),
                ("eps", AttrValue::F64(1e-6)),
            ],
        );
        assert!(narrow_gated.entry_symbol.starts_with("rime_rows_rmsnorm_fwd_bf16_"), "{}", narrow_gated.entry_symbol);
        assert_ne!(narrow_gated.entry_symbol, norm.entry_symbol);
        assert_eq!(narrow_gated.shared_memory_bytes, 0);
        assert!((64..=512).contains(&narrow_gated.block_dims[0]), "{:?}", narrow_gated.block_dims);
        let warps = narrow_gated.block_dims[0] / 32;
        assert_eq!(narrow_gated.grid_dims, [133_120u32.div_ceil(warps), 1, 1]);
        assert!(matches!(narrow_gated.payload, CompiledKernelPayload::Ptx(ref p) if !p.contains("bar.sync")));

        // 2. Zero-copy packed SwiGLU forward (BF16 [256, 4096] -> [256, 2048])
        let swiglu = plan_and_compile(
            COMPOSITE_SWIGLU,
            vec![tensor(Dtype::Bf16, &[256, 4096], false)],
            vec![tensor(Dtype::Bf16, &[256, 2048], false)],
            vec![("layout", AttrValue::Str("packed".into())), ("backward", AttrValue::Bool(false))],
        );
        assert!(swiglu.entry_symbol.starts_with("rime_rows_swiglu_fwd_bf16_"));
        assert_eq!(
            swiglu.arg_bindings,
            vec![
                KernelArgBinding::Operand(0),
                KernelArgBinding::Result(0),
                KernelArgBinding::ScalarU32(256),
                KernelArgBinding::ScalarU32(2048),
            ]
        );

        // 2b. Mixed-dtype apart SwiGLU forward & backward (F32 gate + BF16 up -> F32 out;
        //     F32 dy -> F32 dgate, BF16 dup).
        let swiglu_mixed_fwd = plan_and_compile(
            COMPOSITE_SWIGLU,
            vec![
                tensor(Dtype::F32, &[128, 1024], false),
                tensor(Dtype::Bf16, &[128, 1024], false),
            ],
            vec![tensor(Dtype::F32, &[128, 1024], false)],
            vec![("layout", AttrValue::Str("apart".into())), ("backward", AttrValue::Bool(false))],
        );
        assert!(swiglu_mixed_fwd.entry_symbol.starts_with("rime_rows_swiglu_fwd_f32_bf16_"));
        assert_eq!(
            swiglu_mixed_fwd.arg_bindings,
            vec![
                KernelArgBinding::Operand(0),
                KernelArgBinding::Operand(1),
                KernelArgBinding::Result(0),
                KernelArgBinding::ScalarU32(128),
                KernelArgBinding::ScalarU32(1024),
            ]
        );

        let swiglu_mixed_bwd = plan_and_compile(
            COMPOSITE_SWIGLU,
            vec![
                tensor(Dtype::F32, &[128, 1024], false),
                tensor(Dtype::Bf16, &[128, 1024], false),
                tensor(Dtype::F32, &[128, 1024], false),
            ],
            vec![
                tensor(Dtype::F32, &[128, 1024], false),
                tensor(Dtype::Bf16, &[128, 1024], false),
            ],
            vec![("layout", AttrValue::Str("apart".into())), ("backward", AttrValue::Bool(true))],
        );
        assert!(swiglu_mixed_bwd.entry_symbol.starts_with("rime_rows_swiglu_bwd_f32_bf16_"));
        assert_eq!(
            swiglu_mixed_bwd.arg_bindings,
            vec![
                KernelArgBinding::Operand(0),
                KernelArgBinding::Operand(1),
                KernelArgBinding::Operand(2),
                KernelArgBinding::Result(0),
                KernelArgBinding::Result(1),
                KernelArgBinding::ScalarU32(128),
                KernelArgBinding::ScalarU32(1024),
            ]
        );
        // Mixed-dtype apart SwiGLU declines a non-promoted BF16 output or mismatched dup dtype.
        let bad_mixed_out = RegionPlanRequest {
            composite_name: COMPOSITE_SWIGLU.into(),
            composite_version: 1,
            target: b300_target(),
            operands: vec![
                tensor(Dtype::F32, &[128, 1024], false),
                tensor(Dtype::Bf16, &[128, 1024], false),
            ],
            results: vec![tensor(Dtype::Bf16, &[128, 1024], false)],
            attrs: vec![
                ("layout".into(), AttrValue::Str("apart".into())),
                ("backward".into(), AttrValue::Bool(false)),
            ],
            has_inplace_accumulator: false,
        };
        assert!(matches!(plan_region(&bad_mixed_out), Ok(PlanOutcome::Declined(_))));
        // Wire compatibility: same-dtype SwiGLU RXS4 tag 2 keeps its exact legacy byte layout
        // (no mixed flag bit, no trailing up_dtype byte), while mixed sets bit 3 + trailing byte.
        let same_plan = Stage4RowsPlan::Swiglu {
            spec: SwigluSpec {
                target_sm: TargetSm::Sm103a,
                io_dtype: ReductionIoDType::Bf16,
                up_dtype: ReductionIoDType::Bf16,
                layout: SwigluLayout::Apart,
                backward: false,
                accurate: false,
                uses_pdl: false,
                threads_per_block: 0,
                row_width_hint: 1024,
            },
        };
        let mixed_plan = Stage4RowsPlan::Swiglu {
            spec: SwigluSpec {
                io_dtype: ReductionIoDType::F32,
                up_dtype: ReductionIoDType::Bf16,
                ..match same_plan {
                    Stage4RowsPlan::Swiglu { spec } => spec,
                    _ => unreachable!(),
                }
            },
        };
        let same_bytes = same_plan.encode(232_448, 160).unwrap();
        let mixed_bytes = mixed_plan.encode(232_448, 160).unwrap();
        assert_eq!(mixed_bytes.len(), same_bytes.len() + 1);
        assert_eq!(Stage4RowsPlan::decode(&same_bytes).unwrap(), (same_plan, 232_448, 160));
        assert_eq!(Stage4RowsPlan::decode(&mixed_bytes).unwrap(), (mixed_plan, 232_448, 160));
        let mut bad_noncanon = mixed_bytes;
        *bad_noncanon.last_mut().unwrap() = io_dtype_to_u8(ReductionIoDType::F32);
        assert!(Stage4RowsPlan::decode(&bad_noncanon).is_err());

        // 3. Sinkhorn forward (F32 [64, 16] -> [64, 16], dim=4, iters=20) & hc12 backward (dim=12)
        let sinkhorn = plan_and_compile(
            COMPOSITE_SINKHORN,
            vec![tensor(Dtype::F32, &[64, 16], false)],
            vec![tensor(Dtype::F32, &[64, 16], false)],
            vec![
                ("dim", AttrValue::I64(4)),
                ("iters", AttrValue::I64(20)),
                ("backward", AttrValue::Bool(false)),
                ("eps", AttrValue::F64(1e-5)),
            ],
        );
        assert!(sinkhorn.entry_symbol.contains("sinkhorn"));
        assert!(sinkhorn.arg_bindings.contains(&KernelArgBinding::ScalarU32(64)));
        assert!(sinkhorn.arg_bindings.contains(&KernelArgBinding::ScalarF32Bits(1e-5f32.to_bits())));

        let sinkhorn12 = plan_and_compile(
            COMPOSITE_SINKHORN,
            vec![
                tensor(Dtype::Bf16, &[32, 144], false),
                tensor(Dtype::Bf16, &[32, 144], false),
            ],
            vec![tensor(Dtype::Bf16, &[32, 144], false)],
            vec![
                ("dim", AttrValue::I64(12)),
                ("iters", AttrValue::I64(20)),
                ("backward", AttrValue::Bool(true)),
            ],
        );
        assert!(sinkhorn12.entry_symbol.starts_with("rime_rows_sinkhorn_bwd_bf16_"));

        // 3b. Mixed-dtype memory_blend (bf16 lanes + f32 total) fwd & bwd, and gather_sum with
        //     f32 initial & output over bf16 rows.
        let mb_fwd = plan_and_compile(
            COMPOSITE_MHC_STREAM_MIX,
            vec![
                tensor(Dtype::Bf16, &[16, 256], false),
                tensor(Dtype::F32, &[16, 16], false),
                tensor(Dtype::F32, &[16, 4], false),
                tensor(Dtype::F32, &[16, 64], false),
            ],
            vec![tensor(Dtype::Bf16, &[16, 256], false)],
            vec![
                ("kind", AttrValue::Str("memory_blend".into())),
                ("streams", AttrValue::I64(4)),
                ("backward", AttrValue::Bool(false)),
            ],
        );
        assert!(mb_fwd.entry_symbol.starts_with("rime_rows_memblend_fwd_bf16_"));

        let mb_bwd = plan_and_compile(
            COMPOSITE_MHC_STREAM_MIX,
            vec![
                tensor(Dtype::Bf16, &[16, 256], false),
                tensor(Dtype::F32, &[16, 16], false),
                tensor(Dtype::F32, &[16, 4], false),
            ],
            vec![
                tensor(Dtype::Bf16, &[16, 256], false),
                tensor(Dtype::F32, &[16, 64], false),
            ],
            vec![
                ("kind", AttrValue::Str("memory_blend".into())),
                ("streams", AttrValue::I64(4)),
                ("backward", AttrValue::Bool(true)),
            ],
        );
        assert!(mb_bwd.entry_symbol.starts_with("rime_rows_memblend_bwd_bf16_"));
        let mb_bwd_dims = crate::plan::plan_composite_output_dims(&RegionPlanRequest {
            composite_name: COMPOSITE_MHC_STREAM_MIX.into(),
            composite_version: 1,
            target: b300_target(),
            operands: vec![
                tensor(Dtype::Bf16, &[16, 256], false),
                tensor(Dtype::F32, &[16, 16], false),
                tensor(Dtype::F32, &[16, 4], false),
            ],
            results: Vec::new(),
            attrs: vec![
                ("kind".into(), AttrValue::Str("memory_blend".into())),
                ("streams".into(), AttrValue::I64(4)),
                ("backward".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
        })
        .unwrap()
        .expect("mb_bwd output_dims with omitted results");
        assert_eq!(
            mb_bwd_dims,
            vec![
                Some(vec![Some(vec![(0, 0)]), Some(vec![(0, 1)])]),
                Some(vec![Some(vec![(0, 0)]), Some(vec![(0, 1)])]),
            ]
        );

        let gs_wide = plan_and_compile(
            COMPOSITE_GATHER_ROW,
            vec![
                tensor(Dtype::Bf16, &[32, 64], false),
                tensor(Dtype::S32, &[16, 4], false),
                tensor(Dtype::F32, &[16, 4], false),
                tensor(Dtype::F32, &[16, 64], false),
            ],
            vec![tensor(Dtype::F32, &[16, 64], false)],
            vec![
                ("kind", AttrValue::Str("gather_sum".into())),
                ("routes", AttrValue::I64(4)),
                ("has_weights", AttrValue::Bool(true)),
                ("has_initial", AttrValue::Bool(true)),
            ],
        );
        assert!(gs_wide.entry_symbol.starts_with("rime_rows_gather_sum_bf16_"));
        let gs_wide_dims = crate::plan::plan_composite_output_dims(&RegionPlanRequest {
            composite_name: COMPOSITE_GATHER_ROW.into(),
            composite_version: 1,
            target: b300_target(),
            operands: vec![
                tensor(Dtype::Bf16, &[32, 64], false),
                tensor(Dtype::S32, &[16, 4], false),
                tensor(Dtype::F32, &[16, 4], false),
                tensor(Dtype::F32, &[16, 64], false),
            ],
            results: Vec::new(),
            attrs: vec![
                ("kind".into(), AttrValue::Str("gather_sum".into())),
                ("routes".into(), AttrValue::I64(4)),
                ("has_weights".into(), AttrValue::Bool(true)),
                ("has_initial".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
        })
        .unwrap()
        .expect("gs_wide output_dims with omitted results and f32 initial");
        assert_eq!(
            gs_wide_dims,
            vec![Some(vec![Some(vec![(1, 0)]), Some(vec![(0, 1)])])]
        );

        // 4. MoE TopKRouter (F32 [128, 64] -> weights [128, 8], indices [128, 8], scores [128, 64])
        let router = plan_and_compile(
            COMPOSITE_ROUTER,
            vec![tensor(Dtype::F32, &[128, 64], false)],
            vec![
                tensor(Dtype::F32, &[128, 8], false),
                tensor(Dtype::S32, &[128, 8], false),
                tensor(Dtype::F32, &[128, 64], false),
            ],
            vec![("top_k", AttrValue::I64(8)), ("renormalize", AttrValue::Bool(true))],
        );
        assert!(router.entry_symbol.contains("router"));
        assert!(router.arg_bindings.contains(&KernelArgBinding::ScalarU32(128)));
        assert!(router.arg_bindings.contains(&KernelArgBinding::ScalarU32(64)));

        // 4b. Extended MoE TopKRouter (DeepSeek-V3 sigmoid + selection bias + 8 groups top2 -> 4 groups)
        let ds_router = plan_and_compile(
            COMPOSITE_ROUTER,
            vec![
                tensor(Dtype::F32, &[32, 256], false),
                tensor(Dtype::F32, &[256], false),
            ],
            vec![
                tensor(Dtype::F32, &[32, 8], false),
                tensor(Dtype::S32, &[32, 8], false),
                tensor(Dtype::F32, &[32, 256], false),
            ],
            vec![
                ("top_k", AttrValue::I64(8)),
                ("renormalize", AttrValue::Bool(true)),
                ("score_function", AttrValue::Str("sigmoid".into())),
                ("has_bias", AttrValue::Bool(true)),
                ("expert_groups", AttrValue::I64(8)),
                ("groups_per_token", AttrValue::I64(4)),
                ("group_score", AttrValue::Str("top2".into())),
                ("weight_sum_epsilon", AttrValue::F64(1e-20)),
            ],
        );
        assert!(ds_router.entry_symbol.starts_with("rime_rows_router_"));
        assert_ne!(ds_router.entry_symbol, router.entry_symbol);
        assert!(ds_router.arg_bindings.contains(&KernelArgBinding::Operand(1)));
        assert!(ds_router.arg_bindings.contains(&KernelArgBinding::ScalarU32(32)));
        assert!(ds_router.arg_bindings.contains(&KernelArgBinding::ScalarU32(256)));

        // 5. CompileKernelResponse wire roundtrip preserves mixed buffer + scalar bindings!
        let norm_resp = CompileKernelResponse {
            kernel_digest: [0x11; 32],
            scratch_buffers: Vec::new(),
            launches: vec![norm],
        };
        let wire_bytes = norm_resp.encode().expect("encode ok");
        let decoded = CompileKernelResponse::decode(&wire_bytes).expect("decode ok");
        assert_eq!(decoded, norm_resp);
    }

    #[test]
    fn stage4_rows_rejects_col_major_layout_and_mismatched_target() {
        let target = b300_target();
        let req = RegionPlanRequest {
            composite_name: COMPOSITE_SWIGLU.into(),
            composite_version: 1,
            target,
            operands: vec![tensor(Dtype::Bf16, &[32, 128], false)],
            results: vec![tensor(Dtype::Bf16, &[32, 64], false)],
            attrs: vec![
                ("layout".into(), AttrValue::Str("packed".into())),
                ("backward".into(), AttrValue::Bool(false)),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(plan) = plan_region(&req).unwrap() else {
            panic!("expected accepted");
        };
        // Column-major `[0, 1]` must be refused at compile time.
        let bad_layout = CompileKernelRequest {
            backend_config: plan.backend_config.clone(),
            target,
            operands: vec![TensorDesc {
                dtype: Dtype::Bf16,
                dims: vec![32, 128],
                minor_to_major: vec![0, 1],
            }],
            results: vec![tensor(Dtype::Bf16, &[32, 64], true)],
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        };
        assert!(matches!(compile_kernel(&bad_layout), Err(XlaError::UnsupportedLayout(_))));
        // Mismatched compile target (H100 vs planned B300) must also fail verification.
        let mut h100 = b300_target();
        h100.sm_major = 9;
        h100.sm_minor = 0;
        let bad_target = CompileKernelRequest {
            backend_config: plan.backend_config,
            target: h100,
            operands: vec![tensor(Dtype::Bf16, &[32, 128], true)],
            results: vec![tensor(Dtype::Bf16, &[32, 64], true)],
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        };
        assert!(matches!(compile_kernel(&bad_target), Err(XlaError::Verification(_))));
    }

    #[test]
    fn stage4_rows_enforces_emitted_ptx_version_smem_limit_grid_cap_and_explicit_semantic_attrs() {
        // 1. P0 witness: sm_90a with driver PTX 8.4 cannot JIT emitted `.version 8.6` PTX, while
        //    unconstrained AOT `(0, 0)` and driver `(8, 6)` succeed.
        let mut sm90a_84 = b300_target();
        sm90a_84.sm_major = 9;
        sm90a_84.sm_minor = 0;
        sm90a_84.driver_ptx_major = 8;
        sm90a_84.driver_ptx_minor = 4;
        let swiglu_req = |t: DeviceTarget| RegionPlanRequest {
            composite_name: COMPOSITE_SWIGLU.into(),
            composite_version: 1,
            target: t,
            operands: vec![tensor(Dtype::Bf16, &[64, 256], false)],
            results: vec![tensor(Dtype::Bf16, &[64, 128], false)],
            attrs: vec![
                ("layout".into(), AttrValue::Str("packed".into())),
                ("backward".into(), AttrValue::Bool(false)),
            ],
            has_inplace_accumulator: false,
        };
        assert!(matches!(plan_region(&swiglu_req(sm90a_84)), Ok(PlanOutcome::Declined(_))));
        let mut sm90a_aot = sm90a_84;
        sm90a_aot.driver_ptx_major = 0;
        sm90a_aot.driver_ptx_minor = 0;
        let PlanOutcome::Accepted(aot_plan) = plan_region(&swiglu_req(sm90a_aot)).unwrap() else {
            panic!("expected unconstrained AOT sm_90a swiglu to be accepted");
        };
        let bad_compile_ptx = CompileKernelRequest {
            backend_config: aot_plan.backend_config.clone(),
            target: sm90a_84,
            operands: vec![tensor(Dtype::Bf16, &[64, 256], true)],
            results: vec![tensor(Dtype::Bf16, &[64, 128], true)],
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        };
        assert!(matches!(compile_kernel(&bad_compile_ptx), Err(XlaError::Verification(_))));
        let ok_aot_compile = CompileKernelRequest {
            target: sm90a_aot,
            ..bad_compile_ptx
        };
        assert!(compile_kernel(&ok_aot_compile).is_ok());

        // 2. P0 witness: B300 Sinkhorn backward dim=8, iters=20 under smem_per_block_optin=163840
        //    natively plans 64 threads + 4 checkpoints (stride 5) = 151552 B <= 163840 B and compiles
        //    identically; a full-budget (232448 B -> 204800 B) plan is rejected on the 163840 B target;
        //    and truly insufficient SMEM (32768 B < 43008 B min base workspace) is declined.
        let mut tight_b300 = b300_target();
        tight_b300.smem_per_block_optin = 163_840;
        let sink_req = |t: DeviceTarget| RegionPlanRequest {
            composite_name: COMPOSITE_SINKHORN.into(),
            composite_version: 1,
            target: t,
            operands: vec![tensor(Dtype::F32, &[64, 64], false), tensor(Dtype::F32, &[64, 64], false)],
            results: vec![tensor(Dtype::F32, &[64, 64], false)],
            attrs: vec![
                ("dim".into(), AttrValue::I64(8)),
                ("iters".into(), AttrValue::I64(20)),
                ("backward".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(tight_sink_plan) = plan_region(&sink_req(tight_b300)).unwrap() else {
            panic!("expected feasible B300 H8/I20 Sinkhorn backward at 163840 B to be accepted");
        };
        let tight_sink_ok = compile_kernel(&CompileKernelRequest {
            backend_config: tight_sink_plan.backend_config,
            target: tight_b300,
            operands: vec![tensor(Dtype::F32, &[64, 64], true), tensor(Dtype::F32, &[64, 64], true)],
            results: vec![tensor(Dtype::F32, &[64, 64], true)],
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .unwrap();
        assert_eq!(tight_sink_ok.launches.len(), 1);
        assert!(tight_sink_ok.launches[0].block_dims[0] >= 32 && tight_sink_ok.launches[0].block_dims[0] <= 64);
        assert!(tight_sink_ok.launches[0].shared_memory_bytes <= tight_b300.smem_per_block_optin);

        let PlanOutcome::Accepted(full_sink_plan) = plan_region(&sink_req(b300_target())).unwrap() else {
            panic!("expected full B300 sinkhorn backward to be accepted");
        };
        let full_on_tight = CompileKernelRequest {
            backend_config: full_sink_plan.backend_config,
            target: tight_b300,
            operands: vec![tensor(Dtype::F32, &[64, 64], true), tensor(Dtype::F32, &[64, 64], true)],
            results: vec![tensor(Dtype::F32, &[64, 64], true)],
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        };
        assert!(matches!(compile_kernel(&full_on_tight), Err(XlaError::Verification(_))));

        let mut impossible_b300 = b300_target();
        impossible_b300.smem_per_block_optin = 32_768;
        assert!(matches!(plan_region(&sink_req(impossible_b300)), Ok(PlanOutcome::Declined(_))));

        // Wide BF16 RMSNorm (width=16384 -> 32768 B staged) autosizes to streaming under 8192 B optin SMEM.
        let mut tiny_smem = b300_target();
        tiny_smem.smem_per_block_optin = 8192;
        let norm_req = RegionPlanRequest {
            composite_name: COMPOSITE_ROW_NORM_FWD.into(),
            composite_version: 1,
            target: tiny_smem,
            operands: vec![tensor(Dtype::Bf16, &[32, 16384], false), tensor(Dtype::Bf16, &[16384], false)],
            results: vec![tensor(Dtype::Bf16, &[32, 16384], false), tensor(Dtype::F32, &[32], false)],
            attrs: vec![("kind".into(), AttrValue::Str("rmsnorm".into()))],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(norm_plan) = plan_region(&norm_req).unwrap() else {
            panic!("expected wide RMSNorm to autosize to streaming under tight SMEM");
        };
        let norm_compiled = compile_kernel(&CompileKernelRequest {
            backend_config: norm_plan.backend_config,
            target: tiny_smem,
            operands: vec![tensor(Dtype::Bf16, &[32, 16384], true), tensor(Dtype::Bf16, &[16384], true)],
            results: vec![tensor(Dtype::Bf16, &[32, 16384], true), tensor(Dtype::F32, &[32], true)],
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .unwrap();
        assert_eq!(norm_compiled.launches.len(), 1);
        assert!(norm_compiled.launches[0].shared_memory_bytes <= 8192);

        // 3. P0 witness: grid_x = 2^31 exceeds CUDA_MAX_GRID_X (2^31 - 1) and is declined.
        let huge_grid_req = RegionPlanRequest {
            composite_name: COMPOSITE_SWIGLU.into(),
            composite_version: 1,
            target: b300_target(),
            operands: vec![tensor(Dtype::Bf16, &[2_147_483_648, 2], false)],
            results: vec![tensor(Dtype::Bf16, &[2_147_483_648, 1], false)],
            attrs: vec![
                ("layout".into(), AttrValue::Str("packed".into())),
                ("backward".into(), AttrValue::Bool(false)),
            ],
            has_inplace_accumulator: false,
        };
        assert!(matches!(plan_region(&huge_grid_req), Ok(PlanOutcome::Declined(_))));

        // 4. P1 witness: omitting semantic attrs (`kind`, `scaled`) fails with InvalidContract rather
        //    than silently selecting divergent math vs `codegen_py.rs`.
        let mix_ops = |with_layout: bool| {
            vec![
                tensor(Dtype::Bf16, &[16, 256], with_layout),
                tensor(Dtype::F32, &[16, 16], with_layout),
                tensor(Dtype::F32, &[16, 4], with_layout),
                tensor(Dtype::Bf16, &[16, 64], with_layout),
            ]
        };
        let omit_mix_kind = RegionPlanRequest {
            composite_name: COMPOSITE_MHC_STREAM_MIX.into(),
            composite_version: 1,
            target: b300_target(),
            operands: mix_ops(false),
            results: vec![tensor(Dtype::Bf16, &[16, 256], false)],
            attrs: vec![("streams".into(), AttrValue::I64(4)), ("backward".into(), AttrValue::Bool(false))],
            has_inplace_accumulator: false,
        };
        assert!(matches!(plan_region(&omit_mix_kind), Err(XlaError::InvalidContract { .. })));

        // Explicit `kind="memory_blend"` vs `kind="mhc_residual_mix"` produce distinct compiled symbols.
        let mut blend_req = omit_mix_kind.clone();
        blend_req.attrs.push(("kind".into(), AttrValue::Str("memory_blend".into())));
        let mut res_req = omit_mix_kind;
        res_req.attrs.push(("kind".into(), AttrValue::Str("mhc_residual_mix".into())));
        let PlanOutcome::Accepted(p_blend) = plan_region(&blend_req).unwrap() else {
            panic!("expected memory_blend accepted");
        };
        let PlanOutcome::Accepted(p_res) = plan_region(&res_req).unwrap() else {
            panic!("expected mhc_residual_mix accepted");
        };
        assert_ne!(p_blend.plan_digest, p_res.plan_digest);
        let fin_ops = mix_ops(true);
        let fin_rets = vec![tensor(Dtype::Bf16, &[16, 256], true)];
        let k_blend = compile_kernel(&CompileKernelRequest {
            backend_config: p_blend.backend_config,
            target: b300_target(),
            operands: fin_ops.clone(),
            results: fin_rets.clone(),
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .unwrap();
        let k_res = compile_kernel(&CompileKernelRequest {
            backend_config: p_res.backend_config,
            target: b300_target(),
            operands: fin_ops,
            results: fin_rets,
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .unwrap();
        assert_ne!(k_blend.launches[0].entry_symbol, k_res.launches[0].entry_symbol);
    }

    #[test]
    fn stage4_block_quantize_mxfp8_nvfp4_and_validation() {
        let b300 = b300_target();
        // 1. MXFP8 row-major BF16 [128, 256] -> codes F8E4M3Fn [128, 256] + scales U8 [128, 8].
        let mx_req = RegionPlanRequest {
            composite_name: COMPOSITE_BLOCK_QUANTIZE.into(),
            composite_version: 1,
            target: b300,
            operands: vec![tensor(Dtype::Bf16, &[128, 256], false)],
            results: vec![
                tensor(Dtype::F8E4M3Fn, &[128, 256], false),
                tensor(Dtype::U8, &[128, 8], false),
            ],
            attrs: vec![("format".into(), AttrValue::Str("mxfp8".into()))],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(mx_plan) = plan_region(&mx_req).unwrap() else {
            panic!("expected MXFP8 block_quantize accepted");
        };
        let mx_compiled = compile_kernel(&CompileKernelRequest {
            backend_config: mx_plan.backend_config,
            target: b300,
            operands: vec![tensor(Dtype::Bf16, &[128, 256], true)],
            results: vec![
                tensor(Dtype::F8E4M3Fn, &[128, 256], true),
                tensor(Dtype::U8, &[128, 8], true),
            ],
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .unwrap();
        assert_eq!(mx_compiled.launches.len(), 1);
        assert_eq!(mx_compiled.launches[0].arg_bindings.len(), 5);
        assert_eq!(mx_compiled.launches[0].arg_bindings[3], KernelArgBinding::ScalarU32(128));
        assert_eq!(mx_compiled.launches[0].arg_bindings[4], KernelArgBinding::ScalarU32(256));

        // 2. MXFP8 fused gated SwiGLU + kept activation + Blackwell 128×4 tiled scales.
        let fused_req = RegionPlanRequest {
            composite_name: COMPOSITE_BLOCK_QUANTIZE.into(),
            composite_version: 1,
            target: b300,
            operands: vec![tensor(Dtype::Bf16, &[128, 512], false)],
            results: vec![
                tensor(Dtype::F8E4M3Fn, &[128, 256], false),
                tensor(Dtype::U8, &[1, 2, 32, 16], false),
                tensor(Dtype::Bf16, &[128, 256], false),
            ],
            attrs: vec![
                ("format".into(), AttrValue::Str("mxfp8".into())),
                ("tiled_scales".into(), AttrValue::Bool(true)),
                ("fused_gated_swiglu".into(), AttrValue::Bool(true)),
                ("keep_activation".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(fused_plan) = plan_region(&fused_req).unwrap() else {
            panic!("expected fused gated MXFP8 tiled block_quantize accepted");
        };
        let fused_compiled = compile_kernel(&CompileKernelRequest {
            backend_config: fused_plan.backend_config,
            target: b300,
            operands: vec![tensor(Dtype::Bf16, &[128, 512], true)],
            results: vec![
                tensor(Dtype::F8E4M3Fn, &[128, 256], true),
                tensor(Dtype::U8, &[1, 2, 32, 16], true),
                tensor(Dtype::Bf16, &[128, 256], true),
            ],
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .unwrap();
        assert_eq!(fused_compiled.launches.len(), 1);
        assert_eq!(fused_compiled.launches[0].arg_bindings.len(), 6);
        assert_eq!(fused_compiled.launches[0].arg_bindings[4], KernelArgBinding::ScalarU32(128));
        assert_eq!(fused_compiled.launches[0].arg_bindings[5], KernelArgBinding::ScalarU32(256));

        // 3. NVFP4 Blackwell sm_103a with explicit tensor_scale bound as ScalarF32Bits.
        let tscale: f32 = 0.25;
        let fp4_req = RegionPlanRequest {
            composite_name: COMPOSITE_BLOCK_QUANTIZE.into(),
            composite_version: 1,
            target: b300,
            operands: vec![tensor(Dtype::Bf16, &[128, 256], false)],
            results: vec![
                tensor(Dtype::U8, &[128, 128], false),
                tensor(Dtype::F8E4M3Fn, &[128, 16], false),
            ],
            attrs: vec![
                ("format".into(), AttrValue::Str("nvfp4".into())),
                ("tensor_scale".into(), AttrValue::F64(f64::from(tscale))),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(fp4_plan) = plan_region(&fp4_req).unwrap() else {
            panic!("expected NVFP4 block_quantize accepted on B300");
        };
        let fp4_compiled = compile_kernel(&CompileKernelRequest {
            backend_config: fp4_plan.backend_config,
            target: b300,
            operands: vec![tensor(Dtype::Bf16, &[128, 256], true)],
            results: vec![
                tensor(Dtype::U8, &[128, 128], true),
                tensor(Dtype::F8E4M3Fn, &[128, 16], true),
            ],
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .unwrap();
        assert_eq!(fp4_compiled.launches.len(), 1);
        assert_eq!(fp4_compiled.launches[0].arg_bindings.len(), 6);
        assert_eq!(
            fp4_compiled.launches[0].arg_bindings[5],
            KernelArgBinding::ScalarF32Bits(tscale.to_bits())
        );

        // 4. Rejections: missing format, missing tensor_scale on nvfp4, unexpected tensor_scale on
        //    mxfp8, and nvfp4 on Hopper sm_90a.
        let mut no_fmt = mx_req.clone();
        no_fmt.attrs.clear();
        assert!(matches!(plan_region(&no_fmt), Err(XlaError::InvalidContract { .. })));

        let mut no_tscale = fp4_req.clone();
        no_tscale.attrs = vec![("format".into(), AttrValue::Str("nvfp4".into()))];
        assert!(matches!(plan_region(&no_tscale), Err(XlaError::InvalidContract { .. })));

        let mut bad_mx = mx_req;
        bad_mx.attrs.push(("tensor_scale".into(), AttrValue::F64(1.0)));
        assert!(matches!(plan_region(&bad_mx), Ok(PlanOutcome::Declined(_))));

        let mut hopper_fp4 = fp4_req;
        hopper_fp4.target = DeviceTarget {
            sm_major: 9,
            sm_minor: 0,
            arch_suffix: ArchSuffix::Accelerated,
            driver_ptx_major: 8,
            driver_ptx_minor: 6,
            ..b300
        };
        assert!(matches!(plan_region(&hopper_fp4), Ok(PlanOutcome::Declined(_))));
    }

    #[test]
    fn stage4_top_k_mask_prefix_scan_and_row_chain_roundtrip_and_rejections() {
        let b300 = b300_target();

        // 1. Streaming Top-K logit masking with indices + values + PDL.
        let topk = plan_and_compile(
            COMPOSITE_TOP_K_MASK,
            vec![tensor(Dtype::Bf16, &[32, 4096], false)],
            vec![
                tensor(Dtype::Bf16, &[32, 4096], false),
                tensor(Dtype::S32, &[32, 16], false),
                tensor(Dtype::Bf16, &[32, 16], false),
            ],
            vec![
                ("top_k", AttrValue::I64(16)),
                ("emit_indices", AttrValue::Bool(true)),
                ("emit_values", AttrValue::Bool(true)),
                ("uses_pdl", AttrValue::Bool(true)),
            ],
        );
        assert_eq!(topk.grid_dims, [32, 1, 1]);
        assert!(topk.use_pdl);
        assert_eq!(
            topk.arg_bindings,
            vec![
                KernelArgBinding::Operand(0),
                KernelArgBinding::Result(0),
                KernelArgBinding::Result(1),
                KernelArgBinding::Result(2),
                KernelArgBinding::ScalarU32(32),
                KernelArgBinding::ScalarU32(4096),
            ]
        );

        // 2. Hierarchical chunked affine prefix scan with carry-in, chunk totals, and PDL.
        //    Default threads_per_block=256 -> tile_elems = 1024 -> 4096 / 1024 = 4 tiles.
        let scan = plan_and_compile(
            COMPOSITE_CHUNKED_PREFIX_SCAN,
            vec![
                tensor(Dtype::F32, &[8, 4096], false),
                tensor(Dtype::F32, &[8, 4096], false),
                tensor(Dtype::F32, &[8, 4], false),
                tensor(Dtype::F32, &[8, 4], false),
            ],
            vec![
                tensor(Dtype::F32, &[8, 4096], false),
                tensor(Dtype::F32, &[8, 4096], false),
                tensor(Dtype::F32, &[8, 4], false),
                tensor(Dtype::F32, &[8, 4], false),
            ],
            vec![
                ("op", AttrValue::Str("affine".into())),
                ("emit_chunk_totals", AttrValue::Bool(true)),
                ("has_carry_in", AttrValue::Bool(true)),
                ("uses_pdl", AttrValue::Bool(true)),
            ],
        );
        assert!(scan.entry_symbol.starts_with("rime_rows_scan_affine_fwd_"));
        assert!(scan.use_pdl);
        assert_eq!(scan.grid_dims, [8, 4, 1]);

        // A chunk of a keywise scan: odd channel width selects scalar lane width (1 float/thread)
        // so `grid.x = ceil(513 / 256) = 3` rather than serializing 4x in one CTA.
        let channels = plan_and_compile(
            COMPOSITE_CHUNKED_PREFIX_SCAN,
            vec![tensor(Dtype::F32, &[64, 64, 513], false), tensor(Dtype::F32, &[64, 64, 513], false),
                 tensor(Dtype::F32, &[64, 64], false)],
            vec![tensor(Dtype::F32, &[64, 64, 513], false)],
            vec![("op", AttrValue::Str("add".into())), ("reverse", AttrValue::Bool(true)),
                 ("input_scale", AttrValue::F64(0.5)), ("has_addend", AttrValue::Bool(true)),
                 ("has_zero_mask", AttrValue::Bool(true))],
        );
        assert_eq!(channels.grid_dims, [3, 1, 64]);

        // Channel scan grid divisor must match the emitted vector width across odd (v1), even-non-4
        // (v2), and multiple-of-4 (v4) trailing channel counts at explicit `threads_per_block = 128`.
        for (ch, want_gx) in [(511u64, 4u32), (510, 2), (512, 1)] {
            let compiled = plan_and_compile(
                COMPOSITE_CHUNKED_PREFIX_SCAN,
                vec![tensor(Dtype::F32, &[4, 512, ch], false)],
                vec![tensor(Dtype::F32, &[4, 512, ch], false)],
                vec![
                    ("op", AttrValue::Str("add".into())),
                    ("threads_per_block", AttrValue::I64(128)),
                ],
            );
            assert_eq!(compiled.grid_dims, [want_gx, 1, 4], "channels={ch}");
            assert_eq!(compiled.block_dims, [128, 1, 1], "channels={ch}");
        }
        // A v4-planned backend_config must reject a non-multiple-of-4 compile request via ABI.
        let v4_plan = plan_region(&RegionPlanRequest {
            composite_name: COMPOSITE_CHUNKED_PREFIX_SCAN.into(),
            composite_version: 1,
            target: b300,
            operands: vec![tensor(Dtype::F32, &[4, 512, 512], false)],
            results: vec![tensor(Dtype::F32, &[4, 512, 512], false)],
            attrs: vec![("op".into(), AttrValue::Str("add".into())), ("threads_per_block".into(), AttrValue::I64(128))],
            has_inplace_accumulator: false,
        }).unwrap();
        let PlanOutcome::Accepted(v4_plan) = v4_plan else { panic!("expected v4 plan accepted") };
        assert!(compile_kernel(&CompileKernelRequest {
            target: b300,
            operands: vec![tensor(Dtype::F32, &[4, 512, 511], true)],
            results: vec![tensor(Dtype::F32, &[4, 512, 511], true)],
            output_aliases: Vec::new(),
            backend_config: v4_plan.backend_config.clone(),
            ptxas_path: None,
            scratch_dir: None,
        }).is_err());

        // Frozen RXS4 v6 tag-11 channel scan bytes (header: magic "RXS4", abi 6, sm_103a=1031,
        // smem=232448, sm_count=148; body: tag=11, op=Add(0), flags=0x20, threads=128) with
        // 0-byte unit scale and 4-byte 0.5f32 scale decode to general scalar `vec_lanes = 1`,
        // round-trip bit-identically, compile cleanly on odd 511 channels, and reject bad trailers.
        let legacy_unit: Vec<u8> = vec![
            b'R', b'X', b'S', b'4',
            6, 0, 0, 0,
            0x07, 0x04,
            0x00, 0x8C, 0x03, 0x00,
            0x94, 0x00, 0x00, 0x00,
            11, 0, 0x20,
            128, 0, 0, 0,
        ];
        let mut legacy_scaled = legacy_unit.clone();
        legacy_scaled.extend_from_slice(&[0x00, 0x00, 0x00, 0x3F]); // 0.5f32 LE
        for (kind, cfg, want_scale) in [
            ("0-byte unit", &legacy_unit, 1.0f32),
            ("4-byte scaled", &legacy_scaled, 0.5f32),
        ] {
            let (dec, max_smem, sms) =
                Stage4RowsPlan::decode(cfg).expect("decode frozen RXS4 v6 tag-11 channel scan");
            assert_eq!(dec.encode(max_smem, sms).unwrap(), *cfg, "{kind} round-trip");
            assert!(
                matches!(
                    dec,
                    Stage4RowsPlan::ChunkedPrefixScan { channels: Some(t), .. }
                        if t.vec_lanes() == 1 && t.scale_bits() == want_scale.to_bits()
                ),
                "{kind}",
            );
            let compiled = compile_kernel(&CompileKernelRequest {
                target: b300,
                operands: vec![tensor(Dtype::F32, &[4, 512, 511], true)],
                results: vec![tensor(Dtype::F32, &[4, 512, 511], true)],
                output_aliases: Vec::new(),
                backend_config: cfg.clone(),
                ptxas_path: None,
                scratch_dir: None,
            })
            .expect("legacy channel scan compiles on 511 channels");
            assert_eq!(compiled.launches[0].grid_dims, [4, 1, 4], "{kind}");
            for bad_lane in [1u8, 3u8] {
                let mut bad = cfg.clone();
                bad.push(bad_lane);
                assert!(Stage4RowsPlan::decode(&bad).is_err(), "{kind} trailer {bad_lane}");
            }
        }

        // 3. Composable row chain: residual add + tee aux out -> RMSNorm -> SiLU + scale + clamp.
        let chain_req = RegionPlanRequest {
            composite_name: COMPOSITE_ROW_CHAIN.into(),
            composite_version: 1,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[64, 1024], false),
                tensor(Dtype::Bf16, &[64, 1024], false),
                tensor(Dtype::Bf16, &[1024], false),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[64, 1024], false),
                tensor(Dtype::Bf16, &[64, 1024], false),
            ],
            attrs: vec![
                ("reduce".into(), AttrValue::Str("rmsnorm".into())),
                ("has_weight".into(), AttrValue::Bool(true)),
                ("eps".into(), AttrValue::F64(1e-6)),
                ("pre_ops".into(), AttrValue::Str("add_side:0;tee_aux_out:0".into())),
                (
                    "post_ops".into(),
                    AttrValue::Str("silu;scale_const:0.5;clamp:-2.0,2.0".into()),
                ),
                ("uses_pdl".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(chain_plan) = plan_region(&chain_req).unwrap() else {
            panic!("expected composable row_chain accepted on B300");
        };
        let (decoded, max_smem, sms) = Stage4RowsPlan::decode(&chain_plan.backend_config).unwrap();
        assert_eq!(decoded.encode(max_smem, sms).unwrap(), chain_plan.backend_config);
        let expected_pre = vec![RowChainOp::AddSide(0), RowChainOp::TeeAuxOut(0)];
        let expected_post = vec![
            RowChainOp::Silu,
            RowChainOp::ScaleConst(0.5_f32.to_bits()),
            RowChainOp::Clamp {
                lo_bits: (-2.0_f32).to_bits(),
                hi_bits: (2.0_f32).to_bits(),
            },
        ];
        let Stage4RowsPlan::RowChain {
            spec: dec_spec,
            pre_ops: dec_pre,
            post_ops: dec_post,
        } = decoded
        else {
            panic!("expected decoded Stage4RowsPlan::RowChain");
        };
        assert_eq!(dec_pre, expected_pre);
        assert_eq!(dec_post, expected_post);
        assert_eq!(
            dec_spec.reduce,
            RowChainReduce::RmsNorm {
                has_weight: true,
                weight_offset: false,
            }
        );

        let chain_compiled = compile_kernel(&CompileKernelRequest {
            backend_config: chain_plan.backend_config.clone(),
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[64, 1024], true),
                tensor(Dtype::Bf16, &[64, 1024], true),
                tensor(Dtype::Bf16, &[1024], true),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[64, 1024], true),
                tensor(Dtype::Bf16, &[64, 1024], true),
            ],
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .unwrap();
        let mut expected_facts = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        expected_facts.max_smem_bytes = expected_facts.max_smem_bytes.min(max_smem);
        expected_facts.multiprocessors = sms;
        let expected_ptx = emit_row_chain_ptx_with_facts(
            dec_spec,
            &expected_pre,
            &expected_post,
            expected_facts,
        )
        .unwrap()
        .ptx_text;
        assert_eq!(chain_compiled.launches.len(), 1);
        assert_eq!(chain_compiled.launches[0].payload, CompiledKernelPayload::Ptx(expected_ptx));
        assert!(chain_compiled.launches[0].use_pdl);
        assert_eq!(chain_compiled.launches[0].grid_dims, [64, 1, 1]);

        // 4. Rejections: unused `eps` on `reduce="none"`, inverted clamp bounds, invalid typed
        //    RXS4 encodes, AND malformed raw RXS4 wire bytes independently.
        let bad_eps = RegionPlanRequest {
            composite_name: COMPOSITE_ROW_CHAIN.into(),
            composite_version: 1,
            target: b300,
            operands: vec![tensor(Dtype::Bf16, &[16, 256], false)],
            results: vec![tensor(Dtype::Bf16, &[16, 256], false)],
            attrs: vec![
                ("reduce".into(), AttrValue::Str("none".into())),
                ("eps".into(), AttrValue::F64(1e-5)),
            ],
            has_inplace_accumulator: false,
        };
        assert!(matches!(plan_region(&bad_eps).unwrap(), PlanOutcome::Declined(_)));

        let bad_clamp = RegionPlanRequest {
            composite_name: COMPOSITE_ROW_CHAIN.into(),
            composite_version: 1,
            target: b300,
            operands: vec![tensor(Dtype::Bf16, &[16, 256], false)],
            results: vec![tensor(Dtype::Bf16, &[16, 256], false)],
            attrs: vec![("pre_ops".into(), AttrValue::Str("clamp:2.0,-1.0".into()))],
            has_inplace_accumulator: false,
        };
        assert!(matches!(plan_region(&bad_clamp).unwrap(), PlanOutcome::Declined(_)));

        let bad_wire = Stage4RowsPlan::RowChain {
            spec: RowChainSpec {
                target_sm: TargetSm::Sm103a,
                io_dtype: ReductionIoDType::Bf16,
                out_dtype: ReductionIoDType::Bf16,
                reduce: RowChainReduce::None,
                num_sides: 0,
                num_aux_outs: 0,
                eps_bits: (1e-6_f32).to_bits(),
                accurate: false,
                uses_pdl: false,
                threads_per_block: 0,
                row_width_hint: 256,
            },
            pre_ops: Vec::new(),
            post_ops: Vec::new(),
        };
        assert!(bad_wire.encode(232_448, 148).is_err());

        // Unwritten aux output, zero top_k, and invalid PreSubRed/PreDivRed rejected at encode().
        let unwritten_aux_wire = Stage4RowsPlan::RowChain {
            spec: RowChainSpec {
                target_sm: TargetSm::Sm103a,
                io_dtype: ReductionIoDType::Bf16,
                out_dtype: ReductionIoDType::Bf16,
                reduce: RowChainReduce::None,
                num_sides: 0,
                num_aux_outs: 1,
                eps_bits: 0,
                accurate: false,
                uses_pdl: false,
                threads_per_block: 0,
                row_width_hint: 256,
            },
            pre_ops: Vec::new(),
            post_ops: Vec::new(),
        };
        assert!(unwritten_aux_wire.encode(232_448, 148).is_err());

        let zero_topk_wire = Stage4RowsPlan::TopKMask {
            spec: TopKMaskSpec {
                target_sm: TargetSm::Sm103a,
                io_dtype: ReductionIoDType::Bf16,
                top_k: 0,
                emit_indices: false,
                emit_values: false,
                has_keep: false,
                mask_output: false,
                uses_pdl: false,
                threads_per_block: 0,
            },
        };
        assert!(zero_topk_wire.encode(232_448, 148).is_err());

        let zero_router_wire = Stage4RowsPlan::Router {
            spec: RouterSpec {
                target_sm: TargetSm::Sm103a,
                top_k: 0,
                renormalize: true,
                emit_counts: false,
                accurate: false,
                uses_pdl: false,
                threads_per_block: 0,
            },
            opts: RouterOptions::default(),
        };
        assert!(zero_router_wire.encode(232_448, 148).is_err());

        let bad_pre_red = Stage4RowsPlan::RowChain {
            spec: RowChainSpec {
                target_sm: TargetSm::Sm103a,
                io_dtype: ReductionIoDType::Bf16,
                out_dtype: ReductionIoDType::Bf16,
                reduce: RowChainReduce::Max,
                num_sides: 0,
                num_aux_outs: 0,
                eps_bits: 0,
                accurate: false,
                uses_pdl: false,
                threads_per_block: 0,
                row_width_hint: 256,
            },
            pre_ops: vec![RowChainOp::PreSubRed],
            post_ops: Vec::new(),
        };
        assert!(bad_pre_red.encode(232_448, 148).is_err());

        let bad_none_red = Stage4RowsPlan::RowChain {
            spec: RowChainSpec {
                target_sm: TargetSm::Sm103a,
                io_dtype: ReductionIoDType::Bf16,
                out_dtype: ReductionIoDType::Bf16,
                reduce: RowChainReduce::None,
                num_sides: 0,
                num_aux_outs: 0,
                eps_bits: 0,
                accurate: false,
                uses_pdl: false,
                threads_per_block: 0,
                row_width_hint: 256,
            },
            pre_ops: Vec::new(),
            post_ops: vec![RowChainOp::PreDivRed],
        };
        assert!(bad_none_red.encode(232_448, 148).is_err());

        // Malformed raw RXS4 wire bytes tested independently of typed encode():
        // (a) valid TopKMask bytes mutated to top_k=0
        let valid_topk_bytes = Stage4RowsPlan::TopKMask {
            spec: TopKMaskSpec {
                target_sm: TargetSm::Sm103a,
                io_dtype: ReductionIoDType::Bf16,
                top_k: 16,
                emit_indices: false,
                emit_values: false,
                has_keep: false,
                mask_output: false,
                uses_pdl: false,
                threads_per_block: 0,
            },
        }
        .encode(232_448, 148)
        .unwrap();
        let mut raw_zero_topk = valid_topk_bytes;
        // Header (4 magic + 4 abi + 2 sm + 4 smem + 4 sms = 18) + tag(1) + dtype(1) + flags(1) = 21
        raw_zero_topk[21..25].copy_from_slice(&0u32.to_le_bytes());
        assert!(Stage4RowsPlan::decode(&raw_zero_topk).is_err());

        let mut raw_zero_router = Stage4RowsPlan::Router {
            spec: RouterSpec {
                target_sm: TargetSm::Sm103a,
                top_k: 8,
                renormalize: true,
                emit_counts: false,
                accurate: false,
                uses_pdl: false,
                threads_per_block: 0,
            },
            opts: RouterOptions::default(),
        }
        .encode(232_448, 148)
        .unwrap();
        // Header (18) + tag(1) + flags(1) = 20
        raw_zero_router[20..24].copy_from_slice(&0u32.to_le_bytes());
        assert!(Stage4RowsPlan::decode(&raw_zero_router).is_err());

        // (b) valid RowChain bytes mutated so pre_ops carries tag 16 (PreSubRed) or untrusted huge op count
        let valid_plain_bytes = Stage4RowsPlan::RowChain {
            spec: RowChainSpec {
                target_sm: TargetSm::Sm103a,
                io_dtype: ReductionIoDType::Bf16,
                out_dtype: ReductionIoDType::Bf16,
                reduce: RowChainReduce::Max,
                num_sides: 0,
                num_aux_outs: 0,
                eps_bits: 0,
                accurate: false,
                uses_pdl: false,
                threads_per_block: 0,
                row_width_hint: 256,
            },
            pre_ops: vec![RowChainOp::Silu],
            post_ops: Vec::new(),
        }
        .encode(232_448, 148)
        .unwrap();
        // Tail layout: pre_count(2) + op(1) + post_count(2) -> op byte is at len - 3
        let mut raw_pre_sub = valid_plain_bytes.clone();
        let op_pos = raw_pre_sub.len() - 3;
        raw_pre_sub[op_pos] = 16;
        assert!(Stage4RowsPlan::decode(&raw_pre_sub).is_err());
        let mut raw_huge_count = valid_plain_bytes;
        let cnt_pos = raw_huge_count.len() - 5;
        raw_huge_count[cnt_pos..cnt_pos + 2].copy_from_slice(&u16::MAX.to_le_bytes());
        assert!(Stage4RowsPlan::decode(&raw_huge_count).is_err());

        // 5. Positive coverage of BOTH `pre_sub_red` (tag 16) and `pre_div_red` (tag 17),
        //    ordered infinite clamp endpoints (`clamp:0,inf`, `clamp:-inf,6`), and a 65-side
        //    addition chain (69 ABI params, exceeding the removed 64-op ceiling).
        let mut many_ops = vec![tensor(Dtype::Bf16, &[16, 256], false)];
        let mut pre_expr = Vec::new();
        let mut expected_many_pre = Vec::new();
        for i in 0..65u8 {
            many_ops.push(tensor(Dtype::Bf16, &[16, 256], false));
            pre_expr.push(format!("add_side:{i}"));
            expected_many_pre.push(RowChainOp::AddSide(i));
        }
        let centered_req = RegionPlanRequest {
            composite_name: COMPOSITE_ROW_CHAIN.into(),
            composite_version: 1,
            target: b300,
            operands: many_ops.clone(),
            results: vec![tensor(Dtype::Bf16, &[16, 256], false)],
            attrs: vec![
                ("reduce".into(), AttrValue::Str("max".into())),
                ("pre_ops".into(), AttrValue::Str(pre_expr.join(";"))),
                ("post_ops".into(), AttrValue::Str("pre_sub_red;clamp:0,inf".into())),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(centered_plan) = plan_region(&centered_req).unwrap() else {
            panic!("expected 65-side max + pre_sub_red + clamp:0,inf row_chain accepted");
        };
        let (dec_c, smem_c, sms_c) = Stage4RowsPlan::decode(&centered_plan.backend_config).unwrap();
        assert_eq!(dec_c.encode(smem_c, sms_c).unwrap(), centered_plan.backend_config);
        let expected_c_post = vec![
            RowChainOp::PreSubRed,
            RowChainOp::Clamp {
                lo_bits: (0.0_f32).to_bits(),
                hi_bits: f32::INFINITY.to_bits(),
            },
        ];
        let Stage4RowsPlan::RowChain {
            spec: dec_c_spec,
            pre_ops: dec_c_pre,
            post_ops: dec_c_post,
        } = dec_c
        else {
            panic!("expected decoded RowChain for 65-side centered chain");
        };
        assert_eq!(dec_c_pre, expected_many_pre);
        assert_eq!(dec_c_post, expected_c_post);
        let centered_compiled = compile_kernel(&CompileKernelRequest {
            backend_config: centered_plan.backend_config,
            target: b300,
            operands: many_ops
                .iter()
                .map(|t| tensor(t.dtype, &t.dims, true))
                .collect(),
            results: vec![tensor(Dtype::Bf16, &[16, 256], true)],
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .unwrap();
        let expected_c_ptx = emit_row_chain_ptx_with_facts(
            dec_c_spec,
            &expected_many_pre,
            &expected_c_post,
            expected_facts,
        )
        .unwrap()
        .ptx_text;
        assert_eq!(centered_compiled.launches.len(), 1);
        assert_eq!(
            centered_compiled.launches[0].payload,
            CompiledKernelPayload::Ptx(expected_c_ptx)
        );

        // Positive wire tag 17 (`pre_div_red`) + negative-infinity clamp (`clamp:-inf,6`).
        let div_req = RegionPlanRequest {
            composite_name: COMPOSITE_ROW_CHAIN.into(),
            composite_version: 1,
            target: b300,
            operands: vec![tensor(Dtype::Bf16, &[16, 256], false)],
            results: vec![tensor(Dtype::Bf16, &[16, 256], false)],
            attrs: vec![
                ("reduce".into(), AttrValue::Str("sum".into())),
                ("post_ops".into(), AttrValue::Str("pre_div_red;clamp:-inf,6".into())),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(div_plan) = plan_region(&div_req).unwrap() else {
            panic!("expected sum + pre_div_red + clamp:-inf,6 row_chain accepted");
        };
        let (dec_d, smem_d, sms_d) = Stage4RowsPlan::decode(&div_plan.backend_config).unwrap();
        assert_eq!(dec_d.encode(smem_d, sms_d).unwrap(), div_plan.backend_config);
        let expected_d_post = vec![
            RowChainOp::PreDivRed,
            RowChainOp::Clamp {
                lo_bits: f32::NEG_INFINITY.to_bits(),
                hi_bits: (6.0_f32).to_bits(),
            },
        ];
        let Stage4RowsPlan::RowChain {
            spec: dec_d_spec,
            pre_ops: dec_d_pre,
            post_ops: dec_d_post,
        } = dec_d
        else {
            panic!("expected decoded RowChain for pre_div_red");
        };
        assert!(dec_d_pre.is_empty());
        assert_eq!(dec_d_post, expected_d_post);
        let div_compiled = compile_kernel(&CompileKernelRequest {
            backend_config: div_plan.backend_config,
            target: b300,
            operands: vec![tensor(Dtype::Bf16, &[16, 256], true)],
            results: vec![tensor(Dtype::Bf16, &[16, 256], true)],
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .unwrap();
        let expected_d_ptx = emit_row_chain_ptx_with_facts(
            dec_d_spec,
            &[],
            &expected_d_post,
            expected_facts,
        )
        .unwrap()
        .ptx_text;
        assert_eq!(div_compiled.launches.len(), 1);
        assert_eq!(div_compiled.launches[0].payload, CompiledKernelPayload::Ptx(expected_d_ptx));

        // 5. Dual-orientation MXFP8 batched+live+rounded+tiled & radix Top-K keep+u8 wire round-trips.
        let dual_req = RegionPlanRequest {
            composite_name: COMPOSITE_BLOCK_QUANTIZE.into(),
            composite_version: 1,
            target: b300,
            operands: vec![
                tensor(Dtype::F32, &[4, 128, 128], false),
                tensor(Dtype::S32, &[1], false),
            ],
            results: vec![
                tensor(Dtype::F8E4M3Fn, &[4, 128, 128], false),
                tensor(Dtype::U8, &[4, 1, 1, 512], false),
                tensor(Dtype::F8E4M3Fn, &[4, 128, 128], false),
                tensor(Dtype::U8, &[4, 1, 1, 512], false),
            ],
            attrs: vec![
                ("format".into(), AttrValue::Str("mxfp8".into())),
                ("dual_orientation".into(), AttrValue::Bool(true)),
                ("tiled_scales".into(), AttrValue::Bool(true)),
                ("tiled_scales_col".into(), AttrValue::Bool(true)),
                ("has_live".into(), AttrValue::Bool(true)),
                ("rounded_to".into(), AttrValue::Str("bf16".into())),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(dual_plan) = plan_region(&dual_req).unwrap() else {
            panic!("expected dual-orientation MXFP8 plan accepted");
        };
        let (dec_dual, smem_du, sms_du) = Stage4RowsPlan::decode(&dual_plan.backend_config).unwrap();
        assert_eq!(dec_dual.encode(smem_du, sms_du).unwrap(), dual_plan.backend_config);

        let radix_req = RegionPlanRequest {
            composite_name: COMPOSITE_TOP_K_MASK.into(),
            composite_version: 1,
            target: b300,
            operands: vec![
                tensor(Dtype::F32, &[2, 2048], false),
                tensor(Dtype::U8, &[2, 2048], false),
            ],
            results: vec![tensor(Dtype::U8, &[2, 2048], false)],
            attrs: vec![
                ("top_k".into(), AttrValue::I64(256)),
                ("has_keep".into(), AttrValue::Bool(true)),
                ("mask_output".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
        };
        let radix_res = crate::plan::plan_region_standalone_with_output_dims(&radix_req).unwrap();
        let radix_secs = radix_res.plan_seconds().unwrap().expect("top_k_mask must quote seconds");
        assert!(radix_secs.is_finite() && radix_secs > 0.0);
        let PlanOutcome::Accepted(radix_plan) = radix_res.outcome else {
            panic!("expected radix top_k_mask plan accepted");
        };
        let wide_radix = RegionPlanRequest {
            operands: vec![
                tensor(Dtype::F32, &[2, 8192], false),
                tensor(Dtype::U8, &[2, 8192], false),
            ],
            results: vec![tensor(Dtype::U8, &[2, 8192], false)],
            ..radix_req.clone()
        };
        let wide_secs = crate::plan::plan_region_standalone_with_output_dims(&wide_radix)
            .unwrap()
            .plan_seconds()
            .unwrap()
            .expect("top_k_mask must quote seconds");
        assert!(wide_secs > radix_secs, "wider top_k_mask ({wide_secs}) must price higher than narrower ({radix_secs})");
        let mut wide_no_res = wide_radix;
        wide_no_res.results.clear();
        let opt_secs = plan_rows_composite_detailed(&wide_no_res, true)
            .unwrap()
            .plan_seconds()
            .unwrap()
            .expect("results-optional top_k_mask must quote seconds");
        assert_eq!(opt_secs, wide_secs);
        let (dec_rad, smem_rd, sms_rd) = Stage4RowsPlan::decode(&radix_plan.backend_config).unwrap();
        assert_eq!(dec_rad.encode(smem_rd, sms_rd).unwrap(), radix_plan.backend_config);

        // 6. v0.1.4 wire compatibility: GatherDot BF16 omits bit-3 trailer (implicit F32 out),
        //    GatherSum BF16->F32 sets bit 3 + out_dtype trailer, BlockQuantize default omits ext.
        let gdot_bytes = Stage4RowsPlan::GatherRow {
            spec: GatherRowSpec {
                target_sm: TargetSm::Sm103a,
                io_dtype: ReductionIoDType::Bf16,
                out_dtype: ReductionIoDType::F32,
                kind: GatherRowKind::GatherDot,
                routes: 8,
                has_weights: false,
                has_initial: false,
                uses_pdl: false,
                threads_per_block: 128,
                row_width_hint: 256,
            },
        }
        .encode(232_448, 148)
        .unwrap();
        // Header (18) + tag(1) + io_dtype(1) + kind(1) + flags(1) + 3*u32(12) = 34 bytes (v0.1.4 exact).
        assert_eq!(gdot_bytes.len(), 34);
        assert_eq!(gdot_bytes[21] & (1 << 3), 0);
        let (dec_gdot, _, _) = Stage4RowsPlan::decode(&gdot_bytes).unwrap();
        assert_eq!(dec_gdot.encode(232_448, 148).unwrap(), gdot_bytes);

        let gsum_f32_bytes = Stage4RowsPlan::GatherRow {
            spec: GatherRowSpec {
                target_sm: TargetSm::Sm103a,
                io_dtype: ReductionIoDType::Bf16,
                out_dtype: ReductionIoDType::F32,
                kind: GatherRowKind::GatherSum,
                routes: 8,
                has_weights: true,
                has_initial: false,
                uses_pdl: false,
                threads_per_block: 128,
                row_width_hint: 256,
            },
        }
        .encode(232_448, 148)
        .unwrap();
        assert_eq!(gsum_f32_bytes.len(), 35);
        let (dec_gsum_f32, _, _) = Stage4RowsPlan::decode(&gsum_f32_bytes).unwrap();
        assert_eq!(dec_gsum_f32.encode(232_448, 148).unwrap(), gsum_f32_bytes);

        let bq_v4_bytes = Stage4RowsPlan::BlockQuantize {
            spec: bq_mxfp8_spec(),
            tensor_scale_bits: None,
            opts: BlockQuantizePlanOpts::default(),
        }
        .encode(232_448, 148)
        .unwrap();
        // Header (18) + tag(1) + io_dtype(1) + fmt(1) + flags(1) + threads(4) + has_tscale(1) = 27 (v0.1.4 exact).
        assert_eq!(bq_v4_bytes.len(), 27);
        assert_eq!(bq_v4_bytes[21] & (1 << 6), 0);
        let (dec_bq_v4, _, _) = Stage4RowsPlan::decode(&bq_v4_bytes).unwrap();
        assert_eq!(dec_bq_v4.encode(232_448, 148).unwrap(), bq_v4_bytes);

        // NVFP4 multi-term residual slices wire roundtrip + plan & compile
        let bq_slices = plan_and_compile(
            COMPOSITE_BLOCK_QUANTIZE,
            vec![tensor(Dtype::Bf16, &[16, 64], false)],
            vec![
                tensor(Dtype::U8, &[16, 64], false),
                tensor(Dtype::F8E4M3Fn, &[16, 8], false),
            ],
            vec![
                ("format", AttrValue::Str("nvfp4".into())),
                ("tensor_scale", AttrValue::F64(0.25)),
                ("slices", AttrValue::I64List(vec![0, 1])),
            ],
        );
        assert!(bq_slices.entry_symbol.starts_with("rime_rows_bquant_nvfp4_"));
        let bq_planes = plan_and_compile(
            COMPOSITE_BLOCK_QUANTIZE,
            vec![tensor(Dtype::Bf16, &[16, 64], false)],
            vec![tensor(Dtype::U8, &[32, 32], false), tensor(Dtype::F8E4M3Fn, &[32, 4], false)],
            vec![
                ("format", AttrValue::Str("nvfp4".into())),
                ("tensor_scale", AttrValue::F64(0.25)),
                ("slices", AttrValue::I64List(vec![0, 1])),
                ("slice_planes", AttrValue::Bool(true)),
            ],
        );
        assert_ne!(bq_planes.entry_symbol, bq_slices.entry_symbol);
        // Per-row 4/6 MAE NVFP4 plan & compile (3 results: codes, scales, row_scales; no tensor_scale).
        let bq_pr46 = plan_and_compile(
            COMPOSITE_BLOCK_QUANTIZE,
            vec![tensor(Dtype::Bf16, &[16, 64], false)],
            vec![
                tensor(Dtype::U8, &[16, 32], false),
                tensor(Dtype::F8E4M3Fn, &[16, 4], false),
                tensor(Dtype::F32, &[16], false),
            ],
            vec![
                ("format", AttrValue::Str("nvfp4".into())),
                ("per_row_46_mae", AttrValue::Bool(true)),
            ],
        );
        assert!(bq_pr46.entry_symbol.starts_with("rime_rows_bquant_nvfp4_pr46_"));
        // Non-canonical empty BlockQuantize extension trailer (bit 6 set with ext_flags=0, rounded=0) rejected.
        let mut bad_bq_ext = bq_v4_bytes;
        bad_bq_ext[21] |= 1 << 6;
        bad_bq_ext.extend_from_slice(&[0u8, 0u8]);
        assert!(Stage4RowsPlan::decode(&bad_bq_ext).is_err());
    }

    fn bq_mxfp8_spec() -> BlockQuantizeSpec {
        BlockQuantizeSpec {
            target_sm: TargetSm::Sm103a,
            io_dtype: ReductionIoDType::Bf16,
            format: BlockQuantFormat::MxFp8,
            transpose: false,
            tiled_scales: true,
            dual_orientation: false,
            tiled_scales_col: false,
            batched: false,
            has_live: false,
            rounded_to: None,
            dynamic_tensor_scale: false,
            fused_gated_swiglu: false,
            keep_activation: false,
            accurate: false,
            uses_pdl: false,
            threads_per_block: 128,
        }
    }

    #[test]
    fn plan_kernel_matches_emit_kernel_abi_and_ptx_version() {
        let facts = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let norm_spec = RowNormSpec {
            target_sm: TargetSm::Sm103a,
            kind: RowNormKind::RmsNorm,
            io_dtype: ReductionIoDType::Bf16,
            residual: ResidualMode::Add,
            gate_form: GateForm::GateAfter,
            gate_activation: GateActivation::Silu,
            epilogue: RowNormEpilogue::Plain,
            has_weight: true,
            has_bias: false,
            weight_offset: false,
            after_cast: false,
            inverse_rounded: false,
            weight_first: false,
            weight_period: 1,
            inject_group_size: 1,
            has_stream_cotangent: false,
            accurate: false,
            uses_pdl: false,
            threads_per_block: 0,
            row_width_hint: 2048,
        };
        let plans = vec![
            Stage4RowsPlan::RowNorm {
                spec: norm_spec,
                backward: false,
                eps_bits: 1e-6_f32.to_bits(),
                opts: RowNormPlanOpts { weight_dtype: Some(ReductionIoDType::F32), ..Default::default() },
            },
            Stage4RowsPlan::RowNorm {
                spec: RowNormSpec { has_stream_cotangent: true, ..norm_spec },
                backward: true,
                eps_bits: 1e-6_f32.to_bits(),
                opts: RowNormPlanOpts {
                    weight_dtype: Some(ReductionIoDType::F32),
                    stat_is_inv: true,
                    ..Default::default()
                },
            },
            Stage4RowsPlan::Swiglu {
                spec: SwigluSpec {
                    target_sm: TargetSm::Sm103a,
                    io_dtype: ReductionIoDType::Bf16,
                    up_dtype: ReductionIoDType::Bf16,
                    layout: SwigluLayout::Apart,
                    backward: false,
                    accurate: false,
                    uses_pdl: false,
                    threads_per_block: 0,
                    row_width_hint: 2048,
                },
            },
            Stage4RowsPlan::Swiglu {
                spec: SwigluSpec {
                    target_sm: TargetSm::Sm103a,
                    io_dtype: ReductionIoDType::F32,
                    up_dtype: ReductionIoDType::Bf16,
                    layout: SwigluLayout::Apart,
                    backward: true,
                    accurate: false,
                    uses_pdl: false,
                    threads_per_block: 0,
                    row_width_hint: 2048,
                },
            },
            Stage4RowsPlan::Swiglu {
                spec: SwigluSpec {
                    target_sm: TargetSm::Sm103a,
                    io_dtype: ReductionIoDType::Bf16,
                    up_dtype: ReductionIoDType::Bf16,
                    layout: SwigluLayout::Packed,
                    backward: true,
                    accurate: false,
                    uses_pdl: false,
                    threads_per_block: 0,
                    row_width_hint: 2048,
                },
            },
            Stage4RowsPlan::MhcCollapsedNorm {
                spec: MhcCollapsedNormSpec {
                    target_sm: TargetSm::Sm103a,
                    io_dtype: ReductionIoDType::Bf16,
                    streams: 4,
                    has_weight: true,
                    weight_offset: false,
                    after_cast: false,
                    backward: false,
                    has_read_cotangent: false,
                    accurate: false,
                    uses_pdl: false,
                    threads_per_block: 0,
                    row_width_hint: 1024,
                },
                opts: MhcCollapsedOptions::default(),
                eps_bits: 1e-6_f32.to_bits(),
                formed: None,
                epilogue: None,
                cotangent: None,
            },
            Stage4RowsPlan::MhcCollapsedNorm {
                spec: MhcCollapsedNormSpec {
                    target_sm: TargetSm::Sm103a,
                    io_dtype: ReductionIoDType::Bf16,
                    streams: 4,
                    has_weight: true,
                    weight_offset: false,
                    after_cast: false,
                    backward: true,
                    has_read_cotangent: true,
                    accurate: false,
                    uses_pdl: false,
                    threads_per_block: 0,
                    row_width_hint: 1024,
                },
                opts: MhcCollapsedOptions::default(),
                eps_bits: 1e-6_f32.to_bits(),
                formed: None,
                epilogue: None,
                cotangent: None,
            },
            Stage4RowsPlan::MhcStreamMix {
                spec: MhcStreamMixSpec {
                    target_sm: TargetSm::Sm103a,
                    io_dtype: ReductionIoDType::Bf16,
                    branch_dtype: ReductionIoDType::F32,
                    kind: StreamMixKind::MemoryBlend,
                    streams: 4,
                    backward: false,
                    uses_pdl: false,
                    threads_per_block: 0,
                    row_width_hint: 1024,
                },
                emit_squares: true,
            },
            Stage4RowsPlan::MhcStreamMix {
                spec: MhcStreamMixSpec {
                    target_sm: TargetSm::Sm103a,
                    io_dtype: ReductionIoDType::Bf16,
                    branch_dtype: ReductionIoDType::Bf16,
                    kind: StreamMixKind::MhcResidualMix,
                    streams: 4,
                    backward: true,
                    uses_pdl: false,
                    threads_per_block: 0,
                    row_width_hint: 1024,
                },
                emit_squares: false,
            },
            Stage4RowsPlan::Sinkhorn {
                spec: SinkhornSpec {
                    target_sm: TargetSm::Sm103a,
                    io_dtype: ReductionIoDType::F32,
                    dim: 4,
                    iters: 10,
                    backward: false,
                    accurate: false,
                    uses_pdl: false,
                    threads_per_block: 0,
                },
                eps_bits: 1e-6_f32.to_bits(),
            },
            Stage4RowsPlan::Sinkhorn {
                spec: SinkhornSpec {
                    target_sm: TargetSm::Sm103a,
                    io_dtype: ReductionIoDType::F32,
                    dim: 4,
                    iters: 10,
                    backward: true,
                    accurate: false,
                    uses_pdl: false,
                    threads_per_block: 0,
                },
                eps_bits: 1e-6_f32.to_bits(),
            },
            Stage4RowsPlan::MixedSources {
                spec: MixedSourcesSpec {
                    target_sm: TargetSm::Sm103a,
                    io_dtype: ReductionIoDType::Bf16,
                    kind: MixedSourcesKind::Anchored,
                    sources: 4,
                    scaled: true,
                    has_known: true,
                    has_valid: true,
                    shifted: true,
                    accurate: false,
                    uses_pdl: false,
                    threads_per_block: 0,
                    row_width_hint: 1024,
                },
                opts: MixedSourcesOptions {
                    backward: true,
                    last_partial: true,
                    emit_stream: true,
                    ..Default::default()
                },
                eps_bits: 1e-6_f32.to_bits(),
            },
            Stage4RowsPlan::GatedRead {
                spec: GatedReadSpec {
                    target_sm: TargetSm::Sm103a,
                    io_dtype: ReductionIoDType::Bf16,
                    up_dtype: ReductionIoDType::Bf16,
                    out_dtype: ReductionIoDType::Bf16,
                    ways: 4,
                    run_cols: 16,
                    backward: true,
                    has_other: true,
                    accurate: false,
                    uses_pdl: false,
                    threads_per_block: 0,
                    row_width_hint: 2048,
                },
                streams_prologue: None,
                cotangent: None,
            },
            Stage4RowsPlan::BlockQuantize {
                spec: bq_mxfp8_spec(),
                tensor_scale_bits: None,
                opts: BlockQuantizePlanOpts::default(),
            },
            Stage4RowsPlan::BlockQuantize {
                spec: bq_mxfp8_spec(),
                tensor_scale_bits: None,
                opts: BlockQuantizePlanOpts {
                    ceil_pow2_scale: true,
                    ..Default::default()
                },
            },
            Stage4RowsPlan::BlockQuantize {
                spec: BlockQuantizeSpec {
                    dual_orientation: true,
                    ..bq_mxfp8_spec()
                },
                tensor_scale_bits: None,
                opts: BlockQuantizePlanOpts {
                    ceil_pow2_scale: true,
                    ..Default::default()
                },
            },
            Stage4RowsPlan::BlockQuantize {
                spec: BlockQuantizeSpec {
                    format: BlockQuantFormat::NvFp4,
                    tiled_scales: false,
                    ..bq_mxfp8_spec()
                },
                tensor_scale_bits: None,
                opts: BlockQuantizePlanOpts {
                    per_row_46_mae: true,
                    row_width_hint: 2304,
                    ..Default::default()
                },
            },
            Stage4RowsPlan::BlockQuantize {
                spec: BlockQuantizeSpec {
                    io_dtype: ReductionIoDType::F32,
                    dual_orientation: true,
                    tiled_scales_col: true,
                    batched: true,
                    has_live: true,
                    rounded_to: Some(ReductionIoDType::Bf16),
                    ..bq_mxfp8_spec()
                },
                tensor_scale_bits: None,
                opts: BlockQuantizePlanOpts::default(),
            },
            Stage4RowsPlan::Router {
                spec: RouterSpec {
                    target_sm: TargetSm::Sm103a,
                    top_k: 8,
                    renormalize: true,
                    emit_counts: false,
                    accurate: false,
                    uses_pdl: false,
                    threads_per_block: 0,
                },
                opts: RouterOptions::default(),
            },
            Stage4RowsPlan::GatherRow {
                spec: GatherRowSpec {
                    target_sm: TargetSm::Sm103a,
                    io_dtype: ReductionIoDType::Bf16,
                    out_dtype: ReductionIoDType::Bf16,
                    kind: GatherRowKind::GatherSum,
                    routes: 4,
                    has_weights: true,
                    has_initial: false,
                    uses_pdl: false,
                    threads_per_block: 0,
                    row_width_hint: 2048,
                },
            },
            Stage4RowsPlan::GatherRow {
                spec: GatherRowSpec {
                    target_sm: TargetSm::Sm103a,
                    io_dtype: ReductionIoDType::Bf16,
                    out_dtype: ReductionIoDType::F32,
                    kind: GatherRowKind::GatherDot,
                    routes: 8,
                    has_weights: false,
                    has_initial: false,
                    uses_pdl: false,
                    threads_per_block: 0,
                    row_width_hint: 2048,
                },
            },
            Stage4RowsPlan::TopKMask {
                spec: TopKMaskSpec {
                    target_sm: TargetSm::Sm103a,
                    io_dtype: ReductionIoDType::Bf16,
                    top_k: 32,
                    has_keep: true,
                    mask_output: false,
                    emit_indices: false,
                    emit_values: false,
                    uses_pdl: false,
                    threads_per_block: 0,
                },
            },
            Stage4RowsPlan::TopKMask {
                spec: TopKMaskSpec {
                    target_sm: TargetSm::Sm103a,
                    io_dtype: ReductionIoDType::F32,
                    top_k: 8,
                    has_keep: false,
                    mask_output: true,
                    emit_indices: true,
                    emit_values: true,
                    uses_pdl: false,
                    threads_per_block: 0,
                },
            },
            Stage4RowsPlan::ChunkedPrefixScan {
                channels: Some(ScanTerms::new(0.5, true, true).unwrap().for_channels(512)),
                mode: ScanMode::default(),
                spec: ChunkedPrefixScanSpec {
                    target_sm: TargetSm::Sm103a,
                    op: PrefixScanOp::Affine,
                    exclusive: false,
                    reverse: false,
                    emit_chunk_totals: true,
                    has_carry_in: true,
                    uses_pdl: false,
                    threads_per_block: 0,
                },
            },
            Stage4RowsPlan::RowChain {
                spec: RowChainSpec {
                    target_sm: TargetSm::Sm103a,
                    io_dtype: ReductionIoDType::Bf16,
                    out_dtype: ReductionIoDType::Bf16,
                    reduce: RowChainReduce::RmsNorm {
                        has_weight: true,
                        weight_offset: false,
                    },
                    num_sides: 1,
                    num_aux_outs: 1,
                    eps_bits: 1e-6_f32.to_bits(),
                    accurate: false,
                    uses_pdl: false,
                    threads_per_block: 0,
                    row_width_hint: 1024,
                },
                pre_ops: vec![RowChainOp::AddSide(0), RowChainOp::TeeAuxOut(0)],
                post_ops: vec![RowChainOp::Silu],
            },
        ];
        let extra_scan_modes = [
            (None, PrefixScanOp::Add, ScanMode { dtype: ScanDType::S32, ext: ScanExtOp::Spec }),
            (None, PrefixScanOp::Mul, ScanMode { dtype: ScanDType::S32, ext: ScanExtOp::Spec }),
            (None, PrefixScanOp::Add, ScanMode { dtype: ScanDType::S32, ext: ScanExtOp::Max }),
            (None, PrefixScanOp::Add, ScanMode { dtype: ScanDType::U32, ext: ScanExtOp::Min }),
            (None, PrefixScanOp::Add, ScanMode { dtype: ScanDType::F32, ext: ScanExtOp::Max }),
            (Some(ScanTerms::default().for_channels(511)), PrefixScanOp::Add, ScanMode { dtype: ScanDType::S32, ext: ScanExtOp::Spec }),
            (Some(ScanTerms::default().for_channels(510)), PrefixScanOp::Add, ScanMode { dtype: ScanDType::U32, ext: ScanExtOp::Max }),
            (Some(ScanTerms::default().for_channels(512)), PrefixScanOp::Add, ScanMode { dtype: ScanDType::F32, ext: ScanExtOp::Min }),
        ]
        .into_iter()
        .map(|(channels, op, mode)| Stage4RowsPlan::ChunkedPrefixScan {
            channels,
            mode,
            spec: ChunkedPrefixScanSpec {
                target_sm: TargetSm::Sm103a,
                op,
                exclusive: false,
                reverse: false,
                emit_chunk_totals: true,
                has_carry_in: false,
                uses_pdl: false,
                threads_per_block: 128,
            },
        });
        for plan in plans
            .into_iter()
            .chain([511u64, 510].map(|ch| Stage4RowsPlan::ChunkedPrefixScan {
                channels: Some(ScanTerms::default().for_channels(ch)),
                mode: ScanMode::default(),
                spec: ChunkedPrefixScanSpec {
                    target_sm: TargetSm::Sm103a, op: PrefixScanOp::Add,
                    exclusive: false, reverse: false, emit_chunk_totals: false,
                    has_carry_in: false, uses_pdl: false, threads_per_block: 128,
                },
            }))
            .chain(extra_scan_modes)
        {
            let encoded = plan.encode(facts.max_smem_bytes, facts.multiprocessors).unwrap();
            let (decoded, _, _) = Stage4RowsPlan::decode(&encoded).unwrap();
            assert_eq!(decoded.encode(facts.max_smem_bytes, facts.multiprocessors).unwrap(), encoded);
            let planned = plan.plan_kernel_with_facts(facts).unwrap();
            let emitted = plan.emit_kernel_with_facts(facts).unwrap();
            assert_eq!(planned.isa_plan.ptx_version, emitted.module.ptx_version);
            assert_eq!(planned.formal_abi.param_roles, emitted.formal_abi.param_roles);
            assert_eq!(planned.formal_abi.scalar_rules, emitted.formal_abi.scalar_rules);
            assert_eq!(planned.formal_abi.arg_specs, emitted.formal_abi.arg_specs);
            assert_eq!(planned.formal_abi.ret_specs, emitted.formal_abi.ret_specs);
            assert_eq!(planned.formal_abi.allowed_aliases, emitted.formal_abi.allowed_aliases);
            assert_eq!(planned.formal_abi.zeroed_ret_indices, emitted.formal_abi.zeroed_ret_indices);
            assert_eq!(planned.formal_abi.required_block, emitted.formal_abi.required_block);
            assert_eq!(planned.formal_abi.required_cluster, emitted.formal_abi.required_cluster);
            assert_eq!(planned.formal_abi.grid_rules, emitted.formal_abi.grid_rules);
            assert_eq!(planned.formal_abi.smem_bytes, emitted.formal_abi.smem_bytes);
            assert_eq!(planned.formal_abi.subbyte_fp4, emitted.formal_abi.subbyte_fp4);
            assert_eq!(planned.formal_abi.tma_expectations, emitted.formal_abi.tma_expectations);
        }
        // Reject malformed ScanMode wire trailers (`mode_byte = 0` or `9`, or invalid `S32 + LogSumExp`).
        let encode_s32 = |channels| {
            Stage4RowsPlan::ChunkedPrefixScan {
                channels,
                mode: ScanMode { dtype: ScanDType::S32, ext: ScanExtOp::Spec },
                spec: ChunkedPrefixScanSpec {
                    target_sm: TargetSm::Sm103a,
                    op: PrefixScanOp::Add,
                    exclusive: false,
                    reverse: false,
                    emit_chunk_totals: false,
                    has_carry_in: false,
                    uses_pdl: false,
                    threads_per_block: 128,
                },
            }
            .encode(facts.max_smem_bytes, facts.multiprocessors)
            .unwrap()
        };
        let base_s32 = encode_s32(None);
        for bad_byte in [0u8, 9u8] {
            let mut mutated = base_s32.clone();
            *mutated.last_mut().unwrap() = bad_byte;
            assert!(Stage4RowsPlan::decode(&mutated).is_err(), "bad ScanMode byte {bad_byte} must fail");
        }
        let mut bad_lse = base_s32;
        // 18-byte RXS4 header (`magic[4]+ver[4]+sm[2]+smem[4]+sms[4]`) + tag (18) + op (19).
        assert_eq!(bad_lse[18], TAG_CHUNKED_PREFIX_SCAN);
        assert_eq!(bad_lse[19], 0);
        bad_lse[19] = 2; // LogSumExp
        assert!(Stage4RowsPlan::decode(&bad_lse).is_err(), "S32 + LogSumExp must fail validate_self on decode");
        // Reject malformed 2-byte channel ScanMode trailers (bad lanes, mode 0, or terms flags set).
        let base_ch_s32 = encode_s32(Some(ScanTerms::default().for_channels(512)));
        let len_ch = base_ch_s32.len();
        assert_eq!(base_ch_s32[len_ch - 2], 4);
        assert_eq!(base_ch_s32[len_ch - 1], 3);
        let mut bad_ch_lanes = base_ch_s32.clone();
        bad_ch_lanes[len_ch - 2] = 3;
        assert!(Stage4RowsPlan::decode(&bad_ch_lanes).is_err(), "bad channel ScanMode vec_lanes must fail");
        let mut bad_ch_mode = base_ch_s32.clone();
        bad_ch_mode[len_ch - 1] = 0;
        assert!(Stage4RowsPlan::decode(&bad_ch_mode).is_err(), "channel ScanMode byte 0 must fail");
        let mut bad_ch_terms = base_ch_s32;
        bad_ch_terms[20] |= 1 << 6; // addend flag bit on non-default S32 ScanMode
        assert!(Stage4RowsPlan::decode(&bad_ch_terms).is_err(), "S32 channel scan with addend flag must fail");
    }

    #[test]
    fn stage4_rows_hooks_rms_bwd_and_collapsed_formed_cotangent_plan_compile_and_provenance() {
        use rime_ptx::codegen::hooks::{Axis, Binary, Builder, Index};

        let target = b300_target();
        let make_rms_hook = || {
            let mut b = Builder::new(1);
            let dx = b.lane(0).unwrap();
            let s = b
                .side(HookDtype::Bf16, Index { group: false, row: Axis::EACH, col: Axis::EACH })
                .unwrap();
            let y = b.binary(Binary::Mul, dx, s).unwrap();
            b.output(y, HookDtype::Bf16).unwrap();
            b.finish().unwrap()
        };
        let rms_prog = make_rms_hook();
        let rms_ops = vec![
            tensor(Dtype::Bf16, &[32, 256], false),
            tensor(Dtype::Bf16, &[32, 256], false),
            tensor(Dtype::F32, &[32], false),
            tensor(Dtype::Bf16, &[256], false),
            tensor(Dtype::Bf16, &[32, 256], false),
        ];
        let rms_rets = vec![
            tensor(Dtype::Bf16, &[32, 256], false),
            tensor(Dtype::F32, &[32, 256], false),
            tensor(Dtype::Bf16, &[32, 256], false),
        ];
        let rms_attrs = vec![
            ("kind", AttrValue::Str("rmsnorm".into())),
            ("has_weight", AttrValue::Bool(true)),
            ("hook", AttrValue::Str(rms_prog.canonical())),
        ];
        let keep_compiled = plan_and_compile(
            COMPOSITE_ROW_NORM_BWD,
            rms_ops.clone(),
            rms_rets.clone(),
            rms_attrs.clone(),
        );
        let rms_req = RegionPlanRequest {
            composite_name: COMPOSITE_ROW_NORM_BWD.into(),
            composite_version: 1,
            target,
            operands: rms_ops,
            results: rms_rets,
            attrs: rms_attrs.into_iter().map(|(k, v)| (k.into(), v)).collect(),
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(rms_plan) = plan_region(&rms_req).unwrap() else {
            panic!("hooked rms_bwd should plan");
        };
        let (decoded, _, _) = Stage4RowsPlan::decode(&rms_plan.backend_config).unwrap();
        assert!(matches!(
            decoded,
            Stage4RowsPlan::RowNorm {
                opts: RowNormPlanOpts { cotangent: Some(_), omit_dx: false, .. },
                ..
            }
        ));
        let rms_omitted = RegionPlanRequest { results: Vec::new(), ..rms_req.clone() };
        let rms_dims = crate::plan::plan_composite_output_dims(&rms_omitted)
            .unwrap()
            .expect("hooked rms_bwd output_dims");
        assert_eq!(rms_dims.len(), 3);
        assert_eq!(rms_dims[2], Some(vec![Some(vec![(0, 0)]), Some(vec![(0, 1)])]));

        // `omit_dx = true` with `hook` omits slot 0 (`p_dx`), shifts `dw` to result 0 and
        // `hook_out` to result 1, round-trips through RXS4 bit 15, and rejects missing `hook`.
        let nodx_rets = vec![
            tensor(Dtype::F32, &[32, 256], false),
            tensor(Dtype::Bf16, &[32, 256], false),
        ];
        let mut nodx_attrs = rms_req.attrs.clone();
        nodx_attrs.push(("omit_dx".into(), AttrValue::Bool(true)));
        let nodx_compiled = plan_and_compile(
            COMPOSITE_ROW_NORM_BWD,
            rms_req.operands.clone(),
            nodx_rets.clone(),
            nodx_attrs
                .iter()
                .map(|(k, v)| (k.as_str(), v.clone()))
                .collect(),
        );
        assert_eq!(
            nodx_compiled.arg_bindings.len() + 1,
            keep_compiled.arg_bindings.len(),
            "omit_dx must drop exactly one device-return binding (p_dx)"
        );
        assert_ne!(nodx_compiled.entry_symbol, keep_compiled.entry_symbol);
        let nodx_req = RegionPlanRequest {
            results: nodx_rets,
            attrs: nodx_attrs,
            ..rms_req.clone()
        };
        let PlanOutcome::Accepted(nodx_plan) = plan_region(&nodx_req).unwrap() else {
            panic!("omit_dx hooked rms_bwd should plan");
        };
        let (nodx_decoded, _, _) = Stage4RowsPlan::decode(&nodx_plan.backend_config).unwrap();
        assert!(matches!(
            nodx_decoded,
            Stage4RowsPlan::RowNorm {
                opts: RowNormPlanOpts { cotangent: Some(_), omit_dx: true, .. },
                ..
            }
        ));
        let nodx_dims = crate::plan::plan_composite_output_dims(&RegionPlanRequest {
            results: Vec::new(),
            ..nodx_req.clone()
        })
        .unwrap()
        .expect("omit_dx hooked rms_bwd output_dims");
        assert_eq!(nodx_dims.len(), 2);
        assert_eq!(nodx_dims[1], Some(vec![Some(vec![(0, 0)]), Some(vec![(0, 1)])]));
        let bad_nodx_req = RegionPlanRequest {
            operands: rms_req.operands[..4].to_vec(),
            results: vec![tensor(Dtype::F32, &[32, 256], false)],
            attrs: vec![
                ("kind".into(), AttrValue::Str("rmsnorm".into())),
                ("has_weight".into(), AttrValue::Bool(true)),
                ("omit_dx".into(), AttrValue::Bool(true)),
            ],
            ..rms_req.clone()
        };
        assert!(
            matches!(plan_region(&bad_nodx_req), Ok(PlanOutcome::Declined(_)) | Err(_)),
            "omit_dx without hook must not be accepted"
        );

        // Frozen legacy 15-bit RXS4 `RowNorm` payload (bit 15 clear) decodes cleanly as `omit_dx = false`.
        let legacy_rxs4_row_norm: [u8; 48] = [
            b'R', b'X', b'S', b'4',
            6, 0, 0, 0,             // RIME_XLA_ABI_VERSION = 6
            0x85, 0x03,             // TargetSm::Sm90a = 901
            0x00, 0x8c, 0x03, 0x00, // max_smem_bytes = 232448
            0x84, 0x00, 0x00, 0x00, // sm_count = 132
            1,                      // TAG_ROW_NORM
            1,                      // backward = true
            0,                      // RowNormKind::RmsNorm
            1,                      // ReductionIoDType::Bf16
            0,                      // ResidualMode::None
            0,                      // GateForm::None
            0,                      // GateActivation::Silu
            0,                      // RowNormEpilogue::Plain
            0x01, 0x00,             // flags: has_weight = true, bit 15 (omit_dx) = 0
            1, 0, 0, 0,             // weight_period = 1
            1, 0, 0, 0,             // inject_group_size = 1
            0, 0, 0, 0,             // threads_per_block = 0
            0x00, 0x01, 0x00, 0x00, // row_width_hint = 256
            0xbd, 0x37, 0x86, 0x35, // eps = 1e-6_f32
        ];
        let (legacy_plan, legacy_smem, legacy_sms) =
            Stage4RowsPlan::decode(&legacy_rxs4_row_norm).expect("legacy 15-bit RXS4 RowNorm");
        assert_eq!((legacy_smem, legacy_sms), (232_448, 132));
        assert!(matches!(
            legacy_plan,
            Stage4RowsPlan::RowNorm {
                backward: true,
                opts: RowNormPlanOpts { omit_dx: false, cotangent: None, .. },
                ..
            }
        ));
        let mut bad_legacy_nodx = legacy_rxs4_row_norm;
        bad_legacy_nodx[27] |= 0x80; // set bit 15 (omit_dx) without bit 9 (cotangent)
        assert!(Stage4RowsPlan::decode(&bad_legacy_nodx).is_err());
        // Direct forward `Stage4RowsPlan::RowNorm` with `omit_dx = true` must not mask the flag.
        if let Stage4RowsPlan::RowNorm { spec, .. } = legacy_plan {
            let bad_fwd_plan = Stage4RowsPlan::RowNorm {
                spec,
                backward: false,
                eps_bits: 1e-6_f32.to_bits(),
                opts: RowNormPlanOpts { omit_dx: true, ..Default::default() },
            };
            assert!(bad_fwd_plan.row_norm_operands().unwrap().2.omit_dx);
            assert!(bad_fwd_plan.encode(232_448, 132).is_err());
        }

        // Forward rejects cotangent hook.
        let bad_fwd = RegionPlanRequest {
            composite_name: COMPOSITE_ROW_NORM_FWD.into(),
            composite_version: 1,
            target,
            operands: vec![tensor(Dtype::Bf16, &[32, 256], false), tensor(Dtype::Bf16, &[256], false)],
            results: vec![tensor(Dtype::Bf16, &[32, 256], false), tensor(Dtype::F32, &[32], false)],
            attrs: vec![
                ("kind".into(), AttrValue::Str("rmsnorm".into())),
                ("has_weight".into(), AttrValue::Bool(true)),
                ("hook".into(), AttrValue::Str(rms_prog.canonical())),
            ],
            has_inplace_accumulator: false,
        };
        assert!(matches!(plan_region(&bad_fwd).unwrap(), PlanOutcome::Declined(_)));

        // Formed prologue (2 streams from parted [R, 2*C] side) + AtOnce cotangent hook (row + parted + rowsums).
        let make_formed = || {
            let mut b = Builder::new(0);
            let s0 = b
                .side(HookDtype::Bf16, Index { group: false, row: Axis::EACH, col: Axis::Part { at: 0, count: 2 } })
                .unwrap();
            let s1 = b
                .side(HookDtype::Bf16, Index { group: false, row: Axis::EACH, col: Axis::Part { at: 1, count: 2 } })
                .unwrap();
            let sc = b
                .side(HookDtype::F32, Index { group: false, row: Axis::EACH, col: Axis::Broadcast })
                .unwrap();
            let o0 = b.binary(Binary::Mul, s0, sc).unwrap();
            let o1 = b.binary(Binary::Mul, s1, sc).unwrap();
            b.output(o0, HookDtype::Bf16).unwrap();
            b.output(o1, HookDtype::Bf16).unwrap();
            b.finish().unwrap()
        };
        let make_cotangent = || {
            let mut b = Builder::new(2);
            let l0 = b.lane(0).unwrap();
            let l1 = b.lane(1).unwrap();
            let sum = b.binary(Binary::Add, l0, l1).unwrap();
            let m0 = b
                .side(HookDtype::F32, Index { group: false, row: Axis::EACH, col: Axis::Slot { at: 0, count: 2 } })
                .unwrap();
            let m1 = b
                .side(HookDtype::F32, Index { group: false, row: Axis::EACH, col: Axis::Slot { at: 1, count: 2 } })
                .unwrap();
            let p0 = b.binary(Binary::Mul, l0, m0).unwrap();
            let p1 = b.binary(Binary::Mul, l1, m1).unwrap();
            b.output(sum, HookDtype::Bf16).unwrap();
            b.output(p0, HookDtype::Bf16).unwrap();
            b.output(p1, HookDtype::Bf16).unwrap();
            b.output(l0, HookDtype::F32).unwrap();
            b.output(l1, HookDtype::F32).unwrap();
            b.finish().unwrap()
        };
        let formed_prog = make_formed();
        let cot_prog = make_cotangent();

        // Forward with formed prologue (pre, w, 3 formed sides: s0, s1, sc).
        let _ = plan_and_compile(
            COMPOSITE_MHC_COLLAPSED_NORM,
            vec![
                tensor(Dtype::F32, &[32, 2], false),
                tensor(Dtype::Bf16, &[256], false),
                tensor(Dtype::Bf16, &[32, 512], false),
                tensor(Dtype::Bf16, &[32, 512], false),
                tensor(Dtype::F32, &[32], false),
            ],
            vec![
                tensor(Dtype::Bf16, &[32, 256], false),
                tensor(Dtype::Bf16, &[32, 256], false),
                tensor(Dtype::F32, &[32], false),
            ],
            vec![
                ("streams", AttrValue::I64(2)),
                ("backward", AttrValue::Bool(false)),
                ("has_weight", AttrValue::Bool(true)),
                ("formed", AttrValue::Str(formed_prog.canonical())),
            ],
        );

        // Backward with formed prologue + cotangent hook (pre, dy, msq, w, 3 formed sides, 2 cotangent sides).
        let cbwd_ops = vec![
            tensor(Dtype::F32, &[32, 2], false),
            tensor(Dtype::Bf16, &[32, 256], false),
            tensor(Dtype::F32, &[32], false),
            tensor(Dtype::Bf16, &[256], false),
            tensor(Dtype::Bf16, &[32, 512], false),
            tensor(Dtype::Bf16, &[32, 512], false),
            tensor(Dtype::F32, &[32], false),
            tensor(Dtype::F32, &[32, 2], false),
            tensor(Dtype::F32, &[32, 2], false),
        ];
        let cbwd_rets = vec![
            tensor(Dtype::F32, &[32, 2], false),
            tensor(Dtype::F32, &[32, 256], false),
            tensor(Dtype::Bf16, &[32, 256], false),
            tensor(Dtype::Bf16, &[32, 512], false),
            tensor(Dtype::F32, &[32, 2], false),
        ];
        let cbwd_attrs = vec![
            ("streams", AttrValue::I64(2)),
            ("backward", AttrValue::Bool(true)),
            ("has_weight", AttrValue::Bool(true)),
            ("formed", AttrValue::Str(formed_prog.canonical())),
            ("hook", AttrValue::Str(cot_prog.canonical())),
            ("hook_outs", AttrValue::Str("row,parted,rowsums".into())),
        ];
        let _ = plan_and_compile(
            COMPOSITE_MHC_COLLAPSED_NORM,
            cbwd_ops.clone(),
            cbwd_rets.clone(),
            cbwd_attrs.clone(),
        );
        let cbwd_req = RegionPlanRequest {
            composite_name: COMPOSITE_MHC_COLLAPSED_NORM.into(),
            composite_version: 1,
            target,
            operands: cbwd_ops,
            results: cbwd_rets,
            attrs: cbwd_attrs.into_iter().map(|(k, v)| (k.into(), v)).collect(),
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(cbwd_plan) = plan_region(&cbwd_req).unwrap() else {
            panic!("formed+hooked collapsed_bwd should plan");
        };
        let (decoded_cbwd, _, _) = Stage4RowsPlan::decode(&cbwd_plan.backend_config).unwrap();
        assert!(matches!(
            decoded_cbwd,
            Stage4RowsPlan::MhcCollapsedNorm { formed: Some(_), cotangent: Some(_), .. }
        ));
        let cbwd_omitted = RegionPlanRequest { results: Vec::new(), ..cbwd_req.clone() };
        let cbwd_dims = crate::plan::plan_composite_output_dims(&cbwd_omitted)
            .unwrap()
            .expect("formed+hooked collapsed_bwd output_dims");
        assert_eq!(cbwd_dims.len(), 5);
        assert_eq!(cbwd_dims[2], Some(vec![Some(vec![(0, 0)]), Some(vec![(1, 1)])]));
        assert_eq!(cbwd_dims[3], Some(vec![Some(vec![(0, 0)]), Some(vec![(1, 1)])]));
        assert_eq!(cbwd_dims[4], Some(vec![Some(vec![(0, 0)]), Some(vec![])]));

        // hook without hook_outs declines cleanly.
        let mut missing_outs = cbwd_req;
        missing_outs.attrs.retain(|(k, _)| k != "hook_outs");
        assert!(matches!(plan_region(&missing_outs).unwrap(), PlanOutcome::Declined(_)));
    }

    #[test]
    fn stage4_row_norm_stats_only_fwd_and_bwd_plan_compile_and_provenance() {
        let target = b300_target();
        // Forward: residual="injected" returns (stream, inv_rms) without materializing `out`.
        let fwd_ops = vec![
            tensor(Dtype::Bf16, &[32, 2048], false),
            tensor(Dtype::Bf16, &[8, 2048], false),
            tensor(Dtype::F32, &[32], false),
        ];
        let fwd_rets = vec![
            tensor(Dtype::Bf16, &[32, 2048], false),
            tensor(Dtype::F32, &[32], false),
        ];
        let fwd_attrs = vec![
            ("kind", AttrValue::Str("rmsnorm".into())),
            ("residual", AttrValue::Str("injected".into())),
            ("epilogue", AttrValue::Str("stats_only".into())),
            ("has_weight", AttrValue::Bool(false)),
            ("inject_group_size", AttrValue::I64(4)),
        ];
        let _ = plan_and_compile(
            COMPOSITE_ROW_NORM_FWD,
            fwd_ops.clone(),
            fwd_rets.clone(),
            fwd_attrs.clone(),
        );
        let fwd_omitted = RegionPlanRequest {
            composite_name: COMPOSITE_ROW_NORM_FWD.into(),
            composite_version: 1,
            target,
            operands: fwd_ops,
            results: Vec::new(),
            attrs: fwd_attrs.into_iter().map(|(k, v)| (k.into(), v)).collect(),
            has_inplace_accumulator: false,
        };
        let fwd_dims = crate::plan::plan_composite_output_dims(&fwd_omitted)
            .unwrap()
            .expect("stats_only fwd output_dims");
        assert_eq!(fwd_dims.len(), 2);
        assert_eq!(fwd_dims[0], Some(vec![Some(vec![(0, 0)]), Some(vec![(0, 1)])]));
        assert_eq!(fwd_dims[1], Some(vec![Some(vec![(0, 0)])]));

        // Backward: (stream, d_inv_rms, inv_rms, d_stream, branch) -> (dx, dinject).
        let bwd_ops = vec![
            tensor(Dtype::Bf16, &[32, 2048], false),
            tensor(Dtype::F32, &[32], false),
            tensor(Dtype::F32, &[32], false),
            tensor(Dtype::Bf16, &[32, 2048], false),
            tensor(Dtype::Bf16, &[8, 2048], false),
        ];
        let bwd_rets = vec![
            tensor(Dtype::Bf16, &[32, 2048], false),
            tensor(Dtype::F32, &[32], false),
        ];
        let bwd_attrs = vec![
            ("kind", AttrValue::Str("rmsnorm".into())),
            ("residual", AttrValue::Str("injected".into())),
            ("epilogue", AttrValue::Str("stats_only".into())),
            ("has_weight", AttrValue::Bool(false)),
            ("has_stream_cotangent", AttrValue::Bool(true)),
            ("inject_group_size", AttrValue::I64(4)),
        ];
        let _ = plan_and_compile(
            COMPOSITE_ROW_NORM_BWD,
            bwd_ops.clone(),
            bwd_rets.clone(),
            bwd_attrs.clone(),
        );
        let bwd_omitted = RegionPlanRequest {
            composite_name: COMPOSITE_ROW_NORM_BWD.into(),
            composite_version: 1,
            target,
            operands: bwd_ops,
            results: Vec::new(),
            attrs: bwd_attrs.into_iter().map(|(k, v)| (k.into(), v)).collect(),
            has_inplace_accumulator: false,
        };
        let bwd_dims = crate::plan::plan_composite_output_dims(&bwd_omitted)
            .unwrap()
            .expect("stats_only bwd output_dims");
        assert_eq!(bwd_dims.len(), 2);
        assert_eq!(bwd_dims[0], Some(vec![Some(vec![(0, 0)]), Some(vec![(0, 1)])]));
        assert_eq!(bwd_dims[1], Some(vec![Some(vec![(0, 0)])]));
    }

    #[test]
    fn row_20094_mixed_norm_total_epilogue_mixed_sources_bwd_and_gated_read_compile_clean() {
        // R1a: mixed IO dtypes (bf16 rows + f32 scale + bf16 output) fwd & bwd.
        let _ = plan_and_compile(
            COMPOSITE_ROW_NORM_FWD,
            vec![
                tensor(Dtype::Bf16, &[16, 1024], false),
                tensor(Dtype::F32, &[1024], false),
            ],
            vec![
                tensor(Dtype::Bf16, &[16, 1024], false),
                tensor(Dtype::F32, &[16], false),
            ],
            vec![
                ("kind", AttrValue::Str("rmsnorm".into())),
                ("has_weight", AttrValue::Bool(true)),
                ("weight_offset", AttrValue::Bool(true)),
            ],
        );
        let _ = plan_and_compile(
            COMPOSITE_ROW_NORM_BWD,
            vec![
                tensor(Dtype::Bf16, &[16, 1024], false),
                tensor(Dtype::Bf16, &[16, 1024], false),
                tensor(Dtype::F32, &[16], false),
                tensor(Dtype::F32, &[1024], false),
            ],
            vec![
                tensor(Dtype::Bf16, &[16, 1024], false),
                tensor(Dtype::F32, &[16, 1024], false),
            ],
            vec![
                ("kind", AttrValue::Str("rmsnorm".into())),
                ("has_weight", AttrValue::Bool(true)),
                ("weight_offset", AttrValue::Bool(true)),
            ],
        );

        // R1b: supplied sum-of-squares total input (`has_total=true`) skipping Pass 1,
        // plus full backward accepting `stats_only` forward `inv_rms` directly (`stat_is_inv=true`).
        let _ = plan_and_compile(
            COMPOSITE_ROW_NORM_FWD,
            vec![
                tensor(Dtype::Bf16, &[16, 1024], false),
                tensor(Dtype::F32, &[1024], false),
                tensor(Dtype::F32, &[16], false),
            ],
            vec![
                tensor(Dtype::Bf16, &[16, 1024], false),
                tensor(Dtype::F32, &[16], false),
            ],
            vec![
                ("kind", AttrValue::Str("rmsnorm".into())),
                ("has_weight", AttrValue::Bool(true)),
                ("has_total", AttrValue::Bool(true)),
            ],
        );
        let sinv_compiled = plan_and_compile(
            COMPOSITE_ROW_NORM_BWD,
            vec![
                tensor(Dtype::Bf16, &[16, 1024], false),
                tensor(Dtype::Bf16, &[16, 1024], false),
                tensor(Dtype::F32, &[16], false),
                tensor(Dtype::F32, &[1024], false),
            ],
            vec![
                tensor(Dtype::Bf16, &[16, 1024], false),
                tensor(Dtype::F32, &[16, 1024], false),
            ],
            vec![
                ("kind", AttrValue::Str("rmsnorm".into())),
                ("has_weight", AttrValue::Bool(true)),
                ("stat_is_inv", AttrValue::Bool(true)),
            ],
        );
        assert!(sinv_compiled.entry_symbol.starts_with("rime_rows_rmsnorm_bwd_bf16_"));
        let sinv_ln = crate::plan::plan_region(&RegionPlanRequest {
            composite_name: COMPOSITE_ROW_NORM_BWD.into(),
            composite_version: 1,
            target: b300_target(),
            operands: vec![
                tensor(Dtype::Bf16, &[16, 1024], false),
                tensor(Dtype::Bf16, &[16, 1024], false),
                tensor(Dtype::F32, &[16], false),
                tensor(Dtype::F32, &[16], false),
            ],
            results: vec![tensor(Dtype::Bf16, &[16, 1024], false)],
            attrs: vec![
                ("kind".into(), AttrValue::Str("layernorm".into())),
                ("has_weight".into(), AttrValue::Bool(false)),
                ("stat_is_inv".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
        })
        .unwrap();
        assert!(matches!(sinv_ln, PlanOutcome::Declined { .. }));

        // R1c: element-program epilogue on fwd (`hook=`) + epilogue derivative & cotangent hooks on bwd.
        let (fwd_ep, bwd_ep, bwd_cot) = {
            use rime_ptx::codegen::hooks::{Axis, Binary, Builder, Index, Unary};
            let mut f = Builder::new(1);
            let fy = f.lane(0).unwrap();
            let fo = f.unary(Unary::Silu, fy).unwrap();
            f.output(fo, HookDtype::F32).unwrap();
            let mut bp = Builder::new(1);
            let by = bp.lane(0).unwrap();
            let bs = bp.unary(Unary::Sigmoid, by).unwrap();
            bp.output(bs, HookDtype::F32).unwrap();
            let mut bc = Builder::new(1);
            let dx = bc.lane(0).unwrap();
            let side = bc
                .side(HookDtype::Bf16, Index { group: false, row: Axis::EACH, col: Axis::EACH })
                .unwrap();
            let sum = bc.binary(Binary::Add, dx, side).unwrap();
            bc.output(sum, HookDtype::Bf16).unwrap();
            (
                f.finish().unwrap().canonical(),
                bp.finish().unwrap().canonical(),
                bc.finish().unwrap().canonical(),
            )
        };
        let _ = plan_and_compile(
            COMPOSITE_ROW_NORM_FWD,
            vec![
                tensor(Dtype::Bf16, &[16, 512], false),
                tensor(Dtype::F32, &[512], false),
            ],
            vec![
                tensor(Dtype::Bf16, &[16, 512], false),
                tensor(Dtype::F32, &[16], false),
            ],
            vec![
                ("kind", AttrValue::Str("rmsnorm".into())),
                ("has_weight", AttrValue::Bool(true)),
                ("hook", AttrValue::Str(fwd_ep)),
            ],
        );
        let _ = plan_and_compile(
            COMPOSITE_ROW_NORM_BWD,
            vec![
                tensor(Dtype::Bf16, &[16, 512], false),
                tensor(Dtype::Bf16, &[16, 512], false),
                tensor(Dtype::F32, &[16], false),
                tensor(Dtype::F32, &[512], false),
                tensor(Dtype::Bf16, &[16, 512], false),
            ],
            vec![
                tensor(Dtype::Bf16, &[16, 512], false),
                tensor(Dtype::F32, &[16, 512], false),
                tensor(Dtype::Bf16, &[16, 512], false),
            ],
            vec![
                ("kind", AttrValue::Str("rmsnorm".into())),
                ("has_weight", AttrValue::Bool(true)),
                ("epilogue_hook", AttrValue::Str(bwd_ep)),
                ("hook", AttrValue::Str(bwd_cot)),
            ],
        );

        // R2: mixed_sources forward + backward with last_partial, shifted, emit_stream, anchored.
        let ms_attrs_fwd = vec![
            ("kind", AttrValue::Str("anchored".into())),
            ("sources", AttrValue::I64(4)),
            ("scaled", AttrValue::Bool(true)),
            ("has_known", AttrValue::Bool(true)),
            ("has_valid", AttrValue::Bool(true)),
            ("shifted", AttrValue::Bool(true)),
            ("last_partial", AttrValue::Bool(true)),
            ("emit_stream", AttrValue::Bool(true)),
        ];
        let _ = plan_and_compile(
            COMPOSITE_MIXED_SOURCES,
            vec![
                tensor(Dtype::Bf16, &[8, 3 * 256], false),
                tensor(Dtype::F32, &[8, 256], false),
                tensor(Dtype::F32, &[4], false),
                tensor(Dtype::F32, &[8, 4 * 256], false),
                tensor(Dtype::F32, &[8, 4], false),
                tensor(Dtype::F32, &[4], false),
                tensor(Dtype::Bf16, &[8, 256], false),
                tensor(Dtype::Bf16, &[8, 256], false),
            ],
            vec![
                tensor(Dtype::Bf16, &[8, 256], false),
                tensor(Dtype::Bf16, &[8, 256], false),
            ],
            ms_attrs_fwd,
        );
        let mut ms_attrs_bwd = vec![
            ("kind", AttrValue::Str("anchored".into())),
            ("sources", AttrValue::I64(4)),
            ("scaled", AttrValue::Bool(true)),
            ("backward", AttrValue::Bool(true)),
            ("has_known", AttrValue::Bool(true)),
            ("has_valid", AttrValue::Bool(true)),
            ("shifted", AttrValue::Bool(true)),
            ("last_partial", AttrValue::Bool(true)),
            ("emit_stream", AttrValue::Bool(true)),
        ];
        let _ = plan_and_compile(
            COMPOSITE_MIXED_SOURCES,
            vec![
                tensor(Dtype::Bf16, &[8, 3 * 256], false),
                tensor(Dtype::F32, &[8, 256], false),
                tensor(Dtype::F32, &[4], false),
                tensor(Dtype::F32, &[8, 4 * 256], false),
                tensor(Dtype::F32, &[8, 4], false),
                tensor(Dtype::F32, &[4], false),
                tensor(Dtype::Bf16, &[8, 256], false),
                tensor(Dtype::Bf16, &[8, 256], false),
                tensor(Dtype::Bf16, &[8, 256], false),
                tensor(Dtype::Bf16, &[8, 256], false),
            ],
            vec![
                tensor(Dtype::Bf16, &[8, 3 * 256], false),
                tensor(Dtype::F32, &[8, 256], false),
                tensor(Dtype::F32, &[8, 4], false),
                tensor(Dtype::F32, &[8, 4 * 256], false),
                tensor(Dtype::F32, &[8, 4], false),
                tensor(Dtype::Bf16, &[8, 256], false),
                tensor(Dtype::Bf16, &[8, 256], false),
            ],
            std::mem::take(&mut ms_attrs_bwd),
        );
        // Single-partial shifted BF16 (sources=1, last_partial=true, arg0 is query [R, D]) with
        // CM02 auto-thread selection (`threads_per_block` omitted = 0).
        let sp_compiled = plan_and_compile(
            COMPOSITE_MIXED_SOURCES,
            vec![
                tensor(Dtype::F32, &[8, 256], false),
                tensor(Dtype::F32, &[1], false),
                tensor(Dtype::Bf16, &[8, 256], false),
                tensor(Dtype::Bf16, &[8, 256], false),
            ],
            vec![
                tensor(Dtype::Bf16, &[8, 256], false),
                tensor(Dtype::Bf16, &[8, 256], false),
            ],
            vec![
                ("kind", AttrValue::Str("mixture".into())),
                ("sources", AttrValue::I64(1)),
                ("scaled", AttrValue::Bool(true)),
                ("shifted", AttrValue::Bool(true)),
                ("last_partial", AttrValue::Bool(true)),
                ("emit_stream", AttrValue::Bool(true)),
            ],
        );
        assert!(sp_compiled.block_dims[0] >= 32);

        // R3: gated_read forward + interleaved backward (with other + with parted cotangent hook)
        // exercising CM02 thread ranking (`threads_per_block` omitted = 0).
        let gr_fwd_compiled = plan_and_compile(
            COMPOSITE_GATED_READ,
            vec![
                tensor(Dtype::Bf16, &[16, 4 * 256], false),
                tensor(Dtype::Bf16, &[16, 4 * 256], false),
            ],
            vec![tensor(Dtype::Bf16, &[16, 256], false)],
            vec![
                ("ways", AttrValue::I64(4)),
                ("backward", AttrValue::Bool(false)),
                ("run_cols", AttrValue::I64(16)),
            ],
        );
        assert!(gr_fwd_compiled.block_dims[0] >= 32);
        let _ = plan_and_compile(
            COMPOSITE_GATED_READ,
            vec![
                tensor(Dtype::Bf16, &[16, 4 * 256], false),
                tensor(Dtype::Bf16, &[16, 4 * 256], false),
                tensor(Dtype::Bf16, &[16, 256], false),
                tensor(Dtype::Bf16, &[16, 4 * 256], false),
            ],
            vec![
                tensor(Dtype::Bf16, &[16, 4 * 256], false),
                tensor(Dtype::Bf16, &[16, 4 * 256], false),
            ],
            vec![
                ("ways", AttrValue::I64(4)),
                ("backward", AttrValue::Bool(true)),
                ("run_cols", AttrValue::I64(16)),
                ("has_other", AttrValue::Bool(true)),
            ],
        );
        let gr_hook = {
            use rime_ptx::codegen::hooks::{Axis, Binary, Builder, Index};
            let mut b = Builder::new(4);
            for s in 0..4u16 {
                let lane = b.lane(s as u8).unwrap();
                let side = b
                    .side(
                        HookDtype::Bf16,
                        Index { group: false, row: Axis::EACH, col: Axis::Part { at: s, count: 4 } },
                    )
                    .unwrap();
                let sum = b.binary(Binary::Add, lane, side).unwrap();
                b.output(sum, HookDtype::Bf16).unwrap();
            }
            b.finish().unwrap().canonical()
        };
        let _ = plan_and_compile(
            COMPOSITE_GATED_READ,
            vec![
                tensor(Dtype::Bf16, &[16, 4 * 256], false),
                tensor(Dtype::Bf16, &[16, 4 * 256], false),
                tensor(Dtype::Bf16, &[16, 256], false),
                tensor(Dtype::Bf16, &[16, 4 * 256], false),
                tensor(Dtype::Bf16, &[16, 4 * 256], false),
                tensor(Dtype::Bf16, &[16, 4 * 256], false),
                tensor(Dtype::Bf16, &[16, 4 * 256], false),
            ],
            vec![
                tensor(Dtype::Bf16, &[16, 4 * 256], false),
                tensor(Dtype::Bf16, &[16, 4 * 256], false),
            ],
            vec![
                ("ways", AttrValue::I64(4)),
                ("backward", AttrValue::Bool(true)),
                ("run_cols", AttrValue::I64(16)),
                ("hook", AttrValue::Str(gr_hook)),
                ("hook_outs", AttrValue::Str("parted".into())),
            ],
        );
    }

    #[test]
    fn extended_rows_composites_plan_compile_and_wire_roundtrip() {
        use rime_ptx::codegen::hooks::{Axis, Binary, Builder, Index, Unary};

        // 1. mhc_collapsed_norm with mixed FP32 weight + F32 output +
        //    weight_first + inverse_rounded + fwd/bwd epilogue_hook.
        let fwd_ep = {
            let mut b = Builder::new(1);
            let x = b.lane(0).unwrap();
            let sq = b.binary(Binary::Mul, x, x).unwrap();
            let s = b.side(HookDtype::F32, Index::ELEMENT).unwrap();
            let y = b.binary(Binary::Add, sq, s).unwrap();
            b.output(y, HookDtype::F32).unwrap();
            b.finish().unwrap().canonical()
        };
        let bwd_ep = {
            let mut b = Builder::new(1);
            let x = b.lane(0).unwrap();
            let slope = b.binary(Binary::Add, x, x).unwrap();
            b.output(slope, HookDtype::F32).unwrap();
            b.finish().unwrap().canonical()
        };
        let mhc_fwd = plan_and_compile(
            COMPOSITE_MHC_COLLAPSED_NORM,
            vec![
                tensor(Dtype::Bf16, &[16, 4 * 256], false),
                tensor(Dtype::F32, &[16, 4], false),
                tensor(Dtype::F32, &[256], false),
                tensor(Dtype::F32, &[16, 256], false),
            ],
            vec![
                tensor(Dtype::F32, &[16, 256], false),
                tensor(Dtype::Bf16, &[16, 256], false),
                tensor(Dtype::F32, &[16], false),
            ],
            vec![
                ("streams", AttrValue::I64(4)),
                ("backward", AttrValue::Bool(false)),
                ("has_weight", AttrValue::Bool(true)),
                ("weight_first", AttrValue::Bool(true)),
                ("inverse_rounded", AttrValue::Bool(true)),
                ("out_dtype", AttrValue::Str("f32".into())),
                ("epilogue_hook", AttrValue::Str(fwd_ep)),
            ],
        );
        assert!(mhc_fwd.entry_symbol.starts_with("rime_rows_mhc_collapsed_fwd_bf16_"));
        let mhc_bwd = plan_and_compile(
            COMPOSITE_MHC_COLLAPSED_NORM,
            vec![
                tensor(Dtype::Bf16, &[16, 4 * 256], false),
                tensor(Dtype::F32, &[16, 4], false),
                tensor(Dtype::F32, &[16, 256], false),
                tensor(Dtype::F32, &[16], false),
                tensor(Dtype::F32, &[256], false),
            ],
            vec![
                tensor(Dtype::Bf16, &[16, 4 * 256], false),
                tensor(Dtype::F32, &[16, 4], false),
                tensor(Dtype::F32, &[4, 256], false),
            ],
            vec![
                ("streams", AttrValue::I64(4)),
                ("backward", AttrValue::Bool(true)),
                ("has_weight", AttrValue::Bool(true)),
                ("weight_first", AttrValue::Bool(true)),
                ("inverse_rounded", AttrValue::Bool(true)),
                ("out_dtype", AttrValue::Str("f32".into())),
                ("epilogue_hook", AttrValue::Str(bwd_ep)),
            ],
        );
        assert!(mhc_bwd.entry_symbol.starts_with("rime_rows_mhc_collapsed_bwd_bf16_"));

        // 2. rime.row_map general element program with Parted + Row + RowSums outputs.
        let rm_prog = {
            let mut b = Builder::new(0);
            let g = b.side(HookDtype::Bf16, Index { group: false, row: Axis::EACH, col: Axis::Part { at: 0, count: 2 } }).unwrap();
            let u = b.side(HookDtype::Bf16, Index { group: false, row: Axis::EACH, col: Axis::Part { at: 1, count: 2 } }).unwrap();
            let scale = b.side(HookDtype::F32, Index::ROW).unwrap();
            let sg = b.unary(Unary::Sigmoid, g).unwrap();
            let silu = b.binary(Binary::Mul, g, sg).unwrap();
            let prod = b.binary(Binary::Mul, silu, u).unwrap();
            let out0 = b.binary(Binary::Mul, prod, scale).unwrap();
            let out1 = b.binary(Binary::Add, g, u).unwrap();
            b.output(out0, HookDtype::Bf16).unwrap();
            b.output(out1, HookDtype::Bf16).unwrap();
            b.output(prod, HookDtype::F32).unwrap();
            b.finish().unwrap().canonical()
        };
        let rm = plan_and_compile(
            COMPOSITE_ROW_MAP,
            vec![
                tensor(Dtype::Bf16, &[16, 512], false),
                tensor(Dtype::Bf16, &[16, 512], false),
                tensor(Dtype::F32, &[16], false),
            ],
            vec![
                tensor(Dtype::Bf16, &[16, 512], false),
                tensor(Dtype::F32, &[16, 1], false),
            ],
            vec![
                ("program", AttrValue::Str(rm_prog)),
                ("outputs", AttrValue::Str("parted:2,rowsums:1".into())),
            ],
        );
        assert!(rm.entry_symbol.starts_with("rime_rows_map_"));

        // 3. block_quantize prologue (2-part transpose + kept_dtype), decoded_dtype,
        //    and scale_group_blocks=4 (128-element DeepGEMM block scale).
        let bq_pro = {
            let mut b = Builder::new(2);
            let a = b.lane(0).unwrap();
            let c = b.lane(1).unwrap();
            let s = b.unary(Unary::Sigmoid, a).unwrap();
            let y = b.binary(Binary::Mul, s, c).unwrap();
            b.output(y, HookDtype::F32).unwrap();
            b.finish().unwrap().canonical()
        };
        let _ = plan_and_compile(
            COMPOSITE_BLOCK_QUANTIZE,
            vec![tensor(Dtype::Bf16, &[64, 512], false)],
            vec![
                tensor(Dtype::F8E4M3Fn, &[256, 64], false),
                tensor(Dtype::U8, &[256, 2], false),
                tensor(Dtype::F32, &[64, 256], false),
            ],
            vec![
                ("format", AttrValue::Str("mxfp8".into())),
                ("transpose", AttrValue::Bool(true)),
                ("prologue", AttrValue::Str(bq_pro)),
                ("input_parts", AttrValue::I64(2)),
                ("kept_dtype", AttrValue::Str("f32".into())),
            ],
        );
        let _ = plan_and_compile(
            COMPOSITE_BLOCK_QUANTIZE,
            vec![tensor(Dtype::Bf16, &[32, 256], false)],
            vec![tensor(Dtype::Bf16, &[32, 256], false)],
            vec![
                ("format", AttrValue::Str("mxfp8".into())),
                ("decoded_dtype", AttrValue::Str("bf16".into())),
            ],
        );
        let bq_g4 = plan_and_compile(
            COMPOSITE_BLOCK_QUANTIZE,
            vec![tensor(Dtype::Bf16, &[32, 256], false)],
            vec![
                tensor(Dtype::F8E4M3Fn, &[32, 256], false),
                tensor(Dtype::U8, &[32, 8], false),
            ],
            vec![
                ("format", AttrValue::Str("mxfp8".into())),
                ("scale_group_blocks", AttrValue::I64(4)),
            ],
        );
        assert!(bq_g4.block_dims[0] >= 128 && bq_g4.block_dims[0].is_multiple_of(128));
        let bq_cp2_pro = {
            let mut b = Builder::new(2);
            let g = b.lane(0).unwrap();
            let u = b.lane(1).unwrap();
            let sg = b.unary(Unary::Silu, g).unwrap();
            let prod = b.binary(Binary::Mul, sg, u).unwrap();
            let rw = b.side(HookDtype::F32, Index::ROW).unwrap();
            let out = b.binary(Binary::Mul, prod, rw).unwrap();
            b.output(out, HookDtype::F32).unwrap();
            b.finish().unwrap().canonical()
        };
        let cp2_ops = vec![
            tensor(Dtype::Bf16, &[32, 512], false),
            tensor(Dtype::F32, &[32], false),
        ];
        let cp2_rets = vec![
            tensor(Dtype::F8E4M3Fn, &[32, 256], false),
            tensor(Dtype::F8E8M0Fnu, &[32, 8], false),
        ];
        let cp2_req = RegionPlanRequest {
            composite_name: COMPOSITE_BLOCK_QUANTIZE.into(),
            composite_version: 1,
            target: b300_target(),
            operands: cp2_ops.clone(),
            results: cp2_rets.clone(),
            attrs: vec![
                ("format".into(), AttrValue::Str("mxfp8".into())),
                ("ceil_pow2_scale".into(), AttrValue::Bool(true)),
                ("input_parts".into(), AttrValue::I64(2)),
                ("prologue".into(), AttrValue::Str(bq_cp2_pro.clone())),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(cp2_planned) = plan_region(&cp2_req).expect("plan ceil_pow2_scale") else {
            panic!("expected ceil_pow2_scale block_quantize to be accepted");
        };
        match Stage4RowsPlan::decode(&cp2_planned.backend_config).expect("decode ceil_pow2_scale RXS4") {
            (Stage4RowsPlan::BlockQuantize { opts, .. }, _, _) => {
                assert!(opts.ceil_pow2_scale, "decoded RXS4 plan must preserve ceil_pow2_scale=true");
            }
            other => panic!("expected BlockQuantize plan, got {other:?}"),
        }
        let bq_cp2 = plan_and_compile(
            COMPOSITE_BLOCK_QUANTIZE,
            cp2_ops.clone(),
            cp2_rets.clone(),
            vec![
                ("format", AttrValue::Str("mxfp8".into())),
                ("ceil_pow2_scale", AttrValue::Bool(true)),
                ("input_parts", AttrValue::I64(2)),
                ("prologue", AttrValue::Str(bq_cp2_pro.clone())),
            ],
        );
        let bq_ocp = plan_and_compile(
            COMPOSITE_BLOCK_QUANTIZE,
            cp2_ops,
            cp2_rets,
            vec![
                ("format", AttrValue::Str("mxfp8".into())),
                ("input_parts", AttrValue::I64(2)),
                ("prologue", AttrValue::Str(bq_cp2_pro)),
            ],
        );
        assert_ne!(
            bq_cp2.entry_symbol, bq_ocp.entry_symbol,
            "ceil_pow2_scale=true must lower to a distinct kernel symbol from OCP default"
        );
        // Raw RXS4 canonicality checks: mutate a valid encoded MXFP8 `ceil_pow2_scale + input_parts=2`
        // payload's trailing `[has_prog=0, ip=2, dec=None, kept=None, sgb=1]` record.
        let b300_facts = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let valid_cp2_wire = Stage4RowsPlan::BlockQuantize {
            spec: bq_mxfp8_spec(),
            tensor_scale_bits: None,
            opts: BlockQuantizePlanOpts {
                input_parts: 2,
                ceil_pow2_scale: true,
                ..Default::default()
            },
        }
        .encode(b300_facts.max_smem_bytes, b300_facts.multiprocessors)
        .expect("encode ceil_pow2_scale wire");
        let wlen = valid_cp2_wire.len();
        assert_eq!(valid_cp2_wire[wlen - 1], 1);
        assert_eq!(valid_cp2_wire[wlen - 4], 2);
        assert!(Stage4RowsPlan::decode(&valid_cp2_wire).is_ok());
        for (label, off, val) in [
            ("zero scale_group_blocks", 1usize, 0u8),
            ("scale_group_blocks=4 with ceil_pow2_scale", 1usize, 4u8),
            ("zero input_parts", 4usize, 0u8),
            ("redundant all-default option record", 4usize, 1u8),
        ] {
            let mut bad = valid_cp2_wire.clone();
            bad[wlen - off] = val;
            assert!(
                Stage4RowsPlan::decode(&bad).is_err(),
                "RXS4 decode must reject {label}"
            );
        }

        // 4. mixed_sources table-folded forward + persistent backward with want_dweights
        //    (plus single-partial sources=1 table_rows=4).
        let _ = plan_and_compile(
            COMPOSITE_MIXED_SOURCES,
            vec![
                tensor(Dtype::Bf16, &[16, 3 * 256], false),
                tensor(Dtype::F32, &[4, 8], false),
                tensor(Dtype::F32, &[8, 256], false),
                tensor(Dtype::F32, &[4], false),
                tensor(Dtype::F32, &[8, 4 * 256], false),
                tensor(Dtype::F32, &[8, 4], false),
                tensor(Dtype::F32, &[4], false),
                tensor(Dtype::Bf16, &[16, 256], false),
                tensor(Dtype::Bf16, &[16, 256], false),
            ],
            vec![
                tensor(Dtype::Bf16, &[16, 256], false),
                tensor(Dtype::Bf16, &[16, 256], false),
            ],
            vec![
                ("kind", AttrValue::Str("anchored".into())),
                ("sources", AttrValue::I64(4)),
                ("scaled", AttrValue::Bool(true)),
                ("table_rows", AttrValue::I64(8)),
                ("has_known", AttrValue::Bool(true)),
                ("has_valid", AttrValue::Bool(true)),
                ("shifted", AttrValue::Bool(true)),
                ("last_partial", AttrValue::Bool(true)),
                ("emit_stream", AttrValue::Bool(true)),
            ],
        );
        let ms_tbwd = plan_and_compile(
            COMPOSITE_MIXED_SOURCES,
            vec![
                tensor(Dtype::Bf16, &[16, 3 * 256], false),
                tensor(Dtype::F32, &[4, 8], false),
                tensor(Dtype::F32, &[8, 256], false),
                tensor(Dtype::F32, &[4], false),
                tensor(Dtype::F32, &[8, 4 * 256], false),
                tensor(Dtype::F32, &[8, 4], false),
                tensor(Dtype::F32, &[4], false),
                tensor(Dtype::Bf16, &[16, 256], false),
                tensor(Dtype::Bf16, &[16, 256], false),
                tensor(Dtype::Bf16, &[16, 256], false),
                tensor(Dtype::Bf16, &[16, 256], false),
            ],
            vec![
                tensor(Dtype::Bf16, &[16, 3 * 256], false),
                tensor(Dtype::F32, &[4, 8, 256], false),
                tensor(Dtype::F32, &[16, 4], false),
                tensor(Dtype::F32, &[4, 8, 4 * 256], false),
                tensor(Dtype::F32, &[16, 4], false),
                tensor(Dtype::Bf16, &[16, 256], false),
                tensor(Dtype::Bf16, &[16, 256], false),
                tensor(Dtype::F32, &[16, 8], false),
            ],
            vec![
                ("kind", AttrValue::Str("anchored".into())),
                ("sources", AttrValue::I64(4)),
                ("scaled", AttrValue::Bool(true)),
                ("backward", AttrValue::Bool(true)),
                ("table_rows", AttrValue::I64(8)),
                ("want_dweights", AttrValue::Bool(true)),
                ("has_known", AttrValue::Bool(true)),
                ("has_valid", AttrValue::Bool(true)),
                ("shifted", AttrValue::Bool(true)),
                ("last_partial", AttrValue::Bool(true)),
                ("emit_stream", AttrValue::Bool(true)),
            ],
        );
        assert_eq!(ms_tbwd.grid_dims, [4, 1, 1]);
        assert!(ms_tbwd.entry_symbol.starts_with("rime_rows_mixed_sources_bf16_"));
        // Anchored n=4 table-folded backward without known/valid/stream (`k0_v0_sh1_fast_bwd_part_tbl3`):
        // exercises coalesced multi-thread `p_dstarts` write after `L_ms_p2` (zero scalar thread-0 run).
        let ms_n4_k0 = plan_and_compile(
            COMPOSITE_MIXED_SOURCES,
            vec![
                tensor(Dtype::Bf16, &[16, 3 * 256], false),
                tensor(Dtype::F32, &[1, 3], false),
                tensor(Dtype::F32, &[3, 256], false),
                tensor(Dtype::F32, &[4], false),
                tensor(Dtype::F32, &[3, 4 * 256], false),
                tensor(Dtype::Bf16, &[16, 256], false),
                tensor(Dtype::Bf16, &[16, 256], false),
                tensor(Dtype::Bf16, &[16, 256], false),
            ],
            vec![
                tensor(Dtype::Bf16, &[16, 3 * 256], false),
                tensor(Dtype::F32, &[4, 3, 256], false),
                tensor(Dtype::F32, &[16, 4], false),
                tensor(Dtype::F32, &[4, 3, 4 * 256], false),
                tensor(Dtype::Bf16, &[16, 256], false),
                tensor(Dtype::Bf16, &[16, 256], false),
            ],
            vec![
                ("kind", AttrValue::Str("anchored".into())),
                ("sources", AttrValue::I64(4)),
                ("scaled", AttrValue::Bool(true)),
                ("backward", AttrValue::Bool(true)),
                ("table_rows", AttrValue::I64(3)),
                ("shifted", AttrValue::Bool(true)),
                ("last_partial", AttrValue::Bool(true)),
            ],
        );
        assert_eq!(ms_n4_k0.grid_dims, [4, 1, 1]);
        assert!(ms_n4_k0.entry_symbol.starts_with("rime_rows_mixed_sources_bf16_"));
        assert_ne!(ms_n4_k0.entry_symbol, ms_tbwd.entry_symbol);
        // Single-partial table-folded (`sources=1, last_partial=true, table_rows=4`): `p_state` carries `[R, D]`.
        let _ = plan_and_compile(
            COMPOSITE_MIXED_SOURCES,
            vec![
                tensor(Dtype::F32, &[2, 4], false),
                tensor(Dtype::F32, &[4, 128], false),
                tensor(Dtype::F32, &[1], false),
                tensor(Dtype::Bf16, &[8, 128], false),
                tensor(Dtype::Bf16, &[8, 128], false),
            ],
            vec![tensor(Dtype::Bf16, &[8, 128], false)],
            vec![
                ("kind", AttrValue::Str("mixture".into())),
                ("sources", AttrValue::I64(1)),
                ("scaled", AttrValue::Bool(true)),
                ("table_rows", AttrValue::I64(4)),
                ("shifted", AttrValue::Bool(true)),
                ("last_partial", AttrValue::Bool(true)),
            ],
        );
    }

    #[test]
    fn stage4_row_map_supports_validated_inplace_output_aliases() {
        use rime_ptx::codegen::hooks::{Axis, Binary, Builder, Dtype as HookDtype, Index, Unary};

        let target = b300_target();
        // 1. Packed SwiGLU prologue pullback shape: d_out [16, 256] bf16, packed gate||up [16, 512]
        //    bf16 via Axis::Parts(2) (one operand), mask [16] f32 -> parted:2 [16, 512] bf16 aliased
        //    in-place onto operand 1 (`aliases="0:1"`).
        let packed_prog = {
            let mut b = Builder::new(0);
            let d_out = b
                .side(
                    HookDtype::Bf16,
                    Index {
                        group: false,
                        row: Axis::EACH,
                        col: Axis::EACH,
                    },
                )
                .unwrap();
            let packed = b
                .declare(
                    HookDtype::Bf16,
                    Index {
                        group: false,
                        row: Axis::EACH,
                        col: Axis::Parts(2),
                    },
                )
                .unwrap();
            let g = b.entry(packed, 0).unwrap();
            let u = b.entry(packed, 1).unwrap();
            let mask = b.side(HookDtype::F32, Index::ROW).unwrap();
            let sg = b.unary(Unary::Sigmoid, g).unwrap();
            let dg = b.binary(Binary::Mul, d_out, u).unwrap();
            let dg = b.binary(Binary::Mul, dg, sg).unwrap();
            let dg = b.binary(Binary::Mul, dg, mask).unwrap();
            let du = b.binary(Binary::Mul, d_out, g).unwrap();
            let du = b.binary(Binary::Mul, du, sg).unwrap();
            let du = b.binary(Binary::Mul, du, mask).unwrap();
            b.output(dg, HookDtype::Bf16).unwrap();
            b.output(du, HookDtype::Bf16).unwrap();
            b.finish().unwrap().canonical()
        };
        let req = RegionPlanRequest {
            composite_name: COMPOSITE_ROW_MAP.into(),
            composite_version: 1,
            target,
            operands: vec![
                tensor(Dtype::Bf16, &[16, 256], false),
                tensor(Dtype::Bf16, &[16, 512], false),
                tensor(Dtype::F32, &[16], false),
            ],
            results: vec![tensor(Dtype::Bf16, &[16, 512], false)],
            attrs: vec![
                ("program".into(), AttrValue::Str(packed_prog.clone())),
                ("outputs".into(), AttrValue::Str("parted:2".into())),
                ("aliases".into(), AttrValue::Str("0:1".into())),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(plan) = plan_region(&req).unwrap() else {
            panic!("expected parted row_map with alias 0:1 accepted");
        };
        assert_eq!(
            plan.output_aliases,
            vec![OutputAlias {
                result_index: 0,
                operand_index: 1,
            }]
        );
        let compiled = compile_kernel(&CompileKernelRequest {
            backend_config: plan.backend_config,
            target,
            operands: req
                .operands
                .iter()
                .zip(&plan.operand_layouts)
                .map(|(t, l)| TensorDesc {
                    dtype: t.dtype,
                    dims: t.dims.clone(),
                    minor_to_major: l.clone(),
                })
                .collect(),
            results: req
                .results
                .iter()
                .zip(&plan.result_layouts)
                .map(|(t, l)| TensorDesc {
                    dtype: t.dtype,
                    dims: t.dims.clone(),
                    minor_to_major: l.clone(),
                })
                .collect(),
            output_aliases: plan.output_aliases,
            ptxas_path: None,
            scratch_dir: None,
        })
        .unwrap();
        assert_eq!(compiled.launches.len(), 1);
        assert!(compiled.launches[0].entry_symbol.starts_with("rime_rows_map_"));

        // 2. Row-to-Row in-place alias (`aliases="0:0"`).
        let row_prog = {
            let mut b = Builder::new(0);
            let x = b
                .side(
                    HookDtype::Bf16,
                    Index {
                        group: false,
                        row: Axis::EACH,
                        col: Axis::EACH,
                    },
                )
                .unwrap();
            let y = b.unary(Unary::Neg, x).unwrap();
            b.output(y, HookDtype::Bf16).unwrap();
            b.finish().unwrap().canonical()
        };
        let row_req = RegionPlanRequest {
            composite_name: COMPOSITE_ROW_MAP.into(),
            composite_version: 1,
            target,
            operands: vec![tensor(Dtype::Bf16, &[16, 256], false)],
            results: vec![tensor(Dtype::Bf16, &[16, 256], false)],
            attrs: vec![
                ("program".into(), AttrValue::Str(row_prog)),
                ("aliases".into(), AttrValue::Str("0:0".into())),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(row_plan) = plan_region(&row_req).unwrap() else {
            panic!("expected row-to-row alias 0:0 accepted");
        };
        assert_eq!(
            row_plan.output_aliases,
            vec![OutputAlias {
                result_index: 0,
                operand_index: 0,
            }]
        );

        // 3. Disallowed aliases (mismatched shape 0:0, scalar side 0:2, malformed) must decline.
        for bad in ["0:0", "0:2", "0:1,0:1", "bogus"] {
            let mut bad_req = req.clone();
            bad_req.attrs = vec![
                ("program".into(), AttrValue::Str(packed_prog.clone())),
                ("outputs".into(), AttrValue::Str("parted:2".into())),
                ("aliases".into(), AttrValue::Str(bad.into())),
            ];
            assert!(
                matches!(plan_region(&bad_req).unwrap(), PlanOutcome::Declined(_)),
                "expected bad row_map alias {bad:?} to be declined"
            );
        }

        // 4. block_quantize with fused_gated_swiglu=true and omitted input_parts uses schema
        //    default 1 at attr parse time and promotes effective input_parts to 2; explicit
        //    non-pair input_parts (e.g. 257, which would truncate on u8 encode) is declined.
        let fused_bq_req = RegionPlanRequest {
            composite_name: COMPOSITE_BLOCK_QUANTIZE.into(),
            composite_version: 1,
            target,
            operands: vec![tensor(Dtype::Bf16, &[64, 512], false)],
            results: vec![
                tensor(Dtype::F8E4M3Fn, &[64, 256], false),
                tensor(Dtype::U8, &[64, 8], false),
            ],
            attrs: vec![
                ("format".into(), AttrValue::Str("mxfp8".into())),
                ("fused_gated_swiglu".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
        };
        let mut bad_fused_bq = fused_bq_req.clone();
        bad_fused_bq.attrs.push(("input_parts".into(), AttrValue::I64(257)));
        assert!(matches!(plan_region(&bad_fused_bq).unwrap(), PlanOutcome::Declined(_)));
        assert!(matches!(
            plan_region(&fused_bq_req).unwrap(),
            PlanOutcome::Accepted(_)
        ));

        // 5. row_norm_bwd preserves dynamic-width admission when `row_width_hint` differs from
        //    actual `cols` (e.g. C=96 with hint=128 and pinned threads=128), and still admits when
        //    a cotangent hook disables WPR on C=128.
        let bwd_dyn = RegionPlanRequest {
            composite_name: COMPOSITE_ROW_NORM_BWD.into(),
            composite_version: 1,
            target,
            operands: vec![
                tensor(Dtype::Bf16, &[32, 96], false),
                tensor(Dtype::Bf16, &[32, 96], false),
                tensor(Dtype::F32, &[32], false),
                tensor(Dtype::F32, &[96], false),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[32, 96], false),
                tensor(Dtype::F32, &[16, 96], false),
            ],
            attrs: vec![
                ("kind".into(), AttrValue::Str("rmsnorm".into())),
                ("has_weight".into(), AttrValue::Bool(true)),
                ("row_width_hint".into(), AttrValue::I64(128)),
                ("threads_per_block".into(), AttrValue::I64(128)),
            ],
            has_inplace_accumulator: false,
        };
        assert!(matches!(
            plan_region(&bwd_dyn).unwrap(),
            PlanOutcome::Accepted(_)
        ));

        // 6. Backward gated_read with both `streams_prologue` and `cotangent` hook (`hook` +
        //    `hook_outs`) plus `has_other=true` plans, round-trips over the wire, and compiles.
        let gr_pro = {
            let mut b = Builder::new(1);
            let x = b.lane(0).unwrap();
            let s = b
                .side(
                    HookDtype::F32,
                    Index { group: false, row: Axis::EACH, col: Axis::Broadcast },
                )
                .unwrap();
            let y = b.binary(Binary::Mul, x, s).unwrap();
            b.output(y, HookDtype::Bf16).unwrap();
            b.finish().unwrap().canonical()
        };
        let gr_cot = {
            let mut b = Builder::new(4);
            let mut sum = b.lane(0).unwrap();
            for lane in 1..4 {
                let l = b.lane(lane).unwrap();
                sum = b.binary(Binary::Add, sum, l).unwrap();
            }
            let cside = b
                .side(
                    HookDtype::F32,
                    Index { group: false, row: Axis::Broadcast, col: Axis::EACH },
                )
                .unwrap();
            let out = b.binary(Binary::Mul, sum, cside).unwrap();
            b.output(out, HookDtype::Bf16).unwrap();
            b.finish().unwrap().canonical()
        };
        let gr_bwd_ops = vec![
            tensor(Dtype::Bf16, &[16, 256], false),
            tensor(Dtype::Bf16, &[16, 256], false),
            tensor(Dtype::Bf16, &[16, 64], false),
            tensor(Dtype::Bf16, &[16, 256], false),
            tensor(Dtype::F32, &[64], false),
            tensor(Dtype::F32, &[16], false),
        ];
        let gr_bwd_res = vec![
            tensor(Dtype::Bf16, &[16, 256], false),
            tensor(Dtype::Bf16, &[16, 64], false),
        ];
        let gr_bwd_req = RegionPlanRequest {
            composite_name: COMPOSITE_GATED_READ.into(),
            composite_version: 1,
            target,
            operands: gr_bwd_ops.clone(),
            results: gr_bwd_res.clone(),
            attrs: vec![
                ("ways".into(), AttrValue::I64(4)),
                ("backward".into(), AttrValue::Bool(true)),
                ("has_other".into(), AttrValue::Bool(true)),
                ("streams_prologue".into(), AttrValue::Str(gr_pro)),
                ("hook".into(), AttrValue::Str(gr_cot)),
                ("hook_outs".into(), AttrValue::Str("row".into())),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(gr_bwd_plan) = plan_region(&gr_bwd_req).unwrap() else {
            panic!("expected backward gated_read with streams_prologue + cotangent hook accepted");
        };
        let (gr_dec, gr_smem, gr_sms) = Stage4RowsPlan::decode(&gr_bwd_plan.backend_config).unwrap();
        assert_eq!(gr_dec.encode(gr_smem, gr_sms).unwrap(), gr_bwd_plan.backend_config);
        let gr_comp = compile_kernel(&CompileKernelRequest {
            backend_config: gr_bwd_plan.backend_config,
            target,
            operands: gr_bwd_ops
                .iter()
                .map(|t| tensor(t.dtype, &t.dims, true))
                .collect(),
            results: gr_bwd_res
                .iter()
                .map(|t| tensor(t.dtype, &t.dims, true))
                .collect(),
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .expect("backward gated_read with streams_prologue + cotangent hook must compile");
        assert_eq!(gr_comp.launches.len(), 1);
    }
}
