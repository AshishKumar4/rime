//! Stage 5.2 in-process XLA:GPU bridge for Stage 4 `reduction`, `attention` (FlashAttention Fwd &
//! Bwd with Hopper/Blackwell 3D TMA descriptors + backward `dQ` aliasing), and `recurrence`
//! (KDA/GDN/SSD 3-stage chunked kernels with 3D TMA descriptors), `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use rime_canon::framing::{DigestWriter, to_hex};
use rime_facts::TargetSm;
use rime_ptx::codegen::abi::FormalKernelAbi;
use rime_ptx::codegen::attention::{
    AttentionCodegenSpec, AttentionDirection, AttentionMask, emit_attention_ptx,
};
use rime_ptx::codegen::ir::{MmaDType, SwizzleMode};
use rime_ptx::codegen::recurrence::{
    DecayKind, RecurrenceCodegenSpec, RecurrenceStage, emit_recurrence_ptx,
};
use rime_ptx::codegen::reduction::{
    ReductionEpilogue, ReductionIoDType, ReductionKind, ReductionSpec, emit_reduction_kernel,
};

use crate::compile::{assemble_or_wrap_ptx, compute_kernel_digest};
use crate::plan::{PlanOutcome, driver_ptx_supports_target};
use crate::stage4_bridge::{
    AttrMap, PlanCursor, driver_ptx_supports_version, evaluate_formal_abi_launch, io_dtype_from_u8,
    io_dtype_to_u8, mma_dtype_from_u8, mma_dtype_to_u8, parse_swizzle_str, row_major_layout,
    swizzle_from_u8, swizzle_to_u8, wire_dtype_to_io_dtype, wire_dtype_to_mma_dtype,
};
use crate::wire::{
    CompileKernelRequest, CompileKernelResponse, OutputAlias, RegionPlanRequest,
    RegionPlanResponse,
};
use crate::{RIME_XLA_ABI_VERSION, RIME_XLA_CUSTOM_CALL_TARGET, XlaError};

fn validate_reduction_param_bits(kind: ReductionKind, bits: u32) -> Result<(), String> {
    let val = f32::from_bits(bits);
    match kind {
        ReductionKind::RmsNorm | ReductionKind::LayerNorm => {
            if !val.is_finite() || val < 0.0 {
                return Err("Reduction norm eps must be finite and non-negative".into());
            }
        }
        ReductionKind::RowSoftmax => {
            if !val.is_finite() {
                return Err("Reduction softmax scale must be finite f32".into());
            }
        }
        ReductionKind::RowSum | ReductionKind::RowMax => {
            if bits != 0 {
                return Err("Reduction rowsum/rowmax scalar param must be canonical zero".into());
            }
        }
    }
    Ok(())
}

/// Binary magic header for encoded Stage 4 family kernel plans (`"RXF4"`).
pub const MAGIC_STAGE4_FAMILIES_PLAN: &[u8; 4] = b"RXF4";

pub const COMPOSITE_REDUCTION: &str = "rime.reduction";
pub const COMPOSITE_ATTENTION: &str = "rime.attention";
pub const COMPOSITE_RECURRENCE: &str = "rime.recurrence";

/// Returns whether `composite_name` belongs to the Stage 4 reduction/attention/recurrence family.
pub fn is_stage4_family_composite(composite_name: &str) -> bool {
    matches!(
        composite_name,
        COMPOSITE_REDUCTION | COMPOSITE_ATTENTION | COMPOSITE_RECURRENCE
    ) || crate::stage4_attention::is_stage4_attention_composite(composite_name)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Stage4FamilyPlan {
    Reduction {
        target_sm: TargetSm,
        kind: ReductionKind,
        io_dtype: ReductionIoDType,
        epilogue: ReductionEpilogue,
        has_weight: bool,
        has_bias: bool,
        has_residual: bool,
        accurate: bool,
        uses_pdl: bool,
        threads_per_block: u32,
        row_width_hint: u32,
        param_f32_bits: u32,
    },
    Attention {
        target_sm: TargetSm,
        direction: AttentionDirection,
        dtype: MmaDType,
        block_q: u32,
        block_kv: u32,
        head_dim: u32,
        stages: u32,
        cluster_ctas: u32,
        allow_nonportable_cluster: bool,
        uses_cta_group_2: bool,
        uses_pdl: bool,
        mask: AttentionMask,
        softcap: bool,
        gqa_ratio: u32,
        swizzle: SwizzleMode,
        scale_log2e_bits: u32,
        softcap_val_bits: Option<u32>,
    },
    Recurrence {
        target_sm: TargetSm,
        stage: RecurrenceStage,
        decay: DecayKind,
        delta_rule: bool,
        dtype: MmaDType,
        chunk_size: u32,
        key_dim: u32,
        value_block: u32,
        stages: u32,
        uses_pdl: bool,
        swizzle: SwizzleMode,
    },
}

struct EmittedFamilyKernel {
    entry_symbol: String,
    ptx_version: (u32, u32),
    ptx_text: String,
    formal_abi: FormalKernelAbi,
}

impl Stage4FamilyPlan {
    pub const fn composite_name(&self) -> &'static str {
        match self {
            Self::Reduction { .. } => COMPOSITE_REDUCTION,
            Self::Attention { .. } => COMPOSITE_ATTENTION,
            Self::Recurrence { .. } => COMPOSITE_RECURRENCE,
        }
    }

    pub const fn target_sm(&self) -> TargetSm {
        match self {
            Self::Reduction { target_sm, .. }
            | Self::Attention { target_sm, .. }
            | Self::Recurrence { target_sm, .. } => *target_sm,
        }
    }

    pub const fn uses_pdl(&self) -> bool {
        match self {
            Self::Reduction { uses_pdl, .. }
            | Self::Attention { uses_pdl, .. }
            | Self::Recurrence { uses_pdl, .. } => *uses_pdl,
        }
    }

    fn required_output_aliases(&self) -> Vec<OutputAlias> {
        match self {
            Self::Attention {
                direction: AttentionDirection::BackwardDkvDq,
                ..
            } => vec![OutputAlias {
                result_index: 0,
                operand_index: 6,
            }],
            _ => Vec::new(),
        }
    }

    fn scalar_f32_bits(&self) -> Vec<u32> {
        match self {
            Self::Reduction { param_f32_bits, .. } => vec![*param_f32_bits],
            Self::Attention {
                scale_log2e_bits,
                softcap_val_bits,
                ..
            } => {
                let mut v = vec![*scale_log2e_bits];
                if let Some(sc) = *softcap_val_bits {
                    v.push(sc);
                }
                v
            }
            Self::Recurrence { .. } => Vec::new(),
        }
    }

    fn canonical_symbol(&self, encoded_plan: &[u8]) -> String {
        let mut dw = DigestWriter::new(b"rime.xla.stage4_family_sym.v1");
        dw.write_bytes(encoded_plan);
        let hex = to_hex(&dw.finalize().0);
        let prefix = match self {
            Self::Reduction { .. } => "rime_s4_red",
            Self::Attention {
                direction: AttentionDirection::Forward,
                ..
            } => "rime_s4_attn_fwd",
            Self::Attention {
                direction: AttentionDirection::BackwardDkvDq,
                ..
            } => "rime_s4_attn_bwd",
            Self::Recurrence { .. } => "rime_s4_rec",
        };
        format!("{prefix}_{}", &hex[..16])
    }

    fn emit_kernel(&self, encoded_plan: &[u8]) -> Result<EmittedFamilyKernel, String> {
        match *self {
            Self::Reduction {
                target_sm,
                kind,
                io_dtype,
                epilogue,
                has_weight,
                has_bias,
                has_residual,
                accurate,
                uses_pdl,
                threads_per_block,
                row_width_hint,
                ..
            } => {
                let spec = ReductionSpec {
                    target_sm,
                    kind,
                    io_dtype,
                    epilogue,
                    has_weight,
                    has_bias,
                    has_residual,
                    accurate,
                    uses_pdl,
                    threads_per_block,
                    row_width_hint,
                };
                let g = emit_reduction_kernel(spec).map_err(|e| format!("{e:?}"))?;
                let entry_symbol = g
                    .module
                    .kernels
                    .first()
                    .map(|k| k.name.clone())
                    .filter(|n| !n.is_empty())
                    .ok_or_else(|| "reduction emitter returned empty module".to_string())?;
                Ok(EmittedFamilyKernel {
                    entry_symbol,
                    ptx_version: g.module.ptx_version,
                    ptx_text: g.ptx_text,
                    formal_abi: g.formal_abi,
                })
            }
            Self::Attention {
                target_sm,
                direction,
                dtype,
                block_q,
                block_kv,
                head_dim,
                stages,
                cluster_ctas,
                allow_nonportable_cluster,
                uses_cta_group_2,
                uses_pdl,
                mask,
                softcap,
                gqa_ratio,
                swizzle,
                ..
            } => {
                let symbol = self.canonical_symbol(encoded_plan);
                let spec = AttentionCodegenSpec {
                    symbol: symbol.clone(),
                    target_sm,
                    direction,
                    dtype,
                    block_q,
                    block_kv,
                    head_dim,
                    stages,
                    cluster_ctas,
                    allow_nonportable_cluster,
                    uses_cta_group_2,
                    uses_pdl,
                    mask,
                    softcap,
                    gqa_ratio,
                    swizzle,
                };
                let g = emit_attention_ptx(&spec)?;
                Ok(EmittedFamilyKernel {
                    entry_symbol: symbol,
                    ptx_version: g.module.ptx_version,
                    ptx_text: g.ptx_text,
                    formal_abi: g.formal_abi,
                })
            }
            Self::Recurrence {
                target_sm,
                stage,
                decay,
                delta_rule,
                dtype,
                chunk_size,
                key_dim,
                value_block,
                stages,
                uses_pdl,
                swizzle,
            } => {
                let symbol = self.canonical_symbol(encoded_plan);
                let spec = RecurrenceCodegenSpec {
                    symbol: symbol.clone(),
                    target_sm,
                    stage,
                    decay,
                    delta_rule,
                    dtype,
                    chunk_size,
                    key_dim,
                    value_block,
                    stages,
                    uses_pdl,
                    swizzle,
                };
                let g = emit_recurrence_ptx(&spec)?;
                Ok(EmittedFamilyKernel {
                    entry_symbol: symbol,
                    ptx_version: g.module.ptx_version,
                    ptx_text: g.ptx_text,
                    formal_abi: g.formal_abi,
                })
            }
        }
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(64);
        out.extend_from_slice(MAGIC_STAGE4_FAMILIES_PLAN);
        out.extend_from_slice(&RIME_XLA_ABI_VERSION.to_le_bytes());
        out.extend_from_slice(&self.target_sm().as_u16().to_le_bytes());
        let push_u32 = |buf: &mut Vec<u8>, v: u32| buf.extend_from_slice(&v.to_le_bytes());
        match *self {
            Self::Reduction {
                kind,
                io_dtype,
                epilogue,
                has_weight,
                has_bias,
                has_residual,
                accurate,
                uses_pdl,
                threads_per_block,
                row_width_hint,
                param_f32_bits,
                ..
            } => {
                out.push(1);
                out.push(match kind {
                    ReductionKind::RmsNorm => 0,
                    ReductionKind::LayerNorm => 1,
                    ReductionKind::RowSoftmax => 2,
                    ReductionKind::RowSum => 3,
                    ReductionKind::RowMax => 4,
                });
                out.push(io_dtype_to_u8(io_dtype));
                out.push(match epilogue {
                    ReductionEpilogue::Plain => 0,
                    ReductionEpilogue::SiluGate => 1,
                    ReductionEpilogue::RowQuantizeFp8E4M3 => 2,
                });
                let flags: u8 = u8::from(has_weight)
                    | (u8::from(has_bias) << 1)
                    | (u8::from(has_residual) << 2)
                    | (u8::from(accurate) << 3)
                    | (u8::from(uses_pdl) << 4);
                out.push(flags);
                push_u32(&mut out, threads_per_block);
                push_u32(&mut out, row_width_hint);
                push_u32(&mut out, param_f32_bits);
            }
            Self::Attention {
                direction,
                dtype,
                block_q,
                block_kv,
                head_dim,
                stages,
                cluster_ctas,
                allow_nonportable_cluster,
                uses_cta_group_2,
                uses_pdl,
                mask,
                softcap,
                gqa_ratio,
                swizzle,
                scale_log2e_bits,
                softcap_val_bits,
                ..
            } => {
                out.push(2);
                out.push(match direction {
                    AttentionDirection::Forward => 0,
                    AttentionDirection::BackwardDkvDq => 1,
                });
                out.push(mma_dtype_to_u8(dtype));
                let (mask_tag, win_size) = match mask {
                    AttentionMask::Full => (0u8, 0u32),
                    AttentionMask::Causal => (1u8, 0u32),
                    AttentionMask::SlidingWindow { window_size } => (2u8, window_size),
                };
                out.push(mask_tag);
                out.push(swizzle_to_u8(swizzle));
                let flags: u8 = u8::from(allow_nonportable_cluster)
                    | (u8::from(uses_cta_group_2) << 1)
                    | (u8::from(uses_pdl) << 2)
                    | (u8::from(softcap) << 3);
                out.push(flags);
                push_u32(&mut out, block_q);
                push_u32(&mut out, block_kv);
                push_u32(&mut out, head_dim);
                push_u32(&mut out, stages);
                push_u32(&mut out, cluster_ctas);
                push_u32(&mut out, win_size);
                push_u32(&mut out, gqa_ratio);
                push_u32(&mut out, scale_log2e_bits);
                if let Some(sc) = softcap_val_bits {
                    push_u32(&mut out, sc);
                }
            }
            Self::Recurrence {
                stage,
                decay,
                delta_rule,
                dtype,
                chunk_size,
                key_dim,
                value_block,
                stages,
                uses_pdl,
                swizzle,
                ..
            } => {
                out.push(3);
                out.push(match stage {
                    RecurrenceStage::IntraChunkSolve => 0,
                    RecurrenceStage::InterChunkState => 1,
                    RecurrenceStage::ChunkOutput => 2,
                });
                out.push(match decay {
                    DecayKind::None => 0,
                    DecayKind::PerHead => 1,
                    DecayKind::PerKeyDim => 2,
                });
                out.push(mma_dtype_to_u8(dtype));
                out.push(swizzle_to_u8(swizzle));
                let flags: u8 = u8::from(delta_rule) | (u8::from(uses_pdl) << 1);
                out.push(flags);
                push_u32(&mut out, chunk_size);
                push_u32(&mut out, key_dim);
                push_u32(&mut out, value_block);
                push_u32(&mut out, stages);
            }
        }
        out
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, XlaError> {
        let mut cur = PlanCursor::new(bytes, MAGIC_STAGE4_FAMILIES_PLAN, "Stage4FamilyPlan")?;
        let sm_code = cur.read_u16()?;
        let target_sm = TargetSm::from_u16(sm_code)
            .ok_or_else(|| XlaError::Wire(format!("unknown TargetSm code {sm_code}")))?;
        let tag = cur.read_u8()?;
        let plan = match tag {
            1 => {
                let kind = match cur.read_u8()? {
                    0 => ReductionKind::RmsNorm,
                    1 => ReductionKind::LayerNorm,
                    2 => ReductionKind::RowSoftmax,
                    3 => ReductionKind::RowSum,
                    4 => ReductionKind::RowMax,
                    v => return Err(XlaError::Wire(format!("unknown ReductionKind {v}"))),
                };
                let io_dtype = io_dtype_from_u8(cur.read_u8()?)?;
                let epilogue = match cur.read_u8()? {
                    0 => ReductionEpilogue::Plain,
                    1 => ReductionEpilogue::SiluGate,
                    2 => ReductionEpilogue::RowQuantizeFp8E4M3,
                    v => return Err(XlaError::Wire(format!("unknown ReductionEpilogue {v}"))),
                };
                let flags = cur.read_u8()?;
                if (flags >> 5) != 0 {
                    return Err(XlaError::Wire(format!("unknown Reduction flags {flags:#x}")));
                }
                let threads_per_block = cur.read_u32()?;
                let row_width_hint = cur.read_u32()?;
                let param_f32_bits = cur.read_u32()?;
                validate_reduction_param_bits(kind, param_f32_bits).map_err(XlaError::Wire)?;
                Self::Reduction {
                    target_sm,
                    kind,
                    io_dtype,
                    epilogue,
                    has_weight: (flags & 1) != 0,
                    has_bias: (flags & (1 << 1)) != 0,
                    has_residual: (flags & (1 << 2)) != 0,
                    accurate: (flags & (1 << 3)) != 0,
                    uses_pdl: (flags & (1 << 4)) != 0,
                    threads_per_block,
                    row_width_hint,
                    param_f32_bits,
                }
            }
            2 => {
                let direction = match cur.read_u8()? {
                    0 => AttentionDirection::Forward,
                    1 => AttentionDirection::BackwardDkvDq,
                    v => return Err(XlaError::Wire(format!("unknown AttentionDirection {v}"))),
                };
                let dtype = mma_dtype_from_u8(cur.read_u8()?)?;
                let mask_tag = cur.read_u8()?;
                let swizzle = swizzle_from_u8(cur.read_u8()?)?;
                let flags = cur.read_u8()?;
                if (flags >> 4) != 0 {
                    return Err(XlaError::Wire(format!("unknown Attention flags {flags:#x}")));
                }
                let block_q = cur.read_u32()?;
                let block_kv = cur.read_u32()?;
                let head_dim = cur.read_u32()?;
                let stages = cur.read_u32()?;
                let cluster_ctas = cur.read_u32()?;
                if matches!(direction, AttentionDirection::BackwardDkvDq) && cluster_ctas > 1 {
                    return Err(XlaError::Wire(
                        "Attention backward does not support cluster_ctas > 1".into(),
                    ));
                }
                let win_size = cur.read_u32()?;
                let gqa_ratio = cur.read_u32()?;
                let scale_log2e_bits = cur.read_u32()?;
                if !f32::from_bits(scale_log2e_bits).is_finite() {
                    return Err(XlaError::Wire(
                        "Attention scale_log2e must be finite f32".into(),
                    ));
                }
                let mask = match mask_tag {
                    0 => {
                        if win_size != 0 {
                            return Err(XlaError::Wire("non-zero window_size for Full mask".into()));
                        }
                        AttentionMask::Full
                    }
                    1 => {
                        if win_size != 0 {
                            return Err(XlaError::Wire("non-zero window_size for Causal mask".into()));
                        }
                        AttentionMask::Causal
                    }
                    2 => {
                        if win_size == 0 {
                            return Err(XlaError::Wire("SlidingWindow requires window_size >= 1".into()));
                        }
                        AttentionMask::SlidingWindow { window_size: win_size }
                    }
                    v => return Err(XlaError::Wire(format!("unknown AttentionMask tag {v}"))),
                };
                let softcap = (flags & (1 << 3)) != 0;
                let softcap_val_bits = if softcap {
                    let bits = cur.read_u32()?;
                    let sc = f32::from_bits(bits);
                    if !sc.is_finite() || sc <= 0.0 || !(sc * std::f32::consts::LOG2_E).is_finite()
                    {
                        return Err(XlaError::Wire(
                            "Attention softcap_val must be strictly positive finite f32".into(),
                        ));
                    }
                    Some(bits)
                } else {
                    None
                };
                Self::Attention {
                    target_sm,
                    direction,
                    dtype,
                    block_q,
                    block_kv,
                    head_dim,
                    stages,
                    cluster_ctas,
                    allow_nonportable_cluster: (flags & 1) != 0,
                    uses_cta_group_2: (flags & (1 << 1)) != 0,
                    uses_pdl: (flags & (1 << 2)) != 0,
                    mask,
                    softcap,
                    gqa_ratio,
                    swizzle,
                    scale_log2e_bits,
                    softcap_val_bits,
                }
            }
            3 => {
                let stage = match cur.read_u8()? {
                    0 => RecurrenceStage::IntraChunkSolve,
                    1 => RecurrenceStage::InterChunkState,
                    2 => RecurrenceStage::ChunkOutput,
                    v => return Err(XlaError::Wire(format!("unknown RecurrenceStage {v}"))),
                };
                let decay = match cur.read_u8()? {
                    0 => DecayKind::None,
                    1 => DecayKind::PerHead,
                    2 => DecayKind::PerKeyDim,
                    v => return Err(XlaError::Wire(format!("unknown DecayKind {v}"))),
                };
                let dtype = mma_dtype_from_u8(cur.read_u8()?)?;
                let swizzle = swizzle_from_u8(cur.read_u8()?)?;
                let flags = cur.read_u8()?;
                if (flags >> 2) != 0 {
                    return Err(XlaError::Wire(format!("unknown Recurrence flags {flags:#x}")));
                }
                let chunk_size = cur.read_u32()?;
                let key_dim = cur.read_u32()?;
                let value_block = cur.read_u32()?;
                let stages = cur.read_u32()?;
                Self::Recurrence {
                    target_sm,
                    stage,
                    decay,
                    delta_rule: (flags & 1) != 0,
                    dtype,
                    chunk_size,
                    key_dim,
                    value_block,
                    stages,
                    uses_pdl: (flags & (1 << 1)) != 0,
                    swizzle,
                }
            }
            v => return Err(XlaError::Wire(format!("unknown Stage4FamilyPlan tag {v}"))),
        };
        cur.finish()?;
        Ok(plan)
    }
}

fn build_family_plan(
    req: &RegionPlanRequest,
    target_sm: TargetSm,
) -> Result<Result<Stage4FamilyPlan, String>, XlaError> {
    let mut attrs = AttrMap::build(&req.composite_name, &req.attrs)?;
    let uses_pdl = attrs.take_bool("uses_pdl", false)?;
    let plan = match req.composite_name.as_str() {
        COMPOSITE_REDUCTION => {
            let Some(io_dtype) = req.operands.first().and_then(|t| wire_dtype_to_io_dtype(t.dtype))
            else {
                return Ok(Err("unsupported operand 0 dtype for rime.reduction".into()));
            };
            let kind = match attrs.take_req_str("kind")? {
                "rmsnorm" => ReductionKind::RmsNorm,
                "layernorm" => ReductionKind::LayerNorm,
                "softmax" | "row_softmax" => ReductionKind::RowSoftmax,
                "rowsum" | "row_sum" => ReductionKind::RowSum,
                "rowmax" | "row_max" => ReductionKind::RowMax,
                other => return Ok(Err(format!("unsupported reduction kind {other:?}"))),
            };
            let epilogue = match attrs.take_str("epilogue")? {
                None | Some("plain") => ReductionEpilogue::Plain,
                Some("silu_gate") => ReductionEpilogue::SiluGate,
                Some("fp8_e4m3") | Some("row_quantize_fp8_e4m3") => {
                    ReductionEpilogue::RowQuantizeFp8E4M3
                }
                Some(other) => return Ok(Err(format!("unsupported reduction epilogue {other:?}"))),
            };
            let default_weight = matches!(kind, ReductionKind::RmsNorm | ReductionKind::LayerNorm);
            let has_weight = attrs.take_bool("has_weight", default_weight)?;
            let has_bias = attrs.take_bool("has_bias", false)?;
            let has_residual = attrs.take_bool("has_residual", false)?;
            let accurate = attrs.take_bool("accurate", false)?;
            let threads_per_block = attrs.take_u32("threads_per_block", 256)?;
            let explicit_hint = attrs.take_u32("row_width_hint", 0)?;
            let row_width_hint = if explicit_hint > 0 {
                explicit_hint
            } else {
                req.operands
                    .first()
                    .and_then(|t| t.dims.last().copied())
                    .map(|c| c.min(u64::from(u32::MAX)) as u32)
                    .unwrap_or(0)
            };
            let param_f32 = match kind {
                ReductionKind::RmsNorm | ReductionKind::LayerNorm => attrs.take_req_f32("eps")?,
                ReductionKind::RowSoftmax => attrs.take_req_f32("scale")?,
                ReductionKind::RowSum | ReductionKind::RowMax => 0.0f32,
            };
            let param_f32_bits = param_f32.to_bits();
            validate_reduction_param_bits(kind, param_f32_bits).map_err(|detail| {
                XlaError::InvalidContract {
                    composite: req.composite_name.clone(),
                    detail,
                }
            })?;
            Stage4FamilyPlan::Reduction {
                target_sm,
                kind,
                io_dtype,
                epilogue,
                has_weight,
                has_bias,
                has_residual,
                accurate,
                uses_pdl,
                threads_per_block,
                row_width_hint,
                param_f32_bits,
            }
        }
        COMPOSITE_ATTENTION => {
            let Some(dtype) = req.operands.first().and_then(|t| wire_dtype_to_mma_dtype(t.dtype))
            else {
                return Ok(Err("unsupported operand 0 dtype for rime.attention".into()));
            };
            let direction = match attrs.take_req_str("direction")? {
                "forward" | "fwd" => AttentionDirection::Forward,
                "backward" | "bwd" => AttentionDirection::BackwardDkvDq,
                other => return Ok(Err(format!("unsupported attention direction {other:?}"))),
            };
            let mask_name = attrs.take_req_str("mask")?;
            let window_size = if mask_name == "sliding_window" {
                let w = attrs.take_req_u32("window_size")?;
                if w == 0 {
                    return Err(XlaError::InvalidContract {
                        composite: req.composite_name.clone(),
                        detail: "sliding_window mask requires window_size >= 1".into(),
                    });
                }
                w
            } else {
                0
            };
            let mask = match AttentionMask::from_str_name(mask_name, window_size) {
                Ok(m) => m,
                Err(reason) => return Ok(Err(reason)),
            };
            let block_q = attrs.take_req_u32("block_q")?;
            let block_kv = attrs.take_req_u32("block_kv")?;
            let head_dim = attrs.take_req_u32("head_dim")?;
            let stages = attrs.take_u32("stages", 2)?;
            let cluster_ctas = attrs.take_u32("cluster_ctas", 1)?;
            if matches!(direction, AttentionDirection::BackwardDkvDq) && cluster_ctas > 1 {
                return Ok(Err("Attention backward does not support cluster_ctas > 1".into()));
            }
            let allow_nonportable_cluster = attrs.take_bool("allow_nonportable_cluster", false)?;
            let uses_cta_group_2 = attrs.take_bool("uses_cta_group_2", false)?;
            let softcap = attrs.take_bool("softcap", false)?;
            let gqa_ratio = attrs.take_u32("gqa_ratio", 1)?;
            let swizzle = match attrs.take_str("swizzle")? {
                None => SwizzleMode::B128,
                Some(s) => match parse_swizzle_str(s) {
                    Ok(sw) => sw,
                    Err(msg) => return Ok(Err(msg)),
                },
            };
            let scale_natural = attrs.take_req_f64("scale")?;
            let scale_log2e = (scale_natural * std::f64::consts::LOG2_E) as f32;
            if !scale_log2e.is_finite() {
                return Err(XlaError::InvalidContract {
                    composite: req.composite_name.clone(),
                    detail: "attention scale * log2(e) overflows f32".into(),
                });
            }
            let softcap_val_bits = if softcap {
                let sc = attrs.take_req_f32("softcap_val")?;
                if sc <= 0.0 || !(sc * std::f32::consts::LOG2_E).is_finite() {
                    return Err(XlaError::InvalidContract {
                        composite: req.composite_name.clone(),
                        detail: "attention softcap_val must be strictly positive finite f32".into(),
                    });
                }
                Some(sc.to_bits())
            } else {
                None
            };
            Stage4FamilyPlan::Attention {
                target_sm,
                direction,
                dtype,
                block_q,
                block_kv,
                head_dim,
                stages,
                cluster_ctas,
                allow_nonportable_cluster,
                uses_cta_group_2,
                uses_pdl,
                mask,
                softcap,
                gqa_ratio,
                swizzle,
                scale_log2e_bits: scale_log2e.to_bits(),
                softcap_val_bits,
            }
        }
        COMPOSITE_RECURRENCE => {
            let Some(dtype) = req.operands.first().and_then(|t| wire_dtype_to_mma_dtype(t.dtype))
            else {
                return Ok(Err("unsupported operand 0 dtype for rime.recurrence".into()));
            };
            let stage = match attrs.take_req_str("stage")? {
                "intra_chunk_solve" => RecurrenceStage::IntraChunkSolve,
                "inter_chunk_state" => RecurrenceStage::InterChunkState,
                "chunk_output" => RecurrenceStage::ChunkOutput,
                other => return Ok(Err(format!("unsupported recurrence stage {other:?}"))),
            };
            let decay = match attrs.take_req_str("decay")? {
                "none" => DecayKind::None,
                "per_head" => DecayKind::PerHead,
                "per_key_dim" => DecayKind::PerKeyDim,
                other => return Ok(Err(format!("unsupported recurrence decay {other:?}"))),
            };
            let delta_rule = attrs.take_req_bool("delta_rule")?;
            let chunk_size = attrs.take_req_u32("chunk_size")?;
            let key_dim = attrs.take_req_u32("key_dim")?;
            let value_block = attrs.take_req_u32("value_block")?;
            let stages = attrs.take_u32("stages", 2)?;
            let swizzle = match attrs.take_str("swizzle")? {
                None => SwizzleMode::B128,
                Some(s) => match parse_swizzle_str(s) {
                    Ok(sw) => sw,
                    Err(msg) => return Ok(Err(msg)),
                },
            };
            Stage4FamilyPlan::Recurrence {
                target_sm,
                stage,
                decay,
                delta_rule,
                dtype,
                chunk_size,
                key_dim,
                value_block,
                stages,
                uses_pdl,
                swizzle,
            }
        }
        other => return Ok(Err(format!("unsupported Stage 4 family composite {other:?}"))),
    };
    if let Err(reason) = attrs.ensure_empty() {
        return Ok(Err(reason));
    }
    Ok(Ok(plan))
}

/// Plans one Stage 4 `reduction` / `attention` / `recurrence` `stablehlo.composite` request.
pub fn plan_stage4_family_composite(req: &RegionPlanRequest) -> Result<PlanOutcome, XlaError> {
    if crate::stage4_attention::is_stage4_attention_composite(&req.composite_name) {
        return crate::stage4_attention::plan_stage4_attention_composite(req);
    }
    if req.composite_version != 1 {
        return Ok(PlanOutcome::Declined(format!(
            "unsupported {} version {}",
            req.composite_name, req.composite_version
        )));
    }
    if req.has_inplace_accumulator {
        return Ok(PlanOutcome::Declined(
            "Stage 4 family composites declare their own alias contracts without external accumulator".into(),
        ));
    }
    let Some(target_sm) = req.target.to_target_sm() else {
        return Ok(PlanOutcome::Declined(format!(
            "unsupported target sm_{}.{} ({:?})",
            req.target.sm_major, req.target.sm_minor, req.target.arch_suffix
        )));
    };
    if !driver_ptx_supports_target(
        target_sm,
        req.target.driver_ptx_major,
        req.target.driver_ptx_minor,
    ) {
        let (min_maj, min_min) = target_sm.min_ptx_isa().unwrap_or((0, 0));
        return Ok(PlanOutcome::Declined(format!(
            "driver PTX ISA {}.{} is older than required {}.{} for {target_sm}",
            req.target.driver_ptx_major, req.target.driver_ptx_minor, min_maj, min_min
        )));
    }

    let plan = match build_family_plan(req, target_sm)? {
        Ok(p) => p,
        Err(reason) => return Ok(PlanOutcome::Declined(reason)),
    };
    let backend_config = plan.encode();
    let emitted = match plan.emit_kernel(&backend_config) {
        Ok(e) => e,
        Err(reason) => {
            return Ok(PlanOutcome::Declined(format!(
                "Stage 4 family emission declined for {}: {reason}",
                req.composite_name
            )));
        }
    };
    let smem_limit = req.target.smem_per_block_optin;
    if smem_limit > 0 && emitted.formal_abi.smem_bytes > smem_limit {
        return Ok(PlanOutcome::Declined(format!(
            "Stage 4 {} SMEM {} B exceeds target smem_per_block_optin {} B",
            req.composite_name, emitted.formal_abi.smem_bytes, smem_limit
        )));
    }
    let (ptx_maj, ptx_min) = emitted.ptx_version;
    if !driver_ptx_supports_version(
        req.target.driver_ptx_major,
        req.target.driver_ptx_minor,
        ptx_maj,
        ptx_min,
    ) {
        return Ok(PlanOutcome::Declined(format!(
            "driver PTX ISA {}.{} is older than emitted module .version {}.{} for {target_sm}",
            req.target.driver_ptx_major, req.target.driver_ptx_minor, ptx_maj, ptx_min
        )));
    }

    let output_aliases = plan.required_output_aliases();
    let scalar_f32_bits = plan.scalar_f32_bits();
    if let Err(err) = evaluate_formal_abi_launch(
        &emitted.formal_abi,
        target_sm,
        &req.operands,
        &req.results,
        &output_aliases,
        &scalar_f32_bits,
        false,
        plan.composite_name(),
    ) {
        return Ok(PlanOutcome::Declined(format!(
            "Stage 4 {} ABI/TMA contract declined: {err}",
            req.composite_name
        )));
    }

    let operand_layouts = req
        .operands
        .iter()
        .map(|t| row_major_layout(t.dims.len()))
        .collect::<Vec<_>>();
    let result_layouts = req
        .results
        .iter()
        .map(|t| row_major_layout(t.dims.len()))
        .collect::<Vec<_>>();
    let mut dw = DigestWriter::new(b"rime.xla.plan.stage4_families.v1");
    dw.write_u16(target_sm.as_u16());
    dw.write_str(RIME_XLA_CUSTOM_CALL_TARGET);
    dw.write_bytes(&backend_config);
    for l in &operand_layouts {
        dw.write_u32(l.len() as u32);
        for &ax in l {
            dw.write_u32(ax);
        }
    }
    for l in &result_layouts {
        dw.write_u32(l.len() as u32);
        for &ax in l {
            dw.write_u32(ax);
        }
    }
    for a in &output_aliases {
        dw.write_u32(a.result_index);
        dw.write_u32(a.operand_index);
    }
    Ok(PlanOutcome::Accepted(RegionPlanResponse {
        plan_digest: dw.finalize().0,
        custom_call_target: RIME_XLA_CUSTOM_CALL_TARGET.into(),
        operand_layouts,
        result_layouts,
        output_aliases,
        backend_config,
    }))
}

/// Compiles a planned Stage 4 `reduction` / `attention` / `recurrence` `"__rime$kernel"` custom call
/// after XLA `LayoutAssignment` and `BufferAssignment`.
pub fn compile_stage4_family_kernel(
    req: &CompileKernelRequest,
) -> Result<CompileKernelResponse, XlaError> {
    let target_sm = req.target.to_target_sm().ok_or_else(|| {
        XlaError::Verification(format!(
            "unsupported CUDA target sm_{}.{} ({:?})",
            req.target.sm_major, req.target.sm_minor, req.target.arch_suffix
        ))
    })?;
    let plan = Stage4FamilyPlan::decode(&req.backend_config)?;
    if plan.target_sm() != target_sm {
        return Err(XlaError::Verification(format!(
            "Stage 4 {} plan target {} != compile request target {target_sm}",
            plan.composite_name(),
            plan.target_sm()
        )));
    }
    if req.ptxas_path.is_none()
        && !driver_ptx_supports_target(
            target_sm,
            req.target.driver_ptx_major,
            req.target.driver_ptx_minor,
        )
    {
        let (min_maj, min_min) = target_sm.min_ptx_isa().unwrap_or((0, 0));
        return Err(XlaError::Verification(format!(
            "driver PTX ISA {}.{} is older than required {}.{} for {target_sm}",
            req.target.driver_ptx_major, req.target.driver_ptx_minor, min_maj, min_min
        )));
    }
    let emitted = plan.emit_kernel(&req.backend_config).map_err(|reason| {
        XlaError::Verification(format!(
            "Stage 4 {} PTX emission failed: {reason}",
            plan.composite_name()
        ))
    })?;
    let smem_limit = req.target.smem_per_block_optin;
    if smem_limit > 0 && emitted.formal_abi.smem_bytes > smem_limit {
        return Err(XlaError::Verification(format!(
            "Stage 4 {} SMEM {} B exceeds target smem_per_block_optin {} B",
            plan.composite_name(),
            emitted.formal_abi.smem_bytes,
            smem_limit
        )));
    }
    let (ptx_maj, ptx_min) = emitted.ptx_version;
    if req.ptxas_path.is_none()
        && !driver_ptx_supports_version(
            req.target.driver_ptx_major,
            req.target.driver_ptx_minor,
            ptx_maj,
            ptx_min,
        )
    {
        return Err(XlaError::Verification(format!(
            "driver PTX ISA {}.{} is older than emitted module .version {}.{} for {target_sm}",
            req.target.driver_ptx_major, req.target.driver_ptx_minor, ptx_maj, ptx_min
        )));
    }

    let scalar_f32_bits = plan.scalar_f32_bits();
    let evaluated = evaluate_formal_abi_launch(
        &emitted.formal_abi,
        target_sm,
        &req.operands,
        &req.results,
        &req.output_aliases,
        &scalar_f32_bits,
        true,
        plan.composite_name(),
    )?;
    let (grid_dims, arg_bindings, tma_descriptors) = (
        evaluated.grid_dims,
        evaluated.arg_bindings,
        evaluated.tma_descriptors,
    );

    let (payload, metrics) =
        assemble_or_wrap_ptx(emitted.ptx_text, target_sm, &emitted.entry_symbol, req)?;
    let block_dims = emitted.formal_abi.required_block;
    let raw_cluster = emitted.formal_abi.required_cluster;
    let cluster_dims = if raw_cluster == [1, 1, 1] {
        [0, 0, 0]
    } else {
        raw_cluster
    };
    let shared_memory_bytes = emitted.formal_abi.smem_bytes;
    let zeroed_output_indices = Vec::new();
    let use_pdl = plan.uses_pdl();
    let kernel_digest = compute_kernel_digest(
        target_sm,
        &emitted.entry_symbol,
        &payload,
        grid_dims,
        block_dims,
        cluster_dims,
        shared_memory_bytes,
        &arg_bindings,
        &tma_descriptors,
        &zeroed_output_indices,
        use_pdl,
    );
    Ok(CompileKernelResponse {
        kernel_digest,
        entry_symbol: emitted.entry_symbol,
        payload,
        grid_dims,
        block_dims,
        cluster_dims,
        shared_memory_bytes,
        arg_bindings,
        tma_descriptors,
        zeroed_output_indices,
        use_pdl,
        metrics,
    })
}

// Pure-safe (`#![forbid(unsafe_code)]`) PTX emission unit tests run in `cargo test --workspace`;
// skip under Miri so `rime-xla` Miri UB checks focus on the `c_api`/`wire` boundary within CI budget.
#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::compile::compile_kernel;
    use crate::plan::plan_region;
    use crate::wire::{ArchSuffix, AttrValue, CompiledKernelPayload, DeviceTarget, Dtype, KernelArgBinding, TensorDesc};

    fn target(sm_major: u16, sm_minor: u16, accel: bool, smem: u32, ptx_min: u16) -> DeviceTarget {
        DeviceTarget {
            sm_major,
            sm_minor,
            arch_suffix: if accel {
                ArchSuffix::Accelerated
            } else {
                ArchSuffix::Base
            },
            sm_count: 132,
            clock_mhz: 1980,
            smem_per_block_optin: smem,
            l2_bytes: 64 * 1024 * 1024,
            driver_ptx_major: 8,
            driver_ptx_minor: ptx_min,
        }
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

    #[test]
    fn stage4_reduction_softmax_sum_max_roundtrip() {
        let h100 = target(9, 0, true, 232_448, 8);
        let scale: f32 = 0.125;
        let sm_req = RegionPlanRequest {
            composite_name: COMPOSITE_REDUCTION.into(),
            composite_version: 1,
            target: h100,
            operands: vec![tensor(Dtype::Bf16, &[32, 1024], false)],
            results: vec![tensor(Dtype::Bf16, &[32, 1024], false)],
            attrs: vec![
                ("kind".into(), AttrValue::Str("softmax".into())),
                ("scale".into(), AttrValue::F64(f64::from(scale))),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(plan) = plan_region(&sm_req).unwrap() else {
            panic!("expected softmax accepted");
        };
        let compiled = compile_kernel(&CompileKernelRequest {
            backend_config: plan.backend_config,
            target: h100,
            operands: vec![tensor(Dtype::Bf16, &[32, 1024], true)],
            results: vec![tensor(Dtype::Bf16, &[32, 1024], true)],
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .unwrap();
        assert!(compiled.tma_descriptors.is_empty());
        assert_eq!(compiled.arg_bindings.len(), 5);
        assert_eq!(compiled.arg_bindings[2], KernelArgBinding::ScalarU32(32));
        assert_eq!(compiled.arg_bindings[3], KernelArgBinding::ScalarU32(1024));
        assert_eq!(
            compiled.arg_bindings[4],
            KernelArgBinding::ScalarF32Bits(scale.to_bits())
        );

        // RowSum -> rank-1 output [rows].
        let sum_req = RegionPlanRequest {
            composite_name: COMPOSITE_REDUCTION.into(),
            composite_version: 1,
            target: h100,
            operands: vec![tensor(Dtype::F32, &[16, 256], false)],
            results: vec![tensor(Dtype::F32, &[16], false)],
            attrs: vec![("kind".into(), AttrValue::Str("rowsum".into()))],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(sum_plan) = plan_region(&sum_req).unwrap() else {
            panic!("expected rowsum accepted");
        };
        let sum_compiled = compile_kernel(&CompileKernelRequest {
            backend_config: sum_plan.backend_config.clone(),
            target: h100,
            operands: vec![tensor(Dtype::F32, &[16, 256], true)],
            results: vec![tensor(Dtype::F32, &[16], true)],
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .unwrap();
        assert_eq!(sum_compiled.grid_dims, [16, 1, 1]);

        // Tampered non-zero scalar on RowSum plan is rejected on decode/compile.
        let mut bad_sum_plan = sum_plan.backend_config;
        let slen = bad_sum_plan.len();
        bad_sum_plan[slen - 4..].copy_from_slice(&(1.0f32).to_bits().to_le_bytes());
        assert!(compile_kernel(&CompileKernelRequest {
            backend_config: bad_sum_plan,
            target: h100,
            operands: vec![tensor(Dtype::F32, &[16, 256], true)],
            results: vec![tensor(Dtype::F32, &[16], true)],
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .is_err());

        // RmsNorm with explicit eps + weight + FP8 row-quantize epilogue on H100.
        let rms_req = RegionPlanRequest {
            composite_name: COMPOSITE_REDUCTION.into(),
            composite_version: 1,
            target: h100,
            operands: vec![
                tensor(Dtype::Bf16, &[16, 256], false),
                tensor(Dtype::Bf16, &[256], false),
            ],
            results: vec![
                tensor(Dtype::F8E4M3Fn, &[16, 256], false),
                tensor(Dtype::F32, &[16], false),
            ],
            attrs: vec![
                ("kind".into(), AttrValue::Str("rmsnorm".into())),
                ("epilogue".into(), AttrValue::Str("fp8_e4m3".into())),
                ("eps".into(), AttrValue::F64(1e-5)),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(rms_plan) = plan_region(&rms_req).unwrap() else {
            panic!("expected rmsnorm+fp8 accepted");
        };
        let rms_compiled = compile_kernel(&CompileKernelRequest {
            backend_config: rms_plan.backend_config.clone(),
            target: h100,
            operands: vec![
                tensor(Dtype::Bf16, &[16, 256], true),
                tensor(Dtype::Bf16, &[256], true),
            ],
            results: vec![
                tensor(Dtype::F8E4M3Fn, &[16, 256], true),
                tensor(Dtype::F32, &[16], true),
            ],
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .unwrap();
        assert_eq!(rms_compiled.block_dims, [256, 1, 1]);
        assert_eq!(
            rms_compiled.arg_bindings.last(),
            Some(&KernelArgBinding::ScalarF32Bits((1e-5f32).to_bits()))
        );

        // Tampered negative eps in RmsNorm plan is rejected by shared decoder validation.
        let mut neg_eps_plan = rms_plan.backend_config;
        let rlen = neg_eps_plan.len();
        neg_eps_plan[rlen - 4..].copy_from_slice(&(-1.0f32).to_bits().to_le_bytes());
        assert!(compile_kernel(&CompileKernelRequest {
            backend_config: neg_eps_plan,
            target: h100,
            operands: vec![
                tensor(Dtype::Bf16, &[16, 256], true),
                tensor(Dtype::Bf16, &[256], true),
            ],
            results: vec![
                tensor(Dtype::F8E4M3Fn, &[16, 256], true),
                tensor(Dtype::F32, &[16], true),
            ],
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .is_err());

        // Missing required eps on rmsnorm fails InvalidContract.
        let mut missing_eps = rms_req;
        missing_eps.attrs.retain(|(k, _)| k != "eps");
        assert!(matches!(
            plan_region(&missing_eps),
            Err(XlaError::InvalidContract { .. })
        ));
    }

    #[test]
    fn stage4_attention_fwd_and_bwd_tma_hopper_blackwell_and_ampere() {
        let scale: f32 = 0.125;
        for (dev, expect_tma, block_q, block_kv) in [
            (target(9, 0, true, 232_448, 8), true, 64, 64),
            (target(10, 3, true, 232_448, 8), true, 128, 64),
            (target(8, 0, false, 166_912, 8), false, 64, 64),
        ] {
            let fwd_req = RegionPlanRequest {
                composite_name: COMPOSITE_ATTENTION.into(),
                composite_version: 1,
                target: dev,
                operands: vec![
                    tensor(Dtype::Bf16, &[4, 256, 64], false),
                    tensor(Dtype::Bf16, &[4, 256, 64], false),
                    tensor(Dtype::Bf16, &[4, 256, 64], false),
                ],
                results: vec![
                    tensor(Dtype::F32, &[4, 256, 64], false),
                    tensor(Dtype::F32, &[4, 256], false),
                ],
                attrs: vec![
                    ("direction".into(), AttrValue::Str("forward".into())),
                    ("mask".into(), AttrValue::Str("causal".into())),
                    ("block_q".into(), AttrValue::I64(i64::from(block_q))),
                    ("block_kv".into(), AttrValue::I64(i64::from(block_kv))),
                    ("head_dim".into(), AttrValue::I64(64)),
                    ("scale".into(), AttrValue::F64(f64::from(scale))),
                ],
                has_inplace_accumulator: false,
            };
            let PlanOutcome::Accepted(plan) = plan_region(&fwd_req).unwrap() else {
                panic!("expected attention fwd accepted on sm_{}.{}", dev.sm_major, dev.sm_minor);
            };
            assert!(plan.output_aliases.is_empty());
            let compiled = compile_kernel(&CompileKernelRequest {
                backend_config: plan.backend_config,
                target: dev,
                operands: vec![
                    tensor(Dtype::Bf16, &[4, 256, 64], true),
                    tensor(Dtype::Bf16, &[4, 256, 64], true),
                    tensor(Dtype::Bf16, &[4, 256, 64], true),
                ],
                results: vec![
                    tensor(Dtype::F32, &[4, 256, 64], true),
                    tensor(Dtype::F32, &[4, 256], true),
                ],
                output_aliases: Vec::new(),
                ptxas_path: None,
                scratch_dir: None,
            })
            .unwrap();
            assert!(matches!(compiled.payload, CompiledKernelPayload::Ptx(ref s) if !s.is_empty()));
            let expected_scale_log2e = (f64::from(scale) * std::f64::consts::LOG2_E) as f32;
            assert_eq!(
                compiled.arg_bindings.last(),
                Some(&KernelArgBinding::ScalarF32Bits(
                    expected_scale_log2e.to_bits()
                ))
            );
            if expect_tma {
                assert_eq!(compiled.tma_descriptors.len(), 3);
                for (i, td) in compiled.tma_descriptors.iter().enumerate() {
                    assert!(!td.is_result && td.buffer_index == i as u32);
                    assert_eq!(td.rank, 3);
                    assert_eq!(td.element_byte_width, 2);
                    assert_eq!(&td.global_dims[..3], &[64, 256, 4]);
                    assert_eq!(&td.global_strides[..2], &[128, 32_768]);
                }
            } else {
                assert!(compiled.tma_descriptors.is_empty());
            }
            // Wire roundtrip of CompileKernelResponse preserves TMA descriptors byte-exact.
            let wire = compiled.encode().unwrap();
            let decoded = CompileKernelResponse::decode(&wire).unwrap();
            assert_eq!(decoded, compiled);
        }

        // Backward attention on Hopper sm_90a: 4 TMA inputs (Q, K, V, dO) + required alias (ret 0 -> op 6).
        let h100 = target(9, 0, true, 232_448, 8);
        let bwd_ops = |laid: bool| {
            vec![
                tensor(Dtype::Bf16, &[4, 256, 64], laid),
                tensor(Dtype::Bf16, &[4, 256, 64], laid),
                tensor(Dtype::Bf16, &[4, 256, 64], laid),
                tensor(Dtype::Bf16, &[4, 256, 64], laid),
                tensor(Dtype::F32, &[4, 256], laid),
                tensor(Dtype::F32, &[4, 256], laid),
                tensor(Dtype::F32, &[4, 256, 64], laid),
            ]
        };
        let bwd_rets = |laid: bool| {
            vec![
                tensor(Dtype::F32, &[4, 256, 64], laid),
                tensor(Dtype::F32, &[4, 256, 64], laid),
                tensor(Dtype::F32, &[4, 256, 64], laid),
            ]
        };
        let bwd_req = RegionPlanRequest {
            composite_name: COMPOSITE_ATTENTION.into(),
            composite_version: 1,
            target: h100,
            operands: bwd_ops(false),
            results: bwd_rets(false),
            attrs: vec![
                ("direction".into(), AttrValue::Str("backward".into())),
                ("mask".into(), AttrValue::Str("causal".into())),
                ("block_q".into(), AttrValue::I64(64)),
                ("block_kv".into(), AttrValue::I64(64)),
                ("head_dim".into(), AttrValue::I64(64)),
                ("scale".into(), AttrValue::F64(f64::from(scale))),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(bwd_plan) = plan_region(&bwd_req).unwrap() else {
            panic!("expected attention bwd accepted on Hopper");
        };
        assert_eq!(
            bwd_plan.output_aliases,
            vec![OutputAlias {
                result_index: 0,
                operand_index: 6,
            }]
        );
        let bwd_compiled = compile_kernel(&CompileKernelRequest {
            backend_config: bwd_plan.backend_config.clone(),
            target: h100,
            operands: bwd_ops(true),
            results: bwd_rets(true),
            output_aliases: bwd_plan.output_aliases,
            ptxas_path: None,
            scratch_dir: None,
        })
        .unwrap();
        assert_eq!(bwd_compiled.tma_descriptors.len(), 4);
        // Omitting the required dQ alias at compile time must be rejected.
        assert!(compile_kernel(&CompileKernelRequest {
            backend_config: bwd_plan.backend_config,
            target: h100,
            operands: bwd_ops(true),
            results: bwd_rets(true),
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .is_err());

        // Backward attention with cluster_ctas > 1 is declined consistently instead of dropping cluster.
        let mut clustered_bwd = bwd_req;
        clustered_bwd
            .attrs
            .push(("cluster_ctas".into(), AttrValue::I64(2)));
        assert!(matches!(
            plan_region(&clustered_bwd),
            Ok(PlanOutcome::Declined(_))
        ));
    }

    #[test]
    fn stage4_recurrence_three_stages_tma_and_contract_rejections() {
        let b300 = target(10, 3, true, 232_448, 8);
        let a100 = target(8, 0, false, 166_912, 8);
        for (stage_name, v_dims, out_dims) in [
            ("intra_chunk_solve", vec![4, 256, 64], vec![4, 4, 64, 64]),
            ("inter_chunk_state", vec![4, 256, 64], vec![4, 4, 64, 64]),
            ("chunk_output", vec![4, 256, 64], vec![4, 4, 64, 64]),
        ] {
            for (dev, expect_tma) in [(b300, true), (a100, false)] {
                let ops = |laid: bool| {
                    vec![
                        tensor(Dtype::Bf16, &[4, 256, 64], laid),
                        tensor(Dtype::Bf16, &v_dims, laid),
                        tensor(Dtype::F32, &[4, 4, 64, 64], laid),
                        tensor(Dtype::F32, &[4, 4, 64], laid),
                    ]
                };
                let req = RegionPlanRequest {
                    composite_name: COMPOSITE_RECURRENCE.into(),
                    composite_version: 1,
                    target: dev,
                    operands: ops(false),
                    results: vec![tensor(Dtype::F32, &out_dims, false)],
                    attrs: vec![
                        ("stage".into(), AttrValue::Str(stage_name.into())),
                        ("decay".into(), AttrValue::Str("per_key_dim".into())),
                        ("delta_rule".into(), AttrValue::Bool(true)),
                        ("chunk_size".into(), AttrValue::I64(64)),
                        ("key_dim".into(), AttrValue::I64(64)),
                        ("value_block".into(), AttrValue::I64(64)),
                    ],
                    has_inplace_accumulator: false,
                };
                let PlanOutcome::Accepted(plan) = plan_region(&req).unwrap() else {
                    panic!(
                        "expected recurrence {stage_name} accepted on sm_{}.{}",
                        dev.sm_major, dev.sm_minor
                    );
                };
                let compiled = compile_kernel(&CompileKernelRequest {
                    backend_config: plan.backend_config,
                    target: dev,
                    operands: ops(true),
                    results: vec![tensor(Dtype::F32, &out_dims, true)],
                    output_aliases: Vec::new(),
                    ptxas_path: None,
                    scratch_dir: None,
                })
                .unwrap();
                assert_eq!(compiled.tma_descriptors.len(), if expect_tma { 2 } else { 0 });
                assert!(compiled
                    .arg_bindings
                    .contains(&KernelArgBinding::ScalarU32(4)));
                let wire = compiled.encode().unwrap();
                assert_eq!(CompileKernelResponse::decode(&wire).unwrap(), compiled);
            }
        }

        // Missing required semantic attr (`scale`) fails with InvalidContract.
        let missing_scale = RegionPlanRequest {
            composite_name: COMPOSITE_ATTENTION.into(),
            composite_version: 1,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[4, 256, 64], false),
                tensor(Dtype::Bf16, &[4, 256, 64], false),
                tensor(Dtype::Bf16, &[4, 256, 64], false),
            ],
            results: vec![
                tensor(Dtype::F32, &[4, 256, 64], false),
                tensor(Dtype::F32, &[4, 256], false),
            ],
            attrs: vec![
                ("direction".into(), AttrValue::Str("forward".into())),
                ("mask".into(), AttrValue::Str("causal".into())),
                ("block_q".into(), AttrValue::I64(128)),
                ("block_kv".into(), AttrValue::I64(64)),
                ("head_dim".into(), AttrValue::I64(64)),
            ],
            has_inplace_accumulator: false,
        };
        assert!(matches!(
            plan_region(&missing_scale),
            Err(XlaError::InvalidContract { .. })
        ));

        // Tight SMEM limit declines attention cleanly at plan time.
        let tight_b300 = target(10, 3, true, 1024, 8);
        let mut tight_req = missing_scale;
        tight_req.target = tight_b300;
        tight_req
            .attrs
            .push(("scale".into(), AttrValue::F64(0.125)));
        assert!(matches!(
            plan_region(&tight_req),
            Ok(PlanOutcome::Declined(_))
        ));
    }
}
