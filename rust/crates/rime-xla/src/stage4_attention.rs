//! Stage 5.2 in-process XLA:GPU bridge for Stage 4 FlashDecoding (`rime.attention_decode_split_kv`,
//! `rime.attention_decode_merge`) and QSA / sink / packed-doc / MLA asymmetric-dim attention
//! (`rime.qsa_attention_fwd`, `rime.qsa_attention_bwd`), `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use rime_canon::framing::DigestWriter;
use rime_facts::TargetSm;
use rime_ptx::codegen::attention::{
    AttentionHardwareFacts, AttentionMask, AttentionPlanRequest, AttentionScheduleKind,
    FlashDecodeSpec, QsaAttentionSpec, emit_flash_decode_merge_ptx_with_facts,
    emit_flash_decode_split_kv_ptx_with_facts, emit_qsa_attention_bwd_ptx_with_facts,
    emit_qsa_attention_fwd_ptx_with_facts,
};
use rime_ptx::codegen::ir::GeneratedKernel;
use rime_ptx::codegen::reduction::ReductionIoDType;

use crate::compile::{assemble_or_wrap_ptx, compute_kernel_digest};
use crate::plan::{PlanOutcome, driver_ptx_supports_target};
use crate::stage4_bridge::{
    AttrMap, PlanCursor, driver_ptx_supports_version, evaluate_formal_abi_launch, io_dtype_from_u8,
    io_dtype_to_u8, row_major_layout, wire_dtype_to_io_dtype,
};
use crate::wire::{
    CompileKernelRequest, CompileKernelResponse, OutputAlias, RegionPlanRequest,
    RegionPlanResponse,
};
use crate::{RIME_XLA_ABI_VERSION, RIME_XLA_CUSTOM_CALL_TARGET, XlaError};

/// Binary magic header for encoded Stage 4 FlashDecoding / QSA attention kernel plans (`"RXA4"`).
pub const MAGIC_STAGE4_ATTENTION_PLAN: &[u8; 4] = b"RXA4";

pub const COMPOSITE_ATTENTION_DECODE_SPLIT_KV: &str = "rime.attention_decode_split_kv";
pub const COMPOSITE_ATTENTION_DECODE_MERGE: &str = "rime.attention_decode_merge";
pub const COMPOSITE_QSA_ATTENTION_FWD: &str = "rime.qsa_attention_fwd";
pub const COMPOSITE_QSA_ATTENTION_BWD: &str = "rime.qsa_attention_bwd";

/// Returns whether `composite_name` belongs to the Stage 4 FlashDecoding / QSA attention family.
pub fn is_stage4_attention_composite(composite_name: &str) -> bool {
    matches!(
        composite_name,
        COMPOSITE_ATTENTION_DECODE_SPLIT_KV
            | COMPOSITE_ATTENTION_DECODE_MERGE
            | COMPOSITE_QSA_ATTENTION_FWD
            | COMPOSITE_QSA_ATTENTION_BWD
    )
}

fn kind_to_u8(kind: AttentionScheduleKind) -> Result<u8, XlaError> {
    match kind {
        AttentionScheduleKind::DecodeSplitKv => Ok(0),
        AttentionScheduleKind::DecodeMerge => Ok(1),
        AttentionScheduleKind::QsaForward => Ok(2),
        AttentionScheduleKind::QsaBackward => Ok(3),
        other => Err(XlaError::Wire(format!(
            "unsupported Stage4AttentionPlan kind {other:?}"
        ))),
    }
}

fn kind_from_u8(tag: u8) -> Result<AttentionScheduleKind, XlaError> {
    match tag {
        0 => Ok(AttentionScheduleKind::DecodeSplitKv),
        1 => Ok(AttentionScheduleKind::DecodeMerge),
        2 => Ok(AttentionScheduleKind::QsaForward),
        3 => Ok(AttentionScheduleKind::QsaBackward),
        other => Err(XlaError::Wire(format!(
            "unknown Stage4AttentionPlan kind tag {other}"
        ))),
    }
}

fn mask_to_wire(mask: AttentionMask) -> (u8, u32) {
    match mask {
        AttentionMask::Full => (0, 0),
        AttentionMask::Causal => (1, 0),
        AttentionMask::SlidingWindow { window_size } => (2, window_size),
    }
}

fn mask_from_wire(tag: u8, window_size: u32) -> Result<AttentionMask, XlaError> {
    match tag {
        0 if window_size == 0 => Ok(AttentionMask::Full),
        1 if window_size == 0 => Ok(AttentionMask::Causal),
        2 if window_size > 0 => Ok(AttentionMask::SlidingWindow { window_size }),
        0 | 1 => Err(XlaError::Wire(
            "non-sliding AttentionMask must encode window_size=0".into(),
        )),
        2 => Err(XlaError::Wire(
            "sliding_window AttentionMask requires window_size > 0".into(),
        )),
        other => Err(XlaError::Wire(format!("unknown AttentionMask tag {other}"))),
    }
}

fn dim_to_u32(val: u64, label: &str) -> Result<u32, String> {
    if val == 0 {
        return Err(format!("{label} must be positive"));
    }
    u32::try_from(val).map_err(|_| format!("{label}={val} exceeds u32::MAX"))
}

fn validate_plan_scalars(
    kind: AttentionScheduleKind,
    softcap: bool,
    scale_log2e_bits: u32,
    softcap_val_bits: u32,
) -> Result<(), String> {
    match kind {
        AttentionScheduleKind::DecodeMerge => {
            if scale_log2e_bits != 0 || softcap_val_bits != 0 {
                return Err("DecodeMerge requires zero scalar float slots".into());
            }
            Ok(())
        }
        AttentionScheduleKind::DecodeSplitKv
        | AttentionScheduleKind::QsaForward
        | AttentionScheduleKind::QsaBackward => {
            let scale = f32::from_bits(scale_log2e_bits);
            if !scale.is_finite() || scale <= 0.0 {
                return Err("attention scale_log2e must be finite and strictly positive".into());
            }
            if softcap {
                let cap = f32::from_bits(softcap_val_bits);
                if !cap.is_finite() || cap <= 0.0 {
                    return Err("attention softcap_val must be finite and strictly positive".into());
                }
            } else if softcap_val_bits != 0 {
                return Err("softcap=false requires zero softcap_val_bits".into());
            }
            Ok(())
        }
        other => Err(format!("unsupported Stage4AttentionPlan kind {other:?}")),
    }
}

fn effective_attention_facts(
    target_sm: TargetSm,
    max_smem_bytes: u32,
    sm_count: u32,
) -> Result<AttentionHardwareFacts, String> {
    let mut facts = AttentionHardwareFacts::for_sm(target_sm)
        .map_err(|err| format!("unsupported attention target {target_sm}: {err:?}"))?;
    if max_smem_bytes > 0 {
        facts.max_smem_bytes = facts.max_smem_bytes.min(max_smem_bytes);
    }
    if sm_count > 0 {
        facts.multiprocessors = sm_count.clamp(1, 4096);
    }
    Ok(facts)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Stage4AttentionPlan {
    pub target_sm: TargetSm,
    pub io_dtype: ReductionIoDType,
    pub req: AttentionPlanRequest,
    pub scale_log2e_bits: u32,
    pub softcap_val_bits: u32,
    pub max_smem_bytes: u32,
    pub sm_count: u32,
}

impl Stage4AttentionPlan {
    pub const fn composite_name(&self) -> &'static str {
        match self.req.kind {
            AttentionScheduleKind::DecodeSplitKv => COMPOSITE_ATTENTION_DECODE_SPLIT_KV,
            AttentionScheduleKind::DecodeMerge => COMPOSITE_ATTENTION_DECODE_MERGE,
            AttentionScheduleKind::QsaForward => COMPOSITE_QSA_ATTENTION_FWD,
            AttentionScheduleKind::QsaBackward => COMPOSITE_QSA_ATTENTION_BWD,
            AttentionScheduleKind::PrefillForward | AttentionScheduleKind::PrefillBackward => {
                "rime.attention"
            }
        }
    }

    fn emit_kernel(&self) -> Result<GeneratedKernel, String> {
        let facts = effective_attention_facts(self.target_sm, self.max_smem_bytes, self.sm_count)?;
        let res = match self.req.kind {
            AttentionScheduleKind::DecodeSplitKv => emit_flash_decode_split_kv_ptx_with_facts(
                FlashDecodeSpec {
                    target_sm: self.target_sm,
                    io_dtype: self.io_dtype,
                    req: self.req,
                },
                facts,
            ),
            AttentionScheduleKind::DecodeMerge => emit_flash_decode_merge_ptx_with_facts(
                FlashDecodeSpec {
                    target_sm: self.target_sm,
                    io_dtype: self.io_dtype,
                    req: self.req,
                },
                facts,
            ),
            AttentionScheduleKind::QsaForward => emit_qsa_attention_fwd_ptx_with_facts(
                QsaAttentionSpec {
                    target_sm: self.target_sm,
                    io_dtype: self.io_dtype,
                    req: self.req,
                },
                facts,
            ),
            AttentionScheduleKind::QsaBackward => emit_qsa_attention_bwd_ptx_with_facts(
                QsaAttentionSpec {
                    target_sm: self.target_sm,
                    io_dtype: self.io_dtype,
                    req: self.req,
                },
                facts,
            ),
            other => {
                return Err(format!("unsupported Stage4AttentionPlan kind {other:?}"));
            }
        };
        res.map_err(|err| format!("{err:?}"))
    }

    fn scalar_f32_bits(&self) -> Vec<u32> {
        match self.req.kind {
            AttentionScheduleKind::DecodeMerge => Vec::new(),
            AttentionScheduleKind::DecodeSplitKv
            | AttentionScheduleKind::QsaForward
            | AttentionScheduleKind::QsaBackward => {
                vec![self.scale_log2e_bits, self.softcap_val_bits]
            }
            AttentionScheduleKind::PrefillForward | AttentionScheduleKind::PrefillBackward => {
                Vec::new()
            }
        }
    }

    pub fn encode(&self) -> Result<Vec<u8>, XlaError> {
        let kind_tag = kind_to_u8(self.req.kind)?;
        let (mask_tag, window_size) = mask_to_wire(self.req.mask);
        let mut out = Vec::with_capacity(96);
        out.extend_from_slice(MAGIC_STAGE4_ATTENTION_PLAN);
        out.extend_from_slice(&RIME_XLA_ABI_VERSION.to_le_bytes());
        out.extend_from_slice(&self.target_sm.as_u16().to_le_bytes());
        out.push(kind_tag);
        out.push(io_dtype_to_u8(self.io_dtype));
        out.extend_from_slice(&self.req.batch.to_le_bytes());
        out.extend_from_slice(&self.req.seq_q.to_le_bytes());
        out.extend_from_slice(&self.req.seq_kv.to_le_bytes());
        out.extend_from_slice(&self.req.num_q_heads.to_le_bytes());
        out.extend_from_slice(&self.req.num_kv_heads.to_le_bytes());
        out.extend_from_slice(&self.req.head_dim.to_le_bytes());
        out.extend_from_slice(&self.req.value_dim.to_le_bytes());
        out.extend_from_slice(&self.req.page_size.to_le_bytes());
        out.push(mask_tag);
        out.extend_from_slice(&window_size.to_le_bytes());
        out.push(u8::from(self.req.softcap));
        out.push(u8::from(self.req.has_sinks));
        out.push(u8::from(self.req.has_doc_ids));
        out.push(u8::from(self.req.accurate));
        out.push(u8::from(self.req.uses_pdl));
        out.extend_from_slice(&self.req.requested_block_kv.to_le_bytes());
        out.extend_from_slice(&self.req.requested_splits.to_le_bytes());
        out.extend_from_slice(&self.scale_log2e_bits.to_le_bytes());
        out.extend_from_slice(&self.softcap_val_bits.to_le_bytes());
        out.extend_from_slice(&self.max_smem_bytes.to_le_bytes());
        out.extend_from_slice(&self.sm_count.to_le_bytes());
        Ok(out)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, XlaError> {
        let mut cur = PlanCursor::new(bytes, MAGIC_STAGE4_ATTENTION_PLAN, "Stage4AttentionPlan")?;
        let sm_code = cur.read_u16()?;
        let target_sm = TargetSm::from_u16(sm_code)
            .ok_or_else(|| XlaError::Wire(format!("unknown TargetSm code {sm_code}")))?;
        let kind = kind_from_u8(cur.read_u8()?)?;
        let io_dtype = io_dtype_from_u8(cur.read_u8()?)?;
        let batch = cur.read_u32()?;
        let seq_q = cur.read_u32()?;
        let seq_kv = cur.read_u32()?;
        let num_q_heads = cur.read_u32()?;
        let num_kv_heads = cur.read_u32()?;
        let head_dim = cur.read_u32()?;
        let value_dim = cur.read_u32()?;
        let page_size = cur.read_u32()?;
        let mask_tag = cur.read_u8()?;
        let window_size = cur.read_u32()?;
        let mask = mask_from_wire(mask_tag, window_size)?;
        let softcap = cur.read_bool()?;
        let has_sinks = cur.read_bool()?;
        let has_doc_ids = cur.read_bool()?;
        let accurate = cur.read_bool()?;
        let uses_pdl = cur.read_bool()?;
        let requested_block_kv = cur.read_u32()?;
        let requested_splits = cur.read_u32()?;
        let scale_log2e_bits = cur.read_u32()?;
        let softcap_val_bits = cur.read_u32()?;
        let max_smem_bytes = cur.read_u32()?;
        let sm_count = cur.read_u32()?;
        cur.finish()?;
        validate_plan_scalars(kind, softcap, scale_log2e_bits, softcap_val_bits)
            .map_err(XlaError::Wire)?;
        Ok(Self {
            target_sm,
            io_dtype,
            req: AttentionPlanRequest {
                kind,
                dtype: io_dtype.to_mma_dtype(),
                batch,
                seq_q,
                seq_kv,
                num_q_heads,
                num_kv_heads,
                head_dim,
                value_dim,
                page_size,
                mask,
                softcap,
                has_sinks,
                has_doc_ids,
                accurate,
                uses_pdl,
                requested_block_q: 0,
                requested_block_kv,
                requested_stages: 0,
                requested_splits,
            },
            scale_log2e_bits,
            softcap_val_bits,
            max_smem_bytes,
            sm_count,
        })
    }
}

fn parse_mask_attr(attrs: &mut AttrMap<'_>) -> Result<Result<AttentionMask, String>, XlaError> {
    let mask_name = attrs.take_req_str("mask")?;
    let window_size = if mask_name == "sliding_window" {
        let w = attrs.take_req_u32("window_size")?;
        if w == 0 {
            return Ok(Err("sliding_window mask requires window_size >= 1".into()));
        }
        w
    } else {
        0
    };
    Ok(AttentionMask::from_str_name(mask_name, window_size))
}

fn parse_scale_and_softcap(
    attrs: &mut AttrMap<'_>,
) -> Result<Result<(bool, u32, u32), String>, XlaError> {
    let scale_natural = attrs.take_req_f64("scale")?;
    if !scale_natural.is_finite() || scale_natural <= 0.0 {
        return Ok(Err("attention scale must be finite and strictly positive".into()));
    }
    let scale_log2e = (scale_natural * std::f64::consts::LOG2_E) as f32;
    if !scale_log2e.is_finite() || scale_log2e <= 0.0 {
        return Ok(Err("scaled attention scale_log2e overflowed f32".into()));
    }
    let softcap = attrs.take_bool("softcap", false)?;
    let softcap_val_bits = if softcap {
        let cap = attrs.take_req_f32("softcap_val")?;
        if !cap.is_finite() || cap <= 0.0 {
            return Ok(Err("attention softcap_val must be finite and strictly positive".into()));
        }
        cap.to_bits()
    } else {
        0
    };
    Ok(Ok((softcap, scale_log2e.to_bits(), softcap_val_bits)))
}

fn build_attention_plan(
    req: &RegionPlanRequest,
    target_sm: TargetSm,
) -> Result<Result<Stage4AttentionPlan, String>, XlaError> {
    let mut attrs = AttrMap::build(&req.composite_name, &req.attrs)?;
    let accurate = attrs.take_bool("accurate", false)?;
    let uses_pdl = attrs.take_bool("uses_pdl", false)?;

    let plan = match req.composite_name.as_str() {
        COMPOSITE_ATTENTION_DECODE_SPLIT_KV => {
            if req.operands.len() < 4 || req.results.len() != 2 {
                return Err(XlaError::InvalidContract {
                    composite: req.composite_name.clone(),
                    detail: "rime.attention_decode_split_kv requires Q, K, V, kv_lens (plus optional page_table, sinks) and 2 results (partial_o, partial_lse)".into(),
                });
            }
            if req.operands[0].dims.len() != 4
                || req.operands[1].dims.len() != 4
                || req.operands[2].dims.len() != 4
                || req.operands[3].dims.len() != 1
            {
                return Err(XlaError::InvalidContract {
                    composite: req.composite_name.clone(),
                    detail: "rime.attention_decode_split_kv requires rank-4 Q/K/V and rank-1 kv_lens".into(),
                });
            }
            let Some(io_dtype) = wire_dtype_to_io_dtype(req.operands[0].dtype) else {
                return Ok(Err(format!(
                    "unsupported decode Q dtype {:?}",
                    req.operands[0].dtype
                )));
            };
            let mask = match parse_mask_attr(&mut attrs)? {
                Ok(m) => m,
                Err(reason) => return Ok(Err(reason)),
            };
            let (softcap, scale_log2e_bits, softcap_val_bits) =
                match parse_scale_and_softcap(&mut attrs)? {
                    Ok(v) => v,
                    Err(reason) => return Ok(Err(reason)),
                };
            let page_size = attrs.take_u32("page_size", 0)?;
            let has_sinks = attrs.take_bool("has_sinks", false)?;
            let requested_block_kv = attrs.take_u32("requested_block_kv", 0)?;
            let requested_splits = attrs.take_u32("requested_splits", 0)?;
            let explicit_seq_kv = attrs.take_u32("seq_kv", 0)?;
            if let Err(reason) = attrs.ensure_empty() {
                return Ok(Err(reason));
            }

            let seq_kv_raw = if explicit_seq_kv > 0 {
                u64::from(explicit_seq_kv)
            } else if page_size > 0 {
                let Some(pt) = req.operands.get(4) else {
                    return Err(XlaError::InvalidContract {
                        composite: req.composite_name.clone(),
                        detail: "paged decode (page_size > 0) requires operand 4 page_table [B, max_pages]".into(),
                    });
                };
                if pt.dims.len() != 2 {
                    return Err(XlaError::InvalidContract {
                        composite: req.composite_name.clone(),
                        detail: "paged decode page_table must be rank 2 [B, max_pages]".into(),
                    });
                }
                match pt.dims[1].checked_mul(u64::from(page_size)) {
                    Some(v) => v,
                    None => return Ok(Err("paged decode max_pages * page_size overflow".into())),
                }
            } else {
                req.operands[1].dims[1]
            };

            let (Ok(batch), Ok(seq_q), Ok(num_q_heads), Ok(head_dim), Ok(num_kv_heads), Ok(value_dim), Ok(seq_kv)) = (
                dim_to_u32(req.operands[0].dims[0], "batch"),
                dim_to_u32(req.operands[0].dims[1], "seq_q"),
                dim_to_u32(req.operands[0].dims[2], "num_q_heads"),
                dim_to_u32(req.operands[0].dims[3], "head_dim"),
                dim_to_u32(req.operands[1].dims[2], "num_kv_heads"),
                dim_to_u32(req.operands[2].dims[3], "value_dim"),
                dim_to_u32(seq_kv_raw, "seq_kv"),
            ) else {
                return Ok(Err("decode split-KV dimensions exceed u32 or are zero".into()));
            };

            Stage4AttentionPlan {
                target_sm,
                io_dtype,
                req: AttentionPlanRequest {
                    kind: AttentionScheduleKind::DecodeSplitKv,
                    dtype: io_dtype.to_mma_dtype(),
                    batch,
                    seq_q,
                    seq_kv,
                    num_q_heads,
                    num_kv_heads,
                    head_dim,
                    value_dim,
                    page_size,
                    mask,
                    softcap,
                    has_sinks,
                    has_doc_ids: false,
                    accurate,
                    uses_pdl,
                    requested_block_q: 0,
                    requested_block_kv,
                    requested_stages: 0,
                    requested_splits,
                },
                scale_log2e_bits,
                softcap_val_bits,
                max_smem_bytes: req.target.smem_per_block_optin,
                sm_count: req.target.sm_count,
            }
        }
        COMPOSITE_ATTENTION_DECODE_MERGE => {
            if req.operands.len() != 2 || req.results.len() != 2 {
                return Err(XlaError::InvalidContract {
                    composite: req.composite_name.clone(),
                    detail: "rime.attention_decode_merge requires 2 operands (partial_o, partial_lse) and 2 results (out, lse)".into(),
                });
            }
            if req.operands[0].dims.len() != 4 || req.operands[1].dims.len() != 3 {
                return Err(XlaError::InvalidContract {
                    composite: req.composite_name.clone(),
                    detail: "rime.attention_decode_merge requires partial_o [BH, Sq, splits, Dv] and partial_lse [BH, Sq, splits]".into(),
                });
            }
            let Some(io_dtype) = wire_dtype_to_io_dtype(req.results[0].dtype) else {
                return Ok(Err(format!(
                    "unsupported decode merge output dtype {:?}",
                    req.results[0].dtype
                )));
            };
            if let Err(reason) = attrs.ensure_empty() {
                return Ok(Err(reason));
            }
            let (Ok(bh), Ok(seq_q), Ok(splits), Ok(dv)) = (
                dim_to_u32(req.operands[0].dims[0], "bh"),
                dim_to_u32(req.operands[0].dims[1], "seq_q"),
                dim_to_u32(req.operands[0].dims[2], "splits"),
                dim_to_u32(req.operands[0].dims[3], "value_dim"),
            ) else {
                return Ok(Err("decode merge dimensions exceed u32 or are zero".into()));
            };
            Stage4AttentionPlan {
                target_sm,
                io_dtype,
                req: AttentionPlanRequest {
                    kind: AttentionScheduleKind::DecodeMerge,
                    dtype: io_dtype.to_mma_dtype(),
                    batch: bh,
                    seq_q,
                    seq_kv: 1,
                    num_q_heads: 1,
                    num_kv_heads: 1,
                    head_dim: dv,
                    value_dim: dv,
                    page_size: 0,
                    mask: AttentionMask::Full,
                    softcap: false,
                    has_sinks: false,
                    has_doc_ids: false,
                    accurate,
                    uses_pdl,
                    requested_block_q: 0,
                    requested_block_kv: 0,
                    requested_stages: 0,
                    requested_splits: splits,
                },
                scale_log2e_bits: 0,
                softcap_val_bits: 0,
                max_smem_bytes: req.target.smem_per_block_optin,
                sm_count: req.target.sm_count,
            }
        }
        COMPOSITE_QSA_ATTENTION_FWD | COMPOSITE_QSA_ATTENTION_BWD => {
            let is_bwd = req.composite_name == COMPOSITE_QSA_ATTENTION_BWD;
            let min_ops = if is_bwd { 8 } else { 3 };
            let min_rets = if is_bwd { 3 } else { 2 };
            if req.operands.len() < min_ops || req.results.len() < min_rets {
                return Err(XlaError::InvalidContract {
                    composite: req.composite_name.clone(),
                    detail: format!(
                        "{} requires at least {min_ops} operands and {min_rets} results, got ({}, {})",
                        req.composite_name,
                        req.operands.len(),
                        req.results.len()
                    ),
                });
            }
            if req.operands[0].dims.len() != 4
                || req.operands[1].dims.len() != 4
                || req.operands[2].dims.len() != 4
            {
                return Err(XlaError::InvalidContract {
                    composite: req.composite_name.clone(),
                    detail: format!("{} requires rank-4 Q, K, V operands", req.composite_name),
                });
            }
            let Some(io_dtype) = wire_dtype_to_io_dtype(req.operands[0].dtype) else {
                return Ok(Err(format!(
                    "unsupported QSA Q dtype {:?}",
                    req.operands[0].dtype
                )));
            };
            let mask = match parse_mask_attr(&mut attrs)? {
                Ok(m) => m,
                Err(reason) => return Ok(Err(reason)),
            };
            let (softcap, scale_log2e_bits, softcap_val_bits) =
                match parse_scale_and_softcap(&mut attrs)? {
                    Ok(v) => v,
                    Err(reason) => return Ok(Err(reason)),
                };
            let has_sinks = attrs.take_bool("has_sinks", false)?;
            let has_doc_ids = attrs.take_bool("has_doc_ids", false)?;
            if let Err(reason) = attrs.ensure_empty() {
                return Ok(Err(reason));
            }
            let (Ok(batch), Ok(seq_q), Ok(num_q_heads), Ok(head_dim), Ok(seq_kv), Ok(num_kv_heads), Ok(value_dim)) = (
                dim_to_u32(req.operands[0].dims[0], "batch"),
                dim_to_u32(req.operands[0].dims[1], "seq_q"),
                dim_to_u32(req.operands[0].dims[2], "num_q_heads"),
                dim_to_u32(req.operands[0].dims[3], "head_dim"),
                dim_to_u32(req.operands[1].dims[1], "seq_kv"),
                dim_to_u32(req.operands[1].dims[2], "num_kv_heads"),
                dim_to_u32(req.operands[2].dims[3], "value_dim"),
            ) else {
                return Ok(Err("QSA attention dimensions exceed u32 or are zero".into()));
            };
            Stage4AttentionPlan {
                target_sm,
                io_dtype,
                req: AttentionPlanRequest {
                    kind: if is_bwd {
                        AttentionScheduleKind::QsaBackward
                    } else {
                        AttentionScheduleKind::QsaForward
                    },
                    dtype: io_dtype.to_mma_dtype(),
                    batch,
                    seq_q,
                    seq_kv,
                    num_q_heads,
                    num_kv_heads,
                    head_dim,
                    value_dim,
                    page_size: 0,
                    mask,
                    softcap,
                    has_sinks,
                    has_doc_ids,
                    accurate,
                    uses_pdl,
                    requested_block_q: 0,
                    requested_block_kv: 0,
                    requested_stages: 0,
                    requested_splits: 0,
                },
                scale_log2e_bits,
                softcap_val_bits,
                max_smem_bytes: req.target.smem_per_block_optin,
                sm_count: req.target.sm_count,
            }
        }
        other => {
            return Ok(Err(format!(
                "unsupported Stage 4 attention composite {other:?}"
            )));
        }
    };
    Ok(Ok(plan))
}

/// Plans one Stage 4 FlashDecoding / QSA attention composite inside XLA:GPU's HLO pass.
pub fn plan_stage4_attention_composite(req: &RegionPlanRequest) -> Result<PlanOutcome, XlaError> {
    if req.composite_version != 1 {
        return Ok(PlanOutcome::Declined(format!(
            "unsupported {} version {}",
            req.composite_name, req.composite_version
        )));
    }
    if req.has_inplace_accumulator {
        return Ok(PlanOutcome::Declined(
            "Stage 4 attention composites declare their own alias contracts without external accumulator".into(),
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

    let plan = match build_attention_plan(req, target_sm)? {
        Ok(p) => p,
        Err(reason) => return Ok(PlanOutcome::Declined(reason)),
    };
    let generated = match plan.emit_kernel() {
        Ok(k) => k,
        Err(reason) => {
            return Ok(PlanOutcome::Declined(format!(
                "Stage 4 {} kernel rejected: {reason}",
                plan.composite_name()
            )));
        }
    };

    let smem_limit = req.target.smem_per_block_optin;
    if smem_limit > 0 && generated.formal_abi.smem_bytes > smem_limit {
        return Ok(PlanOutcome::Declined(format!(
            "Stage 4 {} SMEM {} B exceeds target smem_per_block_optin {} B",
            plan.composite_name(),
            generated.formal_abi.smem_bytes,
            smem_limit
        )));
    }
    let (ptx_maj, ptx_min) = generated.module.ptx_version;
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

    let output_aliases: Vec<OutputAlias> = generated
        .formal_abi
        .allowed_aliases
        .iter()
        .filter(|a| a.required)
        .map(|a| OutputAlias {
            result_index: u32::from(a.ret_index),
            operand_index: u32::from(a.arg_index),
        })
        .collect();

    let scalar_f32 = plan.scalar_f32_bits();
    if let Err(err) = evaluate_formal_abi_launch(
        &generated.formal_abi,
        target_sm,
        &req.operands,
        &req.results,
        &output_aliases,
        &scalar_f32,
        false,
        plan.composite_name(),
    ) {
        return Ok(PlanOutcome::Declined(format!(
            "Stage 4 {} ABI check declined: {err}",
            plan.composite_name()
        )));
    }

    let operand_layouts: Vec<Vec<u32>> = req
        .operands
        .iter()
        .map(|t| row_major_layout(t.dims.len()))
        .collect();
    let result_layouts: Vec<Vec<u32>> = req
        .results
        .iter()
        .map(|t| row_major_layout(t.dims.len()))
        .collect();
    let backend_config = plan.encode()?;

    let mut dw = DigestWriter::new(b"rime.xla.plan.stage4_attention.v1");
    dw.write_u32(RIME_XLA_ABI_VERSION);
    dw.write_str(plan.composite_name());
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
    dw.write_u32(output_aliases.len() as u32);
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

/// Compiles a planned Stage 4 FlashDecoding / QSA attention `"__rime$kernel"` custom call after
/// XLA `LayoutAssignment` and `BufferAssignment`.
pub fn compile_stage4_attention_kernel(
    req: &CompileKernelRequest,
) -> Result<CompileKernelResponse, XlaError> {
    let target_sm = req.target.to_target_sm().ok_or_else(|| {
        XlaError::Verification(format!(
            "unsupported CUDA target sm_{}.{} ({:?})",
            req.target.sm_major, req.target.sm_minor, req.target.arch_suffix
        ))
    })?;
    let plan = Stage4AttentionPlan::decode(&req.backend_config)?;
    if plan.target_sm != target_sm {
        return Err(XlaError::Verification(format!(
            "Stage 4 {} plan target {} != compile request target {target_sm}",
            plan.composite_name(),
            plan.target_sm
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

    let generated = plan.emit_kernel().map_err(|reason| {
        XlaError::Verification(format!(
            "Stage 4 {} PTX emission failed: {reason}",
            plan.composite_name()
        ))
    })?;
    let smem_limit = req.target.smem_per_block_optin;
    if smem_limit > 0 && generated.formal_abi.smem_bytes > smem_limit {
        return Err(XlaError::Verification(format!(
            "Stage 4 {} SMEM {} B exceeds target smem_per_block_optin {} B",
            plan.composite_name(),
            generated.formal_abi.smem_bytes,
            smem_limit
        )));
    }
    let (ptx_maj, ptx_min) = generated.module.ptx_version;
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

    let entry_symbol = generated
        .module
        .kernels
        .first()
        .map(|k| k.name.clone())
        .filter(|n| !n.is_empty())
        .ok_or_else(|| {
            XlaError::Verification("Stage 4 attention emitter returned empty PTX module".into())
        })?;
    let scalar_f32 = plan.scalar_f32_bits();
    let evaluated = evaluate_formal_abi_launch(
        &generated.formal_abi,
        target_sm,
        &req.operands,
        &req.results,
        &req.output_aliases,
        &scalar_f32,
        true,
        plan.composite_name(),
    )?;

    let (payload, metrics) =
        assemble_or_wrap_ptx(generated.ptx_text, target_sm, &entry_symbol, req)?;
    let block_dims = generated.formal_abi.required_block;
    let raw_cluster = generated.formal_abi.required_cluster;
    let cluster_dims = if raw_cluster == [1, 1, 1] {
        [0, 0, 0]
    } else {
        raw_cluster
    };
    let shared_memory_bytes = generated.formal_abi.smem_bytes;
    let zeroed_output_indices = Vec::new();
    let use_pdl = plan.req.uses_pdl;
    let kernel_digest = compute_kernel_digest(
        target_sm,
        &entry_symbol,
        &payload,
        evaluated.grid_dims,
        block_dims,
        cluster_dims,
        shared_memory_bytes,
        &evaluated.arg_bindings,
        &evaluated.tma_descriptors,
        &zeroed_output_indices,
        use_pdl,
    );

    Ok(CompileKernelResponse {
        kernel_digest,
        entry_symbol,
        payload,
        grid_dims: evaluated.grid_dims,
        block_dims,
        cluster_dims,
        shared_memory_bytes,
        arg_bindings: evaluated.arg_bindings,
        tma_descriptors: evaluated.tma_descriptors,
        zeroed_output_indices,
        use_pdl,
        metrics,
    })
}

// Pure-safe (`#![forbid(unsafe_code)]`) PTX emission unit tests run in `cargo test --workspace`;
// skip under Miri so `rime-xla` Miri UB checks stay within CI budget.
#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::compile::compile_kernel;
    use crate::plan::plan_region;
    use crate::wire::{
        ArchSuffix, AttrValue, CompiledKernelPayload, DeviceTarget, Dtype, KernelArgBinding,
        TensorDesc,
    };

    fn target(sm_major: u16, sm_minor: u16, accelerated: bool, smem: u32, sms: u32) -> DeviceTarget {
        DeviceTarget {
            sm_major,
            sm_minor,
            arch_suffix: if accelerated {
                ArchSuffix::Accelerated
            } else {
                ArchSuffix::Base
            },
            sm_count: sms,
            clock_mhz: 2032,
            smem_per_block_optin: smem,
            l2_bytes: 132_120_576,
            driver_ptx_major: 0,
            driver_ptx_minor: 0,
        }
    }

    fn tensor(dtype: Dtype, dims: &[u64], laid: bool) -> TensorDesc {
        TensorDesc {
            dtype,
            dims: dims.to_vec(),
            minor_to_major: if laid {
                row_major_layout(dims.len())
            } else {
                Vec::new()
            },
        }
    }

    #[test]
    fn stage4_decode_split_kv_merge_and_sm_count_auto_splits() {
        let b300_small = target(10, 3, true, 232_448, 8);
        let b300_full = target(10, 3, true, 232_448, 148);
        // Auto-derived splits MUST honor runtime `sm_count`: for B=1, Hkv=4, Skv=1024 (32 tiles),
        // `sm_count=8` -> target_wave=16 -> splits=4; `sm_count=148` -> target_wave=296 -> splits=32.
        let make_req = |dev: DeviceTarget, splits: u64| RegionPlanRequest {
            composite_name: COMPOSITE_ATTENTION_DECODE_SPLIT_KV.into(),
            composite_version: 1,
            target: dev,
            operands: vec![
                tensor(Dtype::Bf16, &[1, 1, 16, 576], false),
                tensor(Dtype::Bf16, &[1, 1024, 4, 576], false),
                tensor(Dtype::Bf16, &[1, 1024, 4, 512], false),
                tensor(Dtype::S32, &[1], false),
            ],
            results: vec![
                tensor(Dtype::F32, &[16, 1, splits, 512], false),
                tensor(Dtype::F32, &[16, 1, splits], false),
            ],
            attrs: vec![
                ("mask".into(), AttrValue::Str("causal".into())),
                ("scale".into(), AttrValue::F64(0.125)),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(small_plan) = plan_region(&make_req(b300_small, 4)).unwrap()
        else {
            panic!("expected sm_count=8 auto-derived 4-split decode accepted");
        };
        assert!(matches!(
            plan_region(&make_req(b300_full, 4)).unwrap(),
            PlanOutcome::Declined(_)
        ));
        let PlanOutcome::Accepted(full_plan) = plan_region(&make_req(b300_full, 32)).unwrap()
        else {
            panic!("expected sm_count=148 auto-derived 32-split decode accepted");
        };
        assert_ne!(small_plan.plan_digest, full_plan.plan_digest);

        let compiled = compile_kernel(&CompileKernelRequest {
            backend_config: small_plan.backend_config,
            target: b300_small,
            operands: vec![
                tensor(Dtype::Bf16, &[1, 1, 16, 576], true),
                tensor(Dtype::Bf16, &[1, 1024, 4, 576], true),
                tensor(Dtype::Bf16, &[1, 1024, 4, 512], true),
                tensor(Dtype::S32, &[1], true),
            ],
            results: vec![
                tensor(Dtype::F32, &[16, 1, 4, 512], true),
                tensor(Dtype::F32, &[16, 1, 4], true),
            ],
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .unwrap();
        assert_eq!(compiled.grid_dims, [4, 4, 1]);
        assert!(matches!(compiled.payload, CompiledKernelPayload::Ptx(_)));
        // Non-paged `p_max_pages` is statically bound to `ScalarU32(0)` via `ScalarParamRule::Fixed(0)`.
        assert_eq!(compiled.arg_bindings[9], KernelArgBinding::ScalarU32(0));

        // Paired deterministic FlashDecoding merge.
        let merge_req = RegionPlanRequest {
            composite_name: COMPOSITE_ATTENTION_DECODE_MERGE.into(),
            composite_version: 1,
            target: b300_small,
            operands: vec![
                tensor(Dtype::F32, &[16, 1, 4, 512], false),
                tensor(Dtype::F32, &[16, 1, 4], false),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[16, 1, 512], false),
                tensor(Dtype::F32, &[16, 1], false),
            ],
            attrs: vec![("uses_pdl".into(), AttrValue::Bool(true))],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(mplan) = plan_region(&merge_req).unwrap() else {
            panic!("expected decode merge accepted");
        };
        let mcompiled = compile_kernel(&CompileKernelRequest {
            backend_config: mplan.backend_config,
            target: b300_small,
            operands: vec![
                tensor(Dtype::F32, &[16, 1, 4, 512], true),
                tensor(Dtype::F32, &[16, 1, 4], true),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[16, 1, 512], true),
                tensor(Dtype::F32, &[16, 1], true),
            ],
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .unwrap();
        assert_eq!(mcompiled.grid_dims, [16, 1, 1]);
        assert!(mcompiled.use_pdl);
    }

    #[test]
    fn stage4_qsa_fwd_and_bwd_required_aliases_and_smem_rejection() {
        let b300 = target(10, 3, true, 232_448, 148);
        let bwd_ops = |laid: bool| {
            vec![
                tensor(Dtype::Bf16, &[2, 32, 8, 192], laid),
                tensor(Dtype::Bf16, &[2, 32, 2, 192], laid),
                tensor(Dtype::Bf16, &[2, 32, 2, 128], laid),
                tensor(Dtype::Bf16, &[2, 32, 8, 128], laid),
                tensor(Dtype::Bf16, &[2, 32, 8, 128], laid),
                tensor(Dtype::F32, &[2, 8, 32], laid),
                tensor(Dtype::F32, &[8], laid),
                tensor(Dtype::S32, &[2, 32], laid),
                tensor(Dtype::S32, &[2, 32], laid),
                tensor(Dtype::F32, &[2, 32, 2, 192], laid),
                tensor(Dtype::F32, &[2, 32, 2, 128], laid),
                tensor(Dtype::F32, &[8], laid),
            ]
        };
        let bwd_rets = |laid: bool| {
            vec![
                tensor(Dtype::Bf16, &[2, 32, 8, 192], laid),
                tensor(Dtype::F32, &[2, 32, 2, 192], laid),
                tensor(Dtype::F32, &[2, 32, 2, 128], laid),
                tensor(Dtype::F32, &[8], laid),
            ]
        };
        let bwd_req = RegionPlanRequest {
            composite_name: COMPOSITE_QSA_ATTENTION_BWD.into(),
            composite_version: 1,
            target: b300,
            operands: bwd_ops(false),
            results: bwd_rets(false),
            attrs: vec![
                ("mask".into(), AttrValue::Str("causal".into())),
                ("scale".into(), AttrValue::F64(0.125)),
                ("has_sinks".into(), AttrValue::Bool(true)),
                ("has_doc_ids".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(plan) = plan_region(&bwd_req).unwrap() else {
            panic!("expected QSA bwd with sinks+doc_ids accepted");
        };
        assert_eq!(
            plan.output_aliases,
            vec![
                OutputAlias { result_index: 1, operand_index: 9 },
                OutputAlias { result_index: 2, operand_index: 10 },
                OutputAlias { result_index: 3, operand_index: 11 },
            ]
        );
        let compiled = compile_kernel(&CompileKernelRequest {
            backend_config: plan.backend_config.clone(),
            target: b300,
            operands: bwd_ops(true),
            results: bwd_rets(true),
            output_aliases: plan.output_aliases,
            ptxas_path: None,
            scratch_dir: None,
        })
        .unwrap();
        assert_eq!(compiled.grid_dims, [32, 2, 8]);
        assert!(compiled.entry_symbol.contains("rime_attn_qsa_bwd"));

        // Dropping any required alias at compile time must be rejected.
        assert!(
            compile_kernel(&CompileKernelRequest {
                backend_config: plan.backend_config,
                target: b300,
                operands: bwd_ops(true),
                results: bwd_rets(true),
                output_aliases: vec![
                    OutputAlias { result_index: 1, operand_index: 9 },
                    OutputAlias { result_index: 2, operand_index: 10 },
                ],
                ptxas_path: None,
                scratch_dir: None,
            })
            .is_err()
        );

        // Tight runtime SMEM ceiling smaller than required scratch must decline cleanly.
        let mut tight = bwd_req;
        tight.target.smem_per_block_optin = 1024;
        assert!(matches!(plan_region(&tight).unwrap(), PlanOutcome::Declined(_)));
    }
}
