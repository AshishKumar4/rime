//! Stage 5.2 in-process XLA:GPU bridge for Stage 4 FlashDecoding (`rime.attention_decode_split_kv`,
//! `rime.attention_decode_merge`) and QSA / sink / packed-doc / MLA asymmetric-dim attention
//! (`rime.qsa_attention_fwd`, `rime.qsa_attention_bwd`), `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use rime_facts::TargetSm;
use rime_ptx::codegen::attention::{
    AttentionHardwareFacts, AttentionMask, AttentionPlanRequest, AttentionScheduleKind,
    FlashDecodeSpec, QsaAttentionSpec, emit_flash_decode_merge_ptx_with_facts,
    emit_flash_decode_split_kv_ptx_with_facts, emit_qsa_attention_bwd_ptx_with_facts,
    emit_qsa_attention_fwd_ptx_with_facts,
};
use rime_ptx::codegen::reduction::ReductionIoDType;

use crate::plan::PlanOutcome;
use crate::stage4_bridge::{
    AttrMap, EmittedStage4Kernel, PlanCursor, attention_mask_from_wire, attention_mask_to_wire,
    check_compile_target, check_plan_target, finalize_stage4_compile, finalize_stage4_plan,
    io_dtype_from_u8, io_dtype_to_u8, parse_attention_mask_attr,
    parse_attention_scale_softcap_attrs, validate_attention_scale_softcap_bits,
    wire_dtype_to_io_dtype,
};
use crate::wire::{
    CompileKernelRequest, CompileKernelResponse, OutputAlias, RegionPlanRequest,
};
use crate::{RIME_XLA_ABI_VERSION, XlaError};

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

/// Canonical schedule kinds carried by `RXA4` (`Stage4AttentionPlan`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage4AttentionKind {
    DecodeSplitKv,
    DecodeMerge,
    QsaForward,
    QsaBackward,
}

impl Stage4AttentionKind {
    const fn to_schedule_kind(self) -> AttentionScheduleKind {
        match self {
            Self::DecodeSplitKv => AttentionScheduleKind::DecodeSplitKv,
            Self::DecodeMerge => AttentionScheduleKind::DecodeMerge,
            Self::QsaForward => AttentionScheduleKind::QsaForward,
            Self::QsaBackward => AttentionScheduleKind::QsaBackward,
        }
    }

    const fn to_u8(self) -> u8 {
        match self {
            Self::DecodeSplitKv => 0,
            Self::DecodeMerge => 1,
            Self::QsaForward => 2,
            Self::QsaBackward => 3,
        }
    }

    fn from_u8(tag: u8) -> Result<Self, XlaError> {
        match tag {
            0 => Ok(Self::DecodeSplitKv),
            1 => Ok(Self::DecodeMerge),
            2 => Ok(Self::QsaForward),
            3 => Ok(Self::QsaBackward),
            other => Err(XlaError::Wire(format!(
                "unknown Stage4AttentionKind tag {other}"
            ))),
        }
    }
}

fn dim_to_u32(val: u64, label: &str) -> Result<u32, String> {
    if val == 0 {
        return Err(format!("{label} must be positive"));
    }
    u32::try_from(val).map_err(|_| format!("{label}={val} exceeds u32::MAX"))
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

/// Canonical lossless plan record persisted in `RXA4` backend configs (every field is encoded and
/// round-trips byte-for-byte with zero silently dropped fields).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Stage4AttentionPlan {
    pub target_sm: TargetSm,
    pub kind: Stage4AttentionKind,
    pub io_dtype: ReductionIoDType,
    pub batch: u32,
    pub seq_q: u32,
    pub seq_kv: u32,
    pub num_q_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub value_dim: u32,
    pub page_size: u32,
    pub mask: AttentionMask,
    pub softcap: bool,
    pub has_sinks: bool,
    pub has_doc_ids: bool,
    pub accurate: bool,
    pub uses_pdl: bool,
    pub requested_block_kv: u32,
    pub requested_splits: u32,
    pub scale_log2e_bits: u32,
    pub softcap_val_bits: Option<u32>,
    pub max_smem_bytes: u32,
    pub sm_count: u32,
}

impl Stage4AttentionPlan {
    pub const fn composite_name(&self) -> &'static str {
        match self.kind {
            Stage4AttentionKind::DecodeSplitKv => COMPOSITE_ATTENTION_DECODE_SPLIT_KV,
            Stage4AttentionKind::DecodeMerge => COMPOSITE_ATTENTION_DECODE_MERGE,
            Stage4AttentionKind::QsaForward => COMPOSITE_QSA_ATTENTION_FWD,
            Stage4AttentionKind::QsaBackward => COMPOSITE_QSA_ATTENTION_BWD,
        }
    }

    pub const fn to_plan_request(&self) -> AttentionPlanRequest {
        AttentionPlanRequest {
            kind: self.kind.to_schedule_kind(),
            dtype: self.io_dtype.to_mma_dtype(),
            batch: self.batch,
            seq_q: self.seq_q,
            seq_kv: self.seq_kv,
            num_q_heads: self.num_q_heads,
            num_kv_heads: self.num_kv_heads,
            head_dim: self.head_dim,
            value_dim: self.value_dim,
            page_size: self.page_size,
            mask: self.mask,
            softcap: self.softcap,
            has_sinks: self.has_sinks,
            has_doc_ids: self.has_doc_ids,
            accurate: self.accurate,
            uses_pdl: self.uses_pdl,
            requested_block_q: 0,
            requested_block_kv: self.requested_block_kv,
            requested_stages: 0,
            requested_splits: self.requested_splits,
        }
    }

    fn emit_kernel(&self) -> Result<EmittedStage4Kernel, String> {
        let facts = effective_attention_facts(self.target_sm, self.max_smem_bytes, self.sm_count)?;
        let plan_req = self.to_plan_request();
        let res = match self.kind {
            Stage4AttentionKind::DecodeSplitKv => emit_flash_decode_split_kv_ptx_with_facts(
                FlashDecodeSpec {
                    target_sm: self.target_sm,
                    io_dtype: self.io_dtype,
                    req: plan_req,
                },
                facts,
            ),
            Stage4AttentionKind::DecodeMerge => emit_flash_decode_merge_ptx_with_facts(
                FlashDecodeSpec {
                    target_sm: self.target_sm,
                    io_dtype: self.io_dtype,
                    req: plan_req,
                },
                facts,
            ),
            Stage4AttentionKind::QsaForward => emit_qsa_attention_fwd_ptx_with_facts(
                QsaAttentionSpec {
                    target_sm: self.target_sm,
                    io_dtype: self.io_dtype,
                    req: plan_req,
                },
                facts,
            ),
            Stage4AttentionKind::QsaBackward => emit_qsa_attention_bwd_ptx_with_facts(
                QsaAttentionSpec {
                    target_sm: self.target_sm,
                    io_dtype: self.io_dtype,
                    req: plan_req,
                },
                facts,
            ),
        };
        let generated = res.map_err(|err| format!("{err:?}"))?;
        EmittedStage4Kernel::from_generated(generated, self.composite_name())
    }

    fn scalar_f32_bits(&self) -> Vec<u32> {
        match self.kind {
            Stage4AttentionKind::DecodeMerge => Vec::new(),
            Stage4AttentionKind::DecodeSplitKv
            | Stage4AttentionKind::QsaForward
            | Stage4AttentionKind::QsaBackward => {
                vec![self.scale_log2e_bits, self.softcap_val_bits.unwrap_or(0)]
            }
        }
    }

    fn validate_scalars(&self) -> Result<(), XlaError> {
        match self.kind {
            Stage4AttentionKind::DecodeMerge => {
                if self.softcap || self.scale_log2e_bits != 0 || self.softcap_val_bits.is_some() {
                    return Err(XlaError::Wire(
                        "DecodeMerge plan must not carry scale or softcap".into(),
                    ));
                }
                Ok(())
            }
            Stage4AttentionKind::DecodeSplitKv
            | Stage4AttentionKind::QsaForward
            | Stage4AttentionKind::QsaBackward => validate_attention_scale_softcap_bits(
                self.scale_log2e_bits,
                self.softcap,
                self.softcap_val_bits,
            ),
        }
    }

    pub fn encode(&self) -> Result<Vec<u8>, XlaError> {
        self.validate_scalars()?;
        let (mask_tag, window_size) = attention_mask_to_wire(self.mask);
        let mut out = Vec::with_capacity(96);
        out.extend_from_slice(MAGIC_STAGE4_ATTENTION_PLAN);
        out.extend_from_slice(&RIME_XLA_ABI_VERSION.to_le_bytes());
        out.extend_from_slice(&self.target_sm.as_u16().to_le_bytes());
        out.push(self.kind.to_u8());
        out.push(io_dtype_to_u8(self.io_dtype));
        out.extend_from_slice(&self.batch.to_le_bytes());
        out.extend_from_slice(&self.seq_q.to_le_bytes());
        out.extend_from_slice(&self.seq_kv.to_le_bytes());
        out.extend_from_slice(&self.num_q_heads.to_le_bytes());
        out.extend_from_slice(&self.num_kv_heads.to_le_bytes());
        out.extend_from_slice(&self.head_dim.to_le_bytes());
        out.extend_from_slice(&self.value_dim.to_le_bytes());
        out.extend_from_slice(&self.page_size.to_le_bytes());
        out.push(mask_tag);
        out.extend_from_slice(&window_size.to_le_bytes());
        out.push(u8::from(self.softcap));
        out.push(u8::from(self.has_sinks));
        out.push(u8::from(self.has_doc_ids));
        out.push(u8::from(self.accurate));
        out.push(u8::from(self.uses_pdl));
        out.extend_from_slice(&self.requested_block_kv.to_le_bytes());
        out.extend_from_slice(&self.requested_splits.to_le_bytes());
        out.extend_from_slice(&self.scale_log2e_bits.to_le_bytes());
        match self.softcap_val_bits {
            Some(bits) => {
                out.push(1);
                out.extend_from_slice(&bits.to_le_bytes());
            }
            None => out.push(0),
        }
        out.extend_from_slice(&self.max_smem_bytes.to_le_bytes());
        out.extend_from_slice(&self.sm_count.to_le_bytes());
        Ok(out)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, XlaError> {
        let mut cur = PlanCursor::new(bytes, MAGIC_STAGE4_ATTENTION_PLAN, "Stage4AttentionPlan")?;
        let sm_code = cur.read_u16()?;
        let target_sm = TargetSm::from_u16(sm_code)
            .ok_or_else(|| XlaError::Wire(format!("unknown TargetSm code {sm_code}")))?;
        let kind = Stage4AttentionKind::from_u8(cur.read_u8()?)?;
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
        let mask = attention_mask_from_wire(mask_tag, window_size)?;
        let softcap = cur.read_bool()?;
        let has_sinks = cur.read_bool()?;
        let has_doc_ids = cur.read_bool()?;
        let accurate = cur.read_bool()?;
        let uses_pdl = cur.read_bool()?;
        let requested_block_kv = cur.read_u32()?;
        let requested_splits = cur.read_u32()?;
        let scale_log2e_bits = cur.read_u32()?;
        let softcap_val_bits = if cur.read_bool()? {
            Some(cur.read_u32()?)
        } else {
            None
        };
        let max_smem_bytes = cur.read_u32()?;
        let sm_count = cur.read_u32()?;
        cur.finish()?;
        let plan = Self {
            target_sm,
            kind,
            io_dtype,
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
            requested_block_kv,
            requested_splits,
            scale_log2e_bits,
            softcap_val_bits,
            max_smem_bytes,
            sm_count,
        };
        plan.validate_scalars()?;
        Ok(plan)
    }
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
            let mask = match parse_attention_mask_attr(&mut attrs, &req.composite_name)? {
                Ok(m) => m,
                Err(reason) => return Ok(Err(reason)),
            };
            let (softcap, scale_log2e_bits, softcap_val_bits) =
                parse_attention_scale_softcap_attrs(&mut attrs, &req.composite_name)?;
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

            let (
                Ok(batch),
                Ok(seq_q),
                Ok(num_q_heads),
                Ok(head_dim),
                Ok(num_kv_heads),
                Ok(value_dim),
                Ok(seq_kv),
            ) = (
                dim_to_u32(req.operands[0].dims[0], "batch"),
                dim_to_u32(req.operands[0].dims[1], "seq_q"),
                dim_to_u32(req.operands[0].dims[2], "num_q_heads"),
                dim_to_u32(req.operands[0].dims[3], "head_dim"),
                dim_to_u32(req.operands[1].dims[2], "num_kv_heads"),
                dim_to_u32(req.operands[2].dims[3], "value_dim"),
                dim_to_u32(seq_kv_raw, "seq_kv"),
            )
            else {
                return Ok(Err(
                    "decode split-KV dimensions exceed u32 or are zero".into(),
                ));
            };

            Stage4AttentionPlan {
                target_sm,
                kind: Stage4AttentionKind::DecodeSplitKv,
                io_dtype,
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
                requested_block_kv,
                requested_splits,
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
                return Ok(Err(
                    "decode merge dimensions exceed u32 or are zero".into(),
                ));
            };
            Stage4AttentionPlan {
                target_sm,
                kind: Stage4AttentionKind::DecodeMerge,
                io_dtype,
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
                requested_block_kv: 0,
                requested_splits: splits,
                scale_log2e_bits: 0,
                softcap_val_bits: None,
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
            let mask = match parse_attention_mask_attr(&mut attrs, &req.composite_name)? {
                Ok(m) => m,
                Err(reason) => return Ok(Err(reason)),
            };
            let (softcap, scale_log2e_bits, softcap_val_bits) =
                parse_attention_scale_softcap_attrs(&mut attrs, &req.composite_name)?;
            let has_sinks = attrs.take_bool("has_sinks", false)?;
            let has_doc_ids = attrs.take_bool("has_doc_ids", false)?;
            if let Err(reason) = attrs.ensure_empty() {
                return Ok(Err(reason));
            }
            let (
                Ok(batch),
                Ok(seq_q),
                Ok(num_q_heads),
                Ok(head_dim),
                Ok(seq_kv),
                Ok(num_kv_heads),
                Ok(value_dim),
            ) = (
                dim_to_u32(req.operands[0].dims[0], "batch"),
                dim_to_u32(req.operands[0].dims[1], "seq_q"),
                dim_to_u32(req.operands[0].dims[2], "num_q_heads"),
                dim_to_u32(req.operands[0].dims[3], "head_dim"),
                dim_to_u32(req.operands[1].dims[1], "seq_kv"),
                dim_to_u32(req.operands[1].dims[2], "num_kv_heads"),
                dim_to_u32(req.operands[2].dims[3], "value_dim"),
            )
            else {
                return Ok(Err(
                    "QSA attention dimensions exceed u32 or are zero".into(),
                ));
            };
            Stage4AttentionPlan {
                target_sm,
                kind: if is_bwd {
                    Stage4AttentionKind::QsaBackward
                } else {
                    Stage4AttentionKind::QsaForward
                },
                io_dtype,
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
                requested_block_kv: 0,
                requested_splits: 0,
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
    if req.has_inplace_accumulator {
        return Ok(PlanOutcome::Declined(
            "Stage 4 attention composites declare their own alias contracts without external accumulator".into(),
        ));
    }
    let target_sm = match check_plan_target(req) {
        Ok(sm) => sm,
        Err(reason) => return Ok(PlanOutcome::Declined(reason)),
    };
    let plan = match build_attention_plan(req, target_sm)? {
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
    let output_aliases: Vec<OutputAlias> = emitted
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
    let backend_config = plan.encode()?;
    finalize_stage4_plan(
        req,
        target_sm,
        &emitted,
        output_aliases,
        &scalar_f32,
        backend_config,
        b"rime.xla.plan.stage4_attention.v1",
        plan.composite_name(),
    )
}

/// Compiles a planned Stage 4 FlashDecoding / QSA attention `"__rime$kernel"` custom call after
/// XLA `LayoutAssignment` and `BufferAssignment`.
pub fn compile_stage4_attention_kernel(
    req: &CompileKernelRequest,
) -> Result<CompileKernelResponse, XlaError> {
    let plan = Stage4AttentionPlan::decode(&req.backend_config)?;
    let target_sm = check_compile_target(req, plan.target_sm, plan.composite_name())?;
    let emitted = plan.emit_kernel().map_err(|reason| {
        XlaError::Verification(format!(
            "Stage 4 {} PTX emission failed: {reason}",
            plan.composite_name()
        ))
    })?;
    let scalar_f32 = plan.scalar_f32_bits();
    finalize_stage4_compile(
        req,
        target_sm,
        emitted,
        &scalar_f32,
        plan.uses_pdl,
        plan.composite_name(),
    )
}

// Pure-safe (`#![forbid(unsafe_code)]`) PTX emission unit tests run in `cargo test --workspace`;
// skip under Miri so `rime-xla` Miri UB checks stay within CI budget.
#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::compile::compile_kernel;
    use crate::plan::plan_region;
    use crate::stage4_bridge::row_major_layout;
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
        let make_req = |dev: DeviceTarget, splits: u64, scale: f64| RegionPlanRequest {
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
                ("scale".into(), AttrValue::F64(scale)),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(small_plan) =
            plan_region(&make_req(b300_small, 4, 0.125)).unwrap()
        else {
            panic!("expected sm_count=8 auto-derived 4-split decode accepted");
        };
        // Zero and negative finite scales are valid (matching prefill attention).
        assert!(matches!(
            plan_region(&make_req(b300_small, 4, 0.0)).unwrap(),
            PlanOutcome::Accepted(_)
        ));
        assert!(matches!(
            plan_region(&make_req(b300_small, 4, -0.25)).unwrap(),
            PlanOutcome::Accepted(_)
        ));
        assert!(matches!(
            plan_region(&make_req(b300_full, 4, 0.125)).unwrap(),
            PlanOutcome::Declined(_)
        ));
        let PlanOutcome::Accepted(full_plan) =
            plan_region(&make_req(b300_full, 32, 0.125)).unwrap()
        else {
            panic!("expected sm_count=148 auto-derived 32-split decode accepted");
        };
        assert_ne!(small_plan.plan_digest, full_plan.plan_digest);

        // Lossless RXA4 canonical round-trip.
        let decoded_plan = Stage4AttentionPlan::decode(&small_plan.backend_config).unwrap();
        assert_eq!(decoded_plan.encode().unwrap(), small_plan.backend_config);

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
    fn stage4_qsa_bwd_aliases_shared_validation_and_mismatched_facts_rejection() {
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

        // Shared InvalidContract checks: window_size=0 and scaled softcap overflow.
        let mut zero_win = bwd_req.clone();
        zero_win.attrs = vec![
            ("mask".into(), AttrValue::Str("sliding_window".into())),
            ("window_size".into(), AttrValue::I64(0)),
            ("scale".into(), AttrValue::F64(0.125)),
            ("has_sinks".into(), AttrValue::Bool(true)),
            ("has_doc_ids".into(), AttrValue::Bool(true)),
        ];
        assert!(matches!(
            plan_region(&zero_win),
            Err(XlaError::InvalidContract { .. })
        ));

        let mut overflow_cap = bwd_req.clone();
        overflow_cap
            .attrs
            .push(("softcap".into(), AttrValue::Bool(true)));
        overflow_cap
            .attrs
            .push(("softcap_val".into(), AttrValue::F64(f64::from(f32::MAX))));
        assert!(matches!(
            plan_region(&overflow_cap),
            Err(XlaError::InvalidContract { .. })
        ));

        // Tight runtime SMEM ceiling smaller than required scratch must decline cleanly.
        let mut tight = bwd_req;
        tight.target.smem_per_block_optin = 1024;
        assert!(matches!(plan_region(&tight).unwrap(), PlanOutcome::Declined(_)));

        // Mismatched facts.target_sm != spec.target_sm rejected by *_with_facts emitters.
        let b300_facts = AttentionHardwareFacts::for_sm(TargetSm::Sm103a).unwrap();
        let bad_spec = FlashDecodeSpec {
            target_sm: TargetSm::Sm80,
            io_dtype: ReductionIoDType::Bf16,
            req: Stage4AttentionPlan {
                target_sm: TargetSm::Sm80,
                kind: Stage4AttentionKind::DecodeSplitKv,
                io_dtype: ReductionIoDType::Bf16,
                batch: 1,
                seq_q: 1,
                seq_kv: 4096,
                num_q_heads: 8,
                num_kv_heads: 8,
                head_dim: 64,
                value_dim: 64,
                page_size: 0,
                mask: AttentionMask::Causal,
                softcap: false,
                has_sinks: false,
                has_doc_ids: false,
                accurate: false,
                uses_pdl: false,
                requested_block_kv: 32,
                requested_splits: 0,
                scale_log2e_bits: (0.125_f32).to_bits(),
                softcap_val_bits: None,
                max_smem_bytes: 0,
                sm_count: 0,
            }
            .to_plan_request(),
        };
        assert!(emit_flash_decode_split_kv_ptx_with_facts(bad_spec, b300_facts).is_err());
    }
}
