//! Stage 5.2 in-process XLA:GPU bridge for Stage 4 FlashDecoding (`rime.attention_decode_split_kv`,
//! `rime.attention_decode_merge`, `rime.attention_decode_direct`) and QSA / sink / packed-doc /
//! MLA asymmetric-dim attention (`rime.qsa_attention_fwd`, `rime.qsa_attention_bwd`),
//! `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use rime_facts::TargetSm;
use rime_ptx::codegen::attention::decode::{
    PlannedAttentionKernel, plan_flash_decode_direct_with_facts,
    plan_flash_decode_merge_with_facts, plan_flash_decode_split_kv_with_facts,
};
use rime_ptx::codegen::attention::qsa::{
    plan_qsa_attention_bwd_with_facts, plan_qsa_attention_fwd_with_facts,
};
use rime_ptx::codegen::attention::{
    AttentionMask, AttentionPlanRequest, AttentionScheduleKind,
    FlashDecodeSpec, QsaAttentionSpec, emit_flash_decode_direct_ptx_with_facts,
    emit_flash_decode_merge_ptx_with_facts, emit_flash_decode_split_kv_ptx_with_facts,
    emit_qsa_attention_bwd_ptx_with_facts, emit_qsa_attention_fwd_ptx_with_facts,
};
use rime_ptx::codegen::certify::EmitError;
use rime_ptx::codegen::ir::GeneratedKernel;
use rime_ptx::codegen::legalize::NvidiaTargetFacts;
use rime_ptx::codegen::reduction::ReductionIoDType;

use crate::plan::{PlanOutcome, PlanResult};
use crate::compile::CompiledKernel;
use crate::stage4_bridge::{
    AttrMap, PlanCursor, attention_mask_from_wire, attention_mask_to_wire,
    check_compile_target, check_plan_target, device_facts, emission_failure, emit_reason,
    finalize_stage4_compile, finalize_stage4_plan_abi, io_dtype_from_u8, io_dtype_to_u8,
    parse_attention_mask_attr, parse_attention_scale_softcap_attrs,
    positive_u32_dim, required_output_aliases, validate_attention_scale_softcap_bits, wire_dtype_to_io_dtype,
};
use crate::wire::{
    CompileKernelRequest, RegionPlanRequest,
};
use crate::{RIME_XLA_ABI_VERSION, XlaError};

/// Binary magic header for encoded Stage 4 FlashDecoding / QSA attention kernel plans (`"RXA4"`).
pub const MAGIC_STAGE4_ATTENTION_PLAN: &[u8; 4] = b"RXA4";

pub use crate::schema::{
    COMPOSITE_ATTENTION_DECODE_DIRECT, COMPOSITE_ATTENTION_DECODE_MERGE,
    COMPOSITE_ATTENTION_DECODE_SPLIT_KV, COMPOSITE_QSA_ATTENTION_BWD, COMPOSITE_QSA_ATTENTION_FWD,
};

/// Returns whether `composite_name` belongs to the Stage 4 FlashDecoding / QSA attention family.
pub fn is_stage4_attention_composite(composite_name: &str) -> bool {
    crate::schema::schema_for(composite_name)
        .is_some_and(|s| s.family == crate::schema::CompositeFamily::AttentionDecodeQsa)
}

/// Canonical schedule kinds carried by `RXA4` (`Stage4AttentionPlan`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage4AttentionKind {
    DecodeSplitKv,
    DecodeMerge,
    QsaForward,
    QsaBackward,
    DecodeDirect,
}

impl Stage4AttentionKind {
    const fn to_schedule_kind(self) -> AttentionScheduleKind {
        match self {
            Self::DecodeSplitKv => AttentionScheduleKind::DecodeSplitKv,
            Self::DecodeMerge => AttentionScheduleKind::DecodeMerge,
            Self::QsaForward => AttentionScheduleKind::QsaForward,
            Self::QsaBackward => AttentionScheduleKind::QsaBackward,
            Self::DecodeDirect => AttentionScheduleKind::DecodeDirect,
        }
    }

    const fn to_u8(self) -> u8 {
        match self {
            Self::DecodeSplitKv => 0,
            Self::DecodeMerge => 1,
            Self::QsaForward => 2,
            Self::QsaBackward => 3,
            Self::DecodeDirect => 4,
        }
    }

    fn from_u8(tag: u8) -> Result<Self, XlaError> {
        match tag {
            0 => Ok(Self::DecodeSplitKv),
            1 => Ok(Self::DecodeMerge),
            2 => Ok(Self::QsaForward),
            3 => Ok(Self::QsaBackward),
            4 => Ok(Self::DecodeDirect),
            other => Err(XlaError::Wire(format!(
                "unknown Stage4AttentionKind tag {other}"
            ))),
        }
    }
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
    pub kv_head_major_pages: bool,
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
            Stage4AttentionKind::DecodeDirect => COMPOSITE_ATTENTION_DECODE_DIRECT,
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
            keeps_probabilities: false,
        }
    }

    fn to_spec_and_facts(
        &self,
    ) -> Result<(Stage4AttentionSpec, NvidiaTargetFacts), EmitError<String>> {
        let facts = device_facts(self.target_sm, self.max_smem_bytes, self.sm_count)?;
        let plan_req = self.to_plan_request();
        let spec = match self.kind {
            Stage4AttentionKind::DecodeSplitKv => {
                Stage4AttentionSpec::DecodeSplitKv(FlashDecodeSpec {
                    target_sm: self.target_sm,
                    io_dtype: self.io_dtype,
                    req: plan_req,
                    kv_head_major_pages: self.kv_head_major_pages,
                })
            }
            Stage4AttentionKind::DecodeMerge => {
                Stage4AttentionSpec::DecodeMerge(FlashDecodeSpec {
                    target_sm: self.target_sm,
                    io_dtype: self.io_dtype,
                    req: plan_req,
                    kv_head_major_pages: false,
                })
            }
            Stage4AttentionKind::DecodeDirect => {
                Stage4AttentionSpec::DecodeDirect(FlashDecodeSpec {
                    target_sm: self.target_sm,
                    io_dtype: self.io_dtype,
                    req: plan_req,
                    kv_head_major_pages: self.kv_head_major_pages,
                })
            }
            Stage4AttentionKind::QsaForward => Stage4AttentionSpec::QsaForward(QsaAttentionSpec {
                target_sm: self.target_sm,
                io_dtype: self.io_dtype,
                req: plan_req,
            }),
            Stage4AttentionKind::QsaBackward => Stage4AttentionSpec::QsaBackward(QsaAttentionSpec {
                target_sm: self.target_sm,
                io_dtype: self.io_dtype,
                req: plan_req,
            }),
        };
        Ok((spec, facts))
    }

    fn plan_kernel(&self) -> Result<PlannedAttentionKernel, EmitError<String>> {
        let (spec, facts) = self.to_spec_and_facts()?;
        let res = match spec {
            Stage4AttentionSpec::DecodeSplitKv(s) => plan_flash_decode_split_kv_with_facts(s, facts),
            Stage4AttentionSpec::DecodeMerge(s) => plan_flash_decode_merge_with_facts(s, facts),
            Stage4AttentionSpec::DecodeDirect(s) => plan_flash_decode_direct_with_facts(s, facts),
            Stage4AttentionSpec::QsaForward(s) => plan_qsa_attention_fwd_with_facts(s, facts),
            Stage4AttentionSpec::QsaBackward(s) => plan_qsa_attention_bwd_with_facts(s, facts),
        };
        res.map_err(|reason| EmitError::Plan(format!("{reason:?}")))
    }

    fn emit_kernel(&self) -> Result<GeneratedKernel, EmitError<String>> {
        let (spec, facts) = self.to_spec_and_facts()?;
        let res = match spec {
            Stage4AttentionSpec::DecodeSplitKv(s) => {
                emit_flash_decode_split_kv_ptx_with_facts(s, facts)
            }
            Stage4AttentionSpec::DecodeMerge(s) => emit_flash_decode_merge_ptx_with_facts(s, facts),
            Stage4AttentionSpec::DecodeDirect(s) => {
                emit_flash_decode_direct_ptx_with_facts(s, facts)
            }
            Stage4AttentionSpec::QsaForward(s) => emit_qsa_attention_fwd_ptx_with_facts(s, facts),
            Stage4AttentionSpec::QsaBackward(s) => emit_qsa_attention_bwd_ptx_with_facts(s, facts),
        };
        res.map_err(emit_reason)
    }

    fn scalar_f32_bits(&self) -> Vec<u32> {
        match self.kind {
            Stage4AttentionKind::DecodeMerge => Vec::new(),
            Stage4AttentionKind::DecodeSplitKv
            | Stage4AttentionKind::DecodeDirect
            | Stage4AttentionKind::QsaForward
            | Stage4AttentionKind::QsaBackward => {
                vec![self.scale_log2e_bits, self.softcap_val_bits.unwrap_or(0)]
            }
        }
    }

    fn validate_kind_fields(&self) -> Result<(), XlaError> {
        if matches!(self.mask, AttentionMask::SlidingWindow { window_size: 0 }) {
            return Err(XlaError::Wire(
                "AttentionMask::SlidingWindow requires positive window_size".into(),
            ));
        }
        match self.kind {
            Stage4AttentionKind::DecodeMerge => {
                if self.seq_kv != 1
                    || self.num_q_heads != 1
                    || self.num_kv_heads != 1
                    || self.head_dim != self.value_dim
                    || self.page_size != 0
                    || self.kv_head_major_pages
                    || self.mask != AttentionMask::Full
                    || self.softcap
                    || self.has_sinks
                    || self.has_doc_ids
                    || self.requested_block_kv != 0
                    || self.requested_splits == 0
                    || self.scale_log2e_bits != 0
                    || self.softcap_val_bits.is_some()
                {
                    return Err(XlaError::Wire(
                        "DecodeMerge plan carries unsupported decode/QSA-only fields".into(),
                    ));
                }
                Ok(())
            }
            Stage4AttentionKind::DecodeSplitKv => {
                if self.has_doc_ids
                    || (self.kv_head_major_pages && self.page_size == 0)
                {
                    return Err(XlaError::Wire(
                        "DecodeSplitKv plan carries invalid doc_ids, page layout, or requested_splits".into(),
                    ));
                }
                validate_attention_scale_softcap_bits(
                    self.scale_log2e_bits,
                    self.softcap,
                    self.softcap_val_bits,
                )
            }
            Stage4AttentionKind::DecodeDirect => {
                if self.has_doc_ids
                    || self.requested_splits != 1
                    || (self.kv_head_major_pages && self.page_size == 0)
                {
                    return Err(XlaError::Wire(
                        "DecodeDirect plan requires has_doc_ids=false, requested_splits=1, and page_size>0 when kv_head_major_pages=true".into(),
                    ));
                }
                validate_attention_scale_softcap_bits(
                    self.scale_log2e_bits,
                    self.softcap,
                    self.softcap_val_bits,
                )
            }
            Stage4AttentionKind::QsaForward | Stage4AttentionKind::QsaBackward => {
                if self.page_size != 0 || self.kv_head_major_pages || self.requested_splits != 0 {
                    return Err(XlaError::Wire(
                        "QSA attention plan carries unsupported decode-only fields".into(),
                    ));
                }
                validate_attention_scale_softcap_bits(
                    self.scale_log2e_bits,
                    self.softcap,
                    self.softcap_val_bits,
                )
            }
        }
    }

    pub fn encode(&self) -> Result<Vec<u8>, XlaError> {
        self.validate_kind_fields()?;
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
        if self.kv_head_major_pages {
            out.push(1);
        }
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
        let kv_head_major_pages = if cur.remaining() > 0 {
            let v = cur.read_bool()?;
            if !v {
                return Err(XlaError::Wire(
                    "non-canonical Stage4AttentionPlan kv_head_major_pages=false trailer".into(),
                ));
            }
            true
        } else {
            false
        };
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
            kv_head_major_pages,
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
        plan.validate_kind_fields()?;
        Ok(plan)
    }
}

fn build_attention_plan(
    req: &RegionPlanRequest,
    target_sm: TargetSm,
    results_optional: bool,
) -> Result<Result<Stage4AttentionPlan, String>, XlaError> {
    let mut attrs = AttrMap::build(&req.composite_name, &req.attrs)?;
    let accurate = attrs.take_bool("accurate", false)?;
    let uses_pdl = attrs.take_bool("uses_pdl", false)?;

    let plan = match req.composite_name.as_str() {
        COMPOSITE_ATTENTION_DECODE_SPLIT_KV | COMPOSITE_ATTENTION_DECODE_DIRECT => {
            let is_direct = req.composite_name == COMPOSITE_ATTENTION_DECODE_DIRECT;
            if req.operands.len() < 4 || (!results_optional && req.results.len() != 2) {
                return Err(XlaError::InvalidContract {
                    composite: req.composite_name.clone(),
                    detail: format!(
                        "{} requires Q, K, V, kv_lens (plus optional page_table, sinks) and 2 results",
                        req.composite_name
                    ),
                });
            }
            if req.operands[0].dims.len() != 4
                || req.operands[1].dims.len() != 4
                || req.operands[2].dims.len() != 4
                || req.operands[3].dims.len() != 1
            {
                return Err(XlaError::InvalidContract {
                    composite: req.composite_name.clone(),
                    detail: format!(
                        "{} requires rank-4 Q/K/V and rank-1 kv_lens",
                        req.composite_name
                    ),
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
            let kv_head_major_pages = attrs.take_bool("kv_head_major_pages", false)?;
            if kv_head_major_pages && page_size == 0 {
                return Ok(Err("kv_head_major_pages requires page_size > 0".into()));
            }
            let has_sinks = attrs.take_bool("has_sinks", false)?;
            let requested_block_kv = attrs.take_u32("requested_block_kv", 0)?;
            let requested_splits = if is_direct {
                1
            } else {
                attrs.take_u32("requested_splits", 0)?
            };
            let explicit_seq_kv = if is_direct {
                0
            } else {
                attrs.take_u32("seq_kv", 0)?
            };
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

            let num_kv_heads_raw = if kv_head_major_pages {
                req.operands[1].dims[0]
            } else {
                req.operands[1].dims[2]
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
                positive_u32_dim(req.operands[0].dims[0], "batch"),
                positive_u32_dim(req.operands[0].dims[1], "seq_q"),
                positive_u32_dim(req.operands[0].dims[2], "num_q_heads"),
                positive_u32_dim(req.operands[0].dims[3], "head_dim"),
                positive_u32_dim(num_kv_heads_raw, "num_kv_heads"),
                positive_u32_dim(req.operands[2].dims[3], "value_dim"),
                positive_u32_dim(seq_kv_raw, "seq_kv"),
            )
            else {
                return Ok(Err("decode dimensions exceed u32 or are zero".into()));
            };

            Stage4AttentionPlan {
                target_sm,
                kind: if is_direct {
                    Stage4AttentionKind::DecodeDirect
                } else {
                    Stage4AttentionKind::DecodeSplitKv
                },
                io_dtype,
                batch,
                seq_q,
                seq_kv,
                num_q_heads,
                num_kv_heads,
                head_dim,
                value_dim,
                page_size,
                kv_head_major_pages,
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
            if req.operands.len() != 2 || (!results_optional && req.results.len() != 2) {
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
            let io_dtype = if results_optional && req.results.is_empty() {
                ReductionIoDType::F32
            } else if let Some(dt) = wire_dtype_to_io_dtype(req.results[0].dtype) {
                dt
            } else {
                return Ok(Err(format!(
                    "unsupported decode merge output dtype {:?}",
                    req.results[0].dtype
                )));
            };
            if let Err(reason) = attrs.ensure_empty() {
                return Ok(Err(reason));
            }
            let (Ok(bh), Ok(seq_q), Ok(splits), Ok(dv)) = (
                positive_u32_dim(req.operands[0].dims[0], "bh"),
                positive_u32_dim(req.operands[0].dims[1], "seq_q"),
                positive_u32_dim(req.operands[0].dims[2], "splits"),
                positive_u32_dim(req.operands[0].dims[3], "value_dim"),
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
                kv_head_major_pages: false,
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
            if req.operands.len() < min_ops || (!results_optional && req.results.len() < min_rets) {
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
            let requested_block_kv = attrs.take_u32("requested_block_kv", 0)?;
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
                positive_u32_dim(req.operands[0].dims[0], "batch"),
                positive_u32_dim(req.operands[0].dims[1], "seq_q"),
                positive_u32_dim(req.operands[0].dims[2], "num_q_heads"),
                positive_u32_dim(req.operands[0].dims[3], "head_dim"),
                positive_u32_dim(req.operands[1].dims[1], "seq_kv"),
                positive_u32_dim(req.operands[1].dims[2], "num_kv_heads"),
                positive_u32_dim(req.operands[2].dims[3], "value_dim"),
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
                kv_head_major_pages: false,
                mask,
                softcap,
                has_sinks,
                has_doc_ids,
                accurate,
                uses_pdl,
                requested_block_kv,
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

enum Stage4AttentionSpec {
    DecodeSplitKv(FlashDecodeSpec),
    DecodeMerge(FlashDecodeSpec),
    DecodeDirect(FlashDecodeSpec),
    QsaForward(QsaAttentionSpec),
    QsaBackward(QsaAttentionSpec),
}

/// Plans one Stage 4 FlashDecoding / QSA attention composite inside XLA:GPU's HLO pass without
/// emitting PTX or running `audit_protocol`.
pub fn plan_stage4_attention_composite(req: &RegionPlanRequest) -> Result<PlanOutcome, XlaError> {
    Ok(plan_stage4_attention_composite_detailed(req, false)?.outcome)
}

pub(crate) fn plan_stage4_attention_composite_detailed(
    req: &RegionPlanRequest,
    results_optional: bool,
) -> Result<PlanResult, XlaError> {
    if req.has_inplace_accumulator {
        return Ok(PlanResult::declined(
            "Stage 4 attention composites declare their own alias contracts without external accumulator".into(),
        ));
    }
    let target_sm = match check_plan_target(req) {
        Ok(sm) => sm,
        Err(reason) => return Ok(PlanResult::declined(reason)),
    };
    let plan = match build_attention_plan(req, target_sm, results_optional)? {
        Ok(p) => p,
        Err(reason) => return Ok(PlanResult::declined(reason)),
    };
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
    let output_aliases = required_output_aliases(&planned.formal_abi);
    let scalar_f32 = plan.scalar_f32_bits();
    let backend_config = plan.encode()?;
    finalize_stage4_plan_abi(
        req,
        target_sm,
        &planned.formal_abi,
        planned.isa_plan.ptx_version,
        output_aliases,
        &scalar_f32,
        backend_config,
        b"rime.xla.plan.stage4_attention.v1",
        plan.composite_name(),
        results_optional,
    )
}

/// Compiles a planned Stage 4 FlashDecoding / QSA attention `"__rime$kernel"` custom call after
/// XLA `LayoutAssignment` and `BufferAssignment`.
pub fn compile_stage4_attention_kernel(
    req: &CompileKernelRequest,
) -> Result<CompiledKernel, XlaError> {
    let plan = Stage4AttentionPlan::decode(&req.backend_config)?;
    let target_sm = check_compile_target(req, plan.target_sm, plan.composite_name())?;
    let emitted = plan
        .emit_kernel()
        .map_err(|err| emission_failure(plan.composite_name(), err))?;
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
    use rime_ptx::codegen::legalize::NvidiaTargetFacts;

    use super::*;
    use crate::compile::compile_kernel;
    use crate::plan::plan_region;
    use crate::stage4_bridge::row_major_layout;
    use crate::wire::{
        ArchSuffix, AttrValue, CompiledKernelPayload, DeviceTarget, Dtype, KernelArgBinding,
        OutputAlias, TensorDesc,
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
        // Splits follow `sm_count`. Of B=1, Hkv=4, Skv=1024 (32 tiles), 4 splits fill the 16 places of 8 multiprocessors.
        // On 148, 16 splits take least: 2 tiles, one to write and two to merge.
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
            plan_region(&make_req(b300_full, 16, 0.125)).unwrap()
        else {
            panic!("expected sm_count=148 auto-derived 16-split decode accepted");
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
        assert_eq!(compiled.launches.len(), 1);
        let compiled = &compiled.launches[0];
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
        assert_eq!(mcompiled.launches.len(), 1);
        assert_eq!(mcompiled.launches[0].grid_dims, [16, 1, 1]);
        assert!(mcompiled.launches[0].use_pdl);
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
        assert_eq!(compiled.launches.len(), 1);
        assert_eq!(compiled.launches[0].grid_dims, [32, 2, 8]);
        assert!(compiled.launches[0].entry_symbol.contains("rime_attn_qsa_bwd"));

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
        let b300_facts = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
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
                kv_head_major_pages: false,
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
            kv_head_major_pages: false,
        };
        assert!(emit_flash_decode_split_kv_ptx_with_facts(bad_spec, b300_facts).is_err());
    }

    #[test]
    fn stage4_decode_direct_tensor_core_paged_and_wire_field_validation() {
        let b300 = target(10, 3, true, 232_448, 148);

        // 1. Tensor-core GQA-8 single-launch direct FlashDecode (`B=2, Sq=1, Hq=16, Hkv=2, D=128`).
        let direct_tc_req = RegionPlanRequest {
            composite_name: COMPOSITE_ATTENTION_DECODE_DIRECT.into(),
            composite_version: 1,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[2, 1, 16, 128], false),
                tensor(Dtype::Bf16, &[2, 1024, 2, 128], false),
                tensor(Dtype::Bf16, &[2, 1024, 2, 128], false),
                tensor(Dtype::S32, &[2], false),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[2, 1, 16, 128], false),
                tensor(Dtype::F32, &[2, 16, 1], false),
            ],
            attrs: vec![
                ("mask".into(), AttrValue::Str("causal".into())),
                ("scale".into(), AttrValue::F64(0.08838834764831845)),
                ("uses_pdl".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(tc_plan) = plan_region(&direct_tc_req).unwrap() else {
            panic!("expected B300 tensor-core direct decode accepted");
        };
        let decoded_tc = Stage4AttentionPlan::decode(&tc_plan.backend_config).unwrap();
        assert_eq!(decoded_tc.kind, Stage4AttentionKind::DecodeDirect);
        assert_eq!(decoded_tc.encode().unwrap(), tc_plan.backend_config);

        let tc_compiled = compile_kernel(&CompileKernelRequest {
            backend_config: tc_plan.backend_config.clone(),
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[2, 1, 16, 128], true),
                tensor(Dtype::Bf16, &[2, 1024, 2, 128], true),
                tensor(Dtype::Bf16, &[2, 1024, 2, 128], true),
                tensor(Dtype::S32, &[2], true),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[2, 1, 16, 128], true),
                tensor(Dtype::F32, &[2, 16, 1], true),
            ],
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .unwrap();
        assert_eq!(tc_compiled.launches.len(), 1);
        assert_eq!(tc_compiled.launches[0].shared_memory_bytes, 123_904);
        assert_eq!(tc_compiled.launches[0].grid_dims, [4, 1, 1]);
        assert!(tc_compiled.launches[0].use_pdl);

        // 2. Reject dead `requested_splits` and `seq_kv` attributes on `rime.attention_decode_direct`,
        //    and enforce per-kind wire invariants on mutated `RXA4` blobs.
        let mut bad_splits = direct_tc_req.clone();
        bad_splits
            .attrs
            .push(("requested_splits".into(), AttrValue::I64(4)));
        assert!(matches!(plan_region(&bad_splits).unwrap(), PlanOutcome::Declined(_)));

        let mut bad_seq_kv = direct_tc_req;
        bad_seq_kv
            .attrs
            .push(("seq_kv".into(), AttrValue::I64(1)));
        assert!(matches!(plan_region(&bad_seq_kv).unwrap(), PlanOutcome::Declined(_)));

        let mut bad_direct_wire = decoded_tc.clone();
        bad_direct_wire.requested_splits = 2;
        assert!(bad_direct_wire.encode().is_err());

        let mut bad_zero_wire = decoded_tc.clone();
        bad_zero_wire.requested_splits = 0;
        assert!(bad_zero_wire.encode().is_err());

        let mut bad_doc_wire = decoded_tc.clone();
        bad_doc_wire.has_doc_ids = true;
        assert!(bad_doc_wire.encode().is_err());

        let mut bad_win_wire = decoded_tc;
        bad_win_wire.mask = AttentionMask::SlidingWindow { window_size: 0 };
        assert!(bad_win_wire.encode().is_err());

        // Raw-byte wire mutation: corrupting `requested_splits` (`1 -> 2`) on `DecodeDirect`
        // must be rejected by `Stage4AttentionPlan::decode`.
        // Layout: magic(4)+abi(4)+sm(2)+kind(1)+io(1)+8*u32(32)+mask(1)+win(4)+5*bool(5)+bk(4)=58.
        let mut raw = tc_plan.backend_config.clone();
        raw[58..62].copy_from_slice(&2u32.to_le_bytes());
        assert!(Stage4AttentionPlan::decode(&raw).is_err());

        // 3. QSA `requested_block_kv` round-trips through RXA4 (32 -> TC grid `[1, 2, 8]`,
        //    1 -> explicit vector grid `[128, 2, 8]`).
        let qsa_base_ops = vec![
            tensor(Dtype::Bf16, &[2, 128, 8, 128], false),
            tensor(Dtype::Bf16, &[2, 128, 2, 128], false),
            tensor(Dtype::Bf16, &[2, 128, 2, 128], false),
        ];
        let qsa_base_rets = vec![
            tensor(Dtype::Bf16, &[2, 128, 8, 128], false),
            tensor(Dtype::F32, &[2, 8, 128], false),
        ];
        for (req_bkv, expect_grid) in [(32i64, [1, 2, 8]), (1i64, [128, 2, 8])] {
            let PlanOutcome::Accepted(qsa_plan) = plan_region(&RegionPlanRequest {
                composite_name: COMPOSITE_QSA_ATTENTION_FWD.into(),
                composite_version: 1,
                target: b300,
                operands: qsa_base_ops.clone(),
                results: qsa_base_rets.clone(),
                attrs: vec![
                    ("mask".into(), AttrValue::Str("causal".into())),
                    ("scale".into(), AttrValue::F64(0.125)),
                    ("requested_block_kv".into(), AttrValue::I64(req_bkv)),
                ],
                has_inplace_accumulator: false,
            })
            .unwrap() else {
                panic!("expected QSA fwd with requested_block_kv={req_bkv} accepted");
            };
            let decoded_qsa = Stage4AttentionPlan::decode(&qsa_plan.backend_config).unwrap();
            assert_eq!(decoded_qsa.requested_block_kv, req_bkv as u32);
            assert_eq!(decoded_qsa.encode().unwrap(), qsa_plan.backend_config);
            let qsa_compiled = compile_kernel(&CompileKernelRequest {
                backend_config: qsa_plan.backend_config,
                target: b300,
                operands: vec![
                    tensor(Dtype::Bf16, &[2, 128, 8, 128], true),
                    tensor(Dtype::Bf16, &[2, 128, 2, 128], true),
                    tensor(Dtype::Bf16, &[2, 128, 2, 128], true),
                ],
                results: vec![
                    tensor(Dtype::Bf16, &[2, 128, 8, 128], true),
                    tensor(Dtype::F32, &[2, 8, 128], true),
                ],
                output_aliases: Vec::new(),
                ptxas_path: None,
                scratch_dir: None,
            })
            .unwrap();
            assert_eq!(qsa_compiled.launches.len(), 1);
            assert_eq!(qsa_compiled.launches[0].grid_dims, expect_grid);
        }

        // 4. DecodeMerge canonical placeholder checks.
        let PlanOutcome::Accepted(merge_plan) = plan_region(&RegionPlanRequest {
            composite_name: COMPOSITE_ATTENTION_DECODE_MERGE.into(),
            composite_version: 1,
            target: b300,
            operands: vec![
                tensor(Dtype::F32, &[16, 1, 4, 512], false),
                tensor(Dtype::F32, &[16, 1, 4], false),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[16, 1, 512], false),
                tensor(Dtype::F32, &[16, 1], false),
            ],
            attrs: Vec::new(),
            has_inplace_accumulator: false,
        })
        .unwrap() else {
            panic!("expected DecodeMerge plan accepted");
        };
        let decoded_merge = Stage4AttentionPlan::decode(&merge_plan.backend_config).unwrap();
        for bad_merge in [
            {
                let mut p = decoded_merge.clone();
                p.seq_kv = 1024;
                p
            },
            {
                let mut p = decoded_merge.clone();
                p.num_q_heads = 8;
                p
            },
            {
                let mut p = decoded_merge.clone();
                p.head_dim = 64;
                p
            },
        ] {
            assert!(bad_merge.encode().is_err());
        }

        // 5. Head-major paged decode `[Hkv, num_pages, page_size, D]` round-trip & contiguous rejection.
        let hm_req = RegionPlanRequest {
            composite_name: COMPOSITE_ATTENTION_DECODE_DIRECT.into(),
            composite_version: 1,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[2, 1, 16, 128], false),
                tensor(Dtype::Bf16, &[2, 32, 16, 128], false),
                tensor(Dtype::Bf16, &[2, 32, 16, 128], false),
                tensor(Dtype::S32, &[2], false),
                tensor(Dtype::S32, &[2, 16], false),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[2, 1, 16, 128], false),
                tensor(Dtype::F32, &[2, 16, 1], false),
            ],
            attrs: vec![
                ("mask".into(), AttrValue::Str("full".into())),
                ("scale".into(), AttrValue::F64(0.08838834764831845)),
                ("page_size".into(), AttrValue::I64(16)),
                ("kv_head_major_pages".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(hm_plan) = plan_region(&hm_req).unwrap() else {
            panic!("expected head-major paged direct decode accepted");
        };
        let dec_hm = Stage4AttentionPlan::decode(&hm_plan.backend_config).unwrap();
        assert!(dec_hm.kv_head_major_pages);
        assert_eq!(dec_hm.encode().unwrap(), hm_plan.backend_config);
        // v0.1.4 wire compatibility: removing the trailing `1` decodes with kv_head_major_pages=false;
        // appending a non-canonical trailing `0` byte fails decode.
        let v4_bytes = &hm_plan.backend_config[..hm_plan.backend_config.len() - 1];
        let dec_v4 = Stage4AttentionPlan::decode(v4_bytes).unwrap();
        assert!(!dec_v4.kv_head_major_pages);
        assert_eq!(dec_v4.encode().unwrap(), v4_bytes);
        let mut bad_zero_tail = v4_bytes.to_vec();
        bad_zero_tail.push(0);
        assert!(Stage4AttentionPlan::decode(&bad_zero_tail).is_err());
        let mut bad_hm = dec_hm;
        bad_hm.page_size = 0;
        assert!(bad_hm.encode().is_err());
    }
}
