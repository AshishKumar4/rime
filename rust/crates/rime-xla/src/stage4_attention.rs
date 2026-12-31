//! Stage 5.2 in-process XLA:GPU bridge for Stage 4 FlashDecoding (`rime.attention_decode_split_kv`,
//! `rime.attention_decode_merge`, `rime.attention_decode_direct`), `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use rime_facts::TargetSm;
use rime_ptx::codegen::attention::decode::{
    FlashDecodeOptions, PlannedAttentionKernel, emit_flash_decode_direct_ptx_with_options,
    emit_flash_decode_split_kv_ptx_with_options, plan_flash_decode_direct_with_options,
    plan_flash_decode_split_kv_with_options,
};
use rime_ptx::codegen::attention::{
    AttentionMask, AttentionPlanRequest, AttentionScheduleKind, BandBias, Carried, DecodeMergeSpec,
    FlashDecodeSpec, GRADIENTS_MADE, Gate, GateAct, Sinks, emit_decode_merge_ptx_with_facts,
    plan_decode_merge_with_facts,
};
use rime_ptx::codegen::certify::EmitError;
use rime_ptx::codegen::ir::GeneratedKernel;
use rime_ptx::codegen::legalize::NvidiaTargetFacts;
use rime_ptx::codegen::reduction::ReductionIoDType;

use crate::plan::{PlanOutcome, PlanResult};
use crate::compile::CompiledKernel;
use crate::stage4_bridge::{
    AttrMap, PlanCursor, check_compile_target, check_plan_target, device_facts, emission_failure,
    emit_reason, finalize_stage4_compile, finalize_stage4_plan_abi, parse_attention_mask_attr,
    parse_attention_scale_softcap_attrs, positive_u32_dim, required_output_aliases,
    validate_attention_scale_softcap_bits, wire_dtype_to_io_dtype, wire_enum, write_wire,
};
use crate::wire::{
    CompileKernelRequest, RegionPlanRequest,
};
use crate::{RIME_XLA_ABI_VERSION, XlaError};

/// Binary magic header for encoded Stage 4 FlashDecoding attention kernel plans (`"RXA4"`).
pub const MAGIC_STAGE4_ATTENTION_PLAN: &[u8; 4] = b"RXA4";

pub use crate::schema::{
    COMPOSITE_ATTENTION_DECODE_DIRECT, COMPOSITE_ATTENTION_DECODE_MERGE,
    COMPOSITE_ATTENTION_DECODE_SPLIT_KV,
};

/// Returns whether `composite_name` belongs to the Stage 4 FlashDecoding attention family.
pub fn is_stage4_attention_composite(composite_name: &str) -> bool {
    crate::schema::schema_for(composite_name)
        .is_some_and(|s| s.family == crate::schema::CompositeFamily::AttentionDecodeQsa)
}

/// Canonical schedule kinds carried by `RXA4` (`Stage4AttentionPlan`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage4AttentionKind {
    DecodeSplitKv,
    DecodeMerge,
    DecodeDirect,
}

impl Stage4AttentionKind {
    const fn to_schedule_kind(self) -> AttentionScheduleKind {
        match self {
            Self::DecodeSplitKv => AttentionScheduleKind::DecodeSplitKv,
            Self::DecodeMerge => AttentionScheduleKind::DecodeMerge,
            Self::DecodeDirect => AttentionScheduleKind::DecodeDirect,
        }
    }
}

wire_enum!(Stage4AttentionKind, "Stage4AttentionKind" => {
    0 => Stage4AttentionKind::DecodeSplitKv,
    1 => Stage4AttentionKind::DecodeMerge,
    4 => Stage4AttentionKind::DecodeDirect,
});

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
    pub has_spans: bool,
    pub mask: AttentionMask,
    pub softcap: bool,
    pub has_sinks: bool,
    pub query_sinks: bool,
    pub band_bias: Option<BandBias>,
    pub has_doc_ids: bool,
    pub accurate: bool,
    pub uses_pdl: bool,
    pub requested_block_kv: u32,
    pub requested_splits: u32,
    pub scale_log2e_bits: u32,
    pub softcap_val_bits: Option<u32>,
    pub max_smem_bytes: u32,
    pub sm_count: u32,
    /// A merge's: the rows' sinks and carried state it folds (`DecodeMergeSpec`).
    pub merge_sinks: Option<Sinks>,
    pub merge_carried: Option<Carried>,
    /// Output gate (`DecodeDirect` or `DecodeMerge`) with its own `dtype` (`bf16`/`f16`/`f32`).
    pub gate: Option<Gate>,
}

impl Stage4AttentionPlan {
    pub const fn composite_name(&self) -> &'static str {
        match self.kind {
            Stage4AttentionKind::DecodeSplitKv => COMPOSITE_ATTENTION_DECODE_SPLIT_KV,
            Stage4AttentionKind::DecodeMerge => COMPOSITE_ATTENTION_DECODE_MERGE,
            Stage4AttentionKind::DecodeDirect => COMPOSITE_ATTENTION_DECODE_DIRECT,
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
            staged_key_bytes: 0,
            values_in_key: false,
            makes: GRADIENTS_MADE,
            split_grads: false,
        }
    }

    fn to_spec_and_facts(
        &self,
    ) -> Result<(Stage4AttentionSpec, NvidiaTargetFacts), EmitError<String>> {
        let facts = device_facts(self.target_sm, self.max_smem_bytes, self.sm_count)?;
        let plan_req = self.to_plan_request();
        let opts = FlashDecodeOptions {
            query_sinks: self.query_sinks,
            band_bias: self.band_bias,
            gate: if matches!(self.kind, Stage4AttentionKind::DecodeDirect) { self.gate } else { None },
        };
        let spec = match self.kind {
            Stage4AttentionKind::DecodeSplitKv => Stage4AttentionSpec::SplitKv(
                FlashDecodeSpec {
                    target_sm: self.target_sm,
                    io_dtype: self.io_dtype,
                    req: plan_req,
                    kv_head_major_pages: self.kv_head_major_pages,
                    has_spans: self.has_spans,
                },
                opts,
            ),
            Stage4AttentionKind::DecodeMerge => Stage4AttentionSpec::Merge(DecodeMergeSpec {
                target_sm: self.target_sm,
                io_dtype: self.io_dtype,
                splits: self.requested_splits,
                value_dim: self.value_dim,
                heads: self.num_q_heads,
                sinks: self.merge_sinks,
                carried: self.merge_carried,
                gate: self.gate,
                accurate: self.accurate,
                uses_pdl: self.uses_pdl,
            }),
            Stage4AttentionKind::DecodeDirect => Stage4AttentionSpec::Direct(
                FlashDecodeSpec {
                    target_sm: self.target_sm,
                    io_dtype: self.io_dtype,
                    req: plan_req,
                    kv_head_major_pages: self.kv_head_major_pages,
                    has_spans: self.has_spans,
                },
                opts,
            ),
        };
        Ok((spec, facts))
    }

    fn plan_kernel(&self) -> Result<PlannedAttentionKernel, EmitError<String>> {
        let (spec, facts) = self.to_spec_and_facts()?;
        let res = match spec {
            Stage4AttentionSpec::SplitKv(s, o) => plan_flash_decode_split_kv_with_options(s, o, facts),
            Stage4AttentionSpec::Merge(s) => plan_decode_merge_with_facts(s, facts),
            Stage4AttentionSpec::Direct(s, o) => plan_flash_decode_direct_with_options(s, o, facts),
        };
        res.map_err(|reason| EmitError::Plan(format!("{reason:?}")))
    }

    fn emit_kernel(&self) -> Result<GeneratedKernel, EmitError<String>> {
        let (spec, facts) = self.to_spec_and_facts()?;
        let res = match spec {
            Stage4AttentionSpec::SplitKv(s, o) => emit_flash_decode_split_kv_ptx_with_options(s, o, facts),
            Stage4AttentionSpec::Merge(s) => emit_decode_merge_ptx_with_facts(s, facts),
            Stage4AttentionSpec::Direct(s, o) => emit_flash_decode_direct_ptx_with_options(s, o, facts),
        };
        res.map_err(emit_reason)
    }

    fn scalar_f32_bits(&self) -> Vec<u32> {
        match self.kind {
            Stage4AttentionKind::DecodeMerge => Vec::new(),
            Stage4AttentionKind::DecodeSplitKv | Stage4AttentionKind::DecodeDirect => {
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
                    || self.num_kv_heads != 1
                    || self.head_dim != self.value_dim
                    || self.page_size != 0
                    || self.kv_head_major_pages
                    || self.has_spans
                    || self.mask != AttentionMask::Full
                    || self.softcap
                    || self.has_sinks
                    || self.query_sinks
                    || self.band_bias.is_some()
                    || self.has_doc_ids
                    || self.requested_block_kv != 0
                    || self.requested_splits == 0
                    || self.scale_log2e_bits != 0
                    || self.softcap_val_bits.is_some()
                    // Heads lay out the states it folds, whole groups of the rows; without any, one stands for all.
                    || self.num_q_heads == 0
                    || !self.batch.is_multiple_of(self.num_q_heads)
                    || self.num_q_heads != 1 && self.merge_sinks.is_none() && self.merge_carried.is_none() && self.gate.is_none()
                    || self.gate.is_some_and(|g| g.keeps_ungated || !f32::from_bits(g.scale).is_finite())
                {
                    return Err(XlaError::Wire(
                        "DecodeMerge plan carries unsupported decode/QSA-only fields".into(),
                    ));
                }
                Ok(())
            }
            _ if self.merge_sinks.is_some() || self.merge_carried.is_some() => {
                Err(XlaError::Wire("only a DecodeMerge plan folds merge sinks or carried state".into()))
            }
            Stage4AttentionKind::DecodeSplitKv => {
                if self.has_doc_ids
                    || self.query_sinks
                    || self.gate.is_some()
                    || self.band_bias.is_some_and(|b| b.width == 0)
                    || (self.kv_head_major_pages && self.page_size == 0)
                {
                    return Err(XlaError::Wire(
                        "DecodeSplitKv plan carries invalid doc_ids, gate, page layout, or requested_splits".into(),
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
                    || (self.query_sinks && !self.has_sinks)
                    || self.band_bias.is_some_and(|b| b.width == 0)
                    || self.gate.is_some_and(|g| g.keeps_ungated || !f32::from_bits(g.scale).is_finite())
                    || self.requested_splits != 1
                    || (self.kv_head_major_pages && self.page_size == 0)
                {
                    return Err(XlaError::Wire(
                        "DecodeDirect plan requires has_doc_ids=false, valid gate, requested_splits=1, and page_size>0 when kv_head_major_pages=true".into(),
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
        let mut out = Vec::with_capacity(96);
        out.extend_from_slice(MAGIC_STAGE4_ATTENTION_PLAN);
        write_wire(&mut out, &RIME_XLA_ABI_VERSION)?;
        write_wire(&mut out, &self.target_sm)?;
        write_wire(&mut out, &self.kind)?;
        write_wire(&mut out, &self.io_dtype)?;
        write_wire(&mut out, &self.batch)?;
        write_wire(&mut out, &self.seq_q)?;
        write_wire(&mut out, &self.seq_kv)?;
        write_wire(&mut out, &self.num_q_heads)?;
        write_wire(&mut out, &self.num_kv_heads)?;
        write_wire(&mut out, &self.head_dim)?;
        write_wire(&mut out, &self.value_dim)?;
        write_wire(&mut out, &self.page_size)?;
        write_wire(&mut out, &self.mask)?;
        write_wire(&mut out, &self.softcap)?;
        write_wire(&mut out, &self.has_sinks)?;
        write_wire(&mut out, &self.has_doc_ids)?;
        write_wire(&mut out, &self.accurate)?;
        write_wire(&mut out, &self.uses_pdl)?;
        write_wire(&mut out, &self.requested_block_kv)?;
        write_wire(&mut out, &self.requested_splits)?;
        write_wire(&mut out, &self.scale_log2e_bits)?;
        write_wire(&mut out, &self.softcap_val_bits)?;
        write_wire(&mut out, &self.max_smem_bytes)?;
        write_wire(&mut out, &self.sm_count)?;
        // A trailer of flags where any is set: bit 0 head-major pages (the one a v4 plan had), bits 1-2 the merge's sinks,
        // bits 3-4 its carried state, bit 5 its gate (whose activation and scale follow), and bit 6 decode 1-run spans.
        let sinks: u8 = match self.merge_sinks {
            None => 0,
            Some(Sinks::Head) => 1,
            Some(Sinks::Query) => 2,
        };
        let carried: u8 = match self.merge_carried {
            None => 0,
            Some(Carried { values: false }) => 1,
            Some(Carried { values: true }) => 2,
        };
        let has_decode_ext = self.query_sinks || self.band_bias.is_some();
        let trailer = u8::from(self.kv_head_major_pages)
            | (sinks << 1)
            | (carried << 3)
            | (u8::from(self.gate.is_some()) << 5)
            | (u8::from(self.has_spans) << 6)
            | (u8::from(has_decode_ext) << 7);
        if trailer != 0 {
            out.push(trailer);
        }
        if let Some(gate) = self.gate {
            let dt_bits = crate::stage4_families::encode_gate_dtype_bits(gate.dtype, self.io_dtype);
            out.push(match gate.act {
                GateAct::Sigmoid => 1,
                GateAct::Silu => 2,
                GateAct::Softplus => 3,
                GateAct::Softplus2 => 4,
            } | (u8::from(gate.per_head) << 4) | (dt_bits << 5));
            write_wire(&mut out, &gate.scale)?;
        }
        if has_decode_ext {
            out.push(u8::from(self.query_sinks) | (u8::from(self.band_bias.is_some()) << 1));
            if let Some(bb) = self.band_bias {
                out.push(bb.encode_axes());
                write_wire(&mut out, &bb.width)?;
            }
        }
        Ok(out)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, XlaError> {
        let mut cur = PlanCursor::new(bytes, MAGIC_STAGE4_ATTENTION_PLAN, "Stage4AttentionPlan")?;
        let target_sm: TargetSm = cur.read_wire()?;
        let kind: Stage4AttentionKind = cur.read_wire()?;
        let io_dtype: ReductionIoDType = cur.read_wire()?;
        let batch = cur.read_u32()?;
        let seq_q = cur.read_u32()?;
        let seq_kv = cur.read_u32()?;
        let num_q_heads = cur.read_u32()?;
        let num_kv_heads = cur.read_u32()?;
        let head_dim = cur.read_u32()?;
        let value_dim = cur.read_u32()?;
        let page_size = cur.read_u32()?;
        let mask: AttentionMask = cur.read_wire()?;
        let softcap = cur.read_bool()?;
        let has_sinks = cur.read_bool()?;
        let has_doc_ids = cur.read_bool()?;
        let accurate = cur.read_bool()?;
        let uses_pdl = cur.read_bool()?;
        let requested_block_kv = cur.read_u32()?;
        let requested_splits = cur.read_u32()?;
        let scale_log2e_bits = cur.read_u32()?;
        let softcap_val_bits: Option<u32> = cur.read_wire()?;
        let max_smem_bytes = cur.read_u32()?;
        let sm_count = cur.read_u32()?;
        // The trailer of flags, present where any is set (`encode`).
        let trailer = match cur.remaining() {
            0 => 0,
            _ => match cur.read_u8()? {
                0 => return Err(XlaError::Wire("non-canonical Stage4AttentionPlan empty trailer".into())),
                v => v,
            },
        };
        let kv_head_major_pages = trailer & 1 != 0;
        let merge_sinks = match (trailer >> 1) & 3 {
            0 => None,
            1 => Some(Sinks::Head),
            2 => Some(Sinks::Query),
            v => return Err(XlaError::Wire(format!("unknown merge sinks {v}"))),
        };
        let merge_carried = match (trailer >> 3) & 3 {
            0 => None,
            1 => Some(Carried { values: false }),
            2 => Some(Carried { values: true }),
            v => return Err(XlaError::Wire(format!("unknown merge carried state {v}"))),
        };
        let gate = if trailer & 32 != 0 {
            let v = cur.read_u8()?;
            if v >> 7 != 0 || !(1..=4).contains(&(v & 15)) {
                return Err(XlaError::Wire(format!("unknown decode gate {v}")));
            }
            let act = [GateAct::Sigmoid, GateAct::Silu, GateAct::Softplus, GateAct::Softplus2][usize::from(v & 15) - 1];
            let dtype = crate::stage4_families::decode_gate_dtype_bits((v >> 5) & 3, io_dtype)?;
            Some(Gate { act, per_head: v & 16 != 0, keeps_ungated: false, scale: cur.read_u32()?, dtype })
        } else {
            None
        };
        let has_spans = trailer & 64 != 0;
        let (query_sinks, band_bias) = if trailer & 128 != 0 {
            let ext = cur.read_u8()?;
            if ext == 0 || ext >> 2 != 0 {
                return Err(XlaError::Wire(format!("unknown Stage4AttentionPlan decode ext {ext}")));
            }
            let qs = ext & 1 != 0;
            let bb = if ext & 2 != 0 {
                let axes = cur.read_u8()?;
                let width = cur.read_u32()?;
                Some(
                    BandBias::decode_axes(axes, width).map_err(|bad| {
                        XlaError::Wire(format!("unknown Stage4AttentionPlan band axes {bad}"))
                    })?,
                )
            } else {
                None
            };
            (qs, bb)
        } else {
            (false, None)
        };
        cur.finish()?;
        let plan = Self {
            target_sm, kind, io_dtype, batch, seq_q, seq_kv, num_q_heads, num_kv_heads, head_dim, value_dim,
            page_size, kv_head_major_pages, has_spans, mask, softcap, has_sinks, query_sinks, band_bias,
            has_doc_ids, accurate, uses_pdl, requested_block_kv, requested_splits, scale_log2e_bits,
            softcap_val_bits, max_smem_bytes, sm_count, merge_sinks, merge_carried, gate,
        };
        plan.validate_kind_fields()?;
        Ok(plan)
    }
}

type DecodeGateAttrs = (Option<GateAct>, Option<f32>);

fn parse_decode_gate_attrs(
    attrs: &mut AttrMap<'_>,
    composite: &str,
) -> Result<Result<DecodeGateAttrs, String>, XlaError> {
    let act = match attrs.take_str("gate")? {
        None => None,
        Some("sigmoid") => Some(GateAct::Sigmoid),
        Some("silu") => Some(GateAct::Silu),
        Some("softplus") => Some(GateAct::Softplus),
        Some("softplus2") => Some(GateAct::Softplus2),
        Some(other) => return Ok(Err(format!("{composite}: unsupported gate {other:?}"))),
    };
    let scale = attrs.take_opt_f32("output_scale")?;
    if act.is_none() && scale.is_some() {
        return Ok(Err(format!("{composite}: output_scale describes a gate: set gate")));
    }
    if scale.is_some_and(|s| !s.is_finite()) {
        return Ok(Err(format!("{composite}: output_scale must be finite")));
    }
    Ok(Ok((act, scale)))
}

fn build_attention_plan(
    req: &RegionPlanRequest,
    target_sm: TargetSm,
    results_optional: bool,
) -> Result<Result<Stage4AttentionPlan, String>, XlaError> {
    let mut attrs = AttrMap::build(&req.composite_name, &req.attrs)?;
    let accurate = attrs.take_bool("accurate", false)?;
    let uses_pdl = attrs.take_bool("uses_pdl", false)?;
    // The products' precision as JAX states it: the vector kernels multiply in fp32, its highest, either way.
    match attrs.take_str("precision")? {
        None | Some("default" | "highest") => {}
        Some(other) => return Ok(Err(format!("unsupported attention precision {other:?}: \"default\" or \"highest\""))),
    }

    let plan = match req.composite_name.as_str() {
        COMPOSITE_ATTENTION_DECODE_SPLIT_KV | COMPOSITE_ATTENTION_DECODE_DIRECT => {
            let is_direct = req.composite_name == COMPOSITE_ATTENTION_DECODE_DIRECT;
            let mask = match parse_attention_mask_attr(&mut attrs, &req.composite_name)? {
                Ok(m) => m,
                Err(reason) => return Ok(Err(reason)),
            };
            let (softcap, scale_log2e_bits, softcap_val_bits) =
                parse_attention_scale_softcap_attrs(&mut attrs, &req.composite_name)?;
            let page_size = attrs.take_u32("page_size", 0)?;
            let explicit_heads = attrs.take_u32("heads", 0)?;
            let kv_head_major_pages = attrs.take_bool("kv_head_major_pages", false)?;
            if kv_head_major_pages && page_size == 0 {
                return Ok(Err("kv_head_major_pages requires page_size > 0".into()));
            }
            let has_sinks_attr = attrs.take_bool("has_sinks", false)?;
            let (sinks_from_str, query_sinks) = match attrs.take_str("sinks")? {
                None => (false, false),
                Some("head") if is_direct => (true, false),
                Some("query") if is_direct => (true, true),
                Some("head" | "query") => {
                    return Ok(Err(format!(
                        "{}: a split call's sinks go to its merge",
                        req.composite_name
                    )));
                }
                Some(other) => {
                    return Ok(Err(format!(
                        "{}: vector decode takes sinks=\"head\" or \"query\", not {other:?}",
                        req.composite_name
                    )));
                }
            };
            if has_sinks_attr && sinks_from_str {
                return Ok(Err(format!(
                    "{} takes has_sinks or sinks, not both",
                    req.composite_name
                )));
            }
            let has_sinks = has_sinks_attr || sinks_from_str;
            let has_band_bias = match attrs.take_str("bias")? {
                None => false,
                Some("band") => true,
                Some(other) => {
                    return Ok(Err(format!(
                        "{}: vector decode takes bias=\"band\", not {other:?}",
                        req.composite_name
                    )));
                }
            };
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
            // Vector decode supports 1-run per-query spans (`span_start`, `span_end` immediately before `kv_lens`);
            // multi-run spans, ids/bits, sources, and values-in-keys stay on the forward cache emitter.
            let has_spans = attrs.take_bool("spans", false)?;
            let span_runs = attrs.take_u32("runs", 1)?;
            let span_ids = attrs.take_bool("ids", false)?;
            let span_bits = attrs.take_bool("bits", false)?;
            if !has_spans && (span_runs != 1 || span_ids || span_bits) {
                return Ok(Err(format!("{}: runs/ids/bits require spans=true", req.composite_name)));
            }
            if has_spans && (span_runs != 1 || span_ids || span_bits) {
                return Ok(Err(format!(
                    "{}: the vector decode kernels take 1-run spans without ids or bits",
                    req.composite_name
                )));
            }
            if attrs.take_bool("sources", false)? {
                return Ok(Err(format!("{}: the vector decode kernels take no sources", req.composite_name)));
            }
            if let Some(values) = attrs.take_str("values")?.filter(|values| *values != "value") {
                return Ok(Err(format!("{}: the vector decode kernels read values of their own, not {values:?}", req.composite_name)));
            }
            let (gate_act, gate_scale) = match parse_decode_gate_attrs(&mut attrs, &req.composite_name)? {
                Ok(parsed) => parsed,
                Err(reason) => return Ok(Err(reason)),
            };
            if !is_direct && gate_act.is_some() {
                return Ok(Err(format!("{}: a split call's gate goes to its merge", req.composite_name)));
            }
            if let Err(reason) = attrs.ensure_empty() {
                return Ok(Err(reason));
            }
            let op_layout = crate::schema::DecodeOperandLayout::resolve(
                crate::schema::DecodeOperandFlags {
                    is_direct,
                    values_in_key: false,
                    has_spans,
                    span_ids: false,
                    span_bits: false,
                    has_page_table: page_size > 0,
                    has_sources: false,
                    has_codes: false,
                    bias_terms: usize::from(has_band_bias),
                    has_band_origin: has_band_bias,
                    has_sinks,
                    carried_values: None,
                    has_gate: gate_act.is_some(),
                    has_query_norm: false,
                    has_query_rope: false,
                },
            );
            let kv_lens_at = op_layout.kv_lens_at;
            if req.operands.len() < kv_lens_at + 1 || (!results_optional && req.results.len() != 2) {
                return Err(XlaError::InvalidContract {
                    composite: req.composite_name.clone(),
                    detail: format!(
                        "{} requires Q, K, V, [span_start, span_end,] kv_lens (plus optional page_table, sinks) and 2 results",
                        req.composite_name
                    ),
                });
            }
            if req.operands[0].dims.len() != 4
                || req.operands[1].dims.len() != 4
                || req.operands[2].dims.len() != 4
                || (has_spans
                    && (req.operands[op_layout.spans_at].dims.len() != 2
                        || req.operands[op_layout.spans_at + 1].dims.len() != 2))
                || req.operands[kv_lens_at].dims.len() != 1
            {
                return Err(XlaError::InvalidContract {
                    composite: req.composite_name.clone(),
                    detail: format!(
                        "{} requires rank-4 Q/K/V, rank-2 spans (when spans=true), and rank-1 kv_lens",
                        req.composite_name
                    ),
                });
            }
            if let Err(reason) = crate::stage4_families::validate_bshd_head_contract(
                &req.composite_name,
                u64::from(explicit_heads),
                0,
                &req.operands[0].dims,
                None,
            ) {
                return Ok(Err(reason));
            }
            let Some(io_dtype) = wire_dtype_to_io_dtype(req.operands[0].dtype) else {
                return Ok(Err(format!(
                    "unsupported decode Q dtype {:?}",
                    req.operands[0].dtype
                )));
            };

            let seq_kv_raw = if explicit_seq_kv > 0 {
                u64::from(explicit_seq_kv)
            } else if page_size > 0 {
                let pt_at = op_layout.table_at;
                let Some(pt) = req.operands.get(pt_at) else {
                    return Err(XlaError::InvalidContract {
                        composite: req.composite_name.clone(),
                        detail: format!(
                            "paged decode (page_size > 0) requires operand {pt_at} page_table [B, max_pages]"
                        ),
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

            let band_bias = if has_band_bias {
                let (bias_at, bias_end) = (op_layout.bias_at, op_layout.bias_end);
                if req.operands.len() < bias_end {
                    return Ok(Err(format!(
                        "{}: bias=\"band\" requires values and origins operands at [{bias_at}..]",
                        req.composite_name
                    )));
                }
                match crate::stage4_families::parse_band_bias_operands(
                    &req.operands[bias_at..bias_end],
                    (u64::from(batch), u64::from(num_q_heads), u64::from(seq_q)),
                    &req.composite_name,
                ) {
                    Ok(bb) => Some(bb),
                    Err(reason) => return Ok(Err(reason)),
                }
            } else {
                None
            };

            let gate = if let Some(act) = gate_act {
                let gate_at = op_layout.gate_at;
                let Some(gate_op) = req.operands.get(gate_at) else {
                    return Ok(Err(format!(
                        "{}: gated direct decode requires gate operand at index {gate_at}",
                        req.composite_name
                    )));
                };
                let Some(gate_dtype) = wire_dtype_to_io_dtype(gate_op.dtype) else {
                    return Ok(Err(format!(
                        "{}: unsupported gate dtype {:?}",
                        req.composite_name, gate_op.dtype
                    )));
                };
                Some(Gate {
                    act,
                    per_head: value_dim != 1 && gate_op.dims.last() == Some(&1),
                    scale: gate_scale.unwrap_or(1.0).to_bits(),
                    keeps_ungated: false,
                    dtype: gate_dtype,
                })
            } else {
                None
            };

            Stage4AttentionPlan {
                target_sm,
                kind: if is_direct { Stage4AttentionKind::DecodeDirect } else { Stage4AttentionKind::DecodeSplitKv },
                io_dtype, batch, seq_q, seq_kv, num_q_heads, num_kv_heads, head_dim, value_dim, page_size,
                kv_head_major_pages, has_spans, mask, softcap, has_sinks, query_sinks, band_bias,
                has_doc_ids: false, accurate, uses_pdl, requested_block_kv, requested_splits, scale_log2e_bits,
                softcap_val_bits, max_smem_bytes: req.target.smem_per_block_optin, sm_count: req.target.sm_count,
                merge_sinks: None, merge_carried: None, gate,
            }
        }
        COMPOSITE_ATTENTION_DECODE_MERGE => {
            // The partials, then the rows' sinks (`sinks`: "head" `[Hq]`, "query" `[B, Sq, Hq]`) and carried state
            // (`initial`: "carried" its peak and total `[B, Hq, Sq]`, "carried_values" its values `[B, Sq, Hq, Dv]` too).
            let merge_sinks = match attrs.take_str("sinks")? {
                None => None,
                Some("head") => Some(Sinks::Head),
                Some("query") => Some(Sinks::Query),
                Some(other) => return Ok(Err(format!("unsupported merge sinks {other:?}"))),
            };
            let merge_carried = match attrs.take_str("initial")? {
                None => None,
                Some("carried") => Some(Carried { values: false }),
                Some("carried_values") => Some(Carried { values: true }),
                Some(other) => return Ok(Err(format!("unsupported merge initial state {other:?}"))),
            };
            // Then the gate of its output (`gate`, `output_scale`): `[B, Sq, Hq, Dv]` or one a head, in its own dtype.
            let (act, scale) = match parse_decode_gate_attrs(&mut attrs, &req.composite_name)? {
                Ok(parsed) => parsed,
                Err(reason) => return Ok(Err(reason)),
            };
            let states = 2 + usize::from(merge_sinks.is_some()) + merge_carried.map_or(0, |carried| 2 + usize::from(carried.values));
            let count = states + usize::from(act.is_some());
            if req.operands.len() != count || (!results_optional && req.results.len() != 2) {
                return Err(XlaError::InvalidContract {
                    composite: req.composite_name.clone(),
                    detail: format!("rime.attention_decode_merge takes {count} operands (partial_o, partial_lse, then its sinks and carried state) and 2 results (out, lse)"),
                });
            }
            // The query heads of a batch row, which the sinks and carried state lay out.
            let heads_raw = match (merge_sinks, merge_carried) {
                (Some(Sinks::Head), _) => req.operands[2].dims.first().copied(),
                (Some(Sinks::Query), _) => req.operands[2].dims.get(2).copied(),
                (None, Some(_)) => req.operands[2].dims.get(1).copied(),
                (None, None) if act.is_some() => req.operands[2].dims.get(2).copied(),
                (None, None) => Some(1),
            };
            let gate = match act {
                None => None,
                Some(act) => {
                    let Some(gate_dtype) = wire_dtype_to_io_dtype(req.operands[states].dtype) else {
                        return Ok(Err(format!(
                            "unsupported decode merge gate dtype {:?}",
                            req.operands[states].dtype
                        )));
                    };
                    Some(Gate {
                        act,
                        per_head: req.operands[states].dims.last() == Some(&1) && req.operands[0].dims.last() != Some(&1),
                        scale: scale.unwrap_or(1.0).to_bits(),
                        keeps_ungated: false,
                        dtype: gate_dtype,
                    })
                }
            };
            let Some(heads) = heads_raw.and_then(|h| u32::try_from(h).ok()).filter(|&h| h > 0) else {
                return Ok(Err("decode merge sinks or carried state hold no heads".into()));
            };
            if req.operands[0].dims.len() != 4 || req.operands[1].dims.len() != 3 {
                return Err(XlaError::InvalidContract {
                    composite: req.composite_name.clone(),
                    detail: "rime.attention_decode_merge requires partial_o [BH, Sq, splits, Dv] and partial_lse [BH, Sq, splits]".into(),
                });
            }
            // The output's type: the result's, or where the results are left to the plan (above), the gate's (in the
            // output's type), else `f32`.
            let out_dtype = match (req.results.first(), act) {
                (Some(out), _) => Some(out.dtype),
                (None, Some(_)) => Some(req.operands[states].dtype),
                (None, None) => None,
            };
            let io_dtype = match out_dtype.map(|dtype| (dtype, wire_dtype_to_io_dtype(dtype))) {
                None => ReductionIoDType::F32,
                Some((_, Some(dt))) => dt,
                Some((dtype, None)) => return Ok(Err(format!("unsupported decode merge output dtype {dtype:?}"))),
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
                num_q_heads: heads,
                num_kv_heads: 1,
                head_dim: dv,
                value_dim: dv,
                page_size: 0,
                kv_head_major_pages: false,
                has_spans: false,
                mask: AttentionMask::Full,
                softcap: false,
                has_sinks: false,
                query_sinks: false,
                band_bias: None,
                has_doc_ids: false,
                accurate,
                uses_pdl,
                requested_block_kv: 0,
                requested_splits: splits,
                scale_log2e_bits: 0,
                softcap_val_bits: None,
                max_smem_bytes: req.target.smem_per_block_optin,
                sm_count: req.target.sm_count,
                merge_sinks,
                merge_carried,
                gate,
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
    SplitKv(FlashDecodeSpec, FlashDecodeOptions),
    Merge(DecodeMergeSpec),
    Direct(FlashDecodeSpec, FlashDecodeOptions),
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

// Pure-safe (`#![forbid(unsafe_code)]`) PTX emission unit tests run in `cargo test`;
// skip under Miri so `rime-xla` Miri UB checks stay within CI budget.
#[cfg(all(test, not(miri)))]
mod tests {
    use rime_ptx::codegen::legalize::NvidiaTargetFacts;

    use super::*;
    use crate::compile::compile_kernel;
    use crate::plan::plan_region;
    use crate::stage4_bridge::row_major_layout;
    use crate::wire::{
        ArchSuffix, AttrValue, CompiledKernelPayload, DeviceTarget, Dtype, TensorDesc,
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

    /// The splits that a decode on the forward derives for `heads` query heads over `kv_heads` of keys `skv` long and `d`
    /// wide, on `dev`.
    fn forward_splits(dev: DeviceTarget, (heads, kv_heads, skv, d): (u32, u32, u32, u32)) -> u32 {
        let facts = crate::stage4_bridge::device_facts(TargetSm::Sm103a, dev.smem_per_block_optin, dev.sm_count).unwrap();
        let req = AttentionPlanRequest {
            kind: AttentionScheduleKind::DecodeSplitKv,
            dtype: rime_ptx::codegen::ir::MmaDType::Bf16,
            batch: 1,
            seq_q: 1,
            seq_kv: skv,
            num_q_heads: heads,
            num_kv_heads: kv_heads,
            head_dim: d,
            value_dim: d,
            page_size: 0,
            mask: AttentionMask::Causal,
            softcap: false,
            has_sinks: false,
            has_doc_ids: false,
            accurate: false,
            uses_pdl: false,
            requested_block_q: 0,
            requested_block_kv: 0,
            requested_stages: 0,
            requested_splits: 0,
            keeps_probabilities: false,
            staged_key_bytes: 0,
            values_in_key: false,
            makes: GRADIENTS_MADE,
            split_grads: false,
        };
        rime_ptx::codegen::attention::derive_attention_plan(req, facts).unwrap().kv_splits
    }

    #[test]
    fn stage4_decode_split_kv_merge_and_sm_count_auto_splits() {
        let b300_small = target(10, 3, true, 232_448, 8);
        let b300_full = target(10, 3, true, 232_448, 148);
        // A split decode of bf16 runs on the prefill forward; its splits follow `sm_count`.
        let make_req = |dev: DeviceTarget, splits: u64, scale: f64| RegionPlanRequest {
            composite_name: COMPOSITE_ATTENTION_DECODE_SPLIT_KV.into(),
            composite_version: 1,
            target: dev,
            operands: vec![
                tensor(Dtype::Bf16, &[1, 1, 16, 128], false),
                tensor(Dtype::Bf16, &[1, 1024, 4, 128], false),
                tensor(Dtype::Bf16, &[1, 1024, 4, 128], false),
                tensor(Dtype::S32, &[1], false),
            ],
            results: vec![
                tensor(Dtype::F32, &[16, 1, splits, 128], false),
                tensor(Dtype::F32, &[16, 1, splits], false),
            ],
            attrs: vec![
                ("mask".into(), AttrValue::Str("causal".into())),
                ("scale".into(), AttrValue::F64(scale)),
            ],
            has_inplace_accumulator: false,
        };
        let (small, full) = (forward_splits(b300_small, (16, 4, 1024, 128)), forward_splits(b300_full, (16, 4, 1024, 128)));
        assert!(full > small, "more multiprocessors take more splits: {small} then {full}");
        let PlanOutcome::Accepted(small_plan) = plan_region(&make_req(b300_small, small.into(), 0.125)).unwrap() else {
            panic!("expected sm_count=8 auto-derived {small}-split decode accepted");
        };
        // Zero and negative finite scales are valid (matching prefill attention).
        for scale in [0.0, -0.25] {
            assert!(matches!(plan_region(&make_req(b300_small, small.into(), scale)).unwrap(), PlanOutcome::Accepted(_)));
        }
        assert!(matches!(plan_region(&make_req(b300_full, small.into(), 0.125)).unwrap(), PlanOutcome::Declined(_)));
        let PlanOutcome::Accepted(full_plan) = plan_region(&make_req(b300_full, full.into(), 0.125)).unwrap() else {
            panic!("expected sm_count=148 auto-derived {full}-split decode accepted");
        };
        assert_ne!(small_plan.plan_digest, full_plan.plan_digest);
        let decoded = crate::stage4_families::Stage4FamilyPlan::decode(&small_plan.backend_config).unwrap();
        assert_eq!(decoded.encode(), small_plan.backend_config);

        let compiled = compile_kernel(&CompileKernelRequest {
            backend_config: small_plan.backend_config,
            target: b300_small,
            operands: vec![
                tensor(Dtype::Bf16, &[1, 1, 16, 128], true),
                tensor(Dtype::Bf16, &[1, 1024, 4, 128], true),
                tensor(Dtype::Bf16, &[1, 1024, 4, 128], true),
                tensor(Dtype::S32, &[1], true),
            ],
            results: vec![
                tensor(Dtype::F32, &[16, 1, small.into(), 128], true),
                tensor(Dtype::F32, &[16, 1, small.into()], true),
            ],
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .unwrap();
        assert_eq!(compiled.launches.len(), 1);
        let compiled = &compiled.launches[0];
        // One tile packs a key head's 4 query heads: a CTA a key head, batch row and split.
        assert_eq!(compiled.grid_dims, [1, 1, 4 * small]);
        assert!(matches!(compiled.payload, CompiledKernelPayload::Ptx(_)));

        // A split over a band of 64 keys from each query's origin (`i32 [B, T]`, a query's cache slot), each head's
        // terms, after the cache's lengths; the merge then takes each query's own sinks `[B, T, Hq]`.
        let band = RegionPlanRequest {
            operands: [
                make_req(b300_small, small.into(), 0.125).operands,
                vec![tensor(Dtype::F32, &[1, 16, 1, 64], false), tensor(Dtype::S32, &[1, 1], false)],
            ]
            .concat(),
            attrs: vec![
                ("mask".into(), AttrValue::Str("causal".into())),
                ("scale".into(), AttrValue::F64(0.125)),
                ("bias".into(), AttrValue::Str("band".into())),
            ],
            ..make_req(b300_small, small.into(), 0.125)
        };
        let PlanOutcome::Accepted(band_plan) = plan_region(&band).unwrap() else {
            panic!("expected a band-biased split decode accepted");
        };
        let laid = |t: &TensorDesc| tensor(t.dtype, &t.dims, true);
        let band_compiled = compile_kernel(&CompileKernelRequest {
            backend_config: band_plan.backend_config,
            target: b300_small,
            operands: band.operands.iter().map(laid).collect(),
            results: band.results.iter().map(laid).collect(),
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .unwrap();
        assert_eq!(band_compiled.launches.len(), 1);

        // The merge folds the partials with the rows' sinks and carried values.
        let sp = u64::from(small);
        let query_sinks = RegionPlanRequest {
            composite_name: COMPOSITE_ATTENTION_DECODE_MERGE.into(),
            composite_version: 1,
            target: b300_small,
            operands: vec![
                tensor(Dtype::F32, &[16, 1, sp, 128], false),
                tensor(Dtype::F32, &[16, 1, sp], false),
                tensor(Dtype::F32, &[1, 1, 16], false),
            ],
            results: vec![tensor(Dtype::Bf16, &[16, 1, 128], false), tensor(Dtype::F32, &[16, 1], false)],
            attrs: vec![("sinks".into(), AttrValue::Str("query".into()))],
            has_inplace_accumulator: false,
        };
        assert!(matches!(plan_region(&query_sinks).unwrap(), PlanOutcome::Accepted(_)), "a merge of each query's sinks");
        let merge_req = RegionPlanRequest {
            composite_name: COMPOSITE_ATTENTION_DECODE_MERGE.into(),
            composite_version: 1,
            target: b300_small,
            operands: vec![
                tensor(Dtype::F32, &[16, 1, sp, 128], false),
                tensor(Dtype::F32, &[16, 1, sp], false),
                tensor(Dtype::F32, &[16], false),
                tensor(Dtype::F32, &[1, 16, 1], false),
                tensor(Dtype::F32, &[1, 16, 1], false),
                tensor(Dtype::F32, &[1, 1, 16, 128], false),
            ],
            results: vec![tensor(Dtype::Bf16, &[16, 1, 128], false), tensor(Dtype::F32, &[16, 1], false)],
            attrs: vec![
                ("uses_pdl".into(), AttrValue::Bool(true)),
                ("sinks".into(), AttrValue::Str("head".into())),
                ("initial".into(), AttrValue::Str("carried_values".into())),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(mplan) = plan_region(&merge_req).unwrap() else {
            panic!("expected decode merge accepted");
        };
        let decoded_merge = Stage4AttentionPlan::decode(&mplan.backend_config).unwrap();
        assert_eq!(decoded_merge.encode().unwrap(), mplan.backend_config);
        let mcompiled = compile_kernel(&CompileKernelRequest {
            backend_config: mplan.backend_config,
            target: b300_small,
            operands: merge_req.operands.iter().map(laid).collect(),
            results: merge_req.results.iter().map(laid).collect(),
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
    fn stage4_decode_shared_validation_and_mismatched_facts_rejection() {
        let b300 = target(10, 3, true, 232_448, 148);
        let dec_req = RegionPlanRequest {
            composite_name: COMPOSITE_ATTENTION_DECODE_DIRECT.into(),
            composite_version: 1,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[2, 1, 8, 192], false),
                tensor(Dtype::Bf16, &[2, 64, 2, 192], false),
                tensor(Dtype::Bf16, &[2, 64, 2, 128], false),
                tensor(Dtype::S32, &[2], false),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[2, 1, 8, 128], false),
                tensor(Dtype::F32, &[2, 8, 1], false),
            ],
            attrs: vec![
                ("mask".into(), AttrValue::Str("causal".into())),
                ("scale".into(), AttrValue::F64(0.125)),
                ("requested_block_kv".into(), AttrValue::I64(1)),
            ],
            has_inplace_accumulator: false,
        };
        assert!(matches!(plan_region(&dec_req).unwrap(), PlanOutcome::Accepted(_)));

        // Shared InvalidContract checks: window_size=0 and scaled softcap overflow.
        let mut zero_win = dec_req.clone();
        zero_win.attrs = vec![
            ("mask".into(), AttrValue::Str("sliding_window".into())),
            ("window_size".into(), AttrValue::I64(0)),
            ("scale".into(), AttrValue::F64(0.125)),
            ("requested_block_kv".into(), AttrValue::I64(1)),
        ];
        assert!(matches!(
            plan_region(&zero_win),
            Err(XlaError::InvalidContract { .. })
        ));

        let mut overflow_cap = dec_req.clone();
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
        let mut tight = dec_req;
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
                has_spans: false,
                mask: AttentionMask::Causal,
                softcap: false,
                has_sinks: false,
                query_sinks: false,
                band_bias: None,
                has_doc_ids: false,
                accurate: false,
                uses_pdl: false,
                requested_block_kv: 32,
                requested_splits: 0,
                scale_log2e_bits: (0.125_f32).to_bits(),
                softcap_val_bits: None,
                max_smem_bytes: 0,
                sm_count: 0,
                merge_sinks: None,
                merge_carried: None,
                gate: None,
            }
            .to_plan_request(),
            kv_head_major_pages: false,
            has_spans: false,
        };
        assert!(rime_ptx::codegen::attention::emit_flash_decode_split_kv_ptx_with_facts(bad_spec, b300_facts).is_err());
    }

    /// A decode the vector kernels take, of fp32 heads 640 wide whose packed queries leave no tile of keys room in 99 KiB
    /// (sm_86): as given or with 1-run spans it is planned on the vector kernels; with multi-run spans (`runs=2`), `ids`,
    /// or `values="key"`, it is declined with the reason, not refused as malformed.
    #[test]
    fn a_vector_decode_declines_spans_and_values_in_its_keys() {
        let request = |operands: Vec<TensorDesc>, surface: Vec<(String, AttrValue)>| RegionPlanRequest {
            composite_name: COMPOSITE_ATTENTION_DECODE_DIRECT.into(),
            composite_version: 1,
            target: target(8, 6, false, 101_376, 72),
            operands,
            results: vec![tensor(Dtype::F32, &[1, 1, 8, 512], false), tensor(Dtype::F32, &[1, 8, 1], false)],
            attrs: [vec![("mask".into(), AttrValue::Str("causal".into())), ("scale".into(), AttrValue::F64(0.0395))], surface].concat(),
            has_inplace_accumulator: false,
        };
        let (q, k, v, lens) = (
            tensor(Dtype::F32, &[1, 1, 8, 640], false),
            tensor(Dtype::F32, &[1, 1024, 1, 640], false),
            tensor(Dtype::F32, &[1, 1024, 1, 512], false),
            tensor(Dtype::S32, &[1], false),
        );
        let given = request(vec![q.clone(), k.clone(), v.clone(), lens.clone()], Vec::new());
        match plan_region(&given) {
            Ok(PlanOutcome::Accepted(plan)) => assert!(Stage4AttentionPlan::decode(&plan.backend_config).is_ok(), "on the vector kernels"),
            other => panic!("{other:?}"),
        }
        let span = tensor(Dtype::S32, &[1, 1], false);
        let one_run_spans = request(
            vec![q.clone(), k.clone(), v.clone(), span.clone(), span.clone(), lens.clone()],
            vec![("spans".into(), AttrValue::Bool(true))],
        );
        match plan_region(&one_run_spans) {
            Ok(PlanOutcome::Accepted(plan)) => {
                let dec = Stage4AttentionPlan::decode(&plan.backend_config).expect("1-run spans on vector decode");
                assert!(dec.has_spans);
            }
            other => panic!("1-run spans: {other:?}"),
        }
        let multi_run_span = tensor(Dtype::S32, &[1, 1, 2], false);
        let multi_runs = request(
            vec![q.clone(), k.clone(), v, multi_run_span.clone(), multi_run_span, lens.clone()],
            vec![("spans".into(), AttrValue::Bool(true)), ("runs".into(), AttrValue::I64(2))],
        );
        let in_key = request(vec![q, k, lens], vec![("values".into(), AttrValue::Str("key".into()))]);
        for (what, call) in [("multi-run spans", multi_runs), ("values in the keys", in_key)] {
            match plan_region(&call) {
                Ok(PlanOutcome::Declined(reason)) => assert!(!reason.is_empty(), "{what}"),
                other => panic!("{what}: {other:?}"),
            }
        }
    }

    /// An fp32 decode with spans runs on the forward, its products TF32 on `mma.sync` (the family `products_family` gives
    /// Hopper and Blackwell), on Ampere, Hopper and Blackwell.
    #[test]
    fn an_fp32_decode_runs_on_the_forward() {
        for (major, minor, accelerated) in [(8, 0, false), (9, 0, true), (10, 0, true)] {
            let span = tensor(Dtype::S32, &[2, 4], false);
            let call = RegionPlanRequest {
                composite_name: COMPOSITE_ATTENTION_DECODE_DIRECT.into(),
                composite_version: 1,
                target: target(major, minor, accelerated, 232_448, 132),
                operands: vec![
                    tensor(Dtype::F32, &[2, 4, 2, 64], false),
                    tensor(Dtype::F32, &[2, 64, 2, 64], false),
                    tensor(Dtype::F32, &[2, 64, 2, 64], false),
                    span.clone(),
                    span,
                    tensor(Dtype::S32, &[2], false),
                ],
                results: vec![tensor(Dtype::F32, &[2, 4, 2, 64], false), tensor(Dtype::F32, &[2, 2, 4], false)],
                attrs: vec![
                    ("mask".into(), AttrValue::Str("causal".into())),
                    ("scale".into(), AttrValue::F64(0.125)),
                    ("spans".into(), AttrValue::Bool(true)),
                ],
                has_inplace_accumulator: false,
            };
            match plan_region(&call) {
                Ok(PlanOutcome::Accepted(plan)) => {
                    assert!(Stage4AttentionPlan::decode(&plan.backend_config).is_err(), "sm_{major}{minor} on the forward");
                }
                other => panic!("sm_{major}{minor}: {other:?}"),
            }
        }
    }

    #[test]
    fn stage4_decode_direct_tensor_core_paged_and_wire_field_validation() {
        let b300 = target(10, 3, true, 232_448, 148);

        // 1. A direct decode of bf16 on the prefill forward (`B=2, Sq=1, Hq=16, Hkv=2, D=128`): a tile packs a key
        //    head's 8 query heads, its output in the queries' type.
        let direct_req = RegionPlanRequest {
            composite_name: COMPOSITE_ATTENTION_DECODE_DIRECT.into(),
            composite_version: 1,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[2, 1, 16, 128], false),
                tensor(Dtype::Bf16, &[2, 1024, 2, 128], false),
                tensor(Dtype::Bf16, &[2, 1024, 2, 128], false),
                tensor(Dtype::S32, &[2], false),
            ],
            results: vec![tensor(Dtype::Bf16, &[2, 1, 16, 128], false), tensor(Dtype::F32, &[2, 16, 1], false)],
            attrs: vec![
                ("mask".into(), AttrValue::Str("causal".into())),
                ("scale".into(), AttrValue::F64(0.08838834764831845)),
                ("uses_pdl".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(tc_plan) = plan_region(&direct_req).unwrap() else {
            panic!("expected B300 direct decode on the forward accepted");
        };
        let laid = |t: &TensorDesc| tensor(t.dtype, &t.dims, true);
        let tc_compiled = compile_kernel(&CompileKernelRequest {
            backend_config: tc_plan.backend_config.clone(),
            target: b300,
            operands: direct_req.operands.iter().map(laid).collect(),
            results: direct_req.results.iter().map(laid).collect(),
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .unwrap();
        assert_eq!(tc_compiled.launches.len(), 1);
        assert_eq!(tc_compiled.launches[0].grid_dims, [1, 2, 2]);
        assert!(tc_compiled.launches[0].use_pdl);

        // MLA-wide heads (640 = 512 + 128 of rope, values 512) whose 8 packed queries leave no tile of keys room in 99 KiB
        // (sm_86) decode on the vector kernels, as the planner routes them (`decode_runs_on_forward`), and on B300's forward.
        let a10 = target(8, 6, false, 101_376, 72);
        let mla_req = RegionPlanRequest {
            operands: vec![
                tensor(Dtype::Bf16, &[1, 1, 8, 640], false),
                tensor(Dtype::Bf16, &[1, 1024, 1, 640], false),
                tensor(Dtype::Bf16, &[1, 1024, 1, 512], false),
                tensor(Dtype::S32, &[1], false),
            ],
            results: vec![tensor(Dtype::Bf16, &[1, 1, 8, 512], false), tensor(Dtype::F32, &[1, 8, 1], false)],
            attrs: vec![("mask".into(), AttrValue::Str("causal".into())), ("scale".into(), AttrValue::F64(0.0395))],
            ..direct_req.clone()
        };
        for (target, vector) in [(a10, true), (b300, false)] {
            let PlanOutcome::Accepted(plan) = plan_region(&RegionPlanRequest { target, ..mla_req.clone() }).unwrap() else {
                panic!("expected the MLA-wide direct decode accepted on sm_{}{}", target.sm_major, target.sm_minor);
            };
            assert_eq!(Stage4AttentionPlan::decode(&plan.backend_config).is_ok(), vector, "sm_{}{}", target.sm_major, target.sm_minor);
        }

        // A direct decode over a band of 32 keys from each query's origin, of each batch row and head, with each query's own
        // sinks after it, as a speculative verify's few queries take them.
        let verify = RegionPlanRequest {
            operands: vec![
                tensor(Dtype::Bf16, &[2, 3, 16, 128], false),
                tensor(Dtype::Bf16, &[2, 1024, 2, 128], false),
                tensor(Dtype::Bf16, &[2, 1024, 2, 128], false),
                tensor(Dtype::S32, &[2], false),
                tensor(Dtype::F32, &[2, 16, 3, 32], false),
                tensor(Dtype::S32, &[2, 3], false),
                tensor(Dtype::F32, &[2, 3, 16], false),
            ],
            results: vec![tensor(Dtype::Bf16, &[2, 3, 16, 128], false), tensor(Dtype::F32, &[2, 16, 3], false)],
            attrs: vec![
                ("mask".into(), AttrValue::Str("causal".into())),
                ("scale".into(), AttrValue::F64(0.08838834764831845)),
                ("bias".into(), AttrValue::Str("band".into())),
                ("sinks".into(), AttrValue::Str("query".into())),
            ],
            ..direct_req.clone()
        };
        let PlanOutcome::Accepted(verify_plan) = plan_region(&verify).unwrap() else {
            panic!("expected a band-biased direct decode with each query's sinks accepted");
        };
        let verify_compiled = compile_kernel(&CompileKernelRequest {
            backend_config: verify_plan.backend_config,
            target: b300,
            operands: verify.operands.iter().map(laid).collect(),
            results: verify.results.iter().map(laid).collect(),
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .unwrap();
        assert_eq!(verify_compiled.launches.len(), 1);

        // 2. A direct decode takes no `requested_splits` nor `seq_kv`; the vector kernels' `RXA4` blobs (of `f32`)
        //    keep their per-kind invariants.
        for (attr, value) in [("requested_splits", 4), ("seq_kv", 1)] {
            let mut bad = direct_req.clone();
            bad.attrs.push((attr.into(), AttrValue::I64(value)));
            assert!(matches!(plan_region(&bad).unwrap(), PlanOutcome::Declined(_)), "{attr} on a direct decode");
        }
        // fp32 decodes run on the forward where a tile fits (TF32 on `mma.sync`): heads 640 wide in 99 KiB (sm_86) leave
        // the vector kernels theirs.
        let f32_req = RegionPlanRequest {
            target: target(8, 6, false, 101_376, 72),
            operands: vec![
                tensor(Dtype::F32, &[2, 1, 16, 640], false),
                tensor(Dtype::F32, &[2, 1024, 2, 640], false),
                tensor(Dtype::F32, &[2, 1024, 2, 512], false),
                tensor(Dtype::S32, &[2], false),
            ],
            results: vec![tensor(Dtype::F32, &[2, 1, 16, 512], false), tensor(Dtype::F32, &[2, 16, 1], false)],
            // sm_86 has no programmatic dependent launch.
            attrs: direct_req.attrs.iter().filter(|(key, _)| key != "uses_pdl").cloned().collect(),
            ..direct_req
        };
        let PlanOutcome::Accepted(vec_plan) = plan_region(&f32_req).unwrap() else {
            panic!("expected the f32 vector direct decode accepted");
        };
        let decoded_tc = Stage4AttentionPlan::decode(&vec_plan.backend_config).unwrap();
        assert_eq!(decoded_tc.kind, Stage4AttentionKind::DecodeDirect);
        assert_eq!(decoded_tc.encode().unwrap(), vec_plan.backend_config);
        for mutate in [
            (|plan: &mut Stage4AttentionPlan| plan.requested_splits = 2) as fn(&mut Stage4AttentionPlan),
            |plan| plan.requested_splits = 0,
            |plan| plan.has_doc_ids = true,
            |plan| plan.mask = AttentionMask::SlidingWindow { window_size: 0 },
            |plan| plan.merge_sinks = Some(Sinks::Head),
        ] {
            let mut bad = decoded_tc.clone();
            mutate(&mut bad);
            assert!(bad.encode().is_err());
        }
        // Raw-byte wire mutation: corrupting `requested_splits` (`1 -> 2`) on `DecodeDirect`
        // must be rejected by `Stage4AttentionPlan::decode`.
        // Layout: magic(4)+abi(4)+sm(2)+kind(1)+io(1)+8*u32(32)+mask(1)+win(4)+5*bool(5)+bk(4)=58.
        let mut raw = vec_plan.backend_config.clone();
        raw[58..62].copy_from_slice(&2u32.to_le_bytes());
        assert!(Stage4AttentionPlan::decode(&raw).is_err());

        // 3. DecodeMerge canonical placeholder checks.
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

        // 5. Head-major paged decode `[Hkv, num_pages, page_size, D]` round-trip & contiguous rejection, on the vector
        // kernel an f32 decode keeps where no forward tile fits (heads 640 wide in sm_86's 99 KiB).
        let hm_req = RegionPlanRequest {
            composite_name: COMPOSITE_ATTENTION_DECODE_DIRECT.into(),
            composite_version: 1,
            target: target(8, 6, false, 101_376, 72),
            operands: vec![
                tensor(Dtype::F32, &[2, 1, 16, 640], false),
                tensor(Dtype::F32, &[2, 32, 16, 640], false),
                tensor(Dtype::F32, &[2, 32, 16, 512], false),
                tensor(Dtype::S32, &[2], false),
                tensor(Dtype::S32, &[2, 16], false),
            ],
            results: vec![
                tensor(Dtype::F32, &[2, 1, 16, 512], false),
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

        // 6. Float32 decode with explicit `precision="highest"` routes to true FP32 vector decode (`RXA4`)
        //    for both split-KV softcap and direct `sinks="head"` calls, while `precision="default"` stays on
        //    TF32 tensor-core forward (`RXF4`) and `sinks="head"` on split-KV is refused.
        let highest_split_req = RegionPlanRequest {
            composite_name: COMPOSITE_ATTENTION_DECODE_SPLIT_KV.into(),
            composite_version: 1,
            target: target(8, 0, false, 166_912, 108),
            operands: vec![
                tensor(Dtype::F32, &[4, 1, 16, 128], false),
                tensor(Dtype::F32, &[4, 512, 8, 128], false),
                tensor(Dtype::F32, &[4, 512, 8, 128], false),
                tensor(Dtype::S32, &[4], false),
            ],
            results: vec![
                tensor(Dtype::F32, &[64, 1, 4, 128], false),
                tensor(Dtype::F32, &[64, 1, 4], false),
            ],
            attrs: vec![
                ("mask".into(), AttrValue::Str("full".into())),
                ("scale".into(), AttrValue::F64(0.08838834764831845)),
                ("softcap".into(), AttrValue::Bool(true)),
                ("softcap_val".into(), AttrValue::F64(30.0)),
                ("requested_splits".into(), AttrValue::I64(4)),
                ("page_size".into(), AttrValue::I64(0)),
                ("precision".into(), AttrValue::Str("highest".into())),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(hi_plan) = plan_region(&highest_split_req).unwrap() else {
            panic!("expected highest f32 split decode accepted");
        };
        assert_eq!(&hi_plan.backend_config[..4], MAGIC_STAGE4_ATTENTION_PLAN);
        let dec_hi = Stage4AttentionPlan::decode(&hi_plan.backend_config).unwrap();
        assert_eq!(dec_hi.kind, Stage4AttentionKind::DecodeSplitKv);
        assert_eq!(dec_hi.io_dtype, ReductionIoDType::F32);
        assert_eq!(dec_hi.requested_splits, 4);
        assert!(dec_hi.softcap);
        let hi_compiled = compile_kernel(&CompileKernelRequest {
            backend_config: hi_plan.backend_config,
            target: highest_split_req.target,
            operands: vec![
                tensor(Dtype::F32, &[4, 1, 16, 128], true),
                tensor(Dtype::F32, &[4, 512, 8, 128], true),
                tensor(Dtype::F32, &[4, 512, 8, 128], true),
                tensor(Dtype::S32, &[4], true),
            ],
            results: vec![
                tensor(Dtype::F32, &[64, 1, 4, 128], true),
                tensor(Dtype::F32, &[64, 1, 4], true),
            ],
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .unwrap();
        assert_eq!(hi_compiled.launches.len(), 1);
        assert_eq!(hi_compiled.launches[0].grid_dims, [32, 4, 1]);
        assert!(hi_compiled.launches[0].tma_descriptors.is_empty());

        let mut default_split_req = highest_split_req.clone();
        default_split_req.attrs.pop();
        default_split_req
            .attrs
            .push(("precision".into(), AttrValue::Str("default".into())));
        let PlanOutcome::Accepted(def_plan) = plan_region(&default_split_req).unwrap() else {
            panic!("expected default f32 split decode accepted");
        };
        assert_eq!(
            &def_plan.backend_config[..4],
            crate::stage4_families::MAGIC_STAGE4_FAMILIES_PLAN
        );

        let highest_direct_sinks_req = RegionPlanRequest {
            composite_name: COMPOSITE_ATTENTION_DECODE_DIRECT.into(),
            composite_version: 1,
            target: target(9, 0, true, 232_448, 132),
            operands: vec![
                tensor(Dtype::F32, &[4, 1, 16, 64], false),
                tensor(Dtype::F32, &[4, 512, 8, 64], false),
                tensor(Dtype::F32, &[4, 512, 8, 64], false),
                tensor(Dtype::S32, &[4], false),
                tensor(Dtype::F32, &[16], false),
            ],
            results: vec![
                tensor(Dtype::F32, &[4, 1, 16, 64], false),
                tensor(Dtype::F32, &[4, 16, 1], false),
            ],
            attrs: vec![
                ("mask".into(), AttrValue::Str("full".into())),
                ("scale".into(), AttrValue::F64(0.125)),
                ("page_size".into(), AttrValue::I64(0)),
                ("sinks".into(), AttrValue::Str("head".into())),
                ("precision".into(), AttrValue::Str("highest".into())),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(sinks_plan) = plan_region(&highest_direct_sinks_req).unwrap() else {
            panic!("expected highest f32 direct decode with sinks=\"head\" accepted");
        };
        assert_eq!(&sinks_plan.backend_config[..4], MAGIC_STAGE4_ATTENTION_PLAN);
        let dec_sinks = Stage4AttentionPlan::decode(&sinks_plan.backend_config).unwrap();
        assert_eq!(dec_sinks.kind, Stage4AttentionKind::DecodeDirect);
        assert_eq!(dec_sinks.io_dtype, ReductionIoDType::F32);
        assert!(dec_sinks.has_sinks);
        let sinks_compiled = compile_kernel(&CompileKernelRequest {
            backend_config: sinks_plan.backend_config,
            target: highest_direct_sinks_req.target,
            operands: vec![
                tensor(Dtype::F32, &[4, 1, 16, 64], true),
                tensor(Dtype::F32, &[4, 512, 8, 64], true),
                tensor(Dtype::F32, &[4, 512, 8, 64], true),
                tensor(Dtype::S32, &[4], true),
                tensor(Dtype::F32, &[16], true),
            ],
            results: vec![
                tensor(Dtype::F32, &[4, 1, 16, 64], true),
                tensor(Dtype::F32, &[4, 16, 1], true),
            ],
            output_aliases: Vec::new(),
            ptxas_path: None,
            scratch_dir: None,
        })
        .unwrap();
        assert_eq!(sinks_compiled.launches.len(), 1);
        assert_eq!(sinks_compiled.launches[0].grid_dims, [32, 1, 1]);
        assert!(sinks_compiled.launches[0].tma_descriptors.is_empty());

        let mut with_sources_false = highest_split_req.clone();
        with_sources_false.attrs.push(("sources".into(), AttrValue::Bool(false)));
        let PlanOutcome::Accepted(src_false_plan) = plan_region(&with_sources_false).unwrap() else {
            panic!("expected highest f32 split decode with sources=false accepted");
        };
        assert_eq!(&src_false_plan.backend_config[..4], MAGIC_STAGE4_ATTENTION_PLAN);

        // Unaligned page_size=24 with requested_block_kv=32 is rejected by vector decode and falls through to RXF4.
        let unaligned_paged_req = RegionPlanRequest {
            composite_name: COMPOSITE_ATTENTION_DECODE_DIRECT.into(),
            composite_version: 1,
            target: target(8, 0, false, 166_912, 108),
            operands: vec![
                tensor(Dtype::F32, &[2, 1, 16, 64], false),
                tensor(Dtype::F32, &[8, 24, 8, 64], false),
                tensor(Dtype::F32, &[8, 24, 8, 64], false),
                tensor(Dtype::S32, &[2], false),
                tensor(Dtype::S32, &[2, 4], false),
            ],
            results: vec![
                tensor(Dtype::F32, &[2, 1, 16, 64], false),
                tensor(Dtype::F32, &[2, 16, 1], false),
            ],
            attrs: vec![
                ("mask".into(), AttrValue::Str("full".into())),
                ("scale".into(), AttrValue::F64(0.125)),
                ("page_size".into(), AttrValue::I64(24)),
                ("requested_block_kv".into(), AttrValue::I64(32)),
                ("precision".into(), AttrValue::Str("highest".into())),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(unaligned_plan) = plan_region(&unaligned_paged_req).unwrap() else {
            panic!("expected highest f32 unaligned paged decode to fall through to RXF4");
        };
        assert_eq!(
            &unaligned_plan.backend_config[..4],
            crate::stage4_families::MAGIC_STAGE4_FAMILIES_PLAN
        );

        let mut bad_split_sinks = highest_split_req;
        bad_split_sinks.attrs.push(("sinks".into(), AttrValue::Str("head".into())));
        assert!(matches!(plan_region(&bad_split_sinks).unwrap(), PlanOutcome::Declined(_)));
    }

    /// Underfilled BF16 decode (`seq_q * gqa_ratio < 4`, e.g. `B=2, Sq=1, Hq=4, Hkv=2`) routes to FP32-accumulating
    /// vector decode (`RXA4`) across `D ∈ {64, 256}`, with/without head-major pages, 1-run `spans`, `softcap`, and
    /// `sinks="head"`, while explicit `requested_block_kv` and unsupported surfaces preserve `RXF4`.
    #[test]
    fn underfilled_bf16_paged_and_windowed_decode_routes_to_vector_rxa4() {
        let a10 = target(8, 6, false, 101_376, 72);
        let laid = |t: &TensorDesc| tensor(t.dtype, &t.dims, true);
        for d in [64u64, 256u64] {
            for paged in [false, true] {
                for has_spans in [false, true] {
                    for softcap in [false, true] {
                        for has_sinks in [false, true] {
                            let mut operands = vec![
                                tensor(Dtype::Bf16, &[2, 1, 4, d], false),
                                if paged {
                                    tensor(Dtype::Bf16, &[2, 4, 16, d], false)
                                } else {
                                    tensor(Dtype::Bf16, &[2, 32, 2, d], false)
                                },
                                if paged {
                                    tensor(Dtype::Bf16, &[2, 4, 16, d], false)
                                } else {
                                    tensor(Dtype::Bf16, &[2, 32, 2, d], false)
                                },
                            ];
                            if has_spans {
                                operands.push(tensor(Dtype::S32, &[2, 1], false));
                                operands.push(tensor(Dtype::S32, &[2, 1], false));
                            }
                            operands.push(tensor(Dtype::S32, &[2], false));
                            if paged {
                                operands.push(tensor(Dtype::S32, &[2, 2], false));
                            }
                            if has_sinks {
                                operands.push(tensor(Dtype::F32, &[4], false));
                            }
                            let mut attrs = vec![
                                ("mask".into(), AttrValue::Str("full".into())),
                                ("scale".into(), AttrValue::F64(1.0 / (d as f64).sqrt())),
                                ("accurate".into(), AttrValue::Bool(false)),
                                ("uses_pdl".into(), AttrValue::Bool(false)),
                            ];
                            if paged {
                                attrs.push(("page_size".into(), AttrValue::I64(16)));
                                attrs.push(("kv_head_major_pages".into(), AttrValue::Bool(true)));
                            }
                            if has_spans {
                                attrs.push(("spans".into(), AttrValue::Bool(true)));
                            }
                            if softcap {
                                attrs.push(("softcap".into(), AttrValue::Bool(true)));
                                attrs.push(("softcap_val".into(), AttrValue::F64(0.5)));
                            }
                            if has_sinks {
                                attrs.push(("sinks".into(), AttrValue::Str("head".into())));
                            }
                            let req = RegionPlanRequest {
                                composite_name: COMPOSITE_ATTENTION_DECODE_DIRECT.into(),
                                composite_version: 1,
                                target: a10,
                                operands,
                                results: vec![
                                    tensor(Dtype::Bf16, &[2, 1, 4, d], false),
                                    tensor(Dtype::F32, &[2, 4, 1], false),
                                ],
                                attrs,
                                has_inplace_accumulator: false,
                            };
                            let PlanOutcome::Accepted(plan) = plan_region(&req).unwrap() else {
                                panic!("expected vector plan for d={d} paged={paged} spans={has_spans} cap={softcap} sinks={has_sinks}");
                            };
                            assert_eq!(&plan.backend_config[..4], MAGIC_STAGE4_ATTENTION_PLAN);
                            let decoded = Stage4AttentionPlan::decode(&plan.backend_config).unwrap();
                            assert_eq!(decoded.has_spans, has_spans);
                            assert_eq!(decoded.kv_head_major_pages, paged);
                            assert_eq!(decoded.has_sinks, has_sinks);
                            assert_eq!(decoded.softcap, softcap);
                            assert_eq!(decoded.encode().unwrap(), plan.backend_config);

                            // Trace-time output dims (empty results) agree with full plan.
                            let mut trace_req = req.clone();
                            trace_req.results.clear();
                            assert!(crate::plan::plan_composite_output_dims(&trace_req).unwrap().is_some());

                            // Compile the representative full-featured case (D=256 paged+spans+softcap+sinks).
                            if d == 256 && paged && has_spans && softcap && has_sinks {
                                let compiled = compile_kernel(&CompileKernelRequest {
                                    backend_config: plan.backend_config,
                                    target: a10,
                                    operands: req.operands.iter().map(laid).collect(),
                                    results: req.results.iter().map(laid).collect(),
                                    output_aliases: plan.output_aliases,
                                    ptxas_path: None,
                                    scratch_dir: None,
                                })
                                .unwrap();
                                assert_eq!(compiled.launches.len(), 1);
                                assert!(compiled.launches[0].tma_descriptors.is_empty());
                            }
                        }
                    }
                }
            }
        }

        // Explicit `requested_block_kv > 0` preserves native `RXF4` tensor-core selection.
        let explicit_tc = RegionPlanRequest {
            composite_name: COMPOSITE_ATTENTION_DECODE_DIRECT.into(),
            composite_version: 1,
            target: a10,
            operands: vec![
                tensor(Dtype::Bf16, &[2, 1, 4, 256], false),
                tensor(Dtype::Bf16, &[2, 4, 16, 256], false),
                tensor(Dtype::Bf16, &[2, 4, 16, 256], false),
                tensor(Dtype::S32, &[2, 1], false),
                tensor(Dtype::S32, &[2, 1], false),
                tensor(Dtype::S32, &[2], false),
                tensor(Dtype::S32, &[2, 2], false),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[2, 1, 4, 256], false),
                tensor(Dtype::F32, &[2, 4, 1], false),
            ],
            attrs: vec![
                ("mask".into(), AttrValue::Str("full".into())),
                ("scale".into(), AttrValue::F64(0.0625)),
                ("page_size".into(), AttrValue::I64(16)),
                ("kv_head_major_pages".into(), AttrValue::Bool(true)),
                ("spans".into(), AttrValue::Bool(true)),
                ("requested_block_kv".into(), AttrValue::I64(32)),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(tc_plan) = plan_region(&explicit_tc).unwrap() else {
            panic!("explicit requested_block_kv must still plan on RXF4");
        };
        assert_eq!(&tc_plan.backend_config[..4], crate::stage4_families::MAGIC_STAGE4_FAMILIES_PLAN);
    }

    /// Blackwell BF16 underfilled GQA=3 (`Hq=24, Hkv=8, Sq=1, D=128`, head-major `page_size=64`)
    /// Blackwell BF16 underfilled GQA=3 (`Hq=24, Hkv=8, Sq=1, D=128`, head-major `page_size=64`):
    /// low-batch un-biased decode (`B=1, splits=8` or `B=8` direct) routes to striped `RXA4` vector
    /// FlashDecoding (zero TMA descriptors), while multi-wave direct (`B=64`, `512 >= 148` SMs)
    /// and `bias="band"` (even at low batch `B=8`) route to TMA-pipelined TC `RXF4`.
    #[test]
    fn blackwell_bf16_band_bias_query_sinks_decode_routes_to_vector_rxa4() {
        let b300 = target(10, 3, true, 232_448, 148);
        let laid = |t: &TensorDesc| tensor(t.dtype, &t.dims, true);
        let compile_one = |backend_config: Vec<u8>, output_aliases, req: &RegionPlanRequest| {
            compile_kernel(&CompileKernelRequest {
                backend_config,
                target: b300,
                operands: req.operands.iter().map(laid).collect(),
                results: req.results.iter().map(laid).collect(),
                output_aliases,
                ptxas_path: None,
                scratch_dir: None,
            })
            .unwrap()
        };

        let direct_req = RegionPlanRequest {
            composite_name: COMPOSITE_ATTENTION_DECODE_DIRECT.into(),
            composite_version: 1,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[8, 1, 24, 128], false),
                tensor(Dtype::Bf16, &[8, 512, 64, 128], false),
                tensor(Dtype::Bf16, &[8, 512, 64, 128], false),
                tensor(Dtype::S32, &[8, 1], false),
                tensor(Dtype::S32, &[8, 1], false),
                tensor(Dtype::S32, &[8], false),
                tensor(Dtype::S32, &[8, 512], false),
                tensor(Dtype::F32, &[8, 1, 24], false),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[8, 1, 24, 128], false),
                tensor(Dtype::F32, &[8, 24, 1], false),
            ],
            attrs: vec![
                ("mask".into(), AttrValue::Str("full".into())),
                ("scale".into(), AttrValue::F64(0.08838834764831845)),
                ("page_size".into(), AttrValue::I64(64)),
                ("kv_head_major_pages".into(), AttrValue::Bool(true)),
                ("spans".into(), AttrValue::Bool(true)),
                ("sinks".into(), AttrValue::Str("query".into())),
                ("uses_pdl".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(direct_plan) = plan_region(&direct_req).unwrap() else {
            panic!("expected direct B=8 BF16 query_sinks decode accepted on RXA4");
        };
        assert_eq!(&direct_plan.backend_config[..4], MAGIC_STAGE4_ATTENTION_PLAN);
        let dec = Stage4AttentionPlan::decode(&direct_plan.backend_config).unwrap();
        assert_eq!(dec.kind, Stage4AttentionKind::DecodeDirect);
        assert!(dec.has_sinks && dec.query_sinks && dec.band_bias.is_none());
        assert_eq!(dec.encode().unwrap(), direct_plan.backend_config);
        let compiled_direct = compile_one(direct_plan.backend_config, direct_plan.output_aliases, &direct_req);
        assert_eq!(compiled_direct.launches.len(), 1);
        assert!(compiled_direct.launches[0].tma_descriptors.is_empty());

        // Unreported `sm_count == 0` resolves via `device_facts` (148 SMs on B300) and matches explicit `sm_count = 148`.
        let unreported_sm_req = RegionPlanRequest {
            target: DeviceTarget { sm_count: 0, ..b300 },
            ..direct_req.clone()
        };
        let PlanOutcome::Accepted(unreported_plan) = plan_region(&unreported_sm_req).unwrap() else {
            panic!("expected unreported-SM B=8 BF16 decode accepted on RXA4");
        };
        assert_eq!(&unreported_plan.backend_config[..4], MAGIC_STAGE4_ATTENTION_PLAN);

        // Multi-wave Blackwell Datacenter direct decode (`B=64, Hkv=8 -> 512 >= 148 SMs`) routes to TC `RXF4`,
        // while `sm_120a` stays on vector `RXA4` (promotion scoped to measured `sm_100a`/`sm_103a`).
        let multi_wave_req = RegionPlanRequest {
            operands: vec![
                tensor(Dtype::Bf16, &[64, 1, 24, 128], false),
                tensor(Dtype::Bf16, &[8, 512, 64, 128], false),
                tensor(Dtype::Bf16, &[8, 512, 64, 128], false),
                tensor(Dtype::S32, &[64, 1], false),
                tensor(Dtype::S32, &[64, 1], false),
                tensor(Dtype::S32, &[64], false),
                tensor(Dtype::S32, &[64, 512], false),
                tensor(Dtype::F32, &[64, 1, 24], false),
            ],
            results: vec![
                tensor(Dtype::Bf16, &[64, 1, 24, 128], false),
                tensor(Dtype::F32, &[64, 24, 1], false),
            ],
            ..direct_req.clone()
        };
        let PlanOutcome::Accepted(mw_plan) = plan_region(&multi_wave_req).unwrap() else {
            panic!("expected multi-wave B=64 BF16 decode accepted on RXF4");
        };
        assert_eq!(&mw_plan.backend_config[..4], crate::stage4_families::MAGIC_STAGE4_FAMILIES_PLAN);
        let sm120_mw_req = RegionPlanRequest {
            target: DeviceTarget {
                sm_major: 12,
                sm_minor: 0,
                sm_count: 170,
                smem_per_block_optin: 101_376,
                ..b300
            },
            ..multi_wave_req
        };
        let PlanOutcome::Accepted(sm120_mw_plan) = plan_region(&sm120_mw_req).unwrap() else {
            panic!("expected SM120 B=64 BF16 decode accepted on RXA4");
        };
        assert_eq!(&sm120_mw_plan.backend_config[..4], MAGIC_STAGE4_ATTENTION_PLAN);

        let split_req = RegionPlanRequest {
            composite_name: COMPOSITE_ATTENTION_DECODE_SPLIT_KV.into(),
            composite_version: 1,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[1, 1, 24, 128], false),
                tensor(Dtype::Bf16, &[8, 512, 64, 128], false),
                tensor(Dtype::Bf16, &[8, 512, 64, 128], false),
                tensor(Dtype::S32, &[1, 1], false),
                tensor(Dtype::S32, &[1, 1], false),
                tensor(Dtype::S32, &[1], false),
                tensor(Dtype::S32, &[1, 512], false),
            ],
            results: vec![
                tensor(Dtype::F32, &[24, 1, 8, 128], false),
                tensor(Dtype::F32, &[24, 1, 8], false),
            ],
            attrs: vec![
                ("mask".into(), AttrValue::Str("full".into())),
                ("scale".into(), AttrValue::F64(0.08838834764831845)),
                ("page_size".into(), AttrValue::I64(64)),
                ("kv_head_major_pages".into(), AttrValue::Bool(true)),
                ("spans".into(), AttrValue::Bool(true)),
                ("requested_splits".into(), AttrValue::I64(8)),
                ("uses_pdl".into(), AttrValue::Bool(true)),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(split_plan) = plan_region(&split_req).unwrap() else {
            panic!("expected split B=1 BF16 decode accepted on RXA4");
        };
        assert_eq!(&split_plan.backend_config[..4], MAGIC_STAGE4_ATTENTION_PLAN);
        let dec_sp = Stage4AttentionPlan::decode(&split_plan.backend_config).unwrap();
        assert_eq!(dec_sp.kind, Stage4AttentionKind::DecodeSplitKv);
        assert!(!dec_sp.has_sinks && !dec_sp.query_sinks && dec_sp.band_bias.is_none());
        let compiled_split = compile_one(split_plan.backend_config, split_plan.output_aliases, &split_req);
        assert_eq!(compiled_split.launches.len(), 1);
        assert!(compiled_split.launches[0].tma_descriptors.is_empty());

        // Band-biased BF16 decode routes to TC `RXF4` even at low batch (`B=8`, `8 * 8 = 64 < 148 SMs`),
        // independently of the multi-wave threshold.
        let mut band_operands = direct_req.operands[..7].to_vec();
        band_operands.extend([
            tensor(Dtype::Bf16, &[8, 24, 1, 1024], false),
            tensor(Dtype::S32, &[8, 1], false),
            tensor(Dtype::F32, &[8, 1, 24], false),
        ]);
        let mut band_attrs = direct_req.attrs.clone();
        band_attrs.push(("bias".into(), AttrValue::Str("band".into())));
        let band_req = RegionPlanRequest { operands: band_operands, attrs: band_attrs, ..direct_req };
        let PlanOutcome::Accepted(band_plan) = plan_region(&band_req).unwrap() else {
            panic!("expected band-biased B=8 BF16 decode accepted on RXF4");
        };
        assert_eq!(&band_plan.backend_config[..4], crate::stage4_families::MAGIC_STAGE4_FAMILIES_PLAN);
        let compiled_band = compile_one(band_plan.backend_config, band_plan.output_aliases, &band_req);
        assert_eq!(compiled_band.launches.len(), 1);

        // Vector `Stage4AttentionPlan` wire round-trip with `BandBias` + `QuerySinks` + FP32 `Gate` remains intact.
        let vec_band = Stage4AttentionPlan {
            band_bias: Some(BandBias { width: 1024, rows: true, heads: true, queries: true, origin_rows: true, bf16: true }),
            gate: Some(Gate {
                act: GateAct::Sigmoid,
                per_head: false,
                scale: 1.0f32.to_bits(),
                keeps_ungated: false,
                dtype: ReductionIoDType::F32,
            }),
            ..dec
        };
        assert_eq!(Stage4AttentionPlan::decode(&vec_band.encode().unwrap()).unwrap(), vec_band);

        // End-to-end mixed-dtype FP32 gate with BF16 Q/K/V across:
        // 1. Vector `RXA4` `rime.attention_decode_direct` (`GQA=2, Sq=1`, `prefers_vector_decode = true`),
        // 2. Tensor-core `RXF4` `rime.attention_decode_direct` (`GQA=8, Sq=1`, gate LAST after sinks + carried),
        // 3. `rime.attention_decode_merge` (BF16 output + FP32 gate),
        // matching both full plan and `results_optional = true` probe verdicts.
        let rx_a4_gated = RegionPlanRequest {
            composite_name: COMPOSITE_ATTENTION_DECODE_DIRECT.into(),
            composite_version: 1,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[2, 1, 4, 128], false),
                tensor(Dtype::Bf16, &[2, 64, 2, 128], false),
                tensor(Dtype::Bf16, &[2, 64, 2, 128], false),
                tensor(Dtype::S32, &[2], false),
                tensor(Dtype::F32, &[4], false),
                tensor(Dtype::F32, &[2, 1, 4, 128], false),
            ],
            results: vec![tensor(Dtype::Bf16, &[2, 1, 4, 128], false), tensor(Dtype::F32, &[2, 4, 1], false)],
            attrs: vec![
                ("mask".into(), AttrValue::Str("full".into())),
                ("scale".into(), AttrValue::F64(0.08838834764831845)),
                ("sinks".into(), AttrValue::Str("head".into())),
                ("gate".into(), AttrValue::Str("sigmoid".into())),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(a4_plan) = plan_region(&rx_a4_gated).unwrap() else {
            panic!("expected BF16 Q/K/V + FP32 gate RXA4 direct decode accepted");
        };
        assert_eq!(&a4_plan.backend_config[..4], MAGIC_STAGE4_ATTENTION_PLAN);
        let a4_dec = Stage4AttentionPlan::decode(&a4_plan.backend_config).unwrap();
        assert_eq!(a4_dec.gate.map(|g| g.dtype), Some(ReductionIoDType::F32));
        assert_eq!(a4_dec.encode().unwrap(), a4_plan.backend_config);
        assert_eq!(compile_one(a4_plan.backend_config, a4_plan.output_aliases, &rx_a4_gated).launches.len(), 1);
        let a4_probe = crate::stage4_families::plan_stage4_decode_qsa_detailed(
            &RegionPlanRequest { results: Vec::new(), ..rx_a4_gated },
            true,
        )
        .unwrap();
        assert!(matches!(a4_probe.outcome, PlanOutcome::Accepted(_)));

        let rx_f4_gated = RegionPlanRequest {
            composite_name: COMPOSITE_ATTENTION_DECODE_DIRECT.into(),
            composite_version: 1,
            target: b300,
            operands: vec![
                tensor(Dtype::Bf16, &[2, 1, 16, 128], false),
                tensor(Dtype::Bf16, &[2, 256, 2, 128], false),
                tensor(Dtype::Bf16, &[2, 256, 2, 128], false),
                tensor(Dtype::S32, &[2], false),
                tensor(Dtype::F32, &[16], false),
                tensor(Dtype::F32, &[2, 16, 1], false),
                tensor(Dtype::F32, &[2, 16, 1], false),
                tensor(Dtype::F32, &[2, 1, 16, 128], false),
                tensor(Dtype::F32, &[2, 1, 16, 128], false),
            ],
            results: vec![tensor(Dtype::Bf16, &[2, 1, 16, 128], false), tensor(Dtype::F32, &[2, 16, 1], false)],
            attrs: vec![
                ("mask".into(), AttrValue::Str("full".into())),
                ("scale".into(), AttrValue::F64(0.08838834764831845)),
                ("sinks".into(), AttrValue::Str("head".into())),
                ("initial".into(), AttrValue::Str("carried_values".into())),
                ("gate".into(), AttrValue::Str("sigmoid".into())),
                ("output_scale".into(), AttrValue::F64(0.5)),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(f4_plan) = plan_region(&rx_f4_gated).unwrap() else {
            panic!("expected BF16 Q/K/V + FP32 gate + carried RXF4 direct decode accepted");
        };
        assert_eq!(&f4_plan.backend_config[..4], crate::stage4_families::MAGIC_STAGE4_FAMILIES_PLAN);
        let f4_dec = crate::stage4_families::Stage4FamilyPlan::decode(&f4_plan.backend_config).unwrap();
        assert_eq!(f4_dec.encode(), f4_plan.backend_config);
        assert_eq!(compile_one(f4_plan.backend_config, f4_plan.output_aliases, &rx_f4_gated).launches.len(), 1);
        let f4_probe = crate::stage4_families::plan_stage4_decode_qsa_detailed(
            &RegionPlanRequest { results: Vec::new(), ..rx_f4_gated.clone() },
            true,
        )
        .unwrap();
        assert!(matches!(f4_probe.outcome, PlanOutcome::Accepted(_)));

        let merge_f32_gate = RegionPlanRequest {
            composite_name: COMPOSITE_ATTENTION_DECODE_MERGE.into(),
            composite_version: 1,
            target: b300,
            operands: vec![
                tensor(Dtype::F32, &[32, 1, 4, 128], false),
                tensor(Dtype::F32, &[32, 1, 4], false),
                tensor(Dtype::F32, &[16], false),
                tensor(Dtype::F32, &[2, 1, 16, 128], false),
            ],
            results: vec![tensor(Dtype::Bf16, &[32, 1, 128], false), tensor(Dtype::F32, &[32, 1], false)],
            attrs: vec![
                ("sinks".into(), AttrValue::Str("head".into())),
                ("gate".into(), AttrValue::Str("sigmoid".into())),
            ],
            has_inplace_accumulator: false,
        };
        let PlanOutcome::Accepted(m_plan) = plan_region(&merge_f32_gate).unwrap() else {
            panic!("expected BF16 output + FP32 gate decode_merge accepted");
        };
        let m_dec = Stage4AttentionPlan::decode(&m_plan.backend_config).unwrap();
        assert_eq!(m_dec.io_dtype, ReductionIoDType::Bf16);
        assert_eq!(m_dec.gate.map(|g| g.dtype), Some(ReductionIoDType::F32));
        assert_eq!(compile_one(m_plan.backend_config, m_plan.output_aliases, &merge_f32_gate).launches.len(), 1);

        // Legacy wire compatibility (`dt_bits == 0` decodes to `io_dtype` / Q dtype for F16 & F32, while
        // distinct dtypes round-trip canonically on both RXA4 and RXF4).
        for (io_dt, gate_dt) in [
            (ReductionIoDType::F16, ReductionIoDType::F16),
            (ReductionIoDType::F32, ReductionIoDType::F32),
            (ReductionIoDType::F16, ReductionIoDType::F32),
            (ReductionIoDType::F32, ReductionIoDType::Bf16),
        ] {
            let legacy_merge = Stage4AttentionPlan {
                io_dtype: io_dt,
                gate: Some(Gate {
                    act: GateAct::Sigmoid,
                    per_head: false,
                    scale: 1.0f32.to_bits(),
                    keeps_ungated: false,
                    dtype: gate_dt,
                }),
                ..m_dec.clone()
            };
            let bytes = legacy_merge.encode().unwrap();
            let round = Stage4AttentionPlan::decode(&bytes).unwrap();
            assert_eq!(round, legacy_merge);
            // Verify `dt_bits == 0` whenever `gate_dt == io_dt` (legacy wire layout).
            let gate_byte = bytes[bytes.len() - 5];
            assert_eq!((gate_byte >> 5) & 3 == 0, gate_dt == io_dt);
        }
        // RXF4 F16 Q/K/V + F16 gate uses legacy `dt_bits == 0`, while F16 Q/K/V + F32 gate encodes override `3`.
        let rxf4_f16_req = RegionPlanRequest {
            operands: vec![
                tensor(Dtype::F16, &[2, 1, 16, 128], false),
                tensor(Dtype::F16, &[2, 256, 2, 128], false),
                tensor(Dtype::F16, &[2, 256, 2, 128], false),
                tensor(Dtype::S32, &[2], false),
                tensor(Dtype::F16, &[2, 1, 16, 128], false),
            ],
            results: vec![tensor(Dtype::F16, &[2, 1, 16, 128], false), tensor(Dtype::F32, &[2, 16, 1], false)],
            attrs: vec![
                ("mask".into(), AttrValue::Str("full".into())),
                ("scale".into(), AttrValue::F64(0.08838834764831845)),
                ("gate".into(), AttrValue::Str("sigmoid".into())),
            ],
            ..rx_f4_gated
        };
        let PlanOutcome::Accepted(f16_plan) = plan_region(&rxf4_f16_req).unwrap() else {
            panic!("expected RXF4 F16 + F16 gate accepted");
        };
        let f16_dec = crate::stage4_families::Stage4FamilyPlan::decode(&f16_plan.backend_config).unwrap();
        assert_eq!(f16_dec.encode(), f16_plan.backend_config);
        assert_eq!(
            (f16_plan.backend_config[f16_plan.backend_config.len() - 5] >> 6) & 3,
            0,
            "same-dtype F16 gate must emit legacy dt_bits == 0"
        );
    }
}
