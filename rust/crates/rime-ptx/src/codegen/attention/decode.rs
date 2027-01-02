//! Stage 4 vector FlashDecoding (split, direct and their merge) across every NVIDIA generation (`sm_80`..`sm_120a`).
//! Tensor cores decode on the prefill forward over a cache (`AttentionSurface::cache`, where `derive_attention_plan` plans
//! on it, `AttentionCodegenSpec::decoding`); these kernels take what no tensor core multiplies, as `f32`.
//!
//! - **Vectorized `LDG.E.128` KV-Once GQA-Packed (including absorbed MLA `576/512`):**
//!   Stages `g_blk = plan.gqa_group_tile` (`1..=16`) query heads into SMEM ONCE and streams each
//!   K/V token from HBM **EXACTLY ONCE per `g_blk` heads** using 128-bit `ld.global.v4.b32`
//!   (`LDG.E.128`) whenever `(D * elem_bytes) % 16 == 0` (exact scalar fallback otherwise).
//! - **`emit_flash_decode_direct_ptx` (`DecodeDirect`, `kv_splits = 1`):**
//!   Fuses final normalization + direct narrow `BF16`/`F16`/`F32` `out[B, Sq, Hq, Dv]` + `lse[B, Hq, Sq]`
//!   storage into ONE launch (eliminating FP32 partial buffers, extra merge launches, and cast/D2D
//!   storms on 64K B300 `slots=1` decode).
//! - **`emit_flash_decode_merge_ptx` (`DecodeMerge`):**
//!   Deterministic LSE split reduction upgraded to `LDG.E.128` (`ld.global.v4.f32`) + vectorized
//!   output stores (`st.global.v2.b32` / `st.global.v4.f32`) when `Dv % 4 == 0`.

use crate::codegen::inst::{PtxStmt as Line, PtxInst as Typed, ScalarOp as Alu, self as ins, register as vreg_op, immediate as imm, EmitPtx as _};
use crate::codegen::ir::PtxType as PtxTy;
use crate::codegen::cute::schedule::builder::block_kernel;
use rime_facts::TargetSm;

use crate::codegen::abi::{
    DimConstraint, FormalKernelAbi, GridDimRule, ScalarParamRule, dtype_bit,
};
use crate::codegen::certify::{EmitError, certify_kernel};
use crate::codegen::cute::schedule::builder::{
    KernelAbiBuilder, buf_spec_1d, buf_spec_2d, buf_spec_3d, buf_spec_4d, buf_spec_slice,
    emit_load_global_ptr, emit_load_global_ptrs, emit_load_u32_params,
};
use crate::codegen::ratchet::Emitter;
use crate::codegen::attention::plan::{
    AttentionLaunchPlan, AttentionPlanError, AttentionPlanRequest,
    AttentionScheduleKind, decode_merge_smem_bytes, derive_vector_decode_plan,
};
use crate::codegen::attention::{
    AttentionMask, BandBias, Carried, Gate, GateAct, Sinks, attention_mask_tag,
    emit_softcap_prologue_f32, emit_softcap_tanh_f32, surface,
};
use crate::codegen::gemm::plan::PARTS_MERGED_AT_ONCE;
use crate::codegen::ir::{GeneratedKernel, PtxKernel, PtxParam, PtxRegDecl, PtxType};
use crate::codegen::legalize::{IsaRequest, LegalizedIsaPlan, NvidiaTargetFacts, legalize_nvidia_request_with_facts};
use crate::codegen::reduction::ReductionIoDType;
use crate::codegen::rows::primitives::{
    ReduceOp, emit_block_reduce_f32, emit_scalar_load_to_f32, emit_scalar_store_from_f32,
    emit_warp_reduce_f32, io_to_buffer_dtype,
};
use crate::codegen::tma::BufferDType;

/// Complete specification for Stage 4 FlashDecoding (`SplitKv`, `Direct`, or `Merge`) kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlashDecodeSpec {
    pub target_sm: TargetSm,
    pub io_dtype: ReductionIoDType,
    pub req: AttentionPlanRequest,
    /// When `true` with `req.page_size > 0`, reads head-major paged KV pools
    /// `[Hkv, num_pages, page_size, D]` directly without transposing (otherwise reads
    /// page-major `[num_pages, page_size, Hkv, D]`).
    pub kv_head_major_pages: bool,
    /// When `true`, reads per-query 1-run key spans `span_start[B, Sq]` and `span_end[B, Sq]`
    /// (S32, placed immediately after `V` and before `kv_lens`) and intersects each query's
    /// KV range with `[max(0, start), max(0, end))`.
    pub has_spans: bool,
}

/// Extended surface options for Stage 4 vector FlashDecoding (`DecodeDirect` and `DecodeSplitKv`):
/// per-query sinks (`[B, Sq, Hq]`), additive `BandBias` (`[B|1, Hq|1, Sq|1, width]` F32 or BF16),
/// and an optional direct-decode output `Gate` (`[B, Sq, Hq, Dv|1]` in its own `gate.dtype`, applied
/// in FP32 before single rounding to `io_dtype`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct FlashDecodeOptions {
    pub query_sinks: bool,
    pub band_bias: Option<BandBias>,
    pub gate: Option<Gate>,
}

fn gate_spec_tag(gate: Option<Gate>) -> String {
    match gate {
        Some(gate) => format!(
            "_g{}{}_{}_s{:08x}",
            match gate.act {
                GateAct::Sigmoid => "sig",
                GateAct::Silu => "silu",
                GateAct::Softplus => "sp",
                GateAct::Softplus2 => "sp2",
            },
            if gate.per_head { "h" } else { "e" },
            gate.dtype.tag(),
            gate.scale,
        ),
        None => String::new(),
    }
}

/// Emits 16B-vectorized (`LDG.E.128`) unpack of 4× `b32` words (`src[0..4]`) into FP32
/// registers (`%f_u0..%f_u7` for BF16/F16, `%f_u0..%f_u3` for F32).
fn emit_unpack_ldg128_to_f32_from(body: &mut Vec<Line>, io_dtype: ReductionIoDType, src: [&str; 4]) {
    match io_dtype {
        ReductionIoDType::F32 => {
            for (i, reg) in src.into_iter().enumerate() {
                body.emit(Line::scalar(Alu::MovB32, &format!("%f_u{i}"), [vreg_op(reg)]));
            }
        }
        ReductionIoDType::Bf16 => {
            // Exact IEEE BF16 -> FP32 via bit shifts (zero `cvt` latency, universal sm_80..sm_120a).
            for (i, reg) in src.into_iter().enumerate() {
                let lo = i * 2;
                let hi = lo + 1;
                body.emit(Line::scalar(Alu::ShlB32, "%r_u0", [vreg_op(reg), imm(16)]));
                body.emit(Line::scalar(Alu::MovB32, &format!("%f_u{lo}"), [vreg_op("%r_u0")]));
                body.emit(Line::scalar(Alu::AndB32, "%r_u0", [vreg_op(reg), ins::Operand::Imm(ins::Imm::Hex(0xFFFF0000))]));
                body.emit(Line::scalar(Alu::MovB32, &format!("%f_u{hi}"), [vreg_op("%r_u0")]));
            }
        }
        ReductionIoDType::F16 => {
            for (i, reg) in src.into_iter().enumerate() {
                let lo = i * 2;
                let hi = lo + 1;
                body.emit(Line::scalar(Alu::CvtU16U32, "%h0", [vreg_op(reg)]));
                body.emit(Line::scalar(Alu::CvtF32F16, &format!("%f_u{lo}"), [vreg_op("%h0")]));
                body.emit(Line::scalar(Alu::ShrU32, "%r_u0", [vreg_op(reg), imm(16)]));
                body.emit(Line::scalar(Alu::CvtU16U32, "%h0", [vreg_op("%r_u0")]));
                body.emit(Line::scalar(Alu::CvtF32F16, &format!("%f_u{hi}"), [vreg_op("%h0")]));
            }
        }
    }
}

/// Emits 16B-vectorized (`LDG.E.128`) unpack of 4× `b32` words (`%r_v0..%r_v3`) into FP32
/// registers (`%f_u0..%f_u7` for BF16/F16, `%f_u0..%f_u3` for F32).
pub(super) fn emit_unpack_ldg128_to_f32(body: &mut Vec<Line>, io_dtype: ReductionIoDType) {
    emit_unpack_ldg128_to_f32_from(body, io_dtype, ["%r_v0", "%r_v1", "%r_v2", "%r_v3"]);
}

/// Emits GQA-packed FlashDecoding Split-KV kernel (`[B, Sq, Hq, Dqk]` × `[B/P, Skv, Hkv, Dqk/Dv]` ->
/// FP32 `partial_o[B*Hq, Sq, splits, Dv]` + `partial_lse[B*Hq, Sq, splits]`).
pub fn emit_flash_decode_split_kv_ptx(
    spec: FlashDecodeSpec,
) -> Result<GeneratedKernel, EmitError<AttentionPlanError>> {
    let facts =
        NvidiaTargetFacts::for_sm(spec.target_sm).map_err(AttentionPlanError::Legalize)?;
    emit_flash_decode_split_kv_ptx_with_facts(spec, facts)
}

/// Emission-free ISA plan, launch geometry, and formal launch ABI shared by Stage 4 FlashDecoding
/// and FlashDecoding plan-only admission and compile-time PTX emission.
#[derive(Debug, Clone)]
pub struct PlannedAttentionKernel {
    pub target_sm: TargetSm,
    pub isa_plan: LegalizedIsaPlan,
    pub launch_plan: AttentionLaunchPlan,
    pub tmem_columns: u32,
    pub threads_per_block: u32,
    pub formal_abi: FormalKernelAbi,
    pub(crate) kernel_name: String,
    pub(crate) params: Vec<PtxParam>,
}

/// Legalizes a Stage 4 attention ISA request against caller-supplied `facts`, enforcing
/// `facts.target_sm == req.target_sm`.
pub(crate) fn legalize_attention_request(
    req: IsaRequest,
    facts: NvidiaTargetFacts,
) -> Result<LegalizedIsaPlan, AttentionPlanError> {
    if facts.target_sm != req.target_sm {
        return Err(AttentionPlanError::TileUnsupportedOnFamily);
    }
    legalize_nvidia_request_with_facts(req, facts).map_err(AttentionPlanError::Legalize)
}

/// Plans GQA-packed FlashDecoding Split-KV kernel using caller-supplied hardware facts without
/// emitting PTX or running `audit_protocol`.
pub fn plan_flash_decode_split_kv_with_facts(
    spec: FlashDecodeSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedAttentionKernel, AttentionPlanError> {
    plan_flash_decode_split_kv_with_options(spec, FlashDecodeOptions::default(), facts)
}

pub fn plan_flash_decode_split_kv_with_options(
    spec: FlashDecodeSpec,
    opts: FlashDecodeOptions,
    facts: NvidiaTargetFacts,
) -> Result<PlannedAttentionKernel, AttentionPlanError> {
    if !matches!(spec.req.kind, AttentionScheduleKind::DecodeSplitKv)
        || facts.target_sm != spec.target_sm
    {
        return Err(AttentionPlanError::TileUnsupportedOnFamily);
    }
    plan_flash_decode_core(spec, opts, facts, false)
}

/// Emits GQA-packed FlashDecoding Split-KV kernel using caller-supplied hardware facts.
pub fn emit_flash_decode_split_kv_ptx_with_facts(
    spec: FlashDecodeSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<AttentionPlanError>> {
    emit_flash_decode_split_kv_ptx_with_options(spec, FlashDecodeOptions::default(), facts)
}

pub fn emit_flash_decode_split_kv_ptx_with_options(
    spec: FlashDecodeSpec,
    opts: FlashDecodeOptions,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<AttentionPlanError>> {
    if !matches!(spec.req.kind, AttentionScheduleKind::DecodeSplitKv)
        || facts.target_sm != spec.target_sm
    {
        return Err(AttentionPlanError::TileUnsupportedOnFamily.into());
    }
    emit_flash_decode_core(spec, opts, facts, false)
}

/// Emits fused single-launch direct FlashDecoding kernel (`kv_splits = 1`, direct normalized
/// `out[B, Sq, Hq, Dv]` (`io_dtype`) + `lse[B, Hq, Sq]` (`F32`) with zero FP32 partial workspace
/// and zero merge launch).
pub fn emit_flash_decode_direct_ptx(
    spec: FlashDecodeSpec,
) -> Result<GeneratedKernel, EmitError<AttentionPlanError>> {
    let facts =
        NvidiaTargetFacts::for_sm(spec.target_sm).map_err(AttentionPlanError::Legalize)?;
    emit_flash_decode_direct_ptx_with_facts(spec, facts)
}

/// Plans fused single-launch direct FlashDecoding kernel using caller-supplied hardware facts
/// without emitting PTX or running `audit_protocol`.
pub fn plan_flash_decode_direct_with_facts(
    spec: FlashDecodeSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedAttentionKernel, AttentionPlanError> {
    plan_flash_decode_direct_with_options(spec, FlashDecodeOptions::default(), facts)
}

pub fn plan_flash_decode_direct_with_options(
    spec: FlashDecodeSpec,
    opts: FlashDecodeOptions,
    facts: NvidiaTargetFacts,
) -> Result<PlannedAttentionKernel, AttentionPlanError> {
    if !matches!(spec.req.kind, AttentionScheduleKind::DecodeDirect)
        || facts.target_sm != spec.target_sm
    {
        return Err(AttentionPlanError::TileUnsupportedOnFamily);
    }
    plan_flash_decode_core(spec, opts, facts, true)
}

/// Emits fused single-launch direct FlashDecoding kernel using caller-supplied hardware facts.
pub fn emit_flash_decode_direct_ptx_with_facts(
    spec: FlashDecodeSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<AttentionPlanError>> {
    emit_flash_decode_direct_ptx_with_options(spec, FlashDecodeOptions::default(), facts)
}

pub fn emit_flash_decode_direct_ptx_with_options(
    spec: FlashDecodeSpec,
    opts: FlashDecodeOptions,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<AttentionPlanError>> {
    if !matches!(spec.req.kind, AttentionScheduleKind::DecodeDirect)
        || facts.target_sm != spec.target_sm
    {
        return Err(AttentionPlanError::TileUnsupportedOnFamily.into());
    }
    emit_flash_decode_core(spec, opts, facts, true)
}

/// Shared emission-free planner for both `DecodeSplitKv` (`is_direct = false`) and
/// `DecodeDirect` (`is_direct = true`).
fn decode_request(
    target_sm: TargetSm, io_dtype: ReductionIoDType, threads: u32,
    stages: u32, smem_bytes: u32, tmem_columns: u32, uses_pdl: bool,
) -> IsaRequest {
    IsaRequest {
        target_sm, mma_dtype: io_dtype.to_mma_dtype(), tile_m: 16, tile_n: 8, tile_k: 16,
        stages, smem_bytes, tmem_columns, threads_per_block: threads, cluster_ctas: 1,
        allow_nonportable_cluster: false, uses_tma: false, uses_mma: false, uses_cta_group_2: false,
        uses_clc: false, uses_pdl,
    }
}

fn plan_flash_decode_core(
    spec: FlashDecodeSpec,
    opts: FlashDecodeOptions,
    facts: NvidiaTargetFacts,
    is_direct: bool,
) -> Result<PlannedAttentionKernel, AttentionPlanError> {
    if spec.req.dtype != spec.io_dtype.to_mma_dtype() {
        return Err(AttentionPlanError::UnsupportedDTypeOnTarget);
    }
    if opts.query_sinks && !spec.req.has_sinks {
        return Err(AttentionPlanError::TileUnsupportedOnFamily);
    }
    if opts.band_bias.is_some_and(|b| b.width == 0) {
        return Err(AttentionPlanError::InvalidDimensions);
    }
    if opts.gate.is_some_and(|gate| !is_direct || gate.keeps_ungated || !f32::from_bits(gate.scale).is_finite()) {
        return Err(AttentionPlanError::InvalidDimensions);
    }
    let plan = derive_vector_decode_plan(spec.req, facts)?;
    let req = spec.req;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let threads = plan.threads_per_block;
    let is_paged = plan.page_size > 0;
    if spec.kv_head_major_pages && !is_paged {
        return Err(AttentionPlanError::InvalidPageAlignment);
    }
    let mask_tag = attention_mask_tag(req.mask);
    let mode_tag = if is_direct { "direct" } else { "split" };
    let hm_tag = if spec.kv_head_major_pages { "_hm" } else { "" };
    let spn_tag = if spec.has_spans { "_spn" } else { "" };
    let sink_tag = if !req.has_sinks {
        ""
    } else if opts.query_sinks {
        "_qsnk"
    } else {
        "_sink"
    };
    let band_tag = match opts.band_bias {
        None => String::new(),
        Some(bb) => format!(
            "_band{}_{}{}{}{}{}",
            bb.width,
            u8::from(bb.rows),
            u8::from(bb.heads),
            u8::from(bb.queries),
            u8::from(bb.origin_rows),
            if bb.bf16 { "b" } else { "f" },
        ),
    };

    let gate_tag = gate_spec_tag(opts.gate);

    let spec_key = format!(
        "rime_attn_decode_{mode_tag}{hm_tag}{spn_tag}_{}_hkv{}_gqa{}_gt{}_dqk{}_dv{}_sp{}_pg{}_{}{}{}{}{}{}{}_{}",
        spec.io_dtype.tag(),
        req.num_kv_heads,
        plan.gqa_ratio,
        plan.gqa_group_tile,
        req.head_dim,
        req.value_dim,
        plan.kv_splits,
        plan.page_size,
        mask_tag,
        if req.softcap { "_cap" } else { "" },
        sink_tag,
        band_tag,
        gate_tag,
        if req.accurate { "_acc" } else { "" },
        if req.uses_pdl { "_pdl" } else { "" },
        arch,
    );
    let kernel_name = crate::codegen::ir::kernel_symbol(
        &format!("rime_attn_decode_{}", spec.io_dtype.tag()),
        &spec_key,
    );

    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let f32_mask = dtype_bit(BufferDType::F32);
    let s32_mask = dtype_bit(BufferDType::S32);
    let d_any = DimConstraint::AnyPos;
    let eq_b = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let eq_sq = DimConstraint::EqArgDim { arg: 0, dim: 1 };
    let eq_hq = DimConstraint::EqArgDim { arg: 0, dim: 2 };
    let eq_dqk = DimConstraint::EqArgDim { arg: 0, dim: 3 };
    let eq_dv = DimConstraint::EqArgDim { arg: 2, dim: 3 };

    let mut abi = KernelAbiBuilder::new(20);
    abi.push_device_arg("p_q", buf_spec_4d(io_mask, d_any, d_any, DimConstraint::Fixed(req.num_q_heads.into()), DimConstraint::Fixed(req.head_dim.into())));
    let mut k_spec = if is_paged && spec.kv_head_major_pages {
        buf_spec_4d(io_mask, DimConstraint::Fixed(req.num_kv_heads.into()), d_any, DimConstraint::Fixed(plan.page_size.into()), eq_dqk)
    } else {
        buf_spec_4d(io_mask, if is_paged { d_any } else { eq_b }, if is_paged { DimConstraint::Fixed(plan.page_size.into()) } else { d_any }, DimConstraint::Fixed(req.num_kv_heads.into()), eq_dqk)
    };
    k_spec.same_dtype_as_arg = Some(0);
    abi.push_device_arg("p_k", k_spec);
    let mut v_spec = if is_paged && spec.kv_head_major_pages {
        buf_spec_4d(io_mask, DimConstraint::Fixed(req.num_kv_heads.into()), DimConstraint::EqArgDim { arg: 1, dim: 1 }, DimConstraint::Fixed(plan.page_size.into()), DimConstraint::Fixed(req.value_dim.into()))
    } else {
        buf_spec_4d(io_mask, if is_paged { DimConstraint::EqArgDim { arg: 1, dim: 0 } } else { eq_b }, DimConstraint::EqArgDim { arg: 1, dim: 1 }, DimConstraint::Fixed(req.num_kv_heads.into()), DimConstraint::Fixed(req.value_dim.into()))
    };
    v_spec.same_dtype_as_arg = Some(0);
    abi.push_device_arg("p_v", v_spec);

    if spec.has_spans {
        for name in ["p_span_start", "p_span_end"] {
            abi.push_device_arg(name, buf_spec_2d(s32_mask, eq_b, eq_sq));
        }
    }
    abi.push_device_arg("p_kv_lens", buf_spec_1d(s32_mask, eq_b));
    let pt_arg = if is_paged {
        abi.push_device_arg("p_page_table", buf_spec_2d(s32_mask, eq_b, d_any))
    } else {
        0
    };
    if let Some(bb) = opts.band_bias {
        let own = |yes: bool, dim: DimConstraint| if yes { dim } else { DimConstraint::Fixed(1) };
        let b_mask = if bb.bf16 { dtype_bit(BufferDType::Bf16) } else { f32_mask };
        abi.push_device_arg("p_bias", buf_spec_4d(b_mask, own(bb.rows, eq_b), own(bb.heads, eq_hq), own(bb.queries, eq_sq), DimConstraint::Fixed(bb.width.into())));
        abi.push_device_arg("p_band_origins", buf_spec_2d(s32_mask, own(bb.origin_rows, eq_b), eq_sq));
    }
    if req.has_sinks {
        abi.push_device_arg("p_sinks", if opts.query_sinks { buf_spec_3d(f32_mask, eq_b, eq_sq, eq_hq) } else { buf_spec_1d(f32_mask, eq_hq) });
    }
    if let Some(gate) = opts.gate {
        let gate_mask = dtype_bit(io_to_buffer_dtype(gate.dtype));
        abi.push_device_arg("p_gate", buf_spec_4d(gate_mask, eq_b, eq_sq, eq_hq, DimConstraint::Fixed(u64::from(if gate.per_head { 1 } else { req.value_dim }))));
    }
    let bh_dim = DimConstraint::MulDivArgDim { arg: 0, dim: 0, mul: req.num_q_heads as u16, div: 1 };
    if is_direct {
        let mut out_spec = buf_spec_4d(io_mask, eq_b, eq_sq, eq_hq, eq_dv);
        out_spec.same_dtype_as_arg = Some(0);
        abi.push_ret("p_po", out_spec);
        abi.push_ret("p_plse", buf_spec_3d(f32_mask, eq_b, eq_hq, eq_sq));
    } else {
        abi.push_ret("p_po", buf_spec_4d(f32_mask, bh_dim, eq_sq, DimConstraint::Fixed(plan.kv_splits.into()), eq_dv));
        abi.push_ret("p_plse", buf_spec_3d(f32_mask, bh_dim, eq_sq, DimConstraint::Fixed(plan.kv_splits.into())));
    }
    abi.push_scalar_u32s(&[
        ("p_batch", ScalarParamRule::EqArgDim { arg: 0, dim: 0 }),
        ("p_seq_q", ScalarParamRule::EqArgDim { arg: 0, dim: 1 }),
        ("p_kv_stride", if is_paged && spec.kv_head_major_pages { ScalarParamRule::EqArgDim { arg: 1, dim: 2 } } else { ScalarParamRule::EqArgDim { arg: 1, dim: 1 } }),
        ("p_max_pages", if is_paged { ScalarParamRule::EqArgDim { arg: pt_arg, dim: 1 } } else { ScalarParamRule::Fixed(0) }),
        ("p_num_pages", if is_paged && spec.kv_head_major_pages { ScalarParamRule::EqArgDim { arg: 1, dim: 1 } } else { ScalarParamRule::EqArgDim { arg: 1, dim: 0 } }),
    ]);
    abi.push_scalar_f32("p_scale_log2e", ScalarParamRule::Any);
    abi.push_scalar_f32("p_softcap", ScalarParamRule::Any);
    let (params, formal_abi) = abi.finish(
        (
            threads,
            1,
            [
                GridDimRule::CeilDivArgDim { arg: 0, dim: 0, div: 1, mul: req.num_kv_heads },
                GridDimRule::Fixed(plan.kv_splits),
                GridDimRule::EqArgDim { arg: 0, dim: 1 },
            ],
            plan.smem_bytes,
        ),
        false,
        Vec::new(),
    );

    let legalize_req = decode_request(spec.target_sm, spec.io_dtype, threads, plan.stages, plan.smem_bytes, plan.tmem_columns, req.uses_pdl);
    let isa_plan = legalize_attention_request(legalize_req, facts)?;
    Ok(PlannedAttentionKernel {
        target_sm: spec.target_sm,
        isa_plan,
        launch_plan: plan,
        tmem_columns: plan.tmem_columns,
        threads_per_block: threads,
        formal_abi,
        kernel_name,
        params,
    })
}

fn emit_flash_decode_core(
    spec: FlashDecodeSpec,
    opts: FlashDecodeOptions,
    facts: NvidiaTargetFacts,
    is_direct: bool,
) -> Result<GeneratedKernel, EmitError<AttentionPlanError>> {
    let planned = plan_flash_decode_core(spec, opts, facts, is_direct)?;
    let plan = planned.launch_plan;
    let kernel = build_vec_gqa_decode_kernel(spec, opts, plan, facts, planned.kernel_name, planned.params, is_direct);
    certify_kernel(
        Emitter::Decode,
        facts,
        planned.isa_plan,
        planned.tmem_columns,
        kernel,
        planned.formal_abi,
    )
}

/// Emits shared decode prologue: loads parameters, derives `(b, hkv, sp, qi)`, clamps `kv_len`,
/// applies causal/sliding-window mask, and computes split KV range `[%r_kstart, %r_kend)`.
fn emit_decode_common_prologue(
    body: &mut Vec<Line>,
    req: AttentionPlanRequest,
    plan: AttentionLaunchPlan,
    has_spans: bool,
    band_bias: Option<BandBias>,
) {
    let is_paged = plan.page_size > 0;
    let h_kv = req.num_kv_heads;
    let splits = plan.kv_splits;
    if req.uses_pdl {
        body.emit(Line::instruction(Typed::DependencyWait));
    }
    emit_load_global_ptrs(body, &[("%rd_q", "p_q"), ("%rd_k", "p_k"), ("%rd_v", "p_v")]);
    if has_spans {
        emit_load_global_ptrs(body, &[("%rd_sstart", "p_span_start"), ("%rd_send", "p_span_end")]);
    }
    emit_load_global_ptr(body, "%rd_lens", "p_kv_lens");
    if is_paged {
        emit_load_global_ptr(body, "%rd_pt", "p_page_table");
    }
    if band_bias.is_some() {
        emit_load_global_ptrs(body, &[("%rd_bias", "p_bias"), ("%rd_band_o", "p_band_origins")]);
    }
    if req.has_sinks {
        emit_load_global_ptr(body, "%rd_sinks", "p_sinks");
    }
    emit_load_global_ptrs(body, &[("%rd_po", "p_po"), ("%rd_plse", "p_plse")]);
    emit_load_u32_params(
        body,
        &[("%r_B", "p_batch"), ("%r_Sq", "p_seq_q"), ("%r_kv_str", "p_kv_stride"), ("%r_max_pg", "p_max_pages"), ("%r_num_pg", "p_num_pages")],
    );
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::F32, dst: vec!["%f_scale".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_scale_log2e".into()), offset: 0 } }));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::F32, dst: vec!["%f_cap".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_softcap".into()), offset: 0 } }));

    body.emit(Line::scalar(Alu::MovU32, "%r_tid", [ins::Operand::Special(ins::SpecialReg::Tid(ins::Axis::X))]));
    body.emit(Line::scalar(Alu::AndB32, "%r_lane", [vreg_op("%r_tid"), imm(31)]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_warp", [vreg_op("%r_tid"), imm(5)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_bkv", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::X))]));
    body.emit(Line::scalar(Alu::MovU32, "%r_sp", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::Y))]));
    body.emit(Line::scalar(Alu::MovU32, "%r_qi", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::Z))]));
    body.emit(Line::scalar(Alu::DivU32, "%r_b", [vreg_op("%r_bkv"), imm(h_kv.into())]));
    body.emit(Line::scalar(Alu::RemU32, "%r_hkv", [vreg_op("%r_bkv"), imm(h_kv.into())]));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_oob", [vreg_op("%r_b"), vreg_op("%r_B")]));
    body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: "L_EXIT".into() }));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_oob", [vreg_op("%r_qi"), vreg_op("%r_Sq")]));
    body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: "L_EXIT".into() }));
    if let Some(bb) = band_bias {
        if bb.origin_rows {
            emit_row(body, "%r_b", &[(vreg_op("%r_Sq"), "%r_qi")]);
            emit_row_address(body, "%rd_ptr", "%rd_band_o", 4);
        } else {
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_qi"), imm(4)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_band_o"), vreg_op("%rd_off")]));
        }
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_band_o".into()], addr: ins::Addr::from("%rd_ptr") }));
    }
    if req.softcap {
        emit_softcap_prologue_f32(body, "%f_scale", "%f_cap", req.accurate);
    }

    // Clamp `kv_len = kv_lens[b]` to what the cache can hold: no negative S32, and at most `kv_stride`
    // rows or a whole row of the page table.
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_b"), imm(4)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_lens"), vreg_op("%rd_off")]));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_kv_len".into()], addr: ins::Addr::from("%rd_ptr") }));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_tmp", [vreg_op("%r_kv_len"), ins::Operand::Imm(ins::Imm::Hex(0x80000000))]));
    body.emit(Line::scalar(Alu::SelpU32, "%r_kv_len", [imm(0), vreg_op("%r_kv_len"), vreg_op("%p_tmp")]));
    if is_paged {
        body.emit(Line::scalar(Alu::MulLoU32, "%r_tmp", [vreg_op("%r_max_pg"), imm(plan.page_size.into())]));
        body.emit(Line::scalar(Alu::MinU32, "%r_kv_len", [vreg_op("%r_kv_len"), vreg_op("%r_tmp")]));
    } else {
        body.emit(Line::scalar(Alu::MinU32, "%r_kv_len", [vreg_op("%r_kv_len"), vreg_op("%r_kv_str")]));
    }
    body.emit(Line::scalar(Alu::MovU32, "%r_klo", [imm(0)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_khi", [vreg_op("%r_kv_len")]));
    match req.mask {
        AttentionMask::Full => {}
        AttentionMask::Causal => {
            body.emit(Line::scalar(Alu::SubU32, "%r_tmp", [vreg_op("%r_Sq"), imm(1)]));
            body.emit(Line::scalar(Alu::SubU32, "%r_tmp", [vreg_op("%r_tmp"), vreg_op("%r_qi")]));
            body.emit(Line::scalar(Alu::SetpGtU32, "%p_tmp", [vreg_op("%r_kv_len"), vreg_op("%r_tmp")]));
            body.emit(Line::scalar(Alu::SubU32, "%r_qpos", [vreg_op("%r_kv_len"), vreg_op("%r_tmp")]));
            body.emit(Line::scalar(Alu::SelpU32, "%r_khi", [vreg_op("%r_qpos"), imm(0), vreg_op("%p_tmp")]));
        }
        AttentionMask::SlidingWindow { window_size } => {
            body.emit(Line::scalar(Alu::SubU32, "%r_tmp", [vreg_op("%r_Sq"), imm(1)]));
            body.emit(Line::scalar(Alu::SubU32, "%r_tmp", [vreg_op("%r_tmp"), vreg_op("%r_qi")]));
            body.emit(Line::scalar(Alu::SetpGtU32, "%p_tmp", [vreg_op("%r_kv_len"), vreg_op("%r_tmp")]));
            body.emit(Line::scalar(Alu::SubU32, "%r_qpos", [vreg_op("%r_kv_len"), vreg_op("%r_tmp")]));
            body.emit(Line::scalar(Alu::SelpU32, "%r_khi", [vreg_op("%r_qpos"), imm(0), vreg_op("%p_tmp")]));
            body.emit(Line::scalar(Alu::SetpGtU32, "%p_tmp", [vreg_op("%r_khi"), imm(window_size as u64)]));
            body.emit(Line::scalar(Alu::SubU32, "%r_tmp", [vreg_op("%r_khi"), imm(window_size as u64)]));
            body.emit(Line::scalar(Alu::SelpU32, "%r_klo", [vreg_op("%r_tmp"), imm(0), vreg_op("%p_tmp")]));
        }
    }
    if has_spans {
        emit_row(body, "%r_b", &[(vreg_op("%r_Sq"), "%r_qi")]);
        emit_row_address(body, "%rd_ptr", "%rd_sstart", 4);
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_tmp".into()], addr: ins::Addr::from("%rd_ptr") }));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_tmp", [vreg_op("%r_tmp"), ins::Operand::Imm(ins::Imm::Hex(0x80000000))]));
        body.emit(Line::scalar(Alu::SelpU32, "%r_tmp", [imm(0), vreg_op("%r_tmp"), vreg_op("%p_tmp")]));
        body.emit(Line::scalar(Alu::MaxU32, "%r_klo", [vreg_op("%r_klo"), vreg_op("%r_tmp")]));
        emit_row_address(body, "%rd_ptr", "%rd_send", 4);
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_tmp".into()], addr: ins::Addr::from("%rd_ptr") }));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_tmp", [vreg_op("%r_tmp"), ins::Operand::Imm(ins::Imm::Hex(0x80000000))]));
        body.emit(Line::scalar(Alu::SelpU32, "%r_tmp", [imm(0), vreg_op("%r_tmp"), vreg_op("%p_tmp")]));
        body.emit(Line::scalar(Alu::MinU32, "%r_khi", [vreg_op("%r_khi"), vreg_op("%r_tmp")]));
    }
    body.emit(Line::scalar(Alu::SetpGtU32, "%p_tmp", [vreg_op("%r_khi"), vreg_op("%r_klo")]));
    body.emit(Line::scalar(Alu::SubU32, "%r_span", [vreg_op("%r_khi"), vreg_op("%r_klo")]));
    body.emit(Line::scalar(Alu::SelpU32, "%r_span", [vreg_op("%r_span"), imm(0), vreg_op("%p_tmp")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_sp_sz", [vreg_op("%r_span"), imm((splits - 1) as u64)]));
    body.emit(Line::scalar(Alu::DivU32, "%r_sp_sz", [vreg_op("%r_sp_sz"), imm(splits as u64)]));
    body.emit(Line::scalar(Alu::MadLoU32, "%r_kstart", [vreg_op("%r_sp"), vreg_op("%r_sp_sz"), vreg_op("%r_klo")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_kend", [vreg_op("%r_kstart"), vreg_op("%r_sp_sz")]));
    body.emit(Line::scalar(Alu::MinU32, "%r_kstart", [vreg_op("%r_kstart"), vreg_op("%r_khi")]));
    body.emit(Line::scalar(Alu::MinU32, "%r_kend", [vreg_op("%r_kend"), vreg_op("%r_khi")]));
}

/// Gates a decode epilogue's FP32 `sums` (`1`, `4`, or `8` contiguous columns starting at `col_chunk_reg * sums.len()`)
/// past `%rd_gate_row`, each by `scale · act(f32(gate))` (`surface::emit_gate_act`) where `gate` is loaded in its own
/// `gate.dtype` independently of the output dtype. Shared across direct decode and split-KV merge.
fn emit_decode_gate(body: &mut Vec<Line>, gate: Gate, col_chunk_reg: &str, sums: &[&str]) {
    let elem = gate.dtype.element_bytes();
    let column = |body: &mut Vec<Line>, at: ins::Addr| {
        if gate.dtype == ReductionIoDType::F32 {
            body.emit(Line::instruction(Typed::read(ins::Space::Global, PtxTy::F32, at, &["%f_gx"])));
        } else {
            body.emit(Line::instruction(Typed::read(ins::Space::Global, PtxTy::B16, at, &["%h0"])));
            if gate.dtype == ReductionIoDType::Bf16 {
                body.emit(Line::instruction(Typed::Pack { wide: false, dst: "%r_gcv".into(), srcs: vec!["%h0".into(), "%h0".into()] }));
                body.emit(Line::scalar(Alu::ShlB32, "%r_gcv", [vreg_op("%r_gcv"), imm(16)]));
                body.emit(Line::scalar(Alu::MovB32, "%f_gx", [vreg_op("%r_gcv")]));
            } else {
                body.emit(Line::scalar(Alu::CvtF32F16, "%f_gx", [vreg_op("%h0")]));
            }
        }
        surface::emit_gate_act(body, gate.act, false);
        if f32::from_bits(gate.scale) != 1.0 {
            body.emit(Line::scalar(Alu::MulF32, "%f_ga", [vreg_op("%f_ga"), ins::Operand::Imm(ins::Imm::F32(gate.scale))]));
        }
    };
    if gate.per_head {
        column(body, "%rd_gate_row".into());
        for sum in sums {
            body.emit(Line::scalar(Alu::MulF32, sum, [vreg_op(sum), vreg_op("%f_ga")]));
        }
        return;
    }
    let chunk_bytes = (sums.len() as u32) * elem;
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_gate_at", [vreg_op(col_chunk_reg), imm(chunk_bytes as u64)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_gate_at", [vreg_op("%rd_gate_row"), vreg_op("%rd_gate_at")]));
    for (c, sum) in sums.iter().enumerate() {
        let at = ("%rd_gate_at", c as u32 * elem).into();
        column(body, at);
        body.emit(Line::scalar(Alu::MulF32, sum, [vreg_op(sum), vreg_op("%f_ga")]));
    }
}

fn emit_row(body: &mut Vec<Line>, first: &str, within: &[(ins::Operand, &str)]) {
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_row", [vreg_op(first)]));
    for (extent, at) in within {
        let count = if matches!(extent, ins::Operand::Reg(_)) {
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_count", [extent.clone()]));
            vreg_op("%rd_count")
        } else { extent.clone() };
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_row", [vreg_op("%rd_row"), count]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_count", [vreg_op(at)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_row", [vreg_op("%rd_row"), vreg_op("%rd_count")]));
    }
}

fn scale_reciprocal(dst: &str, accurate: bool) -> Line {
    if accurate {
        Line::scalar(Alu::DivF32, dst, [ins::Operand::Imm(ins::Imm::F32(1.0f32.to_bits())), vreg_op("%f_den")])
    } else {
        Line::scalar(Alu::RcpFtzF32, dst, [vreg_op("%f_den")])
    }
}

/// Puts the address of row `%rd_row` of the buffer at `base` in `dst`.
fn emit_row_address(body: &mut Vec<Line>, dst: &str, base: &str, row_bytes: u64) {
    body.emit(Line::scalar(Alu::MulLoU64, dst, [vreg_op("%rd_row"), imm(row_bytes)]));
    body.emit(Line::scalar(Alu::AddU64, dst, [vreg_op(base), vreg_op(dst)]));
}

/// Emits paged KV logical-to-physical coordinate translation for `%r_k` with same-page carry
/// (`%r_pidx_cur` -> `%r_phys_pg`, skipping repeated global page-table loads within a page) and
/// power-of-2 shift/mask decomposition. In `striped` mode updates `%p_kval` without diverging; in
/// non-striped mode branches to `L_KV_DONE` / `L_KV_NEXT`.
fn emit_paged_kv_row(
    body: &mut Vec<Line>,
    pg: u32,
    h_kv: u32,
    kv_head_major_pages: bool,
    striped: bool,
) {
    if pg.is_power_of_two() {
        body.emit(Line::scalar(Alu::ShrU32, "%r_pidx", [vreg_op("%r_k"), imm(pg.trailing_zeros() as u64)]));
        body.emit(Line::scalar(Alu::AndB32, "%r_poff", [vreg_op("%r_k"), imm((pg - 1) as u64)]));
    } else {
        body.emit(Line::scalar(Alu::DivU32, "%r_pidx", [vreg_op("%r_k"), imm(pg as u64)]));
        body.emit(Line::scalar(Alu::RemU32, "%r_poff", [vreg_op("%r_k"), imm(pg as u64)]));
    }
    if striped {
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_tmp", [vreg_op("%r_pidx"), vreg_op("%r_max_pg")]));
        body.emit(Line::scalar(Alu::AndPred, "%p_kval", [vreg_op("%p_kval"), vreg_op("%p_tmp")]));
        body.emit(Line::scalar(Alu::SetpNeU32, "%p_tmp", [vreg_op("%r_pidx"), vreg_op("%r_pidx_cur")]));
        body.emit(Line::scalar(Alu::AndPred, "%p_tmp", [vreg_op("%p_tmp"), vreg_op("%p_kval")]));
        body.emit(Line::guarded("%p_tmp", true, Typed::Bra { target: "L_PG_HIT".into() }));
    } else {
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_tmp", [vreg_op("%r_pidx"), vreg_op("%r_max_pg")]));
        body.emit(Line::guarded("%p_tmp", false, Typed::Bra { target: "L_KV_DONE".into() }));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_tmp", [vreg_op("%r_pidx"), vreg_op("%r_pidx_cur")]));
        body.emit(Line::guarded("%p_tmp", false, Typed::Bra { target: "L_PG_HIT".into() }));
    }
    emit_row(body, "%r_b", &[(vreg_op("%r_max_pg"), "%r_pidx")]);
    emit_row_address(body, "%rd_ptr", "%rd_pt", 4);
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_phys_pg".into()], addr: ins::Addr::from("%rd_ptr") }));
    body.emit(Line::scalar(Alu::MovU32, "%r_pidx_cur", [vreg_op("%r_pidx")]));
    body.emit(Line::Label("L_PG_HIT".into()));
    if striped {
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_tmp", [vreg_op("%r_phys_pg"), ins::Operand::Imm(ins::Imm::Hex(0x80000000))]));
        body.emit(Line::scalar(Alu::AndPred, "%p_kval", [vreg_op("%p_kval"), vreg_op("%p_tmp")]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_tmp", [vreg_op("%r_phys_pg"), vreg_op("%r_num_pg")]));
        body.emit(Line::scalar(Alu::AndPred, "%p_kval", [vreg_op("%p_kval"), vreg_op("%p_tmp")]));
    } else {
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_tmp", [vreg_op("%r_phys_pg"), ins::Operand::Imm(ins::Imm::Hex(0x80000000))]));
        body.emit(Line::guarded("%p_tmp", false, Typed::Bra { target: "L_KV_NEXT".into() }));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_tmp", [vreg_op("%r_phys_pg"), vreg_op("%r_num_pg")]));
        body.emit(Line::guarded("%p_tmp", false, Typed::Bra { target: "L_KV_NEXT".into() }));
    }
    if kv_head_major_pages {
        emit_row(body, "%r_hkv", &[(vreg_op("%r_num_pg"), "%r_phys_pg"), (imm(pg.into()), "%r_poff")]);
    } else {
        emit_row(body, "%r_phys_pg", &[(imm(pg.into()), "%r_poff"), (imm(h_kv.into()), "%r_hkv")]);
    }
}

/// Live 32-bit register budget inside the striped `L_KV_LOOP`: `%f_ro` output accumulators, optional
/// `%f_rq` query cache, per-head `m`/`l`/`dot`/`al`/`p` banks, prefetched `K`/`V` + unpack scratch,
/// and loop/address scalars (calibrated to `ptxas` 168 regs on `sm_80` BF16 GQA8 paged+softcap).
const fn striped_live_regs(g_blk: u32, vec_elems: u32, hold_q: bool, has_band: bool) -> u32 {
    let o_regs = g_blk * vec_elems;
    let q_regs = if hold_q { o_regs } else { 0 };
    let band_regs = if has_band { 3 * g_blk + 3 } else { 0 };
    o_regs + q_regs + band_regs + 5 * g_blk + vec_elems + 56
}

fn emit_decode_band_bias(body: &mut Vec<Line>, bb: BandBias, g: u32) {
    body.emit(Line::scalar(Alu::SubU32, "%r_bc", [vreg_op("%r_k"), vreg_op("%r_band_o")]));
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_bc", [vreg_op("%r_bc"), imm(bb.width as u64)]));
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_gok", [imm(g as u64), vreg_op("%r_gcur")]));
    body.emit(Line::scalar(Alu::AndPred, "%p_bc", [vreg_op("%p_bc"), vreg_op("%p_gok")]));
    if bb.bf16 {
        body.emit(Line::scalar(Alu::MovU16, "%uh0", [imm(0)]));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_bc"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(&format!("%rd_brow{g}")), vreg_op("%rd_off")]));
        body.emit(Line::guarded("%p_bc", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::U16, dst: vec!["%uh0".into()], addr: ins::Addr::from("%rd_ptr") }));
        body.emit(Line::scalar(Alu::CvtU32U16, "%r_u0", [vreg_op("%uh0")]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_u0", [vreg_op("%r_u0"), imm(16)]));
        body.emit(Line::scalar(Alu::MovB32, "%f_bias", [vreg_op("%r_u0")]));
    } else {
        body.emit(Line::scalar(Alu::MovF32, "%f_bias", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_bc"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(&format!("%rd_brow{g}")), vreg_op("%rd_off")]));
        body.emit(Line::guarded("%p_bc", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_bias".into()], addr: ins::Addr::from("%rd_ptr") }));
    }
    body.emit(Line::scalar(Alu::FmaF32, "%f_score", [vreg_op("%f_bias"), ins::Operand::Imm(ins::Imm::F32(0x3fb8aa3b)), vreg_op("%f_score")]));
}

fn build_vec_gqa_decode_kernel(
    spec: FlashDecodeSpec,
    opts: FlashDecodeOptions,
    plan: AttentionLaunchPlan,
    facts: NvidiaTargetFacts,
    kernel_name: String,
    params: Vec<PtxParam>,
    is_direct: bool,
) -> PtxKernel {
    const MIN_CTAS: u32 = 2;
    let req = spec.req;
    let has_band = opts.band_bias.is_some();
    let elem_bytes = spec.io_dtype.element_bytes();
    let threads = plan.threads_per_block;
    let warps = threads / 32;
    let is_paged = plan.page_size > 0;
    let dqk = req.head_dim;
    let dv = req.value_dim;
    let h_kv = req.num_kv_heads;
    let h_q = req.num_q_heads;
    let gqa = plan.gqa_ratio;
    let g_blk = plan.gqa_group_tile; // 1..=16
    let splits = plan.kv_splits;
    let ex2 = Alu::ex2(req.accurate);
    let vec_k = (dqk * elem_bytes).is_multiple_of(16);
    let vec_v = (dv * elem_bytes).is_multiple_of(16);
    let vec_elems = 16 / elem_bytes; // 8 for BF16/F16, 4 for F32
    let n_vec_k = dqk / vec_elems;
    let n_vec_v = dv / vec_elems;
    let min_sub_lanes = (threads / 16).max(1);
    let sub_lanes = n_vec_k.max(n_vec_v).max(min_sub_lanes).next_power_of_two();
    let launch_reg_budget = (facts.block_registers / (MIN_CTAS * threads)).min(facts.thread_registers);
    let q_reg_budget = (facts.block_registers / ((MIN_CTAS + 1) * threads)).min(facts.thread_registers);
    let striped = vec_k
        && vec_v
        && sub_lanes <= 32
        && threads.is_multiple_of(sub_lanes)
        && threads / sub_lanes >= 2
        && striped_live_regs(g_blk, vec_elems, false, has_band) <= launch_reg_budget;
    let subwarps = if striped { threads / sub_lanes } else { 1 };
    let q_in_regs = striped && striped_live_regs(g_blk, vec_elems, true, has_band) <= q_reg_budget;
    let q_smem_off: u32 = 128;
    let q_head_stride_bytes: u32 = dqk * 4;
    let o_smem_off: u32 = q_smem_off + g_blk * q_head_stride_bytes;
    let o_head_stride_bytes: u32 = dv * 4;
    let o_smem_aligned16 = o_smem_off.is_multiple_of(16) && o_head_stride_bytes.is_multiple_of(16);
    let out_elem_bytes = if is_direct { elem_bytes } else { 4 };
    let out_vec_elems = if is_direct { vec_elems } else { 4 };
    let out_dtype = if is_direct { spec.io_dtype } else { ReductionIoDType::F32 };
    let vec_out = vec_v && dv.is_multiple_of(out_vec_elems);

    let mut body = Vec::<Line>::with_capacity(480);
    emit_decode_common_prologue(&mut body, req, plan, spec.has_spans, opts.band_bias);

    body.emit(Line::scalar(Alu::MovU64, "%rd_smem", [ins::Operand::Symbol("smem_dec".into())]));
    body.emit(Line::scalar(Alu::CvtU32U64, "%r_smem_base", [vreg_op("%rd_smem")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_q_base", [vreg_op("%r_smem_base"), imm(q_smem_off as u64)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_o_base", [vreg_op("%r_smem_base"), imm(o_smem_off as u64)]));
    if vec_out {
        // CTA-uniform 16B base alignment check preserves element-width `formal_abi.starts.rets[0]`
        // while enabling 16B `st.global.v4.{b32,f32}` on every 16B-aligned output buffer.
        body.emit(Line::scalar(Alu::CvtU32U64, "%r_tmp", [vreg_op("%rd_po")]));
        body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_tmp"), imm(15)]));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_o_al", [vreg_op("%r_tmp"), imm(0)]));
    }
    if striped {
        let sub_shift = sub_lanes.trailing_zeros();
        let sub_mask = sub_lanes - 1;
        body.emit(Line::scalar(Alu::ShrU32, "%r_sub", [vreg_op("%r_tid"), imm(sub_shift as u64)]));
        body.emit(Line::scalar(Alu::AndB32, "%r_slane", [vreg_op("%r_tid"), imm(sub_mask as u64)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_kok", [vreg_op("%r_slane"), imm(n_vec_k as u64)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_vok", [vreg_op("%r_slane"), imm(n_vec_v as u64)]));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_sl0", [vreg_op("%r_slane"), imm(0)]));
        // Round loop end up to a multiple of `subwarps` so all 32 lanes of every warp stay converged
        // across `shfl.sync.bfly.b32` even when tail subwarps have `%r_k >= %r_kend`.
        body.emit(Line::scalar(Alu::SubU32, "%r_tmp", [vreg_op("%r_kend"), vreg_op("%r_kstart")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_tmp", [vreg_op("%r_tmp"), imm((subwarps - 1) as u64)]));
        body.emit(Line::scalar(Alu::DivU32, "%r_tmp", [vreg_op("%r_tmp"), imm(subwarps.into())]));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_kloop_end", [vreg_op("%r_tmp"), imm(subwarps.into()), vreg_op("%r_kstart")]));
    }

    // Outer loop over GQA head groups of size `g_blk` (1 iteration when `gqa <= g_blk`).
    body.emit(Line::scalar(Alu::MovU32, "%r_gbase", [imm(0)]));
    body.emit(Line::Label("L_GQA_GRP".into()));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_gdone", [vreg_op("%r_gbase"), imm(gqa.into())]));
    body.emit(Line::guarded("%p_gdone", false, Typed::Bra { target: "L_EXIT".into() }));
    body.emit(Line::scalar(Alu::SubU32, "%r_gcur", [imm(gqa.into()), vreg_op("%r_gbase")]));
    body.emit(Line::scalar(Alu::MinU32, "%r_gcur", [vreg_op("%r_gcur"), imm(g_blk.into())]));

    // 1. Stage Q[g = 0..gcur, 0..dqk] into SMEM ONCE, zero O[0..gcur, 0..dv], init `(m_g, l_g)`.
    for g in 0..g_blk {
        if opts.band_bias.is_some() {
            body.emit(Line::scalar(Alu::MovU64, &format!("%rd_brow{g}"), [vreg_op("%rd_bias")]));
        }
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_gok", [imm(g as u64), vreg_op("%r_gcur")]));
        body.emit(Line::guarded("%p_gok", true, Typed::Bra { target: format!("L_INIT_SKIP_{g}") }));
        body.emit(Line::scalar(Alu::AddU32, "%r_gi", [vreg_op("%r_gbase"), imm(g as u64)]));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_hq", [vreg_op("%r_hkv"), imm(gqa.into()), vreg_op("%r_gi")]));
        if let Some(bb) = opts.band_bias {
            match (bb.rows, bb.heads) {
                (false, false) => body.emit(Line::scalar(Alu::MovU32, "%r_tmp", [imm(0)])),
                (false, true) => body.emit(Line::scalar(Alu::MovU32, "%r_tmp", [vreg_op("%r_hq")])),
                (true, false) => body.emit(Line::scalar(Alu::MovU32, "%r_tmp", [vreg_op("%r_b")])),
                (true, true) => body.emit(Line::scalar(Alu::MadLoU32, "%r_tmp", [vreg_op("%r_b"), imm(h_q.into()), vreg_op("%r_hq")])),
            }
            if bb.queries {
                body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_tmp"), vreg_op("%r_Sq")]));
                body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ptr", [vreg_op("%r_qi")]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_off", [vreg_op("%rd_off"), vreg_op("%rd_ptr")]));
            } else {
                body.emit(Line::scalar(Alu::CvtU64U32, "%rd_off", [vreg_op("%r_tmp")]));
            }
            let row_bytes = u64::from(bb.width) * if bb.bf16 { 2u64 } else { 4u64 };
            body.emit(Line::scalar(Alu::MulLoU64, "%rd_off", [vreg_op("%rd_off"), imm(row_bytes)]));
            body.emit(Line::scalar(Alu::AddU64, &format!("%rd_brow{g}"), [vreg_op("%rd_bias"), vreg_op("%rd_off")]));
        }
        emit_row(&mut body, "%r_b", &[(vreg_op("%r_Sq"), "%r_qi"), (imm(h_q.into()), "%r_hq")]);
        emit_row_address(&mut body, "%rd_qrow", "%rd_q", u64::from(dqk * elem_bytes));
        let q_goff = g * q_head_stride_bytes;
        let o_goff = g * o_head_stride_bytes;
        if vec_k {
            let n_vec = dqk / vec_elems;
            body.emit(Line::scalar(Alu::MovU32, "%r_d", [vreg_op("%r_tid")]));
            body.emit(Line::Label(format!("L_LQ_{g}")));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_ddone", [vreg_op("%r_d"), imm(n_vec as u64)]));
            body.emit(Line::guarded("%p_ddone", false, Typed::Bra { target: format!("L_LQE_{g}") }));
            body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_d"), imm(4)]));
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_off", [vreg_op("%r_soff")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_qrow"), vreg_op("%rd_off")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::B32, dst: vec!["%r_v0".into(), "%r_v1".into(), "%r_v2".into(), "%r_v3".into()], addr: ins::Addr::from("%rd_ptr") }));
            emit_unpack_ldg128_to_f32(&mut body, spec.io_dtype);
            body.emit(Line::scalar(Alu::MulLoU32, "%r_soff", [vreg_op("%r_d"), imm((vec_elems * 4) as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_q_base"), imm(q_goff as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_saddr"), vreg_op("%r_soff")]));
            for u in (0..vec_elems).step_by(4) {
                let uoff = u * 4;
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op(&format!("%f_u{u}")), vreg_op(&format!("%f_u{}", u + 1)), vreg_op(&format!("%f_u{}", u + 2)), vreg_op(&format!("%f_u{}", u + 3))], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: (uoff) as i64 } }));
            }
            body.emit(Line::scalar(Alu::AddU32, "%r_d", [vreg_op("%r_d"), imm(threads as u64)]));
            body.emit(Line::instruction(Typed::Bra { target: format!("L_LQ_{g}") }));
            body.emit(Line::Label(format!("L_LQE_{g}")));
        } else {
            body.emit(Line::scalar(Alu::MovU32, "%r_d", [vreg_op("%r_tid")]));
            body.emit(Line::Label(format!("L_LQ_{g}")));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_ddone", [vreg_op("%r_d"), imm(dqk.into())]));
            body.emit(Line::guarded("%p_ddone", false, Typed::Bra { target: format!("L_LQE_{g}") }));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_d"), imm(elem_bytes as u64)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_qrow"), vreg_op("%rd_off")]));
            emit_scalar_load_to_f32(&mut body, "%f_v", "%rd_ptr", spec.io_dtype);
            body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_d"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_q_base"), imm(q_goff as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_saddr"), vreg_op("%r_soff")]));
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_v")], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::scalar(Alu::AddU32, "%r_d", [vreg_op("%r_d"), imm(threads as u64)]));
            body.emit(Line::instruction(Typed::Bra { target: format!("L_LQ_{g}") }));
            body.emit(Line::Label(format!("L_LQE_{g}")));
        }
        if striped {
            for u in 0..vec_elems {
                body.emit(Line::scalar(Alu::MovF32, &format!("%f_ro{}", g * vec_elems + u), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            }
        } else if o_smem_aligned16 {
            body.emit(Line::scalar(Alu::MovF32, "%f_ov", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            body.emit(Line::scalar(Alu::MovU32, "%r_d", [vreg_op("%r_tid")]));
            body.emit(Line::Label(format!("L_ZO_{g}")));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_ddone", [vreg_op("%r_d"), imm((dv / 4) as u64)]));
            body.emit(Line::guarded("%p_ddone", false, Typed::Bra { target: format!("L_ZOE_{g}") }));
            body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_d"), imm(4)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_o_base"), imm(o_goff as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_saddr"), vreg_op("%r_soff")]));
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_ov"), vreg_op("%f_ov"), vreg_op("%f_ov"), vreg_op("%f_ov")], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::scalar(Alu::AddU32, "%r_d", [vreg_op("%r_d"), imm(threads as u64)]));
            body.emit(Line::instruction(Typed::Bra { target: format!("L_ZO_{g}") }));
            body.emit(Line::Label(format!("L_ZOE_{g}")));
        } else {
            body.emit(Line::scalar(Alu::MovU32, "%r_d", [vreg_op("%r_tid")]));
            body.emit(Line::Label(format!("L_ZO_{g}")));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_ddone", [vreg_op("%r_d"), imm(dv as u64)]));
            body.emit(Line::guarded("%p_ddone", false, Typed::Bra { target: format!("L_ZOE_{g}") }));
            body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_d"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_o_base"), imm(o_goff as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_saddr"), vreg_op("%r_soff")]));
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![ins::Operand::Imm(ins::Imm::F32(0x00000000))], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::scalar(Alu::AddU32, "%r_d", [vreg_op("%r_d"), imm(threads as u64)]));
            body.emit(Line::instruction(Typed::Bra { target: format!("L_ZO_{g}") }));
            body.emit(Line::Label(format!("L_ZOE_{g}")));
        }

        body.emit(Line::scalar(Alu::MovF32, &format!("%f_m{g}"), [ins::Operand::Imm(ins::Imm::F32(0xff800000))]));
        body.emit(Line::scalar(Alu::MovF32, &format!("%f_l{g}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        if req.has_sinks {
            body.emit(Line::scalar(Alu::SetpEqU32, "%p_sp0", [vreg_op("%r_sp"), imm(0)]));
            if striped {
                // Only subwarp 0 counts the sink so it enters the final subwarp combine exactly once.
                body.emit(Line::scalar(Alu::SetpEqU32, "%p_tmp", [vreg_op("%r_sub"), imm(0)]));
                body.emit(Line::scalar(Alu::AndPred, "%p_sp0", [vreg_op("%p_sp0"), vreg_op("%p_tmp")]));
            }
            body.emit(Line::guarded("%p_sp0", true, Typed::Bra { target: format!("L_ASINK_{g}") }));
            if opts.query_sinks {
                emit_row(&mut body, "%r_b", &[(vreg_op("%r_Sq"), "%r_qi"), (imm(h_q.into()), "%r_hq")]);
                emit_row_address(&mut body, "%rd_ptr", "%rd_sinks", 4);
            } else {
                body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_hq"), imm(4)]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_sinks"), vreg_op("%rd_off")]));
            }
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec![format!("%f_m{g}").into()], addr: ins::Addr::from("%rd_ptr") }));
            body.emit(Line::scalar(Alu::MulF32, &format!("%f_m{g}"), [vreg_op(&format!("%f_m{g}")), ins::Operand::Imm(ins::Imm::F32(0x3fb8aa3b))]));
            body.emit(Line::scalar(Alu::MovF32, &format!("%f_l{g}"), [ins::Operand::Imm(ins::Imm::F32(0x3f800000))]));
            body.emit(Line::Label(format!("L_ASINK_{g}")));
        }
        body.emit(Line::Label(format!("L_INIT_SKIP_{g}")));
    }
    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
    if is_paged {
        body.emit(Line::scalar(Alu::MovU32, "%r_pidx_cur", [ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF))]));
        body.emit(Line::scalar(Alu::MovU32, "%r_phys_pg", [imm(0)]));
    }

    // Shared online softmax update used by both striped (`kval_pred = Some("%p_kval")`) and
    // non-striped (`kval_pred = None`) loops; guards `-inf - (-inf)` so all-masked `-inf` keys
    // keep `(alpha = 1, p = 0)` without producing NaN.
    let emit_online_softmax_step = |body: &mut Vec<Line>, g: u32, kval_pred: Option<&str>| {
        body.emit(Line::scalar(Alu::MaxF32, "%f_mnew", [vreg_op(&format!("%f_m{g}")), vreg_op("%f_score")]));
        body.emit(Line::scalar(Alu::SetpGtF32, "%p_pos", [vreg_op("%f_mnew"), ins::Operand::Imm(ins::Imm::F32(0xff800000))]));
        body.emit(Line::scalar(Alu::SubF32, "%f_tmp", [vreg_op(&format!("%f_m{g}")), vreg_op("%f_mnew")]));
        body.emit(Line::scalar(Alu::SelpF32, "%f_tmp", [vreg_op("%f_tmp"), ins::Operand::Imm(ins::Imm::F32(0xff800000)), vreg_op("%p_pos")]));
        body.emit(Line::scalar(ex2, &format!("%f_al{g}"), [vreg_op("%f_tmp")]));
        body.emit(Line::scalar(Alu::SubF32, "%f_tmp", [vreg_op("%f_score"), vreg_op("%f_mnew")]));
        body.emit(Line::scalar(Alu::SelpF32, "%f_tmp", [vreg_op("%f_tmp"), ins::Operand::Imm(ins::Imm::F32(0xff800000)), vreg_op("%p_pos")]));
        body.emit(Line::scalar(ex2, &format!("%f_p{g}"), [vreg_op("%f_tmp")]));
        body.emit(Line::scalar(Alu::SelpF32, &format!("%f_al{g}"), [vreg_op(&format!("%f_al{g}")), ins::Operand::Imm(ins::Imm::F32(0x3f800000)), vreg_op("%p_pos")]));
        body.emit(Line::scalar(Alu::SelpF32, &format!("%f_p{g}"), [vreg_op(&format!("%f_p{g}")), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_pos")]));
        if let Some(p_kval) = kval_pred {
            body.emit(Line::scalar(Alu::SelpF32, &format!("%f_al{g}"), [vreg_op(&format!("%f_al{g}")), ins::Operand::Imm(ins::Imm::F32(0x3f800000)), vreg_op(&p_kval)]));
            body.emit(Line::scalar(Alu::SelpF32, &format!("%f_p{g}"), [vreg_op(&format!("%f_p{g}")), ins::Operand::Imm(ins::Imm::F32(0)), vreg_op(&p_kval)]));
            body.emit(Line::scalar(Alu::FmaF32, &format!("%f_l{g}"), [vreg_op(&format!("%f_l{g}")), vreg_op(&format!("%f_al{g}")), vreg_op(&format!("%f_p{g}"))]));
            body.emit(Line::scalar(Alu::SelpF32, &format!("%f_m{g}"), [vreg_op("%f_mnew"), vreg_op(&format!("%f_m{g}")), vreg_op(&p_kval)]));
        } else {
            body.emit(Line::scalar(Alu::FmaF32, &format!("%f_l{g}"), [vreg_op(&format!("%f_l{g}")), vreg_op(&format!("%f_al{g}")), vreg_op(&format!("%f_p{g}"))]));
            body.emit(Line::scalar(Alu::MovF32, &format!("%f_m{g}"), [vreg_op("%f_mnew")]));
        }
    };

    // Shared epilogue helpers used by both the striped and non-striped paths:
    // 1. Compute `%f_invl`, store `%f_lse` from thread 0, and compute `%rd_orow` for head `g`.
    let emit_head_lse_and_orow = |body: &mut Vec<Line>, g: u32| {
        body.emit_all([
            Line::scalar(Alu::AddU32, "%r_gi", [vreg_op("%r_gbase"), imm(g.into())]),
            Line::scalar(Alu::MadLoU32, "%r_hq", [vreg_op("%r_hkv"), imm(gqa.into()), vreg_op("%r_gi")]),
            Line::scalar(Alu::SetpGtF32, "%p_pos", [vreg_op(&format!("%f_l{g}")), ins::Operand::Imm(ins::Imm::F32(0))]),
            Line::scalar(Alu::SelpF32, "%f_den", [vreg_op(&format!("%f_l{g}")), ins::Operand::Imm(ins::Imm::F32(1.0f32.to_bits())), vreg_op("%p_pos")]),
            scale_reciprocal("%f_invl", req.accurate),
            Line::scalar(Alu::SelpF32, "%f_invl", [vreg_op("%f_invl"), ins::Operand::Imm(ins::Imm::F32(0)), vreg_op("%p_pos")]),
            Line::scalar(Alu::Lg2F32, "%f_tmp", [vreg_op("%f_den")]),
            Line::scalar(Alu::AddF32, "%f_lse", [vreg_op(&format!("%f_m{g}")), vreg_op("%f_tmp")]),
            Line::scalar(Alu::SelpF32, "%f_lse", [vreg_op("%f_lse"), ins::Operand::Imm(ins::Imm::F32(f32::NEG_INFINITY.to_bits())), vreg_op("%p_pos")]),
            Line::scalar(Alu::MadLoU32, "%r_bh", [vreg_op("%r_b"), imm(h_q.into()), vreg_op("%r_hq")]),
        ]);
        if is_direct {
            emit_row(body, "%r_bh", &[(vreg_op("%r_Sq"), "%r_qi")]);
        } else {
            emit_row(body, "%r_bh", &[(vreg_op("%r_Sq"), "%r_qi"), (imm(splits.into()), "%r_sp")]);
        }
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_t0", [vreg_op("%r_tid"), imm(0)]));
        body.emit(Line::guarded("%p_t0", true, Typed::Bra { target: format!("L_SLSE_{g}") }));
        emit_row_address(body, "%rd_ptr", "%rd_plse", 4);
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op("%f_lse")], addr: ins::Addr::from("%rd_ptr") }));
        body.emit(Line::Label(format!("L_SLSE_{g}")));
        if is_direct {
            emit_row(body, "%r_b", &[(vreg_op("%r_Sq"), "%r_qi"), (imm(h_q.into()), "%r_hq")]);
            emit_row_address(body, "%rd_orow", "%rd_po", u64::from(dv * elem_bytes));
            if let Some(gate) = opts.gate {
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_gate_at".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_gate".into()), offset: 0 } }));
                body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_gate_at", [vreg_op("%rd_gate_at")]));
                emit_row_address(
                    body,
                    "%rd_gate_row",
                    "%rd_gate_at",
                    u64::from(if gate.per_head { 1 } else { dv } * gate.dtype.element_bytes()),
                );
            }
        } else {
            emit_row_address(body, "%rd_orow", "%rd_po", u64::from(dv * 4));
        }
    };
    // 2. Apply optional direct-decode gate in FP32 and emit alignment-guarded 16B `st.global.v4.{b32,f32}`
    //    of `%f_u0..out_vec_elems` at `%rd_orow + %r_d * 16` (single rounding to `out_dtype`).
    let u_regs = ["%f_u0", "%f_u1", "%f_u2", "%f_u3", "%f_u4", "%f_u5", "%f_u6", "%f_u7"];
    let emit_vec_o_store = |body: &mut Vec<Line>, tag: &str| {
        if let Some(gate) = opts.gate {
            emit_decode_gate(body, gate, "%r_d", &u_regs[..out_vec_elems as usize]);
        }
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_d"), imm(16)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_orow"), vreg_op("%rd_off")]));
        body.emit(Line::guarded("%p_o_al", true, Typed::Bra { target: format!("L_STO_SCAL_{tag}") }));
        match out_dtype {
            ReductionIoDType::F32 => {
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op("%f_u0"), vreg_op("%f_u1"), vreg_op("%f_u2"), vreg_op("%f_u3")], addr: ins::Addr::from("%rd_ptr") }));
            }
            ReductionIoDType::Bf16 | ReductionIoDType::F16 => {
                let half = if matches!(out_dtype, ReductionIoDType::Bf16) { Alu::CvtBf16x2F32 } else { Alu::CvtF16x2F32 };
                for k in 0..4u32 {
                    body.emit(Line::scalar(half, &format!("%r_v{k}"), [vreg_op(&format!("%f_u{}", 2 * k + 1)), vreg_op(&format!("%f_u{}", 2 * k))]));
                }
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::B32, src: vec![vreg_op("%r_v0"), vreg_op("%r_v1"), vreg_op("%r_v2"), vreg_op("%r_v3")], addr: ins::Addr::from("%rd_ptr") }));
            }
        }
        body.emit(Line::instruction(Typed::Bra { target: format!("L_STO_END_{tag}") }));
        body.emit(Line::Label(format!("L_STO_SCAL_{tag}")));
        for u in 0..out_vec_elems {
            if u > 0 {
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ptr"), imm(out_elem_bytes as u64)]));
            }
            emit_scalar_store_from_f32(body, "%rd_ptr", &format!("%f_u{u}"), out_dtype);
        }
        body.emit(Line::Label(format!("L_STO_END_{tag}")));
    };

    if striped {
        if q_in_regs {
            body.emit(Line::scalar(Alu::MulLoU32, "%r_soff", [vreg_op("%r_slane"), imm((vec_elems * 4) as u64)]));
            for g in 0..g_blk {
                let q_goff = g * q_head_stride_bytes;
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_gok", [imm(g as u64), vreg_op("%r_gcur")]));
                body.emit(Line::scalar(Alu::AndPred, "%p_tmp", [vreg_op("%p_kok"), vreg_op("%p_gok")]));
                body.emit(Line::guarded("%p_tmp", true, Typed::Bra { target: format!("L_RQ_SKIP_{g}") }));
                body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_q_base"), imm(q_goff as u64)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_saddr"), vreg_op("%r_soff")]));
                for u in (0..vec_elems).step_by(4) {
                    let b = g * vec_elems + u;
                    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec![format!("%f_rq{b}").into(), format!("%f_rq{}", b + 1).into(), format!("%f_rq{}", b + 2).into(), format!("%f_rq{}", b + 3).into()], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: (u * 4) as i64 } }));
                }
                body.emit(Line::Label(format!("L_RQ_SKIP_{g}")));
            }
        }
        // 2. Subwarp key-striped KV loop: `subwarps` keys in flight simultaneously, ZERO CTA barriers inside loop!
        body.emit(Line::scalar(Alu::AddU32, "%r_k", [vreg_op("%r_kstart"), vreg_op("%r_sub")]));
        body.emit(Line::Label("L_KV_LOOP".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_kdone", [vreg_op("%r_k"), vreg_op("%r_kloop_end")]));
        body.emit(Line::guarded("%p_kdone", false, Typed::Bra { target: "L_KV_DONE".into() }));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_kval", [vreg_op("%r_k"), vreg_op("%r_kend")]));
        if is_paged {
            emit_paged_kv_row(&mut body, plan.page_size, h_kv, spec.kv_head_major_pages, true);
        } else {
            emit_row(&mut body, "%r_b", &[(vreg_op("%r_kv_str"), "%r_k"), (imm(h_kv.into()), "%r_hkv")]);
        }
        emit_row_address(&mut body, "%rd_krow", "%rd_k", u64::from(dqk * elem_bytes));
        emit_row_address(&mut body, "%rd_vrow", "%rd_v", u64::from(dv * elem_bytes));

        // 2a. Issue K[k] AND V[k] LDG.E.128 back-to-back so V[k]'s HBM latency overlaps K unpack, Q·K,
        //     subwarp butterfly shuffles, and online softmax.
        body.emit(Line::scalar(Alu::AndPred, "%p_tmp", [vreg_op("%p_kval"), vreg_op("%p_kok")]));
        body.emit(Line::scalar(Alu::MovB32, "%r_v0", [imm(0)]));
        body.emit(Line::scalar(Alu::MovB32, "%r_v1", [imm(0)]));
        body.emit(Line::scalar(Alu::MovB32, "%r_v2", [imm(0)]));
        body.emit(Line::scalar(Alu::MovB32, "%r_v3", [imm(0)]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_slane"), imm(4)]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_off", [vreg_op("%r_soff")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_krow"), vreg_op("%rd_off")]));
        body.emit(Line::guarded("%p_tmp", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::B32, dst: vec!["%r_v0".into(), "%r_v1".into(), "%r_v2".into(), "%r_v3".into()], addr: ins::Addr::from("%rd_ptr") }));
        body.emit(Line::scalar(Alu::AndPred, "%p_tmp", [vreg_op("%p_kval"), vreg_op("%p_vok")]));
        body.emit(Line::scalar(Alu::MovB32, "%r_vv0", [imm(0)]));
        body.emit(Line::scalar(Alu::MovB32, "%r_vv1", [imm(0)]));
        body.emit(Line::scalar(Alu::MovB32, "%r_vv2", [imm(0)]));
        body.emit(Line::scalar(Alu::MovB32, "%r_vv3", [imm(0)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_vrow"), vreg_op("%rd_off")]));
        body.emit(Line::guarded("%p_tmp", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::B32, dst: vec!["%r_vv0".into(), "%r_vv1".into(), "%r_vv2".into(), "%r_vv3".into()], addr: ins::Addr::from("%rd_ptr") }));
        if let Some(bb) = opts.band_bias {
            // Prefetch all `g_blk` BandBias entries concurrently with K[k] and V[k] so bias HBM/L2
            // latency overlaps K unpack, Q·K FMAs, and subwarp butterfly shuffles instead of stalling
            // serially inside the softmax loop.
            let bb_eb: u32 = if bb.bf16 { 2 } else { 4 };
            body.emit(Line::scalar(Alu::SubU32, "%r_bc", [vreg_op("%r_k"), vreg_op("%r_band_o")]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_bc", [vreg_op("%r_bc"), imm(bb.width as u64)]));
            body.emit(Line::scalar(Alu::AndPred, "%p_bc", [vreg_op("%p_bc"), vreg_op("%p_kval")]));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_bc"), imm(bb_eb as u64)]));
            for g in 0..g_blk {
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_gok", [imm(g as u64), vreg_op("%r_gcur")]));
                body.emit(Line::scalar(Alu::AndPred, "%p_tmp", [vreg_op("%p_bc"), vreg_op("%p_gok")]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(&format!("%rd_brow{g}")), vreg_op("%rd_off")]));
                if bb.bf16 {
                    body.emit(Line::scalar(Alu::MovU16, &format!("%uh_bb{g}"), [imm(0)]));
                    body.emit(Line::guarded("%p_tmp", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::U16, dst: vec![format!("%uh_bb{g}").into()], addr: ins::Addr::from("%rd_ptr") }));
                } else {
                    body.emit(Line::scalar(Alu::MovF32, &format!("%f_bb{g}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
                    body.emit(Line::guarded("%p_tmp", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec![format!("%f_bb{g}").into()], addr: ins::Addr::from("%rd_ptr") }));
                }
            }
        }
        emit_unpack_ldg128_to_f32(&mut body, spec.io_dtype);
        if !q_in_regs {
            body.emit(Line::scalar(Alu::MulLoU32, "%r_soff", [vreg_op("%r_slane"), imm((vec_elems * 4) as u64)]));
        }
        for g in 0..g_blk {
            let q_goff = g * q_head_stride_bytes;
            body.emit(Line::scalar(Alu::MovF32, &format!("%f_dot{g}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_gok", [imm(g as u64), vreg_op("%r_gcur")]));
            body.emit(Line::scalar(Alu::AndPred, "%p_tmp", [vreg_op("%p_kval"), vreg_op("%p_kok")]));
            body.emit(Line::scalar(Alu::AndPred, "%p_tmp", [vreg_op("%p_tmp"), vreg_op("%p_gok")]));
            body.emit(Line::guarded("%p_tmp", true, Typed::Bra { target: format!("L_DK_SKIP_{g}") }));
            if q_in_regs {
                for u in 0..vec_elems {
                    let b = g * vec_elems + u;
                    body.emit(Line::scalar(Alu::FmaF32, &format!("%f_dot{g}"), [vreg_op(&format!("%f_rq{b}")), vreg_op(&format!("%f_u{u}")), vreg_op(&format!("%f_dot{g}"))]));
                }
            } else {
                body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_q_base"), imm(q_goff as u64)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_saddr"), vreg_op("%r_soff")]));
                for u in (0..vec_elems).step_by(4) {
                    let uoff = u * 4;
                    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_q0".into(), "%f_q1".into(), "%f_q2".into(), "%f_q3".into()], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: (uoff) as i64 } }));
                    for j in 0..4 {
                        body.emit(Line::scalar(Alu::FmaF32, &format!("%f_dot{g}"), [vreg_op(&format!("%f_q{j}")), vreg_op(&format!("%f_u{}", u + j)), vreg_op(&format!("%f_dot{g}"))]));
                    }
                }
            }
            body.emit(Line::Label(format!("L_DK_SKIP_{g}")));
        }

        // 2b. In-warp subwarp butterfly reduction + online softmax `(alpha_g, p_g)` — ZERO CTA barriers!
        for g in 0..g_blk {
            body.emit(Line::scalar(Alu::MovF32, "%f_score", [vreg_op(&format!("%f_dot{g}"))]));
            let mut stride = sub_lanes / 2;
            while stride >= 1 {
                body.emit(Line::scalar(Alu::MovB32, "%b_shfl_in", [vreg_op("%f_score")]));
                body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Bfly, dst: "%b_shfl_out".into(), src: "%b_shfl_in".into(), lane: imm(stride as u64), limit: imm(31), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
                body.emit(Line::scalar(Alu::MovB32, "%f_shfl", [vreg_op("%b_shfl_out")]));
                body.emit(Line::scalar(Alu::AddF32, "%f_score", [vreg_op("%f_score"), vreg_op("%f_shfl")]));
                stride /= 2;
            }
            if req.softcap {
                emit_softcap_tanh_f32(&mut body, "%f_score", None, req.accurate);
            } else {
                body.emit(Line::scalar(Alu::MulF32, "%f_score", [vreg_op("%f_score"), vreg_op("%f_scale")]));
            }
            if let Some(bb) = opts.band_bias {
                if bb.bf16 {
                    body.emit(Line::scalar(Alu::CvtU32U16, "%r_u0", [vreg_op(&format!("%uh_bb{g}"))]));
                    body.emit(Line::scalar(Alu::ShlB32, "%r_u0", [vreg_op("%r_u0"), imm(16)]));
                    body.emit(Line::scalar(Alu::MovB32, "%f_bias", [vreg_op("%r_u0")]));
                    body.emit(Line::scalar(Alu::FmaF32, "%f_score", [vreg_op("%f_bias"), ins::Operand::Imm(ins::Imm::F32(0x3fb8aa3b)), vreg_op("%f_score")]));
                } else {
                    body.emit(Line::scalar(Alu::FmaF32, "%f_score", [vreg_op(&format!("%f_bb{g}")), ins::Operand::Imm(ins::Imm::F32(0x3fb8aa3b)), vreg_op("%f_score")]));
                }
            }
            emit_online_softmax_step(&mut body, g, Some("%p_kval"));
        }

        // 2c. Consume prefetched V[k] (`%r_vv0..3`) and update register-resident `%f_ro` directly (ZERO SMEM O traffic!).
        emit_unpack_ldg128_to_f32_from(&mut body, spec.io_dtype, ["%r_vv0", "%r_vv1", "%r_vv2", "%r_vv3"]);
        for g in 0..g_blk {
            for u in 0..vec_elems {
                let ro = format!("%f_ro{}", g * vec_elems + u);
                body.emit(Line::scalar(Alu::MulF32, &ro, [vreg_op(&ro), vreg_op(&format!("%f_al{g}"))]));
                body.emit(Line::scalar(Alu::FmaF32, &ro, [vreg_op(&format!("%f_p{g}")), vreg_op(&format!("%f_u{u}")), vreg_op(&ro)]));
            }
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_k", [vreg_op("%r_k"), imm(subwarps.into())]));
        body.emit(Line::instruction(Typed::Bra { target: "L_KV_LOOP".into() }));
        body.emit(Line::Label("L_KV_DONE".into()));

        // 2d. Parallel warp-butterfly `(m, l)` combine + in-warp subwarp `O` butterfly + parallel `v4.f32`
        // cross-warp reduction directly into vectorized global stores (replaces `g_blk * subwarps` serialized barriers).
        // Stage batched `(m, l)` in `%r_o_base` (disjoint from `%r_q_base`, which `L_KV_LOOP` still reads until
        // the first `bar.sync 0` below), falling back to the disjoint 128B header at `%r_smem_base` for `dv < 2*subwarps`.
        let batch_ml = subwarps * 2 <= dv;
        let emit_ml_and_inwarp_o = |body: &mut Vec<Line>, g: u32, ml_base_reg: &str, ml_off: u32| {
            body.emit(Line::scalar(Alu::MovF32, "%f_tmp", [ins::Operand::Imm(ins::Imm::F32(0xff800000))]));
            body.emit(Line::scalar(Alu::MovF32, "%f_ov", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_tmp", [vreg_op("%r_lane"), imm(subwarps.into())]));
            body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_lane"), imm(3)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op(ml_base_reg), imm(ml_off as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_saddr"), vreg_op("%r_soff")]));
            body.emit(Line::guarded("%p_tmp", false, Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_tmp".into(), "%f_ov".into()], addr: ins::Addr::from("%r_saddr") }));
            emit_warp_reduce_f32(body, "%f_tmp", "%f_mnew", ReduceOp::Max);
            body.emit(Line::scalar(Alu::SetpGtF32, "%p_pos", [vreg_op("%f_ov"), ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            body.emit(Line::scalar(Alu::SetpGtF32, "%p_tmp", [vreg_op("%f_mnew"), ins::Operand::Imm(ins::Imm::F32(0xff800000))]));
            body.emit(Line::scalar(Alu::AndPred, "%p_pos", [vreg_op("%p_pos"), vreg_op("%p_tmp")]));
            body.emit(Line::scalar(Alu::SubF32, "%f_tmp", [vreg_op("%f_tmp"), vreg_op("%f_mnew")]));
            body.emit(Line::scalar(Alu::SelpF32, "%f_tmp", [vreg_op("%f_tmp"), ins::Operand::Imm(ins::Imm::F32(0xff800000)), vreg_op("%p_pos")]));
            body.emit(Line::scalar(ex2, "%f_tmp", [vreg_op("%f_tmp")]));
            body.emit(Line::scalar(Alu::SelpF32, "%f_tmp", [vreg_op("%f_tmp"), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_pos")]));
            body.emit(Line::scalar(Alu::MulF32, "%f_ov", [vreg_op("%f_ov"), vreg_op("%f_tmp")]));
            emit_warp_reduce_f32(body, "%f_ov", "%f_den", ReduceOp::Sum);
            body.emit(Line::scalar(Alu::SetpGtF32, "%p_pos", [vreg_op(&format!("%f_l{g}")), ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            body.emit(Line::scalar(Alu::SetpGtF32, "%p_tmp", [vreg_op("%f_mnew"), ins::Operand::Imm(ins::Imm::F32(0xff800000))]));
            body.emit(Line::scalar(Alu::AndPred, "%p_pos", [vreg_op("%p_pos"), vreg_op("%p_tmp")]));
            body.emit(Line::scalar(Alu::SubF32, "%f_tmp", [vreg_op(&format!("%f_m{g}")), vreg_op("%f_mnew")]));
            body.emit(Line::scalar(Alu::SelpF32, "%f_tmp", [vreg_op("%f_tmp"), ins::Operand::Imm(ins::Imm::F32(0xff800000)), vreg_op("%p_pos")]));
            body.emit(Line::scalar(ex2, "%f_tmp", [vreg_op("%f_tmp")]));
            body.emit(Line::scalar(Alu::SelpF32, "%f_tmp", [vreg_op("%f_tmp"), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_pos")]));
            body.emit(Line::scalar(Alu::MovF32, &format!("%f_m{g}"), [vreg_op("%f_mnew")]));
            body.emit(Line::scalar(Alu::MovF32, &format!("%f_l{g}"), [vreg_op("%f_den")]));
            for u in 0..vec_elems {
                let ro = format!("%f_ro{}", g * vec_elems + u);
                body.emit(Line::scalar(Alu::MulF32, &ro, [vreg_op(&ro), vreg_op("%f_tmp")]));
            }
            // Collapse `32 / sub_lanes` subwarps inside each warp via `shfl.sync.bfly.b32` (zero SMEM, zero barriers).
            let mut stride = 16u32;
            while stride >= sub_lanes {
                for u in 0..vec_elems {
                    let ro = format!("%f_ro{}", g * vec_elems + u);
                    body.emit(Line::scalar(Alu::MovB32, "%b_shfl_in", [vreg_op(&ro)]));
                    body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Bfly, dst: "%b_shfl_out".into(), src: "%b_shfl_in".into(), lane: imm(stride as u64), limit: imm(31), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
                    body.emit(Line::scalar(Alu::MovB32, "%f_shfl", [vreg_op("%b_shfl_out")]));
                    body.emit(Line::scalar(Alu::AddF32, &ro, [vreg_op(&ro), vreg_op("%f_shfl")]));
                }
                stride /= 2;
            }
        };
        if batch_ml {
            body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_sub"), imm(3)]));
            for g in 0..g_blk {
                let ml_off = g * subwarps * 8;
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_gok", [imm(g as u64), vreg_op("%r_gcur")]));
                body.emit(Line::scalar(Alu::AndPred, "%p_tmp", [vreg_op("%p_sl0"), vreg_op("%p_gok")]));
                body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_o_base"), imm(ml_off as u64)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_saddr"), vreg_op("%r_soff")]));
                body.emit(Line::guarded("%p_tmp", false, Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op(&format!("%f_m{g}")), vreg_op(&format!("%f_l{g}"))], addr: ins::Addr::from("%r_saddr") }));
            }
            // Orders all warps' `(m, l)` stores into `%r_o_base` AND confirms all `L_KV_LOOP` reads of `%r_q_base` finished.
            body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
            for g in 0..g_blk {
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_gok", [imm(g as u64), vreg_op("%r_gcur")]));
                body.emit(Line::guarded("%p_gok", true, Typed::Bra { target: format!("L_ML_SKIP_{g}") }));
                emit_ml_and_inwarp_o(&mut body, g, "%r_o_base", g * subwarps * 8);
                body.emit(Line::Label(format!("L_ML_SKIP_{g}")));
            }
            // Protect all warps' `(m, l)` reads before reusing `[%r_q_base .. +g_blk*(dqk+dv)*4)` for cross-warp `O` staging.
            body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        } else {
            for g in 0..g_blk {
                if g > 0 {
                    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
                }
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_gok", [imm(g as u64), vreg_op("%r_gcur")]));
                body.emit(Line::scalar(Alu::AndPred, "%p_tmp", [vreg_op("%p_sl0"), vreg_op("%p_gok")]));
                body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_sub"), imm(3)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_smem_base"), vreg_op("%r_soff")]));
                body.emit(Line::guarded("%p_tmp", false, Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op(&format!("%f_m{g}")), vreg_op(&format!("%f_l{g}"))], addr: ins::Addr::from("%r_saddr") }));
                body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
                body.emit(Line::guarded("%p_gok", true, Typed::Bra { target: format!("L_ML_SKIP_{g}") }));
                emit_ml_and_inwarp_o(&mut body, g, "%r_smem_base", 0);
                body.emit(Line::Label(format!("L_ML_SKIP_{g}")));
            }
        }

        // Cross-warp `O` combine + direct vectorized global output store reusing `[%r_q_base .. +workspace_bytes)`.
        let emit_store_ro_v4 = |body: &mut Vec<Line>, g: u32| {
            for u in (0..vec_elems).step_by(4) {
                let b = g * vec_elems + u;
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op(&format!("%f_ro{b}")), vreg_op(&format!("%f_ro{}", b + 1)), vreg_op(&format!("%f_ro{}", b + 2)), vreg_op(&format!("%f_ro{}", b + 3))], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: (u * 4) as i64 } }));
            }
        };
        let emit_reduce_and_store_from_slots = |body: &mut Vec<Line>, g: u32, slot_base: u32, active_warps: u32| {
            let n_out_vecs = dv / out_vec_elems;
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_gok", [imm(g as u64), vreg_op("%r_gcur")]));
            body.emit(Line::guarded("%p_gok", true, Typed::Bra { target: format!("L_ST_SKIP_{g}") }));
            emit_head_lse_and_orow(body, g);
            body.emit(Line::scalar(Alu::MovU32, "%r_d", [vreg_op("%r_tid")]));
            body.emit(Line::Label(format!("L_STO_{g}")));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_ddone", [vreg_op("%r_d"), imm(n_out_vecs as u64)]));
            body.emit(Line::guarded("%p_ddone", false, Typed::Bra { target: format!("L_ST_SKIP_{g}") }));
            body.emit(Line::scalar(Alu::MulLoU32, "%r_soff", [vreg_op("%r_d"), imm((out_vec_elems * 4) as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_q_base"), imm(slot_base as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_saddr"), vreg_op("%r_soff")]));
            for h in 0..(out_vec_elems / 4) {
                let u0 = h * 4;
                let h_off = h * 16;
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec![format!("%f_u{u0}").into(), format!("%f_u{}", u0 + 1).into(), format!("%f_u{}", u0 + 2).into(), format!("%f_u{}", u0 + 3).into()], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: (h_off) as i64 } }));
                for w in 1..active_warps {
                    let w_off = w * dv * 4 + h_off;
                    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_ov".into(), "%f_ov1".into(), "%f_ov2".into(), "%f_ov3".into()], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: (w_off) as i64 } }));
                    body.emit(Line::scalar(Alu::AddF32, &format!("%f_u{u0}"), [vreg_op(&format!("%f_u{u0}")), vreg_op("%f_ov")]));
                    body.emit(Line::scalar(Alu::AddF32, &format!("%f_u{}", u0 + 1), [vreg_op(&format!("%f_u{}", u0 + 1)), vreg_op("%f_ov1")]));
                    body.emit(Line::scalar(Alu::AddF32, &format!("%f_u{}", u0 + 2), [vreg_op(&format!("%f_u{}", u0 + 2)), vreg_op("%f_ov2")]));
                    body.emit(Line::scalar(Alu::AddF32, &format!("%f_u{}", u0 + 3), [vreg_op(&format!("%f_u{}", u0 + 3)), vreg_op("%f_ov3")]));
                }
                for j in 0..4u32 {
                    body.emit(Line::scalar(Alu::MulF32, &format!("%f_u{}", u0 + j), [vreg_op(&format!("%f_u{}", u0 + j)), vreg_op("%f_invl")]));
                }
            }
            emit_vec_o_store(body, &format!("S_{g}"));
            body.emit(Line::scalar(Alu::AddU32, "%r_d", [vreg_op("%r_d"), imm(threads as u64)]));
            body.emit(Line::instruction(Typed::Bra { target: format!("L_STO_{g}") }));
            body.emit(Line::Label(format!("L_ST_SKIP_{g}")));
        };
        let o_warp_slots = (g_blk * (dqk + dv)) / dv;
        if o_warp_slots >= warps {
            let heads_per_batch = (o_warp_slots / warps).min(g_blk);
            let mut batch_start = 0u32;
            while batch_start < g_blk {
                let batch_end = (batch_start + heads_per_batch).min(g_blk);
                if batch_start > 0 {
                    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
                }
                body.emit(Line::scalar(Alu::MulLoU32, "%r_soff", [vreg_op("%r_lane"), imm((vec_elems * 4) as u64)]));
                for (slot_idx, g) in (batch_start..batch_end).enumerate() {
                    let slot_base = (slot_idx as u32) * warps * dv * 4;
                    body.emit(Line::scalar(Alu::SetpLtU32, "%p_gok", [imm(g as u64), vreg_op("%r_gcur")]));
                    body.emit(Line::scalar(Alu::SetpLtU32, "%p_tmp", [vreg_op("%r_lane"), imm(n_vec_v as u64)]));
                    body.emit(Line::scalar(Alu::AndPred, "%p_tmp", [vreg_op("%p_tmp"), vreg_op("%p_gok")]));
                    body.emit(Line::guarded("%p_tmp", true, Typed::Bra { target: format!("L_WS_{g}") }));
                    body.emit(Line::scalar(Alu::MadLoU32, "%r_saddr", [vreg_op("%r_warp"), imm((dv * 4) as u64), vreg_op("%r_q_base")]));
                    body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_saddr"), imm(slot_base as u64)]));
                    body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_saddr"), vreg_op("%r_soff")]));
                    emit_store_ro_v4(&mut body, g);
                    body.emit(Line::Label(format!("L_WS_{g}")));
                }
                body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
                for (slot_idx, g) in (batch_start..batch_end).enumerate() {
                    let slot_base = (slot_idx as u32) * warps * dv * 4;
                    emit_reduce_and_store_from_slots(&mut body, g, slot_base, warps);
                }
                batch_start = batch_end;
            }
        } else {
            let emit_warp_slot_guard = |body: &mut Vec<Line>, g: u32, lo: u32, hi: u32, skip_lbl: &str| {
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_gok", [imm(g as u64), vreg_op("%r_gcur")]));
                if lo > 0 {
                    body.emit(Line::scalar(Alu::SetpGeU32, "%p_tmp", [vreg_op("%r_warp"), imm(lo as u64)]));
                    body.emit(Line::scalar(Alu::SetpLtU32, "%p_w0", [vreg_op("%r_warp"), imm(hi as u64)]));
                    body.emit(Line::scalar(Alu::AndPred, "%p_tmp", [vreg_op("%p_tmp"), vreg_op("%p_w0")]));
                } else {
                    body.emit(Line::scalar(Alu::SetpLtU32, "%p_tmp", [vreg_op("%r_warp"), imm(hi as u64)]));
                }
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_w0", [vreg_op("%r_lane"), imm(n_vec_v as u64)]));
                body.emit(Line::scalar(Alu::AndPred, "%p_tmp", [vreg_op("%p_tmp"), vreg_op("%p_w0")]));
                body.emit(Line::scalar(Alu::AndPred, "%p_tmp", [vreg_op("%p_tmp"), vreg_op("%p_gok")]));
                body.emit(Line::guarded("%p_tmp", true, Typed::Bra { target: skip_lbl.to_string() }));
                let slot_reg = if lo > 0 {
                    body.emit(Line::scalar(Alu::SubU32, "%r_tmp", [vreg_op("%r_warp"), imm(lo as u64)]));
                    "%r_tmp"
                } else {
                    "%r_warp"
                };
                body.emit(Line::scalar(Alu::MadLoU32, "%r_saddr", [vreg_op(slot_reg), imm((dv * 4) as u64), vreg_op("%r_q_base")]));
                body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_saddr"), vreg_op("%r_soff")]));
            };
            for g in 0..g_blk {
                if g > 0 {
                    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
                }
                body.emit(Line::scalar(Alu::MulLoU32, "%r_soff", [vreg_op("%r_lane"), imm((vec_elems * 4) as u64)]));
                let mut active = warps;
                let mut round = 0u32;
                while active > o_warp_slots {
                    let step = (active / 2).min(o_warp_slots);
                    let src_lo = active - step;
                    let dst_lo = src_lo - step;
                    let (tw, tr) = (format!("L_TW_{g}_{round}"), format!("L_TR_{g}_{round}"));
                    emit_warp_slot_guard(&mut body, g, src_lo, active, &tw);
                    emit_store_ro_v4(&mut body, g);
                    body.emit(Line::Label(tw.to_string()));
                    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
                    emit_warp_slot_guard(&mut body, g, dst_lo, src_lo, &tr);
                    for u in (0..vec_elems).step_by(4) {
                        let b = g * vec_elems + u;
                        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_ov".into(), "%f_ov1".into(), "%f_ov2".into(), "%f_ov3".into()], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: (u * 4) as i64 } }));
                        body.emit(Line::scalar(Alu::AddF32, &format!("%f_ro{b}"), [vreg_op(&format!("%f_ro{b}")), vreg_op("%f_ov")]));
                        body.emit(Line::scalar(Alu::AddF32, &format!("%f_ro{}", b + 1), [vreg_op(&format!("%f_ro{}", b + 1)), vreg_op("%f_ov1")]));
                        body.emit(Line::scalar(Alu::AddF32, &format!("%f_ro{}", b + 2), [vreg_op(&format!("%f_ro{}", b + 2)), vreg_op("%f_ov2")]));
                        body.emit(Line::scalar(Alu::AddF32, &format!("%f_ro{}", b + 3), [vreg_op(&format!("%f_ro{}", b + 3)), vreg_op("%f_ov3")]));
                    }
                    body.emit(Line::Label(tr.to_string()));
                    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
                    active -= step;
                    round += 1;
                }
                let ws = format!("L_WS_{g}");
                emit_warp_slot_guard(&mut body, g, 0, active, &ws);
                emit_store_ro_v4(&mut body, g);
                body.emit(Line::Label(ws.to_string()));
                body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
                emit_reduce_and_store_from_slots(&mut body, g, 0, active);
            }
        }
    } else {
    // 2. SINGLE KV loop over `[kstart, kend)` reading K and V ONCE for all `g_cur` query heads!
    body.emit(Line::scalar(Alu::MovU32, "%r_k", [vreg_op("%r_kstart")]));
    body.emit(Line::Label("L_KV_LOOP".into()));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_kdone", [vreg_op("%r_k"), vreg_op("%r_kend")]));
    body.emit(Line::guarded("%p_kdone", false, Typed::Bra { target: "L_KV_DONE".into() }));

    if is_paged {
        emit_paged_kv_row(&mut body, plan.page_size, h_kv, spec.kv_head_major_pages, false);
    } else {
        emit_row(&mut body, "%r_b", &[(vreg_op("%r_kv_str"), "%r_k"), (imm(h_kv.into()), "%r_hkv")]);
    }
    emit_row_address(&mut body, "%rd_krow", "%rd_k", u64::from(dqk * elem_bytes));
    emit_row_address(&mut body, "%rd_vrow", "%rd_v", u64::from(dv * elem_bytes));

    // 2a. Read K[k, 0..dqk] ONCE via LDG.E.128 (or scalar) and dot against all `g_blk` Q rows!
    for g in 0..g_blk {
        body.emit(Line::scalar(Alu::MovF32, &format!("%f_dot{g}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    }
    if vec_k {
        let n_vec = dqk / vec_elems;
        body.emit(Line::scalar(Alu::MovU32, "%r_d", [vreg_op("%r_tid")]));
        body.emit(Line::Label("L_DOT".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_ddone", [vreg_op("%r_d"), imm(n_vec as u64)]));
        body.emit(Line::guarded("%p_ddone", false, Typed::Bra { target: "L_DOTE".into() }));
        body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_d"), imm(4)]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_off", [vreg_op("%r_soff")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_krow"), vreg_op("%rd_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::B32, dst: vec!["%r_v0".into(), "%r_v1".into(), "%r_v2".into(), "%r_v3".into()], addr: ins::Addr::from("%rd_ptr") }));
        emit_unpack_ldg128_to_f32(&mut body, spec.io_dtype);
        body.emit(Line::scalar(Alu::MulLoU32, "%r_soff", [vreg_op("%r_d"), imm((vec_elems * 4) as u64)]));
        for g in 0..g_blk {
            let q_goff = g * q_head_stride_bytes;
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_gok", [imm(g as u64), vreg_op("%r_gcur")]));
            body.emit(Line::guarded("%p_gok", true, Typed::Bra { target: format!("L_DK_SKIP_{g}") }));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_q_base"), imm(q_goff as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_saddr"), vreg_op("%r_soff")]));
            for u in (0..vec_elems).step_by(4) {
                let uoff = u * 4;
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_ov".into(), "%f_ov1".into(), "%f_ov2".into(), "%f_ov3".into()], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: (uoff) as i64 } }));
                body.emit(Line::scalar(Alu::FmaF32, &format!("%f_dot{g}"), [vreg_op("%f_ov"), vreg_op(&format!("%f_u{u}")), vreg_op(&format!("%f_dot{g}"))]));
                body.emit(Line::scalar(Alu::FmaF32, &format!("%f_dot{g}"), [vreg_op("%f_ov1"), vreg_op(&format!("%f_u{}", u + 1)), vreg_op(&format!("%f_dot{g}"))]));
                body.emit(Line::scalar(Alu::FmaF32, &format!("%f_dot{g}"), [vreg_op("%f_ov2"), vreg_op(&format!("%f_u{}", u + 2)), vreg_op(&format!("%f_dot{g}"))]));
                body.emit(Line::scalar(Alu::FmaF32, &format!("%f_dot{g}"), [vreg_op("%f_ov3"), vreg_op(&format!("%f_u{}", u + 3)), vreg_op(&format!("%f_dot{g}"))]));
            }
            body.emit(Line::Label(format!("L_DK_SKIP_{g}")));
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_d", [vreg_op("%r_d"), imm(threads as u64)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_DOT".into() }));
        body.emit(Line::Label("L_DOTE".into()));
    } else {
        body.emit(Line::scalar(Alu::MovU32, "%r_d", [vreg_op("%r_tid")]));
        body.emit(Line::Label("L_DOT".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_ddone", [vreg_op("%r_d"), imm(dqk.into())]));
        body.emit(Line::guarded("%p_ddone", false, Typed::Bra { target: "L_DOTE".into() }));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_d"), imm(elem_bytes as u64)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_krow"), vreg_op("%rd_off")]));
        emit_scalar_load_to_f32(&mut body, "%f_kv", "%rd_ptr", spec.io_dtype);
        body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_d"), imm(2)]));
        for g in 0..g_blk {
            let q_goff = g * q_head_stride_bytes;
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_gok", [imm(g as u64), vreg_op("%r_gcur")]));
            body.emit(Line::guarded("%p_gok", true, Typed::Bra { target: format!("L_DK_SKIP_{g}") }));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_q_base"), imm(q_goff as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_saddr"), vreg_op("%r_soff")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_qv".into()], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::scalar(Alu::FmaF32, &format!("%f_dot{g}"), [vreg_op("%f_qv"), vreg_op("%f_kv"), vreg_op(&format!("%f_dot{g}"))]));
            body.emit(Line::Label(format!("L_DK_SKIP_{g}")));
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_d", [vreg_op("%r_d"), imm(threads as u64)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_DOT".into() }));
        body.emit(Line::Label("L_DOTE".into()));
    }

    // 2b. Block-reduce each head's score and compute online softmax `(alpha_g, p_g)`.
    for g in 0..g_blk {
        emit_block_reduce_f32(
            &mut body,
            &format!("%f_dot{g}"),
            "%f_score",
            ReduceOp::Sum,
            warps,
            0,
            &format!("dec_d{g}"),
        );
        if req.softcap {
            emit_softcap_tanh_f32(&mut body, "%f_score", None, req.accurate);
        } else {
            body.emit(Line::scalar(Alu::MulF32, "%f_score", [vreg_op("%f_score"), vreg_op("%f_scale")]));
        }
        if let Some(bb) = opts.band_bias {
            emit_decode_band_bias(&mut body, bb, g);
        }
        emit_online_softmax_step(&mut body, g, None);
    }

    // 2c. Read V[k, 0..dv] ONCE via LDG.E.128 (or scalar) and update all `g_blk` O rows!
    if vec_v {
        let n_vec = dv / vec_elems;
        body.emit(Line::scalar(Alu::MovU32, "%r_d", [vreg_op("%r_tid")]));
        body.emit(Line::Label("L_ACC_V".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_ddone", [vreg_op("%r_d"), imm(n_vec as u64)]));
        body.emit(Line::guarded("%p_ddone", false, Typed::Bra { target: "L_ACC_VE".into() }));
        body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_d"), imm(4)]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_off", [vreg_op("%r_soff")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_vrow"), vreg_op("%rd_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::B32, dst: vec!["%r_v0".into(), "%r_v1".into(), "%r_v2".into(), "%r_v3".into()], addr: ins::Addr::from("%rd_ptr") }));
        emit_unpack_ldg128_to_f32(&mut body, spec.io_dtype);
        body.emit(Line::scalar(Alu::MulLoU32, "%r_soff", [vreg_op("%r_d"), imm((vec_elems * 4) as u64)]));
        for g in 0..g_blk {
            let o_goff = g * o_head_stride_bytes;
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_gok", [imm(g as u64), vreg_op("%r_gcur")]));
            body.emit(Line::guarded("%p_gok", true, Typed::Bra { target: format!("L_DV_SKIP_{g}") }));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_o_base"), imm(o_goff as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_saddr"), vreg_op("%r_soff")]));
            if o_smem_aligned16 {
                for u in (0..vec_elems).step_by(4) {
                    let uoff = u * 4;
                    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_ov".into(), "%f_ov1".into(), "%f_ov2".into(), "%f_ov3".into()], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: (uoff) as i64 } }));
                    body.emit(Line::scalar(Alu::MulF32, "%f_ov", [vreg_op("%f_ov"), vreg_op(&format!("%f_al{g}"))]));
                    body.emit(Line::scalar(Alu::MulF32, "%f_ov1", [vreg_op("%f_ov1"), vreg_op(&format!("%f_al{g}"))]));
                    body.emit(Line::scalar(Alu::MulF32, "%f_ov2", [vreg_op("%f_ov2"), vreg_op(&format!("%f_al{g}"))]));
                    body.emit(Line::scalar(Alu::MulF32, "%f_ov3", [vreg_op("%f_ov3"), vreg_op(&format!("%f_al{g}"))]));
                    body.emit(Line::scalar(Alu::FmaF32, "%f_ov", [vreg_op(&format!("%f_p{g}")), vreg_op(&format!("%f_u{u}")), vreg_op("%f_ov")]));
                    body.emit(Line::scalar(Alu::FmaF32, "%f_ov1", [vreg_op(&format!("%f_p{g}")), vreg_op(&format!("%f_u{}", u + 1)), vreg_op("%f_ov1")]));
                    body.emit(Line::scalar(Alu::FmaF32, "%f_ov2", [vreg_op(&format!("%f_p{g}")), vreg_op(&format!("%f_u{}", u + 2)), vreg_op("%f_ov2")]));
                    body.emit(Line::scalar(Alu::FmaF32, "%f_ov3", [vreg_op(&format!("%f_p{g}")), vreg_op(&format!("%f_u{}", u + 3)), vreg_op("%f_ov3")]));
                    body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_ov"), vreg_op("%f_ov1"), vreg_op("%f_ov2"), vreg_op("%f_ov3")], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: (uoff) as i64 } }));
                }
            } else {
                for u in 0..vec_elems {
                    let uoff = u * 4;
                    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_ov".into()], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: (uoff) as i64 } }));
                    body.emit(Line::scalar(Alu::MulF32, "%f_ov", [vreg_op("%f_ov"), vreg_op(&format!("%f_al{g}"))]));
                    body.emit(Line::scalar(Alu::FmaF32, "%f_ov", [vreg_op(&format!("%f_p{g}")), vreg_op(&format!("%f_u{u}")), vreg_op("%f_ov")]));
                    body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_ov")], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: (uoff) as i64 } }));
                }
            }
            body.emit(Line::Label(format!("L_DV_SKIP_{g}")));
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_d", [vreg_op("%r_d"), imm(threads as u64)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_ACC_V".into() }));
        body.emit(Line::Label("L_ACC_VE".into()));
    } else {
        body.emit(Line::scalar(Alu::MovU32, "%r_d", [vreg_op("%r_tid")]));
        body.emit(Line::Label("L_ACC_V".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_ddone", [vreg_op("%r_d"), imm(dv as u64)]));
        body.emit(Line::guarded("%p_ddone", false, Typed::Bra { target: "L_ACC_VE".into() }));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_d"), imm(elem_bytes as u64)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_vrow"), vreg_op("%rd_off")]));
        emit_scalar_load_to_f32(&mut body, "%f_vv", "%rd_ptr", spec.io_dtype);
        body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_d"), imm(2)]));
        for g in 0..g_blk {
            let o_goff = g * o_head_stride_bytes;
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_gok", [imm(g as u64), vreg_op("%r_gcur")]));
            body.emit(Line::guarded("%p_gok", true, Typed::Bra { target: format!("L_DV_SKIP_{g}") }));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_o_base"), imm(o_goff as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_saddr"), vreg_op("%r_soff")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_ov".into()], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::scalar(Alu::MulF32, "%f_ov", [vreg_op("%f_ov"), vreg_op(&format!("%f_al{g}"))]));
            body.emit(Line::scalar(Alu::FmaF32, "%f_ov", [vreg_op(&format!("%f_p{g}")), vreg_op("%f_vv"), vreg_op("%f_ov")]));
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_ov")], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::Label(format!("L_DV_SKIP_{g}")));
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_d", [vreg_op("%r_d"), imm(threads as u64)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_ACC_V".into() }));
        body.emit(Line::Label("L_ACC_VE".into()));
    }
    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
    body.emit(Line::Label("L_KV_NEXT".into()));
    body.emit(Line::scalar(Alu::AddU32, "%r_k", [vreg_op("%r_k"), imm(1)]));
    body.emit(Line::instruction(Typed::Bra { target: "L_KV_LOOP".into() }));

    // 3. Non-striped epilogue: normalize & store each of the `g_cur` heads (vectorized 16B when `vec_out`).
    body.emit(Line::Label("L_KV_DONE".into()));
    for g in 0..g_blk {
        let o_goff = g * o_head_stride_bytes;
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_gok", [imm(g as u64), vreg_op("%r_gcur")]));
        body.emit(Line::guarded("%p_gok", true, Typed::Bra { target: format!("L_ST_SKIP_{g}") }));
        emit_head_lse_and_orow(&mut body, g);
        if vec_out && o_smem_aligned16 {
            let n_out_vecs = dv / out_vec_elems;
            body.emit(Line::scalar(Alu::MovU32, "%r_d", [vreg_op("%r_tid")]));
            body.emit(Line::Label(format!("L_STO_{g}")));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_ddone", [vreg_op("%r_d"), imm(n_out_vecs as u64)]));
            body.emit(Line::guarded("%p_ddone", false, Typed::Bra { target: format!("L_ST_SKIP_{g}") }));
            body.emit(Line::scalar(Alu::MulLoU32, "%r_soff", [vreg_op("%r_d"), imm((out_vec_elems * 4) as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_o_base"), imm(o_goff as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_saddr"), vreg_op("%r_soff")]));
            for h in 0..(out_vec_elems / 4) {
                let u0 = h * 4;
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec![format!("%f_u{u0}").into(), format!("%f_u{}", u0 + 1).into(), format!("%f_u{}", u0 + 2).into(), format!("%f_u{}", u0 + 3).into()], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: (h * 16) as i64 } }));
                for j in 0..4u32 {
                    body.emit(Line::scalar(Alu::MulF32, &format!("%f_u{}", u0 + j), [vreg_op(&format!("%f_u{}", u0 + j)), vreg_op("%f_invl")]));
                }
            }
            emit_vec_o_store(&mut body, &format!("N_{g}"));
            body.emit(Line::scalar(Alu::AddU32, "%r_d", [vreg_op("%r_d"), imm(threads as u64)]));
            body.emit(Line::instruction(Typed::Bra { target: format!("L_STO_{g}") }));
        } else {
            body.emit(Line::scalar(Alu::MovU32, "%r_d", [vreg_op("%r_tid")]));
            body.emit(Line::Label(format!("L_STO_{g}")));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_ddone", [vreg_op("%r_d"), imm(dv as u64)]));
            body.emit(Line::guarded("%p_ddone", false, Typed::Bra { target: format!("L_ST_SKIP_{g}") }));
            body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_d"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_o_base"), imm(o_goff as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_saddr"), vreg_op("%r_soff")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_ov".into()], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::scalar(Alu::MulF32, "%f_ov", [vreg_op("%f_ov"), vreg_op("%f_invl")]));
            if let Some(gate) = opts.gate {
                emit_decode_gate(&mut body, gate, "%r_d", &["%f_ov"]);
            }
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_d"), imm(out_elem_bytes as u64)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_orow"), vreg_op("%rd_off")]));
            emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_ov", out_dtype);
            body.emit(Line::scalar(Alu::AddU32, "%r_d", [vreg_op("%r_d"), imm(threads as u64)]));
            body.emit(Line::instruction(Typed::Bra { target: format!("L_STO_{g}") }));
        }
        body.emit(Line::Label(format!("L_ST_SKIP_{g}")));
    }
    }
    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
    body.emit(Line::scalar(Alu::AddU32, "%r_gbase", [vreg_op("%r_gbase"), imm(g_blk.into())]));
    body.emit(Line::instruction(Typed::Bra { target: "L_GQA_GRP".into() }));

    body.emit(Line::Label("L_EXIT".into()));
    super::emit_pdl_exit(&mut body, req.uses_pdl, Some(crate::codegen::inst::PtxInst::BarSync { id: 0, threads: None, aligned: true }));

    let mut reg_decls = vec![
        PtxRegDecl::named(
            PtxType::Pred,
            &[
                "%p_oob", "%p_tmp", "%p_gdone", "%p_gok", "%p_ddone", "%p_sp0", "%p_kdone",
                "%p_pos", "%p_t0", "%p_lane0", "%p_w0", "%p_inw", "%p_kok", "%p_vok", "%p_sl0",
                "%p_kval", "%p_o_al",
            ],
        ),
        PtxRegDecl::named(PtxType::B16, &["%h0"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(
            PtxType::B32,
            &["%b_shfl_in", "%b_shfl_out", "%r_v0", "%r_v1", "%r_v2", "%r_v3"],
        ),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_B", "%r_Sq", "%r_kv_str", "%r_max_pg", "%r_num_pg", "%r_tid", "%r_lane",
                "%r_warp", "%r_sp", "%r_bkv", "%r_qi", "%r_b", "%r_hkv", "%r_smem_base",
                "%r_q_base", "%r_o_base", "%r_kv_len", "%r_klo", "%r_khi", "%r_tmp", "%r_qpos",
                "%r_span", "%r_sp_sz", "%r_kstart", "%r_kend", "%r_gbase", "%r_gcur", "%r_gi",
                "%r_hq", "%r_d", "%r_soff", "%r_saddr", "%r_k", "%r_pidx", "%r_poff",
                "%r_phys_pg", "%r_bh", "%r_cvt", "%r_u0", "%r_sub", "%r_slane", "%r_kloop_end",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_q", "%rd_k", "%rd_v", "%rd_sstart", "%rd_send", "%rd_lens", "%rd_pt", "%rd_sinks", "%rd_po",
                "%rd_plse", "%rd_smem", "%rd_off", "%rd_ptr", "%rd_row", "%rd_count", "%rd_qrow", "%rd_krow",
                "%rd_vrow", "%rd_orow",
            ],
        ),
        PtxRegDecl::bank(PtxType::F32, "%f_m", g_blk),
        PtxRegDecl::bank(PtxType::F32, "%f_l", g_blk),
        PtxRegDecl::bank(PtxType::F32, "%f_dot", g_blk),
        PtxRegDecl::bank(PtxType::F32, "%f_al", g_blk),
        PtxRegDecl::bank(PtxType::F32, "%f_p", g_blk),
        PtxRegDecl::bank(PtxType::F32, "%f_u", 8),
        PtxRegDecl::named(
            PtxType::F32,
            &[
                "%f_scale", "%f_cap", "%f_cap_log2e", "%f_scale_inv_cap", "%f_v", "%f_qv", "%f_kv",
                "%f_score", "%f_tmp", "%f_mnew", "%f_ov", "%f_ov1", "%f_ov2", "%f_ov3", "%f_vv",
                "%f_den", "%f_invl", "%f_lse", "%f_shfl", "%f_wacc", "%f_sc_z", "%f_sc_e",
                "%f_sc_den", "%f_t",
            ],
        ),
    ];
    if is_paged {
        reg_decls.push(PtxRegDecl::named(PtxType::U32, &["%r_pidx_cur"]));
    }
    if let Some(bb) = opts.band_bias {
        reg_decls.push(PtxRegDecl::named(PtxType::Pred, &["%p_bc"]));
        reg_decls.push(PtxRegDecl::named(PtxType::U32, &["%r_band_o", "%r_bc"]));
        reg_decls.push(PtxRegDecl::named(PtxType::U64, &["%rd_bias", "%rd_band_o"]));
        reg_decls.push(PtxRegDecl::bank(PtxType::U64, "%rd_brow", g_blk));
        reg_decls.push(PtxRegDecl::named(PtxType::F32, &["%f_bias"]));
        if striped {
            if bb.bf16 {
                reg_decls.push(PtxRegDecl::bank(PtxType::U16, "%uh_bb", g_blk));
            } else {
                reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_bb", g_blk));
            }
        }
    }
    if opts.gate.is_some() {
        reg_decls.extend([
            PtxRegDecl::named(PtxType::F32, &surface::GATE_ACT_F32S),
            PtxRegDecl::named(PtxType::B32, &["%r_gcv"]),
            PtxRegDecl::named(PtxType::U64, &["%rd_gate_row", "%rd_gate_at"]),
            PtxRegDecl::named(PtxType::Pred, &surface::GATE_ACT_PREDS),
        ]);
    }
    if striped {
        reg_decls.push(PtxRegDecl::named(PtxType::B32, &["%r_vv0", "%r_vv1", "%r_vv2", "%r_vv3"]));
        reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_ro", g_blk * vec_elems));
        if q_in_regs {
            reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_rq", g_blk * vec_elems));
        } else {
            reg_decls.push(PtxRegDecl::named(PtxType::F32, &["%f_q0", "%f_q1", "%f_q2", "%f_q3"]));
        }
    }

    block_kernel(
        kernel_name, params, [threads, 1, 1],
        (Some(MIN_CTAS), None), Some("smem_dec".into()),
        reg_decls, body.into(),
    )
}

/// A merge of a split decode's partials (`[BH, Sq, splits, Dv]` `f32`, each normalized with its LSE `[BH, Sq, splits]`,
/// by powers of 2 as every statistic of Rime's) into the output (`[BH, Sq, Dv]` in `io_dtype`) and its LSE (`[BH, Sq]`),
/// each row's sink (`f32 [Hq]`, or `[B, Sq, Hq]`) and carried state (peak and total `[B, Hq, Sq]`, values
/// `[B, Sq, Hq, Dv]`) joining as more parts, in that order after the partials.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeMergeSpec {
    pub target_sm: TargetSm,
    pub io_dtype: ReductionIoDType,
    pub splits: u32,
    pub value_dim: u32,
    /// Query heads of a batch row: `BH = B * heads`.
    pub heads: u32,
    pub sinks: Option<Sinks>,
    pub carried: Option<Carried>,
    /// The output's gate (`[B, Sq, Hq, Dv|1]` in its own `gate.dtype`), which the merge applies in FP32 before rounding.
    pub gate: Option<Gate>,
    pub accurate: bool,
    pub uses_pdl: bool,
}

/// Emits `spec`'s merge for its target.
pub fn emit_decode_merge_ptx(spec: DecodeMergeSpec) -> Result<GeneratedKernel, EmitError<AttentionPlanError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(AttentionPlanError::Legalize)?;
    emit_decode_merge_ptx_with_facts(spec, facts)
}

/// Plans `spec`'s merge on `facts` without emitting it: one CTA of 128 threads a row (`[BH, Sq]` of them), the weights
/// of its parts in shared memory.
pub fn plan_decode_merge_with_facts(
    spec: DecodeMergeSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedAttentionKernel, AttentionPlanError> {
    let (splits, dv, heads) = (spec.splits, spec.value_dim, spec.heads);
    // The ABI divides the rows by the heads, a 16-bit factor; a step's parts lie within 32-bit offsets of each other.
    if splits == 0
        || dv == 0
        || heads == 0
        || heads > u32::from(u16::MAX)
        || dv.checked_mul(4 * PARTS_MERGED_AT_ONCE).is_none()
        || spec.gate.is_some_and(|g| g.keeps_ungated || !f32::from_bits(g.scale).is_finite())
    {
        return Err(AttentionPlanError::InvalidDimensions);
    }
    let threads = 128u32;
    let smem_bytes = decode_merge_smem_bytes(splits).ok_or(AttentionPlanError::SmemBudgetExceeded)?;
    if smem_bytes > facts.max_smem_bytes {
        return Err(AttentionPlanError::SmemBudgetExceeded);
    }
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let gate_tag = gate_spec_tag(spec.gate);
    let spec_key = format!(
        "rime_attn_decode_merge_{}_sp{splits}_dv{dv}_h{heads}{}{}{}{}{}_{arch}",
        spec.io_dtype.tag(),
        match spec.sinks {
            Some(Sinks::Head) => "_sinkh",
            Some(Sinks::Query) => "_sinkq",
            None => "",
        },
        match spec.carried {
            Some(Carried { values: true }) => "_carv",
            Some(Carried { values: false }) => "_car",
            None => "",
        },
        gate_tag,
        if spec.accurate { "_acc" } else { "" },
        if spec.uses_pdl { "_pdl" } else { "" },
    );
    let kernel_name = crate::codegen::ir::kernel_symbol(
        &format!("rime_attn_decode_merge_{}", spec.io_dtype.tag()),
        &spec_key,
    );
    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let f32_mask = dtype_bit(BufferDType::F32);
    let any = DimConstraint::AnyPos;
    let (bh, sq) = (DimConstraint::EqArgDim { arg: 0, dim: 0 }, DimConstraint::EqArgDim { arg: 0, dim: 1 });
    let batch = DimConstraint::DivArgDim { arg: 0, dim: 0, div: heads as u16 };
    let h_fix = DimConstraint::Fixed(heads.into());
    let mut abi = KernelAbiBuilder::new(12);
    abi.push_device_arg("p_po", buf_spec_4d(f32_mask, any, any, DimConstraint::Fixed(splits.into()), DimConstraint::Fixed(dv.into())));
    abi.push_device_arg("p_plse", buf_spec_3d(f32_mask, bh, sq, DimConstraint::Fixed(splits.into())));
    match spec.sinks {
        Some(Sinks::Head) => { abi.push_device_arg("p_sinks", buf_spec_1d(f32_mask, h_fix)); }
        Some(Sinks::Query) => { abi.push_device_arg("p_sinks", buf_spec_3d(f32_mask, batch, sq, h_fix)); }
        None => {}
    }
    if let Some(carried) = spec.carried {
        let stats = buf_spec_3d(f32_mask, batch, h_fix, sq);
        abi.push_device_arg("p_cm", stats);
        abi.push_device_arg("p_cl", stats);
        if carried.values {
            abi.push_device_arg("p_cacc", buf_spec_4d(f32_mask, batch, sq, h_fix, DimConstraint::Fixed(dv.into())));
        }
    }
    if let Some(gate) = spec.gate {
        let gate_mask = dtype_bit(io_to_buffer_dtype(gate.dtype));
        abi.push_device_arg("p_gate", buf_spec_4d(gate_mask, batch, sq, h_fix, DimConstraint::Fixed(u64::from(if gate.per_head { 1 } else { dv }))));
    }
    abi.push_ret("p_out", buf_spec_slice(io_mask, &[bh, sq, DimConstraint::EqArgDim { arg: 0, dim: 3 }]));
    abi.push_ret("p_lse", buf_spec_2d(f32_mask, bh, sq));
    abi.push_scalar_u32s(&[
        ("p_bh", ScalarParamRule::EqArgDim { arg: 0, dim: 0 }),
        ("p_seq_q", ScalarParamRule::EqArgDim { arg: 0, dim: 1 }),
    ]);
    let (params, formal_abi) = abi.finish(
        (threads, 1, [GridDimRule::EqArgDim { arg: 0, dim: 0 }, GridDimRule::EqArgDim { arg: 0, dim: 1 }, GridDimRule::Fixed(1)], smem_bytes),
        false,
        Vec::new(),
    );
    let legalize_req = decode_request(spec.target_sm, spec.io_dtype, threads, 1, smem_bytes, 0, spec.uses_pdl);
    let isa_plan = legalize_attention_request(legalize_req, facts)?;
    let launch_plan = AttentionLaunchPlan {
        family: facts.family,
        block_q: 1,
        block_kv: 1,
        head_dim: dv,
        value_dim: dv,
        gqa_ratio: 1,
        gqa_packed_q: false,
        gqa_group_tile: 1,
        uses_tensor_core: false,
        stages: 1,
        cluster_ctas: 1,
        uses_cta_group_2: false,
        threads_per_block: threads,
        smem_bytes,
        tmem_columns: 0,
        kv_splits: splits,
        page_size: 0,
        swizzle: crate::codegen::ir::SwizzleMode::None,
    };
    Ok(PlannedAttentionKernel {
        target_sm: spec.target_sm,
        isa_plan,
        launch_plan,
        tmem_columns: 0,
        threads_per_block: threads,
        formal_abi,
        kernel_name,
        params,
    })
}

/// Emits `spec`'s merge on `facts`: warp 0 computes the splits' weights in parallel via `shfl.sync`
/// (in registers with zero intermediate SMEM round-trips when `splits <= 32`, else striding 32 lanes),
/// lane 0 folds any sink and carried state and writes the merged LSE, and after one `bar.sync 0` every
/// thread sums its columns of the partials (and carried values) by those weights, several loads at a time.
pub fn emit_decode_merge_ptx_with_facts(
    spec: DecodeMergeSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<AttentionPlanError>> {
    let planned = plan_decode_merge_with_facts(spec, facts)?;
    let (splits, dv, heads) = (spec.splits, spec.value_dim, spec.heads);
    let elem_bytes = spec.io_dtype.element_bytes();
    let threads = planned.threads_per_block;
    let vec4 = dv.is_multiple_of(4);
    let values = spec.carried.is_some_and(|carried| carried.values);
    let in_warp_regs = splits <= 32;

    let mut body = Vec::<Line>::with_capacity(256);
    if spec.uses_pdl {
        body.emit(Line::instruction(Typed::DependencyWait));
    }
    for (reg, param) in [("%rd_po", "p_po"), ("%rd_plse", "p_plse"), ("%rd_out", "p_out"), ("%rd_lse", "p_lse")] {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec![reg.to_string().into()], addr: ins::Addr { base: ins::Operand::Symbol(param.to_string()), offset: 0 } }));
        body.emit(Line::scalar(Alu::CvtaGlobalU64, reg, [vreg_op(reg)]));
    }
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_BH".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_bh".into()), offset: 0 } }));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_Sq".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_seq_q".into()), offset: 0 } }));
    body.emit(Line::scalar(Alu::MovU32, "%r_tid", [ins::Operand::Special(ins::SpecialReg::Tid(ins::Axis::X))]));
    body.emit(Line::scalar(Alu::MovU32, "%r_bh", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::X))]));
    body.emit(Line::scalar(Alu::MovU32, "%r_qi", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::Y))]));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_oob", [vreg_op("%r_bh"), vreg_op("%r_BH")]));
    body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: "L_EXIT".into() }));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_oob", [vreg_op("%r_qi"), vreg_op("%r_Sq")]));
    body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: "L_EXIT".into() }));
    body.emit(Line::scalar(Alu::DivU32, "%r_b", [vreg_op("%r_bh"), imm(heads.into())]));
    body.emit(Line::scalar(Alu::RemU32, "%r_h", [vreg_op("%r_bh"), imm(heads.into())]));
    body.emit(Line::scalar(Alu::MovU64, "%rd_smem", [ins::Operand::Symbol("smem_mrg".into())]));
    body.emit(Line::scalar(Alu::CvtU32U64, "%r_smem_base", [vreg_op("%rd_smem")]));
    emit_row(&mut body, "%r_bh", &[(vreg_op("%r_Sq"), "%r_qi")]);
    // The row's statistic in `[BH, Sq]`, as the carried state's `[B, Hq, Sq]` lays it too.
    body.emit(Line::scalar(Alu::MovU64, "%rd_stat", [vreg_op("%rd_row")]));
    emit_row_address(&mut body, "%rd_lse_base", "%rd_plse", u64::from(splits) * 4);

    let warp_bcast0 = |body: &mut Vec<Line>, reg: &str| {
        body.emit(Line::scalar(Alu::MovB32, "%b_shfl_in", [vreg_op(reg)]));
        body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Idx, dst: "%b_shfl_out".into(), src: "%b_shfl_in".into(), lane: imm(0), limit: imm(31), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
        body.emit(Line::scalar(Alu::MovB32, reg, [vreg_op("%b_shfl_out")]));
    };
    let load_f32 = |body: &mut Vec<Line>, dst: &str, param: &str, offset: &str| {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_ptr".into()], addr: ins::Addr { base: ins::Operand::Symbol(param.to_string()), offset: 0 } }));
        body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_ptr", [vreg_op("%rd_ptr")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ptr"), vreg_op(offset)]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec![dst.into()], addr: ins::Addr::from("%rd_ptr") }));
    };

    // Warp 0 (`%r_tid < 32`) computes all split weights in parallel; other warps wait at the single `bar.sync 0`.
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_w0", [vreg_op("%r_tid"), imm(32)]));
    body.emit(Line::guarded("%p_w0", true, Typed::Bra { target: "L_AFTER_W".into() }));
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_t0", [vreg_op("%r_tid"), imm(0)]));
    if in_warp_regs {
        body.emit(Line::scalar(Alu::MovF32, "%f_v", [ins::Operand::Imm(ins::Imm::F32(0xFF800000))]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_sdone", [vreg_op("%r_tid"), imm(splits as u64)]));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_tid"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_lse_base"), vreg_op("%rd_off")]));
        body.emit(Line::guarded("%p_sdone", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_v".into()], addr: ins::Addr::from("%rd_ptr") }));
        body.emit(Line::scalar(Alu::MovF32, "%f_m", [vreg_op("%f_v")]));
    } else {
        body.emit(Line::scalar(Alu::MovF32, "%f_m", [ins::Operand::Imm(ins::Imm::F32(0xFF800000))]));
        body.emit(Line::scalar(Alu::MovU32, "%r_s", [vreg_op("%r_tid")]));
        body.emit(Line::Label("L_MAX".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_sdone", [vreg_op("%r_s"), imm(splits as u64)]));
        body.emit(Line::guarded("%p_sdone", false, Typed::Bra { target: "L_MAX_DONE".into() }));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_s"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_lse_base"), vreg_op("%rd_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_v".into()], addr: ins::Addr::from("%rd_ptr") }));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_saddr", [vreg_op("%r_s"), imm(4), vreg_op("%r_smem_base")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_v")], addr: ins::Addr::from("%r_saddr") }));
        body.emit(Line::scalar(Alu::MaxF32, "%f_m", [vreg_op("%f_m"), vreg_op("%f_v")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_s", [vreg_op("%r_s"), imm(32)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_MAX".into() }));
        body.emit(Line::Label("L_MAX_DONE".into()));
    }
    emit_warp_reduce_f32(&mut body, "%f_m", "%f_m", ReduceOp::Max);
    body.emit(Line::guarded("%p_t0", true, Typed::Bra { target: "L_BCAST_M".into() }));
    match spec.sinks {
        Some(Sinks::Head) => body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_h"), imm(4)])),
        Some(Sinks::Query) => body.emit_all([
            Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_b"), vreg_op("%r_Sq")]),
            Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_qi")]),
            Line::scalar(Alu::AddU64, "%rd_off", [vreg_op("%rd_off"), vreg_op("%rd_tmp")]),
            Line::scalar(Alu::MulLoU64, "%rd_off", [vreg_op("%rd_off"), imm(heads.into())]),
            Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_h")]),
            Line::scalar(Alu::AddU64, "%rd_off", [vreg_op("%rd_off"), vreg_op("%rd_tmp")]),
            Line::scalar(Alu::ShlB64, "%rd_off", [vreg_op("%rd_off"), imm(2)]),
        ]),
        None => {}
    }
    if spec.sinks.is_some() {
        load_f32(&mut body, "%f_sink", "p_sinks", "%rd_off");
        body.emit(Line::scalar(Alu::MulF32, "%f_sink", [vreg_op("%f_sink"), ins::Operand::Imm(ins::Imm::F32(std::f32::consts::LOG2_E.to_bits()))]));
        body.emit(Line::scalar(Alu::MaxF32, "%f_m", [vreg_op("%f_m"), vreg_op("%f_sink")]));
    }
    if spec.carried.is_some() {
        // A carried state of no total has nothing; its LSE is `m + log2(l)`.
        body.emit(Line::scalar(Alu::ShlB64, "%rd_off", [vreg_op("%rd_stat"), imm(2)]));
        load_f32(&mut body, "%f_cm", "p_cm", "%rd_off");
        load_f32(&mut body, "%f_cl", "p_cl", "%rd_off");
        body.emit(Line::scalar(Alu::MulF32, "%f_cm", [vreg_op("%f_cm"), ins::Operand::Imm(ins::Imm::F32(std::f32::consts::LOG2_E.to_bits()))]));
        body.emit(Line::scalar(Alu::SetpGtF32, "%p_cl", [vreg_op("%f_cl"), ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        body.emit(Line::scalar(Alu::Lg2F32, "%f_tmp", [vreg_op("%f_cl")]));
        body.emit(Line::scalar(Alu::AddF32, "%f_tmp", [vreg_op("%f_cm"), vreg_op("%f_tmp")]));
        body.emit(Line::guarded("%p_cl", false, Typed::Scalar { op: Alu::MaxF32, dst: "%f_m".into(), srcs: vec![vreg_op("%f_m"), vreg_op("%f_tmp")] }));
    }
    // Every part of `-inf` weighs nothing, so that a row of none has no weight at all.
    body.emit(Line::scalar(Alu::SetpEqF32, "%p_none", [vreg_op("%f_m"), ins::Operand::Imm(ins::Imm::F32(0xFF800000))]));
    body.emit(Line::scalar(Alu::SelpF32, "%f_m", [ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%f_m"), vreg_op("%p_none")]));
    body.emit(Line::Label("L_BCAST_M".into()));
    warp_bcast0(&mut body, "%f_m");
    if in_warp_regs {
        body.emit(Line::scalar(Alu::SetpGtF32, "%p_fin", [vreg_op("%f_v"), ins::Operand::Imm(ins::Imm::F32(0xFF800000))]));
        body.emit(Line::scalar(Alu::SubF32, "%f_tmp", [vreg_op("%f_v"), vreg_op("%f_m")]));
        body.emit(Line::scalar(Alu::Ex2F32, "%f_v", [vreg_op("%f_tmp")]));
        body.emit(Line::scalar(Alu::SelpF32, "%f_v", [vreg_op("%f_v"), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_fin")]));
        body.emit(Line::scalar(Alu::MovF32, "%f_sum", [vreg_op("%f_v")]));
    } else {
        body.emit(Line::scalar(Alu::MovF32, "%f_sum", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        body.emit(Line::scalar(Alu::MovU32, "%r_s", [vreg_op("%r_tid")]));
        body.emit(Line::Label("L_EXP".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_sdone", [vreg_op("%r_s"), imm(splits as u64)]));
        body.emit(Line::guarded("%p_sdone", false, Typed::Bra { target: "L_EXP_DONE".into() }));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_saddr", [vreg_op("%r_s"), imm(4), vreg_op("%r_smem_base")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_v".into()], addr: ins::Addr::from("%r_saddr") }));
        body.emit(Line::scalar(Alu::SetpGtF32, "%p_fin", [vreg_op("%f_v"), ins::Operand::Imm(ins::Imm::F32(0xFF800000))]));
        body.emit(Line::scalar(Alu::SubF32, "%f_tmp", [vreg_op("%f_v"), vreg_op("%f_m")]));
        body.emit(Line::scalar(Alu::Ex2F32, "%f_tmp", [vreg_op("%f_tmp")]));
        body.emit(Line::scalar(Alu::SelpF32, "%f_tmp", [vreg_op("%f_tmp"), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_fin")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_tmp")], addr: ins::Addr::from("%r_saddr") }));
        body.emit(Line::scalar(Alu::AddF32, "%f_sum", [vreg_op("%f_sum"), vreg_op("%f_tmp")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_s", [vreg_op("%r_s"), imm(32)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_EXP".into() }));
        body.emit(Line::Label("L_EXP_DONE".into()));
    }
    emit_warp_reduce_f32(&mut body, "%f_sum", "%f_sum", ReduceOp::Sum);
    body.emit(Line::guarded("%p_t0", true, Typed::Bra { target: "L_BCAST_INV".into() }));
    if spec.sinks.is_some() {
        body.emit(Line::scalar(Alu::SubF32, "%f_tmp", [vreg_op("%f_sink"), vreg_op("%f_m")]));
        body.emit(Line::scalar(Alu::Ex2F32, "%f_tmp", [vreg_op("%f_tmp")]));
        body.emit(Line::scalar(Alu::AddF32, "%f_sum", [vreg_op("%f_sum"), vreg_op("%f_tmp")]));
    }
    if spec.carried.is_some() {
        // The carried values weigh `2^(m - M)`, their total `l` times that.
        body.emit(Line::scalar(Alu::SubF32, "%f_cw", [vreg_op("%f_cm"), vreg_op("%f_m")]));
        body.emit(Line::scalar(Alu::Ex2F32, "%f_cw", [vreg_op("%f_cw")]));
        body.emit(Line::scalar(Alu::SelpF32, "%f_cw", [vreg_op("%f_cw"), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_cl")]));
        body.emit(Line::scalar(Alu::FmaF32, "%f_sum", [vreg_op("%f_cl"), vreg_op("%f_cw"), vreg_op("%f_sum")]));
    }
    body.emit(Line::scalar(Alu::SetpGtF32, "%p_pos", [vreg_op("%f_sum"), ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    body.emit(Line::scalar(Alu::SelpF32, "%f_den", [vreg_op("%f_sum"), ins::Operand::Imm(ins::Imm::F32(0x3F800000)), vreg_op("%p_pos")]));
    body.emit(scale_reciprocal("%f_inv", spec.accurate));
    body.emit(Line::scalar(Alu::SelpF32, "%f_inv", [vreg_op("%f_inv"), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_pos")]));
    body.emit(Line::scalar(Alu::Lg2F32, "%f_tmp", [vreg_op("%f_den")]));
    body.emit(Line::scalar(Alu::AddF32, "%f_lse", [vreg_op("%f_m"), vreg_op("%f_tmp")]));
    body.emit(Line::scalar(Alu::SelpF32, "%f_lse", [vreg_op("%f_lse"), ins::Operand::Imm(ins::Imm::F32(0xFF800000)), vreg_op("%p_pos")]));
    emit_row_address(&mut body, "%rd_ptr", "%rd_lse", 4);
    body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op("%f_lse")], addr: ins::Addr::from("%rd_ptr") }));
    if values {
        body.emit(Line::scalar(Alu::MulF32, "%f_cw", [vreg_op("%f_cw"), vreg_op("%f_inv")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_cw")], addr: ins::Addr { base: vreg_op("%r_smem_base"), offset: (splits * 4) as i64 } }));
    }
    body.emit(Line::Label("L_BCAST_INV".into()));
    warp_bcast0(&mut body, "%f_inv");
    if in_warp_regs {
        body.emit(Line::scalar(Alu::MulF32, "%f_v", [vreg_op("%f_v"), vreg_op("%f_inv")]));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_saddr", [vreg_op("%r_tid"), imm(4), vreg_op("%r_smem_base")]));
        body.emit(Line::guarded("%p_sdone", false, Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_v")], addr: ins::Addr::from("%r_saddr") }));
    } else {
        body.emit(Line::scalar(Alu::MovU32, "%r_s", [vreg_op("%r_tid")]));
        body.emit(Line::Label("L_NORM".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_sdone", [vreg_op("%r_s"), imm(splits as u64)]));
        body.emit(Line::guarded("%p_sdone", false, Typed::Bra { target: "L_NORM_DONE".into() }));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_saddr", [vreg_op("%r_s"), imm(4), vreg_op("%r_smem_base")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_v".into()], addr: ins::Addr::from("%r_saddr") }));
        body.emit(Line::scalar(Alu::MulF32, "%f_v", [vreg_op("%f_v"), vreg_op("%f_inv")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_v")], addr: ins::Addr::from("%r_saddr") }));
        body.emit(Line::scalar(Alu::AddU32, "%r_s", [vreg_op("%r_s"), imm(32)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_NORM".into() }));
        body.emit(Line::Label("L_NORM_DONE".into()));
    }
    body.emit(Line::Label("L_AFTER_W".into()));
    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));

    emit_row_address(&mut body, "%rd_po_base", "%rd_po", u64::from(splits) * u64::from(dv * 4));
    emit_row_address(&mut body, "%rd_out_base", "%rd_out", u64::from(dv * elem_bytes));
    if values {
        // The carried values' row: `[B, Sq, Hq, Dv]`.
        emit_row(&mut body, "%r_b", &[(vreg_op("%r_Sq"), "%r_qi"), (imm(heads.into()), "%r_h")]);
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_ptr".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_cacc".into()), offset: 0 } }));
        body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_ptr", [vreg_op("%rd_ptr")]));
        emit_row_address(&mut body, "%rd_acc_base", "%rd_ptr", u64::from(dv * 4));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_cw".into()], addr: ins::Addr { base: vreg_op("%r_smem_base"), offset: (splits * 4) as i64 } }));
    }
    if let Some(gate) = spec.gate {
        // The gate's row: `[B, Sq, Hq, Dv|1]` in its own `gate.dtype`.
        emit_row(&mut body, "%r_b", &[(vreg_op("%r_Sq"), "%r_qi"), (imm(heads.into()), "%r_h")]);
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_ptr".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_gate".into()), offset: 0 } }));
        body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_ptr", [vreg_op("%rd_ptr")]));
        emit_row_address(&mut body, "%rd_gate_row", "%rd_ptr", u64::from(if gate.per_head { 1 } else { dv } * gate.dtype.element_bytes()));
    }

    // Each thread sums some columns over the splits, whose loads for it are under way several at a time. A split of
    // weight 0 may hold anything.
    let width = if vec4 { 4u32 } else { 1 };
    let value_packet = |part, offset| {
        let words = (0..width).map(|c| format!("%f_v{part}_{c}")).collect::<Vec<_>>();
        Line::instruction(Typed::read(ins::Space::Global, PtxTy::F32, ("%rd_ptr", offset), &words))
    };
    let sums = ["%f_a0", "%f_a1", "%f_a2", "%f_a3"];
    let add_splits = |body: &mut Vec<Line>, parts: u32| {
        for j in 0..parts {
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec![format!("%f_w{j}").into()], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: (4 * j) as i64 } }));
            body.emit(value_packet(j, j * dv * 4));
        }
        for j in 0..parts {
            body.emit(Line::scalar(Alu::SetpEqF32, "%p_wzero", [vreg_op(&format!("%f_w{j}")), ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            for (c, sum) in sums.iter().enumerate().take(width as usize) {
                body.emit(Line::guarded("%p_wzero", true, Typed::Scalar { op: Alu::FmaF32, dst: sum.to_string().into(), srcs: vec![vreg_op(&format!("%f_w{j}")), vreg_op(&format!("%f_v{j}_{c}")), vreg_op(sum)] }));
            }
        }
    };
    body.emit(Line::scalar(Alu::MovU32, "%r_d", [vreg_op("%r_tid")]));
    body.emit(Line::Label("L_D".into()));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_ddone", [vreg_op("%r_d"), imm((dv / width) as u64)]));
    body.emit(Line::guarded("%p_ddone", false, Typed::Bra { target: "L_EXIT".into() }));
    for sum in &sums[..width as usize] {
        body.emit(Line::scalar(Alu::MovF32, sum, [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    }
    body.emit(Line::scalar(Alu::MovU32, "%r_saddr", [vreg_op("%r_smem_base")]));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_d"), imm((width * 4) as u64)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_po_base"), vreg_op("%rd_off")]));
    if splits >= PARTS_MERGED_AT_ONCE {
        body.emit(Line::scalar(Alu::MovU32, "%r_s", [imm(0)]));
        body.emit(Line::Label("L_S".into()));
        add_splits(&mut body, PARTS_MERGED_AT_ONCE);
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_saddr"), imm((PARTS_MERGED_AT_ONCE * 4) as u64)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ptr"), imm((PARTS_MERGED_AT_ONCE * dv * 4) as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_s", [vreg_op("%r_s"), imm(1)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_sdone", [vreg_op("%r_s"), imm((splits / PARTS_MERGED_AT_ONCE) as u64)]));
        body.emit(Line::guarded("%p_sdone", false, Typed::Bra { target: "L_S".into() }));
    }
    add_splits(&mut body, splits % PARTS_MERGED_AT_ONCE);
    if values {
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_acc_base"), vreg_op("%rd_off")]));
        body.emit(value_packet(0, 0));
        for (c, sum) in sums.iter().enumerate().take(width as usize) {
            body.emit(Line::scalar(Alu::FmaF32, sum, [vreg_op("%f_cw"), vreg_op(&format!("%f_v0_{c}")), vreg_op(sum)]));
        }
    }
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_d"), imm((width * elem_bytes) as u64)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_out_base"), vreg_op("%rd_off")]));
    if let Some(gate) = spec.gate {
        emit_decode_gate(&mut body, gate, "%r_d", &sums[..width as usize]);
    }
    match spec.io_dtype {
        _ if !vec4 => emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_a0", spec.io_dtype),
        ReductionIoDType::F32 => body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op("%f_a0"), vreg_op("%f_a1"), vreg_op("%f_a2"), vreg_op("%f_a3")], addr: ins::Addr::from("%rd_ptr") })),
        ReductionIoDType::Bf16 | ReductionIoDType::F16 => {
            let half = if matches!(spec.io_dtype, ReductionIoDType::Bf16) { Alu::CvtBf16x2F32 } else { Alu::CvtF16x2F32 };
            body.emit(Line::scalar(half, "%r_pk0", [vreg_op("%f_a1"), vreg_op("%f_a0")]));
            body.emit(Line::scalar(half, "%r_pk1", [vreg_op("%f_a3"), vreg_op("%f_a2")]));
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::B32, src: vec![vreg_op("%r_pk0"), vreg_op("%r_pk1")], addr: ins::Addr::from("%rd_ptr") }));
        }
    }
    body.emit(Line::scalar(Alu::AddU32, "%r_d", [vreg_op("%r_d"), imm(threads as u64)]));
    body.emit(Line::instruction(Typed::Bra { target: "L_D".into() }));
    body.emit(Line::Label("L_EXIT".into()));
    super::emit_pdl_exit(&mut body, spec.uses_pdl, Some(crate::codegen::inst::PtxInst::BarSync { id: 0, threads: None, aligned: true }));

    let loads = PARTS_MERGED_AT_ONCE.min(splits.max(1));
    let reg_decls = vec![
        PtxRegDecl::named(
            PtxType::Pred,
            &["%p_oob", "%p_w0", "%p_t0", "%p_sdone", "%p_fin", "%p_pos", "%p_ddone", "%p_wzero", "%p_none", "%p_cl"],
        ),
        PtxRegDecl::named(PtxType::B16, &["%h0"]),
        PtxRegDecl::named(PtxType::B32, &["%r_pk0", "%r_pk1", "%b_shfl_in", "%b_shfl_out"]),
        PtxRegDecl::named(PtxType::U32, &["%r_BH", "%r_Sq", "%r_tid", "%r_bh", "%r_qi", "%r_b", "%r_h", "%r_smem_base", "%r_s", "%r_saddr", "%r_d"]),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_po", "%rd_plse", "%rd_out", "%rd_lse", "%rd_smem", "%rd_lse_base", "%rd_row", "%rd_count", "%rd_off", "%rd_ptr",
                "%rd_po_base", "%rd_out_base", "%rd_acc_base", "%rd_stat", "%rd_tmp",
            ],
        ),
        PtxRegDecl::named(
            PtxType::F32,
            &["%f_v", "%f_m", "%f_sum", "%f_tmp", "%f_den", "%f_inv", "%f_lse", "%f_sink", "%f_cm", "%f_cl", "%f_cw", "%f_shfl", "%f_a0", "%f_a1", "%f_a2", "%f_a3"],
        ),
        PtxRegDecl::bank(PtxType::F32, "%f_w", loads),
        PtxRegDecl::named(PtxType::F32, &(0..loads).flat_map(|j| (0..4).map(move |c| format!("%f_v{j}_{c}"))).collect::<Vec<_>>().iter().map(String::as_str).collect::<Vec<_>>()),
    ];
    let mut reg_decls = reg_decls;
    if spec.gate.is_some() {
        reg_decls.extend([
            PtxRegDecl::named(PtxType::F32, &surface::GATE_ACT_F32S),
            PtxRegDecl::named(PtxType::B32, &["%r_gcv"]),
            PtxRegDecl::named(PtxType::U64, &["%rd_gate_row", "%rd_gate_at"]),
            PtxRegDecl::named(PtxType::Pred, &surface::GATE_ACT_PREDS),
        ]);
    }
    let kernel = block_kernel(
        planned.kernel_name.clone(), planned.params.clone(), [threads, 1, 1],
        (None, None), Some("smem_mrg".into()),
        reg_decls, body.into(),
    );
    certify_kernel(Emitter::Decode, facts, planned.isa_plan, 0, kernel, planned.formal_abi)
}

#[cfg(test)]
mod plan_only_tests {
    use super::*;
    use crate::codegen::ir::MmaDType;

    fn assert_planned_attention_matches_emitted(
        label: &str,
        planned: &PlannedAttentionKernel,
        emitted: &GeneratedKernel,
    ) {
        assert_eq!(planned.kernel_name, emitted.symbol, "{label} kernel_name mismatch");
        assert_eq!(planned.isa_plan, emitted.plan, "{label} isa_plan mismatch");
        assert_eq!(
            planned.threads_per_block, emitted.threads_per_block,
            "{label} threads_per_block mismatch"
        );
        assert_eq!(
            planned.tmem_columns, emitted.tmem_columns,
            "{label} tmem_columns mismatch"
        );
        let mut norm_abi = emitted.formal_abi.clone();
        norm_abi.ptx_blake3 = [0u8; 32];
        norm_abi.starts = Default::default();
        assert_eq!(
            planned.formal_abi, norm_abi,
            "{label} formal_abi mismatch between emission-free plan and emitted kernel"
        );
    }

    fn base_decode_req(kind: AttentionScheduleKind, requested_splits: u32) -> AttentionPlanRequest {
        AttentionPlanRequest {
            kind,
            dtype: MmaDType::Bf16,
            batch: 2,
            seq_q: 1,
            seq_kv: 256,
            num_q_heads: 8,
            num_kv_heads: 1,
            head_dim: 64,
            value_dim: 64,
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
            requested_splits,
            keeps_probabilities: false,
            staged_key_bytes: 0,
            values_in_key: false,
            makes: crate::codegen::attention::GRADIENTS_MADE,
            split_grads: false,
        }
    }

    #[test]
    fn planned_decode_matches_emitted_and_honors_facts() {
        let sm = TargetSm::Sm100a;
        let facts = NvidiaTargetFacts::for_sm(sm).unwrap();
        let other_facts = NvidiaTargetFacts::for_sm(TargetSm::Sm80).unwrap();

        let base_req = base_decode_req(AttentionScheduleKind::DecodeSplitKv, 2);
        let split_spec = FlashDecodeSpec {
            target_sm: sm,
            io_dtype: ReductionIoDType::Bf16,
            req: base_req,
            kv_head_major_pages: false,
            has_spans: false,
        };
        let split_plan = plan_flash_decode_split_kv_with_facts(split_spec, facts).unwrap();
        let split_emit = emit_flash_decode_split_kv_ptx_with_facts(split_spec, facts).unwrap();
        assert_planned_attention_matches_emitted("decode_split_kv", &split_plan, &split_emit);
        assert!(plan_flash_decode_split_kv_with_facts(split_spec, other_facts).is_err());

        let direct_spec = FlashDecodeSpec {
            req: AttentionPlanRequest {
                kind: AttentionScheduleKind::DecodeDirect,
                requested_splits: 1,
                has_sinks: true,
                ..base_req
            },
            ..split_spec
        };
        assert_planned_attention_matches_emitted(
            "decode_direct",
            &plan_flash_decode_direct_with_facts(direct_spec, facts).unwrap(),
            &emit_flash_decode_direct_ptx_with_facts(direct_spec, facts).unwrap(),
        );
        let spans_direct_spec = FlashDecodeSpec {
            kv_head_major_pages: true,
            has_spans: true,
            req: AttentionPlanRequest {
                kind: AttentionScheduleKind::DecodeDirect,
                page_size: 16,
                requested_block_kv: 0,
                requested_splits: 1,
                has_sinks: true,
                softcap: true,
                ..base_req
            },
            ..split_spec
        };
        assert_planned_attention_matches_emitted(
            "decode_direct_spans_paged",
            &plan_flash_decode_direct_with_facts(spans_direct_spec, facts).unwrap(),
            &emit_flash_decode_direct_ptx_with_facts(spans_direct_spec, facts).unwrap(),
        );

        let merge_spec = DecodeMergeSpec {
            target_sm: sm,
            io_dtype: ReductionIoDType::Bf16,
            splits: 4,
            value_dim: 64,
            heads: 8,
            sinks: Some(Sinks::Query),
            carried: Some(Carried { values: true }),
            gate: None,
            accurate: false,
            uses_pdl: false,
        };
        assert_planned_attention_matches_emitted(
            "decode_merge",
            &plan_decode_merge_with_facts(merge_spec, facts).unwrap(),
            &emit_decode_merge_ptx_with_facts(merge_spec, facts).unwrap(),
        );

        let mut tiny_facts = facts;
        tiny_facts.max_smem_bytes = 256;
        assert!(plan_flash_decode_split_kv_with_facts(split_spec, tiny_facts).is_err());
        assert!(emit_flash_decode_split_kv_ptx_with_facts(split_spec, tiny_facts).is_err());
    }

    #[test]
    fn parallel_decode_epilogue_and_vec_stores_match_f64_across_striped_tree_mla_and_shifted_outputs() {
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, bf16_to_f32, f32_bytes, f32_to_bf16, read_bf16s, read_f32s,
            run_ptx_grid_3d, s32_bytes,
        };
        use crate::codegen::tma::{BufferContract, KernelParamBinding};

        let sm = TargetSm::Sm100a;
        let base_req = AttentionPlanRequest {
            mask: AttentionMask::Full,
            ..base_decode_req(AttentionScheduleKind::DecodeDirect, 1)
        };
        struct DecodeCase<'a> {
            tag: &'a str,
            kind: AttentionScheduleKind,
            io_dtype: ReductionIoDType,
            batch: usize,
            hq: usize,
            dqk: usize,
            dv: usize,
            splits: usize,
            kv_lens: &'a [i32],
            shift_bytes: usize,
        }
        // 1. Striped GQA=8 D=128 BF16 Direct (2 batches of 4 heads, 2nd batch item empty KV=0, +2B shifted output).
        // 2. Striped MHA (g_blk=1 -> o_warp_slots < warps tree reduce) D=64 F32 SplitKv (splits=2, +4B shifted output).
        // 3. Non-striped MLA 576/512 GQA=2 BF16 Direct (v4.f32 SMEM L_ZO/L_DOT/L_ACC_V + 16B store, +2B shifted output).
        let cases = [
            DecodeCase { tag: "striped_gqa8_d128_bf16_direct", kind: AttentionScheduleKind::DecodeDirect, io_dtype: ReductionIoDType::Bf16, batch: 2, hq: 8, dqk: 128, dv: 128, splits: 1, kv_lens: &[25, 0], shift_bytes: 2 },
            DecodeCase { tag: "striped_mha_d64_f32_split2", kind: AttentionScheduleKind::DecodeSplitKv, io_dtype: ReductionIoDType::F32, batch: 1, hq: 1, dqk: 64, dv: 64, splits: 2, kv_lens: &[19], shift_bytes: 4 },
            DecodeCase { tag: "mla_576_512_bf16_direct", kind: AttentionScheduleKind::DecodeDirect, io_dtype: ReductionIoDType::Bf16, batch: 1, hq: 2, dqk: 576, dv: 512, splits: 1, kv_lens: &[7], shift_bytes: 2 },
        ];
        for DecodeCase { tag, kind, io_dtype, batch, hq, dqk, dv, splits, kv_lens, shift_bytes } in cases {
            let is_direct = matches!(kind, AttentionScheduleKind::DecodeDirect);
            let kv_cap = kv_lens.iter().copied().max().unwrap_or(1).max(1) as usize;
            let spec = FlashDecodeSpec {
                target_sm: sm,
                io_dtype,
                kv_head_major_pages: false,
                has_spans: false,
                req: AttentionPlanRequest {
                    kind,
                    dtype: io_dtype.to_mma_dtype(),
                    batch: batch as u32,
                    seq_q: 1,
                    seq_kv: kv_cap as u32,
                    num_q_heads: hq as u32,
                    num_kv_heads: 1,
                    head_dim: dqk as u32,
                    value_dim: dv as u32,
                    requested_splits: splits as u32,
                    ..base_req
                },
            };
            let emitted = if is_direct {
                emit_flash_decode_direct_ptx(spec)
            } else {
                emit_flash_decode_split_kv_ptx(spec)
            }
            .unwrap_or_else(|e| panic!("{tag}: {e}"));
            let out_elem = if is_direct { io_dtype.element_bytes() as u8 } else { 4u8 };
            assert_eq!(emitted.formal_abi.starts.rets[0], out_elem, "{tag}: output ABI start must stay {out_elem}B");

            let quant = |x: f32| match io_dtype {
                ReductionIoDType::Bf16 => bf16_to_f32(f32_to_bf16(x)),
                ReductionIoDType::F32 => x,
                ReductionIoDType::F16 => unreachable!(),
            };
            let to_bytes = |vals: &[f32]| match io_dtype {
                ReductionIoDType::Bf16 => bf16_bytes(vals),
                ReductionIoDType::F32 => f32_bytes(vals),
                ReductionIoDType::F16 => unreachable!(),
            };
            let q: Vec<f32> = (0..batch * hq * dqk)
                .map(|i| quant((((i * 7 + 3) % 13) as f32 - 6.0) * 0.09))
                .collect();
            let k: Vec<f32> = (0..batch * kv_cap * dqk)
                .map(|i| quant((((i * 5 + 1) % 11) as f32 - 5.0) * 0.08))
                .collect();
            let v: Vec<f32> = (0..batch * kv_cap * dv)
                .map(|i| quant((((i * 11 + 2) % 15) as f32 - 7.0) * 0.07))
                .collect();
            let scale = 1.0 / (dqk as f64).sqrt();
            let scale_log2e = (scale * std::f64::consts::LOG2_E) as f32;

            let io_buf = io_to_buffer_dtype(io_dtype);
            let ret0_contract = if is_direct {
                BufferContract { dtype: io_buf, rank: 4, dims: [batch as u64, 1, hq as u64, dv as u64, 1] }
            } else {
                BufferContract { dtype: BufferDType::F32, rank: 4, dims: [(batch * hq) as u64, 1, splits as u64, dv as u64, 1] }
            };
            let ret1_contract = if is_direct {
                BufferContract { dtype: BufferDType::F32, rank: 3, dims: [batch as u64, hq as u64, 1, 1, 1] }
            } else {
                BufferContract { dtype: BufferDType::F32, rank: 3, dims: [(batch * hq) as u64, 1, splits as u64, 1, 1] }
            };
            let launch = emitted
                .formal_abi
                .eval_launch(
                    sm,
                    &[
                        BufferContract { dtype: io_buf, rank: 4, dims: [batch as u64, 1, hq as u64, dqk as u64, 1] },
                        BufferContract { dtype: io_buf, rank: 4, dims: [batch as u64, kv_cap as u64, 1, dqk as u64, 1] },
                        BufferContract { dtype: io_buf, rank: 4, dims: [batch as u64, kv_cap as u64, 1, dv as u64, 1] },
                        BufferContract { dtype: BufferDType::S32, rank: 1, dims: [batch as u64, 1, 1, 1, 1] },
                    ],
                    &[ret0_contract, ret1_contract],
                    &[
                        KernelParamBinding::ScalarF32Bits(scale_log2e.to_bits()),
                        KernelParamBinding::ScalarF32Bits(0.0f32.to_bits()),
                    ],
                    None,
                )
                .unwrap_or_else(|e| panic!("{tag} eval_launch: {e}"));

            // Exact FP64 truth per `(b, h, sp)`.
            let mut ref_o = vec![0.0f64; batch * hq * splits * dv];
            let mut ref_lse = vec![f64::NEG_INFINITY; batch * hq * splits];
            for (b, &kv_len_i32) in kv_lens.iter().enumerate() {
                let kv_len = kv_len_i32.max(0) as usize;
                let sp_sz = kv_len.div_ceil(splits);
                for h in 0..hq {
                    let q_row = &q[(b * hq + h) * dqk..(b * hq + h + 1) * dqk];
                    for sp in 0..splits {
                        let k0 = (sp * sp_sz).min(kv_len);
                        let k1 = (k0 + sp_sz).min(kv_len);
                        if k0 >= k1 {
                            continue;
                        }
                        let mut scores = Vec::with_capacity(k1 - k0);
                        let mut peak = f64::NEG_INFINITY;
                        for ki in k0..k1 {
                            let k_row = &k[(b * kv_cap + ki) * dqk..(b * kv_cap + ki + 1) * dqk];
                            let dot: f64 = q_row.iter().zip(k_row).map(|(&qv, &kv)| f64::from(qv) * f64::from(kv)).sum();
                            let s = dot * scale * std::f64::consts::LOG2_E;
                            scores.push(s);
                            peak = peak.max(s);
                        }
                        let exps: Vec<f64> = scores.iter().map(|&s| (s - peak).exp2()).collect();
                        let denom: f64 = exps.iter().sum();
                        let lse_idx = (b * hq + h) * splits + sp;
                        ref_lse[lse_idx] = peak + denom.log2();
                        let out_row = &mut ref_o[lse_idx * dv..(lse_idx + 1) * dv];
                        for (off, &ev) in exps.iter().enumerate() {
                            let p = ev / denom;
                            let v_row = &v[(b * kv_cap + k0 + off) * dv..(b * kv_cap + k0 + off + 1) * dv];
                            for (dst, &vv) in out_row.iter_mut().zip(v_row) {
                                *dst += p * f64::from(vv);
                            }
                        }
                    }
                }
            }

            let out_elems = batch * hq * splits * dv;
            let out_nbytes = out_elems * usize::from(out_elem);
            let mut raw_outs: [Vec<u8>; 2] = [Vec::new(), Vec::new()];
            for (idx, shift) in [0usize, shift_bytes].into_iter().enumerate() {
                let mut o_buf = vec![0xFFu8; shift];
                o_buf.extend(std::iter::repeat_n(0xAAu8, out_nbytes));
                let bufs = vec![
                    to_bytes(&q),
                    to_bytes(&k),
                    to_bytes(&v),
                    s32_bytes(kv_lens),
                    o_buf,
                    vec![0xAAu8; batch * hq * splits * 4],
                ];
                let o_param = if shift == 0 { ParamVal::Buf(4) } else { ParamVal::BufFrom(4, shift) };
                let params = [
                    ("p_q", ParamVal::Buf(0)),
                    ("p_k", ParamVal::Buf(1)),
                    ("p_v", ParamVal::Buf(2)),
                    ("p_kv_lens", ParamVal::Buf(3)),
                    ("p_po", o_param),
                    ("p_plse", ParamVal::Buf(5)),
                    ("p_batch", ParamVal::U32(batch as u32)),
                    ("p_seq_q", ParamVal::U32(1)),
                    ("p_kv_stride", ParamVal::U32(kv_cap as u32)),
                    ("p_max_pages", ParamVal::U32(0)),
                    ("p_num_pages", ParamVal::U32(batch as u32)),
                    ("p_scale_log2e", ParamVal::F32(scale_log2e)),
                    ("p_softcap", ParamVal::F32(0.0)),
                ];
                let res = run_ptx_grid_3d(
                    &emitted.ptx_text,
                    launch.grid(),
                    emitted.threads_per_block,
                    emitted.smem_bytes,
                    &params,
                    bufs,
                );
                assert!(res.buffers[4][..shift].iter().all(|&b| b == 0xFF), "{tag} shift={shift}: overwrote prefix guard");
                let store_widths = res
                    .buffer_store_bytes
                    .get(&4)
                    .unwrap_or_else(|| panic!("{tag} shift={shift}: expected executed global O stores"));
                if shift == 0 {
                    assert!(
                        store_widths.contains(&16) && store_widths.len() == 1,
                        "{tag} shift=0: aligned arm must execute only 16B stores, got {store_widths:?}"
                    );
                } else {
                    assert!(
                        !store_widths.contains(&16)
                            && store_widths
                                .iter()
                                .all(|&w| w == u32::from(out_elem) && shift.is_multiple_of(w as usize)),
                        "{tag} shift={shift}: shifted arm must execute only legal {out_elem}B stores, got {store_widths:?}"
                    );
                }
                let payload = res.buffers[4][shift..].to_vec();
                let got_o = if is_direct && matches!(io_dtype, ReductionIoDType::Bf16) {
                    read_bf16s(&payload)
                } else {
                    read_f32s(&payload)
                };
                let got_lse = read_f32s(&res.buffers[5]);
                assert_eq!(got_o.len(), ref_o.len());
                assert_eq!(got_lse.len(), ref_lse.len());
                let tol = if matches!(io_dtype, ReductionIoDType::Bf16) { 2e-2 } else { 1e-4 };
                for (i, (&g, &r)) in got_o.iter().zip(&ref_o).enumerate() {
                    assert!(g.is_finite(), "{tag} shift={shift} O[{i}] non-finite: {g}");
                    assert!((f64::from(g) - r).abs() < tol * r.abs().max(1.0), "{tag} shift={shift} O[{i}] got={g} ref={r}");
                }
                for (i, (&g, &r)) in got_lse.iter().zip(&ref_lse).enumerate() {
                    if r.is_infinite() {
                        assert!(g.is_infinite() && g.is_sign_negative(), "{tag} shift={shift} LSE[{i}] expected -inf got {g}");
                    } else {
                        assert!(g.is_finite() && (f64::from(g) - r).abs() < 2e-3, "{tag} shift={shift} LSE[{i}] got={g} ref={r}");
                    }
                }
                raw_outs[idx] = payload;
            }
            assert_eq!(raw_outs[0], raw_outs[1], "{tag}: aligned 16B store and shifted scalar fallback must match bit-for-bit");
        }
    }

    /// Behavioral float64 witness for vector FlashDecoding with BF16/F32 `BandBias`,
    /// per-query `Sinks::Query` (`[B, Sq, Hq]`), 1-run `spans`, head-major paged KV, and GQA=3
    /// covering both `DecodeDirect` and `DecodeSplitKv` on Blackwell striped `LDG.E.128`.
    #[test]
    fn vector_flash_decode_band_bias_and_query_sinks_behavioral_ptx_eval() {
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, bf16_to_f32, f32_bytes, f32_to_bf16, read_bf16s, read_f32s,
            run_ptx_grid_3d, s32_bytes,
        };
        use crate::codegen::tma::{BufferContract, KernelParamBinding};

        let sm = TargetSm::Sm103a;
        let facts = NvidiaTargetFacts::for_sm(sm).unwrap();
        let (batch, sq, hq, hkv, d, page_size, max_pages, num_pages, band_w) =
            (2usize, 1usize, 6usize, 2usize, 128usize, 16usize, 4usize, 10usize, 32usize);
        let scale = 1.0f64 / (d as f64).sqrt();
        let scale_log2e = (scale * std::f64::consts::LOG2_E) as f32;
        let r_bf16 = |x: f32| bf16_to_f32(f32_to_bf16(x));
        let q: Vec<f32> = (0..batch * sq * hq * d)
            .map(|i| r_bf16((((i * 7 + 3) % 13) as f32 - 6.0) * 0.0625))
            .collect();
        let k_pool: Vec<f32> = (0..hkv * num_pages * page_size * d)
            .map(|i| r_bf16((((i * 11 + 5) % 17) as f32 - 8.0) * 0.0625))
            .collect();
        let v_pool: Vec<f32> = (0..hkv * num_pages * page_size * d)
            .map(|i| r_bf16((((i * 5 + 1) % 19) as f32 - 9.0) * 0.0625))
            .collect();
        let page_table: Vec<i32> = vec![3, 1, 7, 5, 2, 8, 4, 0];
        let kv_lens: Vec<i32> = vec![41, 29];
        let span_start: Vec<i32> = vec![5, 0];
        let span_end: Vec<i32> = vec![39, 25];
        let band_f32: Vec<f32> = (0..batch * hq * sq * band_w)
            .map(|i| r_bf16((((i * 13 + 7) % 29) as f32 - 14.0) * 0.0625))
            .collect();
        let origins: Vec<i32> = vec![11, -3];
        let sinks: Vec<f32> = (0..batch * sq * hq)
            .map(|i| ((i * 3) as f32) * 0.25 - 1.0)
            .collect();

        for bf16_band in [true, false] {
            let base_req = AttentionPlanRequest {
                kind: AttentionScheduleKind::DecodeDirect, dtype: MmaDType::Bf16, batch: batch as u32, seq_q: sq as u32,
                seq_kv: (max_pages * page_size) as u32, num_q_heads: hq as u32, num_kv_heads: hkv as u32,
                head_dim: d as u32, value_dim: d as u32, page_size: page_size as u32, mask: AttentionMask::Full,
                softcap: false, has_sinks: true, has_doc_ids: false, accurate: false, uses_pdl: false,
                requested_block_q: 0, requested_block_kv: 0, requested_stages: 0, requested_splits: 1,
                keeps_probabilities: false, staged_key_bytes: 0, values_in_key: false,
                makes: crate::codegen::attention::GRADIENTS_MADE, split_grads: false,
            };
            let bb = BandBias { width: band_w as u32, rows: true, heads: true, queries: true, origin_rows: true, bf16: bf16_band };
            let spec = FlashDecodeSpec { target_sm: sm, io_dtype: ReductionIoDType::Bf16, req: base_req, kv_head_major_pages: true, has_spans: true };
            let opts = FlashDecodeOptions { query_sinks: true, band_bias: Some(bb), gate: None };
            let emitted = emit_flash_decode_direct_ptx_with_options(spec, opts, facts)
                .unwrap_or_else(|e| panic!("emit decode direct band bf16={bf16_band}: {e}"));
            let band_dt = if bf16_band { BufferDType::Bf16 } else { BufferDType::F32 };
            let launch = emitted
                .formal_abi
                .eval_launch(
                    sm,
                    &[
                        BufferContract { dtype: BufferDType::Bf16, rank: 4, dims: [batch as u64, sq as u64, hq as u64, d as u64, 1] },
                        BufferContract { dtype: BufferDType::Bf16, rank: 4, dims: [hkv as u64, num_pages as u64, page_size as u64, d as u64, 1] },
                        BufferContract { dtype: BufferDType::Bf16, rank: 4, dims: [hkv as u64, num_pages as u64, page_size as u64, d as u64, 1] },
                        BufferContract { dtype: BufferDType::S32, rank: 2, dims: [batch as u64, sq as u64, 1, 1, 1] },
                        BufferContract { dtype: BufferDType::S32, rank: 2, dims: [batch as u64, sq as u64, 1, 1, 1] },
                        BufferContract { dtype: BufferDType::S32, rank: 1, dims: [batch as u64, 1, 1, 1, 1] },
                        BufferContract { dtype: BufferDType::S32, rank: 2, dims: [batch as u64, max_pages as u64, 1, 1, 1] },
                        BufferContract { dtype: band_dt, rank: 4, dims: [batch as u64, hq as u64, sq as u64, band_w as u64, 1] },
                        BufferContract { dtype: BufferDType::S32, rank: 2, dims: [batch as u64, sq as u64, 1, 1, 1] },
                        BufferContract { dtype: BufferDType::F32, rank: 3, dims: [batch as u64, sq as u64, hq as u64, 1, 1] },
                    ],
                    &[
                        BufferContract { dtype: BufferDType::Bf16, rank: 4, dims: [batch as u64, sq as u64, hq as u64, d as u64, 1] },
                        BufferContract { dtype: BufferDType::F32, rank: 3, dims: [batch as u64, hq as u64, sq as u64, 1, 1] },
                    ],
                    &[
                        KernelParamBinding::ScalarF32Bits(scale_log2e.to_bits()),
                        KernelParamBinding::ScalarF32Bits(0),
                    ],
                    None,
                )
                .unwrap();
            let band_bytes = if bf16_band { bf16_bytes(&band_f32) } else { f32_bytes(&band_f32) };
            let bufs = vec![
                bf16_bytes(&q),
                bf16_bytes(&k_pool),
                bf16_bytes(&v_pool),
                s32_bytes(&span_start),
                s32_bytes(&span_end),
                s32_bytes(&kv_lens),
                s32_bytes(&page_table),
                band_bytes.clone(),
                s32_bytes(&origins),
                f32_bytes(&sinks),
                vec![0xAAu8; batch * sq * hq * d * 2],
                vec![0xAAu8; batch * hq * sq * 4],
            ];
            let params = [
                ("p_q", ParamVal::Buf(0)), ("p_k", ParamVal::Buf(1)), ("p_v", ParamVal::Buf(2)),
                ("p_span_start", ParamVal::Buf(3)), ("p_span_end", ParamVal::Buf(4)), ("p_kv_lens", ParamVal::Buf(5)),
                ("p_page_table", ParamVal::Buf(6)), ("p_bias", ParamVal::Buf(7)), ("p_band_origins", ParamVal::Buf(8)),
                ("p_sinks", ParamVal::Buf(9)), ("p_po", ParamVal::Buf(10)), ("p_plse", ParamVal::Buf(11)),
                ("p_batch", ParamVal::U32(batch as u32)), ("p_seq_q", ParamVal::U32(sq as u32)),
                ("p_kv_stride", ParamVal::U32(page_size as u32)), ("p_max_pages", ParamVal::U32(max_pages as u32)),
                ("p_num_pages", ParamVal::U32(num_pages as u32)), ("p_scale_log2e", ParamVal::F32(scale_log2e)),
                ("p_softcap", ParamVal::F32(0.0)),
            ];
            let res = run_ptx_grid_3d(&emitted.ptx_text, launch.grid(), emitted.threads_per_block, emitted.smem_bytes, &params, bufs);
            assert_eq!(emitted.formal_abi.arg_specs[7].dtype_mask, dtype_bit(band_dt));
            let got_o = read_bf16s(&res.buffers[10]);
            let got_lse = read_f32s(&res.buffers[11]);
            for b in 0..batch {
                let lo = span_start[b].max(0) as usize;
                let hi = (span_end[b].min(kv_lens[b])).max(lo as i32) as usize;
                let orig = origins[b];
                for h in 0..hq {
                    let kv_h = h / (hq / hkv);
                    let sink_val = f64::from(sinks[b * hq + h]);
                    let mut scores = Vec::with_capacity(hi - lo);
                    let mut max_s = sink_val;
                    for ki in lo..hi {
                        let pg = page_table[b * max_pages + ki / page_size] as usize;
                        let off = ki % page_size;
                        let k_base = ((kv_h * num_pages + pg) * page_size + off) * d;
                        let mut dot = 0.0f64;
                        for dd in 0..d {
                            dot += f64::from(q[(b * hq + h) * d + dd]) * f64::from(k_pool[k_base + dd]);
                        }
                        let mut s = dot * scale;
                        let col = (ki as i32) - orig;
                        if col >= 0 && (col as usize) < band_w {
                            s += f64::from(band_f32[(b * hq + h) * band_w + (col as usize)]);
                        }
                        max_s = max_s.max(s);
                        scores.push((pg, off, s));
                    }
                    let mut denom = (sink_val - max_s).exp();
                    let exps: Vec<(usize, usize, f64)> = scores
                        .into_iter()
                        .map(|(pg, off, s)| {
                            let e = (s - max_s).exp();
                            denom += e;
                            (pg, off, e)
                        })
                        .collect();
                    let want_lse = (max_s + denom.ln()) * std::f64::consts::LOG2_E;
                    let g_lse = f64::from(got_lse[b * hq + h]);
                    assert!(
                        g_lse.is_finite() && (g_lse - want_lse).abs() < 2e-2 * want_lse.abs().max(1.0),
                        "decode direct band bf16={bf16_band} b={b} h={h} LSE: got={g_lse} want={want_lse}"
                    );
                    for dd in 0..d {
                        let mut want = 0.0f64;
                        for &(pg, off, e) in &exps {
                            let v_base = ((kv_h * num_pages + pg) * page_size + off) * d;
                            want += (e / denom) * f64::from(v_pool[v_base + dd]);
                        }
                        let g = f64::from(got_o[(b * hq + h) * d + dd]);
                        assert!(
                            (g - want).abs() < 2e-2 * want.abs().max(1.0),
                            "decode direct band bf16={bf16_band} b={b} h={h} d={dd}: got={g} want={want}"
                        );
                    }
                }
            }

            // Also verify `DecodeSplitKv` with `BandBias` emits and certifies cleanly.
            let split_spec = FlashDecodeSpec {
                req: AttentionPlanRequest {
                    kind: AttentionScheduleKind::DecodeSplitKv,
                    has_sinks: false,
                    requested_splits: 2,
                    ..base_req
                },
                ..spec
            };
            let split_opts = FlashDecodeOptions { query_sinks: false, band_bias: Some(bb), gate: None };
            let split_emitted = emit_flash_decode_split_kv_ptx_with_options(split_spec, split_opts, facts)
                .unwrap_or_else(|e| panic!("emit decode split band bf16={bf16_band}: {e}"));
            assert_eq!(split_emitted.formal_abi.arg_specs.len(), 9);
            assert_eq!(split_emitted.formal_abi.ret_specs.len(), 2);
        }

        // Exact sink-free `-inf` band-bias witnesses across both striped (`D=128, GQA=3`) and
        // non-striped (`Dqk=576, Dv=512, GQA=1`) decode paths so lanes start at `(m = -inf, l = 0)`
        // and actually hit `-inf - (-inf)` on the first key:
        // - `[-inf, 0.0]` -> `out = 1.0`, `lse = 0.0` (first key masked, second key live)
        // - `[-inf, -inf]` -> `out = 0.0`, `lse = -inf` (all-masked row)
        for (lbl, dqk_inf, dv_inf, gqa_inf) in [
            ("striped_d128_gqa3", 128usize, 128usize, 3usize),
            ("non_striped_mla_576_512", 576usize, 512usize, 1usize),
        ] {
            let inf_req = AttentionPlanRequest {
                kind: AttentionScheduleKind::DecodeDirect,
                dtype: MmaDType::Bf16,
                batch: 1,
                seq_q: 1,
                seq_kv: page_size as u32,
                num_q_heads: gqa_inf as u32,
                num_kv_heads: 1,
                head_dim: dqk_inf as u32,
                value_dim: dv_inf as u32,
                mask: AttentionMask::Full,
                softcap: false,
                has_sinks: false,
                has_doc_ids: false,
                accurate: false,
                uses_pdl: false,
                page_size: page_size as u32,
                requested_block_q: 0,
                requested_block_kv: 0,
                requested_stages: 0,
                requested_splits: 1,
                keeps_probabilities: false,
                staged_key_bytes: 0,
                values_in_key: false,
                makes: crate::codegen::attention::GRADIENTS_MADE,
                split_grads: false,
            };
            let inf_bb = BandBias {
                width: 2,
                rows: true,
                heads: true,
                queries: true,
                origin_rows: true,
                bf16: true,
            };
            let inf_spec = FlashDecodeSpec {
                target_sm: sm,
                io_dtype: ReductionIoDType::Bf16,
                req: inf_req,
                kv_head_major_pages: true,
                has_spans: true,
            };
            let inf_emitted = emit_flash_decode_direct_ptx_with_options(
                inf_spec,
                FlashDecodeOptions { query_sinks: false, band_bias: Some(inf_bb), gate: None },
                facts,
            )
            .unwrap();
            for (case_lbl, band_pair, want_out, want_lse) in [
                ("first_neg_inf", [f32::NEG_INFINITY, 0.0f32], 1.0f32, 0.0f32),
                ("all_masked", [f32::NEG_INFINITY, f32::NEG_INFINITY], 0.0f32, f32::NEG_INFINITY),
            ] {
                let mut bias_vals = Vec::with_capacity(gqa_inf * 2);
                for _ in 0..gqa_inf {
                    bias_vals.extend_from_slice(&band_pair);
                }
                let inf_res = run_ptx_grid_3d(
                    &inf_emitted.ptx_text,
                    [1, 1, 1],
                    inf_emitted.threads_per_block,
                    inf_emitted.smem_bytes,
                    &[
                        ("p_q", ParamVal::Buf(0)),
                        ("p_k", ParamVal::Buf(1)),
                        ("p_v", ParamVal::Buf(2)),
                        ("p_span_start", ParamVal::Buf(3)),
                        ("p_span_end", ParamVal::Buf(4)),
                        ("p_kv_lens", ParamVal::Buf(5)),
                        ("p_page_table", ParamVal::Buf(6)),
                        ("p_bias", ParamVal::Buf(7)),
                        ("p_band_origins", ParamVal::Buf(8)),
                        ("p_po", ParamVal::Buf(9)),
                        ("p_plse", ParamVal::Buf(10)),
                        ("p_batch", ParamVal::U32(1)),
                        ("p_seq_q", ParamVal::U32(1)),
                        ("p_kv_stride", ParamVal::U32(page_size as u32)),
                        ("p_max_pages", ParamVal::U32(1)),
                        ("p_num_pages", ParamVal::U32(1)),
                        ("p_scale_log2e", ParamVal::F32((dqk_inf as f32).powf(-0.5) * std::f32::consts::LOG2_E)),
                        ("p_softcap", ParamVal::F32(0.0)),
                    ],
                    vec![
                        bf16_bytes(&vec![0.0f32; gqa_inf * dqk_inf]),
                        bf16_bytes(&vec![0.0f32; page_size * dqk_inf]),
                        bf16_bytes(&vec![1.0f32; page_size * dv_inf]),
                        s32_bytes(&[0]),
                        s32_bytes(&[2]),
                        s32_bytes(&[2]),
                        s32_bytes(&[0]),
                        bf16_bytes(&bias_vals),
                        s32_bytes(&[0]),
                        vec![0u8; gqa_inf * dv_inf * 2],
                        vec![0u8; gqa_inf * 4],
                    ],
                );
                let inf_o = read_bf16s(&inf_res.buffers[9]);
                let inf_lse = read_f32s(&inf_res.buffers[10]);
                for h in 0..gqa_inf {
                    if want_lse.is_infinite() {
                        assert!(
                            inf_lse[h] == f32::NEG_INFINITY,
                            "{lbl}/{case_lbl} neg-inf band decode lse h={h}: got={} want=-inf",
                            inf_lse[h]
                        );
                    } else {
                        assert!(
                            (inf_lse[h] - want_lse).abs() < 1e-3,
                            "{lbl}/{case_lbl} neg-inf band decode lse h={h}: got={} want={want_lse}",
                            inf_lse[h]
                        );
                    }
                    for dd in 0..dv_inf {
                        let g = inf_o[h * dv_inf + dd];
                        assert!(
                            (g - want_out).abs() < 1e-2,
                            "{lbl}/{case_lbl} neg-inf band decode out h={h} d={dd}: got={g} want={want_out}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn bf16_bshd_split_decode_gated_merge_matches_unfused_and_separates_symbols() {
        use std::collections::HashSet;
        use crate::codegen::machine::launch::{
            ParamVal, bf16_bytes, bf16_to_f32, f32_bytes, f32_to_bf16, read_bf16s, read_f32s,
            run_ptx_grid, run_ptx_grid_3d, s32_bytes,
        };
        use crate::codegen::tma::{BufferContract, KernelParamBinding};

        let sm = TargetSm::Sm103a;
        let facts = NvidiaTargetFacts::for_sm(sm).unwrap();
        let rbf16 = |x: f32| bf16_to_f32(f32_to_bf16(x));
        let eval_act_f32 = |act: GateAct, x: f32| -> f32 {
            let sig = 1.0f32 / (1.0f32 + (-x).exp());
            match act {
                GateAct::Sigmoid => sig,
                GateAct::Silu => x * sig,
                GateAct::Softplus => x.max(0.0f32) + (-x.abs()).exp().ln_1p(),
                GateAct::Softplus2 => x.max(0.0f32) + (-x.abs()).exp2().ln_1p() / std::f32::consts::LN_2,
            }
        };
        let ordered_bf16 = |bits: u16| -> i32 {
            if bits & 0x8000 != 0 { -(i32::from(bits & 0x7FFF)) } else { i32::from(bits) }
        };
        let bf16_ulp_dist = |a: u16, b: u16| -> u32 { (ordered_bf16(a) - ordered_bf16(b)).unsigned_abs() };

        // 1. Distinct gate configs and ungated merge at identical geometry must never collide on `kernel_name`,
        //    and emission-free planning must match emitted kernels when `gate` is set.
        let sym_base = DecodeMergeSpec {
            target_sm: sm,
            io_dtype: ReductionIoDType::Bf16,
            splits: 4,
            value_dim: 128,
            heads: 16,
            sinks: Some(Sinks::Head),
            carried: None,
            gate: None,
            accurate: false,
            uses_pdl: false,
        };
        let gate_variants = [
            None,
            Some(Gate { act: GateAct::Sigmoid, per_head: false, keeps_ungated: false, scale: 1.0f32.to_bits(), dtype: ReductionIoDType::Bf16 }),
            Some(Gate { act: GateAct::Sigmoid, per_head: false, keeps_ungated: false, scale: 1.0f32.to_bits(), dtype: ReductionIoDType::F32 }),
            Some(Gate { act: GateAct::Sigmoid, per_head: false, keeps_ungated: false, scale: 1.0f32.to_bits(), dtype: ReductionIoDType::F16 }),
            Some(Gate { act: GateAct::Sigmoid, per_head: true, keeps_ungated: false, scale: 1.0f32.to_bits(), dtype: ReductionIoDType::Bf16 }),
            Some(Gate { act: GateAct::Sigmoid, per_head: false, keeps_ungated: false, scale: 0.75f32.to_bits(), dtype: ReductionIoDType::Bf16 }),
            Some(Gate { act: GateAct::Silu, per_head: false, keeps_ungated: false, scale: 1.0f32.to_bits(), dtype: ReductionIoDType::Bf16 }),
            Some(Gate { act: GateAct::Softplus, per_head: false, keeps_ungated: false, scale: 1.0f32.to_bits(), dtype: ReductionIoDType::F32 }),
            Some(Gate { act: GateAct::Softplus2, per_head: true, keeps_ungated: false, scale: 1.25f32.to_bits(), dtype: ReductionIoDType::F32 }),
        ];
        let mut seen_names = HashSet::new();
        for gate in gate_variants {
            let spec = DecodeMergeSpec { gate, ..sym_base };
            let planned = plan_decode_merge_with_facts(spec, facts).unwrap();
            let emitted = emit_decode_merge_ptx_with_facts(spec, facts).unwrap();
            assert_planned_attention_matches_emitted("decode_merge_gated", &planned, &emitted);
            assert!(
                seen_names.insert(planned.kernel_name.clone()),
                "decode_merge kernel_name collision for gate={gate:?}: {}",
                planned.kernel_name
            );
        }
        // Distinct gate configs and dtypes on DecodeDirect must also never collide and must match emission-free plans.
        let dir_sym_spec = FlashDecodeSpec {
            target_sm: sm,
            io_dtype: ReductionIoDType::Bf16,
            kv_head_major_pages: false,
            has_spans: false,
            req: base_decode_req(AttentionScheduleKind::DecodeDirect, 1),
        };
        let mut seen_direct_names = HashSet::new();
        for gate in gate_variants {
            let opts = FlashDecodeOptions { gate, ..FlashDecodeOptions::default() };
            let planned = plan_flash_decode_direct_with_options(dir_sym_spec, opts, facts).unwrap();
            let emitted = emit_flash_decode_direct_ptx_with_options(dir_sym_spec, opts, facts).unwrap();
            assert_planned_attention_matches_emitted("decode_direct_gated", &planned, &emitted);
            assert!(
                seen_direct_names.insert(planned.kernel_name.clone()),
                "decode_direct kernel_name collision for gate={gate:?}: {}",
                planned.kernel_name
            );
        }
        // Unsupported `keeps_ungated` (decode returns 2 outputs only), nonfinite scales, and split-KV gates must fail at plan time.
        for bad_gate in [
            Gate { act: GateAct::Sigmoid, per_head: false, keeps_ungated: true, scale: 1.0f32.to_bits(), dtype: ReductionIoDType::Bf16 },
            Gate { act: GateAct::Sigmoid, per_head: false, keeps_ungated: false, scale: f32::NAN.to_bits(), dtype: ReductionIoDType::Bf16 },
            Gate { act: GateAct::Sigmoid, per_head: false, keeps_ungated: false, scale: f32::INFINITY.to_bits(), dtype: ReductionIoDType::F32 },
        ] {
            assert!(
                plan_decode_merge_with_facts(DecodeMergeSpec { gate: Some(bad_gate), ..sym_base }, facts).is_err(),
                "expected plan_decode_merge_with_facts to reject {bad_gate:?}"
            );
            assert!(
                plan_flash_decode_direct_with_options(
                    dir_sym_spec,
                    FlashDecodeOptions { gate: Some(bad_gate), ..FlashDecodeOptions::default() },
                    facts,
                )
                .is_err(),
                "expected plan_flash_decode_direct_with_options to reject {bad_gate:?}"
            );
        }
        let split_sym_spec = FlashDecodeSpec {
            req: base_decode_req(AttentionScheduleKind::DecodeSplitKv, 2),
            ..dir_sym_spec
        };
        assert!(
            plan_flash_decode_split_kv_with_options(
                split_sym_spec,
                FlashDecodeOptions { gate: gate_variants[2], ..FlashDecodeOptions::default() },
                facts,
            )
            .is_err(),
            "DecodeSplitKv must reject output gate"
        );

        // 2. End-to-end PTX execution comparing gated BF16 BSHD split-decode against BOTH unfused FP32
        //    merge + FP32 gate (rounded once to BF16) AND independent float64 direct softmax + gate.
        //    Covers the B300 single-query split cell (`B=1, Sq=1, Hq=16, Hkv=4, D=128`, head sinks)
        //    and multi-query (`B=2, Sq=4, Hq=4, Hkv=2, D=64`, query sinks, per-element & per-head gates).
        struct SplitGateCase<'a> {
            tag: &'a str,
            batch: usize,
            sq: usize,
            hq: usize,
            hkv: usize,
            kv_cap: usize,
            d: usize,
            splits: usize,
            kv_lens: &'a [i32],
            sinks: Sinks,
            gates: &'a [Gate],
        }
        let cases = [
            SplitGateCase {
                tag: "b300_sq1_hq16_d128_head_sink",
                batch: 1,
                sq: 1,
                hq: 16,
                hkv: 4,
                kv_cap: 16,
                d: 128,
                splits: 4,
                kv_lens: &[15],
                sinks: Sinks::Head,
                gates: &[
                    Gate { act: GateAct::Sigmoid, per_head: false, keeps_ungated: false, scale: 1.0f32.to_bits(), dtype: ReductionIoDType::Bf16 },
                    Gate { act: GateAct::Sigmoid, per_head: false, keeps_ungated: false, scale: 1.0f32.to_bits(), dtype: ReductionIoDType::F32 },
                    Gate { act: GateAct::Sigmoid, per_head: true, keeps_ungated: false, scale: 1.0f32.to_bits(), dtype: ReductionIoDType::F32 },
                ],
            },
            SplitGateCase {
                tag: "b300_sq4_hq4_d64_query_sink",
                batch: 2,
                sq: 4,
                hq: 4,
                hkv: 2,
                kv_cap: 16,
                d: 64,
                splits: 4,
                kv_lens: &[15, 7],
                sinks: Sinks::Query,
                gates: &[
                    Gate { act: GateAct::Silu, per_head: false, keeps_ungated: false, scale: 0.75f32.to_bits(), dtype: ReductionIoDType::Bf16 },
                    Gate { act: GateAct::Softplus, per_head: false, keeps_ungated: false, scale: 1.0f32.to_bits(), dtype: ReductionIoDType::F32 },
                    Gate { act: GateAct::Softplus2, per_head: true, keeps_ungated: false, scale: 1.25f32.to_bits(), dtype: ReductionIoDType::F32 },
                ],
            },
        ];

        let log2e = std::f64::consts::LOG2_E;
        for case in cases {
            let SplitGateCase { tag, batch, sq, hq, hkv, kv_cap, d, splits, kv_lens, sinks, gates } = case;
            let bh = batch * hq;
            let scale = 1.0f64 / (d as f64).sqrt();
            let scale_log2e = (scale * log2e) as f32;
            let q: Vec<f32> = (0..batch * sq * hq * d)
                .map(|i| rbf16((((i * 7 + 3) % 13) as f32 - 6.0) * 0.08))
                .collect();
            let k: Vec<f32> = (0..batch * kv_cap * hkv * d)
                .map(|i| rbf16((((i * 5 + 1) % 11) as f32 - 5.0) * 0.08))
                .collect();
            let v: Vec<f32> = (0..batch * kv_cap * hkv * d)
                .map(|i| rbf16((((i * 11 + 2) % 15) as f32 - 7.0) * 0.09))
                .collect();
            let sink_vals: Vec<f32> = match sinks {
                Sinks::Head => (0..hq).map(|h| (h as f32) * 0.11 - 0.5).collect(),
                Sinks::Query => (0..batch * sq * hq).map(|i| ((i % 9) as f32) * 0.15 - 0.6).collect(),
            };

            let split_spec = FlashDecodeSpec {
                target_sm: sm,
                io_dtype: ReductionIoDType::Bf16,
                kv_head_major_pages: false,
                has_spans: false,
                req: AttentionPlanRequest {
                    kind: AttentionScheduleKind::DecodeSplitKv,
                    dtype: MmaDType::Bf16,
                    batch: batch as u32,
                    seq_q: sq as u32,
                    seq_kv: kv_cap as u32,
                    num_q_heads: hq as u32,
                    num_kv_heads: hkv as u32,
                    head_dim: d as u32,
                    value_dim: d as u32,
                    page_size: 0,
                    mask: AttentionMask::Full,
                    requested_splits: splits as u32,
                    ..base_decode_req(AttentionScheduleKind::DecodeSplitKv, splits as u32)
                },
            };
            let base_in = [
                BufferContract { dtype: BufferDType::Bf16, rank: 4, dims: [batch as u64, sq as u64, hq as u64, d as u64, 1] },
                BufferContract { dtype: BufferDType::Bf16, rank: 4, dims: [batch as u64, kv_cap as u64, hkv as u64, d as u64, 1] },
                BufferContract { dtype: BufferDType::Bf16, rank: 4, dims: [batch as u64, kv_cap as u64, hkv as u64, d as u64, 1] },
                BufferContract { dtype: BufferDType::S32, rank: 1, dims: [batch as u64, 1, 1, 1, 1] },
            ];
            let run_decode_3d = |k_gen: &GeneratedKernel,
                                 extra_in: &[(&'static str, BufferContract, Vec<u8>)],
                                 out_contracts: &[BufferContract],
                                 out_sizes: [usize; 2]| {
                let mut ins = base_in.to_vec();
                ins.extend(extra_in.iter().map(|(_, c, _)| *c));
                let launch = k_gen
                    .formal_abi
                    .eval_launch(
                        sm,
                        &ins,
                        out_contracts,
                        &[
                            KernelParamBinding::ScalarF32Bits(scale_log2e.to_bits()),
                            KernelParamBinding::ScalarF32Bits(0),
                        ],
                        None,
                    )
                    .unwrap();
                let mut params: Vec<(&str, ParamVal)> = vec![
                    ("p_q", ParamVal::Buf(0)),
                    ("p_k", ParamVal::Buf(1)),
                    ("p_v", ParamVal::Buf(2)),
                    ("p_kv_lens", ParamVal::Buf(3)),
                ];
                let mut bufs = vec![bf16_bytes(&q), bf16_bytes(&k), bf16_bytes(&v), s32_bytes(kv_lens)];
                for (name, _, data) in extra_in {
                    params.push((name, ParamVal::Buf(bufs.len())));
                    bufs.push(data.clone());
                }
                let po_idx = bufs.len();
                params.push(("p_po", ParamVal::Buf(po_idx)));
                params.push(("p_plse", ParamVal::Buf(po_idx + 1)));
                bufs.push(vec![0xAAu8; out_sizes[0]]);
                bufs.push(vec![0xAAu8; out_sizes[1]]);
                params.extend([
                    ("p_batch", ParamVal::U32(batch as u32)),
                    ("p_seq_q", ParamVal::U32(sq as u32)),
                    ("p_kv_stride", ParamVal::U32(kv_cap as u32)),
                    ("p_max_pages", ParamVal::U32(0)),
                    ("p_num_pages", ParamVal::U32(batch as u32)),
                    ("p_scale_log2e", ParamVal::F32(scale_log2e)),
                    ("p_softcap", ParamVal::F32(0.0)),
                ]);
                run_ptx_grid_3d(&k_gen.ptx_text, launch.grid(), k_gen.threads_per_block, k_gen.smem_bytes, &params, bufs)
            };
            let split_k = emit_flash_decode_split_kv_ptx_with_facts(split_spec, facts).unwrap();
            let split_res = run_decode_3d(
                &split_k,
                &[],
                &[
                    BufferContract { dtype: BufferDType::F32, rank: 4, dims: [bh as u64, sq as u64, splits as u64, d as u64, 1] },
                    BufferContract { dtype: BufferDType::F32, rank: 3, dims: [bh as u64, sq as u64, splits as u64, 1, 1] },
                ],
                [bh * sq * splits * d * 4, bh * sq * splits * 4],
            );

            let sink_contract = match sinks {
                Sinks::Head => BufferContract { dtype: BufferDType::F32, rank: 1, dims: [hq as u64, 1, 1, 1, 1] },
                Sinks::Query => BufferContract { dtype: BufferDType::F32, rank: 3, dims: [batch as u64, sq as u64, hq as u64, 1, 1] },
            };
            let merge_base = DecodeMergeSpec {
                target_sm: sm,
                io_dtype: ReductionIoDType::F32,
                splits: splits as u32,
                value_dim: d as u32,
                heads: hq as u32,
                sinks: Some(sinks),
                carried: None,
                gate: None,
                accurate: false,
                uses_pdl: false,
            };
            let unfused_k = emit_decode_merge_ptx_with_facts(merge_base, facts).unwrap();
            let unfused_launch = unfused_k
                .formal_abi
                .eval_launch(
                    sm,
                    &[
                        BufferContract { dtype: BufferDType::F32, rank: 4, dims: [bh as u64, sq as u64, splits as u64, d as u64, 1] },
                        BufferContract { dtype: BufferDType::F32, rank: 3, dims: [bh as u64, sq as u64, splits as u64, 1, 1] },
                        sink_contract,
                    ],
                    &[
                        BufferContract { dtype: BufferDType::F32, rank: 3, dims: [bh as u64, sq as u64, d as u64, 1, 1] },
                        BufferContract { dtype: BufferDType::F32, rank: 2, dims: [bh as u64, sq as u64, 1, 1, 1] },
                    ],
                    &[],
                    None,
                )
                .unwrap();
            let unfused_res = run_ptx_grid(
                &unfused_k.ptx_text,
                [unfused_launch.grid()[0], unfused_launch.grid()[1]],
                unfused_k.threads_per_block,
                unfused_k.smem_bytes,
                &[
                    ("p_po", ParamVal::Buf(0)),
                    ("p_plse", ParamVal::Buf(1)),
                    ("p_sinks", ParamVal::Buf(2)),
                    ("p_out", ParamVal::Buf(3)),
                    ("p_lse", ParamVal::Buf(4)),
                    ("p_bh", ParamVal::U32(bh as u32)),
                    ("p_seq_q", ParamVal::U32(sq as u32)),
                ],
                vec![
                    split_res.buffers[4].clone(),
                    split_res.buffers[5].clone(),
                    f32_bytes(&sink_vals),
                    vec![0xAAu8; bh * sq * d * 4],
                    vec![0xAAu8; bh * sq * 4],
                ],
            );
            let unfused_o = read_f32s(&unfused_res.buffers[3]);
            let unfused_lse = read_f32s(&unfused_res.buffers[4]);

            // Independent float64 softmax + sink baseline in BSHD `[B, Sq, Hq, D]`.
            let mut f64_o = vec![0.0f64; batch * sq * hq * d];
            for b in 0..batch {
                let len = kv_lens[b] as usize;
                for qi in 0..sq {
                    for h in 0..hq {
                        let kvh = h / (hq / hkv);
                        let q_off = ((b * sq + qi) * hq + h) * d;
                        let sink = match sinks {
                            Sinks::Head => f64::from(sink_vals[h]),
                            Sinks::Query => f64::from(sink_vals[(b * sq + qi) * hq + h]),
                        };
                        let mut logits = Vec::with_capacity(len + 1);
                        let mut max_s = sink;
                        for ki in 0..len {
                            let k_off = ((b * kv_cap + ki) * hkv + kvh) * d;
                            let mut dot = 0.0f64;
                            for dd in 0..d {
                                dot += f64::from(q[q_off + dd]) * f64::from(k[k_off + dd]);
                            }
                            let s = dot * scale;
                            max_s = max_s.max(s);
                            logits.push(s);
                        }
                        let mut denom = (sink - max_s).exp();
                        let exps: Vec<f64> = logits
                            .into_iter()
                            .map(|s| {
                                let e = (s - max_s).exp();
                                denom += e;
                                e
                            })
                            .collect();
                        let dst = &mut f64_o[q_off..q_off + d];
                        for (ki, &e) in exps.iter().enumerate() {
                            let w = e / denom;
                            let v_off = ((b * kv_cap + ki) * hkv + kvh) * d;
                            for dd in 0..d {
                                dst[dd] += w * f64::from(v[v_off + dd]);
                            }
                        }
                    }
                }
            }

            for &gate in gates {
                let dg = if gate.per_head { 1 } else { d };
                let gate_bshd: Vec<f32> = (0..batch * sq * hq * dg)
                    .map(|i| {
                        let raw = (((i * 13 + 5) % 17) as f32 - 8.0) * 0.25 + 0.0137;
                        match gate.dtype {
                            ReductionIoDType::Bf16 => rbf16(raw),
                            ReductionIoDType::F32 => raw,
                            ReductionIoDType::F16 => unreachable!(),
                        }
                    })
                    .collect();
                let gate_buf = match gate.dtype {
                    ReductionIoDType::Bf16 => bf16_bytes(&gate_bshd),
                    ReductionIoDType::F32 => f32_bytes(&gate_bshd),
                    ReductionIoDType::F16 => unreachable!(),
                };
                let gate_contract = BufferContract {
                    dtype: io_to_buffer_dtype(gate.dtype),
                    rank: 4,
                    dims: [batch as u64, sq as u64, hq as u64, dg as u64, 1],
                };
                let gated_spec = DecodeMergeSpec {
                    io_dtype: ReductionIoDType::Bf16,
                    gate: Some(gate),
                    ..merge_base
                };
                let gated_k = emit_decode_merge_ptx_with_facts(gated_spec, facts).unwrap();
                let gated_launch = gated_k
                    .formal_abi
                    .eval_launch(
                        sm,
                        &[
                            BufferContract { dtype: BufferDType::F32, rank: 4, dims: [bh as u64, sq as u64, splits as u64, d as u64, 1] },
                            BufferContract { dtype: BufferDType::F32, rank: 3, dims: [bh as u64, sq as u64, splits as u64, 1, 1] },
                            sink_contract,
                            gate_contract,
                        ],
                        &[
                            BufferContract { dtype: BufferDType::Bf16, rank: 3, dims: [bh as u64, sq as u64, d as u64, 1, 1] },
                            BufferContract { dtype: BufferDType::F32, rank: 2, dims: [bh as u64, sq as u64, 1, 1, 1] },
                        ],
                        &[],
                        None,
                    )
                    .unwrap();
                let gated_res = run_ptx_grid(
                    &gated_k.ptx_text,
                    [gated_launch.grid()[0], gated_launch.grid()[1]],
                    gated_k.threads_per_block,
                    gated_k.smem_bytes,
                    &[
                        ("p_po", ParamVal::Buf(0)),
                        ("p_plse", ParamVal::Buf(1)),
                        ("p_sinks", ParamVal::Buf(2)),
                        ("p_gate", ParamVal::Buf(3)),
                        ("p_out", ParamVal::Buf(4)),
                        ("p_lse", ParamVal::Buf(5)),
                        ("p_bh", ParamVal::U32(bh as u32)),
                        ("p_seq_q", ParamVal::U32(sq as u32)),
                    ],
                    vec![
                        split_res.buffers[4].clone(),
                        split_res.buffers[5].clone(),
                        f32_bytes(&sink_vals),
                        gate_buf.clone(),
                        vec![0xAAu8; bh * sq * d * 2],
                        vec![0xAAu8; bh * sq * 4],
                    ],
                );
                let got_o = read_bf16s(&gated_res.buffers[4]);
                let got_lse = read_f32s(&gated_res.buffers[5]);

                // Also execute `DecodeDirect` directly on the same inputs + gate (BF16 Q/K/V + BF16/FP32 gate)
                // and verify single-rounded FP32 parity against `DecodeMerge` and float64 truth.
                let direct_spec = FlashDecodeSpec {
                    target_sm: sm,
                    io_dtype: ReductionIoDType::Bf16,
                    kv_head_major_pages: false,
                    has_spans: false,
                    req: AttentionPlanRequest {
                        kind: AttentionScheduleKind::DecodeDirect,
                        has_sinks: true,
                        requested_splits: 1,
                        ..split_spec.req
                    },
                };
                let direct_opts = FlashDecodeOptions {
                    query_sinks: matches!(sinks, Sinks::Query),
                    band_bias: None,
                    gate: Some(gate),
                };
                let direct_k = emit_flash_decode_direct_ptx_with_options(direct_spec, direct_opts, facts).unwrap();
                let direct_res = run_decode_3d(
                    &direct_k,
                    &[
                        ("p_sinks", sink_contract, f32_bytes(&sink_vals)),
                        ("p_gate", gate_contract, gate_buf),
                    ],
                    &[
                        BufferContract { dtype: BufferDType::Bf16, rank: 4, dims: [batch as u64, sq as u64, hq as u64, d as u64, 1] },
                        BufferContract { dtype: BufferDType::F32, rank: 3, dims: [batch as u64, hq as u64, sq as u64, 1, 1] },
                    ],
                    [batch * sq * hq * d * 2, bh * sq * 4],
                );
                let dir_got_o = read_bf16s(&direct_res.buffers[6]);
                let dir_got_lse = read_f32s(&direct_res.buffers[7]);
                let gscale_f32 = f32::from_bits(gate.scale);
                let gscale = f64::from(gscale_f32);
                let eval_act_f64 = |act: GateAct, x: f64| -> f64 {
                    let sig = 1.0 / (1.0 + (-x).exp());
                    match act {
                        GateAct::Sigmoid => sig,
                        GateAct::Silu => x * sig,
                        GateAct::Softplus => x.max(0.0) + (-x.abs()).exp().ln_1p(),
                        GateAct::Softplus2 => x.max(0.0) + (-x.abs()).exp2().ln_1p() / std::f64::consts::LN_2,
                    }
                };
                for b in 0..batch {
                    for qi in 0..sq {
                        for h in 0..hq {
                            let bh_row = (b * hq + h) * sq + qi;
                            let bshd_row = (b * sq + qi) * hq + h;
                            assert!(
                                (got_lse[bh_row] - unfused_lse[bh_row]).abs() <= 1e-5,
                                "{tag} gate={gate:?} b={b} qi={qi} h={h} lse mismatch: {} vs {}",
                                got_lse[bh_row],
                                unfused_lse[bh_row]
                            );
                            assert!(
                                (dir_got_lse[bh_row] - unfused_lse[bh_row]).abs() <= 1e-4,
                                "{tag} direct gate={gate:?} b={b} qi={qi} h={h} lse mismatch: {} vs {}",
                                dir_got_lse[bh_row],
                                unfused_lse[bh_row]
                            );
                            for dd in 0..d {
                                let g_idx = bshd_row * dg + if gate.per_head { 0 } else { dd };
                                let gx = gate_bshd[g_idx];
                                let factor_f32 = gscale_f32 * eval_act_f32(gate.act, gx);
                                let want_unfused_f32 = unfused_o[bh_row * d + dd] * factor_f32;
                                let got_bits = f32_to_bf16(got_o[bh_row * d + dd]);
                                let want_bits = f32_to_bf16(want_unfused_f32);
                                let ulps = bf16_ulp_dist(got_bits, want_bits);
                                assert!(
                                    ulps <= 1,
                                    "{tag} gate={gate:?} b={b} qi={qi} h={h} d={dd}: got={} (0x{got_bits:04x}) unfused_f32={} (0x{want_bits:04x}) ulps={ulps}",
                                    got_o[bh_row * d + dd],
                                    want_unfused_f32
                                );
                                let dir_bits = f32_to_bf16(dir_got_o[bshd_row * d + dd]);
                                let dir_ulps = bf16_ulp_dist(dir_bits, got_bits);
                                assert!(
                                    dir_ulps <= 1 || (dir_got_o[bshd_row * d + dd] - got_o[bh_row * d + dd]).abs() <= 1e-4,
                                    "{tag} direct vs merge gate={gate:?} b={b} qi={qi} h={h} d={dd}: direct={} (0x{dir_bits:04x}) merge={} (0x{got_bits:04x}) ulps={dir_ulps}",
                                    dir_got_o[bshd_row * d + dd],
                                    got_o[bh_row * d + dd]
                                );
                                let want_f64 = f64_o[bshd_row * d + dd] * (gscale * eval_act_f64(gate.act, f64::from(gx)));
                                let got = f64::from(got_o[bh_row * d + dd]);
                                assert!(
                                    (got - want_f64).abs() <= 1.5e-2 * want_f64.abs() + 2e-3,
                                    "{tag} gate={gate:?} b={b} qi={qi} h={h} d={dd}: got={got} f64={want_f64}"
                                );
                                let dir_got = f64::from(dir_got_o[bshd_row * d + dd]);
                                assert!(
                                    (dir_got - want_f64).abs() <= 1.5e-2 * want_f64.abs() + 2e-3,
                                    "{tag} direct gate={gate:?} b={b} qi={qi} h={h} d={dd}: got={dir_got} f64={want_f64}"
                                );
                            }
                        }
                    }
                }
            }
        }

        // 3. Directed single-rounding witness: `partial_o = 1.0 + 7/2048` (`rbf16 = 1.0`) and
        //    `gate = 0.5` (`sigmoid(0.5) = 0.62245933`, `rbf16 = 159/256 = 0.62109375`).
        //    Single-rounded FP32 (`rbf16(partial_o * sigmoid_f32(0.5))`) produces `160/256 = 0.625`
        //    (`0x3f20`), while both pre-rounded `O` (`rbf16(rbf16(partial_o) * sigmoid_f32(0.5))`)
        //    and double-rounded BF16 (`rbf16(rbf16(partial_o) * rbf16(sigmoid_f32(0.5)))`) produce
        //    `159/256 = 0.62109375` (`0x3f1f`).
        let o_val = 1.0f32 + 7.0f32 / 2048.0f32;
        let g_val = 0.5f32;
        let sig_f32 = eval_act_f32(GateAct::Sigmoid, g_val);
        let single_round_bits = f32_to_bf16(o_val * sig_f32);
        let pre_round_o_bits = f32_to_bf16(rbf16(o_val) * sig_f32);
        let double_round_bits = f32_to_bf16(rbf16(o_val) * rbf16(sig_f32));
        assert_ne!(single_round_bits, pre_round_o_bits, "witness must separate single vs pre-rounded O");
        assert_ne!(single_round_bits, double_round_bits, "witness must separate single vs double BF16 rounding");
        let dir_k = emit_decode_merge_ptx_with_facts(
            DecodeMergeSpec {
                target_sm: sm,
                io_dtype: ReductionIoDType::Bf16,
                splits: 1,
                value_dim: 4,
                heads: 1,
                sinks: None,
                carried: None,
                gate: Some(Gate { act: GateAct::Sigmoid, per_head: false, keeps_ungated: false, scale: 1.0f32.to_bits(), dtype: ReductionIoDType::F32 }),
                accurate: false,
                uses_pdl: false,
            },
            facts,
        )
        .unwrap();
        let dir_launch = dir_k
            .formal_abi
            .eval_launch(
                sm,
                &[
                    BufferContract { dtype: BufferDType::F32, rank: 4, dims: [1, 1, 1, 4, 1] },
                    BufferContract { dtype: BufferDType::F32, rank: 3, dims: [1, 1, 1, 1, 1] },
                    BufferContract { dtype: BufferDType::F32, rank: 4, dims: [1, 1, 1, 4, 1] },
                ],
                &[
                    BufferContract { dtype: BufferDType::Bf16, rank: 3, dims: [1, 1, 4, 1, 1] },
                    BufferContract { dtype: BufferDType::F32, rank: 2, dims: [1, 1, 1, 1, 1] },
                ],
                &[],
                None,
            )
            .unwrap();
        let dir_res = run_ptx_grid(
            &dir_k.ptx_text,
            [dir_launch.grid()[0], dir_launch.grid()[1]],
            dir_k.threads_per_block,
            dir_k.smem_bytes,
            &[
                ("p_po", ParamVal::Buf(0)),
                ("p_plse", ParamVal::Buf(1)),
                ("p_gate", ParamVal::Buf(2)),
                ("p_out", ParamVal::Buf(3)),
                ("p_lse", ParamVal::Buf(4)),
                ("p_bh", ParamVal::U32(1)),
                ("p_seq_q", ParamVal::U32(1)),
            ],
            vec![
                f32_bytes(&[o_val; 4]),
                f32_bytes(&[0.0f32]),
                f32_bytes(&[g_val; 4]),
                vec![0xAAu8; 8],
                vec![0xAAu8; 4],
            ],
        );
        for (col, got) in read_bf16s(&dir_res.buffers[3]).into_iter().enumerate() {
            assert_eq!(
                f32_to_bf16(got),
                single_round_bits,
                "col {col}: gated decode_merge (FP32 gate -> BF16 out) must round once in FP32 (0x{single_round_bits:04x}), not pre-round O (0x{pre_round_o_bits:04x})"
            );
        }

        // 4. Directed single-rounding witness on BF16 `DecodeDirect` with an FP32 gate (both striped `D=8`
        //    and non-striped scalar `D=12`): `V[0] = 1.0`, `V[1] = 1.0 + 1/128` (`rbf16` exact) with equal
        //    softmax weights yields exact FP32 `O_u = 1.0 + 1/256` (`rbf16(O_u) = 1.0`, round-to-even!).
        //    With `gate = 1.0` (`sigmoid(1.0) = 0.7310586`), `rbf16(O_u * sigmoid(1.0)) = 0.734375` (`0x3f3c`)
        //    whereas gating pre-rounded `rbf16(O_u) = 1.0` gives `0.73046875` (`0x3f3b`).
        let d_o_f32 = 1.0f32 + 1.0f32 / 256.0f32;
        let d_sig_f32 = eval_act_f32(GateAct::Sigmoid, 1.0f32);
        let d_single = f32_to_bf16(d_o_f32 * d_sig_f32);
        let d_preround = f32_to_bf16(rbf16(d_o_f32) * d_sig_f32);
        assert_eq!(d_single, f32_to_bf16(0.734375), "single-round witness");
        assert_eq!(d_preround, f32_to_bf16(0.73046875), "pre-rounded witness");
        assert_ne!(d_single, d_preround);
        let v_hi = 1.0f32 + 1.0f32 / 128.0f32;
        for d_case in [8usize, 12usize] {
            let direct_dir_spec = FlashDecodeSpec {
                target_sm: sm,
                io_dtype: ReductionIoDType::Bf16,
                kv_head_major_pages: false,
                has_spans: false,
                req: AttentionPlanRequest {
                    kind: AttentionScheduleKind::DecodeDirect,
                    dtype: MmaDType::Bf16,
                    batch: 1,
                    seq_q: 1,
                    seq_kv: 2,
                    num_q_heads: 1,
                    num_kv_heads: 1,
                    head_dim: d_case as u32,
                    value_dim: d_case as u32,
                    mask: AttentionMask::Full,
                    requested_splits: 1,
                    ..base_decode_req(AttentionScheduleKind::DecodeDirect, 1)
                },
            };
            let direct_dir_opts = FlashDecodeOptions {
                query_sinks: false,
                band_bias: None,
                gate: Some(Gate {
                    act: GateAct::Sigmoid,
                    per_head: false,
                    keeps_ungated: false,
                    scale: 1.0f32.to_bits(),
                    dtype: ReductionIoDType::F32,
                }),
            };
            let dd_k = emit_flash_decode_direct_ptx_with_options(direct_dir_spec, direct_dir_opts, facts).unwrap();
            let dd_launch = dd_k
                .formal_abi
                .eval_launch(
                    sm,
                    &[
                        BufferContract { dtype: BufferDType::Bf16, rank: 4, dims: [1, 1, 1, d_case as u64, 1] },
                        BufferContract { dtype: BufferDType::Bf16, rank: 4, dims: [1, 2, 1, d_case as u64, 1] },
                        BufferContract { dtype: BufferDType::Bf16, rank: 4, dims: [1, 2, 1, d_case as u64, 1] },
                        BufferContract { dtype: BufferDType::S32, rank: 1, dims: [1, 1, 1, 1, 1] },
                        BufferContract { dtype: BufferDType::F32, rank: 4, dims: [1, 1, 1, d_case as u64, 1] },
                    ],
                    &[
                        BufferContract { dtype: BufferDType::Bf16, rank: 4, dims: [1, 1, 1, d_case as u64, 1] },
                        BufferContract { dtype: BufferDType::F32, rank: 3, dims: [1, 1, 1, 1, 1] },
                    ],
                    &[
                        KernelParamBinding::ScalarF32Bits(0.0f32.to_bits()),
                        KernelParamBinding::ScalarF32Bits(0),
                    ],
                    None,
                )
                .unwrap();
            let mut v_two = vec![1.0f32; d_case];
            v_two.extend(std::iter::repeat_n(v_hi, d_case));
            let dd_res = run_ptx_grid_3d(
                &dd_k.ptx_text,
                dd_launch.grid(),
                dd_k.threads_per_block,
                dd_k.smem_bytes,
                &[
                    ("p_q", ParamVal::Buf(0)),
                    ("p_k", ParamVal::Buf(1)),
                    ("p_v", ParamVal::Buf(2)),
                    ("p_kv_lens", ParamVal::Buf(3)),
                    ("p_gate", ParamVal::Buf(4)),
                    ("p_po", ParamVal::Buf(5)),
                    ("p_plse", ParamVal::Buf(6)),
                    ("p_batch", ParamVal::U32(1)),
                    ("p_seq_q", ParamVal::U32(1)),
                    ("p_kv_stride", ParamVal::U32(2)),
                    ("p_max_pages", ParamVal::U32(0)),
                    ("p_num_pages", ParamVal::U32(1)),
                    ("p_scale_log2e", ParamVal::F32(0.0)),
                    ("p_softcap", ParamVal::F32(0.0)),
                ],
                vec![
                    bf16_bytes(&vec![0.0f32; d_case]),
                    bf16_bytes(&vec![0.0f32; 2 * d_case]),
                    bf16_bytes(&v_two),
                    s32_bytes(&[2]),
                    f32_bytes(&vec![1.0f32; d_case]),
                    vec![0xAAu8; d_case * 2],
                    vec![0xAAu8; 4],
                ],
            );
            for (col, got) in read_bf16s(&dd_res.buffers[5]).into_iter().enumerate() {
                assert_eq!(
                    f32_to_bf16(got),
                    d_single,
                    "d={d_case} col {col}: BF16 DecodeDirect with FP32 gate must round once in FP32 (0x{d_single:04x}=0.734375), not pre-round O (0x{d_preround:04x}=0.73046875)"
                );
            }
        }
    }
}
