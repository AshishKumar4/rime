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

use rime_facts::TargetSm;

use crate::codegen::abi::{
    DimConstraint, FormalBufferSpec, FormalKernelAbi, FormalParamRole, GridDimRule,
    ScalarParamRule, dtype_bit,
};
use crate::codegen::certify::{EmitError, certify_kernel};
use crate::codegen::ratchet::Emitter;
use crate::codegen::attention::plan::{
    AttentionLaunchPlan, AttentionPlanError, AttentionPlanRequest,
    AttentionScheduleKind, decode_merge_smem_bytes, derive_vector_decode_plan,
};
use crate::codegen::attention::{
    AttentionMask, Carried, Gate, Sinks, attention_mask_tag, emit_softcap_prologue_f32, emit_softcap_tanh_f32, surface,
};
use crate::codegen::gemm::plan::PARTS_MERGED_AT_ONCE;
use crate::codegen::ir::{GeneratedKernel, KernelDirectives, PtxKernel, PtxParam, PtxParamKind, PtxRegDecl, PtxType};
use crate::codegen::legalize::{IsaRequest, LegalizedIsaPlan, NvidiaTargetFacts, legalize_nvidia_request_with_facts};
use crate::codegen::reduction::ReductionIoDType;
use crate::codegen::rows::primitives::{
    ReduceOp, emit_block_reduce_f32, emit_scalar_load_to_f32, emit_scalar_store_from_f32,
    io_to_buffer_dtype,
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

/// Emits 16B-vectorized (`LDG.E.128`) unpack of 4× `b32` words (`%r_v0..%r_v3`) into FP32
/// registers (`%f_u0..%f_u7` for BF16/F16, `%f_u0..%f_u3` for F32).
pub(super) fn emit_unpack_ldg128_to_f32(body: &mut Vec<String>, io_dtype: ReductionIoDType) {
    match io_dtype {
        ReductionIoDType::F32 => {
            for i in 0..4 {
                body.push(format!("mov.b32 %f_u{i}, %r_v{i};"));
            }
        }
        ReductionIoDType::Bf16 => {
            // Exact IEEE BF16 -> FP32 via bit shifts (zero `cvt` latency, universal sm_80..sm_120a).
            for i in 0..4 {
                let lo = i * 2;
                let hi = lo + 1;
                body.push(format!("shl.b32 %r_u0, %r_v{i}, 16;"));
                body.push(format!("mov.b32 %f_u{lo}, %r_u0;"));
                body.push(format!("and.b32 %r_u0, %r_v{i}, 0xFFFF0000;"));
                body.push(format!("mov.b32 %f_u{hi}, %r_u0;"));
            }
        }
        ReductionIoDType::F16 => {
            for i in 0..4 {
                let lo = i * 2;
                let hi = lo + 1;
                body.push(format!("cvt.u16.u32 %h0, %r_v{i};"));
                body.push(format!("cvt.f32.f16 %f_u{lo}, %h0;"));
                body.push(format!("shr.u32 %r_u0, %r_v{i}, 16;"));
                body.push("cvt.u16.u32 %h0, %r_u0;".into());
                body.push(format!("cvt.f32.f16 %f_u{hi}, %h0;"));
            }
        }
    }
}

/// Emits K-major core-matrix SMEM byte address (`SwizzleMode::None`: 8 rows × 16B = 128B atom,
/// `LBO = 128, SBO = 8 * row_bytes`). Uses `%r_cm_t` as scratch.
pub(super) fn emit_core_matrix_k_major_addr(
    body: &mut Vec<String>,
    dst_reg: &str,
    base_reg: &str,
    row_reg: &str,
    col_byte_reg: &str,
    row_bytes: u32,
) {
    body.push(format!("shr.u32 %r_cm_t, {row_reg}, 3;"));
    body.push(format!("mul.lo.u32 {dst_reg}, %r_cm_t, {};", 8 * row_bytes));
    body.push(format!("shr.u32 %r_cm_t, {col_byte_reg}, 4;"));
    body.push("shl.b32 %r_cm_t, %r_cm_t, 7;".into());
    body.push(format!("add.u32 {dst_reg}, {dst_reg}, %r_cm_t;"));
    body.push(format!("and.b32 %r_cm_t, {row_reg}, 7;"));
    body.push("shl.b32 %r_cm_t, %r_cm_t, 4;".into());
    body.push(format!("add.u32 {dst_reg}, {dst_reg}, %r_cm_t;"));
    body.push(format!("and.b32 %r_cm_t, {col_byte_reg}, 15;"));
    body.push(format!("add.u32 {dst_reg}, {dst_reg}, %r_cm_t;"));
    body.push(format!("add.u32 {dst_reg}, {base_reg}, {dst_reg};"));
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
/// and QSA attention plan-only admission and compile-time PTX emission.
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
    if !matches!(spec.req.kind, AttentionScheduleKind::DecodeSplitKv)
        || facts.target_sm != spec.target_sm
    {
        return Err(AttentionPlanError::TileUnsupportedOnFamily);
    }
    plan_flash_decode_core(spec, facts, false)
}

/// Emits GQA-packed FlashDecoding Split-KV kernel using caller-supplied hardware facts.
pub fn emit_flash_decode_split_kv_ptx_with_facts(
    spec: FlashDecodeSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<AttentionPlanError>> {
    if !matches!(spec.req.kind, AttentionScheduleKind::DecodeSplitKv)
        || facts.target_sm != spec.target_sm
    {
        return Err(AttentionPlanError::TileUnsupportedOnFamily.into());
    }
    emit_flash_decode_core(spec, facts, false)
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
    if !matches!(spec.req.kind, AttentionScheduleKind::DecodeDirect)
        || facts.target_sm != spec.target_sm
    {
        return Err(AttentionPlanError::TileUnsupportedOnFamily);
    }
    plan_flash_decode_core(spec, facts, true)
}

/// Emits fused single-launch direct FlashDecoding kernel using caller-supplied hardware facts.
pub fn emit_flash_decode_direct_ptx_with_facts(
    spec: FlashDecodeSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<AttentionPlanError>> {
    if !matches!(spec.req.kind, AttentionScheduleKind::DecodeDirect)
        || facts.target_sm != spec.target_sm
    {
        return Err(AttentionPlanError::TileUnsupportedOnFamily.into());
    }
    emit_flash_decode_core(spec, facts, true)
}

/// Shared emission-free planner for both `DecodeSplitKv` (`is_direct = false`) and
/// `DecodeDirect` (`is_direct = true`).
fn plan_flash_decode_core(
    spec: FlashDecodeSpec,
    facts: NvidiaTargetFacts,
    is_direct: bool,
) -> Result<PlannedAttentionKernel, AttentionPlanError> {
    if spec.req.dtype != spec.io_dtype.to_mma_dtype() {
        return Err(AttentionPlanError::UnsupportedDTypeOnTarget);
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

    let kernel_name = format!(
        "rime_attn_decode_{mode_tag}{hm_tag}{spn_tag}_{}_hkv{}_gqa{}_gt{}_dqk{}_dv{}_sp{}_pg{}_{}{}{}{}{}_{}",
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
        if req.has_sinks { "_sink" } else { "" },
        if req.accurate { "_acc" } else { "" },
        if req.uses_pdl { "_pdl" } else { "" },
        arch,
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

    let mut params = vec![
        PtxParam { name: "p_q".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_k".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_v".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
    ];
    let mut arg_specs = vec![
        FormalBufferSpec {
            dtype_mask: io_mask,
            rank: Some(4),
            dims: [
                d_any,
                d_any,
                DimConstraint::Fixed(req.num_q_heads.into()),
                DimConstraint::Fixed(req.head_dim.into()),
                d_any,
            ],
            same_dtype_as_arg: None,
        },
        FormalBufferSpec {
            dtype_mask: io_mask,
            rank: Some(4),
            dims: if is_paged && spec.kv_head_major_pages {
                [
                    DimConstraint::Fixed(req.num_kv_heads.into()),
                    d_any,
                    DimConstraint::Fixed(plan.page_size.into()),
                    eq_dqk,
                    d_any,
                ]
            } else {
                [
                    if is_paged { d_any } else { eq_b },
                    if is_paged { DimConstraint::Fixed(plan.page_size.into()) } else { d_any },
                    DimConstraint::Fixed(req.num_kv_heads.into()),
                    eq_dqk,
                    d_any,
                ]
            },
            same_dtype_as_arg: Some(0),
        },
        FormalBufferSpec {
            dtype_mask: io_mask,
            rank: Some(4),
            dims: if is_paged && spec.kv_head_major_pages {
                [
                    DimConstraint::Fixed(req.num_kv_heads.into()),
                    DimConstraint::EqArgDim { arg: 1, dim: 1 },
                    DimConstraint::Fixed(plan.page_size.into()),
                    DimConstraint::Fixed(req.value_dim.into()),
                    d_any,
                ]
            } else {
                [
                    if is_paged { DimConstraint::EqArgDim { arg: 1, dim: 0 } } else { eq_b },
                    DimConstraint::EqArgDim { arg: 1, dim: 1 },
                    DimConstraint::Fixed(req.num_kv_heads.into()),
                    DimConstraint::Fixed(req.value_dim.into()),
                    d_any,
                ]
            },
            same_dtype_as_arg: Some(0),
        },
    ];
    let mut param_roles = vec![
        FormalParamRole::DeviceArg(0),
        FormalParamRole::DeviceArg(1),
        FormalParamRole::DeviceArg(2),
    ];
    let mut scalar_rules = vec![ScalarParamRule::Any; 3];

    if spec.has_spans {
        for name in ["p_span_start", "p_span_end"] {
            params.push(PtxParam { name: name.into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
            arg_specs.push(FormalBufferSpec {
                dtype_mask: s32_mask,
                rank: Some(2),
                dims: [eq_b, eq_sq, d_any, d_any, d_any],
                same_dtype_as_arg: None,
            });
            scalar_rules.push(ScalarParamRule::Any);
        }
    }
    params.push(PtxParam { name: "p_kv_lens".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
    arg_specs.push(FormalBufferSpec {
        dtype_mask: s32_mask,
        rank: Some(1),
        dims: [eq_b, d_any, d_any, d_any, d_any],
        same_dtype_as_arg: None,
    });
    scalar_rules.push(ScalarParamRule::Any);

    let pt_arg = arg_specs.len() as u8;
    if is_paged {
        params.push(PtxParam {
            name: "p_page_table".into(),
            kind: PtxParamKind::Scalar(PtxType::U64),
        });
        param_roles.push(FormalParamRole::DeviceArg(pt_arg));
        arg_specs.push(FormalBufferSpec { dtype_mask: s32_mask, rank: Some(2), dims: [eq_b, d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    }
    if req.has_sinks {
        params.push(PtxParam {
            name: "p_sinks".into(),
            kind: PtxParamKind::Scalar(PtxType::U64),
        });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(1), dims: [eq_hq, d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    }

    let bh_dim = DimConstraint::MulDivArgDim {
        arg: 0,
        dim: 0,
        mul: req.num_q_heads as u16,
        div: 1,
    };
    let ret_specs = if is_direct {
        vec![
            FormalBufferSpec {
                dtype_mask: io_mask,
                rank: Some(4),
                dims: [eq_b, eq_sq, eq_hq, eq_dv, d_any],
                same_dtype_as_arg: Some(0),
            },
            FormalBufferSpec {
                dtype_mask: f32_mask,
                rank: Some(3),
                dims: [eq_b, eq_hq, eq_sq, d_any, d_any],
                same_dtype_as_arg: None,
            },
        ]
    } else {
        vec![
            FormalBufferSpec {
                dtype_mask: f32_mask,
                rank: Some(4),
                dims: [bh_dim, eq_sq, DimConstraint::Fixed(plan.kv_splits.into()), eq_dv, d_any],
                same_dtype_as_arg: None,
            },
            FormalBufferSpec {
                dtype_mask: f32_mask,
                rank: Some(3),
                dims: [bh_dim, eq_sq, DimConstraint::Fixed(plan.kv_splits.into()), d_any, d_any],
                same_dtype_as_arg: None,
            },
        ]
    };

    params.extend([
        PtxParam { name: "p_po".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_plse".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_batch".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
        PtxParam { name: "p_seq_q".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
        PtxParam { name: "p_kv_stride".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
        PtxParam { name: "p_max_pages".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
        PtxParam { name: "p_num_pages".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
        PtxParam { name: "p_scale_log2e".into(), kind: PtxParamKind::Scalar(PtxType::F32) },
        PtxParam { name: "p_softcap".into(), kind: PtxParamKind::Scalar(PtxType::F32) },
    ]);
    param_roles.extend([
        FormalParamRole::DeviceRet(0),
        FormalParamRole::DeviceRet(1),
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarF32,
        FormalParamRole::ScalarF32,
    ]);
    scalar_rules.extend([
        ScalarParamRule::Any,
        ScalarParamRule::Any,
        ScalarParamRule::EqArgDim { arg: 0, dim: 0 },
        ScalarParamRule::EqArgDim { arg: 0, dim: 1 },
        if is_paged && spec.kv_head_major_pages {
            ScalarParamRule::EqArgDim { arg: 1, dim: 2 }
        } else {
            ScalarParamRule::EqArgDim { arg: 1, dim: 1 }
        },
        if is_paged {
            ScalarParamRule::EqArgDim { arg: pt_arg, dim: 1 }
        } else {
            ScalarParamRule::Fixed(0)
        },
        if is_paged && spec.kv_head_major_pages {
            ScalarParamRule::EqArgDim { arg: 1, dim: 1 }
        } else {
            ScalarParamRule::EqArgDim { arg: 1, dim: 0 }
        },
        ScalarParamRule::Any,
        ScalarParamRule::Any,
    ]);

    let formal_abi = FormalKernelAbi { param_roles,
    scalar_rules,
    arg_specs,
    ret_specs, scratch_specs: Vec::new(), allowed_aliases: Vec::new(), zeroed_ret_indices: Vec::new(), required_block: [threads, 1, 1],
    required_cluster: [1, 1, 1],
    grid_rules: [
        GridDimRule::CeilDivArgDim {
            arg: 0,
            dim: 0,
            div: 1,
            mul: req.num_kv_heads,
        },
        GridDimRule::Fixed(plan.kv_splits),
        GridDimRule::EqArgDim { arg: 0, dim: 1 },
    ],
    smem_bytes: plan.smem_bytes,
    subbyte_fp4: false,
    tma_expectations: Vec::new(),
    starts: Default::default(), ptx_blake3: [0u8; 32], };

    let legalize_req = IsaRequest {
        target_sm: spec.target_sm,
        mma_dtype: spec.io_dtype.to_mma_dtype(),
        tile_m: 16,
        tile_n: 8,
        tile_k: 16,
        stages: plan.stages,
        smem_bytes: plan.smem_bytes,
        tmem_columns: plan.tmem_columns,
        threads_per_block: threads,
        cluster_ctas: 1,
        allow_nonportable_cluster: false,
        uses_tma: false,
        uses_mma: false,
        uses_cta_group_2: false,
        uses_clc: false,
        uses_pdl: req.uses_pdl,
    };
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
    facts: NvidiaTargetFacts,
    is_direct: bool,
) -> Result<GeneratedKernel, EmitError<AttentionPlanError>> {
    let planned = plan_flash_decode_core(spec, facts, is_direct)?;
    let plan = planned.launch_plan;
    let kernel = build_vec_gqa_decode_kernel(spec, plan, planned.kernel_name, planned.params, is_direct);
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
    body: &mut Vec<String>,
    req: AttentionPlanRequest,
    plan: AttentionLaunchPlan,
    has_spans: bool,
) {
    let is_paged = plan.page_size > 0;
    let h_kv = req.num_kv_heads;
    let splits = plan.kv_splits;
    if req.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.push("ld.param.u64 %rd_q, [p_q];".into());
    body.push("cvta.to.global.u64 %rd_q, %rd_q;".into());
    body.push("ld.param.u64 %rd_k, [p_k];".into());
    body.push("cvta.to.global.u64 %rd_k, %rd_k;".into());
    body.push("ld.param.u64 %rd_v, [p_v];".into());
    body.push("cvta.to.global.u64 %rd_v, %rd_v;".into());
    if has_spans {
        body.push("ld.param.u64 %rd_sstart, [p_span_start];".into());
        body.push("cvta.to.global.u64 %rd_sstart, %rd_sstart;".into());
        body.push("ld.param.u64 %rd_send, [p_span_end];".into());
        body.push("cvta.to.global.u64 %rd_send, %rd_send;".into());
    }
    body.push("ld.param.u64 %rd_lens, [p_kv_lens];".into());
    body.push("cvta.to.global.u64 %rd_lens, %rd_lens;".into());
    if is_paged {
        body.push("ld.param.u64 %rd_pt, [p_page_table];".into());
        body.push("cvta.to.global.u64 %rd_pt, %rd_pt;".into());
    }
    if req.has_sinks {
        body.push("ld.param.u64 %rd_sinks, [p_sinks];".into());
        body.push("cvta.to.global.u64 %rd_sinks, %rd_sinks;".into());
    }
    body.push("ld.param.u64 %rd_po, [p_po];".into());
    body.push("cvta.to.global.u64 %rd_po, %rd_po;".into());
    body.push("ld.param.u64 %rd_plse, [p_plse];".into());
    body.push("cvta.to.global.u64 %rd_plse, %rd_plse;".into());
    body.push("ld.param.u32 %r_B, [p_batch];".into());
    body.push("ld.param.u32 %r_Sq, [p_seq_q];".into());
    body.push("ld.param.u32 %r_kv_str, [p_kv_stride];".into());
    body.push("ld.param.u32 %r_max_pg, [p_max_pages];".into());
    body.push("ld.param.u32 %r_num_pg, [p_num_pages];".into());
    body.push("ld.param.f32 %f_scale, [p_scale_log2e];".into());
    body.push("ld.param.f32 %f_cap, [p_softcap];".into());

    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("and.b32 %r_lane, %r_tid, 31;".into());
    body.push("shr.u32 %r_warp, %r_tid, 5;".into());
    body.push("mov.u32 %r_bkv, %ctaid.x;".into());
    body.push("mov.u32 %r_sp, %ctaid.y;".into());
    body.push("mov.u32 %r_qi, %ctaid.z;".into());
    body.push(format!("div.u32 %r_b, %r_bkv, {h_kv};"));
    body.push(format!("rem.u32 %r_hkv, %r_bkv, {h_kv};"));
    body.push("setp.ge.u32 %p_oob, %r_b, %r_B;".into());
    body.push("@%p_oob bra L_EXIT;".into());
    body.push("setp.ge.u32 %p_oob, %r_qi, %r_Sq;".into());
    body.push("@%p_oob bra L_EXIT;".into());
    if req.softcap {
        emit_softcap_prologue_f32(body, "%f_scale", "%f_cap", req.accurate);
    }

    // Clamp `kv_len = kv_lens[b]` to what the cache can hold: no negative S32, and at most `kv_stride`
    // rows or a whole row of the page table.
    body.push("mul.wide.u32 %rd_off, %r_b, 4;".into());
    body.push("add.u64 %rd_ptr, %rd_lens, %rd_off;".into());
    body.push("ld.global.u32 %r_kv_len, [%rd_ptr];".into());
    body.push("setp.ge.u32 %p_tmp, %r_kv_len, 0x80000000;".into());
    body.push("selp.u32 %r_kv_len, 0, %r_kv_len, %p_tmp;".into());
    if is_paged {
        body.push(format!("mul.lo.u32 %r_tmp, %r_max_pg, {};", plan.page_size));
        body.push("min.u32 %r_kv_len, %r_kv_len, %r_tmp;".into());
    } else {
        body.push("min.u32 %r_kv_len, %r_kv_len, %r_kv_str;".into());
    }
    body.push("mov.u32 %r_klo, 0;".into());
    body.push("mov.u32 %r_khi, %r_kv_len;".into());
    match req.mask {
        AttentionMask::Full => {}
        AttentionMask::Causal => {
            body.push("sub.u32 %r_tmp, %r_Sq, 1;".into());
            body.push("sub.u32 %r_tmp, %r_tmp, %r_qi;".into());
            body.push("setp.gt.u32 %p_tmp, %r_kv_len, %r_tmp;".into());
            body.push("sub.u32 %r_qpos, %r_kv_len, %r_tmp;".into());
            body.push("selp.u32 %r_khi, %r_qpos, 0, %p_tmp;".into());
        }
        AttentionMask::SlidingWindow { window_size } => {
            body.push("sub.u32 %r_tmp, %r_Sq, 1;".into());
            body.push("sub.u32 %r_tmp, %r_tmp, %r_qi;".into());
            body.push("setp.gt.u32 %p_tmp, %r_kv_len, %r_tmp;".into());
            body.push("sub.u32 %r_qpos, %r_kv_len, %r_tmp;".into());
            body.push("selp.u32 %r_khi, %r_qpos, 0, %p_tmp;".into());
            body.push(format!("setp.gt.u32 %p_tmp, %r_khi, {window_size};"));
            body.push(format!("sub.u32 %r_tmp, %r_khi, {window_size};"));
            body.push("selp.u32 %r_klo, %r_tmp, 0, %p_tmp;".into());
        }
    }
    if has_spans {
        emit_row(body, "%r_b", &[("%r_Sq", "%r_qi")]);
        emit_row_address(body, "%rd_ptr", "%rd_sstart", 4);
        body.push("ld.global.u32 %r_tmp, [%rd_ptr];".into());
        body.push("setp.ge.u32 %p_tmp, %r_tmp, 0x80000000;".into());
        body.push("selp.u32 %r_tmp, 0, %r_tmp, %p_tmp;".into());
        body.push("max.u32 %r_klo, %r_klo, %r_tmp;".into());
        emit_row_address(body, "%rd_ptr", "%rd_send", 4);
        body.push("ld.global.u32 %r_tmp, [%rd_ptr];".into());
        body.push("setp.ge.u32 %p_tmp, %r_tmp, 0x80000000;".into());
        body.push("selp.u32 %r_tmp, 0, %r_tmp, %p_tmp;".into());
        body.push("min.u32 %r_khi, %r_khi, %r_tmp;".into());
    }
    body.push("setp.gt.u32 %p_tmp, %r_khi, %r_klo;".into());
    body.push("sub.u32 %r_span, %r_khi, %r_klo;".into());
    body.push("selp.u32 %r_span, %r_span, 0, %p_tmp;".into());
    body.push(format!("add.u32 %r_sp_sz, %r_span, {};", splits - 1));
    body.push(format!("div.u32 %r_sp_sz, %r_sp_sz, {splits};"));
    body.push("mad.lo.u32 %r_kstart, %r_sp, %r_sp_sz, %r_klo;".into());
    body.push("add.u32 %r_kend, %r_kstart, %r_sp_sz;".into());
    body.push("min.u32 %r_kstart, %r_kstart, %r_khi;".into());
    body.push("min.u32 %r_kend, %r_kend, %r_khi;".into());
}

/// Puts a row's number in the 64-bit `%rd_row`, as a buffer may have more rows than 32 bits count: `first`, and for each
/// `(count, at)` then `count` times what is there and `at` more. Overwrites `%rd_count`.
/// Gates a merge's `sums` of the columns at `%rd_off` past the row's first (`%rd_gate_row`), each by `scale · act(gate)`
/// (`surface::emit_gate_act`), the gate in `io_dtype`.
fn emit_merge_gate(body: &mut Vec<String>, io_dtype: ReductionIoDType, gate: Gate, sums: &[&str]) {
    let column = |body: &mut Vec<String>, at: String| {
        match io_dtype {
            ReductionIoDType::F32 => body.push(format!("ld.global.f32 %f_gx, [{at}];")),
            ReductionIoDType::Bf16 => body.extend([
                format!("ld.global.b16 %h0, [{at}];"),
                "mov.b32 %r_gcv, {%h0, %h0};".into(),
                "shl.b32 %r_gcv, %r_gcv, 16;".into(),
                "mov.b32 %f_gx, %r_gcv;".into(),
            ]),
            ReductionIoDType::F16 => body.extend([format!("ld.global.b16 %h0, [{at}];"), "cvt.f32.f16 %f_gx, %h0;".into()]),
        }
        surface::emit_gate_act(body, gate.act, false);
        if f32::from_bits(gate.scale) != 1.0 {
            body.push(format!("mul.f32 %f_ga, %f_ga, 0f{:08X};", gate.scale));
        }
    };
    if gate.per_head {
        column(body, "%rd_gate_row".into());
        for sum in sums {
            body.push(format!("mul.f32 {sum}, {sum}, %f_ga;"));
        }
        return;
    }
    body.push("add.u64 %rd_gate_at, %rd_gate_row, %rd_off;".into());
    let elem = io_dtype.element_bytes();
    for (c, sum) in sums.iter().enumerate() {
        column(body, format!("%rd_gate_at + {}", c as u32 * elem));
        body.push(format!("mul.f32 {sum}, {sum}, %f_ga;"));
    }
}

fn emit_row(body: &mut Vec<String>, first: &str, within: &[(&str, &str)]) {
    body.push(format!("cvt.u64.u32 %rd_row, {first};"));
    for (count, at) in within {
        if count.starts_with('%') {
            body.push(format!("cvt.u64.u32 %rd_count, {count};"));
            body.push("mul.lo.u64 %rd_row, %rd_row, %rd_count;".into());
        } else {
            body.push(format!("mul.lo.u64 %rd_row, %rd_row, {count};"));
        }
        body.push(format!("cvt.u64.u32 %rd_count, {at};"));
        body.push("add.u64 %rd_row, %rd_row, %rd_count;".into());
    }
}

/// Puts the address of row `%rd_row` of the buffer at `base` in `dst`.
fn emit_row_address(body: &mut Vec<String>, dst: &str, base: &str, row_bytes: u64) {
    body.push(format!("mul.lo.u64 {dst}, %rd_row, {row_bytes};"));
    body.push(format!("add.u64 {dst}, {base}, {dst};"));
}

/// Vectorized `LDG.E.128` KV-once GQA-packed FlashDecoding kernel (`g_blk = plan.gqa_group_tile`
/// query heads staged once into SMEM, streaming each K/V token ONCE per `g_blk` heads).
///
/// When `K` and `V` are 16-byte aligned and each key needs at most 32 lanes (`D <= 256` in 16-bit,
/// `D <= 128` in FP32) with `g_blk * vec_elems <= 64`, keys are striped across `subwarps = threads / sub_lanes`
/// independent subwarps (P1-7): all 128 lanes stay active, dot products reduce via in-warp
/// `shfl.sync.bfly.b32` with ZERO CTA barriers inside the KV loop, `O` accumulates in registers, and
/// subwarps merge once after `L_KV_DONE` through the existing SMEM budget.
fn build_vec_gqa_decode_kernel(
    spec: FlashDecodeSpec,
    plan: AttentionLaunchPlan,
    kernel_name: String,
    params: Vec<PtxParam>,
    is_direct: bool,
) -> PtxKernel {
    let req = spec.req;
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
    let ex2 = if req.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };
    let vec_k = (dqk * elem_bytes).is_multiple_of(16);
    let vec_v = (dv * elem_bytes).is_multiple_of(16);
    let vec_elems = 16 / elem_bytes; // 8 for BF16/F16, 4 for F32
    let n_vec_k = dqk / vec_elems;
    let n_vec_v = dv / vec_elems;
    let min_sub_lanes = (threads / 16).max(1);
    let sub_lanes = n_vec_k.max(n_vec_v).max(min_sub_lanes).next_power_of_two();
    let striped = vec_k
        && vec_v
        && sub_lanes <= 32
        && threads.is_multiple_of(sub_lanes)
        && threads / sub_lanes >= 2
        && g_blk * vec_elems <= 64;
    let subwarps = if striped { threads / sub_lanes } else { 1 };
    let q_smem_off: u32 = 128;
    let q_head_stride_bytes: u32 = dqk * 4;
    let o_smem_off: u32 = q_smem_off + g_blk * q_head_stride_bytes;
    let o_head_stride_bytes: u32 = dv * 4;

    let mut body = Vec::with_capacity(480);
    body.push(
        "// Stage 4 KV-once LDG.E.128 GQA-packed FlashDecoding (contiguous & paged KV)".into(),
    );
    emit_decode_common_prologue(&mut body, req, plan, spec.has_spans);

    body.push("mov.u64 %rd_smem, smem_dec;".into());
    body.push("cvt.u32.u64 %r_smem_base, %rd_smem;".into());
    body.push(format!("add.u32 %r_q_base, %r_smem_base, {q_smem_off};"));
    body.push(format!("add.u32 %r_o_base, %r_smem_base, {o_smem_off};"));
    if striped {
        let sub_shift = sub_lanes.trailing_zeros();
        let sub_mask = sub_lanes - 1;
        body.extend([
            format!("shr.u32 %r_sub, %r_tid, {sub_shift};"),
            format!("and.b32 %r_slane, %r_tid, {sub_mask};"),
            format!("setp.lt.u32 %p_kok, %r_slane, {n_vec_k};"),
            format!("setp.lt.u32 %p_vok, %r_slane, {n_vec_v};"),
            "setp.eq.u32 %p_sl0, %r_slane, 0;".into(),
            // Round loop end up to a multiple of `subwarps` so all 32 lanes of every warp stay converged
            // across `shfl.sync.bfly.b32` even when tail subwarps have `%r_k >= %r_kend`.
            "sub.u32 %r_tmp, %r_kend, %r_kstart;".into(),
            format!("add.u32 %r_tmp, %r_tmp, {};", subwarps - 1),
            format!("div.u32 %r_tmp, %r_tmp, {subwarps};"),
            format!("mad.lo.u32 %r_kloop_end, %r_tmp, {subwarps}, %r_kstart;"),
        ]);
    }

    // Outer loop over GQA head groups of size `g_blk` (1 iteration when `gqa <= g_blk`).
    body.push("mov.u32 %r_gbase, 0;".into());
    body.push("L_GQA_GRP:".into());
    body.push(format!("setp.ge.u32 %p_gdone, %r_gbase, {gqa};"));
    body.push("@%p_gdone bra L_EXIT;".into());
    body.push(format!("sub.u32 %r_gcur, {gqa}, %r_gbase;"));
    body.push(format!("min.u32 %r_gcur, %r_gcur, {g_blk};"));

    // 1. Stage Q[g = 0..gcur, 0..dqk] into SMEM ONCE, zero O[0..gcur, 0..dv], init `(m_g, l_g)`.
    for g in 0..g_blk {
        body.push(format!("setp.lt.u32 %p_gok, {g}, %r_gcur;"));
        body.push(format!("@!%p_gok bra L_INIT_SKIP_{g};"));
        body.push(format!("add.u32 %r_gi, %r_gbase, {g};"));
        body.push(format!("mad.lo.u32 %r_hq, %r_hkv, {gqa}, %r_gi;"));
        emit_row(&mut body, "%r_b", &[("%r_Sq", "%r_qi"), (&h_q.to_string(), "%r_hq")]);
        emit_row_address(&mut body, "%rd_qrow", "%rd_q", u64::from(dqk * elem_bytes));
        let q_goff = g * q_head_stride_bytes;
        let o_goff = g * o_head_stride_bytes;
        if vec_k {
            let n_vec = dqk / vec_elems;
            body.push("mov.u32 %r_d, %r_tid;".into());
            body.push(format!("L_LQ_{g}:"));
            body.push(format!("setp.ge.u32 %p_ddone, %r_d, {n_vec};"));
            body.push(format!("@%p_ddone bra L_LQE_{g};"));
            body.push("shl.b32 %r_soff, %r_d, 4;".into());
            body.push("cvt.u64.u32 %rd_off, %r_soff;".into());
            body.push("add.u64 %rd_ptr, %rd_qrow, %rd_off;".into());
            body.push("ld.global.v4.b32 {%r_v0, %r_v1, %r_v2, %r_v3}, [%rd_ptr];".into());
            emit_unpack_ldg128_to_f32(&mut body, spec.io_dtype);
            body.push(format!("mul.lo.u32 %r_soff, %r_d, {};", vec_elems * 4));
            body.push(format!("add.u32 %r_saddr, %r_q_base, {q_goff};"));
            body.push("add.u32 %r_saddr, %r_saddr, %r_soff;".into());
            for u in 0..vec_elems {
                let uoff = u * 4;
                body.push(format!("st.shared.f32 [%r_saddr + {uoff}], %f_u{u};"));
            }
            body.push(format!("add.u32 %r_d, %r_d, {threads};"));
            body.push(format!("bra L_LQ_{g};"));
            body.push(format!("L_LQE_{g}:"));
        } else {
            body.push("mov.u32 %r_d, %r_tid;".into());
            body.push(format!("L_LQ_{g}:"));
            body.push(format!("setp.ge.u32 %p_ddone, %r_d, {dqk};"));
            body.push(format!("@%p_ddone bra L_LQE_{g};"));
            body.push(format!("mul.wide.u32 %rd_off, %r_d, {elem_bytes};"));
            body.push("add.u64 %rd_ptr, %rd_qrow, %rd_off;".into());
            emit_scalar_load_to_f32(&mut body, "%f_v", "%rd_ptr", spec.io_dtype);
            body.push("shl.b32 %r_soff, %r_d, 2;".into());
            body.push(format!("add.u32 %r_saddr, %r_q_base, {q_goff};"));
            body.push("add.u32 %r_saddr, %r_saddr, %r_soff;".into());
            body.push("st.shared.f32 [%r_saddr], %f_v;".into());
            body.push(format!("add.u32 %r_d, %r_d, {threads};"));
            body.push(format!("bra L_LQ_{g};"));
            body.push(format!("L_LQE_{g}:"));
        }
        if striped {
            for u in 0..vec_elems {
                body.push(format!("mov.f32 %f_ro{}, 0f00000000;", g * vec_elems + u));
            }
        } else {
            body.push("mov.u32 %r_d, %r_tid;".into());
            body.push(format!("L_ZO_{g}:"));
            body.push(format!("setp.ge.u32 %p_ddone, %r_d, {dv};"));
            body.push(format!("@%p_ddone bra L_ZOE_{g};"));
            body.push("shl.b32 %r_soff, %r_d, 2;".into());
            body.push(format!("add.u32 %r_saddr, %r_o_base, {o_goff};"));
            body.push("add.u32 %r_saddr, %r_saddr, %r_soff;".into());
            body.push("st.shared.f32 [%r_saddr], 0f00000000;".into());
            body.push(format!("add.u32 %r_d, %r_d, {threads};"));
            body.push(format!("bra L_ZO_{g};"));
            body.push(format!("L_ZOE_{g}:"));
        }

        body.push(format!("mov.f32 %f_m{g}, 0fff800000;"));
        body.push(format!("mov.f32 %f_l{g}, 0f00000000;"));
        if req.has_sinks {
            body.push("setp.eq.u32 %p_sp0, %r_sp, 0;".into());
            if striped {
                // Only subwarp 0 counts the sink so it enters the final subwarp combine exactly once.
                body.push("setp.eq.u32 %p_tmp, %r_sub, 0;".into());
                body.push("and.pred %p_sp0, %p_sp0, %p_tmp;".into());
            }
            body.push(format!("@!%p_sp0 bra L_ASINK_{g};"));
            body.push("mul.wide.u32 %rd_off, %r_hq, 4;".into());
            body.push("add.u64 %rd_ptr, %rd_sinks, %rd_off;".into());
            body.push(format!("ld.global.f32 %f_m{g}, [%rd_ptr];"));
            body.push(format!("mul.f32 %f_m{g}, %f_m{g}, 0f3fb8aa3b;"));
            body.push(format!("mov.f32 %f_l{g}, 0f3f800000;"));
            body.push(format!("L_ASINK_{g}:"));
        }
        body.push(format!("L_INIT_SKIP_{g}:"));
    }
    body.push("bar.sync 0;".into());

    if striped {
        // 2. Subwarp key-striped KV loop: `subwarps` keys in flight simultaneously, ZERO CTA barriers inside loop!
        body.extend([
            "add.u32 %r_k, %r_kstart, %r_sub;".into(),
            "L_KV_LOOP:".into(),
            "setp.ge.u32 %p_kdone, %r_k, %r_kloop_end;".into(),
            "@%p_kdone bra L_KV_DONE;".into(),
            "setp.lt.u32 %p_kval, %r_k, %r_kend;".into(),
        ]);
        if is_paged {
            let pg = plan.page_size;
            body.extend([
                format!("div.u32 %r_pidx, %r_k, {pg};"),
                format!("rem.u32 %r_poff, %r_k, {pg};"),
                "setp.lt.u32 %p_tmp, %r_pidx, %r_max_pg;".into(),
                "and.pred %p_kval, %p_kval, %p_tmp;".into(),
                "mov.u32 %r_phys_pg, 0;".into(),
            ]);
            emit_row(&mut body, "%r_b", &[("%r_max_pg", "%r_pidx")]);
            emit_row_address(&mut body, "%rd_ptr", "%rd_pt", 4);
            body.extend([
                "@%p_kval ld.global.u32 %r_phys_pg, [%rd_ptr];".into(),
                "setp.lt.u32 %p_tmp, %r_phys_pg, 0x80000000;".into(),
                "and.pred %p_kval, %p_kval, %p_tmp;".into(),
                "setp.lt.u32 %p_tmp, %r_phys_pg, %r_num_pg;".into(),
                "and.pred %p_kval, %p_kval, %p_tmp;".into(),
            ]);
            let page = pg.to_string();
            if spec.kv_head_major_pages {
                emit_row(&mut body, "%r_hkv", &[("%r_num_pg", "%r_phys_pg"), (&page, "%r_poff")]);
            } else {
                emit_row(&mut body, "%r_phys_pg", &[(&page, "%r_poff"), (&h_kv.to_string(), "%r_hkv")]);
            }
        } else {
            emit_row(&mut body, "%r_b", &[("%r_kv_str", "%r_k"), (&h_kv.to_string(), "%r_hkv")]);
        }
        emit_row_address(&mut body, "%rd_krow", "%rd_k", u64::from(dqk * elem_bytes));
        emit_row_address(&mut body, "%rd_vrow", "%rd_v", u64::from(dv * elem_bytes));

        // 2a. Load K[k] ONCE via LDG.E.128 across `n_vec_k` active lanes and dot against all `g_blk` Q heads.
        body.extend([
            "and.pred %p_tmp, %p_kval, %p_kok;".into(),
            "mov.b32 %r_v0, 0;".into(),
            "mov.b32 %r_v1, 0;".into(),
            "mov.b32 %r_v2, 0;".into(),
            "mov.b32 %r_v3, 0;".into(),
            "shl.b32 %r_soff, %r_slane, 4;".into(),
            "cvt.u64.u32 %rd_off, %r_soff;".into(),
            "add.u64 %rd_ptr, %rd_krow, %rd_off;".into(),
            "@%p_tmp ld.global.v4.b32 {%r_v0, %r_v1, %r_v2, %r_v3}, [%rd_ptr];".into(),
        ]);
        emit_unpack_ldg128_to_f32(&mut body, spec.io_dtype);
        body.push(format!("mul.lo.u32 %r_soff, %r_slane, {};", vec_elems * 4));
        for g in 0..g_blk {
            let q_goff = g * q_head_stride_bytes;
            body.push(format!("mov.f32 %f_dot{g}, 0f00000000;"));
            body.push(format!("setp.lt.u32 %p_gok, {g}, %r_gcur;"));
            body.push("and.pred %p_tmp, %p_kval, %p_kok;".into());
            body.push("and.pred %p_tmp, %p_tmp, %p_gok;".into());
            body.push(format!("@!%p_tmp bra L_DK_SKIP_{g};"));
            body.push(format!("add.u32 %r_saddr, %r_q_base, {q_goff};"));
            body.push("add.u32 %r_saddr, %r_saddr, %r_soff;".into());
            for u in 0..vec_elems {
                let uoff = u * 4;
                body.push(format!("ld.shared.f32 %f_qv, [%r_saddr + {uoff}];"));
                body.push(format!("fma.rn.f32 %f_dot{g}, %f_qv, %f_u{u}, %f_dot{g};"));
            }
            body.push(format!("L_DK_SKIP_{g}:"));
        }

        // 2b. In-warp subwarp butterfly reduction + online softmax `(alpha_g, p_g)` — ZERO CTA barriers!
        for g in 0..g_blk {
            body.push(format!("mov.f32 %f_score, %f_dot{g};"));
            let mut stride = sub_lanes / 2;
            while stride >= 1 {
                body.extend([
                    "mov.b32 %b_shfl_in, %f_score;".into(),
                    format!("shfl.sync.bfly.b32 %b_shfl_out, %b_shfl_in, {stride}, 31, 0xffffffff;"),
                    "mov.b32 %f_shfl, %b_shfl_out;".into(),
                    "add.f32 %f_score, %f_score, %f_shfl;".into(),
                ]);
                stride /= 2;
            }
            if req.softcap {
                emit_softcap_tanh_f32(&mut body, "%f_score", None, req.accurate);
            } else {
                body.push("mul.f32 %f_score, %f_score, %f_scale;".into());
            }
            body.extend([
                format!("max.f32 %f_mnew, %f_m{g}, %f_score;"),
                format!("sub.f32 %f_tmp, %f_m{g}, %f_mnew;"),
                format!("{ex2} %f_al{g}, %f_tmp;"),
                "sub.f32 %f_tmp, %f_score, %f_mnew;".into(),
                format!("{ex2} %f_p{g}, %f_tmp;"),
                format!("selp.f32 %f_al{g}, %f_al{g}, 0f3f800000, %p_kval;"),
                format!("selp.f32 %f_p{g}, %f_p{g}, 0f00000000, %p_kval;"),
                format!("fma.rn.f32 %f_l{g}, %f_l{g}, %f_al{g}, %f_p{g};"),
                format!("selp.f32 %f_m{g}, %f_mnew, %f_m{g}, %p_kval;"),
            ]);
        }

        // 2c. Load V[k] ONCE via LDG.E.128 and update register-resident `%f_ro` directly (ZERO SMEM O traffic!).
        body.extend([
            "and.pred %p_tmp, %p_kval, %p_vok;".into(),
            "mov.b32 %r_v0, 0;".into(),
            "mov.b32 %r_v1, 0;".into(),
            "mov.b32 %r_v2, 0;".into(),
            "mov.b32 %r_v3, 0;".into(),
            "shl.b32 %r_soff, %r_slane, 4;".into(),
            "cvt.u64.u32 %rd_off, %r_soff;".into(),
            "add.u64 %rd_ptr, %rd_vrow, %rd_off;".into(),
            "@%p_tmp ld.global.v4.b32 {%r_v0, %r_v1, %r_v2, %r_v3}, [%rd_ptr];".into(),
        ]);
        emit_unpack_ldg128_to_f32(&mut body, spec.io_dtype);
        for g in 0..g_blk {
            for u in 0..vec_elems {
                let ro = format!("%f_ro{}", g * vec_elems + u);
                body.push(format!("mul.f32 {ro}, {ro}, %f_al{g};"));
                body.push(format!("fma.rn.f32 {ro}, %f_p{g}, %f_u{u}, {ro};"));
            }
        }
        body.extend([
            format!("add.u32 %r_k, %r_k, {subwarps};"),
            "bra L_KV_LOOP;".into(),
            "L_KV_DONE:".into(),
        ]);

        // 2d. Merge the `subwarps` partial `(m_g, l_g, %f_ro)` accumulators once per head via the existing SMEM budget.
        for g in 0..g_blk {
            let o_goff = g * o_head_stride_bytes;
            body.extend([
                format!("setp.lt.u32 %p_gok, {g}, %r_gcur;"),
                format!("@!%p_gok bra L_MRG_SKIP_{g};"),
                "shl.b32 %r_soff, %r_sub, 3;".into(),
                "add.u32 %r_saddr, %r_smem_base, %r_soff;".into(),
                format!("@%p_sl0 st.shared.f32 [%r_saddr], %f_m{g};"),
                format!("@%p_sl0 st.shared.f32 [%r_saddr + 4], %f_l{g};"),
                "bar.sync 0;".into(),
                "mov.f32 %f_mnew, 0fff800000;".into(),
            ]);
            for s in 0..subwarps {
                body.extend([
                    format!("ld.shared.f32 %f_tmp, [%r_smem_base + {}];", s * 8),
                    "max.f32 %f_mnew, %f_mnew, %f_tmp;".into(),
                ]);
            }
            body.push("mov.f32 %f_den, 0f00000000;".into());
            for s in 0..subwarps {
                body.extend([
                    format!("ld.shared.f32 %f_tmp, [%r_smem_base + {}];", s * 8),
                    format!("ld.shared.f32 %f_ov, [%r_smem_base + {}];", s * 8 + 4),
                    "setp.gt.f32 %p_pos, %f_ov, 0f00000000;".into(),
                    "sub.f32 %f_tmp, %f_tmp, %f_mnew;".into(),
                    "selp.f32 %f_tmp, %f_tmp, 0fff800000, %p_pos;".into(),
                    format!("{ex2} %f_tmp, %f_tmp;"),
                    "selp.f32 %f_tmp, %f_tmp, 0f00000000, %p_pos;".into(),
                    "fma.rn.f32 %f_den, %f_ov, %f_tmp, %f_den;".into(),
                ]);
            }
            body.extend([
                format!("setp.gt.f32 %p_pos, %f_l{g}, 0f00000000;"),
                format!("sub.f32 %f_tmp, %f_m{g}, %f_mnew;"),
                "selp.f32 %f_tmp, %f_tmp, 0fff800000, %p_pos;".into(),
                format!("{ex2} %f_tmp, %f_tmp;"),
                "selp.f32 %f_tmp, %f_tmp, 0f00000000, %p_pos;".into(),
                format!("mov.f32 %f_m{g}, %f_mnew;"),
                format!("mov.f32 %f_l{g}, %f_den;"),
            ]);
            for u in 0..vec_elems {
                let ro = format!("%f_ro{}", g * vec_elems + u);
                body.push(format!("mul.f32 {ro}, {ro}, %f_tmp;"));
            }
            body.extend([
                format!("mul.lo.u32 %r_soff, %r_slane, {};", vec_elems * 4),
                format!("add.u32 %r_saddr, %r_o_base, {o_goff};"),
                "add.u32 %r_saddr, %r_saddr, %r_soff;".into(),
            ]);
            for s in 0..subwarps {
                body.extend([
                    format!("setp.eq.u32 %p_tmp, %r_sub, {s};"),
                    "and.pred %p_tmp, %p_tmp, %p_vok;".into(),
                    format!("@!%p_tmp bra L_MRGO_{g}_{s};"),
                ]);
                for u in 0..vec_elems {
                    let uoff = u * 4;
                    let ro = format!("%f_ro{}", g * vec_elems + u);
                    if s == 0 {
                        body.push(format!("st.shared.f32 [%r_saddr + {uoff}], {ro};"));
                    } else {
                        body.extend([
                            format!("ld.shared.f32 %f_ov, [%r_saddr + {uoff}];"),
                            format!("add.f32 %f_ov, %f_ov, {ro};"),
                            format!("st.shared.f32 [%r_saddr + {uoff}], %f_ov;"),
                        ]);
                    }
                }
                body.extend([format!("L_MRGO_{g}_{s}:"), "bar.sync 0;".into()]);
            }
            body.push(format!("L_MRG_SKIP_{g}:"));
        }
    } else {
    // 2. SINGLE KV loop over `[kstart, kend)` reading K and V ONCE for all `g_cur` query heads!
    body.push("mov.u32 %r_k, %r_kstart;".into());
    body.push("L_KV_LOOP:".into());
    body.push("setp.ge.u32 %p_kdone, %r_k, %r_kend;".into());
    body.push("@%p_kdone bra L_KV_DONE;".into());

    if is_paged {
        let pg = plan.page_size;
        body.push(format!("div.u32 %r_pidx, %r_k, {pg};"));
        body.push(format!("rem.u32 %r_poff, %r_k, {pg};"));
        body.push("setp.ge.u32 %p_tmp, %r_pidx, %r_max_pg;".into());
        body.push("@%p_tmp bra L_KV_DONE;".into());
        emit_row(&mut body, "%r_b", &[("%r_max_pg", "%r_pidx")]);
        emit_row_address(&mut body, "%rd_ptr", "%rd_pt", 4);
        body.push("ld.global.u32 %r_phys_pg, [%rd_ptr];".into());
        body.push("setp.ge.u32 %p_tmp, %r_phys_pg, 0x80000000;".into());
        body.push("@%p_tmp bra L_KV_NEXT;".into());
        body.push("setp.ge.u32 %p_tmp, %r_phys_pg, %r_num_pg;".into());
        body.push("@%p_tmp bra L_KV_NEXT;".into());
        let page = pg.to_string();
        if spec.kv_head_major_pages {
            emit_row(&mut body, "%r_hkv", &[("%r_num_pg", "%r_phys_pg"), (&page, "%r_poff")]);
        } else {
            emit_row(&mut body, "%r_phys_pg", &[(&page, "%r_poff"), (&h_kv.to_string(), "%r_hkv")]);
        }
    } else {
        emit_row(&mut body, "%r_b", &[("%r_kv_str", "%r_k"), (&h_kv.to_string(), "%r_hkv")]);
    }
    emit_row_address(&mut body, "%rd_krow", "%rd_k", u64::from(dqk * elem_bytes));
    emit_row_address(&mut body, "%rd_vrow", "%rd_v", u64::from(dv * elem_bytes));

    // 2a. Read K[k, 0..dqk] ONCE via LDG.E.128 (or scalar) and dot against all `g_blk` Q rows!
    for g in 0..g_blk {
        body.push(format!("mov.f32 %f_dot{g}, 0f00000000;"));
    }
    if vec_k {
        let n_vec = dqk / vec_elems;
        body.push("mov.u32 %r_d, %r_tid;".into());
        body.push("L_DOT:".into());
        body.push(format!("setp.ge.u32 %p_ddone, %r_d, {n_vec};"));
        body.push("@%p_ddone bra L_DOTE;".into());
        body.push("shl.b32 %r_soff, %r_d, 4;".into());
        body.push("cvt.u64.u32 %rd_off, %r_soff;".into());
        body.push("add.u64 %rd_ptr, %rd_krow, %rd_off;".into());
        body.push("ld.global.v4.b32 {%r_v0, %r_v1, %r_v2, %r_v3}, [%rd_ptr];".into());
        emit_unpack_ldg128_to_f32(&mut body, spec.io_dtype);
        body.push(format!("mul.lo.u32 %r_soff, %r_d, {};", vec_elems * 4));
        for g in 0..g_blk {
            let q_goff = g * q_head_stride_bytes;
            body.push(format!("setp.lt.u32 %p_gok, {g}, %r_gcur;"));
            body.push(format!("@!%p_gok bra L_DK_SKIP_{g};"));
            body.push(format!("add.u32 %r_saddr, %r_q_base, {q_goff};"));
            body.push("add.u32 %r_saddr, %r_saddr, %r_soff;".into());
            for u in 0..vec_elems {
                let uoff = u * 4;
                body.push(format!("ld.shared.f32 %f_qv, [%r_saddr + {uoff}];"));
                body.push(format!("fma.rn.f32 %f_dot{g}, %f_qv, %f_u{u}, %f_dot{g};"));
            }
            body.push(format!("L_DK_SKIP_{g}:"));
        }
        body.push(format!("add.u32 %r_d, %r_d, {threads};"));
        body.push("bra L_DOT;".into());
        body.push("L_DOTE:".into());
    } else {
        body.push("mov.u32 %r_d, %r_tid;".into());
        body.push("L_DOT:".into());
        body.push(format!("setp.ge.u32 %p_ddone, %r_d, {dqk};"));
        body.push("@%p_ddone bra L_DOTE;".into());
        body.push(format!("mul.wide.u32 %rd_off, %r_d, {elem_bytes};"));
        body.push("add.u64 %rd_ptr, %rd_krow, %rd_off;".into());
        emit_scalar_load_to_f32(&mut body, "%f_kv", "%rd_ptr", spec.io_dtype);
        body.push("shl.b32 %r_soff, %r_d, 2;".into());
        for g in 0..g_blk {
            let q_goff = g * q_head_stride_bytes;
            body.push(format!("setp.lt.u32 %p_gok, {g}, %r_gcur;"));
            body.push(format!("@!%p_gok bra L_DK_SKIP_{g};"));
            body.push(format!("add.u32 %r_saddr, %r_q_base, {q_goff};"));
            body.push("add.u32 %r_saddr, %r_saddr, %r_soff;".into());
            body.push("ld.shared.f32 %f_qv, [%r_saddr];".into());
            body.push(format!("fma.rn.f32 %f_dot{g}, %f_qv, %f_kv, %f_dot{g};"));
            body.push(format!("L_DK_SKIP_{g}:"));
        }
        body.push(format!("add.u32 %r_d, %r_d, {threads};"));
        body.push("bra L_DOT;".into());
        body.push("L_DOTE:".into());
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
            body.push("mul.f32 %f_score, %f_score, %f_scale;".into());
        }
        body.push(format!("max.f32 %f_mnew, %f_m{g}, %f_score;"));
        body.push(format!("sub.f32 %f_tmp, %f_m{g}, %f_mnew;"));
        body.push(format!("{ex2} %f_al{g}, %f_tmp;"));
        body.push("sub.f32 %f_tmp, %f_score, %f_mnew;".into());
        body.push(format!("{ex2} %f_p{g}, %f_tmp;"));
        body.push(format!("fma.rn.f32 %f_l{g}, %f_l{g}, %f_al{g}, %f_p{g};"));
        body.push(format!("mov.f32 %f_m{g}, %f_mnew;"));
    }

    // 2c. Read V[k, 0..dv] ONCE via LDG.E.128 (or scalar) and update all `g_blk` O rows!
    if vec_v {
        let n_vec = dv / vec_elems;
        body.push("mov.u32 %r_d, %r_tid;".into());
        body.push("L_ACC_V:".into());
        body.push(format!("setp.ge.u32 %p_ddone, %r_d, {n_vec};"));
        body.push("@%p_ddone bra L_ACC_VE;".into());
        body.push("shl.b32 %r_soff, %r_d, 4;".into());
        body.push("cvt.u64.u32 %rd_off, %r_soff;".into());
        body.push("add.u64 %rd_ptr, %rd_vrow, %rd_off;".into());
        body.push("ld.global.v4.b32 {%r_v0, %r_v1, %r_v2, %r_v3}, [%rd_ptr];".into());
        emit_unpack_ldg128_to_f32(&mut body, spec.io_dtype);
        body.push(format!("mul.lo.u32 %r_soff, %r_d, {};", vec_elems * 4));
        for g in 0..g_blk {
            let o_goff = g * o_head_stride_bytes;
            body.push(format!("setp.lt.u32 %p_gok, {g}, %r_gcur;"));
            body.push(format!("@!%p_gok bra L_DV_SKIP_{g};"));
            body.push(format!("add.u32 %r_saddr, %r_o_base, {o_goff};"));
            body.push("add.u32 %r_saddr, %r_saddr, %r_soff;".into());
            for u in 0..vec_elems {
                let uoff = u * 4;
                body.push(format!("ld.shared.f32 %f_ov, [%r_saddr + {uoff}];"));
                body.push(format!("mul.f32 %f_ov, %f_ov, %f_al{g};"));
                body.push(format!("fma.rn.f32 %f_ov, %f_p{g}, %f_u{u}, %f_ov;"));
                body.push(format!("st.shared.f32 [%r_saddr + {uoff}], %f_ov;"));
            }
            body.push(format!("L_DV_SKIP_{g}:"));
        }
        body.push(format!("add.u32 %r_d, %r_d, {threads};"));
        body.push("bra L_ACC_V;".into());
        body.push("L_ACC_VE:".into());
    } else {
        body.push("mov.u32 %r_d, %r_tid;".into());
        body.push("L_ACC_V:".into());
        body.push(format!("setp.ge.u32 %p_ddone, %r_d, {dv};"));
        body.push("@%p_ddone bra L_ACC_VE;".into());
        body.push(format!("mul.wide.u32 %rd_off, %r_d, {elem_bytes};"));
        body.push("add.u64 %rd_ptr, %rd_vrow, %rd_off;".into());
        emit_scalar_load_to_f32(&mut body, "%f_vv", "%rd_ptr", spec.io_dtype);
        body.push("shl.b32 %r_soff, %r_d, 2;".into());
        for g in 0..g_blk {
            let o_goff = g * o_head_stride_bytes;
            body.push(format!("setp.lt.u32 %p_gok, {g}, %r_gcur;"));
            body.push(format!("@!%p_gok bra L_DV_SKIP_{g};"));
            body.push(format!("add.u32 %r_saddr, %r_o_base, {o_goff};"));
            body.push("add.u32 %r_saddr, %r_saddr, %r_soff;".into());
            body.push("ld.shared.f32 %f_ov, [%r_saddr];".into());
            body.push(format!("mul.f32 %f_ov, %f_ov, %f_al{g};"));
            body.push(format!("fma.rn.f32 %f_ov, %f_p{g}, %f_vv, %f_ov;"));
            body.push("st.shared.f32 [%r_saddr], %f_ov;".into());
            body.push(format!("L_DV_SKIP_{g}:"));
        }
        body.push(format!("add.u32 %r_d, %r_d, {threads};"));
        body.push("bra L_ACC_V;".into());
        body.push("L_ACC_VE:".into());
    }
    body.push("bar.sync 0;".into());
    body.push("L_KV_NEXT:".into());
    body.push("add.u32 %r_k, %r_k, 1;".into());
    body.push("bra L_KV_LOOP;".into());

    // 3. Normalize & store each of the `g_cur` heads (FP32 partial OR fused direct narrow out).
    body.push("L_KV_DONE:".into());
    }
    for g in 0..g_blk {
        let o_goff = g * o_head_stride_bytes;
        body.push(format!("setp.lt.u32 %p_gok, {g}, %r_gcur;"));
        body.push(format!("@!%p_gok bra L_ST_SKIP_{g};"));
        body.push(format!("add.u32 %r_gi, %r_gbase, {g};"));
        body.push(format!("mad.lo.u32 %r_hq, %r_hkv, {gqa}, %r_gi;"));
        body.push(format!("setp.gt.f32 %p_pos, %f_l{g}, 0f00000000;"));
        body.push(format!("selp.f32 %f_den, %f_l{g}, 0f3f800000, %p_pos;"));
        if req.accurate {
            body.push("div.rn.f32 %f_invl, 0f3f800000, %f_den;".into());
        } else {
            body.push("rcp.approx.ftz.f32 %f_invl, %f_den;".into());
        }
        body.push("selp.f32 %f_invl, %f_invl, 0f00000000, %p_pos;".into());
        body.push("lg2.approx.f32 %f_tmp, %f_den;".into());
        body.push(format!("add.f32 %f_lse, %f_m{g}, %f_tmp;"));
        body.push("selp.f32 %f_lse, %f_lse, 0fff800000, %p_pos;".into());

        body.push(format!("mad.lo.u32 %r_bh, %r_b, {h_q}, %r_hq;"));
        if is_direct {
            emit_row(&mut body, "%r_bh", &[("%r_Sq", "%r_qi")]);
            body.push("setp.eq.u32 %p_t0, %r_tid, 0;".into());
            body.push(format!("@!%p_t0 bra L_SLSE_{g};"));
            emit_row_address(&mut body, "%rd_ptr", "%rd_plse", 4);
            body.push("st.global.f32 [%rd_ptr], %f_lse;".into());
            body.push(format!("L_SLSE_{g}:"));
            emit_row(&mut body, "%r_b", &[("%r_Sq", "%r_qi"), (&h_q.to_string(), "%r_hq")]);
            emit_row_address(&mut body, "%rd_orow", "%rd_po", u64::from(dv * elem_bytes));
            body.push("mov.u32 %r_d, %r_tid;".into());
            body.push(format!("L_STO_{g}:"));
            body.push(format!("setp.ge.u32 %p_ddone, %r_d, {dv};"));
            body.push(format!("@%p_ddone bra L_ST_SKIP_{g};"));
            body.push("shl.b32 %r_soff, %r_d, 2;".into());
            body.push(format!("add.u32 %r_saddr, %r_o_base, {o_goff};"));
            body.push("add.u32 %r_saddr, %r_saddr, %r_soff;".into());
            body.push("ld.shared.f32 %f_ov, [%r_saddr];".into());
            body.push("mul.f32 %f_ov, %f_ov, %f_invl;".into());
            body.push(format!("mul.wide.u32 %rd_off, %r_d, {elem_bytes};"));
            body.push("add.u64 %rd_ptr, %rd_orow, %rd_off;".into());
            emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_ov", spec.io_dtype);
            body.push(format!("add.u32 %r_d, %r_d, {threads};"));
            body.push(format!("bra L_STO_{g};"));
        } else {
            emit_row(&mut body, "%r_bh", &[("%r_Sq", "%r_qi"), (&splits.to_string(), "%r_sp")]);
            body.push("setp.eq.u32 %p_t0, %r_tid, 0;".into());
            body.push(format!("@!%p_t0 bra L_SLSE_{g};"));
            emit_row_address(&mut body, "%rd_ptr", "%rd_plse", 4);
            body.push("st.global.f32 [%rd_ptr], %f_lse;".into());
            body.push(format!("L_SLSE_{g}:"));
            emit_row_address(&mut body, "%rd_orow", "%rd_po", u64::from(dv * 4));
            body.push("mov.u32 %r_d, %r_tid;".into());
            body.push(format!("L_STO_{g}:"));
            body.push(format!("setp.ge.u32 %p_ddone, %r_d, {dv};"));
            body.push(format!("@%p_ddone bra L_ST_SKIP_{g};"));
            body.push("shl.b32 %r_soff, %r_d, 2;".into());
            body.push(format!("add.u32 %r_saddr, %r_o_base, {o_goff};"));
            body.push("add.u32 %r_saddr, %r_saddr, %r_soff;".into());
            body.push("ld.shared.f32 %f_ov, [%r_saddr];".into());
            body.push("mul.f32 %f_ov, %f_ov, %f_invl;".into());
            body.push("mul.wide.u32 %rd_off, %r_d, 4;".into());
            body.push("add.u64 %rd_ptr, %rd_orow, %rd_off;".into());
            body.push("st.global.f32 [%rd_ptr], %f_ov;".into());
            body.push(format!("add.u32 %r_d, %r_d, {threads};"));
            body.push(format!("bra L_STO_{g};"));
        }
        body.push(format!("L_ST_SKIP_{g}:"));
    }
    body.push("bar.sync 0;".into());
    body.push(format!("add.u32 %r_gbase, %r_gbase, {g_blk};"));
    body.push("bra L_GQA_GRP;".into());

    body.push("L_EXIT:".into());
    if req.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let mut reg_decls = vec![
        PtxRegDecl::named(
            PtxType::Pred,
            &[
                "%p_oob", "%p_tmp", "%p_gdone", "%p_gok", "%p_ddone", "%p_sp0", "%p_kdone",
                "%p_pos", "%p_t0", "%p_lane0", "%p_w0", "%p_inw", "%p_kok", "%p_vok", "%p_sl0",
                "%p_kval",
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
                "%f_score", "%f_tmp", "%f_mnew", "%f_ov", "%f_vv", "%f_den", "%f_invl", "%f_lse",
                "%f_shfl", "%f_wacc", "%f_sc_z", "%f_sc_e", "%f_sc_den", "%f_t",
            ],
        ),
    ];
    if striped {
        reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_ro", g_blk * vec_elems));
    }

    PtxKernel {
        name: kernel_name,
        params,
        directives: KernelDirectives {
            reqntid: Some([threads, 1, 1]),
            maxntid: None,
            minnctapersm: Some(2),
            reqnctapercluster: None,
        },
        extern_shared_sym: Some("smem_dec".into()),
        reg_decls,
        body: body.into(),
    }
}


/// `plan` without the stages that no tile can reach through `mask`: a CTA goes over the keys that `rows`
/// queries in a row attend to, in tiles of `tile` that start at the first of them. `ring_bytes` is the shared
/// memory that a number of stages takes.
pub(super) fn within_window(
    plan: AttentionLaunchPlan,
    mask: AttentionMask,
    rows: u32,
    tile: u64,
    ring_bytes: impl Fn(u32) -> u32,
) -> AttentionLaunchPlan {
    let stages = plan.stages.min(tiles_in_window(mask, rows, tile));
    let smem_bytes = plan.smem_bytes - (ring_bytes(plan.stages) - ring_bytes(stages));
    AttentionLaunchPlan { stages, smem_bytes, ..plan }
}

/// The most tiles of `tile` keys, from the first attended to, that `rows` queries in a row reach through `mask`.
pub(super) fn tiles_in_window(mask: AttentionMask, rows: u32, tile: u64) -> u32 {
    match mask {
        AttentionMask::SlidingWindow { window_size } => {
            (u64::from(rows) + u64::from(window_size) - 1).div_ceil(tile) as u32
        }
        AttentionMask::Full | AttentionMask::Causal => u32::MAX,
    }
}


/// Shared Table-139 2-row post-mask online softmax + register O rescale + register-resident P
/// packing reused across both FlashDecoding (`decode.rs`) and Tensor-Core QSA (`qsa.rs`).
pub(super) fn emit_tc_two_row_post_mask_softmax_and_pack_p(
    body: &mut Vec<String>,
    s_groups: u32,
    o_groups: u32,
    pv_steps: u32,
    pack_op: &str,
    ex2: &str,
) {
    for (rmax, mr, al) in [
        ("%f_rmax0", "%f_m0", "%f_al0"),
        ("%f_rmax1", "%f_m1", "%f_al1"),
    ] {
        for delta in [2u32, 1u32] {
            body.push(format!("mov.b32 %b_shfl_in, {rmax};"));
            body.push(format!(
                "shfl.sync.bfly.b32 %b_shfl_out, %b_shfl_in, {delta}, 31, 0xffffffff;"
            ));
            body.push("mov.b32 %f_shfl, %b_shfl_out;".into());
            body.push(format!("max.f32 {rmax}, {rmax}, %f_shfl;"));
        }
        body.push(format!("max.f32 %f_mnew, {mr}, {rmax};"));
        body.push("setp.eq.f32 %p_allm, %f_mnew, 0fFF800000;".into());
        body.push(format!("sub.f32 {al}, {mr}, %f_mnew;"));
        body.push(format!("selp.f32 {al}, 0f00000000, {al}, %p_allm;"));
        body.push(format!("{ex2} {al}, {al};"));
        body.push(format!("mov.f32 {mr}, %f_mnew;"));
    }
    for g in 0..o_groups {
        let r0 = g * 4;
        body.push(format!("mul.f32 %f_o{r0}, %f_o{r0}, %f_al0;"));
        body.push(format!("mul.f32 %f_o{}, %f_o{}, %f_al0;", r0 + 1, r0 + 1));
        body.push(format!("mul.f32 %f_o{}, %f_o{}, %f_al1;", r0 + 2, r0 + 2));
        body.push(format!("mul.f32 %f_o{}, %f_o{}, %f_al1;", r0 + 3, r0 + 3));
    }
    body.push("mov.f32 %f_rsum0, 0f00000000;".into());
    body.push("mov.f32 %f_rsum1, 0f00000000;".into());
    for g in 0..s_groups {
        let r0 = g * 4;
        for (si, mr, rsum) in [
            (r0, "%f_m0", "%f_rsum0"),
            (r0 + 1, "%f_m0", "%f_rsum0"),
            (r0 + 2, "%f_m1", "%f_rsum1"),
            (r0 + 3, "%f_m1", "%f_rsum1"),
        ] {
            body.push(format!("setp.gt.f32 %p_mask, %f_s{si}, 0fFF800000;"));
            body.push(format!("sub.f32 %f_tmp, %f_s{si}, {mr};"));
            body.push(format!("{ex2} %f_tmp, %f_tmp;"));
            body.push(format!("selp.f32 %f_s{si}, %f_tmp, 0f00000000, %p_mask;"));
            body.push(format!("add.f32 {rsum}, {rsum}, %f_s{si};"));
        }
    }
    for (rsum, lr, al) in [
        ("%f_rsum0", "%f_l0", "%f_al0"),
        ("%f_rsum1", "%f_l1", "%f_al1"),
    ] {
        for delta in [2u32, 1u32] {
            body.push(format!("mov.b32 %b_shfl_in, {rsum};"));
            body.push(format!(
                "shfl.sync.bfly.b32 %b_shfl_out, %b_shfl_in, {delta}, 31, 0xffffffff;"
            ));
            body.push("mov.b32 %f_shfl, %b_shfl_out;".into());
            body.push(format!("add.f32 {rsum}, {rsum}, %f_shfl;"));
        }
        body.push(format!("fma.rn.f32 {lr}, {lr}, {al}, {rsum};"));
    }
    for step in 0..pv_steps {
        let g0 = step * 2;
        let g1 = g0 + 1;
        let p0 = step * 4;
        body.push(format!("{pack_op} %r_p{p0}, %f_s{}, %f_s{};", g0 * 4 + 1, g0 * 4));
        body.push(format!("{pack_op} %r_p{}, %f_s{}, %f_s{};", p0 + 1, g0 * 4 + 3, g0 * 4 + 2));
        body.push(format!("{pack_op} %r_p{}, %f_s{}, %f_s{};", p0 + 2, g1 * 4 + 1, g1 * 4));
        body.push(format!("{pack_op} %r_p{}, %f_s{}, %f_s{};", p0 + 3, g1 * 4 + 3, g1 * 4 + 2));
    }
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
    /// The output's gate (`[B, Sq, Hq, Dv|1]` in the output's type), which the merge applies as a whole forward does.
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
    {
        return Err(AttentionPlanError::InvalidDimensions);
    }
    let threads = 128u32;
    let smem_bytes = decode_merge_smem_bytes(splits).ok_or(AttentionPlanError::SmemBudgetExceeded)?;
    if smem_bytes > facts.max_smem_bytes {
        return Err(AttentionPlanError::SmemBudgetExceeded);
    }
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let kernel_name = format!(
        "rime_attn_decode_merge_{}_sp{splits}_dv{dv}_h{heads}{}{}{}{}_{arch}",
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
        if spec.accurate { "_acc" } else { "" },
        if spec.uses_pdl { "_pdl" } else { "" },
    );
    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let f32_mask = dtype_bit(BufferDType::F32);
    let any = DimConstraint::AnyPos;
    let buffer = |dtype_mask: u16, dims: &[DimConstraint]| {
        let mut all = [any; 5];
        all[..dims.len()].copy_from_slice(dims);
        FormalBufferSpec { dtype_mask, rank: Some(dims.len() as u8), dims: all, same_dtype_as_arg: None }
    };
    let (bh, sq) = (DimConstraint::EqArgDim { arg: 0, dim: 0 }, DimConstraint::EqArgDim { arg: 0, dim: 1 });
    let batch = DimConstraint::DivArgDim { arg: 0, dim: 0, div: heads as u16 };
    let pointer = |name: &str| PtxParam { name: name.into(), kind: PtxParamKind::Scalar(PtxType::U64) };
    let mut params = vec![pointer("p_po"), pointer("p_plse")];
    let mut arg_specs = vec![
        buffer(f32_mask, &[any, any, DimConstraint::Fixed(splits.into()), DimConstraint::Fixed(dv.into())]),
        buffer(f32_mask, &[bh, sq, DimConstraint::Fixed(splits.into())]),
    ];
    match spec.sinks {
        Some(Sinks::Head) => arg_specs.push(buffer(f32_mask, &[DimConstraint::Fixed(heads.into())])),
        Some(Sinks::Query) => arg_specs.push(buffer(f32_mask, &[batch, sq, DimConstraint::Fixed(heads.into())])),
        None => {}
    }
    if spec.sinks.is_some() {
        params.push(pointer("p_sinks"));
    }
    if let Some(carried) = spec.carried {
        let stats = buffer(f32_mask, &[batch, DimConstraint::Fixed(heads.into()), sq]);
        arg_specs.extend([stats, stats]);
        params.extend([pointer("p_cm"), pointer("p_cl")]);
        if carried.values {
            arg_specs.push(buffer(f32_mask, &[batch, sq, DimConstraint::Fixed(heads.into()), DimConstraint::Fixed(dv.into())]));
            params.push(pointer("p_cacc"));
        }
    }
    if let Some(gate) = spec.gate {
        arg_specs.push(buffer(io_mask, &[batch, sq, DimConstraint::Fixed(heads.into()), DimConstraint::Fixed(u64::from(if gate.per_head { 1 } else { dv }))]));
        params.push(pointer("p_gate"));
    }
    let mut param_roles: Vec<FormalParamRole> = (0..arg_specs.len() as u8).map(FormalParamRole::DeviceArg).collect();
    params.extend([pointer("p_out"), pointer("p_lse")]);
    param_roles.extend([FormalParamRole::DeviceRet(0), FormalParamRole::DeviceRet(1)]);
    params.extend([
        PtxParam { name: "p_bh".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
        PtxParam { name: "p_seq_q".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
    ]);
    param_roles.extend([FormalParamRole::ScalarU32, FormalParamRole::ScalarU32]);
    let mut scalar_rules = vec![ScalarParamRule::Any; param_roles.len() - 2];
    scalar_rules.extend([ScalarParamRule::EqArgDim { arg: 0, dim: 0 }, ScalarParamRule::EqArgDim { arg: 0, dim: 1 }]);
    let formal_abi = FormalKernelAbi {
        param_roles,
        scalar_rules,
        arg_specs,
        // The output's columns are the partials' (`partial_o`'s last).
        ret_specs: vec![buffer(io_mask, &[bh, sq, DimConstraint::EqArgDim { arg: 0, dim: 3 }]), buffer(f32_mask, &[bh, sq])],
        scratch_specs: Vec::new(),
        allowed_aliases: Vec::new(),
        zeroed_ret_indices: Vec::new(),
        required_block: [threads, 1, 1],
        required_cluster: [1, 1, 1],
        grid_rules: [GridDimRule::EqArgDim { arg: 0, dim: 0 }, GridDimRule::EqArgDim { arg: 0, dim: 1 }, GridDimRule::Fixed(1)],
        smem_bytes,
        subbyte_fp4: false,
        tma_expectations: Vec::new(),
        starts: Default::default(),
        ptx_blake3: [0u8; 32],
    };
    let legalize_req = IsaRequest {
        target_sm: spec.target_sm,
        mma_dtype: spec.io_dtype.to_mma_dtype(),
        tile_m: 16,
        tile_n: 8,
        tile_k: 16,
        stages: 1,
        smem_bytes,
        tmem_columns: 0,
        threads_per_block: threads,
        cluster_ctas: 1,
        allow_nonportable_cluster: false,
        uses_tma: false,
        uses_mma: false,
        uses_cta_group_2: false,
        uses_clc: false,
        uses_pdl: spec.uses_pdl,
    };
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

/// Emits `spec`'s merge on `facts`: thread 0 weighs the parts of its row by their LSEs, the sink and the carried state
/// beside them, and every thread sums its columns of the partials (and carried values) by those weights, several loads
/// at a time.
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
    let log2e = "0f3FB8AA3B";

    let mut body = Vec::with_capacity(256);
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    for (reg, param) in [("%rd_po", "p_po"), ("%rd_plse", "p_plse"), ("%rd_out", "p_out"), ("%rd_lse", "p_lse")] {
        body.extend([format!("ld.param.u64 {reg}, [{param}];"), format!("cvta.to.global.u64 {reg}, {reg};")]);
    }
    body.extend([
        "ld.param.u32 %r_BH, [p_bh];".into(),
        "ld.param.u32 %r_Sq, [p_seq_q];".into(),
        "mov.u32 %r_tid, %tid.x;".into(),
        "mov.u32 %r_bh, %ctaid.x;".into(),
        "mov.u32 %r_qi, %ctaid.y;".into(),
        "setp.ge.u32 %p_oob, %r_bh, %r_BH;".into(),
        "@%p_oob bra L_EXIT;".into(),
        "setp.ge.u32 %p_oob, %r_qi, %r_Sq;".into(),
        "@%p_oob bra L_EXIT;".into(),
        format!("div.u32 %r_b, %r_bh, {heads};"),
        format!("rem.u32 %r_h, %r_bh, {heads};"),
        "mov.u64 %rd_smem, smem_mrg;".into(),
        "cvt.u32.u64 %r_smem_base, %rd_smem;".into(),
    ]);
    emit_row(&mut body, "%r_bh", &[("%r_Sq", "%r_qi")]);
    // The row's statistic in `[BH, Sq]`, as the carried state's `[B, Hq, Sq]` lays it too.
    body.push("mov.u64 %rd_stat, %rd_row;".into());
    emit_row_address(&mut body, "%rd_lse_base", "%rd_plse", u64::from(splits) * 4);

    // The log sums of all splits, each thread loading every `threads`th.
    body.extend([
        "mov.u32 %r_s, %r_tid;".into(),
        "L_LSE:".into(),
        format!("setp.ge.u32 %p_sdone, %r_s, {splits};"),
        "@%p_sdone bra L_LSEE;".into(),
        "mul.wide.u32 %rd_off, %r_s, 4;".into(),
        "add.u64 %rd_ptr, %rd_lse_base, %rd_off;".into(),
        "ld.global.f32 %f_v, [%rd_ptr];".into(),
        "mad.lo.u32 %r_saddr, %r_s, 4, %r_smem_base;".into(),
        "st.shared.f32 [%r_saddr], %f_v;".into(),
        format!("add.u32 %r_s, %r_s, {threads};"),
        "bra L_LSE;".into(),
        "L_LSEE:".into(),
        "bar.sync 0;".into(),
    ]);

    // One thread weighs the parts, in the order of the splits, then the sink and the carried state.
    let each_split = |body: &mut Vec<String>, label: &str, what: &[&str]| {
        body.push("mov.u32 %r_s, 0;".into());
        body.push(format!("{label}:"));
        body.push("mad.lo.u32 %r_saddr, %r_s, 4, %r_smem_base;".into());
        body.push("ld.shared.f32 %f_v, [%r_saddr];".into());
        body.extend(what.iter().map(|&line| line.to_string()));
        body.push("add.u32 %r_s, %r_s, 1;".into());
        body.push(format!("setp.lt.u32 %p_sdone, %r_s, {splits};"));
        body.push(format!("@%p_sdone bra {label};"));
    };
    let load_f32 = |body: &mut Vec<String>, dst: &str, param: &str, offset: &str| {
        body.extend([
            format!("ld.param.u64 %rd_ptr, [{param}];"),
            "cvta.to.global.u64 %rd_ptr, %rd_ptr;".into(),
            format!("add.u64 %rd_ptr, %rd_ptr, {offset};"),
            format!("ld.global.f32 {dst}, [%rd_ptr];"),
        ]);
    };
    body.extend(["setp.eq.u32 %p_t0, %r_tid, 0;".into(), "@!%p_t0 bra L_AFTER_W;".into(), "mov.f32 %f_m, 0fFF800000;".into()]);
    each_split(&mut body, "L_MAX", &["max.f32 %f_m, %f_m, %f_v;"]);
    match spec.sinks {
        Some(Sinks::Head) => body.push("mul.wide.u32 %rd_off, %r_h, 4;".into()),
        Some(Sinks::Query) => body.extend([
            "mul.wide.u32 %rd_off, %r_b, %r_Sq;".into(),
            "cvt.u64.u32 %rd_tmp, %r_qi;".into(),
            "add.u64 %rd_off, %rd_off, %rd_tmp;".into(),
            format!("mul.lo.u64 %rd_off, %rd_off, {heads};"),
            "cvt.u64.u32 %rd_tmp, %r_h;".into(),
            "add.u64 %rd_off, %rd_off, %rd_tmp;".into(),
            "shl.b64 %rd_off, %rd_off, 2;".into(),
        ]),
        None => {}
    }
    if spec.sinks.is_some() {
        load_f32(&mut body, "%f_sink", "p_sinks", "%rd_off");
        body.extend([format!("mul.f32 %f_sink, %f_sink, {log2e};"), "max.f32 %f_m, %f_m, %f_sink;".into()]);
    }
    if spec.carried.is_some() {
        // A carried state of no total has nothing; its LSE is `m + log2(l)`.
        body.push("shl.b64 %rd_off, %rd_stat, 2;".into());
        load_f32(&mut body, "%f_cm", "p_cm", "%rd_off");
        load_f32(&mut body, "%f_cl", "p_cl", "%rd_off");
        body.extend([
            format!("mul.f32 %f_cm, %f_cm, {log2e};"),
            "setp.gt.f32 %p_cl, %f_cl, 0f00000000;".into(),
            "lg2.approx.f32 %f_tmp, %f_cl;".into(),
            "add.f32 %f_tmp, %f_cm, %f_tmp;".into(),
            "@%p_cl max.f32 %f_m, %f_m, %f_tmp;".into(),
        ]);
    }
    // Every part of `-inf` weighs nothing, so that a row of none has no weight at all.
    body.extend([
        "setp.eq.f32 %p_none, %f_m, 0fFF800000;".into(),
        "selp.f32 %f_m, 0f00000000, %f_m, %p_none;".into(),
        "mov.f32 %f_sum, 0f00000000;".into(),
    ]);
    each_split(
        &mut body,
        "L_EXP",
        &[
            "setp.gt.f32 %p_fin, %f_v, 0fFF800000;",
            "sub.f32 %f_tmp, %f_v, %f_m;",
            "ex2.approx.f32 %f_tmp, %f_tmp;",
            "selp.f32 %f_tmp, %f_tmp, 0f00000000, %p_fin;",
            "st.shared.f32 [%r_saddr], %f_tmp;",
            "add.f32 %f_sum, %f_sum, %f_tmp;",
        ],
    );
    if spec.sinks.is_some() {
        body.extend(["sub.f32 %f_tmp, %f_sink, %f_m;".into(), "ex2.approx.f32 %f_tmp, %f_tmp;".into(), "add.f32 %f_sum, %f_sum, %f_tmp;".into()]);
    }
    if spec.carried.is_some() {
        // The carried values weigh `2^(m - M)`, their total `l` times that.
        body.extend([
            "sub.f32 %f_cw, %f_cm, %f_m;".into(),
            "ex2.approx.f32 %f_cw, %f_cw;".into(),
            "selp.f32 %f_cw, %f_cw, 0f00000000, %p_cl;".into(),
            "fma.rn.f32 %f_sum, %f_cl, %f_cw, %f_sum;".into(),
        ]);
    }
    body.extend(["setp.gt.f32 %p_pos, %f_sum, 0f00000000;".into(), "selp.f32 %f_den, %f_sum, 0f3F800000, %p_pos;".into()]);
    body.push(if spec.accurate {
        "div.rn.f32 %f_inv, 0f3F800000, %f_den;".into()
    } else {
        "rcp.approx.ftz.f32 %f_inv, %f_den;".into()
    });
    body.extend([
        "selp.f32 %f_inv, %f_inv, 0f00000000, %p_pos;".into(),
        "lg2.approx.f32 %f_tmp, %f_den;".into(),
        "add.f32 %f_lse, %f_m, %f_tmp;".into(),
        "selp.f32 %f_lse, %f_lse, 0fFF800000, %p_pos;".into(),
    ]);
    emit_row_address(&mut body, "%rd_ptr", "%rd_lse", 4);
    body.push("st.global.f32 [%rd_ptr], %f_lse;".into());
    each_split(&mut body, "L_NORM", &["mul.f32 %f_v, %f_v, %f_inv;", "st.shared.f32 [%r_saddr], %f_v;"]);
    if values {
        body.extend(["mul.f32 %f_cw, %f_cw, %f_inv;".into(), format!("st.shared.f32 [%r_smem_base + {}], %f_cw;", splits * 4)]);
    }
    body.extend(["L_AFTER_W:".into(), "bar.sync 0;".into()]);

    emit_row_address(&mut body, "%rd_po_base", "%rd_po", u64::from(splits) * u64::from(dv * 4));
    emit_row_address(&mut body, "%rd_out_base", "%rd_out", u64::from(dv * elem_bytes));
    if values {
        // The carried values' row: `[B, Sq, Hq, Dv]`.
        emit_row(&mut body, "%r_b", &[("%r_Sq", "%r_qi"), (&heads.to_string(), "%r_h")]);
        body.extend(["ld.param.u64 %rd_ptr, [p_cacc];".into(), "cvta.to.global.u64 %rd_ptr, %rd_ptr;".into()]);
        emit_row_address(&mut body, "%rd_acc_base", "%rd_ptr", u64::from(dv * 4));
        body.push(format!("ld.shared.f32 %f_cw, [%r_smem_base + {}];", splits * 4));
    }
    if let Some(gate) = spec.gate {
        // The gate's row: `[B, Sq, Hq, Dv|1]`.
        emit_row(&mut body, "%r_b", &[("%r_Sq", "%r_qi"), (&heads.to_string(), "%r_h")]);
        body.extend(["ld.param.u64 %rd_ptr, [p_gate];".into(), "cvta.to.global.u64 %rd_ptr, %rd_ptr;".into()]);
        emit_row_address(&mut body, "%rd_gate_row", "%rd_ptr", u64::from(if gate.per_head { 1 } else { dv } * elem_bytes));
    }

    // Each thread sums some columns over the splits, whose loads for it are under way several at a time. A split of
    // weight 0 may hold anything.
    let width = if vec4 { 4u32 } else { 1 };
    let sums = ["%f_a0", "%f_a1", "%f_a2", "%f_a3"];
    let add_splits = |body: &mut Vec<String>, parts: u32| {
        for j in 0..parts {
            body.push(format!("ld.shared.f32 %f_w{j}, [%r_saddr + {}];", 4 * j));
            let into = if vec4 { format!("v4.f32 {{%f_v{j}_0, %f_v{j}_1, %f_v{j}_2, %f_v{j}_3}}") } else { format!("f32 %f_v{j}_0") };
            body.push(format!("ld.global.{into}, [%rd_ptr + {}];", j * dv * 4));
        }
        for j in 0..parts {
            body.push(format!("setp.eq.f32 %p_wzero, %f_w{j}, 0f00000000;"));
            for (c, sum) in sums.iter().enumerate().take(width as usize) {
                body.push(format!("@!%p_wzero fma.rn.f32 {sum}, %f_w{j}, %f_v{j}_{c}, {sum};"));
            }
        }
    };
    body.extend(["mov.u32 %r_d, %r_tid;".into(), "L_D:".into(), format!("setp.ge.u32 %p_ddone, %r_d, {};", dv / width), "@%p_ddone bra L_EXIT;".into()]);
    for sum in &sums[..width as usize] {
        body.push(format!("mov.f32 {sum}, 0f00000000;"));
    }
    body.extend([
        "mov.u32 %r_saddr, %r_smem_base;".into(),
        format!("mul.wide.u32 %rd_off, %r_d, {};", width * 4),
        "add.u64 %rd_ptr, %rd_po_base, %rd_off;".into(),
    ]);
    if splits >= PARTS_MERGED_AT_ONCE {
        body.extend(["mov.u32 %r_s, 0;".into(), "L_S:".into()]);
        add_splits(&mut body, PARTS_MERGED_AT_ONCE);
        body.extend([
            format!("add.u32 %r_saddr, %r_saddr, {};", PARTS_MERGED_AT_ONCE * 4),
            format!("add.u64 %rd_ptr, %rd_ptr, {};", PARTS_MERGED_AT_ONCE * dv * 4),
            "add.u32 %r_s, %r_s, 1;".into(),
            format!("setp.lt.u32 %p_sdone, %r_s, {};", splits / PARTS_MERGED_AT_ONCE),
            "@%p_sdone bra L_S;".into(),
        ]);
    }
    add_splits(&mut body, splits % PARTS_MERGED_AT_ONCE);
    if values {
        body.push("add.u64 %rd_ptr, %rd_acc_base, %rd_off;".into());
        let into = if vec4 { "v4.f32 {%f_v0_0, %f_v0_1, %f_v0_2, %f_v0_3}".to_string() } else { "f32 %f_v0_0".to_string() };
        body.push(format!("ld.global.{into}, [%rd_ptr];"));
        for (c, sum) in sums.iter().enumerate().take(width as usize) {
            body.push(format!("fma.rn.f32 {sum}, %f_cw, %f_v0_{c}, {sum};"));
        }
    }
    body.extend([format!("mul.wide.u32 %rd_off, %r_d, {};", width * elem_bytes), "add.u64 %rd_ptr, %rd_out_base, %rd_off;".into()]);
    if let Some(gate) = spec.gate {
        emit_merge_gate(&mut body, spec.io_dtype, gate, &sums[..width as usize]);
    }
    match spec.io_dtype {
        _ if !vec4 => emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_a0", spec.io_dtype),
        ReductionIoDType::F32 => body.push("st.global.v4.f32 [%rd_ptr], {%f_a0, %f_a1, %f_a2, %f_a3};".into()),
        ReductionIoDType::Bf16 | ReductionIoDType::F16 => {
            let half = if matches!(spec.io_dtype, ReductionIoDType::Bf16) { "bf16x2" } else { "f16x2" };
            body.extend([
                format!("cvt.rn.{half}.f32 %r_pk0, %f_a1, %f_a0;"),
                format!("cvt.rn.{half}.f32 %r_pk1, %f_a3, %f_a2;"),
                "st.global.v2.b32 [%rd_ptr], {%r_pk0, %r_pk1};".into(),
            ]);
        }
    }
    body.extend([format!("add.u32 %r_d, %r_d, {threads};"), "bra L_D;".into(), "L_EXIT:".into()]);
    if spec.uses_pdl {
        body.extend(["bar.sync 0;".into(), "griddepcontrol.launch_dependents;".into()]);
    }
    body.push("ret;".into());

    let loads = PARTS_MERGED_AT_ONCE.min(splits.max(1));
    let reg_decls = vec![
        PtxRegDecl::named(PtxType::Pred, &["%p_oob", "%p_t0", "%p_sdone", "%p_fin", "%p_pos", "%p_ddone", "%p_wzero", "%p_none", "%p_cl"]),
        PtxRegDecl::named(PtxType::B16, &["%h0"]),
        PtxRegDecl::named(PtxType::B32, &["%r_pk0", "%r_pk1"]),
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
            &["%f_v", "%f_m", "%f_sum", "%f_tmp", "%f_den", "%f_inv", "%f_lse", "%f_sink", "%f_cm", "%f_cl", "%f_cw", "%f_a0", "%f_a1", "%f_a2", "%f_a3"],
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
    let kernel = PtxKernel {
        name: planned.kernel_name.clone(),
        params: planned.params.clone(),
        directives: KernelDirectives { reqntid: Some([threads, 1, 1]), maxntid: None, minnctapersm: None, reqnctapercluster: None },
        extern_shared_sym: Some("smem_mrg".into()),
        reg_decls,
        body: body.into(),
    };
    certify_kernel(Emitter::Decode, facts, planned.isa_plan, 0, kernel, planned.formal_abi)
}

#[cfg(test)]
mod plan_only_tests {
    use super::*;
    use crate::codegen::ir::MmaDType;
    use crate::codegen::attention::qsa::{
        QsaAttentionSpec, emit_qsa_attention_bwd_ptx_with_facts,
        emit_qsa_attention_fwd_ptx_with_facts, plan_qsa_attention_bwd_with_facts,
        plan_qsa_attention_fwd_with_facts,
    };

    fn assert_planned_attention_matches_emitted(
        label: &str,
        planned: &PlannedAttentionKernel,
        emitted: &GeneratedKernel,
    ) {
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

    #[test]
    fn planned_decode_and_qsa_match_emitted_and_honor_facts() {
        let sm = TargetSm::Sm100a;
        let facts = NvidiaTargetFacts::for_sm(sm).unwrap();
        let other_facts = NvidiaTargetFacts::for_sm(TargetSm::Sm80).unwrap();

        let base_req = AttentionPlanRequest {
            kind: AttentionScheduleKind::DecodeSplitKv,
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
            requested_splits: 2,
            keeps_probabilities: false,
            staged_key_bytes: 0,
            values_in_key: false,
            makes: crate::codegen::attention::GRADIENTS_MADE,
            split_grads: false,
        };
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

        let qsa_fwd_spec = QsaAttentionSpec {
            target_sm: sm,
            io_dtype: ReductionIoDType::Bf16,
            req: AttentionPlanRequest {
                kind: AttentionScheduleKind::QsaForward,
                seq_q: 64,
                seq_kv: 64,
                num_q_heads: 4,
                num_kv_heads: 2,
                has_doc_ids: true,
                requested_splits: 0,
                ..base_req
            },
        };
        let qsa_fwd_plan = plan_qsa_attention_fwd_with_facts(qsa_fwd_spec, facts).unwrap();
        let qsa_fwd_emit = emit_qsa_attention_fwd_ptx_with_facts(qsa_fwd_spec, facts).unwrap();
        assert_planned_attention_matches_emitted("qsa_fwd", &qsa_fwd_plan, &qsa_fwd_emit);
        assert!(plan_qsa_attention_fwd_with_facts(qsa_fwd_spec, other_facts).is_err());

        let qsa_bwd_spec = QsaAttentionSpec {
            req: AttentionPlanRequest {
                kind: AttentionScheduleKind::QsaBackward,
                ..qsa_fwd_spec.req
            },
            ..qsa_fwd_spec
        };
        let qsa_bwd_plan = plan_qsa_attention_bwd_with_facts(qsa_bwd_spec, facts).unwrap();
        let qsa_bwd_emit = emit_qsa_attention_bwd_ptx_with_facts(qsa_bwd_spec, facts).unwrap();
        assert_planned_attention_matches_emitted("qsa_bwd", &qsa_bwd_plan, &qsa_bwd_emit);
        assert!(plan_qsa_attention_bwd_with_facts(qsa_bwd_spec, other_facts).is_err());

        let mut narrow_facts = facts;
        narrow_facts.max_smem_bytes = qsa_fwd_plan.formal_abi.smem_bytes.saturating_sub(16);
        if let Ok(narrow_plan) = plan_qsa_attention_fwd_with_facts(qsa_fwd_spec, narrow_facts) {
            let narrow_emit =
                emit_qsa_attention_fwd_ptx_with_facts(qsa_fwd_spec, narrow_facts).unwrap();
            assert!(narrow_plan.formal_abi.smem_bytes <= narrow_facts.max_smem_bytes);
            assert_planned_attention_matches_emitted("qsa_fwd_narrow", &narrow_plan, &narrow_emit);
        }

        let mut tiny_facts = facts;
        tiny_facts.max_smem_bytes = 256;
        assert!(plan_qsa_attention_fwd_with_facts(qsa_fwd_spec, tiny_facts).is_err());
        assert!(emit_qsa_attention_fwd_ptx_with_facts(qsa_fwd_spec, tiny_facts).is_err());
    }
}
