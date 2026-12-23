//! Stage 4 GQA-Packed KV-Once Tensor-Core & `LDG.E.128` FlashDecoding (Split-KV, Fused Single-Launch
//! Direct Decode, Paged-KV, Learned Attention Sinks, and Vectorized Split-Merge) Direct PTX Emitters
//! across ALL NVIDIA GPU generations (`sm_80`..`sm_120a`, `#![forbid(unsafe_code)]`).
//!
//! Architecture:
//! - **Tensor-Core GQA-Packed KV-Once (`gqa_ratio >= 8`, `D_qk == D_v`, `Bf16`/`F16`, `Sq == 1`):**
//!   Stages up to `64` GQA query heads sharing one KV head into SMEM ONCE, then streams each
//!   contiguous or paged KV tile `[block_kv, D]` ONCE via 16B `cp.async.cg`, computing
//!   `QK^T -> online softmax(sinks, softcap, mask) -> PV` on hardware tensor cores:
//!   - **Blackwell Datacenter (`sm_100a`/`sm_103a`)**: `tcgen05.mma.cta_group::1` + TMEM.
//!   - **Hopper (`sm_90a`)**: cooperative `wgmma.mma_async.sync.aligned.m64nNk16` (RS-mode `PV`).
//!   - **SM120 / Ampere / Ada (`sm_120a`/`sm_80`/`sm_86`/`sm_89`)**: `ldmatrix` + `mma.sync.m16n8k16`.
//! - **Vectorized `LDG.E.128` KV-Once GQA-Packed (all other shapes, including absorbed MLA `576/512`):**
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
    AttentionScheduleKind, derive_attention_plan,
};
use crate::codegen::attention::{
    AttentionMask, attention_mask_tag, emit_softcap_prologue_f32, emit_softcap_tanh_f32,
};
use crate::codegen::gemm::epilogue::emit_tmem_barrier;
use crate::codegen::gemm::plan::PARTS_MERGED_AT_ONCE;
use crate::codegen::ir::{
    GeneratedKernel, KernelDirectives, MmaDType, PtxKernel, PtxParam, PtxParamKind,
    PtxRegDecl, PtxType, SwizzleMode, align_up, core_matrix_lbo_sbo, emit_tcgen05_local_row_map,
    encode_smem_matrix_desc, encode_tcgen05_idesc, encode_tcgen05_idesc_major,
    encode_tcgen05_smem_desc, swizzle_mn_major_lbo_sbo,
};
use crate::codegen::legalize::{
    IsaRequest, LegalizedIsaPlan, NvidiaIsaFamily, NvidiaTargetFacts,
    legalize_nvidia_request_with_facts,
};
use crate::codegen::prefetch::{
    Copies, StepRing, Turn, TurnBarriers, emit_overlapped_ring, emit_shared_ring, insert_tmem_free,
    with_ring_registers,
};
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

/// Emits MN-major core-matrix SMEM byte address (`SwizzleMode::None`: `N` inner contiguous in 16B
/// atoms, `K` outer in 8-row strips, as `swizzle_mn_major_lbo_sbo` describes). Uses `%r_cm_t` as scratch.
pub(super) fn emit_core_matrix_mn_major_addr(
    body: &mut Vec<String>,
    dst_reg: &str,
    base_reg: &str,
    row_k_reg: &str,
    col_n_byte_reg: &str,
    k_rows: u32,
) {
    body.push(format!("shr.u32 %r_cm_t, {col_n_byte_reg}, 4;"));
    body.push(format!("mul.lo.u32 {dst_reg}, %r_cm_t, {};", k_rows * 16));
    body.push(format!("shr.u32 %r_cm_t, {row_k_reg}, 3;"));
    body.push("shl.b32 %r_cm_t, %r_cm_t, 7;".into());
    body.push(format!("add.u32 {dst_reg}, {dst_reg}, %r_cm_t;"));
    body.push(format!("and.b32 %r_cm_t, {row_k_reg}, 7;"));
    body.push("shl.b32 %r_cm_t, %r_cm_t, 4;".into());
    body.push(format!("add.u32 {dst_reg}, {dst_reg}, %r_cm_t;"));
    body.push(format!("and.b32 %r_cm_t, {col_n_byte_reg}, 15;"));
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
    let plan = derive_attention_plan(spec.req, facts)?;
    let req = spec.req;
    // Each split goes over its share of the window.
    let tile = u64::from(plan.kv_splits) * u64::from(plan.block_kv);
    let ring_bytes = |stages| stages * 2 * plan.block_kv * req.head_dim * 2;
    let plan = if plan.uses_tensor_core {
        within_window(plan, req.mask, 1, tile, ring_bytes)
    } else {
        plan
    };
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let threads = plan.threads_per_block;
    let is_paged = plan.page_size > 0;
    if spec.kv_head_major_pages && !is_paged {
        return Err(AttentionPlanError::InvalidPageAlignment);
    }
    let mask_tag = attention_mask_tag(req.mask);
    let mode_tag = if is_direct { "direct" } else { "split" };
    let tc_tag = if plan.uses_tensor_core { "_tc" } else { "" };
    let hm_tag = if spec.kv_head_major_pages { "_hm" } else { "" };

    let kernel_name = format!(
        "rime_attn_decode_{mode_tag}{tc_tag}{hm_tag}_{}_hkv{}_gqa{}_gt{}_dqk{}_dv{}_sp{}_pg{}_{}{}{}{}{}_{}",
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
        PtxParam { name: "p_kv_lens".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
    ];
    let mut arg_specs = vec![
        FormalBufferSpec {
            dtype_mask: io_mask,
            rank: Some(4),
            dims: [
                d_any,
                if plan.uses_tensor_core { DimConstraint::Fixed(1) } else { d_any },
                DimConstraint::Fixed(req.num_q_heads),
                DimConstraint::Fixed(req.head_dim),
                d_any,
            ],
            same_dtype_as_arg: None,
        },
        FormalBufferSpec {
            dtype_mask: io_mask,
            rank: Some(4),
            dims: if is_paged && spec.kv_head_major_pages {
                [
                    DimConstraint::Fixed(req.num_kv_heads),
                    d_any,
                    DimConstraint::Fixed(plan.page_size),
                    eq_dqk,
                    d_any,
                ]
            } else {
                [
                    if is_paged { d_any } else { eq_b },
                    if is_paged { DimConstraint::Fixed(plan.page_size) } else { d_any },
                    DimConstraint::Fixed(req.num_kv_heads),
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
                    DimConstraint::Fixed(req.num_kv_heads),
                    DimConstraint::EqArgDim { arg: 1, dim: 1 },
                    DimConstraint::Fixed(plan.page_size),
                    DimConstraint::Fixed(req.value_dim),
                    d_any,
                ]
            } else {
                [
                    if is_paged { DimConstraint::EqArgDim { arg: 1, dim: 0 } } else { eq_b },
                    DimConstraint::EqArgDim { arg: 1, dim: 1 },
                    DimConstraint::Fixed(req.num_kv_heads),
                    DimConstraint::Fixed(req.value_dim),
                    d_any,
                ]
            },
            same_dtype_as_arg: Some(0),
        },
        FormalBufferSpec {
            dtype_mask: s32_mask,
            rank: Some(1),
            dims: [eq_b, d_any, d_any, d_any, d_any],
            same_dtype_as_arg: None,
        },
    ];
    let mut param_roles = vec![
        FormalParamRole::DeviceArg(0),
        FormalParamRole::DeviceArg(1),
        FormalParamRole::DeviceArg(2),
        FormalParamRole::DeviceArg(3),
    ];
    let mut scalar_rules = vec![ScalarParamRule::Any; 4];

    if is_paged {
        params.push(PtxParam {
            name: "p_page_table".into(),
            kind: PtxParamKind::Scalar(PtxType::U64),
        });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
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
                dims: [bh_dim, eq_sq, DimConstraint::Fixed(plan.kv_splits), eq_dv, d_any],
                same_dtype_as_arg: None,
            },
            FormalBufferSpec {
                dtype_mask: f32_mask,
                rank: Some(3),
                dims: [bh_dim, eq_sq, DimConstraint::Fixed(plan.kv_splits), d_any, d_any],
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
        if plan.uses_tensor_core {
            ScalarParamRule::Fixed(1)
        } else {
            ScalarParamRule::EqArgDim { arg: 0, dim: 1 }
        },
        if is_paged && spec.kv_head_major_pages {
            ScalarParamRule::EqArgDim { arg: 1, dim: 2 }
        } else {
            ScalarParamRule::EqArgDim { arg: 1, dim: 1 }
        },
        if is_paged {
            ScalarParamRule::EqArgDim { arg: 4, dim: 1 }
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
        if plan.uses_tensor_core {
            GridDimRule::Fixed(1)
        } else {
            GridDimRule::EqArgDim { arg: 0, dim: 1 }
        },
    ],
    smem_bytes: plan.smem_bytes,
    subbyte_fp4: false,
    tma_expectations: Vec::new(),
    starts: Default::default(), ptx_blake3: [0u8; 32], };

    let legalize_req = IsaRequest {
        target_sm: spec.target_sm,
        mma_dtype: spec.io_dtype.to_mma_dtype(),
        tile_m: if plan.uses_tensor_core { 64 } else { 16 },
        tile_n: if plan.uses_tensor_core { plan.block_kv } else { 8 },
        tile_k: 16,
        stages: plan.stages,
        smem_bytes: plan.smem_bytes,
        tmem_columns: plan.tmem_columns,
        threads_per_block: threads,
        cluster_ctas: 1,
        allow_nonportable_cluster: false,
        uses_tma: false,
        uses_mma: plan.uses_tensor_core,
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
    let kernel = if plan.uses_tensor_core {
        build_tc_gqa_decode_kernel(spec, plan, planned.kernel_name, planned.params, is_direct)
    } else {
        build_vec_gqa_decode_kernel(spec, plan, planned.kernel_name, planned.params, is_direct)
    };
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
    let q_smem_off: u32 = 128;
    let q_head_stride_bytes: u32 = dqk * 4;
    let o_smem_off: u32 = q_smem_off + g_blk * q_head_stride_bytes;
    let o_head_stride_bytes: u32 = dv * 4;

    let mut body = Vec::with_capacity(480);
    body.push(
        "// Stage 4 KV-once LDG.E.128 GQA-packed FlashDecoding (contiguous & paged KV)".into(),
    );
    emit_decode_common_prologue(&mut body, req, plan);

    body.push("mov.u64 %rd_smem, smem_dec;".into());
    body.push("cvt.u32.u64 %r_smem_base, %rd_smem;".into());
    body.push(format!("add.u32 %r_q_base, %r_smem_base, {q_smem_off};"));
    body.push(format!("add.u32 %r_o_base, %r_smem_base, {o_smem_off};"));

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

        body.push(format!("mov.f32 %f_m{g}, 0fff800000;"));
        body.push(format!("mov.f32 %f_l{g}, 0f00000000;"));
        if req.has_sinks {
            body.push("setp.eq.u32 %p_sp0, %r_sp, 0;".into());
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

    let reg_decls = vec![
        PtxRegDecl::named(
            PtxType::Pred,
            &[
                "%p_oob", "%p_tmp", "%p_gdone", "%p_gok", "%p_ddone", "%p_sp0", "%p_kdone",
                "%p_pos", "%p_t0", "%p_lane0", "%p_w0", "%p_inw",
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
                "%r_phys_pg", "%r_bh", "%r_cvt", "%r_u0",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_q", "%rd_k", "%rd_v", "%rd_lens", "%rd_pt", "%rd_sinks", "%rd_po", "%rd_plse",
                "%rd_smem", "%rd_off", "%rd_ptr", "%rd_row", "%rd_count", "%rd_qrow", "%rd_krow", "%rd_vrow", "%rd_orow",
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

/// Emits 16B `cp.async.cg` cooperative staging of a contiguous or paged KV tile `[block_kv, D]`
/// (for both K and V) into SMEM, writing core-matrix K-major K + MN-major V on Blackwell/Hopper
/// or row-major K + V on `mma.sync`. The tile is number `tile` of the split and goes to the stage at `%r_sbase`,
/// whose number is in `%r_stage`; the caller commits the copies.
#[allow(clippy::too_many_arguments)]
fn emit_stage_decode_kv_tile(
    body: &mut Vec<String>,
    d: u32,
    block_kv: u32,
    h_kv: u32,
    is_paged: bool,
    page_size: u32,
    kv_head_major_pages: bool,
    core_matrix: bool,
    threads: u32,
    tile: &str,
    suffix: &str,
) {
    let row_bytes = d * 2;
    let total_chunks = (block_kv * row_bytes) / 16;
    body.push(format!("mad.lo.u32 %r_load_kbase, {tile}, {block_kv}, %r_kstart;"));
    body.push(format!("add.u32 %r_load_v, %r_sbase, {};", block_kv * row_bytes));
    if is_paged {
        // Record exact per-key validity (`k < kend && pidx < max_pg && 0 <= phys_pg < num_pg`)
        // as 16 bits per key and stage into the SMEM header from byte 128 on so missing/sentinel pages are
        // masked to `-inf` across mixed-page tiles and both Blackwell softmax passes.
        body.push(format!("setp.lt.u32 %p_kin, %r_tid, {block_kv};"));
        body.push(format!("@!%p_kin bra L_KVAL_DONE_{suffix};"));
        body.push("add.u32 %r_k, %r_load_kbase, %r_tid;".into());
        body.push("setp.lt.u32 %p_kin, %r_k, %r_kend;".into());
        body.push(format!("@!%p_kin bra L_KVAL_ST_{suffix};"));
        body.push(format!("div.u32 %r_pidx, %r_k, {page_size};"));
        body.push("setp.lt.u32 %p_tmp, %r_pidx, %r_max_pg;".into());
        body.push("and.pred %p_kin, %p_kin, %p_tmp;".into());
        body.push(format!("@!%p_kin bra L_KVAL_ST_{suffix};"));
        emit_row(body, "%r_b", &[("%r_max_pg", "%r_pidx")]);
        emit_row_address(body, "%rd_ptr", "%rd_pt", 4);
        body.push("ld.global.u32 %r_phys_pg, [%rd_ptr];".into());
        body.push("setp.lt.u32 %p_tmp, %r_phys_pg, 0x80000000;".into());
        body.push("and.pred %p_kin, %p_kin, %p_tmp;".into());
        body.push("setp.lt.u32 %p_tmp, %r_phys_pg, %r_num_pg;".into());
        body.push("and.pred %p_kin, %p_kin, %p_tmp;".into());
        body.push(format!("L_KVAL_ST_{suffix}:"));
        body.push("selp.u32 %r_kval, 1, 0, %p_kin;".into());
        body.push(format!("mad.lo.u32 %r_saddr, %r_stage, {}, %r_smem_base;", block_kv * 2));
        body.push("shl.b32 %r_soff, %r_tid, 1;".into());
        body.push("add.u32 %r_saddr, %r_saddr, %r_soff;".into());
        body.push("st.shared.u16 [%r_saddr + 128], %r_kval;".into());
        body.push(format!("L_KVAL_DONE_{suffix}:"));
    }
    body.push("mov.u32 %r_cp, %r_tid;".into());
    body.push(format!("L_CP_KV_{suffix}:"));
    body.push(format!("setp.ge.u32 %p_cp_done, %r_cp, {total_chunks};"));
    body.push(format!("@%p_cp_done bra L_CP_KV_DONE_{suffix};"));
    body.push("shl.b32 %r_cp_bytes, %r_cp, 4;".into());
    body.push(format!("div.u32 %r_lr, %r_cp_bytes, {row_bytes};"));
    body.push(format!("rem.u32 %r_lc, %r_cp_bytes, {row_bytes};"));
    body.push("add.u32 %r_k, %r_load_kbase, %r_lr;".into());
    body.push("setp.lt.u32 %p_kin, %r_k, %r_kend;".into());
    body.push("mov.u64 %rd_row, 0;".into());
    body.push(format!("@!%p_kin bra L_KV_ADDR_OK_{suffix};"));
    if is_paged {
        body.push(format!("div.u32 %r_pidx, %r_k, {page_size};"));
        body.push(format!("rem.u32 %r_poff, %r_k, {page_size};"));
        body.push("setp.lt.u32 %p_tmp, %r_pidx, %r_max_pg;".into());
        body.push("and.pred %p_kin, %p_kin, %p_tmp;".into());
        body.push(format!("@!%p_kin bra L_KV_ADDR_OK_{suffix};"));
        emit_row(body, "%r_b", &[("%r_max_pg", "%r_pidx")]);
        emit_row_address(body, "%rd_ptr", "%rd_pt", 4);
        body.push("ld.global.u32 %r_phys_pg, [%rd_ptr];".into());
        body.push("setp.lt.u32 %p_tmp, %r_phys_pg, 0x80000000;".into());
        body.push("and.pred %p_kin, %p_kin, %p_tmp;".into());
        body.push("setp.lt.u32 %p_tmp, %r_phys_pg, %r_num_pg;".into());
        body.push("and.pred %p_kin, %p_kin, %p_tmp;".into());
        let page = page_size.to_string();
        if kv_head_major_pages {
            emit_row(body, "%r_hkv", &[("%r_num_pg", "%r_phys_pg"), (&page, "%r_poff")]);
        } else {
            emit_row(body, "%r_phys_pg", &[(&page, "%r_poff"), (&h_kv.to_string(), "%r_hkv")]);
        }
    } else {
        emit_row(body, "%r_b", &[("%r_kv_str", "%r_k"), (&h_kv.to_string(), "%r_hkv")]);
    }
    body.push(format!("L_KV_ADDR_OK_{suffix}:"));
    body.push("@!%p_kin mov.u64 %rd_row, 0;".into());
    body.push("selp.u32 %r_src_sz, 16, 0, %p_kin;".into());
    body.push(format!("mul.lo.u64 %rd_off, %rd_row, {row_bytes};"));
    body.push("cvt.u64.u32 %rd_tmp, %r_lc;".into());
    body.push("add.u64 %rd_off, %rd_off, %rd_tmp;".into());
    if core_matrix {
        emit_core_matrix_k_major_addr(body, "%r_dst_k", "%r_sbase", "%r_lr", "%r_lc", row_bytes);
        emit_core_matrix_mn_major_addr(body, "%r_dst_v", "%r_load_v", "%r_lr", "%r_lc", block_kv);
    } else {
        body.push("add.u32 %r_dst_k, %r_sbase, %r_cp_bytes;".into());
        body.push("add.u32 %r_dst_v, %r_load_v, %r_cp_bytes;".into());
    }
    body.push("add.u64 %rd_ptr, %rd_k, %rd_off;".into());
    body.push("cp.async.cg.shared.global [%r_dst_k], [%rd_ptr], 16, %r_src_sz;".into());
    body.push("add.u64 %rd_ptr, %rd_v, %rd_off;".into());
    body.push("cp.async.cg.shared.global [%r_dst_v], [%rd_ptr], 16, %r_src_sz;".into());
    body.push(format!("add.u32 %r_cp, %r_cp, {threads};"));
    body.push(format!("bra L_CP_KV_{suffix};"));
    body.push(format!("L_CP_KV_DONE_{suffix}:"));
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

/// Hardware tensor-core GQA-packed KV-once FlashDecoding across ALL 4 NVIDIA GPU families:
/// Blackwell DC (`tcgen05` + TMEM), Hopper (`wgmma` RS-mode), SM120 / Ampere / Ada (`mma.sync`).
fn build_tc_gqa_decode_kernel(
    spec: FlashDecodeSpec,
    plan: AttentionLaunchPlan,
    kernel_name: String,
    params: Vec<PtxParam>,
    is_direct: bool,
) -> PtxKernel {
    let req = spec.req;
    let family = plan.family;
    let is_bw = matches!(family, NvidiaIsaFamily::BlackwellTcgen05Tmem);
    let is_hopper = matches!(family, NvidiaIsaFamily::HopperWgmmaTma);
    let core_matrix = is_bw || is_hopper;
    let is_paged = plan.page_size > 0;
    let d = req.head_dim;
    let row_bytes = d * 2;
    let block_kv = plan.block_kv;
    let tile_m: u32 = 64;
    let threads = plan.threads_per_block; // 128
    let h_q = req.num_q_heads;
    let h_kv = req.num_kv_heads;
    let gqa = plan.gqa_ratio;
    let splits = plan.kv_splits;
    let ex2 = if req.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };
    let pack_op = match req.dtype {
        MmaDType::F16 => "cvt.rn.f16x2.f32",
        _ => "cvt.rn.bf16x2.f32",
    };

    let q_off: u32 = 1024;
    let q_bytes = align_up(tile_m * row_bytes, 1024);
    let kv_tile_bytes = block_kv * row_bytes;
    let k_off = q_off + q_bytes;
    // Each stage holds a tile of keys and one of values.
    let stage_stride = 2 * kv_tile_bytes;
    let p_off = k_off + align_up(plan.stages * stage_stride, 1024);

    let qk_steps = d / 16;
    let pv_steps = block_kv / 16;
    let s_groups = block_kv / 8;
    let o_groups = d / 8;
    let one_group = gqa <= tile_m;
    let keep_s_in_regs = is_bw && block_kv <= 64;
    let s_regs = if is_bw { if keep_s_in_regs { block_kv } else { 8 } } else { s_groups * 4 };
    let o_regs = if is_bw { 16 } else { o_groups * 4 };
    let p_regs = if is_bw { 0 } else { pv_steps * 4 };

    let mut body = Vec::with_capacity(640);
    body.push("// Stage 4 Tensor-Core GQA-Packed KV-Once FlashDecoding".into());
    emit_decode_common_prologue(&mut body, req, plan);

    body.push("mov.u64 %rd_smem, smem_dec;".into());
    body.push("cvt.u32.u64 %r_smem_base, %rd_smem;".into());
    body.push(format!("add.u32 %r_q_addr, %r_smem_base, {q_off};"));
    body.push(format!("add.u32 %r_ring, %r_smem_base, {k_off};"));
    if is_bw {
        body.push(format!("add.u32 %r_p_addr, %r_smem_base, {p_off};"));
        body.push("add.u32 %r_bar_qk, %r_smem_base, 0;".into());
        body.push("add.u32 %r_bar_pv, %r_smem_base, 8;".into());
        body.push("add.u32 %r_taddr, %r_smem_base, 64;".into());
        body.push("setp.eq.u32 %p_w0, %r_warp, 0;".into());
        body.push("setp.eq.u32 %p_t0, %r_tid, 0;".into());
        body.push("@!%p_w0 bra L_TC_ALLOC_DONE;".into());
        body.push(format!(
            "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r_taddr], {};",
            plan.tmem_columns
        ));
        body.push("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;".into());
        body.push("L_TC_ALLOC_DONE:".into());
        body.push("@!%p_t0 bra L_TC_MBAR_DONE;".into());
        body.push("mbarrier.init.shared::cta.b64 [%r_bar_qk], 1;".into());
        body.push("mbarrier.init.shared::cta.b64 [%r_bar_pv], 1;".into());
        body.push("L_TC_MBAR_DONE:".into());
        body.push("fence.proxy.async.shared::cta;".into());
        body.push("bar.sync 0;".into());
        body.push("tcgen05.fence::after_thread_sync;".into());
        body.push("ld.shared.u32 %r_tmem, [%r_taddr];".into());
        body.push("shl.b32 %r_tmem_row, %r_warp, 21;".into());
        body.push("add.u32 %r_tmem_row, %r_tmem_row, %r_tmem;".into());
        body.push(format!("add.u32 %r_tmem_o, %r_tmem, {block_kv};"));
        body.push(format!("add.u32 %r_tmem_o_row, %r_tmem_row, {block_kv};"));
        emit_tcgen05_local_row_map(
            &mut body,
            tile_m,
            "%r_tid",
            "%r_warp",
            "%r_lrow",
            "%p_lrow_ok",
            "%r_tmp",
        );
        body.push("selp.u32 %r_lrow, %r_lrow, 0, %p_lrow_ok;".into());
        body.push("mov.u32 %r_turn, 0;".into());
    } else {
        // Table-139 fragment row mapping: `row0 = warp*16 + lane/4`, `row1 = row0 + 8`.
        body.push("shr.u32 %r_grp, %r_lane, 2;".into());
        body.push("and.b32 %r_clane, %r_lane, 3;".into());
        body.push("mad.lo.u32 %r_row0, %r_warp, 16, %r_grp;".into());
        body.push("add.u32 %r_row1, %r_row0, 8;".into());
    }

    // Outer loop over GQA head chunks of size `<= 64` (single pass for `gqa <= 64`).
    body.push("mov.u32 %r_gbase, 0;".into());
    body.push("L_TC_GQA_GRP:".into());
    body.push(format!("setp.ge.u32 %p_gdone, %r_gbase, {gqa};"));
    body.push("@%p_gdone bra L_TC_CLEANUP;".into());
    body.push(format!("sub.u32 %r_gcur, {gqa}, %r_gbase;"));
    body.push(format!("min.u32 %r_gcur, %r_gcur, {tile_m};"));

    // Stage `Q[b, 0, hkv*gqa + gbase .. + gcur, 0..D]` ONCE via 16B `cp.async.cg` (zero-padded).
    let q_chunks = (tile_m * row_bytes) / 16;
    body.push("mov.u32 %r_cp, %r_tid;".into());
    body.push("L_CP_Q:".into());
    body.push(format!("setp.ge.u32 %p_cp_done, %r_cp, {q_chunks};"));
    body.push("@%p_cp_done bra L_CP_Q_DONE;".into());
    body.push("shl.b32 %r_cp_bytes, %r_cp, 4;".into());
    body.push(format!("div.u32 %r_lr, %r_cp_bytes, {row_bytes};"));
    body.push(format!("rem.u32 %r_lc, %r_cp_bytes, {row_bytes};"));
    body.push("setp.lt.u32 %p_qin, %r_lr, %r_gcur;".into());
    body.push("add.u32 %r_gi, %r_gbase, %r_lr;".into());
    body.push(format!("mad.lo.u32 %r_hq, %r_hkv, {gqa}, %r_gi;"));
    body.push(format!("mad.lo.u32 %r_qrow, %r_b, {h_q}, %r_hq;"));
    body.push("selp.u32 %r_qrow, %r_qrow, 0, %p_qin;".into());
    body.push("selp.u32 %r_src_sz, 16, 0, %p_qin;".into());
    body.push(format!("mul.wide.u32 %rd_off, %r_qrow, {row_bytes};"));
    body.push("cvt.u64.u32 %rd_tmp, %r_lc;".into());
    body.push("add.u64 %rd_off, %rd_off, %rd_tmp;".into());
    body.push("add.u64 %rd_ptr, %rd_q, %rd_off;".into());
    if core_matrix {
        emit_core_matrix_k_major_addr(&mut body, "%r_dst_q", "%r_q_addr", "%r_lr", "%r_lc", row_bytes);
    } else {
        body.push("add.u32 %r_dst_q, %r_q_addr, %r_cp_bytes;".into());
    }
    body.push("cp.async.cg.shared.global [%r_dst_q], [%rd_ptr], 16, %r_src_sz;".into());
    body.push(format!("add.u32 %r_cp, %r_cp, {threads};"));
    body.push("bra L_CP_Q;".into());
    body.push("L_CP_Q_DONE:".into());
    body.push("cp.async.commit_group;".into());

    // Initialize online-softmax state `(m, l)` and zero O accumulator.
    if is_bw {
        body.push("mov.f32 %f_m0, 0fFF800000;".into());
        body.push("mov.f32 %f_l0, 0f00000000;".into());
        body.push("setp.lt.u32 %p_tmp, %r_lrow, %r_gcur;".into());
        body.push("and.pred %p_row_act, %p_lrow_ok, %p_tmp;".into());
        if req.has_sinks {
            body.push("setp.eq.u32 %p_sp0, %r_sp, 0;".into());
            body.push("and.pred %p_tmp, %p_sp0, %p_row_act;".into());
            body.push("@!%p_tmp bra L_BW_ASINK;".into());
            body.push("add.u32 %r_gi, %r_gbase, %r_lrow;".into());
            body.push(format!("mad.lo.u32 %r_hq, %r_hkv, {gqa}, %r_gi;"));
            body.push("mul.wide.u32 %rd_off, %r_hq, 4;".into());
            body.push("add.u64 %rd_ptr, %rd_sinks, %rd_off;".into());
            body.push("ld.global.f32 %f_m0, [%rd_ptr];".into());
            body.push("mul.f32 %f_m0, %f_m0, 0f3FB8AA3B;".into());
            body.push("mov.f32 %f_l0, 0f3F800000;".into());
            body.push("L_BW_ASINK:".into());
        }
        // Zero TMEM O columns `[block_kv, block_kv + d)`.
        for i in 0..8 {
            body.push(format!("mov.f32 %f_o{i}, 0f00000000;"));
        }
        for c8 in 0..(d / 8) {
            let off = c8 * 8;
            body.push(format!("add.u32 %r_tcol, %r_tmem_o_row, {off};"));
            body.push("tcgen05.st.sync.aligned.32x32b.x8.b32 [%r_tcol], {%f_o0,%f_o1,%f_o2,%f_o3,%f_o4,%f_o5,%f_o6,%f_o7};".into());
        }
        body.push("tcgen05.wait::st.sync.aligned;".into());
        body.push("tcgen05.fence::before_thread_sync;".into());
        body.push("bar.sync 0;".into());
    } else {
        for (m_r, l_r, row_r, tag) in [
            ("%f_m0", "%f_l0", "%r_row0", "S0"),
            ("%f_m1", "%f_l1", "%r_row1", "S1"),
        ] {
            body.push(format!("mov.f32 {m_r}, 0fFF800000;"));
            body.push(format!("mov.f32 {l_r}, 0f00000000;"));
            if req.has_sinks {
                body.push("setp.eq.u32 %p_sp0, %r_sp, 0;".into());
                body.push(format!("setp.lt.u32 %p_tmp, {row_r}, %r_gcur;"));
                body.push("and.pred %p_tmp, %p_sp0, %p_tmp;".into());
                body.push(format!("@!%p_tmp bra L_ASINK_{tag};"));
                body.push(format!("add.u32 %r_gi, %r_gbase, {row_r};"));
                body.push(format!("mad.lo.u32 %r_hq, %r_hkv, {gqa}, %r_gi;"));
                body.push("mul.wide.u32 %rd_off, %r_hq, 4;".into());
                body.push("add.u64 %rd_ptr, %rd_sinks, %rd_off;".into());
                body.push(format!("ld.global.f32 {m_r}, [%rd_ptr];"));
                body.push(format!("mul.f32 {m_r}, {m_r}, 0f3FB8AA3B;"));
                body.push(format!("mov.f32 {l_r}, 0f3F800000;"));
                body.push(format!("L_ASINK_{tag}:"));
            }
        }
        for i in 0..o_regs {
            body.push(format!("mov.f32 %f_o{i}, 0f00000000;"));
        }
    }

    // The tiles of keys and values of the split, `%r_kstart` to `%r_kend`.
    body.push("max.u32 %r_tiles, %r_kend, %r_kstart;".into());
    body.push("sub.u32 %r_tiles, %r_tiles, %r_kstart;".into());
    body.push(format!("add.u32 %r_tiles, %r_tiles, {};", block_kv - 1));
    body.push(format!("div.u32 %r_tiles, %r_tiles, {block_kv};"));
    let ring = StepRing {
        stages: plan.stages,
        stage_stride,
        steps: "%r_tiles",
        smem: "%r_ring",
        refills: tiles_in_window(req.mask, 1, u64::from(splits) * u64::from(block_kv)) > plan.stages,
    };
    let load = |body: &mut Vec<String>, tile: &str, suffix: &str| {
        emit_stage_decode_kv_tile(
            body,
            d,
            block_kv,
            h_kv,
            is_paged,
            plan.page_size,
            spec.kv_head_major_pages,
            core_matrix,
            threads,
            tile,
            suffix,
        );
    };
    let enter = |body: &mut Vec<String>| {
        body.push(format!("mad.lo.u32 %r_kbase, %r_kidx, {block_kv}, %r_kstart;"));
        if is_paged {
            body.push(format!("mad.lo.u32 %r_kval_addr, %r_stage, {}, %r_smem_base;", block_kv * 2));
            body.push("add.u32 %r_kval_addr, %r_kval_addr, 128;".into());
        }
    };
    let copies = Copies::CpAsync { tensor_cores: core_matrix };

    if is_bw {
        let idesc_qk = encode_tcgen05_idesc(req.dtype, tile_m, block_kv);
        let idesc_pv = encode_tcgen05_idesc_major(req.dtype, tile_m, d, false, true);
        let k_major = |row_bytes: u32| {
            let (lbo, sbo) = core_matrix_lbo_sbo(row_bytes, false);
            encode_tcgen05_smem_desc(0, lbo, sbo, 0, SwizzleMode::None)
        };
        let desc_qk_hi = k_major(row_bytes);
        let desc_p_hi = k_major(block_kv * 2);
        let (v_lbo, v_sbo) = swizzle_mn_major_lbo_sbo(SwizzleMode::None, block_kv);
        let desc_v_hi = encode_tcgen05_smem_desc(0, v_lbo, v_sbo, 0, SwizzleMode::None);
        let tc_kind = req.dtype.tcgen05_kind();
        // QK^T -> TMEM[0..block_kv)
        let scores = |body: &mut Vec<String>| {
            body.push(format!("mov.b32 %r_idesc, {idesc_qk};"));
            for ks in 0..qk_steps {
                let off = ks * 256;
                body.push(format!("add.u32 %r_da, %r_q_addr, {off};"));
                body.push("shr.u32 %r_da, %r_da, 4;".into());
                body.push("and.b32 %r_da, %r_da, 0x3FFF;".into());
                body.push("cvt.u64.u32 %rd_da, %r_da;".into());
                body.push(format!("or.b64 %rd_da, %rd_da, {desc_qk_hi};"));
                body.push(format!("add.u32 %r_db, %r_sbase, {off};"));
                body.push("shr.u32 %r_db, %r_db, 4;".into());
                body.push("and.b32 %r_db, %r_db, 0x3FFF;".into());
                body.push("cvt.u64.u32 %rd_db, %r_db;".into());
                body.push(format!("or.b64 %rd_db, %rd_db, {desc_qk_hi};"));
                if ks == 0 {
                    body.push("setp.ne.u32 %p_acc, %r_tid, %r_tid;".into()); // false
                } else {
                    body.push("setp.eq.u32 %p_acc, %r_tid, %r_tid;".into()); // true
                }
                body.push(format!(
                    "tcgen05.mma.cta_group::1.{tc_kind} [%r_tmem], %rd_da, %rd_db, %r_idesc, %p_acc;"
                ));
            }
        };
        let weigh = |body: &mut Vec<String>| {
            enter(body);
            // Row-wise online softmax from TMEM S -> warp-skipped TMEM O rescale -> store P SMEM.
            body.push("mov.f32 %f_rmax, 0fFF800000;".into());
            if keep_s_in_regs {
                for c8 in 0..(block_kv / 8) {
                    let off = c8 * 8;
                    let regs = (0..8u32)
                        .map(|j| format!("%f_s{}", off + j))
                        .collect::<Vec<_>>()
                        .join(", ");
                    body.push(format!("add.u32 %r_tcol, %r_tmem_row, {off};"));
                    body.push(format!(
                        "tcgen05.ld.sync.aligned.32x32b.x8.b32 {{{regs}}}, [%r_tcol];"
                    ));
                }
                body.push("tcgen05.wait::ld.sync.aligned;".into());
                for col in 0..block_kv {
                    let sr = format!("%f_s{col}");
                    if is_paged {
                        body.push(format!("ld.shared.u16 %r_kval, [%r_kval_addr + {}];", col * 2));
                        body.push("setp.ne.u32 %p_mask, %r_kval, 0;".into());
                    } else {
                        body.push(format!("add.u32 %r_ktok, %r_kbase, {col};"));
                        body.push("setp.lt.u32 %p_mask, %r_ktok, %r_kend;".into());
                    }
                    if req.softcap {
                        emit_softcap_tanh_f32(body, &sr, None, req.accurate);
                    } else {
                        body.push(format!("mul.f32 {sr}, {sr}, %f_scale;"));
                    }
                    body.push(format!("selp.f32 {sr}, {sr}, 0fFF800000, %p_mask;"));
                    body.push(format!("max.f32 %f_rmax, %f_rmax, {sr};"));
                }
            } else {
                for c8 in 0..(block_kv / 8) {
                    let off = c8 * 8;
                    body.push(format!("add.u32 %r_tcol, %r_tmem_row, {off};"));
                    body.push("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%f_s0,%f_s1,%f_s2,%f_s3,%f_s4,%f_s5,%f_s6,%f_s7}, [%r_tcol];".into());
                    body.push("tcgen05.wait::ld.sync.aligned;".into());
                    for j in 0..8u32 {
                        let col = off + j;
                        if is_paged {
                            body.push(format!("ld.shared.u16 %r_kval, [%r_kval_addr + {}];", col * 2));
                            body.push("setp.ne.u32 %p_mask, %r_kval, 0;".into());
                        } else {
                            body.push(format!("add.u32 %r_ktok, %r_kbase, {col};"));
                            body.push("setp.lt.u32 %p_mask, %r_ktok, %r_kend;".into());
                        }
                        if req.softcap {
                            emit_softcap_tanh_f32(body, &format!("%f_s{j}"), None, req.accurate);
                        } else {
                            body.push(format!("mul.f32 %f_s{j}, %f_s{j}, %f_scale;"));
                        }
                        body.push(format!("selp.f32 %f_s{j}, %f_s{j}, 0fFF800000, %p_mask;"));
                        body.push(format!("max.f32 %f_rmax, %f_rmax, %f_s{j};"));
                    }
                }
            }
            body.push("max.f32 %f_mnew, %f_m0, %f_rmax;".into());
            body.push("setp.eq.f32 %p_allm, %f_mnew, 0fFF800000;".into());
            body.push("sub.f32 %f_al0, %f_m0, %f_mnew;".into());
            body.push("selp.f32 %f_al0, 0f00000000, %f_al0, %p_allm;".into());
            body.push(format!("{ex2} %f_al0, %f_al0;"));
            body.push("mul.f32 %f_l0, %f_l0, %f_al0;".into());
            body.push("setp.ne.f32 %p_rescale, %f_mnew, %f_m0;".into());
            body.push("vote.sync.ballot.b32 %r_ballot, %p_rescale, 0xffffffff;".into());
            body.push("setp.eq.u32 %p_skip_o, %r_ballot, 0;".into());
            body.push("mov.f32 %f_m0, %f_mnew;".into());

            // Rescale TMEM O[local_q, 0..D] by `%f_al0`, skipped warp-convergently when unchanged.
            body.push("@%p_skip_o bra L_DEC_SKIP_O_RESCALE;".into());
            for c8 in 0..(d / 8) {
                let off = c8 * 8;
                body.push(format!("add.u32 %r_tcol, %r_tmem_o_row, {off};"));
                body.push("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%f_o0,%f_o1,%f_o2,%f_o3,%f_o4,%f_o5,%f_o6,%f_o7}, [%r_tcol];".into());
                body.push("tcgen05.wait::ld.sync.aligned;".into());
                for j in 0..8 {
                    body.push(format!("mul.f32 %f_o{j}, %f_o{j}, %f_al0;"));
                }
                body.push("tcgen05.st.sync.aligned.32x32b.x8.b32 [%r_tcol], {%f_o0,%f_o1,%f_o2,%f_o3,%f_o4,%f_o5,%f_o6,%f_o7};".into());
                // The next chunk loads into the source registers.
                body.push("tcgen05.wait::st.sync.aligned;".into());
            }
            body.push("L_DEC_SKIP_O_RESCALE:".into());

            // Pass 2: `P = ex2(s - mnew)` -> pack into core-matrix SMEM `smem_p`.
            for c8 in 0..(block_kv / 8) {
                let off = c8 * 8;
                let s_base = if keep_s_in_regs { off } else { 0 };
                if !keep_s_in_regs {
                    body.push(format!("add.u32 %r_tcol, %r_tmem_row, {off};"));
                    body.push("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%f_s0,%f_s1,%f_s2,%f_s3,%f_s4,%f_s5,%f_s6,%f_s7}, [%r_tcol];".into());
                    body.push("tcgen05.wait::ld.sync.aligned;".into());
                    for j in 0..8u32 {
                        let col = off + j;
                        if is_paged {
                            body.push(format!("ld.shared.u16 %r_kval, [%r_kval_addr + {}];", col * 2));
                            body.push("setp.ne.u32 %p_mask, %r_kval, 0;".into());
                        } else {
                            body.push(format!("add.u32 %r_ktok, %r_kbase, {col};"));
                            body.push("setp.lt.u32 %p_mask, %r_ktok, %r_kend;".into());
                        }
                        if req.softcap {
                            emit_softcap_tanh_f32(body, &format!("%f_s{j}"), None, req.accurate);
                        } else {
                            body.push(format!("mul.f32 %f_s{j}, %f_s{j}, %f_scale;"));
                        }
                        body.push(format!("sub.f32 %f_tmp, %f_s{j}, %f_m0;"));
                        body.push(format!("{ex2} %f_tmp, %f_tmp;"));
                        body.push(format!("selp.f32 %f_s{j}, %f_tmp, 0f00000000, %p_mask;"));
                        body.push(format!("add.f32 %f_l0, %f_l0, %f_s{j};"));
                    }
                } else {
                    for j in 0..8u32 {
                        let sr = format!("%f_s{}", s_base + j);
                        body.push(format!("sub.f32 %f_tmp, {sr}, %f_m0;"));
                        body.push("selp.f32 %f_tmp, 0fFF800000, %f_tmp, %p_allm;".into());
                        body.push(format!("{ex2} {sr}, %f_tmp;"));
                        body.push(format!("add.f32 %f_l0, %f_l0, {sr};"));
                    }
                }
                for pair in 0..4u32 {
                    let lo = s_base + pair * 2;
                    let hi = lo + 1;
                    body.push(format!("{pack_op} %r_pk{pair}, %f_s{hi}, %f_s{lo};"));
                }
                body.push(format!("mov.u32 %r_pcolb, {};", off * 2));
                emit_core_matrix_k_major_addr(
                    body,
                    "%r_dst_p",
                    "%r_p_addr",
                    "%r_lrow",
                    "%r_pcolb",
                    block_kv * 2,
                );
                body.push("@%p_lrow_ok st.shared.v4.b32 [%r_dst_p], {%r_pk0, %r_pk1, %r_pk2, %r_pk3};".into());
            }
        };
        // PV -> accumulate into TMEM O `[block_kv, block_kv + D)`
        let values = |body: &mut Vec<String>| {
            body.push(format!("add.u32 %r_v_addr, %r_sbase, {kv_tile_bytes};"));
            body.push(format!("mov.b32 %r_idesc, {idesc_pv};"));
            for ks in 0..pv_steps {
                let off = ks * 256;
                body.push(format!("add.u32 %r_da, %r_p_addr, {off};"));
                body.push("shr.u32 %r_da, %r_da, 4;".into());
                body.push("and.b32 %r_da, %r_da, 0x3FFF;".into());
                body.push("cvt.u64.u32 %rd_da, %r_da;".into());
                body.push(format!("or.b64 %rd_da, %rd_da, {desc_p_hi};"));
                body.push(format!("add.u32 %r_db, %r_v_addr, {off};"));
                body.push("shr.u32 %r_db, %r_db, 4;".into());
                body.push("and.b32 %r_db, %r_db, 0x3FFF;".into());
                body.push("cvt.u64.u32 %rd_db, %r_db;".into());
                body.push(format!("or.b64 %rd_db, %rd_db, {desc_v_hi};"));
                body.push("setp.eq.u32 %p_acc, %r_tid, %r_tid;".into());
                body.push(format!(
                    "tcgen05.mma.cta_group::1.{tc_kind} [%r_tmem_o], %rd_da, %rd_db, %r_idesc, %p_acc;"
                ));
            }
        };
        let bars = TurnBarriers { scored: "%r_bar_qk", valued: "%r_bar_pv" };
        let turn = Turn { scores: &scores, weigh: &weigh, values: &values };
        emit_overlapped_ring(&mut body, ring, bars, None, "L_TC_KV_DONE", &load, turn);
    } else if is_hopper {
        let step = |body: &mut Vec<String>| {
            enter(body);
            body.push("mov.u32 %r_k_addr, %r_sbase;".into());
            body.push(format!("add.u32 %r_v_addr, %r_sbase, {kv_tile_bytes};"));
            let dtype_ptx = req.dtype.ptx_elem();
            let (lbo, sbo) = core_matrix_lbo_sbo(row_bytes, false);
            let desc_qk_hi = encode_smem_matrix_desc(0, lbo, sbo, 0, SwizzleMode::None);
            let (v_lbo, v_sbo) = swizzle_mn_major_lbo_sbo(SwizzleMode::None, block_kv);
            let desc_v_hi = encode_smem_matrix_desc(0, v_lbo, v_sbo, 0, SwizzleMode::None);
            let s_tuple = (0..s_regs).map(|i| format!("%f_s{i}")).collect::<Vec<_>>().join(", ");
            let o_tuple = (0..o_regs).map(|i| format!("%f_o{i}")).collect::<Vec<_>>().join(", ");

            for i in 0..s_regs {
                body.push(format!("mov.f32 %f_s{i}, 0f00000000;"));
            }
            body.push("wgmma.fence.sync.aligned;".into());
            for ks in 0..qk_steps {
                let off = ks * 256;
                body.push(format!("add.u32 %r_da, %r_q_addr, {off};"));
                body.push("shr.u32 %r_da, %r_da, 4;".into());
                body.push("and.b32 %r_da, %r_da, 0x3FFF;".into());
                body.push("cvt.u64.u32 %rd_da, %r_da;".into());
                body.push(format!("or.b64 %rd_da, %rd_da, {desc_qk_hi};"));
                body.push(format!("add.u32 %r_db, %r_k_addr, {off};"));
                body.push("shr.u32 %r_db, %r_db, 4;".into());
                body.push("and.b32 %r_db, %r_db, 0x3FFF;".into());
                body.push("cvt.u64.u32 %rd_db, %r_db;".into());
                body.push(format!("or.b64 %rd_db, %rd_db, {desc_qk_hi};"));
                body.push(format!(
                    "wgmma.mma_async.sync.aligned.m64n{block_kv}k16.f32.{dtype_ptx}.{dtype_ptx} {{{s_tuple}}}, %rd_da, %rd_db, 1, 1, 1, 0, 0;"
                ));
            }
            body.push("wgmma.commit_group.sync.aligned;".into());
            body.push("wgmma.wait_group.sync.aligned 0;".into());

            emit_tc_two_row_decode_softmax_and_pack_p(
                body, req, is_paged, s_groups, o_groups, pv_steps, pack_op, ex2,
            );

            body.push("wgmma.fence.sync.aligned;".into());
            for ks in 0..pv_steps {
                let off = ks * 256;
                let p0 = ks * 4;
                let p_regs_str = format!("{{%r_p{p0}, %r_p{}, %r_p{}, %r_p{}}}", p0 + 1, p0 + 2, p0 + 3);
                body.push(format!("add.u32 %r_db, %r_v_addr, {off};"));
                body.push("shr.u32 %r_db, %r_db, 4;".into());
                body.push("and.b32 %r_db, %r_db, 0x3FFF;".into());
                body.push("cvt.u64.u32 %rd_db, %r_db;".into());
                body.push(format!("or.b64 %rd_db, %rd_db, {desc_v_hi};"));
                body.push(format!(
                    "wgmma.mma_async.sync.aligned.m64n{d}k16.f32.{dtype_ptx}.{dtype_ptx} {{{o_tuple}}}, {p_regs_str}, %rd_db, 1, 1, 1, 1;"
                ));
            }
            body.push("wgmma.commit_group.sync.aligned;".into());
            body.push("wgmma.wait_group.sync.aligned 0;".into());
        };
        emit_shared_ring(&mut body, ring, copies, "L_TC_KV_DONE", &load, &step, &|_| {});
    } else {
        let step = |body: &mut Vec<String>| {
            enter(body);
            body.push("mov.u32 %r_k_addr, %r_sbase;".into());
            body.push(format!("add.u32 %r_v_addr, %r_sbase, {kv_tile_bytes};"));
            // SM120 / Ampere / Ada: 4 warps × 16 rows `ldmatrix` + `mma.sync.aligned.m16n8k16`.
            let dtype_ptx = req.dtype.ptx_elem();
            for i in 0..s_regs {
                body.push(format!("mov.f32 %f_s{i}, 0f00000000;"));
            }
            body.push("and.b32 %r_lm_arow, %r_lane, 15;".into());
            body.push("and.b32 %r_lm_acol, %r_lane, 16;".into());
            body.push("and.b32 %r_lm_brow, %r_lane, 7;".into());
            body.push("and.b32 %r_lm_bcol, %r_lane, 8;".into());
            body.push("shl.b32 %r_lm_bcol, %r_lm_bcol, 1;".into());
            body.push("mad.lo.u32 %r_q_wrow, %r_warp, 16, %r_lm_arow;".into());
            for ks in 0..qk_steps {
                let k_byte = ks * 32;
                body.push(format!("mad.lo.u32 %r_ld, %r_q_wrow, {row_bytes}, %r_lm_acol;"));
                body.push(format!("add.u32 %r_ld, %r_ld, {k_byte};"));
                body.push("add.u32 %r_ld, %r_q_addr, %r_ld;".into());
                body.push("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r_a0, %r_a1, %r_a2, %r_a3}, [%r_ld];".into());
                for g in 0..s_groups {
                    let s0 = g * 4;
                    body.push(format!("add.u32 %r_k_r, %r_lm_brow, {};", g * 8));
                    body.push(format!("mad.lo.u32 %r_ld, %r_k_r, {row_bytes}, %r_lm_bcol;"));
                    body.push(format!("add.u32 %r_ld, %r_ld, {k_byte};"));
                    body.push("add.u32 %r_ld, %r_k_addr, %r_ld;".into());
                    body.push("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%r_b0, %r_b1}, [%r_ld];".into());
                    body.push(format!(
                        "mma.sync.aligned.m16n8k16.row.col.f32.{dtype_ptx}.{dtype_ptx}.f32 {{%f_s{s0}, %f_s{}, %f_s{}, %f_s{}}}, {{%r_a0, %r_a1, %r_a2, %r_a3}}, {{%r_b0, %r_b1}}, {{%f_s{s0}, %f_s{}, %f_s{}, %f_s{}}};",
                        s0 + 1, s0 + 2, s0 + 3, s0 + 1, s0 + 2, s0 + 3
                    ));
                }
            }
            emit_tc_two_row_decode_softmax_and_pack_p(
                body, req, is_paged, s_groups, o_groups, pv_steps, pack_op, ex2,
            );
            for ks in 0..pv_steps {
                let p0 = ks * 4;
                body.push(format!("add.u32 %r_k_r, %r_lm_arow, {};", ks * 16));
                for g in 0..o_groups {
                    let o0 = g * 4;
                    body.push(format!("mad.lo.u32 %r_ld, %r_k_r, {row_bytes}, {};", g * 16));
                    body.push("add.u32 %r_ld, %r_v_addr, %r_ld;".into());
                    body.push("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%r_b0, %r_b1}, [%r_ld];".into());
                    body.push(format!(
                        "mma.sync.aligned.m16n8k16.row.col.f32.{dtype_ptx}.{dtype_ptx}.f32 {{%f_o{o0}, %f_o{}, %f_o{}, %f_o{}}}, {{%r_p{p0}, %r_p{}, %r_p{}, %r_p{}}}, {{%r_b0, %r_b1}}, {{%f_o{o0}, %f_o{}, %f_o{}, %f_o{}}};",
                        o0 + 1, o0 + 2, o0 + 3, p0 + 1, p0 + 2, p0 + 3, o0 + 1, o0 + 2, o0 + 3
                    ));
                }
            }
        };
        emit_shared_ring(&mut body, ring, copies, "L_TC_KV_DONE", &load, &step, &|_| {});
    }

    // Epilogue: normalize O / l and write either FP32 partial OR direct narrow `io_dtype` output.
    body.push("L_TC_KV_DONE:".into());
    // Without a tile nothing waited for the queries.
    body.push("cp.async.wait_group 0;".into());
    if is_bw {
        let mut drained = 0;
        body.push("tcgen05.fence::after_thread_sync;".into());
        body.push("setp.gt.f32 %p_pos, %f_l0, 0f00000000;".into());
        body.push("selp.f32 %f_den, %f_l0, 0f3F800000, %p_pos;".into());
        if req.accurate {
            body.push("div.rn.f32 %f_invl, 0f3F800000, %f_den;".into());
        } else {
            body.push("rcp.approx.ftz.f32 %f_invl, %f_den;".into());
        }
        body.push("selp.f32 %f_invl, %f_invl, 0f00000000, %p_pos;".into());
        body.push("lg2.approx.f32 %f_tmp, %f_den;".into());
        body.push("add.f32 %f_lse, %f_m0, %f_tmp;".into());
        body.push("selp.f32 %f_lse, %f_lse, 0fFF800000, %p_pos;".into());

        body.push("add.u32 %r_gi, %r_gbase, %r_lrow;".into());
        body.push(format!("mad.lo.u32 %r_hq, %r_hkv, {gqa}, %r_gi;"));
        body.push(format!("mad.lo.u32 %r_bh, %r_b, {h_q}, %r_hq;"));
        if is_direct {
            body.push("@!%p_row_act bra L_BW_LSE_SKIP;".into());
            body.push("mul.wide.u32 %rd_off, %r_bh, 4;".into());
            body.push("add.u64 %rd_ptr, %rd_plse, %rd_off;".into());
            body.push("st.global.f32 [%rd_ptr], %f_lse;".into());
            body.push("L_BW_LSE_SKIP:".into());
            body.push(format!("mul.wide.u32 %rd_orow, %r_bh, {row_bytes};"));
            body.push("add.u64 %rd_orow, %rd_po, %rd_orow;".into());
        } else {
            emit_row(&mut body, "%r_bh", &[(&splits.to_string(), "%r_sp")]);
            body.push("@!%p_row_act bra L_BW_LSE_SKIP;".into());
            emit_row_address(&mut body, "%rd_ptr", "%rd_plse", 4);
            body.push("st.global.f32 [%rd_ptr], %f_lse;".into());
            body.push("L_BW_LSE_SKIP:".into());
            emit_row_address(&mut body, "%rd_orow", "%rd_po", u64::from(d * 4));
        }
        for c8 in 0..(d / 8) {
            let off = c8 * 8;
            body.push(format!("add.u32 %r_tcol, %r_tmem_o_row, {off};"));
            body.push("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%f_o0,%f_o1,%f_o2,%f_o3,%f_o4,%f_o5,%f_o6,%f_o7}, [%r_tcol];".into());
            body.push("tcgen05.wait::ld.sync.aligned;".into());
            drained = body.len();
            body.push(format!("@!%p_row_act bra L_BW_ST_{c8};"));
            for j in 0..8 {
                body.push(format!("mul.f32 %f_o{j}, %f_o{j}, %f_invl;"));
            }
            if is_direct {
                for pair in 0..4u32 {
                    let lo = pair * 2;
                    let hi = lo + 1;
                    body.push(format!("{pack_op} %r_pk{pair}, %f_o{hi}, %f_o{lo};"));
                }
                body.push(format!("add.u64 %rd_ptr, %rd_orow, {};", off * 2));
                body.push("st.global.v4.b32 [%rd_ptr], {%r_pk0, %r_pk1, %r_pk2, %r_pk3};".into());
            } else {
                body.push(format!("add.u64 %rd_ptr, %rd_orow, {};", off * 4));
                body.push("st.global.v4.f32 [%rd_ptr], {%f_o0, %f_o1, %f_o2, %f_o3};".into());
                body.push(format!("add.u64 %rd_ptr, %rd_orow, {};", (off + 4) * 4));
                body.push("st.global.v4.f32 [%rd_ptr], {%f_o4, %f_o5, %f_o6, %f_o7};".into());
            }
            body.push(format!("L_BW_ST_{c8}:"));
        }
        // The last stores do not hold tensor memory up: the last group frees it, an earlier one lets the next
        // group write it.
        if one_group {
            insert_tmem_free(&mut body, drained, ("%r_tmem", plan.tmem_columns), 1, "%p_w0");
        } else {
            let mut release = Vec::new();
            emit_tmem_barrier(&mut release, 1);
            body.splice(drained..drained, release);
        }
    } else {
        // Hopper / SM120 / Ampere / Ada Table-139 2-row epilogue.
        body.push("shl.b32 %r_c2, %r_clane, 1;".into());
        for (ri, row_r, m_r, l_r, inv_r) in [
            (0usize, "%r_row0", "%f_m0", "%f_l0", "%f_inv0"),
            (1usize, "%r_row1", "%f_m1", "%f_l1", "%f_inv1"),
        ] {
            body.push(format!("setp.lt.u32 %p_row_act, {row_r}, %r_gcur;"));
            body.push(format!("setp.gt.f32 %p_pos, {l_r}, 0f00000000;"));
            body.push(format!("selp.f32 %f_den, {l_r}, 0f3F800000, %p_pos;"));
            if req.accurate {
                body.push(format!("div.rn.f32 {inv_r}, 0f3F800000, %f_den;"));
            } else {
                body.push(format!("rcp.approx.ftz.f32 {inv_r}, %f_den;"));
            }
            body.push(format!("selp.f32 {inv_r}, {inv_r}, 0f00000000, %p_pos;"));
            body.push("lg2.approx.f32 %f_tmp, %f_den;".into());
            body.push(format!("add.f32 %f_lse, {m_r}, %f_tmp;"));
            body.push("selp.f32 %f_lse, %f_lse, 0fFF800000, %p_pos;".into());
            body.push(format!("add.u32 %r_gi, %r_gbase, {row_r};"));
            body.push(format!("mad.lo.u32 %r_hq, %r_hkv, {gqa}, %r_gi;"));
            body.push(format!("mad.lo.u32 %r_bh, %r_b, {h_q}, %r_hq;"));
            let split = splits.to_string();
            let of_split = [(split.as_str(), "%r_sp")];
            emit_row(&mut body, "%r_bh", if is_direct { &[] } else { &of_split });
            body.push("setp.eq.u32 %p_c0, %r_clane, 0;".into());
            body.push("and.pred %p_tmp, %p_row_act, %p_c0;".into());
            body.push(format!("@!%p_tmp bra L_T2_LSE_{ri};"));
            emit_row_address(&mut body, "%rd_ptr", "%rd_plse", 4);
            body.push("st.global.f32 [%rd_ptr], %f_lse;".into());
            body.push(format!("L_T2_LSE_{ri}:"));
            body.push(format!("@!%p_row_act bra L_T2_ROW_{ri};"));
            emit_row_address(&mut body, "%rd_orow", "%rd_po", u64::from(if is_direct { row_bytes } else { d * 4 }));
            for g in 0..o_groups {
                let r_lo = g * 4 + (ri as u32) * 2;
                let r_hi = r_lo + 1;
                body.push(format!("mul.f32 %f_tmp, %f_o{r_lo}, {inv_r};"));
                body.push(format!("mul.f32 %f_tmp2, %f_o{r_hi}, {inv_r};"));
                body.push(format!("add.u32 %r_col, %r_c2, {};", g * 8));
                if is_direct {
                    body.push(format!("{pack_op} %r_pk0, %f_tmp2, %f_tmp;"));
                    body.push("mul.wide.u32 %rd_off, %r_col, 2;".into());
                    body.push("add.u64 %rd_ptr, %rd_orow, %rd_off;".into());
                    body.push("st.global.b32 [%rd_ptr], %r_pk0;".into());
                } else {
                    body.push("mul.wide.u32 %rd_off, %r_col, 4;".into());
                    body.push("add.u64 %rd_ptr, %rd_orow, %rd_off;".into());
                    body.push("st.global.f32 [%rd_ptr], %f_tmp;".into());
                    body.push("st.global.f32 [%rd_ptr + 4], %f_tmp2;".into());
                }
            }
            body.push(format!("L_T2_ROW_{ri}:"));
        }
    }

    body.push("bar.sync 0;".into());
    body.push(format!("add.u32 %r_gbase, %r_gbase, {tile_m};"));
    body.push("bra L_TC_GQA_GRP;".into());

    body.push("L_TC_CLEANUP:".into());
    if is_bw && !one_group {
        body.push("tcgen05.fence::before_thread_sync;".into());
        body.push("bar.sync 0;".into());
        body.push("@!%p_w0 bra L_EXIT;".into());
        body.push("tcgen05.fence::after_thread_sync;".into());
        body.push(format!(
            "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r_tmem, {};",
            plan.tmem_columns
        ));
    }
    body.push("L_EXIT:".into());
    if req.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let mut reg_decls = with_ring_registers(vec![
        PtxRegDecl::named(
            PtxType::Pred,
            &[
                "%p_oob", "%p_tmp", "%p_gdone", "%p_cp_done", "%p_qin", "%p_kin", "%p_sp0",
                "%p_kdone", "%p_wrap", "%p_mask", "%p_allm", "%p_pos", "%p_row_act", "%p_w0", "%p_t0",
                "%p_lrow_ok", "%p_acc", "%p_wait", "%p_c0", "%p_rescale", "%p_skip_o",
            ],
        ),
        PtxRegDecl::named(
            PtxType::B32,
            &[
                "%b_shfl_in", "%b_shfl_out", "%r_idesc", "%r_tmem", "%r_tmem_o", "%r_pk0",
                "%r_pk1", "%r_pk2", "%r_pk3", "%r_a0", "%r_a1", "%r_a2", "%r_a3", "%r_b0", "%r_b1",
                "%r_ballot",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_B", "%r_Sq", "%r_kv_str", "%r_max_pg", "%r_num_pg", "%r_tid", "%r_lane",
                "%r_warp", "%r_sp", "%r_bkv", "%r_qi", "%r_b", "%r_hkv", "%r_smem_base",
                "%r_q_addr", "%r_k_addr", "%r_v_addr", "%r_p_addr", "%r_kval_addr", "%r_kval",
                "%r_soff", "%r_saddr", "%r_bar_qk", "%r_bar_pv",
                "%r_taddr", "%r_tmem_row", "%r_tmem_o_row", "%r_tcol",
                "%r_lrow", "%r_par", "%r_grp", "%r_clane", "%r_row0", "%r_row1", "%r_kv_len",
                "%r_klo", "%r_khi", "%r_tmp", "%r_qpos", "%r_span", "%r_sp_sz", "%r_kstart",
                "%r_kend", "%r_gbase", "%r_gcur", "%r_gi", "%r_hq", "%r_qrow", "%r_cp",
                "%r_cp_bytes", "%r_lr", "%r_lc", "%r_src_sz", "%r_dst_q", "%r_dst_k", "%r_dst_v",
                "%r_dst_p", "%r_cm_t", "%r_kbase", "%r_load_kbase", "%r_load_v", "%r_tiles", "%r_ring", "%r_kidx", "%r_stage",
                "%r_sbase", "%r_k", "%r_pidx", "%r_poff",
                "%r_phys_pg", "%r_da", "%r_db", "%r_ktok", "%r_pcolb",
                "%r_bh", "%r_c2", "%r_col", "%r_lm_arow", "%r_lm_acol", "%r_lm_brow",
                "%r_lm_bcol", "%r_q_wrow", "%r_ld", "%r_k_r",
            ],
        ),
        PtxRegDecl::named(PtxType::B64, &["%rd_da", "%rd_db"]),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_q", "%rd_k", "%rd_v", "%rd_lens", "%rd_pt", "%rd_sinks", "%rd_po", "%rd_plse",
                "%rd_smem", "%rd_off", "%rd_ptr", "%rd_row", "%rd_count", "%rd_tmp", "%rd_orow",
            ],
        ),
        PtxRegDecl::bank(PtxType::F32, "%f_s", s_regs),
        PtxRegDecl::bank(PtxType::F32, "%f_o", o_regs),
        PtxRegDecl::named(
            PtxType::F32,
            &[
                "%f_scale", "%f_cap", "%f_cap_log2e", "%f_scale_inv_cap", "%f_m0", "%f_l0",
                "%f_m1", "%f_l1", "%f_rmax", "%f_rmax0", "%f_rmax1", "%f_mnew", "%f_al0",
                "%f_al1", "%f_rsum0", "%f_rsum1", "%f_shfl", "%f_tmp", "%f_tmp2", "%f_den",
                "%f_invl", "%f_inv0", "%f_inv1", "%f_lse", "%f_sc_z", "%f_sc_e", "%f_sc_den",
                "%f_t",
            ],
        ),
    ]);
    if p_regs > 0 {
        reg_decls.push(PtxRegDecl::bank(PtxType::B32, "%r_p", p_regs));
    }

    PtxKernel {
        name: kernel_name,
        params,
        directives: KernelDirectives {
            reqntid: Some([threads, 1, 1]),
            maxntid: None,
            minnctapersm: Some(1),
            reqnctapercluster: None,
        },
        extern_shared_sym: Some("smem_dec".into()),
        reg_decls,
        body: body.into(),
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

/// Shared Table-139 2-row online softmax + register O rescale + register-resident P packing
/// for Hopper `wgmma` and SM120/Ampere/Ada `mma.sync` GQA-packed decode.
#[allow(clippy::too_many_arguments)]
fn emit_tc_two_row_decode_softmax_and_pack_p(
    body: &mut Vec<String>,
    req: AttentionPlanRequest,
    is_paged: bool,
    s_groups: u32,
    o_groups: u32,
    pv_steps: u32,
    pack_op: &str,
    ex2: &str,
) {
    body.push("shl.b32 %r_c2, %r_clane, 1;".into());
    body.push("mov.f32 %f_rmax0, 0fFF800000;".into());
    body.push("mov.f32 %f_rmax1, 0fFF800000;".into());
    for g in 0..s_groups {
        let r0 = g * 4;
        for (cd, top, bot) in [(0u32, r0, r0 + 2), (1u32, r0 + 1, r0 + 3)] {
            if is_paged {
                body.push(format!("add.u32 %r_soff, %r_c2, {};", g * 8 + cd));
                body.push("shl.b32 %r_soff, %r_soff, 1;".into());
                body.push("add.u32 %r_saddr, %r_kval_addr, %r_soff;".into());
                body.push("ld.shared.u16 %r_kval, [%r_saddr];".into());
                body.push("setp.ne.u32 %p_mask, %r_kval, 0;".into());
            } else {
                body.push("add.u32 %r_ktok, %r_kbase, %r_c2;".into());
                if g * 8 + cd > 0 {
                    body.push(format!("add.u32 %r_ktok, %r_ktok, {};", g * 8 + cd));
                }
                body.push("setp.lt.u32 %p_mask, %r_ktok, %r_kend;".into());
            }
            for (si, mr) in [(top, "%f_rmax0"), (bot, "%f_rmax1")] {
                if req.softcap {
                    emit_softcap_tanh_f32(body, &format!("%f_s{si}"), None, req.accurate);
                } else {
                    body.push(format!("mul.f32 %f_s{si}, %f_s{si}, %f_scale;"));
                }
                body.push(format!("selp.f32 %f_s{si}, %f_s{si}, 0fFF800000, %p_mask;"));
                body.push(format!("max.f32 {mr}, {mr}, %f_s{si};"));
            }
        }
    }
    emit_tc_two_row_post_mask_softmax_and_pack_p(body, s_groups, o_groups, pv_steps, pack_op, ex2);
}

/// Emits deterministic FlashDecoding Split-KV Merge kernel:
/// combines `partial_o[BH, Sq, splits, Dv]` + `partial_lse[BH, Sq, splits]` -> `out[BH, Sq, Dv]` + `lse[BH, Sq]`
/// using `LDG.E.128` (`ld.global.v4.f32`) vectorized loads when `Dv % 4 == 0`.
pub fn emit_flash_decode_merge_ptx(
    spec: FlashDecodeSpec,
) -> Result<GeneratedKernel, EmitError<AttentionPlanError>> {
    let facts =
        NvidiaTargetFacts::for_sm(spec.target_sm).map_err(AttentionPlanError::Legalize)?;
    emit_flash_decode_merge_ptx_with_facts(spec, facts)
}

/// Plans deterministic FlashDecoding Split-KV Merge kernel using caller-supplied hardware facts
/// without emitting PTX or running `audit_protocol`.
pub fn plan_flash_decode_merge_with_facts(
    spec: FlashDecodeSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedAttentionKernel, AttentionPlanError> {
    if !matches!(spec.req.kind, AttentionScheduleKind::DecodeMerge)
        || facts.target_sm != spec.target_sm
        || spec.kv_head_major_pages
    {
        return Err(AttentionPlanError::TileUnsupportedOnFamily);
    }
    if spec.req.dtype != spec.io_dtype.to_mma_dtype() {
        return Err(AttentionPlanError::UnsupportedDTypeOnTarget);
    }
    let plan = derive_attention_plan(spec.req, facts)?;
    let req = spec.req;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let threads = plan.threads_per_block;
    let splits = plan.kv_splits;
    let dv = req.value_dim;

    let kernel_name = format!(
        "rime_attn_decode_merge_{}_sp{}_dv{}{}{}_{}",
        spec.io_dtype.tag(),
        splits,
        dv,
        if req.accurate { "_acc" } else { "" },
        if req.uses_pdl { "_pdl" } else { "" },
        arch,
    );

    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let f32_mask = dtype_bit(BufferDType::F32);
    let d_any = DimConstraint::AnyPos;
    let eq_bh = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let eq_sq = DimConstraint::EqArgDim { arg: 0, dim: 1 };
    let eq_dv = DimConstraint::EqArgDim { arg: 0, dim: 3 };

    let params = vec![
        PtxParam { name: "p_po".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_plse".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_lse".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_bh".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
        PtxParam { name: "p_seq_q".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
    ];
    let formal_abi = FormalKernelAbi {
        param_roles: vec![
            FormalParamRole::DeviceArg(0),
            FormalParamRole::DeviceArg(1),
            FormalParamRole::DeviceRet(0),
            FormalParamRole::DeviceRet(1),
            FormalParamRole::ScalarU32,
            FormalParamRole::ScalarU32,
        ],
        scalar_rules: vec![
            ScalarParamRule::Any,
            ScalarParamRule::Any,
            ScalarParamRule::Any,
            ScalarParamRule::Any,
            ScalarParamRule::EqArgDim { arg: 0, dim: 0 },
            ScalarParamRule::EqArgDim { arg: 0, dim: 1 },
        ],
        arg_specs: vec![
            FormalBufferSpec {
                dtype_mask: f32_mask,
                rank: Some(4),
                dims: [d_any, d_any, DimConstraint::Fixed(splits), DimConstraint::Fixed(dv), d_any],
                same_dtype_as_arg: None,
            },
            FormalBufferSpec {
                dtype_mask: f32_mask,
                rank: Some(3),
                dims: [eq_bh, eq_sq, DimConstraint::Fixed(splits), d_any, d_any],
                same_dtype_as_arg: None,
            },
        ],
        ret_specs: vec![
            FormalBufferSpec {
                dtype_mask: io_mask,
                rank: Some(3),
                dims: [eq_bh, eq_sq, eq_dv, d_any, d_any],
                same_dtype_as_arg: None,
            },
            FormalBufferSpec {
                dtype_mask: f32_mask,
                rank: Some(2),
                dims: [eq_bh, eq_sq, d_any, d_any, d_any],
                same_dtype_as_arg: None,
            },
        ],
        scratch_specs: Vec::new(),
        allowed_aliases: Vec::new(),
        zeroed_ret_indices: Vec::new(),
        required_block: [threads, 1, 1],
        required_cluster: [1, 1, 1],
        grid_rules: [
            GridDimRule::EqArgDim { arg: 0, dim: 0 },
            GridDimRule::EqArgDim { arg: 0, dim: 1 },
            GridDimRule::Fixed(1),
        ],
        smem_bytes: plan.smem_bytes,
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
        smem_bytes: plan.smem_bytes,
        tmem_columns: 0,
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
        tmem_columns: 0,
        threads_per_block: threads,
        formal_abi,
        kernel_name,
        params,
    })
}

/// Emits deterministic FlashDecoding Split-KV Merge kernel using caller-supplied hardware facts.
pub fn emit_flash_decode_merge_ptx_with_facts(
    spec: FlashDecodeSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<AttentionPlanError>> {
    let planned = plan_flash_decode_merge_with_facts(spec, facts)?;
    let plan = planned.launch_plan;
    let req = spec.req;
    let elem_bytes = spec.io_dtype.element_bytes();
    let threads = plan.threads_per_block;
    let splits = plan.kv_splits;
    let dv = req.value_dim;
    let vec4 = dv.is_multiple_of(4);
    let ex2 = if req.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };

    let mut body = Vec::with_capacity(224);
    body.push("// Stage 4 deterministic LDG.E.128 FlashDecoding Split-KV LSE merge".into());
    if req.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.push("ld.param.u64 %rd_po, [p_po];".into());
    body.push("cvta.to.global.u64 %rd_po, %rd_po;".into());
    body.push("ld.param.u64 %rd_plse, [p_plse];".into());
    body.push("cvta.to.global.u64 %rd_plse, %rd_plse;".into());
    body.push("ld.param.u64 %rd_out, [p_out];".into());
    body.push("cvta.to.global.u64 %rd_out, %rd_out;".into());
    body.push("ld.param.u64 %rd_lse, [p_lse];".into());
    body.push("cvta.to.global.u64 %rd_lse, %rd_lse;".into());
    body.push("ld.param.u32 %r_BH, [p_bh];".into());
    body.push("ld.param.u32 %r_Sq, [p_seq_q];".into());
    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("mov.u32 %r_bh, %ctaid.x;".into());
    body.push("mov.u32 %r_qi, %ctaid.y;".into());
    body.push("setp.ge.u32 %p_oob, %r_bh, %r_BH;".into());
    body.push("@%p_oob bra L_EXIT;".into());
    body.push("setp.ge.u32 %p_oob, %r_qi, %r_Sq;".into());
    body.push("@%p_oob bra L_EXIT;".into());

    body.push("mov.u64 %rd_smem, smem_mrg;".into());
    body.push("cvt.u32.u64 %r_smem_base, %rd_smem;".into());
    emit_row(&mut body, "%r_bh", &[("%r_Sq", "%r_qi")]);
    emit_row_address(&mut body, "%rd_lse_base", "%rd_plse", u64::from(splits) * 4);

    // The log sums of all splits, each thread loading every `threads`th.
    body.push("mov.u32 %r_s, %r_tid;".into());
    body.push("L_LSE:".into());
    body.push(format!("setp.ge.u32 %p_sdone, %r_s, {splits};"));
    body.push("@%p_sdone bra L_LSEE;".into());
    body.push("mul.wide.u32 %rd_off, %r_s, 4;".into());
    body.push("add.u64 %rd_ptr, %rd_lse_base, %rd_off;".into());
    body.push("ld.global.f32 %f_v, [%rd_ptr];".into());
    body.push("mad.lo.u32 %r_saddr, %r_s, 4, %r_smem_base;".into());
    body.push("st.shared.f32 [%r_saddr], %f_v;".into());
    body.push(format!("add.u32 %r_s, %r_s, {threads};"));
    body.push("bra L_LSE;".into());
    body.push("L_LSEE:".into());
    body.push("bar.sync 0;".into());

    // One thread turns them into weights, in the order of the splits.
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
    body.push("setp.eq.u32 %p_t0, %r_tid, 0;".into());
    body.push("@!%p_t0 bra L_AFTER_W;".into());
    body.push("mov.f32 %f_m, 0fff800000;".into());
    each_split(&mut body, "L_MAX", &["max.f32 %f_m, %f_m, %f_v;"]);
    body.push("mov.f32 %f_sum, 0f00000000;".into());
    let power = format!("{ex2} %f_tmp, %f_tmp;");
    each_split(
        &mut body,
        "L_EXP",
        &[
            "setp.gt.f32 %p_fin, %f_v, 0fff800000;",
            "sub.f32 %f_tmp, %f_v, %f_m;",
            &power,
            "selp.f32 %f_tmp, %f_tmp, 0f00000000, %p_fin;",
            "st.shared.f32 [%r_saddr], %f_tmp;",
            "add.f32 %f_sum, %f_sum, %f_tmp;",
        ],
    );

    body.push("setp.gt.f32 %p_pos, %f_sum, 0f00000000;".into());
    body.push("selp.f32 %f_den, %f_sum, 0f3f800000, %p_pos;".into());
    if req.accurate {
        body.push("div.rn.f32 %f_inv, 0f3f800000, %f_den;".into());
    } else {
        body.push("rcp.approx.ftz.f32 %f_inv, %f_den;".into());
    }
    body.push("selp.f32 %f_inv, %f_inv, 0f00000000, %p_pos;".into());
    body.push("lg2.approx.f32 %f_tmp, %f_den;".into());
    body.push("add.f32 %f_lse, %f_m, %f_tmp;".into());
    body.push("selp.f32 %f_lse, %f_lse, 0fff800000, %p_pos;".into());
    emit_row_address(&mut body, "%rd_ptr", "%rd_lse", 4);
    body.push("st.global.f32 [%rd_ptr], %f_lse;".into());

    each_split(
        &mut body,
        "L_NORM",
        &["mul.f32 %f_v, %f_v, %f_inv;", "st.shared.f32 [%r_saddr], %f_v;"],
    );

    body.push("L_AFTER_W:".into());
    body.push("bar.sync 0;".into());

    emit_row_address(&mut body, "%rd_po_base", "%rd_po", u64::from(splits) * u64::from(dv * 4));
    emit_row_address(&mut body, "%rd_out_base", "%rd_out", u64::from(dv * elem_bytes));

    // Each thread sums some columns over the splits, whose loads for it are under way several at a time. A split of
    // weight 0 may hold anything.
    let width = if vec4 { 4u32 } else { 1 };
    let sums = ["%f_a0", "%f_a1", "%f_a2", "%f_a3"];
    let add_splits = |body: &mut Vec<String>, parts: u32| {
        for j in 0..parts {
            body.push(format!("ld.shared.f32 %f_w{j}, [%r_saddr + {}];", 4 * j));
            let into = if vec4 {
                format!("v4.f32 {{%f_v{j}_0, %f_v{j}_1, %f_v{j}_2, %f_v{j}_3}}")
            } else {
                format!("f32 %f_v{j}_0")
            };
            body.push(format!("ld.global.{into}, [%rd_ptr + {}];", j * dv * 4));
        }
        for j in 0..parts {
            body.push(format!("setp.eq.f32 %p_wzero, %f_w{j}, 0f00000000;"));
            for (c, sum) in sums.iter().enumerate().take(width as usize) {
                body.push(format!("@!%p_wzero fma.rn.f32 {sum}, %f_w{j}, %f_v{j}_{c}, {sum};"));
            }
        }
    };
    body.push("mov.u32 %r_d, %r_tid;".into());
    body.push("L_D:".into());
    body.push(format!("setp.ge.u32 %p_ddone, %r_d, {};", dv / width));
    body.push("@%p_ddone bra L_EXIT;".into());
    for sum in &sums[..width as usize] {
        body.push(format!("mov.f32 {sum}, 0f00000000;"));
    }
    body.push("mov.u32 %r_saddr, %r_smem_base;".into());
    body.push(format!("mul.wide.u32 %rd_off, %r_d, {};", width * 4));
    body.push("add.u64 %rd_ptr, %rd_po_base, %rd_off;".into());
    if splits >= PARTS_MERGED_AT_ONCE {
        body.push("mov.u32 %r_s, 0;".into());
        body.push("L_S:".into());
        add_splits(&mut body, PARTS_MERGED_AT_ONCE);
        body.push(format!("add.u32 %r_saddr, %r_saddr, {};", PARTS_MERGED_AT_ONCE * 4));
        body.push(format!("add.u64 %rd_ptr, %rd_ptr, {};", PARTS_MERGED_AT_ONCE * dv * 4));
        body.push("add.u32 %r_s, %r_s, 1;".into());
        body.push(format!("setp.lt.u32 %p_sdone, %r_s, {};", splits / PARTS_MERGED_AT_ONCE));
        body.push("@%p_sdone bra L_S;".into());
    }
    add_splits(&mut body, splits % PARTS_MERGED_AT_ONCE);
    body.push(format!("mul.wide.u32 %rd_off, %r_d, {};", width * elem_bytes));
    body.push("add.u64 %rd_ptr, %rd_out_base, %rd_off;".into());
    match spec.io_dtype {
        _ if !vec4 => emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_a0", spec.io_dtype),
        ReductionIoDType::F32 => {
            body.push("st.global.v4.f32 [%rd_ptr], {%f_a0, %f_a1, %f_a2, %f_a3};".into());
        }
        ReductionIoDType::Bf16 | ReductionIoDType::F16 => {
            let half = if matches!(spec.io_dtype, ReductionIoDType::Bf16) { "bf16x2" } else { "f16x2" };
            body.push(format!("cvt.rn.{half}.f32 %r_pk0, %f_a1, %f_a0;"));
            body.push(format!("cvt.rn.{half}.f32 %r_pk1, %f_a3, %f_a2;"));
            body.push("st.global.v2.b32 [%rd_ptr], {%r_pk0, %r_pk1};".into());
        }
    }
    body.push(format!("add.u32 %r_d, %r_d, {threads};"));
    body.push("bra L_D;".into());

    body.push("L_EXIT:".into());
    if req.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let reg_decls = vec![
        PtxRegDecl::named(
            PtxType::Pred,
            &["%p_oob", "%p_t0", "%p_sdone", "%p_fin", "%p_pos", "%p_ddone", "%p_wzero"],
        ),
        PtxRegDecl::named(PtxType::B16, &["%h0"]),
        PtxRegDecl::named(PtxType::B32, &["%r_pk0", "%r_pk1"]),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_BH", "%r_Sq", "%r_tid", "%r_bh", "%r_qi", "%r_smem_base", "%r_s",
                "%r_saddr", "%r_d",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_po", "%rd_plse", "%rd_out", "%rd_lse", "%rd_smem", "%rd_lse_base", "%rd_row", "%rd_count", "%rd_off",
                "%rd_ptr", "%rd_po_base", "%rd_out_base",
            ],
        ),
        PtxRegDecl::named(
            PtxType::F32,
            &[
                "%f_m", "%f_v", "%f_sum", "%f_tmp", "%f_den", "%f_inv", "%f_lse", "%f_a0", "%f_a1",
                "%f_a2", "%f_a3",
            ],
        ),
        PtxRegDecl::Named {
            ty: PtxType::F32,
            names: (0..PARTS_MERGED_AT_ONCE)
                .flat_map(|j| (0..width).map(move |c| format!("%f_v{j}_{c}")).chain([format!("%f_w{j}")]))
                .collect(),
        },
    ];

    let kernel = PtxKernel {
        name: planned.kernel_name,
        params: planned.params,
        directives: KernelDirectives {
            reqntid: Some([threads, 1, 1]),
            maxntid: None,
            minnctapersm: Some(2),
            reqnctapercluster: None,
        },
        extern_shared_sym: Some("smem_mrg".into()),
        reg_decls,
        body: body.into(),
    };
    certify_kernel(
        Emitter::DecodeMerge,
        facts,
        planned.isa_plan,
        0,
        kernel,
        planned.formal_abi,
    )
}

#[cfg(test)]
mod plan_only_tests {
    use super::*;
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
            has_sinks: true,
            has_doc_ids: false,
            accurate: false,
            uses_pdl: false,
            requested_block_q: 0,
            requested_block_kv: 0,
            requested_stages: 0,
            requested_splits: 2,
            keeps_probabilities: false,
        };
        let split_spec = FlashDecodeSpec {
            target_sm: sm,
            io_dtype: ReductionIoDType::Bf16,
            req: base_req,
            kv_head_major_pages: false,
        };
        let split_plan = plan_flash_decode_split_kv_with_facts(split_spec, facts).unwrap();
        let split_emit = emit_flash_decode_split_kv_ptx_with_facts(split_spec, facts).unwrap();
        assert_planned_attention_matches_emitted("decode_split_kv", &split_plan, &split_emit);
        assert!(plan_flash_decode_split_kv_with_facts(split_spec, other_facts).is_err());

        let direct_spec = FlashDecodeSpec {
            req: AttentionPlanRequest {
                kind: AttentionScheduleKind::DecodeDirect,
                requested_splits: 1,
                ..base_req
            },
            ..split_spec
        };
        assert_planned_attention_matches_emitted(
            "decode_direct",
            &plan_flash_decode_direct_with_facts(direct_spec, facts).unwrap(),
            &emit_flash_decode_direct_ptx_with_facts(direct_spec, facts).unwrap(),
        );

        let merge_spec = FlashDecodeSpec {
            req: AttentionPlanRequest {
                kind: AttentionScheduleKind::DecodeMerge,
                seq_kv: 1,
                num_q_heads: 1,
                num_kv_heads: 1,
                mask: AttentionMask::Full,
                has_sinks: false,
                requested_splits: 4,
                ..base_req
            },
            ..split_spec
        };
        assert_planned_attention_matches_emitted(
            "decode_merge",
            &plan_flash_decode_merge_with_facts(merge_spec, facts).unwrap(),
            &emit_flash_decode_merge_ptx_with_facts(merge_spec, facts).unwrap(),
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
