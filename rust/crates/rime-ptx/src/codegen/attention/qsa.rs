//! Stage 4 QSA / Sink-Augmented / Packed-Document-Span / Asymmetric-Head-Dim (`D_qk != D_v`)
//! Direct PTX Forward & Q-Stationary Backward Emitters (`sm_80`..`sm_120a`, `#![forbid(unsafe_code)]`).
//!
//! Architecture:
//! - **Tensor-Core QSA Forward & Q-Stationary Backward (`D_qk == D_v`, `Bf16`/`F16`, `Sq >= 16` or
//!   explicit tile request):**
//!   - **Blackwell DC (`sm_100a`/`sm_103a`)**: `tcgen05.mma.cta_group::1` + TMEM (pinning `O` / `dQ`
//!     in TMEM and reusing scratch TMEM sequentially across `S` -> `dP` -> `dV` -> `dK` for 256-col
//!     occupancy on `D=128`, 512-col on `D=256`).
//!   - **Hopper (`sm_90a`)**: cooperative `wgmma.mma_async.sync.aligned.m64nNk16` (RS-mode `PV` in
//!     forward, unified zero-transpose SS-mode across all 5 backward contractions via K-major /
//!     MN-major dual views of core-matrix SMEM).
//!   - **SM120 / Ampere / Ada (`sm_120a`/`sm_80`/`sm_86`/`sm_89`)**: `ldmatrix` (`.x4`, `.x2`,
//!     `.trans`) + `mma.sync.aligned.m16n8k16`.
//!   - **CTA-Level Disjoint-Doc Interval Skip (`has_doc_ids = true`):** computes signed `[q_min, q_max]`
//!     once per CTA and `[k_min, k_max]` per KV tile before staging K/V; skips both `cp.async` and all
//!     tensor-core MMAs whenever `q_max < k_min || k_max < q_min`, with exact per-pair `q_doc == k_doc`
//!     masking on overlapping tiles.
//!   - **Q-Stationary Backward:** pins `dQ` per CTA (zero `dQ` atomics) and accumulates `dK`, `dV`,
//!     and optional `d_sinks` via `red.global.add.f32` into explicitly donated in-place `F32` buffers.
//! - **Vectorized `LDG.E.128` Arbitrary-Dim Path (asymmetric MLA `576/512` & `192/128`, `Tf32`, tiny
//!   `Sq < 16`, or explicit `requested_block_q == 1`):**
//!   Uses 128-bit `ld.global.v4.b32` (`LDG.E.128`) whenever `(D * elem_bytes) % 16 == 0` with exact
//!   scalar fallback for arbitrary unaligned widths.

use rime_facts::TargetSm;

use crate::codegen::abi::{
    AliasRule, DimConstraint, FormalBufferSpec, FormalKernelAbi, FormalParamRole, GridDimRule,
    ScalarParamRule, dtype_bit,
};
use crate::codegen::certify::{EmitError, certify_kernel};
use crate::codegen::ratchet::Emitter;
use crate::codegen::attention::decode::{
    PlannedAttentionKernel, emit_core_matrix_k_major_addr, emit_unpack_ldg128_to_f32,
    legalize_attention_request, tiles_in_window, within_window,
};
use crate::codegen::attention::plan::{
    AttentionLaunchPlan, AttentionPlanError, AttentionPlanRequest,
    AttentionScheduleKind, derive_attention_plan,
};
use crate::codegen::attention::{
    AttentionMask, attention_mask_tag, emit_softcap_prologue_f32, emit_softcap_tanh_f32,
    lanes_of_four,
};
use crate::codegen::gemm::epilogue::emit_tmem_barrier;
use crate::codegen::ir::{
    GeneratedKernel, KernelDirectives, MmaDType, PtxKernel, PtxParam, PtxParamKind,
    PtxRegDecl, PtxType, SwizzleMode, align_up, core_matrix_lbo_sbo, emit_tcgen05_local_row_map,
    encode_smem_matrix_desc, encode_tcgen05_idesc_major, encode_tcgen05_smem_desc,
};
use crate::codegen::legalize::{IsaRequest, NvidiaIsaFamily, NvidiaTargetFacts};
use crate::codegen::prefetch::{
    Copies, StepRing, Turn, TurnBarriers, emit_overlapped_ring, emit_shared_ring, insert_tmem_free,
    with_ring_registers,
};
use crate::codegen::reduction::ReductionIoDType;
use crate::codegen::rows::primitives::{
    ReduceOp, emit_block_reduce_f32, emit_scalar_load_to_f32, emit_scalar_store_from_f32,
    io_to_buffer_dtype,
};
use crate::codegen::tma::{BufferDType, target_reduces_vectors};

/// Complete specification for Stage 4 QSA / sink / packed-doc attention kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QsaAttentionSpec {
    pub target_sm: TargetSm,
    pub io_dtype: ReductionIoDType,
    pub req: AttentionPlanRequest,
}

/// Emits QSA / sink-augmented / packed-doc / asymmetric-dim Forward Attention PTX (`sm_80`..`sm_120a`).
pub fn emit_qsa_attention_fwd_ptx(
    spec: QsaAttentionSpec,
) -> Result<GeneratedKernel, EmitError<AttentionPlanError>> {
    let facts =
        NvidiaTargetFacts::for_sm(spec.target_sm).map_err(AttentionPlanError::Legalize)?;
    emit_qsa_attention_fwd_ptx_with_facts(spec, facts)
}

/// Plans QSA Forward Attention PTX using caller-supplied hardware facts without emitting PTX or
/// running `audit_protocol`.
pub fn plan_qsa_attention_fwd_with_facts(
    spec: QsaAttentionSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedAttentionKernel, AttentionPlanError> {
    if !matches!(spec.req.kind, AttentionScheduleKind::QsaForward)
        || facts.target_sm != spec.target_sm
    {
        return Err(AttentionPlanError::TileUnsupportedOnFamily);
    }
    if spec.req.dtype != spec.io_dtype.to_mma_dtype() {
        return Err(AttentionPlanError::UnsupportedDTypeOnTarget);
    }
    let plan = derive_attention_plan(spec.req, facts)?;
    let req = spec.req;
    let plan = without_idle_stages(req, plan);
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let threads = plan.threads_per_block;
    let dqk = req.head_dim;
    let dv = req.value_dim;
    let h_q = req.num_q_heads;
    let h_kv = req.num_kv_heads;
    let gqa = plan.gqa_ratio;
    let mask_tag = attention_mask_tag(req.mask);
    let tc_tag = if plan.uses_tensor_core {
        format!("_tc_bq{}_bkv{}", plan.block_q, plan.block_kv)
    } else {
        String::new()
    };

    let kernel_name = format!(
        "rime_attn_qsa_fwd{tc_tag}_{}_hkv{}_dqk{}_dv{}_gqa{}_{}{}{}{}{}{}_{}",
        spec.io_dtype.tag(),
        h_kv,
        dqk,
        dv,
        gqa,
        mask_tag,
        if req.has_sinks { "_sink" } else { "" },
        if req.has_doc_ids { "_doc" } else { "" },
        if req.softcap { "_cap" } else { "" },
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
    let eq_skv = DimConstraint::EqArgDim { arg: 1, dim: 1 };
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
            dims: [d_any, d_any, DimConstraint::Fixed(h_q.into()), DimConstraint::Fixed(dqk.into()), d_any],
            same_dtype_as_arg: None,
        },
        FormalBufferSpec {
            dtype_mask: io_mask,
            rank: Some(4),
            dims: [eq_b, d_any, DimConstraint::Fixed(h_kv.into()), eq_dqk, d_any],
            same_dtype_as_arg: Some(0),
        },
        FormalBufferSpec {
            dtype_mask: io_mask,
            rank: Some(4),
            dims: [eq_b, eq_skv, DimConstraint::Fixed(h_kv.into()), DimConstraint::Fixed(dv.into()), d_any],
            same_dtype_as_arg: Some(0),
        },
    ];
    let mut param_roles = vec![
        FormalParamRole::DeviceArg(0),
        FormalParamRole::DeviceArg(1),
        FormalParamRole::DeviceArg(2),
    ];
    let mut scalar_rules = vec![ScalarParamRule::Any; 3];

    if req.has_sinks {
        params.push(PtxParam { name: "p_sinks".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(1), dims: [eq_hq, d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    }
    if req.has_doc_ids {
        params.push(PtxParam { name: "p_q_doc".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        params.push(PtxParam { name: "p_k_doc".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec { dtype_mask: s32_mask, rank: Some(2), dims: [eq_b, eq_sq, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec { dtype_mask: s32_mask, rank: Some(2), dims: [eq_b, eq_skv, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
        scalar_rules.extend([ScalarParamRule::Any, ScalarParamRule::Any]);
    }

    let ret_specs = vec![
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
    ];
    params.extend([
        PtxParam { name: "p_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_lse".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_batch".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
        PtxParam { name: "p_seq_q".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
        PtxParam { name: "p_seq_kv".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
        PtxParam { name: "p_scale_log2e".into(), kind: PtxParamKind::Scalar(PtxType::F32) },
        PtxParam { name: "p_softcap".into(), kind: PtxParamKind::Scalar(PtxType::F32) },
    ]);
    param_roles.extend([
        FormalParamRole::DeviceRet(0),
        FormalParamRole::DeviceRet(1),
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
        ScalarParamRule::EqArgDim { arg: 1, dim: 1 },
        ScalarParamRule::Any,
        ScalarParamRule::Any,
    ]);

    let grid_x = if plan.uses_tensor_core {
        GridDimRule::CeilDivArgDim { arg: 0, dim: 1, div: plan.block_q, mul: 1 }
    } else {
        GridDimRule::EqArgDim { arg: 0, dim: 1 }
    };
    let formal_abi = FormalKernelAbi { param_roles,
    scalar_rules,
    arg_specs,
    ret_specs, scratch_specs: Vec::new(), allowed_aliases: Vec::new(), zeroed_ret_indices: Vec::new(), required_block: [threads, 1, 1],
    required_cluster: [1, 1, 1],
    grid_rules: [
        grid_x,
        GridDimRule::EqArgDim { arg: 0, dim: 0 },
        GridDimRule::Fixed(req.num_q_heads),
    ],
    smem_bytes: plan.smem_bytes,
    subbyte_fp4: false,
    tma_expectations: Vec::new(),
    starts: Default::default(), ptx_blake3: [0u8; 32], };

    let legalize_req = IsaRequest {
        target_sm: spec.target_sm,
        mma_dtype: spec.io_dtype.to_mma_dtype(),
        tile_m: if plan.uses_tensor_core { plan.block_q } else { 16 },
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

/// Emits QSA Forward Attention PTX using caller-supplied hardware facts.
pub fn emit_qsa_attention_fwd_ptx_with_facts(
    spec: QsaAttentionSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<AttentionPlanError>> {
    let planned = plan_qsa_attention_fwd_with_facts(spec, facts)?;
    let plan = planned.launch_plan;
    let kernel = if plan.uses_tensor_core {
        build_tc_qsa_fwd_kernel(spec, plan, planned.kernel_name, planned.params)
    } else {
        build_vec_qsa_fwd_kernel(spec, plan, planned.kernel_name, planned.params)
    };
    certify_kernel(
        Emitter::QsaForward,
        facts,
        planned.isa_plan,
        planned.tmem_columns,
        kernel,
        planned.formal_abi,
    )
}

/// Emits QSA / sink-augmented / packed-doc / asymmetric-dim Backward Attention PTX (`dQ`, `dK`,
/// `dV`, and optional `d_sinks[H]` via exact `d_sink = -sum_q P_sink(q) * D_row(q)`).
pub fn emit_qsa_attention_bwd_ptx(
    spec: QsaAttentionSpec,
) -> Result<GeneratedKernel, EmitError<AttentionPlanError>> {
    let facts =
        NvidiaTargetFacts::for_sm(spec.target_sm).map_err(AttentionPlanError::Legalize)?;
    emit_qsa_attention_bwd_ptx_with_facts(spec, facts)
}

/// Plans QSA Backward Attention PTX using caller-supplied hardware facts without emitting PTX or
/// running `audit_protocol`.
pub fn plan_qsa_attention_bwd_with_facts(
    spec: QsaAttentionSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedAttentionKernel, AttentionPlanError> {
    if !matches!(spec.req.kind, AttentionScheduleKind::QsaBackward)
        || facts.target_sm != spec.target_sm
    {
        return Err(AttentionPlanError::TileUnsupportedOnFamily);
    }
    if spec.req.dtype != spec.io_dtype.to_mma_dtype() {
        return Err(AttentionPlanError::UnsupportedDTypeOnTarget);
    }
    let plan = derive_attention_plan(spec.req, facts)?;
    let req = spec.req;
    let plan = without_idle_stages(req, plan);
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let threads = plan.threads_per_block;
    let dqk = req.head_dim;
    let dv = req.value_dim;
    let h_q = req.num_q_heads;
    let h_kv = req.num_kv_heads;
    let gqa = plan.gqa_ratio;
    let smem_bytes = plan.smem_bytes;
    let mask_tag = attention_mask_tag(req.mask);
    let tc_tag = if plan.uses_tensor_core {
        format!("_tc_bq{}_bkv{}", plan.block_q, plan.block_kv)
    } else {
        String::new()
    };

    let kernel_name = format!(
        "rime_attn_qsa_bwd{tc_tag}_{}_hkv{}_dqk{}_dv{}_gqa{}_{}{}{}{}{}{}_{}",
        spec.io_dtype.tag(),
        h_kv,
        dqk,
        dv,
        gqa,
        mask_tag,
        if req.has_sinks { "_sink" } else { "" },
        if req.has_doc_ids { "_doc" } else { "" },
        if req.softcap { "_cap" } else { "" },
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
    let eq_skv = DimConstraint::EqArgDim { arg: 1, dim: 1 };
    let eq_dv = DimConstraint::EqArgDim { arg: 2, dim: 3 };
    let hkv_dim = DimConstraint::Fixed(h_kv.into());

    let mut params = vec![
        PtxParam { name: "p_q".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_k".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_v".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_o".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_do".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_lse".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
    ];
    let mut arg_specs = vec![
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(4), dims: [d_any, d_any, DimConstraint::Fixed(h_q.into()), DimConstraint::Fixed(dqk.into()), d_any], same_dtype_as_arg: None },
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(4), dims: [eq_b, d_any, hkv_dim, eq_dqk, d_any], same_dtype_as_arg: Some(0) },
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(4), dims: [eq_b, eq_skv, hkv_dim, DimConstraint::Fixed(dv.into()), d_any], same_dtype_as_arg: Some(0) },
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(4), dims: [eq_b, eq_sq, eq_hq, eq_dv, d_any], same_dtype_as_arg: Some(0) },
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(4), dims: [eq_b, eq_sq, eq_hq, eq_dv, d_any], same_dtype_as_arg: Some(0) },
        FormalBufferSpec { dtype_mask: f32_mask, rank: Some(3), dims: [eq_b, eq_hq, eq_sq, d_any, d_any], same_dtype_as_arg: None },
    ];
    let mut param_roles = vec![
        FormalParamRole::DeviceArg(0),
        FormalParamRole::DeviceArg(1),
        FormalParamRole::DeviceArg(2),
        FormalParamRole::DeviceArg(3),
        FormalParamRole::DeviceArg(4),
        FormalParamRole::DeviceArg(5),
    ];
    let mut scalar_rules = vec![ScalarParamRule::Any; 6];

    if req.has_sinks {
        params.push(PtxParam { name: "p_sinks".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(1), dims: [eq_hq, d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    }
    if req.has_doc_ids {
        params.push(PtxParam { name: "p_q_doc".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        params.push(PtxParam { name: "p_k_doc".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec { dtype_mask: s32_mask, rank: Some(2), dims: [eq_b, eq_sq, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec { dtype_mask: s32_mask, rank: Some(2), dims: [eq_b, eq_skv, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
        scalar_rules.extend([ScalarParamRule::Any, ScalarParamRule::Any]);
    }

    let dk_spec = FormalBufferSpec { dtype_mask: f32_mask, rank: Some(4), dims: [eq_b, eq_skv, hkv_dim, eq_dqk, DimConstraint::AnyPos], same_dtype_as_arg: None };
    let dv_spec = FormalBufferSpec { dtype_mask: f32_mask, rank: Some(4), dims: [eq_b, eq_skv, hkv_dim, eq_dv, DimConstraint::AnyPos], same_dtype_as_arg: None };
    let dsinks_spec = FormalBufferSpec { dtype_mask: f32_mask, rank: Some(1), dims: [eq_hq, d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None };
    let dk_in_idx = arg_specs.len() as u8;
    arg_specs.push(dk_spec);
    let dv_in_idx = arg_specs.len() as u8;
    arg_specs.push(dv_spec);
    let mut allowed_aliases = vec![
        AliasRule { arg_index: dk_in_idx, ret_index: 1, required: true },
        AliasRule { arg_index: dv_in_idx, ret_index: 2, required: true },
    ];
    let mut ret_specs = vec![
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(4), dims: [eq_b, eq_sq, eq_hq, eq_dqk, d_any], same_dtype_as_arg: Some(0) },
        dk_spec,
        dv_spec,
    ];
    params.extend([
        PtxParam { name: "p_dq".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_dk".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_dv".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
    ]);
    param_roles.extend([
        FormalParamRole::DeviceRet(0),
        FormalParamRole::DeviceRet(1),
        FormalParamRole::DeviceRet(2),
    ]);
    scalar_rules.extend([ScalarParamRule::Any; 3]);

    if req.has_sinks {
        let dsinks_in_idx = arg_specs.len() as u8;
        arg_specs.push(dsinks_spec);
        allowed_aliases.push(AliasRule {
            arg_index: dsinks_in_idx,
            ret_index: 3,
            required: true,
        });
        params.push(PtxParam { name: "p_dsinks".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(3));
        ret_specs.push(dsinks_spec);
        scalar_rules.push(ScalarParamRule::Any);
    }

    params.extend([
        PtxParam { name: "p_batch".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
        PtxParam { name: "p_seq_q".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
        PtxParam { name: "p_seq_kv".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
        PtxParam { name: "p_scale_log2e".into(), kind: PtxParamKind::Scalar(PtxType::F32) },
        PtxParam { name: "p_softcap".into(), kind: PtxParamKind::Scalar(PtxType::F32) },
    ]);
    param_roles.extend([
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarF32,
        FormalParamRole::ScalarF32,
    ]);
    scalar_rules.extend([
        ScalarParamRule::EqArgDim { arg: 0, dim: 0 },
        ScalarParamRule::EqArgDim { arg: 0, dim: 1 },
        ScalarParamRule::EqArgDim { arg: 1, dim: 1 },
        ScalarParamRule::Any,
        ScalarParamRule::Any,
    ]);

    let grid_x = if plan.uses_tensor_core {
        GridDimRule::CeilDivArgDim { arg: 0, dim: 1, div: plan.block_q, mul: 1 }
    } else {
        GridDimRule::EqArgDim { arg: 0, dim: 1 }
    };
    let formal_abi = FormalKernelAbi { param_roles,
    scalar_rules,
    arg_specs,
    ret_specs, scratch_specs: Vec::new(), allowed_aliases, zeroed_ret_indices: Vec::new(), required_block: [threads, 1, 1],
    required_cluster: [1, 1, 1],
    grid_rules: [
        grid_x,
        GridDimRule::EqArgDim { arg: 0, dim: 0 },
        GridDimRule::Fixed(req.num_q_heads),
    ],
    smem_bytes,
    subbyte_fp4: false,
    tma_expectations: Vec::new(),
    starts: Default::default(), ptx_blake3: [0u8; 32], };

    let legalize_req = IsaRequest {
        target_sm: spec.target_sm,
        mma_dtype: spec.io_dtype.to_mma_dtype(),
        tile_m: if plan.uses_tensor_core { plan.block_q } else { 16 },
        tile_n: if plan.uses_tensor_core { plan.block_kv } else { 8 },
        tile_k: 16,
        stages: plan.stages,
        smem_bytes,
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

/// Emits QSA Backward Attention PTX using caller-supplied hardware facts.
pub fn emit_qsa_attention_bwd_ptx_with_facts(
    spec: QsaAttentionSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<AttentionPlanError>> {
    let planned = plan_qsa_attention_bwd_with_facts(spec, facts)?;
    let plan = planned.launch_plan;
    let kernel = if plan.uses_tensor_core {
        build_tc_qsa_bwd_kernel(spec, plan, planned.kernel_name, planned.params)
    } else {
        build_vec_qsa_bwd_kernel(spec, plan, planned.kernel_name, planned.params)
    };
    certify_kernel(
        Emitter::QsaBackward,
        facts,
        planned.isa_plan,
        planned.tmem_columns,
        kernel,
        planned.formal_abi,
    )
}

/// Emits `ld.param.u64` + `cvta.to.global.u64` for a pointer parameter.
fn emit_load_global_ptr(body: &mut Vec<String>, reg: &str, param: &str) {
    body.push(format!("ld.param.u64 {reg}, [{param}];"));
    body.push(format!("cvta.to.global.u64 {reg}, {reg};"));
}

// ---------------------------------------------------------------------------
// Shared Tensor-Core QSA Building Blocks (Doc Interval Skip, 4D Staging, Mask, MMA)
// ---------------------------------------------------------------------------

/// Loads `doc_ids[b, base .. min(base + count, len)]` into `smem_doc[0..count]` and computes
/// exact signed `[min_reg, max_reg]` over valid rows, broadcasting across all threads via
/// `smem_hdr[hdr_off .. hdr_off + 8]`.
#[allow(clippy::too_many_arguments)]
fn emit_qsa_doc_load_and_bounds(
    body: &mut Vec<String>,
    count: u32,
    base_reg: &str,
    len_reg: &str,
    doc_ptr_reg: &str,
    smem_doc_reg: &str,
    hdr_off: u32,
    min_reg: &str,
    max_reg: &str,
    tag: &str,
) {
    body.push(format!("setp.lt.u32 %p_tmp, %r_tid, {count};"));
    body.push(format!("@!%p_tmp bra L_DL_{tag}_DONE;"));
    body.push(format!("add.u32 %r_doc_s, {base_reg}, %r_tid;"));
    body.push(format!("setp.lt.u32 %p_doc_in, %r_doc_s, {len_reg};"));
    body.push("mov.s32 %s_docv, 0;".into());
    body.push(format!("@!%p_doc_in bra L_DL_{tag}_ST;"));
    body.push(format!("mad.lo.u32 %r_tmp, %r_b, {len_reg}, %r_doc_s;"));
    body.push("mul.wide.u32 %rd_off, %r_tmp, 4;".into());
    body.push(format!("add.u64 %rd_ptr, {doc_ptr_reg}, %rd_off;"));
    body.push("ld.global.s32 %s_docv, [%rd_ptr];".into());
    body.push(format!("L_DL_{tag}_ST:"));
    body.push("shl.b32 %r_soff, %r_tid, 2;".into());
    body.push(format!("add.u32 %r_saddr, {smem_doc_reg}, %r_soff;"));
    body.push("st.shared.s32 [%r_saddr], %s_docv;".into());
    body.push(format!("L_DL_{tag}_DONE:"));
    body.push("bar.sync 0;".into());

    body.push(format!("@!%p_t0 bra L_DL_{tag}_BCAST;"));
    body.push(format!("sub.u32 %r_doc_n, {len_reg}, {base_reg};"));
    body.push(format!("min.u32 %r_doc_n, %r_doc_n, {count};"));
    body.push("mov.s32 %s_dmin, 2147483647;".into());
    body.push("mov.s32 %s_dmax, -2147483648;".into());
    body.push("mov.u32 %r_doc_i, 0;".into());
    body.push(format!("L_DL_{tag}_SCAN:"));
    body.push("setp.ge.u32 %p_tmp, %r_doc_i, %r_doc_n;".into());
    body.push(format!("@%p_tmp bra L_DL_{tag}_SCANE;"));
    body.push("shl.b32 %r_soff, %r_doc_i, 2;".into());
    body.push(format!("add.u32 %r_saddr, {smem_doc_reg}, %r_soff;"));
    body.push("ld.shared.s32 %s_docv, [%r_saddr];".into());
    body.push("min.s32 %s_dmin, %s_dmin, %s_docv;".into());
    body.push("max.s32 %s_dmax, %s_dmax, %s_docv;".into());
    body.push("add.u32 %r_doc_i, %r_doc_i, 1;".into());
    body.push(format!("bra L_DL_{tag}_SCAN;"));
    body.push(format!("L_DL_{tag}_SCANE:"));
    body.push(format!("add.u32 %r_saddr, %r_smem_base, {hdr_off};"));
    body.push("st.shared.s32 [%r_saddr], %s_dmin;".into());
    body.push("st.shared.s32 [%r_saddr + 4], %s_dmax;".into());
    body.push(format!("L_DL_{tag}_BCAST:"));
    body.push("bar.sync 0;".into());
    body.push(format!("add.u32 %r_saddr, %r_smem_base, {hdr_off};"));
    body.push(format!("ld.shared.s32 {min_reg}, [%r_saddr];"));
    body.push(format!("ld.shared.s32 {max_reg}, [%r_saddr + 4];"));
}

/// Cooperatively stages a `[rows, D]` slice of a 4D `[B, S, H, D]` BF16/F16 tensor into SMEM
/// using 16B `cp.async.cg.shared.global` (K-major core-matrix on Blackwell/Hopper, row-major on
/// `mma.sync`), zero-filling any row with `seq >= seq_len`.
#[allow(clippy::too_many_arguments)]
fn emit_qsa_stage_tile_4d(
    body: &mut Vec<String>,
    ptr_reg: &str,
    smem_dst_base: &str,
    base_seq_reg: &str,
    seq_len_reg: &str,
    h_idx_reg: &str,
    num_heads: u32,
    rows: u32,
    d: u32,
    core_matrix: bool,
    threads: u32,
    tag: &str,
) {
    let row_bytes = d * 2;
    let total_chunks = (rows * row_bytes) / 16;
    body.push("mov.u32 %r_cp, %r_tid;".into());
    body.push(format!("L_CP_{tag}:"));
    body.push(format!("setp.ge.u32 %p_cp_done, %r_cp, {total_chunks};"));
    body.push(format!("@%p_cp_done bra L_CP_{tag}_DONE;"));
    body.push("shl.b32 %r_cp_bytes, %r_cp, 4;".into());
    body.push(format!("div.u32 %r_lr, %r_cp_bytes, {row_bytes};"));
    body.push(format!("rem.u32 %r_lc, %r_cp_bytes, {row_bytes};"));
    body.push(format!("add.u32 %r_seq, {base_seq_reg}, %r_lr;"));
    body.push(format!("setp.lt.u32 %p_in, %r_seq, {seq_len_reg};"));
    body.push(format!("mad.lo.u32 %r_row, %r_b, {seq_len_reg}, %r_seq;"));
    body.push(format!("mad.lo.u32 %r_row, %r_row, {num_heads}, {h_idx_reg};"));
    body.push("selp.u32 %r_row, %r_row, 0, %p_in;".into());
    body.push("selp.u32 %r_src_sz, 16, 0, %p_in;".into());
    body.push(format!("mul.wide.u32 %rd_off, %r_row, {row_bytes};"));
    body.push("cvt.u64.u32 %rd_tmp, %r_lc;".into());
    body.push("add.u64 %rd_off, %rd_off, %rd_tmp;".into());
    body.push(format!("add.u64 %rd_ptr, {ptr_reg}, %rd_off;"));
    if core_matrix {
        emit_core_matrix_k_major_addr(body, "%r_dst_cp", smem_dst_base, "%r_lr", "%r_lc", row_bytes);
    } else {
        body.push(format!("add.u32 %r_dst_cp, {smem_dst_base}, %r_cp_bytes;"));
    }
    body.push("cp.async.cg.shared.global [%r_dst_cp], [%rd_ptr], 16, %r_src_sz;".into());
    body.push(format!("add.u32 %r_cp, %r_cp, {threads};"));
    body.push(format!("bra L_CP_{tag};"));
    body.push(format!("L_CP_{tag}_DONE:"));
}

/// Shared memory of the document numbers of `tokens` queries and keys.
fn doc_ids_bytes(req: AttentionPlanRequest, tokens: u32) -> u32 {
    if req.has_doc_ids { align_up(tokens * 4, 1024) } else { 0 }
}

/// `plan` without the stages that no key tile can reach through a short window.
fn without_idle_stages(req: AttentionPlanRequest, plan: AttentionLaunchPlan) -> AttentionLaunchPlan {
    if !plan.uses_tensor_core {
        return plan;
    }
    let (bq, bkv) = (plan.block_q, plan.block_kv);
    let ring_bytes =
        |stages| doc_ids_bytes(req, bq + stages * bkv) + stages * 2 * bkv * req.head_dim * 2;
    within_window(plan, req.mask, bq, bkv.into(), ring_bytes)
}

/// The rings of keys and values of the QSA kernels, over tokens `%r_klo..%r_khi`.
#[derive(Clone, Copy)]
struct KeyRing {
    req: AttentionPlanRequest,
    stages: u32,
    block_q: u32,
    block_kv: u32,
    core_matrix: bool,
    threads: u32,
}

impl KeyRing {
    fn steps(self, body: &mut Vec<String>) -> StepRing<'static> {
        let bkv = self.block_kv;
        body.push("max.u32 %r_tiles, %r_khi, %r_klo;".into());
        body.push("sub.u32 %r_tiles, %r_tiles, %r_klo;".into());
        body.push(format!("add.u32 %r_tiles, %r_tiles, {};", bkv - 1));
        body.push(format!("div.u32 %r_tiles, %r_tiles, {bkv};"));
        if self.req.has_doc_ids {
            body.push("mov.u32 %r_live, 0;".into());
        }
        StepRing {
            stages: self.stages,
            stage_stride: 2 * bkv * self.req.head_dim * 2,
            steps: "%r_tiles",
            smem: "%r_ring",
            refills: tiles_in_window(self.req.mask, self.block_q, bkv.into()) > self.stages,
        }
    }

    /// Copies tile number `tile` into the stage at `%r_sbase`, unless the documents of its keys and those of
    /// the queries (`%s_qmin..=%s_qmax`) are disjoint: bit `%r_stage` of `%r_live` says whether it did.
    fn load(self, body: &mut Vec<String>, tile: &str, suffix: &str) {
        let (d, bkv, h_kv) = (self.req.head_dim, self.block_kv, self.req.num_kv_heads);
        body.push(format!("mad.lo.u32 %r_load_kbase, {tile}, {bkv}, %r_klo;"));
        if self.req.has_doc_ids {
            body.push(format!("mad.lo.u32 %r_load_kdoc, %r_stage, {}, %r_kdocs;", bkv * 4));
            emit_qsa_doc_load_and_bounds(
                body, bkv, "%r_load_kbase", "%r_Skv", "%rd_kdoc", "%r_load_kdoc", 40, "%s_kmin",
                "%s_kmax", &format!("K_{suffix}"),
            );
            body.push("setp.lt.s32 %p_disj, %s_qmax, %s_kmin;".into());
            body.push("setp.lt.s32 %p_tmp, %s_kmax, %s_qmin;".into());
            body.push("or.pred %p_disj, %p_disj, %p_tmp;".into());
            body.push("mov.u32 %r_tmp, 1;".into());
            body.push("shl.b32 %r_tmp, %r_tmp, %r_stage;".into());
            body.push("or.b32 %r_live, %r_live, %r_tmp;".into());
            body.push(format!("@!%p_disj bra L_QSA_COPY_{suffix};"));
            body.push(format!("L_QSA_DOC_SKIP_{suffix}:"));
            body.push("xor.b32 %r_live, %r_live, %r_tmp;".into());
            body.push(format!("bra L_QSA_COPIED_{suffix};"));
            body.push(format!("L_QSA_COPY_{suffix}:"));
        }
        body.push(format!("add.u32 %r_load_v, %r_sbase, {};", bkv * d * 2));
        for (ptr, slot, what) in [("%rd_k", "%r_sbase", "K"), ("%rd_v", "%r_load_v", "V")] {
            emit_qsa_stage_tile_4d(
                body, ptr, slot, "%r_load_kbase", "%r_Skv", "%r_hkv", h_kv, bkv, d,
                self.core_matrix, self.threads, &format!("{what}_{suffix}"),
            );
        }
        if self.req.has_doc_ids {
            body.push(format!("L_QSA_COPIED_{suffix}:"));
        }
    }

    /// Points the registers of a step at its tile and stage.
    fn enter(self, body: &mut Vec<String>) {
        let bkv = self.block_kv;
        body.push(format!("mad.lo.u32 %r_kbase, %r_kidx, {bkv}, %r_klo;"));
        body.push("mov.u32 %r_k_addr, %r_sbase;".into());
        body.push(format!("add.u32 %r_v_addr, %r_sbase, {};", bkv * self.req.head_dim * 2));
        if self.req.has_doc_ids {
            body.push(format!("mad.lo.u32 %r_kdoc_addr, %r_stage, {}, %r_kdocs;", bkv * 4));
        }
    }

    /// Runs `turn` for each tile that was copied, on `mma.sync` or `wgmma`, or on `tcgen05` products it waits
    /// for itself. `finish` is what else to do for the tile without its keys and values, whose stage already
    /// loads the next.
    fn run(
        self,
        body: &mut Vec<String>,
        ring: StepRing<'_>,
        exit: &str,
        turn: &dyn Fn(&mut Vec<String>),
        finish: &dyn Fn(&mut Vec<String>),
    ) {
        let unless_idle = |body: &mut Vec<String>, done: &str, work: &dyn Fn(&mut Vec<String>)| {
            if self.req.has_doc_ids {
                body.push(format!("@%p_idle bra {done};"));
                work(body);
                body.push(format!("{done}:"));
            } else {
                work(body);
            }
        };
        let step = |body: &mut Vec<String>| {
            if self.req.has_doc_ids {
                body.push("shr.u32 %r_tmp, %r_live, %r_stage;".into());
                body.push("and.b32 %r_tmp, %r_tmp, 1;".into());
                body.push("setp.eq.u32 %p_idle, %r_tmp, 0;".into());
            }
            unless_idle(body, "L_TILE_USED", &|body| {
                self.enter(body);
                turn(body);
            });
        };
        let finish = |body: &mut Vec<String>| unless_idle(body, "L_TILE_DONE", finish);
        let load = |body: &mut Vec<String>, tile: &str, suffix: &str| self.load(body, tile, suffix);
        let copies = Copies::CpAsync { tensor_cores: self.core_matrix };
        emit_shared_ring(body, ring, copies, exit, &load, &step, &finish);
    }
}

/// Registers of a [`KeyRing`].
fn with_key_ring(mut registers: Vec<PtxRegDecl>) -> Vec<PtxRegDecl> {
    registers.extend([
        PtxRegDecl::named(PtxType::Pred, &["%p_wrap", "%p_idle"]),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_ring", "%r_tiles", "%r_live", "%r_kdocs", "%r_load_kbase", "%r_load_kdoc",
                "%r_load_v", "%r_kidx", "%r_stage", "%r_sbase",
            ],
        ),
    ]);
    with_ring_registers(registers)
}

/// Computes exact per-pair QSA validity predicate `%p_mask`:
/// `q_tok < Sq && k_tok < Skv && mask(q_tok, k_tok) && (!has_doc_ids || q_doc == k_doc)`.
#[allow(clippy::too_many_arguments)]
fn emit_qsa_pair_mask(
    body: &mut Vec<String>,
    req: AttentionPlanRequest,
    q_tok_reg: &str,
    k_tok_reg: &str,
    q_doc_reg: &str,
    k_local_reg: &str,
) {
    body.push(format!("setp.lt.u32 %p_mask, {q_tok_reg}, %r_Sq;"));
    body.push(format!("setp.lt.u32 %p_tmp, {k_tok_reg}, %r_Skv;"));
    body.push("and.pred %p_mask, %p_mask, %p_tmp;".into());
    match req.mask {
        AttentionMask::Full => {}
        AttentionMask::Causal => {
            body.push(format!("setp.le.u32 %p_tmp, {k_tok_reg}, {q_tok_reg};"));
            body.push("and.pred %p_mask, %p_mask, %p_tmp;".into());
        }
        AttentionMask::SlidingWindow { window_size } => {
            body.push(format!("setp.le.u32 %p_tmp, {k_tok_reg}, {q_tok_reg};"));
            body.push("and.pred %p_mask, %p_mask, %p_tmp;".into());
            body.push(format!("sub.u32 %r_tmp, {q_tok_reg}, {k_tok_reg};"));
            body.push(format!("setp.lt.u32 %p_tmp, %r_tmp, {window_size};"));
            body.push("and.pred %p_mask, %p_mask, %p_tmp;".into());
        }
    }
    if req.has_doc_ids {
        body.push(format!("shl.b32 %r_soff, {k_local_reg}, 2;"));
        body.push("add.u32 %r_saddr, %r_kdoc_addr, %r_soff;".into());
        body.push("ld.shared.s32 %s_kd, [%r_saddr];".into());
        body.push(format!("setp.eq.s32 %p_tmp, {q_doc_reg}, %s_kd;"));
        body.push("and.pred %p_mask, %p_mask, %p_tmp;".into());
    }
}

/// Emits the `tcgen05` products of `C[m, n] = (+=) A_view[m, k_dim] × B_view[n, k_dim]^T`, without a commit.
#[allow(clippy::too_many_arguments)]
fn emit_qsa_tcgen05_products(
    body: &mut Vec<String>,
    dtype: MmaDType,
    m: u32,
    n: u32,
    k_dim: u32,
    a_base_reg: &str,
    a_row_bytes: u32,
    a_mn: bool,
    b_base_reg: &str,
    b_row_bytes: u32,
    b_mn: bool,
    tmem_dst_reg: &str,
    accumulate: bool,
) {
    let tc_kind = dtype.tcgen05_kind();
    let idesc = encode_tcgen05_idesc_major(dtype, m, n, a_mn, b_mn);
    let [a_desc_hi, b_desc_hi] = [(a_row_bytes, a_mn), (b_row_bytes, b_mn)].map(|(row_bytes, mn_major)| {
        let (lbo, sbo) = core_matrix_lbo_sbo(row_bytes, mn_major);
        encode_tcgen05_smem_desc(0, lbo, sbo, 0, SwizzleMode::None)
    });
    let a_step = if a_mn { 16 * a_row_bytes } else { 256 };
    let b_step = if b_mn { 16 * b_row_bytes } else { 256 };

    body.push(format!("mov.b32 %r_idesc, {idesc};"));
    for ks in 0..k_dim / 16 {
        let a_off = ks * a_step;
        let b_off = ks * b_step;
        body.push(format!("add.u32 %r_da, {a_base_reg}, {a_off};"));
        body.push("shr.u32 %r_da, %r_da, 4;".into());
        body.push("and.b32 %r_da, %r_da, 0x3FFF;".into());
        body.push("cvt.u64.u32 %rd_da, %r_da;".into());
        body.push(format!("or.b64 %rd_da, %rd_da, {a_desc_hi};"));
        body.push(format!("add.u32 %r_db, {b_base_reg}, {b_off};"));
        body.push("shr.u32 %r_db, %r_db, 4;".into());
        body.push("and.b32 %r_db, %r_db, 0x3FFF;".into());
        body.push("cvt.u64.u32 %rd_db, %r_db;".into());
        body.push(format!("or.b64 %rd_db, %rd_db, {b_desc_hi};"));
        if accumulate || ks > 0 {
            body.push("setp.eq.u32 %p_acc, %r_tid, %r_tid;".into());
        } else {
            body.push("setp.ne.u32 %p_acc, %r_tid, %r_tid;".into());
        }
        body.push(format!(
            "tcgen05.mma.cta_group::1.{tc_kind} [{tmem_dst_reg}], %rd_da, %rd_db, %r_idesc, %p_acc;"
        ));
    }
}

/// Unified SS-mode tensor-core contraction `C[m, n] = (+=) A_view[m, k_dim] × B_view[n, k_dim]^T`
/// across Blackwell DC (`tcgen05`), Hopper (`wgmma` SS-mode), and SM120/Ampere/Ada (`ldmatrix` +
/// `mma.sync.m16n8k16`).
#[allow(clippy::too_many_arguments)]
fn emit_qsa_tc_mma_ss(
    body: &mut Vec<String>,
    family: NvidiaIsaFamily,
    dtype: MmaDType,
    m: u32,
    n: u32,
    k_dim: u32,
    a_base_reg: &str,
    a_row_bytes: u32,
    a_mn: bool,
    b_base_reg: &str,
    b_row_bytes: u32,
    b_mn: bool,
    tmem_dst_reg: &str,
    acc_prefix: &str,
    accumulate: bool,
    tag: &str,
) {
    let k_steps = k_dim / 16;
    match family {
        NvidiaIsaFamily::BlackwellTcgen05Tmem => {
            body.push(format!("@!%p_t0 bra L_BW_W_{tag};"));
            body.push("tcgen05.fence::after_thread_sync;".into());
            emit_qsa_tcgen05_products(
                body,
                dtype,
                m,
                n,
                k_dim,
                a_base_reg,
                a_row_bytes,
                a_mn,
                b_base_reg,
                b_row_bytes,
                b_mn,
                tmem_dst_reg,
                accumulate,
            );
            body.push(
                "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r_bar_mma];"
                    .into(),
            );
            body.push(format!("L_BW_W_{tag}:"));
            body.push(format!("L_BW_SPIN_{tag}:"));
            body.push(
                "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_wait, [%r_bar_mma], %r_turn;"
                    .into(),
            );
            body.push(format!("@!%p_wait bra L_BW_SPIN_{tag};"));
            // Later stages rewrite the operands these products read through the other proxy.
            body.push("fence.proxy.async.shared::cta;".into());
            body.push("xor.b32 %r_turn, %r_turn, 1;".into());
            body.push("bar.sync 0;".into());
            body.push("tcgen05.fence::after_thread_sync;".into());
        }
        NvidiaIsaFamily::HopperWgmmaTma => {
            let dtype_ptx = dtype.ptx_elem();
            let [a_desc_hi, b_desc_hi] = [(a_row_bytes, a_mn), (b_row_bytes, b_mn)].map(|(row_bytes, mn_major)| {
                let (lbo, sbo) = core_matrix_lbo_sbo(row_bytes, mn_major);
                encode_smem_matrix_desc(0, lbo, sbo, 0, SwizzleMode::None)
            });
            let a_step = if a_mn { 16 * a_row_bytes } else { 256 };
            let b_step = if b_mn { 16 * b_row_bytes } else { 256 };
            let ta = u32::from(a_mn);
            let tb = u32::from(b_mn);
            let n_regs = (n / 8) * 4;
            if !accumulate {
                for i in 0..n_regs {
                    body.push(format!("mov.f32 {acc_prefix}{i}, 0f00000000;"));
                }
            }
            let acc_tuple = (0..n_regs)
                .map(|i| format!("{acc_prefix}{i}"))
                .collect::<Vec<_>>()
                .join(", ");
            body.push("wgmma.fence.sync.aligned;".into());
            for ks in 0..k_steps {
                let a_off = ks * a_step;
                let b_off = ks * b_step;
                body.push(format!("add.u32 %r_da, {a_base_reg}, {a_off};"));
                body.push("shr.u32 %r_da, %r_da, 4;".into());
                body.push("and.b32 %r_da, %r_da, 0x3FFF;".into());
                body.push("cvt.u64.u32 %rd_da, %r_da;".into());
                body.push(format!("or.b64 %rd_da, %rd_da, {a_desc_hi};"));
                body.push(format!("add.u32 %r_db, {b_base_reg}, {b_off};"));
                body.push("shr.u32 %r_db, %r_db, 4;".into());
                body.push("and.b32 %r_db, %r_db, 0x3FFF;".into());
                body.push("cvt.u64.u32 %rd_db, %r_db;".into());
                body.push(format!("or.b64 %rd_db, %rd_db, {b_desc_hi};"));
                body.push(format!(
                    "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.{dtype_ptx}.{dtype_ptx} {{{acc_tuple}}}, %rd_da, %rd_db, 1, 1, 1, {ta}, {tb};"
                ));
            }
            body.push("wgmma.commit_group.sync.aligned;".into());
            body.push("wgmma.wait_group.sync.aligned 0;".into());
        }
        NvidiaIsaFamily::AmpereAdaMmaSync | NvidiaIsaFamily::BlackwellConsumerMmaTma => {
            let dtype_ptx = dtype.ptx_elem();
            let n_groups = n / 8;
            let n_regs = n_groups * 4;
            let active_warps = (m / 16).max(1);
            if !accumulate {
                for i in 0..n_regs {
                    body.push(format!("mov.f32 {acc_prefix}{i}, 0f00000000;"));
                }
            }
            body.push(format!("min.u32 %r_weff, %r_warp, {};", active_warps - 1));
            for ks in 0..k_steps {
                if a_mn {
                    body.push(format!("add.u32 %r_ar, %r_lm_atrow, {};", ks * 16));
                    body.push("shl.b32 %r_ac, %r_weff, 5;".into());
                    body.push("add.u32 %r_ac, %r_ac, %r_lm_atcol;".into());
                    body.push(format!("mad.lo.u32 %r_ld, %r_ar, {a_row_bytes}, %r_ac;"));
                    body.push(format!("add.u32 %r_ld, {a_base_reg}, %r_ld;"));
                    body.push(
                        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%r_a0, %r_a1, %r_a2, %r_a3}, [%r_ld];"
                            .into(),
                    );
                } else {
                    body.push("mad.lo.u32 %r_ar, %r_weff, 16, %r_lm_arow;".into());
                    body.push(format!("mad.lo.u32 %r_ld, %r_ar, {a_row_bytes}, %r_lm_acol;"));
                    body.push(format!("add.u32 %r_ld, %r_ld, {};", ks * 32));
                    body.push(format!("add.u32 %r_ld, {a_base_reg}, %r_ld;"));
                    body.push(
                        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r_a0, %r_a1, %r_a2, %r_a3}, [%r_ld];"
                            .into(),
                    );
                }
                for g in 0..n_groups {
                    let r0 = g * 4;
                    if b_mn {
                        body.push(format!("add.u32 %r_br, %r_lm_arow, {};", ks * 16));
                        body.push(format!("mad.lo.u32 %r_ld, %r_br, {b_row_bytes}, {};", g * 16));
                        body.push(format!("add.u32 %r_ld, {b_base_reg}, %r_ld;"));
                        body.push(
                            "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%r_b0, %r_b1}, [%r_ld];"
                                .into(),
                        );
                    } else {
                        body.push(format!("add.u32 %r_br, %r_lm_brow, {};", g * 8));
                        body.push(format!("mad.lo.u32 %r_ld, %r_br, {b_row_bytes}, %r_lm_bcol;"));
                        body.push(format!("add.u32 %r_ld, %r_ld, {};", ks * 32));
                        body.push(format!("add.u32 %r_ld, {b_base_reg}, %r_ld;"));
                        body.push(
                            "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%r_b0, %r_b1}, [%r_ld];"
                                .into(),
                        );
                    }
                    body.push(format!(
                        "mma.sync.aligned.m16n8k16.row.col.f32.{dtype_ptx}.{dtype_ptx}.f32 {{{acc_prefix}{r0}, {acc_prefix}{}, {acc_prefix}{}, {acc_prefix}{}}}, {{%r_a0, %r_a1, %r_a2, %r_a3}}, {{%r_b0, %r_b1}}, {{{acc_prefix}{r0}, {acc_prefix}{}, {acc_prefix}{}, {acc_prefix}{}}};",
                        r0 + 1, r0 + 2, r0 + 3, r0 + 1, r0 + 2, r0 + 3
                    ));
                }
            }
        }
    }
}

/// Emits standard non-Blackwell Table-139 + `ldmatrix` lane index prologue.
fn emit_non_bw_lane_setup(body: &mut Vec<String>) {
    body.push("shr.u32 %r_grp, %r_lane, 2;".into());
    body.push("and.b32 %r_clane, %r_lane, 3;".into());
    body.push("shl.b32 %r_c2, %r_clane, 1;".into());
    body.push("mad.lo.u32 %r_row0, %r_warp, 16, %r_grp;".into());
    body.push("add.u32 %r_row1, %r_row0, 8;".into());
    body.push("and.b32 %r_lm_arow, %r_lane, 15;".into());
    body.push("and.b32 %r_lm_acol, %r_lane, 16;".into());
    body.push("and.b32 %r_lm_brow, %r_lane, 7;".into());
    body.push("and.b32 %r_lm_bcol, %r_lane, 8;".into());
    body.push("shl.b32 %r_lm_bcol, %r_lm_bcol, 1;".into());
    body.push("shr.u32 %r_lm_atrow, %r_lane, 1;".into());
    body.push("and.b32 %r_lm_atrow, %r_lm_atrow, 8;".into());
    body.push("or.b32 %r_lm_atrow, %r_lm_atrow, %r_lm_brow;".into());
    body.push("mov.u32 %r_lm_atcol, %r_lm_bcol;".into());
}

// ---------------------------------------------------------------------------
// Tensor-Core QSA Forward (`tcgen05` / `wgmma` / `mma.sync`)
// ---------------------------------------------------------------------------

fn build_tc_qsa_fwd_kernel(
    spec: QsaAttentionSpec,
    plan: AttentionLaunchPlan,
    kernel_name: String,
    params: Vec<PtxParam>,
) -> PtxKernel {
    let req = spec.req;
    let family = plan.family;
    let is_bw = matches!(family, NvidiaIsaFamily::BlackwellTcgen05Tmem);
    let is_hopper = matches!(family, NvidiaIsaFamily::HopperWgmmaTma);
    let core_matrix = is_bw || is_hopper;
    let bq = plan.block_q;
    let bkv = plan.block_kv;
    let d = req.head_dim;
    let row_bytes = d * 2;
    let threads = plan.threads_per_block;
    let h_q = req.num_q_heads;
    let gqa = plan.gqa_ratio;
    let ex2 = if req.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };
    let pack_op = match req.dtype {
        MmaDType::F16 => "cvt.rn.f16x2.f32",
        _ => "cvt.rn.bf16x2.f32",
    };

    let doc_off: u32 = 1024;
    let doc_bytes = doc_ids_bytes(req, bq + plan.stages * bkv);
    let q_off = doc_off + doc_bytes;
    let q_bytes = align_up(bq * row_bytes, 1024);
    let kv_tile_bytes = bkv * row_bytes;
    let k_off = q_off + q_bytes;
    let p_off = k_off + align_up(plan.stages * 2 * kv_tile_bytes, 1024);

    let s_groups = bkv / 8;
    let o_groups = d / 8;
    let pv_steps = bkv / 16;
    let keep_s_in_regs = is_bw && bkv <= 64;
    let s_regs = if is_bw { if keep_s_in_regs { bkv } else { 8 } } else { s_groups * 4 };
    let o_regs = if is_bw { 8 } else { o_groups * 4 };
    let p_regs = if is_bw { 0 } else { pv_steps * 4 };

    let mut body = Vec::with_capacity(680);
    body.push("// Stage 4 Tensor-Core QSA Forward (sinks + CTA disjoint-doc skip + softcap)".into());
    if req.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    emit_load_global_ptr(&mut body, "%rd_q", "p_q");
    emit_load_global_ptr(&mut body, "%rd_k", "p_k");
    emit_load_global_ptr(&mut body, "%rd_v", "p_v");
    if req.has_sinks {
        emit_load_global_ptr(&mut body, "%rd_sinks", "p_sinks");
    }
    if req.has_doc_ids {
        emit_load_global_ptr(&mut body, "%rd_qdoc", "p_q_doc");
        emit_load_global_ptr(&mut body, "%rd_kdoc", "p_k_doc");
    }
    emit_load_global_ptr(&mut body, "%rd_out", "p_out");
    emit_load_global_ptr(&mut body, "%rd_lse", "p_lse");
    body.push("ld.param.u32 %r_B, [p_batch];".into());
    body.push("ld.param.u32 %r_Sq, [p_seq_q];".into());
    body.push("ld.param.u32 %r_Skv, [p_seq_kv];".into());
    body.push("ld.param.f32 %f_scale, [p_scale_log2e];".into());
    body.push("ld.param.f32 %f_cap, [p_softcap];".into());

    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("and.b32 %r_lane, %r_tid, 31;".into());
    body.push("shr.u32 %r_warp, %r_tid, 5;".into());
    body.push("setp.eq.u32 %p_t0, %r_tid, 0;".into());
    body.push("setp.eq.u32 %p_w0, %r_warp, 0;".into());
    body.push("mov.u32 %r_tmp, %ctaid.x;".into());
    body.push(format!("mul.lo.u32 %r_qbase, %r_tmp, {bq};"));
    body.push("mov.u32 %r_b, %ctaid.y;".into());
    body.push("mov.u32 %r_hq, %ctaid.z;".into());
    body.push("setp.ge.u32 %p_oob, %r_b, %r_B;".into());
    body.push("@%p_oob bra L_EXIT;".into());
    body.push("setp.ge.u32 %p_oob, %r_qbase, %r_Sq;".into());
    body.push("@%p_oob bra L_EXIT;".into());
    body.push(format!("setp.ge.u32 %p_oob, %r_hq, {h_q};"));
    body.push("@%p_oob bra L_EXIT;".into());
    body.push(format!("mad.lo.u32 %r_bh, %r_b, {h_q}, %r_hq;"));
    body.push(format!("div.u32 %r_hkv, %r_hq, {gqa};"));
    if req.softcap {
        emit_softcap_prologue_f32(&mut body, "%f_scale", "%f_cap", req.accurate);
    }

    body.push("mov.u64 %rd_smem, smem_qsa;".into());
    body.push("cvt.u32.u64 %r_smem_base, %rd_smem;".into());
    body.push(format!("add.u32 %r_qdoc_addr, %r_smem_base, {doc_off};"));
    body.push(format!("add.u32 %r_kdocs, %r_qdoc_addr, {};", bq * 4));
    body.push(format!("add.u32 %r_q_addr, %r_smem_base, {q_off};"));
    body.push(format!("add.u32 %r_ring, %r_smem_base, {k_off};"));
    body.push(format!("add.u32 %r_p_addr, %r_smem_base, {p_off};"));

    if is_bw {
        body.push("add.u32 %r_bar_mma, %r_smem_base, 0;".into());
        body.push("add.u32 %r_bar_pv, %r_smem_base, 8;".into());
        body.push("add.u32 %r_taddr, %r_smem_base, 64;".into());
        body.push("@!%p_w0 bra L_BW_ALLOC_DONE;".into());
        body.push(format!(
            "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r_taddr], {};",
            plan.tmem_columns
        ));
        body.push("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;".into());
        body.push("L_BW_ALLOC_DONE:".into());
        body.push("@!%p_t0 bra L_BW_MB_DONE;".into());
        body.push("mbarrier.init.shared::cta.b64 [%r_bar_mma], 1;".into());
        body.push("mbarrier.init.shared::cta.b64 [%r_bar_pv], 1;".into());
        body.push("L_BW_MB_DONE:".into());
        body.push("fence.proxy.async.shared::cta;".into());
        body.push("bar.sync 0;".into());
        body.push("tcgen05.fence::after_thread_sync;".into());
        body.push("ld.shared.u32 %r_tmem, [%r_taddr];".into());
        body.push("shl.b32 %r_tmem_row, %r_warp, 21;".into());
        body.push("add.u32 %r_tmem_row, %r_tmem_row, %r_tmem;".into());
        body.push(format!("add.u32 %r_tmem_o, %r_tmem, {bkv};"));
        body.push(format!("add.u32 %r_tmem_o_row, %r_tmem_row, {bkv};"));
        emit_tcgen05_local_row_map(
            &mut body, bq, "%r_tid", "%r_warp", "%r_lrow", "%p_lrow_ok", "%r_tmp",
        );
        body.push("selp.u32 %r_lrow, %r_lrow, 0, %p_lrow_ok;".into());
        body.push("mov.u32 %r_turn, 0;".into());
    } else {
        emit_non_bw_lane_setup(&mut body);
    }

    if req.has_doc_ids {
        emit_qsa_doc_load_and_bounds(
            &mut body, bq, "%r_qbase", "%r_Sq", "%rd_qdoc", "%r_qdoc_addr", 32, "%s_qmin",
            "%s_qmax", "Q",
        );
        if is_bw {
            body.push("shl.b32 %r_soff, %r_lrow, 2;".into());
            body.push("add.u32 %r_saddr, %r_qdoc_addr, %r_soff;".into());
            body.push("ld.shared.s32 %s_qd0, [%r_saddr];".into());
        } else {
            body.push("shl.b32 %r_soff, %r_row0, 2;".into());
            body.push("add.u32 %r_saddr, %r_qdoc_addr, %r_soff;".into());
            body.push("ld.shared.s32 %s_qd0, [%r_saddr];".into());
            body.push("shl.b32 %r_soff, %r_row1, 2;".into());
            body.push("add.u32 %r_saddr, %r_qdoc_addr, %r_soff;".into());
            body.push("ld.shared.s32 %s_qd1, [%r_saddr];".into());
        }
    }

    emit_qsa_stage_tile_4d(
        &mut body, "%rd_q", "%r_q_addr", "%r_qbase", "%r_Sq", "%r_hq", h_q, bq, d, core_matrix,
        threads, "Q",
    );
    body.push("cp.async.commit_group;".into());

    body.push("mov.f32 %f_m0, 0fFF800000;".into());
    body.push("mov.f32 %f_l0, 0f00000000;".into());
    if !is_bw {
        body.push("mov.f32 %f_m1, 0fFF800000;".into());
        body.push("mov.f32 %f_l1, 0f00000000;".into());
    }
    if req.has_sinks {
        body.push("mul.wide.u32 %rd_off, %r_hq, 4;".into());
        body.push("add.u64 %rd_ptr, %rd_sinks, %rd_off;".into());
        body.push("ld.global.f32 %f_m0, [%rd_ptr];".into());
        body.push("mul.f32 %f_m0, %f_m0, 0f3FB8AA3B;".into());
        body.push("mov.f32 %f_l0, 0f3F800000;".into());
        if !is_bw {
            body.push("mov.f32 %f_m1, %f_m0;".into());
            body.push("mov.f32 %f_l1, 0f3F800000;".into());
        }
    }
    if is_bw {
        for i in 0..8 {
            body.push(format!("mov.f32 %f_o{i}, 0f00000000;"));
        }
        for c8 in 0..(d / 8) {
            body.push(format!("add.u32 %r_tcol, %r_tmem_o_row, {};", c8 * 8));
            body.push("tcgen05.st.sync.aligned.32x32b.x8.b32 [%r_tcol], {%f_o0,%f_o1,%f_o2,%f_o3,%f_o4,%f_o5,%f_o6,%f_o7};".into());
        }
        body.push("tcgen05.wait::st.sync.aligned;".into());
        body.push("tcgen05.fence::before_thread_sync;".into());
        body.push("bar.sync 0;".into());
    } else {
        for i in 0..o_regs {
            body.push(format!("mov.f32 %f_o{i}, 0f00000000;"));
        }
    }

    body.push("mov.u32 %r_klo, 0;".into());
    body.push("mov.u32 %r_khi, %r_Skv;".into());
    match req.mask {
        AttentionMask::Full => {}
        AttentionMask::Causal => {
            body.push(format!("add.u32 %r_tmp, %r_qbase, {bq};"));
            body.push("min.u32 %r_khi, %r_khi, %r_tmp;".into());
        }
        AttentionMask::SlidingWindow { window_size } => {
            body.push(format!("add.u32 %r_tmp, %r_qbase, {bq};"));
            body.push("min.u32 %r_khi, %r_khi, %r_tmp;".into());
            body.push("add.u32 %r_qhi, %r_qbase, 1;".into());
            body.push(format!("setp.gt.u32 %p_tmp, %r_qhi, {window_size};"));
            body.push(format!("sub.u32 %r_tmp, %r_qhi, {window_size};"));
            body.push("selp.u32 %r_klo, %r_tmp, 0, %p_tmp;".into());
        }
    }

    let keys = KeyRing { req, stages: plan.stages, block_q: bq, block_kv: bkv, core_matrix, threads };
    let ring = keys.steps(&mut body);
    if is_bw {
        let scores = |body: &mut Vec<String>| {
            emit_qsa_tcgen05_products(
                body, req.dtype, bq, bkv, d, "%r_q_addr", row_bytes, false, "%r_sbase", row_bytes,
                false, "%r_tmem", false,
            );
        };
        let weigh = |body: &mut Vec<String>| {
            keys.enter(body);
            body.push("add.u32 %r_qtok, %r_qbase, %r_lrow;".into());
            body.push("mov.f32 %f_rmax, 0fFF800000;".into());
            if keep_s_in_regs {
                for c8 in 0..(bkv / 8) {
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
                for col in 0..bkv {
                    let sr = format!("%f_s{col}");
                    body.push(format!("mov.u32 %r_kloc, {col};"));
                    body.push(format!("add.u32 %r_ktok, %r_kbase, {col};"));
                    emit_qsa_pair_mask(body, req, "%r_qtok", "%r_ktok", "%s_qd0", "%r_kloc");
                    if req.softcap {
                        emit_softcap_tanh_f32(body, &sr, None, req.accurate);
                    } else {
                        body.push(format!("mul.rn.f32 {sr}, {sr}, %f_scale;"));
                    }
                    body.push(format!("selp.f32 {sr}, {sr}, 0fFF800000, %p_mask;"));
                    body.push(format!("max.f32 %f_rmax, %f_rmax, {sr};"));
                }
            } else {
                for c8 in 0..(bkv / 8) {
                    let off = c8 * 8;
                    body.push(format!("add.u32 %r_tcol, %r_tmem_row, {off};"));
                    body.push("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%f_s0,%f_s1,%f_s2,%f_s3,%f_s4,%f_s5,%f_s6,%f_s7}, [%r_tcol];".into());
                    body.push("tcgen05.wait::ld.sync.aligned;".into());
                    for j in 0..8u32 {
                        let col = off + j;
                        body.push(format!("mov.u32 %r_kloc, {col};"));
                        body.push(format!("add.u32 %r_ktok, %r_kbase, {col};"));
                        emit_qsa_pair_mask(body, req, "%r_qtok", "%r_ktok", "%s_qd0", "%r_kloc");
                        if req.softcap {
                            emit_softcap_tanh_f32(body, &format!("%f_s{j}"), None, req.accurate);
                        } else {
                            body.push(format!("mul.rn.f32 %f_s{j}, %f_s{j}, %f_scale;"));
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

            body.push("@%p_skip_o bra L_QSA_SKIP_O_RESCALE;".into());
            for c8 in 0..(d / 8) {
                body.push(format!("add.u32 %r_tcol, %r_tmem_o_row, {};", c8 * 8));
                body.push("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%f_o0,%f_o1,%f_o2,%f_o3,%f_o4,%f_o5,%f_o6,%f_o7}, [%r_tcol];".into());
                body.push("tcgen05.wait::ld.sync.aligned;".into());
                for j in 0..8 {
                    body.push(format!("mul.f32 %f_o{j}, %f_o{j}, %f_al0;"));
                }
                body.push("tcgen05.st.sync.aligned.32x32b.x8.b32 [%r_tcol], {%f_o0,%f_o1,%f_o2,%f_o3,%f_o4,%f_o5,%f_o6,%f_o7};".into());
                // The next chunk loads into the source registers.
                body.push("tcgen05.wait::st.sync.aligned;".into());
            }
            body.push("L_QSA_SKIP_O_RESCALE:".into());

            for c8 in 0..(bkv / 8) {
                let off = c8 * 8;
                let s_base = if keep_s_in_regs { off } else { 0 };
                if !keep_s_in_regs {
                    body.push(format!("add.u32 %r_tcol, %r_tmem_row, {off};"));
                    body.push("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%f_s0,%f_s1,%f_s2,%f_s3,%f_s4,%f_s5,%f_s6,%f_s7}, [%r_tcol];".into());
                    body.push("tcgen05.wait::ld.sync.aligned;".into());
                    for j in 0..8u32 {
                        let col = off + j;
                        body.push(format!("mov.u32 %r_kloc, {col};"));
                        body.push(format!("add.u32 %r_ktok, %r_kbase, {col};"));
                        emit_qsa_pair_mask(body, req, "%r_qtok", "%r_ktok", "%s_qd0", "%r_kloc");
                        if req.softcap {
                            emit_softcap_tanh_f32(body, &format!("%f_s{j}"), None, req.accurate);
                        } else {
                            body.push(format!("mul.rn.f32 %f_s{j}, %f_s{j}, %f_scale;"));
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
                    body.push(format!(
                        "{pack_op} %r_pk{pair}, %f_s{}, %f_s{};",
                        s_base + pair * 2 + 1,
                        s_base + pair * 2
                    ));
                }
                body.push(format!("mov.u32 %r_pcolb, {};", off * 2));
                emit_core_matrix_k_major_addr(body, "%r_dst_p", "%r_p_addr", "%r_lrow", "%r_pcolb", bkv * 2);
                body.push("@%p_lrow_ok st.shared.v4.b32 [%r_dst_p], {%r_pk0, %r_pk1, %r_pk2, %r_pk3};".into());
            }
        };
        let values = |body: &mut Vec<String>| {
            emit_qsa_tcgen05_products(
                body, req.dtype, bq, d, bkv, "%r_p_addr", bkv * 2, false, "%r_v_addr", row_bytes,
                true, "%r_tmem_o", true,
            );
        };
        let load = |body: &mut Vec<String>, tile: &str, suffix: &str| keys.load(body, tile, suffix);
        let bars = TurnBarriers { scored: "%r_bar_mma", valued: "%r_bar_pv" };
        let live = req.has_doc_ids.then_some("%r_live");
        let turn = Turn { scores: &scores, weigh: &weigh, values: &values };
        emit_overlapped_ring(&mut body, ring, bars, live, "L_TC_KV_DONE", &load, turn);
    } else {
        let turn = |body: &mut Vec<String>| {
            emit_qsa_tc_mma_ss(
                body, family, req.dtype, bq, bkv, d, "%r_q_addr", row_bytes, false, "%r_k_addr",
                row_bytes, false, "%r_tmem", "%f_s", false, "FWD_QK",
            );
            body.push("add.u32 %r_qtok0, %r_qbase, %r_row0;".into());
            body.push("add.u32 %r_qtok1, %r_qbase, %r_row1;".into());
            body.push("mov.f32 %f_rmax0, 0fFF800000;".into());
            body.push("mov.f32 %f_rmax1, 0fFF800000;".into());
            for g in 0..s_groups {
                let r0 = g * 4;
                for (cd, top, bot) in [(0u32, r0, r0 + 2), (1u32, r0 + 1, r0 + 3)] {
                    body.push(format!("add.u32 %r_kloc, %r_c2, {};", g * 8 + cd));
                    body.push("add.u32 %r_ktok, %r_kbase, %r_kloc;".into());
                    for (si, qtok, qdoc, mr) in [
                        (top, "%r_qtok0", "%s_qd0", "%f_rmax0"),
                        (bot, "%r_qtok1", "%s_qd1", "%f_rmax1"),
                    ] {
                        emit_qsa_pair_mask(body, req, qtok, "%r_ktok", qdoc, "%r_kloc");
                        if req.softcap {
                            emit_softcap_tanh_f32(body, &format!("%f_s{si}"), None, req.accurate);
                        } else {
                            body.push(format!("mul.rn.f32 %f_s{si}, %f_s{si}, %f_scale;"));
                        }
                        body.push(format!("selp.f32 %f_s{si}, %f_s{si}, 0fFF800000, %p_mask;"));
                        body.push(format!("max.f32 {mr}, {mr}, %f_s{si};"));
                    }
                }
            }
            super::decode::emit_tc_two_row_post_mask_softmax_and_pack_p(
                body, s_groups, o_groups, pv_steps, pack_op, ex2,
            );

            let dtype_ptx = req.dtype.ptx_elem();
            if is_hopper {
                let (v_lbo, v_sbo) = core_matrix_lbo_sbo(row_bytes, true);
                let v_desc_hi = encode_smem_matrix_desc(0, v_lbo, v_sbo, 0, SwizzleMode::None);
                let o_tuple = (0..o_regs).map(|i| format!("%f_o{i}")).collect::<Vec<_>>().join(", ");
                body.push("wgmma.fence.sync.aligned;".into());
                for ks in 0..pv_steps {
                    let p0 = ks * 4;
                    let p_str = format!("{{%r_p{p0}, %r_p{}, %r_p{}, %r_p{}}}", p0 + 1, p0 + 2, p0 + 3);
                    body.push(format!("add.u32 %r_db, %r_v_addr, {};", ks * 16 * row_bytes));
                    body.push("shr.u32 %r_db, %r_db, 4;".into());
                    body.push("and.b32 %r_db, %r_db, 0x3FFF;".into());
                    body.push("cvt.u64.u32 %rd_db, %r_db;".into());
                    body.push(format!("or.b64 %rd_db, %rd_db, {v_desc_hi};"));
                    body.push(format!(
                        "wgmma.mma_async.sync.aligned.m64n{d}k16.f32.{dtype_ptx}.{dtype_ptx} {{{o_tuple}}}, {p_str}, %rd_db, 1, 1, 1, 1;"
                    ));
                }
                body.push("wgmma.commit_group.sync.aligned;".into());
                body.push("wgmma.wait_group.sync.aligned 0;".into());
            } else {
                for ks in 0..pv_steps {
                    let p0 = ks * 4;
                    body.push(format!("add.u32 %r_br, %r_lm_arow, {};", ks * 16));
                    for g in 0..o_groups {
                        let o0 = g * 4;
                        body.push(format!("mad.lo.u32 %r_ld, %r_br, {row_bytes}, {};", g * 16));
                        body.push("add.u32 %r_ld, %r_v_addr, %r_ld;".into());
                        body.push("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%r_b0, %r_b1}, [%r_ld];".into());
                        body.push(format!(
                            "mma.sync.aligned.m16n8k16.row.col.f32.{dtype_ptx}.{dtype_ptx}.f32 {{%f_o{o0}, %f_o{}, %f_o{}, %f_o{}}}, {{%r_p{p0}, %r_p{}, %r_p{}, %r_p{}}}, {{%r_b0, %r_b1}}, {{%f_o{o0}, %f_o{}, %f_o{}, %f_o{}}};",
                            o0 + 1, o0 + 2, o0 + 3, p0 + 1, p0 + 2, p0 + 3, o0 + 1, o0 + 2, o0 + 3
                        ));
                    }
                }
            }
        };
        keys.run(&mut body, ring, "L_TC_KV_DONE", &turn, &|_| {});
    }

    body.push("L_TC_KV_DONE:".into());
    // Without a tile nothing waited for the queries.
    body.push("cp.async.wait_group 0;".into());
    if is_bw {
        let mut drained = 0;
        body.push("tcgen05.fence::after_thread_sync;".into());
        body.push("add.u32 %r_qtok, %r_qbase, %r_lrow;".into());
        body.push("setp.lt.u32 %p_tmp, %r_qtok, %r_Sq;".into());
        body.push("and.pred %p_row_act, %p_lrow_ok, %p_tmp;".into());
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

        body.push("@!%p_row_act bra L_BW_LSE_SKIP;".into());
        body.push("mad.lo.u32 %r_lse_idx, %r_bh, %r_Sq, %r_qtok;".into());
        body.push("mul.wide.u32 %rd_off, %r_lse_idx, 4;".into());
        body.push("add.u64 %rd_ptr, %rd_lse, %rd_off;".into());
        body.push("st.global.f32 [%rd_ptr], %f_lse;".into());
        body.push("L_BW_LSE_SKIP:".into());

        body.push("mad.lo.u32 %r_qrow, %r_b, %r_Sq, %r_qtok;".into());
        body.push(format!("mad.lo.u32 %r_qrow, %r_qrow, {h_q}, %r_hq;"));
        body.push(format!("mul.wide.u32 %rd_orow, %r_qrow, {row_bytes};"));
        body.push("add.u64 %rd_orow, %rd_out, %rd_orow;".into());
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
            for pair in 0..4u32 {
                body.push(format!("{pack_op} %r_pk{pair}, %f_o{}, %f_o{};", pair * 2 + 1, pair * 2));
            }
            body.push(format!("add.u64 %rd_ptr, %rd_orow, {};", off * 2));
            body.push("st.global.v4.b32 [%rd_ptr], {%r_pk0, %r_pk1, %r_pk2, %r_pk3};".into());
            body.push(format!("L_BW_ST_{c8}:"));
        }
        insert_tmem_free(&mut body, drained, ("%r_tmem", plan.tmem_columns), 1, "%p_w0");
    } else {
        body.push("setp.eq.u32 %p_c0, %r_clane, 0;".into());
        for (ri, row_r, m_r, l_r, inv_r) in [
            (0usize, "%r_row0", "%f_m0", "%f_l0", "%f_inv0"),
            (1usize, "%r_row1", "%f_m1", "%f_l1", "%f_inv1"),
        ] {
            body.push(format!("add.u32 %r_qtok, %r_qbase, {row_r};"));
            body.push("setp.lt.u32 %p_row_act, %r_qtok, %r_Sq;".into());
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
            body.push("and.pred %p_tmp, %p_row_act, %p_c0;".into());
            body.push(format!("@!%p_tmp bra L_T2_LSE_{ri};"));
            body.push("mad.lo.u32 %r_lse_idx, %r_bh, %r_Sq, %r_qtok;".into());
            body.push("mul.wide.u32 %rd_off, %r_lse_idx, 4;".into());
            body.push("add.u64 %rd_ptr, %rd_lse, %rd_off;".into());
            body.push("st.global.f32 [%rd_ptr], %f_lse;".into());
            body.push(format!("L_T2_LSE_{ri}:"));
            body.push(format!("@!%p_row_act bra L_T2_ROW_{ri};"));
            body.push("mad.lo.u32 %r_qrow, %r_b, %r_Sq, %r_qtok;".into());
            body.push(format!("mad.lo.u32 %r_qrow, %r_qrow, {h_q}, %r_hq;"));
            body.push(format!("mul.wide.u32 %rd_orow, %r_qrow, {row_bytes};"));
            body.push("add.u64 %rd_orow, %rd_out, %rd_orow;".into());
            for g in 0..o_groups {
                let r_lo = g * 4 + (ri as u32) * 2;
                let r_hi = r_lo + 1;
                body.push(format!("mul.f32 %f_tmp, %f_o{r_lo}, {inv_r};"));
                body.push(format!("mul.f32 %f_tmp2, %f_o{r_hi}, {inv_r};"));
                body.push(format!("{pack_op} %r_pk0, %f_tmp2, %f_tmp;"));
                body.push(format!("add.u32 %r_col, %r_c2, {};", g * 8));
                body.push("mul.wide.u32 %rd_off, %r_col, 2;".into());
                body.push("add.u64 %rd_ptr, %rd_orow, %rd_off;".into());
                body.push("st.global.b32 [%rd_ptr], %r_pk0;".into());
            }
            body.push(format!("L_T2_ROW_{ri}:"));
        }
    }

    body.push("L_EXIT:".into());
    if req.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let mut reg_decls = with_key_ring(vec![
        PtxRegDecl::named(
            PtxType::Pred,
            &[
                "%p_oob", "%p_t0", "%p_w0", "%p_tmp", "%p_doc_in", "%p_cp_done", "%p_in",
                "%p_kdone", "%p_disj", "%p_mask", "%p_allm", "%p_pos", "%p_row_act", "%p_lrow_ok",
                "%p_acc", "%p_wait", "%p_c0", "%p_rescale", "%p_skip_o",
            ],
        ),
        PtxRegDecl::named(
            PtxType::S32,
            &["%s_docv", "%s_dmin", "%s_dmax", "%s_qmin", "%s_qmax", "%s_kmin", "%s_kmax", "%s_qd0", "%s_qd1", "%s_kd"],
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
                "%r_B", "%r_Sq", "%r_Skv", "%r_tid", "%r_lane", "%r_warp", "%r_qbase", "%r_b",
                "%r_hq", "%r_bh", "%r_hkv", "%r_smem_base", "%r_qdoc_addr", "%r_kdoc_addr",
                "%r_q_addr", "%r_k_addr", "%r_v_addr", "%r_p_addr", "%r_bar_mma", "%r_bar_pv", "%r_taddr",
                "%r_tmem_row", "%r_tmem_o_row", "%r_tcol", "%r_lrow",
                "%r_par", "%r_grp", "%r_clane", "%r_row0", "%r_row1", "%r_lm_arow", "%r_lm_acol",
                "%r_lm_brow", "%r_lm_bcol", "%r_lm_atrow", "%r_lm_atcol", "%r_weff", "%r_ar",
                "%r_ac", "%r_br", "%r_ld", "%r_doc_s", "%r_doc_n", "%r_doc_i", "%r_soff",
                "%r_saddr", "%r_cp", "%r_cp_bytes", "%r_lr", "%r_lc", "%r_seq", "%r_row",
                "%r_src_sz", "%r_dst_cp", "%r_dst_p", "%r_cm_t", "%r_klo", "%r_khi", "%r_qhi",
                "%r_tmp", "%r_kbase", "%r_da", "%r_db", "%r_qtok", "%r_qtok0", "%r_qtok1",
                "%r_kloc", "%r_ktok", "%r_pcolb", "%r_lse_idx", "%r_qrow", "%r_c2", "%r_col",
            ],
        ),
        PtxRegDecl::named(PtxType::B64, &["%rd_da", "%rd_db"]),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_q", "%rd_k", "%rd_v", "%rd_sinks", "%rd_qdoc", "%rd_kdoc", "%rd_out", "%rd_lse",
                "%rd_smem", "%rd_off", "%rd_ptr", "%rd_tmp", "%rd_orow",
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
        extern_shared_sym: Some("smem_qsa".into()),
        reg_decls,
        body: body.into(),
    }
}

// ---------------------------------------------------------------------------
// Q-Stationary Tensor-Core QSA Backward (`tcgen05` / `wgmma` / `mma.sync`)
// ---------------------------------------------------------------------------

/// Emits 16-bit BF16/F16 unpack of one `b32` word (`src_b32`) into two FP32 registers (`lo`, `hi`).
fn emit_unpack_pair_b32_to_f32(
    body: &mut Vec<String>,
    src_b32: &str,
    dst_lo: &str,
    dst_hi: &str,
    dtype: MmaDType,
) {
    match dtype {
        MmaDType::F16 => {
            body.push(format!("cvt.u16.u32 %h0, {src_b32};"));
            body.push(format!("cvt.f32.f16 {dst_lo}, %h0;"));
            body.push(format!("shr.u32 %r_u0, {src_b32}, 16;"));
            body.push("cvt.u16.u32 %h0, %r_u0;".into());
            body.push(format!("cvt.f32.f16 {dst_hi}, %h0;"));
        }
        _ => {
            body.push(format!("shl.b32 %r_u0, {src_b32}, 16;"));
            body.push(format!("mov.b32 {dst_lo}, %r_u0;"));
            body.push(format!("and.b32 %r_u0, {src_b32}, 0xFFFF0000;"));
            body.push(format!("mov.b32 {dst_hi}, %r_u0;"));
        }
    }
}

fn build_tc_qsa_bwd_kernel(
    spec: QsaAttentionSpec,
    plan: AttentionLaunchPlan,
    kernel_name: String,
    params: Vec<PtxParam>,
) -> PtxKernel {
    let req = spec.req;
    let family = plan.family;
    let is_bw = matches!(family, NvidiaIsaFamily::BlackwellTcgen05Tmem);
    let is_hopper = matches!(family, NvidiaIsaFamily::HopperWgmmaTma);
    let core_matrix = is_bw || is_hopper;
    let bq = plan.block_q;
    let bkv = plan.block_kv;
    let d = req.head_dim;
    let row_bytes = d * 2;
    let p_row_bytes = bkv * 2;
    let threads = plan.threads_per_block;
    let h_q = req.num_q_heads;
    let h_kv = req.num_kv_heads;
    let gqa = plan.gqa_ratio;
    let ex2 = if req.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };
    let pack_op = match req.dtype {
        MmaDType::F16 => "cvt.rn.f16x2.f32",
        _ => "cvt.rn.bf16x2.f32",
    };

    let doc_off: u32 = 1024;
    let doc_bytes = doc_ids_bytes(req, bq + plan.stages * bkv);
    let q_off = doc_off + doc_bytes;
    let q_bytes = align_up(bq * row_bytes, 1024);
    let do_off = q_off + q_bytes;
    let k_off = do_off + q_bytes;
    let kv_tile_bytes = bkv * row_bytes;
    let p_off = k_off + align_up(plan.stages * 2 * kv_tile_bytes, 1024);
    let p_tile_bytes = bq * p_row_bytes;
    let ds_off = p_off + p_tile_bytes;
    let p_ds_aligned = align_up(p_tile_bytes * 2, 1024);
    let meta_off = p_off + p_ds_aligned;

    let s_groups = bkv / 8;
    let d_groups = d / 8;
    let dq_regs = if is_bw { 8 } else { d_groups * 4 };
    // Off Blackwell the scratch registers hold a tile of scores, and `dK` and `dV` in columns as many (`Gradient`).
    let s_regs = if is_bw { 8 } else { s_groups * 4 };
    let gradient = Gradient { family, dtype: req.dtype, block_kv: bkv, block_q: bq, d, h_kv, core_matrix };

    let mut body = Vec::with_capacity(920);
    body.push("// Stage 4 Q-Stationary Tensor-Core QSA Backward (0 dQ atomics, CTA doc-skip)".into());
    if req.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    emit_load_global_ptr(&mut body, "%rd_q", "p_q");
    emit_load_global_ptr(&mut body, "%rd_k", "p_k");
    emit_load_global_ptr(&mut body, "%rd_v", "p_v");
    emit_load_global_ptr(&mut body, "%rd_o", "p_o");
    emit_load_global_ptr(&mut body, "%rd_do", "p_do");
    emit_load_global_ptr(&mut body, "%rd_lse", "p_lse");
    if req.has_sinks {
        emit_load_global_ptr(&mut body, "%rd_sinks", "p_sinks");
        emit_load_global_ptr(&mut body, "%rd_dsinks", "p_dsinks");
    }
    if req.has_doc_ids {
        emit_load_global_ptr(&mut body, "%rd_qdoc", "p_q_doc");
        emit_load_global_ptr(&mut body, "%rd_kdoc", "p_k_doc");
    }
    emit_load_global_ptr(&mut body, "%rd_dq", "p_dq");
    emit_load_global_ptr(&mut body, "%rd_dk", "p_dk");
    emit_load_global_ptr(&mut body, "%rd_dv", "p_dv");
    body.push("ld.param.u32 %r_B, [p_batch];".into());
    body.push("ld.param.u32 %r_Sq, [p_seq_q];".into());
    body.push("ld.param.u32 %r_Skv, [p_seq_kv];".into());
    body.push("ld.param.f32 %f_scale, [p_scale_log2e];".into());
    body.push("ld.param.f32 %f_cap, [p_softcap];".into());

    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("and.b32 %r_lane, %r_tid, 31;".into());
    body.push("shr.u32 %r_warp, %r_tid, 5;".into());
    body.push("setp.eq.u32 %p_t0, %r_tid, 0;".into());
    body.push("setp.eq.u32 %p_w0, %r_warp, 0;".into());
    body.push("mov.u32 %r_tmp, %ctaid.x;".into());
    body.push(format!("mul.lo.u32 %r_qbase, %r_tmp, {bq};"));
    body.push("mov.u32 %r_b, %ctaid.y;".into());
    body.push("mov.u32 %r_hq, %ctaid.z;".into());
    body.push("setp.ge.u32 %p_oob, %r_b, %r_B;".into());
    body.push("@%p_oob bra L_EXIT;".into());
    body.push("setp.ge.u32 %p_oob, %r_qbase, %r_Sq;".into());
    body.push("@%p_oob bra L_EXIT;".into());
    body.push(format!("setp.ge.u32 %p_oob, %r_hq, {h_q};"));
    body.push("@%p_oob bra L_EXIT;".into());
    body.push(format!("mad.lo.u32 %r_bh, %r_b, {h_q}, %r_hq;"));
    body.push(format!("div.u32 %r_hkv, %r_hq, {gqa};"));
    body.push("mul.f32 %f_scale_nat, %f_scale, 0f3F317218;".into());
    if req.softcap {
        emit_softcap_prologue_f32(&mut body, "%f_scale", "%f_cap", req.accurate);
    }

    body.push("mov.u64 %rd_smem, smem_qsab;".into());
    body.push("cvt.u32.u64 %r_smem_base, %rd_smem;".into());
    body.push(format!("add.u32 %r_qdoc_addr, %r_smem_base, {doc_off};"));
    body.push(format!("add.u32 %r_kdocs, %r_qdoc_addr, {};", bq * 4));
    body.push(format!("add.u32 %r_q_addr, %r_smem_base, {q_off};"));
    body.push(format!("add.u32 %r_do_addr, %r_smem_base, {do_off};"));
    body.push(format!("add.u32 %r_ring, %r_smem_base, {k_off};"));
    body.push(format!("add.u32 %r_p_addr, %r_smem_base, {p_off};"));
    body.push(format!("add.u32 %r_ds_addr, %r_smem_base, {ds_off};"));
    body.push(format!("add.u32 %r_lse_addr, %r_smem_base, {meta_off};"));
    body.push(format!("add.u32 %r_drow_addr, %r_lse_addr, {};", bq * 4));

    if is_bw {
        body.push("add.u32 %r_bar_mma, %r_smem_base, 0;".into());
        body.push("add.u32 %r_taddr, %r_smem_base, 64;".into());
        body.push("@!%p_w0 bra L_BW_ALLOC_DONE;".into());
        body.push(format!(
            "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r_taddr], {};",
            plan.tmem_columns
        ));
        body.push("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;".into());
        body.push("L_BW_ALLOC_DONE:".into());
        body.push("@!%p_t0 bra L_BW_MB_DONE;".into());
        body.push("mbarrier.init.shared::cta.b64 [%r_bar_mma], 1;".into());
        body.push("L_BW_MB_DONE:".into());
        body.push("fence.proxy.async.shared::cta;".into());
        body.push("bar.sync 0;".into());
        body.push("tcgen05.fence::after_thread_sync;".into());
        body.push("ld.shared.u32 %r_tmem_dq, [%r_taddr];".into());
        body.push("shl.b32 %r_tmem_dq_row, %r_warp, 21;".into());
        body.push("add.u32 %r_tmem_dq_row, %r_tmem_dq_row, %r_tmem_dq;".into());
        body.push(format!("add.u32 %r_tmem_scr, %r_tmem_dq, {d};"));
        body.push(format!("add.u32 %r_tmem_scr_row, %r_tmem_dq_row, {d};"));
        emit_tcgen05_local_row_map(
            &mut body, bq, "%r_tid", "%r_warp", "%r_lrow", "%p_lrow_ok", "%r_tmp",
        );
        body.push("selp.u32 %r_lrow, %r_lrow, 0, %p_lrow_ok;".into());
        body.push("mov.u32 %r_turn, 0;".into());
    } else {
        emit_non_bw_lane_setup(&mut body);
    }

    // 1. Compute `D_row[r] = sum_d O[q, d] * dO[q, d]`, cache `lse[r]`, and accumulate `d_sinks`.
    let d_vec = d / 8;
    if req.has_sinks {
        body.push("mul.wide.u32 %rd_off, %r_hq, 4;".into());
        body.push("add.u64 %rd_ptr, %rd_sinks, %rd_off;".into());
        body.push("ld.global.f32 %f_sink_l2, [%rd_ptr];".into());
        body.push("mul.f32 %f_sink_l2, %f_sink_l2, 0f3FB8AA3B;".into());
        body.push("mov.f32 %f_dsink_acc, 0f00000000;".into());
    }
    body.push("mov.u32 %r_dr, %r_warp;".into());
    body.push("L_DR_ROW:".into());
    body.push(format!("setp.ge.u32 %p_tmp, %r_dr, {bq};"));
    body.push("@%p_tmp bra L_DR_DONE;".into());
    body.push("add.u32 %r_qtok, %r_qbase, %r_dr;".into());
    body.push("setp.lt.u32 %p_in, %r_qtok, %r_Sq;".into());
    body.push("mov.f32 %f_acc, 0f00000000;".into());
    body.push("mov.f32 %f_lse, 0fFF800000;".into());
    body.push("@!%p_in bra L_DR_STORE;".into());
    body.push("mad.lo.u32 %r_qrow, %r_b, %r_Sq, %r_qtok;".into());
    body.push(format!("mad.lo.u32 %r_qrow, %r_qrow, {h_q}, %r_hq;"));
    body.push(format!("mul.wide.u32 %rd_orow, %r_qrow, {row_bytes};"));
    body.push("add.u64 %rd_dorow, %rd_do, %rd_orow;".into());
    body.push("add.u64 %rd_orow, %rd_o, %rd_orow;".into());
    body.push("mov.u32 %r_d, %r_lane;".into());
    body.push("L_DR_V:".into());
    body.push(format!("setp.ge.u32 %p_tmp, %r_d, {d_vec};"));
    body.push("@%p_tmp bra L_DR_VE;".into());
    body.push("shl.b32 %r_soff, %r_d, 4;".into());
    body.push("cvt.u64.u32 %rd_off, %r_soff;".into());
    body.push("add.u64 %rd_ptr, %rd_orow, %rd_off;".into());
    body.push("ld.global.v4.b32 {%r_v0, %r_v1, %r_v2, %r_v3}, [%rd_ptr];".into());
    emit_unpack_ldg128_to_f32(&mut body, spec.io_dtype);
    for u in 0..8 {
        body.push(format!("mov.f32 %f_w{u}, %f_u{u};"));
    }
    body.push("add.u64 %rd_ptr, %rd_dorow, %rd_off;".into());
    body.push("ld.global.v4.b32 {%r_v0, %r_v1, %r_v2, %r_v3}, [%rd_ptr];".into());
    emit_unpack_ldg128_to_f32(&mut body, spec.io_dtype);
    for u in 0..8 {
        body.push(format!("fma.rn.f32 %f_acc, %f_w{u}, %f_u{u}, %f_acc;"));
    }
    body.push("add.u32 %r_d, %r_d, 32;".into());
    body.push("bra L_DR_V;".into());
    body.push("L_DR_VE:".into());
    for delta in [16u32, 8, 4, 2, 1] {
        body.push("mov.b32 %b_shfl_in, %f_acc;".into());
        body.push(format!("shfl.sync.bfly.b32 %b_shfl_out, %b_shfl_in, {delta}, 31, 0xffffffff;"));
        body.push("mov.b32 %f_shfl, %b_shfl_out;".into());
        body.push("add.f32 %f_acc, %f_acc, %f_shfl;".into());
    }
    body.push("mad.lo.u32 %r_lse_idx, %r_bh, %r_Sq, %r_qtok;".into());
    body.push("mul.wide.u32 %rd_off, %r_lse_idx, 4;".into());
    body.push("add.u64 %rd_ptr, %rd_lse, %rd_off;".into());
    body.push("ld.global.f32 %f_lse, [%rd_ptr];".into());
    if req.has_sinks {
        body.push("setp.gt.f32 %p_tmp, %f_lse, 0fFF800000;".into());
        body.push("sub.f32 %f_tmp, %f_sink_l2, %f_lse;".into());
        body.push(format!("{ex2} %f_tmp, %f_tmp;"));
        body.push("mul.f32 %f_tmp, %f_tmp, %f_acc;".into());
        body.push("neg.f32 %f_tmp, %f_tmp;".into());
        body.push("selp.f32 %f_tmp, %f_tmp, 0f00000000, %p_tmp;".into());
        body.push("add.f32 %f_dsink_acc, %f_dsink_acc, %f_tmp;".into());
    }
    body.push("L_DR_STORE:".into());
    body.push("setp.eq.u32 %p_tmp, %r_lane, 0;".into());
    body.push("@!%p_tmp bra L_DR_NEXT;".into());
    body.push("shl.b32 %r_soff, %r_dr, 2;".into());
    body.push("add.u32 %r_saddr, %r_lse_addr, %r_soff;".into());
    body.push("st.shared.f32 [%r_saddr], %f_lse;".into());
    body.push("add.u32 %r_saddr, %r_drow_addr, %r_soff;".into());
    body.push("st.shared.f32 [%r_saddr], %f_acc;".into());
    body.push("L_DR_NEXT:".into());
    body.push("add.u32 %r_dr, %r_dr, 4;".into());
    body.push("bra L_DR_ROW;".into());
    body.push("L_DR_DONE:".into());
    if req.has_sinks {
        body.push("setp.eq.u32 %p_tmp, %r_lane, 0;".into());
        body.push("@!%p_tmp bra L_AFTER_DSINK;".into());
        body.push("mul.wide.u32 %rd_off, %r_hq, 4;".into());
        body.push("add.u64 %rd_ptr, %rd_dsinks, %rd_off;".into());
        body.push("red.global.add.f32 [%rd_ptr], %f_dsink_acc;".into());
        body.push("L_AFTER_DSINK:".into());
    }

    if req.has_doc_ids {
        emit_qsa_doc_load_and_bounds(
            &mut body, bq, "%r_qbase", "%r_Sq", "%rd_qdoc", "%r_qdoc_addr", 32, "%s_qmin",
            "%s_qmax", "Q",
        );
        if is_bw {
            body.push("shl.b32 %r_soff, %r_lrow, 2;".into());
            body.push("add.u32 %r_saddr, %r_qdoc_addr, %r_soff;".into());
            body.push("ld.shared.s32 %s_qd0, [%r_saddr];".into());
        } else {
            body.push("shl.b32 %r_soff, %r_row0, 2;".into());
            body.push("add.u32 %r_saddr, %r_qdoc_addr, %r_soff;".into());
            body.push("ld.shared.s32 %s_qd0, [%r_saddr];".into());
            body.push("shl.b32 %r_soff, %r_row1, 2;".into());
            body.push("add.u32 %r_saddr, %r_qdoc_addr, %r_soff;".into());
            body.push("ld.shared.s32 %s_qd1, [%r_saddr];".into());
        }
    }

    emit_qsa_stage_tile_4d(
        &mut body, "%rd_q", "%r_q_addr", "%r_qbase", "%r_Sq", "%r_hq", h_q, bq, d, core_matrix,
        threads, "Q",
    );
    emit_qsa_stage_tile_4d(
        &mut body, "%rd_do", "%r_do_addr", "%r_qbase", "%r_Sq", "%r_hq", h_q, bq, d, core_matrix,
        threads, "DO",
    );
    body.push("cp.async.commit_group;".into());
    if !req.has_doc_ids {
        // Loading documents synchronizes the block; other threads stored each row's normalizer.
        body.push("bar.sync 0;".into());
    }

    if is_bw {
        body.push("shl.b32 %r_soff, %r_lrow, 2;".into());
        body.push("add.u32 %r_saddr, %r_lse_addr, %r_soff;".into());
        body.push("ld.shared.f32 %f_lse0, [%r_saddr];".into());
        body.push("add.u32 %r_saddr, %r_drow_addr, %r_soff;".into());
        body.push("ld.shared.f32 %f_drow0, [%r_saddr];".into());
        for i in 0..8 {
            body.push(format!("mov.f32 %f_dq{i}, 0f00000000;"));
        }
        for c8 in 0..(d / 8) {
            body.push(format!("add.u32 %r_tcol, %r_tmem_dq_row, {};", c8 * 8));
            body.push("tcgen05.st.sync.aligned.32x32b.x8.b32 [%r_tcol], {%f_dq0,%f_dq1,%f_dq2,%f_dq3,%f_dq4,%f_dq5,%f_dq6,%f_dq7};".into());
        }
        body.push("tcgen05.wait::st.sync.aligned;".into());
        body.push("tcgen05.fence::before_thread_sync;".into());
        body.push("bar.sync 0;".into());
    } else {
        body.push("shl.b32 %r_soff, %r_row0, 2;".into());
        body.push("add.u32 %r_saddr, %r_lse_addr, %r_soff;".into());
        body.push("ld.shared.f32 %f_lse0, [%r_saddr];".into());
        body.push("add.u32 %r_saddr, %r_drow_addr, %r_soff;".into());
        body.push("ld.shared.f32 %f_drow0, [%r_saddr];".into());
        body.push("shl.b32 %r_soff, %r_row1, 2;".into());
        body.push("add.u32 %r_saddr, %r_lse_addr, %r_soff;".into());
        body.push("ld.shared.f32 %f_lse1, [%r_saddr];".into());
        body.push("add.u32 %r_saddr, %r_drow_addr, %r_soff;".into());
        body.push("ld.shared.f32 %f_drow1, [%r_saddr];".into());
        for i in 0..dq_regs {
            body.push(format!("mov.f32 %f_dq{i}, 0f00000000;"));
        }
    }

    body.push("mov.u32 %r_klo, 0;".into());
    body.push("mov.u32 %r_khi, %r_Skv;".into());
    match req.mask {
        AttentionMask::Full => {}
        AttentionMask::Causal => {
            body.push(format!("add.u32 %r_tmp, %r_qbase, {bq};"));
            body.push("min.u32 %r_khi, %r_khi, %r_tmp;".into());
        }
        AttentionMask::SlidingWindow { window_size } => {
            body.push(format!("add.u32 %r_tmp, %r_qbase, {bq};"));
            body.push("min.u32 %r_khi, %r_khi, %r_tmp;".into());
            body.push("add.u32 %r_qhi, %r_qbase, 1;".into());
            body.push(format!("setp.gt.u32 %p_tmp, %r_qhi, {window_size};"));
            body.push(format!("sub.u32 %r_tmp, %r_qhi, {window_size};"));
            body.push("selp.u32 %r_klo, %r_tmp, 0, %p_tmp;".into());
        }
    }

    let keys = KeyRing { req, stages: plan.stages, block_q: bq, block_kv: bkv, core_matrix, threads };
    let ring = keys.steps(&mut body);
    let turn = |body: &mut Vec<String>| {
        // Step 3a: S[64, bkv] = Q × K^T
        emit_qsa_tc_mma_ss(
            body, family, req.dtype, bq, bkv, d, "%r_q_addr", row_bytes, false, "%r_k_addr",
            row_bytes, false, "%r_tmem_scr", "%f_s", false, "BWD_QK",
        );

        // Step 3b: Compute masked P -> `smem_p` (and `P * dcap` -> `smem_ds` if softcap).
        if is_bw {
            body.push("add.u32 %r_qtok, %r_qbase, %r_lrow;".into());
            body.push("setp.gt.f32 %p_lse_ok, %f_lse0, 0fFF800000;".into());
            for c8 in 0..(bkv / 8) {
                let off = c8 * 8;
                body.push(format!("add.u32 %r_tcol, %r_tmem_scr_row, {off};"));
                body.push("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%f_s0,%f_s1,%f_s2,%f_s3,%f_s4,%f_s5,%f_s6,%f_s7}, [%r_tcol];".into());
                body.push("tcgen05.wait::ld.sync.aligned;".into());
                for j in 0..8u32 {
                    let col = off + j;
                    body.push(format!("mov.u32 %r_kloc, {col};"));
                    body.push(format!("add.u32 %r_ktok, %r_kbase, {col};"));
                    emit_qsa_pair_mask(body, req, "%r_qtok", "%r_ktok", "%s_qd0", "%r_kloc");
                    body.push("and.pred %p_mask, %p_mask, %p_lse_ok;".into());
                    if req.softcap {
                        emit_softcap_tanh_f32(body, &format!("%f_s{j}"), Some(&format!("%f_w{j}")), req.accurate);
                    } else {
                        body.push(format!("mul.rn.f32 %f_s{j}, %f_s{j}, %f_scale;"));
                    }
                    body.push(format!("sub.f32 %f_tmp, %f_s{j}, %f_lse0;"));
                    body.push(format!("{ex2} %f_tmp, %f_tmp;"));
                    body.push(format!("selp.f32 %f_s{j}, %f_tmp, 0f00000000, %p_mask;"));
                    if req.softcap {
                        body.push(format!("mul.f32 %f_w{j}, %f_s{j}, %f_w{j};"));
                    }
                }
                for pair in 0..4u32 {
                    body.push(format!("{pack_op} %r_pk{pair}, %f_s{}, %f_s{};", pair * 2 + 1, pair * 2));
                }
                body.push(format!("mov.u32 %r_pcolb, {};", off * 2));
                emit_core_matrix_k_major_addr(body, "%r_dst_p", "%r_p_addr", "%r_lrow", "%r_pcolb", p_row_bytes);
                body.push("@%p_lrow_ok st.shared.v4.b32 [%r_dst_p], {%r_pk0, %r_pk1, %r_pk2, %r_pk3};".into());
                if req.softcap {
                    for pair in 0..4u32 {
                        body.push(format!("{pack_op} %r_pk{pair}, %f_w{}, %f_w{};", pair * 2 + 1, pair * 2));
                    }
                    emit_core_matrix_k_major_addr(body, "%r_dst_p", "%r_ds_addr", "%r_lrow", "%r_pcolb", p_row_bytes);
                    body.push("@%p_lrow_ok st.shared.v4.b32 [%r_dst_p], {%r_pk0, %r_pk1, %r_pk2, %r_pk3};".into());
                }
            }
            body.push("tcgen05.fence::before_thread_sync;".into());
        } else {
            body.push("add.u32 %r_qtok0, %r_qbase, %r_row0;".into());
            body.push("add.u32 %r_qtok1, %r_qbase, %r_row1;".into());
            body.push("setp.gt.f32 %p_lse0_ok, %f_lse0, 0fFF800000;".into());
            body.push("setp.gt.f32 %p_lse1_ok, %f_lse1, 0fFF800000;".into());
            for g in 0..s_groups {
                let r0 = g * 4;
                for (row_r, qtok, qdoc, lse_r, lse_p, s_lo, s_hi) in [
                    ("%r_row0", "%r_qtok0", "%s_qd0", "%f_lse0", "%p_lse0_ok", r0, r0 + 1),
                    ("%r_row1", "%r_qtok1", "%s_qd1", "%f_lse1", "%p_lse1_ok", r0 + 2, r0 + 3),
                ] {
                    for (cd, si, wi) in [(0u32, s_lo, 0usize), (1u32, s_hi, 1usize)] {
                        body.push(format!("add.u32 %r_kloc, %r_c2, {};", g * 8 + cd));
                        body.push("add.u32 %r_ktok, %r_kbase, %r_kloc;".into());
                        emit_qsa_pair_mask(body, req, qtok, "%r_ktok", qdoc, "%r_kloc");
                        body.push(format!("and.pred %p_mask, %p_mask, {lse_p};"));
                        if req.softcap {
                            emit_softcap_tanh_f32(body, &format!("%f_s{si}"), Some(&format!("%f_w{wi}")), req.accurate);
                        } else {
                            body.push(format!("mul.rn.f32 %f_s{si}, %f_s{si}, %f_scale;"));
                        }
                        body.push(format!("sub.f32 %f_tmp, %f_s{si}, {lse_r};"));
                        body.push(format!("{ex2} %f_tmp, %f_tmp;"));
                        body.push(format!("selp.f32 %f_s{si}, %f_tmp, 0f00000000, %p_mask;"));
                        if req.softcap {
                            body.push(format!("mul.f32 %f_w{wi}, %f_s{si}, %f_w{wi};"));
                        }
                    }
                    body.push(format!("{pack_op} %r_pk0, %f_s{s_hi}, %f_s{s_lo};"));
                    body.push(format!("add.u32 %r_pcolb, %r_c2, {};", g * 8));
                    body.push("shl.b32 %r_pcolb, %r_pcolb, 1;".into());
                    if core_matrix {
                        emit_core_matrix_k_major_addr(body, "%r_dst_p", "%r_p_addr", row_r, "%r_pcolb", p_row_bytes);
                    } else {
                        body.push(format!("mad.lo.u32 %r_dst_p, {row_r}, {p_row_bytes}, %r_pcolb;"));
                        body.push("add.u32 %r_dst_p, %r_p_addr, %r_dst_p;".into());
                    }
                    body.push("st.shared.b32 [%r_dst_p], %r_pk0;".into());
                    if req.softcap {
                        body.push(format!("{pack_op} %r_pk1, %f_w1, %f_w0;"));
                        if core_matrix {
                            emit_core_matrix_k_major_addr(body, "%r_dst_p", "%r_ds_addr", row_r, "%r_pcolb", p_row_bytes);
                        } else {
                            body.push(format!("mad.lo.u32 %r_dst_p, {row_r}, {p_row_bytes}, %r_pcolb;"));
                            body.push("add.u32 %r_dst_p, %r_ds_addr, %r_dst_p;".into());
                        }
                        body.push("st.shared.b32 [%r_dst_p], %r_pk1;".into());
                    }
                }
            }
        }
        body.push("bar.sync 0;".into());

        // Step 3c: dP[64, bkv] = dO × V^T
        emit_qsa_tc_mma_ss(
            body, family, req.dtype, bq, bkv, d, "%r_do_addr", row_bytes, false, "%r_v_addr",
            row_bytes, false, "%r_tmem_scr", "%f_s", false, "BWD_DP",
        );

        // Step 3d: `dS = (P * dcap) * (dP - D_row) * scale_nat` -> pack into `smem_ds`.
        let p_eff_addr = if req.softcap { "%r_ds_addr" } else { "%r_p_addr" };
        if is_bw {
            for c8 in 0..(bkv / 8) {
                let off = c8 * 8;
                body.push(format!("add.u32 %r_tcol, %r_tmem_scr_row, {off};"));
                body.push("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%f_s0,%f_s1,%f_s2,%f_s3,%f_s4,%f_s5,%f_s6,%f_s7}, [%r_tcol];".into());
                body.push("tcgen05.wait::ld.sync.aligned;".into());
                body.push("mov.b32 %r_v0, 0;".into());
                body.push("mov.b32 %r_v1, 0;".into());
                body.push("mov.b32 %r_v2, 0;".into());
                body.push("mov.b32 %r_v3, 0;".into());
                body.push(format!("mov.u32 %r_pcolb, {};", off * 2));
                emit_core_matrix_k_major_addr(body, "%r_dst_p", p_eff_addr, "%r_lrow", "%r_pcolb", p_row_bytes);
                body.push("@%p_lrow_ok ld.shared.v4.b32 {%r_v0, %r_v1, %r_v2, %r_v3}, [%r_dst_p];".into());
                emit_unpack_ldg128_to_f32(body, spec.io_dtype);
                for j in 0..8 {
                    body.push(format!("sub.f32 %f_tmp, %f_s{j}, %f_drow0;"));
                    body.push(format!("mul.f32 %f_tmp, %f_tmp, %f_u{j};"));
                    body.push(format!("mul.f32 %f_s{j}, %f_tmp, %f_scale_nat;"));
                }
                for pair in 0..4u32 {
                    body.push(format!("{pack_op} %r_pk{pair}, %f_s{}, %f_s{};", pair * 2 + 1, pair * 2));
                }
                emit_core_matrix_k_major_addr(body, "%r_dst_p", "%r_ds_addr", "%r_lrow", "%r_pcolb", p_row_bytes);
                body.push("@%p_lrow_ok st.shared.v4.b32 [%r_dst_p], {%r_pk0, %r_pk1, %r_pk2, %r_pk3};".into());
            }
            body.push("tcgen05.fence::before_thread_sync;".into());
        } else {
            for g in 0..s_groups {
                let r0 = g * 4;
                for (row_r, drow_r, s_lo, s_hi) in [
                    ("%r_row0", "%f_drow0", r0, r0 + 1),
                    ("%r_row1", "%f_drow1", r0 + 2, r0 + 3),
                ] {
                    body.push(format!("add.u32 %r_pcolb, %r_c2, {};", g * 8));
                    body.push("shl.b32 %r_pcolb, %r_pcolb, 1;".into());
                    if core_matrix {
                        emit_core_matrix_k_major_addr(body, "%r_dst_p", p_eff_addr, row_r, "%r_pcolb", p_row_bytes);
                    } else {
                        body.push(format!("mad.lo.u32 %r_dst_p, {row_r}, {p_row_bytes}, %r_pcolb;"));
                        body.push(format!("add.u32 %r_dst_p, {p_eff_addr}, %r_dst_p;"));
                    }
                    body.push("ld.shared.b32 %r_v0, [%r_dst_p];".into());
                    emit_unpack_pair_b32_to_f32(body, "%r_v0", "%f_u0", "%f_u1", req.dtype);
                    body.push(format!("sub.f32 %f_tmp, %f_s{s_lo}, {drow_r};"));
                    body.push("mul.f32 %f_tmp, %f_tmp, %f_u0;".into());
                    body.push(format!("mul.f32 %f_s{s_lo}, %f_tmp, %f_scale_nat;"));
                    body.push(format!("sub.f32 %f_tmp, %f_s{s_hi}, {drow_r};"));
                    body.push("mul.f32 %f_tmp, %f_tmp, %f_u1;".into());
                    body.push(format!("mul.f32 %f_s{s_hi}, %f_tmp, %f_scale_nat;"));
                    body.push(format!("{pack_op} %r_pk0, %f_s{s_hi}, %f_s{s_lo};"));
                    if core_matrix {
                        emit_core_matrix_k_major_addr(body, "%r_dst_p", "%r_ds_addr", row_r, "%r_pcolb", p_row_bytes);
                    } else {
                        body.push(format!("mad.lo.u32 %r_dst_p, {row_r}, {p_row_bytes}, %r_pcolb;"));
                        body.push("add.u32 %r_dst_p, %r_ds_addr, %r_dst_p;".into());
                    }
                    body.push("st.shared.b32 [%r_dst_p], %r_pk0;".into());
                }
            }
        }
        if core_matrix {
            body.push("fence.proxy.async.shared::cta;".into());
        }
        body.push("bar.sync 0;".into());

        // Step 3e: dQ[64, D] += dS[64, bkv] × K[bkv, D]. On `tcgen05` it runs beside dV, which completes after it.
        if is_bw {
            body.push("@!%p_t0 bra L_BW_DQ_RUNS;".into());
            body.push("tcgen05.fence::after_thread_sync;".into());
            emit_qsa_tcgen05_products(
                body, req.dtype, bq, d, bkv, "%r_ds_addr", p_row_bytes, false, "%r_k_addr",
                row_bytes, true, "%r_tmem_dq", true,
            );
            body.push("L_BW_DQ_RUNS:".into());
        } else {
            emit_qsa_tc_mma_ss(
                body, family, req.dtype, bq, d, bkv, "%r_ds_addr", p_row_bytes, false,
                "%r_k_addr", row_bytes, true, "%r_tmem_dq", "%f_dq", true, "BWD_DQ",
            );
        }

        // Step 3f: dV[bkv, D] = P^T[bkv, 64] × dO[64, D] -> atomic add into global F32 `dV`.
        gradient.emit(body, ("%r_p_addr", "%r_do_addr"), "%rd_dv", "DV");
    };
    let finish = |body: &mut Vec<String>| {
        // Step 3g: dK[bkv, D] = dS^T[bkv, 64] × Q[64, D] -> atomic add into global F32 `dK`. It needs no key or
        // value, so their stage loads the next tile meanwhile.
        gradient.emit(body, ("%r_ds_addr", "%r_q_addr"), "%rd_dk", "DK");
    };
    keys.run(&mut body, ring, "L_BWD_KV_DONE", &turn, &finish);

    // Step 4: Store pinned `dQ[64, D]` directly to global `io_dtype` `dQ` (zero atomics).
    body.push("L_BWD_KV_DONE:".into());
    // Without a tile nothing waited for the queries.
    body.push("cp.async.wait_group 0;".into());
    if is_bw {
        let mut drained = 0;
        body.push("tcgen05.fence::after_thread_sync;".into());
        body.push("add.u32 %r_qtok, %r_qbase, %r_lrow;".into());
        body.push("setp.lt.u32 %p_tmp, %r_qtok, %r_Sq;".into());
        body.push("and.pred %p_row_act, %p_lrow_ok, %p_tmp;".into());
        body.push("mad.lo.u32 %r_qrow, %r_b, %r_Sq, %r_qtok;".into());
        body.push(format!("mad.lo.u32 %r_qrow, %r_qrow, {h_q}, %r_hq;"));
        body.push(format!("mul.wide.u32 %rd_dqrow, %r_qrow, {row_bytes};"));
        body.push("add.u64 %rd_dqrow, %rd_dq, %rd_dqrow;".into());
        for c8 in 0..(d / 8) {
            let off = c8 * 8;
            body.push(format!("add.u32 %r_tcol, %r_tmem_dq_row, {off};"));
            body.push("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%f_dq0,%f_dq1,%f_dq2,%f_dq3,%f_dq4,%f_dq5,%f_dq6,%f_dq7}, [%r_tcol];".into());
            body.push("tcgen05.wait::ld.sync.aligned;".into());
            drained = body.len();
            body.push(format!("@!%p_row_act bra L_BW_DQ_{c8};"));
            for pair in 0..4u32 {
                body.push(format!("{pack_op} %r_pk{pair}, %f_dq{}, %f_dq{};", pair * 2 + 1, pair * 2));
            }
            body.push(format!("add.u64 %rd_ptr, %rd_dqrow, {};", off * 2));
            body.push("st.global.v4.b32 [%rd_ptr], {%r_pk0, %r_pk1, %r_pk2, %r_pk3};".into());
            body.push(format!("L_BW_DQ_{c8}:"));
        }
        insert_tmem_free(&mut body, drained, ("%r_tmem_dq", plan.tmem_columns), 1, "%p_w0");
    } else {
        for (ri, row_r) in [(0usize, "%r_row0"), (1usize, "%r_row1")] {
            body.push(format!("add.u32 %r_qtok, %r_qbase, {row_r};"));
            body.push("setp.lt.u32 %p_row_act, %r_qtok, %r_Sq;".into());
            body.push(format!("@!%p_row_act bra L_T2_DQ_{ri};"));
            body.push("mad.lo.u32 %r_qrow, %r_b, %r_Sq, %r_qtok;".into());
            body.push(format!("mad.lo.u32 %r_qrow, %r_qrow, {h_q}, %r_hq;"));
            body.push(format!("mul.wide.u32 %rd_dqrow, %r_qrow, {row_bytes};"));
            body.push("add.u64 %rd_dqrow, %rd_dq, %rd_dqrow;".into());
            for g in 0..d_groups {
                let r_lo = g * 4 + (ri as u32) * 2;
                let r_hi = r_lo + 1;
                body.push(format!("{pack_op} %r_pk0, %f_dq{r_hi}, %f_dq{r_lo};"));
                body.push(format!("add.u32 %r_col, %r_c2, {};", g * 8));
                body.push("mul.wide.u32 %rd_off, %r_col, 2;".into());
                body.push("add.u64 %rd_ptr, %rd_dqrow, %rd_off;".into());
                body.push("st.global.b32 [%rd_ptr], %r_pk0;".into());
            }
            body.push(format!("L_T2_DQ_{ri}:"));
        }
    }

    body.push("L_EXIT:".into());
    if req.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let reg_decls = with_key_ring(vec![
        PtxRegDecl::named(
            PtxType::Pred,
            &[
                "%p_oob", "%p_t0", "%p_w0", "%p_tmp", "%p_doc_in", "%p_cp_done", "%p_in",
                "%p_kdone", "%p_disj", "%p_mask", "%p_row_act", "%p_lrow_ok", "%p_lse_ok",
                "%p_lse0_ok", "%p_lse1_ok", "%p_acc", "%p_wait", "%p_kact",
            ],
        ),
        PtxRegDecl::named(PtxType::B16, &["%h0"]),
        PtxRegDecl::named(
            PtxType::S32,
            &["%s_docv", "%s_dmin", "%s_dmax", "%s_qmin", "%s_qmax", "%s_kmin", "%s_kmax", "%s_qd0", "%s_qd1", "%s_kd"],
        ),
        PtxRegDecl::named(
            PtxType::B32,
            &[
                "%b_shfl_in", "%b_shfl_out", "%r_idesc", "%r_tmem_dq", "%r_tmem_scr", "%r_pk0",
                "%r_pk1", "%r_pk2", "%r_pk3", "%r_a0", "%r_a1", "%r_a2", "%r_a3", "%r_b0", "%r_b1",
                "%r_v0", "%r_v1", "%r_v2", "%r_v3",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_B", "%r_Sq", "%r_Skv", "%r_tid", "%r_lane", "%r_warp", "%r_qbase", "%r_b",
                "%r_hq", "%r_bh", "%r_hkv", "%r_smem_base", "%r_qdoc_addr", "%r_kdoc_addr",
                "%r_q_addr", "%r_do_addr", "%r_k_addr", "%r_v_addr", "%r_p_addr", "%r_ds_addr",
                "%r_lse_addr", "%r_drow_addr", "%r_bar_mma", "%r_taddr",
                "%r_tmem_dq_row", "%r_tmem_scr_row", "%r_tcol", "%r_lrow", "%r_par",
                "%r_grp", "%r_clane", "%r_row0", "%r_row1", "%r_lm_arow", "%r_lm_acol",
                "%r_lm_brow", "%r_lm_bcol", "%r_lm_atrow", "%r_lm_atcol", "%r_weff", "%r_ar",
                "%r_ac", "%r_br", "%r_ld", "%r_dr", "%r_d", "%r_u0", "%r_doc_s", "%r_doc_n",
                "%r_doc_i", "%r_soff", "%r_saddr", "%r_cp", "%r_cp_bytes", "%r_lr", "%r_lc",
                "%r_seq", "%r_row", "%r_src_sz", "%r_dst_cp", "%r_dst_p", "%r_cm_t", "%r_klo",
                "%r_khi", "%r_qhi", "%r_tmp", "%r_kbase", "%r_da", "%r_db", "%r_qtok", "%r_qtok0",
                "%r_qtok1", "%r_kloc", "%r_ktok", "%r_pcolb", "%r_lse_idx", "%r_qrow", "%r_kv_row",
                "%r_c2", "%r_col", "%r_b_cols",
            ],
        ),
        PtxRegDecl::named(PtxType::B64, &["%rd_da", "%rd_db"]),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_q", "%rd_k", "%rd_v", "%rd_o", "%rd_do", "%rd_lse", "%rd_sinks", "%rd_dsinks",
                "%rd_qdoc", "%rd_kdoc", "%rd_dq", "%rd_dk", "%rd_dv", "%rd_smem", "%rd_off",
                "%rd_ptr", "%rd_tmp", "%rd_orow", "%rd_dorow", "%rd_dqrow", "%rd_kvrow",
            ],
        ),
        PtxRegDecl::bank(PtxType::F32, "%f_dq", dq_regs),
        PtxRegDecl::bank(PtxType::F32, "%f_s", s_regs),
        PtxRegDecl::bank(PtxType::F32, "%f_u", 8),
        PtxRegDecl::bank(PtxType::F32, "%f_w", 8),
        PtxRegDecl::named(
            PtxType::F32,
            &[
                "%f_scale", "%f_scale_nat", "%f_cap", "%f_cap_log2e", "%f_scale_inv_cap",
                "%f_sink_l2", "%f_dsink_acc", "%f_acc", "%f_lse", "%f_lse0", "%f_lse1",
                "%f_drow0", "%f_drow1", "%f_shfl", "%f_tmp", "%f_sc_z", "%f_sc_e", "%f_sc_den",
                "%f_t",
            ],
        ),
    ]);

    PtxKernel {
        name: kernel_name,
        params,
        directives: KernelDirectives {
            reqntid: Some([threads, 1, 1]),
            maxntid: None,
            minnctapersm: Some(1),
            reqnctapercluster: None,
        },
        extern_shared_sym: Some("smem_qsab".into()),
        reg_decls,
        body: body.into(),
    }
}

/// A Q-stationary backward's gradient of its keys or values, `[bkv, D] = Aᵀ[bkv, bq] × B[bq, D]` (`dV` of `P` and
/// `dO`, `dK` of `dS` and `Q`), which it adds atomically into global F32 `[B, Skv, Hkv, D]`: whole in TMEM on
/// Blackwell; elsewhere in the registers of a tile of scores, so columns of `D` as many as the tile has keys at a time,
/// each its own product of the columns of `B` it takes.
struct Gradient {
    family: NvidiaIsaFamily,
    dtype: MmaDType,
    block_kv: u32,
    block_q: u32,
    d: u32,
    h_kv: u32,
    /// Whether the operands lie in core matrices (`tcgen05` and `wgmma`), and not in rows.
    core_matrix: bool,
}

impl Gradient {
    fn emit(&self, body: &mut Vec<String>, (a, b): (&str, &str), dst_ptr_reg: &str, tag: &str) {
        let &Self { family, dtype, block_kv, block_q, d, h_kv, core_matrix } = self;
        let is_bw = matches!(family, NvidiaIsaFamily::BlackwellTcgen05Tmem);
        let columns = if is_bw { d } else { d.min(block_kv) };
        for (part, first) in (0..d).step_by(columns as usize).enumerate() {
            let width = columns.min(d - first);
            let (tag, b) = if first == 0 {
                (tag.to_string(), b.to_string())
            } else {
                // Eight columns of a core-matrix operand lie in one 128-byte matrix of every eight rows.
                let offset = if core_matrix { first * 16 } else { first * 2 };
                body.push(format!("add.u32 %r_b_cols, {b}, {offset};"));
                (format!("{tag}{part}"), "%r_b_cols".to_string())
            };
            emit_qsa_tc_mma_ss(
                body, family, dtype, block_kv, width, block_q, a, block_kv * 2, true, &b, d * 2, true,
                "%r_tmem_scr", "%f_s", false, &format!("BWD_{tag}"),
            );
            emit_qsa_bwd_kv_atomic_scatter(body, is_bw, block_kv, (first, width, d), h_kv, dst_ptr_reg, &tag);
        }
    }
}

/// Atomically scatters columns `[first, first + width)` of `dV[bkv, D]` or `dK[bkv, D]` from TMEM scratch `[D, D + D)`
/// (Blackwell, all of them) or Table-139 `%f_s` registers (Hopper / SM120 / Ampere / Ada) into global F32
/// `[B, Skv, Hkv, D]`.
fn emit_qsa_bwd_kv_atomic_scatter(
    body: &mut Vec<String>,
    is_bw: bool,
    bkv: u32,
    (first, width, d): (u32, u32, u32),
    h_kv: u32,
    dst_ptr_reg: &str,
    tag: &str,
) {
    if is_bw {
        body.push("add.u32 %r_ktok, %r_kbase, %r_lrow;".into());
        body.push("setp.lt.u32 %p_tmp, %r_ktok, %r_Skv;".into());
        body.push("and.pred %p_kact, %p_lrow_ok, %p_tmp;".into());
        body.push("mad.lo.u32 %r_kv_row, %r_b, %r_Skv, %r_ktok;".into());
        body.push(format!("mad.lo.u32 %r_kv_row, %r_kv_row, {h_kv}, %r_hkv;"));
        body.push(format!("mul.wide.u32 %rd_kvrow, %r_kv_row, {};", d * 4));
        body.push(format!("add.u64 %rd_kvrow, {dst_ptr_reg}, %rd_kvrow;"));
        for c8 in 0..(d / 8) {
            let off = c8 * 8;
            body.push(format!("add.u32 %r_tcol, %r_tmem_scr_row, {off};"));
            body.push("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%f_s0,%f_s1,%f_s2,%f_s3,%f_s4,%f_s5,%f_s6,%f_s7}, [%r_tcol];".into());
            body.push("tcgen05.wait::ld.sync.aligned;".into());
            if c8 + 1 == d / 8 {
                // The next product may overwrite these columns while the last of them are added.
                emit_tmem_barrier(body, 1);
            }
            body.push(format!("@!%p_kact bra L_SC_{tag}_{c8};"));
            for j in [0u32, 4] {
                body.push(format!("add.u64 %rd_ptr, %rd_kvrow, {};", (off + j) * 4));
                body.push(format!("red.global.add.v4.f32 [%rd_ptr], {};", lanes_of_four("%f_s", j)));
            }
            body.push(format!("L_SC_{tag}_{c8}:"));
        }
    } else {
        for (ri, row_r) in [(0usize, "%r_row0"), (1usize, "%r_row1")] {
            body.push(format!("setp.lt.u32 %p_kact, {row_r}, {bkv};"));
            body.push(format!("add.u32 %r_ktok, %r_kbase, {row_r};"));
            body.push("setp.lt.u32 %p_tmp, %r_ktok, %r_Skv;".into());
            body.push("and.pred %p_kact, %p_kact, %p_tmp;".into());
            body.push(format!("@!%p_kact bra L_SC_{tag}_{ri};"));
            body.push("mad.lo.u32 %r_kv_row, %r_b, %r_Skv, %r_ktok;".into());
            body.push(format!("mad.lo.u32 %r_kv_row, %r_kv_row, {h_kv}, %r_hkv;"));
            body.push(format!("mul.wide.u32 %rd_kvrow, %r_kv_row, {};", d * 4));
            body.push(format!("add.u64 %rd_kvrow, {dst_ptr_reg}, %rd_kvrow;"));
            for g in 0..width / 8 {
                let r_lo = g * 4 + (ri as u32) * 2;
                let r_hi = r_lo + 1;
                body.push(format!("add.u32 %r_col, %r_c2, {};", first + g * 8));
                body.push("mul.wide.u32 %rd_off, %r_col, 4;".into());
                body.push("add.u64 %rd_ptr, %rd_kvrow, %rd_off;".into());
                body.push(format!("red.global.add.f32 [%rd_ptr], %f_s{r_lo};"));
                body.push(format!("red.global.add.f32 [%rd_ptr + 4], %f_s{r_hi};"));
            }
            body.push(format!("L_SC_{tag}_{ri}:"));
        }
    }
}

// ---------------------------------------------------------------------------
// Vectorized LDG.E.128 Arbitrary-Dim QSA Forward & Backward (MLA 576/512, Tf32, tiny Sq)
// ---------------------------------------------------------------------------

fn build_vec_qsa_fwd_kernel(
    spec: QsaAttentionSpec,
    plan: AttentionLaunchPlan,
    kernel_name: String,
    params: Vec<PtxParam>,
) -> PtxKernel {
    let req = spec.req;
    let elem_bytes = spec.io_dtype.element_bytes();
    let threads = plan.threads_per_block;
    let warps = threads / 32;
    let dqk = req.head_dim;
    let dv = req.value_dim;
    let h_q = req.num_q_heads;
    let h_kv = req.num_kv_heads;
    let gqa = plan.gqa_ratio;
    let vec_k = (dqk * elem_bytes).is_multiple_of(16);
    let vec_v = (dv * elem_bytes).is_multiple_of(16);
    let vec_elems = 16 / elem_bytes;
    let q_smem_off: u32 = 128;
    let o_smem_off: u32 = q_smem_off + dqk * 4;
    let ex2 = if req.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };

    let mut body = Vec::with_capacity(340);
    body.push("// Stage 4 QSA LDG.E.128 / arbitrary-dim Forward Attention".into());
    if req.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    emit_load_global_ptr(&mut body, "%rd_q", "p_q");
    emit_load_global_ptr(&mut body, "%rd_k", "p_k");
    emit_load_global_ptr(&mut body, "%rd_v", "p_v");
    if req.has_sinks {
        emit_load_global_ptr(&mut body, "%rd_sinks", "p_sinks");
    }
    if req.has_doc_ids {
        emit_load_global_ptr(&mut body, "%rd_qdoc", "p_q_doc");
        emit_load_global_ptr(&mut body, "%rd_kdoc", "p_k_doc");
    }
    emit_load_global_ptr(&mut body, "%rd_out", "p_out");
    emit_load_global_ptr(&mut body, "%rd_lse", "p_lse");
    body.push("ld.param.u32 %r_B, [p_batch];".into());
    body.push("ld.param.u32 %r_Sq, [p_seq_q];".into());
    body.push("ld.param.u32 %r_Skv, [p_seq_kv];".into());
    body.push("ld.param.f32 %f_scale, [p_scale_log2e];".into());
    body.push("ld.param.f32 %f_cap, [p_softcap];".into());

    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("and.b32 %r_lane, %r_tid, 31;".into());
    body.push("shr.u32 %r_warp, %r_tid, 5;".into());
    body.push("mov.u32 %r_qi, %ctaid.x;".into());
    body.push("mov.u32 %r_b, %ctaid.y;".into());
    body.push("mov.u32 %r_hq, %ctaid.z;".into());
    body.push("setp.ge.u32 %p_oob, %r_b, %r_B;".into());
    body.push("@%p_oob bra L_EXIT;".into());
    body.push("setp.ge.u32 %p_oob, %r_qi, %r_Sq;".into());
    body.push("@%p_oob bra L_EXIT;".into());
    body.push(format!("setp.ge.u32 %p_oob, %r_hq, {h_q};"));
    body.push("@%p_oob bra L_EXIT;".into());
    body.push(format!("mad.lo.u32 %r_bh, %r_b, {h_q}, %r_hq;"));
    body.push(format!("div.u32 %r_hkv, %r_hq, {gqa};"));
    if req.softcap {
        emit_softcap_prologue_f32(&mut body, "%f_scale", "%f_cap", req.accurate);
    }

    body.push("mov.u64 %rd_smem, smem_qsa;".into());
    body.push("cvt.u32.u64 %r_smem_base, %rd_smem;".into());
    body.push(format!("add.u32 %r_q_base, %r_smem_base, {q_smem_off};"));
    body.push(format!("add.u32 %r_o_base, %r_smem_base, {o_smem_off};"));

    if req.has_doc_ids {
        body.push("mad.lo.u32 %r_tmp, %r_b, %r_Sq, %r_qi;".into());
        body.push("mul.wide.u32 %rd_off, %r_tmp, 4;".into());
        body.push("add.u64 %rd_ptr, %rd_qdoc, %rd_off;".into());
        body.push("ld.global.u32 %r_qdoc_id, [%rd_ptr];".into());
    }

    body.push("mad.lo.u32 %r_qrow, %r_b, %r_Sq, %r_qi;".into());
    body.push(format!("mad.lo.u32 %r_qrow, %r_qrow, {h_q}, %r_hq;"));
    body.push(format!("mul.wide.u32 %rd_qrow, %r_qrow, {};", dqk * elem_bytes));
    body.push("add.u64 %rd_qrow, %rd_q, %rd_qrow;".into());
    body.push("mov.u32 %r_d, %r_tid;".into());
    body.push("L_LQ:".into());
    if vec_k {
        let n_vec = dqk / vec_elems;
        body.push(format!("setp.ge.u32 %p_ddone, %r_d, {n_vec};"));
        body.push("@%p_ddone bra L_LQE;".into());
        body.push("shl.b32 %r_soff, %r_d, 4;".into());
        body.push("cvt.u64.u32 %rd_off, %r_soff;".into());
        body.push("add.u64 %rd_ptr, %rd_qrow, %rd_off;".into());
        body.push("ld.global.v4.b32 {%r_v0, %r_v1, %r_v2, %r_v3}, [%rd_ptr];".into());
        emit_unpack_ldg128_to_f32(&mut body, spec.io_dtype);
        body.push(format!("mul.lo.u32 %r_soff, %r_d, {};", vec_elems * 4));
        body.push("add.u32 %r_saddr, %r_q_base, %r_soff;".into());
        for u in 0..vec_elems {
            body.push(format!("st.shared.f32 [%r_saddr + {}], %f_u{u};", u * 4));
        }
    } else {
        body.push(format!("setp.ge.u32 %p_ddone, %r_d, {dqk};"));
        body.push("@%p_ddone bra L_LQE;".into());
        body.push(format!("mul.wide.u32 %rd_off, %r_d, {elem_bytes};"));
        body.push("add.u64 %rd_ptr, %rd_qrow, %rd_off;".into());
        emit_scalar_load_to_f32(&mut body, "%f_v", "%rd_ptr", spec.io_dtype);
        body.push("shl.b32 %r_soff, %r_d, 2;".into());
        body.push("add.u32 %r_saddr, %r_q_base, %r_soff;".into());
        body.push("st.shared.f32 [%r_saddr], %f_v;".into());
    }
    body.push(format!("add.u32 %r_d, %r_d, {threads};"));
    body.push("bra L_LQ;".into());
    body.push("L_LQE:".into());

    body.push("mov.u32 %r_d, %r_tid;".into());
    body.push("L_ZO:".into());
    body.push(format!("setp.ge.u32 %p_ddone, %r_d, {dv};"));
    body.push("@%p_ddone bra L_ZOE;".into());
    body.push("shl.b32 %r_soff, %r_d, 2;".into());
    body.push("add.u32 %r_saddr, %r_o_base, %r_soff;".into());
    body.push("st.shared.f32 [%r_saddr], 0f00000000;".into());
    body.push(format!("add.u32 %r_d, %r_d, {threads};"));
    body.push("bra L_ZO;".into());
    body.push("L_ZOE:".into());
    body.push("bar.sync 0;".into());

    body.push("mov.u32 %r_klo, 0;".into());
    body.push("mov.u32 %r_khi, %r_Skv;".into());
    match req.mask {
        AttentionMask::Full => {}
        AttentionMask::Causal => {
            body.push("add.u32 %r_qhi, %r_qi, 1;".into());
            body.push("min.u32 %r_khi, %r_khi, %r_qhi;".into());
        }
        AttentionMask::SlidingWindow { window_size } => {
            body.push("add.u32 %r_qhi, %r_qi, 1;".into());
            body.push("min.u32 %r_khi, %r_khi, %r_qhi;".into());
            body.push(format!("setp.gt.u32 %p_tmp, %r_qhi, {window_size};"));
            body.push(format!("sub.u32 %r_tmp, %r_qhi, {window_size};"));
            body.push("selp.u32 %r_klo, %r_tmp, 0, %p_tmp;".into());
        }
    }

    body.push("mov.f32 %f_m, 0fff800000;".into());
    body.push("mov.f32 %f_l, 0f00000000;".into());
    if req.has_sinks {
        body.push("mul.wide.u32 %rd_off, %r_hq, 4;".into());
        body.push("add.u64 %rd_ptr, %rd_sinks, %rd_off;".into());
        body.push("ld.global.f32 %f_m, [%rd_ptr];".into());
        body.push("mul.f32 %f_m, %f_m, 0f3fb8aa3b;".into());
        body.push("mov.f32 %f_l, 0f3f800000;".into());
    }

    body.push("mov.u32 %r_k, %r_klo;".into());
    body.push("L_KV_LOOP:".into());
    body.push("setp.ge.u32 %p_kdone, %r_k, %r_khi;".into());
    body.push("@%p_kdone bra L_KV_DONE;".into());

    if req.has_doc_ids {
        body.push("mad.lo.u32 %r_tmp, %r_b, %r_Skv, %r_k;".into());
        body.push("mul.wide.u32 %rd_off, %r_tmp, 4;".into());
        body.push("add.u64 %rd_ptr, %rd_kdoc, %rd_off;".into());
        body.push("ld.global.u32 %r_kdoc_id, [%rd_ptr];".into());
        body.push("setp.ne.u32 %p_doc_skip, %r_kdoc_id, %r_qdoc_id;".into());
        body.push("@%p_doc_skip bra L_KV_NEXT;".into());
    }

    body.push("mad.lo.u32 %r_kv_row, %r_b, %r_Skv, %r_k;".into());
    body.push(format!("mad.lo.u32 %r_kv_row, %r_kv_row, {h_kv}, %r_hkv;"));
    body.push(format!("mul.wide.u32 %rd_krow, %r_kv_row, {};", dqk * elem_bytes));
    body.push("add.u64 %rd_krow, %rd_k, %rd_krow;".into());
    body.push(format!("mul.wide.u32 %rd_vrow, %r_kv_row, {};", dv * elem_bytes));
    body.push("add.u64 %rd_vrow, %rd_v, %rd_vrow;".into());

    body.push("mov.f32 %f_acc, 0f00000000;".into());
    body.push("mov.u32 %r_d, %r_tid;".into());
    body.push("L_DOT:".into());
    if vec_k {
        let n_vec = dqk / vec_elems;
        body.push(format!("setp.ge.u32 %p_ddone, %r_d, {n_vec};"));
        body.push("@%p_ddone bra L_DOTE;".into());
        body.push("shl.b32 %r_soff, %r_d, 4;".into());
        body.push("cvt.u64.u32 %rd_off, %r_soff;".into());
        body.push("add.u64 %rd_ptr, %rd_krow, %rd_off;".into());
        body.push("ld.global.v4.b32 {%r_v0, %r_v1, %r_v2, %r_v3}, [%rd_ptr];".into());
        emit_unpack_ldg128_to_f32(&mut body, spec.io_dtype);
        body.push(format!("mul.lo.u32 %r_soff, %r_d, {};", vec_elems * 4));
        body.push("add.u32 %r_saddr, %r_q_base, %r_soff;".into());
        for u in 0..vec_elems {
            body.push(format!("ld.shared.f32 %f_qv, [%r_saddr + {}];", u * 4));
            body.push(format!("fma.rn.f32 %f_acc, %f_qv, %f_u{u}, %f_acc;"));
        }
    } else {
        body.push(format!("setp.ge.u32 %p_ddone, %r_d, {dqk};"));
        body.push("@%p_ddone bra L_DOTE;".into());
        body.push("shl.b32 %r_soff, %r_d, 2;".into());
        body.push("add.u32 %r_saddr, %r_q_base, %r_soff;".into());
        body.push("ld.shared.f32 %f_qv, [%r_saddr];".into());
        body.push(format!("mul.wide.u32 %rd_off, %r_d, {elem_bytes};"));
        body.push("add.u64 %rd_ptr, %rd_krow, %rd_off;".into());
        emit_scalar_load_to_f32(&mut body, "%f_kv", "%rd_ptr", spec.io_dtype);
        body.push("fma.rn.f32 %f_acc, %f_qv, %f_kv, %f_acc;".into());
    }
    body.push(format!("add.u32 %r_d, %r_d, {threads};"));
    body.push("bra L_DOT;".into());
    body.push("L_DOTE:".into());
    emit_block_reduce_f32(&mut body, "%f_acc", "%f_score", ReduceOp::Sum, warps, 0, "qsa_dot");

    if req.softcap {
        emit_softcap_tanh_f32(&mut body, "%f_score", None, req.accurate);
    } else {
        body.push("mul.rn.f32 %f_score, %f_score, %f_scale;".into());
    }

    body.push("max.f32 %f_mnew, %f_m, %f_score;".into());
    body.push("sub.f32 %f_tmp, %f_m, %f_mnew;".into());
    body.push(format!("{ex2} %f_alpha, %f_tmp;"));
    body.push("sub.f32 %f_tmp, %f_score, %f_mnew;".into());
    body.push(format!("{ex2} %f_p, %f_tmp;"));
    body.push("fma.rn.f32 %f_l, %f_l, %f_alpha, %f_p;".into());
    body.push("mov.f32 %f_m, %f_mnew;".into());

    body.push("mov.u32 %r_d, %r_tid;".into());
    body.push("L_ACCV:".into());
    if vec_v {
        let n_vec = dv / vec_elems;
        body.push(format!("setp.ge.u32 %p_ddone, %r_d, {n_vec};"));
        body.push("@%p_ddone bra L_ACCVE;".into());
        body.push("shl.b32 %r_soff, %r_d, 4;".into());
        body.push("cvt.u64.u32 %rd_off, %r_soff;".into());
        body.push("add.u64 %rd_ptr, %rd_vrow, %rd_off;".into());
        body.push("ld.global.v4.b32 {%r_v0, %r_v1, %r_v2, %r_v3}, [%rd_ptr];".into());
        emit_unpack_ldg128_to_f32(&mut body, spec.io_dtype);
        body.push(format!("mul.lo.u32 %r_soff, %r_d, {};", vec_elems * 4));
        body.push("add.u32 %r_saddr, %r_o_base, %r_soff;".into());
        for u in 0..vec_elems {
            let uoff = u * 4;
            body.push(format!("ld.shared.f32 %f_ov, [%r_saddr + {uoff}];"));
            body.push("mul.f32 %f_ov, %f_ov, %f_alpha;".into());
            body.push(format!("fma.rn.f32 %f_ov, %f_p, %f_u{u}, %f_ov;"));
            body.push(format!("st.shared.f32 [%r_saddr + {uoff}], %f_ov;"));
        }
    } else {
        body.push(format!("setp.ge.u32 %p_ddone, %r_d, {dv};"));
        body.push("@%p_ddone bra L_ACCVE;".into());
        body.push("shl.b32 %r_soff, %r_d, 2;".into());
        body.push("add.u32 %r_saddr, %r_o_base, %r_soff;".into());
        body.push("ld.shared.f32 %f_ov, [%r_saddr];".into());
        body.push(format!("mul.wide.u32 %rd_off, %r_d, {elem_bytes};"));
        body.push("add.u64 %rd_ptr, %rd_vrow, %rd_off;".into());
        emit_scalar_load_to_f32(&mut body, "%f_vv", "%rd_ptr", spec.io_dtype);
        body.push("mul.f32 %f_ov, %f_ov, %f_alpha;".into());
        body.push("fma.rn.f32 %f_ov, %f_p, %f_vv, %f_ov;".into());
        body.push("st.shared.f32 [%r_saddr], %f_ov;".into());
    }
    body.push(format!("add.u32 %r_d, %r_d, {threads};"));
    body.push("bra L_ACCV;".into());
    body.push("L_ACCVE:".into());
    body.push("bar.sync 0;".into());
    body.push("L_KV_NEXT:".into());
    body.push("add.u32 %r_k, %r_k, 1;".into());
    body.push("bra L_KV_LOOP;".into());

    body.push("L_KV_DONE:".into());
    body.push("setp.gt.f32 %p_pos, %f_l, 0f00000000;".into());
    body.push("selp.f32 %f_den, %f_l, 0f3f800000, %p_pos;".into());
    if req.accurate {
        body.push("div.rn.f32 %f_invl, 0f3f800000, %f_den;".into());
    } else {
        body.push("rcp.approx.ftz.f32 %f_invl, %f_den;".into());
    }
    body.push("selp.f32 %f_invl, %f_invl, 0f00000000, %p_pos;".into());
    body.push("lg2.approx.f32 %f_tmp, %f_den;".into());
    body.push("add.f32 %f_lse, %f_m, %f_tmp;".into());
    body.push("selp.f32 %f_lse, %f_lse, 0fff800000, %p_pos;".into());

    body.push("setp.eq.u32 %p_t0, %r_tid, 0;".into());
    body.push("@!%p_t0 bra L_SKIP_LSE;".into());
    body.push("mad.lo.u32 %r_lse_idx, %r_bh, %r_Sq, %r_qi;".into());
    body.push("mul.wide.u32 %rd_off, %r_lse_idx, 4;".into());
    body.push("add.u64 %rd_ptr, %rd_lse, %rd_off;".into());
    body.push("st.global.f32 [%rd_ptr], %f_lse;".into());
    body.push("L_SKIP_LSE:".into());

    body.push(format!("mul.wide.u32 %rd_orow, %r_qrow, {};", dv * elem_bytes));
    body.push("add.u64 %rd_orow, %rd_out, %rd_orow;".into());
    body.push("mov.u32 %r_d, %r_tid;".into());
    body.push("L_STO:".into());
    body.push(format!("setp.ge.u32 %p_ddone, %r_d, {dv};"));
    body.push("@%p_ddone bra L_EXIT;".into());
    body.push("shl.b32 %r_soff, %r_d, 2;".into());
    body.push("add.u32 %r_saddr, %r_o_base, %r_soff;".into());
    body.push("ld.shared.f32 %f_ov, [%r_saddr];".into());
    body.push("mul.f32 %f_ov, %f_ov, %f_invl;".into());
    body.push(format!("mul.wide.u32 %rd_off, %r_d, {elem_bytes};"));
    body.push("add.u64 %rd_ptr, %rd_orow, %rd_off;".into());
    emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_ov", spec.io_dtype);
    body.push(format!("add.u32 %r_d, %r_d, {threads};"));
    body.push("bra L_STO;".into());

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
                "%p_oob", "%p_ddone", "%p_tmp", "%p_kdone", "%p_doc_skip", "%p_pos", "%p_t0",
                "%p_lane0", "%p_w0", "%p_inw",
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
                "%r_B", "%r_Sq", "%r_Skv", "%r_tid", "%r_lane", "%r_warp", "%r_qi", "%r_bh", "%r_b",
                "%r_hq", "%r_hkv", "%r_smem_base", "%r_q_base", "%r_o_base", "%r_tmp", "%r_qhi",
                "%r_qdoc_id", "%r_kdoc_id", "%r_qrow", "%r_d", "%r_soff", "%r_saddr", "%r_klo",
                "%r_khi", "%r_k", "%r_kv_row", "%r_lse_idx", "%r_cvt", "%r_u0",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_q", "%rd_k", "%rd_v", "%rd_sinks", "%rd_qdoc", "%rd_kdoc", "%rd_out", "%rd_lse",
                "%rd_smem", "%rd_off", "%rd_ptr", "%rd_qrow", "%rd_krow", "%rd_vrow", "%rd_orow",
            ],
        ),
        PtxRegDecl::bank(PtxType::F32, "%f_u", 8),
        PtxRegDecl::named(
            PtxType::F32,
            &[
                "%f_scale", "%f_cap", "%f_cap_log2e", "%f_scale_inv_cap", "%f_v", "%f_m", "%f_l",
                "%f_acc", "%f_qv", "%f_kv", "%f_score", "%f_tmp", "%f_mnew", "%f_alpha", "%f_p",
                "%f_ov", "%f_vv", "%f_den", "%f_invl", "%f_lse", "%f_shfl", "%f_wacc", "%f_sc_z",
                "%f_sc_e", "%f_sc_den", "%f_t",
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
        extern_shared_sym: Some("smem_qsa".into()),
        reg_decls,
        body: body.into(),
    }
}

fn build_vec_qsa_bwd_kernel(
    spec: QsaAttentionSpec,
    plan: AttentionLaunchPlan,
    kernel_name: String,
    params: Vec<PtxParam>,
) -> PtxKernel {
    let req = spec.req;
    let elem_bytes = spec.io_dtype.element_bytes();
    let threads = plan.threads_per_block;
    let warps = threads / 32;
    let dqk = req.head_dim;
    let dv = req.value_dim;
    let h_q = req.num_q_heads;
    let h_kv = req.num_kv_heads;
    let gqa = plan.gqa_ratio;
    let vec_k = (dqk * elem_bytes).is_multiple_of(16);
    let vec_v = (dv * elem_bytes).is_multiple_of(16);
    let vec_elems = 16 / elem_bytes;
    let q_smem_off: u32 = 128;
    let do_smem_off: u32 = q_smem_off + dqk * 4;
    let dq_smem_off: u32 = do_smem_off + dv * 4;
    let ex2 = if req.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };

    let mut body = Vec::with_capacity(420);
    body.push("// Stage 4 QSA LDG.E.128 / arbitrary-dim Backward Attention".into());
    if req.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    emit_load_global_ptr(&mut body, "%rd_q", "p_q");
    emit_load_global_ptr(&mut body, "%rd_k", "p_k");
    emit_load_global_ptr(&mut body, "%rd_v", "p_v");
    emit_load_global_ptr(&mut body, "%rd_o", "p_o");
    emit_load_global_ptr(&mut body, "%rd_do", "p_do");
    emit_load_global_ptr(&mut body, "%rd_lse", "p_lse");
    if req.has_sinks {
        emit_load_global_ptr(&mut body, "%rd_sinks", "p_sinks");
        emit_load_global_ptr(&mut body, "%rd_dsinks", "p_dsinks");
    }
    if req.has_doc_ids {
        emit_load_global_ptr(&mut body, "%rd_qdoc", "p_q_doc");
        emit_load_global_ptr(&mut body, "%rd_kdoc", "p_k_doc");
    }
    emit_load_global_ptr(&mut body, "%rd_dq", "p_dq");
    emit_load_global_ptr(&mut body, "%rd_dk", "p_dk");
    emit_load_global_ptr(&mut body, "%rd_dv", "p_dv");
    body.push("ld.param.u32 %r_B, [p_batch];".into());
    body.push("ld.param.u32 %r_Sq, [p_seq_q];".into());
    body.push("ld.param.u32 %r_Skv, [p_seq_kv];".into());
    body.push("ld.param.f32 %f_scale, [p_scale_log2e];".into());
    body.push("ld.param.f32 %f_cap, [p_softcap];".into());

    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("and.b32 %r_lane, %r_tid, 31;".into());
    body.push("shr.u32 %r_warp, %r_tid, 5;".into());
    body.push("mov.u32 %r_qi, %ctaid.x;".into());
    body.push("mov.u32 %r_b, %ctaid.y;".into());
    body.push("mov.u32 %r_hq, %ctaid.z;".into());
    body.push("setp.ge.u32 %p_oob, %r_b, %r_B;".into());
    body.push("@%p_oob bra L_EXIT;".into());
    body.push("setp.ge.u32 %p_oob, %r_qi, %r_Sq;".into());
    body.push("@%p_oob bra L_EXIT;".into());
    body.push(format!("setp.ge.u32 %p_oob, %r_hq, {h_q};"));
    body.push("@%p_oob bra L_EXIT;".into());
    body.push(format!("mad.lo.u32 %r_bh, %r_b, {h_q}, %r_hq;"));
    body.push(format!("div.u32 %r_hkv, %r_hq, {gqa};"));
    if req.softcap {
        emit_softcap_prologue_f32(&mut body, "%f_scale", "%f_cap", req.accurate);
    }

    body.push("mov.u64 %rd_smem, smem_qsab;".into());
    body.push("cvt.u32.u64 %r_smem_base, %rd_smem;".into());
    body.push(format!("add.u32 %r_q_base, %r_smem_base, {q_smem_off};"));
    body.push(format!("add.u32 %r_do_base, %r_smem_base, {do_smem_off};"));
    body.push(format!("add.u32 %r_dq_base, %r_smem_base, {dq_smem_off};"));

    if req.has_doc_ids {
        body.push("mad.lo.u32 %r_tmp, %r_b, %r_Sq, %r_qi;".into());
        body.push("mul.wide.u32 %rd_off, %r_tmp, 4;".into());
        body.push("add.u64 %rd_ptr, %rd_qdoc, %rd_off;".into());
        body.push("ld.global.u32 %r_qdoc_id, [%rd_ptr];".into());
    }

    body.push("mad.lo.u32 %r_lse_idx, %r_bh, %r_Sq, %r_qi;".into());
    body.push("mul.wide.u32 %rd_off, %r_lse_idx, 4;".into());
    body.push("add.u64 %rd_ptr, %rd_lse, %rd_off;".into());
    body.push("ld.global.f32 %f_lse, [%rd_ptr];".into());

    body.push("mad.lo.u32 %r_qrow, %r_b, %r_Sq, %r_qi;".into());
    body.push(format!("mad.lo.u32 %r_qrow, %r_qrow, {h_q}, %r_hq;"));
    body.push(format!("mul.wide.u32 %rd_qrow, %r_qrow, {};", dqk * elem_bytes));
    body.push("add.u64 %rd_qrow, %rd_q, %rd_qrow;".into());
    body.push(format!("mul.wide.u32 %rd_orow, %r_qrow, {};", dv * elem_bytes));
    body.push("add.u64 %rd_dorow, %rd_do, %rd_orow;".into());
    body.push("add.u64 %rd_orow, %rd_o, %rd_orow;".into());

    body.push("mov.u32 %r_d, %r_tid;".into());
    body.push("L_LQ:".into());
    if vec_k {
        let n_vec = dqk / vec_elems;
        body.push(format!("setp.ge.u32 %p_ddone, %r_d, {n_vec};"));
        body.push("@%p_ddone bra L_LQE;".into());
        body.push("shl.b32 %r_soff, %r_d, 4;".into());
        body.push("cvt.u64.u32 %rd_off, %r_soff;".into());
        body.push("add.u64 %rd_ptr, %rd_qrow, %rd_off;".into());
        body.push("ld.global.v4.b32 {%r_v0, %r_v1, %r_v2, %r_v3}, [%rd_ptr];".into());
        emit_unpack_ldg128_to_f32(&mut body, spec.io_dtype);
        body.push(format!("mul.lo.u32 %r_soff, %r_d, {};", vec_elems * 4));
        body.push("add.u32 %r_saddr, %r_q_base, %r_soff;".into());
        for u in 0..vec_elems {
            body.push(format!("st.shared.f32 [%r_saddr + {}], %f_u{u};", u * 4));
        }
        body.push("add.u32 %r_saddr, %r_dq_base, %r_soff;".into());
        for u in 0..vec_elems {
            body.push(format!("st.shared.f32 [%r_saddr + {}], 0f00000000;", u * 4));
        }
    } else {
        body.push(format!("setp.ge.u32 %p_ddone, %r_d, {dqk};"));
        body.push("@%p_ddone bra L_LQE;".into());
        body.push(format!("mul.wide.u32 %rd_off, %r_d, {elem_bytes};"));
        body.push("add.u64 %rd_ptr, %rd_qrow, %rd_off;".into());
        emit_scalar_load_to_f32(&mut body, "%f_v", "%rd_ptr", spec.io_dtype);
        body.push("shl.b32 %r_soff, %r_d, 2;".into());
        body.push("add.u32 %r_saddr, %r_q_base, %r_soff;".into());
        body.push("st.shared.f32 [%r_saddr], %f_v;".into());
        body.push("add.u32 %r_saddr, %r_dq_base, %r_soff;".into());
        body.push("st.shared.f32 [%r_saddr], 0f00000000;".into());
    }
    body.push(format!("add.u32 %r_d, %r_d, {threads};"));
    body.push("bra L_LQ;".into());
    body.push("L_LQE:".into());

    body.push("mov.f32 %f_acc, 0f00000000;".into());
    body.push("mov.u32 %r_d, %r_tid;".into());
    body.push("L_DROW:".into());
    if vec_v {
        let n_vec = dv / vec_elems;
        body.push(format!("setp.ge.u32 %p_ddone, %r_d, {n_vec};"));
        body.push("@%p_ddone bra L_DROWE;".into());
        body.push("shl.b32 %r_soff, %r_d, 4;".into());
        body.push("cvt.u64.u32 %rd_off, %r_soff;".into());
        body.push("add.u64 %rd_ptr, %rd_orow, %rd_off;".into());
        body.push("ld.global.v4.b32 {%r_v0, %r_v1, %r_v2, %r_v3}, [%rd_ptr];".into());
        emit_unpack_ldg128_to_f32(&mut body, spec.io_dtype);
        for u in 0..vec_elems {
            body.push(format!("mov.f32 %f_w{u}, %f_u{u};"));
        }
        body.push("add.u64 %rd_ptr, %rd_dorow, %rd_off;".into());
        body.push("ld.global.v4.b32 {%r_v0, %r_v1, %r_v2, %r_v3}, [%rd_ptr];".into());
        emit_unpack_ldg128_to_f32(&mut body, spec.io_dtype);
        body.push(format!("mul.lo.u32 %r_soff, %r_d, {};", vec_elems * 4));
        body.push("add.u32 %r_saddr, %r_do_base, %r_soff;".into());
        for u in 0..vec_elems {
            body.push(format!("st.shared.f32 [%r_saddr + {}], %f_u{u};", u * 4));
            body.push(format!("fma.rn.f32 %f_acc, %f_w{u}, %f_u{u}, %f_acc;"));
        }
    } else {
        body.push(format!("setp.ge.u32 %p_ddone, %r_d, {dv};"));
        body.push("@%p_ddone bra L_DROWE;".into());
        body.push(format!("mul.wide.u32 %rd_off, %r_d, {elem_bytes};"));
        body.push("add.u64 %rd_ptr, %rd_orow, %rd_off;".into());
        emit_scalar_load_to_f32(&mut body, "%f_ov", "%rd_ptr", spec.io_dtype);
        body.push("add.u64 %rd_ptr, %rd_dorow, %rd_off;".into());
        emit_scalar_load_to_f32(&mut body, "%f_dov", "%rd_ptr", spec.io_dtype);
        body.push("shl.b32 %r_soff, %r_d, 2;".into());
        body.push("add.u32 %r_saddr, %r_do_base, %r_soff;".into());
        body.push("st.shared.f32 [%r_saddr], %f_dov;".into());
        body.push("fma.rn.f32 %f_acc, %f_ov, %f_dov, %f_acc;".into());
    }
    body.push(format!("add.u32 %r_d, %r_d, {threads};"));
    body.push("bra L_DROW;".into());
    body.push("L_DROWE:".into());
    emit_block_reduce_f32(&mut body, "%f_acc", "%f_drow", ReduceOp::Sum, warps, 0, "qsa_dr");

    if req.has_sinks {
        body.push("setp.eq.u32 %p_t0, %r_tid, 0;".into());
        body.push("@!%p_t0 bra L_AFTER_DSINK;".into());
        body.push("setp.gt.f32 %p_tmp, %f_lse, 0fff800000;".into());
        body.push("@!%p_tmp bra L_AFTER_DSINK;".into());
        body.push("mul.wide.u32 %rd_off, %r_hq, 4;".into());
        body.push("add.u64 %rd_ptr, %rd_sinks, %rd_off;".into());
        body.push("ld.global.f32 %f_tmp, [%rd_ptr];".into());
        body.push("mul.f32 %f_tmp, %f_tmp, 0f3fb8aa3b;".into());
        body.push("sub.f32 %f_tmp, %f_tmp, %f_lse;".into());
        body.push(format!("{ex2} %f_tmp, %f_tmp;"));
        body.push("mul.f32 %f_tmp, %f_tmp, %f_drow;".into());
        body.push("neg.f32 %f_tmp, %f_tmp;".into());
        body.push("add.u64 %rd_ptr, %rd_dsinks, %rd_off;".into());
        body.push("red.global.add.f32 [%rd_ptr], %f_tmp;".into());
        body.push("L_AFTER_DSINK:".into());
    }

    body.push("mov.u32 %r_klo, 0;".into());
    body.push("mov.u32 %r_khi, %r_Skv;".into());
    match req.mask {
        AttentionMask::Full => {}
        AttentionMask::Causal => {
            body.push("add.u32 %r_qhi, %r_qi, 1;".into());
            body.push("min.u32 %r_khi, %r_khi, %r_qhi;".into());
        }
        AttentionMask::SlidingWindow { window_size } => {
            body.push("add.u32 %r_qhi, %r_qi, 1;".into());
            body.push("min.u32 %r_khi, %r_khi, %r_qhi;".into());
            body.push(format!("setp.gt.u32 %p_tmp, %r_qhi, {window_size};"));
            body.push(format!("sub.u32 %r_tmp, %r_qhi, {window_size};"));
            body.push("selp.u32 %r_klo, %r_tmp, 0, %p_tmp;".into());
        }
    }
    body.push("mul.f32 %f_scale_nat, %f_scale, 0f3f317218;".into());

    body.push("mov.u32 %r_k, %r_klo;".into());
    body.push("L_KV_LOOP:".into());
    body.push("setp.ge.u32 %p_kdone, %r_k, %r_khi;".into());
    body.push("@%p_kdone bra L_KV_DONE;".into());

    if req.has_doc_ids {
        body.push("mad.lo.u32 %r_tmp, %r_b, %r_Skv, %r_k;".into());
        body.push("mul.wide.u32 %rd_off, %r_tmp, 4;".into());
        body.push("add.u64 %rd_ptr, %rd_kdoc, %rd_off;".into());
        body.push("ld.global.u32 %r_kdoc_id, [%rd_ptr];".into());
        body.push("setp.ne.u32 %p_doc_skip, %r_kdoc_id, %r_qdoc_id;".into());
        body.push("@%p_doc_skip bra L_KV_NEXT;".into());
    }

    body.push("mad.lo.u32 %r_kv_row, %r_b, %r_Skv, %r_k;".into());
    body.push(format!("mad.lo.u32 %r_kv_row, %r_kv_row, {h_kv}, %r_hkv;"));
    body.push(format!("mul.wide.u32 %rd_krow, %r_kv_row, {};", dqk * elem_bytes));
    body.push("add.u64 %rd_krow, %rd_k, %rd_krow;".into());
    body.push(format!("mul.wide.u32 %rd_vrow, %r_kv_row, {};", dv * elem_bytes));
    body.push("add.u64 %rd_vrow, %rd_v, %rd_vrow;".into());

    body.push("mov.f32 %f_acc, 0f00000000;".into());
    body.push("mov.u32 %r_d, %r_tid;".into());
    body.push("L_QK:".into());
    if vec_k {
        let n_vec = dqk / vec_elems;
        body.push(format!("setp.ge.u32 %p_ddone, %r_d, {n_vec};"));
        body.push("@%p_ddone bra L_QKE;".into());
        body.push("shl.b32 %r_soff, %r_d, 4;".into());
        body.push("cvt.u64.u32 %rd_off, %r_soff;".into());
        body.push("add.u64 %rd_ptr, %rd_krow, %rd_off;".into());
        body.push("ld.global.v4.b32 {%r_v0, %r_v1, %r_v2, %r_v3}, [%rd_ptr];".into());
        emit_unpack_ldg128_to_f32(&mut body, spec.io_dtype);
        body.push(format!("mul.lo.u32 %r_soff, %r_d, {};", vec_elems * 4));
        body.push("add.u32 %r_saddr, %r_q_base, %r_soff;".into());
        for u in 0..vec_elems {
            body.push(format!("ld.shared.f32 %f_qv, [%r_saddr + {}];", u * 4));
            body.push(format!("fma.rn.f32 %f_acc, %f_qv, %f_u{u}, %f_acc;"));
        }
    } else {
        body.push(format!("setp.ge.u32 %p_ddone, %r_d, {dqk};"));
        body.push("@%p_ddone bra L_QKE;".into());
        body.push("shl.b32 %r_soff, %r_d, 2;".into());
        body.push("add.u32 %r_saddr, %r_q_base, %r_soff;".into());
        body.push("ld.shared.f32 %f_qv, [%r_saddr];".into());
        body.push(format!("mul.wide.u32 %rd_off, %r_d, {elem_bytes};"));
        body.push("add.u64 %rd_ptr, %rd_krow, %rd_off;".into());
        emit_scalar_load_to_f32(&mut body, "%f_kv", "%rd_ptr", spec.io_dtype);
        body.push("fma.rn.f32 %f_acc, %f_qv, %f_kv, %f_acc;".into());
    }
    body.push(format!("add.u32 %r_d, %r_d, {threads};"));
    body.push("bra L_QK;".into());
    body.push("L_QKE:".into());
    emit_block_reduce_f32(&mut body, "%f_acc", "%f_score", ReduceOp::Sum, warps, 0, "qb_qk");

    body.push("mov.f32 %f_acc, 0f00000000;".into());
    body.push("mov.u32 %r_d, %r_tid;".into());
    body.push("L_DP:".into());
    if vec_v {
        let n_vec = dv / vec_elems;
        body.push(format!("setp.ge.u32 %p_ddone, %r_d, {n_vec};"));
        body.push("@%p_ddone bra L_DPE;".into());
        body.push("shl.b32 %r_soff, %r_d, 4;".into());
        body.push("cvt.u64.u32 %rd_off, %r_soff;".into());
        body.push("add.u64 %rd_ptr, %rd_vrow, %rd_off;".into());
        body.push("ld.global.v4.b32 {%r_v0, %r_v1, %r_v2, %r_v3}, [%rd_ptr];".into());
        emit_unpack_ldg128_to_f32(&mut body, spec.io_dtype);
        body.push(format!("mul.lo.u32 %r_soff, %r_d, {};", vec_elems * 4));
        body.push("add.u32 %r_saddr, %r_do_base, %r_soff;".into());
        for u in 0..vec_elems {
            body.push(format!("ld.shared.f32 %f_dov, [%r_saddr + {}];", u * 4));
            body.push(format!("fma.rn.f32 %f_acc, %f_dov, %f_u{u}, %f_acc;"));
        }
    } else {
        body.push(format!("setp.ge.u32 %p_ddone, %r_d, {dv};"));
        body.push("@%p_ddone bra L_DPE;".into());
        body.push("shl.b32 %r_soff, %r_d, 2;".into());
        body.push("add.u32 %r_saddr, %r_do_base, %r_soff;".into());
        body.push("ld.shared.f32 %f_dov, [%r_saddr];".into());
        body.push(format!("mul.wide.u32 %rd_off, %r_d, {elem_bytes};"));
        body.push("add.u64 %rd_ptr, %rd_vrow, %rd_off;".into());
        emit_scalar_load_to_f32(&mut body, "%f_vv", "%rd_ptr", spec.io_dtype);
        body.push("fma.rn.f32 %f_acc, %f_dov, %f_vv, %f_acc;".into());
    }
    body.push(format!("add.u32 %r_d, %r_d, {threads};"));
    body.push("bra L_DP;".into());
    body.push("L_DPE:".into());
    emit_block_reduce_f32(&mut body, "%f_acc", "%f_dp", ReduceOp::Sum, warps, 0, "qb_dp");

    body.push("mov.f32 %f_dcap, 0f3f800000;".into());
    if req.softcap {
        emit_softcap_tanh_f32(&mut body, "%f_score", Some("%f_dcap"), req.accurate);
    } else {
        body.push("mul.rn.f32 %f_score, %f_score, %f_scale;".into());
    }
    body.push("setp.gt.f32 %p_tmp, %f_lse, 0fff800000;".into());
    body.push("sub.f32 %f_tmp, %f_score, %f_lse;".into());
    body.push(format!("{ex2} %f_p, %f_tmp;"));
    body.push("selp.f32 %f_p, %f_p, 0f00000000, %p_tmp;".into());
    body.push("sub.f32 %f_ds, %f_dp, %f_drow;".into());
    body.push("mul.f32 %f_ds, %f_ds, %f_p;".into());
    body.push("mul.f32 %f_ds, %f_ds, %f_dcap;".into());
    body.push("mul.f32 %f_ds, %f_ds, %f_scale_nat;".into());

    body.push(format!("mul.wide.u32 %rd_dkrow, %r_kv_row, {};", dqk * 4));
    body.push("add.u64 %rd_dkrow, %rd_dk, %rd_dkrow;".into());
    body.push("mov.u32 %r_d, %r_tid;".into());
    body.push("L_UDQ:".into());
    if vec_k {
        let n_vec = dqk / vec_elems;
        body.push(format!("setp.ge.u32 %p_ddone, %r_d, {n_vec};"));
        body.push("@%p_ddone bra L_UDQE;".into());
        body.push("shl.b32 %r_soff, %r_d, 4;".into());
        body.push("cvt.u64.u32 %rd_off, %r_soff;".into());
        body.push("add.u64 %rd_ptr, %rd_krow, %rd_off;".into());
        body.push("ld.global.v4.b32 {%r_v0, %r_v1, %r_v2, %r_v3}, [%rd_ptr];".into());
        emit_unpack_ldg128_to_f32(&mut body, spec.io_dtype);
        body.push(format!("mul.lo.u32 %r_soff, %r_d, {};", vec_elems * 4));
        body.push("cvt.u64.u32 %rd_off, %r_soff;".into());
        body.push("add.u64 %rd_ptr, %rd_dkrow, %rd_off;".into());
        body.push("add.u32 %r_saddr, %r_q_base, %r_soff;".into());
        body.push("add.u32 %r_saddr2, %r_dq_base, %r_soff;".into());
        for u in 0..vec_elems {
            let uoff = u * 4;
            body.push(format!("ld.shared.f32 %f_qv, [%r_saddr + {uoff}];"));
            body.push(format!("ld.shared.f32 %f_dqv, [%r_saddr2 + {uoff}];"));
            body.push(format!("fma.rn.f32 %f_dqv, %f_ds, %f_u{u}, %f_dqv;"));
            body.push(format!("st.shared.f32 [%r_saddr2 + {uoff}], %f_dqv;"));
            body.push(format!("mul.f32 %f_u{u}, %f_ds, %f_qv;"));
        }
        if target_reduces_vectors(spec.target_sm) {
            for u in (0..vec_elems).step_by(4) {
                let add = lanes_of_four("%f_u", u);
                body.push(format!("red.global.add.v4.f32 [%rd_ptr + {}], {add};", u * 4));
            }
        } else {
            for u in 0..vec_elems {
                body.push(format!("red.global.add.f32 [%rd_ptr + {}], %f_u{u};", u * 4));
            }
        }
    } else {
        body.push(format!("setp.ge.u32 %p_ddone, %r_d, {dqk};"));
        body.push("@%p_ddone bra L_UDQE;".into());
        body.push("shl.b32 %r_soff, %r_d, 2;".into());
        body.push("add.u32 %r_saddr, %r_q_base, %r_soff;".into());
        body.push("ld.shared.f32 %f_qv, [%r_saddr];".into());
        body.push("add.u32 %r_saddr, %r_dq_base, %r_soff;".into());
        body.push("ld.shared.f32 %f_dqv, [%r_saddr];".into());
        body.push(format!("mul.wide.u32 %rd_off, %r_d, {elem_bytes};"));
        body.push("add.u64 %rd_ptr, %rd_krow, %rd_off;".into());
        emit_scalar_load_to_f32(&mut body, "%f_kv", "%rd_ptr", spec.io_dtype);
        body.push("fma.rn.f32 %f_dqv, %f_ds, %f_kv, %f_dqv;".into());
        body.push("st.shared.f32 [%r_saddr], %f_dqv;".into());
        body.push("mul.f32 %f_tmp, %f_ds, %f_qv;".into());
        body.push("mul.wide.u32 %rd_off, %r_d, 4;".into());
        body.push("add.u64 %rd_ptr, %rd_dkrow, %rd_off;".into());
        body.push("red.global.add.f32 [%rd_ptr], %f_tmp;".into());
    }
    body.push(format!("add.u32 %r_d, %r_d, {threads};"));
    body.push("bra L_UDQ;".into());
    body.push("L_UDQE:".into());

    body.push(format!("mul.wide.u32 %rd_dvrow, %r_kv_row, {};", dv * 4));
    body.push("add.u64 %rd_dvrow, %rd_dv, %rd_dvrow;".into());
    body.push("mov.u32 %r_d, %r_tid;".into());
    body.push("L_UDV:".into());
    body.push(format!("setp.ge.u32 %p_ddone, %r_d, {dv};"));
    body.push("@%p_ddone bra L_UDVE;".into());
    body.push("shl.b32 %r_soff, %r_d, 2;".into());
    body.push("add.u32 %r_saddr, %r_do_base, %r_soff;".into());
    body.push("ld.shared.f32 %f_dov, [%r_saddr];".into());
    body.push("mul.f32 %f_tmp, %f_p, %f_dov;".into());
    body.push("mul.wide.u32 %rd_off, %r_d, 4;".into());
    body.push("add.u64 %rd_ptr, %rd_dvrow, %rd_off;".into());
    body.push("red.global.add.f32 [%rd_ptr], %f_tmp;".into());
    body.push(format!("add.u32 %r_d, %r_d, {threads};"));
    body.push("bra L_UDV;".into());
    body.push("L_UDVE:".into());
    body.push("bar.sync 0;".into());

    body.push("L_KV_NEXT:".into());
    body.push("add.u32 %r_k, %r_k, 1;".into());
    body.push("bra L_KV_LOOP;".into());

    body.push("L_KV_DONE:".into());
    body.push(format!("mul.wide.u32 %rd_dqrow, %r_qrow, {};", dqk * elem_bytes));
    body.push("add.u64 %rd_dqrow, %rd_dq, %rd_dqrow;".into());
    body.push("mov.u32 %r_d, %r_tid;".into());
    body.push("L_STDQ:".into());
    body.push(format!("setp.ge.u32 %p_ddone, %r_d, {dqk};"));
    body.push("@%p_ddone bra L_EXIT;".into());
    body.push("shl.b32 %r_soff, %r_d, 2;".into());
    body.push("add.u32 %r_saddr, %r_dq_base, %r_soff;".into());
    body.push("ld.shared.f32 %f_dqv, [%r_saddr];".into());
    body.push(format!("mul.wide.u32 %rd_off, %r_d, {elem_bytes};"));
    body.push("add.u64 %rd_ptr, %rd_dqrow, %rd_off;".into());
    emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_dqv", spec.io_dtype);
    body.push(format!("add.u32 %r_d, %r_d, {threads};"));
    body.push("bra L_STDQ;".into());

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
                "%p_oob", "%p_ddone", "%p_t0", "%p_tmp", "%p_kdone", "%p_doc_skip", "%p_lane0",
                "%p_w0", "%p_inw",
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
                "%r_B", "%r_Sq", "%r_Skv", "%r_tid", "%r_lane", "%r_warp", "%r_qi", "%r_bh", "%r_b",
                "%r_hq", "%r_hkv", "%r_smem_base", "%r_q_base", "%r_do_base", "%r_dq_base",
                "%r_tmp", "%r_qhi", "%r_qdoc_id", "%r_kdoc_id", "%r_lse_idx", "%r_qrow", "%r_d",
                "%r_soff", "%r_saddr", "%r_saddr2", "%r_klo", "%r_khi", "%r_k", "%r_kv_row",
                "%r_cvt", "%r_u0",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_q", "%rd_k", "%rd_v", "%rd_o", "%rd_do", "%rd_lse", "%rd_sinks", "%rd_dsinks",
                "%rd_qdoc", "%rd_kdoc", "%rd_dq", "%rd_dk", "%rd_dv", "%rd_smem", "%rd_off",
                "%rd_ptr", "%rd_qrow", "%rd_orow", "%rd_dorow", "%rd_krow", "%rd_vrow",
                "%rd_dkrow", "%rd_dvrow", "%rd_dqrow",
            ],
        ),
        PtxRegDecl::bank(PtxType::F32, "%f_u", 8),
        PtxRegDecl::bank(PtxType::F32, "%f_w", 8),
        PtxRegDecl::named(
            PtxType::F32,
            &[
                "%f_scale", "%f_scale_nat", "%f_cap", "%f_cap_log2e", "%f_scale_inv_cap",
                "%f_lse", "%f_v", "%f_acc", "%f_ov", "%f_dov", "%f_drow", "%f_tmp", "%f_qv",
                "%f_kv", "%f_vv", "%f_score", "%f_dp", "%f_dcap", "%f_p", "%f_ds", "%f_dqv",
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
        extern_shared_sym: Some("smem_qsab".into()),
        reg_decls,
        body: body.into(),
    }
}
