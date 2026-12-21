//! Stage 4 QSA / Sink-Augmented / Packed-Document-Span / Asymmetric-Head-Dim (`D_qk != D_v`)
//! Direct PTX Forward & Backward Emitters (`sm_80`..`sm_120a`).
//!
//! Covers hybrid LLM attention features that cannot fit fixed-square-TMA prefill assumptions:
//! - Learned per-head attention sinks (`sinks[H]` folded directly into online softmax `(m, l)`
//!   and exact backward sink gradient `d_sinks[H] = -sum_q P_sink(q) * D_row(q)`).
//! - Packed document segment isolation (`doc_ids[B, S]`) without 2D mask materialization.
//! - Asymmetric query/key vs value head dimensions (MLA / QSA: `head_dim != value_dim`).
//! - Arbitrary non-power-of-2 sequence lengths, GQA/MQA, Causal/SlidingWindow masks, and softcap.

use rime_facts::TargetSm;

use crate::codegen::abi::{
    AliasRule, DimConstraint, FormalBufferSpec, FormalKernelAbi, FormalParamRole, GridDimRule,
    ScalarParamRule, compute_ptx_blake3, dtype_bit, verify_ptx_header_matches_abi,
};
use crate::codegen::attention::plan::{
    AttentionHardwareFacts, AttentionPlanError, AttentionPlanRequest, AttentionScheduleKind,
    derive_attention_plan,
};
use crate::codegen::attention::{
    AttentionMask, attention_mask_tag, emit_softcap_prologue_f32, emit_softcap_tanh_f32,
};
use crate::codegen::ir::{
    GeneratedKernel, KernelDirectives, PtxKernel, PtxModule, PtxParam, PtxParamKind, PtxRegDecl,
    PtxType, audit_kernel_ir,
};
use crate::codegen::legalize::{IsaRequest, legalize_nvidia_request};
use crate::codegen::reduction::ReductionIoDType;
use crate::codegen::rows::primitives::{
    ReduceOp, emit_block_reduce_f32, emit_scalar_load_to_f32, emit_scalar_store_from_f32,
    io_to_buffer_dtype,
};
use crate::codegen::tma::BufferDType;

/// Complete specification for Stage 4 QSA / sink / packed-doc attention kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QsaAttentionSpec {
    pub target_sm: TargetSm,
    pub io_dtype: ReductionIoDType,
    pub req: AttentionPlanRequest,
}

/// Emits QSA / sink-augmented / packed-doc / asymmetric-dim Forward Attention PTX (`sm_80`..`sm_120a`).
/// Grid: `(seq_q, batch, num_q_heads)` — 1 CTA (128 threads) per `(b, h_q, q_pos)`.
pub fn emit_qsa_attention_fwd_ptx(
    spec: QsaAttentionSpec,
) -> Result<GeneratedKernel, AttentionPlanError> {
    let facts =
        AttentionHardwareFacts::for_sm(spec.target_sm).map_err(AttentionPlanError::Legalize)?;
    emit_qsa_attention_fwd_ptx_with_facts(spec, facts)
}

/// Emits QSA Forward Attention PTX using caller-supplied hardware facts.
pub fn emit_qsa_attention_fwd_ptx_with_facts(
    spec: QsaAttentionSpec,
    facts: AttentionHardwareFacts,
) -> Result<GeneratedKernel, AttentionPlanError> {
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
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let elem_bytes = spec.io_dtype.element_bytes();
    let threads = plan.threads_per_block;
    let warps = threads / 32;
    let dqk = req.head_dim;
    let dv = req.value_dim;
    let h_q = req.num_q_heads;
    let h_kv = req.num_kv_heads;
    let gqa = plan.gqa_ratio;
    let q_smem_off: u32 = 128;
    let o_smem_off: u32 = q_smem_off + dqk * 4;
    let ex2 = if req.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };
    let mask_tag = attention_mask_tag(req.mask);

    let kernel_name = format!(
        "rime_attn_qsa_fwd_{}_hkv{}_dqk{}_dv{}_gqa{}_{}{}{}{}{}{}_{}",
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
            dims: [d_any, d_any, DimConstraint::Fixed(h_q), DimConstraint::Fixed(dqk)],
            same_dtype_as_arg: None,
        },
        FormalBufferSpec {
            dtype_mask: io_mask,
            rank: Some(4),
            dims: [eq_b, d_any, DimConstraint::Fixed(h_kv), eq_dqk],
            same_dtype_as_arg: Some(0),
        },
        FormalBufferSpec {
            dtype_mask: io_mask,
            rank: Some(4),
            dims: [eq_b, eq_skv, DimConstraint::Fixed(h_kv), DimConstraint::Fixed(dv)],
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
        arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(1), dims: [eq_hq, d_any, d_any, d_any], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    }
    if req.has_doc_ids {
        params.push(PtxParam { name: "p_q_doc".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        params.push(PtxParam { name: "p_k_doc".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec { dtype_mask: s32_mask, rank: Some(2), dims: [eq_b, eq_sq, d_any, d_any], same_dtype_as_arg: None });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec { dtype_mask: s32_mask, rank: Some(2), dims: [eq_b, eq_skv, d_any, d_any], same_dtype_as_arg: None });
        scalar_rules.extend([ScalarParamRule::Any, ScalarParamRule::Any]);
    }

    let ret_specs = vec![
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(4), dims: [eq_b, eq_sq, eq_hq, eq_dv], same_dtype_as_arg: Some(0) },
        FormalBufferSpec { dtype_mask: f32_mask, rank: Some(3), dims: [eq_b, eq_hq, eq_sq, d_any], same_dtype_as_arg: None },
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

    let mut formal_abi = FormalKernelAbi {
        param_roles,
        scalar_rules,
        arg_specs,
        ret_specs,
        allowed_aliases: Vec::new(),
        required_block: [threads, 1, 1],
        required_cluster: [1, 1, 1],
        grid_rules: [
            GridDimRule::EqArgDim { arg: 0, dim: 1 },
            GridDimRule::EqArgDim { arg: 0, dim: 0 },
            GridDimRule::Fixed(req.num_q_heads),
        ],
        smem_bytes: plan.smem_bytes,
        subbyte_fp4: false,
        tma_expectations: Vec::new(),
        ptx_blake3: [0u8; 32],
    };

    let mut body = Vec::with_capacity(320);
    body.push("// Stage 4 QSA / sink / packed-doc / asymmetric-dim Forward Attention".into());
    if req.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.push("ld.param.u64 %rd_q, [p_q];".into());
    body.push("cvta.to.global.u64 %rd_q, %rd_q;".into());
    body.push("ld.param.u64 %rd_k, [p_k];".into());
    body.push("cvta.to.global.u64 %rd_k, %rd_k;".into());
    body.push("ld.param.u64 %rd_v, [p_v];".into());
    body.push("cvta.to.global.u64 %rd_v, %rd_v;".into());
    if req.has_sinks {
        body.push("ld.param.u64 %rd_sinks, [p_sinks];".into());
        body.push("cvta.to.global.u64 %rd_sinks, %rd_sinks;".into());
    }
    if req.has_doc_ids {
        body.push("ld.param.u64 %rd_qdoc, [p_q_doc];".into());
        body.push("cvta.to.global.u64 %rd_qdoc, %rd_qdoc;".into());
        body.push("ld.param.u64 %rd_kdoc, [p_k_doc];".into());
        body.push("cvta.to.global.u64 %rd_kdoc, %rd_kdoc;".into());
    }
    body.push("ld.param.u64 %rd_out, [p_out];".into());
    body.push("cvta.to.global.u64 %rd_out, %rd_out;".into());
    body.push("ld.param.u64 %rd_lse, [p_lse];".into());
    body.push("cvta.to.global.u64 %rd_lse, %rd_lse;".into());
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

    // Stage Q[b, qi, hq, 0..dqk] into SMEM and zero O[0..dv].
    body.push("mad.lo.u32 %r_qrow, %r_b, %r_Sq, %r_qi;".into());
    body.push(format!("mad.lo.u32 %r_qrow, %r_qrow, {h_q}, %r_hq;"));
    body.push(format!("mul.wide.u32 %rd_qrow, %r_qrow, {};", dqk * elem_bytes));
    body.push("add.u64 %rd_qrow, %rd_q, %rd_qrow;".into());
    body.push("mov.u32 %r_d, %r_tid;".into());
    body.push("L_LQ:".into());
    body.push(format!("setp.ge.u32 %p_ddone, %r_d, {dqk};"));
    body.push("@%p_ddone bra L_LQE;".into());
    body.push(format!("mul.wide.u32 %rd_off, %r_d, {elem_bytes};"));
    body.push("add.u64 %rd_ptr, %rd_qrow, %rd_off;".into());
    emit_scalar_load_to_f32(&mut body, "%f_v", "%rd_ptr", spec.io_dtype);
    body.push("shl.b32 %r_soff, %r_d, 2;".into());
    body.push("add.u32 %r_saddr, %r_q_base, %r_soff;".into());
    body.push("st.shared.f32 [%r_saddr], %f_v;".into());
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

    // Mask bounds `[klo, khi)`.
    // Derive `klo` from unclamped `q_hi = qi + 1` so `Sq > Skv` sliding windows never attend
    // to keys older than `window_size`.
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

    // Online softmax initialization with optional learned per-head sink.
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
    body.push(format!("setp.ge.u32 %p_ddone, %r_d, {dqk};"));
    body.push("@%p_ddone bra L_DOTE;".into());
    body.push("shl.b32 %r_soff, %r_d, 2;".into());
    body.push("add.u32 %r_saddr, %r_q_base, %r_soff;".into());
    body.push("ld.shared.f32 %f_qv, [%r_saddr];".into());
    body.push(format!("mul.wide.u32 %rd_off, %r_d, {elem_bytes};"));
    body.push("add.u64 %rd_ptr, %rd_krow, %rd_off;".into());
    emit_scalar_load_to_f32(&mut body, "%f_kv", "%rd_ptr", spec.io_dtype);
    body.push("fma.rn.f32 %f_acc, %f_qv, %f_kv, %f_acc;".into());
    body.push(format!("add.u32 %r_d, %r_d, {threads};"));
    body.push("bra L_DOT;".into());
    body.push("L_DOTE:".into());
    emit_block_reduce_f32(&mut body, "%f_acc", "%f_score", ReduceOp::Sum, warps, 0, "qsa_dot");

    if req.softcap {
        emit_softcap_tanh_f32(&mut body, "%f_score", None, req.accurate);
    } else {
        body.push("mul.f32 %f_score, %f_score, %f_scale;".into());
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
        PtxRegDecl::named(PtxType::B32, &["%b_shfl_in", "%b_shfl_out"]),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_B", "%r_Sq", "%r_Skv", "%r_tid", "%r_lane", "%r_warp", "%r_qi", "%r_bh", "%r_b",
                "%r_hq", "%r_hkv", "%r_smem_base", "%r_q_base", "%r_o_base", "%r_tmp", "%r_qhi",
                "%r_qdoc_id", "%r_kdoc_id", "%r_qrow", "%r_d", "%r_soff", "%r_saddr", "%r_klo",
                "%r_khi", "%r_k", "%r_kv_row", "%r_lse_idx", "%r_cvt",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_q", "%rd_k", "%rd_v", "%rd_sinks", "%rd_qdoc", "%rd_kdoc", "%rd_out", "%rd_lse",
                "%rd_smem", "%rd_off", "%rd_ptr", "%rd_qrow", "%rd_krow", "%rd_vrow", "%rd_orow",
            ],
        ),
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
    let isa_plan = legalize_nvidia_request(legalize_req).map_err(AttentionPlanError::Legalize)?;
    let kernel = PtxKernel {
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
        body,
    };
    audit_kernel_ir(&kernel).map_err(|_| AttentionPlanError::TileUnsupportedOnFamily)?;
    let module = PtxModule {
        ptx_version: isa_plan.ptx_version,
        target_sm: spec.target_sm,
        kernels: vec![kernel],
    };
    let ptx_text = module
        .emit_text()
        .map_err(|_| AttentionPlanError::TileUnsupportedOnFamily)?;
    formal_abi.ptx_blake3 = compute_ptx_blake3(&ptx_text);
    verify_ptx_header_matches_abi(&ptx_text, &module.kernels[0].name, &formal_abi)
        .map_err(|_| AttentionPlanError::TileUnsupportedOnFamily)?;
    Ok(GeneratedKernel {
        plan: isa_plan,
        smem_bytes: plan.smem_bytes,
        tmem_columns: 0,
        threads_per_block: threads,
        uses_tma: false,
        formal_abi,
        module,
        ptx_text,
    })
}

/// Emits QSA / sink-augmented / packed-doc / asymmetric-dim Backward Attention PTX (`dQ`, `dK`,
/// `dV`, and optional `d_sinks[H]` via exact `d_sink = -sum_q P_sink(q) * D_row(q)`).
pub fn emit_qsa_attention_bwd_ptx(
    spec: QsaAttentionSpec,
) -> Result<GeneratedKernel, AttentionPlanError> {
    let facts =
        AttentionHardwareFacts::for_sm(spec.target_sm).map_err(AttentionPlanError::Legalize)?;
    emit_qsa_attention_bwd_ptx_with_facts(spec, facts)
}

/// Emits QSA Backward Attention PTX using caller-supplied hardware facts.
pub fn emit_qsa_attention_bwd_ptx_with_facts(
    spec: QsaAttentionSpec,
    facts: AttentionHardwareFacts,
) -> Result<GeneratedKernel, AttentionPlanError> {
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
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let elem_bytes = spec.io_dtype.element_bytes();
    let threads = plan.threads_per_block;
    let warps = threads / 32;
    let dqk = req.head_dim;
    let dv = req.value_dim;
    let h_q = req.num_q_heads;
    let h_kv = req.num_kv_heads;
    let gqa = plan.gqa_ratio;
    let q_smem_off: u32 = 128;
    let do_smem_off: u32 = q_smem_off + dqk * 4;
    let dq_smem_off: u32 = do_smem_off + dv * 4;
    let smem_bytes = plan.smem_bytes;
    let ex2 = if req.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };
    let mask_tag = attention_mask_tag(req.mask);

    let kernel_name = format!(
        "rime_attn_qsa_bwd_{}_hkv{}_dqk{}_dv{}_gqa{}_{}{}{}{}{}{}_{}",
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
    let hkv_dim = DimConstraint::Fixed(h_kv);

    let mut params = vec![
        PtxParam { name: "p_q".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_k".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_v".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_o".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_do".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_lse".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
    ];
    let mut arg_specs = vec![
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(4), dims: [d_any, d_any, DimConstraint::Fixed(h_q), DimConstraint::Fixed(dqk)], same_dtype_as_arg: None },
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(4), dims: [eq_b, d_any, hkv_dim, eq_dqk], same_dtype_as_arg: Some(0) },
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(4), dims: [eq_b, eq_skv, hkv_dim, DimConstraint::Fixed(dv)], same_dtype_as_arg: Some(0) },
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(4), dims: [eq_b, eq_sq, eq_hq, eq_dv], same_dtype_as_arg: Some(0) },
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(4), dims: [eq_b, eq_sq, eq_hq, eq_dv], same_dtype_as_arg: Some(0) },
        FormalBufferSpec { dtype_mask: f32_mask, rank: Some(3), dims: [eq_b, eq_hq, eq_sq, d_any], same_dtype_as_arg: None },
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
        arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(1), dims: [eq_hq, d_any, d_any, d_any], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    }
    if req.has_doc_ids {
        params.push(PtxParam { name: "p_q_doc".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        params.push(PtxParam { name: "p_k_doc".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec { dtype_mask: s32_mask, rank: Some(2), dims: [eq_b, eq_sq, d_any, d_any], same_dtype_as_arg: None });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec { dtype_mask: s32_mask, rank: Some(2), dims: [eq_b, eq_skv, d_any, d_any], same_dtype_as_arg: None });
        scalar_rules.extend([ScalarParamRule::Any, ScalarParamRule::Any]);
    }

    let dk_spec = FormalBufferSpec {
        dtype_mask: f32_mask,
        rank: Some(4),
        dims: [eq_b, eq_skv, hkv_dim, eq_dqk],
        same_dtype_as_arg: None,
    };
    let dv_spec = FormalBufferSpec {
        dtype_mask: f32_mask,
        rank: Some(4),
        dims: [eq_b, eq_skv, hkv_dim, eq_dv],
        same_dtype_as_arg: None,
    };
    let dsinks_spec = FormalBufferSpec {
        dtype_mask: f32_mask,
        rank: Some(1),
        dims: [eq_hq, d_any, d_any, d_any],
        same_dtype_as_arg: None,
    };
    // `dK`, `dV`, and optional `d_sinks` accumulate across query CTAs via `red.global.add.f32`,
    // so require explicit initialized donated inputs aliased 1-to-1 in-place with each output.
    let dk_in_idx = arg_specs.len() as u8;
    arg_specs.push(dk_spec);
    let dv_in_idx = arg_specs.len() as u8;
    arg_specs.push(dv_spec);
    let mut allowed_aliases = vec![
        AliasRule { arg_index: dk_in_idx, ret_index: 1, required: true },
        AliasRule { arg_index: dv_in_idx, ret_index: 2, required: true },
    ];
    let mut ret_specs = vec![
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(4), dims: [eq_b, eq_sq, eq_hq, eq_dqk], same_dtype_as_arg: Some(0) },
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

    let mut formal_abi = FormalKernelAbi {
        param_roles,
        scalar_rules,
        arg_specs,
        ret_specs,
        allowed_aliases,
        required_block: [threads, 1, 1],
        required_cluster: [1, 1, 1],
        grid_rules: [
            GridDimRule::EqArgDim { arg: 0, dim: 1 },
            GridDimRule::EqArgDim { arg: 0, dim: 0 },
            GridDimRule::Fixed(req.num_q_heads),
        ],
        smem_bytes,
        subbyte_fp4: false,
        tma_expectations: Vec::new(),
        ptx_blake3: [0u8; 32],
    };

    let mut body = Vec::with_capacity(384);
    body.push("// Stage 4 QSA / sink / packed-doc / asymmetric-dim Backward Attention".into());
    if req.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.push("ld.param.u64 %rd_q, [p_q];".into());
    body.push("cvta.to.global.u64 %rd_q, %rd_q;".into());
    body.push("ld.param.u64 %rd_k, [p_k];".into());
    body.push("cvta.to.global.u64 %rd_k, %rd_k;".into());
    body.push("ld.param.u64 %rd_v, [p_v];".into());
    body.push("cvta.to.global.u64 %rd_v, %rd_v;".into());
    body.push("ld.param.u64 %rd_o, [p_o];".into());
    body.push("cvta.to.global.u64 %rd_o, %rd_o;".into());
    body.push("ld.param.u64 %rd_do, [p_do];".into());
    body.push("cvta.to.global.u64 %rd_do, %rd_do;".into());
    body.push("ld.param.u64 %rd_lse, [p_lse];".into());
    body.push("cvta.to.global.u64 %rd_lse, %rd_lse;".into());
    if req.has_sinks {
        body.push("ld.param.u64 %rd_sinks, [p_sinks];".into());
        body.push("cvta.to.global.u64 %rd_sinks, %rd_sinks;".into());
        body.push("ld.param.u64 %rd_dsinks, [p_dsinks];".into());
        body.push("cvta.to.global.u64 %rd_dsinks, %rd_dsinks;".into());
    }
    if req.has_doc_ids {
        body.push("ld.param.u64 %rd_qdoc, [p_q_doc];".into());
        body.push("cvta.to.global.u64 %rd_qdoc, %rd_qdoc;".into());
        body.push("ld.param.u64 %rd_kdoc, [p_k_doc];".into());
        body.push("cvta.to.global.u64 %rd_kdoc, %rd_kdoc;".into());
    }
    body.push("ld.param.u64 %rd_dq, [p_dq];".into());
    body.push("cvta.to.global.u64 %rd_dq, %rd_dq;".into());
    body.push("ld.param.u64 %rd_dk, [p_dk];".into());
    body.push("cvta.to.global.u64 %rd_dk, %rd_dk;".into());
    body.push("ld.param.u64 %rd_dv, [p_dv];".into());
    body.push("cvta.to.global.u64 %rd_dv, %rd_dv;".into());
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

    // Load `lse[b, hq, qi]`.
    body.push("mad.lo.u32 %r_lse_idx, %r_bh, %r_Sq, %r_qi;".into());
    body.push("mul.wide.u32 %rd_off, %r_lse_idx, 4;".into());
    body.push("add.u64 %rd_ptr, %rd_lse, %rd_off;".into());
    body.push("ld.global.f32 %f_lse, [%rd_ptr];".into());

    // Stage Q, zero dQ, stage dO, and compute `D_row = sum_d O[d] * dO[d]`.
    body.push("mad.lo.u32 %r_qrow, %r_b, %r_Sq, %r_qi;".into());
    body.push(format!("mad.lo.u32 %r_qrow, %r_qrow, {h_q}, %r_hq;"));
    body.push(format!("mul.wide.u32 %rd_qrow, %r_qrow, {};", dqk * elem_bytes));
    body.push("add.u64 %rd_qrow, %rd_q, %rd_qrow;".into());
    body.push(format!("mul.wide.u32 %rd_orow, %r_qrow, {};", dv * elem_bytes));
    body.push("add.u64 %rd_dorow, %rd_do, %rd_orow;".into());
    body.push("add.u64 %rd_orow, %rd_o, %rd_orow;".into());

    body.push("mov.u32 %r_d, %r_tid;".into());
    body.push("L_LQ:".into());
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
    body.push(format!("add.u32 %r_d, %r_d, {threads};"));
    body.push("bra L_LQ;".into());
    body.push("L_LQE:".into());

    body.push("mov.f32 %f_acc, 0f00000000;".into());
    body.push("mov.u32 %r_d, %r_tid;".into());
    body.push("L_DROW:".into());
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
    body.push(format!("add.u32 %r_d, %r_d, {threads};"));
    body.push("bra L_DROW;".into());
    body.push("L_DROWE:".into());
    emit_block_reduce_f32(&mut body, "%f_acc", "%f_drow", ReduceOp::Sum, warps, 0, "qsa_dr");

    // Learned sink gradient: `d_sink[hq] += -ex2(sink_log2e - lse) * D_row` (thread 0 atomic add).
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

    // Derive `klo` from unclamped `q_hi = qi + 1` so `Sq > Skv` sliding windows never attend
    // to keys older than `window_size`.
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
    body.push("mul.f32 %f_scale_nat, %f_scale, 0f3f317218;".into()); // scale = scale_log2e * ln(2)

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

    // 1. Rematerialize score `s = Q · K` and `dp = dO · V`.
    body.push("mov.f32 %f_acc, 0f00000000;".into());
    body.push("mov.u32 %r_d, %r_tid;".into());
    body.push("L_QK:".into());
    body.push(format!("setp.ge.u32 %p_ddone, %r_d, {dqk};"));
    body.push("@%p_ddone bra L_QKE;".into());
    body.push("shl.b32 %r_soff, %r_d, 2;".into());
    body.push("add.u32 %r_saddr, %r_q_base, %r_soff;".into());
    body.push("ld.shared.f32 %f_qv, [%r_saddr];".into());
    body.push(format!("mul.wide.u32 %rd_off, %r_d, {elem_bytes};"));
    body.push("add.u64 %rd_ptr, %rd_krow, %rd_off;".into());
    emit_scalar_load_to_f32(&mut body, "%f_kv", "%rd_ptr", spec.io_dtype);
    body.push("fma.rn.f32 %f_acc, %f_qv, %f_kv, %f_acc;".into());
    body.push(format!("add.u32 %r_d, %r_d, {threads};"));
    body.push("bra L_QK;".into());
    body.push("L_QKE:".into());
    emit_block_reduce_f32(&mut body, "%f_acc", "%f_score", ReduceOp::Sum, warps, 0, "qb_qk");

    body.push("mov.f32 %f_acc, 0f00000000;".into());
    body.push("mov.u32 %r_d, %r_tid;".into());
    body.push("L_DP:".into());
    body.push(format!("setp.ge.u32 %p_ddone, %r_d, {dv};"));
    body.push("@%p_ddone bra L_DPE;".into());
    body.push("shl.b32 %r_soff, %r_d, 2;".into());
    body.push("add.u32 %r_saddr, %r_do_base, %r_soff;".into());
    body.push("ld.shared.f32 %f_dov, [%r_saddr];".into());
    body.push(format!("mul.wide.u32 %rd_off, %r_d, {elem_bytes};"));
    body.push("add.u64 %rd_ptr, %rd_vrow, %rd_off;".into());
    emit_scalar_load_to_f32(&mut body, "%f_vv", "%rd_ptr", spec.io_dtype);
    body.push("fma.rn.f32 %f_acc, %f_dov, %f_vv, %f_acc;".into());
    body.push(format!("add.u32 %r_d, %r_d, {threads};"));
    body.push("bra L_DP;".into());
    body.push("L_DPE:".into());
    emit_block_reduce_f32(&mut body, "%f_acc", "%f_dp", ReduceOp::Sum, warps, 0, "qb_dp");

    // 2. Probability `p = ex2(s_eff - lse)` and `ds = p * (dp - drow) * dcap * scale`.
    body.push("mov.f32 %f_dcap, 0f3f800000;".into());
    if req.softcap {
        emit_softcap_tanh_f32(&mut body, "%f_score", Some("%f_dcap"), req.accurate);
    } else {
        body.push("mul.f32 %f_score, %f_score, %f_scale;".into());
    }
    body.push("setp.gt.f32 %p_tmp, %f_lse, 0fff800000;".into());
    body.push("sub.f32 %f_tmp, %f_score, %f_lse;".into());
    body.push(format!("{ex2} %f_p, %f_tmp;"));
    body.push("selp.f32 %f_p, %f_p, 0f00000000, %p_tmp;".into());
    body.push("sub.f32 %f_ds, %f_dp, %f_drow;".into());
    body.push("mul.f32 %f_ds, %f_ds, %f_p;".into());
    body.push("mul.f32 %f_ds, %f_ds, %f_dcap;".into());
    body.push("mul.f32 %f_ds, %f_ds, %f_scale_nat;".into());

    // 3. Accumulate `dQ[d] += ds * K[k, d]` in SMEM and `dK[k, d] += ds * Q[d]` via `red.global.add.f32`.
    body.push(format!("mul.wide.u32 %rd_dkrow, %r_kv_row, {};", dqk * 4));
    body.push("add.u64 %rd_dkrow, %rd_dk, %rd_dkrow;".into());
    body.push("mov.u32 %r_d, %r_tid;".into());
    body.push("L_UDQ:".into());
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
    body.push(format!("add.u32 %r_d, %r_d, {threads};"));
    body.push("bra L_UDQ;".into());
    body.push("L_UDQE:".into());

    // 4. Accumulate `dV[k, d] += p * dO[d]` via `red.global.add.f32`.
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

    // Store final `dQ[b, qi, hq, 0..dqk]`.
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
        PtxRegDecl::named(PtxType::B32, &["%b_shfl_in", "%b_shfl_out"]),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_B", "%r_Sq", "%r_Skv", "%r_tid", "%r_lane", "%r_warp", "%r_qi", "%r_bh", "%r_b",
                "%r_hq", "%r_hkv", "%r_smem_base", "%r_q_base", "%r_do_base", "%r_dq_base",
                "%r_tmp", "%r_qhi", "%r_qdoc_id", "%r_kdoc_id", "%r_lse_idx", "%r_qrow", "%r_d",
                "%r_soff", "%r_saddr", "%r_klo", "%r_khi", "%r_k", "%r_kv_row", "%r_cvt",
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
        uses_pdl: req.uses_pdl,
    };
    let isa_plan = legalize_nvidia_request(legalize_req).map_err(AttentionPlanError::Legalize)?;
    let kernel = PtxKernel {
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
        body,
    };
    audit_kernel_ir(&kernel).map_err(|_| AttentionPlanError::TileUnsupportedOnFamily)?;
    let module = PtxModule {
        ptx_version: isa_plan.ptx_version,
        target_sm: spec.target_sm,
        kernels: vec![kernel],
    };
    let ptx_text = module
        .emit_text()
        .map_err(|_| AttentionPlanError::TileUnsupportedOnFamily)?;
    formal_abi.ptx_blake3 = compute_ptx_blake3(&ptx_text);
    verify_ptx_header_matches_abi(&ptx_text, &module.kernels[0].name, &formal_abi)
        .map_err(|_| AttentionPlanError::TileUnsupportedOnFamily)?;
    Ok(GeneratedKernel {
        plan: isa_plan,
        smem_bytes,
        tmem_columns: 0,
        threads_per_block: threads,
        uses_tma: false,
        formal_abi,
        module,
        ptx_text,
    })
}
