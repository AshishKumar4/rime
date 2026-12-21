//! Stage 4 GQA-Packed FlashDecoding Split-KV, Paged-KV, Learned Attention Sinks, and
//! Deterministic LogSumExp Split-Merge Direct PTX Emitters (`sm_80`..`sm_120a`).
//!
//! Architecture:
//! - `emit_flash_decode_split_kv_ptx`: Grid `(batch * num_kv_heads, kv_splits, seq_q)`.
//!   Loops over all `gqa_ratio` query heads sharing one `(batch, kv_head)` KV stream, optionally
//!   translating logical KV positions through `page_table[batch, max_pages]` (`page_size > 0`),
//!   respecting per-sequence `kv_lens[batch]`, causal/sliding-window masks, logit softcap,
//!   learned per-head attention sinks (`sinks[num_q_heads]` injected in split 0), and arbitrary
//!   `head_dim`/`value_dim` (including MLA `D_qk != D_v`), outputting FP32 partials
//!   `partial_o[B*Hq, Sq, splits, Dv]` + `partial_lse[B*Hq, Sq, splits]` with zero atomics.
//! - `emit_flash_decode_merge_ptx`: Grid `(batch * num_q_heads, seq_q, 1)`.
//!   Deterministically combines all `splits` via log-sum-exp normalization (safe on all-masked
//!   `-inf` rows -> exact `0.0`, zero NaN) and stores `O` (`F32`/`Bf16`/`F16`) + `LSE` (`F32`).

use rime_facts::TargetSm;

use crate::codegen::abi::{
    DimConstraint, FormalBufferSpec, FormalKernelAbi, FormalParamRole, GridDimRule,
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

/// Complete specification for Stage 4 FlashDecoding (`SplitKv` or `Merge`) kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlashDecodeSpec {
    pub target_sm: TargetSm,
    pub io_dtype: ReductionIoDType,
    pub req: AttentionPlanRequest,
}

/// Emits GQA-packed FlashDecoding Split-KV kernel (`[B, Sq, Hq, Dqk]` × `[B/P, Skv, Hkv, Dqk/Dv]` ->
/// FP32 `partial_o[B*Hq, Sq, splits, Dv]` + `partial_lse[B*Hq, Sq, splits]`).
pub fn emit_flash_decode_split_kv_ptx(
    spec: FlashDecodeSpec,
) -> Result<GeneratedKernel, AttentionPlanError> {
    let facts =
        AttentionHardwareFacts::for_sm(spec.target_sm).map_err(AttentionPlanError::Legalize)?;
    emit_flash_decode_split_kv_ptx_with_facts(spec, facts)
}

/// Emits GQA-packed FlashDecoding Split-KV kernel using caller-supplied hardware facts (honoring
/// runtime SMEM opt-in ceiling and SM count).
pub fn emit_flash_decode_split_kv_ptx_with_facts(
    spec: FlashDecodeSpec,
    facts: AttentionHardwareFacts,
) -> Result<GeneratedKernel, AttentionPlanError> {
    if !matches!(spec.req.kind, AttentionScheduleKind::DecodeSplitKv)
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
    let threads = plan.threads_per_block; // 128
    let warps = threads / 32; // 4
    let is_paged = plan.page_size > 0;
    let q_smem_off: u32 = 128; // after 128B warp-reduce scratch
    let o_smem_off: u32 = q_smem_off + req.head_dim * 4;
    let mask_tag = attention_mask_tag(req.mask);

    let kernel_name = format!(
        "rime_attn_decode_split_{}_hkv{}_gqa{}_dqk{}_dv{}_sp{}_pg{}_{}{}{}{}{}_{}",
        spec.io_dtype.tag(),
        req.num_kv_heads,
        plan.gqa_ratio,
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

    // Args: `p_q [B, Sq, Hq, Dqk]`, `p_k [B_or_Pages, Skv_or_Pg, Hkv, Dqk]`,
    // `p_v [B_or_Pages, Skv_or_Pg, Hkv, Dv]`, `p_kv_lens [B]`, optional `p_page_table [B, MaxPages]`,
    // optional `p_sinks [Hq]`, rets `p_po [B*Sq*Hq, splits, Dv]`, `p_plse [B*Sq*Hq, splits]`.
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
            dims: [d_any, d_any, DimConstraint::Fixed(req.num_q_heads), DimConstraint::Fixed(req.head_dim)],
            same_dtype_as_arg: None,
        },
        FormalBufferSpec {
            dtype_mask: io_mask,
            rank: Some(4),
            dims: [
                if is_paged { d_any } else { eq_b },
                if is_paged { DimConstraint::Fixed(plan.page_size) } else { d_any },
                DimConstraint::Fixed(req.num_kv_heads),
                eq_dqk,
            ],
            same_dtype_as_arg: Some(0),
        },
        FormalBufferSpec {
            dtype_mask: io_mask,
            rank: Some(4),
            dims: [
                if is_paged { DimConstraint::EqArgDim { arg: 1, dim: 0 } } else { eq_b },
                DimConstraint::EqArgDim { arg: 1, dim: 1 },
                DimConstraint::Fixed(req.num_kv_heads),
                DimConstraint::Fixed(req.value_dim),
            ],
            same_dtype_as_arg: Some(0),
        },
        FormalBufferSpec { dtype_mask: s32_mask, rank: Some(1), dims: [eq_b, d_any, d_any, d_any], same_dtype_as_arg: None },
    ];
    let mut param_roles = vec![
        FormalParamRole::DeviceArg(0),
        FormalParamRole::DeviceArg(1),
        FormalParamRole::DeviceArg(2),
        FormalParamRole::DeviceArg(3),
    ];
    let mut scalar_rules = vec![ScalarParamRule::Any; 4];

    if is_paged {
        params.push(PtxParam { name: "p_page_table".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec { dtype_mask: s32_mask, rank: Some(2), dims: [eq_b, d_any, d_any, d_any], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    }
    if req.has_sinks {
        params.push(PtxParam { name: "p_sinks".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(1), dims: [eq_hq, d_any, d_any, d_any], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    }

    let bh_dim = DimConstraint::MulDivArgDim { arg: 0, dim: 0, mul: req.num_q_heads as u16, div: 1 };
    let ret_specs = vec![
        FormalBufferSpec {
            dtype_mask: f32_mask,
            rank: Some(4),
            dims: [bh_dim, eq_sq, DimConstraint::Fixed(plan.kv_splits), eq_dv],
            same_dtype_as_arg: None,
        },
        FormalBufferSpec {
            dtype_mask: f32_mask,
            rank: Some(3),
            dims: [bh_dim, eq_sq, DimConstraint::Fixed(plan.kv_splits), d_any],
            same_dtype_as_arg: None,
        },
    ];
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
        ScalarParamRule::EqArgDim { arg: 1, dim: 1 },
        if is_paged {
            ScalarParamRule::EqArgDim { arg: 4, dim: 1 }
        } else {
            ScalarParamRule::Fixed(0)
        },
        ScalarParamRule::EqArgDim { arg: 1, dim: 0 },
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
            GridDimRule::CeilDivArgDim { arg: 0, dim: 0, div: 1, mul: req.num_kv_heads },
            GridDimRule::Fixed(plan.kv_splits),
            GridDimRule::EqArgDim { arg: 0, dim: 1 },
        ],
        smem_bytes: plan.smem_bytes,
        subbyte_fp4: false,
        tma_expectations: Vec::new(),
        ptx_blake3: [0u8; 32],
    };

    let dqk = req.head_dim;
    let dv = req.value_dim;
    let h_kv = req.num_kv_heads;
    let h_q = req.num_q_heads;
    let gqa = plan.gqa_ratio;
    let splits = plan.kv_splits;
    let ex2 = if req.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };

    let mut body = Vec::with_capacity(384);
    body.push("// Stage 4 GQA-packed FlashDecoding Split-KV (contiguous & paged KV)".into());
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
        emit_softcap_prologue_f32(&mut body, "%f_scale", "%f_cap", req.accurate);
    }

    body.push("mov.u64 %rd_smem, smem_dec;".into());
    body.push("cvt.u32.u64 %r_smem_base, %rd_smem;".into());
    body.push(format!("add.u32 %r_q_base, %r_smem_base, {q_smem_off};"));
    body.push(format!("add.u32 %r_o_base, %r_smem_base, {o_smem_off};"));

    // Read actual sequence KV length `kv_len = kv_lens[b]` and split range `[k_start, k_end)`.
    body.push("mul.wide.u32 %rd_off, %r_b, 4;".into());
    body.push("add.u64 %rd_ptr, %rd_lens, %rd_off;".into());
    body.push("ld.global.u32 %r_kv_len, [%rd_ptr];".into());
    // Reject negative S32 kv_len and clamp contiguous KV length to buffer stride.
    body.push("setp.ge.u32 %p_tmp, %r_kv_len, 0x80000000;".into());
    body.push("selp.u32 %r_kv_len, 0, %r_kv_len, %p_tmp;".into());
    if !is_paged {
        body.push("min.u32 %r_kv_len, %r_kv_len, %r_kv_str;".into());
    }
    // Apply sliding window / causal upper & lower bounds relative to `q_pos = kv_len - Sq + qi`.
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

    // Loop over all `gqa` query heads sharing this `(b, hkv)` KV stream.
    body.push("mov.u32 %r_g, 0;".into());
    body.push("L_GQA_LOOP:".into());
    body.push(format!("setp.ge.u32 %p_gdone, %r_g, {gqa};"));
    body.push("@%p_gdone bra L_EXIT;".into());
    body.push(format!("mad.lo.u32 %r_hq, %r_hkv, {gqa}, %r_g;"));

    // Stage query vector `Q[b, qi, hq, 0..Dqk]` into SMEM (`%r_q_base`) and zero `O` accumulator (`%r_o_base`).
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

    // Initialize online-softmax state `(m, l)`: inject learned sink logit on split 0 when enabled.
    body.push("mov.f32 %f_m, 0fff800000;".into());
    body.push("mov.f32 %f_l, 0f00000000;".into());
    if req.has_sinks {
        body.push("setp.eq.u32 %p_sp0, %r_sp, 0;".into());
        body.push("@!%p_sp0 bra L_AFTER_SINK;".into());
        body.push("mul.wide.u32 %rd_off, %r_hq, 4;".into());
        body.push("add.u64 %rd_ptr, %rd_sinks, %rd_off;".into());
        body.push("ld.global.f32 %f_m, [%rd_ptr];".into());
        body.push("mul.f32 %f_m, %f_m, 0f3fb8aa3b;".into()); // sink * log2(e)
        body.push("mov.f32 %f_l, 0f3f800000;".into());
        body.push("L_AFTER_SINK:".into());
    }

    // Walk KV tokens `[kstart, kend)` cooperatively across all 128 threads.
    body.push("mov.u32 %r_k, %r_kstart;".into());
    body.push("L_KV_LOOP:".into());
    body.push("setp.ge.u32 %p_kdone, %r_k, %r_kend;".into());
    body.push("@%p_kdone bra L_KV_DONE;".into());

    // Translate logical KV index `%r_k` -> physical `(page_or_batch, offset_in_page)`.
    if is_paged {
        let pg = plan.page_size;
        body.push(format!("div.u32 %r_pidx, %r_k, {pg};"));
        body.push(format!("rem.u32 %r_poff, %r_k, {pg};"));
        body.push("setp.ge.u32 %p_tmp, %r_pidx, %r_max_pg;".into());
        body.push("@%p_tmp bra L_KV_DONE;".into());
        body.push("mad.lo.u32 %r_pt_i, %r_b, %r_max_pg, %r_pidx;".into());
        body.push("mul.wide.u32 %rd_off, %r_pt_i, 4;".into());
        body.push("add.u64 %rd_ptr, %rd_pt, %rd_off;".into());
        body.push("ld.global.u32 %r_phys_pg, [%rd_ptr];".into());
        body.push("setp.ge.u32 %p_tmp, %r_phys_pg, 0x80000000;".into());
        body.push("@%p_tmp bra L_KV_NEXT;".into());
        body.push("setp.ge.u32 %p_tmp, %r_phys_pg, %r_num_pg;".into());
        body.push("@%p_tmp bra L_KV_NEXT;".into());
        body.push(format!("mad.lo.u32 %r_kv_row, %r_phys_pg, {pg}, %r_poff;"));
    } else {
        body.push("mad.lo.u32 %r_kv_row, %r_b, %r_kv_str, %r_k;".into());
    }
    body.push(format!("mad.lo.u32 %r_kv_row, %r_kv_row, {h_kv}, %r_hkv;"));
    body.push(format!("mul.wide.u32 %rd_krow, %r_kv_row, {};", dqk * elem_bytes));
    body.push("add.u64 %rd_krow, %rd_k, %rd_krow;".into());
    body.push(format!("mul.wide.u32 %rd_vrow, %r_kv_row, {};", dv * elem_bytes));
    body.push("add.u64 %rd_vrow, %rd_v, %rd_vrow;".into());

    // Dot product `s = sum_d Q[d] * K[k, d]` across CTA.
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
    emit_block_reduce_f32(&mut body, "%f_acc", "%f_score", ReduceOp::Sum, warps, 0, "dec_dot");

    // Apply `scale_log2e` (+ optional hoisted overflow-free softcap `cap * log2(e) * tanh(s / cap)`).
    if req.softcap {
        emit_softcap_tanh_f32(&mut body, "%f_score", None, req.accurate);
    } else {
        body.push("mul.f32 %f_score, %f_score, %f_scale;".into());
    }

    // Online softmax update: `m_new = max(m, score)`, `alpha = ex2(m - m_new)`, `p = ex2(score - m_new)`.
    body.push("max.f32 %f_mnew, %f_m, %f_score;".into());
    body.push("sub.f32 %f_tmp, %f_m, %f_mnew;".into());
    body.push(format!("{ex2} %f_alpha, %f_tmp;"));
    body.push("sub.f32 %f_tmp, %f_score, %f_mnew;".into());
    body.push(format!("{ex2} %f_p, %f_tmp;"));
    body.push("fma.rn.f32 %f_l, %f_l, %f_alpha, %f_p;".into());
    body.push("mov.f32 %f_m, %f_mnew;".into());

    // Rescale & accumulate `O[d] = O[d] * alpha + p * V[k, d]` across all 128 threads.
    body.push("mov.u32 %r_d, %r_tid;".into());
    body.push("L_ACC_V:".into());
    body.push(format!("setp.ge.u32 %p_ddone, %r_d, {dv};"));
    body.push("@%p_ddone bra L_ACC_VE;".into());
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
    body.push("bra L_ACC_V;".into());
    body.push("L_ACC_VE:".into());
    body.push("bar.sync 0;".into());
    body.push("L_KV_NEXT:".into());
    body.push("add.u32 %r_k, %r_k, 1;".into());
    body.push("bra L_KV_LOOP;".into());

    // Normalize partial output by `l` and store `partial_o` + `partial_lse = m + log2(l)`.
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

    // Flat output index `slot = (((b * h_q + hq) * Sq + qi) * splits + sp)`.
    body.push(format!("mad.lo.u32 %r_bh, %r_b, {h_q}, %r_hq;"));
    body.push("mad.lo.u32 %r_slot, %r_bh, %r_Sq, %r_qi;".into());
    body.push(format!("mad.lo.u32 %r_slot, %r_slot, {splits}, %r_sp;"));
    body.push("setp.eq.u32 %p_t0, %r_tid, 0;".into());
    body.push("@!%p_t0 bra L_SKIP_LSE;".into());
    body.push("mul.wide.u32 %rd_off, %r_slot, 4;".into());
    body.push("add.u64 %rd_ptr, %rd_plse, %rd_off;".into());
    body.push("st.global.f32 [%rd_ptr], %f_lse;".into());
    body.push("L_SKIP_LSE:".into());

    body.push(format!("mul.wide.u32 %rd_orow, %r_slot, {};", dv * 4));
    body.push("add.u64 %rd_orow, %rd_po, %rd_orow;".into());
    body.push("mov.u32 %r_d, %r_tid;".into());
    body.push("L_STO:".into());
    body.push(format!("setp.ge.u32 %p_ddone, %r_d, {dv};"));
    body.push("@%p_ddone bra L_STOE;".into());
    body.push("shl.b32 %r_soff, %r_d, 2;".into());
    body.push("add.u32 %r_saddr, %r_o_base, %r_soff;".into());
    body.push("ld.shared.f32 %f_ov, [%r_saddr];".into());
    body.push("mul.f32 %f_ov, %f_ov, %f_invl;".into());
    body.push("mul.wide.u32 %rd_off, %r_d, 4;".into());
    body.push("add.u64 %rd_ptr, %rd_orow, %rd_off;".into());
    body.push("st.global.f32 [%rd_ptr], %f_ov;".into());
    body.push(format!("add.u32 %r_d, %r_d, {threads};"));
    body.push("bra L_STO;".into());
    body.push("L_STOE:".into());
    body.push("bar.sync 0;".into());
    body.push("add.u32 %r_g, %r_g, 1;".into());
    body.push("bra L_GQA_LOOP;".into());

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
                "%p_oob", "%p_tmp", "%p_gdone", "%p_ddone", "%p_sp0", "%p_kdone", "%p_pos",
                "%p_t0", "%p_lane0", "%p_w0", "%p_inw",
            ],
        ),
        PtxRegDecl::named(PtxType::B16, &["%h0"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::B32, &["%b_shfl_in", "%b_shfl_out"]),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_B", "%r_Sq", "%r_kv_str", "%r_max_pg", "%r_num_pg", "%r_tid", "%r_lane", "%r_warp",
                "%r_sp", "%r_bkv", "%r_qi", "%r_b", "%r_hkv", "%r_smem_base", "%r_q_base",
                "%r_o_base", "%r_kv_len", "%r_klo", "%r_khi", "%r_tmp", "%r_qpos", "%r_span",
                "%r_sp_sz", "%r_kstart", "%r_kend", "%r_g", "%r_hq", "%r_qrow", "%r_d", "%r_soff",
                "%r_saddr", "%r_k", "%r_pidx", "%r_poff", "%r_pt_i", "%r_phys_pg", "%r_kv_row",
                "%r_bh", "%r_slot", "%r_cvt",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_q", "%rd_k", "%rd_v", "%rd_lens", "%rd_pt", "%rd_sinks", "%rd_po", "%rd_plse",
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
        extern_shared_sym: Some("smem_dec".into()),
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

/// Emits deterministic FlashDecoding Split-KV Merge kernel:
/// combines `partial_o[BH, Sq, splits, Dv]` + `partial_lse[BH, Sq, splits]` -> `out[BH, Sq, Dv]` + `lse[BH, Sq]`.
pub fn emit_flash_decode_merge_ptx(
    spec: FlashDecodeSpec,
) -> Result<GeneratedKernel, AttentionPlanError> {
    let facts =
        AttentionHardwareFacts::for_sm(spec.target_sm).map_err(AttentionPlanError::Legalize)?;
    emit_flash_decode_merge_ptx_with_facts(spec, facts)
}

/// Emits deterministic FlashDecoding Split-KV Merge kernel using caller-supplied hardware facts.
pub fn emit_flash_decode_merge_ptx_with_facts(
    spec: FlashDecodeSpec,
    facts: AttentionHardwareFacts,
) -> Result<GeneratedKernel, AttentionPlanError> {
    if !matches!(spec.req.kind, AttentionScheduleKind::DecodeMerge)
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
    let splits = plan.kv_splits;
    let dv = req.value_dim;
    let ex2 = if req.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };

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
    let mut formal_abi = FormalKernelAbi {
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
            FormalBufferSpec { dtype_mask: f32_mask, rank: Some(4), dims: [d_any, d_any, DimConstraint::Fixed(splits), DimConstraint::Fixed(dv)], same_dtype_as_arg: None },
            FormalBufferSpec { dtype_mask: f32_mask, rank: Some(3), dims: [eq_bh, eq_sq, DimConstraint::Fixed(splits), d_any], same_dtype_as_arg: None },
        ],
        ret_specs: vec![
            FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [eq_bh, eq_sq, eq_dv, d_any], same_dtype_as_arg: None },
            FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_bh, eq_sq, d_any, d_any], same_dtype_as_arg: None },
        ],
        allowed_aliases: Vec::new(),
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
        ptx_blake3: [0u8; 32],
    };

    let mut body = Vec::with_capacity(192);
    body.push("// Stage 4 deterministic FlashDecoding Split-KV LSE merge".into());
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
    body.push("mad.lo.u32 %r_row, %r_bh, %r_Sq, %r_qi;".into());
    body.push(format!("mul.wide.u32 %rd_lse_base, %r_row, {};", splits * 4));
    body.push("add.u64 %rd_lse_base, %rd_plse, %rd_lse_base;".into());

    // Thread 0 computes normalized weights `w[0..splits]` into SMEM (`<= 64 * 4 = 256 B`).
    body.push("setp.eq.u32 %p_t0, %r_tid, 0;".into());
    body.push("@!%p_t0 bra L_AFTER_W;".into());
    body.push("mov.f32 %f_m, 0fff800000;".into());
    body.push("mov.u32 %r_s, 0;".into());
    body.push("L_MAX:".into());
    body.push(format!("setp.ge.u32 %p_sdone, %r_s, {splits};"));
    body.push("@%p_sdone bra L_MAXE;".into());
    body.push("mul.wide.u32 %rd_off, %r_s, 4;".into());
    body.push("add.u64 %rd_ptr, %rd_lse_base, %rd_off;".into());
    body.push("ld.global.f32 %f_v, [%rd_ptr];".into());
    body.push("max.f32 %f_m, %f_m, %f_v;".into());
    body.push("add.u32 %r_s, %r_s, 1;".into());
    body.push("bra L_MAX;".into());
    body.push("L_MAXE:".into());

    body.push("mov.f32 %f_sum, 0f00000000;".into());
    body.push("mov.u32 %r_s, 0;".into());
    body.push("L_EXP:".into());
    body.push(format!("setp.ge.u32 %p_sdone, %r_s, {splits};"));
    body.push("@%p_sdone bra L_EXPE;".into());
    body.push("mul.wide.u32 %rd_off, %r_s, 4;".into());
    body.push("add.u64 %rd_ptr, %rd_lse_base, %rd_off;".into());
    body.push("ld.global.f32 %f_v, [%rd_ptr];".into());
    body.push("setp.gt.f32 %p_fin, %f_v, 0fff800000;".into());
    body.push("sub.f32 %f_tmp, %f_v, %f_m;".into());
    body.push(format!("{ex2} %f_tmp, %f_tmp;"));
    body.push("selp.f32 %f_tmp, %f_tmp, 0f00000000, %p_fin;".into());
    body.push("shl.b32 %r_soff, %r_s, 2;".into());
    body.push("add.u32 %r_saddr, %r_smem_base, %r_soff;".into());
    body.push("st.shared.f32 [%r_saddr], %f_tmp;".into());
    body.push("add.f32 %f_sum, %f_sum, %f_tmp;".into());
    body.push("add.u32 %r_s, %r_s, 1;".into());
    body.push("bra L_EXP;".into());
    body.push("L_EXPE:".into());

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
    body.push("mul.wide.u32 %rd_off, %r_row, 4;".into());
    body.push("add.u64 %rd_ptr, %rd_lse, %rd_off;".into());
    body.push("st.global.f32 [%rd_ptr], %f_lse;".into());

    body.push("mov.u32 %r_s, 0;".into());
    body.push("L_NORM:".into());
    body.push(format!("setp.ge.u32 %p_sdone, %r_s, {splits};"));
    body.push("@%p_sdone bra L_AFTER_W;".into());
    body.push("shl.b32 %r_soff, %r_s, 2;".into());
    body.push("add.u32 %r_saddr, %r_smem_base, %r_soff;".into());
    body.push("ld.shared.f32 %f_tmp, [%r_saddr];".into());
    body.push("mul.f32 %f_tmp, %f_tmp, %f_inv;".into());
    body.push("st.shared.f32 [%r_saddr], %f_tmp;".into());
    body.push("add.u32 %r_s, %r_s, 1;".into());
    body.push("bra L_NORM;".into());

    body.push("L_AFTER_W:".into());
    body.push("bar.sync 0;".into());

    // Combine output columns `0..dv` across all 128 threads.
    body.push(format!("mul.wide.u32 %rd_po_base, %r_row, {};", splits * dv * 4));
    body.push("add.u64 %rd_po_base, %rd_po, %rd_po_base;".into());
    body.push(format!("mul.wide.u32 %rd_out_base, %r_row, {};", dv * elem_bytes));
    body.push("add.u64 %rd_out_base, %rd_out, %rd_out_base;".into());
    body.push("mov.u32 %r_d, %r_tid;".into());
    body.push("L_D:".into());
    body.push(format!("setp.ge.u32 %p_ddone, %r_d, {dv};"));
    body.push("@%p_ddone bra L_EXIT;".into());
    body.push("mov.f32 %f_acc, 0f00000000;".into());
    body.push("mov.u32 %r_s, 0;".into());
    body.push("L_S:".into());
    body.push(format!("setp.ge.u32 %p_sdone, %r_s, {splits};"));
    body.push("@%p_sdone bra L_SE;".into());
    body.push("shl.b32 %r_soff, %r_s, 2;".into());
    body.push("add.u32 %r_saddr, %r_smem_base, %r_soff;".into());
    body.push("ld.shared.f32 %f_w, [%r_saddr];".into());
    body.push("setp.eq.f32 %p_wzero, %f_w, 0f00000000;".into());
    body.push("@%p_wzero bra L_SNEXT;".into());
    body.push(format!("mad.lo.u32 %r_idx, %r_s, {dv}, %r_d;"));
    body.push("mul.wide.u32 %rd_off, %r_idx, 4;".into());
    body.push("add.u64 %rd_ptr, %rd_po_base, %rd_off;".into());
    body.push("ld.global.f32 %f_v, [%rd_ptr];".into());
    body.push("fma.rn.f32 %f_acc, %f_w, %f_v, %f_acc;".into());
    body.push("L_SNEXT:".into());
    body.push("add.u32 %r_s, %r_s, 1;".into());
    body.push("bra L_S;".into());
    body.push("L_SE:".into());
    body.push(format!("mul.wide.u32 %rd_off, %r_d, {elem_bytes};"));
    body.push("add.u64 %rd_ptr, %rd_out_base, %rd_off;".into());
    emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_acc", spec.io_dtype);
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
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_BH", "%r_Sq", "%r_tid", "%r_bh", "%r_qi", "%r_smem_base", "%r_row", "%r_s",
                "%r_soff", "%r_saddr", "%r_d", "%r_idx",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_po", "%rd_plse", "%rd_out", "%rd_lse", "%rd_smem", "%rd_lse_base", "%rd_off",
                "%rd_ptr", "%rd_po_base", "%rd_out_base",
            ],
        ),
        PtxRegDecl::named(
            PtxType::F32,
            &["%f_m", "%f_v", "%f_sum", "%f_tmp", "%f_den", "%f_inv", "%f_lse", "%f_acc", "%f_w"],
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
        extern_shared_sym: Some("smem_mrg".into()),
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
