//! Stage 4 Single-Step Recurrent Decode (`emit_recurrence_step_ptx`) & Reverse State-Carry
//! Backward (`emit_recurrence_bwd_ptx`) Direct PTX Emitters for GDN / KDA / SSD / GLA
//! across ALL NVIDIA GPU families (`sm_80`..`sm_120a`).

use rime_facts::TargetSm;

use crate::codegen::abi::{
    AliasRule, DimConstraint, FormalBufferSpec, FormalKernelAbi, FormalParamRole, GridDimRule,
    ScalarParamRule, compute_ptx_blake3, dtype_bit, verify_ptx_header_matches_abi,
};
use crate::codegen::ir::{
    GeneratedKernel, KernelDirectives, PtxKernel, PtxModule, PtxParam, PtxParamKind, PtxRegDecl,
    PtxType, audit_kernel_ir,
};
use crate::codegen::legalize::{IsaRequest, legalize_nvidia_request};
use crate::codegen::recurrence::DecayKind;
use crate::codegen::recurrence::plan::{
    RecurrenceHardwareFacts, RecurrenceKernelKind, RecurrencePlanError, RecurrencePlanRequest,
    derive_recurrence_plan,
};
use crate::codegen::reduction::ReductionIoDType;
use crate::codegen::rows::primitives::{
    ReduceOp, emit_block_reduce_f32, emit_scalar_load_to_f32, emit_scalar_store_from_f32,
    io_to_buffer_dtype,
};
use crate::codegen::tma::BufferDType;

/// Complete specification for Stage 4 single-step recurrent decode and sequence backward kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecurrenceStepSpec {
    pub target_sm: TargetSm,
    pub io_dtype: ReductionIoDType,
    pub req: RecurrencePlanRequest,
}

fn decay_tag(decay: DecayKind) -> &'static str {
    match decay {
        DecayKind::None => "nod",
        DecayKind::PerHead => "phd",
        DecayKind::PerKeyDim => "pkd",
    }
}

/// Emits fused single-step recurrent decode kernel for GDN / KDA / SSD / GLA:
/// - Grid: `(batch * num_heads, 1, 1)` — 128 threads parallelize across `value_dim` columns,
///   using coalesced `LDG.E.128` (`ld.global.v4.f32` / `st.global.v4.f32`) 4-column FP32 state
///   accesses whenever `value_dim % 4 == 0`.
/// - Per-head (`PerHead`), per-key-dim (`PerKeyDim`), or zero (`None`) log2 decay.
/// - Honors `has_state_in` (reads `p_state_in` vs zero initial state `H_0 = 0`) and
///   `has_state_out` (writes `p_state_out`, allowing exact in-place alias when both are set).
/// - Delta rule (`H <- H*d; v_hat = k^T H; H += k (beta*(v - v_hat))^T`) vs linear SSD/GLA
///   (`H <- H*d + k v^T`) + readout `y = q^T H (+ skip * v)` in one zero-atomic pass.
pub fn emit_recurrence_step_ptx(
    spec: RecurrenceStepSpec,
) -> Result<GeneratedKernel, RecurrencePlanError> {
    let facts =
        RecurrenceHardwareFacts::for_sm(spec.target_sm).map_err(RecurrencePlanError::Legalize)?;
    emit_recurrence_step_ptx_with_facts(spec, facts)
}

/// Emits fused single-step recurrent decode kernel against explicit hardware `facts`
/// (validating `facts.target_sm == spec.target_sm` so custom SMEM/SM limits are honored).
pub fn emit_recurrence_step_ptx_with_facts(
    spec: RecurrenceStepSpec,
    facts: RecurrenceHardwareFacts,
) -> Result<GeneratedKernel, RecurrencePlanError> {
    if !matches!(spec.req.kind, RecurrenceKernelKind::RecurrentStep) {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    emit_recurrence_step_core(spec, facts, false)
}

/// Emits fused forked/checkpointed state-pool single-step recurrent decode (`RecurrentStepPool`):
/// - Reads `H_in` from `p_state_pool[src_slots[b], h, :, :]` (`src_slot < 0` or `>= num_slots`
///   selects zero initial state `H_0 = 0` with zero global state reads).
/// - Writes `H_out` to `p_state_pool_out[dst_slots[b], h, :, :]` (`dst_slot < 0` or `>= num_slots`
///   skips state writeback; `dst_slot == src_slot` updates in-place; `dst_slot != src_slot` forks /
///   checkpoints a prefix state slot into a child slot with zero D2D copies!).
/// - Uses coalesced `LDG.E.128` (`v4.f32`) state loads & stores whenever `value_dim % 4 == 0`.
pub fn emit_recurrence_step_pool_ptx(
    spec: RecurrenceStepSpec,
) -> Result<GeneratedKernel, RecurrencePlanError> {
    let facts =
        RecurrenceHardwareFacts::for_sm(spec.target_sm).map_err(RecurrencePlanError::Legalize)?;
    emit_recurrence_step_pool_ptx_with_facts(spec, facts)
}

/// Emits fused state-pool single-step recurrent decode under explicit [`RecurrenceHardwareFacts`].
pub fn emit_recurrence_step_pool_ptx_with_facts(
    spec: RecurrenceStepSpec,
    facts: RecurrenceHardwareFacts,
) -> Result<GeneratedKernel, RecurrencePlanError> {
    if !matches!(spec.req.kind, RecurrenceKernelKind::RecurrentStepPool) {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    emit_recurrence_step_core(spec, facts, true)
}

fn emit_recurrence_step_core(
    spec: RecurrenceStepSpec,
    facts: RecurrenceHardwareFacts,
    is_pool: bool,
) -> Result<GeneratedKernel, RecurrencePlanError> {
    if facts.target_sm != spec.target_sm {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    if spec.io_dtype.to_mma_dtype() != spec.req.dtype {
        return Err(RecurrencePlanError::UnsupportedDTypeOnTarget);
    }
    let plan = derive_recurrence_plan(spec.req, facts)?;
    let req = spec.req;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let elem_bytes = spec.io_dtype.element_bytes();
    let threads = plan.threads_per_block;
    let dk = req.key_dim;
    let dv = req.value_dim;
    let heads = req.num_heads;
    let vec4 = dv.is_multiple_of(4);
    let q_off: u32 = 128;
    let k_off: u32 = q_off + dk * 4;
    let g_off: u32 = k_off + dk * 4;
    let ex2 = if req.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };

    let kernel_name = format!(
        "rime_rec_{}_{}_{}_{}_h{}_dk{}_dv{}{}{}{}{}{}_{}",
        if is_pool { "step_pool" } else { "step" },
        spec.io_dtype.tag(),
        if req.delta_rule { "delta" } else { "lin" },
        decay_tag(req.decay),
        heads,
        dk,
        dv,
        if !is_pool && req.has_state_in { "_sin" } else { "" },
        if !is_pool && req.has_state_out { "_sout" } else { "" },
        if req.has_skip { "_skip" } else { "" },
        if req.accurate { "_acc" } else { "" },
        if req.uses_pdl { "_pdl" } else { "" },
        arch,
    );

    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let f32_mask = dtype_bit(BufferDType::F32);
    let s32_mask = dtype_bit(BufferDType::S32);
    let d_any = DimConstraint::AnyPos;
    let eq_b = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let eq_h = DimConstraint::EqArgDim { arg: 0, dim: 1 };
    let eq_dk = DimConstraint::EqArgDim { arg: 0, dim: 2 };
    let eq_dv = DimConstraint::EqArgDim { arg: 2, dim: 2 };

    let mut params = vec![
        PtxParam { name: "p_q".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_k".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_v".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
    ];
    let mut arg_specs = vec![
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [d_any, DimConstraint::Fixed(heads), DimConstraint::Fixed(dk), d_any], same_dtype_as_arg: None },
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [eq_b, eq_h, eq_dk, d_any], same_dtype_as_arg: Some(0) },
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [eq_b, eq_h, DimConstraint::Fixed(dv), d_any], same_dtype_as_arg: Some(0) },
    ];
    let mut param_roles = vec![
        FormalParamRole::DeviceArg(0),
        FormalParamRole::DeviceArg(1),
        FormalParamRole::DeviceArg(2),
    ];
    let mut scalar_rules = vec![ScalarParamRule::Any; 3];

    let mut state_in_arg_idx: Option<u8> = None;
    if is_pool {
        let pool_idx = arg_specs.len() as u8;
        state_in_arg_idx = Some(pool_idx);
        params.push(PtxParam { name: "p_state_in".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(pool_idx));
        arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(4), dims: [d_any, eq_h, eq_dk, eq_dv], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);

        let src_idx = arg_specs.len() as u8;
        params.push(PtxParam { name: "p_src_slots".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(src_idx));
        arg_specs.push(FormalBufferSpec { dtype_mask: s32_mask, rank: Some(1), dims: [eq_b, d_any, d_any, d_any], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);

        let dst_idx = arg_specs.len() as u8;
        params.push(PtxParam { name: "p_dst_slots".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(dst_idx));
        arg_specs.push(FormalBufferSpec { dtype_mask: s32_mask, rank: Some(1), dims: [eq_b, d_any, d_any, d_any], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    } else if req.has_state_in {
        let idx = arg_specs.len() as u8;
        state_in_arg_idx = Some(idx);
        params.push(PtxParam { name: "p_state_in".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(idx));
        arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(4), dims: [eq_b, eq_h, eq_dk, eq_dv], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    }

    match req.decay {
        DecayKind::None => {}
        DecayKind::PerHead => {
            params.push(PtxParam { name: "p_g".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
            arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_b, eq_h, d_any, d_any], same_dtype_as_arg: None });
            scalar_rules.push(ScalarParamRule::Any);
        }
        DecayKind::PerKeyDim => {
            params.push(PtxParam { name: "p_g".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
            arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(3), dims: [eq_b, eq_h, eq_dk, d_any], same_dtype_as_arg: None });
            scalar_rules.push(ScalarParamRule::Any);
        }
    }
    if req.delta_rule {
        params.push(PtxParam { name: "p_beta".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_b, eq_h, d_any, d_any], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    }
    if req.has_skip {
        params.push(PtxParam { name: "p_skip".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(1), dims: [eq_h, d_any, d_any, d_any], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    }

    let mut ret_specs = vec![FormalBufferSpec {
        dtype_mask: io_mask,
        rank: Some(3),
        dims: [eq_b, eq_h, eq_dv, d_any],
        same_dtype_as_arg: Some(0),
    }];
    params.push(PtxParam { name: "p_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    param_roles.push(FormalParamRole::DeviceRet(0));
    scalar_rules.push(ScalarParamRule::Any);

    let mut allowed_aliases = Vec::new();
    if is_pool {
        let pool_idx = state_in_arg_idx.unwrap_or(3);
        let eq_slots = DimConstraint::EqArgDim { arg: pool_idx, dim: 0 };
        params.push(PtxParam { name: "p_state_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(1));
        ret_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(4), dims: [eq_slots, eq_h, eq_dk, eq_dv], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
        // `p_state_in` and `p_state_out` are strictly disjoint (`allowed_aliases` empty):
        // the kernel copies untouched slots out-of-place and reads every batch row from the
        // immutable `p_state_in` snapshot, so conflicting fork/swap slot maps (`src=[0,0],dst=[0,1]`
        // or `src=[0,1],dst=[1,0]`) are unconditionally race-free even across buffer replays.
    } else if req.has_state_out {
        params.push(PtxParam { name: "p_state_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(1));
        ret_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(4), dims: [eq_b, eq_h, eq_dk, eq_dv], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
        if let Some(arg_index) = state_in_arg_idx {
            allowed_aliases.push(AliasRule { arg_index, ret_index: 1, required: false });
        }
    }

    params.push(PtxParam { name: "p_batch".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    param_roles.push(FormalParamRole::ScalarU32);
    scalar_rules.push(ScalarParamRule::EqArgDim { arg: 0, dim: 0 });
    if is_pool {
        let pool_idx = state_in_arg_idx.unwrap_or(3);
        params.push(PtxParam { name: "p_num_slots".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
        param_roles.push(FormalParamRole::ScalarU32);
        scalar_rules.push(ScalarParamRule::EqArgDim { arg: pool_idx, dim: 0 });
    }

    let mut formal_abi = FormalKernelAbi {
        param_roles,
        scalar_rules,
        arg_specs,
        ret_specs,
        allowed_aliases,
        required_block: [threads, 1, 1],
        required_cluster: [1, 1, 1],
        grid_rules: [
            if is_pool {
                GridDimRule::EqArgDim { arg: 0, dim: 1 }
            } else {
                GridDimRule::CeilDivArgDim { arg: 0, dim: 0, div: 1, mul: req.num_heads }
            },
            GridDimRule::Fixed(1),
            GridDimRule::Fixed(1),
        ],
        smem_bytes: plan.smem_bytes,
        subbyte_fp4: false,
        tma_expectations: Vec::new(),
        ptx_blake3: [0u8; 32],
    };

    let mut body = Vec::with_capacity(320);
    body.push("// Stage 4 fused single-step recurrent decode (GDN/KDA/SSD/GLA, LDG.E.128, optional state-pool fork/checkpoint)".into());
    if req.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.push("ld.param.u64 %rd_q, [p_q];".into());
    body.push("cvta.to.global.u64 %rd_q, %rd_q;".into());
    body.push("ld.param.u64 %rd_k, [p_k];".into());
    body.push("cvta.to.global.u64 %rd_k, %rd_k;".into());
    body.push("ld.param.u64 %rd_v, [p_v];".into());
    body.push("cvta.to.global.u64 %rd_v, %rd_v;".into());
    if is_pool || req.has_state_in {
        body.push("ld.param.u64 %rd_sin, [p_state_in];".into());
        body.push("cvta.to.global.u64 %rd_sin, %rd_sin;".into());
    }
    if is_pool {
        body.push("ld.param.u64 %rd_src_slots, [p_src_slots];".into());
        body.push("cvta.to.global.u64 %rd_src_slots, %rd_src_slots;".into());
        body.push("ld.param.u64 %rd_dst_slots, [p_dst_slots];".into());
        body.push("cvta.to.global.u64 %rd_dst_slots, %rd_dst_slots;".into());
    }
    if !matches!(req.decay, DecayKind::None) {
        body.push("ld.param.u64 %rd_g, [p_g];".into());
        body.push("cvta.to.global.u64 %rd_g, %rd_g;".into());
    }
    if req.delta_rule {
        body.push("ld.param.u64 %rd_beta, [p_beta];".into());
        body.push("cvta.to.global.u64 %rd_beta, %rd_beta;".into());
    }
    if req.has_skip {
        body.push("ld.param.u64 %rd_skip, [p_skip];".into());
        body.push("cvta.to.global.u64 %rd_skip, %rd_skip;".into());
    }
    body.push("ld.param.u64 %rd_out, [p_out];".into());
    body.push("cvta.to.global.u64 %rd_out, %rd_out;".into());
    if is_pool || req.has_state_out {
        body.push("ld.param.u64 %rd_sout, [p_state_out];".into());
        body.push("cvta.to.global.u64 %rd_sout, %rd_sout;".into());
    }
    let state_bytes_per_head = dk * dv * 4;
    if is_pool {
        body.push("ld.param.u32 %r_B, [p_batch];".into());
        body.push("ld.param.u32 %r_nslots, [p_num_slots];".into());
        body.push("mov.u32 %r_tid, %tid.x;".into());
        body.push("mov.u32 %r_h, %ctaid.x;".into());
        body.push(format!("setp.ge.u32 %p_oob, %r_h, {heads};"));
        body.push("@%p_oob bra L_EXIT;".into());
        body.push("mov.u64 %rd_smem, smem_rst;".into());
        body.push("cvt.u32.u64 %r_smem_base, %rd_smem;".into());
        body.push(format!("add.u32 %r_q_base, %r_smem_base, {q_off};"));
        body.push(format!("add.u32 %r_k_base, %r_smem_base, {k_off};"));
        if matches!(req.decay, DecayKind::PerKeyDim) {
            body.push(format!("add.u32 %r_g_base, %r_smem_base, {g_off};"));
        }

        // Phase 1: copy every untouched pool slot `s` out-of-place (`p_state_in[s, h] -> p_state_out[s, h]`)
        // so non-destination parent/checkpoint slots are preserved verbatim in disjoint storage.
        body.push("mov.u32 %r_slot, 0;".into());
        body.push("L_POOL_CP_SLOT:".into());
        body.push("setp.ge.u32 %p_sdone, %r_slot, %r_nslots;".into());
        body.push("@%p_sdone bra L_POOL_CP_DONE;".into());
        body.push("setp.ne.u32 %p_written, %r_slot, %r_slot;".into());
        body.push("mov.u32 %r_cb, 0;".into());
        body.push("L_POOL_CHK_WR:".into());
        body.push("setp.ge.u32 %p_chk, %r_cb, %r_B;".into());
        body.push("@%p_chk bra L_POOL_CHK_WR_DONE;".into());
        body.push("mul.wide.u32 %rd_off, %r_cb, 4;".into());
        body.push("add.u64 %rd_ptr, %rd_dst_slots, %rd_off;".into());
        body.push("ld.global.s32 %s_chk, [%rd_ptr];".into());
        body.push("setp.ge.s32 %p_dge0, %s_chk, 0;".into());
        body.push("cvt.u32.s32 %r_dst_u, %s_chk;".into());
        body.push("setp.eq.u32 %p_eqs, %r_dst_u, %r_slot;".into());
        body.push("and.pred %p_eqs, %p_eqs, %p_dge0;".into());
        body.push("or.pred %p_written, %p_written, %p_eqs;".into());
        body.push("add.u32 %r_cb, %r_cb, 1;".into());
        body.push("bra L_POOL_CHK_WR;".into());
        body.push("L_POOL_CHK_WR_DONE:".into());
        body.push("@%p_written bra L_POOL_CP_NEXT;".into());
        body.push(format!("mad.lo.u32 %r_sh_cp, %r_slot, {heads}, %r_h;"));
        body.push(format!("mul.wide.u32 %rd_s_off, %r_sh_cp, {state_bytes_per_head};"));
        body.push("add.u64 %rd_cp_in, %rd_sin, %rd_s_off;".into());
        body.push("add.u64 %rd_cp_out, %rd_sout, %rd_s_off;".into());
        let total_state_elems = dk * dv;
        if vec4 {
            body.push("shl.b32 %r_cp, %r_tid, 2;".into());
            body.push("L_POOL_CP_EL:".into());
            body.push(format!("setp.ge.u32 %p_cdone, %r_cp, {total_state_elems};"));
            body.push("@%p_cdone bra L_POOL_CP_NEXT;".into());
            body.push("mul.wide.u32 %rd_off, %r_cp, 4;".into());
            body.push("add.u64 %rd_ptr, %rd_cp_in, %rd_off;".into());
            body.push("ld.global.v4.f32 {%f_h0, %f_h1, %f_h2, %f_h3}, [%rd_ptr];".into());
            body.push("add.u64 %rd_ptr, %rd_cp_out, %rd_off;".into());
            body.push("st.global.v4.f32 [%rd_ptr], {%f_h0, %f_h1, %f_h2, %f_h3};".into());
            body.push(format!("add.u32 %r_cp, %r_cp, {};", threads * 4));
            body.push("bra L_POOL_CP_EL;".into());
        } else {
            body.push("mov.u32 %r_cp, %r_tid;".into());
            body.push("L_POOL_CP_EL:".into());
            body.push(format!("setp.ge.u32 %p_cdone, %r_cp, {total_state_elems};"));
            body.push("@%p_cdone bra L_POOL_CP_NEXT;".into());
            body.push("mul.wide.u32 %rd_off, %r_cp, 4;".into());
            body.push("add.u64 %rd_ptr, %rd_cp_in, %rd_off;".into());
            body.push("ld.global.f32 %f_h, [%rd_ptr];".into());
            body.push("add.u64 %rd_ptr, %rd_cp_out, %rd_off;".into());
            body.push("st.global.f32 [%rd_ptr], %f_h;".into());
            body.push(format!("add.u32 %r_cp, %r_cp, {threads};"));
            body.push("bra L_POOL_CP_EL;".into());
        }
        body.push("L_POOL_CP_NEXT:".into());
        body.push("add.u32 %r_slot, %r_slot, 1;".into());
        body.push("bra L_POOL_CP_SLOT;".into());
        body.push("L_POOL_CP_DONE:".into());
        body.push("bar.sync 0;".into());

        // Phase 2: snapshot-safe batched update across `b = 0..B` reading strictly from read-only
        // `p_state_in` and writing sequentially per head to disjoint `p_state_out`.
        body.push("mov.u32 %r_b, 0;".into());
        body.push("L_BATCH_LOOP:".into());
        body.push("setp.ge.u32 %p_bdone, %r_b, %r_B;".into());
        body.push("@%p_bdone bra L_EXIT;".into());
        body.push(format!("mad.lo.u32 %r_bh, %r_b, {heads}, %r_h;"));
    } else {
        body.push("ld.param.u32 %r_BH, [p_batch];".into());
        body.push(format!("mul.lo.u32 %r_BH, %r_BH, {heads};"));
        body.push("mov.u32 %r_tid, %tid.x;".into());
        body.push("mov.u32 %r_bh, %ctaid.x;".into());
        body.push("setp.ge.u32 %p_oob, %r_bh, %r_BH;".into());
        body.push("@%p_oob bra L_EXIT;".into());
        body.push(format!("rem.u32 %r_h, %r_bh, {heads};"));
        body.push(format!("div.u32 %r_b, %r_bh, {heads};"));

        body.push("mov.u64 %rd_smem, smem_rst;".into());
        body.push("cvt.u32.u64 %r_smem_base, %rd_smem;".into());
        body.push(format!("add.u32 %r_q_base, %r_smem_base, {q_off};"));
        body.push(format!("add.u32 %r_k_base, %r_smem_base, {k_off};"));
        if matches!(req.decay, DecayKind::PerKeyDim) {
            body.push(format!("add.u32 %r_g_base, %r_smem_base, {g_off};"));
        }
    }

    // Stage Q[bh, 0..dk], K[bh, 0..dk], and decay factors exp2(g[0..dk]) into SMEM.
    body.push(format!("mul.wide.u32 %rd_qk_off, %r_bh, {};", dk * elem_bytes));
    body.push("add.u64 %rd_qrow, %rd_q, %rd_qk_off;".into());
    body.push("add.u64 %rd_krow, %rd_k, %rd_qk_off;".into());
    body.push("mov.f32 %f_g_head, 0f3f800000;".into());
    if matches!(req.decay, DecayKind::PerHead) {
        body.push("mul.wide.u32 %rd_off, %r_bh, 4;".into());
        body.push("add.u64 %rd_ptr, %rd_g, %rd_off;".into());
        body.push("ld.global.f32 %f_tmp, [%rd_ptr];".into());
        body.push(format!("{ex2} %f_g_head, %f_tmp;"));
    }
    if matches!(req.decay, DecayKind::PerKeyDim) {
        body.push(format!("mul.wide.u32 %rd_grow, %r_bh, {};", dk * 4));
        body.push("add.u64 %rd_grow, %rd_g, %rd_grow;".into());
    }
    body.push("mov.f32 %f_beta, 0f3f800000;".into());
    if req.delta_rule {
        body.push("mul.wide.u32 %rd_off, %r_bh, 4;".into());
        body.push("add.u64 %rd_ptr, %rd_beta, %rd_off;".into());
        body.push("ld.global.f32 %f_beta, [%rd_ptr];".into());
    }
    body.push("mov.f32 %f_skip, 0f00000000;".into());
    if req.has_skip {
        body.push("mul.wide.u32 %rd_off, %r_h, 4;".into());
        body.push("add.u64 %rd_ptr, %rd_skip, %rd_off;".into());
        body.push("ld.global.f32 %f_skip, [%rd_ptr];".into());
    }

    body.push("mov.u32 %r_i, %r_tid;".into());
    body.push("L_STAGE_QK:".into());
    body.push(format!("setp.ge.u32 %p_done, %r_i, {dk};"));
    body.push("@%p_done bra L_STAGE_QKE;".into());
    body.push(format!("mul.wide.u32 %rd_off, %r_i, {elem_bytes};"));
    body.push("add.u64 %rd_ptr, %rd_qrow, %rd_off;".into());
    emit_scalar_load_to_f32(&mut body, "%f_qv", "%rd_ptr", spec.io_dtype);
    body.push("add.u64 %rd_ptr, %rd_krow, %rd_off;".into());
    emit_scalar_load_to_f32(&mut body, "%f_kv", "%rd_ptr", spec.io_dtype);
    body.push("shl.b32 %r_soff, %r_i, 2;".into());
    body.push("add.u32 %r_saddr, %r_q_base, %r_soff;".into());
    body.push("st.shared.f32 [%r_saddr], %f_qv;".into());
    body.push("add.u32 %r_saddr, %r_k_base, %r_soff;".into());
    body.push("st.shared.f32 [%r_saddr], %f_kv;".into());
    if matches!(req.decay, DecayKind::PerKeyDim) {
        body.push("mul.wide.u32 %rd_off, %r_i, 4;".into());
        body.push("add.u64 %rd_ptr, %rd_grow, %rd_off;".into());
        body.push("ld.global.f32 %f_tmp, [%rd_ptr];".into());
        body.push(format!("{ex2} %f_tmp, %f_tmp;"));
        body.push("add.u32 %r_saddr, %r_g_base, %r_soff;".into());
        body.push("st.shared.f32 [%r_saddr], %f_tmp;".into());
    }
    body.push(format!("add.u32 %r_i, %r_i, {threads};"));
    body.push("bra L_STAGE_QK;".into());
    body.push("L_STAGE_QKE:".into());
    body.push("bar.sync 0;".into());

    // Resolve state-in / state-out pointers (direct `[b, h]` or slot-indirected `[slot, h]`).
    if is_pool {
        body.push("mul.wide.u32 %rd_off, %r_b, 4;".into());
        body.push("add.u64 %rd_ptr, %rd_src_slots, %rd_off;".into());
        body.push("ld.global.s32 %s_src, [%rd_ptr];".into());
        body.push("setp.ge.s32 %p_sge0, %s_src, 0;".into());
        body.push("cvt.u32.s32 %r_src_u, %s_src;".into());
        body.push("setp.lt.u32 %p_slt, %r_src_u, %r_nslots;".into());
        body.push("and.pred %p_has_src, %p_sge0, %p_slt;".into());
        body.push("selp.u32 %r_src_u, %r_src_u, 0, %p_has_src;".into());
        body.push(format!("mad.lo.u32 %r_sh, %r_src_u, {heads}, %r_h;"));
        body.push(format!("mul.wide.u32 %rd_s_off, %r_sh, {state_bytes_per_head};"));
        body.push("add.u64 %rd_sin_h, %rd_sin, %rd_s_off;".into());

        body.push("add.u64 %rd_ptr, %rd_dst_slots, %rd_off;".into());
        body.push("ld.global.s32 %s_dst, [%rd_ptr];".into());
        body.push("setp.ge.s32 %p_dge0, %s_dst, 0;".into());
        body.push("cvt.u32.s32 %r_dst_u, %s_dst;".into());
        body.push("setp.lt.u32 %p_dlt, %r_dst_u, %r_nslots;".into());
        body.push("and.pred %p_has_dst, %p_dge0, %p_dlt;".into());
        body.push("selp.u32 %r_dst_u, %r_dst_u, 0, %p_has_dst;".into());
        body.push(format!("mad.lo.u32 %r_dh, %r_dst_u, {heads}, %r_h;"));
        body.push(format!("mul.wide.u32 %rd_s_off, %r_dh, {state_bytes_per_head};"));
        body.push("add.u64 %rd_sout_h, %rd_sout, %rd_s_off;".into());
    } else if req.has_state_in || req.has_state_out {
        body.push(format!("mul.wide.u32 %rd_s_off, %r_bh, {state_bytes_per_head};"));
        if req.has_state_in {
            body.push("add.u64 %rd_sin_h, %rd_sin, %rd_s_off;".into());
        }
        if req.has_state_out {
            body.push("add.u64 %rd_sout_h, %rd_sout, %rd_s_off;".into());
        }
    }
    body.push(format!("mul.wide.u32 %rd_v_off, %r_bh, {};", dv * elem_bytes));
    body.push("add.u64 %rd_vrow, %rd_v, %rd_v_off;".into());
    body.push("add.u64 %rd_orow, %rd_out, %rd_v_off;".into());

    let col_done_lbl = if is_pool { "L_BATCH_NEXT" } else { "L_EXIT" };
    if vec4 {
        // Coalesced `LDG.E.128` 4-column FP32 state path (`dv % 4 == 0`).
        body.push("shl.b32 %r_j, %r_tid, 2;".into());
        body.push("L_COL:".into());
        body.push(format!("setp.ge.u32 %p_done, %r_j, {dv};"));
        body.push(format!("@%p_done bra {col_done_lbl};"));
        for lane in 0..4u32 {
            body.push(format!("add.u32 %r_jc, %r_j, {lane};"));
            body.push(format!("mul.wide.u32 %rd_off, %r_jc, {elem_bytes};"));
            body.push("add.u64 %rd_ptr, %rd_vrow, %rd_off;".into());
            emit_scalar_load_to_f32(&mut body, &format!("%f_v{lane}"), "%rd_ptr", spec.io_dtype);
        }

        if req.delta_rule {
            for lane in 0..4u32 {
                body.push(format!("mov.f32 %f_vh{lane}, 0f00000000;"));
            }
            if is_pool || req.has_state_in {
                if is_pool {
                    body.push("@!%p_has_src bra L_P1E;".into());
                }
                body.push("mov.u32 %r_i, 0;".into());
                body.push("L_P1:".into());
                body.push(".pragma \"nounroll\";".into());
                body.push(format!("setp.ge.u32 %p_idone, %r_i, {dk};"));
                body.push("@%p_idone bra L_P1E;".into());
                body.push(format!("mad.lo.u32 %r_idx, %r_i, {dv}, %r_j;"));
                body.push("mul.wide.u32 %rd_off, %r_idx, 4;".into());
                body.push("add.u64 %rd_ptr, %rd_sin_h, %rd_off;".into());
                body.push("ld.global.v4.f32 {%f_h0, %f_h1, %f_h2, %f_h3}, [%rd_ptr];".into());
                body.push("shl.b32 %r_soff, %r_i, 2;".into());
                if matches!(req.decay, DecayKind::PerKeyDim) {
                    body.push("add.u32 %r_saddr, %r_g_base, %r_soff;".into());
                    body.push("ld.shared.f32 %f_dec, [%r_saddr];".into());
                    for lane in 0..4u32 {
                        body.push(format!("mul.f32 %f_h{lane}, %f_h{lane}, %f_dec;"));
                    }
                } else if matches!(req.decay, DecayKind::PerHead) {
                    for lane in 0..4u32 {
                        body.push(format!("mul.f32 %f_h{lane}, %f_h{lane}, %f_g_head;"));
                    }
                }
                body.push("add.u32 %r_saddr, %r_k_base, %r_soff;".into());
                body.push("ld.shared.f32 %f_kv, [%r_saddr];".into());
                for lane in 0..4u32 {
                    body.push(format!("fma.rn.f32 %f_vh{lane}, %f_kv, %f_h{lane}, %f_vh{lane};"));
                }
                body.push("add.u32 %r_i, %r_i, 1;".into());
                body.push("bra L_P1;".into());
                body.push("L_P1E:".into());
            }
            for lane in 0..4u32 {
                body.push(format!("sub.f32 %f_dv{lane}, %f_v{lane}, %f_vh{lane};"));
                body.push(format!("mul.f32 %f_dv{lane}, %f_dv{lane}, %f_beta;"));
            }
        } else {
            for lane in 0..4u32 {
                body.push(format!("mov.f32 %f_dv{lane}, %f_v{lane};"));
            }
        }

        for lane in 0..4u32 {
            body.push(format!("mov.f32 %f_y{lane}, 0f00000000;"));
        }
        body.push("mov.u32 %r_i, 0;".into());
        body.push("L_P2:".into());
        body.push(".pragma \"nounroll\";".into());
        body.push(format!("setp.ge.u32 %p_idone, %r_i, {dk};"));
        body.push("@%p_idone bra L_P2E;".into());
        body.push("shl.b32 %r_soff, %r_i, 2;".into());
        if is_pool || req.has_state_in || req.has_state_out {
            body.push(format!("mad.lo.u32 %r_idx, %r_i, {dv}, %r_j;"));
            body.push("mul.wide.u32 %rd_off, %r_idx, 4;".into());
        }
        body.push("add.u32 %r_saddr, %r_k_base, %r_soff;".into());
        body.push("ld.shared.f32 %f_kv, [%r_saddr];".into());
        if is_pool {
            for lane in 0..4u32 {
                body.push(format!("mov.f32 %f_h{lane}, 0f00000000;"));
            }
            body.push("@!%p_has_src bra L_P2_LD_DONE;".into());
            body.push("add.u64 %rd_ptr, %rd_sin_h, %rd_off;".into());
            body.push("ld.global.v4.f32 {%f_h0, %f_h1, %f_h2, %f_h3}, [%rd_ptr];".into());
            if matches!(req.decay, DecayKind::PerKeyDim) {
                body.push("add.u32 %r_saddr, %r_g_base, %r_soff;".into());
                body.push("ld.shared.f32 %f_dec, [%r_saddr];".into());
                for lane in 0..4u32 {
                    body.push(format!("mul.f32 %f_h{lane}, %f_h{lane}, %f_dec;"));
                }
            } else if matches!(req.decay, DecayKind::PerHead) {
                for lane in 0..4u32 {
                    body.push(format!("mul.f32 %f_h{lane}, %f_h{lane}, %f_g_head;"));
                }
            }
            body.push("L_P2_LD_DONE:".into());
            for lane in 0..4u32 {
                body.push(format!("fma.rn.f32 %f_h{lane}, %f_kv, %f_dv{lane}, %f_h{lane};"));
            }
        } else if req.has_state_in {
            body.push("add.u64 %rd_ptr, %rd_sin_h, %rd_off;".into());
            body.push("ld.global.v4.f32 {%f_h0, %f_h1, %f_h2, %f_h3}, [%rd_ptr];".into());
            if matches!(req.decay, DecayKind::PerKeyDim) {
                body.push("add.u32 %r_saddr, %r_g_base, %r_soff;".into());
                body.push("ld.shared.f32 %f_dec, [%r_saddr];".into());
                for lane in 0..4u32 {
                    body.push(format!("mul.f32 %f_h{lane}, %f_h{lane}, %f_dec;"));
                }
            } else if matches!(req.decay, DecayKind::PerHead) {
                for lane in 0..4u32 {
                    body.push(format!("mul.f32 %f_h{lane}, %f_h{lane}, %f_g_head;"));
                }
            }
            for lane in 0..4u32 {
                body.push(format!("fma.rn.f32 %f_h{lane}, %f_kv, %f_dv{lane}, %f_h{lane};"));
            }
        } else {
            for lane in 0..4u32 {
                body.push(format!("mul.f32 %f_h{lane}, %f_kv, %f_dv{lane};"));
            }
        }
        if is_pool {
            body.push("@!%p_has_dst bra L_P2_ST_DONE;".into());
            body.push("add.u64 %rd_ptr, %rd_sout_h, %rd_off;".into());
            body.push("st.global.v4.f32 [%rd_ptr], {%f_h0, %f_h1, %f_h2, %f_h3};".into());
            body.push("L_P2_ST_DONE:".into());
        } else if req.has_state_out {
            body.push("add.u64 %rd_ptr, %rd_sout_h, %rd_off;".into());
            body.push("st.global.v4.f32 [%rd_ptr], {%f_h0, %f_h1, %f_h2, %f_h3};".into());
        }
        body.push("add.u32 %r_saddr, %r_q_base, %r_soff;".into());
        body.push("ld.shared.f32 %f_qv, [%r_saddr];".into());
        for lane in 0..4u32 {
            body.push(format!("fma.rn.f32 %f_y{lane}, %f_qv, %f_h{lane}, %f_y{lane};"));
        }
        body.push("add.u32 %r_i, %r_i, 1;".into());
        body.push("bra L_P2;".into());
        body.push("L_P2E:".into());

        for lane in 0..4u32 {
            if req.has_skip {
                body.push(format!("fma.rn.f32 %f_y{lane}, %f_skip, %f_v{lane}, %f_y{lane};"));
            }
            body.push(format!("add.u32 %r_jc, %r_j, {lane};"));
            body.push(format!("mul.wide.u32 %rd_off, %r_jc, {elem_bytes};"));
            body.push("add.u64 %rd_ptr, %rd_orow, %rd_off;".into());
            emit_scalar_store_from_f32(&mut body, "%rd_ptr", &format!("%f_y{lane}"), spec.io_dtype);
        }
        body.push(format!("add.u32 %r_j, %r_j, {};", threads * 4));
        body.push("bra L_COL;".into());
    } else {
        // Scalar fallback for non-multiple-of-4 `dv`.
        body.push("mov.u32 %r_j, %r_tid;".into());
        body.push("L_COL:".into());
        body.push(format!("setp.ge.u32 %p_done, %r_j, {dv};"));
        body.push(format!("@%p_done bra {col_done_lbl};"));
        body.push(format!("mul.wide.u32 %rd_off, %r_j, {elem_bytes};"));
        body.push("add.u64 %rd_ptr, %rd_vrow, %rd_off;".into());
        emit_scalar_load_to_f32(&mut body, "%f_v", "%rd_ptr", spec.io_dtype);

        if req.delta_rule {
            body.push("mov.f32 %f_vhat, 0f00000000;".into());
            if is_pool || req.has_state_in {
                if is_pool {
                    body.push("@!%p_has_src bra L_P1E;".into());
                }
                body.push("mov.u32 %r_i, 0;".into());
                body.push("L_P1:".into());
                body.push(".pragma \"nounroll\";".into());
                body.push(format!("setp.ge.u32 %p_idone, %r_i, {dk};"));
                body.push("@%p_idone bra L_P1E;".into());
                body.push(format!("mad.lo.u32 %r_idx, %r_i, {dv}, %r_j;"));
                body.push("mul.wide.u32 %rd_off, %r_idx, 4;".into());
                body.push("add.u64 %rd_ptr, %rd_sin_h, %rd_off;".into());
                body.push("ld.global.f32 %f_h, [%rd_ptr];".into());
                body.push("shl.b32 %r_soff, %r_i, 2;".into());
                if matches!(req.decay, DecayKind::PerKeyDim) {
                    body.push("add.u32 %r_saddr, %r_g_base, %r_soff;".into());
                    body.push("ld.shared.f32 %f_dec, [%r_saddr];".into());
                    body.push("mul.f32 %f_h, %f_h, %f_dec;".into());
                } else if matches!(req.decay, DecayKind::PerHead) {
                    body.push("mul.f32 %f_h, %f_h, %f_g_head;".into());
                }
                body.push("add.u32 %r_saddr, %r_k_base, %r_soff;".into());
                body.push("ld.shared.f32 %f_kv, [%r_saddr];".into());
                body.push("fma.rn.f32 %f_vhat, %f_kv, %f_h, %f_vhat;".into());
                body.push("add.u32 %r_i, %r_i, 1;".into());
                body.push("bra L_P1;".into());
                body.push("L_P1E:".into());
            }
            body.push("sub.f32 %f_dv, %f_v, %f_vhat;".into());
            body.push("mul.f32 %f_dv, %f_dv, %f_beta;".into());
        } else {
            body.push("mov.f32 %f_dv, %f_v;".into());
        }

        body.push("mov.f32 %f_y, 0f00000000;".into());
        body.push("mov.u32 %r_i, 0;".into());
        body.push("L_P2:".into());
        body.push(".pragma \"nounroll\";".into());
        body.push(format!("setp.ge.u32 %p_idone, %r_i, {dk};"));
        body.push("@%p_idone bra L_P2E;".into());
        body.push("shl.b32 %r_soff, %r_i, 2;".into());
        if is_pool || req.has_state_in || req.has_state_out {
            body.push(format!("mad.lo.u32 %r_idx, %r_i, {dv}, %r_j;"));
            body.push("mul.wide.u32 %rd_off, %r_idx, 4;".into());
        }
        body.push("add.u32 %r_saddr, %r_k_base, %r_soff;".into());
        body.push("ld.shared.f32 %f_kv, [%r_saddr];".into());
        if is_pool {
            body.push("mov.f32 %f_h, 0f00000000;".into());
            body.push("@!%p_has_src bra L_P2_LD_DONE;".into());
            body.push("add.u64 %rd_ptr, %rd_sin_h, %rd_off;".into());
            body.push("ld.global.f32 %f_h, [%rd_ptr];".into());
            if matches!(req.decay, DecayKind::PerKeyDim) {
                body.push("add.u32 %r_saddr, %r_g_base, %r_soff;".into());
                body.push("ld.shared.f32 %f_dec, [%r_saddr];".into());
                body.push("mul.f32 %f_h, %f_h, %f_dec;".into());
            } else if matches!(req.decay, DecayKind::PerHead) {
                body.push("mul.f32 %f_h, %f_h, %f_g_head;".into());
            }
            body.push("L_P2_LD_DONE:".into());
            body.push("fma.rn.f32 %f_h, %f_kv, %f_dv, %f_h;".into());
        } else if req.has_state_in {
            body.push("add.u64 %rd_ptr, %rd_sin_h, %rd_off;".into());
            body.push("ld.global.f32 %f_h, [%rd_ptr];".into());
            if matches!(req.decay, DecayKind::PerKeyDim) {
                body.push("add.u32 %r_saddr, %r_g_base, %r_soff;".into());
                body.push("ld.shared.f32 %f_dec, [%r_saddr];".into());
                body.push("mul.f32 %f_h, %f_h, %f_dec;".into());
            } else if matches!(req.decay, DecayKind::PerHead) {
                body.push("mul.f32 %f_h, %f_h, %f_g_head;".into());
            }
            body.push("fma.rn.f32 %f_h, %f_kv, %f_dv, %f_h;".into());
        } else {
            body.push("mul.f32 %f_h, %f_kv, %f_dv;".into());
        }
        if is_pool {
            body.push("@!%p_has_dst bra L_P2_ST_DONE;".into());
            body.push("add.u64 %rd_ptr, %rd_sout_h, %rd_off;".into());
            body.push("st.global.f32 [%rd_ptr], %f_h;".into());
            body.push("L_P2_ST_DONE:".into());
        } else if req.has_state_out {
            body.push("add.u64 %rd_ptr, %rd_sout_h, %rd_off;".into());
            body.push("st.global.f32 [%rd_ptr], %f_h;".into());
        }
        body.push("add.u32 %r_saddr, %r_q_base, %r_soff;".into());
        body.push("ld.shared.f32 %f_qv, [%r_saddr];".into());
        body.push("fma.rn.f32 %f_y, %f_qv, %f_h, %f_y;".into());
        body.push("add.u32 %r_i, %r_i, 1;".into());
        body.push("bra L_P2;".into());
        body.push("L_P2E:".into());

        if req.has_skip {
            body.push("fma.rn.f32 %f_y, %f_skip, %f_v, %f_y;".into());
        }
        body.push(format!("mul.wide.u32 %rd_off, %r_j, {elem_bytes};"));
        body.push("add.u64 %rd_ptr, %rd_orow, %rd_off;".into());
        emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_y", spec.io_dtype);
        body.push(format!("add.u32 %r_j, %r_j, {threads};"));
        body.push("bra L_COL;".into());
    }
    if is_pool {
        body.push("L_BATCH_NEXT:".into());
        body.push("bar.sync 0;".into());
        body.push("add.u32 %r_b, %r_b, 1;".into());
        body.push("bra L_BATCH_LOOP;".into());
    }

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
                "%p_oob", "%p_done", "%p_idone", "%p_sge0", "%p_slt", "%p_has_src", "%p_dge0",
                "%p_dlt", "%p_has_dst", "%p_sdone", "%p_written", "%p_chk", "%p_eqs", "%p_cdone",
                "%p_bdone",
            ],
        ),
        PtxRegDecl::named(PtxType::B16, &["%h0"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::S32, &["%s_src", "%s_dst", "%s_chk"]),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_BH", "%r_B", "%r_nslots", "%r_tid", "%r_bh", "%r_h", "%r_b", "%r_slot",
                "%r_cb", "%r_cp", "%r_sh_cp", "%r_src_u", "%r_dst_u", "%r_sh", "%r_dh",
                "%r_smem_base", "%r_q_base", "%r_k_base", "%r_g_base", "%r_i", "%r_j", "%r_jc",
                "%r_soff", "%r_saddr", "%r_idx", "%r_cvt",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_q", "%rd_k", "%rd_v", "%rd_sin", "%rd_src_slots", "%rd_dst_slots", "%rd_g",
                "%rd_beta", "%rd_skip", "%rd_out", "%rd_sout", "%rd_cp_in", "%rd_cp_out",
                "%rd_smem", "%rd_qk_off",
                "%rd_qrow", "%rd_krow", "%rd_grow", "%rd_s_off", "%rd_sin_h", "%rd_sout_h",
                "%rd_v_off", "%rd_vrow", "%rd_orow", "%rd_off", "%rd_ptr",
            ],
        ),
        PtxRegDecl::named(
            PtxType::F32,
            &[
                "%f_g_head", "%f_tmp", "%f_beta", "%f_skip", "%f_qv", "%f_kv", "%f_v", "%f_v0",
                "%f_v1", "%f_v2", "%f_v3", "%f_vhat", "%f_vh0", "%f_vh1", "%f_vh2", "%f_vh3",
                "%f_h", "%f_h0", "%f_h1", "%f_h2", "%f_h3", "%f_dec", "%f_dv", "%f_dv0", "%f_dv1",
                "%f_dv2", "%f_dv3", "%f_y", "%f_y0", "%f_y1", "%f_y2", "%f_y3",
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
    let isa_plan = legalize_nvidia_request(legalize_req).map_err(RecurrencePlanError::Legalize)?;
    let kernel = PtxKernel {
        name: kernel_name,
        params,
        directives: KernelDirectives {
            reqntid: Some([threads, 1, 1]),
            maxntid: None,
            minnctapersm: Some(2),
            reqnctapercluster: None,
        },
        extern_shared_sym: Some("smem_rst".into()),
        reg_decls,
        body,
    };
    audit_kernel_ir(&kernel).map_err(|_| RecurrencePlanError::TileUnsupportedOnFamily)?;
    let module = PtxModule {
        ptx_version: isa_plan.ptx_version,
        target_sm: spec.target_sm,
        kernels: vec![kernel],
    };
    let ptx_text = module
        .emit_text()
        .map_err(|_| RecurrencePlanError::TileUnsupportedOnFamily)?;
    formal_abi.ptx_blake3 = compute_ptx_blake3(&ptx_text);
    verify_ptx_header_matches_abi(&ptx_text, &module.kernels[0].name, &formal_abi)
        .map_err(|_| RecurrencePlanError::TileUnsupportedOnFamily)?;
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

/// Emits reverse state-carry backward kernel for GDN / KDA / SSD / GLA (both linear and delta-rule):
/// Given pre-step forward states `h_states[BH, T, Dk*Dv]` (`H_{t-1}`), `dO[BH, T, Dv]`, optional
/// upstream terminal state gradient `p_dh_final[BH, Dk*Dv]` (`has_state_out=true`), optional log2
/// decay `g`, optional `beta[BH, T]` (`delta_rule=true`), and optional `skip[H]` (`has_skip=true`),
/// computes exact `dQ[BH, T, Dk]`, `dK[BH, T, Dk]`, `dV[BH, T, Dv]`, `dH0[BH, Dk*Dv]`, optional `dG`,
/// optional `d_beta[BH, T]`, and optional zero-atomic `d_skip[BH]` in reverse time across `sm_80`..`sm_120a`.
pub fn emit_recurrence_bwd_ptx(
    spec: RecurrenceStepSpec,
) -> Result<GeneratedKernel, RecurrencePlanError> {
    let facts =
        RecurrenceHardwareFacts::for_sm(spec.target_sm).map_err(RecurrencePlanError::Legalize)?;
    emit_recurrence_bwd_ptx_with_facts(spec, facts)
}

/// Emits reverse state-carry recurrence backward kernel against explicit hardware `facts`
/// (validating `facts.target_sm == spec.target_sm` so custom SMEM/SM limits are honored).
pub fn emit_recurrence_bwd_ptx_with_facts(
    spec: RecurrenceStepSpec,
    facts: RecurrenceHardwareFacts,
) -> Result<GeneratedKernel, RecurrencePlanError> {
    if !matches!(spec.req.kind, RecurrenceKernelKind::RecurrentBackward) {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    if facts.target_sm != spec.target_sm {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    if spec.io_dtype.to_mma_dtype() != spec.req.dtype {
        return Err(RecurrencePlanError::UnsupportedDTypeOnTarget);
    }
    let plan = derive_recurrence_plan(spec.req, facts)?;
    let req = spec.req;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let elem_bytes = spec.io_dtype.element_bytes();
    let threads = plan.threads_per_block;
    let warps = threads / 32;
    let dk = req.key_dim;
    let dv = req.value_dim;
    let heads = req.num_heads;
    let q_off: u32 = 128; // after 128B warp-reduce scratch
    let k_off: u32 = q_off + dk * 4;
    let g_off: u32 = k_off + dk * 4;
    let do_off: u32 = g_off + if matches!(req.decay, DecayKind::PerKeyDim) { dk * 4 } else { 0 };
    let v_off: u32 = do_off + dv * 4;
    let u_off: u32 = v_off + dv * 4;
    let smem_bytes = plan.smem_bytes;
    let ex2 = if req.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };

    let kernel_name = format!(
        "rime_rec_bwd_{}_{}_{}_h{}_dk{}_dv{}{}{}{}{}_{}",
        spec.io_dtype.tag(),
        if req.delta_rule { "delta" } else { "lin" },
        decay_tag(req.decay),
        heads,
        dk,
        dv,
        if req.has_state_out { "_dhf" } else { "" },
        if req.has_skip { "_skip" } else { "" },
        if req.accurate { "_acc" } else { "" },
        if req.uses_pdl { "_pdl" } else { "" },
        arch,
    );

    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let f32_mask = dtype_bit(BufferDType::F32);
    let d_any = DimConstraint::AnyPos;
    let eq_bh = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let eq_t = DimConstraint::EqArgDim { arg: 0, dim: 1 };
    let eq_dk = DimConstraint::EqArgDim { arg: 0, dim: 2 };
    let eq_dv = DimConstraint::EqArgDim { arg: 2, dim: 2 };
    let state_elems = dk * dv;

    let mut params = vec![
        PtxParam { name: "p_q".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_k".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_v".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_do".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_h_states".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
    ];
    let mut arg_specs = vec![
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [DimConstraint::MultipleOf(heads), d_any, DimConstraint::Fixed(dk), d_any], same_dtype_as_arg: None },
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [eq_bh, eq_t, eq_dk, d_any], same_dtype_as_arg: Some(0) },
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [eq_bh, eq_t, DimConstraint::Fixed(dv), d_any], same_dtype_as_arg: Some(0) },
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [eq_bh, eq_t, eq_dv, d_any], same_dtype_as_arg: Some(0) },
        FormalBufferSpec { dtype_mask: f32_mask, rank: Some(3), dims: [eq_bh, eq_t, DimConstraint::Fixed(state_elems), d_any], same_dtype_as_arg: None },
    ];
    let mut param_roles = vec![
        FormalParamRole::DeviceArg(0),
        FormalParamRole::DeviceArg(1),
        FormalParamRole::DeviceArg(2),
        FormalParamRole::DeviceArg(3),
        FormalParamRole::DeviceArg(4),
    ];
    let mut scalar_rules = vec![ScalarParamRule::Any; 5];

    let mut dh_final_arg_idx: Option<u8> = None;
    if req.has_state_out {
        let idx = arg_specs.len() as u8;
        dh_final_arg_idx = Some(idx);
        params.push(PtxParam { name: "p_dh_final".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(idx));
        arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_bh, DimConstraint::Fixed(state_elems), d_any, d_any], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    }

    match req.decay {
        DecayKind::None => {}
        DecayKind::PerHead => {
            params.push(PtxParam { name: "p_g".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
            arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_bh, eq_t, d_any, d_any], same_dtype_as_arg: None });
            scalar_rules.push(ScalarParamRule::Any);
        }
        DecayKind::PerKeyDim => {
            params.push(PtxParam { name: "p_g".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
            arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(3), dims: [eq_bh, eq_t, eq_dk, d_any], same_dtype_as_arg: None });
            scalar_rules.push(ScalarParamRule::Any);
        }
    }
    if req.delta_rule {
        params.push(PtxParam { name: "p_beta".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_bh, eq_t, d_any, d_any], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    }
    if req.has_skip {
        params.push(PtxParam { name: "p_skip".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(1), dims: [DimConstraint::Fixed(heads), d_any, d_any, d_any], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    }

    let mut ret_specs = vec![
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [eq_bh, eq_t, eq_dk, d_any], same_dtype_as_arg: Some(0) },
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [eq_bh, eq_t, eq_dk, d_any], same_dtype_as_arg: Some(0) },
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [eq_bh, eq_t, eq_dv, d_any], same_dtype_as_arg: Some(0) },
        FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_bh, DimConstraint::Fixed(state_elems), d_any, d_any], same_dtype_as_arg: None },
    ];
    params.extend([
        PtxParam { name: "p_dq".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_dk".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_dv".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
        PtxParam { name: "p_dh".into(), kind: PtxParamKind::Scalar(PtxType::U64) },
    ]);
    param_roles.extend([
        FormalParamRole::DeviceRet(0),
        FormalParamRole::DeviceRet(1),
        FormalParamRole::DeviceRet(2),
        FormalParamRole::DeviceRet(3),
    ]);
    scalar_rules.extend([ScalarParamRule::Any; 4]);

    match req.decay {
        DecayKind::None => {}
        DecayKind::PerHead => {
            params.push(PtxParam { name: "p_dg".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
            ret_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_bh, eq_t, d_any, d_any], same_dtype_as_arg: None });
            scalar_rules.push(ScalarParamRule::Any);
        }
        DecayKind::PerKeyDim => {
            params.push(PtxParam { name: "p_dg".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
            ret_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(3), dims: [eq_bh, eq_t, eq_dk, d_any], same_dtype_as_arg: None });
            scalar_rules.push(ScalarParamRule::Any);
        }
    }
    if req.delta_rule {
        params.push(PtxParam { name: "p_dbeta".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
        ret_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_bh, eq_t, d_any, d_any], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    }
    if req.has_skip {
        params.push(PtxParam { name: "p_dskip".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
        ret_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(1), dims: [eq_bh, d_any, d_any, d_any], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    }

    params.extend([
        PtxParam { name: "p_bh".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
        PtxParam { name: "p_seq".into(), kind: PtxParamKind::Scalar(PtxType::U32) },
    ]);
    param_roles.extend([FormalParamRole::ScalarU32, FormalParamRole::ScalarU32]);
    scalar_rules.extend([
        ScalarParamRule::EqArgDim { arg: 0, dim: 0 },
        ScalarParamRule::EqArgDim { arg: 0, dim: 1 },
    ]);

    let mut allowed_aliases = Vec::new();
    if let Some(arg_index) = dh_final_arg_idx {
        allowed_aliases.push(AliasRule { arg_index, ret_index: 3, required: false });
    }

    let mut formal_abi = FormalKernelAbi {
        param_roles,
        scalar_rules,
        arg_specs,
        ret_specs,
        allowed_aliases,
        required_block: [threads, 1, 1],
        required_cluster: [1, 1, 1],
        grid_rules: [
            GridDimRule::EqArgDim { arg: 0, dim: 0 },
            GridDimRule::Fixed(1),
            GridDimRule::Fixed(1),
        ],
        smem_bytes,
        subbyte_fp4: false,
        tma_expectations: Vec::new(),
        ptx_blake3: [0u8; 32],
    };

    let mut body = Vec::with_capacity(416);
    body.push("// Stage 4 reverse state-carry recurrence backward (exact linear & delta-rule + dG + dBeta + dSkip + dH_final)".into());
    if req.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.push("ld.param.u64 %rd_q, [p_q]; cvta.to.global.u64 %rd_q, %rd_q;".into());
    body.push("ld.param.u64 %rd_k, [p_k]; cvta.to.global.u64 %rd_k, %rd_k;".into());
    body.push("ld.param.u64 %rd_v, [p_v]; cvta.to.global.u64 %rd_v, %rd_v;".into());
    body.push("ld.param.u64 %rd_do, [p_do]; cvta.to.global.u64 %rd_do, %rd_do;".into());
    body.push("ld.param.u64 %rd_hs, [p_h_states]; cvta.to.global.u64 %rd_hs, %rd_hs;".into());
    if req.has_state_out {
        body.push("ld.param.u64 %rd_dhf, [p_dh_final]; cvta.to.global.u64 %rd_dhf, %rd_dhf;".into());
    }
    if !matches!(req.decay, DecayKind::None) {
        body.push("ld.param.u64 %rd_g, [p_g]; cvta.to.global.u64 %rd_g, %rd_g;".into());
        body.push("ld.param.u64 %rd_dg, [p_dg]; cvta.to.global.u64 %rd_dg, %rd_dg;".into());
    }
    if req.delta_rule {
        body.push("ld.param.u64 %rd_beta, [p_beta]; cvta.to.global.u64 %rd_beta, %rd_beta;".into());
        body.push("ld.param.u64 %rd_dbeta, [p_dbeta]; cvta.to.global.u64 %rd_dbeta, %rd_dbeta;".into());
    }
    if req.has_skip {
        body.push("ld.param.u64 %rd_skip, [p_skip]; cvta.to.global.u64 %rd_skip, %rd_skip;".into());
        body.push("ld.param.u64 %rd_dskip, [p_dskip]; cvta.to.global.u64 %rd_dskip, %rd_dskip;".into());
    }
    body.push("ld.param.u64 %rd_dq, [p_dq]; cvta.to.global.u64 %rd_dq, %rd_dq;".into());
    body.push("ld.param.u64 %rd_dk, [p_dk]; cvta.to.global.u64 %rd_dk, %rd_dk;".into());
    body.push("ld.param.u64 %rd_dv, [p_dv]; cvta.to.global.u64 %rd_dv, %rd_dv;".into());
    body.push("ld.param.u64 %rd_dh, [p_dh]; cvta.to.global.u64 %rd_dh, %rd_dh;".into());
    body.push("ld.param.u32 %r_BH, [p_bh];".into());
    body.push("ld.param.u32 %r_T, [p_seq];".into());

    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("and.b32 %r_lane, %r_tid, 31;".into());
    body.push("shr.u32 %r_warp, %r_tid, 5;".into());
    body.push("mov.u32 %r_bh, %ctaid.x;".into());
    body.push("setp.ge.u32 %p_oob, %r_bh, %r_BH;".into());
    body.push("@%p_oob bra L_EXIT;".into());

    body.push("mov.f32 %f_skip, 0f00000000;".into());
    body.push("mov.f32 %f_dskip_acc, 0f00000000;".into());
    if req.has_skip {
        body.push(format!("rem.u32 %r_h, %r_bh, {heads};"));
        body.push("mul.wide.u32 %rd_off, %r_h, 4;".into());
        body.push("add.u64 %rd_ptr, %rd_skip, %rd_off;".into());
        body.push("ld.global.f32 %f_skip, [%rd_ptr];".into());
    }

    body.push("mov.u64 %rd_smem, smem_rbwd;".into());
    body.push("cvt.u32.u64 %r_smem_base, %rd_smem;".into());
    body.push(format!("add.u32 %r_q_base, %r_smem_base, {q_off};"));
    body.push(format!("add.u32 %r_k_base, %r_smem_base, {k_off};"));
    if matches!(req.decay, DecayKind::PerKeyDim) {
        body.push(format!("add.u32 %r_g_base, %r_smem_base, {g_off};"));
    }
    body.push(format!("add.u32 %r_do_base, %r_smem_base, {do_off};"));
    body.push(format!("add.u32 %r_v_base, %r_smem_base, {v_off};"));
    if req.delta_rule {
        body.push(format!("add.u32 %r_u_base, %r_smem_base, {u_off};"));
    }

    // Initialize running adjoint state `dH[bh, 0..dk*dv]` from `p_dh_final` (or 0.0).
    body.push(format!("mul.wide.u32 %rd_dh_off, %r_bh, {};", state_elems * 4));
    body.push("add.u64 %rd_dh_h, %rd_dh, %rd_dh_off;".into());
    if req.has_state_out {
        body.push("add.u64 %rd_dhf_h, %rd_dhf, %rd_dh_off;".into());
    }
    body.push("mov.u32 %r_i, %r_tid;".into());
    body.push("L_ZDH:".into());
    body.push(format!("setp.ge.u32 %p_done, %r_i, {state_elems};"));
    body.push("@%p_done bra L_ZDHE;".into());
    body.push("mul.wide.u32 %rd_off, %r_i, 4;".into());
    if req.has_state_out {
        body.push("add.u64 %rd_ptr, %rd_dhf_h, %rd_off;".into());
        body.push("ld.global.f32 %f_dh, [%rd_ptr];".into());
        body.push("add.u64 %rd_ptr, %rd_dh_h, %rd_off;".into());
        body.push("st.global.f32 [%rd_ptr], %f_dh;".into());
    } else {
        body.push("add.u64 %rd_ptr, %rd_dh_h, %rd_off;".into());
        body.push("st.global.f32 [%rd_ptr], 0f00000000;".into());
    }
    body.push(format!("add.u32 %r_i, %r_i, {threads};"));
    body.push("bra L_ZDH;".into());
    body.push("L_ZDHE:".into());
    body.push("bar.sync 0;".into());

    // Reverse time loop `t = T - 1` down to `0`.
    body.push("mov.u32 %r_rem, %r_T;".into());
    body.push("L_REV:".into());
    body.push("setp.eq.u32 %p_done, %r_rem, 0;".into());
    body.push("@%p_done bra L_REV_END;".into());
    body.push("sub.u32 %r_t, %r_rem, 1;".into());
    body.push("mul.wide.u32 %rd_bht, %r_bh, %r_T;".into());
    body.push("cvt.u64.u32 %rd_off, %r_t;".into());
    body.push("add.u64 %rd_bht, %rd_bht, %rd_off;".into());

    body.push(format!("mul.lo.u64 %rd_qk_off, %rd_bht, {};", dk * elem_bytes));
    body.push("add.u64 %rd_qrow, %rd_q, %rd_qk_off;".into());
    body.push("add.u64 %rd_krow, %rd_k, %rd_qk_off;".into());
    body.push("add.u64 %rd_dqrow, %rd_dq, %rd_qk_off;".into());
    body.push("add.u64 %rd_dkrow, %rd_dk, %rd_qk_off;".into());
    body.push(format!("mul.lo.u64 %rd_v_off, %rd_bht, {};", dv * elem_bytes));
    body.push("add.u64 %rd_vrow, %rd_v, %rd_v_off;".into());
    body.push("add.u64 %rd_dorow, %rd_do, %rd_v_off;".into());
    body.push("add.u64 %rd_dvrow, %rd_dv, %rd_v_off;".into());
    body.push(format!("mul.lo.u64 %rd_h_off, %rd_bht, {};", state_elems * 4));
    body.push("add.u64 %rd_hrow, %rd_hs, %rd_h_off;".into());

    body.push("mov.f32 %f_g_head, 0f3f800000;".into());
    if matches!(req.decay, DecayKind::PerHead) {
        body.push("shl.b64 %rd_off, %rd_bht, 2;".into());
        body.push("add.u64 %rd_ptr, %rd_g, %rd_off;".into());
        body.push("ld.global.f32 %f_tmp, [%rd_ptr];".into());
        body.push(format!("{ex2} %f_g_head, %f_tmp;"));
    }
    if matches!(req.decay, DecayKind::PerKeyDim) {
        body.push(format!("mul.lo.u64 %rd_grow, %rd_bht, {};", dk * 4));
        body.push("add.u64 %rd_dgrow, %rd_dg, %rd_grow;".into());
        body.push("add.u64 %rd_grow, %rd_g, %rd_grow;".into());
    }
    body.push("mov.f32 %f_beta, 0f3f800000;".into());
    if req.delta_rule {
        body.push("shl.b64 %rd_off, %rd_bht, 2;".into());
        body.push("add.u64 %rd_ptr, %rd_beta, %rd_off;".into());
        body.push("ld.global.f32 %f_beta, [%rd_ptr];".into());
    }

    // Stage `q[t]`, `k[t]`, `exp2(g[t])`, `dO[t]`, `v[t]` into SMEM (+ accumulate `d_skip += dO * v`).
    body.push("mov.u32 %r_i, %r_tid;".into());
    body.push("L_SQK:".into());
    body.push(format!("setp.ge.u32 %p_done, %r_i, {dk};"));
    body.push("@%p_done bra L_SQKE;".into());
    body.push(format!("mul.wide.u32 %rd_off, %r_i, {elem_bytes};"));
    body.push("add.u64 %rd_ptr, %rd_qrow, %rd_off;".into());
    emit_scalar_load_to_f32(&mut body, "%f_qv", "%rd_ptr", spec.io_dtype);
    body.push("add.u64 %rd_ptr, %rd_krow, %rd_off;".into());
    emit_scalar_load_to_f32(&mut body, "%f_kv", "%rd_ptr", spec.io_dtype);
    body.push("shl.b32 %r_soff, %r_i, 2;".into());
    body.push("add.u32 %r_saddr, %r_q_base, %r_soff;".into());
    body.push("st.shared.f32 [%r_saddr], %f_qv;".into());
    body.push("add.u32 %r_saddr, %r_k_base, %r_soff;".into());
    body.push("st.shared.f32 [%r_saddr], %f_kv;".into());
    if matches!(req.decay, DecayKind::PerKeyDim) {
        body.push("mul.wide.u32 %rd_off, %r_i, 4;".into());
        body.push("add.u64 %rd_ptr, %rd_grow, %rd_off;".into());
        body.push("ld.global.f32 %f_tmp, [%rd_ptr];".into());
        body.push(format!("{ex2} %f_tmp, %f_tmp;"));
        body.push("add.u32 %r_saddr, %r_g_base, %r_soff;".into());
        body.push("st.shared.f32 [%r_saddr], %f_tmp;".into());
    }
    body.push(format!("add.u32 %r_i, %r_i, {threads};"));
    body.push("bra L_SQK;".into());
    body.push("L_SQKE:".into());

    body.push("mov.u32 %r_j, %r_tid;".into());
    body.push("L_SDO:".into());
    body.push(format!("setp.ge.u32 %p_done, %r_j, {dv};"));
    body.push("@%p_done bra L_SDOE;".into());
    body.push(format!("mul.wide.u32 %rd_off, %r_j, {elem_bytes};"));
    body.push("add.u64 %rd_ptr, %rd_dorow, %rd_off;".into());
    emit_scalar_load_to_f32(&mut body, "%f_dov", "%rd_ptr", spec.io_dtype);
    body.push("add.u64 %rd_ptr, %rd_vrow, %rd_off;".into());
    emit_scalar_load_to_f32(&mut body, "%f_vv", "%rd_ptr", spec.io_dtype);
    if req.has_skip {
        body.push("fma.rn.f32 %f_dskip_acc, %f_dov, %f_vv, %f_dskip_acc;".into());
    }
    body.push("shl.b32 %r_soff, %r_j, 2;".into());
    body.push("add.u32 %r_saddr, %r_do_base, %r_soff;".into());
    body.push("st.shared.f32 [%r_saddr], %f_dov;".into());
    body.push("add.u32 %r_saddr, %r_v_base, %r_soff;".into());
    body.push("st.shared.f32 [%r_saddr], %f_vv;".into());
    body.push(format!("add.u32 %r_j, %r_j, {threads};"));
    body.push("bra L_SDO;".into());
    body.push("L_SDOE:".into());
    body.push("bar.sync 0;".into());

    if req.delta_rule {
        // Pass 0 (delta-rule): reconstruct `err[j] = v[j] - k^T (d * H_{t-1})[:, j]` in `v_base`
        // and `u[j] = beta * err[j]` in `u_base`.
        body.push("mov.u32 %r_j, %r_tid;".into());
        body.push("L_P0:".into());
        body.push(format!("setp.ge.u32 %p_done, %r_j, {dv};"));
        body.push("@%p_done bra L_P0E;".into());
        body.push("mov.f32 %f_vhat, 0f00000000;".into());
        body.push("mov.u32 %r_i, 0;".into());
        body.push("L_P0I:".into());
        body.push(".pragma \"nounroll\";".into());
        body.push(format!("setp.ge.u32 %p_idone, %r_i, {dk};"));
        body.push("@%p_idone bra L_P0IE;".into());
        body.push(format!("mad.lo.u32 %r_idx, %r_i, {dv}, %r_j;"));
        body.push("mul.wide.u32 %rd_off, %r_idx, 4;".into());
        body.push("add.u64 %rd_ptr, %rd_hrow, %rd_off;".into());
        body.push("ld.global.f32 %f_h, [%rd_ptr];".into());
        body.push("shl.b32 %r_soff, %r_i, 2;".into());
        if matches!(req.decay, DecayKind::PerKeyDim) {
            body.push("add.u32 %r_saddr, %r_g_base, %r_soff;".into());
            body.push("ld.shared.f32 %f_dec, [%r_saddr];".into());
            body.push("mul.f32 %f_h, %f_h, %f_dec;".into());
        } else if matches!(req.decay, DecayKind::PerHead) {
            body.push("mul.f32 %f_h, %f_h, %f_g_head;".into());
        }
        body.push("add.u32 %r_saddr, %r_k_base, %r_soff;".into());
        body.push("ld.shared.f32 %f_kv, [%r_saddr];".into());
        body.push("fma.rn.f32 %f_vhat, %f_kv, %f_h, %f_vhat;".into());
        body.push("add.u32 %r_i, %r_i, 1;".into());
        body.push("bra L_P0I;".into());
        body.push("L_P0IE:".into());
        body.push("shl.b32 %r_joff, %r_j, 2;".into());
        body.push("add.u32 %r_saddr, %r_v_base, %r_joff;".into());
        body.push("ld.shared.f32 %f_vv, [%r_saddr];".into());
        body.push("sub.f32 %f_vv, %f_vv, %f_vhat;".into()); // err[j]
        body.push("st.shared.f32 [%r_saddr], %f_vv;".into());
        body.push("mul.f32 %f_tmp, %f_vv, %f_beta;".into()); // u[j]
        body.push("add.u32 %r_saddr, %r_u_base, %r_joff;".into());
        body.push("st.shared.f32 [%r_saddr], %f_tmp;".into());
        body.push(format!("add.u32 %r_j, %r_j, {threads};"));
        body.push("bra L_P0;".into());
        body.push("L_P0E:".into());
        body.push("bar.sync 0;".into());
    }

    // Pass 1: update `dH_t[i, j] = dH_carry[i, j] + q[i] * dO[j]` and reconstruct `H_t[i, j]` from
    // `H_{t-1}[i, j]` to compute exact `dQ[i] = sum_j H_t[i, j] * dO[j]` (plus `dK` & `dG` for linear).
    body.push("mov.f32 %f_dg_acc, 0f00000000;".into());
    body.push("mov.u32 %r_i, %r_tid;".into());
    body.push("L_RI:".into());
    body.push(format!("setp.ge.u32 %p_done, %r_i, {dk};"));
    body.push("@%p_done bra L_RIE;".into());
    body.push("shl.b32 %r_soff, %r_i, 2;".into());
    body.push("add.u32 %r_saddr, %r_q_base, %r_soff;".into());
    body.push("ld.shared.f32 %f_qv, [%r_saddr];".into());
    body.push("add.u32 %r_saddr, %r_k_base, %r_soff;".into());
    body.push("ld.shared.f32 %f_kv, [%r_saddr];".into());
    if matches!(req.decay, DecayKind::PerKeyDim) {
        body.push("add.u32 %r_saddr, %r_g_base, %r_soff;".into());
        body.push("ld.shared.f32 %f_dec, [%r_saddr];".into());
    } else if matches!(req.decay, DecayKind::PerHead) {
        body.push("mov.f32 %f_dec, %f_g_head;".into());
    } else {
        body.push("mov.f32 %f_dec, 0f3f800000;".into());
    }
    body.push("mov.f32 %f_dq, 0f00000000;".into());
    body.push("mov.f32 %f_dk, 0f00000000;".into());
    body.push("mov.f32 %f_dgi, 0f00000000;".into());
    body.push("mov.u32 %r_j, 0;".into());
    body.push("L_RJ:".into());
    body.push(".pragma \"nounroll\";".into());
    body.push(format!("setp.ge.u32 %p_jdone, %r_j, {dv};"));
    body.push("@%p_jdone bra L_RJE;".into());
    body.push("shl.b32 %r_joff, %r_j, 2;".into());
    body.push("add.u32 %r_saddr, %r_do_base, %r_joff;".into());
    body.push("ld.shared.f32 %f_dov, [%r_saddr];".into());
    let u_base_reg = if req.delta_rule { "%r_u_base" } else { "%r_v_base" };
    body.push(format!("add.u32 %r_saddr, {u_base_reg}, %r_joff;"));
    body.push("ld.shared.f32 %f_vv, [%r_saddr];".into()); // u[j] (delta) or v[j] (linear)
    body.push(format!("mad.lo.u32 %r_idx, %r_i, {dv}, %r_j;"));
    body.push("mul.wide.u32 %rd_off, %r_idx, 4;".into());
    body.push("add.u64 %rd_ptr, %rd_hrow, %rd_off;".into());
    body.push("ld.global.f32 %f_h, [%rd_ptr];".into());
    body.push("mul.f32 %f_h, %f_h, %f_dec;".into()); // H_dec[i, j]
    body.push("fma.rn.f32 %f_tmp, %f_kv, %f_vv, %f_h;".into()); // H_t[i, j]
    body.push("fma.rn.f32 %f_dq, %f_tmp, %f_dov, %f_dq;".into());
    body.push("add.u64 %rd_ptr, %rd_dh_h, %rd_off;".into());
    body.push("ld.global.f32 %f_dh, [%rd_ptr];".into());
    body.push("fma.rn.f32 %f_dh, %f_qv, %f_dov, %f_dh;".into());
    body.push("st.global.f32 [%rd_ptr], %f_dh;".into());
    if !req.delta_rule {
        body.push("fma.rn.f32 %f_dk, %f_dh, %f_vv, %f_dk;".into());
        if !matches!(req.decay, DecayKind::None) {
            body.push("fma.rn.f32 %f_dgi, %f_h, %f_dh, %f_dgi;".into());
        }
    }
    body.push("add.u32 %r_j, %r_j, 1;".into());
    body.push("bra L_RJ;".into());
    body.push("L_RJE:".into());
    body.push(format!("mul.wide.u32 %rd_off, %r_i, {elem_bytes};"));
    body.push("add.u64 %rd_ptr, %rd_dqrow, %rd_off;".into());
    emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_dq", spec.io_dtype);
    if !req.delta_rule {
        body.push("add.u64 %rd_ptr, %rd_dkrow, %rd_off;".into());
        emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_dk", spec.io_dtype);
        if matches!(req.decay, DecayKind::PerKeyDim) {
            body.push("mul.f32 %f_dgi, %f_dgi, 0f3f317218;".into()); // * ln(2)
            body.push("mul.wide.u32 %rd_off, %r_i, 4;".into());
            body.push("add.u64 %rd_ptr, %rd_dgrow, %rd_off;".into());
            body.push("st.global.f32 [%rd_ptr], %f_dgi;".into());
        } else if matches!(req.decay, DecayKind::PerHead) {
            body.push("add.f32 %f_dg_acc, %f_dg_acc, %f_dgi;".into());
        }
    }
    body.push(format!("add.u32 %r_i, %r_i, {threads};"));
    body.push("bra L_RI;".into());
    body.push("L_RIE:".into());
    if !req.delta_rule && matches!(req.decay, DecayKind::PerHead) {
        emit_block_reduce_f32(&mut body, "%f_dg_acc", "%f_tmp", ReduceOp::Sum, warps, 0, "rb_dgl");
        body.push("setp.eq.u32 %p_t0, %r_tid, 0; @!%p_t0 bra L_SKIP_DGL;".into());
        body.push("mul.f32 %f_tmp, %f_tmp, 0f3f317218;".into());
        body.push("shl.b64 %rd_off, %rd_bht, 2; add.u64 %rd_ptr, %rd_dg, %rd_off;".into());
        body.push("st.global.f32 [%rd_ptr], %f_tmp;".into());
        body.push("L_SKIP_DGL:".into());
    }
    body.push("bar.sync 0;".into());

    // Pass 2: compute `d_u[j] = sum_i k[i] * dH_t[i, j]` -> `dV[j] (+ skip * dO[j])`, `d_beta` (delta), or decay `dH` (linear).
    body.push("mov.f32 %f_db_acc, 0f00000000;".into());
    body.push("mov.u32 %r_j, %r_tid;".into());
    body.push("L_DV:".into());
    body.push(format!("setp.ge.u32 %p_done, %r_j, {dv};"));
    body.push("@%p_done bra L_DVE;".into());
    body.push("mov.f32 %f_dv, 0f00000000;".into());
    body.push("mov.u32 %r_i, 0;".into());
    body.push("L_DVI:".into());
    body.push(".pragma \"nounroll\";".into());
    body.push(format!("setp.ge.u32 %p_idone, %r_i, {dk};"));
    body.push("@%p_idone bra L_DVIE;".into());
    body.push("shl.b32 %r_soff, %r_i, 2;".into());
    body.push("add.u32 %r_saddr, %r_k_base, %r_soff;".into());
    body.push("ld.shared.f32 %f_kv, [%r_saddr];".into());
    body.push(format!("mad.lo.u32 %r_idx, %r_i, {dv}, %r_j;"));
    body.push("mul.wide.u32 %rd_off, %r_idx, 4;".into());
    body.push("add.u64 %rd_ptr, %rd_dh_h, %rd_off;".into());
    body.push("ld.global.f32 %f_dh, [%rd_ptr];".into());
    body.push("fma.rn.f32 %f_dv, %f_kv, %f_dh, %f_dv;".into());
    if !req.delta_rule {
        if matches!(req.decay, DecayKind::PerKeyDim) {
            body.push("add.u32 %r_saddr, %r_g_base, %r_soff;".into());
            body.push("ld.shared.f32 %f_dec, [%r_saddr];".into());
            body.push("mul.f32 %f_dh, %f_dh, %f_dec;".into());
            body.push("st.global.f32 [%rd_ptr], %f_dh;".into());
        } else if matches!(req.decay, DecayKind::PerHead) {
            body.push("mul.f32 %f_dh, %f_dh, %f_g_head;".into());
            body.push("st.global.f32 [%rd_ptr], %f_dh;".into());
        }
    }
    body.push("add.u32 %r_i, %r_i, 1;".into());
    body.push("bra L_DVI;".into());
    body.push("L_DVIE:".into());
    body.push("shl.b32 %r_joff, %r_j, 2;".into());
    if req.delta_rule {
        // `%f_dv` holds `d_u[j]`: accumulate `d_beta += err[j] * d_u[j]`,
        // then save state-path `dV_state[j] = beta * d_u[j]` into `v_base[j]` for Pass 3
        // BEFORE adding the residual skip contribution `skip[h] * dO[j]` to stored `p_dv`!
        body.push("add.u32 %r_saddr, %r_v_base, %r_joff;".into());
        body.push("ld.shared.f32 %f_vv, [%r_saddr];".into()); // err[j]
        body.push("fma.rn.f32 %f_db_acc, %f_vv, %f_dv, %f_db_acc;".into());
        body.push("mul.f32 %f_dv, %f_dv, %f_beta;".into());
        body.push("st.shared.f32 [%r_saddr], %f_dv;".into()); // store dV_state[j] for Pass 3
    }
    if req.has_skip {
        body.push("add.u32 %r_saddr, %r_do_base, %r_joff;".into());
        body.push("ld.shared.f32 %f_dov, [%r_saddr];".into());
        body.push("fma.rn.f32 %f_dv, %f_skip, %f_dov, %f_dv;".into());
    }
    body.push(format!("mul.wide.u32 %rd_off, %r_j, {elem_bytes};"));
    body.push("add.u64 %rd_ptr, %rd_dvrow, %rd_off;".into());
    emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_dv", spec.io_dtype);
    body.push(format!("add.u32 %r_j, %r_j, {threads};"));
    body.push("bra L_DV;".into());
    body.push("L_DVE:".into());

    if req.delta_rule {
        emit_block_reduce_f32(&mut body, "%f_db_acc", "%f_tmp", ReduceOp::Sum, warps, 0, "rb_db");
        body.push("setp.eq.u32 %p_t0, %r_tid, 0; @!%p_t0 bra L_SKIP_DB;".into());
        body.push("shl.b64 %rd_off, %rd_bht, 2; add.u64 %rd_ptr, %rd_dbeta, %rd_off;".into());
        body.push("st.global.f32 [%rd_ptr], %f_tmp;".into());
        body.push("L_SKIP_DB:".into());
        body.push("bar.sync 0;".into());

        // Pass 3 (delta-rule): exact `dK[i] = sum_j (dH_t * u[j] - H_dec * dV_state[j])`,
        // `dH_dec = dH_t - k[i] * dV_state[j]`, `dG[i] = ln(2) * sum_j H_dec * dH_dec`, `dH_next = d[i] * dH_dec`.
        body.push("mov.f32 %f_dg_acc, 0f00000000;".into());
        body.push("mov.u32 %r_i, %r_tid;".into());
        body.push("L_P3I:".into());
        body.push(format!("setp.ge.u32 %p_done, %r_i, {dk};"));
        body.push("@%p_done bra L_P3IE;".into());
        body.push("shl.b32 %r_soff, %r_i, 2;".into());
        body.push("add.u32 %r_saddr, %r_k_base, %r_soff;".into());
        body.push("ld.shared.f32 %f_kv, [%r_saddr];".into());
        if matches!(req.decay, DecayKind::PerKeyDim) {
            body.push("add.u32 %r_saddr, %r_g_base, %r_soff;".into());
            body.push("ld.shared.f32 %f_dec, [%r_saddr];".into());
        } else if matches!(req.decay, DecayKind::PerHead) {
            body.push("mov.f32 %f_dec, %f_g_head;".into());
        } else {
            body.push("mov.f32 %f_dec, 0f3f800000;".into());
        }
        body.push("mov.f32 %f_dk, 0f00000000;".into());
        body.push("mov.f32 %f_dgi, 0f00000000;".into());
        body.push("mov.u32 %r_j, 0;".into());
        body.push("L_P3J:".into());
        body.push(".pragma \"nounroll\";".into());
        body.push(format!("setp.ge.u32 %p_jdone, %r_j, {dv};"));
        body.push("@%p_jdone bra L_P3JE;".into());
        body.push("shl.b32 %r_joff, %r_j, 2;".into());
        body.push("add.u32 %r_saddr, %r_u_base, %r_joff;".into());
        body.push("ld.shared.f32 %f_vv, [%r_saddr];".into()); // u[j]
        body.push("add.u32 %r_saddr, %r_v_base, %r_joff;".into());
        body.push("ld.shared.f32 %f_dv, [%r_saddr];".into()); // dV_state[j]
        body.push(format!("mad.lo.u32 %r_idx, %r_i, {dv}, %r_j;"));
        body.push("mul.wide.u32 %rd_off, %r_idx, 4;".into());
        body.push("add.u64 %rd_ptr, %rd_hrow, %rd_off;".into());
        body.push("ld.global.f32 %f_h, [%rd_ptr];".into());
        body.push("mul.f32 %f_h, %f_h, %f_dec;".into()); // H_dec[i, j]
        body.push("add.u64 %rd_ptr, %rd_dh_h, %rd_off;".into());
        body.push("ld.global.f32 %f_dh, [%rd_ptr];".into()); // dH_t[i, j]
        body.push("fma.rn.f32 %f_dk, %f_dh, %f_vv, %f_dk;".into());
        body.push("neg.f32 %f_tmp, %f_dv;".into());
        body.push("fma.rn.f32 %f_dk, %f_h, %f_tmp, %f_dk;".into()); // - H_dec * dV_state[j]
        body.push("fma.rn.f32 %f_dh, %f_kv, %f_tmp, %f_dh;".into()); // dH_dec = dH_t - k[i] * dV_state[j]
        if !matches!(req.decay, DecayKind::None) {
            body.push("fma.rn.f32 %f_dgi, %f_h, %f_dh, %f_dgi;".into());
        }
        body.push("mul.f32 %f_dh, %f_dh, %f_dec;".into()); // dH_next = d[i] * dH_dec
        body.push("st.global.f32 [%rd_ptr], %f_dh;".into());
        body.push("add.u32 %r_j, %r_j, 1;".into());
        body.push("bra L_P3J;".into());
        body.push("L_P3JE:".into());
        body.push(format!("mul.wide.u32 %rd_off, %r_i, {elem_bytes};"));
        body.push("add.u64 %rd_ptr, %rd_dkrow, %rd_off;".into());
        emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_dk", spec.io_dtype);
        if matches!(req.decay, DecayKind::PerKeyDim) {
            body.push("mul.f32 %f_dgi, %f_dgi, 0f3f317218;".into());
            body.push("mul.wide.u32 %rd_off, %r_i, 4;".into());
            body.push("add.u64 %rd_ptr, %rd_dgrow, %rd_off;".into());
            body.push("st.global.f32 [%rd_ptr], %f_dgi;".into());
        } else if matches!(req.decay, DecayKind::PerHead) {
            body.push("add.f32 %f_dg_acc, %f_dg_acc, %f_dgi;".into());
        }
        body.push(format!("add.u32 %r_i, %r_i, {threads};"));
        body.push("bra L_P3I;".into());
        body.push("L_P3IE:".into());
        if matches!(req.decay, DecayKind::PerHead) {
            emit_block_reduce_f32(&mut body, "%f_dg_acc", "%f_tmp", ReduceOp::Sum, warps, 0, "rb_dgd");
            body.push("setp.eq.u32 %p_t0, %r_tid, 0; @!%p_t0 bra L_SKIP_DGD;".into());
            body.push("mul.f32 %f_tmp, %f_tmp, 0f3f317218;".into());
            body.push("shl.b64 %rd_off, %rd_bht, 2; add.u64 %rd_ptr, %rd_dg, %rd_off;".into());
            body.push("st.global.f32 [%rd_ptr], %f_tmp;".into());
            body.push("L_SKIP_DGD:".into());
        }
    }
    body.push("bar.sync 0;".into());
    body.push("sub.u32 %r_rem, %r_rem, 1;".into());
    body.push("bra L_REV;".into());
    body.push("L_REV_END:".into());

    if req.has_skip {
        emit_block_reduce_f32(&mut body, "%f_dskip_acc", "%f_tmp", ReduceOp::Sum, warps, 0, "rb_dsk");
        body.push("setp.eq.u32 %p_t0, %r_tid, 0; @!%p_t0 bra L_EXIT;".into());
        body.push("mul.wide.u32 %rd_off, %r_bh, 4; add.u64 %rd_ptr, %rd_dskip, %rd_off;".into());
        body.push("st.global.f32 [%rd_ptr], %f_tmp;".into());
    }

    body.push("L_EXIT:".into());
    if req.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let reg_decls = vec![
        PtxRegDecl::named(
            PtxType::Pred,
            &["%p_oob", "%p_done", "%p_idone", "%p_jdone", "%p_t0", "%p_lane0", "%p_w0", "%p_inw"],
        ),
        PtxRegDecl::named(PtxType::B16, &["%h0"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::B32, &["%b_shfl_in", "%b_shfl_out"]),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_BH", "%r_T", "%r_tid", "%r_lane", "%r_warp", "%r_bh", "%r_h", "%r_smem_base",
                "%r_q_base", "%r_k_base", "%r_g_base", "%r_do_base", "%r_v_base", "%r_u_base",
                "%r_i", "%r_j", "%r_rem", "%r_t", "%r_soff", "%r_joff", "%r_saddr", "%r_idx",
                "%r_cvt",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_q", "%rd_k", "%rd_v", "%rd_do", "%rd_hs", "%rd_dhf", "%rd_dhf_h", "%rd_g",
                "%rd_dg", "%rd_beta", "%rd_dbeta", "%rd_skip", "%rd_dskip", "%rd_dq", "%rd_dk",
                "%rd_dv", "%rd_dh", "%rd_smem", "%rd_dh_off", "%rd_dh_h", "%rd_bht", "%rd_qk_off",
                "%rd_qrow", "%rd_krow", "%rd_dqrow", "%rd_dkrow", "%rd_v_off", "%rd_vrow",
                "%rd_dorow", "%rd_dvrow", "%rd_h_off", "%rd_hrow", "%rd_grow", "%rd_dgrow",
                "%rd_off", "%rd_ptr",
            ],
        ),
        PtxRegDecl::named(
            PtxType::F32,
            &[
                "%f_g_head", "%f_beta", "%f_skip", "%f_dskip_acc", "%f_tmp", "%f_qv", "%f_kv",
                "%f_vv", "%f_dov", "%f_dq", "%f_dk", "%f_h", "%f_dh", "%f_dv", "%f_dec", "%f_vhat",
                "%f_dgi", "%f_dg_acc", "%f_db_acc", "%f_shfl", "%f_wacc",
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
    let isa_plan = legalize_nvidia_request(legalize_req).map_err(RecurrencePlanError::Legalize)?;
    let kernel = PtxKernel {
        name: kernel_name,
        params,
        directives: KernelDirectives {
            reqntid: Some([threads, 1, 1]),
            maxntid: None,
            minnctapersm: Some(2),
            reqnctapercluster: None,
        },
        extern_shared_sym: Some("smem_rbwd".into()),
        reg_decls,
        body,
    };
    audit_kernel_ir(&kernel).map_err(|_| RecurrencePlanError::TileUnsupportedOnFamily)?;
    let module = PtxModule {
        ptx_version: isa_plan.ptx_version,
        target_sm: spec.target_sm,
        kernels: vec![kernel],
    };
    let ptx_text = module
        .emit_text()
        .map_err(|_| RecurrencePlanError::TileUnsupportedOnFamily)?;
    formal_abi.ptx_blake3 = compute_ptx_blake3(&ptx_text);
    verify_ptx_header_matches_abi(&ptx_text, &module.kernels[0].name, &formal_abi)
        .map_err(|_| RecurrencePlanError::TileUnsupportedOnFamily)?;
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
