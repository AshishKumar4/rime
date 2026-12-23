//! Stage 4 Single-Step Recurrent Decode (`emit_recurrence_step_ptx`) & Reverse State-Carry
//! Backward (`emit_recurrence_bwd_ptx`) Direct PTX Emitters for GDN / KDA / SSD / GLA
//! across ALL NVIDIA GPU families (`sm_80`..`sm_120a`).

use rime_facts::TargetSm;

use crate::codegen::abi::{
    AliasRule, DimConstraint, FormalBufferSpec, FormalKernelAbi, FormalParamRole, GridDimRule,
    ScalarParamRule, dtype_bit,
};
use crate::codegen::certify::EmitError;
use crate::codegen::ratchet::Emitter;
use crate::codegen::ir::{
    GeneratedKernel, PtxParam, PtxParamKind, PtxRegDecl, PtxType,
};
use crate::codegen::legalize::{IsaRequest, NvidiaTargetFacts};
use crate::codegen::recurrence::{
    DecayKind, PlannedRecurrenceKernel, finalize_planned_recurrence_kernel,
    legalize_recurrence_request,
};
use crate::codegen::recurrence::plan::{
    RecurrenceKernelKind, RecurrencePlanError, RecurrencePlanRequest, StagedStepSmemLayout,
    derive_recurrence_plan, derive_staged_step_plan,
};
use crate::codegen::reduction::ReductionIoDType;
use crate::codegen::rows::plan::GateActivation;
use crate::codegen::rows::primitives::{
    ReduceOp, emit_block_reduce_f32, emit_gate_act_f32, emit_round_to_io_f32,
    emit_scalar_load_to_f32, emit_scalar_store_from_f32, io_to_buffer_dtype,
};
use crate::codegen::tma::BufferDType;

/// Complete specification for Stage 4 single-step recurrent decode and sequence backward kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecurrenceStepSpec {
    pub target_sm: TargetSm,
    pub io_dtype: ReductionIoDType,
    pub req: RecurrencePlanRequest,
    /// Optional per-batch activity mask (`p_active: [B]`, `Pred`/`U8`) for `RecurrentStep`:
    /// inactive rows (`active[b] == 0`) zero `out[b, h, :]` and preserve state without updating
    /// (zero state reads/writes when `p_state_in == p_state_out`, coalesced copy otherwise).
    pub has_active: bool,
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
) -> Result<GeneratedKernel, EmitError<RecurrencePlanError>> {
    let facts =
        NvidiaTargetFacts::for_sm(spec.target_sm).map_err(RecurrencePlanError::Legalize)?;
    emit_recurrence_step_ptx_with_facts(spec, facts)
}

/// Plans fused single-step recurrent decode kernel against explicit hardware `facts` without
/// emitting PTX or running `audit_protocol`.
pub fn plan_recurrence_step_with_facts(
    spec: RecurrenceStepSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRecurrenceKernel, RecurrencePlanError> {
    if !matches!(spec.req.kind, RecurrenceKernelKind::RecurrentStep) {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    plan_recurrence_step_core(spec, facts, false)
}

/// Emits fused single-step recurrent decode kernel against explicit hardware `facts`
/// (validating `facts.target_sm == spec.target_sm` so custom SMEM/SM limits are honored).
pub fn emit_recurrence_step_ptx_with_facts(
    spec: RecurrenceStepSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RecurrencePlanError>> {
    if !matches!(spec.req.kind, RecurrenceKernelKind::RecurrentStep) {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily.into());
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
) -> Result<GeneratedKernel, EmitError<RecurrencePlanError>> {
    let facts =
        NvidiaTargetFacts::for_sm(spec.target_sm).map_err(RecurrencePlanError::Legalize)?;
    emit_recurrence_step_pool_ptx_with_facts(spec, facts)
}

/// Plans fused state-pool single-step recurrent decode under explicit [`NvidiaTargetFacts`]
/// without emitting PTX or running `audit_protocol`.
pub fn plan_recurrence_step_pool_with_facts(
    spec: RecurrenceStepSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRecurrenceKernel, RecurrencePlanError> {
    if !matches!(spec.req.kind, RecurrenceKernelKind::RecurrentStepPool) || spec.has_active {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    plan_recurrence_step_core(spec, facts, true)
}

/// Emits fused state-pool single-step recurrent decode under explicit [`NvidiaTargetFacts`].
pub fn emit_recurrence_step_pool_ptx_with_facts(
    spec: RecurrenceStepSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RecurrencePlanError>> {
    if !matches!(spec.req.kind, RecurrenceKernelKind::RecurrentStepPool) || spec.has_active {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily.into());
    }
    emit_recurrence_step_core(spec, facts, true)
}

/// Emits a 16-byte alignment-guarded `ld.global.v4.f32` (falling back to 4 scalar `ld.global.f32`
/// loads when `ptr` is not 16-byte aligned, e.g. a foreign F32 subview at `base + 4`).
fn emit_guarded_v4_load_f32(body: &mut Vec<String>, ptr: &str, regs: [&str; 4], tag: &str) {
    body.push(format!("cvt.u32.u64 %r_al, {ptr};"));
    body.push("and.b32 %r_al, %r_al, 15;".into());
    body.push("setp.ne.u32 %p_al, %r_al, 0;".into());
    body.push(format!("@%p_al bra L_V4LS_{tag};"));
    body.push(format!(
        "ld.global.v4.f32 {{{}, {}, {}, {}}}, [{ptr}];",
        regs[0], regs[1], regs[2], regs[3]
    ));
    body.push(format!("bra L_V4LE_{tag};"));
    body.push(format!("L_V4LS_{tag}:"));
    for (i, r) in regs.iter().enumerate() {
        let addr = if i == 0 {
            format!("[{ptr}]")
        } else {
            format!("[{ptr} + {}]", i * 4)
        };
        body.push(format!("ld.global.f32 {r}, {addr};"));
    }
    body.push(format!("L_V4LE_{tag}:"));
}

/// Emits a 16-byte alignment-guarded `st.global.v4.f32` (falling back to 4 scalar `st.global.f32`
/// stores when `ptr` is not 16-byte aligned).
fn emit_guarded_v4_store_f32(body: &mut Vec<String>, ptr: &str, regs: [&str; 4], tag: &str) {
    body.push(format!("cvt.u32.u64 %r_al, {ptr};"));
    body.push("and.b32 %r_al, %r_al, 15;".into());
    body.push("setp.ne.u32 %p_al, %r_al, 0;".into());
    body.push(format!("@%p_al bra L_V4SS_{tag};"));
    body.push(format!(
        "st.global.v4.f32 [{ptr}], {{{}, {}, {}, {}}};",
        regs[0], regs[1], regs[2], regs[3]
    ));
    body.push(format!("bra L_V4SE_{tag};"));
    body.push(format!("L_V4SS_{tag}:"));
    for (i, r) in regs.iter().enumerate() {
        let addr = if i == 0 {
            format!("[{ptr}]")
        } else {
            format!("[{ptr} + {}]", i * 4)
        };
        body.push(format!("st.global.f32 {addr}, {r};"));
    }
    body.push(format!("L_V4SE_{tag}:"));
}

/// Emits an 8-byte alignment-guarded `st.global.v2.b32` of two packed 16-bit pairs (falling back
/// to 4 scalar `st.global.u16` stores when `ptr` is not 8-byte aligned).
fn emit_guarded_v2_store_16(body: &mut Vec<String>, ptr: &str, pk0: &str, pk1: &str, tag: &str) {
    body.push(format!("cvt.u32.u64 %r_al, {ptr};"));
    body.push("and.b32 %r_al, %r_al, 7;".into());
    body.push("setp.ne.u32 %p_al, %r_al, 0;".into());
    body.push(format!("@%p_al bra L_V2SS_{tag};"));
    body.push(format!("st.global.v2.b32 [{ptr}], {{{pk0}, {pk1}}};"));
    body.push(format!("bra L_V2SE_{tag};"));
    body.push(format!("L_V2SS_{tag}:"));
    for (w_idx, pk) in [pk0, pk1].iter().enumerate() {
        let base = w_idx * 4;
        body.push(format!("mov.b32 %r_cvt, {pk};"));
        body.push("cvt.u16.u32 %uh0, %r_cvt;".into());
        if base == 0 {
            body.push(format!("st.global.u16 [{ptr}], %uh0;"));
        } else {
            body.push(format!("st.global.u16 [{ptr} + {base}], %uh0;"));
        }
        body.push("shr.u32 %r_cvt, %r_cvt, 16;".into());
        body.push("cvt.u16.u32 %uh0, %r_cvt;".into());
        body.push(format!("st.global.u16 [{ptr} + {}], %uh0;", base + 2));
    }
    body.push(format!("L_V2SE_{tag}:"));
}

fn plan_recurrence_step_core(
    spec: RecurrenceStepSpec,
    facts: NvidiaTargetFacts,
    is_pool: bool,
) -> Result<PlannedRecurrenceKernel, RecurrencePlanError> {
    if facts.target_sm != spec.target_sm {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    if spec.io_dtype.to_mma_dtype() != spec.req.dtype {
        return Err(RecurrencePlanError::UnsupportedDTypeOnTarget);
    }
    let plan = derive_recurrence_plan(spec.req, facts)?;
    let req = spec.req;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let threads = plan.threads_per_block;
    let dk = req.key_dim;
    let dv = req.value_dim;
    let heads = req.num_heads;

    let kernel_name = format!(
        "rime_rec_{}_{}_{}_{}_h{}_dk{}_dv{}{}{}{}{}{}{}_{}",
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
        if !is_pool && spec.has_active { "_act" } else { "" },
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
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [d_any, DimConstraint::Fixed(heads), DimConstraint::Fixed(dk), d_any, d_any], same_dtype_as_arg: None },
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [eq_b, eq_h, eq_dk, d_any, d_any], same_dtype_as_arg: Some(0) },
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [eq_b, eq_h, DimConstraint::Fixed(dv), d_any, d_any], same_dtype_as_arg: Some(0) },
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
        arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(4), dims: [d_any, eq_h, eq_dk, eq_dv, DimConstraint::AnyPos], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);

        let src_idx = arg_specs.len() as u8;
        params.push(PtxParam { name: "p_src_slots".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(src_idx));
        arg_specs.push(FormalBufferSpec { dtype_mask: s32_mask, rank: Some(1), dims: [eq_b, d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);

        let dst_idx = arg_specs.len() as u8;
        params.push(PtxParam { name: "p_dst_slots".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(dst_idx));
        arg_specs.push(FormalBufferSpec { dtype_mask: s32_mask, rank: Some(1), dims: [eq_b, d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    } else if req.has_state_in {
        let idx = arg_specs.len() as u8;
        state_in_arg_idx = Some(idx);
        params.push(PtxParam { name: "p_state_in".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(idx));
        arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(4), dims: [eq_b, eq_h, eq_dk, eq_dv, DimConstraint::AnyPos], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    }

    match req.decay {
        DecayKind::None => {}
        DecayKind::PerHead => {
            params.push(PtxParam { name: "p_g".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
            arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_b, eq_h, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
            scalar_rules.push(ScalarParamRule::Any);
        }
        DecayKind::PerKeyDim => {
            params.push(PtxParam { name: "p_g".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
            arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(3), dims: [eq_b, eq_h, eq_dk, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
            scalar_rules.push(ScalarParamRule::Any);
        }
    }
    if req.delta_rule {
        params.push(PtxParam { name: "p_beta".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_b, eq_h, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    }
    if req.has_skip {
        params.push(PtxParam { name: "p_skip".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(1), dims: [eq_h, d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    }
    if !is_pool && spec.has_active {
        params.push(PtxParam { name: "p_active".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec {
            dtype_mask: dtype_bit(BufferDType::U8),
            rank: Some(1),
            dims: [eq_b, d_any, d_any, d_any, DimConstraint::AnyPos],
            same_dtype_as_arg: None,
        });
        scalar_rules.push(ScalarParamRule::Any);
    }

    let mut ret_specs = vec![FormalBufferSpec {
        dtype_mask: io_mask,
        rank: Some(3),
        dims: [eq_b, eq_h, eq_dv, d_any, d_any],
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
        ret_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(4), dims: [eq_slots, eq_h, eq_dk, eq_dv, DimConstraint::AnyPos], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
        // `p_state_in` and `p_state_out` are strictly disjoint (`allowed_aliases` empty):
        // the kernel copies untouched slots out-of-place and reads every batch row from the
        // immutable `p_state_in` snapshot, so conflicting fork/swap slot maps (`src=[0,0],dst=[0,1]`
        // or `src=[0,1],dst=[1,0]`) are unconditionally race-free even across buffer replays.
    } else if req.has_state_out {
        params.push(PtxParam { name: "p_state_out".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(1));
        ret_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(4), dims: [eq_b, eq_h, eq_dk, eq_dv, DimConstraint::AnyPos], same_dtype_as_arg: None });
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

    let formal_abi = FormalKernelAbi { param_roles,
    scalar_rules,
    arg_specs,
    ret_specs, scratch_specs: Vec::new(), allowed_aliases, zeroed_ret_indices: Vec::new(), required_block: [threads, 1, 1],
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
    starts: Default::default(), ptx_blake3: [0u8; 32], };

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
    let isa_plan = legalize_recurrence_request(legalize_req, facts)?;
    Ok(PlannedRecurrenceKernel {
        target_sm: spec.target_sm,
        isa_plan,
        launch_plan: Some(plan),
        tmem_columns: 0,
        threads_per_block: threads,
        formal_abi,
        kernel_name,
        params,
    })
}

fn emit_recurrence_step_core(
    spec: RecurrenceStepSpec,
    facts: NvidiaTargetFacts,
    is_pool: bool,
) -> Result<GeneratedKernel, EmitError<RecurrencePlanError>> {
    let planned = plan_recurrence_step_core(spec, facts, is_pool)?;
    let plan = planned
        .launch_plan
        .ok_or(RecurrencePlanError::TileUnsupportedOnFamily)?;
    let req = spec.req;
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
    if !is_pool && spec.has_active {
        body.push("ld.param.u64 %rd_active, [p_active];".into());
        body.push("cvta.to.global.u64 %rd_active, %rd_active;".into());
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
            emit_guarded_v4_load_f32(&mut body, "%rd_ptr", ["%f_h0", "%f_h1", "%f_h2", "%f_h3"], "PCP_LD");
            body.push("add.u64 %rd_ptr, %rd_cp_out, %rd_off;".into());
            emit_guarded_v4_store_f32(&mut body, "%rd_ptr", ["%f_h0", "%f_h1", "%f_h2", "%f_h3"], "PCP_ST");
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
        if req.has_state_in || req.has_state_out {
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
        body.push(format!("mul.wide.u32 %rd_v_off, %r_bh, {};", dv * elem_bytes));
        body.push("add.u64 %rd_vrow, %rd_v, %rd_v_off;".into());
        body.push("add.u64 %rd_orow, %rd_out, %rd_v_off;".into());
    }

    let col_done_lbl = if is_pool {
        "L_BATCH_NEXT"
    } else if spec.has_active {
        "L_STEP_DONE"
    } else {
        "L_EXIT"
    };
    if !is_pool && spec.has_active {
        // Placed after the CTA-wide `bar.sync 0` so both optional branches contain only local
        // memory/ALU ops with self-contained joins (zero cross-region jumps or barrier divergence).
        body.push("cvt.u64.u32 %rd_off, %r_b;".into());
        body.push("add.u64 %rd_ptr, %rd_active, %rd_off;".into());
        body.push("ld.global.u8 %r_act, [%rd_ptr];".into());
        body.push("setp.eq.u32 %p_inact, %r_act, 0;".into());
        body.push("@!%p_inact bra L_ACTIVE_ROW;".into());
        if vec4 {
            body.push("shl.b32 %r_j, %r_tid, 2;".into());
            match spec.io_dtype {
                ReductionIoDType::F32 => {
                    body.push("mov.f32 %f_y0, 0f00000000;".into());
                }
                ReductionIoDType::Bf16 | ReductionIoDType::F16 => {
                    body.push("mov.b32 %r_pk0, 0;".into());
                }
            }
            body.push("L_INACT_OUT:".into());
            body.push(format!("setp.ge.u32 %p_done, %r_j, {dv};"));
            body.push("@%p_done bra L_INACT_ST;".into());
            match spec.io_dtype {
                ReductionIoDType::F32 => {
                    body.push("mul.wide.u32 %rd_off, %r_j, 4;".into());
                    body.push("add.u64 %rd_ptr, %rd_orow, %rd_off;".into());
                    emit_guarded_v4_store_f32(&mut body, "%rd_ptr", ["%f_y0", "%f_y0", "%f_y0", "%f_y0"], "INACT_O");
                }
                ReductionIoDType::Bf16 | ReductionIoDType::F16 => {
                    body.push("mul.wide.u32 %rd_off, %r_j, 2;".into());
                    body.push("add.u64 %rd_ptr, %rd_orow, %rd_off;".into());
                    emit_guarded_v2_store_16(&mut body, "%rd_ptr", "%r_pk0", "%r_pk0", "INACT_O16");
                }
            }
            body.push(format!("add.u32 %r_j, %r_j, {};", threads * 4));
            body.push("bra L_INACT_OUT;".into());
        } else {
            body.push("mov.u32 %r_j, %r_tid;".into());
            body.push("mov.f32 %f_y, 0f00000000;".into());
            body.push("L_INACT_OUT:".into());
            body.push(format!("setp.ge.u32 %p_done, %r_j, {dv};"));
            body.push("@%p_done bra L_INACT_ST;".into());
            body.push(format!("mul.wide.u32 %rd_off, %r_j, {elem_bytes};"));
            body.push("add.u64 %rd_ptr, %rd_orow, %rd_off;".into());
            emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_y", spec.io_dtype);
            body.push(format!("add.u32 %r_j, %r_j, {threads};"));
            body.push("bra L_INACT_OUT;".into());
        }
        body.push("L_INACT_ST:".into());
        if req.has_state_out {
            let total_state_elems = dk * dv;
            if req.has_state_in {
                body.push("setp.eq.u64 %p_alias, %rd_sin, %rd_sout;".into());
                body.push("@%p_alias bra L_INACT_DONE;".into());
            }
            if vec4 {
                if !req.has_state_in {
                    body.push("mov.f32 %f_h0, 0f00000000;".into());
                }
                body.push("shl.b32 %r_cp, %r_tid, 2;".into());
                body.push("L_INACT_CP:".into());
                body.push(format!("setp.ge.u32 %p_cdone, %r_cp, {total_state_elems};"));
                body.push("@%p_cdone bra L_INACT_DONE;".into());
                body.push("mul.wide.u32 %rd_off, %r_cp, 4;".into());
                if req.has_state_in {
                    body.push("add.u64 %rd_ptr, %rd_sin_h, %rd_off;".into());
                    emit_guarded_v4_load_f32(&mut body, "%rd_ptr", ["%f_h0", "%f_h1", "%f_h2", "%f_h3"], "INACT_SL");
                    body.push("add.u64 %rd_ptr, %rd_sout_h, %rd_off;".into());
                    emit_guarded_v4_store_f32(&mut body, "%rd_ptr", ["%f_h0", "%f_h1", "%f_h2", "%f_h3"], "INACT_SS");
                } else {
                    body.push("add.u64 %rd_ptr, %rd_sout_h, %rd_off;".into());
                    emit_guarded_v4_store_f32(&mut body, "%rd_ptr", ["%f_h0", "%f_h0", "%f_h0", "%f_h0"], "INACT_SZ");
                }
                body.push(format!("add.u32 %r_cp, %r_cp, {};", threads * 4));
                body.push("bra L_INACT_CP;".into());
            } else {
                if !req.has_state_in {
                    body.push("mov.f32 %f_h, 0f00000000;".into());
                }
                body.push("mov.u32 %r_cp, %r_tid;".into());
                body.push("L_INACT_CP:".into());
                body.push(format!("setp.ge.u32 %p_cdone, %r_cp, {total_state_elems};"));
                body.push("@%p_cdone bra L_INACT_DONE;".into());
                body.push("mul.wide.u32 %rd_off, %r_cp, 4;".into());
                if req.has_state_in {
                    body.push("add.u64 %rd_ptr, %rd_sin_h, %rd_off;".into());
                    body.push("ld.global.f32 %f_h, [%rd_ptr];".into());
                }
                body.push("add.u64 %rd_ptr, %rd_sout_h, %rd_off;".into());
                body.push("st.global.f32 [%rd_ptr], %f_h;".into());
                body.push(format!("add.u32 %r_cp, %r_cp, {threads};"));
                body.push("bra L_INACT_CP;".into());
            }
        }
        body.push("L_INACT_DONE:".into());
        body.push("L_ACTIVE_ROW:".into());
        body.push("@%p_inact bra L_STEP_DONE;".into());
    }
    if vec4 {
        // Coalesced `LDG.E.128` 4-column FP32 state path (`dv % 4 == 0`).
        body.push("shl.b32 %r_j, %r_tid, 2;".into());
        body.push("L_COL:".into());
        body.push(format!("setp.ge.u32 %p_done, %r_j, {dv};"));
        body.push(format!("@%p_done bra {col_done_lbl};"));
        if matches!(spec.io_dtype, ReductionIoDType::F32) {
            body.push("mul.wide.u32 %rd_off, %r_j, 4;".into());
            body.push("add.u64 %rd_ptr, %rd_vrow, %rd_off;".into());
            emit_guarded_v4_load_f32(&mut body, "%rd_ptr", ["%f_v0", "%f_v1", "%f_v2", "%f_v3"], "ACT_V");
        } else {
            for lane in 0..4u32 {
                body.push(format!("add.u32 %r_jc, %r_j, {lane};"));
                body.push(format!("mul.wide.u32 %rd_off, %r_jc, {elem_bytes};"));
                body.push("add.u64 %rd_ptr, %rd_vrow, %rd_off;".into());
                emit_scalar_load_to_f32(&mut body, &format!("%f_v{lane}"), "%rd_ptr", spec.io_dtype);
            }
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
                emit_guarded_v4_load_f32(&mut body, "%rd_ptr", ["%f_h0", "%f_h1", "%f_h2", "%f_h3"], "P1_H");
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
            emit_guarded_v4_load_f32(&mut body, "%rd_ptr", ["%f_h0", "%f_h1", "%f_h2", "%f_h3"], "P2P_H");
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
            emit_guarded_v4_load_f32(&mut body, "%rd_ptr", ["%f_h0", "%f_h1", "%f_h2", "%f_h3"], "P2S_H");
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
            emit_guarded_v4_store_f32(&mut body, "%rd_ptr", ["%f_h0", "%f_h1", "%f_h2", "%f_h3"], "P2P_ST");
            body.push("L_P2_ST_DONE:".into());
        } else if req.has_state_out {
            body.push("add.u64 %rd_ptr, %rd_sout_h, %rd_off;".into());
            emit_guarded_v4_store_f32(&mut body, "%rd_ptr", ["%f_h0", "%f_h1", "%f_h2", "%f_h3"], "P2S_ST");
        }
        body.push("add.u32 %r_saddr, %r_q_base, %r_soff;".into());
        body.push("ld.shared.f32 %f_qv, [%r_saddr];".into());
        for lane in 0..4u32 {
            body.push(format!("fma.rn.f32 %f_y{lane}, %f_qv, %f_h{lane}, %f_y{lane};"));
        }
        body.push("add.u32 %r_i, %r_i, 1;".into());
        body.push("bra L_P2;".into());
        body.push("L_P2E:".into());

        if req.has_skip {
            for lane in 0..4u32 {
                body.push(format!("fma.rn.f32 %f_y{lane}, %f_skip, %f_v{lane}, %f_y{lane};"));
            }
        }
        match spec.io_dtype {
            ReductionIoDType::F32 => {
                body.push("mul.wide.u32 %rd_off, %r_j, 4;".into());
                body.push("add.u64 %rd_ptr, %rd_orow, %rd_off;".into());
                emit_guarded_v4_store_f32(&mut body, "%rd_ptr", ["%f_y0", "%f_y1", "%f_y2", "%f_y3"], "ACT_OF");
            }
            ReductionIoDType::Bf16 => {
                body.push("cvt.rn.bf16x2.f32 %r_pk0, %f_y1, %f_y0;".into());
                body.push("cvt.rn.bf16x2.f32 %r_pk1, %f_y3, %f_y2;".into());
                body.push("mul.wide.u32 %rd_off, %r_j, 2;".into());
                body.push("add.u64 %rd_ptr, %rd_orow, %rd_off;".into());
                emit_guarded_v2_store_16(&mut body, "%rd_ptr", "%r_pk0", "%r_pk1", "ACT_OB");
            }
            ReductionIoDType::F16 => {
                body.push("cvt.rn.f16x2.f32 %r_pk0, %f_y1, %f_y0;".into());
                body.push("cvt.rn.f16x2.f32 %r_pk1, %f_y3, %f_y2;".into());
                body.push("mul.wide.u32 %rd_off, %r_j, 2;".into());
                body.push("add.u64 %rd_ptr, %rd_orow, %rd_off;".into());
                emit_guarded_v2_store_16(&mut body, "%rd_ptr", "%r_pk0", "%r_pk1", "ACT_OH");
            }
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
    } else if spec.has_active {
        body.push("L_STEP_DONE:".into());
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
                "%p_bdone", "%p_inact", "%p_alias", "%p_al",
            ],
        ),
        PtxRegDecl::named(PtxType::B16, &["%h0"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::B32, &["%r_pk0", "%r_pk1"]),
        PtxRegDecl::named(PtxType::S32, &["%s_src", "%s_dst", "%s_chk"]),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_BH", "%r_B", "%r_nslots", "%r_tid", "%r_bh", "%r_h", "%r_b", "%r_slot",
                "%r_cb", "%r_cp", "%r_sh_cp", "%r_src_u", "%r_dst_u", "%r_sh", "%r_dh",
                "%r_smem_base", "%r_q_base", "%r_k_base", "%r_g_base", "%r_i", "%r_j", "%r_jc",
                "%r_soff", "%r_saddr", "%r_idx", "%r_cvt", "%r_act", "%r_al",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_q", "%rd_k", "%rd_v", "%rd_sin", "%rd_src_slots", "%rd_dst_slots", "%rd_g",
                "%rd_beta", "%rd_skip", "%rd_active", "%rd_out", "%rd_sout", "%rd_cp_in",
                "%rd_cp_out", "%rd_smem", "%rd_qk_off",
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

    finalize_planned_recurrence_kernel(
        Emitter::RecurrenceStep,
        facts,
        planned,
        2,
        Some("smem_rst".into()),
        reg_decls,
        body,
    )
}
/// Emits reverse state-carry backward kernel for GDN / KDA / SSD / GLA (both linear and delta-rule):
/// Given pre-step forward states `h_states[BH, T, Dk*Dv]` (`H_{t-1}`), `dO[BH, T, Dv]`, optional
/// upstream terminal state gradient `p_dh_final[BH, Dk*Dv]` (`has_state_out=true`), optional log2
/// decay `g`, optional `beta[BH, T]` (`delta_rule=true`), and optional `skip[H]` (`has_skip=true`),
/// computes exact `dQ[BH, T, Dk]`, `dK[BH, T, Dk]`, `dV[BH, T, Dv]`, `dH0[BH, Dk*Dv]`, optional `dG`,
/// optional `d_beta[BH, T]`, and optional zero-atomic `d_skip[BH]` in reverse time across `sm_80`..`sm_120a`.
pub fn emit_recurrence_bwd_ptx(
    spec: RecurrenceStepSpec,
) -> Result<GeneratedKernel, EmitError<RecurrencePlanError>> {
    let facts =
        NvidiaTargetFacts::for_sm(spec.target_sm).map_err(RecurrencePlanError::Legalize)?;
    emit_recurrence_bwd_ptx_with_facts(spec, facts)
}

/// Plans reverse state-carry recurrence backward kernel against explicit hardware `facts`
/// without emitting PTX or running `audit_protocol`.
pub fn plan_recurrence_bwd_with_facts(
    spec: RecurrenceStepSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRecurrenceKernel, RecurrencePlanError> {
    if !matches!(spec.req.kind, RecurrenceKernelKind::RecurrentBackward) || spec.has_active {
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
    let threads = plan.threads_per_block;
    let dk = req.key_dim;
    let dv = req.value_dim;
    let heads = req.num_heads;
    let smem_bytes = plan.smem_bytes;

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
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [DimConstraint::MultipleOf(heads), d_any, DimConstraint::Fixed(dk), d_any, d_any], same_dtype_as_arg: None },
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [eq_bh, eq_t, eq_dk, d_any, d_any], same_dtype_as_arg: Some(0) },
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [eq_bh, eq_t, DimConstraint::Fixed(dv), d_any, d_any], same_dtype_as_arg: Some(0) },
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [eq_bh, eq_t, eq_dv, d_any, d_any], same_dtype_as_arg: Some(0) },
        FormalBufferSpec { dtype_mask: f32_mask, rank: Some(3), dims: [eq_bh, eq_t, DimConstraint::Fixed(state_elems), d_any, d_any], same_dtype_as_arg: None },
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
        arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_bh, DimConstraint::Fixed(state_elems), d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    }

    match req.decay {
        DecayKind::None => {}
        DecayKind::PerHead => {
            params.push(PtxParam { name: "p_g".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
            arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_bh, eq_t, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
            scalar_rules.push(ScalarParamRule::Any);
        }
        DecayKind::PerKeyDim => {
            params.push(PtxParam { name: "p_g".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
            arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(3), dims: [eq_bh, eq_t, eq_dk, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
            scalar_rules.push(ScalarParamRule::Any);
        }
    }
    if req.delta_rule {
        params.push(PtxParam { name: "p_beta".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_bh, eq_t, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    }
    if req.has_skip {
        params.push(PtxParam { name: "p_skip".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(1), dims: [DimConstraint::Fixed(heads), d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    }

    let mut ret_specs = vec![
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [eq_bh, eq_t, eq_dk, d_any, d_any], same_dtype_as_arg: Some(0) },
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [eq_bh, eq_t, eq_dk, d_any, d_any], same_dtype_as_arg: Some(0) },
        FormalBufferSpec { dtype_mask: io_mask, rank: Some(3), dims: [eq_bh, eq_t, eq_dv, d_any, d_any], same_dtype_as_arg: Some(0) },
        FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_bh, DimConstraint::Fixed(state_elems), d_any, d_any, d_any], same_dtype_as_arg: None },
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
            ret_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_bh, eq_t, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
            scalar_rules.push(ScalarParamRule::Any);
        }
        DecayKind::PerKeyDim => {
            params.push(PtxParam { name: "p_dg".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
            ret_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(3), dims: [eq_bh, eq_t, eq_dk, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
            scalar_rules.push(ScalarParamRule::Any);
        }
    }
    if req.delta_rule {
        params.push(PtxParam { name: "p_dbeta".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
        ret_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_bh, eq_t, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    }
    if req.has_skip {
        params.push(PtxParam { name: "p_dskip".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(ret_specs.len() as u8));
        ret_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(1), dims: [eq_bh, d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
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

    let formal_abi = FormalKernelAbi { param_roles,
    scalar_rules,
    arg_specs,
    ret_specs, scratch_specs: Vec::new(), allowed_aliases, zeroed_ret_indices: Vec::new(), required_block: [threads, 1, 1],
    required_cluster: [1, 1, 1],
    grid_rules: [
        GridDimRule::EqArgDim { arg: 0, dim: 0 },
        GridDimRule::Fixed(1),
        GridDimRule::Fixed(1),
    ],
    smem_bytes,
    subbyte_fp4: false,
    tma_expectations: Vec::new(),
    starts: Default::default(), ptx_blake3: [0u8; 32], };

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
    let isa_plan = legalize_recurrence_request(legalize_req, facts)?;
    Ok(PlannedRecurrenceKernel {
        target_sm: spec.target_sm,
        isa_plan,
        launch_plan: Some(plan),
        tmem_columns: 0,
        threads_per_block: threads,
        formal_abi,
        kernel_name,
        params,
    })
}

/// Emits reverse state-carry recurrence backward kernel against explicit hardware `facts`
/// (validating `facts.target_sm == spec.target_sm` so custom SMEM/SM limits are honored).
pub fn emit_recurrence_bwd_ptx_with_facts(
    spec: RecurrenceStepSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RecurrencePlanError>> {
    let planned = plan_recurrence_bwd_with_facts(spec, facts)?;
    let plan = planned
        .launch_plan
        .ok_or(RecurrencePlanError::TileUnsupportedOnFamily)?;
    let req = spec.req;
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
    let ex2 = if req.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };
    let state_elems = dk * dv;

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
    let u_base_reg = if req.delta_rule { "%r_u_base" } else { "%r_v_base" };
    let vec4_bwd = dv.is_multiple_of(4);
    body.push("mov.u32 %r_j, 0;".into());
    body.push("L_RJ:".into());
    body.push(".pragma \"nounroll\";".into());
    body.push(format!("setp.ge.u32 %p_jdone, %r_j, {dv};"));
    body.push("@%p_jdone bra L_RJE;".into());
    if vec4_bwd {
        body.push("shl.b32 %r_joff, %r_j, 2;".into());
        body.push("add.u32 %r_saddr, %r_do_base, %r_joff;".into());
        for lane in 0..4u32 {
            let off = lane * 4;
            if off == 0 {
                body.push("ld.shared.f32 %f_dov0, [%r_saddr];".into());
            } else {
                body.push(format!("ld.shared.f32 %f_dov{lane}, [%r_saddr + {off}];"));
            }
        }
        body.push(format!("add.u32 %r_saddr, {u_base_reg}, %r_joff;"));
        for lane in 0..4u32 {
            let off = lane * 4;
            if off == 0 {
                body.push("ld.shared.f32 %f_vv0, [%r_saddr];".into());
            } else {
                body.push(format!("ld.shared.f32 %f_vv{lane}, [%r_saddr + {off}];"));
            }
        }
        body.push(format!("mad.lo.u32 %r_idx, %r_i, {dv}, %r_j;"));
        body.push("mul.wide.u32 %rd_off, %r_idx, 4;".into());
        body.push("add.u64 %rd_ptr, %rd_hrow, %rd_off;".into());
        emit_guarded_v4_load_f32(&mut body, "%rd_ptr", ["%f_h0", "%f_h1", "%f_h2", "%f_h3"], "B1_H");
        body.push("add.u64 %rd_ptr, %rd_dh_h, %rd_off;".into());
        emit_guarded_v4_load_f32(&mut body, "%rd_ptr", ["%f_dh0", "%f_dh1", "%f_dh2", "%f_dh3"], "B1_DH");
        for lane in 0..4u32 {
            body.push(format!("mul.f32 %f_h{lane}, %f_h{lane}, %f_dec;"));
            body.push(format!("fma.rn.f32 %f_tmp, %f_kv, %f_vv{lane}, %f_h{lane};"));
            body.push(format!("fma.rn.f32 %f_dq, %f_tmp, %f_dov{lane}, %f_dq;"));
            body.push(format!("fma.rn.f32 %f_dh{lane}, %f_qv, %f_dov{lane}, %f_dh{lane};"));
            if !req.delta_rule {
                body.push(format!("fma.rn.f32 %f_dk, %f_dh{lane}, %f_vv{lane}, %f_dk;"));
                if !matches!(req.decay, DecayKind::None) {
                    body.push(format!("fma.rn.f32 %f_dgi, %f_h{lane}, %f_dh{lane}, %f_dgi;"));
                }
            }
        }
        emit_guarded_v4_store_f32(&mut body, "%rd_ptr", ["%f_dh0", "%f_dh1", "%f_dh2", "%f_dh3"], "B1_ST");
        body.push("add.u32 %r_j, %r_j, 4;".into());
    } else {
        body.push("shl.b32 %r_joff, %r_j, 2;".into());
        body.push("add.u32 %r_saddr, %r_do_base, %r_joff;".into());
        body.push("ld.shared.f32 %f_dov, [%r_saddr];".into());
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
    }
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
        if vec4_bwd {
            body.push("shl.b32 %r_joff, %r_j, 2;".into());
            body.push("add.u32 %r_saddr, %r_u_base, %r_joff;".into());
            for lane in 0..4u32 {
                let off = lane * 4;
                if off == 0 {
                    body.push("ld.shared.f32 %f_vv0, [%r_saddr];".into());
                } else {
                    body.push(format!("ld.shared.f32 %f_vv{lane}, [%r_saddr + {off}];"));
                }
            }
            body.push("add.u32 %r_saddr, %r_v_base, %r_joff;".into());
            for lane in 0..4u32 {
                let off = lane * 4;
                if off == 0 {
                    body.push("ld.shared.f32 %f_dov0, [%r_saddr];".into());
                } else {
                    body.push(format!("ld.shared.f32 %f_dov{lane}, [%r_saddr + {off}];"));
                }
            }
            body.push(format!("mad.lo.u32 %r_idx, %r_i, {dv}, %r_j;"));
            body.push("mul.wide.u32 %rd_off, %r_idx, 4;".into());
            body.push("add.u64 %rd_ptr, %rd_hrow, %rd_off;".into());
            emit_guarded_v4_load_f32(&mut body, "%rd_ptr", ["%f_h0", "%f_h1", "%f_h2", "%f_h3"], "B3_H");
            body.push("add.u64 %rd_ptr, %rd_dh_h, %rd_off;".into());
            emit_guarded_v4_load_f32(&mut body, "%rd_ptr", ["%f_dh0", "%f_dh1", "%f_dh2", "%f_dh3"], "B3_DH");
            for lane in 0..4u32 {
                body.push(format!("mul.f32 %f_h{lane}, %f_h{lane}, %f_dec;"));
                body.push(format!("fma.rn.f32 %f_dk, %f_dh{lane}, %f_vv{lane}, %f_dk;"));
                body.push(format!("neg.f32 %f_tmp, %f_dov{lane};"));
                body.push(format!("fma.rn.f32 %f_dk, %f_h{lane}, %f_tmp, %f_dk;"));
                body.push(format!("fma.rn.f32 %f_dh{lane}, %f_kv, %f_tmp, %f_dh{lane};"));
                if !matches!(req.decay, DecayKind::None) {
                    body.push(format!("fma.rn.f32 %f_dgi, %f_h{lane}, %f_dh{lane}, %f_dgi;"));
                }
                body.push(format!("mul.f32 %f_dh{lane}, %f_dh{lane}, %f_dec;"));
            }
            emit_guarded_v4_store_f32(&mut body, "%rd_ptr", ["%f_dh0", "%f_dh1", "%f_dh2", "%f_dh3"], "B3_ST");
            body.push("add.u32 %r_j, %r_j, 4;".into());
        } else {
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
        }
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
            &[
                "%p_oob", "%p_done", "%p_idone", "%p_jdone", "%p_t0", "%p_lane0", "%p_w0", "%p_inw",
                "%p_al",
            ],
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
                "%r_cvt", "%r_al",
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
                "%f_vv", "%f_vv0", "%f_vv1", "%f_vv2", "%f_vv3", "%f_dov", "%f_dov0", "%f_dov1",
                "%f_dov2", "%f_dov3", "%f_dq", "%f_dk", "%f_h", "%f_h0", "%f_h1", "%f_h2",
                "%f_h3", "%f_dh", "%f_dh0", "%f_dh1", "%f_dh2", "%f_dh3", "%f_dv", "%f_dec",
                "%f_vhat", "%f_dgi", "%f_dg_acc", "%f_db_acc", "%f_shfl", "%f_wacc",
            ],
        ),
    ];

    finalize_planned_recurrence_kernel(
        Emitter::RecurrenceStepBackward,
        facts,
        planned,
        2,
        Some("smem_rbwd".into()),
        reg_decls,
        body,
    )
}

/// Channel ordering of `[V, Q, K]` inside the pre-conv token tensor `[rows, S, C]` and history
/// tensor `[rows, K_conv - 1, C]` (matches `dew.nn.kernels.recurrence.conv_pieces`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvChannelOrder {
    Qkv,
    Vqk,
    Kqv,
    Qvk,
    Kvq,
    /// Mamba-2's `x, B, C`.
    Vkq,
}

impl ConvChannelOrder {
    pub const ALL: [Self; 6] = [Self::Qkv, Self::Vqk, Self::Kqv, Self::Qvk, Self::Kvq, Self::Vkq];

    pub const fn tag(self) -> &'static str {
        match self {
            Self::Qkv => "qkv",
            Self::Vqk => "vqk",
            Self::Kqv => "kqv",
            Self::Qvk => "qvk",
            Self::Kvq => "kvq",
            Self::Vkq => "vkq",
        }
    }

    pub fn from_str_name(s: &str) -> Result<Self, String> {
        Self::ALL
            .into_iter()
            .find(|order| order.tag() == s)
            .ok_or_else(|| format!("unknown ConvChannelOrder {s:?} (expected a permutation of 'qkv')"))
    }

    /// The queries', keys' and values' first channels in a token laid in this order, the queries and keys
    /// `key_width` channels each and the values `value_width` (whose sum the caller has found to fit).
    pub const fn offsets(self, key_width: u32, value_width: u32) -> (u32, u32, u32) {
        let (k, v) = (key_width, value_width);
        match self {
            Self::Qkv => (0, k, 2 * k),
            Self::Vqk => (v, v + k, 0),
            Self::Kqv => (k, 0, 2 * k),
            Self::Qvk => (0, k + v, k),
            Self::Kvq => (k + v, 0, k),
            Self::Vkq => (v + k, v, 0),
        }
    }
}

/// The state a staged step's readout reads, each token's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StagedReadout {
    /// The state after the token's update, `q^T S'` (the gated delta rule's, Mamba-2's).
    After,
    /// The state entering the token, `q^T S` (RWKV6's).
    Before,
    /// The state after the update less the token's own write, `(g q)^T S` (Mamba-3's).
    Apart,
}

impl StagedReadout {
    pub const ALL: [Self; 3] = [Self::After, Self::Before, Self::Apart];

    pub const fn tag(self) -> &'static str {
        match self {
            Self::After => "after",
            Self::Before => "before",
            Self::Apart => "apart",
        }
    }

    pub fn from_str_name(s: &str) -> Result<Self, String> {
        Self::ALL
            .into_iter()
            .find(|readout| readout.tag() == s)
            .ok_or_else(|| format!("unknown StagedReadout {s:?} (expected 'after', 'before' or 'apart')"))
    }
}

/// Complete specification for single-launch multi-token SMEM-resident speculative verify
/// (`emit_recurrence_step_staged_ptx`, `rime.recurrence_step_staged`, `S >= 1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecurrenceStagedStepSpec {
    pub target_sm: TargetSm,
    pub io_dtype: ReductionIoDType,
    pub state_dtype: ReductionIoDType,
    pub hist_dtype: ReductionIoDType,
    /// Element dtype of optional conv1d `taps` (`io_dtype` or `F32`; must match ABI operand).
    pub taps_dtype: ReductionIoDType,
    /// Element dtype of optional conv1d `cbias` (`io_dtype` or `F32`; must match ABI operand).
    pub cbias_dtype: ReductionIoDType,
    /// Element dtype of optional Gated RMSNorm `out_weight` (`io_dtype` or `F32`; must match ABI operand).
    pub out_weight_dtype: ReductionIoDType,
    pub req: RecurrencePlanRequest,
    /// Number of key/query heads `Hk` dividing `Hv = req.num_heads` (for GQA conv sharing).
    pub key_heads: u32,
    pub conv_order: ConvChannelOrder,
    /// When `true`, accepts `active: S32[rows, S]` (inactive tokens emit zeros & leave state/history unchanged).
    pub has_active: bool,
    /// When `true`, applies L2 normalization (`eps = 1e-6`) to Q and K before the delta update.
    pub qk_l2norm: bool,
    /// Exact IEEE-754 F32 bits for query scale (use `1.0f32.to_bits()` for unscaled; `0.0f32.to_bits()` scales by 0).
    pub q_scale_bits: u32,
    /// When `true`, applies fused Gated RMSNorm (`gate: [rows, S, Hv, Dv]`, `out_weight: [Dv]`).
    pub has_gated_rmsnorm: bool,
    /// `false` = `rmsnorm(y) * silu(gate)` (GDN), `true` = `rmsnorm(y * silu(gate))`.
    pub gate_first: bool,
    /// Exact IEEE-754 F32 bits for Gated RMSNorm epsilon (use `1e-6f32.to_bits()` for default; `0.0f32.to_bits()` adds 0).
    pub norm_eps_bits: u32,
    /// When `true`, rounds pre-norm readout to `io_dtype` before Gated RMSNorm statistics.
    pub norm_round_in: bool,
    /// When `true` and `state_dtype == Bf16`, applies Dew's deterministic salted stochastic BF16 rounding.
    pub stochastic_bf16_state: bool,
    /// When `true`, writes the state and the conv history once, after the call's last token
    /// (`state_out: [rows, Hv, Dk, Dv]`, `held_out: [rows, K-1, C]`): what a speculative verify or its commit
    /// keeps, where `false` writes them after every token (`[S, rows, ...]`).
    pub last_only: bool,
    /// When `false`, writes no `out` and runs no output norm: a fold of a row's accepted tokens, which keeps
    /// their state (and history) alone. `has_gated_rmsnorm` needs an output.
    pub has_output: bool,
    /// The output's dtype: `io_dtype`'s, or another (an fp32 output of bf16 tokens, which a norm after the
    /// launch reads unrounded: a norm over several heads).
    pub out_dtype: ReductionIoDType,
    /// When `true`, reads a write gate `beta: F32[rows, S, Hv]` without the delta rule, `S' = D S + beta k v^T`
    /// (Mamba-2's step `dt`); the delta rule reads one always.
    pub has_write_gate: bool,
    /// The state the readout reads.
    pub readout: StagedReadout,
    /// When `true`, reads `own: F32[Hv, Dk]` and adds the token's own write weighted a key dimension to the
    /// output, `(q * own)^T ((beta k) c^T)`, which is `(sum_k q own beta k) c` (RWKV6's bonus `u`).
    pub has_own: bool,
    /// The gated norm's gate activation (the gated delta rule's silu, Kimi delta attention's sigmoid).
    pub gate_activation: GateActivation,
    /// When `true`, the gated norm rounds its normalized rows to `out_dtype` before the weight, taken in
    /// that dtype, multiplies them, the product rounded again (Mamba-2's `MambaRMSNormGated`).
    pub norm_rounded: bool,
    /// Where the decay and the write gate come from (`StepGates`).
    pub gates: StepGates,
}

/// Where a step's decay and write gate come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepGates {
    /// Formed before the launch: `g`, the base-2 log decay (`F32 [rows, S, Hv]`, a key dimension's `[rows, S,
    /// Hv, Dk]`), and `beta`, the write gate (`F32 [rows, S, Hv]`).
    Given,
    /// Formed in the launch from their pre-activations by the gate law (`GateLaw`): `gate` (`[rows, S, Hv]`, a
    /// key dimension's `[rows, S, Hv, Dk]`, the tokens' dtype), `log_a` (`F32 [Hv]`), `gbias` (`F32 [Hv]`, a key
    /// dimension's `[Hv, Dk]`) and, a sigmoid write gate's, `beta`'s pre-activation (`[rows, S, Hv]`, the tokens'
    /// dtype).
    Law(GateLaw),
    /// A rated decay (Mamba-2's): `rate` (`F32 [Hv]`, at most zero) times the write gate `beta` (`F32 [rows, S,
    /// Hv]`), the decay's log a head's.
    Rated,
}

impl StepGates {
    /// Whether the launch reads a `beta` operand where it writes through a gate: all but a law whose write gate
    /// is its step.
    pub const fn reads_beta(self) -> bool {
        !matches!(self, StepGates::Law(GateLaw { write_step: true, .. }))
    }

    /// How many operands the launch forms its decay and write gate from: a law's pre-activation, `log_a` and
    /// bias, or a given decay or rate, where it decays (`decayed`); a write gate where it writes through one
    /// (`writes`) and reads it (`reads_beta`).
    pub const fn operands(self, decayed: bool, writes: bool) -> usize {
        let decay = if !decayed {
            0
        } else if matches!(self, StepGates::Law(_)) {
            3
        } else {
            1
        };
        decay + (writes && self.reads_beta()) as usize
    }

    /// The kernel name's tag of the gates' form.
    fn tag(self) -> String {
        match self {
            StepGates::Given => String::new(),
            StepGates::Rated => "rated".into(),
            StepGates::Law(law) => {
                let mut tag = String::from("gl");
                if let Some(bound) = law.bound_bits {
                    tag.push_str(&format!("b{bound:08x}"));
                }
                if let Some(lower) = law.lower_bits {
                    tag.push_str(&format!("lo{lower:08x}"));
                }
                if let Some(upper) = law.upper_bits {
                    tag.push_str(&format!("hi{upper:08x}"));
                }
                if law.write_step {
                    tag.push_str("ws");
                }
                tag.push_str(&format!("d{}", law.dtype.tag()));
                tag
            }
        }
    }
}

/// The gate law (Dew's `gate_law`): the log decay `-exp(log_a) softplus(gate + gbias)`, the softplus step held
/// within its limits where given (Mamba-2's `dt_limit`, either end open), or `bound sigmoid(exp(log_a) (gate +
/// gbias))` where bounded (Kimi's, a negative bound, its step unclipped); the write gate `sigmoid(beta)`, or the
/// step itself (Mamba-2's `dt`). The softplus is `max(x, 0) + log1p(exp(-|x|))`, exact to its working precision
/// over the whole range (torch's `x` past 20, which it rounds to). The pre-activations are read in `dtype`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GateLaw {
    /// The bound's bits, a bounded decay's.
    pub bound_bits: Option<u32>,
    /// The step's lower limit's bits, where it has one.
    pub lower_bits: Option<u32>,
    /// The step's upper limit's bits, where it has one.
    pub upper_bits: Option<u32>,
    /// Whether the write gate is the step.
    pub write_step: bool,
    /// The pre-activations' dtype (`gate`, a sigmoid write gate's `beta`): the tokens' or another (a projection
    /// kept in fp32).
    pub dtype: ReductionIoDType,
}

impl GateLaw {
    /// Whether its options state a law: a bound negative, its step unclipped and its write gate a sigmoid's; a
    /// limit finite, the lower no greater than the upper.
    pub fn check(&self) -> Result<(), String> {
        let (bound, lower, upper) = (
            self.bound_bits.map(f32::from_bits),
            self.lower_bits.map(f32::from_bits),
            self.upper_bits.map(f32::from_bits),
        );
        if let Some(bound) = bound
            && (!(bound < 0.0 && bound.is_finite()) || lower.is_some() || upper.is_some() || self.write_step)
        {
            return Err(format!(
                "a bounded decay's bound is negative, its step unclipped and its write gate a sigmoid's, not bound \
                 {bound}, limits {lower:?} to {upper:?}, write_step {}",
                self.write_step
            ));
        }
        let finite = |limit: Option<f32>| limit.is_none_or(f32::is_finite);
        if !finite(lower) || !finite(upper) || lower.zip(upper).is_some_and(|(lo, hi)| lo > hi) {
            return Err(format!("a step's limits are finite, the lower no greater, not {lower:?} to {upper:?}"));
        }
        Ok(())
    }
}

impl StepGates {
    /// The gates a call's options state (its form `given`, `law` or `rated`, and a law's options: its `bound`,
    /// the `lower` and `upper` limits of its step, `write_step` and its pre-activations' `dtype`, the `tokens'`
    /// where none), the one reading of them every entry takes (the XLA plan's attributes, the Python emitter's
    /// arguments); or why they state none: a given or rated decay takes none of a law's options; a bound is
    /// negative, its step unclipped and its write gate a sigmoid's; a limit is finite, the lower no greater.
    pub fn from_options(
        form: &str,
        bound: Option<f32>,
        lower: Option<f32>,
        upper: Option<f32>,
        write_step: bool,
        dtype: Option<ReductionIoDType>,
        tokens: ReductionIoDType,
    ) -> Result<Self, String> {
        let lawful = bound.is_some() || lower.is_some() || upper.is_some() || write_step || dtype.is_some();
        match form {
            "given" | "rated" if lawful => Err(format!("{form} gates take none of a law's options")),
            "given" => Ok(StepGates::Given),
            "rated" => Ok(StepGates::Rated),
            "law" => {
                let law = GateLaw {
                    bound_bits: bound.map(f32::to_bits),
                    lower_bits: lower.map(f32::to_bits),
                    upper_bits: upper.map(f32::to_bits),
                    write_step,
                    dtype: dtype.unwrap_or(tokens),
                };
                law.check().map(|()| StepGates::Law(law))
            }
            other => Err(format!("gates {other:?}: given, law or rated")),
        }
    }
}

/// `log2(e)`, a natural exponent's `2^(x log2 e)`.
const LOG2_E_BITS: u32 = 0x3fb8_aa3b;

/// `ln(2)`, a base-2 logarithm's natural one.
const LN_2_BITS: u32 = 0x3f31_7218;

/// `value = sigmoid(value)`, `1 / (1 + exp(-value))`, through one `ex2` and one reciprocal.
fn emit_sigmoid(body: &mut Vec<String>, value: &str, ex2: &str) {
    body.push(format!("mul.f32 %f_gl, {value}, 0f{:08x};", (-std::f32::consts::LOG2_E).to_bits()));
    body.push(format!("{ex2} %f_gl, %f_gl;"));
    body.push("add.f32 %f_gl, %f_gl, 0f3f800000;".into());
    body.push(format!("rcp.approx.f32 {value}, %f_gl;"));
}

/// The gate law (`GateLaw`) of the pre-activation `pre` (`gate + gbias`) at the head's rate `%f_rate` (`exp(log_a)`):
/// the decay `exp(log decay)` into `decay`, and the softplus step into `%f_step` where the law takes one.
fn emit_gate_law(body: &mut Vec<String>, law: GateLaw, pre: &str, decay: &str, ex2: &str) {
    match law.bound_bits {
        Some(bound) => {
            body.push(format!("mul.f32 %f_step, %f_rate, {pre};"));
            emit_sigmoid(body, "%f_step", ex2);
            body.push(format!("mul.f32 %f_gl, %f_step, 0f{bound:08x};"));
        }
        None => {
            // The softplus `max(x, 0) + log1p(y)`, `y = exp(-|x|)` in (0, 1]: `log1p(y)` is `y` where `1 + y` rounds
            // to one, else `log(1 + y) y / ((1 + y) - 1)`, the rounding of `1 + y` cancelled (Goldberg), so a step
            // `exp(x)` far below one (Mamba-2's `dt` at `x = -17`) is held to its precision, never zero.
            body.push(format!("abs.f32 %f_gl, {pre};"));
            body.push(format!("mul.f32 %f_gl, %f_gl, 0f{:08x};", (-std::f32::consts::LOG2_E).to_bits()));
            body.push(format!("{ex2} %f_gl, %f_gl;"));
            body.push("add.f32 %f_lu, %f_gl, 0f3f800000;".into());
            body.push("sub.f32 %f_du, %f_lu, 0f3f800000;".into());
            body.push("lg2.approx.f32 %f_lu, %f_lu;".into());
            body.push(format!("mul.f32 %f_lu, %f_lu, 0f{LN_2_BITS:08x};"));
            body.push("setp.eq.f32 %p_gl, %f_du, 0f00000000;".into());
            body.push("@!%p_gl div.approx.f32 %f_du, %f_gl, %f_du;".into());
            body.push("@!%p_gl mul.f32 %f_gl, %f_lu, %f_du;".into());
            body.push(format!("max.f32 %f_step, {pre}, 0f00000000;"));
            body.push("add.f32 %f_step, %f_step, %f_gl;".into());
            if let Some(lower) = law.lower_bits {
                body.push(format!("max.f32 %f_step, %f_step, 0f{lower:08x};"));
            }
            if let Some(upper) = law.upper_bits {
                body.push(format!("min.f32 %f_step, %f_step, 0f{upper:08x};"));
            }
            body.push("mul.f32 %f_gl, %f_rate, %f_step;".into());
            body.push("neg.f32 %f_gl, %f_gl;".into());
        }
    }
    body.push(format!("mul.f32 %f_gl, %f_gl, 0f{LOG2_E_BITS:08x};"));
    body.push(format!("{ex2} {decay}, %f_gl;"));
}

fn emit_shared_load_to_f32(
    body: &mut Vec<String>,
    dst_f32: &str,
    addr_u32: &str,
    dtype: ReductionIoDType,
) {
    match dtype {
        ReductionIoDType::F32 => {
            body.push(format!("ld.shared.f32 {dst_f32}, [{addr_u32}];"));
        }
        ReductionIoDType::Bf16 => {
            body.push(format!("ld.shared.u16 %uh0, [{addr_u32}];"));
            body.push("cvt.u32.u16 %r_cvt, %uh0;".into());
            body.push("shl.b32 %r_cvt, %r_cvt, 16;".into());
            body.push(format!("mov.b32 {dst_f32}, %r_cvt;"));
        }
        ReductionIoDType::F16 => {
            body.push(format!("ld.shared.b16 %h0, [{addr_u32}];"));
            body.push(format!("cvt.f32.f16 {dst_f32}, %h0;"));
        }
    }
}

fn emit_shared_store_from_f32(
    body: &mut Vec<String>,
    src_f32: &str,
    addr_u32: &str,
    dtype: ReductionIoDType,
) {
    match dtype {
        ReductionIoDType::F32 => {
            body.push(format!("st.shared.f32 [{addr_u32}], {src_f32};"));
        }
        ReductionIoDType::Bf16 => {
            body.push(format!("cvt.rn.bf16.f32 %h0, {src_f32};"));
            body.push(format!("st.shared.b16 [{addr_u32}], %h0;"));
        }
        ReductionIoDType::F16 => {
            body.push(format!("cvt.rn.f16.f32 %h0, {src_f32};"));
            body.push(format!("st.shared.b16 [{addr_u32}], %h0;"));
        }
    }
}

/// Emits Dew's deterministic `salted_bf16(state, key, value)` -> 16-bit BF16 in `%uh0`
/// (matches `dew.nn.kernels.recurrence.salted_bf16` bit-for-bit on finite values, preserving
/// NaN/Inf cleanly via standard `cvt.rn.bf16.f32`).
fn emit_salted_bf16_to_uh0(body: &mut Vec<String>, state_f32: &str, key_f32: &str, val_f32: &str) {
    body.push(format!("mov.b32 %r_sb0, {state_f32};"));
    body.push(format!("mov.b32 %r_sb1, {key_f32};"));
    body.push(format!("mov.b32 %r_sb2, {val_f32};"));
    body.push("mul.lo.u32 %r_sb1, %r_sb1, 0x9E3779B1;".into());
    body.push("mad.lo.u32 %r_sb1, %r_sb2, 0x85EBCA77, %r_sb1;".into());
    body.push("xor.b32 %r_sb1, %r_sb0, %r_sb1;".into());
    crate::codegen::emit_fmix32(body, "%r_sb1", "%r_sb2");
    // Add low 16 noise bits to finite `state_f32` (exponent < 255), fall back to `cvt.rn.bf16.f32`
    // for non-finite values so Inf/NaN never wrap.
    body.push("and.b32 %r_sb2, %r_sb0, 0x7F800000;".into());
    body.push("setp.lt.u32 %p_fin, %r_sb2, 0x7F800000;".into());
    body.push("and.b32 %r_sb1, %r_sb1, 0xFFFF;".into());
    body.push("add.u32 %r_sb2, %r_sb0, %r_sb1;".into());
    body.push("shr.u32 %r_sb2, %r_sb2, 16;".into());
    body.push(format!("cvt.rn.bf16.f32 %h0, {state_f32};"));
    body.push("mov.b16 %uh0, %h0;".into());
    body.push("cvt.u32.u16 %r_cvt, %uh0;".into());
    body.push("selp.u32 %r_cvt, %r_sb2, %r_cvt, %p_fin;".into());
    body.push("cvt.u16.u32 %uh0, %r_cvt;".into());
}

/// A staged step's conv streams as its history holds them, each `(tag, width, channel offset register, shared
/// history base register, whether it is a query or key stream)`: a query or key stream's history is its key
/// head's, which the first value head of each group writes (`%p_wqk`).
type StagedStream = (&'static str, u32, &'static str, &'static str, bool);

/// Copies a staged step's shared-memory state (`state_elems` elements of `state_eb` bytes, `dtype`) to global
/// memory at `dst_reg`, the program's `threads` striding its elements, its labels prefixed `tag`.
fn emit_staged_state_copy(
    body: &mut Vec<String>,
    tag: &str,
    dst_reg: &str,
    state_elems: u32,
    state_eb: u32,
    threads: u32,
    dtype: ReductionIoDType,
) {
    body.push("mov.u32 %r_i, %r_tid;".into());
    body.push(format!("L_{tag}_ST:"));
    body.push(format!("setp.ge.u32 %p_done, %r_i, {state_elems};"));
    body.push(format!("@%p_done bra L_{tag}_STE;"));
    body.push(format!("mul.lo.u32 %r_soff, %r_i, {state_eb};"));
    body.push("add.u32 %r_saddr, %r_st_base, %r_soff;".into());
    body.push(format!("mul.wide.u32 %rd_off, %r_i, {state_eb};"));
    body.push(format!("add.u64 %rd_ptr, {dst_reg}, %rd_off;"));
    if matches!(dtype, ReductionIoDType::Bf16) {
        body.push("ld.shared.u16 %uh0, [%r_saddr];".into());
        body.push("st.global.u16 [%rd_ptr], %uh0;".into());
    } else {
        body.push("ld.shared.f32 %f_tmp, [%r_saddr];".into());
        body.push("st.global.f32 [%rd_ptr], %f_tmp;".into());
    }
    body.push(format!("add.u32 %r_i, %r_i, {threads};"));
    body.push(format!("bra L_{tag}_ST;"));
    body.push(format!("L_{tag}_STE:"));
}

/// Copies a staged step's shared-memory conv history (`hist_len` rows of each of its `streams`, `[K-1, C]` of
/// `total_conv_c` channels in `hist_eb`-byte entries, `shape`) to global memory at `dst_reg`, the program's
/// `threads` striding each stream's channels, its labels prefixed `tag`.
fn emit_staged_history_copy(
    body: &mut Vec<String>,
    tag: &str,
    dst_reg: &str,
    streams: &[StagedStream],
    shape: (u32, u32, u32),
    threads: u32,
) {
    let (hist_len, total_conv_c, hist_eb) = shape;
    for &(stream, width, cbase_reg, held_smem_reg, is_qk) in streams {
        if is_qk {
            body.push(format!("@!%p_wqk bra L_{tag}H_SKIP_{stream};"));
        }
        for j in 0..hist_len {
            body.push("mov.u32 %r_i, %r_tid;".into());
            body.push(format!("L_{tag}H_{stream}_{j}:"));
            body.push(format!("setp.ge.u32 %p_done, %r_i, {width};"));
            body.push(format!("@%p_done bra L_{tag}HE_{stream}_{j};"));
            body.push(format!("add.u32 %r_soff, %r_i, {};", j * width));
            body.push(format!("mul.lo.u32 %r_soff, %r_soff, {hist_eb};"));
            body.push(format!("add.u32 %r_saddr, {held_smem_reg}, %r_soff;"));
            body.push(format!("add.u32 %r_hc, {cbase_reg}, %r_i;"));
            if j > 0 {
                body.push(format!("add.u32 %r_hc, %r_hc, {};", j * total_conv_c));
            }
            body.push(format!("mul.wide.u32 %rd_off, %r_hc, {hist_eb};"));
            body.push(format!("add.u64 %rd_ptr, {dst_reg}, %rd_off;"));
            if hist_eb == 2 {
                body.push("ld.shared.u16 %uh0, [%r_saddr];".into());
                body.push("st.global.u16 [%rd_ptr], %uh0;".into());
            } else {
                body.push("ld.shared.f32 %f_tmp, [%r_saddr];".into());
                body.push("st.global.f32 [%rd_ptr], %f_tmp;".into());
            }
            body.push(format!("add.u32 %r_i, %r_i, {threads};"));
            body.push(format!("bra L_{tag}H_{stream}_{j};"));
            body.push(format!("L_{tag}HE_{stream}_{j}:"));
        }
        if is_qk {
            body.push(format!("L_{tag}H_SKIP_{stream}:"));
        }
    }
}

/// Emits a single-launch multi-token SMEM-resident speculative verify kernel (`19341`):
/// loads `state [rows, Hv, Dk, Dv]` and optional `held [rows, K_conv - 1, C]` ONCE from HBM
/// into SMEM and steps all `S` tokens in a rolled loop, emitting `(out, state_out[, held_out])`
/// bit-exact to step-by-step decoding (including rounded per-token state & history carry, active
/// row masking, optional fused causal conv + SiLU, Q/K L2 norm, and Gated RMSNorm epilogue).
pub fn emit_recurrence_step_staged_ptx(
    spec: RecurrenceStagedStepSpec,
) -> Result<GeneratedKernel, EmitError<RecurrencePlanError>> {
    let facts =
        NvidiaTargetFacts::for_sm(spec.target_sm).map_err(RecurrencePlanError::Legalize)?;
    emit_recurrence_step_staged_ptx_with_facts(spec, facts)
}

struct StagedStepDerived {
    out_eb: u32,
    dv_out_bytes: u32,
    reads_beta: bool,
    hv: u32,
    hk: u32,
    group: u32,
    dk: u32,
    dv: u32,
    has_conv: bool,
    hist_len: u32,
    state_eb: u32,
    hist_eb: u32,
    io_eb: u32,
    taps_eb: u32,
    cbias_eb: u32,
    ow_eb: u32,
    threads: u32,
    warps: u32,
    q_scale_bits: u32,
    apply_q_scale: bool,
    norm_eps_bits: u32,
    total_conv_c: u32,
    total_conv_c_io_bytes: u32,
    state_elems: u32,
    state_bytes_per_head: u32,
    dv_io_bytes: u32,
    dk_io_bytes: u32,
    dk_f32_bytes: u32,
    hist_row_stride_bytes: u32,
    q_cbase_off: u32,
    k_cbase_off: u32,
    v_cbase_off: u32,
}

fn plan_recurrence_step_staged_internal(
    spec: RecurrenceStagedStepSpec,
    facts: NvidiaTargetFacts,
) -> Result<(PlannedRecurrenceKernel, StagedStepSmemLayout, StagedStepDerived), RecurrencePlanError> {
    if !matches!(spec.req.kind, RecurrenceKernelKind::RecurrentStepStaged)
        || facts.target_sm != spec.target_sm
    {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    if spec.io_dtype.to_mma_dtype() != spec.req.dtype {
        return Err(RecurrencePlanError::UnsupportedDTypeOnTarget);
    }
    if !matches!(spec.state_dtype, ReductionIoDType::Bf16 | ReductionIoDType::F32) {
        return Err(RecurrencePlanError::UnsupportedDTypeOnTarget);
    }
    // An output norm needs its output; a gate activation or a rounded norm is the gated norm's.
    if spec.has_gated_rmsnorm && !spec.has_output {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    if !spec.has_gated_rmsnorm && (spec.gate_activation != GateActivation::Silu || spec.norm_rounded) {
        return Err(RecurrencePlanError::TileUnsupportedOnFamily);
    }
    let req = spec.req;
    let hv = req.num_heads;
    let hk = if spec.key_heads == 0 { hv } else { spec.key_heads };
    if hk == 0 || !hv.is_multiple_of(hk) {
        return Err(RecurrencePlanError::InvalidDimensions);
    }
    let group = hv / hk;
    let dk = req.key_dim;
    let dv = req.value_dim;
    let has_conv = req.conv_width >= 2;
    let hist_len = if has_conv { req.conv_width - 1 } else { 0 };
    let state_eb = spec.state_dtype.element_bytes();
    let hist_eb = spec.hist_dtype.element_bytes();
    let io_eb = spec.io_dtype.element_bytes();
    let taps_eb = spec.taps_dtype.element_bytes();
    let cbias_eb = spec.cbias_dtype.element_bytes();
    let ow_eb = spec.out_weight_dtype.element_bytes();

    let (plan, layout) = derive_staged_step_plan(req, state_eb, hist_eb, facts)?;
    let threads = plan.threads_per_block; // 128
    let warps = threads / 32; // 4
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let q_scale_bits = spec.q_scale_bits;
    let apply_q_scale = q_scale_bits != 1.0f32.to_bits();
    let norm_eps_bits = spec.norm_eps_bits;

    let hk_dk = hk.checked_mul(dk).ok_or(RecurrencePlanError::InvalidDimensions)?;
    let two_hk_dk = hk_dk.checked_mul(2).ok_or(RecurrencePlanError::InvalidDimensions)?;
    let hv_dv = hv.checked_mul(dv).ok_or(RecurrencePlanError::InvalidDimensions)?;
    let total_conv_c = two_hk_dk.checked_add(hv_dv).ok_or(RecurrencePlanError::InvalidDimensions)?;
    let total_conv_c_io_bytes =
        total_conv_c.checked_mul(io_eb).ok_or(RecurrencePlanError::InvalidDimensions)?;
    let state_elems = dk.checked_mul(dv).ok_or(RecurrencePlanError::InvalidDimensions)?;
    let state_bytes_per_head =
        state_elems.checked_mul(state_eb).ok_or(RecurrencePlanError::InvalidDimensions)?;
    let dv_io_bytes = dv.checked_mul(io_eb).ok_or(RecurrencePlanError::InvalidDimensions)?;
    let dk_io_bytes = dk.checked_mul(io_eb).ok_or(RecurrencePlanError::InvalidDimensions)?;
    let dk_f32_bytes = dk.checked_mul(4).ok_or(RecurrencePlanError::InvalidDimensions)?;
    let hist_row_stride_bytes = if has_conv {
        let _ = total_conv_c
            .checked_mul(req.conv_width)
            .ok_or(RecurrencePlanError::InvalidDimensions)?;
        let hist_total_c = hist_len
            .checked_mul(total_conv_c)
            .ok_or(RecurrencePlanError::InvalidDimensions)?;
        hist_total_c
            .checked_mul(hist_eb)
            .ok_or(RecurrencePlanError::InvalidDimensions)?
    } else {
        0u32
    };
    let (q_cbase_off, k_cbase_off, v_cbase_off) = spec.conv_order.offsets(hk_dk, hv_dv);
    let reads_beta = req.delta_rule || spec.has_write_gate;
    let out_eb = spec.out_dtype.element_bytes();
    let dv_out_bytes = dv.checked_mul(out_eb).ok_or(RecurrencePlanError::InvalidDimensions)?;

    // Every option the kernel's text depends on names it.
    let mut kernel_name = format!(
        "rime_rec_staged_{}_st{}_{}_{}_hv{hv}_hk{hk}_dk{dk}_dv{dv}",
        spec.io_dtype.tag(),
        spec.state_dtype.tag(),
        if req.delta_rule { "delta" } else { "lin" },
        decay_tag(req.decay),
    );
    let mut tags: Vec<String> = Vec::new();
    if has_conv {
        tags.push(format!("c{}_{}", req.conv_width, spec.conv_order.tag()));
        if spec.taps_dtype != spec.io_dtype {
            tags.push(format!("tw{}", spec.taps_dtype.tag()));
        }
        if req.has_bias {
            tags.push(format!("cb{}", spec.cbias_dtype.tag()));
        }
        if req.has_silu {
            tags.push("silu".into());
        }
    }
    if req.has_skip {
        tags.push("skip".into());
    }
    if spec.has_write_gate && !req.delta_rule {
        tags.push("wg".into());
    }
    let gates_tag = spec.gates.tag();
    if !gates_tag.is_empty() {
        tags.push(gates_tag);
    }
    if spec.readout != StagedReadout::After {
        tags.push(spec.readout.tag().into());
    }
    if spec.has_own {
        tags.push("own".into());
    }
    if spec.has_active {
        tags.push("act".into());
    }
    if spec.qk_l2norm {
        tags.push("l2".into());
    }
    if apply_q_scale {
        tags.push(format!("qs{q_scale_bits:08x}"));
    }
    if spec.has_gated_rmsnorm {
        tags.push(if spec.gate_first { "gfn" } else { "gan" }.into());
        if spec.out_weight_dtype != spec.io_dtype {
            tags.push(format!("ow{}", spec.out_weight_dtype.tag()));
        }
        if spec.gate_activation != GateActivation::Silu {
            tags.push(spec.gate_activation.tag().into());
        }
        if norm_eps_bits != 1e-6f32.to_bits() {
            tags.push(format!("e{norm_eps_bits:08x}"));
        }
        if spec.norm_round_in {
            tags.push("ri".into());
        }
        if spec.norm_rounded {
            tags.push("rnd".into());
        }
    }
    if spec.stochastic_bf16_state && matches!(spec.state_dtype, ReductionIoDType::Bf16) {
        tags.push("sr".into());
    }
    if spec.last_only {
        tags.push("last".into());
    }
    if !spec.has_output {
        tags.push("so".into());
    } else if spec.out_dtype != spec.io_dtype {
        tags.push(format!("o{}", spec.out_dtype.tag()));
    }
    for tag in tags {
        kernel_name.push('_');
        kernel_name.push_str(&tag);
    }
    kernel_name.push('_');
    kernel_name.push_str(arch);

    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let st_mask = dtype_bit(io_to_buffer_dtype(spec.state_dtype));
    let hist_mask = dtype_bit(io_to_buffer_dtype(spec.hist_dtype));
    let taps_mask = dtype_bit(io_to_buffer_dtype(spec.taps_dtype));
    let cbias_mask = dtype_bit(io_to_buffer_dtype(spec.cbias_dtype));
    let ow_mask = dtype_bit(io_to_buffer_dtype(spec.out_weight_dtype));
    let f32_mask = dtype_bit(BufferDType::F32);
    let s32_mask = dtype_bit(BufferDType::S32);
    let d_any = DimConstraint::AnyPos;
    let eq_b = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let eq_s = DimConstraint::EqArgDim { arg: 0, dim: 1 };

    let mut params = Vec::with_capacity(18);
    let mut arg_specs = Vec::with_capacity(12);
    let mut param_roles = Vec::with_capacity(18);
    let mut scalar_rules = Vec::with_capacity(18);

    if has_conv {
        // 0: token [B, S, C], 1: held_in [B, K-1, C], 2: taps [C, K], (opt) conv_bias [C]
        params.push(PtxParam { name: "p_tok".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec {
            dtype_mask: io_mask,
            rank: Some(3),
            dims: [d_any, d_any, DimConstraint::Fixed(total_conv_c), d_any, d_any],
            same_dtype_as_arg: None,
        });
        scalar_rules.push(ScalarParamRule::Any);

        params.push(PtxParam { name: "p_held_in".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec {
            dtype_mask: hist_mask,
            rank: Some(3),
            dims: [eq_b, DimConstraint::Fixed(hist_len), DimConstraint::Fixed(total_conv_c), d_any, d_any],
            same_dtype_as_arg: None,
        });
        scalar_rules.push(ScalarParamRule::Any);

        params.push(PtxParam { name: "p_taps".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec {
            dtype_mask: taps_mask,
            rank: Some(2),
            dims: [DimConstraint::Fixed(total_conv_c), DimConstraint::Fixed(req.conv_width), d_any, d_any, d_any],
            same_dtype_as_arg: None,
        });
        scalar_rules.push(ScalarParamRule::Any);

        if req.has_bias {
            params.push(PtxParam { name: "p_cbias".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
            param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
            arg_specs.push(FormalBufferSpec {
                dtype_mask: cbias_mask,
                rank: Some(1),
                dims: [DimConstraint::Fixed(total_conv_c), d_any, d_any, d_any, d_any],
                same_dtype_as_arg: None,
            });
            scalar_rules.push(ScalarParamRule::Any);
        }
    } else {
        // 0: q [B, S, Hk, Dk], 1: k [B, S, Hk, Dk], 2: v [B, S, Hv, Dv]
        params.push(PtxParam { name: "p_q".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec {
            dtype_mask: io_mask,
            rank: Some(4),
            dims: [d_any, d_any, DimConstraint::Fixed(hk), DimConstraint::Fixed(dk), d_any],
            same_dtype_as_arg: None,
        });
        scalar_rules.push(ScalarParamRule::Any);

        params.push(PtxParam { name: "p_k".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec {
            dtype_mask: io_mask,
            rank: Some(4),
            dims: [eq_b, eq_s, DimConstraint::Fixed(hk), DimConstraint::Fixed(dk), d_any],
            same_dtype_as_arg: Some(0),
        });
        scalar_rules.push(ScalarParamRule::Any);

        params.push(PtxParam { name: "p_v".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec {
            dtype_mask: io_mask,
            rank: Some(4),
            dims: [eq_b, eq_s, DimConstraint::Fixed(hv), DimConstraint::Fixed(dv), d_any],
            same_dtype_as_arg: Some(0),
        });
        scalar_rules.push(ScalarParamRule::Any);
    }

    // state_in [B, Hv, Dk, Dv]
    let state_arg = arg_specs.len() as u8;
    params.push(PtxParam { name: "p_state_in".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    param_roles.push(FormalParamRole::DeviceArg(state_arg));
    arg_specs.push(FormalBufferSpec {
        dtype_mask: st_mask,
        rank: Some(4),
        dims: [eq_b, DimConstraint::Fixed(hv), DimConstraint::Fixed(dk), DimConstraint::Fixed(dv), d_any],
        same_dtype_as_arg: None,
    });
    scalar_rules.push(ScalarParamRule::Any);

    // The decay and the write gate: formed before the launch (`StepGates::Given`), or their pre-activations and
    // the law's per-head parameters (`StepGates::Law`), or a rated decay's rate (`StepGates::Rated`).
    let mut gate_arg = |params: &mut Vec<PtxParam>, name: &str, spec_: FormalBufferSpec| {
        params.push(PtxParam { name: name.into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(spec_);
        scalar_rules.push(ScalarParamRule::Any);
    };
    let tokened = |mask: u16, vector: bool| FormalBufferSpec {
        dtype_mask: mask,
        rank: Some(if vector { 4 } else { 3 }),
        dims: [eq_b, eq_s, DimConstraint::Fixed(hv), if vector { DimConstraint::Fixed(dk) } else { d_any }, d_any],
        same_dtype_as_arg: None,
    };
    let headed = |vector: bool| FormalBufferSpec {
        dtype_mask: f32_mask,
        rank: Some(if vector { 2 } else { 1 }),
        dims: [DimConstraint::Fixed(hv), if vector { DimConstraint::Fixed(dk) } else { d_any }, d_any, d_any, d_any],
        same_dtype_as_arg: None,
    };
    let vector = matches!(req.decay, DecayKind::PerKeyDim);
    // A step written through needs a write gate to be, a softplus step and one a head; a rated decay is its
    // write gate's, a head's.
    let contradicts = match spec.gates {
        StepGates::Given => false,
        StepGates::Law(law) => {
            law.check().is_err() || (law.write_step && (!reads_beta || !matches!(req.decay, DecayKind::PerHead)))
        }
        StepGates::Rated => !reads_beta || !matches!(req.decay, DecayKind::PerHead),
    };
    if contradicts {
        return Err(RecurrencePlanError::InvalidDimensions);
    }
    match (spec.gates, req.decay) {
        (_, DecayKind::None) => {}
        (StepGates::Given, _) => gate_arg(&mut params, "p_g", tokened(f32_mask, vector)),
        (StepGates::Law(law), _) => {
            gate_arg(&mut params, "p_gate", tokened(dtype_bit(io_to_buffer_dtype(law.dtype)), vector));
            gate_arg(&mut params, "p_log_a", headed(false));
            gate_arg(&mut params, "p_gbias", headed(vector));
        }
        (StepGates::Rated, _) => gate_arg(&mut params, "p_rate", headed(false)),
    }
    if reads_beta && spec.gates.reads_beta() {
        // A law's sigmoid write gate reads its pre-activation in the law's dtype; a given or rated one, fp32.
        let mask = match spec.gates {
            StepGates::Law(law) => dtype_bit(io_to_buffer_dtype(law.dtype)),
            StepGates::Given | StepGates::Rated => f32_mask,
        };
        gate_arg(&mut params, "p_beta", tokened(mask, false));
    }
    if req.has_skip {
        params.push(PtxParam { name: "p_skip".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec {
            dtype_mask: f32_mask,
            rank: Some(1),
            dims: [DimConstraint::Fixed(hv), d_any, d_any, d_any, d_any],
            same_dtype_as_arg: None,
        });
        scalar_rules.push(ScalarParamRule::Any);
    }
    if spec.has_own {
        params.push(PtxParam { name: "p_own".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec {
            dtype_mask: f32_mask,
            rank: Some(2),
            dims: [DimConstraint::Fixed(hv), DimConstraint::Fixed(dk), d_any, d_any, d_any],
            same_dtype_as_arg: None,
        });
        scalar_rules.push(ScalarParamRule::Any);
    }
    if spec.has_active {
        params.push(PtxParam { name: "p_active".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec {
            dtype_mask: s32_mask,
            rank: Some(2),
            dims: [eq_b, eq_s, d_any, d_any, d_any],
            same_dtype_as_arg: None,
        });
        scalar_rules.push(ScalarParamRule::Any);
    }
    if spec.has_gated_rmsnorm {
        params.push(PtxParam { name: "p_z".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec {
            dtype_mask: io_mask,
            rank: Some(4),
            dims: [eq_b, eq_s, DimConstraint::Fixed(hv), DimConstraint::Fixed(dv), d_any],
            same_dtype_as_arg: Some(0),
        });
        scalar_rules.push(ScalarParamRule::Any);

        params.push(PtxParam { name: "p_ow".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec {
            dtype_mask: ow_mask,
            rank: Some(1),
            dims: [DimConstraint::Fixed(dv), d_any, d_any, d_any, d_any],
            same_dtype_as_arg: None,
        });
        scalar_rules.push(ScalarParamRule::Any);
    }

    // Outputs in turn: `out [B, S, Hv, Dv]` (with `has_output`), `state_out` (`[S, B, Hv, Dk, Dv]`, or
    // `[B, Hv, Dk, Dv]` with `last_only`) and, with a conv, `held_out` (`[S, B, K-1, C]`, or `[B, K-1, C]`).
    let mut rets = Vec::with_capacity(3);
    if spec.has_output {
        let out_spec = FormalBufferSpec {
            dtype_mask: dtype_bit(io_to_buffer_dtype(spec.out_dtype)),
            rank: Some(4),
            dims: [eq_b, eq_s, DimConstraint::Fixed(hv), DimConstraint::Fixed(dv), d_any],
            same_dtype_as_arg: None,
        };
        rets.push(("p_out", out_spec));
    }
    let state_spec = if spec.last_only {
        FormalBufferSpec {
            dtype_mask: st_mask,
            rank: Some(4),
            dims: [eq_b, DimConstraint::Fixed(hv), DimConstraint::Fixed(dk), DimConstraint::Fixed(dv), d_any],
            same_dtype_as_arg: None,
        }
    } else {
        FormalBufferSpec {
            dtype_mask: st_mask,
            rank: Some(5),
            dims: [eq_s, eq_b, DimConstraint::Fixed(hv), DimConstraint::Fixed(dk), DimConstraint::Fixed(dv)],
            same_dtype_as_arg: None,
        }
    };
    rets.push(("p_state_out", state_spec));
    if has_conv {
        let held_spec = if spec.last_only {
            FormalBufferSpec {
                dtype_mask: hist_mask,
                rank: Some(3),
                dims: [eq_b, DimConstraint::Fixed(hist_len), DimConstraint::Fixed(total_conv_c), d_any, d_any],
                same_dtype_as_arg: None,
            }
        } else {
            FormalBufferSpec {
                dtype_mask: hist_mask,
                rank: Some(4),
                dims: [eq_s, eq_b, DimConstraint::Fixed(hist_len), DimConstraint::Fixed(total_conv_c), d_any],
                same_dtype_as_arg: None,
            }
        };
        rets.push(("p_held_out", held_spec));
    }
    let mut ret_specs = Vec::with_capacity(rets.len());
    for (index, (name, ret_spec)) in rets.into_iter().enumerate() {
        params.push(PtxParam { name: name.into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(index as u8));
        scalar_rules.push(ScalarParamRule::Any);
        ret_specs.push(ret_spec);
    }

    params.push(PtxParam { name: "p_batch".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    param_roles.push(FormalParamRole::ScalarU32);
    scalar_rules.push(ScalarParamRule::EqArgDim { arg: 0, dim: 0 });

    params.push(PtxParam { name: "p_steps".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    param_roles.push(FormalParamRole::ScalarU32);
    scalar_rules.push(ScalarParamRule::EqArgDim { arg: 0, dim: 1 });

    // With `last_only` the state may be written over its own input: each program reads its row's head of it
    // whole into shared memory before the token loop and writes it back once after it (3. below), and no other
    // program reads that head. A conv's history is not: the value heads of one key head read its queries' and
    // keys' channels, which one of them writes.
    let allowed_aliases = if spec.last_only {
        vec![AliasRule { arg_index: state_arg, ret_index: u8::from(spec.has_output), required: false }]
    } else {
        Vec::new()
    };
    let formal_abi = FormalKernelAbi {
        param_roles,
        scalar_rules,
        arg_specs,
        ret_specs,
        scratch_specs: Vec::new(),
        allowed_aliases,
        zeroed_ret_indices: Vec::new(),
        required_block: [threads, 1, 1],
        required_cluster: [1, 1, 1],
        grid_rules: [
            GridDimRule::CeilDivArgDim { arg: 0, dim: 0, div: 1, mul: hv },
            GridDimRule::Fixed(1),
            GridDimRule::Fixed(1),
        ],
        smem_bytes: layout.total_bytes,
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
        smem_bytes: layout.total_bytes,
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
    let isa_plan = legalize_recurrence_request(legalize_req, facts)?;
    let planned = PlannedRecurrenceKernel {
        target_sm: spec.target_sm,
        isa_plan,
        launch_plan: Some(plan),
        tmem_columns: 0,
        threads_per_block: threads,
        formal_abi,
        kernel_name,
        params,
    };
    let derived = StagedStepDerived {
        out_eb,
        dv_out_bytes,
        reads_beta,
        hv,
        hk,
        group,
        dk,
        dv,
        has_conv,
        hist_len,
        state_eb,
        hist_eb,
        io_eb,
        taps_eb,
        cbias_eb,
        ow_eb,
        threads,
        warps,
        q_scale_bits,
        apply_q_scale,
        norm_eps_bits,
        total_conv_c,
        total_conv_c_io_bytes,
        state_elems,
        state_bytes_per_head,
        dv_io_bytes,
        dk_io_bytes,
        dk_f32_bytes,
        hist_row_stride_bytes,
        q_cbase_off,
        k_cbase_off,
        v_cbase_off,
    };
    Ok((planned, layout, derived))
}

/// Plans `RecurrentStepStaged` under explicit [`NvidiaTargetFacts`] without emitting PTX or
/// running `audit_protocol`.
pub fn plan_recurrence_step_staged_with_facts(
    spec: RecurrenceStagedStepSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedRecurrenceKernel, RecurrencePlanError> {
    plan_recurrence_step_staged_internal(spec, facts).map(|(planned, _, _)| planned)
}

/// Emits `RecurrentStepStaged` under explicit [`NvidiaTargetFacts`].
pub fn emit_recurrence_step_staged_ptx_with_facts(
    spec: RecurrenceStagedStepSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<RecurrencePlanError>> {
    let (planned, layout, d) = plan_recurrence_step_staged_internal(spec, facts)?;
    let req = spec.req;
    let StagedStepDerived {
        out_eb,
        dv_out_bytes,
        reads_beta,
        hv,
        hk,
        group,
        dk,
        dv,
        has_conv,
        hist_len,
        state_eb,
        hist_eb,
        io_eb,
        taps_eb,
        cbias_eb,
        ow_eb,
        threads,
        warps,
        q_scale_bits,
        apply_q_scale,
        norm_eps_bits,
        total_conv_c,
        total_conv_c_io_bytes,
        state_elems,
        state_bytes_per_head,
        dv_io_bytes,
        dk_io_bytes,
        dk_f32_bytes,
        hist_row_stride_bytes,
        q_cbase_off,
        k_cbase_off,
        v_cbase_off,
    } = d;
    let ex2 = if req.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };

    let mut body = Vec::with_capacity(640);
    body.push("// Stage 4 Single-Launch Multi-Token SMEM-Resident GDN Speculative Verify".into());
    if req.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    if has_conv {
        body.push("ld.param.u64 %rd_tok, [p_tok];".into());
        body.push("cvta.to.global.u64 %rd_tok, %rd_tok;".into());
        body.push("ld.param.u64 %rd_hin, [p_held_in];".into());
        body.push("cvta.to.global.u64 %rd_hin, %rd_hin;".into());
        body.push("ld.param.u64 %rd_taps, [p_taps];".into());
        body.push("cvta.to.global.u64 %rd_taps, %rd_taps;".into());
        if req.has_bias {
            body.push("ld.param.u64 %rd_cbias, [p_cbias];".into());
            body.push("cvta.to.global.u64 %rd_cbias, %rd_cbias;".into());
        }
        body.push("ld.param.u64 %rd_hout, [p_held_out];".into());
        body.push("cvta.to.global.u64 %rd_hout, %rd_hout;".into());
    } else {
        body.push("ld.param.u64 %rd_q, [p_q];".into());
        body.push("cvta.to.global.u64 %rd_q, %rd_q;".into());
        body.push("ld.param.u64 %rd_k, [p_k];".into());
        body.push("cvta.to.global.u64 %rd_k, %rd_k;".into());
        body.push("ld.param.u64 %rd_v, [p_v];".into());
        body.push("cvta.to.global.u64 %rd_v, %rd_v;".into());
    }
    body.push("ld.param.u64 %rd_sin, [p_state_in];".into());
    body.push("cvta.to.global.u64 %rd_sin, %rd_sin;".into());
    let gate_params: &[(&str, &str)] = match (spec.gates, req.decay) {
        (_, DecayKind::None) => &[],
        (StepGates::Given, _) => &[("p_g", "%rd_g")],
        (StepGates::Law(_), _) => &[("p_gate", "%rd_g"), ("p_log_a", "%rd_log_a"), ("p_gbias", "%rd_gbias")],
        (StepGates::Rated, _) => &[("p_rate", "%rd_rate")],
    };
    for (param, reg) in gate_params {
        body.push(format!("ld.param.u64 {reg}, [{param}];"));
        body.push(format!("cvta.to.global.u64 {reg}, {reg};"));
    }
    if reads_beta && spec.gates.reads_beta() {
        body.push("ld.param.u64 %rd_beta, [p_beta];".into());
        body.push("cvta.to.global.u64 %rd_beta, %rd_beta;".into());
    }
    if req.has_skip {
        body.push("ld.param.u64 %rd_skip, [p_skip];".into());
        body.push("cvta.to.global.u64 %rd_skip, %rd_skip;".into());
    }
    if spec.has_own {
        body.push("ld.param.u64 %rd_own, [p_own];".into());
        body.push("cvta.to.global.u64 %rd_own, %rd_own;".into());
    }
    if spec.has_active {
        body.push("ld.param.u64 %rd_act, [p_active];".into());
        body.push("cvta.to.global.u64 %rd_act, %rd_act;".into());
    }
    if spec.has_gated_rmsnorm {
        body.push("ld.param.u64 %rd_z, [p_z];".into());
        body.push("cvta.to.global.u64 %rd_z, %rd_z;".into());
        body.push("ld.param.u64 %rd_ow, [p_ow];".into());
        body.push("cvta.to.global.u64 %rd_ow, %rd_ow;".into());
    }
    if spec.has_output {
        body.push("ld.param.u64 %rd_out, [p_out];".into());
        body.push("cvta.to.global.u64 %rd_out, %rd_out;".into());
    }
    body.push("ld.param.u64 %rd_sout, [p_state_out];".into());
    body.push("cvta.to.global.u64 %rd_sout, %rd_sout;".into());
    body.push("ld.param.u32 %r_B, [p_batch];".into());
    body.push("ld.param.u32 %r_S, [p_steps];".into());

    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("shr.u32 %r_warp, %r_tid, 5;".into());
    body.push("and.b32 %r_lane, %r_tid, 31;".into());
    body.push("mov.u32 %r_bh, %ctaid.x;".into());
    body.push(format!("mul.wide.u32 %rd_BH, %r_B, {hv};"));
    // Euclidean bounds check: `bh < B * hv` iff `bh / hv < B` (exact for all u32 B, hv >= 1; never wraps).
    body.push(format!("div.u32 %r_row, %r_bh, {hv};"));
    body.push("setp.ge.u32 %p_oob, %r_row, %r_B;".into());
    body.push("@%p_oob bra L_EXIT;".into());
    body.push(format!("rem.u32 %r_h, %r_bh, {hv};"));
    body.push(format!("div.u32 %r_kh, %r_h, {group};"));
    body.push(format!("rem.u32 %r_hmod, %r_h, {group};"));
    body.push("setp.eq.u32 %p_wqk, %r_hmod, 0;".into());

    body.push("mov.u64 %rd_smem, smem_stg;".into());
    body.push("cvt.u32.u64 %r_smem_base, %rd_smem;".into());
    body.push(format!("add.u32 %r_q_base, %r_smem_base, {};", layout.q_off));
    body.push(format!("add.u32 %r_k_base, %r_smem_base, {};", layout.k_off));
    if matches!(req.decay, DecayKind::PerKeyDim) {
        body.push(format!("add.u32 %r_g_base, %r_smem_base, {};", layout.g_off));
    }
    body.push(format!("add.u32 %r_v_base, %r_smem_base, {};", layout.v_off));
    body.push(format!("add.u32 %r_o_base, %r_smem_base, {};", layout.out_off));
    body.push(format!("add.u32 %r_st_base, %r_smem_base, {};", layout.state_off));
    if has_conv {
        body.push(format!("add.u32 %r_hv_base, %r_smem_base, {};", layout.held_v_off));
        body.push(format!("add.u32 %r_hq_base, %r_smem_base, {};", layout.held_q_off));
        body.push(format!("add.u32 %r_hk_base, %r_smem_base, {};", layout.held_k_off));
        body.push(format!("mad.lo.u32 %r_vc_off, %r_h, {dv}, {v_cbase_off};"));
        body.push(format!("mad.lo.u32 %r_qc_off, %r_kh, {dk}, {q_cbase_off};"));
        body.push(format!("mad.lo.u32 %r_kc_off, %r_kh, {dk}, {k_cbase_off};"));
    }
    let streams: [StagedStream; 3] = [
        ("V", dv, "%r_vc_off", "%r_hv_base", false),
        ("Q", dk, "%r_qc_off", "%r_hq_base", true),
        ("K", dk, "%r_kc_off", "%r_hk_base", true),
    ];

    body.push("mov.f32 %f_skip, 0f00000000;".into());
    if req.has_skip {
        body.push("mul.wide.u32 %rd_off, %r_h, 4;".into());
        body.push("add.u64 %rd_ptr, %rd_skip, %rd_off;".into());
        body.push("ld.global.f32 %f_skip, [%rd_ptr];".into());
    }

    // 1. ONE-TIME HBM -> SMEM load of initial state `[row, h, 0..Dk, 0..Dv]` and conv history.
    body.push(format!("mul.wide.u32 %rd_s_off, %r_bh, {state_bytes_per_head};"));
    body.push("add.u64 %rd_sin_h, %rd_sin, %rd_s_off;".into());
    body.push(format!("mul.lo.u64 %rd_s_step, %rd_BH, {state_bytes_per_head};"));

    body.push("mov.u32 %r_i, %r_tid;".into());
    body.push("L_INIT_ST:".into());
    body.push(format!("setp.ge.u32 %p_done, %r_i, {state_elems};"));
    body.push("@%p_done bra L_INIT_STE;".into());
    body.push(format!("mul.wide.u32 %rd_off, %r_i, {state_eb};"));
    body.push("add.u64 %rd_ptr, %rd_sin_h, %rd_off;".into());
    body.push(format!("mul.lo.u32 %r_soff, %r_i, {state_eb};"));
    body.push("add.u32 %r_saddr, %r_st_base, %r_soff;".into());
    if matches!(spec.state_dtype, ReductionIoDType::Bf16) {
        body.push("ld.global.u16 %uh0, [%rd_ptr];".into());
        body.push("st.shared.u16 [%r_saddr], %uh0;".into());
    } else {
        body.push("ld.global.f32 %f_tmp, [%rd_ptr];".into());
        body.push("st.shared.f32 [%r_saddr], %f_tmp;".into());
    }
    body.push(format!("add.u32 %r_i, %r_i, {threads};"));
    body.push("bra L_INIT_ST;".into());
    body.push("L_INIT_STE:".into());

    if has_conv {
        body.push(format!("mul.wide.u32 %rd_h_row, %r_row, {hist_row_stride_bytes};"));
        body.push("add.u64 %rd_hin_r, %rd_hin, %rd_h_row;".into());
        body.push(format!("mul.wide.u32 %rd_h_step, %r_B, {hist_row_stride_bytes};"));
        for (tag, width, cbase_reg, smem_base_reg) in [
            ("V", dv, "%r_vc_off", "%r_hv_base"),
            ("Q", dk, "%r_qc_off", "%r_hq_base"),
            ("K", dk, "%r_kc_off", "%r_hk_base"),
        ] {
            for j in 0..hist_len {
                body.push("mov.u32 %r_i, %r_tid;".into());
                body.push(format!("L_IH_{tag}_{j}:"));
                body.push(format!("setp.ge.u32 %p_done, %r_i, {width};"));
                body.push(format!("@%p_done bra L_IHE_{tag}_{j};"));
                body.push(format!("add.u32 %r_c, {cbase_reg}, %r_i;"));
                if j > 0 {
                    body.push(format!("add.u32 %r_c, %r_c, {};", j * total_conv_c));
                }
                body.push(format!("mul.wide.u32 %rd_off, %r_c, {hist_eb};"));
                body.push("add.u64 %rd_ptr, %rd_hin_r, %rd_off;".into());
                body.push(format!("add.u32 %r_soff, %r_i, {};", j * width));
                body.push(format!("mul.lo.u32 %r_soff, %r_soff, {hist_eb};"));
                body.push(format!("add.u32 %r_saddr, {smem_base_reg}, %r_soff;"));
                if hist_eb == 2 {
                    body.push("ld.global.u16 %uh0, [%rd_ptr];".into());
                    body.push("st.shared.u16 [%r_saddr], %uh0;".into());
                } else {
                    body.push("ld.global.f32 %f_tmp, [%rd_ptr];".into());
                    body.push("st.shared.f32 [%r_saddr], %f_tmp;".into());
                }
                body.push(format!("add.u32 %r_i, %r_i, {threads};"));
                body.push(format!("bra L_IH_{tag}_{j};"));
                body.push(format!("L_IHE_{tag}_{j}:"));
            }
        }
    }
    body.push("bar.sync 0;".into());

    // The head's gate constants: the law's rate `exp(log_a)` and a decay a head's bias, or a rated decay's rate.
    if !matches!(req.decay, DecayKind::None) {
        match spec.gates {
            StepGates::Given => {}
            StepGates::Law(_) => {
                body.push("mul.wide.u32 %rd_off, %r_h, 4;".into());
                body.push("add.u64 %rd_ptr, %rd_log_a, %rd_off;".into());
                body.push("ld.global.f32 %f_rate, [%rd_ptr];".into());
                body.push(format!("mul.f32 %f_rate, %f_rate, 0f{LOG2_E_BITS:08x};"));
                body.push(format!("{ex2} %f_rate, %f_rate;"));
                if matches!(req.decay, DecayKind::PerHead) {
                    body.push("add.u64 %rd_ptr, %rd_gbias, %rd_off;".into());
                    body.push("ld.global.f32 %f_gbias, [%rd_ptr];".into());
                }
            }
            StepGates::Rated => {
                body.push("mul.wide.u32 %rd_off, %r_h, 4;".into());
                body.push("add.u64 %rd_ptr, %rd_rate, %rd_off;".into());
                body.push("ld.global.f32 %f_rate, [%rd_ptr];".into());
            }
        }
    }

    // 2. Rolled outer token loop: `for %r_t = 0 .. %r_S`.
    body.push("mov.u32 %r_t, 0;".into());
    body.push("L_STEP_LOOP:".into());
    body.push("setp.ge.u32 %p_sdone, %r_t, %r_S;".into());
    body.push("@%p_sdone bra L_DONE;".into());

    // Precompute `[t, row, h]` state_out and `[row, t, h]` out base pointers for step `t` in u64.
    body.push("cvt.u64.u32 %rd_t, %r_t;".into());
    if !spec.last_only {
        body.push("mul.lo.u64 %rd_off, %rd_t, %rd_s_step;".into());
        body.push("add.u64 %rd_sout_t, %rd_sout, %rd_off;".into());
        body.push("add.u64 %rd_sout_t, %rd_sout_t, %rd_s_off;".into());
    }

    body.push("mul.wide.u32 %rd_rt, %r_row, %r_S;".into());
    body.push("add.u64 %rd_rt, %rd_rt, %rd_t;".into());
    body.push(format!("mul.lo.u64 %rd_rth, %rd_rt, {hv};"));
    body.push("cvt.u64.u32 %rd_off, %r_h;".into());
    body.push("add.u64 %rd_rth, %rd_rth, %rd_off;".into());
    body.push(format!("mul.lo.u64 %rd_v_off, %rd_rth, {dv_io_bytes};"));
    if spec.has_output {
        body.push(format!("mul.lo.u64 %rd_off, %rd_rth, {dv_out_bytes};"));
        body.push("add.u64 %rd_orow, %rd_out, %rd_off;".into());
    }
    if has_conv && !spec.last_only {
        body.push("mul.lo.u64 %rd_off, %rd_t, %rd_h_step;".into());
        body.push("add.u64 %rd_hout_t, %rd_hout, %rd_off;".into());
        body.push("add.u64 %rd_hout_t, %rd_hout_t, %rd_h_row;".into());
    }

    if spec.has_active {
        body.push("shl.b64 %rd_off, %rd_rt, 2;".into());
        body.push("add.u64 %rd_ptr, %rd_act, %rd_off;".into());
        body.push("ld.global.u32 %r_act, [%rd_ptr];".into());
        body.push("setp.ne.u32 %p_act, %r_act, 0;".into());
        body.push("@!%p_act bra L_IDLE;".into());
    }

    // 2a. ACTIVE TOKEN: optional causal conv (updating rounded SMEM history & `held_out[t]`) or direct Q/K/V load.
    if has_conv {
        body.push(format!("mul.lo.u64 %rd_tok_off, %rd_rt, {total_conv_c_io_bytes};"));
        body.push("add.u64 %rd_tok_r, %rd_tok, %rd_tok_off;".into());
        for (tag, width, cbase_reg, held_smem_reg, dst_smem_reg, is_qk) in [
            ("V", dv, "%r_vc_off", "%r_hv_base", "%r_v_base", false),
            ("Q", dk, "%r_qc_off", "%r_hq_base", "%r_q_base", true),
            ("K", dk, "%r_kc_off", "%r_hk_base", "%r_k_base", true),
        ] {
            body.push("mov.u32 %r_i, %r_tid;".into());
            body.push(format!("L_CV_{tag}:"));
            body.push(format!("setp.ge.u32 %p_done, %r_i, {width};"));
            body.push(format!("@%p_done bra L_CVE_{tag};"));
            body.push(format!("add.u32 %r_c, {cbase_reg}, %r_i;"));
            body.push(format!("mul.wide.u32 %rd_off, %r_c, {io_eb};"));
            body.push("add.u64 %rd_ptr, %rd_tok_r, %rd_off;".into());
            emit_scalar_load_to_f32(&mut body, "%f_tok", "%rd_ptr", spec.io_dtype);

            body.push("mov.f32 %f_acc, 0f00000000;".into());
            // Causal taps `[0..hist_len]` over SMEM history rounded to `io_dtype`, then tap `hist_len` over `%f_tok`,
            // summed from the oldest, the bias added last (Dew's `short_conv.preactivation`, the conv's order).
            for j in 0..hist_len {
                body.push(format!("add.u32 %r_soff, %r_i, {};", j * width));
                body.push(format!("mul.lo.u32 %r_soff, %r_soff, {hist_eb};"));
                body.push(format!("add.u32 %r_saddr, {held_smem_reg}, %r_soff;"));
                emit_shared_load_to_f32(&mut body, "%f_hv", "%r_saddr", spec.hist_dtype);
                if spec.hist_dtype != spec.io_dtype {
                    emit_round_to_io_f32(&mut body, "%f_hv", spec.io_dtype);
                }
                body.push(format!("mul.lo.u32 %r_tc, %r_c, {};", req.conv_width));
                if j > 0 {
                    body.push(format!("add.u32 %r_tc, %r_tc, {j};"));
                }
                body.push(format!("mul.wide.u32 %rd_off, %r_tc, {taps_eb};"));
                body.push("add.u64 %rd_ptr, %rd_taps, %rd_off;".into());
                emit_scalar_load_to_f32(&mut body, "%f_tw", "%rd_ptr", spec.taps_dtype);
                body.push("fma.rn.f32 %f_acc, %f_hv, %f_tw, %f_acc;".into());
            }
            body.push(format!("mul.lo.u32 %r_tc, %r_c, {};", req.conv_width));
            body.push(format!("add.u32 %r_tc, %r_tc, {hist_len};"));
            body.push(format!("mul.wide.u32 %rd_off, %r_tc, {taps_eb};"));
            body.push("add.u64 %rd_ptr, %rd_taps, %rd_off;".into());
            emit_scalar_load_to_f32(&mut body, "%f_tw", "%rd_ptr", spec.taps_dtype);
            body.push("fma.rn.f32 %f_acc, %f_tok, %f_tw, %f_acc;".into());
            if req.has_bias {
                body.push(format!("mul.wide.u32 %rd_off, %r_c, {cbias_eb};"));
                body.push("add.u64 %rd_ptr, %rd_cbias, %rd_off;".into());
                emit_scalar_load_to_f32(&mut body, "%f_tw", "%rd_ptr", spec.cbias_dtype);
                body.push("add.f32 %f_acc, %f_acc, %f_tw;".into());
            }
            if req.has_silu {
                emit_gate_act_f32(&mut body, "%f_acc", "%f_acc", None, GateActivation::Silu, req.accurate);
            }
            body.push("shl.b32 %r_soff, %r_i, 2;".into());
            body.push(format!("add.u32 %r_saddr, {dst_smem_reg}, %r_soff;"));
            body.push("st.shared.f32 [%r_saddr], %f_acc;".into());

            // Shift SMEM history `window[1..]` rounded to `hist_dtype` & write `held_out[t]`.
            for j in 0..hist_len {
                if j + 1 < hist_len {
                    body.push(format!("add.u32 %r_soff, %r_i, {};", (j + 1) * width));
                    body.push(format!("mul.lo.u32 %r_soff, %r_soff, {hist_eb};"));
                    body.push(format!("add.u32 %r_saddr, {held_smem_reg}, %r_soff;"));
                    emit_shared_load_to_f32(&mut body, "%f_nh", "%r_saddr", spec.hist_dtype);
                } else {
                    body.push("mov.f32 %f_nh, %f_tok;".into());
                }
                body.push(format!("add.u32 %r_soff, %r_i, {};", j * width));
                body.push(format!("mul.lo.u32 %r_soff, %r_soff, {hist_eb};"));
                body.push(format!("add.u32 %r_saddr, {held_smem_reg}, %r_soff;"));
                emit_shared_store_from_f32(&mut body, "%f_nh", "%r_saddr", spec.hist_dtype);
                if spec.last_only {
                    continue;
                }
                if is_qk {
                    body.push(format!("@!%p_wqk bra L_CVH_{tag}_{j};"));
                }
                body.push(format!("add.u32 %r_hc, %r_c, {};", j * total_conv_c));
                body.push(format!("mul.wide.u32 %rd_off, %r_hc, {hist_eb};"));
                body.push("add.u64 %rd_ptr, %rd_hout_t, %rd_off;".into());
                emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_nh", spec.hist_dtype);
                if is_qk {
                    body.push(format!("L_CVH_{tag}_{j}:"));
                }
            }
            body.push(format!("add.u32 %r_i, %r_i, {threads};"));
            body.push(format!("bra L_CV_{tag};"));
            body.push(format!("L_CVE_{tag}:"));
        }
    } else {
        body.push(format!("mul.lo.u64 %rd_rtk, %rd_rt, {hk};"));
        body.push("cvt.u64.u32 %rd_off, %r_kh;".into());
        body.push("add.u64 %rd_rtk, %rd_rtk, %rd_off;".into());
        body.push(format!("mul.lo.u64 %rd_qk_off, %rd_rtk, {dk_io_bytes};"));
        body.push("add.u64 %rd_qrow, %rd_q, %rd_qk_off;".into());
        body.push("add.u64 %rd_krow, %rd_k, %rd_qk_off;".into());
        body.push("add.u64 %rd_vrow, %rd_v, %rd_v_off;".into());

        body.push("mov.u32 %r_i, %r_tid;".into());
        body.push("L_LD_QK:".into());
        body.push(format!("setp.ge.u32 %p_done, %r_i, {dk};"));
        body.push("@%p_done bra L_LD_QKE;".into());
        body.push(format!("mul.wide.u32 %rd_off, %r_i, {io_eb};"));
        body.push("add.u64 %rd_ptr, %rd_qrow, %rd_off;".into());
        emit_scalar_load_to_f32(&mut body, "%f_qv", "%rd_ptr", spec.io_dtype);
        body.push("add.u64 %rd_ptr, %rd_krow, %rd_off;".into());
        emit_scalar_load_to_f32(&mut body, "%f_kv", "%rd_ptr", spec.io_dtype);
        body.push("shl.b32 %r_soff, %r_i, 2;".into());
        body.push("add.u32 %r_saddr, %r_q_base, %r_soff;".into());
        body.push("st.shared.f32 [%r_saddr], %f_qv;".into());
        body.push("add.u32 %r_saddr, %r_k_base, %r_soff;".into());
        body.push("st.shared.f32 [%r_saddr], %f_kv;".into());
        body.push(format!("add.u32 %r_i, %r_i, {threads};"));
        body.push("bra L_LD_QK;".into());
        body.push("L_LD_QKE:".into());

        body.push("mov.u32 %r_i, %r_tid;".into());
        body.push("L_LD_V:".into());
        body.push(format!("setp.ge.u32 %p_done, %r_i, {dv};"));
        body.push("@%p_done bra L_LD_VE;".into());
        body.push(format!("mul.wide.u32 %rd_off, %r_i, {io_eb};"));
        body.push("add.u64 %rd_ptr, %rd_vrow, %rd_off;".into());
        emit_scalar_load_to_f32(&mut body, "%f_vv", "%rd_ptr", spec.io_dtype);
        body.push("shl.b32 %r_soff, %r_i, 2;".into());
        body.push("add.u32 %r_saddr, %r_v_base, %r_soff;".into());
        body.push("st.shared.f32 [%r_saddr], %f_vv;".into());
        body.push(format!("add.u32 %r_i, %r_i, {threads};"));
        body.push("bra L_LD_V;".into());
        body.push("L_LD_VE:".into());
    }
    body.push("bar.sync 0;".into());

    // 2b. Optional Q/K L2 normalization + query scale, plus decay & beta staging.
    if spec.qk_l2norm {
        let l2_eps = 1e-6f32.to_bits();
        for (tag, smem_reg, apply_scale) in [("Q", "%r_q_base", true), ("K", "%r_k_base", false)] {
            body.push("mov.f32 %f_sq, 0f00000000;".into());
            body.push("mov.u32 %r_i, %r_tid;".into());
            body.push(format!("L_L2S_{tag}:"));
            body.push(format!("setp.ge.u32 %p_done, %r_i, {dk};"));
            body.push(format!("@%p_done bra L_L2SE_{tag};"));
            body.push("shl.b32 %r_soff, %r_i, 2;".into());
            body.push(format!("add.u32 %r_saddr, {smem_reg}, %r_soff;"));
            body.push("ld.shared.f32 %f_tmp, [%r_saddr];".into());
            body.push("fma.rn.f32 %f_sq, %f_tmp, %f_tmp, %f_sq;".into());
            body.push(format!("add.u32 %r_i, %r_i, {threads};"));
            body.push(format!("bra L_L2S_{tag};"));
            body.push(format!("L_L2SE_{tag}:"));
            emit_block_reduce_f32(&mut body, "%f_sq", "%f_inv", ReduceOp::Sum, warps, 0, &format!("l2_{tag}"));
            body.push(format!("add.f32 %f_inv, %f_inv, 0f{l2_eps:08x};"));
            if req.accurate {
                body.push("sqrt.rn.f32 %f_inv, %f_inv;".into());
                body.push("div.rn.f32 %f_inv, 0f3f800000, %f_inv;".into());
            } else {
                body.push("rsqrt.approx.ftz.f32 %f_inv, %f_inv;".into());
            }
            if apply_scale && apply_q_scale {
                body.push(format!("mul.f32 %f_inv, %f_inv, 0f{q_scale_bits:08x};"));
            }
            body.push("mov.u32 %r_i, %r_tid;".into());
            body.push(format!("L_L2M_{tag}:"));
            body.push(format!("setp.ge.u32 %p_done, %r_i, {dk};"));
            body.push(format!("@%p_done bra L_L2ME_{tag};"));
            body.push("shl.b32 %r_soff, %r_i, 2;".into());
            body.push(format!("add.u32 %r_saddr, {smem_reg}, %r_soff;"));
            body.push("ld.shared.f32 %f_tmp, [%r_saddr];".into());
            body.push("mul.f32 %f_tmp, %f_tmp, %f_inv;".into());
            body.push("st.shared.f32 [%r_saddr], %f_tmp;".into());
            body.push(format!("add.u32 %r_i, %r_i, {threads};"));
            body.push(format!("bra L_L2M_{tag};"));
            body.push(format!("L_L2ME_{tag}:"));
            body.push("bar.sync 0;".into());
        }
    } else if apply_q_scale {
        body.push("mov.u32 %r_i, %r_tid;".into());
        body.push("L_QSC:".into());
        body.push(format!("setp.ge.u32 %p_done, %r_i, {dk};"));
        body.push("@%p_done bra L_QSCE;".into());
        body.push("shl.b32 %r_soff, %r_i, 2;".into());
        body.push("add.u32 %r_saddr, %r_q_base, %r_soff;".into());
        body.push("ld.shared.f32 %f_tmp, [%r_saddr];".into());
        body.push(format!("mul.f32 %f_tmp, %f_tmp, 0f{q_scale_bits:08x};"));
        body.push("st.shared.f32 [%r_saddr], %f_tmp;".into());
        body.push(format!("add.u32 %r_i, %r_i, {threads};"));
        body.push("bra L_QSC;".into());
        body.push("L_QSCE:".into());
        body.push("bar.sync 0;".into());
    }

    // The token's decay and write gate: as given, rated, or by the gate law from their pre-activations.
    body.push("mov.f32 %f_g_head, 0f3f800000;".into());
    let law = match spec.gates {
        StepGates::Law(law) => Some(law),
        StepGates::Given | StepGates::Rated => None,
    };
    if matches!(req.decay, DecayKind::PerHead) {
        match spec.gates {
            StepGates::Given => {
                body.push("shl.b64 %rd_off, %rd_rth, 2;".into());
                body.push("add.u64 %rd_ptr, %rd_g, %rd_off;".into());
                body.push("ld.global.f32 %f_tmp, [%rd_ptr];".into());
                body.push(format!("{ex2} %f_g_head, %f_tmp;"));
            }
            StepGates::Law(law) => {
                body.push(format!("mul.lo.u64 %rd_off, %rd_rth, {};", law.dtype.element_bytes()));
                body.push("add.u64 %rd_ptr, %rd_g, %rd_off;".into());
                emit_scalar_load_to_f32(&mut body, "%f_pre", "%rd_ptr", law.dtype);
                body.push("add.f32 %f_pre, %f_pre, %f_gbias;".into());
                emit_gate_law(&mut body, law, "%f_pre", "%f_g_head", ex2);
            }
            StepGates::Rated => {
                // The rate times the write gate, the decay's natural log.
                body.push("shl.b64 %rd_off, %rd_rth, 2;".into());
                body.push("add.u64 %rd_ptr, %rd_beta, %rd_off;".into());
                body.push("ld.global.f32 %f_tmp, [%rd_ptr];".into());
                body.push("mul.f32 %f_tmp, %f_tmp, %f_rate;".into());
                body.push(format!("mul.f32 %f_tmp, %f_tmp, 0f{LOG2_E_BITS:08x};"));
                body.push(format!("{ex2} %f_g_head, %f_tmp;"));
            }
        }
    } else if matches!(req.decay, DecayKind::PerKeyDim) {
        let g_eb = law.map_or(4, |law| law.dtype.element_bytes());
        body.push(format!("mul.lo.u64 %rd_grow, %rd_rth, {};", dk * g_eb));
        body.push("add.u64 %rd_grow, %rd_g, %rd_grow;".into());
        body.push("mov.u32 %r_i, %r_tid;".into());
        body.push("L_STG_G:".into());
        body.push(format!("setp.ge.u32 %p_done, %r_i, {dk};"));
        body.push("@%p_done bra L_STG_GE;".into());
        body.push(format!("mul.wide.u32 %rd_off, %r_i, {g_eb};"));
        body.push("add.u64 %rd_ptr, %rd_grow, %rd_off;".into());
        match law {
            None => {
                body.push("ld.global.f32 %f_tmp, [%rd_ptr];".into());
                body.push(format!("{ex2} %f_tmp, %f_tmp;"));
            }
            Some(law) => {
                emit_scalar_load_to_f32(&mut body, "%f_pre", "%rd_ptr", law.dtype);
                // The key dimension's bias, `gbias [Hv, Dk]`.
                body.push(format!("mul.wide.u32 %rd_off, %r_h, {};", dk * 4));
                body.push("add.u64 %rd_ptr, %rd_gbias, %rd_off;".into());
                body.push("mul.wide.u32 %rd_off, %r_i, 4;".into());
                body.push("add.u64 %rd_ptr, %rd_ptr, %rd_off;".into());
                body.push("ld.global.f32 %f_tmp, [%rd_ptr];".into());
                body.push("add.f32 %f_pre, %f_pre, %f_tmp;".into());
                emit_gate_law(&mut body, law, "%f_pre", "%f_tmp", ex2);
            }
        }
        body.push("shl.b32 %r_soff, %r_i, 2;".into());
        body.push("add.u32 %r_saddr, %r_g_base, %r_soff;".into());
        body.push("st.shared.f32 [%r_saddr], %f_tmp;".into());
        body.push(format!("add.u32 %r_i, %r_i, {threads};"));
        body.push("bra L_STG_G;".into());
        body.push("L_STG_GE:".into());
        body.push("bar.sync 0;".into());
    }
    body.push("mov.f32 %f_beta, 0f3f800000;".into());
    if reads_beta {
        match law {
            // The law's step itself, Mamba-2's `dt`.
            Some(GateLaw { write_step: true, .. }) => body.push("mov.f32 %f_beta, %f_step;".into()),
            Some(law) => {
                body.push(format!("mul.lo.u64 %rd_off, %rd_rth, {};", law.dtype.element_bytes()));
                body.push("add.u64 %rd_ptr, %rd_beta, %rd_off;".into());
                emit_scalar_load_to_f32(&mut body, "%f_beta", "%rd_ptr", law.dtype);
                emit_sigmoid(&mut body, "%f_beta", ex2);
            }
            None => {
                body.push("shl.b64 %rd_off, %rd_rth, 2;".into());
                body.push("add.u64 %rd_ptr, %rd_beta, %rd_off;".into());
                body.push("ld.global.f32 %f_beta, [%rd_ptr];".into());
            }
        }
    }
    // The own write's weight `(q * own)^T ((beta k) c^T)` is `s c`, `s = sum_k (q own)_k (beta k)_k` a head's
    // one sum, the write gate scaling the key before it enters it as the write does.
    if spec.has_own {
        body.push(format!("mul.wide.u32 %rd_off, %r_h, {dk_f32_bytes};"));
        body.push("add.u64 %rd_grow, %rd_own, %rd_off;".into());
        body.push("mov.f32 %f_sq, 0f00000000;".into());
        body.push("mov.u32 %r_i, %r_tid;".into());
        body.push("L_OWN:".into());
        body.push(format!("setp.ge.u32 %p_done, %r_i, {dk};"));
        body.push("@%p_done bra L_OWNE;".into());
        body.push("shl.b32 %r_soff, %r_i, 2;".into());
        body.push("add.u32 %r_saddr, %r_q_base, %r_soff;".into());
        body.push("ld.shared.f32 %f_qv, [%r_saddr];".into());
        body.push("add.u32 %r_saddr, %r_k_base, %r_soff;".into());
        body.push("ld.shared.f32 %f_kv, [%r_saddr];".into());
        body.push("mul.wide.u32 %rd_off, %r_i, 4;".into());
        body.push("add.u64 %rd_ptr, %rd_grow, %rd_off;".into());
        body.push("ld.global.f32 %f_tmp, [%rd_ptr];".into());
        body.push("mul.f32 %f_qv, %f_qv, %f_tmp;".into());
        body.push("mul.f32 %f_kv, %f_kv, %f_beta;".into());
        body.push("fma.rn.f32 %f_sq, %f_qv, %f_kv, %f_sq;".into());
        body.push(format!("add.u32 %r_i, %r_i, {threads};"));
        body.push("bra L_OWN;".into());
        body.push("L_OWNE:".into());
        emit_block_reduce_f32(&mut body, "%f_sq", "%f_own", ReduceOp::Sum, warps, 0, "own");
    }

    // 2c. Two-pass overflow-safe delta-rule over SMEM-resident state (`state_smem[0..Dk, dv]`).
    body.push("mov.u32 %r_col, %r_tid;".into());
    body.push("L_COL:".into());
    body.push(format!("setp.ge.u32 %p_done, %r_col, {dv};"));
    body.push("@%p_done bra L_COLE;".into());
    body.push("shl.b32 %r_soff, %r_col, 2;".into());
    body.push("add.u32 %r_saddr, %r_v_base, %r_soff;".into());
    body.push("ld.shared.f32 %f_vv, [%r_saddr];".into());

    body.push("mov.f32 %f_y0, 0f00000000;".into());
    body.push("mov.f32 %f_vh, 0f00000000;".into());
    body.push("mov.u32 %r_k, 0;".into());
    body.push("L_P1:".into());
    body.push(format!("setp.ge.u32 %p_kdone, %r_k, {dk};"));
    body.push("@%p_kdone bra L_P1E;".into());
    body.push("shl.b32 %r_k4, %r_k, 2;".into());
    body.push("add.u32 %r_saddr, %r_q_base, %r_k4;".into());
    body.push("ld.shared.f32 %f_qv, [%r_saddr];".into());
    body.push("add.u32 %r_saddr, %r_k_base, %r_k4;".into());
    body.push("ld.shared.f32 %f_kv, [%r_saddr];".into());
    if matches!(req.decay, DecayKind::PerKeyDim) {
        body.push("add.u32 %r_saddr, %r_g_base, %r_k4;".into());
        body.push("ld.shared.f32 %f_dec, [%r_saddr];".into());
    } else {
        body.push("mov.f32 %f_dec, %f_g_head;".into());
    }
    body.push(format!("mad.lo.u32 %r_soff, %r_k, {dv}, %r_col;"));
    body.push(format!("mul.lo.u32 %r_soff, %r_soff, {state_eb};"));
    body.push("add.u32 %r_saddr, %r_st_base, %r_soff;".into());
    emit_shared_load_to_f32(&mut body, "%f_h", "%r_saddr", spec.state_dtype);
    if spec.readout == StagedReadout::Before {
        body.push("fma.rn.f32 %f_y0, %f_qv, %f_h, %f_y0;".into());
    } else {
        body.push("mul.f32 %f_tmp, %f_qv, %f_dec;".into());
        body.push("fma.rn.f32 %f_y0, %f_tmp, %f_h, %f_y0;".into());
    }
    if req.delta_rule {
        body.push("mul.f32 %f_tmp, %f_kv, %f_dec;".into());
        body.push("fma.rn.f32 %f_vh, %f_tmp, %f_h, %f_vh;".into());
    }
    body.push("add.u32 %r_k, %r_k, 1;".into());
    body.push("bra L_P1;".into());
    body.push("L_P1E:".into());

    if req.delta_rule {
        body.push("sub.f32 %f_corr, %f_vv, %f_vh;".into());
    } else {
        body.push("mov.f32 %f_corr, %f_vv;".into());
    }

    body.push("mov.f32 %f_y1, 0f00000000;".into());
    body.push("mov.u32 %r_k, 0;".into());
    body.push("L_P2:".into());
    body.push(format!("setp.ge.u32 %p_kdone, %r_k, {dk};"));
    body.push("@%p_kdone bra L_P2E;".into());
    body.push("shl.b32 %r_k4, %r_k, 2;".into());
    if spec.readout == StagedReadout::After {
        body.push("add.u32 %r_saddr, %r_q_base, %r_k4;".into());
        body.push("ld.shared.f32 %f_qv, [%r_saddr];".into());
    }
    body.push("add.u32 %r_saddr, %r_k_base, %r_k4;".into());
    body.push("ld.shared.f32 %f_kv, [%r_saddr];".into());
    if matches!(req.decay, DecayKind::PerKeyDim) {
        body.push("add.u32 %r_saddr, %r_g_base, %r_k4;".into());
        body.push("ld.shared.f32 %f_dec, [%r_saddr];".into());
    } else {
        body.push("mov.f32 %f_dec, %f_g_head;".into());
    }
    body.push(format!("mad.lo.u32 %r_se, %r_k, {dv}, %r_col;"));
    body.push(format!("mul.lo.u32 %r_soff, %r_se, {state_eb};"));
    body.push("add.u32 %r_saddr, %r_st_base, %r_soff;".into());
    emit_shared_load_to_f32(&mut body, "%f_h", "%r_saddr", spec.state_dtype);
    // Overflow-safe order (`recurrence.py:323`): `(k * beta) * corr`.
    body.push("mul.f32 %f_wr, %f_kv, %f_beta;".into());
    body.push("mul.f32 %f_wr, %f_wr, %f_corr;".into());
    body.push("fma.rn.f32 %f_h, %f_h, %f_dec, %f_wr;".into());
    if spec.readout == StagedReadout::After {
        body.push("fma.rn.f32 %f_y1, %f_qv, %f_wr, %f_y1;".into());
    }

    if !spec.last_only {
        body.push(format!("mul.wide.u32 %rd_off, %r_se, {state_eb};"));
        body.push("add.u64 %rd_ptr, %rd_sout_t, %rd_off;".into());
    }
    if matches!(spec.state_dtype, ReductionIoDType::Bf16) && spec.stochastic_bf16_state {
        emit_salted_bf16_to_uh0(&mut body, "%f_h", "%f_kv", "%f_vv");
        body.push("st.shared.u16 [%r_saddr], %uh0;".into());
        if !spec.last_only {
            body.push("st.global.u16 [%rd_ptr], %uh0;".into());
        }
    } else {
        emit_shared_store_from_f32(&mut body, "%f_h", "%r_saddr", spec.state_dtype);
        if !spec.last_only {
            emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_h", spec.state_dtype);
        }
    }
    body.push("add.u32 %r_k, %r_k, 1;".into());
    body.push("bra L_P2;".into());
    body.push("L_P2E:".into());

    if spec.readout == StagedReadout::After {
        body.push("add.f32 %f_y0, %f_y0, %f_y1;".into());
    }
    if spec.has_own {
        body.push("fma.rn.f32 %f_y0, %f_own, %f_corr, %f_y0;".into());
    }
    if req.has_skip {
        body.push("fma.rn.f32 %f_y0, %f_skip, %f_vv, %f_y0;".into());
    }
    if spec.has_gated_rmsnorm {
        body.push("shl.b32 %r_soff, %r_col, 2;".into());
        body.push("add.u32 %r_saddr, %r_o_base, %r_soff;".into());
        body.push("st.shared.f32 [%r_saddr], %f_y0;".into());
    } else if spec.has_output {
        body.push(format!("mul.wide.u32 %rd_off, %r_col, {out_eb};"));
        body.push("add.u64 %rd_ptr, %rd_orow, %rd_off;".into());
        emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_y0", spec.out_dtype);
    }
    body.push(format!("add.u32 %r_col, %r_col, {threads};"));
    body.push("bra L_COL;".into());
    body.push("L_COLE:".into());

    // 2d. Optional Fused Gated RMSNorm Epilogue (`gate_after` or `gate_first`).
    if spec.has_gated_rmsnorm {
        body.push("bar.sync 0;".into());
        body.push("add.u64 %rd_zrow, %rd_z, %rd_v_off;".into());
        body.push("mov.f32 %f_sq, 0f00000000;".into());
        body.push("mov.u32 %r_col, %r_tid;".into());
        body.push("L_GN1:".into());
        body.push(format!("setp.ge.u32 %p_done, %r_col, {dv};"));
        body.push("@%p_done bra L_GN1E;".into());
        body.push("shl.b32 %r_soff, %r_col, 2;".into());
        body.push("add.u32 %r_saddr, %r_o_base, %r_soff;".into());
        body.push("ld.shared.f32 %f_y0, [%r_saddr];".into());
        if spec.norm_round_in {
            emit_round_to_io_f32(&mut body, "%f_y0", spec.io_dtype);
            body.push("st.shared.f32 [%r_saddr], %f_y0;".into());
        }
        if spec.gate_first {
            body.push(format!("mul.wide.u32 %rd_off, %r_col, {io_eb};"));
            body.push("add.u64 %rd_ptr, %rd_zrow, %rd_off;".into());
            emit_scalar_load_to_f32(&mut body, "%f_zv", "%rd_ptr", spec.io_dtype);
            emit_gate_act_f32(&mut body, "%f_zv", "%f_zv", None, spec.gate_activation, req.accurate);
            body.push("mul.f32 %f_y0, %f_y0, %f_zv;".into());
            body.push("st.shared.f32 [%r_saddr], %f_y0;".into());
        }
        body.push("fma.rn.f32 %f_sq, %f_y0, %f_y0, %f_sq;".into());
        body.push(format!("add.u32 %r_col, %r_col, {threads};"));
        body.push("bra L_GN1;".into());
        body.push("L_GN1E:".into());
        emit_block_reduce_f32(&mut body, "%f_sq", "%f_inv", ReduceOp::Sum, warps, 0, "gn_rms");
        let inv_dv_bits = (1.0f32 / (dv as f32)).to_bits();
        body.push(format!("mul.f32 %f_inv, %f_inv, 0f{inv_dv_bits:08x};"));
        body.push(format!("add.f32 %f_inv, %f_inv, 0f{norm_eps_bits:08x};"));
        if req.accurate {
            body.push("sqrt.rn.f32 %f_inv, %f_inv;".into());
            body.push("div.rn.f32 %f_inv, 0f3f800000, %f_inv;".into());
        } else {
            body.push("rsqrt.approx.ftz.f32 %f_inv, %f_inv;".into());
        }

        body.push("mov.u32 %r_col, %r_tid;".into());
        body.push("L_GN2:".into());
        body.push(format!("setp.ge.u32 %p_done, %r_col, {dv};"));
        body.push("@%p_done bra L_GN2E;".into());
        body.push("shl.b32 %r_soff, %r_col, 2;".into());
        body.push("add.u32 %r_saddr, %r_o_base, %r_soff;".into());
        body.push("ld.shared.f32 %f_y0, [%r_saddr];".into());
        body.push("mul.f32 %f_y0, %f_y0, %f_inv;".into());
        body.push(format!("mul.wide.u32 %rd_off, %r_col, {ow_eb};"));
        body.push("add.u64 %rd_ptr, %rd_ow, %rd_off;".into());
        emit_scalar_load_to_f32(&mut body, "%f_ow", "%rd_ptr", spec.out_weight_dtype);
        if spec.norm_rounded {
            emit_round_to_io_f32(&mut body, "%f_y0", spec.out_dtype);
            emit_round_to_io_f32(&mut body, "%f_ow", spec.out_dtype);
        }
        body.push("mul.f32 %f_y0, %f_y0, %f_ow;".into());
        if spec.norm_rounded {
            emit_round_to_io_f32(&mut body, "%f_y0", spec.out_dtype);
        }
        if !spec.gate_first {
            body.push(format!("mul.wide.u32 %rd_off, %r_col, {io_eb};"));
            body.push("add.u64 %rd_ptr, %rd_zrow, %rd_off;".into());
            emit_scalar_load_to_f32(&mut body, "%f_zv", "%rd_ptr", spec.io_dtype);
            emit_gate_act_f32(&mut body, "%f_zv", "%f_zv", None, spec.gate_activation, req.accurate);
            body.push("mul.f32 %f_y0, %f_y0, %f_zv;".into());
        }
        body.push(format!("mul.wide.u32 %rd_off, %r_col, {out_eb};"));
        body.push("add.u64 %rd_ptr, %rd_orow, %rd_off;".into());
        emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_y0", spec.out_dtype);
        body.push(format!("add.u32 %r_col, %r_col, {threads};"));
        body.push("bra L_GN2;".into());
        body.push("L_GN2E:".into());
    }

    if spec.has_active {
        body.push("bra L_STEP_NEXT;".into());
        // 2e. INACTIVE TOKEN: preserve SMEM state & history untouched; emit zero output & copy unchanged state/history.
        body.push("L_IDLE:".into());
        if !spec.last_only {
            emit_staged_state_copy(&mut body, "ID", "%rd_sout_t", state_elems, state_eb, threads, spec.state_dtype);
        }
        if spec.has_output {
            body.push("mov.f32 %f_y0, 0f00000000;".into());
            body.push("mov.u32 %r_col, %r_tid;".into());
            body.push("L_ID_O:".into());
            body.push(format!("setp.ge.u32 %p_done, %r_col, {dv};"));
            body.push("@%p_done bra L_ID_OE;".into());
            body.push(format!("mul.wide.u32 %rd_off, %r_col, {out_eb};"));
            body.push("add.u64 %rd_ptr, %rd_orow, %rd_off;".into());
            emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_y0", spec.out_dtype);
            body.push(format!("add.u32 %r_col, %r_col, {threads};"));
            body.push("bra L_ID_O;".into());
            body.push("L_ID_OE:".into());
        }
        if has_conv && !spec.last_only {
            emit_staged_history_copy(&mut body, "ID", "%rd_hout_t", &streams, (hist_len, total_conv_c, hist_eb), threads);
        }
    }

    body.push("L_STEP_NEXT:".into());
    body.push("bar.sync 0;".into());
    body.push("add.u32 %r_t, %r_t, 1;".into());
    body.push("bra L_STEP_LOOP;".into());

    // 3. With `last_only`, the state and history the last token left, out of shared memory once (the loop's
    // last `bar.sync` has made every thread's writes visible).
    body.push("L_DONE:".into());
    if spec.last_only {
        body.push("add.u64 %rd_sout_t, %rd_sout, %rd_s_off;".into());
        emit_staged_state_copy(&mut body, "FIN", "%rd_sout_t", state_elems, state_eb, threads, spec.state_dtype);
        if has_conv {
            body.push("add.u64 %rd_hout_t, %rd_hout, %rd_h_row;".into());
            emit_staged_history_copy(&mut body, "FIN", "%rd_hout_t", &streams, (hist_len, total_conv_c, hist_eb), threads);
        }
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
                "%p_oob", "%p_wqk", "%p_done", "%p_sdone", "%p_kdone", "%p_act", "%p_fin",
                "%p_sig_zero", "%p_lane0", "%p_w0", "%p_inw", "%p_gl",
            ],
        ),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::B16, &["%h0"]),
        PtxRegDecl::named(PtxType::B32, &["%b_shfl_in", "%b_shfl_out"]),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_B", "%r_S", "%r_tid", "%r_bh", "%r_row", "%r_h", "%r_kh", "%r_hmod",
                "%r_smem_base", "%r_q_base", "%r_k_base", "%r_g_base", "%r_v_base", "%r_o_base",
                "%r_st_base", "%r_hv_base", "%r_hq_base", "%r_hk_base", "%r_vc_off", "%r_qc_off",
                "%r_kc_off", "%r_t", "%r_i", "%r_c", "%r_hc",
                "%r_tc", "%r_col", "%r_k", "%r_k4", "%r_se", "%r_soff", "%r_saddr", "%r_cvt",
                "%r_sb0", "%r_sb1", "%r_sb2", "%r_warp", "%r_lane", "%r_act",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_BH", "%rd_rt", "%rd_rth", "%rd_rtk",
                "%rd_tok", "%rd_tok_r", "%rd_tok_off", "%rd_hin", "%rd_hin_r", "%rd_hout",
                "%rd_hout_t", "%rd_h_row", "%rd_h_step", "%rd_taps", "%rd_cbias", "%rd_q", "%rd_k",
                "%rd_v", "%rd_qrow", "%rd_krow", "%rd_vrow", "%rd_qk_off", "%rd_sin", "%rd_sin_h",
                "%rd_sout", "%rd_sout_t", "%rd_s_off", "%rd_s_step", "%rd_g", "%rd_grow",
                "%rd_beta", "%rd_skip", "%rd_own", "%rd_act", "%rd_z", "%rd_zrow", "%rd_ow", "%rd_out",
                "%rd_orow", "%rd_v_off", "%rd_smem", "%rd_t", "%rd_off", "%rd_ptr", "%rd_log_a", "%rd_gbias",
                "%rd_rate",
            ],
        ),
        PtxRegDecl::named(
            PtxType::F32,
            &[
                "%f_g_head", "%f_beta", "%f_skip", "%f_tmp", "%f_tok", "%f_acc", "%f_hv", "%f_tw",
                "%f_nh", "%f_qv", "%f_kv", "%f_vv", "%f_dec", "%f_h", "%f_y0", "%f_y1", "%f_vh",
                "%f_corr", "%f_wr", "%f_sq", "%f_inv", "%f_zv", "%f_ow", "%f_sig_tmp",
                "%f_one_m_sig", "%f_shfl", "%f_wacc", "%f_own", "%f_pre", "%f_gl", "%f_lu", "%f_du", "%f_step", "%f_rate",
                "%f_gbias",
            ],
        ),
    ];

    finalize_planned_recurrence_kernel(
        Emitter::RecurrenceStep,
        facts,
        planned,
        1,
        Some("smem_stg".into()),
        reg_decls,
        body,
    )
}

#[cfg(test)]
mod staged_tests {
    use super::*;
    use crate::codegen::ir::MmaDType;
    use crate::codegen::machine::launch::{
        ParamVal, bf16_bytes, bf16_to_f32, f16_to_f32, f32_bytes, f32_to_bf16, f32_to_f16, read_bf16s,
        read_f32s, run_ptx_grid, s32_bytes,
    };

    #[test]
    fn behavioral_witness_staged_multi_token_gdn_verify_with_conv_active_and_gated_rmsnorm() {
        // S=4 speculative verify in ONE launch with fused K=4 SiLU causal conv, GQA (Hv=4, Hk=2),
        // Q/K L2 norm + q_scale, BF16 SMEM-resident state rounded after every token, active=[1,1,0,1]
        // (inactive token t=2 outputs zeros and keeps state & history unchanged), and Gated RMSNorm.
        let (rows, steps, hv, hk, dk, dv, kw) = (2usize, 4usize, 4usize, 2usize, 16usize, 16usize, 4usize);
        let hist_len = kw - 1;
        let group = hv / hk;
        let total_c = 2 * hk * dk + hv * dv;
        let q_scale = (dk as f32).powf(-0.5);
        let norm_eps = 1e-6f32;

        let req = RecurrencePlanRequest {
            kind: RecurrenceKernelKind::RecurrentStepStaged,
            dtype: MmaDType::Bf16,
            decay: DecayKind::PerHead,
            delta_rule: true,
            batch: rows as u32,
            seq_len: steps as u32,
            num_heads: hv as u32,
            key_dim: dk as u32,
            value_dim: dv as u32,
            conv_width: kw as u32,
            has_skip: false,
            has_state_in: true,
            has_state_out: true,
            has_silu: true,
            has_bias: true,
            accurate: true,
            uses_pdl: false,
            requested_chunk_size: 1,
            requested_value_block: dv as u32,
        };
        let spec = RecurrenceStagedStepSpec {
            target_sm: TargetSm::Sm103a,
            io_dtype: ReductionIoDType::Bf16,
            state_dtype: ReductionIoDType::Bf16,
            hist_dtype: ReductionIoDType::Bf16,
            taps_dtype: ReductionIoDType::F32,
            cbias_dtype: ReductionIoDType::F32,
            out_weight_dtype: ReductionIoDType::F32,
            req,
            key_heads: hk as u32,
            conv_order: ConvChannelOrder::Vqk,
            has_active: true,
            qk_l2norm: true,
            q_scale_bits: q_scale.to_bits(),
            has_gated_rmsnorm: true,
            gate_first: false,
            norm_eps_bits: norm_eps.to_bits(),
            norm_round_in: false,
            stochastic_bf16_state: false,
            last_only: false,
            has_output: true,
            out_dtype: ReductionIoDType::Bf16,
            has_write_gate: false,
            readout: StagedReadout::After,
            has_own: false,
            gate_activation: GateActivation::Silu,
            norm_rounded: false,
            gates: StepGates::Given,
        };
        let kern = emit_recurrence_step_staged_ptx(spec).unwrap();

        let tok: Vec<f32> = (0..rows * steps * total_c)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 7 + 3) % 19) as f32 - 9.0) * 0.1)))
            .collect();
        let held_in: Vec<f32> = (0..rows * hist_len * total_c)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 5 + 1) % 13) as f32 - 6.0) * 0.1)))
            .collect();
        let taps: Vec<f32> = (0..total_c * kw)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 11 + 2) % 9) as f32 - 4.0) * 0.15)))
            .collect();
        let cbias: Vec<f32> = (0..total_c)
            .map(|i| bf16_to_f32(f32_to_bf16(((i % 7) as f32 - 3.0) * 0.05)))
            .collect();
        let state_in: Vec<f32> = (0..rows * hv * dk * dv)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 13 + 7) % 17) as f32 - 8.0) * 0.05)))
            .collect();
        let log_g: Vec<f32> = (0..rows * steps * hv)
            .map(|i| -0.25 * ((i % 4) as f32 + 1.0))
            .collect();
        let beta: Vec<f32> = (0..rows * steps * hv)
            .map(|i| 0.2 + 0.15 * ((i % 4) as f32))
            .collect();
        let active: Vec<i32> = vec![1, 1, 0, 1, 1, 0, 1, 1];
        let z_gate: Vec<f32> = (0..rows * steps * hv * dv)
            .map(|i| bf16_to_f32(f32_to_bf16((((i * 3 + 5) % 15) as f32 - 7.0) * 0.125)))
            .collect();
        let out_w: Vec<f32> = (0..dv)
            .map(|i| bf16_to_f32(f32_to_bf16(0.75 + 0.05 * (i as f32))))
            .collect();

        let res = run_ptx_grid(
            &kern.ptx_text,
            [(rows * hv) as u32, 1],
            kern.threads_per_block,
            kern.smem_bytes,
            &[
                ("p_tok", ParamVal::Buf(0)),
                ("p_held_in", ParamVal::Buf(1)),
                ("p_taps", ParamVal::Buf(2)),
                ("p_cbias", ParamVal::Buf(3)),
                ("p_state_in", ParamVal::Buf(4)),
                ("p_g", ParamVal::Buf(5)),
                ("p_beta", ParamVal::Buf(6)),
                ("p_active", ParamVal::Buf(7)),
                ("p_z", ParamVal::Buf(8)),
                ("p_ow", ParamVal::Buf(9)),
                ("p_out", ParamVal::Buf(10)),
                ("p_state_out", ParamVal::Buf(11)),
                ("p_held_out", ParamVal::Buf(12)),
                ("p_batch", ParamVal::U32(rows as u32)),
                ("p_steps", ParamVal::U32(steps as u32)),
            ],
            vec![
                bf16_bytes(&tok),
                bf16_bytes(&held_in),
                f32_bytes(&taps),
                f32_bytes(&cbias),
                bf16_bytes(&state_in),
                f32_bytes(&log_g),
                f32_bytes(&beta),
                s32_bytes(&active),
                bf16_bytes(&z_gate),
                f32_bytes(&out_w),
                vec![0xAAu8; rows * steps * hv * dv * 2],
                vec![0xAAu8; steps * rows * hv * dk * dv * 2],
                vec![0xAAu8; steps * rows * hist_len * total_c * 2],
            ],
        );
        let got_out = read_bf16s(&res.buffers[10]);
        let got_st = read_bf16s(&res.buffers[11]);
        let got_held = read_bf16s(&res.buffers[12]);

        // Step-by-step CPU reference with rounded BF16 state & history feedback.
        let silu = |x: f32| x / (1.0 + (-x).exp());
        let mut ref_state = state_in.clone();
        let mut ref_held = held_in.clone();
        for r in 0..rows {
            for t in 0..steps {
                let act = active[r * steps + t] != 0;
                if !act {
                    for h in 0..hv {
                        for d in 0..dv {
                            let idx = ((r * steps + t) * hv + h) * dv + d;
                            assert_eq!(got_out[idx], 0.0, "inactive out nonzero at r={r} t={t} h={h} d={d}");
                        }
                        for k in 0..dk {
                            for d in 0..dv {
                                let s_got = got_st[(((t * rows + r) * hv + h) * dk + k) * dv + d];
                                let s_ref = ref_state[((r * hv + h) * dk + k) * dv + d];
                                assert_eq!(s_got, s_ref, "inactive state drifted at r={r} t={t} h={h} k={k} d={d}");
                            }
                        }
                    }
                    for j in 0..hist_len {
                        for c in 0..total_c {
                            let h_got = got_held[((t * rows + r) * hist_len + j) * total_c + c];
                            let h_ref = ref_held[(r * hist_len + j) * total_c + c];
                            assert_eq!(h_got, h_ref, "inactive held drifted at r={r} t={t} j={j} c={c}");
                        }
                    }
                    continue;
                }
                let mut conv_out = vec![0.0f32; total_c];
                for c in 0..total_c {
                    let mut acc = cbias[c];
                    for j in 0..hist_len {
                        acc += ref_held[(r * hist_len + j) * total_c + c] * taps[c * kw + j];
                    }
                    let cur = tok[(r * steps + t) * total_c + c];
                    acc += cur * taps[c * kw + hist_len];
                    conv_out[c] = silu(acc);
                    for j in 0..hist_len {
                        let nh = if j + 1 < hist_len {
                            ref_held[(r * hist_len + j + 1) * total_c + c]
                        } else {
                            cur
                        };
                        ref_held[(r * hist_len + j) * total_c + c] = bf16_to_f32(f32_to_bf16(nh));
                        let h_got = got_held[((t * rows + r) * hist_len + j) * total_c + c];
                        assert_eq!(h_got, ref_held[(r * hist_len + j) * total_c + c]);
                    }
                }
                for h in 0..hv {
                    let kh = h / group;
                    let v_off = h * dv;
                    let q_off = hv * dv + kh * dk;
                    let k_off = hv * dv + hk * dk + kh * dk;
                    let mut qv: Vec<f32> = (0..dk).map(|k| conv_out[q_off + k]).collect();
                    let mut kv: Vec<f32> = (0..dk).map(|k| conv_out[k_off + k]).collect();
                    let vv: Vec<f32> = (0..dv).map(|d| conv_out[v_off + d]).collect();
                    let q_inv = (qv.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt().recip() * q_scale;
                    let k_inv = (kv.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt().recip();
                    for x in &mut qv { *x *= q_inv; }
                    for x in &mut kv { *x *= k_inv; }
                    let d_fac = log_g[(r * steps + t) * hv + h].exp2();
                    let b_fac = beta[(r * steps + t) * hv + h];
                    let mut y = vec![0.0f32; dv];
                    for d in 0..dv {
                        let (mut y0, mut vh) = (0.0f32, 0.0f32);
                        for k in 0..dk {
                            let s = ref_state[((r * hv + h) * dk + k) * dv + d];
                            y0 += (qv[k] * d_fac) * s;
                            vh += (kv[k] * d_fac) * s;
                        }
                        let corr = vv[d] - vh;
                        let mut y1 = 0.0f32;
                        for k in 0..dk {
                            let idx = ((r * hv + h) * dk + k) * dv + d;
                            let wr = (kv[k] * b_fac) * corr;
                            let sn = bf16_to_f32(f32_to_bf16(ref_state[idx] * d_fac + wr));
                            ref_state[idx] = sn;
                            y1 += qv[k] * wr;
                            let s_got = got_st[(((t * rows + r) * hv + h) * dk + k) * dv + d];
                            assert!(
                                (s_got - sn).abs() <= 2e-2,
                                "state mismatch r={r} t={t} h={h} k={k} d={d}: got {s_got} want {sn}"
                            );
                        }
                        y[d] = y0 + y1;
                    }
                    let inv_rms = (y.iter().map(|v| v * v).sum::<f32>() / (dv as f32) + norm_eps)
                        .sqrt()
                        .recip();
                    for d in 0..dv {
                        let z = z_gate[((r * steps + t) * hv + h) * dv + d];
                        let want = bf16_to_f32(f32_to_bf16(y[d] * inv_rms * out_w[d] * silu(z)));
                        let got = got_out[((r * steps + t) * hv + h) * dv + d];
                        assert!(
                            (got - want).abs() <= 2e-2,
                            "out mismatch r={r} t={t} h={h} d={d}: got {got} want {want}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn staged_step_keeping_the_last_state_alone_writes_what_every_token_writing_leaves_last() {
        // The verify's form (`last_only`: the state and history after the call's last token alone, written
        // once) and a commit's fold (`last_only` without an output, no norm run) leave exactly what the
        // form writing every token's state and history writes after its last, an inactive last token's
        // among them (active=[1, 0, 1, 0] per row: the row's last token idle).
        let (rows, steps, hv, hk, dk, dv, kw) = (2usize, 4usize, 4usize, 2usize, 16usize, 16usize, 4usize);
        let hist_len = kw - 1;
        let total_c = 2 * hk * dk + hv * dv;
        let req = RecurrencePlanRequest {
            kind: RecurrenceKernelKind::RecurrentStepStaged,
            dtype: MmaDType::Bf16,
            decay: DecayKind::PerHead,
            delta_rule: true,
            batch: rows as u32,
            seq_len: steps as u32,
            num_heads: hv as u32,
            key_dim: dk as u32,
            value_dim: dv as u32,
            conv_width: kw as u32,
            has_skip: false,
            has_state_in: true,
            has_state_out: true,
            has_silu: true,
            has_bias: true,
            accurate: true,
            uses_pdl: false,
            requested_chunk_size: 1,
            requested_value_block: dv as u32,
        };
        let every = RecurrenceStagedStepSpec {
            target_sm: TargetSm::Sm103a,
            io_dtype: ReductionIoDType::Bf16,
            state_dtype: ReductionIoDType::Bf16,
            hist_dtype: ReductionIoDType::Bf16,
            taps_dtype: ReductionIoDType::F32,
            cbias_dtype: ReductionIoDType::F32,
            out_weight_dtype: ReductionIoDType::F32,
            req,
            key_heads: hk as u32,
            conv_order: ConvChannelOrder::Vqk,
            has_active: true,
            qk_l2norm: true,
            q_scale_bits: (dk as f32).powf(-0.5).to_bits(),
            has_gated_rmsnorm: true,
            gate_first: false,
            norm_eps_bits: 1e-6f32.to_bits(),
            norm_round_in: false,
            stochastic_bf16_state: true,
            last_only: false,
            has_output: true,
            out_dtype: ReductionIoDType::Bf16,
            has_write_gate: false,
            readout: StagedReadout::After,
            has_own: false,
            gate_activation: GateActivation::Silu,
            norm_rounded: false,
            gates: StepGates::Given,
        };
        let verify = RecurrenceStagedStepSpec { last_only: true, ..every };
        let fold = RecurrenceStagedStepSpec { last_only: true, has_output: false, has_gated_rmsnorm: false, ..every };

        let tok = bf16_bytes(&(0..rows * steps * total_c)
            .map(|i| (((i * 7 + 3) % 19) as f32 - 9.0) * 0.1).collect::<Vec<_>>());
        let held_in = bf16_bytes(&(0..rows * hist_len * total_c)
            .map(|i| (((i * 5 + 1) % 13) as f32 - 6.0) * 0.1).collect::<Vec<_>>());
        let taps = f32_bytes(&(0..total_c * kw).map(|i| (((i * 11 + 2) % 9) as f32 - 4.0) * 0.15).collect::<Vec<_>>());
        let cbias = f32_bytes(&(0..total_c).map(|i| ((i % 7) as f32 - 3.0) * 0.05).collect::<Vec<_>>());
        let state_in = bf16_bytes(&(0..rows * hv * dk * dv)
            .map(|i| (((i * 13 + 7) % 17) as f32 - 8.0) * 0.05).collect::<Vec<_>>());
        let log_g = f32_bytes(&(0..rows * steps * hv).map(|i| -0.25 * ((i % 4) as f32 + 1.0)).collect::<Vec<_>>());
        let beta = f32_bytes(&(0..rows * steps * hv).map(|i| 0.2 + 0.15 * ((i % 4) as f32)).collect::<Vec<_>>());
        let active = s32_bytes(&[1, 0, 1, 0, 1, 1, 0, 0]);
        let z_gate = bf16_bytes(&(0..rows * steps * hv * dv)
            .map(|i| (((i * 3 + 5) % 15) as f32 - 7.0) * 0.125).collect::<Vec<_>>());
        let out_w = f32_bytes(&(0..dv).map(|i| 0.75 + 0.05 * (i as f32)).collect::<Vec<_>>());
        let (state_len, held_len) = (rows * hv * dk * dv, rows * hist_len * total_c);

        let run = |spec: RecurrenceStagedStepSpec| {
            let kern = emit_recurrence_step_staged_ptx(spec).unwrap();
            let shapes = if spec.last_only { 1 } else { steps };
            let mut params = vec![
                ("p_tok", ParamVal::Buf(0)),
                ("p_held_in", ParamVal::Buf(1)),
                ("p_taps", ParamVal::Buf(2)),
                ("p_cbias", ParamVal::Buf(3)),
                ("p_state_in", ParamVal::Buf(4)),
                ("p_g", ParamVal::Buf(5)),
                ("p_beta", ParamVal::Buf(6)),
                ("p_active", ParamVal::Buf(7)),
            ];
            let mut buffers = vec![
                tok.clone(), held_in.clone(), taps.clone(), cbias.clone(), state_in.clone(), log_g.clone(),
                beta.clone(), active.clone(),
            ];
            if spec.has_gated_rmsnorm {
                params.extend([("p_z", ParamVal::Buf(buffers.len())), ("p_ow", ParamVal::Buf(buffers.len() + 1))]);
                buffers.extend([z_gate.clone(), out_w.clone()]);
            }
            if spec.has_output {
                params.push(("p_out", ParamVal::Buf(buffers.len())));
                buffers.push(vec![0xAAu8; rows * steps * hv * dv * 2]);
            }
            let (state_at, held_at) = (buffers.len(), buffers.len() + 1);
            params.extend([("p_state_out", ParamVal::Buf(state_at)), ("p_held_out", ParamVal::Buf(held_at))]);
            buffers.extend([vec![0xAAu8; shapes * state_len * 2], vec![0xAAu8; shapes * held_len * 2]]);
            params.extend([("p_batch", ParamVal::U32(rows as u32)), ("p_steps", ParamVal::U32(steps as u32))]);
            let res = run_ptx_grid(&kern.ptx_text, [(rows * hv) as u32, 1], kern.threads_per_block,
                                   kern.smem_bytes, &params, buffers);
            (read_bf16s(&res.buffers[state_at]), read_bf16s(&res.buffers[held_at]))
        };
        let (states, histories) = run(every);
        let (last_state, last_held) = (&states[(steps - 1) * state_len..], &histories[(steps - 1) * held_len..]);
        for (name, spec) in [("verify", verify), ("fold", fold)] {
            let (state, held) = run(spec);
            assert_eq!(state.len(), state_len, "{name}: one state a row");
            assert_eq!(held.len(), held_len, "{name}: one history a row");
            for (i, (got, want)) in state.iter().zip(last_state).enumerate() {
                assert_eq!(got.to_bits(), want.to_bits(), "{name}: state entry {i}");
            }
            for (i, (got, want)) in held.iter().zip(last_held).enumerate() {
                assert_eq!(got.to_bits(), want.to_bits(), "{name}: history entry {i}");
            }
        }
    }

    /// A staged step's operands, every value already one its dtype holds.
    struct Staged {
        spec: RecurrenceStagedStepSpec,
        rows: usize,
        steps: usize,
        stream: Vec<Vec<f32>>,
        held: Vec<f32>,
        taps: Vec<f32>,
        cbias: Vec<f32>,
        state: Vec<f32>,
        log_g: Vec<f32>,
        beta: Vec<f32>,
        /// The gates' pre-activations a law reads (`StepGates::Law`), each in the dtype its operand takes, and a
        /// rated decay's rate; `log_g` and `beta` the host's law of them.
        gate: Vec<f32>,
        log_a: Vec<f32>,
        gbias: Vec<f32>,
        beta_raw: Vec<f32>,
        rate: Vec<f32>,
        skip: Vec<f32>,
        own: Vec<f32>,
        active: Vec<i32>,
        z: Vec<f32>,
        weight: Vec<f32>,
    }

    /// The gate law of `pre` at `rate` on the host: `(base-2 log decay, the softplus step)`.
    fn host_law(law: GateLaw, pre: f32, rate: f32) -> (f32, f32) {
        let sigmoid = |x: f32| 1.0 / (1.0 + (-x).exp());
        let (log_decay, step) = match law.bound_bits {
            Some(bound) => (f32::from_bits(bound) * sigmoid(rate * pre), 0.0),
            None => {
                // In float64, to the kernel's working precision on every side of zero.
                let mut step = (f64::from(pre).max(0.0) + (-f64::from(pre).abs()).exp().ln_1p()) as f32;
                if let Some(lower) = law.lower_bits {
                    step = step.max(f32::from_bits(lower));
                }
                if let Some(upper) = law.upper_bits {
                    step = step.min(f32::from_bits(upper));
                }
                (-rate * step, step)
            }
        };
        (log_decay * std::f32::consts::LOG2_E, step)
    }

    fn held_in(dtype: ReductionIoDType, x: f32) -> f32 {
        match dtype {
            ReductionIoDType::Bf16 => bf16_to_f32(f32_to_bf16(x)),
            ReductionIoDType::F16 => f16_to_f32(f32_to_f16(x)),
            ReductionIoDType::F32 => x,
        }
    }

    fn bytes_of(dtype: ReductionIoDType, vals: &[f32]) -> Vec<u8> {
        match dtype {
            ReductionIoDType::Bf16 => bf16_bytes(vals),
            ReductionIoDType::F32 => f32_bytes(vals),
            ReductionIoDType::F16 => vals.iter().flat_map(|&v| f32_to_f16(v).to_le_bytes()).collect(),
        }
    }

    fn read_of(dtype: ReductionIoDType, bytes: &[u8]) -> Vec<f32> {
        match dtype {
            ReductionIoDType::Bf16 => read_bf16s(bytes),
            ReductionIoDType::F32 => read_f32s(bytes),
            ReductionIoDType::F16 => bytes.as_chunks::<2>().0.iter().map(|b| f16_to_f32(u16::from_le_bytes(*b))).collect(),
        }
    }

    fn pattern(count: usize, step: usize, modulus: usize, scale: f32) -> Vec<f32> {
        (0..count).map(|i| (((i * step + 3) % modulus) as f32 - (modulus / 2) as f32) * scale).collect()
    }

    impl Staged {
        /// Operands of `spec` over `rows` rows of `steps` tokens, each in the dtype its operand takes.
        fn new(spec: RecurrenceStagedStepSpec, rows: usize, steps: usize) -> Self {
            let req = spec.req;
            let (hv, dk, dv) = (req.num_heads as usize, req.key_dim as usize, req.value_dim as usize);
            let hk = spec.key_heads as usize;
            let kw = req.conv_width as usize;
            let io = |v: Vec<f32>| v.into_iter().map(|x| held_in(spec.io_dtype, x)).collect::<Vec<_>>();
            let total_c = 2 * hk * dk + hv * dv;
            let stream = if kw >= 2 {
                vec![io(pattern(rows * steps * total_c, 7, 19, 0.1))]
            } else {
                vec![
                    io(pattern(rows * steps * hk * dk, 7, 19, 0.1)),
                    io(pattern(rows * steps * hk * dk, 5, 17, 0.12)),
                    io(pattern(rows * steps * hv * dv, 11, 13, 0.15)),
                ]
            };
            let decay_width = if matches!(req.decay, DecayKind::PerKeyDim) { dk } else { 1 };
            // The gates' pre-activations in the law's dtype (the tokens' where none).
            let preact = match spec.gates {
                StepGates::Law(law) => law.dtype,
                StepGates::Given | StepGates::Rated => spec.io_dtype,
            };
            let gated = |v: Vec<f32>| v.into_iter().map(|x| held_in(preact, x)).collect::<Vec<_>>();
            let gate = gated(pattern(rows * steps * hv * decay_width, 3, 7, 0.4));
            let log_a: Vec<f32> = (0..hv).map(|h| -0.5 + 0.3 * h as f32).collect();
            let gbias: Vec<f32> = (0..hv * decay_width).map(|i| 0.1 * ((i % 4) as f32) - 0.15).collect();
            let beta_raw = gated(pattern(rows * steps * hv, 5, 9, 0.5));
            let rate: Vec<f32> = (0..hv).map(|h| -0.1 - 0.15 * h as f32).collect();
            let mut log_g: Vec<f32> = (0..rows * steps * hv * decay_width).map(|i| -0.2 * ((i % 5) as f32 + 1.0)).collect();
            let mut beta: Vec<f32> = (0..rows * steps * hv).map(|i| 0.2 + 0.15 * ((i % 4) as f32)).collect();
            match spec.gates {
                StepGates::Given => {}
                StepGates::Rated => {
                    for (at, g) in log_g.iter_mut().enumerate() {
                        *g = rate[at % hv] * beta[at] * std::f32::consts::LOG2_E;
                    }
                }
                StepGates::Law(law) => {
                    for (at, g) in log_g.iter_mut().enumerate() {
                        let (token_head, i) = (at / decay_width, at % decay_width);
                        let h = token_head % hv;
                        let (log_decay, step) =
                            host_law(law, gate[at] + gbias[h * decay_width + i], log_a[h].exp());
                        *g = log_decay;
                        if i == 0 {
                            beta[token_head] = if law.write_step {
                                step
                            } else {
                                1.0 / (1.0 + (-beta_raw[token_head]).exp())
                            };
                        }
                    }
                }
            }
            Self {
                spec,
                rows,
                steps,
                stream,
                held: if kw >= 2 { io(pattern(rows * (kw - 1) * total_c, 5, 13, 0.1)) } else { Vec::new() },
                taps: pattern(total_c * kw.max(1), 11, 9, 0.15).into_iter().map(|x| held_in(spec.taps_dtype, x)).collect(),
                cbias: pattern(total_c, 1, 7, 0.05).into_iter().map(|x| held_in(spec.cbias_dtype, x)).collect(),
                state: pattern(rows * hv * dk * dv, 13, 17, 0.05).into_iter().map(|x| held_in(spec.state_dtype, x)).collect(),
                log_g,
                beta,
                gate,
                log_a,
                gbias,
                beta_raw,
                rate,
                skip: (0..hv).map(|h| 0.5 - 0.25 * h as f32).collect(),
                own: (0..hv * dk).map(|i| 0.3 * ((i % 3) as f32) - 0.2).collect(),
                active: (0..rows * steps).map(|i| i32::from(i % 3 != 2)).collect(),
                z: io(pattern(rows * steps * hv * dv, 3, 15, 0.125)),
                weight: (0..dv).map(|i| held_in(spec.out_weight_dtype, 0.75 + 0.05 * (i as f32))).collect(),
            }
        }

        /// `(out [rows, S, Hv, Dv], states [S, rows, Hv, Dk, Dv])`, a token at a time on the CPU, each
        /// sum in the kernel's order.
        fn reference(&self) -> (Vec<f32>, Vec<f32>) {
            let spec = self.spec;
            let req = spec.req;
            let (rows, steps) = (self.rows, self.steps);
            let (hv, dk, dv) = (req.num_heads as usize, req.key_dim as usize, req.value_dim as usize);
            let hk = spec.key_heads as usize;
            let kw = req.conv_width as usize;
            let hist = kw.saturating_sub(1);
            let total_c = 2 * hk * dk + hv * dv;
            // Each stream's first channel read off the order's letters, apart from the emitter's `offsets`.
            let (mut q_at, mut k_at, mut v_at, mut first) = (0, 0, 0, 0);
            for letter in spec.conv_order.tag().chars() {
                let (at, width) = match letter {
                    'q' => (&mut q_at, hk * dk),
                    'k' => (&mut k_at, hk * dk),
                    _ => (&mut v_at, hv * dv),
                };
                *at = first;
                first += width;
            }
            let silu = |x: f32| x / (1.0 + (-x).exp());
            let gate = |x: f32| match spec.gate_activation {
                GateActivation::Silu => silu(x),
                GateActivation::Sigmoid => 1.0 / (1.0 + (-x).exp()),
            };
            let reads_beta = req.delta_rule || spec.has_write_gate;
            let mut state = self.state.clone();
            let mut held = self.held.clone();
            let mut out = vec![0.0f32; rows * steps * hv * dv];
            let mut states = vec![0.0f32; steps * rows * hv * dk * dv];
            for r in 0..rows {
                for t in 0..steps {
                    let rt = r * steps + t;
                    let active = !spec.has_active || self.active[rt] != 0;
                    let mut conv = vec![0.0f32; total_c];
                    if active && kw >= 2 {
                        for c in 0..total_c {
                            // The taps from the oldest, then the bias (the kernel's order, `short_conv`'s).
                            let mut acc = 0.0f32;
                            for j in 0..hist {
                                acc += held[(r * hist + j) * total_c + c] * self.taps[c * kw + j];
                            }
                            let cur = self.stream[0][rt * total_c + c];
                            acc += cur * self.taps[c * kw + hist];
                            if req.has_bias {
                                acc += self.cbias[c];
                            }
                            conv[c] = if req.has_silu { silu(acc) } else { acc };
                            for j in 0..hist {
                                let next = if j + 1 < hist { held[(r * hist + j + 1) * total_c + c] } else { cur };
                                held[(r * hist + j) * total_c + c] = held_in(spec.hist_dtype, next);
                            }
                        }
                    }
                    for h in 0..hv {
                        let kh = h / (hv / hk);
                        let at = |stream: usize, offset: usize, head: usize, width: usize, i: usize| {
                            if kw >= 2 {
                                conv[offset + head * width + i]
                            } else {
                                let heads = if stream == 2 { hv } else { hk };
                                self.stream[stream][(rt * heads + head) * width + i]
                            }
                        };
                        let mut q: Vec<f32> = (0..dk).map(|i| at(0, q_at, kh, dk, i)).collect();
                        let mut k: Vec<f32> = (0..dk).map(|i| at(1, k_at, kh, dk, i)).collect();
                        let v: Vec<f32> = (0..dv).map(|i| at(2, v_at, h, dv, i)).collect();
                        let q_scale = f32::from_bits(spec.q_scale_bits);
                        if spec.qk_l2norm {
                            let q_inv = (q.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt().recip() * q_scale;
                            let k_inv = (k.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt().recip();
                            q.iter_mut().for_each(|x| *x *= q_inv);
                            k.iter_mut().for_each(|x| *x *= k_inv);
                        } else {
                            q.iter_mut().for_each(|x| *x *= q_scale);
                        }
                        let decay: Vec<f32> = (0..dk)
                            .map(|i| match req.decay {
                                DecayKind::None => 1.0,
                                DecayKind::PerHead => self.log_g[rt * hv + h].exp2(),
                                DecayKind::PerKeyDim => self.log_g[(rt * hv + h) * dk + i].exp2(),
                            })
                            .collect();
                        let beta = if reads_beta { self.beta[rt * hv + h] } else { 1.0 };
                        let own: f32 = if spec.has_own {
                            (0..dk).map(|i| (q[i] * self.own[h * dk + i]) * (k[i] * beta)).sum()
                        } else {
                            0.0
                        };
                        let mut y = vec![0.0f32; dv];
                        for d in 0..dv {
                            if !active {
                                continue;
                            }
                            let entry = |i: usize| ((r * hv + h) * dk + i) * dv + d;
                            let (mut read, mut seen) = (0.0f32, 0.0f32);
                            for i in 0..dk {
                                let s = state[entry(i)];
                                read += if spec.readout == StagedReadout::Before { q[i] * s } else { q[i] * decay[i] * s };
                                seen += k[i] * decay[i] * s;
                            }
                            let corr = if req.delta_rule { v[d] - seen } else { v[d] };
                            let mut written = 0.0f32;
                            for i in 0..dk {
                                let wr = k[i] * beta * corr;
                                state[entry(i)] = held_in(spec.state_dtype, state[entry(i)] * decay[i] + wr);
                                written += q[i] * wr;
                            }
                            let written = if spec.readout == StagedReadout::After { written } else { 0.0 };
                            y[d] = read + written + own * corr;
                            if req.has_skip {
                                y[d] += self.skip[h] * v[d];
                            }
                        }
                        if active && spec.has_gated_rmsnorm {
                            let z = |d: usize| self.z[(rt * hv + h) * dv + d];
                            if spec.norm_round_in {
                                y.iter_mut().for_each(|x| *x = held_in(spec.io_dtype, *x));
                            }
                            if spec.gate_first {
                                (0..dv).for_each(|d| y[d] *= gate(z(d)));
                            }
                            let eps = f32::from_bits(spec.norm_eps_bits);
                            let inv = (y.iter().map(|x| x * x).sum::<f32>() / dv as f32 + eps).sqrt().recip();
                            for d in 0..dv {
                                let (mut normed, mut w) = (y[d] * inv, self.weight[d]);
                                if spec.norm_rounded {
                                    (normed, w) = (held_in(spec.out_dtype, normed), held_in(spec.out_dtype, w));
                                }
                                normed *= w;
                                if spec.norm_rounded {
                                    normed = held_in(spec.out_dtype, normed);
                                }
                                y[d] = if spec.gate_first { normed } else { normed * gate(z(d)) };
                            }
                        }
                        for d in 0..dv {
                            out[(rt * hv + h) * dv + d] = held_in(spec.out_dtype, y[d]);
                        }
                    }
                    let lead = (t * rows + r) * hv * dk * dv;
                    states[lead..lead + hv * dk * dv].copy_from_slice(&state[r * hv * dk * dv..(r + 1) * hv * dk * dv]);
                }
            }
            (out, states)
        }

        /// The kernel's `(out, states)`, its every token's state written.
        fn run(&self) -> (Vec<f32>, Vec<f32>) {
            let spec = self.spec;
            let req = spec.req;
            let (hv, dk, dv) = (req.num_heads as usize, req.key_dim as usize, req.value_dim as usize);
            let hk = spec.key_heads as usize;
            let kw = req.conv_width as usize;
            let total_c = 2 * hk * dk + hv * dv;
            let kern = emit_recurrence_step_staged_ptx(spec).unwrap();
            let mut params: Vec<(&str, ParamVal)> = Vec::new();
            let mut buffers: Vec<Vec<u8>> = Vec::new();
            let mut operand = |name: &'static str, bytes: Vec<u8>| {
                params.push((name, ParamVal::Buf(buffers.len())));
                buffers.push(bytes);
                buffers.len() - 1
            };
            if kw >= 2 {
                operand("p_tok", bytes_of(spec.io_dtype, &self.stream[0]));
                operand("p_held_in", bytes_of(spec.hist_dtype, &self.held));
                operand("p_taps", bytes_of(spec.taps_dtype, &self.taps));
                if req.has_bias {
                    operand("p_cbias", bytes_of(spec.cbias_dtype, &self.cbias));
                }
            } else {
                for (name, values) in ["p_q", "p_k", "p_v"].into_iter().zip(&self.stream) {
                    operand(name, bytes_of(spec.io_dtype, values));
                }
            }
            operand("p_state_in", bytes_of(spec.state_dtype, &self.state));
            if !matches!(req.decay, DecayKind::None) {
                match spec.gates {
                    StepGates::Given => {
                        operand("p_g", f32_bytes(&self.log_g));
                    }
                    StepGates::Law(law) => {
                        operand("p_gate", bytes_of(law.dtype, &self.gate));
                        operand("p_log_a", f32_bytes(&self.log_a));
                        operand("p_gbias", f32_bytes(&self.gbias));
                    }
                    StepGates::Rated => {
                        operand("p_rate", f32_bytes(&self.rate));
                    }
                }
            }
            if (req.delta_rule || spec.has_write_gate) && spec.gates.reads_beta() {
                match spec.gates {
                    StepGates::Law(law) => operand("p_beta", bytes_of(law.dtype, &self.beta_raw)),
                    StepGates::Given | StepGates::Rated => operand("p_beta", f32_bytes(&self.beta)),
                };
            }
            if req.has_skip {
                operand("p_skip", f32_bytes(&self.skip));
            }
            if spec.has_own {
                operand("p_own", f32_bytes(&self.own));
            }
            if spec.has_active {
                operand("p_active", s32_bytes(&self.active));
            }
            if spec.has_gated_rmsnorm {
                operand("p_z", bytes_of(spec.io_dtype, &self.z));
                operand("p_ow", bytes_of(spec.out_weight_dtype, &self.weight));
            }
            let (rows, steps) = (self.rows, self.steps);
            let out_at = operand("p_out", vec![0xAAu8; rows * steps * hv * dv * spec.out_dtype.element_bytes() as usize]);
            operand("p_state_out", vec![0xAAu8; steps * rows * hv * dk * dv * spec.state_dtype.element_bytes() as usize]);
            if kw >= 2 {
                operand("p_held_out", vec![0xAAu8; steps * rows * (kw - 1) * total_c * spec.hist_dtype.element_bytes() as usize]);
            }
            params.extend([("p_batch", ParamVal::U32(rows as u32)), ("p_steps", ParamVal::U32(steps as u32))]);
            let res = run_ptx_grid(&kern.ptx_text, [(rows * hv) as u32, 1], kern.threads_per_block, kern.smem_bytes,
                                   &params, buffers);
            (read_of(spec.out_dtype, &res.buffers[out_at]), read_of(spec.state_dtype, &res.buffers[out_at + 1]))
        }
    }

    fn staged_spec(io: ReductionIoDType, state: ReductionIoDType, decay: DecayKind, delta_rule: bool,
                   (hv, hk, dk, dv, kw): (u32, u32, u32, u32, u32)) -> RecurrenceStagedStepSpec {
        RecurrenceStagedStepSpec {
            target_sm: TargetSm::Sm103a,
            io_dtype: io,
            state_dtype: state,
            hist_dtype: io,
            taps_dtype: ReductionIoDType::F32,
            cbias_dtype: ReductionIoDType::F32,
            out_weight_dtype: ReductionIoDType::F32,
            req: RecurrencePlanRequest {
                kind: RecurrenceKernelKind::RecurrentStepStaged,
                dtype: io.to_mma_dtype(),
                decay,
                delta_rule,
                batch: 2,
                seq_len: 3,
                num_heads: hv,
                key_dim: dk,
                value_dim: dv,
                conv_width: kw,
                has_skip: false,
                has_state_in: true,
                has_state_out: true,
                has_silu: false,
                has_bias: false,
                accurate: true,
                uses_pdl: false,
                requested_chunk_size: 1,
                requested_value_block: dv,
            },
            key_heads: hk,
            conv_order: ConvChannelOrder::Qkv,
            has_active: false,
            qk_l2norm: false,
            q_scale_bits: 1.0f32.to_bits(),
            has_gated_rmsnorm: false,
            gate_first: false,
            norm_eps_bits: 1e-6f32.to_bits(),
            norm_round_in: false,
            stochastic_bf16_state: false,
            last_only: false,
            has_output: true,
            out_dtype: io,
            has_write_gate: false,
            readout: StagedReadout::After,
            has_own: false,
            gate_activation: GateActivation::Silu,
            norm_rounded: false,
            gates: StepGates::Given,
        }
    }

    #[test]
    fn staged_step_forms_of_each_family_match_a_token_at_a_time() {
        use ReductionIoDType::{Bf16, F32};
        let mamba2 = {
            // Mamba-2: its conv's x, B, C (`vkq`) with a bias and a silu, a head's decay, the step `dt` its
            // write gate without the delta rule, the skip `D`, and `MambaRMSNormGated`'s rounded norm, its
            // gate first.
            let mut spec = staged_spec(Bf16, F32, DecayKind::PerHead, false, (4, 2, 8, 8, 4));
            spec.conv_order = ConvChannelOrder::Vkq;
            spec.req.has_bias = true;
            spec.req.has_silu = true;
            spec.req.has_skip = true;
            spec.has_write_gate = true;
            spec.has_gated_rmsnorm = true;
            spec.gate_first = true;
            spec.norm_rounded = true;
            spec.norm_eps_bits = 1e-5f32.to_bits();
            // Its gates formed in the launch: the softplus step clipped to its limit, the step its write gate.
            // Its `dt` projection in fp32 beside bf16 tokens, its upper limit open.
            spec.gates = StepGates::from_options("law", None, Some(0.3), None, true, Some(F32), Bf16).unwrap();
            spec
        };
        let gdn = {
            // The gated delta rule (Qwen3.5's): its conv, its gates formed in the launch from the gate's and the
            // write's pre-activations, its l2 norms and its silu-gated norm.
            let mut spec = staged_spec(Bf16, F32, DecayKind::PerHead, true, (4, 2, 8, 8, 4));
            spec.req.has_silu = true;
            spec.qk_l2norm = true;
            spec.has_gated_rmsnorm = true;
            spec.gates = StepGates::from_options("law", None, None, Some(1.2), false, None, Bf16).unwrap();
            spec
        };
        let rwkv6 = {
            // RWKV6: a decay a key dimension, read before the update, its bonus `u` the own write's weight,
            // the output fp32 of bf16 tokens.
            let mut spec = staged_spec(Bf16, F32, DecayKind::PerKeyDim, false, (2, 2, 8, 8, 0));
            spec.readout = StagedReadout::Before;
            spec.has_own = true;
            spec.out_dtype = F32;
            spec
        };
        let kimi = {
            // Kimi delta attention: the delta rule under a decay a key dimension, its l2 norms and scale, its
            // norm's gate a sigmoid's after it, the state bf16.
            let mut spec = staged_spec(Bf16, Bf16, DecayKind::PerKeyDim, true, (4, 2, 8, 8, 0));
            spec.qk_l2norm = true;
            spec.q_scale_bits = (8.0f32).powf(-0.5).to_bits();
            spec.has_gated_rmsnorm = true;
            spec.gate_activation = GateActivation::Sigmoid;
            spec.has_active = true;
            // Its bounded decay a key dimension's, formed in the launch.
            spec.gates = StepGates::from_options("law", Some(-5.0), None, None, false, None, Bf16).unwrap();
            spec
        };
        let mamba3 = {
            // Mamba-3: read apart from the token's own write, a head's decay, its write gate, idle tokens.
            let mut spec = staged_spec(Bf16, F32, DecayKind::PerHead, false, (2, 1, 8, 8, 0));
            spec.readout = StagedReadout::Apart;
            spec.has_write_gate = true;
            spec.has_active = true;
            spec.out_dtype = F32;
            // A rated decay, the rate times the write gate, formed in the launch.
            spec.gates = StepGates::Rated;
            spec
        };
        for (name, spec) in [("mamba2", mamba2), ("gdn", gdn), ("rwkv6", rwkv6), ("kimi", kimi), ("mamba3", mamba3)] {
            let staged = Staged::new(spec, 2, 3);
            let (want_out, want_states) = staged.reference();
            let (got_out, got_states) = staged.run();
            let tolerance = |dtype: ReductionIoDType| if dtype == Bf16 { 2e-2 } else { 1e-4 };
            for (i, (got, want)) in got_out.iter().zip(&want_out).enumerate() {
                let bound = tolerance(spec.out_dtype) * want.abs().max(1.0);
                assert!((got - want).abs() <= bound, "{name}: out[{i}] {got} != {want}");
            }
            for (i, (got, want)) in got_states.iter().zip(&want_states).enumerate() {
                let bound = tolerance(spec.state_dtype) * want.abs().max(1.0);
                assert!((got - want).abs() <= bound, "{name}: states[{i}] {got} != {want}");
            }
        }
        // A quiet Mamba-2 head: `dt`'s pre-activation -17, `A = 128`, nothing written, the state one: its decay
        // `exp(-128 softplus(-17))`, 5.3e-6 below one, where a softplus of `log(1 + exp(x))` rounds `1 + exp(-17)`
        // to one and the decay with it.
        let mut quiet = staged_spec(Bf16, F32, DecayKind::PerHead, false, (4, 2, 8, 8, 0));
        quiet.has_write_gate = true;
        quiet.gates = StepGates::from_options("law", None, None, None, true, Some(F32), Bf16).unwrap();
        let mut staged = Staged::new(quiet, 1, 1);
        staged.gate = vec![-17.0; 4];
        staged.gbias = vec![0.0; 4];
        staged.log_a = vec![128f32.ln(); 4];
        staged.stream = vec![vec![0.0; 2 * 8], vec![0.0; 2 * 8], vec![0.0; 4 * 8]];
        staged.state = vec![1.0; 4 * 8 * 8];
        let want = (-128.0 * (-17f64).exp().ln_1p()).exp();
        for (i, got) in staged.run().1.iter().enumerate() {
            assert!((f64::from(*got) - want).abs() <= 1e-6, "quiet: states[{i}] {got} != {want}");
        }
    }

    #[test]
    fn staged_step_preserves_zero_q_scale_and_norm_eps_and_rejects_u32_channel_overflow() {
        // 1. Exact zero `q_scale=0.0` (0x00000000) must scale readout to 0, NOT default to 1.0.
        let base_req = RecurrencePlanRequest {
            kind: RecurrenceKernelKind::RecurrentStepStaged,
            dtype: MmaDType::Tf32,
            decay: DecayKind::None,
            delta_rule: false,
            batch: 1,
            seq_len: 1,
            num_heads: 1,
            key_dim: 4,
            value_dim: 4,
            conv_width: 0,
            has_skip: false,
            has_state_in: true,
            has_state_out: true,
            has_silu: false,
            has_bias: false,
            accurate: true,
            uses_pdl: false,
            requested_chunk_size: 1,
            requested_value_block: 4,
        };
        let zspec_no_norm = RecurrenceStagedStepSpec {
            target_sm: TargetSm::Sm103a,
            io_dtype: ReductionIoDType::F32,
            state_dtype: ReductionIoDType::F32,
            hist_dtype: ReductionIoDType::F32,
            taps_dtype: ReductionIoDType::F32,
            cbias_dtype: ReductionIoDType::F32,
            out_weight_dtype: ReductionIoDType::F32,
            req: base_req,
            key_heads: 1,
            conv_order: ConvChannelOrder::Vqk,
            has_active: false,
            qk_l2norm: false,
            q_scale_bits: 0.0f32.to_bits(),
            has_gated_rmsnorm: false,
            gate_first: false,
            norm_eps_bits: 0.0f32.to_bits(),
            norm_round_in: false,
            stochastic_bf16_state: false,
            last_only: false,
            has_output: true,
            out_dtype: ReductionIoDType::F32,
            has_write_gate: false,
            readout: StagedReadout::After,
            has_own: false,
            gate_activation: GateActivation::Silu,
            norm_rounded: false,
            gates: StepGates::Given,
        };
        let zkern_no_norm = emit_recurrence_step_staged_ptx(zspec_no_norm).unwrap();
        let res = run_ptx_grid(
            &zkern_no_norm.ptx_text,
            [1, 1],
            zkern_no_norm.threads_per_block,
            zkern_no_norm.smem_bytes,
            &[
                ("p_q", ParamVal::Buf(0)),
                ("p_k", ParamVal::Buf(1)),
                ("p_v", ParamVal::Buf(2)),
                ("p_state_in", ParamVal::Buf(3)),
                ("p_out", ParamVal::Buf(4)),
                ("p_state_out", ParamVal::Buf(5)),
                ("p_batch", ParamVal::U32(1)),
                ("p_steps", ParamVal::U32(1)),
            ],
            vec![
                f32_bytes(&[1.0, 2.0, 3.0, 4.0]),
                f32_bytes(&[1.0, 1.0, 1.0, 1.0]),
                f32_bytes(&[2.0, 3.0, 4.0, 5.0]),
                f32_bytes(&[1.0; 16]),
                vec![0xDEu8; 4 * 4],
                vec![0u8; 16 * 4],
            ],
        );
        let got = crate::codegen::machine::launch::read_f32s(&res.buffers[4]);
        assert_eq!(got, vec![0.0, 0.0, 0.0, 0.0]);

        // 2. Exact zero `norm_eps=0.0` with `q_scale=1.0`, equal tiny readout `y = 1e-4`, and
        //    unit gate/weight produces `1.0 * silu(1.0) ≈ 0.7311` (whereas silently defaulting
        //    eps to `1e-6` would produce `0.0995 * silu(1.0) ≈ 0.0727`).
        let eps0_spec = RecurrenceStagedStepSpec {
            q_scale_bits: 1.0f32.to_bits(),
            has_gated_rmsnorm: true,
            norm_eps_bits: 0.0f32.to_bits(),
            ..zspec_no_norm
        };
        let eps0_kern = emit_recurrence_step_staged_ptx(eps0_spec).unwrap();
        let eps0_res = run_ptx_grid(
            &eps0_kern.ptx_text,
            [1, 1],
            eps0_kern.threads_per_block,
            eps0_kern.smem_bytes,
            &[
                ("p_q", ParamVal::Buf(0)),
                ("p_k", ParamVal::Buf(1)),
                ("p_v", ParamVal::Buf(2)),
                ("p_state_in", ParamVal::Buf(3)),
                ("p_z", ParamVal::Buf(4)),
                ("p_ow", ParamVal::Buf(5)),
                ("p_out", ParamVal::Buf(6)),
                ("p_state_out", ParamVal::Buf(7)),
                ("p_batch", ParamVal::U32(1)),
                ("p_steps", ParamVal::U32(1)),
            ],
            vec![
                f32_bytes(&[1.0, 0.0, 0.0, 0.0]),
                f32_bytes(&[1.0, 0.0, 0.0, 0.0]),
                f32_bytes(&[1e-4, 1e-4, 1e-4, 1e-4]),
                f32_bytes(&[0.0; 16]),
                f32_bytes(&[1.0; 4]),
                f32_bytes(&[1.0; 4]),
                vec![0xDEu8; 4 * 4],
                vec![0u8; 16 * 4],
            ],
        );
        let want_silu1 = 1.0f32 / (1.0f32 + (-1.0f32).exp());
        let got_eps0 = crate::codegen::machine::launch::read_f32s(&eps0_res.buffers[6]);
        for (i, &v) in got_eps0.iter().enumerate() {
            assert!(
                (v - want_silu1).abs() < 1e-3,
                "norm_eps=0.0 out[{i}]={v} want {want_silu1} (1e-6 fallback would give ~0.073)"
            );
        }

        // 3. Unchecked u32 channel overflow (`2*Hk*Dk + Hv*Dv` wrapping 32 bits) must be rejected.
        let ovf_req = RecurrencePlanRequest {
            num_heads: 1_431_655_766,
            key_dim: 1,
            value_dim: 1,
            conv_width: 2,
            requested_value_block: 1,
            ..base_req
        };
        let ovf_spec = RecurrenceStagedStepSpec {
            req: ovf_req,
            key_heads: 1_431_655_766,
            ..zspec_no_norm
        };
        assert!(matches!(
            emit_recurrence_step_staged_ptx(ovf_spec),
            Err(EmitError::Plan(RecurrencePlanError::InvalidDimensions))
        ));
    }
}
