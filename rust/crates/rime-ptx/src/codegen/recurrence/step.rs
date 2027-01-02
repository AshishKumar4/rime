//! Single-step and staged recurrent state updates and their pullbacks.

use crate::codegen::inst::{PtxStmt as Line, PtxInst as Typed, ScalarOp as Alu, self as ins, register as vreg_op, immediate as imm, EmitPtx as _};
use crate::codegen::ir::PtxType as PtxTy;
use rime_facts::TargetSm;

use crate::codegen::abi::{
    DimConstraint, GridDimRule, ScalarParamRule, dtype_bit,
};
use crate::codegen::certify::EmitError;
use crate::codegen::ratchet::Emitter;
use crate::codegen::ir::{GeneratedKernel, PtxRegDecl, PtxType};
use crate::codegen::legalize::NvidiaTargetFacts;
use crate::codegen::recurrence::{
    DecayKind, PlannedRecurrenceKernel, KernelAbiBuilder, emit_load_global_ptrs, emit_pdl_exit,
    emit_strided_u32_loop, finalize_planned_recurrence_kernel,
};
use crate::codegen::recurrence::gates::{
    GATE_LAW_F32, GateLaw, LOG2_E_BITS, StepGates, emit_gate_law, emit_sigmoid,
};
use crate::codegen::recurrence::lanes::emit_inverse_norm;
use crate::codegen::recurrence::plan::{
    CUDA_MAX_GRID_YZ, RecurrenceKernelKind, RecurrencePlanError, RecurrencePlanRequest, StagedStepSmemLayout,
    StepSmemLayout, derive_recurrence_plan, derive_staged_step_plan, derive_step_smem_layout,
};
use crate::codegen::reduction::ReductionIoDType;
use crate::codegen::rows::plan::GateActivation;
use crate::codegen::rows::primitives::{
    emit_load_f32_at, emit_store_f32_at,
    ReduceOp, emit_block_reduce_f32, emit_block_reduce_f32_batch, emit_gate_act_f32,
    emit_round_to_io_f32, emit_scalar_load_to_f32, emit_scalar_store_from_f32, io_to_buffer_dtype,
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
/// - One x coordinate per batch row and head. On a short grid, independent value stripes on y.
///   Key groups hold the entering state for the delta projection and the readout.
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
/// - Uses the same register carry and column stripes as a direct step.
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

/// Emits a 16-byte `ld.global.v4.f32` or `st.global.v4.f32` guarded by precomputed alignment
/// predicate `unal` (`true` => unaligned scalar fallback) and optional per-lane predicate `guard`.
#[allow(clippy::too_many_arguments)]
fn emit_pred_v4_f32(
    body: &mut Vec<Line>,
    is_store: bool,
    guard: Option<&str>,
    unal: &str,
    ptr: &str,
    disp: i32,
    regs: [&str; 4],
    tag: &str,
) {
    let dir = if is_store { "S" } else { "L" };
    let transfer = |offset: i32, words: &[&str]| {
        let addr = displaced(ptr, offset);
        let inst = if is_store {
            Typed::write(ins::Space::Global, PtxTy::F32, addr, words)
        } else {
            Typed::read(ins::Space::Global, PtxTy::F32, addr, words)
        };
        Line::predicated(guard, inst)
    };
    body.emit(Line::guarded(unal, false, Typed::Bra { target: format!("L_V4{dir}S_{tag}") }));
    body.emit(transfer(disp, &regs));
    body.emit(Line::instruction(Typed::Bra { target: format!("L_V4{dir}E_{tag}") }));
    body.emit(Line::Label(format!("L_V4{dir}S_{tag}")));
    for (lane, word) in regs.iter().enumerate() {
        body.emit(transfer(disp + lane as i32 * 4, std::slice::from_ref(word)));
    }
    body.emit(Line::Label(format!("L_V4{dir}E_{tag}")));
}

/// Emits a 16-byte alignment-guarded `ld`/`st.global.v4.f32` (computing `%p_al` on the spot).
fn emit_guarded_v4_f32(body: &mut Vec<Line>, is_store: bool, ptr: &str, regs: [&str; 4], tag: &str) {
    body.emit(Line::scalar(Alu::CvtU32U64, "%r_al", [vreg_op(ptr)]));
    body.emit(Line::scalar(Alu::AndB32, "%r_al", [vreg_op("%r_al"), imm(15)]));
    body.emit(Line::scalar(Alu::SetpNeU32, "%p_al", [vreg_op("%r_al"), imm(0)]));
    emit_pred_v4_f32(body, is_store, None, "%p_al", ptr, 0, regs, tag);
}

/// Emits an 8-byte alignment-guarded `ld.global.v2.b32` of four 16-bit elements into 4 FP32 regs
/// (falling back to 4 scalar `b16` loads when `ptr` is not 8-byte aligned).
fn emit_guarded_v2_load_16_to_f32(
    body: &mut Vec<Line>,
    ptr: &str,
    regs: [&str; 4],
    io_dtype: ReductionIoDType,
    tag: &str,
) {
    let unpack = |body: &mut Vec<Line>, dst: &str, half_reg: &str| match io_dtype {
        ReductionIoDType::Bf16 => {
            body.emit(Line::instruction(Typed::Pack { wide: false, dst: "%b_shfl_in".into(), srcs: vec![half_reg.into(), half_reg.into()] }));
            body.emit(Line::scalar(Alu::ShlB32, "%b_shfl_in", [vreg_op("%b_shfl_in"), imm(16)]));
            body.emit(Line::scalar(Alu::MovB32, dst, [vreg_op("%b_shfl_in")]));
        }
        ReductionIoDType::F16 => {
            body.emit(Line::scalar(Alu::CvtF32F16, dst, [vreg_op(half_reg)]));
        }
        ReductionIoDType::F32 => unreachable!(),
    };
    body.emit(Line::scalar(Alu::CvtU32U64, "%r_al", [vreg_op(ptr)]));
    body.emit(Line::scalar(Alu::AndB32, "%r_al", [vreg_op("%r_al"), imm(7)]));
    body.emit(Line::scalar(Alu::SetpNeU32, "%p_al", [vreg_op("%r_al"), imm(0)]));
    body.emit(Line::guarded("%p_al", false, Typed::Bra { target: format!("L_V2LS_{tag}") }));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::B32, dst: vec!["%r_pk0".into(), "%r_pk1".into()], addr: ins::Addr { base: vreg_op(ptr), offset: 0 } }));
    for (w, pk) in ["%r_pk0", "%r_pk1"].into_iter().enumerate() {
        body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%h0".into(), "%h1".into()], src: pk.to_string().into() }));
        unpack(body, regs[2 * w], "%h0");
        unpack(body, regs[2 * w + 1], "%h1");
    }
    body.emit(Line::instruction(Typed::Bra { target: format!("L_V2LE_{tag}") }));
    body.emit(Line::Label(format!("L_V2LS_{tag}")));
    for (i, r) in regs.iter().enumerate() {
        body.emit(Line::instruction(Typed::read(ins::Space::Global, PtxTy::B16, displaced(ptr, (i as i32) * 2), &["%h0"])));
        unpack(body, r, "%h0");
    }
    body.emit(Line::Label(format!("L_V2LE_{tag}")));
}

/// Emits an 8-byte alignment-guarded `st.global.v2.b32` of two packed 16-bit pairs (falling back
/// to 4 scalar `st.global.u16` stores when `ptr` is not 8-byte aligned).
fn emit_guarded_v2_store_16(body: &mut Vec<Line>, ptr: &str, pk0: &str, pk1: &str, tag: &str) {
    body.emit(Line::scalar(Alu::CvtU32U64, "%r_al", [vreg_op(ptr)]));
    body.emit(Line::scalar(Alu::AndB32, "%r_al", [vreg_op("%r_al"), imm(7)]));
    body.emit(Line::scalar(Alu::SetpNeU32, "%p_al", [vreg_op("%r_al"), imm(0)]));
    body.emit(Line::guarded("%p_al", false, Typed::Bra { target: format!("L_V2SS_{tag}") }));
    body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::B32, src: vec![vreg_op(pk0), vreg_op(pk1)], addr: ins::Addr { base: vreg_op(ptr), offset: 0 } }));
    body.emit(Line::instruction(Typed::Bra { target: format!("L_V2SE_{tag}") }));
    body.emit(Line::Label(format!("L_V2SS_{tag}")));
    for (w_idx, pk) in [pk0, pk1].iter().enumerate() {
        let base = w_idx * 4;
        body.emit(Line::scalar(Alu::MovB32, "%r_cvt", [vreg_op(pk)]));
        body.emit(Line::scalar(Alu::CvtU16U32, "%uh0", [vreg_op("%r_cvt")]));
        if base == 0 {
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::U16, src: vec![vreg_op("%uh0")], addr: ins::Addr { base: vreg_op(ptr), offset: 0 } }));
        } else {
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::U16, src: vec![vreg_op("%uh0")], addr: ins::Addr { base: vreg_op(ptr), offset: (base) as i64 } }));
        }
        body.emit(Line::scalar(Alu::ShrU32, "%r_cvt", [vreg_op("%r_cvt"), imm(16)]));
        body.emit(Line::scalar(Alu::CvtU16U32, "%uh0", [vreg_op("%r_cvt")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::U16, src: vec![vreg_op("%uh0")], addr: ins::Addr { base: vreg_op(ptr), offset: (base + 2) as i64 } }));
    }
    body.emit(Line::Label(format!("L_V2SE_{tag}")));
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
    let threads = plan.threads_per_block;
    let dk = req.key_dim;
    let dv = req.value_dim;
    let heads = req.num_heads;
    let stripes = StepStripe::new(spec, facts, threads).blocks;

    let spec_key = format!(
        "rime_rec_{}_{}_{}_{}_h{}_dk{}_dv{}_y{}{}{}{}{}{}{}_{}",
        if is_pool { "step_pool" } else { "step" },
        spec.io_dtype.tag(),
        if req.delta_rule { "delta" } else { "lin" },
        decay_tag(req.decay),
        heads,
        dk,
        dv,
        stripes,
        if !is_pool && req.has_state_in { "_sin" } else { "" },
        if !is_pool && req.has_state_out { "_sout" } else { "" },
        if req.has_skip { "_skip" } else { "" },
        if !is_pool && spec.has_active { "_act" } else { "" },
        if req.accurate { "_acc" } else { "" },
        if req.uses_pdl { "_pdl" } else { "" },
        spec.target_sm,
    );
    let kernel_name = crate::codegen::ir::kernel_symbol(
        &format!(
            "rime_rec_{}_{}",
            if is_pool { "step_pool" } else { "step" },
            spec.io_dtype.tag()
        ),
        &spec_key,
    );

    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let f32_mask = dtype_bit(BufferDType::F32);
    let s32_mask = dtype_bit(BufferDType::S32);
    let d_any = DimConstraint::AnyPos;
    let eq_b = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let eq_h = DimConstraint::EqArgDim { arg: 0, dim: 1 };
    let eq_dk = DimConstraint::EqArgDim { arg: 0, dim: 2 };
    let eq_dv = DimConstraint::EqArgDim { arg: 2, dim: 2 };

    let mut abi = KernelAbiBuilder::default();
    abi.arg("p_q", io_mask, &[d_any, DimConstraint::Fixed(heads.into()), DimConstraint::Fixed(dk.into())], None);
    abi.arg("p_k", io_mask, &[eq_b, eq_h, eq_dk], Some(0));
    abi.arg("p_v", io_mask, &[eq_b, eq_h, DimConstraint::Fixed(dv.into())], Some(0));

    let state_in_arg_idx = if is_pool {
        let pool_idx = abi.arg("p_state_in", f32_mask, &[d_any, eq_h, eq_dk, eq_dv], None);
        abi.arg("p_src_slots", s32_mask, &[eq_b], None);
        abi.arg("p_dst_slots", s32_mask, &[eq_b], None);
        Some(pool_idx)
    } else if req.has_state_in {
        Some(abi.arg("p_state_in", f32_mask, &[eq_b, eq_h, eq_dk, eq_dv], None))
    } else {
        None
    };

    match req.decay {
        DecayKind::None => {}
        DecayKind::PerHead => { abi.arg("p_g", f32_mask, &[eq_b, eq_h], None); }
        DecayKind::PerKeyDim => { abi.arg("p_g", f32_mask, &[eq_b, eq_h, eq_dk], None); }
    }
    if req.delta_rule {
        abi.arg("p_beta", f32_mask, &[eq_b, eq_h], None);
    }
    if req.has_skip {
        abi.arg("p_skip", f32_mask, &[eq_h], None);
    }
    if !is_pool && spec.has_active {
        abi.arg("p_active", dtype_bit(BufferDType::U8), &[eq_b], None);
    }

    abi.ret("p_out", io_mask, &[eq_b, eq_h, eq_dv], Some(0));
    if is_pool {
        // `p_state_in` and `p_state_out` are strictly disjoint (`allowed_aliases` empty):
        // untouched slots copy out-of-place and every batch row reads the immutable snapshot.
        let eq_slots = DimConstraint::EqArgDim { arg: state_in_arg_idx.unwrap_or(3), dim: 0 };
        abi.ret("p_state_out", f32_mask, &[eq_slots, eq_h, eq_dk, eq_dv], None);
    } else if req.has_state_out {
        abi.ret("p_state_out", f32_mask, &[eq_b, eq_h, eq_dk, eq_dv], None);
        if let Some(arg_index) = state_in_arg_idx {
            abi.alias(arg_index, 1, false);
        }
    }

    abi.push_scalar_u32("p_batch", ScalarParamRule::EqArgDim { arg: 0, dim: 0 });
    if is_pool {
        abi.push_scalar_u32("p_num_slots", ScalarParamRule::EqArgDim { arg: state_in_arg_idx.unwrap_or(3), dim: 0 });
    }

    let grid_rules = [
        if is_pool {
            GridDimRule::EqArgDim { arg: 0, dim: 1 }
        } else {
            GridDimRule::CeilDivArgDim { arg: 0, dim: 0, div: 1, mul: req.num_heads }
        },
        GridDimRule::Fixed(stripes),
        GridDimRule::Fixed(1),
    ];
    abi.finish_scalar(
        (spec.target_sm, spec.io_dtype.to_mma_dtype(), threads, plan.smem_bytes, req.uses_pdl),
        grid_rules,
        kernel_name,
        Some(plan),
        facts,
    )
}

/// One warp streams adjacent `vec`-wide column groups (`vec = 4` `LDG.E.128`/`STG.E.128` when
/// `dv % 4 == 0`, else `1`). Groups of its lanes split the keys so the delta dot and readout
/// share the same state registers while reusing each SMEM `q`/`k`/`g` load across all `vec` columns.
struct StepStripe {
    blocks: u32,
    vec: u32,
    columns: u32,
    rows: u32,
    registers: u32,
}

/// Stages `q[0..dk]`, `k[0..dk]`, and optional `exp2(g[0..dk])` into `StepSmemLayout` SMEM.
#[allow(clippy::too_many_arguments)]
fn emit_stage_qkg_smem(
    body: &mut Vec<Line>,
    label: &str,
    init_idx: &str,
    dk: u32,
    threads: u32,
    io_dtype: ReductionIoDType,
    decay: DecayKind,
    layout: StepSmemLayout,
    ex2: Alu,
) {
    let elem_bytes = io_dtype.element_bytes();
    emit_strided_u32_loop(
        body,
        ("%r_i", init_idx, dk, threads),
        (label, &format!("{label}E"), "%p_done"),
        |body| {
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_i"), imm(elem_bytes as u64)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_qrow"), vreg_op("%rd_off")]));
            emit_scalar_load_to_f32(body, "%f_qv", "%rd_ptr", io_dtype);
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_krow"), vreg_op("%rd_off")]));
            emit_scalar_load_to_f32(body, "%f_kv", "%rd_ptr", io_dtype);
            body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_i"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_smem_base"), vreg_op("%r_soff")]));
            body.emit(Line::instruction(Typed::write(ins::Space::Shared, PtxTy::F32, displaced("%r_saddr", layout.q_off as i32), &["%f_qv"])));
            body.emit(Line::instruction(Typed::write(ins::Space::Shared, PtxTy::F32, displaced("%r_saddr", layout.k_off as i32), &["%f_kv"])));
            if matches!(decay, DecayKind::PerKeyDim) {
                body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_i"), imm(4)]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_grow"), vreg_op("%rd_off")]));
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_tmp".into()], addr: ins::Addr::from("%rd_ptr") }));
                body.emit(Line::scalar(ex2, "%f_tmp", [vreg_op("%f_tmp")]));
                body.emit(Line::instruction(Typed::write(ins::Space::Shared, PtxTy::F32, displaced("%r_saddr", layout.g_off as i32), &["%f_tmp"])));
            }
        },
    );
}

fn emit_el_ptr_at(body: &mut Vec<Line>, base: &str, index: &str, bytes: u32) {
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op(index), imm(bytes.into())]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(base), vreg_op("%rd_off")]));
}

fn displaced(base: &str, offset: i32) -> ins::Addr {
    ins::Addr { base: vreg_op(base), offset: i64::from(offset) }
}

/// Computes a PTX signed-32-bit immediate displacement from `gmem_base` to `gmem_step` (leaving
/// headroom `tail_bytes` for scalar fallback offsets), returning `Some(delta)` when `%rd_ptr` must
/// first be rebased via `add.u64`.
fn step_gmem_disp(gmem_base: &mut u64, gmem_step: u64, tail_bytes: u64) -> (Option<u64>, i32) {
    let delta = gmem_step - *gmem_base;
    match delta.checked_add(tail_bytes).and_then(|end| i32::try_from(end).ok()) {
        Some(_) => (None, delta as i32),
        None => {
            *gmem_base = gmem_step;
            (Some(delta), 0)
        }
    }
}

impl StepStripe {
    fn new(spec: RecurrenceStepSpec, facts: NvidiaTargetFacts, threads: u32) -> Self {
        let req = spec.req;
        let reads_twice = req.delta_rule && req.has_state_in;
        let vec: u32 = if req.value_dim.is_multiple_of(4) { 4 } else { 1 };
        let vec_cols = req.value_dim / vec;
        // Budget held state registers beside pointers, v/vhat/dv/y vectors, and ptxas k/q/g
        // scheduling headroom, keeping strong CTA/SM residency and zero spills across sm_80..sm_120a.
        let budget = facts.thread_registers.min(facts.block_registers / threads);
        let available_regs = budget.saturating_sub(48);
        let fits_held = |cols: u32| -> bool {
            let r = 32 / cols;
            let depth = req.key_dim.div_ceil(r);
            depth * (vec + 2) <= available_regs
        };
        // Distribute short grids over the device without fragmenting an
        // aligned warp's state reads below a 32-byte sector. The pool
        // walks its rows in order, so only heads count along x there.
        let rows_grid = if req.kind == RecurrenceKernelKind::RecurrentStepPool { 1 } else { req.batch };
        let demand = facts.multiprocessors.div_ceil(rows_grid * req.num_heads);
        let warps = threads / 32;
        let sectors = req.value_dim.div_ceil(warps * (32 / size_of::<f32>() as u32));
        let cap = sectors.min(CUDA_MAX_GRID_YZ);
        let useful = demand.min(cap).next_power_of_two().min(cap);
        let blocks = 1 << useful.ilog2();
        let mut columns = vec_cols.div_ceil(warps * blocks).min(32).next_power_of_two();
        while reads_twice && columns > 1 && !fits_held(columns) {
            columns /= 2;
        }
        let rows = 32 / columns;
        let depth = req.key_dim.div_ceil(rows);
        let registers = if reads_twice && fits_held(columns) { depth } else { 0 };
        Self { blocks, vec, columns, rows, registers }
    }

    fn visit(
        &self,
        body: &mut Vec<Line>,
        spec: RecurrenceStepSpec,
        layout: StepSmemLayout,
        pool: bool,
        writing: bool,
    ) {
        let req = spec.req;
        let (dk, dv) = (req.key_dim, req.value_dim);
        let tag = if writing { "WRITE" } else { "CORRECT" };
        let held = self.registers > 0;
        let load = req.has_state_in && (!writing || !held);
        let store = writing && req.has_state_out;
        let masked = spec.has_active && self.rows > 1;
        let row_step_bytes = u64::from(self.rows) * u64::from(dv) * 4;
        let v_cols = self.vec as usize;
        let tail_bytes = u64::from((self.vec - 1) * 4);
        if masked {
            body.emit(Line::guarded("%p_inact", false, Typed::Bra { target: format!("L_{tag}_END") }));
        }
        // Hoist lane SMEM cursor and initial global state pointer once per column pass so
        // unrolled register-held steps use zero-ALU immediate offsets `[%r_saddr + imm]` /
        // `[%rd_ptr + imm]` and looped passes step by a single constant add.
        body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_part"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_smem_base"), vreg_op("%r_soff")]));
        if load || store {
            body.emit(Line::scalar(Alu::MadLoU32, "%r_idx", [vreg_op("%r_part"), imm((dv / self.vec) as u64), vreg_op("%r_j")]));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_idx"), imm((self.vec * 4) as u64)]));
            if load && !store {
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_sin_h"), vreg_op("%rd_off")]));
            } else if store && !load {
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_sout_h"), vreg_op("%rd_off")]));
            }
        }
        if !held {
            body.emit(Line::scalar(Alu::MovU32, "%r_i", [vreg_op("%r_part")]));
            body.emit(Line::Label(format!("L_{tag}")));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_idone", [vreg_op("%r_i"), imm(dk as u64)]));
            body.emit(Line::guarded("%p_idone", false, Typed::Bra { target: format!("L_{tag}_END") }));
        }
        let mut gmem_base: u64 = 0;
        for step in 0..self.registers.max(1) {
            let states: Vec<String> = if held {
                (0..v_cols).map(|c| format!("%f_held{}", step * self.vec + c as u32)).collect()
            } else {
                (0..v_cols).map(|c| format!("%f_h{c}")).collect()
            };
            let tail = held && (step + 1) * self.rows > dk;
            let smem_step = step * self.rows * 4;
            let gmem_step = u64::from(step) * row_step_bytes;
            if tail {
                body.emit(Line::scalar(Alu::AddU32, "%r_i", [vreg_op("%r_part"), imm((step * self.rows) as u64)]));
                body.emit(Line::scalar(Alu::SetpGeU32, "%p_idone", [vreg_op("%r_i"), imm(dk as u64)]));
                body.emit(Line::guarded("%p_idone", false, Typed::Bra { target: format!("L_{tag}_END") }));
            }
            let gmem_disp: i32 = if held && (load ^ store) {
                let (rebase, disp) = step_gmem_disp(&mut gmem_base, gmem_step, tail_bytes);
                if let Some(delta) = rebase {
                    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ptr"), imm(delta)]));
                }
                disp
            } else {
                0
            };
            if load {
                let disp = if store {
                    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_sin_h"), vreg_op("%rd_off")]));
                    0
                } else {
                    gmem_disp
                };
                for s in &states {
                    body.emit(Line::scalar(Alu::MovF32, s, [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
                }
                let src = if pool { "%p_has_src" } else { "%p_column" };
                if self.vec == 4 {
                    emit_pred_v4_f32(
                        body,
                        false,
                        Some(src),
                        "%p_sin_unal",
                        "%rd_ptr",
                        disp,
                        [&states[0], &states[1], &states[2], &states[3]],
                        &format!("{tag}L_{step}"),
                    );
                } else {
                    body.emit(Line::guarded(src, false, Typed::read(ins::Space::Global, PtxTy::F32, displaced("%rd_ptr", disp), &states[..1])));
                }
                let decay = match req.decay {
                    DecayKind::PerKeyDim => {
                        let g_addr = displaced("%r_saddr", (layout.g_off + smem_step) as i32);
                        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_dec".into()], addr: g_addr }));
                        Some("%f_dec")
                    }
                    DecayKind::PerHead => Some("%f_g_head"),
                    DecayKind::None => None,
                };
                if let Some(scale) = decay {
                    for s in &states {
                        body.emit(Line::scalar(Alu::MulF32, &s, [vreg_op(&s), vreg_op(&scale)]));
                    }
                }
            }
            let k_addr = displaced("%r_saddr", (layout.k_off + smem_step) as i32);
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_kv".into()], addr: k_addr }));
            if writing {
                for (c, s) in states.iter().enumerate() {
                    if req.has_state_in {
                        body.emit(Line::scalar(Alu::FmaF32, &s, [vreg_op("%f_kv"), vreg_op(&format!("%f_dv{c}")), vreg_op(&s)]));
                    } else {
                        body.emit(Line::scalar(Alu::MulF32, s, [vreg_op("%f_kv"), vreg_op(&format!("%f_dv{c}"))]));
                    }
                }
                if store {
                    let disp = if load {
                        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_sout_h"), vreg_op("%rd_off")]));
                        0
                    } else {
                        gmem_disp
                    };
                    let dst = if pool { "%p_has_dst" } else { "%p_column" };
                    if self.vec == 4 {
                        emit_pred_v4_f32(
                            body,
                            true,
                            Some(dst),
                            "%p_sout_unal",
                            "%rd_ptr",
                            disp,
                            [&states[0], &states[1], &states[2], &states[3]],
                            &format!("{tag}S_{step}"),
                        );
                    } else {
                        body.emit(Line::guarded(dst, false, Typed::write(ins::Space::Global, PtxTy::F32, displaced("%rd_ptr", disp), &states[..1])));
                    }
                }
                let q_addr = displaced("%r_saddr", (layout.q_off + smem_step) as i32);
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_qv".into()], addr: q_addr }));
                for (c, s) in states.iter().enumerate() {
                    body.emit(Line::scalar(Alu::FmaF32, &format!("%f_y{c}"), [vreg_op("%f_qv"), vreg_op(&s), vreg_op(&format!("%f_y{c}"))]));
                }
            } else {
                for (c, s) in states.iter().enumerate() {
                    body.emit(Line::scalar(Alu::FmaF32, &format!("%f_vhat{c}"), [vreg_op("%f_kv"), vreg_op(&s), vreg_op(&format!("%f_vhat{c}"))]));
                }
            }
        }
        if !held {
            body.emit(Line::scalar(Alu::AddU32, "%r_i", [vreg_op("%r_i"), imm(self.rows as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_saddr"), imm((self.rows * 4) as u64)]));
            if load && store {
                body.emit(Line::scalar(Alu::AddU64, "%rd_off", [vreg_op("%rd_off"), imm(row_step_bytes)]));
            } else if load || store {
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ptr"), imm(row_step_bytes)]));
            }
            body.emit(Line::instruction(Typed::Bra { target: format!("L_{tag}") }));
        }
        if masked || !held || !dk.is_multiple_of(self.rows) {
            body.emit(Line::Label(format!("L_{tag}_END")));
        }
    }

    fn emit(
        &self,
        body: &mut Vec<Line>,
        spec: RecurrenceStepSpec,
        layout: StepSmemLayout,
        pool: bool,
        threads: u32,
        done: &str,
    ) {
        let req = spec.req;
        let bytes = spec.io_dtype.element_bytes();
        let vec_cols = req.value_dim / self.vec;
        let v_cols = self.vec as usize;
        let step = threads / self.rows;
        body.emit(Line::scalar(Alu::AndB32, "%r_part", [vreg_op("%r_tid"), imm(31)]));
        body.emit(Line::scalar(Alu::ShrU32, "%r_part", [vreg_op("%r_part"), imm((self.columns.ilog2()) as u64)]));
        body.emit(Line::scalar(Alu::ShrU32, "%r_j", [vreg_op("%r_tid"), imm(5)]));
        body.emit(Line::scalar(Alu::AndB32, "%r_jc", [vreg_op("%r_tid"), imm((self.columns - 1) as u64)]));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_j", [vreg_op("%r_j"), imm(self.columns as u64), vreg_op("%r_jc")]));
        body.emit(Line::Label("L_COL".into()));
        // Every lane of a warp takes the same loop edge.
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_done", [vreg_op("%r_j"), imm((vec_cols.next_multiple_of(self.columns)) as u64)]));
        body.emit(Line::guarded("%p_done", false, Typed::Bra { target: done.to_string() }));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_column", [vreg_op("%r_j"), imm(vec_cols as u64)]));
        if spec.has_active && self.rows > 1 {
            body.emit(Line::scalar(Alu::NotPred, "%p_done", [vreg_op("%p_inact")]));
            body.emit(Line::scalar(Alu::AndPred, "%p_column", [vreg_op("%p_column"), vreg_op("%p_done")]));
        }
        if pool {
            body.emit(Line::scalar(Alu::AndPred, "%p_has_src", [vreg_op("%p_has_src"), vreg_op("%p_column")]));
            body.emit(Line::scalar(Alu::AndPred, "%p_has_dst", [vreg_op("%p_has_dst"), vreg_op("%p_column")]));
        }
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_v_off", [vreg_op("%r_j"), imm((self.vec * bytes) as u64)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_vrow"), vreg_op("%rd_v_off")]));
        for c in 0..v_cols {
            body.emit(Line::scalar(Alu::MovF32, &format!("%f_v{c}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        }
        body.emit(Line::guarded("%p_column", true, Typed::Bra { target: "L_NO_VALUE".into() }));
        if self.vec == 4 {
            match spec.io_dtype {
                ReductionIoDType::F32 => {
                    emit_guarded_v4_f32(body, false, "%rd_ptr", ["%f_v0", "%f_v1", "%f_v2", "%f_v3"], "STEP_V");
                }
                ReductionIoDType::Bf16 | ReductionIoDType::F16 => {
                    emit_guarded_v2_load_16_to_f32(
                        body, "%rd_ptr", ["%f_v0", "%f_v1", "%f_v2", "%f_v3"], spec.io_dtype, "STEP_V16",
                    );
                }
            }
        } else {
            emit_scalar_load_to_f32(body, "%f_v0", "%rd_ptr", spec.io_dtype);
        }
        body.emit(Line::Label("L_NO_VALUE".into()));
        if req.delta_rule && req.has_state_in {
            for c in 0..v_cols {
                body.emit(Line::scalar(Alu::MovF32, &format!("%f_vhat{c}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            }
            self.visit(body, spec, layout, pool, false);
            for c in 0..v_cols {
                super::lanes::emit_strided_lane_sum(body, &format!("%f_vhat{c}"), "%f_tmp", self.rows, self.columns);
                body.emit(Line::scalar(Alu::SubF32, &format!("%f_dv{c}"), [vreg_op(&format!("%f_v{c}")), vreg_op(&format!("%f_vhat{c}"))]));
            }
        } else {
            for c in 0..v_cols {
                body.emit(Line::scalar(Alu::MovF32, &format!("%f_dv{c}"), [vreg_op(&format!("%f_v{c}"))]));
            }
        }
        if req.delta_rule {
            for c in 0..v_cols {
                body.emit(Line::scalar(Alu::MulF32, &format!("%f_dv{c}"), [vreg_op(&format!("%f_dv{c}")), vreg_op("%f_beta")]));
            }
        }
        for c in 0..v_cols {
            body.emit(Line::scalar(Alu::MovF32, &format!("%f_y{c}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        }
        self.visit(body, spec, layout, pool, true);
        for c in 0..v_cols {
            super::lanes::emit_strided_lane_sum(body, &format!("%f_y{c}"), "%f_tmp", self.rows, self.columns);
            if req.has_skip {
                body.emit(Line::scalar(Alu::FmaF32, &format!("%f_y{c}"), [vreg_op("%f_skip"), vreg_op(&format!("%f_v{c}")), vreg_op(&format!("%f_y{c}"))]));
            }
        }
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_done", [vreg_op("%r_part"), imm(0)]));
        body.emit(Line::scalar(Alu::AndPred, "%p_done", [vreg_op("%p_done"), vreg_op("%p_column")]));
        body.emit(Line::guarded("%p_done", true, Typed::Bra { target: "L_NEXT_COL".into() }));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_orow"), vreg_op("%rd_v_off")]));
        if self.vec == 4 {
            match spec.io_dtype {
                ReductionIoDType::F32 => {
                    emit_guarded_v4_f32(body, true, "%rd_ptr", ["%f_y0", "%f_y1", "%f_y2", "%f_y3"], "STEP_O");
                }
                ReductionIoDType::Bf16 | ReductionIoDType::F16 => {
                    let half = if spec.io_dtype == ReductionIoDType::Bf16 { Alu::CvtBf16x2F32 } else { Alu::CvtF16x2F32 };
                    body.emit(Line::scalar(half, "%r_pk0", [vreg_op("%f_y1"), vreg_op("%f_y0")]));
                    body.emit(Line::scalar(half, "%r_pk1", [vreg_op("%f_y3"), vreg_op("%f_y2")]));
                    emit_guarded_v2_store_16(body, "%rd_ptr", "%r_pk0", "%r_pk1", "STEP_O16");
                }
            }
        } else {
            emit_scalar_store_from_f32(body, "%rd_ptr", "%f_y0", spec.io_dtype);
        }
        body.emit(Line::Label("L_NEXT_COL".into()));
        body.emit(Line::scalar(Alu::AddU32, "%r_j", [vreg_op("%r_j"), imm(step as u64)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_COL".into() }));
    }
}

/// Copies `src -> dst` (or zeroes `dst` when `src.is_none()`) for `total` f32 elements across
/// `workers` lanes using pre-checked alignment predicates `%p_sin_unal` / `%p_sout_unal`.
fn emit_step_f32_copy_or_zero(
    body: &mut Vec<Line>,
    src: Option<&str>,
    dst: &str,
    (total, workers, vec4): (u32, u32, bool),
    (lbl, end_lbl, tag): (&str, &str, &str),
) {
    if vec4 {
        if src.is_none() {
            body.emit(Line::scalar(Alu::MovF32, "%f_h0", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        }
        body.emit(Line::scalar(Alu::ShlB32, "%r_cp", [vreg_op("%r_tid"), imm(2)]));
        body.emit(Line::Label(lbl.to_string()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_cdone", [vreg_op("%r_cp"), imm(total as u64)]));
        body.emit(Line::guarded("%p_cdone", false, Typed::Bra { target: end_lbl.to_string() }));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_cp"), imm(4)]));
        if let Some(s) = src {
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(&s), vreg_op("%rd_off")]));
            emit_pred_v4_f32(body, false, None, "%p_sin_unal", "%rd_ptr", 0, ["%f_h0", "%f_h1", "%f_h2", "%f_h3"], &format!("{tag}L"));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(dst), vreg_op("%rd_off")]));
            emit_pred_v4_f32(body, true, None, "%p_sout_unal", "%rd_ptr", 0, ["%f_h0", "%f_h1", "%f_h2", "%f_h3"], &format!("{tag}S"));
        } else {
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(dst), vreg_op("%rd_off")]));
            emit_pred_v4_f32(body, true, None, "%p_sout_unal", "%rd_ptr", 0, ["%f_h0", "%f_h0", "%f_h0", "%f_h0"], &format!("{tag}Z"));
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_cp", [vreg_op("%r_cp"), imm((workers * 4) as u64)]));
        body.emit(Line::instruction(Typed::Bra { target: lbl.to_string() }));
    } else {
        if src.is_none() {
            body.emit(Line::scalar(Alu::MovF32, "%f_h", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        }
        body.emit(Line::scalar(Alu::MovU32, "%r_cp", [vreg_op("%r_tid")]));
        body.emit(Line::Label(lbl.to_string()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_cdone", [vreg_op("%r_cp"), imm(total as u64)]));
        body.emit(Line::guarded("%p_cdone", false, Typed::Bra { target: end_lbl.to_string() }));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_cp"), imm(4)]));
        if let Some(s) = src {
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(&s), vreg_op("%rd_off")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_h".into()], addr: ins::Addr::from("%rd_ptr") }));
        }
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(dst), vreg_op("%rd_off")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op("%f_h")], addr: ins::Addr::from("%rd_ptr") }));
        body.emit(Line::scalar(Alu::AddU32, "%r_cp", [vreg_op("%r_cp"), imm(workers as u64)]));
        body.emit(Line::instruction(Typed::Bra { target: lbl.to_string() }));
    }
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
    let layout = derive_step_smem_layout(false, req.decay, req.delta_rule, dk, dv)?;
    let ex2 = Alu::ex2(req.accurate);

    let mut body = Vec::<Line>::with_capacity(320);
    if req.uses_pdl {
        body.emit(Line::instruction(Typed::DependencyWait));
    }
    emit_load_global_ptrs(&mut body, &[("%rd_q", "p_q"), ("%rd_k", "p_k"), ("%rd_v", "p_v"), ("%rd_out", "p_out")]);
    if is_pool || req.has_state_in {
        emit_load_global_ptrs(&mut body, &[("%rd_sin", "p_state_in")]);
        if vec4 {
            body.emit(Line::scalar(Alu::CvtU32U64, "%r_al", [vreg_op("%rd_sin")]));
            body.emit(Line::scalar(Alu::AndB32, "%r_al", [vreg_op("%r_al"), imm(15)]));
            body.emit(Line::scalar(Alu::SetpNeU32, "%p_sin_unal", [vreg_op("%r_al"), imm(0)]));
        }
    }
    if is_pool {
        emit_load_global_ptrs(&mut body, &[("%rd_src_slots", "p_src_slots"), ("%rd_dst_slots", "p_dst_slots")]);
    }
    for (flag, reg, param) in [
        (!matches!(req.decay, DecayKind::None), "%rd_g", "p_g"),
        (req.delta_rule, "%rd_beta", "p_beta"),
        (req.has_skip, "%rd_skip", "p_skip"),
        (!is_pool && spec.has_active, "%rd_active", "p_active"),
    ] {
        if flag {
            emit_load_global_ptrs(&mut body, &[(reg, param)]);
        }
    }
    if is_pool || req.has_state_out {
        emit_load_global_ptrs(&mut body, &[("%rd_sout", "p_state_out")]);
        if vec4 {
            body.emit(Line::scalar(Alu::CvtU32U64, "%r_al", [vreg_op("%rd_sout")]));
            body.emit(Line::scalar(Alu::AndB32, "%r_al", [vreg_op("%r_al"), imm(15)]));
            body.emit(Line::scalar(Alu::SetpNeU32, "%p_sout_unal", [vreg_op("%r_al"), imm(0)]));
        }
    }
    let state_bytes_per_head = dk * dv * 4;
    let stripe = StepStripe::new(spec, facts, threads);
    let workers = threads * stripe.blocks;
    body.emit(Line::scalar(Alu::MovU32, "%r_local", [ins::Operand::Special(ins::SpecialReg::Tid(ins::Axis::X))]));
    body.emit(Line::scalar(Alu::MovU32, "%r_tid", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::Y))]));
    body.emit(Line::scalar(Alu::MadLoU32, "%r_tid", [vreg_op("%r_tid"), imm(threads as u64), vreg_op("%r_local")]));
    if is_pool {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_B".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_batch".into()), offset: 0 } }));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_nslots".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_num_slots".into()), offset: 0 } }));
        body.emit(Line::scalar(Alu::MovU32, "%r_h", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::X))]));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_oob", [vreg_op("%r_h"), imm(heads as u64)]));
        body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: "L_EXIT".into() }));
        body.emit(Line::scalar(Alu::MovU64, "%rd_smem", [ins::Operand::Symbol("smem_rst".into())]));
        body.emit(Line::scalar(Alu::CvtU32U64, "%r_smem_base", [vreg_op("%rd_smem")]));

        // Phase 1: copy every untouched pool slot `s` out-of-place (`p_state_in[s, h] -> p_state_out[s, h]`).
        body.emit(Line::scalar(Alu::MovU32, "%r_slot", [imm(0)]));
        body.emit(Line::Label("L_POOL_CP_SLOT".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_sdone", [vreg_op("%r_slot"), vreg_op("%r_nslots")]));
        body.emit(Line::guarded("%p_sdone", false, Typed::Bra { target: "L_POOL_CP_DONE".into() }));
        body.emit(Line::scalar(Alu::SetpNeU32, "%p_written", [vreg_op("%r_slot"), vreg_op("%r_slot")]));
        body.emit(Line::scalar(Alu::MovU32, "%r_cb", [imm(0)]));
        body.emit(Line::Label("L_POOL_CHK_WR".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_chk", [vreg_op("%r_cb"), vreg_op("%r_B")]));
        body.emit(Line::guarded("%p_chk", false, Typed::Bra { target: "L_POOL_CHK_WR_DONE".into() }));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_cb"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_dst_slots"), vreg_op("%rd_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::S32, dst: vec!["%s_chk".into()], addr: ins::Addr::from("%rd_ptr") }));
        body.emit(Line::scalar(Alu::SetpGeS32, "%p_dge0", [vreg_op("%s_chk"), imm(0)]));
        body.emit(Line::scalar(Alu::CvtU32S32, "%r_dst_u", [vreg_op("%s_chk")]));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_eqs", [vreg_op("%r_dst_u"), vreg_op("%r_slot")]));
        body.emit(Line::scalar(Alu::AndPred, "%p_eqs", [vreg_op("%p_eqs"), vreg_op("%p_dge0")]));
        body.emit(Line::scalar(Alu::OrPred, "%p_written", [vreg_op("%p_written"), vreg_op("%p_eqs")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_cb", [vreg_op("%r_cb"), imm(1)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_POOL_CHK_WR".into() }));
        body.emit(Line::Label("L_POOL_CHK_WR_DONE".into()));
        body.emit(Line::guarded("%p_written", false, Typed::Bra { target: "L_POOL_CP_NEXT".into() }));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_sh_cp", [vreg_op("%r_slot"), imm(heads as u64), vreg_op("%r_h")]));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_s_off", [vreg_op("%r_sh_cp"), imm(state_bytes_per_head as u64)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_cp_in", [vreg_op("%rd_sin"), vreg_op("%rd_s_off")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_cp_out", [vreg_op("%rd_sout"), vreg_op("%rd_s_off")]));
        emit_step_f32_copy_or_zero(
            &mut body, Some("%rd_cp_in"), "%rd_cp_out", (dk * dv, workers, vec4),
            ("L_POOL_CP_EL", "L_POOL_CP_NEXT", "PCP_"),
        );
        body.emit(Line::Label("L_POOL_CP_NEXT".into()));
        body.emit(Line::scalar(Alu::AddU32, "%r_slot", [vreg_op("%r_slot"), imm(1)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_POOL_CP_SLOT".into() }));
        body.emit(Line::Label("L_POOL_CP_DONE".into()));
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));

        // Phase 2: snapshot-safe batched update across `b = 0..B`.
        body.emit(Line::scalar(Alu::MovU32, "%r_b", [imm(0)]));
        body.emit(Line::Label("L_BATCH_LOOP".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_bdone", [vreg_op("%r_b"), vreg_op("%r_B")]));
        body.emit(Line::guarded("%p_bdone", false, Typed::Bra { target: "L_EXIT".into() }));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_bh", [vreg_op("%r_b"), imm(heads as u64), vreg_op("%r_h")]));
    } else {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_BH".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_batch".into()), offset: 0 } }));
        body.emit(Line::scalar(Alu::MulLoU32, "%r_BH", [vreg_op("%r_BH"), imm(heads as u64)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_bh", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::X))]));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_oob", [vreg_op("%r_bh"), vreg_op("%r_BH")]));
        body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: "L_EXIT".into() }));
        body.emit(Line::scalar(Alu::RemU32, "%r_h", [vreg_op("%r_bh"), imm(heads as u64)]));
        body.emit(Line::scalar(Alu::DivU32, "%r_b", [vreg_op("%r_bh"), imm(heads as u64)]));

        body.emit(Line::scalar(Alu::MovU64, "%rd_smem", [ins::Operand::Symbol("smem_rst".into())]));
        body.emit(Line::scalar(Alu::CvtU32U64, "%r_smem_base", [vreg_op("%rd_smem")]));
        if req.has_state_in || req.has_state_out {
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_s_off", [vreg_op("%r_bh"), imm(state_bytes_per_head as u64)]));
            if req.has_state_in {
                body.emit(Line::scalar(Alu::AddU64, "%rd_sin_h", [vreg_op("%rd_sin"), vreg_op("%rd_s_off")]));
            }
            if req.has_state_out {
                body.emit(Line::scalar(Alu::AddU64, "%rd_sout_h", [vreg_op("%rd_sout"), vreg_op("%rd_s_off")]));
            }
        }
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_v_off", [vreg_op("%r_bh"), imm((dv * elem_bytes) as u64)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_vrow", [vreg_op("%rd_v"), vreg_op("%rd_v_off")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_orow", [vreg_op("%rd_out"), vreg_op("%rd_v_off")]));
    }

    // Stage Q[bh, 0..dk], K[bh, 0..dk], and decay factors exp2(g[0..dk]) into SMEM.
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_qk_off", [vreg_op("%r_bh"), imm((dk * elem_bytes) as u64)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_qrow", [vreg_op("%rd_q"), vreg_op("%rd_qk_off")]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_krow", [vreg_op("%rd_k"), vreg_op("%rd_qk_off")]));
    body.emit(Line::scalar(Alu::MovF32, "%f_g_head", [ins::Operand::Imm(ins::Imm::F32(0x3f800000))]));
    if matches!(req.decay, DecayKind::PerHead) {
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_bh"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_g"), vreg_op("%rd_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_tmp".into()], addr: ins::Addr::from("%rd_ptr") }));
        body.emit(Line::scalar(ex2, "%f_g_head", [vreg_op("%f_tmp")]));
    }
    if matches!(req.decay, DecayKind::PerKeyDim) {
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_grow", [vreg_op("%r_bh"), imm((dk * 4) as u64)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_grow", [vreg_op("%rd_g"), vreg_op("%rd_grow")]));
    }
    body.emit(Line::scalar(Alu::MovF32, "%f_beta", [ins::Operand::Imm(ins::Imm::F32(0x3f800000))]));
    if req.delta_rule {
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_bh"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_beta"), vreg_op("%rd_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_beta".into()], addr: ins::Addr::from("%rd_ptr") }));
    }
    body.emit(Line::scalar(Alu::MovF32, "%f_skip", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    if req.has_skip {
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_h"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_skip"), vreg_op("%rd_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_skip".into()], addr: ins::Addr::from("%rd_ptr") }));
    }

    emit_stage_qkg_smem(&mut body, "L_STAGE_QK", "%r_local", dk, threads, spec.io_dtype, req.decay, layout, ex2);
    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));

    // Resolve state-in / state-out pointers (direct `[b, h]` or slot-indirected `[slot, h]`).
    if is_pool {
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_b"), imm(4)]));
        for (slots, s_reg, ge, lt, has, u_reg, sh_reg, base, out_reg) in [
            ("%rd_src_slots", "%s_src", "%p_sge0", "%p_slt", "%p_has_src", "%r_src_u", "%r_sh", "%rd_sin", "%rd_sin_h"),
            ("%rd_dst_slots", "%s_dst", "%p_dge0", "%p_dlt", "%p_has_dst", "%r_dst_u", "%r_dh", "%rd_sout", "%rd_sout_h"),
        ] {
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(slots), vreg_op("%rd_off")]));
            body.emit(Line::instruction(Typed::read(ins::Space::Global, PtxTy::S32, "%rd_ptr", &[s_reg])));
            body.emit(Line::scalar(Alu::SetpGeS32, ge, [vreg_op(s_reg), imm(0)]));
            body.emit(Line::scalar(Alu::CvtU32S32, u_reg, [vreg_op(s_reg)]));
            body.emit(Line::scalar(Alu::SetpLtU32, lt, [vreg_op(u_reg), vreg_op("%r_nslots")]));
            body.emit(Line::scalar(Alu::AndPred, has, [vreg_op(ge), vreg_op(lt)]));
            body.emit(Line::scalar(Alu::SelpU32, u_reg, [vreg_op(u_reg), imm(0), vreg_op(has)]));
            body.emit(Line::scalar(Alu::MadLoU32, sh_reg, [vreg_op(u_reg), imm(heads.into()), vreg_op("%r_h")]));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_s_off", [vreg_op(sh_reg), imm(state_bytes_per_head.into())]));
            body.emit(Line::scalar(Alu::AddU64, out_reg, [vreg_op(base), vreg_op("%rd_s_off")]));
        }
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_v_off", [vreg_op("%r_bh"), imm((dv * elem_bytes) as u64)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_vrow", [vreg_op("%rd_v"), vreg_op("%rd_v_off")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_orow", [vreg_op("%rd_out"), vreg_op("%rd_v_off")]));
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
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_off", [vreg_op("%r_b")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_active"), vreg_op("%rd_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U8, dst: vec!["%r_act".into()], addr: ins::Addr::from("%rd_ptr") }));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_inact", [vreg_op("%r_act"), imm(0)]));
        body.emit(Line::guarded("%p_inact", true, Typed::Bra { target: "L_ACTIVE_ROW".into() }));
        if vec4 {
            body.emit(Line::scalar(Alu::ShlB32, "%r_j", [vreg_op("%r_tid"), imm(2)]));
            body.emit(if spec.io_dtype == ReductionIoDType::F32 {
                    Line::scalar(Alu::MovF32, "%f_y0", [ins::Operand::Imm(ins::Imm::F32(0))])
                } else { Line::scalar(Alu::MovB32, "%r_pk0", [imm(0)]) });
            body.emit(Line::Label("L_INACT_OUT".into()));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_done", [vreg_op("%r_j"), imm(dv as u64)]));
            body.emit(Line::guarded("%p_done", false, Typed::Bra { target: "L_INACT_ST".into() }));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_j"), imm(elem_bytes as u64)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_orow"), vreg_op("%rd_off")]));
            match spec.io_dtype {
                ReductionIoDType::F32 => {
                    emit_guarded_v4_f32(&mut body, true, "%rd_ptr", ["%f_y0", "%f_y0", "%f_y0", "%f_y0"], "INACT_O");
                }
                ReductionIoDType::Bf16 | ReductionIoDType::F16 => {
                    emit_guarded_v2_store_16(&mut body, "%rd_ptr", "%r_pk0", "%r_pk0", "INACT_O16");
                }
            }
            body.emit(Line::scalar(Alu::AddU32, "%r_j", [vreg_op("%r_j"), imm((workers * 4) as u64)]));
            body.emit(Line::instruction(Typed::Bra { target: "L_INACT_OUT".into() }));
        } else {
            body.emit(Line::scalar(Alu::MovF32, "%f_y", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            emit_strided_u32_loop(&mut body, ("%r_j", "%r_tid", dv, workers), ("L_INACT_OUT", "L_INACT_ST", "%p_done"), |body| {
                body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_j"), imm(elem_bytes as u64)]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_orow"), vreg_op("%rd_off")]));
                emit_scalar_store_from_f32(body, "%rd_ptr", "%f_y", spec.io_dtype);
            });
        }
        if vec4 {
            body.emit(Line::Label("L_INACT_ST".into()));
        }
        if req.has_state_out {
            if req.has_state_in {
                body.emit(Line::scalar(Alu::SetpEqU64, "%p_alias", [vreg_op("%rd_sin"), vreg_op("%rd_sout")]));
                body.emit(Line::guarded("%p_alias", false, Typed::Bra { target: "L_INACT_DONE".into() }));
            }
            emit_step_f32_copy_or_zero(
                &mut body, req.has_state_in.then_some("%rd_sin_h"), "%rd_sout_h", (dk * dv, workers, vec4),
                ("L_INACT_CP", "L_INACT_DONE", "INACT_S"),
            );
        }
        body.emit(Line::Label("L_INACT_DONE".into()));
        body.emit(Line::Label("L_ACTIVE_ROW".into()));
        if stripe.rows == 1 {
            body.emit(Line::guarded("%p_inact", false, Typed::Bra { target: "L_STEP_DONE".into() }));
        }
    }
    stripe.emit(&mut body, spec, layout, is_pool, workers, col_done_lbl);
    if is_pool {
        body.emit(Line::Label("L_BATCH_NEXT".into()));
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        body.emit(Line::scalar(Alu::AddU32, "%r_b", [vreg_op("%r_b"), imm(1)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_BATCH_LOOP".into() }));
    } else if spec.has_active {
        body.emit(Line::Label("L_STEP_DONE".into()));
    }
    emit_pdl_exit(&mut body, req.uses_pdl);

    let mut reg_decls = vec![
        PtxRegDecl::named(
            PtxType::Pred,
            &[
                "%p_oob", "%p_done", "%p_idone", "%p_sge0", "%p_slt", "%p_has_src", "%p_dge0",
                "%p_dlt", "%p_has_dst", "%p_sdone", "%p_written", "%p_chk", "%p_eqs", "%p_cdone",
                "%p_bdone", "%p_inact", "%p_alias", "%p_al", "%p_sin_unal", "%p_sout_unal", "%p_column",
            ],
        ),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::B32, &["%r_pk0", "%r_pk1", "%b_shfl_in", "%b_shfl_out"]),
        PtxRegDecl::named(PtxType::S32, &["%s_src", "%s_dst", "%s_chk"]),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_local", "%r_part", "%r_BH", "%r_B", "%r_nslots", "%r_tid", "%r_bh", "%r_h", "%r_b", "%r_slot",
                "%r_cb", "%r_cp", "%r_sh_cp", "%r_src_u", "%r_dst_u", "%r_sh", "%r_dh",
                "%r_smem_base", "%r_i", "%r_j", "%r_jc",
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
                "%f_g_head", "%f_tmp", "%f_beta", "%f_skip", "%f_qv", "%f_kv",
                "%f_v0", "%f_v1", "%f_v2", "%f_v3",
                "%f_vhat0", "%f_vhat1", "%f_vhat2", "%f_vhat3",
                "%f_h", "%f_h0", "%f_h1", "%f_h2", "%f_h3", "%f_dec",
                "%f_dv0", "%f_dv1", "%f_dv2", "%f_dv3",
                "%f_y", "%f_y0", "%f_y1", "%f_y2", "%f_y3",
            ],
        ),
    ];
    if stripe.registers > 0 {
        reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_held", stripe.registers * stripe.vec));
    }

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
    let threads = plan.threads_per_block;
    let dk = req.key_dim;
    let dv = req.value_dim;
    let heads = req.num_heads;
    let smem_bytes = plan.smem_bytes;

    let spec_key = format!(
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
        spec.target_sm,
    );
    let kernel_name = crate::codegen::ir::kernel_symbol(
        &format!("rime_rec_bwd_{}", spec.io_dtype.tag()),
        &spec_key,
    );

    let io_mask = dtype_bit(io_to_buffer_dtype(spec.io_dtype));
    let f32_mask = dtype_bit(BufferDType::F32);
    let d_any = DimConstraint::AnyPos;
    let eq_bh = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let eq_t = DimConstraint::EqArgDim { arg: 0, dim: 1 };
    let eq_dk = DimConstraint::EqArgDim { arg: 0, dim: 2 };
    let eq_dv = DimConstraint::EqArgDim { arg: 2, dim: 2 };
    let state_elems = dk * dv;
    let fix_state = DimConstraint::Fixed(state_elems.into());

    let mut abi = KernelAbiBuilder::default();
    abi.arg("p_q", io_mask, &[DimConstraint::MultipleOf(heads), d_any, DimConstraint::Fixed(dk.into())], None);
    abi.arg("p_k", io_mask, &[eq_bh, eq_t, eq_dk], Some(0));
    abi.arg("p_v", io_mask, &[eq_bh, eq_t, DimConstraint::Fixed(dv.into())], Some(0));
    abi.arg("p_do", io_mask, &[eq_bh, eq_t, eq_dv], Some(0));
    abi.arg("p_h_states", f32_mask, &[eq_bh, eq_t, fix_state], None);

    let dh_final_arg_idx = req
        .has_state_out
        .then(|| abi.arg("p_dh_final", f32_mask, &[eq_bh, fix_state], None));
    match req.decay {
        DecayKind::None => {}
        DecayKind::PerHead => { abi.arg("p_g", f32_mask, &[eq_bh, eq_t], None); }
        DecayKind::PerKeyDim => { abi.arg("p_g", f32_mask, &[eq_bh, eq_t, eq_dk], None); }
    }
    if req.delta_rule {
        abi.arg("p_beta", f32_mask, &[eq_bh, eq_t], None);
    }
    if req.has_skip {
        abi.arg("p_skip", f32_mask, &[DimConstraint::Fixed(heads.into())], None);
    }

    abi.ret("p_dq", io_mask, &[eq_bh, eq_t, eq_dk], Some(0));
    abi.ret("p_dk", io_mask, &[eq_bh, eq_t, eq_dk], Some(0));
    abi.ret("p_dv", io_mask, &[eq_bh, eq_t, eq_dv], Some(0));
    abi.ret("p_dh", f32_mask, &[eq_bh, fix_state], None);
    match req.decay {
        DecayKind::None => {}
        DecayKind::PerHead => { abi.ret("p_dg", f32_mask, &[eq_bh, eq_t], None); }
        DecayKind::PerKeyDim => { abi.ret("p_dg", f32_mask, &[eq_bh, eq_t, eq_dk], None); }
    }
    if req.delta_rule {
        abi.ret("p_dbeta", f32_mask, &[eq_bh, eq_t], None);
    }
    if req.has_skip {
        abi.ret("p_dskip", f32_mask, &[eq_bh], None);
    }

    abi.push_scalar_u32("p_bh", ScalarParamRule::EqArgDim { arg: 0, dim: 0 });
    abi.push_scalar_u32("p_seq", ScalarParamRule::EqArgDim { arg: 0, dim: 1 });
    if let Some(arg_index) = dh_final_arg_idx {
        abi.alias(arg_index, 3, false);
    }
    abi.finish_scalar(
        (spec.target_sm, spec.io_dtype.to_mma_dtype(), threads, smem_bytes, req.uses_pdl),
        [GridDimRule::EqArgDim { arg: 0, dim: 0 }, GridDimRule::Fixed(1), GridDimRule::Fixed(1)],
        kernel_name,
        Some(plan),
        facts,
    )
}

/// Emits a 4-wide `f32` shared-memory load when `base_off` is 16-byte aligned (since
/// `smem_rbwd` is `.align 128` and 4-wide cursors step by 16 bytes), falling back to 4 scalar
/// immediate-offset loads otherwise (e.g. odd `key_dim` before `do_off`/`v_off`/`u_off`).
fn emit_smem_load_v4_f32(body: &mut Vec<Line>, saddr: &str, base_off: u32, regs: [&str; 4]) {
    let width = if base_off.is_multiple_of(16) { 4 } else { 1 };
    for (at, packet) in regs.chunks(width).enumerate() {
        let addr = (saddr, base_off + (at * width * 4) as u32);
        body.emit(Line::instruction(Typed::read(ins::Space::Shared, PtxTy::F32, addr, packet)));
    }
}

/// Shared key-axis (`0..dk`) column-dot loop for backward Pass 0 (`L_P0I`: `k^T (d * H)`) and
/// Pass 2 (`L_DVI`: `k^T dH`, plus linear decay store) using hoisted running cursors and 4×
/// unrolled coalesced loads when `dk % 4 == 0` and 3-row displacement fits in signed `i32`.
#[allow(clippy::too_many_arguments)]
fn emit_bwd_col_dot_loop(
    body: &mut Vec<Line>,
    label: &str,
    base_ptr: &str,
    val_prefix: &str,
    acc: &str,
    dk: u32,
    dv: u32,
    decay: DecayKind,
    layout: StepSmemLayout,
    apply_decay_to_load: bool,
    write_decayed: bool,
) {
    let row_bytes = u64::from(dv) * 4;
    let need_g_smem = matches!(decay, DecayKind::PerKeyDim) && (apply_decay_to_load || write_decayed);
    let unroll4 = dk.is_multiple_of(4) && i32::try_from(row_bytes * 3).is_ok();
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_j"), imm(4)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(base_ptr), vreg_op("%rd_off")]));
    body.emit(Line::scalar(Alu::MovU32, "%r_saddr", [vreg_op("%r_smem_base")]));
    body.emit(Line::scalar(Alu::MovF32, acc, [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    body.emit(Line::scalar(Alu::MovU32, "%r_i", [imm(0)]));
    body.emit(Line::Label(label.to_string()));
    body.emit(Line::instruction(Typed::NoUnroll));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_idone", [vreg_op("%r_i"), imm(dk as u64)]));
    body.emit(Line::guarded("%p_idone", false, Typed::Bra { target: format!("{label}E") }));
    if unroll4 {
        for lane in 0..4u32 {
            let addr = displaced("%rd_ptr", (row_bytes * u64::from(lane)) as i32);
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec![format!("{val_prefix}{lane}").into()], addr }));
        }
        emit_smem_load_v4_f32(body, "%r_saddr", layout.k_off, ["%f_vv0", "%f_vv1", "%f_vv2", "%f_vv3"]);
        if need_g_smem {
            emit_smem_load_v4_f32(body, "%r_saddr", layout.g_off, ["%f_dov0", "%f_dov1", "%f_dov2", "%f_dov3"]);
        }
        for lane in 0..4u32 {
            let v = format!("{val_prefix}{lane}");
            let k = format!("%f_vv{lane}");
            let dec = if matches!(decay, DecayKind::PerKeyDim) {
                format!("%f_dov{lane}")
            } else {
                "%f_g_head".to_owned()
            };
            if apply_decay_to_load {
                if !matches!(decay, DecayKind::None) {
                    body.emit(Line::scalar(Alu::MulF32, &v, [vreg_op(&v), vreg_op(&dec)]));
                }
                body.emit(Line::scalar(Alu::FmaF32, &acc, [vreg_op(&k), vreg_op(&v), vreg_op(&acc)]));
            } else {
                body.emit(Line::scalar(Alu::FmaF32, &acc, [vreg_op(&k), vreg_op(&v), vreg_op(&acc)]));
                if write_decayed {
                    body.emit(Line::scalar(Alu::MulF32, &v, [vreg_op(&v), vreg_op(&dec)]));
                    if dv > 1 {
                        let addr = displaced("%rd_ptr", (row_bytes * u64::from(lane)) as i32);
                        body.emit(Line::instruction(Typed::write(ins::Space::Global, PtxTy::F32, addr, &[v])));
                    }
                }
            }
        }
        if write_decayed && dv == 1 {
            let r = [
                format!("{val_prefix}0"),
                format!("{val_prefix}1"),
                format!("{val_prefix}2"),
                format!("{val_prefix}3"),
            ];
            emit_guarded_v4_f32(
                body,
                true,
                "%rd_ptr",
                [&r[0], &r[1], &r[2], &r[3]],
                &format!("{label}_ST"),
            );
        }
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ptr"), imm(row_bytes * 4)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_saddr"), imm(16)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_i", [vreg_op("%r_i"), imm(4)]));
    } else {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec![val_prefix.into()], addr: ins::Addr::from("%rd_ptr") }));
        body.emit(Line::instruction(Typed::read(ins::Space::Shared, PtxTy::F32, displaced("%r_saddr", layout.k_off as i32), &["%f_kv"])));
        if need_g_smem {
            body.emit(Line::instruction(Typed::read(ins::Space::Shared, PtxTy::F32, displaced("%r_saddr", layout.g_off as i32), &["%f_dec"])));
        }
        let dec = if matches!(decay, DecayKind::PerKeyDim) { "%f_dec" } else { "%f_g_head" };
        if apply_decay_to_load {
            if !matches!(decay, DecayKind::None) {
                body.emit(Line::scalar(Alu::MulF32, &val_prefix, [vreg_op(&val_prefix), vreg_op(&dec)]));
            }
            body.emit(Line::scalar(Alu::FmaF32, acc, [vreg_op("%f_kv"), vreg_op(val_prefix), vreg_op(acc)]));
        } else {
            body.emit(Line::scalar(Alu::FmaF32, acc, [vreg_op("%f_kv"), vreg_op(val_prefix), vreg_op(acc)]));
            if write_decayed {
                body.emit(Line::scalar(Alu::MulF32, &val_prefix, [vreg_op(&val_prefix), vreg_op(&dec)]));
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op(val_prefix)], addr: ins::Addr::from("%rd_ptr") }));
            }
        }
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ptr"), imm(row_bytes)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_saddr"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_i", [vreg_op("%r_i"), imm(1)]));
    }
    body.emit(Line::instruction(Typed::Bra { target: label.to_string() }));
    body.emit(Line::Label(format!("{label}E")));
}

/// Shared value-axis (`0..dv`) row sweep for backward Pass 1 (`L_RJ`) and Pass 3 (`L_P3J`) using
/// hoisted running global/SMEM cursors and CTA-uniform `%p_v4` branching for branch-free
/// `ld.global.v4.f32` / `st.global.v4.f32` + `ld.shared.v4.f32` inner loops.
fn emit_bwd_row_sweep(
    body: &mut Vec<Line>,
    label: &str,
    dv: u32,
    smem_a_off: u32,
    smem_b_off: u32,
    mut emit_lane: impl FnMut(&mut Vec<Line>, &str),
) {
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_i"), imm((dv * 4) as u64)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_hcur", [vreg_op("%rd_hrow"), vreg_op("%rd_off")]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_dhcur", [vreg_op("%rd_dh_h"), vreg_op("%rd_off")]));
    body.emit(Line::scalar(Alu::MovU32, "%r_saddr", [vreg_op("%r_smem_base")]));
    body.emit(Line::scalar(Alu::MovU32, "%r_j", [imm(0)]));
    if dv.is_multiple_of(4) {
        body.emit(Line::guarded("%p_v4", true, Typed::Bra { target: format!("{label}_SC") }));
        for aligned in [true, false] {
            let loop_lbl = if aligned { format!("{label}_V4") } else { format!("{label}_SC") };
            body.emit(Line::Label(loop_lbl.to_string()));
            body.emit(Line::instruction(Typed::NoUnroll));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_jdone", [vreg_op("%r_j"), imm(dv as u64)]));
            body.emit(Line::guarded("%p_jdone", false, Typed::Bra { target: format!("{label}E") }));
            emit_smem_load_v4_f32(body, "%r_saddr", smem_a_off, ["%f_dov0", "%f_dov1", "%f_dov2", "%f_dov3"]);
            emit_smem_load_v4_f32(body, "%r_saddr", smem_b_off, ["%f_vv0", "%f_vv1", "%f_vv2", "%f_vv3"]);
            if aligned {
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_h0".into(), "%f_h1".into(), "%f_h2".into(), "%f_h3".into()], addr: ins::Addr::from("%rd_hcur") }));
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_dh0".into(), "%f_dh1".into(), "%f_dh2".into(), "%f_dh3".into()], addr: ins::Addr::from("%rd_dhcur") }));
            } else {
                for lane in 0..4i32 {
                    body.emit(Line::instruction(Typed::read(ins::Space::Global, PtxTy::F32, displaced("%rd_hcur", lane * 4), &[format!("%f_h{lane}")])));
                }
                for lane in 0..4i32 {
                    body.emit(Line::instruction(Typed::read(ins::Space::Global, PtxTy::F32, displaced("%rd_dhcur", lane * 4), &[format!("%f_dh{lane}")])));
                }
            }
            for lane in ["0", "1", "2", "3"] {
                emit_lane(body, lane);
            }
            if aligned {
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op("%f_dh0"), vreg_op("%f_dh1"), vreg_op("%f_dh2"), vreg_op("%f_dh3")], addr: ins::Addr::from("%rd_dhcur") }));
            } else {
                for lane in 0..4i32 {
                    body.emit(Line::instruction(Typed::write(ins::Space::Global, PtxTy::F32, displaced("%rd_dhcur", lane * 4), &[format!("%f_dh{lane}")])));
                }
            }
            body.emit(Line::scalar(Alu::AddU64, "%rd_hcur", [vreg_op("%rd_hcur"), imm(16)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_dhcur", [vreg_op("%rd_dhcur"), imm(16)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_saddr"), imm(16)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_j", [vreg_op("%r_j"), imm(4)]));
            body.emit(Line::instruction(Typed::Bra { target: loop_lbl.to_string() }));
        }
    } else {
        body.emit(Line::Label(label.to_string()));
        body.emit(Line::instruction(Typed::NoUnroll));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_jdone", [vreg_op("%r_j"), imm(dv as u64)]));
        body.emit(Line::guarded("%p_jdone", false, Typed::Bra { target: format!("{label}E") }));
        body.emit(Line::instruction(Typed::read(ins::Space::Shared, PtxTy::F32, displaced("%r_saddr", smem_a_off as i32), &["%f_dov"])));
        body.emit(Line::instruction(Typed::read(ins::Space::Shared, PtxTy::F32, displaced("%r_saddr", smem_b_off as i32), &["%f_vv"])));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_h".into()], addr: ins::Addr::from("%rd_hcur") }));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_dh".into()], addr: ins::Addr::from("%rd_dhcur") }));
        emit_lane(body, "");
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op("%f_dh")], addr: ins::Addr::from("%rd_dhcur") }));
        body.emit(Line::scalar(Alu::AddU64, "%rd_hcur", [vreg_op("%rd_hcur"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_dhcur", [vreg_op("%rd_dhcur"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_saddr"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_j", [vreg_op("%r_j"), imm(1)]));
        body.emit(Line::instruction(Typed::Bra { target: label.to_string() }));
    }
    body.emit(Line::Label(format!("{label}E")));
}

fn emit_bwd_store_dk_dg(body: &mut Vec<Line>, io_dtype: ReductionIoDType, decay: DecayKind) {
    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_dkrow"), vreg_op("%rd_off")]));
    emit_scalar_store_from_f32(body, "%rd_ptr", "%f_dk", io_dtype);
    if matches!(decay, DecayKind::PerKeyDim) {
        body.emit(Line::scalar(Alu::MulF32, "%f_dgi", [vreg_op("%f_dgi"), ins::Operand::Imm(ins::Imm::F32(0x3f317218))])); // * ln(2)
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_i"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_dgrow"), vreg_op("%rd_off")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op("%f_dgi")], addr: ins::Addr::from("%rd_ptr") }));
    } else if matches!(decay, DecayKind::PerHead) {
        body.emit(Line::scalar(Alu::AddF32, "%f_dg_acc", [vreg_op("%f_dg_acc"), vreg_op("%f_dgi")]));
    }
}

fn emit_bwd_per_head_dg_reduce(body: &mut Vec<Line>, warps: u32, tag: &str, skip_lbl: &str) {
    emit_block_reduce_f32(body, "%f_dg_acc", "%f_tmp", ReduceOp::Sum, warps, 0, tag);
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_t0", [vreg_op("%r_tid"), imm(0)]));
    body.emit(Line::guarded("%p_t0", true, Typed::Bra { target: skip_lbl.to_string() }));
    body.emit(Line::scalar(Alu::MulF32, "%f_tmp", [vreg_op("%f_tmp"), ins::Operand::Imm(ins::Imm::F32(0x3f317218))]));
    body.emit(Line::scalar(Alu::ShlB64, "%rd_off", [vreg_op("%rd_bht"), imm(2)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_dg"), vreg_op("%rd_off")]));
    body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op("%f_tmp")], addr: ins::Addr::from("%rd_ptr") }));
    body.emit(Line::Label(skip_lbl.to_string()));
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
    let bwd_layout = derive_step_smem_layout(true, req.decay, req.delta_rule, dk, dv)?;
    let StepSmemLayout { q_off, k_off, g_off, do_off, v_off, u_off, .. } = bwd_layout;
    let ex2 = Alu::ex2(req.accurate);
    let state_elems = dk * dv;
    let vec4_bwd = dv.is_multiple_of(4);
    let vec4_state = state_elems.is_multiple_of(4);

    let mut body = Vec::<Line>::with_capacity(416);
    if req.uses_pdl {
        body.emit(Line::instruction(Typed::DependencyWait));
    }
    emit_load_global_ptrs(
        &mut body,
        &[
            ("%rd_q", "p_q"), ("%rd_k", "p_k"), ("%rd_v", "p_v"), ("%rd_do", "p_do"),
            ("%rd_hs", "p_h_states"), ("%rd_dq", "p_dq"), ("%rd_dk", "p_dk"),
            ("%rd_dv", "p_dv"), ("%rd_dh", "p_dh"),
        ],
    );
    for (flag, pairs) in [
        (req.has_state_out, &[("%rd_dhf", "p_dh_final")][..]),
        (!matches!(req.decay, DecayKind::None), &[("%rd_g", "p_g"), ("%rd_dg", "p_dg")]),
        (req.delta_rule, &[("%rd_beta", "p_beta"), ("%rd_dbeta", "p_dbeta")]),
        (req.has_skip, &[("%rd_skip", "p_skip"), ("%rd_dskip", "p_dskip")]),
    ] {
        if flag {
            emit_load_global_ptrs(&mut body, pairs);
        }
    }
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_BH".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_bh".into()), offset: 0 } }));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_T".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_seq".into()), offset: 0 } }));

    body.emit(Line::scalar(Alu::MovU32, "%r_tid", [ins::Operand::Special(ins::SpecialReg::Tid(ins::Axis::X))]));
    body.emit(Line::scalar(Alu::AndB32, "%r_lane", [vreg_op("%r_tid"), imm(31)]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_warp", [vreg_op("%r_tid"), imm(5)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_bh", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::X))]));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_oob", [vreg_op("%r_bh"), vreg_op("%r_BH")]));
    body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: "L_EXIT".into() }));

    body.emit(Line::scalar(Alu::MovF32, "%f_skip", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    body.emit(Line::scalar(Alu::MovF32, "%f_dskip_acc", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    if req.has_skip {
        body.emit(Line::scalar(Alu::RemU32, "%r_h", [vreg_op("%r_bh"), imm(heads as u64)]));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_h"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_skip"), vreg_op("%rd_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_skip".into()], addr: ins::Addr::from("%rd_ptr") }));
    }

    body.emit(Line::scalar(Alu::MovU64, "%rd_smem", [ins::Operand::Symbol("smem_rbwd".into())]));
    body.emit(Line::scalar(Alu::CvtU32U64, "%r_smem_base", [vreg_op("%rd_smem")]));
    // When `dv % 4 == 0`, every row (`dv * 4`) and state (`dk * dv * 4`) stride is a multiple of
    // 16 bytes, so checking `(p_h_states | p_dh) & 15 == 0` once per CTA proves 16B alignment for
    // every `v4.f32` global load/store across Pass 1 and Pass 3.
    if vec4_bwd {
        body.emit(Line::scalar(Alu::OrB64, "%rd_off", [vreg_op("%rd_hs"), vreg_op("%rd_dh")]));
        body.emit(Line::scalar(Alu::CvtU32U64, "%r_al", [vreg_op("%rd_off")]));
        body.emit(Line::scalar(Alu::AndB32, "%r_al", [vreg_op("%r_al"), imm(15)]));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_v4", [vreg_op("%r_al"), imm(0)]));
    }

    // Initialize running adjoint state `dH[bh, 0..dk*dv]` from `p_dh_final` (or 0.0).
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_bh"), imm((state_elems * 4) as u64)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_dh_h", [vreg_op("%rd_dh"), vreg_op("%rd_off")]));
    if req.has_state_out {
        body.emit(Line::scalar(Alu::AddU64, "%rd_dhf_h", [vreg_op("%rd_dhf"), vreg_op("%rd_off")]));
    }
    if vec4_state {
        if req.has_state_out {
            body.emit(Line::scalar(Alu::OrB64, "%rd_off", [vreg_op("%rd_dh"), vreg_op("%rd_dhf")]));
        } else {
            body.emit(Line::scalar(Alu::MovU64, "%rd_off", [vreg_op("%rd_dh")]));
        }
        body.emit(Line::scalar(Alu::CvtU32U64, "%r_al", [vreg_op("%rd_off")]));
        body.emit(Line::scalar(Alu::AndB32, "%r_al", [vreg_op("%r_al"), imm(15)]));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_al", [vreg_op("%r_al"), imm(0)]));
        body.emit(Line::guarded("%p_al", true, Typed::Bra { target: "L_ZDH_SC".into() }));
        body.emit(Line::scalar(Alu::ShlB32, "%r_i", [vreg_op("%r_tid"), imm(2)]));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_i"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_dhcur", [vreg_op("%rd_dh_h"), vreg_op("%rd_off")]));
        if req.has_state_out {
            body.emit(Line::scalar(Alu::AddU64, "%rd_hcur", [vreg_op("%rd_dhf_h"), vreg_op("%rd_off")]));
        } else {
            body.emit(Line::scalar(Alu::MovF32, "%f_dh0", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        }
        body.emit(Line::Label("L_ZDH_V4".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_done", [vreg_op("%r_i"), imm(state_elems as u64)]));
        body.emit(Line::guarded("%p_done", false, Typed::Bra { target: "L_ZDHE".into() }));
        if req.has_state_out {
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_dh0".into(), "%f_dh1".into(), "%f_dh2".into(), "%f_dh3".into()], addr: ins::Addr::from("%rd_hcur") }));
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op("%f_dh0"), vreg_op("%f_dh1"), vreg_op("%f_dh2"), vreg_op("%f_dh3")], addr: ins::Addr::from("%rd_dhcur") }));
            body.emit(Line::scalar(Alu::AddU64, "%rd_hcur", [vreg_op("%rd_hcur"), imm(u64::from(threads) * 16)]));
        } else {
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op("%f_dh0"), vreg_op("%f_dh0"), vreg_op("%f_dh0"), vreg_op("%f_dh0")], addr: ins::Addr::from("%rd_dhcur") }));
        }
        body.emit(Line::scalar(Alu::AddU64, "%rd_dhcur", [vreg_op("%rd_dhcur"), imm(u64::from(threads) * 16)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_i", [vreg_op("%r_i"), imm((threads * 4) as u64)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_ZDH_V4".into() }));
        body.emit(Line::Label("L_ZDH_SC".into()));
    }
    body.emit(Line::scalar(Alu::MovU32, "%r_i", [vreg_op("%r_tid")]));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_i"), imm(4)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_dhcur", [vreg_op("%rd_dh_h"), vreg_op("%rd_off")]));
    if req.has_state_out {
        body.emit(Line::scalar(Alu::AddU64, "%rd_hcur", [vreg_op("%rd_dhf_h"), vreg_op("%rd_off")]));
    }
    body.emit(Line::Label("L_ZDH".into()));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_done", [vreg_op("%r_i"), imm(state_elems as u64)]));
    body.emit(Line::guarded("%p_done", false, Typed::Bra { target: "L_ZDHE".into() }));
    if req.has_state_out {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_dh".into()], addr: ins::Addr::from("%rd_hcur") }));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op("%f_dh")], addr: ins::Addr::from("%rd_dhcur") }));
        body.emit(Line::scalar(Alu::AddU64, "%rd_hcur", [vreg_op("%rd_hcur"), imm(u64::from(threads) * 4)]));
    } else {
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![ins::Operand::Imm(ins::Imm::F32(0x00000000))], addr: ins::Addr::from("%rd_dhcur") }));
    }
    body.emit(Line::scalar(Alu::AddU64, "%rd_dhcur", [vreg_op("%rd_dhcur"), imm(u64::from(threads) * 4)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_i", [vreg_op("%r_i"), imm(threads as u64)]));
    body.emit(Line::instruction(Typed::Bra { target: "L_ZDH".into() }));
    body.emit(Line::Label("L_ZDHE".into()));
    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));

    // Reverse time loop `t = T - 1` down to `0`.
    body.emit(Line::scalar(Alu::MovU32, "%r_rem", [vreg_op("%r_T")]));
    body.emit(Line::Label("L_REV".into()));
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_done", [vreg_op("%r_rem"), imm(0)]));
    body.emit(Line::guarded("%p_done", false, Typed::Bra { target: "L_REV_END".into() }));
    body.emit(Line::scalar(Alu::SubU32, "%r_t", [vreg_op("%r_rem"), imm(1)]));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_bht", [vreg_op("%r_bh"), vreg_op("%r_T")]));
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_off", [vreg_op("%r_t")]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_bht", [vreg_op("%rd_bht"), vreg_op("%rd_off")]));

    body.emit(Line::scalar(Alu::MulLoU64, "%rd_off", [vreg_op("%rd_bht"), imm(u64::from(dk) * u64::from(elem_bytes))]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_qrow", [vreg_op("%rd_q"), vreg_op("%rd_off")]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_krow", [vreg_op("%rd_k"), vreg_op("%rd_off")]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_dqrow", [vreg_op("%rd_dq"), vreg_op("%rd_off")]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_dkrow", [vreg_op("%rd_dk"), vreg_op("%rd_off")]));
    body.emit(Line::scalar(Alu::MulLoU64, "%rd_off", [vreg_op("%rd_bht"), imm(u64::from(dv) * u64::from(elem_bytes))]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_vrow", [vreg_op("%rd_v"), vreg_op("%rd_off")]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_dorow", [vreg_op("%rd_do"), vreg_op("%rd_off")]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_dvrow", [vreg_op("%rd_dv"), vreg_op("%rd_off")]));
    body.emit(Line::scalar(Alu::MulLoU64, "%rd_off", [vreg_op("%rd_bht"), imm(u64::from(state_elems) * 4)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_hrow", [vreg_op("%rd_hs"), vreg_op("%rd_off")]));

    body.emit(Line::scalar(Alu::MovF32, "%f_g_head", [ins::Operand::Imm(ins::Imm::F32(0x3f800000))]));
    if matches!(req.decay, DecayKind::PerHead) {
        body.emit(Line::scalar(Alu::ShlB64, "%rd_off", [vreg_op("%rd_bht"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_g"), vreg_op("%rd_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_tmp".into()], addr: ins::Addr::from("%rd_ptr") }));
        body.emit(Line::scalar(ex2, "%f_g_head", [vreg_op("%f_tmp")]));
    }
    if matches!(req.decay, DecayKind::PerKeyDim) {
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_grow", [vreg_op("%rd_bht"), imm(u64::from(dk) * 4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_dgrow", [vreg_op("%rd_dg"), vreg_op("%rd_grow")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_grow", [vreg_op("%rd_g"), vreg_op("%rd_grow")]));
    }
    body.emit(Line::scalar(Alu::MovF32, "%f_beta", [ins::Operand::Imm(ins::Imm::F32(0x3f800000))]));
    if req.delta_rule {
        body.emit(Line::scalar(Alu::ShlB64, "%rd_off", [vreg_op("%rd_bht"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_beta"), vreg_op("%rd_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_beta".into()], addr: ins::Addr::from("%rd_ptr") }));
    }

    // Stage `q[t]`, `k[t]`, `exp2(g[t])`, `dO[t]`, `v[t]` into SMEM (+ accumulate `d_skip += dO * v`).
    emit_stage_qkg_smem(&mut body, "L_SQK", "%r_tid", dk, threads, spec.io_dtype, req.decay, bwd_layout, ex2);

    emit_strided_u32_loop(&mut body, ("%r_j", "%r_tid", dv, threads), ("L_SDO", "L_SDOE", "%p_done"), |body| {
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_j"), imm(elem_bytes as u64)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_dorow"), vreg_op("%rd_off")]));
        emit_scalar_load_to_f32(body, "%f_dov", "%rd_ptr", spec.io_dtype);
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_vrow"), vreg_op("%rd_off")]));
        emit_scalar_load_to_f32(body, "%f_vv", "%rd_ptr", spec.io_dtype);
        if req.has_skip {
            body.emit(Line::scalar(Alu::FmaF32, "%f_dskip_acc", [vreg_op("%f_dov"), vreg_op("%f_vv"), vreg_op("%f_dskip_acc")]));
        }
        body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_j"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_smem_base"), vreg_op("%r_soff")]));
        body.emit(Line::instruction(Typed::write(ins::Space::Shared, PtxTy::F32, displaced("%r_saddr", do_off as i32), &["%f_dov"])));
        body.emit(Line::instruction(Typed::write(ins::Space::Shared, PtxTy::F32, displaced("%r_saddr", v_off as i32), &["%f_vv"])));
    });
    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));

    if req.delta_rule {
        emit_strided_u32_loop(&mut body, ("%r_j", "%r_tid", dv, threads), ("L_P0", "L_P0E", "%p_done"), |body| {
            emit_bwd_col_dot_loop(
                body, "L_P0I", "%rd_hrow", "%f_h", "%f_vhat", dk, dv, req.decay, bwd_layout, true, false,
            );
            body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_j"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_smem_base"), vreg_op("%r_soff")]));
            body.emit(Line::instruction(Typed::read(ins::Space::Shared, PtxTy::F32, displaced("%r_saddr", v_off as i32), &["%f_vv"])));
            body.emit(Line::scalar(Alu::SubF32, "%f_vv", [vreg_op("%f_vv"), vreg_op("%f_vhat")]));
            body.emit(Line::instruction(Typed::write(ins::Space::Shared, PtxTy::F32, displaced("%r_saddr", v_off as i32), &["%f_vv"])));
            body.emit(Line::scalar(Alu::MulF32, "%f_tmp", [vreg_op("%f_vv"), vreg_op("%f_beta")]));
            body.emit(Line::instruction(Typed::write(ins::Space::Shared, PtxTy::F32, displaced("%r_saddr", u_off as i32), &["%f_tmp"])));
        });
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
    }

    let load_row_decay = |body: &mut Vec<Line>| match req.decay {
        DecayKind::PerKeyDim => body.emit(Line::instruction(Typed::read(ins::Space::Shared, PtxTy::F32, displaced("%r_saddr", g_off as i32), &["%f_dec"]))),
        DecayKind::PerHead => body.emit(Line::scalar(Alu::MovF32, "%f_dec", [vreg_op("%f_g_head")])),
        DecayKind::None => body.emit(Line::scalar(Alu::MovF32, "%f_dec", [ins::Operand::Imm(ins::Imm::F32(0x3f800000))])),
    };

    // Pass 1: update `dH_t` and compute `dQ` (plus `dK` & `dG` for linear).
    body.emit(Line::scalar(Alu::MovF32, "%f_dg_acc", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    let u_or_v_off = if req.delta_rule { u_off } else { v_off };
    emit_strided_u32_loop(&mut body, ("%r_i", "%r_tid", dk, threads), ("L_RI", "L_RIE", "%p_done"), |body| {
        body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_i"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_smem_base"), vreg_op("%r_soff")]));
        body.emit(Line::instruction(Typed::read(ins::Space::Shared, PtxTy::F32, displaced("%r_saddr", q_off as i32), &["%f_qv"])));
        body.emit(Line::instruction(Typed::read(ins::Space::Shared, PtxTy::F32, displaced("%r_saddr", k_off as i32), &["%f_kv"])));
        load_row_decay(body);
        body.emit(Line::scalar(Alu::MovF32, "%f_dq", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        body.emit(Line::scalar(Alu::MovF32, "%f_dk", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        body.emit(Line::scalar(Alu::MovF32, "%f_dgi", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        emit_bwd_row_sweep(body, "L_RJ", dv, do_off, u_or_v_off, |body, s| {
            body.emit(Line::scalar(Alu::MulF32, &format!("%f_h{s}"), [vreg_op(&format!("%f_h{s}")), vreg_op("%f_dec")]));
            body.emit(Line::scalar(Alu::FmaF32, "%f_tmp", [vreg_op("%f_kv"), vreg_op(&format!("%f_vv{s}")), vreg_op(&format!("%f_h{s}"))]));
            body.emit(Line::scalar(Alu::FmaF32, "%f_dq", [vreg_op("%f_tmp"), vreg_op(&format!("%f_dov{s}")), vreg_op("%f_dq")]));
            body.emit(Line::scalar(Alu::FmaF32, &format!("%f_dh{s}"), [vreg_op("%f_qv"), vreg_op(&format!("%f_dov{s}")), vreg_op(&format!("%f_dh{s}"))]));
            if !req.delta_rule {
                body.emit(Line::scalar(Alu::FmaF32, "%f_dk", [vreg_op(&format!("%f_dh{s}")), vreg_op(&format!("%f_vv{s}")), vreg_op("%f_dk")]));
                if !matches!(req.decay, DecayKind::None) {
                    body.emit(Line::scalar(Alu::FmaF32, "%f_dgi", [vreg_op(&format!("%f_h{s}")), vreg_op(&format!("%f_dh{s}")), vreg_op("%f_dgi")]));
                }
            }
        });
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_i"), imm(elem_bytes as u64)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_dqrow"), vreg_op("%rd_off")]));
        emit_scalar_store_from_f32(body, "%rd_ptr", "%f_dq", spec.io_dtype);
        if !req.delta_rule {
            emit_bwd_store_dk_dg(body, spec.io_dtype, req.decay);
        }
    });
    if !req.delta_rule && matches!(req.decay, DecayKind::PerHead) {
        emit_bwd_per_head_dg_reduce(&mut body, warps, "rb_dgl", "L_SKIP_DGL");
    }
    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));

    // Pass 2: compute `d_u[j]` -> `dV[j] (+ skip * dO[j])`, `d_beta` (delta), or decay `dH` (linear).
    body.emit(Line::scalar(Alu::MovF32, "%f_db_acc", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    let dvi_writes = !req.delta_rule && !matches!(req.decay, DecayKind::None);
    emit_strided_u32_loop(&mut body, ("%r_j", "%r_tid", dv, threads), ("L_DV", "L_DVE", "%p_done"), |body| {
        emit_bwd_col_dot_loop(
            body, "L_DVI", "%rd_dh_h", "%f_dh", "%f_dv", dk, dv, req.decay, bwd_layout, false, dvi_writes,
        );
        if req.delta_rule || req.has_skip {
            body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_j"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_smem_base"), vreg_op("%r_soff")]));
        }
        if req.delta_rule {
            body.emit(Line::instruction(Typed::read(ins::Space::Shared, PtxTy::F32, displaced("%r_saddr", v_off as i32), &["%f_vv"])));
            body.emit(Line::scalar(Alu::FmaF32, "%f_db_acc", [vreg_op("%f_vv"), vreg_op("%f_dv"), vreg_op("%f_db_acc")]));
            body.emit(Line::scalar(Alu::MulF32, "%f_dv", [vreg_op("%f_dv"), vreg_op("%f_beta")]));
            body.emit(Line::instruction(Typed::write(ins::Space::Shared, PtxTy::F32, displaced("%r_saddr", v_off as i32), &["%f_dv"])));
        }
        if req.has_skip {
            body.emit(Line::instruction(Typed::read(ins::Space::Shared, PtxTy::F32, displaced("%r_saddr", do_off as i32), &["%f_dov"])));
            body.emit(Line::scalar(Alu::FmaF32, "%f_dv", [vreg_op("%f_skip"), vreg_op("%f_dov"), vreg_op("%f_dv")]));
        }
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_j"), imm(elem_bytes as u64)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_dvrow"), vreg_op("%rd_off")]));
        emit_scalar_store_from_f32(body, "%rd_ptr", "%f_dv", spec.io_dtype);
    });

    if req.delta_rule {
        emit_block_reduce_f32(&mut body, "%f_db_acc", "%f_tmp", ReduceOp::Sum, warps, 0, "rb_db");
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_t0", [vreg_op("%r_tid"), imm(0)]));
        body.emit(Line::guarded("%p_t0", true, Typed::Bra { target: "L_SKIP_DB".into() }));
        body.emit(Line::scalar(Alu::ShlB64, "%rd_off", [vreg_op("%rd_bht"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_dbeta"), vreg_op("%rd_off")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op("%f_tmp")], addr: ins::Addr::from("%rd_ptr") }));
        body.emit(Line::Label("L_SKIP_DB".into()));
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));

        // Pass 3 (delta-rule): `dK`, `dH_dec`, `dG`, `dH_next`.
        body.emit(Line::scalar(Alu::MovF32, "%f_dg_acc", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        emit_strided_u32_loop(&mut body, ("%r_i", "%r_tid", dk, threads), ("L_P3I", "L_P3IE", "%p_done"), |body| {
            body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_i"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_smem_base"), vreg_op("%r_soff")]));
            body.emit(Line::instruction(Typed::read(ins::Space::Shared, PtxTy::F32, displaced("%r_saddr", k_off as i32), &["%f_kv"])));
            load_row_decay(body);
            body.emit(Line::scalar(Alu::MovF32, "%f_dk", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            body.emit(Line::scalar(Alu::MovF32, "%f_dgi", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            emit_bwd_row_sweep(body, "L_P3J", dv, v_off, u_off, |body, s| {
                body.emit(Line::scalar(Alu::MulF32, &format!("%f_h{s}"), [vreg_op(&format!("%f_h{s}")), vreg_op("%f_dec")]));
                body.emit(Line::scalar(Alu::FmaF32, "%f_dk", [vreg_op(&format!("%f_dh{s}")), vreg_op(&format!("%f_vv{s}")), vreg_op("%f_dk")]));
                body.emit(Line::scalar(Alu::NegF32, "%f_tmp", [vreg_op(&format!("%f_dov{s}"))]));
                body.emit(Line::scalar(Alu::FmaF32, "%f_dk", [vreg_op(&format!("%f_h{s}")), vreg_op("%f_tmp"), vreg_op("%f_dk")]));
                body.emit(Line::scalar(Alu::FmaF32, &format!("%f_dh{s}"), [vreg_op("%f_kv"), vreg_op("%f_tmp"), vreg_op(&format!("%f_dh{s}"))]));
                if !matches!(req.decay, DecayKind::None) {
                    body.emit(Line::scalar(Alu::FmaF32, "%f_dgi", [vreg_op(&format!("%f_h{s}")), vreg_op(&format!("%f_dh{s}")), vreg_op("%f_dgi")]));
                }
                body.emit(Line::scalar(Alu::MulF32, &format!("%f_dh{s}"), [vreg_op(&format!("%f_dh{s}")), vreg_op("%f_dec")]));
            });
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_i"), imm(elem_bytes as u64)]));
            emit_bwd_store_dk_dg(body, spec.io_dtype, req.decay);
        });
        if matches!(req.decay, DecayKind::PerHead) {
            emit_bwd_per_head_dg_reduce(&mut body, warps, "rb_dgd", "L_SKIP_DGD");
        }
    }
    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
    body.emit(Line::scalar(Alu::SubU32, "%r_rem", [vreg_op("%r_rem"), imm(1)]));
    body.emit(Line::instruction(Typed::Bra { target: "L_REV".into() }));
    body.emit(Line::Label("L_REV_END".into()));

    if req.has_skip {
        emit_block_reduce_f32(&mut body, "%f_dskip_acc", "%f_tmp", ReduceOp::Sum, warps, 0, "rb_dsk");
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_t0", [vreg_op("%r_tid"), imm(0)]));
        body.emit(Line::guarded("%p_t0", true, Typed::Bra { target: "L_EXIT".into() }));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_bh"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_dskip"), vreg_op("%rd_off")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op("%f_tmp")], addr: ins::Addr::from("%rd_ptr") }));
    }

    emit_pdl_exit(&mut body, req.uses_pdl);

    let reg_decls = vec![
        PtxRegDecl::named(
            PtxType::Pred,
            &[
                "%p_oob", "%p_done", "%p_idone", "%p_jdone", "%p_t0", "%p_lane0", "%p_w0", "%p_inw",
                "%p_al", "%p_v4",
            ],
        ),
        PtxRegDecl::named(PtxType::B16, &["%h0"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::B32, &["%b_shfl_in", "%b_shfl_out"]),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_BH", "%r_T", "%r_tid", "%r_lane", "%r_warp", "%r_bh", "%r_h", "%r_smem_base",
                "%r_i", "%r_j", "%r_rem", "%r_t", "%r_soff", "%r_saddr", "%r_cvt", "%r_al",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_q", "%rd_k", "%rd_v", "%rd_do", "%rd_hs", "%rd_dhf", "%rd_dhf_h", "%rd_g",
                "%rd_dg", "%rd_beta", "%rd_dbeta", "%rd_skip", "%rd_dskip", "%rd_dq", "%rd_dk",
                "%rd_dv", "%rd_dh", "%rd_smem", "%rd_dh_h", "%rd_bht", "%rd_qrow", "%rd_krow",
                "%rd_dqrow", "%rd_dkrow", "%rd_vrow", "%rd_dorow", "%rd_dvrow", "%rd_hrow",
                "%rd_grow", "%rd_dgrow", "%rd_off", "%rd_ptr", "%rd_hcur", "%rd_dhcur",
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
    /// When `true` and `state_dtype == Bf16`, applies deterministic salted stochastic BF16 rounding.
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

/// Emits deterministic `salted_bf16(state, key, value)` -> 16-bit BF16 in `%uh0`
/// (matches `dew.nn.kernels.recurrence.salted_bf16` bit-for-bit on finite values, preserving
/// NaN/Inf cleanly via standard `cvt.rn.bf16.f32`).
fn emit_salted_bf16_to_uh0(body: &mut Vec<Line>, state_f32: &str, key_f32: &str, val_f32: &str) {
    body.emit(Line::scalar(Alu::MovB32, "%r_sb0", [vreg_op(state_f32)]));
    body.emit(Line::scalar(Alu::MovB32, "%r_sb1", [vreg_op(key_f32)]));
    body.emit(Line::scalar(Alu::MovB32, "%r_sb2", [vreg_op(val_f32)]));
    body.emit(Line::scalar(Alu::MulLoU32, "%r_sb1", [vreg_op("%r_sb1"), ins::Operand::Imm(ins::Imm::Hex(0x9E3779B1))]));
    body.emit(Line::scalar(Alu::MadLoU32, "%r_sb1", [vreg_op("%r_sb2"), ins::Operand::Imm(ins::Imm::Hex(0x85EBCA77)), vreg_op("%r_sb1")]));
    body.emit(Line::scalar(Alu::XorB32, "%r_sb1", [vreg_op("%r_sb0"), vreg_op("%r_sb1")]));
    crate::codegen::emit_fmix32(body, "%r_sb1", "%r_sb2");
    // Add low 16 noise bits to finite `state_f32` (exponent < 255), fall back to `cvt.rn.bf16.f32`
    // for non-finite values so Inf/NaN never wrap.
    body.emit(Line::scalar(Alu::AndB32, "%r_sb2", [vreg_op("%r_sb0"), ins::Operand::Imm(ins::Imm::Hex(0x7F800000))]));
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_fin", [vreg_op("%r_sb2"), ins::Operand::Imm(ins::Imm::Hex(0x7F800000))]));
    body.emit(Line::scalar(Alu::AndB32, "%r_sb1", [vreg_op("%r_sb1"), ins::Operand::Imm(ins::Imm::Hex(0xFFFF))]));
    body.emit(Line::scalar(Alu::AddU32, "%r_sb2", [vreg_op("%r_sb0"), vreg_op("%r_sb1")]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_sb2", [vreg_op("%r_sb2"), imm(16)]));
    body.emit(Line::scalar(Alu::CvtBf16F32, "%h0", [vreg_op(state_f32)]));
    body.emit(Line::scalar(Alu::MovB16, "%uh0", [vreg_op("%h0")]));
    body.emit(Line::scalar(Alu::CvtU32U16, "%r_cvt", [vreg_op("%uh0")]));
    body.emit(Line::scalar(Alu::SelpU32, "%r_cvt", [vreg_op("%r_sb2"), vreg_op("%r_cvt"), vreg_op("%p_fin")]));
    body.emit(Line::scalar(Alu::CvtU16U32, "%uh0", [vreg_op("%r_cvt")]));
}

/// A staged step's conv streams as its history holds them, each `(tag, width, channel offset register, shared
/// history base register, whether it is a query or key stream)`: a query or key stream's history is its key
/// head's, which the first value head of each group writes (`%p_wqk`).
type StagedStream = (&'static str, u32, &'static str, &'static str, bool);

/// Movement of an unmodified state or history row. Both addresses and the
/// row stride have the same alignment, derived from all participating widths.
#[derive(Clone, Copy)]
enum StageTransfer {
    Load,
    Store,
}

impl StageTransfer {
    /// Check the start once for a foreign sliced buffer. All heads and
    /// history rows then have the same alignment throughout this transfer.
    fn aligned(
        body: &mut Vec<Line>, tag: &str, global: &str, bytes: u32, size: u32,
        emit: impl Fn(&mut Vec<Line>, &str, u32),
    ) {
        if bytes > size {
            body.emit(Line::scalar(Alu::CvtU32U64, "%r_soff", [vreg_op(global)]));
            body.emit(Line::scalar(Alu::AndB32, "%r_soff", [vreg_op("%r_soff"), imm((bytes - 1) as u64)]));
            body.emit(Line::scalar(Alu::SetpNeU32, "%p_done", [vreg_op("%r_soff"), imm(0)]));
            body.emit(Line::guarded("%p_done", false, Typed::Bra { target: format!("L_{tag}_SLICE") }));
            emit(body, tag, bytes);
            body.emit(Line::instruction(Typed::Bra { target: format!("L_{tag}_DONE") }));
            body.emit(Line::Label(format!("L_{tag}_SLICE")));
            emit(body, &format!("{tag}_NAT"), size);
            body.emit(Line::Label(format!("L_{tag}_DONE")));
        } else {
            emit(body, tag, size);
        }
    }

    fn copy(self, body: &mut Vec<Line>, bytes: u32) {
        let (from, src, to, dst) = match self {
            Self::Load => (ins::Space::Global, "%rd_ptr", ins::Space::Shared, "%r_saddr"),
            Self::Store => (ins::Space::Shared, "%r_saddr", ins::Space::Global, "%rd_ptr"),
        };
        let (ty, data): (_, &[&str]) = if bytes == 2 {
            (PtxTy::U16, &["%uh0"])
        } else {
            (PtxTy::B32, &["%b_cp0", "%b_cp1", "%b_cp2", "%b_cp3"][..bytes as usize / 4])
        };
        body.emit(Line::instruction(Typed::read(from, ty, src, data)));
        body.emit(Line::instruction(Typed::write(to, ty, dst, data)));
    }

    fn state(self, body: &mut Vec<Line>, tag: &str, global: &str, entries: u32, size: u32, threads: u32) {
        let extent = entries * size;
        let vector = 1 << extent.trailing_zeros().min(4);
        Self::aligned(body, &format!("{tag}_ST"), global, vector, size, |body, tag, bytes| {
            body.emit(Line::scalar(Alu::MulLoU32, "%r_i", [vreg_op("%r_tid"), imm(bytes as u64)]));
            body.emit(Line::Label(format!("L_{tag}")));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_done", [vreg_op("%r_i"), imm(extent as u64)]));
            body.emit(Line::guarded("%p_done", false, Typed::Bra { target: format!("L_{tag}_END") }));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_st_base"), vreg_op("%r_i")]));
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_off", [vreg_op("%r_i")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(global), vreg_op("%rd_off")]));
            self.copy(body, bytes);
            body.emit(Line::scalar(Alu::AddU32, "%r_i", [vreg_op("%r_i"), imm((threads * bytes) as u64)]));
            body.emit(Line::instruction(Typed::Bra { target: format!("L_{tag}") }));
            body.emit(Line::Label(format!("L_{tag}_END")));
        });
    }

    fn history(
        self, body: &mut Vec<Line>, tag: &str, global: &str, streams: &[StagedStream],
        (length, stride, size): (u32, u32, u32), threads: u32,
    ) {
        let whole = streams.iter().fold(stride, |all, stream| all | stream.1);
        let vector = (1 << whole.trailing_zeros()).min(16 / size) * size;
        Self::aligned(body, &format!("{tag}_HIST"), global, vector, size, |body, tag, bytes| {
            let width = bytes / size;
            for &(stream, columns, offset, shared, grouped) in streams {
                let owner_only = grouped && matches!(self, Self::Store);
                if owner_only {
                    body.emit(Line::guarded("%p_wqk", true, Typed::Bra { target: format!("L_{tag}H_SKIP_{stream}") }));
                }
                for j in 0..length {
                    body.emit(Line::scalar(Alu::MulLoU32, "%r_i", [vreg_op("%r_tid"), imm(width as u64)]));
                    body.emit(Line::Label(format!("L_{tag}H_{stream}_{j}")));
                    body.emit(Line::scalar(Alu::SetpGeU32, "%p_done", [vreg_op("%r_i"), imm(columns as u64)]));
                    body.emit(Line::guarded("%p_done", false, Typed::Bra { target: format!("L_{tag}HE_{stream}_{j}") }));
                    body.emit(Line::scalar(Alu::MadLoU32, "%r_soff", [vreg_op("%r_i"), imm(size as u64), imm((j * columns * size) as u64)]));
                    body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op(&shared), vreg_op("%r_soff")]));
                    body.emit(Line::scalar(Alu::AddU32, "%r_hc", [vreg_op(offset), vreg_op("%r_i")]));
                    if j > 0 {
                        body.emit(Line::scalar(Alu::AddU32, "%r_hc", [vreg_op("%r_hc"), imm((j * stride) as u64)]));
                    }
                    body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_hc"), imm(size as u64)]));
                    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(global), vreg_op("%rd_off")]));
                    self.copy(body, bytes);
                    body.emit(Line::scalar(Alu::AddU32, "%r_i", [vreg_op("%r_i"), imm((threads * width) as u64)]));
                    body.emit(Line::instruction(Typed::Bra { target: format!("L_{tag}H_{stream}_{j}") }));
                    body.emit(Line::Label(format!("L_{tag}HE_{stream}_{j}")));
                }
                if owner_only {
                    body.emit(Line::Label(format!("L_{tag}H_SKIP_{stream}")));
                }
            }
        });
    }
}

/// Emits a single-launch multi-token SMEM-resident speculative verify kernel:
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
    kernel_name.push_str(&spec.target_sm.to_string());
    let kernel_name = crate::codegen::ir::kernel_symbol(
        &format!("rime_rec_staged_{}", spec.io_dtype.tag()),
        &kernel_name,
    );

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
    let fix = |v: u32| DimConstraint::Fixed(v.into());

    let mut abi = KernelAbiBuilder::default();
    if has_conv {
        abi.arg("p_tok", io_mask, &[d_any, d_any, fix(total_conv_c)], None);
        abi.arg("p_held_in", hist_mask, &[eq_b, fix(hist_len), fix(total_conv_c)], None);
        abi.arg("p_taps", taps_mask, &[fix(total_conv_c), fix(req.conv_width)], None);
        if req.has_bias {
            abi.arg("p_cbias", cbias_mask, &[fix(total_conv_c)], None);
        }
    } else {
        abi.arg("p_q", io_mask, &[d_any, d_any, fix(hk), fix(dk)], None);
        abi.arg("p_k", io_mask, &[eq_b, eq_s, fix(hk), fix(dk)], Some(0));
        abi.arg("p_v", io_mask, &[eq_b, eq_s, fix(hv), fix(dv)], Some(0));
    }

    let state_arg = abi.arg("p_state_in", st_mask, &[eq_b, fix(hv), fix(dk), fix(dv)], None);

    let tokened = |mask: u16, vector: bool| {
        if vector {
            KernelAbiBuilder::buf_spec(mask, &[eq_b, eq_s, fix(hv), fix(dk)], None)
        } else {
            KernelAbiBuilder::buf_spec(mask, &[eq_b, eq_s, fix(hv)], None)
        }
    };
    let headed = |vector: bool| {
        if vector {
            KernelAbiBuilder::buf_spec(f32_mask, &[fix(hv), fix(dk)], None)
        } else {
            KernelAbiBuilder::buf_spec(f32_mask, &[fix(hv)], None)
        }
    };
    let vector = matches!(req.decay, DecayKind::PerKeyDim);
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
        (StepGates::Given, _) => { abi.push_device_arg("p_g", tokened(f32_mask, vector)); }
        (StepGates::Law(law), _) => {
            abi.push_device_arg("p_gate", tokened(dtype_bit(io_to_buffer_dtype(law.dtype)), vector));
            abi.push_device_arg("p_log_a", headed(false));
            abi.push_device_arg("p_gbias", headed(vector));
        }
        (StepGates::Rated, _) => { abi.push_device_arg("p_rate", headed(false)); }
    }
    if reads_beta && spec.gates.reads_beta() {
        let mask = match spec.gates {
            StepGates::Law(law) => dtype_bit(io_to_buffer_dtype(law.dtype)),
            StepGates::Given | StepGates::Rated => f32_mask,
        };
        abi.push_device_arg("p_beta", tokened(mask, false));
    }
    if req.has_skip {
        abi.arg("p_skip", f32_mask, &[fix(hv)], None);
    }
    if spec.has_own {
        abi.arg("p_own", f32_mask, &[fix(hv), fix(dk)], None);
    }
    if spec.has_active {
        abi.arg("p_active", s32_mask, &[eq_b, eq_s], None);
    }
    if spec.has_gated_rmsnorm {
        abi.arg("p_z", io_mask, &[eq_b, eq_s, fix(hv), fix(dv)], Some(0));
        abi.arg("p_ow", ow_mask, &[fix(dv)], None);
    }

    if spec.has_output {
        abi.ret("p_out", dtype_bit(io_to_buffer_dtype(spec.out_dtype)), &[eq_b, eq_s, fix(hv), fix(dv)], None);
    }
    if spec.last_only {
        abi.ret("p_state_out", st_mask, &[eq_b, fix(hv), fix(dk), fix(dv)], None);
    } else {
        abi.ret("p_state_out", st_mask, &[eq_s, eq_b, fix(hv), fix(dk), fix(dv)], None);
    }
    if has_conv {
        if spec.last_only {
            abi.ret("p_held_out", hist_mask, &[eq_b, fix(hist_len), fix(total_conv_c)], None);
        } else {
            abi.ret("p_held_out", hist_mask, &[eq_s, eq_b, fix(hist_len), fix(total_conv_c)], None);
        }
    }

    abi.push_scalar_u32("p_batch", ScalarParamRule::EqArgDim { arg: 0, dim: 0 });
    abi.push_scalar_u32("p_steps", ScalarParamRule::EqArgDim { arg: 0, dim: 1 });
    if spec.last_only {
        abi.alias(state_arg, u8::from(spec.has_output), false);
    }
    let planned = abi.finish_scalar(
        (spec.target_sm, spec.io_dtype.to_mma_dtype(), threads, layout.total_bytes, req.uses_pdl),
        [GridDimRule::CeilDivArgDim { arg: 0, dim: 0, div: 1, mul: hv }, GridDimRule::Fixed(1), GridDimRule::Fixed(1)],
        kernel_name,
        Some(plan),
        facts,
    )?;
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
    let ex2 = Alu::ex2(req.accurate);

    let mut body = Vec::<Line>::with_capacity(640);
    if req.uses_pdl {
        body.emit(Line::instruction(Typed::DependencyWait));
    }
    if has_conv {
        emit_load_global_ptrs(&mut body, &[("%rd_tok", "p_tok"), ("%rd_hin", "p_held_in"), ("%rd_taps", "p_taps"), ("%rd_hout", "p_held_out")]);
        if req.has_bias {
            emit_load_global_ptrs(&mut body, &[("%rd_cbias", "p_cbias")]);
        }
    } else {
        emit_load_global_ptrs(&mut body, &[("%rd_q", "p_q"), ("%rd_k", "p_k"), ("%rd_v", "p_v")]);
    }
    emit_load_global_ptrs(&mut body, &[("%rd_sin", "p_state_in"), ("%rd_sout", "p_state_out")]);
    let gate_params: &[(&str, &str)] = match (spec.gates, req.decay) {
        (_, DecayKind::None) => &[],
        (StepGates::Given, _) => &[("%rd_g", "p_g")],
        (StepGates::Law(_), _) => &[("%rd_g", "p_gate"), ("%rd_log_a", "p_log_a"), ("%rd_gbias", "p_gbias")],
        (StepGates::Rated, _) => &[("%rd_rate", "p_rate")],
    };
    emit_load_global_ptrs(&mut body, gate_params);
    for (flag, pairs) in [
        (reads_beta && spec.gates.reads_beta(), &[("%rd_beta", "p_beta")][..]),
        (req.has_skip, &[("%rd_skip", "p_skip")]),
        (spec.has_own, &[("%rd_own", "p_own")]),
        (spec.has_active, &[("%rd_act", "p_active")]),
        (spec.has_gated_rmsnorm, &[("%rd_z", "p_z"), ("%rd_ow", "p_ow")]),
        (spec.has_output, &[("%rd_out", "p_out")]),
    ] {
        if flag {
            emit_load_global_ptrs(&mut body, pairs);
        }
    }
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_B".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_batch".into()), offset: 0 } }));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_S".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_steps".into()), offset: 0 } }));

    body.emit(Line::scalar(Alu::MovU32, "%r_tid", [ins::Operand::Special(ins::SpecialReg::Tid(ins::Axis::X))]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_warp", [vreg_op("%r_tid"), imm(5)]));
    body.emit(Line::scalar(Alu::AndB32, "%r_lane", [vreg_op("%r_tid"), imm(31)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_bh", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::X))]));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_BH", [vreg_op("%r_B"), imm(hv as u64)]));
    // Euclidean bounds check: `bh < B * hv` iff `bh / hv < B` (exact for all u32 B, hv >= 1; never wraps).
    body.emit(Line::scalar(Alu::DivU32, "%r_row", [vreg_op("%r_bh"), imm(hv as u64)]));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_oob", [vreg_op("%r_row"), vreg_op("%r_B")]));
    body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: "L_EXIT".into() }));
    body.emit(Line::scalar(Alu::RemU32, "%r_h", [vreg_op("%r_bh"), imm(hv as u64)]));
    body.emit(Line::scalar(Alu::DivU32, "%r_kh", [vreg_op("%r_h"), imm(group as u64)]));
    body.emit(Line::scalar(Alu::RemU32, "%r_hmod", [vreg_op("%r_h"), imm(group as u64)]));
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_wqk", [vreg_op("%r_hmod"), imm(0)]));

    body.emit(Line::scalar(Alu::MovU64, "%rd_smem", [ins::Operand::Symbol("smem_stg".into())]));
    body.emit(Line::scalar(Alu::CvtU32U64, "%r_smem_base", [vreg_op("%rd_smem")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_q_base", [vreg_op("%r_smem_base"), imm(layout.q_off as u64)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_k_base", [vreg_op("%r_smem_base"), imm(layout.k_off as u64)]));
    if matches!(req.decay, DecayKind::PerKeyDim) {
        body.emit(Line::scalar(Alu::AddU32, "%r_g_base", [vreg_op("%r_smem_base"), imm(layout.g_off as u64)]));
    }
    body.emit(Line::scalar(Alu::AddU32, "%r_v_base", [vreg_op("%r_smem_base"), imm(layout.v_off as u64)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_o_base", [vreg_op("%r_smem_base"), imm(layout.out_off as u64)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_st_base", [vreg_op("%r_smem_base"), imm(layout.state_off as u64)]));
    if has_conv {
        body.emit(Line::scalar(Alu::AddU32, "%r_hv_base", [vreg_op("%r_smem_base"), imm(layout.held_v_off as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_hq_base", [vreg_op("%r_smem_base"), imm(layout.held_q_off as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_hk_base", [vreg_op("%r_smem_base"), imm(layout.held_k_off as u64)]));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_vc_off", [vreg_op("%r_h"), imm(dv as u64), imm(v_cbase_off as u64)]));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_qc_off", [vreg_op("%r_kh"), imm(dk as u64), imm(q_cbase_off as u64)]));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_kc_off", [vreg_op("%r_kh"), imm(dk as u64), imm(k_cbase_off as u64)]));
    }
    let streams: [StagedStream; 3] = [
        ("V", dv, "%r_vc_off", "%r_hv_base", false),
        ("Q", dk, "%r_qc_off", "%r_hq_base", true),
        ("K", dk, "%r_kc_off", "%r_hk_base", true),
    ];

    body.emit(Line::scalar(Alu::MovF32, "%f_skip", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    if req.has_skip {
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_h"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_skip"), vreg_op("%rd_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_skip".into()], addr: ins::Addr::from("%rd_ptr") }));
    }

    // 1. ONE-TIME HBM -> SMEM load of initial state `[row, h, 0..Dk, 0..Dv]` and conv history.
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_s_off", [vreg_op("%r_bh"), imm(state_bytes_per_head as u64)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_sin_h", [vreg_op("%rd_sin"), vreg_op("%rd_s_off")]));
    body.emit(Line::scalar(Alu::MulLoU64, "%rd_s_step", [vreg_op("%rd_BH"), imm(state_bytes_per_head as u64)]));

    StageTransfer::Load.state(&mut body, "INIT", "%rd_sin_h", state_elems, state_eb, threads);
    if has_conv {
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_h_row", [vreg_op("%r_row"), imm(hist_row_stride_bytes as u64)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_hin_r", [vreg_op("%rd_hin"), vreg_op("%rd_h_row")]));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_h_step", [vreg_op("%r_B"), imm(hist_row_stride_bytes as u64)]));
        StageTransfer::Load.history(&mut body, "INIT", "%rd_hin_r", &streams, (hist_len, total_conv_c, hist_eb), threads);
    }
    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));

    // The head's gate constants: the law's rate `exp(log_a)` and a decay a head's bias, or a rated decay's rate.
    if !matches!(req.decay, DecayKind::None) {
        match spec.gates {
            StepGates::Given => {}
            StepGates::Law(_) => {
                body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_h"), imm(4)]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_log_a"), vreg_op("%rd_off")]));
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_rate".into()], addr: ins::Addr::from("%rd_ptr") }));
                body.emit(Line::scalar(Alu::MulF32, "%f_rate", [vreg_op("%f_rate"), ins::Operand::Imm(ins::Imm::F32(LOG2_E_BITS))]));
                body.emit(Line::scalar(ex2, "%f_rate", [vreg_op("%f_rate")]));
                if matches!(req.decay, DecayKind::PerHead) {
                    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_gbias"), vreg_op("%rd_off")]));
                    body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_gbias".into()], addr: ins::Addr::from("%rd_ptr") }));
                }
            }
            StepGates::Rated => {
                body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_h"), imm(4)]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_rate"), vreg_op("%rd_off")]));
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_rate".into()], addr: ins::Addr::from("%rd_ptr") }));
            }
        }
    }

    // 2. Rolled outer token loop: `for %r_t = 0 .. %r_S`.
    body.emit(Line::scalar(Alu::MovU32, "%r_t", [imm(0)]));
    body.emit(Line::Label("L_STEP_LOOP".into()));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_sdone", [vreg_op("%r_t"), vreg_op("%r_S")]));
    body.emit(Line::guarded("%p_sdone", false, Typed::Bra { target: "L_DONE".into() }));

    // Precompute `[t, row, h]` state_out and `[row, t, h]` out base pointers for step `t` in u64.
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_t", [vreg_op("%r_t")]));
    if !spec.last_only {
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_off", [vreg_op("%rd_t"), vreg_op("%rd_s_step")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_sout_t", [vreg_op("%rd_sout"), vreg_op("%rd_off")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_sout_t", [vreg_op("%rd_sout_t"), vreg_op("%rd_s_off")]));
    }

    body.emit(Line::scalar(Alu::MulWideU32, "%rd_rt", [vreg_op("%r_row"), vreg_op("%r_S")]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_rt", [vreg_op("%rd_rt"), vreg_op("%rd_t")]));
    body.emit(Line::scalar(Alu::MulLoU64, "%rd_rth", [vreg_op("%rd_rt"), imm(hv as u64)]));
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_off", [vreg_op("%r_h")]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_rth", [vreg_op("%rd_rth"), vreg_op("%rd_off")]));
    body.emit(Line::scalar(Alu::MulLoU64, "%rd_v_off", [vreg_op("%rd_rth"), imm(dv_io_bytes as u64)]));
    if spec.has_output {
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_off", [vreg_op("%rd_rth"), imm(dv_out_bytes as u64)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_orow", [vreg_op("%rd_out"), vreg_op("%rd_off")]));
    }
    if has_conv && !spec.last_only {
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_off", [vreg_op("%rd_t"), vreg_op("%rd_h_step")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_hout_t", [vreg_op("%rd_hout"), vreg_op("%rd_off")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_hout_t", [vreg_op("%rd_hout_t"), vreg_op("%rd_h_row")]));
    }

    if spec.has_active {
        body.emit(Line::scalar(Alu::ShlB64, "%rd_off", [vreg_op("%rd_rt"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_act"), vreg_op("%rd_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_act".into()], addr: ins::Addr::from("%rd_ptr") }));
        body.emit(Line::scalar(Alu::SetpNeU32, "%p_act", [vreg_op("%r_act"), imm(0)]));
        body.emit(Line::guarded("%p_act", true, Typed::Bra { target: "L_IDLE".into() }));
    }

    // 2a. ACTIVE TOKEN: optional causal conv (updating rounded SMEM history & `held_out[t]`) or direct Q/K/V load.
    if has_conv {
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_tok_off", [vreg_op("%rd_rt"), imm(total_conv_c_io_bytes as u64)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_tok_r", [vreg_op("%rd_tok"), vreg_op("%rd_tok_off")]));
        for (tag, width, cbase_reg, held_smem_reg, dst_smem_reg, is_qk) in [
            ("V", dv, "%r_vc_off", "%r_hv_base", "%r_v_base", false),
            ("Q", dk, "%r_qc_off", "%r_hq_base", "%r_q_base", true),
            ("K", dk, "%r_kc_off", "%r_hk_base", "%r_k_base", true),
        ] {
            body.emit(Line::scalar(Alu::MovU32, "%r_i", [vreg_op("%r_tid")]));
            body.emit(Line::Label(format!("L_CV_{tag}")));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_done", [vreg_op("%r_i"), imm(width as u64)]));
            body.emit(Line::guarded("%p_done", false, Typed::Bra { target: format!("L_CVE_{tag}") }));
            body.emit(Line::scalar(Alu::AddU32, "%r_c", [vreg_op(cbase_reg), vreg_op("%r_i")]));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_c"), imm(io_eb as u64)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_tok_r"), vreg_op("%rd_off")]));
            emit_scalar_load_to_f32(&mut body, "%f_tok", "%rd_ptr", spec.io_dtype);

            body.emit(Line::scalar(Alu::MovF32, "%f_acc", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            // Causal taps `[0..hist_len]` over SMEM history rounded to `io_dtype`, then tap `hist_len` over `%f_tok`,
            // Summed from the oldest, the bias added last.
            for j in 0..hist_len {
                body.emit(Line::scalar(Alu::AddU32, "%r_soff", [vreg_op("%r_i"), imm((j * width) as u64)]));
                body.emit(Line::scalar(Alu::MulLoU32, "%r_soff", [vreg_op("%r_soff"), imm(hist_eb as u64)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op(held_smem_reg), vreg_op("%r_soff")]));
                emit_load_f32_at(&mut body, "%f_hv", ins::Space::Shared, "%r_saddr", spec.hist_dtype);
                if spec.hist_dtype != spec.io_dtype {
                    emit_round_to_io_f32(&mut body, "%f_hv", spec.io_dtype);
                }
                body.emit(Line::scalar(Alu::MulLoU32, "%r_tc", [vreg_op("%r_c"), imm((req.conv_width) as u64)]));
                if j > 0 {
                    body.emit(Line::scalar(Alu::AddU32, "%r_tc", [vreg_op("%r_tc"), imm(j as u64)]));
                }
                body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_tc"), imm(taps_eb as u64)]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_taps"), vreg_op("%rd_off")]));
                emit_scalar_load_to_f32(&mut body, "%f_tw", "%rd_ptr", spec.taps_dtype);
                body.emit(Line::scalar(Alu::FmaF32, "%f_acc", [vreg_op("%f_hv"), vreg_op("%f_tw"), vreg_op("%f_acc")]));
            }
            body.emit(Line::scalar(Alu::MulLoU32, "%r_tc", [vreg_op("%r_c"), imm((req.conv_width) as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_tc", [vreg_op("%r_tc"), imm(hist_len as u64)]));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_tc"), imm(taps_eb as u64)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_taps"), vreg_op("%rd_off")]));
            emit_scalar_load_to_f32(&mut body, "%f_tw", "%rd_ptr", spec.taps_dtype);
            body.emit(Line::scalar(Alu::FmaF32, "%f_acc", [vreg_op("%f_tok"), vreg_op("%f_tw"), vreg_op("%f_acc")]));
            if req.has_bias {
                body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_c"), imm(cbias_eb as u64)]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_cbias"), vreg_op("%rd_off")]));
                emit_scalar_load_to_f32(&mut body, "%f_tw", "%rd_ptr", spec.cbias_dtype);
                body.emit(Line::scalar(Alu::AddF32, "%f_acc", [vreg_op("%f_acc"), vreg_op("%f_tw")]));
            }
            if req.has_silu {
                emit_gate_act_f32(&mut body, "%f_acc", "%f_acc", None, GateActivation::Silu, req.accurate);
            }
            body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_i"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op(dst_smem_reg), vreg_op("%r_soff")]));
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_acc")], addr: ins::Addr::from("%r_saddr") }));

            // Shift SMEM history `window[1..]` rounded to `hist_dtype` & write `held_out[t]`.
            for j in 0..hist_len {
                if j + 1 < hist_len {
                    body.emit(Line::scalar(Alu::AddU32, "%r_soff", [vreg_op("%r_i"), imm(((j + 1) * width) as u64)]));
                    body.emit(Line::scalar(Alu::MulLoU32, "%r_soff", [vreg_op("%r_soff"), imm(hist_eb as u64)]));
                    body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op(held_smem_reg), vreg_op("%r_soff")]));
                    emit_load_f32_at(&mut body, "%f_nh", ins::Space::Shared, "%r_saddr", spec.hist_dtype);
                } else {
                    body.emit(Line::scalar(Alu::MovF32, "%f_nh", [vreg_op("%f_tok")]));
                }
                body.emit(Line::scalar(Alu::AddU32, "%r_soff", [vreg_op("%r_i"), imm((j * width) as u64)]));
                body.emit(Line::scalar(Alu::MulLoU32, "%r_soff", [vreg_op("%r_soff"), imm(hist_eb as u64)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op(held_smem_reg), vreg_op("%r_soff")]));
                emit_store_f32_at(&mut body, ins::Space::Shared, "%r_saddr", "%f_nh", spec.hist_dtype);
                if spec.last_only {
                    continue;
                }
                if is_qk {
                    body.emit(Line::guarded("%p_wqk", true, Typed::Bra { target: format!("L_CVH_{tag}_{j}") }));
                }
                body.emit(Line::scalar(Alu::AddU32, "%r_hc", [vreg_op("%r_c"), imm((j * total_conv_c) as u64)]));
                body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_hc"), imm(hist_eb as u64)]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_hout_t"), vreg_op("%rd_off")]));
                emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_nh", spec.hist_dtype);
                if is_qk {
                    body.emit(Line::Label(format!("L_CVH_{tag}_{j}")));
                }
            }
            body.emit(Line::scalar(Alu::AddU32, "%r_i", [vreg_op("%r_i"), imm(threads as u64)]));
            body.emit(Line::instruction(Typed::Bra { target: format!("L_CV_{tag}") }));
            body.emit(Line::Label(format!("L_CVE_{tag}")));
        }
    } else {
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_rtk", [vreg_op("%rd_rt"), imm(hk as u64)]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_off", [vreg_op("%r_kh")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_rtk", [vreg_op("%rd_rtk"), vreg_op("%rd_off")]));
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_qk_off", [vreg_op("%rd_rtk"), imm(dk_io_bytes as u64)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_qrow", [vreg_op("%rd_q"), vreg_op("%rd_qk_off")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_krow", [vreg_op("%rd_k"), vreg_op("%rd_qk_off")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_vrow", [vreg_op("%rd_v"), vreg_op("%rd_v_off")]));

        emit_strided_u32_loop(&mut body, ("%r_i", "%r_tid", dk, threads), ("L_LD_QK", "L_LD_QKE", "%p_done"), |body| {
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_i"), imm(io_eb as u64)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_qrow"), vreg_op("%rd_off")]));
            emit_scalar_load_to_f32(body, "%f_qv", "%rd_ptr", spec.io_dtype);
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_krow"), vreg_op("%rd_off")]));
            emit_scalar_load_to_f32(body, "%f_kv", "%rd_ptr", spec.io_dtype);
            body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_i"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_q_base"), vreg_op("%r_soff")]));
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_qv")], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_k_base"), vreg_op("%r_soff")]));
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_kv")], addr: ins::Addr::from("%r_saddr") }));
        });
        emit_strided_u32_loop(&mut body, ("%r_i", "%r_tid", dv, threads), ("L_LD_V", "L_LD_VE", "%p_done"), |body| {
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_i"), imm(io_eb as u64)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_vrow"), vreg_op("%rd_off")]));
            emit_scalar_load_to_f32(body, "%f_vv", "%rd_ptr", spec.io_dtype);
            body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_i"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_v_base"), vreg_op("%r_soff")]));
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_vv")], addr: ins::Addr::from("%r_saddr") }));
        });
    }
    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));

    // 2b. Optional Q/K L2 normalization + query scale (single-barrier batched Q+K reduction),
    //     plus decay & beta staging.
    if spec.qk_l2norm {
        let l2_eps = 1e-6f32.to_bits();
        body.emit(Line::scalar(Alu::MovF32, "%f_sq", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        body.emit(Line::scalar(Alu::MovF32, "%f_sqk", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        emit_strided_u32_loop(&mut body, ("%r_i", "%r_tid", dk, threads), ("L_L2S_QK", "L_L2SE_QK", "%p_done"), |body| {
            body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_i"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_q_base"), vreg_op("%r_soff")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_qv".into()], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::scalar(Alu::FmaF32, "%f_sq", [vreg_op("%f_qv"), vreg_op("%f_qv"), vreg_op("%f_sq")]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_k_base"), vreg_op("%r_soff")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_kv".into()], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::scalar(Alu::FmaF32, "%f_sqk", [vreg_op("%f_kv"), vreg_op("%f_kv"), vreg_op("%f_sqk")]));
        });
        emit_block_reduce_f32_batch(
            &mut body,
            &[("%f_sq", "%f_inv"), ("%f_sqk", "%f_invk")],
            ReduceOp::Sum,
            warps,
            0,
            "l2_qk",
            false,
        );
        emit_inverse_norm(&mut body, "%f_inv", "%f_inv", l2_eps, req.accurate);
        if apply_q_scale {
            body.emit(Line::scalar(Alu::MulF32, "%f_inv", [vreg_op("%f_inv"), ins::Operand::Imm(ins::Imm::F32(q_scale_bits))]));
        }
        emit_inverse_norm(&mut body, "%f_invk", "%f_invk", l2_eps, req.accurate);
        emit_strided_u32_loop(&mut body, ("%r_i", "%r_tid", dk, threads), ("L_L2M_QK", "L_L2ME_QK", "%p_done"), |body| {
            body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_i"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_q_base"), vreg_op("%r_soff")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_qv".into()], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::scalar(Alu::MulF32, "%f_qv", [vreg_op("%f_qv"), vreg_op("%f_inv")]));
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_qv")], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_k_base"), vreg_op("%r_soff")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_kv".into()], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::scalar(Alu::MulF32, "%f_kv", [vreg_op("%f_kv"), vreg_op("%f_invk")]));
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_kv")], addr: ins::Addr::from("%r_saddr") }));
        });
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
    } else if apply_q_scale {
        emit_strided_u32_loop(&mut body, ("%r_i", "%r_tid", dk, threads), ("L_QSC", "L_QSCE", "%p_done"), |body| {
            body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_i"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_q_base"), vreg_op("%r_soff")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_tmp".into()], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::scalar(Alu::MulF32, "%f_tmp", [vreg_op("%f_tmp"), ins::Operand::Imm(ins::Imm::F32(q_scale_bits))]));
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_tmp")], addr: ins::Addr::from("%r_saddr") }));
        });
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
    }

    // The token's decay and write gate: as given, rated, or by the gate law from their pre-activations.
    body.emit(Line::scalar(Alu::MovF32, "%f_g_head", [ins::Operand::Imm(ins::Imm::F32(0x3f800000))]));
    let law = match spec.gates {
        StepGates::Law(law) => Some(law),
        StepGates::Given | StepGates::Rated => None,
    };
    if matches!(req.decay, DecayKind::PerHead) {
        match spec.gates {
            StepGates::Given => {
                body.emit(Line::scalar(Alu::ShlB64, "%rd_off", [vreg_op("%rd_rth"), imm(2)]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_g"), vreg_op("%rd_off")]));
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_tmp".into()], addr: ins::Addr::from("%rd_ptr") }));
                body.emit(Line::scalar(ex2, "%f_g_head", [vreg_op("%f_tmp")]));
            }
            StepGates::Law(law) => {
                body.emit(Line::scalar(Alu::MulLoU64, "%rd_off", [vreg_op("%rd_rth"), imm((law.dtype.element_bytes()) as u64)]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_g"), vreg_op("%rd_off")]));
                emit_scalar_load_to_f32(&mut body, "%f_pre", "%rd_ptr", law.dtype);
                body.emit(Line::scalar(Alu::AddF32, "%f_pre", [vreg_op("%f_pre"), vreg_op("%f_gbias")]));
                emit_gate_law(&mut body, law, "%f_pre", "%f_g_head", ex2);
            }
            StepGates::Rated => {
                // The rate times the write gate, the decay's natural log.
                body.emit(Line::scalar(Alu::ShlB64, "%rd_off", [vreg_op("%rd_rth"), imm(2)]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_beta"), vreg_op("%rd_off")]));
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_tmp".into()], addr: ins::Addr::from("%rd_ptr") }));
                body.emit(Line::scalar(Alu::MulF32, "%f_tmp", [vreg_op("%f_tmp"), vreg_op("%f_rate")]));
                body.emit(Line::scalar(Alu::MulF32, "%f_tmp", [vreg_op("%f_tmp"), ins::Operand::Imm(ins::Imm::F32(LOG2_E_BITS))]));
                body.emit(Line::scalar(ex2, "%f_g_head", [vreg_op("%f_tmp")]));
            }
        }
    } else if matches!(req.decay, DecayKind::PerKeyDim) {
        let g_eb = law.map_or(4, |law| law.dtype.element_bytes());
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_grow", [vreg_op("%rd_rth"), imm((dk * g_eb) as u64)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_grow", [vreg_op("%rd_g"), vreg_op("%rd_grow")]));
        emit_strided_u32_loop(&mut body, ("%r_i", "%r_tid", dk, threads), ("L_STG_G", "L_STG_GE", "%p_done"), |body| {
            emit_el_ptr_at(&mut body, "%rd_grow", "%r_i", g_eb);
            match law {
                None => {
                    body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_tmp".into()], addr: ins::Addr::from("%rd_ptr") }));
                    body.emit(Line::scalar(ex2, "%f_tmp", [vreg_op("%f_tmp")]));
                }
                Some(law) => {
                    emit_scalar_load_to_f32(body, "%f_pre", "%rd_ptr", law.dtype);
                    body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_h"), imm((dk * 4) as u64)]));
                    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_gbias"), vreg_op("%rd_off")]));
                    body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_i"), imm(4)]));
                    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ptr"), vreg_op("%rd_off")]));
                    body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_tmp".into()], addr: ins::Addr::from("%rd_ptr") }));
                    body.emit(Line::scalar(Alu::AddF32, "%f_pre", [vreg_op("%f_pre"), vreg_op("%f_tmp")]));
                    emit_gate_law(body, law, "%f_pre", "%f_tmp", ex2);
                }
            }
            body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_i"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_g_base"), vreg_op("%r_soff")]));
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_tmp")], addr: ins::Addr::from("%r_saddr") }));
        });
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
    }
    body.emit(Line::scalar(Alu::MovF32, "%f_beta", [ins::Operand::Imm(ins::Imm::F32(0x3f800000))]));
    if reads_beta {
        match law {
            // The law's step itself, Mamba-2's `dt`.
            Some(GateLaw { write_step: true, .. }) => body.emit(Line::scalar(Alu::MovF32, "%f_beta", [vreg_op("%f_step")])),
            Some(law) => {
                body.emit(Line::scalar(Alu::MulLoU64, "%rd_off", [vreg_op("%rd_rth"), imm((law.dtype.element_bytes()) as u64)]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_beta"), vreg_op("%rd_off")]));
                emit_scalar_load_to_f32(&mut body, "%f_beta", "%rd_ptr", law.dtype);
                emit_sigmoid(&mut body, "%f_beta", ex2);
            }
            None => {
                body.emit(Line::scalar(Alu::ShlB64, "%rd_off", [vreg_op("%rd_rth"), imm(2)]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_beta"), vreg_op("%rd_off")]));
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_beta".into()], addr: ins::Addr::from("%rd_ptr") }));
            }
        }
    }
    // The own write's weight `(q * own)^T ((beta k) c^T)` is `s c`, `s = sum_k (q own)_k (beta k)_k` a head's
    // one sum, the write gate scaling the key before it enters it as the write does.
    if spec.has_own {
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_h"), imm(dk_f32_bytes as u64)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_grow", [vreg_op("%rd_own"), vreg_op("%rd_off")]));
        body.emit(Line::scalar(Alu::MovF32, "%f_sq", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        emit_strided_u32_loop(&mut body, ("%r_i", "%r_tid", dk, threads), ("L_OWN", "L_OWNE", "%p_done"), |body| {
            body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_i"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_q_base"), vreg_op("%r_soff")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_qv".into()], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_k_base"), vreg_op("%r_soff")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_kv".into()], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_i"), imm(4)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_grow"), vreg_op("%rd_off")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_tmp".into()], addr: ins::Addr::from("%rd_ptr") }));
            body.emit(Line::scalar(Alu::MulF32, "%f_qv", [vreg_op("%f_qv"), vreg_op("%f_tmp")]));
            body.emit(Line::scalar(Alu::MulF32, "%f_kv", [vreg_op("%f_kv"), vreg_op("%f_beta")]));
            body.emit(Line::scalar(Alu::FmaF32, "%f_sq", [vreg_op("%f_qv"), vreg_op("%f_kv"), vreg_op("%f_sq")]));
        });
        emit_block_reduce_f32(&mut body, "%f_sq", "%f_own", ReduceOp::Sum, warps, 0, "own");
    }

    // 2c. State update + readout over SMEM-resident state (`state_smem[0..Dk, dv]`) with hoisted
    //     SMEM/GMEM cursors and `ld.shared.v4.f32` `q`/`k`/`g` loads when `dk % 4 == 0`:
    //     - Linear (`!delta_rule`): single SMEM pass updating `H` and accumulating `y0` together.
    //     - Delta (`delta_rule`): Pass 1 reads `vh` (plus `y0` only for `StagedReadout::Before`),
    //       Pass 2 updates `H` and accumulates `y0 = sum(q * H_new)` directly for `StagedReadout::After`.
    let st_row_bytes = u64::from(dv) * u64::from(state_eb);
    let k_unroll: u32 = if dk.is_multiple_of(4) { 4 } else { 1 };
    let q_regs = ["%f_qv0", "%f_qv1", "%f_qv2", "%f_qv3"];
    let k_regs = ["%f_kv0", "%f_kv1", "%f_kv2", "%f_kv3"];
    let g_regs = ["%f_dec0", "%f_dec1", "%f_dec2", "%f_dec3"];
    let load_vec_or_scalar = |body: &mut Vec<Line>, base_off: u32, regs: [&str; 4]| {
        if k_unroll == 4 {
            emit_smem_load_v4_f32(body, "%r_k4", base_off, regs);
        } else {
            body.emit(Line::instruction(Typed::read(ins::Space::Shared, PtxTy::F32, ("%r_k4", base_off), &regs[..1])));
        }
    };
    let emit_load_qkg = |body: &mut Vec<Line>, read_q: bool| {
        if read_q {
            load_vec_or_scalar(body, layout.q_off, q_regs);
        }
        load_vec_or_scalar(body, layout.k_off, k_regs);
        if matches!(req.decay, DecayKind::PerKeyDim) {
            load_vec_or_scalar(body, layout.g_off, g_regs);
        }
    };
    let emit_readout_pre = |body: &mut Vec<Line>, q_reg: &str, dec_r: &str| match spec.readout {
        StagedReadout::Before => body.emit(Line::scalar(Alu::FmaF32, "%f_y0", [vreg_op(q_reg), vreg_op("%f_h"), vreg_op("%f_y0")])),
        StagedReadout::Apart => {
            body.emit(Line::scalar(Alu::MulF32, "%f_tmp", [vreg_op(q_reg), vreg_op(dec_r)]));
            body.emit(Line::scalar(Alu::FmaF32, "%f_y0", [vreg_op("%f_tmp"), vreg_op("%f_h"), vreg_op("%f_y0")]));
        }
        StagedReadout::After => {}
    };
    body.emit(Line::scalar(Alu::MovU32, "%r_col", [vreg_op("%r_tid")]));
    body.emit(Line::Label("L_COL".into()));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_done", [vreg_op("%r_col"), imm(dv as u64)]));
    body.emit(Line::guarded("%p_done", false, Typed::Bra { target: "L_COLE".into() }));
    body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_col"), imm(2)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_v_base"), vreg_op("%r_soff")]));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_vv".into()], addr: ins::Addr::from("%r_saddr") }));

    body.emit(Line::scalar(Alu::MovF32, "%f_y0", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    if req.delta_rule {
        body.emit(Line::scalar(Alu::MovF32, "%f_vh", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        body.emit(Line::scalar(Alu::MovU32, "%r_k", [imm(0)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_k4", [vreg_op("%r_smem_base")]));
        body.emit(Line::scalar(Alu::MulLoU32, "%r_soff", [vreg_op("%r_col"), imm(state_eb.into())]));
    body.emit(Line::scalar(Alu::AddU32, "%r_se", [vreg_op("%r_st_base"), vreg_op("%r_soff")]));
        body.emit(Line::Label("L_P1".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_kdone", [vreg_op("%r_k"), imm(dk as u64)]));
        body.emit(Line::guarded("%p_kdone", false, Typed::Bra { target: "L_P1E".into() }));
        emit_load_qkg(&mut body, spec.readout != StagedReadout::After);
        for u in 0..k_unroll as usize {
            let st_addr = displaced("%r_se", (u64::from(u as u32) * st_row_bytes) as i32);
            let dec_r = if matches!(req.decay, DecayKind::PerKeyDim) { g_regs[u] } else { "%f_g_head" };
            emit_load_f32_at(&mut body, "%f_h", ins::Space::Shared, st_addr.clone(), spec.state_dtype);
            emit_readout_pre(&mut body, q_regs[u], dec_r);
            body.emit(Line::scalar(Alu::MulF32, "%f_tmp", [vreg_op(k_regs[u]), vreg_op(dec_r)]));
            body.emit(Line::scalar(Alu::FmaF32, "%f_vh", [vreg_op("%f_tmp"), vreg_op("%f_h"), vreg_op("%f_vh")]));
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_k4", [vreg_op("%r_k4"), imm((k_unroll * 4).into())]));
    body.emit(Line::scalar(Alu::AddU32, "%r_se", [vreg_op("%r_se"), imm(u64::from(k_unroll) * st_row_bytes)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_k", [vreg_op("%r_k"), imm(k_unroll as u64)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_P1".into() }));
        body.emit(Line::Label("L_P1E".into()));
        body.emit(Line::scalar(Alu::SubF32, "%f_corr", [vreg_op("%f_vv"), vreg_op("%f_vh")]));
    } else {
        body.emit(Line::scalar(Alu::MovF32, "%f_corr", [vreg_op("%f_vv")]));
    }

    body.emit(Line::scalar(Alu::MovU32, "%r_k", [imm(0)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_k4", [vreg_op("%r_smem_base")]));
    body.emit(Line::scalar(Alu::MulLoU32, "%r_soff", [vreg_op("%r_col"), imm(state_eb.into())]));
    body.emit(Line::scalar(Alu::AddU32, "%r_se", [vreg_op("%r_st_base"), vreg_op("%r_soff")]));
    if !spec.last_only {
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_off", [vreg_op("%r_soff")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_sout_t"), vreg_op("%rd_off")]));
    }
    body.emit(Line::Label("L_P2".into()));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_kdone", [vreg_op("%r_k"), imm(dk as u64)]));
    body.emit(Line::guarded("%p_kdone", false, Typed::Bra { target: "L_P2E".into() }));
    emit_load_qkg(&mut body, !req.delta_rule || spec.readout == StagedReadout::After);
    for u in 0..k_unroll as usize {
        let st_off = (u64::from(u as u32) * st_row_bytes) as i32;
        let st_addr = displaced("%r_se", st_off);
        let dec_r = if matches!(req.decay, DecayKind::PerKeyDim) { g_regs[u] } else { "%f_g_head" };
        emit_load_f32_at(&mut body, "%f_h", ins::Space::Shared, st_addr.clone(), spec.state_dtype);
        if !req.delta_rule {
            emit_readout_pre(&mut body, q_regs[u], dec_r);
        }
        // Overflow-safe order (`recurrence.py:323`): `(k * beta) * corr`.
        body.emit(Line::scalar(Alu::MulF32, "%f_wr", [vreg_op(k_regs[u]), vreg_op("%f_beta")]));
        body.emit(Line::scalar(Alu::MulF32, "%f_wr", [vreg_op("%f_wr"), vreg_op("%f_corr")]));
        body.emit(Line::scalar(Alu::FmaF32, "%f_h", [vreg_op("%f_h"), vreg_op(dec_r), vreg_op("%f_wr")]));
        if spec.readout == StagedReadout::After {
            body.emit(Line::scalar(Alu::FmaF32, "%f_y0", [vreg_op(q_regs[u]), vreg_op("%f_h"), vreg_op("%f_y0")]));
        }
        let g_addr = displaced("%rd_ptr", st_off);
        if matches!(spec.state_dtype, ReductionIoDType::Bf16) && spec.stochastic_bf16_state {
            emit_salted_bf16_to_uh0(&mut body, "%f_h", k_regs[u], "%f_vv");
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::U16, src: vec![vreg_op("%uh0")], addr: st_addr }));
            if !spec.last_only {
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::U16, src: vec![vreg_op("%uh0")], addr: g_addr }));
            }
        } else {
            emit_store_f32_at(&mut body, ins::Space::Shared, st_addr, "%f_h", spec.state_dtype);
            if !spec.last_only {
                emit_store_f32_at(&mut body, ins::Space::Global, g_addr, "%f_h", spec.state_dtype);
            }
        }
    }
    body.emit(Line::scalar(Alu::AddU32, "%r_k4", [vreg_op("%r_k4"), imm((k_unroll * 4).into())]));
    body.emit(Line::scalar(Alu::AddU32, "%r_se", [vreg_op("%r_se"), imm(u64::from(k_unroll) * st_row_bytes)]));
    if !spec.last_only {
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ptr"), imm(u64::from(k_unroll) * st_row_bytes)]));
    }
    body.emit(Line::scalar(Alu::AddU32, "%r_k", [vreg_op("%r_k"), imm(k_unroll as u64)]));
    body.emit(Line::instruction(Typed::Bra { target: "L_P2".into() }));
    body.emit(Line::Label("L_P2E".into()));

    if spec.has_own {
        body.emit(Line::scalar(Alu::FmaF32, "%f_y0", [vreg_op("%f_own"), vreg_op("%f_corr"), vreg_op("%f_y0")]));
    }
    if req.has_skip {
        body.emit(Line::scalar(Alu::FmaF32, "%f_y0", [vreg_op("%f_skip"), vreg_op("%f_vv"), vreg_op("%f_y0")]));
    }
    if spec.has_gated_rmsnorm {
        body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_col"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_o_base"), vreg_op("%r_soff")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_y0")], addr: ins::Addr::from("%r_saddr") }));
    } else if spec.has_output {
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_col"), imm(out_eb as u64)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_orow"), vreg_op("%rd_off")]));
        emit_scalar_store_from_f32(&mut body, "%rd_ptr", "%f_y0", spec.out_dtype);
    }
    body.emit(Line::scalar(Alu::AddU32, "%r_col", [vreg_op("%r_col"), imm(threads as u64)]));
    body.emit(Line::instruction(Typed::Bra { target: "L_COL".into() }));
    body.emit(Line::Label("L_COLE".into()));

    // 2d. Optional Fused Gated RMSNorm Epilogue (`gate_after` or `gate_first`).
    if spec.has_gated_rmsnorm {
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        body.emit(Line::scalar(Alu::AddU64, "%rd_zrow", [vreg_op("%rd_z"), vreg_op("%rd_v_off")]));
        body.emit(Line::scalar(Alu::MovF32, "%f_sq", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        emit_strided_u32_loop(&mut body, ("%r_col", "%r_tid", dv, threads), ("L_GN1", "L_GN1E", "%p_done"), |body| {
            body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_col"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_o_base"), vreg_op("%r_soff")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_y0".into()], addr: ins::Addr::from("%r_saddr") }));
            if spec.norm_round_in {
                emit_round_to_io_f32(body, "%f_y0", spec.io_dtype);
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_y0")], addr: ins::Addr::from("%r_saddr") }));
            }
            if spec.gate_first {
                emit_el_ptr_at(&mut body, "%rd_zrow", "%r_col", io_eb);
                emit_scalar_load_to_f32(body, "%f_zv", "%rd_ptr", spec.io_dtype);
                emit_gate_act_f32(body, "%f_zv", "%f_zv", None, spec.gate_activation, req.accurate);
                body.emit(Line::scalar(Alu::MulF32, "%f_y0", [vreg_op("%f_y0"), vreg_op("%f_zv")]));
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_y0")], addr: ins::Addr::from("%r_saddr") }));
            }
            body.emit(Line::scalar(Alu::FmaF32, "%f_sq", [vreg_op("%f_y0"), vreg_op("%f_y0"), vreg_op("%f_sq")]));
        });
        emit_block_reduce_f32(&mut body, "%f_sq", "%f_inv", ReduceOp::Sum, warps, 0, "gn_rms");
        let inv_dv_bits = (1.0f32 / (dv as f32)).to_bits();
        body.emit(Line::scalar(Alu::MulF32, "%f_inv", [vreg_op("%f_inv"), ins::Operand::Imm(ins::Imm::F32(inv_dv_bits))]));
        emit_inverse_norm(&mut body, "%f_inv", "%f_inv", norm_eps_bits, req.accurate);

        emit_strided_u32_loop(&mut body, ("%r_col", "%r_tid", dv, threads), ("L_GN2", "L_GN2E", "%p_done"), |body| {
            body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_col"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_o_base"), vreg_op("%r_soff")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_y0".into()], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::scalar(Alu::MulF32, "%f_y0", [vreg_op("%f_y0"), vreg_op("%f_inv")]));
            emit_el_ptr_at(&mut body, "%rd_ow", "%r_col", ow_eb);
            emit_scalar_load_to_f32(body, "%f_ow", "%rd_ptr", spec.out_weight_dtype);
            if spec.norm_rounded {
                emit_round_to_io_f32(body, "%f_y0", spec.out_dtype);
                emit_round_to_io_f32(body, "%f_ow", spec.out_dtype);
            }
            body.emit(Line::scalar(Alu::MulF32, "%f_y0", [vreg_op("%f_y0"), vreg_op("%f_ow")]));
            if spec.norm_rounded {
                emit_round_to_io_f32(body, "%f_y0", spec.out_dtype);
            }
            if !spec.gate_first {
                emit_el_ptr_at(&mut body, "%rd_zrow", "%r_col", io_eb);
                emit_scalar_load_to_f32(body, "%f_zv", "%rd_ptr", spec.io_dtype);
                emit_gate_act_f32(body, "%f_zv", "%f_zv", None, spec.gate_activation, req.accurate);
                body.emit(Line::scalar(Alu::MulF32, "%f_y0", [vreg_op("%f_y0"), vreg_op("%f_zv")]));
            }
            emit_el_ptr_at(&mut body, "%rd_orow", "%r_col", out_eb);
            emit_scalar_store_from_f32(body, "%rd_ptr", "%f_y0", spec.out_dtype);
        });
    }

    if spec.has_active {
        body.emit(Line::instruction(Typed::Bra { target: "L_STEP_NEXT".into() }));
        body.emit(Line::Label("L_IDLE".into()));
        if !spec.last_only {
            StageTransfer::Store.state(&mut body, "ID", "%rd_sout_t", state_elems, state_eb, threads);
        }
        if spec.has_output {
            body.emit(Line::scalar(Alu::MovF32, "%f_y0", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            emit_strided_u32_loop(&mut body, ("%r_col", "%r_tid", dv, threads), ("L_ID_O", "L_ID_OE", "%p_done"), |body| {
                emit_el_ptr_at(&mut body, "%rd_orow", "%r_col", out_eb);
                emit_scalar_store_from_f32(body, "%rd_ptr", "%f_y0", spec.out_dtype);
            });
        }
        if has_conv && !spec.last_only {
            StageTransfer::Store.history(&mut body, "ID", "%rd_hout_t", &streams, (hist_len, total_conv_c, hist_eb), threads);
        }
    }

    body.emit(Line::Label("L_STEP_NEXT".into()));
    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
    body.emit(Line::scalar(Alu::AddU32, "%r_t", [vreg_op("%r_t"), imm(1)]));
    body.emit(Line::instruction(Typed::Bra { target: "L_STEP_LOOP".into() }));

    // 3. With `last_only`, the state and history the last token left, out of shared memory once (the loop's
    // last `bar.sync` has made every thread's writes visible).
    body.emit(Line::Label("L_DONE".into()));
    if spec.last_only {
        body.emit(Line::scalar(Alu::AddU64, "%rd_sout_t", [vreg_op("%rd_sout"), vreg_op("%rd_s_off")]));
        StageTransfer::Store.state(&mut body, "FIN", "%rd_sout_t", state_elems, state_eb, threads);
        if has_conv {
            body.emit(Line::scalar(Alu::AddU64, "%rd_hout_t", [vreg_op("%rd_hout"), vreg_op("%rd_h_row")]));
            StageTransfer::Store.history(&mut body, "FIN", "%rd_hout_t", &streams, (hist_len, total_conv_c, hist_eb), threads);
        }
    }

    emit_pdl_exit(&mut body, req.uses_pdl);

    let reg_decls = vec![
        PtxRegDecl::named(
            PtxType::Pred,
            &[
                "%p_oob", "%p_wqk", "%p_done", "%p_sdone", "%p_kdone", "%p_act", "%p_fin",
                "%p_sig_zero", "%p_lane0", "%p_w0", "%p_inw",
            ],
        ),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::B16, &["%h0"]),
        PtxRegDecl::named(PtxType::B32, &["%b_shfl_in", "%b_shfl_out", "%b_cp0", "%b_cp1", "%b_cp2", "%b_cp3"]),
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
                "%f_nh", "%f_qv", "%f_kv", "%f_vv", "%f_dec", "%f_h", "%f_y0", "%f_vh",
                "%f_qv0", "%f_qv1", "%f_qv2", "%f_qv3",
                "%f_kv0", "%f_kv1", "%f_kv2", "%f_kv3",
                "%f_dec0", "%f_dec1", "%f_dec2", "%f_dec3",
                "%f_corr", "%f_wr", "%f_sq", "%f_sqk", "%f_inv", "%f_invk", "%f_zv", "%f_ow",
                "%f_sig_tmp", "%f_one_m_sig", "%f_shfl", "%f_wacc", "%f_own", "%f_pre", "%f_gbias",
            ],
        ),
        PtxRegDecl::named(PtxType::F32, &GATE_LAW_F32),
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
        // Unequal Q and K norms (`||q|| = 16`, `||k|| = 0.5`) with `q_scale = 0.35 != 1.0`: verifies
        // batched Q/K L2 normalization keeps independent inverse norms (`%f_inv` vs `%f_invk`).
        let mut unequal = staged_spec(F32, F32, DecayKind::PerHead, true, (2, 2, 8, 8, 0));
        unequal.qk_l2norm = true;
        unequal.q_scale_bits = 0.35f32.to_bits();
        let mut u_case = Staged::new(unequal, 1, 2);
        u_case.stream[0].fill(4.0);
        u_case.stream[1].fill(0.125);
        let (u_want_out, u_want_st) = u_case.reference();
        let (u_got_out, u_got_st) = u_case.run();
        for (i, (got, want)) in u_got_out.iter().zip(&u_want_out).enumerate() {
            assert!((got - want).abs() <= 1e-4 * want.abs().max(1.0), "unequal qk out[{i}] {got} != {want}");
        }
        for (i, (got, want)) in u_got_st.iter().zip(&u_want_st).enumerate() {
            assert!((got - want).abs() <= 1e-4 * want.abs().max(1.0), "unequal qk st[{i}] {got} != {want}");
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

        // 4. Held `StepStripe` rebases `%rd_ptr` cleanly on >2 GiB states (`dk=64, dv=12,582,912`)
        //    so every PTX `[%rd_ptr + imm]` fits signed 32-bit `i32` while reaching exact addresses.
        let big_facts = NvidiaTargetFacts::for_sm(TargetSm::Sm103a).unwrap();
        let big_req = RecurrencePlanRequest {
            kind: RecurrenceKernelKind::RecurrentStep,
            dtype: MmaDType::Bf16,
            delta_rule: true,
            key_dim: 64,
            value_dim: 12_582_912,
            requested_value_block: 12_582_912,
            ..base_req
        };
        let big_spec = RecurrenceStepSpec {
            target_sm: TargetSm::Sm103a,
            io_dtype: ReductionIoDType::Bf16,
            req: big_req,
            has_active: false,
        };
        let big_stripe = StepStripe::new(big_spec, big_facts, 128);
        assert!(big_stripe.registers > 0);
        let row_step = u64::from(big_stripe.rows) * u64::from(big_req.value_dim) * 4;
        let tail_bytes = u64::from((big_stripe.vec - 1) * 4);
        let (mut base, mut running, mut rebases) = (0u64, 0u64, 0u32);
        for step in 0..big_stripe.registers {
            let want = u64::from(step) * row_step;
            let (rebase, disp) = step_gmem_disp(&mut base, want, tail_bytes);
            if let Some(d) = rebase {
                running += d;
                rebases += 1;
            }
            assert!(disp >= 0);
            assert!(i64::from(disp) + (tail_bytes as i64) <= i64::from(i32::MAX));
            assert_eq!(running + disp as u64, want);
        }
        assert!(rebases >= 1, "3 GiB held state must rebase %rd_ptr past i32::MAX");
    }

    #[test]
    fn step_vectorized_v4_matches_unaligned_pool_odd_dv_and_f64() {
        use crate::codegen::machine::launch::{read_f32s, run_ptx_grid, s32_bytes};
        use crate::codegen::tma::BufferContract;

        let sm = TargetSm::Sm103a;
        let facts = NvidiaTargetFacts::for_sm(sm).unwrap();
        let rbf16 = |x: f32| bf16_to_f32(f32_to_bf16(x));
        let prepend = |shift: usize, data: &[u8]| {
            let mut out = vec![0xFFu8; shift];
            out.extend_from_slice(data);
            out
        };
        let buf_p = |idx: usize, sh: usize| if sh > 0 { ParamVal::BufFrom(idx, sh) } else { ParamVal::Buf(idx) };
        let mk_spec = |kind: RecurrenceKernelKind,
                       io_dtype: ReductionIoDType,
                       decay: DecayKind,
                       (batch, heads, dk, dv): (usize, usize, usize, usize),
                       has_skip: bool,
                       has_active: bool| RecurrenceStepSpec {
            target_sm: sm,
            io_dtype,
            has_active,
            req: RecurrencePlanRequest {
                kind, dtype: io_dtype.to_mma_dtype(), decay, delta_rule: true,
                batch: batch as u32, seq_len: 1, num_heads: heads as u32, key_dim: dk as u32,
                value_dim: dv as u32, conv_width: 0, has_bias: false, has_silu: false,
                has_state_in: true, has_state_out: true, has_skip, accurate: false,
                uses_pdl: false, requested_chunk_size: 1, requested_value_block: dv as u32,
            },
        };

        // 1. `RecurrentStep` (BF16 + F32 `Dv=64` vectorized `v4.f32`, plus BF16 odd `Dv=65` scalar
        //    fallback; PerKeyDim delta + skip + active mask): aligned `LDG.E.128`/`STG.E.128` matches
        //    independent input/output unaligned shifts bit-for-bit and matches float64 reference.
        for (io_dt, dv) in [
            (ReductionIoDType::Bf16, 64usize),
            (ReductionIoDType::F32, 64usize),
            (ReductionIoDType::Bf16, 65usize),
        ] {
            let (batch, heads, dk) = (2usize, 2usize, 64usize);
            let spec = mk_spec(RecurrenceKernelKind::RecurrentStep, io_dt, DecayKind::PerKeyDim, (batch, heads, dk, dv), true, true);
            let k = emit_recurrence_step_ptx_with_facts(spec, facts).unwrap();
            let quant = |x: f32| if io_dt == ReductionIoDType::Bf16 { rbf16(x) } else { x };
            let to_io = |xs: &[f32]| if io_dt == ReductionIoDType::Bf16 { bf16_bytes(xs) } else { f32_bytes(xs) };
            let from_io = |bs: &[u8]| if io_dt == ReductionIoDType::Bf16 { read_bf16s(bs) } else { read_f32s(bs) };
            let io_buf = io_to_buffer_dtype(io_dt);
            let launch = k
                .formal_abi
                .eval_launch(
                    sm,
                    &[
                        BufferContract { dtype: io_buf, rank: 3, dims: [batch as u64, heads as u64, dk as u64, 1, 1] },
                        BufferContract { dtype: io_buf, rank: 3, dims: [batch as u64, heads as u64, dk as u64, 1, 1] },
                        BufferContract { dtype: io_buf, rank: 3, dims: [batch as u64, heads as u64, dv as u64, 1, 1] },
                        BufferContract { dtype: BufferDType::F32, rank: 4, dims: [batch as u64, heads as u64, dk as u64, dv as u64, 1] },
                        BufferContract { dtype: BufferDType::F32, rank: 3, dims: [batch as u64, heads as u64, dk as u64, 1, 1] },
                        BufferContract { dtype: BufferDType::F32, rank: 2, dims: [batch as u64, heads as u64, 1, 1, 1] },
                        BufferContract { dtype: BufferDType::F32, rank: 1, dims: [heads as u64, 1, 1, 1, 1] },
                        BufferContract { dtype: BufferDType::U8, rank: 1, dims: [batch as u64, 1, 1, 1, 1] },
                    ],
                    &[
                        BufferContract { dtype: io_buf, rank: 3, dims: [batch as u64, heads as u64, dv as u64, 1, 1] },
                        BufferContract { dtype: BufferDType::F32, rank: 4, dims: [batch as u64, heads as u64, dk as u64, dv as u64, 1] },
                    ],
                    &[],
                    None,
                )
                .unwrap();

            let q: Vec<f32> = (0..batch * heads * dk).map(|i| quant((((i * 7 + 3) % 13) as f32 - 6.0) * 0.08)).collect();
            let kv: Vec<f32> = (0..batch * heads * dk).map(|i| quant((((i * 5 + 1) % 11) as f32 - 5.0) * 0.08)).collect();
            let v: Vec<f32> = (0..batch * heads * dv).map(|i| quant((((i * 11 + 2) % 15) as f32 - 7.0) * 0.09)).collect();
            let st_in: Vec<f32> = (0..batch * heads * dk * dv).map(|i| (((i * 13 + 7) % 19) as f32 - 9.0) * 0.04).collect();
            let g: Vec<f32> = (0..batch * heads * dk).map(|i| -(((i % 9) + 1) as f32) * 0.08).collect();
            let beta: Vec<f32> = (0..batch * heads).map(|i| 0.25 + 0.15 * (i as f32)).collect();
            let skip: Vec<f32> = (0..heads).map(|h| 0.2 - 0.35 * (h as f32)).collect();
            let active = vec![1u8, 0u8];

            let run_one = |sin_sh: usize, sout_sh: usize, v_sh: usize, o_sh: usize| {
                let res = run_ptx_grid(
                    &k.ptx_text,
                    [launch.grid()[0], launch.grid()[1]],
                    k.threads_per_block,
                    k.smem_bytes,
                    &[
                        ("p_q", ParamVal::Buf(0)), ("p_k", ParamVal::Buf(1)),
                        ("p_v", buf_p(2, v_sh)), ("p_state_in", buf_p(3, sin_sh)),
                        ("p_g", ParamVal::Buf(4)), ("p_beta", ParamVal::Buf(5)),
                        ("p_skip", ParamVal::Buf(6)), ("p_active", ParamVal::Buf(7)),
                        ("p_out", buf_p(8, o_sh)), ("p_state_out", buf_p(9, sout_sh)),
                        ("p_batch", ParamVal::U32(batch as u32)),
                    ],
                    vec![
                        to_io(&q), to_io(&kv), prepend(v_sh, &to_io(&v)),
                        prepend(sin_sh, &f32_bytes(&st_in)), f32_bytes(&g),
                        f32_bytes(&beta), f32_bytes(&skip), active.clone(),
                        prepend(o_sh, &vec![0xAAu8; batch * heads * dv * io_dt.element_bytes() as usize]),
                        prepend(sout_sh, &vec![0xAAu8; batch * heads * dk * dv * 4]),
                    ],
                );
                (res.buffers[8][o_sh..].to_vec(), res.buffers[9][sout_sh..].to_vec())
            };
            let io_sh = io_dt.element_bytes() as usize;
            let (out_al, st_al) = run_one(0, 0, 0, 0);
            if dv.is_multiple_of(4) {
                for (sin_sh, sout_sh, v_sh, o_sh) in [(4, 0, io_sh, 0), (0, 4, 0, io_sh)] {
                    let (out_un, st_un) = run_one(sin_sh, sout_sh, v_sh, o_sh);
                    assert_eq!(out_al, out_un, "{io_dt:?} dv={dv} shifts=({sin_sh},{sout_sh},{v_sh},{o_sh}) out mismatch");
                    assert_eq!(st_al, st_un, "{io_dt:?} dv={dv} shifts=({sin_sh},{sout_sh},{v_sh},{o_sh}) state mismatch");
                }
            }

            let got_out = from_io(&out_al);
            let got_st = read_f32s(&st_al);
            let tol = if io_dt == ReductionIoDType::Bf16 { 1.5e-2 } else { 1e-4 };
            for (b, &act) in active.iter().enumerate() {
                for (h, &sk) in skip.iter().enumerate() {
                    let bh = b * heads + h;
                    for j in 0..dv {
                        if act == 0 {
                            assert_eq!(got_out[bh * dv + j], 0.0);
                            for i in 0..dk {
                                let idx = (bh * dk + i) * dv + j;
                                assert_eq!(got_st[idx], st_in[idx]);
                            }
                            continue;
                        }
                        let mut vhat = 0.0f64;
                        let mut h_dec = vec![0.0f64; dk];
                        for i in 0..dk {
                            let hd = f64::from(st_in[(bh * dk + i) * dv + j]) * f64::from(g[bh * dk + i]).exp2();
                            h_dec[i] = hd;
                            vhat += f64::from(kv[bh * dk + i]) * hd;
                        }
                        let dval = (f64::from(v[bh * dv + j]) - vhat) * f64::from(beta[bh]);
                        let mut y = f64::from(sk) * f64::from(v[bh * dv + j]);
                        for i in 0..dk {
                            let hn = h_dec[i] + f64::from(kv[bh * dk + i]) * dval;
                            let idx = (bh * dk + i) * dv + j;
                            assert!(
                                (f64::from(got_st[idx]) - hn).abs() <= 2e-4 * hn.abs().max(1.0),
                                "{io_dt:?} dv={dv} st[{idx}] got={} want={hn}",
                                got_st[idx]
                            );
                            y += f64::from(q[bh * dk + i]) * hn;
                        }
                        let go = f64::from(got_out[bh * dv + j]);
                        assert!(
                            (go - y).abs() <= tol * y.abs().max(1.0),
                            "{io_dt:?} dv={dv} out[{bh},{j}] got={go} want={y}"
                        );
                    }
                }
            }
        }

        // 2. Vectorized `v4.f32` `RecurrentStepPool` (fork `src=[0,0], dst=[0,1]` + untouched slot 2)
        //    aligned vs independent `+4B` input/output shifts parity.
        {
            let (batch, slots, heads, dk, dv) = (2usize, 3usize, 1usize, 16usize, 16usize);
            let spec = mk_spec(RecurrenceKernelKind::RecurrentStepPool, ReductionIoDType::Bf16, DecayKind::PerHead, (batch, heads, dk, dv), false, false);
            let k = emit_recurrence_step_pool_ptx_with_facts(spec, facts).unwrap();
            let launch = k
                .formal_abi
                .eval_launch(
                    sm,
                    &[
                        BufferContract { dtype: BufferDType::Bf16, rank: 3, dims: [batch as u64, 1, dk as u64, 1, 1] },
                        BufferContract { dtype: BufferDType::Bf16, rank: 3, dims: [batch as u64, 1, dk as u64, 1, 1] },
                        BufferContract { dtype: BufferDType::Bf16, rank: 3, dims: [batch as u64, 1, dv as u64, 1, 1] },
                        BufferContract { dtype: BufferDType::F32, rank: 4, dims: [slots as u64, 1, dk as u64, dv as u64, 1] },
                        BufferContract { dtype: BufferDType::S32, rank: 1, dims: [batch as u64, 1, 1, 1, 1] },
                        BufferContract { dtype: BufferDType::S32, rank: 1, dims: [batch as u64, 1, 1, 1, 1] },
                        BufferContract { dtype: BufferDType::F32, rank: 2, dims: [batch as u64, 1, 1, 1, 1] },
                        BufferContract { dtype: BufferDType::F32, rank: 2, dims: [batch as u64, 1, 1, 1, 1] },
                    ],
                    &[
                        BufferContract { dtype: BufferDType::Bf16, rank: 3, dims: [batch as u64, 1, dv as u64, 1, 1] },
                        BufferContract { dtype: BufferDType::F32, rank: 4, dims: [slots as u64, 1, dk as u64, dv as u64, 1] },
                    ],
                    &[],
                    None,
                )
                .unwrap();
            let q: Vec<f32> = (0..batch * dk).map(|i| rbf16(((i % 7) as f32 - 3.0) * 0.1)).collect();
            let kv: Vec<f32> = (0..batch * dk).map(|i| rbf16(((i % 5) as f32 - 2.0) * 0.1)).collect();
            let v: Vec<f32> = (0..batch * dv).map(|i| rbf16(((i % 9) as f32 - 4.0) * 0.1)).collect();
            let pool: Vec<f32> = (0..slots * dk * dv).map(|i| ((i % 11) as f32 - 5.0) * 0.05).collect();
            let run_pool = |sin_sh: usize, sout_sh: usize| {
                let res = run_ptx_grid(
                    &k.ptx_text,
                    [launch.grid()[0], launch.grid()[1]],
                    k.threads_per_block,
                    k.smem_bytes,
                    &[
                        ("p_q", ParamVal::Buf(0)), ("p_k", ParamVal::Buf(1)),
                        ("p_v", ParamVal::Buf(2)), ("p_state_in", buf_p(3, sin_sh)),
                        ("p_src_slots", ParamVal::Buf(4)), ("p_dst_slots", ParamVal::Buf(5)),
                        ("p_g", ParamVal::Buf(6)), ("p_beta", ParamVal::Buf(7)),
                        ("p_out", ParamVal::Buf(8)), ("p_state_out", buf_p(9, sout_sh)),
                        ("p_batch", ParamVal::U32(batch as u32)), ("p_num_slots", ParamVal::U32(slots as u32)),
                    ],
                    vec![
                        bf16_bytes(&q),
                        bf16_bytes(&kv),
                        bf16_bytes(&v),
                        prepend(sin_sh, &f32_bytes(&pool)),
                        s32_bytes(&[0, 0]),
                        s32_bytes(&[0, 1]),
                        f32_bytes(&[-0.2, -0.3]),
                        f32_bytes(&[0.4, 0.6]),
                        vec![0xAAu8; batch * dv * 2],
                        prepend(sout_sh, &vec![0xAAu8; slots * dk * dv * 4]),
                    ],
                );
                (res.buffers[8].clone(), res.buffers[9][sout_sh..].to_vec())
            };
            let (po_al, ps_al) = run_pool(0, 0);
            for (sin_sh, sout_sh) in [(4, 0), (0, 4)] {
                let (po_un, ps_un) = run_pool(sin_sh, sout_sh);
                assert_eq!(po_al, po_un, "pool v4 shifts=({sin_sh},{sout_sh}) out mismatch");
                assert_eq!(ps_al, ps_un, "pool v4 shifts=({sin_sh},{sout_sh}) state mismatch");
            }
            let slot2 = &read_f32s(&ps_al)[2 * dk * dv..];
            assert_eq!(slot2, &pool[2 * dk * dv..], "untouched pool slot 2 must be preserved");
        }
    }
}
