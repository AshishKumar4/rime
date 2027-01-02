//! Stage 4 Fused Vocab-Tiled Linear Cross-Entropy (`linear_ce` + deterministic `linear_ce_merge`)
//! Direct PTX Emitters across ALL NVIDIA GPU families (`sm_80`..`sm_120a`, `#![forbid(unsafe_code)]`).
//!
//! Computes exact online-softmax tile summaries `(out_m, out_l, out_t, out_r[, out_b])` of shape
//! `[ceil(V / tile_n), M]` directly from tensor-core accumulators WITHOUT materializing `[M, V]`
//! logits in HBM:
//! - Blackwell DC (`sm_100a`/`sm_103a`): `tcgen05.mma.cta_group::1` + TMEM `32×32b` 1-thread-per-row
//!   ZERO-shuffle 2-pass online softmax directly from on-chip TMEM (16 cols/chunk -> 0 spills even
//!   at `tile_n = 256`).
//! - Hopper (`sm_90a`): warp-specialized TMA + `wgmma.mma_async` + 4-lane butterfly shuffle
//!   online softmax with exact NaN-first / smallest-index tie-breaking.
//! - Blackwell Consumer (`sm_120a`) & Ampere/Ada (`sm_80`/`86`/`89`): `2×2` warp-grid `mma.sync`
//!   + 4-lane butterfly reduction + SMEM two-half merge (reusing `smem_pool`, zero extra SMEM).
//! - Companion `emit_linear_ce_merge_ptx`: merges `[col_tiles, M]` summaries into exact per-row
//!   `(loss, peak, l, rest[, best])` of shape `[M]`, handling out-of-range/padded targets cleanly.

use crate::codegen::inst::{PtxStmt as Line, PtxInst as Typed, ScalarOp as Alu, self as ins, register as vreg_op, immediate as imm, EmitPtx as _};
use crate::codegen::ir::PtxType as PtxTy;
use crate::codegen::cute::schedule::builder::block_kernel;
use rime_facts::TargetSm;

use crate::codegen::abi::{
    DimConstraint, FormalBufferSpec, FormalKernelAbi, FormalParamRole, GridDimRule,
    ScalarParamRule, derive_expected_tma_spec, dtype_bit, mma_dtype_mask,
};
use crate::codegen::certify::{EmitError, certify_kernel};
use crate::codegen::cute::{
    self, CopyAtom, MmaAtom, Tcgen05A, Tcgen05LdShape, Tcgen05Operands, TmaClusterMode,
    TmaCopyMode, WgmmaA,
};
use crate::codegen::prefetch::{
    Copies, SplitBarriers, StepRing, emit_producer, emit_shared_ring, emit_split_ring,
    insert_tmem_free, one_tile, with_ring_registers,
};
use crate::codegen::gemm::ring::{
    BlackwellWarpSmem, WsRing, emit_blackwell_smem_coalesced_stores,
};
use crate::codegen::sync_check::Ring;
use crate::codegen::ratchet::Emitter;
use crate::codegen::gemm::epilogue::{
    GemmAbiBuilder, PlannedGemmKernel, StageLayout, TileRowSource, blackwell_half_smem_stages,
    blackwell_min_cta_per_sm, emit_kbytes_from_k, emit_load_tma_or_ptr, emit_mma_sync_quad,
    emit_pdl_barrier_exit, emit_pdl_consumer_exit, emit_stage_rowmajor_tile_to_smem, gemm_buf_1d,
    gemm_buf_2d, legalize_gemm_aux_request, legalize_gemm_isa_request,
    tcgen05_tile_spec,
};
use crate::codegen::rows::primitives::emit_round_to_io_f32;
use crate::codegen::gemm::plan::{
    GemmKernelKind, GemmLaunchPlan, GemmOutputDType, GemmPlanError, GemmPlanRequest,
    derive_gemm_plan,
};
use crate::codegen::gemm::staging::{Staging, stage_atom_bytes, stage_lbo_sbo};
use crate::codegen::ir::{
    GeneratedKernel, MmaDType, PtxKernel, PtxParam, PtxRegDecl, PtxType,
    SwizzleMode, emit_tcgen05_local_row_map, encode_smem_matrix_desc, encode_tcgen05_smem_desc,
    hopper_setmaxnreg_budgets,
};
use crate::codegen::legalize::{IsaRequest, ProductPath, NvidiaTargetFacts};
use crate::codegen::reduction::ReductionIoDType;
use crate::codegen::tma::{BufferDType, emit_tma_swizzle, tma_atom_bytes, tma_atom_subtile_offset};

/// Complete specification for Stage 4 vocab-tiled fused `linear_ce` forward & merge kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LinearCeSpec {
    pub target_sm: TargetSm,
    pub req: GemmPlanRequest,
    /// When true, rounds each raw FP32 dot product to the input compute dtype (`bf16`/`f16`)
    /// before adding optional `bias[V]` and running online softmax / `argmax`.
    pub round_logits: bool,
    /// When true, emits `out_b[col_tiles, M]` (`S32`) in forward and `out_best[M]` (`S32`) in
    /// merge with exact NaN-first / smallest-index tie-breaking.
    pub emit_best: bool,
    /// Merge only: when `false` (default), out-of-range targets (`< 0 || >= V`) emit `loss = 0.0`;
    /// when `true`, out-of-range targets emit `loss = peak + log(mass)` (matching `label_logit = 0`).
    pub keep_oob_logsumexp: bool,
    /// Forward only: when true, also stores each logit as its softmax reads it (after `round_logits` and
    /// `bias`) in the input dtype, `out_z[M, V]` after the summaries: a head whose logits a backward or a
    /// distillation reads again writes them once beside their terms, never reduced from them after.
    pub store_logits: bool,
}

fn mma_to_round_io(dtype: MmaDType) -> ReductionIoDType {
    match dtype {
        MmaDType::Bf16 => ReductionIoDType::Bf16,
        MmaDType::F16 => ReductionIoDType::F16,
        _ => ReductionIoDType::F32,
    }
}

/// Emits associative, deterministic NaN-first + smallest-index-first `(m, best)` update from
/// candidate `(val_reg, col_reg)` into `(m_reg, best_reg)`.
///
/// Scratch predicates: `%p_vnan`, `%p_mnan`, `%p_mok`, `%p_gt`, `%p_eq`, `%p_clt`, `%p_take`,
/// `%p_bnan`.
#[allow(clippy::too_many_arguments)]
fn emit_nan_first_max_update(
    body: &mut Vec<String>,
    val_reg: &str,
    col_reg: &str,
    m_reg: &str,
    best_reg: &str,
    track_best: bool,
) {
    body.emit(Line::scalar(Alu::SetpNanF32, "%p_vnan", [vreg_op(val_reg), vreg_op(val_reg)]));
    body.emit(Line::scalar(Alu::SetpEqF32, "%p_mok", [vreg_op(m_reg), vreg_op(m_reg)]));
    body.emit(Line::scalar(Alu::SetpGtF32, "%p_gt", [vreg_op(val_reg), vreg_op(m_reg)]));
    if track_best {
        body.emit(Line::scalar(Alu::SetpEqF32, "%p_eq", [vreg_op(val_reg), vreg_op(m_reg)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_clt", [vreg_op(col_reg), vreg_op(best_reg)]));
        body.emit(Line::scalar(Alu::AndPred, "%p_eq", [vreg_op("%p_eq"), vreg_op("%p_clt")]));
        body.emit(Line::scalar(Alu::OrPred, "%p_gt", [vreg_op("%p_gt"), vreg_op("%p_eq")]));
        body.emit(Line::scalar(Alu::OrPred, "%p_take", [vreg_op("%p_gt"), vreg_op("%p_vnan")]));
        body.emit(Line::scalar(Alu::AndPred, "%p_take", [vreg_op("%p_take"), vreg_op("%p_mok")]));
        body.emit(Line::scalar(Alu::SetpNanF32, "%p_mnan", [vreg_op(m_reg), vreg_op(m_reg)]));
        body.emit(Line::scalar(Alu::AndPred, "%p_bnan", [vreg_op("%p_vnan"), vreg_op("%p_mnan")]));
        body.emit(Line::scalar(Alu::AndPred, "%p_bnan", [vreg_op("%p_bnan"), vreg_op("%p_clt")]));
        body.emit(Line::scalar(Alu::OrPred, "%p_take", [vreg_op("%p_take"), vreg_op("%p_bnan")]));
        body.emit(Line::scalar(Alu::SelpF32, m_reg, [vreg_op(val_reg), vreg_op(m_reg), vreg_op("%p_take")]));
        body.emit(Line::scalar(Alu::SelpU32, best_reg, [vreg_op(col_reg), vreg_op(best_reg), vreg_op("%p_take")]));
    } else {
        body.emit(Line::scalar(Alu::OrPred, "%p_take", [vreg_op("%p_gt"), vreg_op("%p_vnan")]));
        body.emit(Line::scalar(Alu::AndPred, "%p_take", [vreg_op("%p_take"), vreg_op("%p_mok")]));
        body.emit(Line::scalar(Alu::SelpF32, m_reg, [vreg_op(val_reg), vreg_op(m_reg), vreg_op("%p_take")]));
    }
}

/// Emits `dst = exp(val - m)` with exact `-inf - (-inf) -> 0` guard (preserving NaN propagation).
fn emit_safe_exp_diff_f32(
    body: &mut Vec<String>,
    dst: &str,
    val: &str,
    m: &str,
    accurate: bool,
) {
    let ex2 = if accurate {
        "ex2.approx.f32"
    } else {
        "ex2.approx.ftz.f32"
    };
    body.push(format!("sub.f32 %f_diff, {val}, {m};"));
    body.push(format!("setp.eq.f32 %p_ninf, {m}, 0fFF800000;"));
    body.emit(Line::scalar(Alu::SelpF32, "%f_diff", [ins::Operand::Imm(ins::Imm::F32(0xFF800000)), vreg_op("%f_diff"), vreg_op("%p_ninf")]));
    body.emit(Line::scalar(Alu::MulF32, "%f_diff", [vreg_op("%f_diff"), ins::Operand::Imm(ins::Imm::F32(0x3FB8AA3B))])); // log2(e)
    body.push(format!("{ex2} {dst}, %f_diff;"));
}

/// Emits 2-step 4-lane warp butterfly reduction (`delta = 2, 1`) for `(m_reg, best_reg)`.
fn emit_quadlane_max_reduce(
    body: &mut Vec<String>,
    m_reg: &str,
    best_reg: &str,
    track_best: bool,
) {
    for delta in [2u32, 1] {
        body.emit(Line::scalar(Alu::MovB32, "%b_si", [vreg_op(m_reg)]));
        body.push(format!(
            "shfl.sync.bfly.b32 %b_so, %b_si, {delta}, 31, 0xffffffff;"
        ));
        body.emit(Line::scalar(Alu::MovB32, "%f_shfl", [vreg_op("%b_so")]));
        if track_best {
            body.emit(Line::scalar(Alu::MovB32, "%b_si", [vreg_op(best_reg)]));
            body.push(format!(
                "shfl.sync.bfly.b32 %b_so, %b_si, {delta}, 31, 0xffffffff;"
            ));
            body.emit(Line::scalar(Alu::MovB32, "%r_shfl", [vreg_op("%b_so")]));
        }
        emit_nan_first_max_update(body, "%f_shfl", "%r_shfl", m_reg, best_reg, track_best);
    }
}

/// Emits 2-step 4-lane warp butterfly sum (`delta = 2, 1`) on FP32 register `reg`.
fn emit_quadlane_sum_f32(body: &mut Vec<String>, reg: &str) {
    for delta in [2u32, 1] {
        body.push(format!("mov.b32 %b_si, {reg};"));
        body.push(format!(
            "shfl.sync.bfly.b32 %b_so, %b_si, {delta}, 31, 0xffffffff;"
        ));
        body.emit(Line::scalar(Alu::MovB32, "%f_shfl", [vreg_op("%b_so")]));
        body.push(format!("add.f32 {reg}, {reg}, %f_shfl;"));
    }
}

/// Emits optional `round_logits` + optional `bias[col]` onto `z_reg` (caller guarantees `col < V`).
fn emit_logit_post_f32(
    body: &mut Vec<String>,
    z_reg: &str,
    col_reg: &str,
    round_io: Option<ReductionIoDType>,
    has_bias: bool,
) {
    if let Some(io) = round_io {
        emit_round_to_io_f32(body, z_reg, io);
    }
    if has_bias {
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op(col_reg), imm(4)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op("%rd_bias"), vreg_op("%rd_ep_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_ep_tmp".into()], addr: ins::Addr::from("%rd_ep_ptr") }));
        body.emit(Line::scalar(Alu::AddF32, z_reg, [vreg_op(z_reg), vreg_op("%f_ep_tmp")]));
    }
}

/// Emits the store of logit `z_reg` (FP32, as the softmax reads it) at `out_z[row * V + col]` in the input
/// dtype `dtype` (`LinearCeSpec::store_logits`), rounded once where narrower (a rounded logit exactly).
fn emit_store_logit(body: &mut Vec<String>, z_reg: &str, row_reg: &str, col_reg: &str, dtype: MmaDType) {
    let (bytes_log2, convert, store) = match dtype {
        MmaDType::Bf16 => (1, Some("cvt.rn.bf16.f32"), "st.global.b16"),
        MmaDType::F16 => (1, Some("cvt.rn.f16.f32"), "st.global.b16"),
        _ => (2, None, "st.global.f32"),
    };
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op(row_reg), vreg_op("%r_V")]));
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ep_ptr", [vreg_op(col_reg)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), vreg_op("%rd_ep_ptr")]));
    body.push(format!("shl.b64 %rd_ep_off, %rd_ep_off, {bytes_log2};"));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op("%rd_out_z"), vreg_op("%rd_ep_off")]));
    match convert {
        Some(cvt) => {
            body.push(format!("{cvt} %h0, {z_reg};"));
            body.push(format!("{store} [%rd_ep_ptr], %h0;"));
        }
        None => body.push(format!("{store} [%rd_ep_ptr], {z_reg};")),
    }
}

/// Emits the store of a tcgen05 thread's chunk of `count` logits (`%f0`..`%f{count-1}`, `count` a multiple
/// of 8, its row `%r_grow`'s columns `%r_bcol + %r_off` on, `LinearCeSpec::store_logits`): contiguous 16-byte
/// vector stores where the whole chunk lies within `V` and every row starts on 16 bytes (`V` a multiple of 8),
/// else each column within `V` alone.
fn emit_store_logit_chunk(body: &mut Vec<String>, dtype: MmaDType, count: u32, known_full: bool, tag: &str) {
    body.emit(Line::scalar(Alu::AddU32, "%r_zcol", [vreg_op("%r_bcol"), vreg_op("%r_ch_off")]));
    if known_full {
        body.emit(Line::scalar(Alu::AndB32, "%r_zal", [vreg_op("%r_V"), imm(7)]));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_zv", [vreg_op("%r_zal"), imm(0)]));
        body.emit(Line::guarded("%p_zv", true, Typed::Bra { target: format!("L_Z_SCALAR_{tag}") }));
        let narrow = match dtype {
            MmaDType::Bf16 => Some("cvt.rn.bf16x2.f32"),
            MmaDType::F16 => Some("cvt.rn.f16x2.f32"),
            _ => None,
        };
        let bytes_log2 = if narrow.is_some() { 1 } else { 2 };
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op("%r_grow"), vreg_op("%r_V")]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ep_ptr", [vreg_op("%r_zcol")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), vreg_op("%rd_ep_ptr")]));
        body.push(format!("shl.b64 %rd_ep_off, %rd_ep_off, {bytes_log2};"));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op("%rd_out_z"), vreg_op("%rd_ep_off")]));
        for g in 0..count / 8 {
            let base = g * 8;
            match narrow {
                Some(cvt) => {
                    for pair in 0..4u32 {
                        body.push(format!("{cvt} %r_zp{pair}, %f{}, %f{};", base + 2 * pair + 1, base + 2 * pair));
                    }
                    let boff = g * 16;
                    let addr = if boff == 0 { "[%rd_ep_ptr]".into() } else { format!("[%rd_ep_ptr + {boff}]") };
                    body.push(format!("st.global.v4.b32 {addr}, {{%r_zp0, %r_zp1, %r_zp2, %r_zp3}};"));
                }
                None => {
                    let boff = g * 32;
                    let a0 = if boff == 0 { "[%rd_ep_ptr]".into() } else { format!("[%rd_ep_ptr + {boff}]") };
                    let a1 = format!("[%rd_ep_ptr + {}]", boff + 16);
                    body.push(format!("st.global.v4.f32 {a0}, {{%f{}, %f{}, %f{}, %f{}}};", base, base + 1, base + 2, base + 3));
                    body.push(format!("st.global.v4.f32 {a1}, {{%f{}, %f{}, %f{}, %f{}}};", base + 4, base + 5, base + 6, base + 7));
                }
            }
        }
        body.emit(Line::instruction(Typed::Bra { target: format!("L_Z_DONE_{tag}") }));
        body.emit(Line::Label(format!("L_Z_SCALAR_{tag}")));
    }
    for c in 0..count {
        body.push(format!("add.u32 %r_gcol, %r_zcol, {c};"));
        if !known_full {
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_col_ok", [vreg_op("%r_gcol"), vreg_op("%r_V")]));
            body.emit(Line::scalar(Alu::AndPred, "%p_valid", [vreg_op("%p_row_ok"), vreg_op("%p_col_ok")]));
            body.emit(Line::guarded("%p_valid", true, Typed::Bra { target: format!("L_Z_C_{tag}_{c}") }));
        }
        emit_store_logit(body, &format!("%f{c}"), "%r_grow", "%r_gcol", dtype);
        if !known_full {
            body.emit(Line::Label(format!("L_Z_C_{tag}_{c}")));
        }
    }
    if known_full {
        body.emit(Line::Label(format!("L_Z_DONE_{tag}")));
    }
}

/// Builds common `.param` list and `FormalKernelAbi` for `emit_linear_ce_fwd_ptx`.
fn build_linear_ce_fwd_abi(
    spec: LinearCeSpec,
    plan: GemmLaunchPlan,
) -> Result<(Vec<PtxParam>, FormalKernelAbi), EmitError<GemmPlanError>> {
    let req = spec.req;
    let in_mask = mma_dtype_mask(req.dtype);
    let f32_mask = dtype_bit(BufferDType::F32);
    let s32_mask = dtype_bit(BufferDType::S32);
    let d_any = DimConstraint::AnyPos;
    let eq_m = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let eq_v = DimConstraint::EqArgDim { arg: 1, dim: 0 };
    let eq_k = DimConstraint::EqArgDim { arg: 0, dim: 1 };
    let ct_dim = DimConstraint::CeilDivArgDim {
        arg: 1,
        dim: 0,
        div: plan.tile_n as u16,
    };

    let tma_k_align: u32 = match req.dtype {
        MmaDType::Tf32 => 4,
        MmaDType::Bf16 | MmaDType::F16 => 8,
        _ => 16,
    };
    let k_rule = if plan.uses_tma {
        DimConstraint::LogicalMultipleOf(tma_k_align)
    } else {
        d_any
    };

    let mut ab = GemmAbiBuilder::new(14);
    if plan.uses_tma {
        let ta = derive_expected_tma_spec(0, 2, plan.tile_m, plan.tile_k, req.dtype, plan.swizzle)
            .map_err(EmitError::<GemmPlanError>::Internal)?;
        let tb = derive_expected_tma_spec(1, 2, plan.tile_n, plan.tile_k, req.dtype, plan.swizzle)
            .map_err(EmitError::<GemmPlanError>::Internal)?;
        ab.push_tma_param("tmap_a", FormalParamRole::TmaInput(0), ta);
        ab.push_tma_param("tmap_b", FormalParamRole::TmaInput(1), tb);
    } else {
        ab.push_ptr_param("p_a", FormalParamRole::DeviceArg(0));
        ab.push_ptr_param("p_b", FormalParamRole::DeviceArg(1));
    }
    ab.arg_specs = vec![
        gemm_buf_2d(in_mask, d_any, k_rule),
        FormalBufferSpec { same_dtype_as_arg: Some(0), ..gemm_buf_2d(in_mask, d_any, eq_k) },
    ];
    ab.push_device_arg("p_targets", gemm_buf_1d(s32_mask, eq_m));
    if req.epilogue.has_bias() {
        ab.push_device_arg("p_bias", gemm_buf_1d(f32_mask, eq_v));
    }
    let sum_spec = gemm_buf_2d(f32_mask, ct_dim, eq_m);
    for name in ["p_out_m", "p_out_l", "p_out_t", "p_out_r"] {
        ab.push_ret(name, sum_spec);
    }
    if spec.emit_best {
        ab.push_ret("p_out_b", gemm_buf_2d(s32_mask, ct_dim, eq_m));
    }
    if spec.store_logits {
        ab.push_ret("p_out_z", FormalBufferSpec { same_dtype_as_arg: Some(0), ..gemm_buf_2d(in_mask, eq_m, eq_v) });
    }
    ab.push_scalar_u32s(&[
        ("p_m", ScalarParamRule::EqArgDim { arg: 0, dim: 0 }),
        ("p_v", ScalarParamRule::EqArgDim { arg: 1, dim: 0 }),
        ("p_k", ScalarParamRule::EqArgDim { arg: 0, dim: 1 }),
    ]);
    let grid = [
        GridDimRule::CeilDivArgDim { arg: 1, dim: 0, div: plan.tile_n, mul: 1 },
        GridDimRule::CeilDivArgDim { arg: 0, dim: 0, div: plan.tile_m, mul: 1 },
        GridDimRule::Fixed(1),
    ];
    Ok(ab.finish((plan.threads_per_block, 1, grid, plan.smem_bytes), false, Vec::new()))
}

/// Swizzles 2D launch coordinates `(ctaid.x = vocab tile, ctaid.y = row tile)` into 16-row
/// M-fastest horizontal bands so concurrent CTAs share each `W_vocab` tile in L2 (cutting
/// `[V, K]` HBM reads up to 16× without changing `FormalKernelAbi::grid_rules`).
fn emit_lce_swizzled_tile_coords(body: &mut Vec<String>) {
    body.emit_all([
        Line::scalar(Alu::MovU32, "%r_nt", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::X))]),
        Line::scalar(Alu::MovU32, "%r_mt", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::Y))]),
        Line::scalar(Alu::MovU32, "%r_arow", [ins::Operand::Special(ins::SpecialReg::Nctaid(ins::Axis::X))]),
        Line::scalar(Alu::MovU32, "%r_bcol", [ins::Operand::Special(ins::SpecialReg::Nctaid(ins::Axis::Y))]),
        Line::scalar(Alu::MadLoU32, "%r_kcoord", [vreg_op("%r_mt"), vreg_op("%r_arow"), vreg_op("%r_nt")]),
        Line::scalar(Alu::ShlB32, "%r_nt", [vreg_op("%r_arow"), imm(4)]),
        Line::scalar(Alu::DivU32, "%r_mt", [vreg_op("%r_kcoord"), vreg_op("%r_nt")]),
        Line::scalar(Alu::RemU32, "%r_kcoord", [vreg_op("%r_kcoord"), vreg_op("%r_nt")]),
        Line::scalar(Alu::ShlB32, "%r_mt", [vreg_op("%r_mt"), imm(4)]),
        Line::scalar(Alu::SubU32, "%r_bcol", [vreg_op("%r_bcol"), vreg_op("%r_mt")]),
        Line::scalar(Alu::MinU32, "%r_bcol", [vreg_op("%r_bcol"), imm(16)]),
        Line::scalar(Alu::DivU32, "%r_nt", [vreg_op("%r_kcoord"), vreg_op("%r_bcol")]),
        Line::scalar(Alu::RemU32, "%r_arow", [vreg_op("%r_kcoord"), vreg_op("%r_bcol")]),
        Line::scalar(Alu::AddU32, "%r_mt", [vreg_op("%r_mt"), vreg_op("%r_arow")]),
    ]);
}

/// Emits 2D TMA loads for A `[rows_a, tile_k]` and W `[rows_b, tile_k]` in `LinearCe`.
#[allow(clippy::too_many_arguments)]
fn emit_lce_tma_2d(
    body: &mut Vec<String>,
    dtype: MmaDType,
    swizzle: crate::codegen::ir::SwizzleMode,
    tile_k: u32,
    rows_a: u32,
    rows_b: u32,
    a_base_reg: &str,
    b_base_reg: &str,
    k_reg: &str,
    m_reg: &str,
    n_reg: &str,
    bar_reg: &str,
    a_bytes: u32,
) {
    let k_row_bytes = dtype.checked_tile_bytes(tile_k).unwrap_or(0);
    let atom_bytes = tma_atom_bytes(dtype, swizzle, tile_k);
    let num_atoms = k_row_bytes.checked_div(atom_bytes).unwrap_or(1);
    let atom_elems = tile_k / num_atoms.max(1);
    let a_atom_bytes = rows_a * atom_bytes;
    let b_atom_bytes = rows_b * atom_bytes;
    body.push(format!("add.u32 {b_base_reg}, {a_base_reg}, {a_bytes};"));
    for atom in 0..num_atoms {
        if atom > 0 {
            body.emit(Line::scalar(Alu::AddU32, k_reg, [vreg_op(k_reg), imm(atom_elems as u64)]));
        }
        let a_dst = (a_base_reg, atom * a_atom_bytes);
        let b_dst = (b_base_reg, atom * b_atom_bytes);
        let mode = TmaCopyMode::Load { bar: bar_reg, cluster: TmaClusterMode::Local };
        cute::emit_tma_copy(body, 2, mode, a_dst, "%rd_tmap_a", &[k_reg, m_reg]);
        cute::emit_tma_copy(body, 2, mode, b_dst, "%rd_tmap_b", &[k_reg, n_reg]);
    }
}

/// Emits store of `(m, l, t, r[, best])` at summary slot `nt * M + row`.
#[allow(clippy::too_many_arguments)]
fn emit_store_summary(
    body: &mut Vec<String>,
    nt_reg: &str,
    row_reg: &str,
    m_reg: &str,
    l_reg: &str,
    t_reg: &str,
    r_reg: &str,
    best_reg: &str,
    emit_best: bool,
) {
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op(nt_reg), vreg_op("%r_M")]));
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ep_ptr", [vreg_op(row_reg)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), vreg_op("%rd_ep_ptr")]));
    body.emit(Line::scalar(Alu::ShlB64, "%rd_ep_off", [vreg_op("%rd_ep_off"), imm(2)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op("%rd_out_m"), vreg_op("%rd_ep_off")]));
    body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op(m_reg)], addr: ins::Addr::from("%rd_ep_ptr") }));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op("%rd_out_l"), vreg_op("%rd_ep_off")]));
    body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op(l_reg)], addr: ins::Addr::from("%rd_ep_ptr") }));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op("%rd_out_t"), vreg_op("%rd_ep_off")]));
    body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op(t_reg)], addr: ins::Addr::from("%rd_ep_ptr") }));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op("%rd_out_r"), vreg_op("%rd_ep_off")]));
    body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op(r_reg)], addr: ins::Addr::from("%rd_ep_ptr") }));
    if emit_best {
        body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op("%rd_out_b"), vreg_op("%rd_ep_off")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::U32, src: vec![vreg_op(best_reg)], addr: ins::Addr::from("%rd_ep_ptr") }));
    }
}

/// Blackwell DC (`sm_100a`/`sm_103a`) `tcgen05` + TMEM zero-shuffle 1-thread-per-row `LinearCe`.
fn lce_tiled_prologue(staging: &Staging<'_>, spec: LinearCeSpec, plan: GemmLaunchPlan) -> Vec<String> {
    let req = spec.req;
    let mut body = Vec::with_capacity(420);
    if req.uses_pdl {
        body.emit(Line::instruction(Typed::DependencyWait));
    }
    staging.emit_operand(&mut body, 0, "a");
    staging.emit_operand(&mut body, 1, "b");
    emit_lce_common_params(&mut body, spec, plan.tile_k);
    staging.emit_setup(&mut body);

    body.emit(Line::scalar(Alu::MovU32, "%r_tid", [ins::Operand::Special(ins::SpecialReg::Tid(ins::Axis::X))]));
    body
}

fn emit_lce_common_params(body: &mut Vec<String>, spec: LinearCeSpec, tile_k: u32) {
    body.emit_all([
        Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_tgt".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_targets".into()), offset: 0 } }),
        Line::scalar(Alu::CvtaGlobalU64, "%rd_tgt", [vreg_op("%rd_tgt")]),
    ]);
    if spec.req.epilogue.has_bias() {
        body.emit_all([
            Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_bias".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_bias".into()), offset: 0 } }),
            Line::scalar(Alu::CvtaGlobalU64, "%rd_bias", [vreg_op("%rd_bias")]),
        ]);
    }
    for (p, r) in [
        ("p_out_m", "%rd_out_m"),
        ("p_out_l", "%rd_out_l"),
        ("p_out_t", "%rd_out_t"),
        ("p_out_r", "%rd_out_r"),
    ] {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec![r.to_string().into()], addr: ins::Addr { base: ins::Operand::Symbol(p.to_string()), offset: 0 } }));
        body.push(format!("cvta.to.global.u64 {r}, {r};"));
    }
    if spec.emit_best {
        body.emit_all([
            Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_out_b".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_out_b".into()), offset: 0 } }),
            Line::scalar(Alu::CvtaGlobalU64, "%rd_out_b", [vreg_op("%rd_out_b")]),
        ]);
    }
    if spec.store_logits {
        body.emit_all([
            Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_out_z".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_out_z".into()), offset: 0 } }),
            Line::scalar(Alu::CvtaGlobalU64, "%rd_out_z", [vreg_op("%rd_out_z")]),
        ]);
    }
    body.emit_all([
        Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_M".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_m".into()), offset: 0 } }),
        Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_V".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_v".into()), offset: 0 } }),
        Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_K".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_k".into()), offset: 0 } }),
        Line::scalar(Alu::AddU32, "%r_kt", [vreg_op("%r_K"), imm((tile_k - 1) as u64)]),
        Line::scalar(Alu::DivU32, "%r_kt", [vreg_op("%r_kt"), imm(tile_k as u64)]),
    ]);
}

/// Shared 2-pass quad-lane online softmax over register-resident `m16n8` / Table-139 accumulator
/// columns (`n_groups` groups of 2 elems at `reg_base + g * 4 + sub`) used by both Hopper WGMMA
/// and Ampere/Ada/SM120 `mma.sync` `LinearCe`.
fn emit_lce_quadlane_row_online_softmax(
    body: &mut Vec<String>,
    spec: LinearCeSpec,
    round_io: Option<ReductionIoDType>,
    (row_reg, rok_pred, best_init): (&str, &str, &str),
    (reg_base, n_groups): (u32, u32),
    tag: &str,
) {
    let has_bias = spec.req.epilogue.has_bias();
    body.extend([
        "mov.u32 %r_tgt_col, 0xFFFFFFFF;".into(),
        format!("@!{rok_pred} bra L_{tag}_TGT;"),
        format!("mul.wide.u32 %rd_ep_off, {row_reg}, 4;"),
        "add.u64 %rd_ep_ptr, %rd_tgt, %rd_ep_off;".into(),
        "ld.global.u32 %r_tgt_col, [%rd_ep_ptr];".into(),
        format!("L_{tag}_TGT:"),
        "mov.f32 %f_m, 0fFF800000;".into(),
        "mov.f32 %f_l, 0f00000000;".into(),
        "mov.f32 %f_t, 0f00000000;".into(),
        "mov.f32 %f_r, 0f00000000;".into(),
        format!("mov.u32 %r_best, {best_init};"),
    ]);
    for g in 0..n_groups {
        let fb = reg_base + g * 4;
        for sub in 0..2u32 {
            let reg = format!("%f{}", fb + sub);
            let coff = g * 8 + sub;
            let lbl = format!("L_{tag}_P1_{g}_{sub}");
            body.extend([
                format!("add.u32 %r_gcol, %r_gc0, {coff};"),
                "setp.lt.u32 %p_col_ok, %r_gcol, %r_V;".into(),
                format!("and.pred %p_valid, {rok_pred}, %p_col_ok;"),
                format!("@!%p_valid bra {lbl};"),
            ]);
            emit_logit_post_f32(body, &reg, "%r_gcol", round_io, has_bias);
            if spec.store_logits {
                emit_store_logit(body, &reg, row_reg, "%r_gcol", spec.req.dtype);
            }
            emit_nan_first_max_update(body, &reg, "%r_gcol", "%f_m", "%r_best", spec.emit_best);
            body.extend([
                "setp.eq.u32 %p_istgt, %r_gcol, %r_tgt_col;".into(),
                format!("selp.f32 %f_t, {reg}, %f_t, %p_istgt;"),
                format!("{lbl}:"),
            ]);
        }
    }
    emit_quadlane_max_reduce(body, "%f_m", "%r_best", spec.emit_best);
    for g in 0..n_groups {
        let fb = reg_base + g * 4;
        for sub in 0..2u32 {
            let reg = format!("%f{}", fb + sub);
            let coff = g * 8 + sub;
            let lbl = format!("L_{tag}_P2_{g}_{sub}");
            body.extend([
                format!("add.u32 %r_gcol, %r_gc0, {coff};"),
                "setp.lt.u32 %p_col_ok, %r_gcol, %r_V;".into(),
                format!("and.pred %p_valid, {rok_pred}, %p_col_ok;"),
                format!("@!%p_valid bra {lbl};"),
            ]);
            emit_safe_exp_diff_f32(body, "%f_e", &reg, "%f_m", spec.req.accurate);
            body.emit_all([
                Line::scalar(Alu::AddF32, "%f_l", [vreg_op("%f_l"), vreg_op("%f_e")]),
                Line::scalar(Alu::SetpNeU32, "%p_istgt", [vreg_op("%r_gcol"), vreg_op("%r_tgt_col")]),
                Line::scalar(Alu::SelpF32, "%f_e", [vreg_op("%f_e"), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_istgt")]),
                Line::scalar(Alu::AddF32, "%f_r", [vreg_op("%f_r"), vreg_op("%f_e")]),
                Line::Label(lbl.to_string()),
            ]);
        }
    }
    emit_quadlane_sum_f32(body, "%f_l");
    emit_quadlane_sum_f32(body, "%f_t");
    emit_quadlane_sum_f32(body, "%f_r");
}

fn build_linear_ce_blackwell(
    spec: LinearCeSpec,
    plan: GemmLaunchPlan,
    facts: NvidiaTargetFacts,
    kernel_name: String,
    params: Vec<PtxParam>,
) -> PtxKernel {
    let req = spec.req;
    let has_bias = req.epilogue.has_bias();
    let round_io = spec.round_logits.then(|| mma_to_round_io(req.dtype));
    let a_bytes = req.dtype.checked_tile_bytes(plan.tile_m * plan.tile_k).unwrap_or(0);
    let b_bytes = req.dtype.checked_tile_bytes(plan.tile_n * plan.tile_k).unwrap_or(0);
    let tx_bytes = a_bytes + b_bytes;
    let (stage_stride, stages) = (plan.stage_stride_bytes, plan.stages);
    let (tk_step, tc_kind, tc_tiled, idesc) =
        tcgen05_tile_spec(req.dtype, 1, plan.tile_m, plan.tile_n, false, false, false);
    let desc = |rows: u32| {
        let (lbo, sbo) = stage_lbo_sbo(plan.swizzle, rows);
        encode_tcgen05_smem_desc(0, lbo, sbo, 0, plan.swizzle)
    };
    let (desc_a, desc_b) = (desc(plan.tile_m), desc(plan.tile_n));
    let k_subtiles = (plan.tile_k / tk_step).max(1);
    let k_sub_stride_bytes = req.dtype.checked_tile_bytes(tk_step).unwrap_or(16);
    let atom_bytes = stage_atom_bytes(req.dtype, plan.swizzle, plan.tile_k);
    let staging = Staging::of_tile(
        req.dtype,
        plan,
        tx_bytes,
        &[("%r_arow", "%r_M", plan.tile_m, 0), ("%r_bcol", "%r_V", plan.tile_n, a_bytes)],
    );

    let subtile_off =
        |rows: u32, ks: u32| tma_atom_subtile_offset(rows, atom_bytes, k_sub_stride_bytes, ks);
    let tile_n = plan.tile_n;

    let mut body = lce_tiled_prologue(&staging, spec, plan);
    body.emit(Line::scalar(Alu::ShrU32, "%r_warp", [vreg_op("%r_tid"), imm(5)]));
    emit_lce_swizzled_tile_coords(&mut body);
    staging.emit_ring_start(&mut body, plan);
    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_tmem".into()], addr: ins::Addr::from("%r_taddr") }));

    body.push(format!("mul.lo.u32 %r_arow, %r_mt, {};", plan.tile_m));
    body.push(format!("mul.lo.u32 %r_bcol, %r_nt, {};", plan.tile_n));
    emit_tcgen05_local_row_map(&mut body, plan.tile_m, "%r_tid", "%r_warp", "%r_lrow", "%p_row_ok", "%r_tmp");
    body.emit(Line::scalar(Alu::AddU32, "%r_grow", [vreg_op("%r_arow"), vreg_op("%r_lrow")]));
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_m_ok", [vreg_op("%r_grow"), vreg_op("%r_M")]));
    body.emit(Line::scalar(Alu::AndPred, "%p_row_ok", [vreg_op("%p_row_ok"), vreg_op("%p_m_ok")]));

    // K-tile contraction loop into TMEM.
    let ring = StepRing { stages, stage_stride, steps: "%r_kt", smem: "%r_smem", refills: true };
    let bars =
        SplitBarriers { loaded: "%r_tma_bars", freed: "%r_mma_bars", done: "%r_done", pair: None };
    let load = |body: &mut Vec<String>, step: &str, _: &str| {
        body.push(format!(
            "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_tma_bar], {tx_bytes};"
        ));
        body.push(format!("mul.lo.u32 %r_kcoord, {step}, {};", plan.tile_k));
        emit_lce_tma_2d(
            body,
            req.dtype,
            plan.swizzle,
            plan.tile_k,
            plan.tile_m,
            plan.tile_n,
            "%r_sbase",
            "%r_bbase",
            "%r_kcoord",
            "%r_arow",
            "%r_bcol",
            "%r_tma_bar",
            a_bytes,
        );
    };
    let product = |body: &mut Vec<String>| {
        body.push(format!("mov.u32 %r_idesc, {idesc};"));
        let offsets: Vec<(u32, u32)> = (0..k_subtiles)
            .map(|ks| (subtile_off(plan.tile_m, ks), a_bytes + subtile_off(plan.tile_n, ks)))
            .collect();
        crate::codegen::ir::emit_smem_desc_steps(
            body, "%r_sbase", None, (desc_a, desc_b), &offsets, |body, ks, da, db| {
                if ks == 0 {
                    body.emit(Line::scalar(Alu::SetpNeU32, "%p_acc", [vreg_op("%r_kidx"), imm(0)]));
                } else if ks == 1 {
                    body.emit(Line::scalar(Alu::SetpEqU32, "%p_acc", [vreg_op("%r_kidx"), vreg_op("%r_kidx")]));
                }
                cute::emit_tcgen05_mma(body, tc_tiled, Tcgen05Operands {
                    pred: None, d_tmem: "%r_tmem", a: Tcgen05A::SmemDesc(da), b_desc: db,
                    idesc_reg: "%r_idesc", acc_pred: "%p_acc", scale_tmem: None, kind: tc_kind, collector: None,
                });
            },
        );
    };
    emit_split_ring(&mut body, ring, bars, &staging, &load, &product);

    // Zero-shuffle 2-pass TMEM online softmax: each thread owns 1 full row (`%r_grow`).
    body.emit(Line::Label("L_K_DONE".into()));
    body.emit(Line::instruction(Typed::Tcgen05Fence { after_sync: true }));
    body.emit(Line::scalar(Alu::ShlB32, "%r_wbase", [vreg_op("%r_warp"), imm(21)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_wbase", [vreg_op("%r_tmem"), vreg_op("%r_wbase")]));
    body.emit(Line::scalar(Alu::MovU32, "%r_tgt_col", [ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF))]));
    body.emit(Line::guarded("%p_row_ok", true, Typed::Bra { target: "L_TGT_DONE".into() }));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op("%r_grow"), imm(4)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op("%rd_tgt"), vreg_op("%rd_ep_off")]));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_tgt_col".into()], addr: ins::Addr::from("%rd_ep_ptr") }));
    body.emit(Line::Label("L_TGT_DONE".into()));

    body.emit(Line::scalar(Alu::MovF32, "%f_m", [ins::Operand::Imm(ins::Imm::F32(0xFF800000))])); // -inf
    body.emit(Line::scalar(Alu::MovF32, "%f_l", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    body.emit(Line::scalar(Alu::MovF32, "%f_t", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    body.emit(Line::scalar(Alu::MovF32, "%f_r", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    body.emit(Line::scalar(Alu::MovU32, "%r_best", [vreg_op("%r_bcol")]));

    // Single-pass x32 (or x16/x8) TMEM online softmax: drains each column ONCE (8x fewer TMEM stalls
    // than 2-pass x8), applies rounding/bias once, stores logits in full-width v4 bursts, and rescales
    // running sums once per chunk only when the row max advances.
    // The final chunk (`tile_n - drain`) is peeled after the loop so `tcgen05.dealloc` runs right after
    // the last `tcgen05.ld` and before the final global logit and summary stores (`ReleaseBeforeStore`).
    let drain = if tile_n.is_multiple_of(32) {
        32u32
    } else if tile_n.is_multiple_of(16) {
        16u32
    } else {
        8u32
    };
    let logit_out_dtype = match req.dtype {
        MmaDType::Bf16 => GemmOutputDType::Bf16,
        MmaDType::F16 => GemmOutputDType::F16,
        _ => GemmOutputDType::F32,
    };
    let logit_row_bytes = drain.saturating_mul(logit_out_dtype.element_bytes());
    let smem_ep = (spec.store_logits
        && (plan.tile_m == 64 || plan.tile_m == 128)
        && drain.is_multiple_of(8)
        && matches!(logit_row_bytes, 32 | 64 | 128)
        && plan.smem_bytes >= plan.tile_m.saturating_mul(logit_row_bytes))
    .then_some(BlackwellWarpSmem { off: 0, row_bytes: logit_row_bytes });
    if smem_ep.is_some() {
        // Retire K-ring SMEM once before reusing offset 0 for coalesced warp-local logit stores.
        body.emit(Line::instruction(Typed::ProxyFence { cluster: false }));
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        body.emit(Line::scalar(Alu::AndB32, "%r_lane", [vreg_op("%r_tid"), imm(31)]));
        if plan.tile_m == 64 {
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_row_base", [vreg_op("%r_lane"), imm(16)]));
        }
    }
    let drain_regs: Vec<String> = (0..drain).map(|i| format!("%f{i}")).collect();
    let drain_refs: Vec<&str> = drain_regs.iter().map(String::as_str).collect();
    let emit_chunk_body = |body: &mut Vec<String>, tag: &str, next_lbl: &str| {
        let emit_chunk_half = |body: &mut Vec<String>, full: bool| {
            let ptag = if full { format!("F_{tag}") } else { format!("E_{tag}") };
            if full && smem_ep.is_some() {
                body.emit(Line::guarded("%p_row_ok", true, Typed::Bra { target: format!("L_P1_F_POST_SKIP_{tag}") }));
            }
            body.emit(Line::scalar(Alu::MovF32, "%f_m0", [vreg_op("%f_m")]));
            for c in 0..drain {
                let reg = format!("%f{c}");
                let lbl = format!("L_P1_{ptag}_{c}");
                if c > 0 {
                    body.emit(Line::scalar(Alu::AddU32, "%r_gcol", [vreg_op("%r_gcol"), imm(1)]));
                }
                if !full {
                    body.emit_all([
                        Line::scalar(Alu::SetpLtU32, "%p_col_ok", [vreg_op("%r_gcol"), vreg_op("%r_V")]),
                        Line::scalar(Alu::AndPred, "%p_valid", [vreg_op("%p_row_ok"), vreg_op("%p_col_ok")]),
                        Line::guarded("%p_valid", true, Typed::Bra { target: lbl.to_string() }),
                    ]);
                }
                emit_logit_post_f32(body, &reg, "%r_gcol", round_io, has_bias);
                emit_nan_first_max_update(body, &reg, "%r_gcol", "%f_m", "%r_best", spec.emit_best);
                body.extend([
                    "setp.eq.u32 %p_istgt, %r_gcol, %r_tgt_col;".into(),
                    format!("selp.f32 %f_t, {reg}, %f_t, %p_istgt;"),
                ]);
                if !full {
                    body.emit(Line::Label(lbl.to_string()));
                }
            }
            if full && smem_ep.is_some() {
                body.emit(Line::Label(format!("L_P1_F_POST_SKIP_{tag}")));
            }
            if spec.store_logits {
                if full && smem_ep.is_some() {
                    body.emit(Line::scalar(Alu::AddU32, "%r_zcol", [vreg_op("%r_bcol"), vreg_op("%r_ch_off")]));
                    emit_blackwell_smem_coalesced_stores(
                        body, smem_ep, plan.tile_m, false, &drain_regs, logit_out_dtype, false, false, true,
                        "%rd_out_z", None, "%r_grow", "%r_arow", "%r_zcol", "%r_V", "%r_M", false,
                        &format!("LCE_{tag}"),
                    );
                } else {
                    emit_store_logit_chunk(body, req.dtype, drain, full, &ptag);
                }
            }
            if full && smem_ep.is_some() {
                body.emit(Line::guarded("%p_row_ok", true, Typed::Bra { target: format!("L_P1_F_SUM_SKIP_{tag}") }));
            }
            body.emit_all([
                Line::scalar(Alu::SetpEqF32, "%p_col_ok", [vreg_op("%f_m0"), vreg_op("%f_m")]),
                Line::guarded("%p_col_ok", false, Typed::Bra { target: format!("L_P1_{ptag}_NORSC") }),
            ]);
            emit_safe_exp_diff_f32(body, "%f_e", "%f_m0", "%f_m", req.accurate);
            body.emit_all([
                Line::scalar(Alu::MulF32, "%f_l", [vreg_op("%f_l"), vreg_op("%f_e")]),
                Line::scalar(Alu::MulF32, "%f_r", [vreg_op("%f_r"), vreg_op("%f_e")]),
                Line::Label(format!("L_P1_{ptag}_NORSC")),
                Line::scalar(Alu::AddU32, "%r_gcol", [vreg_op("%r_bcol"), vreg_op("%r_ch_off")]),
            ]);
            for c in 0..drain {
                let reg = format!("%f{c}");
                let lbl = format!("L_P2_{ptag}_{c}");
                if c > 0 {
                    body.emit(Line::scalar(Alu::AddU32, "%r_gcol", [vreg_op("%r_gcol"), imm(1)]));
                }
                if !full {
                    body.emit_all([
                        Line::scalar(Alu::SetpLtU32, "%p_col_ok", [vreg_op("%r_gcol"), vreg_op("%r_V")]),
                        Line::scalar(Alu::AndPred, "%p_valid", [vreg_op("%p_row_ok"), vreg_op("%p_col_ok")]),
                        Line::guarded("%p_valid", true, Typed::Bra { target: lbl.to_string() }),
                    ]);
                }
                emit_safe_exp_diff_f32(body, "%f_e", &reg, "%f_m", req.accurate);
                body.emit_all([
                    Line::scalar(Alu::AddF32, "%f_l", [vreg_op("%f_l"), vreg_op("%f_e")]),
                    Line::scalar(Alu::SetpNeU32, "%p_istgt", [vreg_op("%r_gcol"), vreg_op("%r_tgt_col")]),
                    Line::scalar(Alu::SelpF32, "%f_e", [vreg_op("%f_e"), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_istgt")]),
                    Line::scalar(Alu::AddF32, "%f_r", [vreg_op("%f_r"), vreg_op("%f_e")]),
                ]);
                if !full {
                    body.emit(Line::Label(lbl.to_string()));
                }
            }
            if full && smem_ep.is_some() {
                body.emit(Line::Label(format!("L_P1_F_SUM_SKIP_{tag}")));
            }
        };
        body.extend([
            "add.u32 %r_gcol, %r_bcol, %r_ch_off;".into(),
            "setp.lt.u32 %p_col_ok, %r_gcol, %r_V;".into(),
            "sub.u32 %r_zend, %r_V, %r_gcol;".into(),
            format!("setp.ge.u32 %p_valid, %r_zend, {drain};"),
            "and.pred %p_valid, %p_valid, %p_col_ok;".into(),
        ]);
        if smem_ep.is_none() {
            body.emit(Line::scalar(Alu::AndPred, "%p_valid", [vreg_op("%p_valid"), vreg_op("%p_row_ok")]));
        }
        body.emit(Line::guarded("%p_valid", true, Typed::Bra { target: format!("L_P1_EDGE_{tag}") }));
        emit_chunk_half(body, true);
        body.emit_all([
            Line::instruction(Typed::Bra { target: next_lbl.to_string() }),
            Line::Label(format!("L_P1_EDGE_{tag}")),
        ]);
        emit_chunk_half(body, false);
        body.emit(Line::Label(next_lbl.to_string()));
    };

    let loop_limit = tile_n - drain;
    body.emit(Line::scalar(Alu::MovU32, "%r_ch_off", [imm(0)]));
    if loop_limit > 0 {
        body.emit(Line::Label("L_P1_LOOP".into()));
        body.emit(Line::instruction(Typed::NoUnroll));
        body.push(format!("setp.ge.u32 %p_lce_done, %r_ch_off, {loop_limit};"));
        body.emit(Line::guarded("%p_lce_done", false, Typed::Bra { target: "L_P1_DONE".into() }));
        body.emit(Line::scalar(Alu::AddU32, "%r_tcol", [vreg_op("%r_wbase"), vreg_op("%r_ch_off")]));
        cute::emit_tcgen05_ld(&mut body, Tcgen05LdShape::S32x32b, &drain_refs, "%r_tcol");
        cute::emit_tcgen05_wait_ld(&mut body);
        emit_chunk_body(&mut body, "L", "L_P1_NEXT");
        body.push(format!("add.u32 %r_ch_off, %r_ch_off, {drain};"));
        body.emit(Line::instruction(Typed::Bra { target: "L_P1_LOOP".into() }));
        body.emit(Line::Label("L_P1_DONE".into()));
    }
    body.emit(Line::scalar(Alu::AddU32, "%r_tcol", [vreg_op("%r_wbase"), vreg_op("%r_ch_off")]));
    cute::emit_tcgen05_ld(&mut body, Tcgen05LdShape::S32x32b, &drain_refs, "%r_tcol");
    cute::emit_tcgen05_wait_ld(&mut body);
    let drained = body.len();
    emit_chunk_body(&mut body, "T", "L_P1_TAIL_DONE");

    body.emit(Line::guarded("%p_row_ok", true, Typed::Bra { target: "L_STORE_DONE".into() }));
    emit_store_summary(
        &mut body,
        "%r_nt",
        "%r_grow",
        "%f_m",
        "%f_l",
        "%f_t",
        "%f_r",
        "%r_best",
        spec.emit_best,
    );
    body.emit(Line::Label("L_STORE_DONE".into()));

    insert_tmem_free(&mut body, drained, ("%r_tmem", plan.tmem_columns), 1, "%p_w0");
    body.emit(Line::Label("L_EXIT".into()));
    emit_pdl_barrier_exit(&mut body, req.uses_pdl, Some(crate::codegen::inst::PtxInst::BarSync { id: 0, threads: None, aligned: true }));

    let mut preds = vec![
        "%p_w0", "%p_t0", "%p_row_ok", "%p_m_ok", "%p_kdone", "%p_wait", "%p_acc",
        "%p_wrap", "%p_lce_done", "%p_col_ok", "%p_valid", "%p_vnan", "%p_mnan", "%p_mok",
        "%p_gt", "%p_eq", "%p_clt", "%p_take", "%p_bnan", "%p_istgt", "%p_ninf", "%p_tf_nan", "%p_v",
        "%p_r_in", "%p_k_in", "%p_zv",
    ];
    let mut b32s: Vec<String> = ["%r_idesc", "%r_tmem", "%r_zp0", "%r_zp1", "%r_zp2", "%r_zp3"]
        .into_iter()
        .map(String::from)
        .collect();
    let mut u32s = vec![
        "%r_M", "%r_V", "%r_K", "%r_kt", "%r_kbytes", "%r_tid", "%r_warp", "%r_nt",
        "%r_mt", "%r_smem", "%r_t16", "%r_tma_bars", "%r_mma_bars", "%r_taddr",
        "%r_arow", "%r_bcol", "%r_lrow", "%r_grow", "%r_tmp", "%r_stage", "%r_par",
        "%r_kidx", "%r_sbase", "%r_bbase", "%r_boff", "%r_tma_bar", "%r_mma_bar",
        "%r_kcoord", "%r_koff", "%r_da", "%r_db", "%r_da_base", "%r_db_base", "%r_wbase", "%r_tcol", "%r_tgt_col",
        "%r_best", "%r_gcol", "%r_ch_off", "%r_off", "%r_lr", "%r_lc", "%r_dst", "%r_remk", "%r_src_row",
        "%r_cvt", "%r_zcol", "%r_zend", "%r_zal",
    ];
    let mut u64s = vec![
        "%rd_tmap_a", "%rd_tmap_b", "%rd_a", "%rd_b", "%rd_tgt", "%rd_bias", "%rd_out_m",
        "%rd_out_l", "%rd_out_t", "%rd_out_r", "%rd_out_b", "%rd_out_z", "%rd_smem", "%rd_ep_off",
        "%rd_ep_ptr",
    ];
    if smem_ep.is_some() {
        preds.extend(["%p_row_base", "%p_store", "%p_ep_ok0", "%p_ep_ok1", "%p_ep_ok2", "%p_ep_ok3"]);
        b32s.extend((0..16u32).map(|i| format!("%r_pk{i}")));
        u32s.extend([
            "%r_lane", "%r_c1", "%r_ep_r", "%r_ep_rb", "%r_ep_gv", "%r_ep_s",
            "%r_ep_s0", "%r_ep_s1", "%r_ep_s2", "%r_ep_s3", "%r_ep_al",
        ]);
        u64s.extend(["%rd_ep_ptr0", "%rd_ep_ptr1", "%rd_ep_ptr2", "%rd_ep_ptr3"]);
    }
    let reg_decls = with_ring_registers(vec![
        PtxRegDecl::named(PtxType::Pred, &preds),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::B16, &["%h0"]),
        PtxRegDecl::Named { ty: PtxType::B32, names: b32s },
        PtxRegDecl::named(PtxType::U32, &u32s),
        PtxRegDecl::named(PtxType::B64, &["%rd_da", "%rd_db"]),
        PtxRegDecl::named(PtxType::U64, &u64s),
        PtxRegDecl::bank(PtxType::F32, "%f", drain),
        PtxRegDecl::named(
            PtxType::F32,
            &["%f_m", "%f_m0", "%f_l", "%f_t", "%f_r", "%f_diff", "%f_e", "%f_ep_tmp"],
        ),
    ]);

    let min_cta = blackwell_min_cta_per_sm(plan, facts);
    block_kernel(
        kernel_name, params, [plan.threads_per_block, 1, 1],
        (Some(min_cta), None), Some("smem_pool".into()),
        staging.with_registers(reg_decls), body.into(),
    )
}

/// Hopper (`sm_90a`) warp-specialized TMA + `wgmma.mma_async` + 4-lane butterfly `LinearCe`.
fn build_linear_ce_hopper(
    spec: LinearCeSpec,
    plan: GemmLaunchPlan,
    kernel_name: String,
    params: Vec<PtxParam>,
) -> PtxKernel {
    let req = spec.req;
    let round_io = spec.round_logits.then(|| mma_to_round_io(req.dtype));
    let a_bytes = req.dtype.checked_tile_bytes(plan.tile_m * plan.tile_k).unwrap_or(0);
    let b_bytes = req.dtype.checked_tile_bytes(plan.tile_n * plan.tile_k).unwrap_or(0);
    let tx_bytes = a_bytes + b_bytes;
    let stage_stride = plan.stage_stride_bytes;
    let stages = plan.stages;
    let full_bars = stage_stride * stages;
    let empty_bars = full_bars + stages * 8;
    let desc = |rows: u32| {
        let (lbo, sbo) = stage_lbo_sbo(plan.swizzle, rows);
        encode_smem_matrix_desc(0, lbo, sbo, 0, plan.swizzle)
    };
    let (desc_a, desc_b) = (desc(plan.tile_m), desc(plan.tile_n));
    let wk = req.dtype.wgmma_k();
    let k_subtiles = (plan.tile_k / wk).max(1);
    let k_sub_stride_bytes = req.dtype.checked_tile_bytes(wk).unwrap_or(16);
    let consumer_wgs = plan.warpgroups;
    let consumer_threads = consumer_wgs * 128;
    let atom_bytes = stage_atom_bytes(req.dtype, plan.swizzle, plan.tile_k);
    let staging = Staging::of_tile(
        req.dtype,
        plan,
        tx_bytes,
        &[("%r_arow", "%r_M", plan.tile_m, 0), ("%r_bcol", "%r_V", plan.tile_n, a_bytes)],
    );

    let cwg_a_stride_bytes = 64 * atom_bytes;
    let (prod_dec_regs, cons_inc_regs) = hopper_setmaxnreg_budgets(1 + consumer_wgs, 1);
    let n_acc_regs = plan.tile_n / 2;
    let n_groups = plan.tile_n / 8;

    let mut body = lce_tiled_prologue(&staging, spec, plan);
    body.emit(Line::scalar(Alu::AndB32, "%r_twg", [vreg_op("%r_tid"), imm(127)]));
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_rel", [vreg_op("%r_twg"), imm(1)]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_wg", [vreg_op("%r_tid"), imm(7)]));
    emit_lce_swizzled_tile_coords(&mut body);
    body.push(format!("mul.lo.u32 %r_arow, %r_mt, {};", plan.tile_m));
    body.push(format!("mul.lo.u32 %r_bcol, %r_nt, {};", plan.tile_n));
    body.push("mov.u64 %rd_smem, smem_pool;".into());
    body.emit(Line::scalar(Alu::CvtU32U64, "%r_smem", [vreg_op("%rd_smem")]));
    body.push(format!("add.u32 %r_full_bars, %r_smem, {full_bars};"));
    body.push(format!("add.u32 %r_empty_bars, %r_smem, {empty_bars};"));
    staging.emit_bars(&mut body, "%r_smem", empty_bars + stages * 8);
    let loaded = staging.loaded_arrivals(plan.uses_tma);

    body.emit(Line::scalar(Alu::SetpEqU32, "%p_t0", [vreg_op("%r_tid"), imm(0)]));
    body.emit(Line::guarded("%p_t0", true, Typed::Bra { target: "L_MBAR_DONE".into() }));
    for s in 0..stages {
        let off = s * 8;
        body.push(format!("mbarrier.init.shared::cta.b64 [%r_full_bars + {off}], {loaded};"));
        body.push(format!(
            "mbarrier.init.shared::cta.b64 [%r_empty_bars + {off}], {consumer_wgs};"
        ));
        staging.emit_bar_init(&mut body, s);
    }
    body.emit(Line::Label("L_MBAR_DONE".into()));
    body.emit(Line::instruction(Typed::ProxyFence { cluster: false }));
    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));

    body.emit(Line::scalar(Alu::SetpEqU32, "%p_prod", [vreg_op("%r_wg"), imm(0)]));
    body.emit(Line::guarded("%p_prod", true, Typed::Bra { target: "L_CONSUMER".into() }));

    // Producer warpgroup: dec regs collectively, retire non-leader lanes immediately.
    body.push(format!("setmaxnreg.dec.sync.aligned.u32 {prod_dec_regs};"));
    let ws = WsRing::acquiring(stages, stage_stride, "%r_full_bars", "%r_empty_bars");
    let mut rings: Vec<Ring> = Vec::new();
    rings.extend(emit_producer(&mut body, &staging, (ws, tx_bytes), &|body, step, sbase, bar| {
        body.push(format!("mul.lo.u32 %r_kcoord, {step}, {};", plan.tile_k));
        emit_lce_tma_2d(
            body,
            req.dtype,
            plan.swizzle,
            plan.tile_k,
            plan.tile_m,
            plan.tile_n,
            sbase,
            "%r_bbase",
            "%r_kcoord",
            "%r_arow",
            "%r_bcol",
            bar,
            a_bytes,
        );
    }));
    // Consumer warpgroup(s): WGMMA K-loop -> 4-lane butterfly online softmax -> store summaries.
    let a_cwg_reg = crate::codegen::ir::emit_hopper_consumer_entry(
        &mut body,
        cons_inc_regs,
        consumer_wgs,
        cwg_a_stride_bytes,
        false,
    );
    for fi in 0..n_acc_regs {
        body.emit(Line::scalar(Alu::MovF32, &format!("%f{fi}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    }
    let wgmma_atom = MmaAtom::wgmma(cute::mma_operand_type(req.dtype), plan.tile_n, wk);
    WsRing::start(&mut body);
    // Each step's products of its slot, its K sub-tiles one `wgmma` each from the descriptors of its A and B atoms.
    let multiply = |body: &mut Vec<String>, _kidx: &str, _sbase: &str| {
        let offsets: Vec<(u32, u32)> = (0..k_subtiles)
            .map(|ks| {
                (
                    tma_atom_subtile_offset(plan.tile_m, atom_bytes, k_sub_stride_bytes, ks),
                    a_bytes + tma_atom_subtile_offset(plan.tile_n, atom_bytes, k_sub_stride_bytes, ks),
                )
            })
            .collect();
        crate::codegen::ir::emit_smem_desc_steps(
            body, "%r_sbase", a_cwg_reg, (desc_a, desc_b), &offsets, |body, _, da, db| {
                cute::emit_wgmma_atom(
                    body,
                    wgmma_atom,
                    req.dtype,
                    WgmmaA::SmemDesc(da),
                    db,
                    "%f",
                    0,
                    true,
                    false,
                    false,
                );
            },
        );
    };
    rings.push(ws.consume_wgmma(&mut body, false, None, multiply));

    // Table 139 register mapping: each quad of 4 lanes (`lane & 3 == 0..3`) owns ALL `tile_n`
    // columns of two rows (`%r_gr0` and `%r_gr1`).
    body.emit(Line::scalar(Alu::ShrU32, "%r_w4", [vreg_op("%r_twg"), imm(5)]));
    body.emit(Line::scalar(Alu::AndB32, "%r_ln", [vreg_op("%r_twg"), imm(31)]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_grp", [vreg_op("%r_ln"), imm(2)]));
    body.emit(Line::scalar(Alu::AndB32, "%r_lquad", [vreg_op("%r_ln"), imm(3)]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_pr", [vreg_op("%r_lquad"), imm(1)]));
    body.emit(Line::scalar(Alu::MadLoU32, "%r_gr0", [vreg_op("%r_cwg"), imm(64), vreg_op("%r_arow")]));
    body.emit(Line::scalar(Alu::MadLoU32, "%r_gr0", [vreg_op("%r_w4"), imm(16), vreg_op("%r_gr0")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_gr0", [vreg_op("%r_gr0"), vreg_op("%r_grp")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_gr1", [vreg_op("%r_gr0"), imm(8)]));
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_r0_ok", [vreg_op("%r_gr0"), vreg_op("%r_M")]));
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_r1_ok", [vreg_op("%r_gr1"), vreg_op("%r_M")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_gc0", [vreg_op("%r_bcol"), vreg_op("%r_pr")]));
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_q0", [vreg_op("%r_lquad"), imm(0)]));

    for (r_idx, row_reg, rok) in [(0u32, "%r_gr0", "%p_r0_ok"), (1u32, "%r_gr1", "%p_r1_ok")] {
        emit_lce_quadlane_row_online_softmax(
            &mut body,
            spec,
            round_io,
            (row_reg, rok, "%r_bcol"),
            (r_idx * 2, n_groups),
            &format!("H{r_idx}"),
        );
        body.push(format!("and.pred %p_valid, {rok}, %p_q0;"));
        body.emit(Line::guarded("%p_valid", true, Typed::Bra { target: format!("L_HST_{r_idx}") }));
        emit_store_summary(
            &mut body,
            "%r_nt",
            row_reg,
            "%f_m",
            "%f_l",
            "%f_t",
            "%f_r",
            "%r_best",
            spec.emit_best,
        );
        body.emit(Line::Label(format!("L_HST_{r_idx}")));
    }

    emit_pdl_consumer_exit(&mut body, req.uses_pdl, consumer_threads);

    let reg_decls = vec![
        PtxRegDecl::named(
            PtxType::Pred,
            &[
                "%p_t0", "%p_rel", "%p_prod", "%p_kdone", "%p_pre", "%p_wait", "%p_held", "%p_wrap", "%p_not_pre",
                "%p_flip", "%p_r0_ok", "%p_r1_ok", "%p_col_ok", "%p_valid", "%p_q0", "%p_vnan",
                "%p_mnan", "%p_mok", "%p_gt", "%p_eq", "%p_clt", "%p_take", "%p_bnan", "%p_istgt",
                "%p_ninf",
            ],
        ),
        PtxRegDecl::named(PtxType::B16, &["%h0"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::B32, &["%b_si", "%b_so"]),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_M", "%r_V", "%r_K", "%r_kt", "%r_tid", "%r_wg", "%r_cwg", "%r_cwg_a",
                "%r_nt", "%r_mt", "%r_arow", "%r_bcol", "%r_smem", "%r_full_bars", "%r_empty_bars",
                "%r_stage", "%r_epar", "%r_par", "%r_pbar", "%r_psbase", "%r_kidx", "%r_boff", "%r_hoff", "%r_fbar", "%r_ebar",
                "%r_sbase", "%r_bbase", "%r_kcoord", "%r_da", "%r_db", "%r_da_base", "%r_db_base", "%r_twg", "%r_w4", "%r_ln",
                "%r_grp", "%r_lquad", "%r_pr", "%r_gr0", "%r_gr1", "%r_gc0", "%r_gcol",
                "%r_tgt_col", "%r_best", "%r_shfl", "%r_cvt",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_tmap_a", "%rd_tmap_b", "%rd_tgt", "%rd_bias", "%rd_out_m", "%rd_out_l",
                "%rd_out_t", "%rd_out_r", "%rd_out_b", "%rd_out_z", "%rd_smem",
                "%rd_da", "%rd_db",
                "%rd_ep_off", "%rd_ep_ptr",
            ],
        ),
        PtxRegDecl::bank(PtxType::F32, "%f", n_acc_regs),
        PtxRegDecl::named(
            PtxType::F32,
            &["%f_m", "%f_l", "%f_t", "%f_r", "%f_diff", "%f_e", "%f_shfl", "%f_ep_tmp"],
        ),
    ];

    block_kernel(
        kernel_name, params, [plan.threads_per_block, 1, 1],
        (Some(1), None), Some("smem_pool".into()),
        staging.with_registers(reg_decls), crate::codegen::sync_check::checked(body, &rings),
    )
}

/// Ampere / Ada / SM120 `2×2` warp-grid `mma.sync` + 4-lane shuffle + SMEM two-half merge `LinearCe`.
fn build_linear_ce_mma_sync(
    spec: LinearCeSpec,
    plan: GemmLaunchPlan,
    kernel_name: String,
    params: Vec<PtxParam>,
) -> PtxKernel {
    let req = spec.req;
    let round_io = spec.round_logits.then(|| mma_to_round_io(req.dtype));
    let uses_tma = plan.uses_tma;
    let a_bytes = req.dtype.checked_tile_bytes(plan.tile_m * plan.tile_k).unwrap_or(0);
    let b_bytes = req.dtype.checked_tile_bytes(plan.tile_n * plan.tile_k).unwrap_or(0);
    let row_bytes = req.dtype.checked_tile_bytes(plan.tile_k).unwrap_or(0);
    let atom_bytes = if uses_tma {
        tma_atom_bytes(req.dtype, plan.swizzle, plan.tile_k)
    } else {
        row_bytes
    };
    let swizzle = if uses_tma { plan.swizzle } else { SwizzleMode::None };
    let tx_bytes = a_bytes + b_bytes;
    let stage_stride = plan.stage_stride_bytes;
    let stages = plan.stages;
    let bar_off = stage_stride * stages;
    let mk = req.dtype.mma_sync_k();
    let k_subtiles = (plan.tile_k / mk).max(1);
    let k_sub_stride_bytes = req.dtype.checked_tile_bytes(mk).unwrap_or(16);
    let subtiles_per_atom = (atom_bytes / k_sub_stride_bytes.max(1)).max(1);
    let a_swz_atom_bytes = plan.tile_m * atom_bytes;
    let b_swz_atom_bytes = plan.tile_n * atom_bytes;
    let m_atoms = ((plan.tile_m / 2) / 16).max(1);
    let n_atoms = ((plan.tile_n / 2) / 8).max(1);
    let n_acc_regs = m_atoms * n_atoms * 4;
    let warp_m = (plan.tile_m / 2).max(16);
    let warp_n = (plan.tile_n / 2).max(8);
    let warp_m_bytes = warp_m * atom_bytes;
    let warp_n_bytes = warp_n * atom_bytes;
    // Reuse `smem_pool` after K-loop for merging the 2 warp-N halves (`wni ∈ {0, 1}`):
    // 20 bytes (`m, l, t, r, best`) per `(local_row ∈ [0..tile_m), wni ∈ {0, 1})` = `tile_m * 40` B.
    let half_stride_bytes = plan.tile_m * 20;

    let mut body = Vec::with_capacity(440);
    body.push("// Stage 4 Ampere/Ada/SM120 mma.sync + 4-lane shuffle + SMEM merge vocab-tiled LinearCe".into());
    if req.uses_pdl {
        body.emit(Line::instruction(Typed::DependencyWait));
    }
    emit_load_tma_or_ptr(&mut body, uses_tma, ("%rd_tmap_a", "tmap_a"), ("%rd_a", "p_a"));
    emit_load_tma_or_ptr(&mut body, uses_tma, ("%rd_tmap_b", "tmap_b"), ("%rd_b", "p_b"));
    emit_lce_common_params(&mut body, spec, plan.tile_k);
    emit_kbytes_from_k(&mut body, req.dtype, "%r_K", "%r_kbytes");

    body.emit(Line::scalar(Alu::MovU32, "%r_tid", [ins::Operand::Special(ins::SpecialReg::Tid(ins::Axis::X))]));
    emit_lce_swizzled_tile_coords(&mut body);
    body.push(format!("mul.lo.u32 %r_arow, %r_mt, {};", plan.tile_m));
    body.push(format!("mul.lo.u32 %r_bcol, %r_nt, {};", plan.tile_n));
    body.push("mov.u64 %rd_smem, smem_pool;".into());
    body.emit(Line::scalar(Alu::CvtU32U64, "%r_smem", [vreg_op("%rd_smem")]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_t16", [vreg_op("%r_tid"), imm(4)]));
    body.push(format!("add.u32 %r_bars, %r_smem, {bar_off};"));
    if uses_tma {
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_t0", [vreg_op("%r_tid"), imm(0)]));
        body.emit(Line::guarded("%p_t0", true, Typed::Bra { target: "L_MBAR_DONE".into() }));
        for s in 0..stages {
            body.push(format!("mbarrier.init.shared::cta.b64 [%r_bars + {}], 1;", s * 8));
        }
        body.emit(Line::Label("L_MBAR_DONE".into()));
        body.emit(Line::instruction(Typed::ProxyFence { cluster: false }));
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
    }

    body.emit(Line::scalar(Alu::ShrU32, "%r_w", [vreg_op("%r_tid"), imm(5)]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_wmi", [vreg_op("%r_w"), imm(1)]));
    body.emit(Line::scalar(Alu::AndB32, "%r_wni", [vreg_op("%r_w"), imm(1)]));
    body.push(format!("mul.lo.u32 %r_wm, %r_wmi, {warp_m_bytes};"));
    body.push(format!("mul.lo.u32 %r_wn, %r_wni, {warp_n_bytes};"));
    super::epilogue::emit_mma_sync_lane_offsets(&mut body, atom_bytes);

    for fi in 0..n_acc_regs {
        body.emit(Line::scalar(Alu::MovF32, &format!("%f{fi}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    }
    let ring = StepRing { stages, stage_stride, steps: "%r_kt", smem: "%r_smem", refills: true };
    let copies = if uses_tma {
        Copies::Tma { bars: "%r_bars", bar: "%r_fbar" }
    } else {
        Copies::CpAsync { tensor_cores: false }
    };
    let load = |body: &mut Vec<String>, step: &str, suffix: &str| {
        if uses_tma {
            body.push(format!(
                "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_fbar], {tx_bytes};"
            ));
            body.push(format!("mul.lo.u32 %r_kcoord, {step}, {};", plan.tile_k));
            emit_lce_tma_2d(
                body,
                req.dtype,
                plan.swizzle,
                plan.tile_k,
                plan.tile_m,
                plan.tile_n,
                "%r_sbase",
                "%r_bbase",
                "%r_kcoord",
                "%r_arow",
                "%r_bcol",
                "%r_fbar",
                a_bytes,
            );
        } else {
            body.push(format!("mul.lo.u32 %r_koff, {step}, {row_bytes};"));
            emit_stage_rowmajor_tile_to_smem(
                body,
                req.dtype,
                plan.tile_m,
                plan.tile_k,
                plan.threads_per_block,
                "%r_sbase",
                0,
                "%rd_a",
                "%r_kbytes",
                "%r_koff",
                TileRowSource::Direct { base_row: "%r_arow", row_lim: "%r_M" },
                StageLayout::Rows,
                &format!("LCEA_{suffix}"),
            );
            emit_stage_rowmajor_tile_to_smem(
                body,
                req.dtype,
                plan.tile_n,
                plan.tile_k,
                plan.threads_per_block,
                "%r_sbase",
                a_bytes,
                "%rd_b",
                "%r_kbytes",
                "%r_koff",
                TileRowSource::Direct { base_row: "%r_bcol", row_lim: "%r_V" },
                StageLayout::Rows,
                &format!("LCEB_{suffix}"),
            );
        }
    };
    let step = |body: &mut Vec<String>| {
        for ks in 0..k_subtiles {
            let atom_idx = ks / subtiles_per_atom;
            let sub_in_atom = (ks % subtiles_per_atom) * k_sub_stride_bytes;
            let a_atom_off = atom_idx * a_swz_atom_bytes;
            let b_atom_off = a_bytes + atom_idx * b_swz_atom_bytes;
            for mi in 0..m_atoms {
                let a_in_atom = mi * 16 * atom_bytes + sub_in_atom;
                body.emit(Line::scalar(Alu::AddU32, "%r_aaddr", [vreg_op("%r_wm"), vreg_op("%r_la")]));
                if a_in_atom > 0 {
                    body.push(format!("add.u32 %r_aaddr, %r_aaddr, {a_in_atom};"));
                }
                emit_tma_swizzle(body, "%r_aaddr", "%r_swz_r", swizzle);
                if a_atom_off > 0 {
                    body.push(format!("add.u32 %r_aaddr, %r_aaddr, {a_atom_off};"));
                }
                body.emit(Line::scalar(Alu::AddU32, "%r_aaddr", [vreg_op("%r_aaddr"), vreg_op("%r_sbase")]));
                let a_regs = ["%r_fa0", "%r_fa1", "%r_fa2", "%r_fa3"];
                cute::emit_ldmatrix(
                    body,
                    CopyAtom::LdMatrix { matrices: 4, transpose: false },
                    &a_regs,
                    "%r_aaddr",
                );
                if req.dtype == MmaDType::Tf32 {
                    crate::codegen::attention::emit_tf32_nearest(body, &a_regs);
                }
                for ni in 0..n_atoms {
                    let b_in_atom = ni * 8 * atom_bytes + sub_in_atom;
                    body.emit(Line::scalar(Alu::AddU32, "%r_baddr", [vreg_op("%r_wn"), vreg_op("%r_lb")]));
                    if b_in_atom > 0 {
                        body.push(format!("add.u32 %r_baddr, %r_baddr, {b_in_atom};"));
                    }
                    emit_tma_swizzle(body, "%r_baddr", "%r_swz_r", swizzle);
                    body.push(format!("add.u32 %r_baddr, %r_baddr, {b_atom_off};"));
                    body.emit(Line::scalar(Alu::AddU32, "%r_baddr", [vreg_op("%r_baddr"), vreg_op("%r_sbase")]));
                    let b_regs = ["%r_fb0", "%r_fb1"];
                    cute::emit_ldmatrix(
                        body,
                        CopyAtom::LdMatrix { matrices: 2, transpose: false },
                        &b_regs,
                        "%r_baddr",
                    );
                    if req.dtype == MmaDType::Tf32 {
                        crate::codegen::attention::emit_tf32_nearest(body, &b_regs);
                    }
                    emit_mma_sync_quad(body, req.dtype, "%f", (mi * n_atoms + ni) * 4, 0, b_regs, false);
                }
            }
        }
    };
    emit_shared_ring(&mut body, ring, copies, "L_EPILOGUE", &load, &step, &|_| {});

    // Warp-half online softmax -> write `(m, l, t, r, best)` to `smem_pool` -> merge halves.
    body.emit(Line::Label("L_EPILOGUE".into()));
    body.push(format!("mad.lo.u32 %r_lrow_base, %r_wmi, {warp_m}, %r_grp;"));
    body.push(format!("mad.lo.u32 %r_cbase, %r_wni, {warp_n}, %r_bcol;"));
    body.emit(Line::scalar(Alu::AddU32, "%r_gc0", [vreg_op("%r_cbase"), vreg_op("%r_pr")]));
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_q0", [vreg_op("%r_lquad"), imm(0)]));

    for mi in 0..m_atoms {
        for r_sub in 0..2u32 {
            let lrow_off = mi * 16 + r_sub * 8;
            body.push(format!("add.u32 %r_lrow, %r_lrow_base, {lrow_off};"));
            body.emit(Line::scalar(Alu::AddU32, "%r_grow", [vreg_op("%r_arow"), vreg_op("%r_lrow")]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_row_ok", [vreg_op("%r_grow"), vreg_op("%r_M")]));
            emit_lce_quadlane_row_online_softmax(
                &mut body,
                spec,
                round_io,
                ("%r_grow", "%p_row_ok", "%r_cbase"),
                (mi * n_atoms * 4 + r_sub * 2, n_atoms),
                &format!("M_{mi}_{r_sub}"),
            );

            // Store half-tile summary at `smem + wni * half_stride_bytes + lrow * 20`.
            body.emit(Line::scalar(Alu::AndPred, "%p_valid", [vreg_op("%p_row_ok"), vreg_op("%p_q0")]));
            body.emit(Line::guarded("%p_valid", true, Typed::Bra { target: format!("L_MSW_{mi}_{r_sub}") }));
            body.push(format!("mul.lo.u32 %r_soff, %r_wni, {half_stride_bytes};"));
            body.emit(Line::scalar(Alu::MadLoU32, "%r_soff", [vreg_op("%r_lrow"), imm(20), vreg_op("%r_soff")]));
            body.emit(Line::scalar(Alu::AddU32, "%r_soff", [vreg_op("%r_smem"), vreg_op("%r_soff")]));
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_m")], addr: ins::Addr::from("%r_soff") }));
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_l")], addr: ins::Addr { base: vreg_op("%r_soff"), offset: 4 } }));
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_t")], addr: ins::Addr { base: vreg_op("%r_soff"), offset: 8 } }));
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_r")], addr: ins::Addr { base: vreg_op("%r_soff"), offset: 12 } }));
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::U32, src: vec![vreg_op("%r_best")], addr: ins::Addr { base: vreg_op("%r_soff"), offset: 16 } }));
            body.emit(Line::Label(format!("L_MSW_{mi}_{r_sub}")));
        }
    }
    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));

    // Threads `0..tile_m` merge the 2 warp-N halves (`wni = 0` and `wni = 1`) and store once!
    body.emit(Line::scalar(Alu::MovU32, "%r_lrow", [vreg_op("%r_tid")]));
    body.emit(Line::Label("L_MERGE_ROWS".into()));
    body.push(format!("setp.ge.u32 %p_v, %r_lrow, {};", plan.tile_m));
    body.emit(Line::guarded("%p_v", false, Typed::Bra { target: "L_EXIT".into() }));
    body.emit(Line::scalar(Alu::AddU32, "%r_grow", [vreg_op("%r_arow"), vreg_op("%r_lrow")]));
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_row_ok", [vreg_op("%r_grow"), vreg_op("%r_M")]));
    body.emit(Line::guarded("%p_row_ok", true, Typed::Bra { target: "L_MR_NEXT".into() }));
    body.emit(Line::scalar(Alu::MulLoU32, "%r_soff", [vreg_op("%r_lrow"), imm(20)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_soff", [vreg_op("%r_smem"), vreg_op("%r_soff")]));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_m".into()], addr: ins::Addr::from("%r_soff") }));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_l".into()], addr: ins::Addr { base: vreg_op("%r_soff"), offset: 4 } }));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_t".into()], addr: ins::Addr { base: vreg_op("%r_soff"), offset: 8 } }));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_r".into()], addr: ins::Addr { base: vreg_op("%r_soff"), offset: 12 } }));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_best".into()], addr: ins::Addr { base: vreg_op("%r_soff"), offset: 16 } }));
    body.push(format!("add.u32 %r_soff, %r_soff, {half_stride_bytes};"));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_m1".into()], addr: ins::Addr::from("%r_soff") }));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_l1".into()], addr: ins::Addr { base: vreg_op("%r_soff"), offset: 4 } }));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_t1".into()], addr: ins::Addr { base: vreg_op("%r_soff"), offset: 8 } }));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_r1".into()], addr: ins::Addr { base: vreg_op("%r_soff"), offset: 12 } }));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_best1".into()], addr: ins::Addr { base: vreg_op("%r_soff"), offset: 16 } }));

    // Exact merge of half 0 (`%f_m, %f_l, %f_t, %f_r, %r_best`) and half 1 (`%f_m1..`):
    // Only merge half 1 if its column origin `bcol + warp_n < V` (otherwise half 1 has 0 valid cols).
    body.push(format!("add.u32 %r_gcol, %r_bcol, {warp_n};"));
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_col_ok", [vreg_op("%r_gcol"), vreg_op("%r_V")]));
    body.emit(Line::guarded("%p_col_ok", true, Typed::Bra { target: "L_MR_ST".into() }));
    body.emit(Line::scalar(Alu::MovF32, "%f_m0", [vreg_op("%f_m")]));
    emit_nan_first_max_update(&mut body, "%f_m1", "%r_best1", "%f_m", "%r_best", spec.emit_best);
    emit_safe_exp_diff_f32(&mut body, "%f_e", "%f_m0", "%f_m", req.accurate);
    body.emit(Line::scalar(Alu::MulF32, "%f_l", [vreg_op("%f_l"), vreg_op("%f_e")]));
    body.emit(Line::scalar(Alu::MulF32, "%f_r", [vreg_op("%f_r"), vreg_op("%f_e")]));
    emit_safe_exp_diff_f32(&mut body, "%f_e", "%f_m1", "%f_m", req.accurate);
    body.emit(Line::scalar(Alu::FmaF32, "%f_l", [vreg_op("%f_l1"), vreg_op("%f_e"), vreg_op("%f_l")]));
    body.emit(Line::scalar(Alu::FmaF32, "%f_r", [vreg_op("%f_r1"), vreg_op("%f_e"), vreg_op("%f_r")]));
    body.emit(Line::scalar(Alu::AddF32, "%f_t", [vreg_op("%f_t"), vreg_op("%f_t1")]));
    body.emit(Line::Label("L_MR_ST".into()));
    emit_store_summary(
        &mut body,
        "%r_nt",
        "%r_grow",
        "%f_m",
        "%f_l",
        "%f_t",
        "%f_r",
        "%r_best",
        spec.emit_best,
    );
    body.emit(Line::Label("L_MR_NEXT".into()));
    body.push(format!("add.u32 %r_lrow, %r_lrow, {};", plan.threads_per_block));
    body.emit(Line::instruction(Typed::Bra { target: "L_MERGE_ROWS".into() }));

    body.emit(Line::Label("L_EXIT".into()));
    emit_pdl_barrier_exit(&mut body, req.uses_pdl, Some(crate::codegen::inst::PtxInst::BarSync { id: 0, threads: None, aligned: true }));

    let reg_decls = with_ring_registers(vec![
        PtxRegDecl::named(
            PtxType::Pred,
            &[
                "%p_t0", "%p_kdone", "%p_wait", "%p_wrap", "%p_v", "%p_r_in", "%p_k_in",
                "%p_row_ok", "%p_col_ok", "%p_valid", "%p_q0", "%p_vnan", "%p_mnan", "%p_mok",
                "%p_gt", "%p_eq", "%p_clt", "%p_take", "%p_bnan", "%p_istgt", "%p_ninf", "%p_tf_nan",
            ],
        ),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::B16, &["%h0"]),
        PtxRegDecl::named(
            PtxType::B32,
            &["%r_fa0", "%r_fa1", "%r_fa2", "%r_fa3", "%r_fb0", "%r_fb1", "%r_sfa", "%r_sfb", "%b_si", "%b_so"],
        ),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_M", "%r_V", "%r_K", "%r_kt", "%r_kbytes", "%r_tid", "%r_nt", "%r_mt",
                "%r_arow", "%r_bcol", "%r_smem", "%r_t16", "%r_bars", "%r_w", "%r_wmi", "%r_wni",
                "%r_wm", "%r_wn", "%r_l0", "%r_l1", "%r_la", "%r_lb", "%r_ln", "%r_grp",
                "%r_lquad", "%r_pr", "%r_stage", "%r_par", "%r_kidx", "%r_sbase", "%r_bbase",
                "%r_boff", "%r_fbar", "%r_kcoord", "%r_koff", "%r_off", "%r_lr", "%r_lc",
                "%r_dst", "%r_remk", "%r_src_row", "%r_aaddr", "%r_baddr", "%r_swz_r",
                "%r_lrow_base", "%r_lrow", "%r_grow", "%r_cbase", "%r_gc0", "%r_gcol",
                "%r_tgt_col", "%r_best", "%r_best1", "%r_shfl", "%r_soff", "%r_cvt",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_tmap_a", "%rd_tmap_b", "%rd_a", "%rd_b", "%rd_tgt", "%rd_bias", "%rd_out_m",
                "%rd_out_l", "%rd_out_t", "%rd_out_r", "%rd_out_b", "%rd_out_z", "%rd_smem", "%rd_ep_off",
                "%rd_ep_ptr",
            ],
        ),
        PtxRegDecl::bank(PtxType::F32, "%f", n_acc_regs),
        PtxRegDecl::named(
            PtxType::F32,
            &[
                "%f_m", "%f_m0", "%f_m1", "%f_l", "%f_l1", "%f_t", "%f_t1", "%f_r", "%f_r1",
                "%f_diff", "%f_e", "%f_shfl", "%f_ep_tmp",
            ],
        ),
    ]);

    block_kernel(
        kernel_name, params, [plan.threads_per_block, 1, 1],
        (Some(1), None), Some("smem_pool".into()),
        reg_decls, body.into(),
    )
}

/// Emits a Stage 4 vocab-tiled fused `linear_ce` forward kernel across ALL NVIDIA GPU families
/// (`sm_80`..`sm_120a`), producing `[ceil(V / tile_n), M]` online-softmax summaries without
/// materializing `[M, V]` logits.
pub fn emit_linear_ce_fwd_ptx(spec: LinearCeSpec) -> Result<GeneratedKernel, EmitError<GemmPlanError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(GemmPlanError::Legalize)?;
    emit_linear_ce_fwd_ptx_with_facts(spec, facts)
}

/// Plans a Stage 4 vocab-tiled fused `linear_ce` forward kernel under explicit
/// [`NvidiaTargetFacts`] without emitting PTX or running `audit_protocol`.
pub fn plan_linear_ce_fwd_with_facts(
    spec: LinearCeSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedGemmKernel, EmitError<GemmPlanError>> {
    if !matches!(spec.req.kind, GemmKernelKind::LinearCe)
        || facts.target_sm != spec.target_sm
        || spec.keep_oob_logsumexp
    {
        return Err(GemmPlanError::TileUnsupportedOnFamily.into());
    }
    let mut plan = one_tile(spec.req, derive_gemm_plan(spec.req, facts)?);
    if spec.req.requested_stages == 0 {
        let out_tiles = u64::from(spec.req.m.div_ceil(plan.tile_m))
            .saturating_mul(u64::from(spec.req.n.div_ceil(plan.tile_n)));
        if let Some(s) = blackwell_half_smem_stages(plan, out_tiles, facts)
            && let Ok(capped) = derive_gemm_plan(GemmPlanRequest { requested_stages: s, ..spec.req }, facts)
        {
            plan = one_tile(spec.req, capped);
        }
    }
    let req = spec.req;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let exec_family = plan.exec_family();
    let isa_plan =
        legalize_gemm_isa_request(spec.target_sm, req, plan, exec_family, facts)?;

    let spec_key = format!(
        "rime_lce_fwd_{}_{}{}{}{}{}{}{}_{}x{}x{}_s{}_{}",
        req.dtype.ptx_elem(),
        req.epilogue.tag(),
        if spec.round_logits { "_rnd" } else { "" },
        if spec.emit_best { "_best" } else { "" },
        if spec.store_logits { "_z" } else { "" },
        if req.accurate { "_acc" } else { "" },
        if req.uses_pdl { "_pdl" } else { "" },
        if plan.uses_tma { "" } else { "_st" },
        plan.tile_m,
        plan.tile_n,
        plan.tile_k,
        plan.stages,
        arch,
    );
    let kernel_name = crate::codegen::ir::kernel_symbol(
        &format!("rime_lce_fwd_{}", req.dtype.tag()),
        &spec_key,
    );

    let (params, formal_abi) = build_linear_ce_fwd_abi(spec, plan)?;
    Ok(PlannedGemmKernel {
        target_sm: spec.target_sm,
        isa_plan,
        launch_plan: Some(plan),
        exec_family,
        b_kn_swz: None,
        tmem_columns: plan.tmem_columns,
        threads_per_block: plan.threads_per_block,
        formal_abi,
        kernel_name,
        params,
    })
}

/// Emits a Stage 4 vocab-tiled fused `linear_ce` forward kernel under explicit [`NvidiaTargetFacts`].
pub fn emit_linear_ce_fwd_ptx_with_facts(
    spec: LinearCeSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<GemmPlanError>> {
    let planned = plan_linear_ce_fwd_with_facts(spec, facts)?;
    let plan = planned
        .launch_plan
        .ok_or(GemmPlanError::TileUnsupportedOnFamily)?;
    let kernel = match planned.exec_family {
        ProductPath::Tcgen05 => {
            build_linear_ce_blackwell(spec, plan, facts, planned.kernel_name, planned.params)
        }
        ProductPath::Wgmma => {
            build_linear_ce_hopper(spec, plan, planned.kernel_name, planned.params)
        }
        ProductPath::MmaSync(_) => {
            build_linear_ce_mma_sync(spec, plan, planned.kernel_name, planned.params)
        }
    };
    certify_kernel(
        Emitter::LinearCe,
        facts,
        planned.isa_plan,
        planned.tmem_columns,
        kernel,
        planned.formal_abi,
    )
}

/// Emits the deterministic companion merge kernel (`emit_linear_ce_merge_ptx`) reducing vocab-tile
/// summaries `[col_tiles, M]` into final per-row `(loss, peak, l, rest[, best])` of shape `[M]`.
pub fn emit_linear_ce_merge_ptx(spec: LinearCeSpec) -> Result<GeneratedKernel, EmitError<GemmPlanError>> {
    let facts = NvidiaTargetFacts::for_sm(spec.target_sm).map_err(GemmPlanError::Legalize)?;
    emit_linear_ce_merge_ptx_with_facts(spec, facts)
}

/// Plans `linear_ce_merge` under explicit [`NvidiaTargetFacts`] without emitting PTX or running
/// `audit_protocol`.
pub fn plan_linear_ce_merge_with_facts(
    spec: LinearCeSpec,
    facts: NvidiaTargetFacts,
) -> Result<PlannedGemmKernel, GemmPlanError> {
    if !matches!(spec.req.kind, GemmKernelKind::LinearCeMerge)
        || facts.target_sm != spec.target_sm
        || spec.round_logits
        || spec.store_logits
        || spec.req.epilogue.has_bias()
    {
        return Err(GemmPlanError::TileUnsupportedOnFamily);
    }
    let plan = derive_gemm_plan(spec.req, facts)?;
    let req = spec.req;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let threads: u32 = plan.threads_per_block;

    let legalize_req = IsaRequest {
        target_sm: spec.target_sm,
        mma_dtype: req.dtype,
        tile_m: 1,
        tile_n: threads,
        tile_k: 1,
        stages: 1,
        smem_bytes: 0,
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
    let isa_plan = legalize_gemm_aux_request(legalize_req, facts, req.dtype, req.output_dtype)?;
    let kernel_name = crate::codegen::ir::kernel_symbol(
        "rime_lce_merge",
        &format!(
            "rime_lce_merge{}{}{}{}_{}",
            if spec.emit_best { "_best" } else { "" },
            if spec.keep_oob_logsumexp { "_oob_lse" } else { "" },
            if req.accurate { "_acc" } else { "" },
            if req.uses_pdl { "_pdl" } else { "" },
            arch,
        ),
    );

    let f32_mask = dtype_bit(BufferDType::F32);
    let s32_mask = dtype_bit(BufferDType::S32);
    let d_any = DimConstraint::AnyPos;
    let eq_ct = DimConstraint::EqArgDim { arg: 0, dim: 0 };
    let eq_m = DimConstraint::EqArgDim { arg: 0, dim: 1 };
    let mut ab = GemmAbiBuilder::new(14);
    ab.push_device_arg("p_in_m", gemm_buf_2d(f32_mask, d_any, d_any));
    let in_f32_spec = gemm_buf_2d(f32_mask, eq_ct, eq_m);
    for name in ["p_in_l", "p_in_t", "p_in_r"] {
        ab.push_device_arg(name, in_f32_spec);
    }
    if spec.emit_best {
        ab.push_device_arg("p_in_b", gemm_buf_2d(s32_mask, eq_ct, eq_m));
    }
    ab.push_device_arg("p_targets", gemm_buf_1d(s32_mask, eq_m));
    let out_f32_spec = gemm_buf_1d(f32_mask, eq_m);
    for name in ["p_loss", "p_peak", "p_l", "p_rest"] {
        ab.push_ret(name, out_f32_spec);
    }
    if spec.emit_best {
        ab.push_ret("p_best", gemm_buf_1d(s32_mask, eq_m));
    }
    ab.push_scalar_u32s(&[
        ("p_col_tiles", ScalarParamRule::EqArgDim { arg: 0, dim: 0 }),
        ("p_m", ScalarParamRule::EqArgDim { arg: 0, dim: 1 }),
        ("p_v", ScalarParamRule::Fixed(req.n)),
    ]);
    let grid = [GridDimRule::CeilDivArgDim { arg: 0, dim: 1, div: threads, mul: 1 }, GridDimRule::Fixed(1), GridDimRule::Fixed(1)];
    Ok(PlannedGemmKernel::auxiliary(spec.target_sm, isa_plan, plan, kernel_name, ab.build_abi(threads, grid, 0)))
}

/// Emits `linear_ce_merge` under explicit [`NvidiaTargetFacts`].
pub fn emit_linear_ce_merge_ptx_with_facts(
    spec: LinearCeSpec,
    facts: NvidiaTargetFacts,
) -> Result<GeneratedKernel, EmitError<GemmPlanError>> {
    let planned = plan_linear_ce_merge_with_facts(spec, facts)?;
    let req = spec.req;
    let threads = planned.threads_per_block;

    let mut body = Vec::with_capacity(140);
    body.push("// Stage 4 deterministic LinearCe vocab-tile summary merge".into());
    if req.uses_pdl {
        body.emit(Line::instruction(Typed::DependencyWait));
    }
    for (p, r) in [
        ("p_in_m", "%rd_in_m"),
        ("p_in_l", "%rd_in_l"),
        ("p_in_t", "%rd_in_t"),
        ("p_in_r", "%rd_in_r"),
        ("p_targets", "%rd_tgt"),
        ("p_loss", "%rd_loss"),
        ("p_peak", "%rd_peak"),
        ("p_l", "%rd_l"),
        ("p_rest", "%rd_rest"),
    ] {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec![r.to_string().into()], addr: ins::Addr { base: ins::Operand::Symbol(p.to_string()), offset: 0 } }));
        body.push(format!("cvta.to.global.u64 {r}, {r};"));
    }
    if spec.emit_best {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_in_b".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_in_b".into()), offset: 0 } }));
        body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_in_b", [vreg_op("%rd_in_b")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_best".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_best".into()), offset: 0 } }));
        body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_best", [vreg_op("%rd_best")]));
    }
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_CT".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_col_tiles".into()), offset: 0 } }));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_M".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_m".into()), offset: 0 } }));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_V".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_v".into()), offset: 0 } }));

    body.emit(Line::scalar(Alu::MovU32, "%r_row", [ins::Operand::Special(ins::SpecialReg::Ctaid(ins::Axis::X))]));
    body.emit(Line::scalar(Alu::MovU32, "%r_tid", [ins::Operand::Special(ins::SpecialReg::Tid(ins::Axis::X))]));
    body.emit(Line::scalar(Alu::MadLoU32, "%r_row", [vreg_op("%r_row"), imm(threads as u64), vreg_op("%r_tid")]));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_oob", [vreg_op("%r_row"), vreg_op("%r_M")]));
    body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: "L_EXIT".into() }));

    // Pass 1: global peak, NaN-first/smallest-index best, and target logit sum.
    body.emit(Line::scalar(Alu::MovF32, "%f_peak", [ins::Operand::Imm(ins::Imm::F32(0xFF800000))]));
    body.emit(Line::scalar(Alu::MovF32, "%f_tsum", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    body.emit(Line::scalar(Alu::MovU32, "%r_best", [imm(0)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_ct", [imm(0)]));
    body.emit(Line::Label("L_P1".into()));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_done", [vreg_op("%r_ct"), vreg_op("%r_CT")]));
    body.emit(Line::guarded("%p_done", false, Typed::Bra { target: "L_P1_END".into() }));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_ct"), vreg_op("%r_M")]));
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ptr", [vreg_op("%r_row")]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_off", [vreg_op("%rd_off"), vreg_op("%rd_ptr")]));
    body.emit(Line::scalar(Alu::ShlB64, "%rd_off", [vreg_op("%rd_off"), imm(2)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_in_m"), vreg_op("%rd_off")]));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_mi".into()], addr: ins::Addr::from("%rd_ptr") }));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_in_t"), vreg_op("%rd_off")]));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_ti".into()], addr: ins::Addr::from("%rd_ptr") }));
    body.emit(Line::scalar(Alu::AddF32, "%f_tsum", [vreg_op("%f_tsum"), vreg_op("%f_ti")]));
    if spec.emit_best {
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_in_b"), vreg_op("%rd_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_bi".into()], addr: ins::Addr::from("%rd_ptr") }));
    }
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_first", [vreg_op("%r_ct"), imm(0)]));
    body.emit(Line::guarded("%p_first", true, Typed::Bra { target: "L_P1_CMP".into() }));
    body.emit(Line::scalar(Alu::MovF32, "%f_peak", [vreg_op("%f_mi")]));
    if spec.emit_best {
        body.emit(Line::scalar(Alu::MovU32, "%r_best", [vreg_op("%r_bi")]));
    }
    body.emit(Line::instruction(Typed::Bra { target: "L_P1_NEXT".into() }));
    body.emit(Line::Label("L_P1_CMP".into()));
    emit_nan_first_max_update(&mut body, "%f_mi", "%r_bi", "%f_peak", "%r_best", spec.emit_best);
    body.emit(Line::Label("L_P1_NEXT".into()));
    body.emit(Line::scalar(Alu::AddU32, "%r_ct", [vreg_op("%r_ct"), imm(1)]));
    body.emit(Line::instruction(Typed::Bra { target: "L_P1".into() }));
    body.emit(Line::Label("L_P1_END".into()));

    // Pass 2: rescale and sum `l` and `rest` across all vocab tiles.
    body.emit(Line::scalar(Alu::MovF32, "%f_ltot", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    body.emit(Line::scalar(Alu::MovF32, "%f_rtot", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    body.emit(Line::scalar(Alu::MovU32, "%r_ct", [imm(0)]));
    body.emit(Line::Label("L_P2".into()));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_done", [vreg_op("%r_ct"), vreg_op("%r_CT")]));
    body.emit(Line::guarded("%p_done", false, Typed::Bra { target: "L_P2_END".into() }));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_ct"), vreg_op("%r_M")]));
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ptr", [vreg_op("%r_row")]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_off", [vreg_op("%rd_off"), vreg_op("%rd_ptr")]));
    body.emit(Line::scalar(Alu::ShlB64, "%rd_off", [vreg_op("%rd_off"), imm(2)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_in_m"), vreg_op("%rd_off")]));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_mi".into()], addr: ins::Addr::from("%rd_ptr") }));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_in_l"), vreg_op("%rd_off")]));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_li".into()], addr: ins::Addr::from("%rd_ptr") }));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_in_r"), vreg_op("%rd_off")]));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_ri".into()], addr: ins::Addr::from("%rd_ptr") }));
    emit_safe_exp_diff_f32(&mut body, "%f_sc", "%f_mi", "%f_peak", req.accurate);
    body.emit(Line::scalar(Alu::FmaF32, "%f_ltot", [vreg_op("%f_li"), vreg_op("%f_sc"), vreg_op("%f_ltot")]));
    body.emit(Line::scalar(Alu::FmaF32, "%f_rtot", [vreg_op("%f_ri"), vreg_op("%f_sc"), vreg_op("%f_rtot")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_ct", [vreg_op("%r_ct"), imm(1)]));
    body.emit(Line::instruction(Typed::Bra { target: "L_P2".into() }));
    body.emit(Line::Label("L_P2_END".into()));

    // Compute per-row cross-entropy loss (`0.0` for out-of-range targets when `!keep_oob_logsumexp`,
    // else `peak + log(mass)` since `tsum == 0.0` for out-of-range targets).
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op("%r_row"), imm(4)]));
    let lg2 = if req.accurate {
        "lg2.approx.f32"
    } else {
        "lg2.approx.ftz.f32"
    };
    body.push(format!("{lg2} %f_logl, %f_ltot;"));
    body.emit(Line::scalar(Alu::MulF32, "%f_logl", [vreg_op("%f_logl"), ins::Operand::Imm(ins::Imm::F32(0x3F317218))])); // ln(2)
    body.emit(Line::scalar(Alu::SubF32, "%f_loss", [vreg_op("%f_peak"), vreg_op("%f_tsum")]));
    body.emit(Line::scalar(Alu::AddF32, "%f_loss", [vreg_op("%f_loss"), vreg_op("%f_logl")]));
    if !spec.keep_oob_logsumexp {
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_tgt"), vreg_op("%rd_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_tgt".into()], addr: ins::Addr::from("%rd_ptr") }));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_tok_ok", [vreg_op("%r_tgt"), vreg_op("%r_V")]));
        body.emit(Line::scalar(Alu::SelpF32, "%f_loss", [vreg_op("%f_loss"), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_tok_ok")]));
    }

    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_loss"), vreg_op("%rd_off")]));
    body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op("%f_loss")], addr: ins::Addr::from("%rd_ptr") }));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_peak"), vreg_op("%rd_off")]));
    body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op("%f_peak")], addr: ins::Addr::from("%rd_ptr") }));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_l"), vreg_op("%rd_off")]));
    body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op("%f_ltot")], addr: ins::Addr::from("%rd_ptr") }));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_rest"), vreg_op("%rd_off")]));
    body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op("%f_rtot")], addr: ins::Addr::from("%rd_ptr") }));
    if spec.emit_best {
        body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_best"), vreg_op("%rd_off")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::U32, src: vec![vreg_op("%r_best")], addr: ins::Addr::from("%rd_ptr") }));
    }

    body.emit(Line::Label("L_EXIT".into()));
    emit_pdl_barrier_exit(&mut body, req.uses_pdl, Some(crate::codegen::inst::PtxInst::BarSync { id: 0, threads: None, aligned: true }));

    let reg_decls = vec![
        PtxRegDecl::named(
            PtxType::Pred,
            &[
                "%p_oob", "%p_done", "%p_first", "%p_vnan", "%p_mnan", "%p_mok", "%p_gt", "%p_eq",
                "%p_clt", "%p_take", "%p_bnan", "%p_ninf", "%p_tok_ok",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U32,
            &["%r_CT", "%r_M", "%r_V", "%r_tid", "%r_row", "%r_ct", "%r_best", "%r_bi", "%r_tgt"],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_in_m", "%rd_in_l", "%rd_in_t", "%rd_in_r", "%rd_in_b", "%rd_tgt", "%rd_loss",
                "%rd_peak", "%rd_l", "%rd_rest", "%rd_best", "%rd_off", "%rd_ptr",
            ],
        ),
        PtxRegDecl::named(
            PtxType::F32,
            &[
                "%f_peak", "%f_tsum", "%f_mi", "%f_ti", "%f_ltot", "%f_rtot", "%f_li", "%f_ri",
                "%f_diff", "%f_sc", "%f_logl", "%f_loss",
            ],
        ),
    ];

    let kernel = block_kernel(
        planned.kernel_name, planned.params, [threads, 1, 1],
        (Some(1), None), None,
        reg_decls, body.into(),
    );
    certify_kernel(
        Emitter::LinearCeMerge,
        facts,
        planned.isa_plan,
        0,
        kernel,
        planned.formal_abi,
    )
}
