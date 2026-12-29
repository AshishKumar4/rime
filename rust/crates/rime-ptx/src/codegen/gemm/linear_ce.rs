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

use rime_facts::TargetSm;

use crate::codegen::abi::{
    DimConstraint, FormalBufferSpec, FormalKernelAbi, FormalParamRole, GridDimRule,
    ScalarParamRule, derive_expected_tma_spec, dtype_bit, mma_dtype_mask,
};
use crate::codegen::certify::{EmitError, certify_kernel};
use crate::codegen::prefetch::{
    Copies, SplitBarriers, StepRing, emit_producer, emit_shared_ring, emit_split_ring,
    insert_tmem_free, one_tile, with_ring_registers,
};
use crate::codegen::gemm::ring::WsRing;
use crate::codegen::sync_check::Ring;
use crate::codegen::ratchet::Emitter;
use crate::codegen::gemm::epilogue::{
    PlannedGemmKernel, TileRowSource, StageLayout, emit_stage_rowmajor_tile_to_smem, format_hopper_wgmma_ss_inst,
    legalize_gemm_aux_request, legalize_gemm_isa_request,
};
use crate::codegen::rows::primitives::emit_round_to_io_f32;
use crate::codegen::gemm::plan::{
    GemmKernelKind, GemmLaunchPlan, GemmPlanError, GemmPlanRequest,
    derive_gemm_plan,
};
use crate::codegen::gemm::staging::{Staging, stage_atom_bytes, stage_lbo_sbo};
use crate::codegen::ir::{
    GeneratedKernel, KernelDirectives, MmaDType, PtxKernel, PtxParam, PtxParamKind,
    PtxRegDecl, PtxType, SwizzleMode, emit_tcgen05_local_row_map, encode_smem_matrix_desc,
    encode_tcgen05_idesc, encode_tcgen05_smem_desc, hopper_setmaxnreg_budgets,
};
use crate::codegen::legalize::{IsaRequest, NvidiaIsaFamily, NvidiaTargetFacts};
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
    body.push(format!("setp.nan.f32 %p_vnan, {val_reg}, {val_reg};"));
    body.push(format!("setp.eq.f32 %p_mok, {m_reg}, {m_reg};"));
    body.push(format!("setp.gt.f32 %p_gt, {val_reg}, {m_reg};"));
    if track_best {
        body.push(format!("setp.eq.f32 %p_eq, {val_reg}, {m_reg};"));
        body.push(format!("setp.lt.u32 %p_clt, {col_reg}, {best_reg};"));
        body.push("and.pred %p_eq, %p_eq, %p_clt;".into());
        body.push("or.pred %p_gt, %p_gt, %p_eq;".into());
        body.push("or.pred %p_take, %p_gt, %p_vnan;".into());
        body.push("and.pred %p_take, %p_take, %p_mok;".into());
        body.push(format!("setp.nan.f32 %p_mnan, {m_reg}, {m_reg};"));
        body.push("and.pred %p_bnan, %p_vnan, %p_mnan;".into());
        body.push("and.pred %p_bnan, %p_bnan, %p_clt;".into());
        body.push("or.pred %p_take, %p_take, %p_bnan;".into());
        body.push(format!("selp.f32 {m_reg}, {val_reg}, {m_reg}, %p_take;"));
        body.push(format!("selp.u32 {best_reg}, {col_reg}, {best_reg}, %p_take;"));
    } else {
        body.push("or.pred %p_take, %p_gt, %p_vnan;".into());
        body.push("and.pred %p_take, %p_take, %p_mok;".into());
        body.push(format!("selp.f32 {m_reg}, {val_reg}, {m_reg}, %p_take;"));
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
    body.push("selp.f32 %f_diff, 0fFF800000, %f_diff, %p_ninf;".into());
    body.push("mul.f32 %f_diff, %f_diff, 0f3FB8AA3B;".into()); // log2(e)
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
        body.push(format!("mov.b32 %b_si, {m_reg};"));
        body.push(format!(
            "shfl.sync.bfly.b32 %b_so, %b_si, {delta}, 31, 0xffffffff;"
        ));
        body.push("mov.b32 %f_shfl, %b_so;".into());
        if track_best {
            body.push(format!("mov.b32 %b_si, {best_reg};"));
            body.push(format!(
                "shfl.sync.bfly.b32 %b_so, %b_si, {delta}, 31, 0xffffffff;"
            ));
            body.push("mov.b32 %r_shfl, %b_so;".into());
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
        body.push("mov.b32 %f_shfl, %b_so;".into());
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
        body.push(format!("mul.wide.u32 %rd_ep_off, {col_reg}, 4;"));
        body.push("add.u64 %rd_ep_ptr, %rd_bias, %rd_ep_off;".into());
        body.push("ld.global.f32 %f_ep_tmp, [%rd_ep_ptr];".into());
        body.push(format!("add.f32 {z_reg}, {z_reg}, %f_ep_tmp;"));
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
    body.push(format!("mul.wide.u32 %rd_ep_off, {row_reg}, %r_V;"));
    body.push(format!("cvt.u64.u32 %rd_ep_ptr, {col_reg};"));
    body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
    body.push(format!("shl.b64 %rd_ep_off, %rd_ep_off, {bytes_log2};"));
    body.push("add.u64 %rd_ep_ptr, %rd_out_z, %rd_ep_off;".into());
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
    body.push("add.u32 %r_zcol, %r_bcol, %r_off;".into());
    if known_full {
        body.push("and.b32 %r_zal, %r_V, 7;".into());
        body.push("setp.eq.u32 %p_zv, %r_zal, 0;".into());
        body.push(format!("@!%p_zv bra L_Z_SCALAR_{tag};"));
        let narrow = match dtype {
            MmaDType::Bf16 => Some("cvt.rn.bf16x2.f32"),
            MmaDType::F16 => Some("cvt.rn.f16x2.f32"),
            _ => None,
        };
        let bytes_log2 = if narrow.is_some() { 1 } else { 2 };
        body.push("mul.wide.u32 %rd_ep_off, %r_grow, %r_V;".into());
        body.push("cvt.u64.u32 %rd_ep_ptr, %r_zcol;".into());
        body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
        body.push(format!("shl.b64 %rd_ep_off, %rd_ep_off, {bytes_log2};"));
        body.push("add.u64 %rd_ep_ptr, %rd_out_z, %rd_ep_off;".into());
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
        body.push(format!("bra L_Z_DONE_{tag};"));
        body.push(format!("L_Z_SCALAR_{tag}:"));
    }
    for c in 0..count {
        body.push(format!("add.u32 %r_gcol, %r_zcol, {c};"));
        if !known_full {
            body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_V;".into());
            body.push("and.pred %p_valid, %p_row_ok, %p_col_ok;".into());
            body.push(format!("@!%p_valid bra L_Z_C_{tag}_{c};"));
        }
        emit_store_logit(body, &format!("%f{c}"), "%r_grow", "%r_gcol", dtype);
        if !known_full {
            body.push(format!("L_Z_C_{tag}_{c}:"));
        }
    }
    if known_full {
        body.push(format!("L_Z_DONE_{tag}:"));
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

    let mut params = Vec::with_capacity(14);
    let mut param_roles = Vec::with_capacity(14);
    let mut scalar_rules = Vec::with_capacity(14);
    let mut tma_expectations = Vec::new();

    if plan.uses_tma {
        params.push(PtxParam { name: "tmap_a".into(), kind: PtxParamKind::TensorMap });
        params.push(PtxParam { name: "tmap_b".into(), kind: PtxParamKind::TensorMap });
        param_roles.push(FormalParamRole::TmaInput(0));
        param_roles.push(FormalParamRole::TmaInput(1));
        tma_expectations.push(
            derive_expected_tma_spec(0, 2, plan.tile_m, plan.tile_k, req.dtype, plan.swizzle)
                .map_err(EmitError::<GemmPlanError>::Internal)?,
        );
        tma_expectations.push(
            derive_expected_tma_spec(1, 2, plan.tile_n, plan.tile_k, req.dtype, plan.swizzle)
                .map_err(EmitError::<GemmPlanError>::Internal)?,
        );
    } else {
        params.push(PtxParam { name: "p_a".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        params.push(PtxParam { name: "p_b".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(0));
        param_roles.push(FormalParamRole::DeviceArg(1));
    }
    scalar_rules.extend([ScalarParamRule::Any, ScalarParamRule::Any]);

    let mut arg_specs = vec![
        FormalBufferSpec { dtype_mask: in_mask, rank: Some(2), dims: [d_any, k_rule, d_any, d_any, d_any], same_dtype_as_arg: None },
        FormalBufferSpec { dtype_mask: in_mask, rank: Some(2), dims: [d_any, eq_k, d_any, d_any, d_any], same_dtype_as_arg: Some(0) },
    ];

    // arg 2: `p_targets [M]` (`S32`).
    params.push(PtxParam { name: "p_targets".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    param_roles.push(FormalParamRole::DeviceArg(2));
    arg_specs.push(FormalBufferSpec { dtype_mask: s32_mask, rank: Some(1), dims: [eq_m, d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
    scalar_rules.push(ScalarParamRule::Any);

    // Optional arg 3: `p_bias [V]` (`F32`).
    if req.epilogue.has_bias() {
        params.push(PtxParam { name: "p_bias".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(3));
        arg_specs.push(FormalBufferSpec { dtype_mask: f32_mask, rank: Some(1), dims: [eq_v, d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    }

    // Results: `out_m`, `out_l`, `out_t`, `out_r` `[col_tiles, M]` (`F32`), + optional `out_b` (`S32`).
    let sum_spec = FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [ct_dim, eq_m, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None };
    let mut ret_specs = vec![sum_spec, sum_spec, sum_spec, sum_spec];
    for (idx, name) in ["p_out_m", "p_out_l", "p_out_t", "p_out_r"].iter().enumerate() {
        params.push(PtxParam { name: (*name).into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(idx as u8));
        scalar_rules.push(ScalarParamRule::Any);
    }
    if spec.emit_best {
        ret_specs.push(FormalBufferSpec { dtype_mask: s32_mask, rank: Some(2), dims: [ct_dim, eq_m, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
        params.push(PtxParam { name: "p_out_b".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(4));
        scalar_rules.push(ScalarParamRule::Any);
    }
    // Optional `out_z [M, V]` in the input dtype, after the summaries (`store_logits`).
    if spec.store_logits {
        ret_specs.push(FormalBufferSpec { dtype_mask: in_mask, rank: Some(2), dims: [eq_m, eq_v, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: Some(0) });
        params.push(PtxParam { name: "p_out_z".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(4 + u8::from(spec.emit_best)));
        scalar_rules.push(ScalarParamRule::Any);
    }

    params.push(PtxParam { name: "p_m".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_v".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_k".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    param_roles.extend([
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarU32,
    ]);
    scalar_rules.extend([
        ScalarParamRule::EqArgDim { arg: 0, dim: 0 },
        ScalarParamRule::EqArgDim { arg: 1, dim: 0 },
        ScalarParamRule::EqArgDim { arg: 0, dim: 1 },
    ]);

    let abi = FormalKernelAbi { param_roles,
    scalar_rules,
    arg_specs,
    ret_specs, scratch_specs: Vec::new(), allowed_aliases: Vec::new(), zeroed_ret_indices: Vec::new(), required_block: [plan.threads_per_block, 1, 1],
    required_cluster: [1, 1, 1],
    grid_rules: [
        GridDimRule::CeilDivArgDim { arg: 1, dim: 0, div: plan.tile_n, mul: 1 },
        GridDimRule::CeilDivArgDim { arg: 0, dim: 0, div: plan.tile_m, mul: 1 },
        GridDimRule::Fixed(1),
    ],
    smem_bytes: plan.smem_bytes,
    subbyte_fp4: false,
    tma_expectations,
    starts: Default::default(), ptx_blake3: [0u8; 32], };
    Ok((params, abi))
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
            body.push(format!("add.u32 {k_reg}, {k_reg}, {atom_elems};"));
        }
        let a_off = atom * a_atom_bytes;
        let b_off = atom * b_atom_bytes;
        let a_dst = if a_off == 0 {
            format!("[{a_base_reg}]")
        } else {
            format!("[{a_base_reg} + {a_off}]")
        };
        let b_dst = if b_off == 0 {
            format!("[{b_base_reg}]")
        } else {
            format!("[{b_base_reg} + {b_off}]")
        };
        body.push(format!(
            "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes {a_dst}, [%rd_tmap_a, {{{k_reg}, {m_reg}}}], [{bar_reg}];"
        ));
        body.push(format!(
            "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes {b_dst}, [%rd_tmap_b, {{{k_reg}, {n_reg}}}], [{bar_reg}];"
        ));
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
    body.push(format!("mul.wide.u32 %rd_ep_off, {nt_reg}, %r_M;"));
    body.push(format!("cvt.u64.u32 %rd_ep_ptr, {row_reg};"));
    body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
    body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
    body.push("add.u64 %rd_ep_ptr, %rd_out_m, %rd_ep_off;".into());
    body.push(format!("st.global.f32 [%rd_ep_ptr], {m_reg};"));
    body.push("add.u64 %rd_ep_ptr, %rd_out_l, %rd_ep_off;".into());
    body.push(format!("st.global.f32 [%rd_ep_ptr], {l_reg};"));
    body.push("add.u64 %rd_ep_ptr, %rd_out_t, %rd_ep_off;".into());
    body.push(format!("st.global.f32 [%rd_ep_ptr], {t_reg};"));
    body.push("add.u64 %rd_ep_ptr, %rd_out_r, %rd_ep_off;".into());
    body.push(format!("st.global.f32 [%rd_ep_ptr], {r_reg};"));
    if emit_best {
        body.push("add.u64 %rd_ep_ptr, %rd_out_b, %rd_ep_off;".into());
        body.push(format!("st.global.u32 [%rd_ep_ptr], {best_reg};"));
    }
}

/// Blackwell DC (`sm_100a`/`sm_103a`) `tcgen05` + TMEM zero-shuffle 1-thread-per-row `LinearCe`.
fn build_linear_ce_blackwell(
    spec: LinearCeSpec,
    plan: GemmLaunchPlan,
    kernel_name: String,
    params: Vec<PtxParam>,
) -> PtxKernel {
    let req = spec.req;
    let has_bias = req.epilogue.has_bias();
    let round_io = spec.round_logits.then(|| mma_to_round_io(req.dtype));
    let a_bytes = req.dtype.checked_tile_bytes(plan.tile_m * plan.tile_k).unwrap_or(0);
    let b_bytes = req.dtype.checked_tile_bytes(plan.tile_n * plan.tile_k).unwrap_or(0);
    let tx_bytes = a_bytes + b_bytes;
    let stage_stride = plan.stage_stride_bytes;
    let stages = plan.stages;
    let tma_bars = stage_stride * stages;
    let mma_bars = tma_bars + stages * 8;
    let tmem_addr_off = mma_bars + stages * 8;
    let idesc = encode_tcgen05_idesc(req.dtype, plan.tile_m, plan.tile_n);
    let desc = |rows: u32| {
        let (lbo, sbo) = stage_lbo_sbo(plan.swizzle, rows);
        encode_tcgen05_smem_desc(0, lbo, sbo, 0, plan.swizzle)
    };
    let (desc_a, desc_b) = (desc(plan.tile_m), desc(plan.tile_n));
    let tk_step = req.dtype.tcgen05_k();
    let k_subtiles = (plan.tile_k / tk_step).max(1);
    let k_sub_stride_bytes = req.dtype.checked_tile_bytes(tk_step).unwrap_or(16);
    let atom_bytes = stage_atom_bytes(req.dtype, plan.swizzle, plan.tile_k);
    let staging = Staging::of_tile(
        req.dtype,
        plan,
        tx_bytes,
        &[("%r_arow", "%r_M", plan.tile_m, 0), ("%r_bcol", "%r_V", plan.tile_n, a_bytes)],
    );

    let tc_kind = req.dtype.tcgen05_kind();
    let subtile_off =
        |rows: u32, ks: u32| tma_atom_subtile_offset(rows, atom_bytes, k_sub_stride_bytes, ks);
    let tile_n = plan.tile_n;

    let mut body = Vec::with_capacity(420);
    body.push("// Stage 4 Blackwell tcgen05 + TMEM zero-shuffle vocab-tiled LinearCe".into());
    if req.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    staging.emit_operand(&mut body, 0, "a");
    staging.emit_operand(&mut body, 1, "b");
    body.push("ld.param.u64 %rd_tgt, [p_targets];".into());
    body.push("cvta.to.global.u64 %rd_tgt, %rd_tgt;".into());
    if has_bias {
        body.push("ld.param.u64 %rd_bias, [p_bias];".into());
        body.push("cvta.to.global.u64 %rd_bias, %rd_bias;".into());
    }
    for (p, r) in [
        ("p_out_m", "%rd_out_m"),
        ("p_out_l", "%rd_out_l"),
        ("p_out_t", "%rd_out_t"),
        ("p_out_r", "%rd_out_r"),
    ] {
        body.push(format!("ld.param.u64 {r}, [{p}];"));
        body.push(format!("cvta.to.global.u64 {r}, {r};"));
    }
    if spec.emit_best {
        body.push("ld.param.u64 %rd_out_b, [p_out_b];".into());
        body.push("cvta.to.global.u64 %rd_out_b, %rd_out_b;".into());
    }
    if spec.store_logits {
        body.push("ld.param.u64 %rd_out_z, [p_out_z];".into());
        body.push("cvta.to.global.u64 %rd_out_z, %rd_out_z;".into());
    }
    body.push("ld.param.u32 %r_M, [p_m];".into());
    body.push("ld.param.u32 %r_V, [p_v];".into());
    body.push("ld.param.u32 %r_K, [p_k];".into());
    staging.emit_setup(&mut body);
    body.push(format!("add.u32 %r_kt, %r_K, {};", plan.tile_k - 1));
    body.push(format!("div.u32 %r_kt, %r_kt, {};", plan.tile_k));

    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("shr.u32 %r_warp, %r_tid, 5;".into());
    body.push("mov.u32 %r_nt, %ctaid.x;".into());
    body.push("mov.u32 %r_mt, %ctaid.y;".into());
    body.push("mov.u64 %rd_smem, smem_pool;".into());
    body.push("cvt.u32.u64 %r_smem, %rd_smem;".into());
    body.push(format!("add.u32 %r_tma_bars, %r_smem, {tma_bars};"));
    body.push(format!("add.u32 %r_mma_bars, %r_smem, {mma_bars};"));
    body.push(format!("add.u32 %r_taddr, %r_smem, {tmem_addr_off};"));
    body.push(format!("add.u32 %r_done, %r_smem, {};", tmem_addr_off + 8));
    staging.emit_bars(&mut body, "%r_smem", tmem_addr_off + 16);
    let loaded = staging.loaded_arrivals(plan.uses_tma);
    body.push("setp.eq.u32 %p_w0, %r_warp, 0;".into());
    body.push("setp.eq.u32 %p_t0, %r_tid, 0;".into());

    body.push("@!%p_w0 bra L_ALLOC_DONE;".into());
    body.push(format!(
        "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r_taddr], {};",
        plan.tmem_columns
    ));
    body.push("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;".into());
    body.push("L_ALLOC_DONE:".into());
    body.push("@!%p_t0 bra L_MBAR_DONE;".into());
    for s in 0..stages {
        let off = s * 8;
        body.push(format!("mbarrier.init.shared::cta.b64 [%r_tma_bars + {off}], {loaded};"));
        body.push(format!("mbarrier.init.shared::cta.b64 [%r_mma_bars + {off}], 1;"));
        staging.emit_bar_init(&mut body, s);
    }
    body.push("mbarrier.init.shared::cta.b64 [%r_done], 1;".into());
    body.push("L_MBAR_DONE:".into());
    body.push("fence.proxy.async.shared::cta;".into());
    body.push("bar.sync 0;".into());
    body.push("ld.shared.u32 %r_tmem, [%r_taddr];".into());

    body.push(format!("mul.lo.u32 %r_arow, %r_mt, {};", plan.tile_m));
    body.push(format!("mul.lo.u32 %r_bcol, %r_nt, {};", plan.tile_n));
    emit_tcgen05_local_row_map(&mut body, plan.tile_m, "%r_tid", "%r_warp", "%r_lrow", "%p_row_ok", "%r_tmp");
    body.push("add.u32 %r_grow, %r_arow, %r_lrow;".into());
    body.push("setp.lt.u32 %p_m_ok, %r_grow, %r_M;".into());
    body.push("and.pred %p_row_ok, %p_row_ok, %p_m_ok;".into());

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
        for ks in 0..k_subtiles {
            body.push(format!("mov.u32 %r_idesc, {idesc};"));
            let a_off = subtile_off(plan.tile_m, ks);
            let b_off = a_bytes + subtile_off(plan.tile_n, ks);
            if a_off == 0 {
                body.push("shr.u32 %r_da, %r_sbase, 4;".into());
            } else {
                body.push(format!("add.u32 %r_da, %r_sbase, {a_off};"));
                body.push("shr.u32 %r_da, %r_da, 4;".into());
            }
            body.push("and.b32 %r_da, %r_da, 0x3FFF;".into());
            body.push(format!("add.u32 %r_db, %r_sbase, {b_off};"));
            body.push("shr.u32 %r_db, %r_db, 4;".into());
            body.push("and.b32 %r_db, %r_db, 0x3FFF;".into());
            body.push("cvt.u64.u32 %rd_da, %r_da;".into());
            body.push(format!("or.b64 %rd_da, %rd_da, {desc_a};"));
            body.push("cvt.u64.u32 %rd_db, %r_db;".into());
            body.push(format!("or.b64 %rd_db, %rd_db, {desc_b};"));
            if ks == 0 {
                body.push("setp.ne.u32 %p_acc, %r_kidx, 0;".into());
            } else {
                body.push("setp.eq.u32 %p_acc, %r_tid, %r_tid;".into());
            }
            body.push(format!(
                "tcgen05.mma.cta_group::1.{tc_kind} [%r_tmem], %rd_da, %rd_db, %r_idesc, %p_acc;"
            ));
        }
    };
    emit_split_ring(&mut body, ring, bars, &staging, &load, &product);

    // Zero-shuffle 2-pass TMEM online softmax: each thread owns 1 full row (`%r_grow`).
    body.push("L_K_DONE:".into());
    body.push("tcgen05.fence::after_thread_sync;".into());
    body.push("shl.b32 %r_wbase, %r_warp, 21;".into());
    body.push("add.u32 %r_wbase, %r_tmem, %r_wbase;".into());
    body.push("mov.u32 %r_tgt_col, 0xFFFFFFFF;".into());
    body.push("@!%p_row_ok bra L_TGT_DONE;".into());
    body.push("mul.wide.u32 %rd_ep_off, %r_grow, 4;".into());
    body.push("add.u64 %rd_ep_ptr, %rd_tgt, %rd_ep_off;".into());
    body.push("ld.global.u32 %r_tgt_col, [%rd_ep_ptr];".into());
    body.push("L_TGT_DONE:".into());

    body.push("mov.f32 %f_m, 0fFF800000;".into()); // -inf
    body.push("mov.f32 %f_l, 0f00000000;".into());
    body.push("mov.f32 %f_t, 0f00000000;".into());
    body.push("mov.f32 %f_r, 0f00000000;".into());
    body.push("mov.u32 %r_best, %r_bcol;".into());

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
    let regs_tuple = (0..drain).map(|i| format!("%f{i}")).collect::<Vec<_>>().join(",");
    let emit_chunk_body = |body: &mut Vec<String>, tag: &str, next_lbl: &str| {
        body.push("add.u32 %r_gcol, %r_bcol, %r_off;".into());
        body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_V;".into());
        body.push("sub.u32 %r_zend, %r_V, %r_gcol;".into());
        body.push(format!("setp.ge.u32 %p_valid, %r_zend, {drain};"));
        body.push("and.pred %p_valid, %p_valid, %p_col_ok;".into());
        body.push("and.pred %p_valid, %p_valid, %p_row_ok;".into());
        body.push(format!("@!%p_valid bra L_P1_EDGE_{tag};"));
        // Full in-bounds chunk fast path (zero per-element bounds checks).
        body.push("mov.f32 %f_m0, %f_m;".into());
        if !spec.emit_best {
            body.push("mov.f32 %f_cm0, 0fFF800000; mov.f32 %f_cm1, 0fFF800000; mov.f32 %f_cm2, 0fFF800000; mov.f32 %f_cm3, 0fFF800000;".into());
            for c in 0..drain {
                let reg = format!("%f{c}");
                if c > 0 {
                    body.push("add.u32 %r_gcol, %r_gcol, 1;".into());
                }
                emit_logit_post_f32(body, &reg, "%r_gcol", round_io, has_bias);
                body.push(format!("max.NaN.f32 %f_cm{}, %f_cm{}, {reg};", c & 3, c & 3));
                body.push("setp.eq.u32 %p_istgt, %r_gcol, %r_tgt_col;".into());
                body.push(format!("selp.f32 %f_t, {reg}, %f_t, %p_istgt;"));
            }
            body.push("max.NaN.f32 %f_cm0, %f_cm0, %f_cm1; max.NaN.f32 %f_cm2, %f_cm2, %f_cm3;".into());
            body.push("max.NaN.f32 %f_cm0, %f_cm0, %f_cm2; max.NaN.f32 %f_m, %f_m, %f_cm0;".into());
        } else {
            for c in 0..drain {
                let reg = format!("%f{c}");
                if c > 0 {
                    body.push("add.u32 %r_gcol, %r_gcol, 1;".into());
                }
                emit_logit_post_f32(body, &reg, "%r_gcol", round_io, has_bias);
                emit_nan_first_max_update(body, &reg, "%r_gcol", "%f_m", "%r_best", true);
                body.push("setp.eq.u32 %p_istgt, %r_gcol, %r_tgt_col;".into());
                body.push(format!("selp.f32 %f_t, {reg}, %f_t, %p_istgt;"));
            }
        }
        if spec.store_logits {
            emit_store_logit_chunk(body, req.dtype, drain, true, &format!("F_{tag}"));
        }
        body.push("setp.eq.f32 %p_col_ok, %f_m0, %f_m;".into());
        body.push(format!("@%p_col_ok bra L_P1_F_NORSC_{tag};"));
        emit_safe_exp_diff_f32(body, "%f_e", "%f_m0", "%f_m", req.accurate);
        body.push("mul.f32 %f_l, %f_l, %f_e;".into());
        body.push("mul.f32 %f_r, %f_r, %f_e;".into());
        body.push(format!("L_P1_F_NORSC_{tag}:"));
        body.push("setp.eq.f32 %p_ninf, %f_m, 0fFF800000;".into());
        body.push(format!("@%p_ninf bra {next_lbl};"));
        let ex2 = if req.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };
        body.push("mov.f32 %f_cm0, 0f00000000; mov.f32 %f_cm1, 0f00000000; mov.f32 %f_cm2, 0f00000000; mov.f32 %f_cm3, 0f00000000;".into());
        body.push("mov.f32 %f_cr0, 0f00000000; mov.f32 %f_cr1, 0f00000000; mov.f32 %f_cr2, 0f00000000; mov.f32 %f_cr3, 0f00000000;".into());
        body.push("add.u32 %r_gcol, %r_bcol, %r_off;".into());
        for c in 0..drain {
            let reg = format!("%f{c}");
            let lane = c & 3;
            if c > 0 {
                body.push("add.u32 %r_gcol, %r_gcol, 1;".into());
            }
            body.push(format!("sub.f32 %f_diff, {reg}, %f_m; mul.f32 %f_diff, %f_diff, 0f3FB8AA3B; {ex2} %f_e, %f_diff;"));
            body.push(format!("add.f32 %f_cm{lane}, %f_cm{lane}, %f_e;"));
            body.push("setp.ne.u32 %p_istgt, %r_gcol, %r_tgt_col;".into());
            body.push("selp.f32 %f_e, %f_e, 0f00000000, %p_istgt;".into());
            body.push(format!("add.f32 %f_cr{lane}, %f_cr{lane}, %f_e;"));
        }
        body.push("add.f32 %f_cm0, %f_cm0, %f_cm1; add.f32 %f_cm2, %f_cm2, %f_cm3; add.f32 %f_cm0, %f_cm0, %f_cm2; add.f32 %f_l, %f_l, %f_cm0;".into());
        body.push("add.f32 %f_cr0, %f_cr0, %f_cr1; add.f32 %f_cr2, %f_cr2, %f_cr3; add.f32 %f_cr0, %f_cr0, %f_cr2; add.f32 %f_r, %f_r, %f_cr0;".into());
        body.push(format!("bra {next_lbl};"));

        // Partial / OOB edge chunk path.
        body.push(format!("L_P1_EDGE_{tag}:"));
        body.push("mov.f32 %f_m0, %f_m;".into());
        for c in 0..drain {
            let reg = format!("%f{c}");
            let lbl = format!("L_P1_EC_{tag}_{c}");
            if c > 0 {
                body.push("add.u32 %r_gcol, %r_gcol, 1;".into());
            }
            body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_V;".into());
            body.push("and.pred %p_valid, %p_row_ok, %p_col_ok;".into());
            body.push(format!("@!%p_valid bra {lbl};"));
            emit_logit_post_f32(body, &reg, "%r_gcol", round_io, has_bias);
            emit_nan_first_max_update(body, &reg, "%r_gcol", "%f_m", "%r_best", spec.emit_best);
            body.push("setp.eq.u32 %p_istgt, %r_gcol, %r_tgt_col;".into());
            body.push(format!("selp.f32 %f_t, {reg}, %f_t, %p_istgt;"));
            body.push(format!("{lbl}:"));
        }
        if spec.store_logits {
            emit_store_logit_chunk(body, req.dtype, drain, false, &format!("E_{tag}"));
        }
        body.push("setp.eq.f32 %p_col_ok, %f_m0, %f_m;".into());
        body.push(format!("@%p_col_ok bra L_P1_E_NORSC_{tag};"));
        emit_safe_exp_diff_f32(body, "%f_e", "%f_m0", "%f_m", req.accurate);
        body.push("mul.f32 %f_l, %f_l, %f_e;".into());
        body.push("mul.f32 %f_r, %f_r, %f_e;".into());
        body.push(format!("L_P1_E_NORSC_{tag}:"));
        body.push("add.u32 %r_gcol, %r_bcol, %r_off;".into());
        for c in 0..drain {
            let reg = format!("%f{c}");
            let lbl = format!("L_P2_EC_{tag}_{c}");
            if c > 0 {
                body.push("add.u32 %r_gcol, %r_gcol, 1;".into());
            }
            body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_V;".into());
            body.push("and.pred %p_valid, %p_row_ok, %p_col_ok;".into());
            body.push(format!("@!%p_valid bra {lbl};"));
            emit_safe_exp_diff_f32(body, "%f_e", &reg, "%f_m", req.accurate);
            body.push("add.f32 %f_l, %f_l, %f_e;".into());
            body.push("setp.ne.u32 %p_istgt, %r_gcol, %r_tgt_col;".into());
            body.push("selp.f32 %f_e, %f_e, 0f00000000, %p_istgt;".into());
            body.push("add.f32 %f_r, %f_r, %f_e;".into());
            body.push(format!("{lbl}:"));
        }
        body.push(format!("{next_lbl}:"));
    };

    let loop_limit = tile_n - drain;
    body.push("mov.u32 %r_off, 0;".into());
    if loop_limit > 0 {
        body.push("L_P1_LOOP:".into());
        body.push(".pragma \"nounroll\";".into());
        body.push(format!("setp.ge.u32 %p_lce_done, %r_off, {loop_limit};"));
        body.push("@%p_lce_done bra L_P1_DONE;".into());
        body.push("add.u32 %r_tcol, %r_wbase, %r_off;".into());
        body.push(format!("tcgen05.ld.sync.aligned.32x32b.x{drain}.b32 {{{regs_tuple}}}, [%r_tcol];"));
        body.push("tcgen05.wait::ld.sync.aligned;".into());
        emit_chunk_body(&mut body, "L", "L_P1_NEXT");
        body.push(format!("add.u32 %r_off, %r_off, {drain};"));
        body.push("bra L_P1_LOOP;".into());
        body.push("L_P1_DONE:".into());
    }
    body.push("add.u32 %r_tcol, %r_wbase, %r_off;".into());
    body.push(format!("tcgen05.ld.sync.aligned.32x32b.x{drain}.b32 {{{regs_tuple}}}, [%r_tcol];"));
    body.push("tcgen05.wait::ld.sync.aligned;".into());
    let drained = body.len();
    emit_chunk_body(&mut body, "T", "L_P1_TAIL_DONE");

    body.push("@!%p_row_ok bra L_STORE_DONE;".into());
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
    body.push("L_STORE_DONE:".into());

    insert_tmem_free(&mut body, drained, ("%r_tmem", plan.tmem_columns), 1, "%p_w0");
    body.push("L_EXIT:".into());
    if req.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let reg_decls = with_ring_registers(vec![
        PtxRegDecl::named(
            PtxType::Pred,
            &[
                "%p_w0", "%p_t0", "%p_row_ok", "%p_m_ok", "%p_kdone", "%p_wait", "%p_acc",
                "%p_wrap", "%p_lce_done", "%p_col_ok", "%p_valid", "%p_vnan", "%p_mnan", "%p_mok",
                "%p_gt", "%p_eq", "%p_clt", "%p_take", "%p_bnan", "%p_istgt", "%p_ninf", "%p_tf_nan", "%p_v",
                "%p_r_in", "%p_k_in", "%p_zv",
            ],
        ),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::B16, &["%h0"]),
        PtxRegDecl::named(PtxType::B32, &["%r_idesc", "%r_tmem", "%r_zp0", "%r_zp1", "%r_zp2", "%r_zp3"]),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_M", "%r_V", "%r_K", "%r_kt", "%r_kbytes", "%r_tid", "%r_warp", "%r_nt",
                "%r_mt", "%r_smem", "%r_t16", "%r_tma_bars", "%r_mma_bars", "%r_taddr",
                "%r_arow", "%r_bcol", "%r_lrow", "%r_grow", "%r_tmp", "%r_stage", "%r_par",
                "%r_kidx", "%r_sbase", "%r_bbase", "%r_boff", "%r_tma_bar", "%r_mma_bar",
                "%r_kcoord", "%r_koff", "%r_da", "%r_db", "%r_wbase", "%r_tcol", "%r_tgt_col",
                "%r_best", "%r_gcol", "%r_off", "%r_lr", "%r_lc", "%r_dst", "%r_remk", "%r_src_row",
                "%r_cvt", "%r_zcol", "%r_zend", "%r_zal",
            ],
        ),
        PtxRegDecl::named(PtxType::B64, &["%rd_da", "%rd_db"]),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_tmap_a", "%rd_tmap_b", "%rd_a", "%rd_b", "%rd_tgt", "%rd_bias", "%rd_out_m",
                "%rd_out_l", "%rd_out_t", "%rd_out_r", "%rd_out_b", "%rd_out_z", "%rd_smem", "%rd_ep_off",
                "%rd_ep_ptr",
            ],
        ),
        PtxRegDecl::bank(PtxType::F32, "%f", drain),
        PtxRegDecl::named(
            PtxType::F32,
            &[
                "%f_m", "%f_m0", "%f_l", "%f_t", "%f_r", "%f_diff", "%f_e", "%f_ep_tmp",
                "%f_cm0", "%f_cm1", "%f_cm2", "%f_cm3", "%f_cr0", "%f_cr1", "%f_cr2", "%f_cr3",
            ],
        ),
    ]);

    PtxKernel {
        name: kernel_name,
        params,
        directives: KernelDirectives {
            reqntid: Some([plan.threads_per_block, 1, 1]),
            maxntid: None,
            minnctapersm: Some(1),
            reqnctapercluster: None,
        },
        extern_shared_sym: Some("smem_pool".into()),
        reg_decls: staging.with_registers(reg_decls),
        body: body.into(),
    }
}

/// Hopper (`sm_90a`) warp-specialized TMA + `wgmma.mma_async` + 4-lane butterfly `LinearCe`.
fn build_linear_ce_hopper(
    spec: LinearCeSpec,
    plan: GemmLaunchPlan,
    kernel_name: String,
    params: Vec<PtxParam>,
) -> PtxKernel {
    let req = spec.req;
    let has_bias = req.epilogue.has_bias();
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

    let mut body = Vec::with_capacity(420);
    body.push("// Stage 4 Hopper warp-specialized WGMMA + 4-lane shuffle vocab-tiled LinearCe".into());
    if req.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    staging.emit_operand(&mut body, 0, "a");
    staging.emit_operand(&mut body, 1, "b");
    body.push("ld.param.u64 %rd_tgt, [p_targets];".into());
    body.push("cvta.to.global.u64 %rd_tgt, %rd_tgt;".into());
    if has_bias {
        body.push("ld.param.u64 %rd_bias, [p_bias];".into());
        body.push("cvta.to.global.u64 %rd_bias, %rd_bias;".into());
    }
    for (p, r) in [
        ("p_out_m", "%rd_out_m"),
        ("p_out_l", "%rd_out_l"),
        ("p_out_t", "%rd_out_t"),
        ("p_out_r", "%rd_out_r"),
    ] {
        body.push(format!("ld.param.u64 {r}, [{p}];"));
        body.push(format!("cvta.to.global.u64 {r}, {r};"));
    }
    if spec.emit_best {
        body.push("ld.param.u64 %rd_out_b, [p_out_b];".into());
        body.push("cvta.to.global.u64 %rd_out_b, %rd_out_b;".into());
    }
    if spec.store_logits {
        body.push("ld.param.u64 %rd_out_z, [p_out_z];".into());
        body.push("cvta.to.global.u64 %rd_out_z, %rd_out_z;".into());
    }
    body.push("ld.param.u32 %r_M, [p_m];".into());
    body.push("ld.param.u32 %r_V, [p_v];".into());
    body.push("ld.param.u32 %r_K, [p_k];".into());
    staging.emit_setup(&mut body);
    body.push(format!("add.u32 %r_kt, %r_K, {};", plan.tile_k - 1));
    body.push(format!("div.u32 %r_kt, %r_kt, {};", plan.tile_k));

    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("and.b32 %r_twg, %r_tid, 127;".into());
    body.push("setp.lt.u32 %p_rel, %r_twg, 1;".into());
    body.push("shr.u32 %r_wg, %r_tid, 7;".into());
    body.push("mov.u32 %r_nt, %ctaid.x;".into());
    body.push("mov.u32 %r_mt, %ctaid.y;".into());
    body.push(format!("mul.lo.u32 %r_arow, %r_mt, {};", plan.tile_m));
    body.push(format!("mul.lo.u32 %r_bcol, %r_nt, {};", plan.tile_n));
    body.push("mov.u64 %rd_smem, smem_pool;".into());
    body.push("cvt.u32.u64 %r_smem, %rd_smem;".into());
    body.push(format!("add.u32 %r_full_bars, %r_smem, {full_bars};"));
    body.push(format!("add.u32 %r_empty_bars, %r_smem, {empty_bars};"));
    staging.emit_bars(&mut body, "%r_smem", empty_bars + stages * 8);
    let loaded = staging.loaded_arrivals(plan.uses_tma);

    body.push("setp.eq.u32 %p_t0, %r_tid, 0;".into());
    body.push("@!%p_t0 bra L_MBAR_DONE;".into());
    for s in 0..stages {
        let off = s * 8;
        body.push(format!("mbarrier.init.shared::cta.b64 [%r_full_bars + {off}], {loaded};"));
        body.push(format!(
            "mbarrier.init.shared::cta.b64 [%r_empty_bars + {off}], {consumer_wgs};"
        ));
        staging.emit_bar_init(&mut body, s);
    }
    body.push("L_MBAR_DONE:".into());
    body.push("fence.proxy.async.shared::cta;".into());
    body.push("bar.sync 0;".into());

    body.push("setp.eq.u32 %p_prod, %r_wg, 0;".into());
    body.push("@!%p_prod bra L_CONSUMER;".into());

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
    body.push("L_PROD_EXIT:".into());
    body.push("ret;".into());

    // Consumer warpgroup(s): WGMMA K-loop -> 4-lane butterfly online softmax -> store summaries.
    body.push("L_CONSUMER:".into());
    body.push(format!("setmaxnreg.inc.sync.aligned.u32 {cons_inc_regs};"));
    body.push("sub.u32 %r_cwg, %r_wg, 1;".into());
    body.push(format!("mul.lo.u32 %r_cwg_a, %r_cwg, {cwg_a_stride_bytes};"));
    for fi in 0..n_acc_regs {
        body.push(format!("mov.f32 %f{fi}, 0f00000000;"));
    }
    let acc_tuple: String = (0..n_acc_regs)
        .map(|i| format!("%f{i}"))
        .collect::<Vec<_>>()
        .join(",");
    let wgmma_inst =
        format_hopper_wgmma_ss_inst(req.dtype, plan.tile_n, wk, &acc_tuple, "%rd_da", "%rd_db");
    WsRing::start(&mut body);
    // Each step's products of its slot, its K sub-tiles one `wgmma` each from the descriptors of its A and B atoms.
    let multiply = |body: &mut Vec<String>, _kidx: &str, _sbase: &str| {
        for ks in 0..k_subtiles {
            let a_off = tma_atom_subtile_offset(plan.tile_m, atom_bytes, k_sub_stride_bytes, ks);
            let b_off =
                a_bytes + tma_atom_subtile_offset(plan.tile_n, atom_bytes, k_sub_stride_bytes, ks);
            body.push("add.u32 %r_da, %r_sbase, %r_cwg_a;".into());
            if a_off > 0 {
                body.push(format!("add.u32 %r_da, %r_da, {a_off};"));
            }
            body.push("shr.u32 %r_da, %r_da, 4;".into());
            body.push("and.b32 %r_da, %r_da, 0x3FFF;".into());
            body.push("cvt.u64.u32 %rd_da, %r_da;".into());
            body.push(format!("or.b64 %rd_da, %rd_da, {desc_a};"));
            body.push(format!("add.u32 %r_db, %r_sbase, {b_off};"));
            body.push("shr.u32 %r_db, %r_db, 4;".into());
            body.push("and.b32 %r_db, %r_db, 0x3FFF;".into());
            body.push("cvt.u64.u32 %rd_db, %r_db;".into());
            body.push(format!("or.b64 %rd_db, %rd_db, {desc_b};"));
            body.push(wgmma_inst.clone());
        }
    };
    rings.push(ws.consume_wgmma(&mut body, false, None, multiply));

    // Table 139 register mapping: each quad of 4 lanes (`lane & 3 == 0..3`) owns ALL `tile_n`
    // columns of two rows (`%r_gr0` and `%r_gr1`).
    body.push("shr.u32 %r_w4, %r_twg, 5;".into());
    body.push("and.b32 %r_ln, %r_twg, 31;".into());
    body.push("shr.u32 %r_grp, %r_ln, 2;".into());
    body.push("and.b32 %r_lquad, %r_ln, 3;".into());
    body.push("shl.b32 %r_pr, %r_lquad, 1;".into());
    body.push("mad.lo.u32 %r_gr0, %r_cwg, 64, %r_arow;".into());
    body.push("mad.lo.u32 %r_gr0, %r_w4, 16, %r_gr0;".into());
    body.push("add.u32 %r_gr0, %r_gr0, %r_grp;".into());
    body.push("add.u32 %r_gr1, %r_gr0, 8;".into());
    body.push("setp.lt.u32 %p_r0_ok, %r_gr0, %r_M;".into());
    body.push("setp.lt.u32 %p_r1_ok, %r_gr1, %r_M;".into());
    body.push("add.u32 %r_gc0, %r_bcol, %r_pr;".into());
    body.push("setp.eq.u32 %p_q0, %r_lquad, 0;".into());

    for (r_idx, row_reg, rok) in [(0u32, "%r_gr0", "%p_r0_ok"), (1u32, "%r_gr1", "%p_r1_ok")] {
        body.push("mov.u32 %r_tgt_col, 0xFFFFFFFF;".into());
        body.push(format!("@!{rok} bra L_HTGT_{r_idx};"));
        body.push(format!("mul.wide.u32 %rd_ep_off, {row_reg}, 4;"));
        body.push("add.u64 %rd_ep_ptr, %rd_tgt, %rd_ep_off;".into());
        body.push("ld.global.u32 %r_tgt_col, [%rd_ep_ptr];".into());
        body.push(format!("L_HTGT_{r_idx}:"));
        body.push("mov.f32 %f_m, 0fFF800000;".into());
        body.push("mov.f32 %f_l, 0f00000000;".into());
        body.push("mov.f32 %f_t, 0f00000000;".into());
        body.push("mov.f32 %f_r, 0f00000000;".into());
        body.push("mov.u32 %r_best, %r_bcol;".into());

        // Pass 1: apply optional round+bias in place on `%f*` regs and compute local `(m, best, t)`.
        for g in 0..n_groups {
            let br = g * 4 + r_idx * 2;
            for sub in 0..2u32 {
                let reg = format!("%f{}", br + sub);
                let coff = g * 8 + sub;
                let lbl = format!("L_HP1_{r_idx}_{g}_{sub}");
                body.push(format!("add.u32 %r_gcol, %r_gc0, {coff};"));
                body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_V;".into());
                body.push(format!("and.pred %p_valid, {rok}, %p_col_ok;"));
                body.push(format!("@!%p_valid bra {lbl};"));
                emit_logit_post_f32(&mut body, &reg, "%r_gcol", round_io, has_bias);
                if spec.store_logits {
                    emit_store_logit(&mut body, &reg, row_reg, "%r_gcol", req.dtype);
                }
                emit_nan_first_max_update(&mut body, &reg, "%r_gcol", "%f_m", "%r_best", spec.emit_best);
                body.push("setp.eq.u32 %p_istgt, %r_gcol, %r_tgt_col;".into());
                body.push(format!("selp.f32 %f_t, {reg}, %f_t, %p_istgt;"));
                body.push(format!("{lbl}:"));
            }
        }
        emit_quadlane_max_reduce(&mut body, "%f_m", "%r_best", spec.emit_best);

        // Pass 2: exp(z - m) over local regs, then 4-lane sum `(l, t, r)`.
        for g in 0..n_groups {
            let br = g * 4 + r_idx * 2;
            for sub in 0..2u32 {
                let reg = format!("%f{}", br + sub);
                let coff = g * 8 + sub;
                let lbl = format!("L_HP2_{r_idx}_{g}_{sub}");
                body.push(format!("add.u32 %r_gcol, %r_gc0, {coff};"));
                body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_V;".into());
                body.push(format!("and.pred %p_valid, {rok}, %p_col_ok;"));
                body.push(format!("@!%p_valid bra {lbl};"));
                emit_safe_exp_diff_f32(&mut body, "%f_e", &reg, "%f_m", req.accurate);
                body.push("add.f32 %f_l, %f_l, %f_e;".into());
                body.push("setp.ne.u32 %p_istgt, %r_gcol, %r_tgt_col;".into());
                body.push("selp.f32 %f_e, %f_e, 0f00000000, %p_istgt;".into());
                body.push("add.f32 %f_r, %f_r, %f_e;".into());
                body.push(format!("{lbl}:"));
            }
        }
        emit_quadlane_sum_f32(&mut body, "%f_l");
        emit_quadlane_sum_f32(&mut body, "%f_t");
        emit_quadlane_sum_f32(&mut body, "%f_r");
        body.push(format!("and.pred %p_valid, {rok}, %p_q0;"));
        body.push(format!("@!%p_valid bra L_HST_{r_idx};"));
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
        body.push(format!("L_HST_{r_idx}:"));
    }

    if req.uses_pdl {
        body.push(format!("bar.sync 1, {consumer_threads};"));
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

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
                "%r_sbase", "%r_bbase", "%r_kcoord", "%r_da", "%r_db", "%r_twg", "%r_w4", "%r_ln",
                "%r_grp", "%r_lquad", "%r_pr", "%r_gr0", "%r_gr1", "%r_gc0", "%r_gcol",
                "%r_tgt_col", "%r_best", "%r_shfl", "%r_cvt",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_tmap_a", "%rd_tmap_b", "%rd_tgt", "%rd_bias", "%rd_out_m", "%rd_out_l",
                "%rd_out_t", "%rd_out_r", "%rd_out_b", "%rd_out_z", "%rd_smem", "%rd_da", "%rd_db",
                "%rd_ep_off", "%rd_ep_ptr",
            ],
        ),
        PtxRegDecl::bank(PtxType::F32, "%f", n_acc_regs),
        PtxRegDecl::named(
            PtxType::F32,
            &["%f_m", "%f_l", "%f_t", "%f_r", "%f_diff", "%f_e", "%f_shfl", "%f_ep_tmp"],
        ),
    ];

    PtxKernel {
        name: kernel_name,
        params,
        directives: KernelDirectives {
            reqntid: Some([plan.threads_per_block, 1, 1]),
            maxntid: None,
            minnctapersm: Some(1),
            reqnctapercluster: None,
        },
        extern_shared_sym: Some("smem_pool".into()),
        reg_decls: staging.with_registers(reg_decls),
        body: crate::codegen::sync_check::checked(body, &rings),
    }
}

/// Ampere / Ada / SM120 `2×2` warp-grid `mma.sync` + 4-lane shuffle + SMEM two-half merge `LinearCe`.
fn build_linear_ce_mma_sync(
    spec: LinearCeSpec,
    plan: GemmLaunchPlan,
    kernel_name: String,
    params: Vec<PtxParam>,
) -> PtxKernel {
    let req = spec.req;
    let has_bias = req.epilogue.has_bias();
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
        body.push("griddepcontrol.wait;".into());
    }
    if uses_tma {
        body.push("mov.u64 %rd_tmap_a, tmap_a;".into());
        body.push("cvta.param.u64 %rd_tmap_a, %rd_tmap_a;".into());
        body.push("mov.u64 %rd_tmap_b, tmap_b;".into());
        body.push("cvta.param.u64 %rd_tmap_b, %rd_tmap_b;".into());
    } else {
        body.push("ld.param.u64 %rd_a, [p_a];".into());
        body.push("cvta.to.global.u64 %rd_a, %rd_a;".into());
        body.push("ld.param.u64 %rd_b, [p_b];".into());
        body.push("cvta.to.global.u64 %rd_b, %rd_b;".into());
    }
    body.push("ld.param.u64 %rd_tgt, [p_targets];".into());
    body.push("cvta.to.global.u64 %rd_tgt, %rd_tgt;".into());
    if has_bias {
        body.push("ld.param.u64 %rd_bias, [p_bias];".into());
        body.push("cvta.to.global.u64 %rd_bias, %rd_bias;".into());
    }
    for (p, r) in [
        ("p_out_m", "%rd_out_m"),
        ("p_out_l", "%rd_out_l"),
        ("p_out_t", "%rd_out_t"),
        ("p_out_r", "%rd_out_r"),
    ] {
        body.push(format!("ld.param.u64 {r}, [{p}];"));
        body.push(format!("cvta.to.global.u64 {r}, {r};"));
    }
    if spec.emit_best {
        body.push("ld.param.u64 %rd_out_b, [p_out_b];".into());
        body.push("cvta.to.global.u64 %rd_out_b, %rd_out_b;".into());
    }
    if spec.store_logits {
        body.push("ld.param.u64 %rd_out_z, [p_out_z];".into());
        body.push("cvta.to.global.u64 %rd_out_z, %rd_out_z;".into());
    }
    body.push("ld.param.u32 %r_M, [p_m];".into());
    body.push("ld.param.u32 %r_V, [p_v];".into());
    body.push("ld.param.u32 %r_K, [p_k];".into());
    body.push(format!("add.u32 %r_kt, %r_K, {};", plan.tile_k - 1));
    body.push(format!("div.u32 %r_kt, %r_kt, {};", plan.tile_k));
    let k_shift = match req.dtype {
        MmaDType::Tf32 => 2u32,
        MmaDType::Bf16 | MmaDType::F16 => 1u32,
        _ => 0u32,
    };
    if k_shift > 0 {
        body.push(format!("shl.b32 %r_kbytes, %r_K, {k_shift};"));
    } else {
        body.push("mov.u32 %r_kbytes, %r_K;".into());
    }

    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("mov.u32 %r_nt, %ctaid.x;".into());
    body.push("mov.u32 %r_mt, %ctaid.y;".into());
    body.push(format!("mul.lo.u32 %r_arow, %r_mt, {};", plan.tile_m));
    body.push(format!("mul.lo.u32 %r_bcol, %r_nt, {};", plan.tile_n));
    body.push("mov.u64 %rd_smem, smem_pool;".into());
    body.push("cvt.u32.u64 %r_smem, %rd_smem;".into());
    body.push("shl.b32 %r_t16, %r_tid, 4;".into());
    body.push(format!("add.u32 %r_bars, %r_smem, {bar_off};"));
    if uses_tma {
        body.push("setp.eq.u32 %p_t0, %r_tid, 0;".into());
        body.push("@!%p_t0 bra L_MBAR_DONE;".into());
        for s in 0..stages {
            body.push(format!("mbarrier.init.shared::cta.b64 [%r_bars + {}], 1;", s * 8));
        }
        body.push("L_MBAR_DONE:".into());
        body.push("fence.proxy.async.shared::cta;".into());
        body.push("bar.sync 0;".into());
    }

    body.push("shr.u32 %r_w, %r_tid, 5;".into());
    body.push("shr.u32 %r_wmi, %r_w, 1;".into());
    body.push("and.b32 %r_wni, %r_w, 1;".into());
    body.push(format!("mul.lo.u32 %r_wm, %r_wmi, {warp_m_bytes};"));
    body.push(format!("mul.lo.u32 %r_wn, %r_wni, {warp_n_bytes};"));
    body.push("and.b32 %r_l0, %r_tid, 15;".into());
    body.push("and.b32 %r_l1, %r_tid, 16;".into());
    body.push(format!("mad.lo.u32 %r_la, %r_l0, {atom_bytes}, %r_l1;"));
    body.push("and.b32 %r_l0, %r_tid, 7;".into());
    body.push("and.b32 %r_l1, %r_tid, 8;".into());
    body.push("shl.b32 %r_l1, %r_l1, 1;".into());
    body.push(format!("mad.lo.u32 %r_lb, %r_l0, {atom_bytes}, %r_l1;"));
    body.push("and.b32 %r_ln, %r_tid, 31;".into());
    body.push("shr.u32 %r_grp, %r_ln, 2;".into());
    body.push("and.b32 %r_lquad, %r_ln, 3;".into());
    body.push("shl.b32 %r_pr, %r_lquad, 1;".into());

    for fi in 0..n_acc_regs {
        body.push(format!("mov.f32 %f{fi}, 0f00000000;"));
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
                body.push("add.u32 %r_aaddr, %r_wm, %r_la;".into());
                if a_in_atom > 0 {
                    body.push(format!("add.u32 %r_aaddr, %r_aaddr, {a_in_atom};"));
                }
                emit_tma_swizzle(body, "%r_aaddr", "%r_swz_r", swizzle);
                if a_atom_off > 0 {
                    body.push(format!("add.u32 %r_aaddr, %r_aaddr, {a_atom_off};"));
                }
                body.push("add.u32 %r_aaddr, %r_aaddr, %r_sbase;".into());
                body.push("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r_fa0,%r_fa1,%r_fa2,%r_fa3}, [%r_aaddr];".into());
                if req.dtype == MmaDType::Tf32 {
                    crate::codegen::attention::emit_tf32_nearest(body, &["%r_fa0", "%r_fa1", "%r_fa2", "%r_fa3"]);
                }
                for ni in 0..n_atoms {
                    let b_in_atom = ni * 8 * atom_bytes + sub_in_atom;
                    body.push("add.u32 %r_baddr, %r_wn, %r_lb;".into());
                    if b_in_atom > 0 {
                        body.push(format!("add.u32 %r_baddr, %r_baddr, {b_in_atom};"));
                    }
                    emit_tma_swizzle(body, "%r_baddr", "%r_swz_r", swizzle);
                    body.push(format!("add.u32 %r_baddr, %r_baddr, {b_atom_off};"));
                    body.push("add.u32 %r_baddr, %r_baddr, %r_sbase;".into());
                    body.push("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%r_fb0,%r_fb1}, [%r_baddr];".into());
                    if req.dtype == MmaDType::Tf32 {
                        crate::codegen::attention::emit_tf32_nearest(body, &["%r_fb0", "%r_fb1"]);
                    }
                    let fb = (mi * n_atoms + ni) * 4;
                    let d_reg = format!("{{%f{fb},%f{},%f{},%f{}}}", fb + 1, fb + 2, fb + 3);
                    body.push(req.dtype.mma_sync_instruction(
                        &d_reg,
                        "{%r_fa0,%r_fa1,%r_fa2,%r_fa3}",
                        "{%r_fb0,%r_fb1}",
                        &d_reg,
                        "%r_sfa",
                        "%r_sfb",
                    ));
                }
            }
        }
    };
    emit_shared_ring(&mut body, ring, copies, "L_EPILOGUE", &load, &step, &|_| {});

    // Warp-half online softmax -> write `(m, l, t, r, best)` to `smem_pool` -> merge halves.
    body.push("L_EPILOGUE:".into());
    body.push(format!("mad.lo.u32 %r_lrow_base, %r_wmi, {warp_m}, %r_grp;"));
    body.push(format!("mad.lo.u32 %r_cbase, %r_wni, {warp_n}, %r_bcol;"));
    body.push("add.u32 %r_gc0, %r_cbase, %r_pr;".into());
    body.push("setp.eq.u32 %p_q0, %r_lquad, 0;".into());

    for mi in 0..m_atoms {
        for r_sub in 0..2u32 {
            let lrow_off = mi * 16 + r_sub * 8;
            body.push(format!("add.u32 %r_lrow, %r_lrow_base, {lrow_off};"));
            body.push("add.u32 %r_grow, %r_arow, %r_lrow;".into());
            body.push("setp.lt.u32 %p_row_ok, %r_grow, %r_M;".into());
            body.push("mov.u32 %r_tgt_col, 0xFFFFFFFF;".into());
            body.push(format!("@!%p_row_ok bra L_MTGT_{mi}_{r_sub};"));
            body.push("mul.wide.u32 %rd_ep_off, %r_grow, 4;".into());
            body.push("add.u64 %rd_ep_ptr, %rd_tgt, %rd_ep_off;".into());
            body.push("ld.global.u32 %r_tgt_col, [%rd_ep_ptr];".into());
            body.push(format!("L_MTGT_{mi}_{r_sub}:"));

            body.push("mov.f32 %f_m, 0fFF800000;".into());
            body.push("mov.f32 %f_l, 0f00000000;".into());
            body.push("mov.f32 %f_t, 0f00000000;".into());
            body.push("mov.f32 %f_r, 0f00000000;".into());
            body.push("mov.u32 %r_best, %r_cbase;".into());

            for ni in 0..n_atoms {
                let fb = (mi * n_atoms + ni) * 4 + r_sub * 2;
                for sub in 0..2u32 {
                    let reg = format!("%f{}", fb + sub);
                    let coff = ni * 8 + sub;
                    let lbl = format!("L_MP1_{mi}_{r_sub}_{ni}_{sub}");
                    body.push(format!("add.u32 %r_gcol, %r_gc0, {coff};"));
                    body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_V;".into());
                    body.push("and.pred %p_valid, %p_row_ok, %p_col_ok;".into());
                    body.push(format!("@!%p_valid bra {lbl};"));
                    emit_logit_post_f32(&mut body, &reg, "%r_gcol", round_io, has_bias);
                    if spec.store_logits {
                        emit_store_logit(&mut body, &reg, "%r_grow", "%r_gcol", req.dtype);
                    }
                    emit_nan_first_max_update(&mut body, &reg, "%r_gcol", "%f_m", "%r_best", spec.emit_best);
                    body.push("setp.eq.u32 %p_istgt, %r_gcol, %r_tgt_col;".into());
                    body.push(format!("selp.f32 %f_t, {reg}, %f_t, %p_istgt;"));
                    body.push(format!("{lbl}:"));
                }
            }
            emit_quadlane_max_reduce(&mut body, "%f_m", "%r_best", spec.emit_best);

            for ni in 0..n_atoms {
                let fb = (mi * n_atoms + ni) * 4 + r_sub * 2;
                for sub in 0..2u32 {
                    let reg = format!("%f{}", fb + sub);
                    let coff = ni * 8 + sub;
                    let lbl = format!("L_MP2_{mi}_{r_sub}_{ni}_{sub}");
                    body.push(format!("add.u32 %r_gcol, %r_gc0, {coff};"));
                    body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_V;".into());
                    body.push("and.pred %p_valid, %p_row_ok, %p_col_ok;".into());
                    body.push(format!("@!%p_valid bra {lbl};"));
                    emit_safe_exp_diff_f32(&mut body, "%f_e", &reg, "%f_m", req.accurate);
                    body.push("add.f32 %f_l, %f_l, %f_e;".into());
                    body.push("setp.ne.u32 %p_istgt, %r_gcol, %r_tgt_col;".into());
                    body.push("selp.f32 %f_e, %f_e, 0f00000000, %p_istgt;".into());
                    body.push("add.f32 %f_r, %f_r, %f_e;".into());
                    body.push(format!("{lbl}:"));
                }
            }
            emit_quadlane_sum_f32(&mut body, "%f_l");
            emit_quadlane_sum_f32(&mut body, "%f_t");
            emit_quadlane_sum_f32(&mut body, "%f_r");

            // Store half-tile summary at `smem + wni * half_stride_bytes + lrow * 20`.
            body.push("and.pred %p_valid, %p_row_ok, %p_q0;".into());
            body.push(format!("@!%p_valid bra L_MSW_{mi}_{r_sub};"));
            body.push(format!("mul.lo.u32 %r_soff, %r_wni, {half_stride_bytes};"));
            body.push("mad.lo.u32 %r_soff, %r_lrow, 20, %r_soff;".into());
            body.push("add.u32 %r_soff, %r_smem, %r_soff;".into());
            body.push("st.shared.f32 [%r_soff], %f_m;".into());
            body.push("st.shared.f32 [%r_soff + 4], %f_l;".into());
            body.push("st.shared.f32 [%r_soff + 8], %f_t;".into());
            body.push("st.shared.f32 [%r_soff + 12], %f_r;".into());
            body.push("st.shared.u32 [%r_soff + 16], %r_best;".into());
            body.push(format!("L_MSW_{mi}_{r_sub}:"));
        }
    }
    body.push("bar.sync 0;".into());

    // Threads `0..tile_m` merge the 2 warp-N halves (`wni = 0` and `wni = 1`) and store once!
    body.push("mov.u32 %r_lrow, %r_tid;".into());
    body.push("L_MERGE_ROWS:".into());
    body.push(format!("setp.ge.u32 %p_v, %r_lrow, {};", plan.tile_m));
    body.push("@%p_v bra L_EXIT;".into());
    body.push("add.u32 %r_grow, %r_arow, %r_lrow;".into());
    body.push("setp.lt.u32 %p_row_ok, %r_grow, %r_M;".into());
    body.push("@!%p_row_ok bra L_MR_NEXT;".into());
    body.push("mul.lo.u32 %r_soff, %r_lrow, 20;".into());
    body.push("add.u32 %r_soff, %r_smem, %r_soff;".into());
    body.push("ld.shared.f32 %f_m, [%r_soff];".into());
    body.push("ld.shared.f32 %f_l, [%r_soff + 4];".into());
    body.push("ld.shared.f32 %f_t, [%r_soff + 8];".into());
    body.push("ld.shared.f32 %f_r, [%r_soff + 12];".into());
    body.push("ld.shared.u32 %r_best, [%r_soff + 16];".into());
    body.push(format!("add.u32 %r_soff, %r_soff, {half_stride_bytes};"));
    body.push("ld.shared.f32 %f_m1, [%r_soff];".into());
    body.push("ld.shared.f32 %f_l1, [%r_soff + 4];".into());
    body.push("ld.shared.f32 %f_t1, [%r_soff + 8];".into());
    body.push("ld.shared.f32 %f_r1, [%r_soff + 12];".into());
    body.push("ld.shared.u32 %r_best1, [%r_soff + 16];".into());

    // Exact merge of half 0 (`%f_m, %f_l, %f_t, %f_r, %r_best`) and half 1 (`%f_m1..`):
    // Only merge half 1 if its column origin `bcol + warp_n < V` (otherwise half 1 has 0 valid cols).
    body.push(format!("add.u32 %r_gcol, %r_bcol, {warp_n};"));
    body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_V;".into());
    body.push("@!%p_col_ok bra L_MR_ST;".into());
    body.push("mov.f32 %f_m0, %f_m;".into());
    emit_nan_first_max_update(&mut body, "%f_m1", "%r_best1", "%f_m", "%r_best", spec.emit_best);
    emit_safe_exp_diff_f32(&mut body, "%f_e", "%f_m0", "%f_m", req.accurate);
    body.push("mul.f32 %f_l, %f_l, %f_e;".into());
    body.push("mul.f32 %f_r, %f_r, %f_e;".into());
    emit_safe_exp_diff_f32(&mut body, "%f_e", "%f_m1", "%f_m", req.accurate);
    body.push("fma.rn.f32 %f_l, %f_l1, %f_e, %f_l;".into());
    body.push("fma.rn.f32 %f_r, %f_r1, %f_e, %f_r;".into());
    body.push("add.f32 %f_t, %f_t, %f_t1;".into());
    body.push("L_MR_ST:".into());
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
    body.push("L_MR_NEXT:".into());
    body.push(format!("add.u32 %r_lrow, %r_lrow, {};", plan.threads_per_block));
    body.push("bra L_MERGE_ROWS;".into());

    body.push("L_EXIT:".into());
    if req.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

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

    PtxKernel {
        name: kernel_name,
        params,
        directives: KernelDirectives {
            reqntid: Some([plan.threads_per_block, 1, 1]),
            maxntid: None,
            minnctapersm: Some(1),
            reqnctapercluster: None,
        },
        extern_shared_sym: Some("smem_pool".into()),
        reg_decls,
        body: body.into(),
    }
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
    let plan = one_tile(spec.req, derive_gemm_plan(spec.req, facts)?);
    let req = spec.req;
    let arch = spec.target_sm.ptx_arch_name().unwrap_or("sm_80");
    let exec_family = plan.exec_family();
    let isa_plan =
        legalize_gemm_isa_request(spec.target_sm, req, plan, exec_family, facts)?;

    let spec_key = format!(
        "rime_lce_fwd_{}_{}{}{}{}{}{}_{}x{}x{}_{}",
        req.dtype.ptx_elem(),
        req.epilogue.tag(),
        if spec.round_logits { "_rnd" } else { "" },
        if spec.emit_best { "_best" } else { "" },
        if spec.store_logits { "_z" } else { "" },
        if req.accurate { "_acc" } else { "" },
        if req.uses_pdl { "_pdl" } else { "" },
        plan.tile_m,
        plan.tile_n,
        plan.tile_k,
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
        NvidiaIsaFamily::BlackwellTcgen05Tmem => {
            build_linear_ce_blackwell(spec, plan, planned.kernel_name, planned.params)
        }
        NvidiaIsaFamily::HopperWgmmaTma => {
            build_linear_ce_hopper(spec, plan, planned.kernel_name, planned.params)
        }
        NvidiaIsaFamily::BlackwellConsumerMmaTma | NvidiaIsaFamily::AmpereAdaMmaSync => {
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
    let in_f32_spec = FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [eq_ct, eq_m, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None };
    let mut arg_specs = vec![
        FormalBufferSpec { dtype_mask: f32_mask, rank: Some(2), dims: [d_any, d_any, d_any, d_any, d_any], same_dtype_as_arg: None },
        in_f32_spec,
        in_f32_spec,
        in_f32_spec,
    ];
    let mut params = Vec::with_capacity(14);
    let mut param_roles = Vec::with_capacity(14);
    let mut scalar_rules = Vec::with_capacity(14);
    for (idx, name) in ["p_in_m", "p_in_l", "p_in_t", "p_in_r"].iter().enumerate() {
        params.push(PtxParam { name: (*name).into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(idx as u8));
        scalar_rules.push(ScalarParamRule::Any);
    }
    if spec.emit_best {
        params.push(PtxParam { name: "p_in_b".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
        arg_specs.push(FormalBufferSpec { dtype_mask: s32_mask, rank: Some(2), dims: [eq_ct, eq_m, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
        scalar_rules.push(ScalarParamRule::Any);
    }
    params.push(PtxParam { name: "p_targets".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
    param_roles.push(FormalParamRole::DeviceArg(arg_specs.len() as u8));
    arg_specs.push(FormalBufferSpec { dtype_mask: s32_mask, rank: Some(1), dims: [eq_m, d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
    scalar_rules.push(ScalarParamRule::Any);

    let out_f32_spec = FormalBufferSpec { dtype_mask: f32_mask, rank: Some(1), dims: [eq_m, d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None };
    let mut ret_specs = vec![out_f32_spec, out_f32_spec, out_f32_spec, out_f32_spec];
    for (idx, name) in ["p_loss", "p_peak", "p_l", "p_rest"].iter().enumerate() {
        params.push(PtxParam { name: (*name).into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(idx as u8));
        scalar_rules.push(ScalarParamRule::Any);
    }
    if spec.emit_best {
        ret_specs.push(FormalBufferSpec { dtype_mask: s32_mask, rank: Some(1), dims: [eq_m, d_any, d_any, d_any, DimConstraint::AnyPos], same_dtype_as_arg: None });
        params.push(PtxParam { name: "p_best".into(), kind: PtxParamKind::Scalar(PtxType::U64) });
        param_roles.push(FormalParamRole::DeviceRet(4));
        scalar_rules.push(ScalarParamRule::Any);
    }

    params.push(PtxParam { name: "p_col_tiles".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_m".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    params.push(PtxParam { name: "p_v".into(), kind: PtxParamKind::Scalar(PtxType::U32) });
    param_roles.extend([
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarU32,
        FormalParamRole::ScalarU32,
    ]);
    scalar_rules.extend([
        ScalarParamRule::EqArgDim { arg: 0, dim: 0 },
        ScalarParamRule::EqArgDim { arg: 0, dim: 1 },
        ScalarParamRule::Fixed(req.n),
    ]);

    let formal_abi = FormalKernelAbi { param_roles,
    scalar_rules,
    arg_specs,
    ret_specs, scratch_specs: Vec::new(), allowed_aliases: Vec::new(), zeroed_ret_indices: Vec::new(), required_block: [threads, 1, 1],
    required_cluster: [1, 1, 1],
    grid_rules: [
        GridDimRule::CeilDivArgDim { arg: 0, dim: 1, div: threads, mul: 1 },
        GridDimRule::Fixed(1),
        GridDimRule::Fixed(1),
    ],
    smem_bytes: 0,
    subbyte_fp4: false,
    tma_expectations: Vec::new(),
    starts: Default::default(), ptx_blake3: [0u8; 32], };

    Ok(PlannedGemmKernel {
        target_sm: spec.target_sm,
        isa_plan,
        launch_plan: Some(plan),
        exec_family: plan.family,
        b_kn_swz: None,
        tmem_columns: 0,
        threads_per_block: threads,
        formal_abi,
        kernel_name,
        params,
    })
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
        body.push("griddepcontrol.wait;".into());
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
        body.push(format!("ld.param.u64 {r}, [{p}];"));
        body.push(format!("cvta.to.global.u64 {r}, {r};"));
    }
    if spec.emit_best {
        body.push("ld.param.u64 %rd_in_b, [p_in_b];".into());
        body.push("cvta.to.global.u64 %rd_in_b, %rd_in_b;".into());
        body.push("ld.param.u64 %rd_best, [p_best];".into());
        body.push("cvta.to.global.u64 %rd_best, %rd_best;".into());
    }
    body.push("ld.param.u32 %r_CT, [p_col_tiles];".into());
    body.push("ld.param.u32 %r_M, [p_m];".into());
    body.push("ld.param.u32 %r_V, [p_v];".into());

    body.push("mov.u32 %r_row, %ctaid.x;".into());
    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push(format!("mad.lo.u32 %r_row, %r_row, {threads}, %r_tid;"));
    body.push("setp.ge.u32 %p_oob, %r_row, %r_M;".into());
    body.push("@%p_oob bra L_EXIT;".into());

    // Pass 1: global peak, NaN-first/smallest-index best, and target logit sum.
    body.push("mov.f32 %f_peak, 0fFF800000;".into());
    body.push("mov.f32 %f_tsum, 0f00000000;".into());
    body.push("mov.u32 %r_best, 0;".into());
    body.push("mov.u32 %r_ct, 0;".into());
    body.push("L_P1:".into());
    body.push("setp.ge.u32 %p_done, %r_ct, %r_CT;".into());
    body.push("@%p_done bra L_P1_END;".into());
    body.push("mul.wide.u32 %rd_off, %r_ct, %r_M;".into());
    body.push("cvt.u64.u32 %rd_ptr, %r_row;".into());
    body.push("add.u64 %rd_off, %rd_off, %rd_ptr;".into());
    body.push("shl.b64 %rd_off, %rd_off, 2;".into());
    body.push("add.u64 %rd_ptr, %rd_in_m, %rd_off;".into());
    body.push("ld.global.f32 %f_mi, [%rd_ptr];".into());
    body.push("add.u64 %rd_ptr, %rd_in_t, %rd_off;".into());
    body.push("ld.global.f32 %f_ti, [%rd_ptr];".into());
    body.push("add.f32 %f_tsum, %f_tsum, %f_ti;".into());
    if spec.emit_best {
        body.push("add.u64 %rd_ptr, %rd_in_b, %rd_off;".into());
        body.push("ld.global.u32 %r_bi, [%rd_ptr];".into());
    }
    body.push("setp.eq.u32 %p_first, %r_ct, 0;".into());
    body.push("@!%p_first bra L_P1_CMP;".into());
    body.push("mov.f32 %f_peak, %f_mi;".into());
    if spec.emit_best {
        body.push("mov.u32 %r_best, %r_bi;".into());
    }
    body.push("bra L_P1_NEXT;".into());
    body.push("L_P1_CMP:".into());
    emit_nan_first_max_update(&mut body, "%f_mi", "%r_bi", "%f_peak", "%r_best", spec.emit_best);
    body.push("L_P1_NEXT:".into());
    body.push("add.u32 %r_ct, %r_ct, 1;".into());
    body.push("bra L_P1;".into());
    body.push("L_P1_END:".into());

    // Pass 2: rescale and sum `l` and `rest` across all vocab tiles.
    body.push("mov.f32 %f_ltot, 0f00000000;".into());
    body.push("mov.f32 %f_rtot, 0f00000000;".into());
    body.push("mov.u32 %r_ct, 0;".into());
    body.push("L_P2:".into());
    body.push("setp.ge.u32 %p_done, %r_ct, %r_CT;".into());
    body.push("@%p_done bra L_P2_END;".into());
    body.push("mul.wide.u32 %rd_off, %r_ct, %r_M;".into());
    body.push("cvt.u64.u32 %rd_ptr, %r_row;".into());
    body.push("add.u64 %rd_off, %rd_off, %rd_ptr;".into());
    body.push("shl.b64 %rd_off, %rd_off, 2;".into());
    body.push("add.u64 %rd_ptr, %rd_in_m, %rd_off;".into());
    body.push("ld.global.f32 %f_mi, [%rd_ptr];".into());
    body.push("add.u64 %rd_ptr, %rd_in_l, %rd_off;".into());
    body.push("ld.global.f32 %f_li, [%rd_ptr];".into());
    body.push("add.u64 %rd_ptr, %rd_in_r, %rd_off;".into());
    body.push("ld.global.f32 %f_ri, [%rd_ptr];".into());
    emit_safe_exp_diff_f32(&mut body, "%f_sc", "%f_mi", "%f_peak", req.accurate);
    body.push("fma.rn.f32 %f_ltot, %f_li, %f_sc, %f_ltot;".into());
    body.push("fma.rn.f32 %f_rtot, %f_ri, %f_sc, %f_rtot;".into());
    body.push("add.u32 %r_ct, %r_ct, 1;".into());
    body.push("bra L_P2;".into());
    body.push("L_P2_END:".into());

    // Compute per-row cross-entropy loss (`0.0` for out-of-range targets when `!keep_oob_logsumexp`,
    // else `peak + log(mass)` since `tsum == 0.0` for out-of-range targets).
    body.push("mul.wide.u32 %rd_off, %r_row, 4;".into());
    let lg2 = if req.accurate {
        "lg2.approx.f32"
    } else {
        "lg2.approx.ftz.f32"
    };
    body.push(format!("{lg2} %f_logl, %f_ltot;"));
    body.push("mul.f32 %f_logl, %f_logl, 0f3F317218;".into()); // ln(2)
    body.push("sub.f32 %f_loss, %f_peak, %f_tsum;".into());
    body.push("add.f32 %f_loss, %f_loss, %f_logl;".into());
    if !spec.keep_oob_logsumexp {
        body.push("add.u64 %rd_ptr, %rd_tgt, %rd_off;".into());
        body.push("ld.global.u32 %r_tgt, [%rd_ptr];".into());
        body.push("setp.lt.u32 %p_tok_ok, %r_tgt, %r_V;".into());
        body.push("selp.f32 %f_loss, %f_loss, 0f00000000, %p_tok_ok;".into());
    }

    body.push("add.u64 %rd_ptr, %rd_loss, %rd_off;".into());
    body.push("st.global.f32 [%rd_ptr], %f_loss;".into());
    body.push("add.u64 %rd_ptr, %rd_peak, %rd_off;".into());
    body.push("st.global.f32 [%rd_ptr], %f_peak;".into());
    body.push("add.u64 %rd_ptr, %rd_l, %rd_off;".into());
    body.push("st.global.f32 [%rd_ptr], %f_ltot;".into());
    body.push("add.u64 %rd_ptr, %rd_rest, %rd_off;".into());
    body.push("st.global.f32 [%rd_ptr], %f_rtot;".into());
    if spec.emit_best {
        body.push("add.u64 %rd_ptr, %rd_best, %rd_off;".into());
        body.push("st.global.u32 [%rd_ptr], %r_best;".into());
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

    let kernel = PtxKernel {
        name: planned.kernel_name,
        params: planned.params,
        directives: KernelDirectives {
            reqntid: Some([threads, 1, 1]),
            maxntid: None,
            minnctapersm: Some(1),
            reqnctapercluster: None,
        },
        extern_shared_sym: None,
        reg_decls,
        body: body.into(),
    };
    certify_kernel(
        Emitter::LinearCeMerge,
        facts,
        planned.isa_plan,
        0,
        kernel,
        planned.formal_abi,
    )
}
