//! Blackwell (`sm_100a`/`sm_103a`) `tcgen05` weight-only grouped GEMM (`nvfp4_w` / `mxfp8_w`)
//! built directly on `rime-cute` (`SmemStorage`, `MmaAtom`, `TiledMma`, `BlockScaleKind`,
//! `SwizzleMode`, `encode_tcgen05_smem_desc`), plus shared SMEM expert prefix-sum / binary-search
//! and hardware NVFP4->BF16x2 decoding helpers.
//!
//! Architecture (`W`-as-`A` transposed `tcgen05.mma.cta_group::1.kind::f16`):
//! - Computes `D^T[tile_n, tile_m] = W[tile_n, tile_k] · X[tile_m, tile_k]^T` with
//!   `M_mma = tile_n ∈ {64, 128}` (full weight rows, zero padding) and
//!   `N_mma = tile_m ∈ {16, 32, 64}` (exact skinny decode batch, zero 128-row waste).
//! - 256 threads (8 warps):
//!   - Warps `0..3` (128 threads): TMEM alloc/dealloc + `tcgen05.ld` + zero-bank-conflict
//!     `ep_smem[m, n]` transpose + coalesced epilogue stores (plain, SwiGLU/GeGLU, bias,
//!     residual, accumulate, input scales, hooks, scatter).
//!   - Warp `4` (32 threads): 128-bit `X` loader with warp-private SMEM gather row cache.
//!   - Warp `5` (32 threads, lane 0): `tcgen05.mma` + `tcgen05.commit` issuer with TMEM drain.
//!   - Warps `6..7` (64 threads): coalesced `W_codes` + scales loader + hardware decode
//!     (`cvt.rn.f16x2.e2m1x2` + exact `2^112` BF16x2 FMA = 4 SASS/pair) into swizzled SMEM
//!     with zero bank conflicts (4 threads/row × 8 rows/warp per atom).
//! - Parallel SMEM expert prefix sum (`(G + 1) * 4 B` trailer) + branch-free `ceil(log2(G))`-step
//!   binary search replaces the serial `L_GRP_LOOP` global scan across empty experts for arbitrary `G`.

use crate::codegen::inst::{PtxStmt as Line, PtxInst as Typed, ScalarOp as Alu, self as ins, register as vreg_op, immediate as imm, EmitPtx as _};
use crate::codegen::ir::PtxType as PtxTy;
use crate::codegen::cute::schedule::builder::block_kernel;
use rime_cute::{
    BlockScaleKind, MmaAtom, MmaOperandType, SwizzleMode, TiledMma,
    encode_tcgen05_smem_desc, swizzle_lbo_sbo,
};

use crate::codegen::cute::{self, CopyAtom, Tcgen05A, Tcgen05LdShape, Tcgen05Operands, TmaClusterMode, TmaCopyMode};
use crate::codegen::gemm::epilogue::{
    emit_apply_epilogue_input_scales_f32, emit_apply_gated_input_scales_f32,
    emit_epilogue_store_f32, emit_gated_pair_f32, emit_gmm_unrouted_tail_fill,
    emit_load_block_scale_word, emit_load_epilogue_scales, emit_load_global_ptr,
    emit_load_global_ptrs, emit_load_tma_map, emit_mbar_spin_wait, emit_pdl_barrier_exit,
    emit_stage_advance_parity, tcgen05_kind_for, tcgen05_atom,
};
use crate::codegen::gemm::gemv::emit_ue8m0_byte_to_f32;
use crate::codegen::gemm::grouped::{
    BankGroup, GroupedCall, GroupedGemmSpec, bank_group, emit_aligned_vec_in_bounds,
    emit_bank_group, emit_load_first, emit_load_scatter, emit_pos_ceil_div_u32,
    emit_scattered_row, extend_bank_group_registers, scatter_registers,
};
use crate::codegen::gemm::hooked::{Element, Kept, epilogue_element};
use crate::codegen::hooks::Coordinate;
use crate::codegen::hooks::emit::Run;
use crate::codegen::gemm::plan::{
    GemmEpilogue, GemmGatherMode, GemmLaunchPlan, GemmOutputDType, GemmPlanError, GemmPlanRequest, GemmScaleMode,
    WEIGHT_ONLY_TMEM_TURNS, weight_only_tcgen05_resolved_layout, weight_only_tcgen05_stage_layout,
};
use crate::codegen::ir::{
    MmaDType, PtxKernel, PtxParam, PtxRegDecl, PtxType,
    emit_smem_desc_base, emit_smem_desc_steps, emit_tcgen05_local_row_map,
};
use crate::codegen::legalize::NvidiaTargetFacts;
use crate::codegen::tma::{emit_tma_swizzle, tma_atom_bytes, tma_atom_subtile_offset};

/// Fixed binary-search step count `ceil(log2(max(groups, 1)))` (`>= 1`) guaranteeing
/// `hi - lo == 1` with `prefix[lo] <= my_tile < prefix[hi]` for any `groups >= 1`.
const fn prefix_bsearch_steps(groups: u32) -> u32 {
    let g = if groups < 2 { 2 } else { groups };
    g.next_power_of_two().trailing_zeros()
}

/// Complete `rime-cute`-derived SMEM, TMEM, and MMA descriptor layout for one Blackwell
/// `tcgen05` weight-only grouped GEMM tile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct WeightOnlyCuteLayout {
    pub tile_m: u32,
    pub tile_n: u32,
    pub tile_k: u32,
    pub stages: u32,
    pub groups: u32,
    pub swizzle: SwizzleMode,
    pub atom_bytes: u32,
    pub w_off: u32,
    pub x_off: u32,
    pub stage_stride_bytes: u32,
    pub ep_off: u32,
    pub ep_rows: u32,
    pub full_bars_off: u32,
    pub empty_bars_off: u32,
    pub tfull_bars_off: u32,
    pub tempty_bars_off: u32,
    pub taddr_off: u32,
    pub prefix_off: u32,
    pub gath_off: u32,
    pub packed_off: u32,
    pub packed_stages: u32,
    pub packed_slot_bytes: u32,
    pub smem_bytes: u32,
    pub tmem_turns: u32,
    pub tmem_columns: u32,
}

impl WeightOnlyCuteLayout {
    /// Full byte layout matching a planned `GemmLaunchPlan`, derived from the exact same
    /// `weight_only_tcgen05_{stage,trailer,packed_ring}` owners called by `plan_weight_only_gmm`.
    pub(crate) fn from_plan(
        req: GemmPlanRequest,
        plan: GemmLaunchPlan,
        facts: NvidiaTargetFacts,
    ) -> Result<Self, GemmPlanError> {
        let (w_off, x_off, stage_stride_bytes, atom_bytes) =
            weight_only_tcgen05_stage_layout(plan.tile_m, plan.tile_n, plan.tile_k)?;
        debug_assert_eq!(stage_stride_bytes, plan.stage_stride_bytes);
        debug_assert_eq!(plan.tmem_turns, WEIGHT_ONLY_TMEM_TURNS);
        let swizzle = if plan.tile_k >= 64 { SwizzleMode::B128 } else { SwizzleMode::B64 };
        debug_assert_eq!(swizzle, plan.swizzle);
        let op_ty = match req.dtype {
            MmaDType::F16 => MmaOperandType::F16,
            _ => MmaOperandType::Bf16,
        };
        let tiled = TiledMma::new(
            MmaAtom::tcgen05(op_ty, 1, plan.tile_n, plan.tile_m, 16, false),
            [1, 1, 1],
            [1, 1, (plan.tile_k / 16).max(1)],
        )
        .ok_or(GemmPlanError::TileUnsupportedOnFamily)?;
        debug_assert_eq!(
            tiled.tmem_columns(WEIGHT_ONLY_TMEM_TURNS).map(|c| c.next_power_of_two().max(32)),
            Some(plan.tmem_columns)
        );
        let ring_bytes = plan.stages * stage_stride_bytes;
        let resolved = weight_only_tcgen05_resolved_layout(
            req,
            (plan.tile_m, plan.tile_n, plan.tile_k),
            plan.stages,
            stage_stride_bytes,
            facts,
        )?;
        let ep_off = ring_bytes + resolved.ep_rel;
        let full_bars_off = ring_bytes + resolved.mbar_rel;
        let empty_bars_off = full_bars_off + plan.stages * 8;
        let tfull_bars_off = empty_bars_off + plan.stages * 8;
        let tempty_bars_off = tfull_bars_off + WEIGHT_ONLY_TMEM_TURNS * 8;
        let taddr_off = tempty_bars_off + WEIGHT_ONLY_TMEM_TURNS * 8;
        let prefix_off = ring_bytes + resolved.prefix_rel;
        let gath_off = ring_bytes + resolved.gath_rel;
        let base_smem = ring_bytes + resolved.trailer_bytes;
        let packed_off = base_smem;
        let smem_bytes = base_smem + resolved.packed_ring_bytes;
        debug_assert_eq!(smem_bytes, plan.smem_bytes);
        Ok(Self {
            tile_m: plan.tile_m,
            tile_n: plan.tile_n,
            tile_k: plan.tile_k,
            stages: plan.stages,
            groups: req.groups,
            swizzle,
            atom_bytes,
            w_off,
            x_off,
            stage_stride_bytes,
            ep_off,
            ep_rows: resolved.ep_rows,
            full_bars_off,
            empty_bars_off,
            tfull_bars_off,
            tempty_bars_off,
            taddr_off,
            prefix_off,
            gath_off,
            packed_off,
            packed_stages: resolved.packed_stages,
            packed_slot_bytes: resolved.packed_slot_bytes,
            smem_bytes,
            tmem_turns: WEIGHT_ONLY_TMEM_TURNS,
            tmem_columns: plan.tmem_columns,
        })
    }
}

/// Bit-exact Blackwell/SM120 hardware NVFP4 (`e2m1x2`) -> `bf16x2` decode in 4 SASS instructions:
/// `cvt.rn.f16x2.e2m1x2` yields exact FP16 `{±0, ±0.5..±6.0}` (low 9 mantissa bits always 0);
/// `(h & 0x80008000) | ((h & 0x7FFF7FFF) >> 3)` yields exact `e2m1 * 2^-112` in BF16x2;
/// `fma.rn.bf16x2 dst, %b_t, ps_reg, %b_pz` with pre-hoisted `bf16x2(scale * 2^112)` yields
/// bit-exact `e2m1 * scale` across every finite E4M3FN scale (`2^-9..448`) and preserves NaN / ±0.
pub(crate) fn emit_nvfp4_hw_bf16x2_pair(
    body: &mut Vec<String>,
    byte_reg: &str,
    ps_reg: &str,
    dst_reg: &str,
) {
    body.emit(Line::scalar(Alu::CvtF16x2E2m1x2, "%b_h", [vreg_op(byte_reg)]));
    body.emit(Line::scalar(Alu::AndB32, "%b_sgn", [vreg_op("%b_h"), ins::Operand::Imm(ins::Imm::Hex(0x80008000))]));
    body.emit(Line::scalar(Alu::AndB32, "%b_mag", [vreg_op("%b_h"), ins::Operand::Imm(ins::Imm::Hex(0x7FFF7FFF))]));
    body.emit(Line::scalar(Alu::ShrU32, "%b_mag", [vreg_op("%b_mag"), imm(3)]));
    body.emit(Line::scalar(Alu::OrB32, "%b_t", [vreg_op("%b_sgn"), vreg_op("%b_mag")]));
    body.emit(Line::scalar(Alu::FmaBf16x2, dst_reg, [vreg_op("%b_t"), vreg_op(ps_reg), vreg_op("%b_pz")]));
}

use super::epilogue::emit_clamped_group_bounds;

/// Waits for `empty_bars[stage]` at inverted parity with acquire scope `sync_scope` (`"cta"` or `"cluster"`)
/// and bridges async proxy before producer refill.
fn emit_wo_stage_wait_empty_scoped(
    body: &mut Vec<String>,
    role: &str,
    stage_stride: u32,
    sync_scope: ins::Scope,
) {
    body.emit(Line::scalar(Alu::ShlB32, "%r_boff", [vreg_op("%r_stage"), imm(3)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_bar", [vreg_op("%r_empty_bars"), vreg_op("%r_boff")]));
    body.emit(Line::scalar(Alu::XorB32, "%r_epar", [vreg_op("%r_par"), imm(1)]));
    body.emit(Line::Label(format!("L_{role}_SPIN_E")));
    body.emit(Line::instruction(Typed::MbarTryWait { scope: sync_scope, pred: "%p_wait".into(), addr: "%r_bar".into(), parity: vreg_op("%r_epar") }));
    body.emit(Line::guarded("%p_wait", true, Typed::Bra { target: format!("L_{role}_SPIN_E") }));
    body.emit(Line::instruction(Typed::ProxyFence { cluster: false }));
    body.emit(Line::scalar(Alu::MadLoU32, "%r_sbase", [vreg_op("%r_stage"), imm(stage_stride as u64), vreg_op("%r_smem")]));
}

/// Waits for `empty_bars[stage]` at inverted parity (CTA scope) and bridges async proxy before producer refill.
fn emit_wo_stage_wait_empty(body: &mut Vec<String>, role: &str, stage_stride: u32) {
    emit_wo_stage_wait_empty_scoped(body, role, stage_stride, ins::Scope::Cta);
}

/// Advances `%r_stage`/`%r_par`/`%r_kidx` and jumps back to `loop_lbl` (arriving on `full_bars` when `arrive_full`).
fn emit_wo_stage_advance(body: &mut Vec<String>, stages: u32, loop_lbl: &str, arrive_full: bool) {
    if arrive_full {
        body.emit(Line::instruction(Typed::ProxyFence { cluster: false }));
        body.emit(Line::scalar(Alu::AddU32, "%r_bar", [vreg_op("%r_full_bars"), vreg_op("%r_boff")]));
        body.emit(Line::instruction(Typed::MbarArrive { scope: ins::Scope::Cta, relaxed: false, addr: ins::Addr::from("%r_bar"), expect_tx: None }));
    }
    body.emit(Line::scalar(Alu::AddU32, "%r_stage", [vreg_op("%r_stage"), imm(1)]));
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_wrap", [vreg_op("%r_stage"), imm(stages as u64)]));
    body.emit(Line::guarded("%p_wrap", false, Typed::Scalar { op: Alu::MovU32, dst: "%r_stage".into(), srcs: vec![imm(0)] }));
    body.emit(Line::guarded("%p_wrap", false, Typed::Scalar { op: Alu::XorB32, dst: "%r_par".into(), srcs: vec![vreg_op("%r_par"), imm(1)] }));
    body.emit(Line::scalar(Alu::AddU32, "%r_kidx", [vreg_op("%r_kidx"), imm(1)]));
    body.emit(Line::instruction(Typed::Bra { target: loop_lbl.to_string() }));
}

/// Applies epilogue scales, gated/plain hook, and global store for one element at `[%r_dst]` (`%r_grow`, `%r_gcol`, `srow`).
#[allow(clippy::too_many_arguments)]
fn emit_wo_epilogue_elem(
    body: &mut Vec<String>,
    spec: GroupedGemmSpec,
    hooked: Option<&crate::codegen::gemm::hooked::Hooked<'_>>,
    is_gated: bool,
    c_off: u32,
    u_off: u32,
    srow: &str,
    kept: Option<Kept>,
    ptrs: (Option<&str>, Option<&str>, Option<&str>, Option<&str>),
) {
    let (bias_ptr, res_ptr, acc_in_ptr, b_col_ptr) = ptrs;
    let req = spec.req;
    let element = Element {
        row: "%r_grow",
        col: "%r_gcol",
        stored: srow,
        group: Some("%r_g"),
        rows: "%r_M_out",
        cols: "%r_ldo",
    };
    let c_addr = if c_off == 0 { "[%r_dst]".into() } else { format!("[%r_dst + {c_off}]") };
    body.push(format!("ld.shared.f32 %f_v0, {c_addr};"));
    let out = if is_gated {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_v1".into()], addr: ins::Addr { base: vreg_op("%r_dst"), offset: (u_off) as i64 } }));
        emit_apply_gated_input_scales_f32(
            body, "%f_v0", "%f_v1", "%r_gcol", "%r_ldo", spec.epilogue_scales, b_col_ptr,
        );
        epilogue_element(
            body, req, spec.round_pre_act, hooked, &["%f_v0", "%f_v1"], element, kept, None, None, None,
        )
    } else {
        emit_apply_epilogue_input_scales_f32(
            body, "%f_v0", "%r_gcol", spec.epilogue_scales, b_col_ptr,
        );
        epilogue_element(
            body, req, spec.round_pre_act, hooked, &["%f_v0"], element, kept, bias_ptr, res_ptr, acc_in_ptr,
        )
    };
    emit_epilogue_store_f32(body, &out, req.output_dtype, "%rd_out", srow, "%r_gcol", "%r_ldo");
}

/// Cooperative CTA-wide SMEM expert tile-prefix builder:
/// computes `prefix[0] = 0`, `prefix[g + 1] = sum_{i <= g} ceil(len(i) / tile_m) * %r_tn`,
/// and loads `%r_total_tiles = prefix[G]` into every thread after a single CTA barrier.
/// Assumes `%r_smem`, `%r_tid`, `%r_warp`, `%r_lane`, `%r_G`, `%r_M_out`, `%r_tn`, `%rd_off` are set.
pub(crate) fn emit_expert_prefix_smem(
    body: &mut Vec<String>,
    tile_m: u32,
    threads_per_block: u32,
    prefix_off: u32,
) {
    let tile_m_shift = tile_m.trailing_zeros();
    body.emit(Line::scalar(Alu::AddU32, "%r_pfx_base", [vreg_op("%r_smem"), imm(prefix_off as u64)]));

    // 1. All threads load and compute per-expert tile counts into `prefix[1..=G]` (`prefix[0] = 0`).
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_v", [vreg_op("%r_tid"), imm(0)]));
    body.emit(Line::guarded("%p_v", false, Typed::Store { space: ins::Space::Shared, ty: PtxTy::U32, src: vec![imm(0)], addr: ins::Addr::from("%r_pfx_base") }));
    body.emit(Line::scalar(Alu::MovU32, "%r_bs_i", [vreg_op("%r_tid")]));
    body.emit(Line::Label("L_PFX_LD".into()));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_v", [vreg_op("%r_bs_i"), vreg_op("%r_G")]));
    body.emit(Line::guarded("%p_v", false, Typed::Bra { target: "L_PFX_LD_DONE".into() }));
    emit_clamped_group_bounds(body, "%r_bs_i");
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_empty", [vreg_op("%r_gstart"), vreg_op("%r_gend")]));
    body.emit(Line::scalar(Alu::SubU32, "%r_glen", [vreg_op("%r_gend"), vreg_op("%r_gstart")]));
    body.emit(Line::scalar(Alu::SelpU32, "%r_glen", [vreg_op("%r_glen"), imm(0), vreg_op("%p_empty")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_gtm", [vreg_op("%r_glen"), imm((tile_m - 1) as u64)]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_gtm", [vreg_op("%r_gtm"), imm(tile_m_shift as u64)]));
    body.emit(Line::scalar(Alu::MulLoU32, "%r_gtiles", [vreg_op("%r_gtm"), vreg_op("%r_tn")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_tmp", [vreg_op("%r_bs_i"), imm(1)]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_tmp"), imm(2)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_pfx_base"), vreg_op("%r_tmp")]));
    body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::U32, src: vec![vreg_op("%r_gtiles")], addr: ins::Addr::from("%r_dst") }));
    body.emit(Line::scalar(Alu::AddU32, "%r_bs_i", [vreg_op("%r_bs_i"), imm(threads_per_block as u64)]));
    body.emit(Line::instruction(Typed::Bra { target: "L_PFX_LD".into() }));
    body.emit(Line::Label("L_PFX_LD_DONE".into()));
    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));

    // 2. Warp 0 computes inclusive prefix sum over `prefix[1..=G]` in 32-element warp-shuffle chunks.
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_v", [vreg_op("%r_warp"), imm(0)]));
    body.emit(Line::guarded("%p_v", true, Typed::Bra { target: "L_PFX_BAR".into() }));
    body.emit(Line::scalar(Alu::MovU32, "%r_bs_hi", [imm(0)])); // running sum
    body.emit(Line::scalar(Alu::MovU32, "%r_bs_i", [imm(0)])); // chunk base
    body.emit(Line::Label("L_PFX_SCAN".into()));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_v", [vreg_op("%r_bs_i"), vreg_op("%r_G")]));
    body.emit(Line::guarded("%p_v", false, Typed::Bra { target: "L_PFX_BAR".into() }));
    body.emit(Line::scalar(Alu::AddU32, "%r_bs_lo", [vreg_op("%r_bs_i"), vreg_op("%r_lane")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_bs_lo", [vreg_op("%r_bs_lo"), imm(1)])); // 1..=G
    body.emit(Line::scalar(Alu::SetpLeU32, "%p_empty", [vreg_op("%r_bs_lo"), vreg_op("%r_G")]));
    body.emit(Line::scalar(Alu::MovU32, "%r_bs_mid", [imm(0)]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_dst", [vreg_op("%r_bs_lo"), imm(2)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_pfx_base"), vreg_op("%r_dst")]));
    body.emit(Line::guarded("%p_empty", false, Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_bs_mid".into()], addr: ins::Addr::from("%r_dst") }));
    for delta in [1u32, 2, 4, 8, 16] {
        body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Up, dst: "%r_tmp".into(), src: "%r_bs_mid".into(), lane: imm(delta as u64), limit: imm(0), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_v", [vreg_op("%r_lane"), imm(delta as u64)]));
        body.emit(Line::guarded("%p_v", false, Typed::Scalar { op: Alu::AddU32, dst: "%r_bs_mid".into(), srcs: vec![vreg_op("%r_bs_mid"), vreg_op("%r_tmp")] }));
    }
    body.emit(Line::scalar(Alu::AddU32, "%r_bs_mid", [vreg_op("%r_bs_mid"), vreg_op("%r_bs_hi")]));
    body.emit(Line::guarded("%p_empty", false, Typed::Store { space: ins::Space::Shared, ty: PtxTy::U32, src: vec![vreg_op("%r_bs_mid")], addr: ins::Addr::from("%r_dst") }));
    body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Idx, dst: "%r_bs_hi".into(), src: "%r_bs_mid".into(), lane: imm(31), limit: imm(31), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
    body.emit(Line::scalar(Alu::AddU32, "%r_bs_i", [vreg_op("%r_bs_i"), imm(32)]));
    body.emit(Line::instruction(Typed::Bra { target: "L_PFX_SCAN".into() }));

    // Convergent CTA barrier: synchronizes `tcgen05.alloc`, `mbarrier.init`, and `prefix[0..=G]`.
    body.emit(Line::Label("L_PFX_BAR".into()));
    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
    body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_G"), imm(2)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_pfx_base"), vreg_op("%r_tmp")]));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_total_tiles".into()], addr: ins::Addr::from("%r_dst") }));
}

/// Branch-free `ceil(log2(G))`-step SMEM binary search mapping `%r_my_tile < %r_total_tiles` to its
/// unique non-empty expert `%r_g` and base tile `%r_gtile_base = prefix[%r_g]`, then loads clamped
/// `(%r_gstart, %r_gend)` from `%rd_off` once.
pub(crate) fn emit_expert_bsearch_smem(body: &mut Vec<String>, groups: u32) {
    let steps = prefix_bsearch_steps(groups);
    body.emit(Line::scalar(Alu::MovU32, "%r_bs_lo", [imm(0)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_bs_hi", [vreg_op("%r_G")]));
    for _ in 0..steps {
        body.emit(Line::scalar(Alu::AddU32, "%r_bs_mid", [vreg_op("%r_bs_lo"), vreg_op("%r_bs_hi")]));
        body.emit(Line::scalar(Alu::ShrU32, "%r_bs_mid", [vreg_op("%r_bs_mid"), imm(1)]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_bs_mid"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_pfx_base"), vreg_op("%r_tmp")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_tmp".into()], addr: ins::Addr::from("%r_dst") }));
        body.emit(Line::scalar(Alu::SetpLeU32, "%p_v", [vreg_op("%r_tmp"), vreg_op("%r_my_tile")]));
        body.emit(Line::scalar(Alu::SelpU32, "%r_bs_lo", [vreg_op("%r_bs_mid"), vreg_op("%r_bs_lo"), vreg_op("%p_v")]));
        body.emit(Line::scalar(Alu::SelpU32, "%r_bs_hi", [vreg_op("%r_bs_hi"), vreg_op("%r_bs_mid"), vreg_op("%p_v")]));
    }
    body.emit(Line::scalar(Alu::MovU32, "%r_g", [vreg_op("%r_bs_lo")]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_g"), imm(2)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_pfx_base"), vreg_op("%r_tmp")]));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_gtile_base".into()], addr: ins::Addr::from("%r_dst") }));
    emit_clamped_group_bounds(body, "%r_g");
}

/// Emits the single O(log G) SMEM prefix binary-search tile-walk prologue for `role`
/// (`"EP"`, `"X"`, `"MMA"`, `"W"`), falling into the role body with `%r_g`, `%r_gstart`,
/// `%r_gend`, `%r_arow`, `%r_bcol` (or tile bounds only for `"MMA"`).
#[allow(clippy::too_many_arguments)]
fn emit_role_tile_enter(
    body: &mut Vec<String>,
    role: &str,
    done_lbl: &str,
    groups: u32,
    tile_m: u32,
    out_tile_n: u32,
    need_coords: bool,
    need_w_ptrs: bool,
    need_ep_ptrs: bool,
    bg: BankGroup,
    parted: bool,
    has_bias: bool,
    has_b_col_scales: bool,
    cta_group: u32,
) {
    let gw = bank_group(bg);

    if cta_group == 2 {
        body.emit(Line::scalar(Alu::ShrU32, "%r_my_tile", [vreg_op("%r_cx"), imm(1)]));
    } else {
        body.emit(Line::scalar(Alu::MovU32, "%r_my_tile", [vreg_op("%r_cx")]));
    }
    body.emit(Line::Label(format!("L_{role}_PTILE")));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_tdone", [vreg_op("%r_my_tile"), vreg_op("%r_total_tiles")]));
    body.emit(Line::guarded("%p_tdone", false, Typed::Bra { target: done_lbl.to_string() }));
    if need_coords {
        emit_expert_bsearch_smem(body, groups);
        emit_bank_group(body, bg);
        if need_w_ptrs {
            body.push(format!("cvt.u64.u32 %rd_ep_off, {gw};"));
            body.emit(Line::scalar(Alu::MulLoU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), vreg_op("%rd_w_stride")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_wg", [vreg_op("%rd_w"), vreg_op("%rd_ep_off")]));
            if parted {
                body.emit(Line::scalar(Alu::AddU64, "%rd_wg1", [vreg_op("%rd_w1"), vreg_op("%rd_ep_off")]));
            }
            body.push(format!("cvt.u64.u32 %rd_ep_off, {gw};"));
            body.emit(Line::scalar(Alu::MulLoU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), vreg_op("%rd_sf_stride")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_sfb", [vreg_op("%rd_sfb_all"), vreg_op("%rd_ep_off")]));
            if parted {
                body.emit(Line::scalar(Alu::AddU64, "%rd_sfb1", [vreg_op("%rd_sfb1_all"), vreg_op("%rd_ep_off")]));
            }
        }
        if need_ep_ptrs && has_bias {
            if parted {
                body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_N"), imm(1)]));
                body.push(format!("mul.wide.u32 %rd_ep_off, {gw}, %r_tmp;"));
            } else {
                body.push(format!("mul.wide.u32 %rd_ep_off, {gw}, %r_N;"));
            }
            body.emit(Line::scalar(Alu::ShlB64, "%rd_ep_off", [vreg_op("%rd_ep_off"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_bias", [vreg_op("%rd_bias_all"), vreg_op("%rd_ep_off")]));
        }
        if need_ep_ptrs && has_b_col_scales {
            if parted {
                body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_N"), imm(1)]));
                body.push(format!("mul.wide.u32 %rd_ep_off, {gw}, %r_tmp;"));
            } else {
                body.push(format!("mul.wide.u32 %rd_ep_off, {gw}, %r_N;"));
            }
            body.emit(Line::scalar(Alu::ShlB64, "%rd_ep_off", [vreg_op("%rd_ep_off"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_b_col_s", [vreg_op("%rd_b_col_all"), vreg_op("%rd_ep_off")]));
        }
        body.emit(Line::scalar(Alu::SubU32, "%r_ltile", [vreg_op("%r_my_tile"), vreg_op("%r_gtile_base")]));
        body.emit(Line::scalar(Alu::DivU32, "%r_mt", [vreg_op("%r_ltile"), vreg_op("%r_tn")]));
        body.emit(Line::scalar(Alu::RemU32, "%r_nt", [vreg_op("%r_ltile"), vreg_op("%r_tn")]));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_arow", [vreg_op("%r_mt"), imm(tile_m as u64), vreg_op("%r_gstart")]));
        body.emit(Line::scalar(Alu::MulLoU32, "%r_bcol", [vreg_op("%r_nt"), imm(out_tile_n as u64)]));
        if cta_group == 2 {
            let local_out = out_tile_n / 2;
            body.emit(Line::scalar(Alu::MadLoU32, "%r_bcol", [vreg_op("%r_peer"), imm(local_out as u64), vreg_op("%r_bcol")]));
        }
    }
}

/// Emits the unified tile-walk footer for `role`.
fn emit_role_tile_exit(body: &mut Vec<String>, role: &str, active_ctas: u32) {
    body.emit(Line::scalar(Alu::AddU32, "%r_my_tile", [vreg_op("%r_my_tile"), imm(active_ctas as u64)]));
    body.emit(Line::instruction(Typed::Bra { target: format!("L_{role}_PTILE") }));
}

/// Emits wrap-free `u32` tile counts `%r_tn = ceil(%r_ldo / out_tile_n)` and `%r_kt = ceil(%r_K / tile_k)`.
pub(crate) fn emit_wo_tile_counts(body: &mut Vec<String>, out_tile_n: u32, tile_k: u32) {
    emit_pos_ceil_div_u32(body, "%r_tn", "%r_ldo", out_tile_n);
    emit_pos_ceil_div_u32(body, "%r_kt", "%r_K", tile_k);
}

/// Emits wrap-free full-tile `out_tile_n` bounds guard branching to `fallback_label` on partial tail tiles.
pub(crate) fn emit_wo_v4_tile_in_bounds(
    body: &mut Vec<String>,
    out_tile_n: u32,
    fallback_label: &str,
) {
    emit_aligned_vec_in_bounds(body, "%p_v", "%r_tmp", "%r_bcol", out_tile_n, "%r_ldo");
    body.emit(Line::guarded("%p_v", true, Typed::Bra { target: fallback_label.to_string() }));
}

/// Emits the shared W-as-A prologue (parameter loads, tile counts, thread/CTA coordinates, Warp 0
/// TMEM allocation, Thread 0 mbarrier init, SMEM expert prefix scan, and 4-role warp dispatch).
struct WasAPrologueCfg<'a> {
    banner: &'a str,
    uses_pdl: bool,
    bg: BankGroup,
    halve_ldo: bool,
    double_n: bool,
    out_tile_n: u32,
    tile_m: u32,
    tile_k: u32,
    threads_per_block: u32,
    tmem_columns: u32,
    stages: u32,
    turns: u32,
    full_arrivals: u32,
    full_bars_off: u32,
    empty_bars_off: u32,
    peer_full_bars_off: u32,
    tfull_bars_off: u32,
    tempty_bars_off: u32,
    taddr_off: u32,
    prefix_off: u32,
    cta_group: u32,
    x_warps: u32,
    warp5_label: &'a str,
    rest_label: &'a str,
}

fn emit_was_a_prologue_and_init(body: &mut Vec<String>, cfg: WasAPrologueCfg<'_>) {
    let cta_group = cfg.cta_group;
    let ep_arrivals = 4 * cta_group;
    body.push(cfg.banner.to_string());
    if cfg.uses_pdl {
        body.emit(Line::instruction(Typed::DependencyWait));
    }
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_off".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_offsets".into()), offset: 0 } }));
    body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_off", [vreg_op("%rd_off")]));
    emit_load_first(body, cfg.bg);
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_G".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_groups".into()), offset: 0 } }));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_N".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_n".into()), offset: 0 } }));
    if cfg.double_n {
        body.emit(Line::scalar(Alu::ShlB32, "%r_N", [vreg_op("%r_N"), imm(1)]));
    }
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_K".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_k".into()), offset: 0 } }));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_M_out".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_m_out".into()), offset: 0 } }));
    if cfg.halve_ldo {
        body.emit(Line::scalar(Alu::ShrU32, "%r_ldo", [vreg_op("%r_N"), imm(1)]));
    } else {
        body.emit(Line::scalar(Alu::MovU32, "%r_ldo", [vreg_op("%r_N")]));
    }
    emit_wo_tile_counts(body, cfg.out_tile_n, cfg.tile_k);

    super::ring::emit_matrix_entry(body);
    body.emit(Line::scalar(Alu::AddU32, "%r_taddr", [vreg_op("%r_smem"), imm((cfg.taddr_off) as u64)]));

    if cta_group == 2 {
        crate::codegen::gemm::ring::emit_tcgen05_cta_group2_rank_mask(body);
    }

    crate::codegen::gemm::ring::emit_tcgen05_tmem_alloc_and_mbar_start(
        body, cta_group, "%r_taddr", cfg.tmem_columns,
    );
    for s in 0..cfg.stages {
        let f_off = cfg.full_bars_off + s * 8;
        let e_off = cfg.empty_bars_off + s * 8;
        body.push(format!("mbarrier.init.shared::cta.b64 [%r_smem + {f_off}], {};", cfg.full_arrivals));
        body.emit(Line::instruction(Typed::MbarInit { addr: ins::Addr { base: vreg_op("%r_smem"), offset: (e_off) as i64 }, arrivals: imm(1) }));
        if cta_group == 2 {
            let pf_off = cfg.peer_full_bars_off + s * 8;
            body.emit(Line::instruction(Typed::MbarInit { addr: ins::Addr { base: vreg_op("%r_smem"), offset: (pf_off) as i64 }, arrivals: imm(1) }));
        }
    }
    for t in 0..cfg.turns {
        let tf_off = cfg.tfull_bars_off + t * 8;
        let te_off = cfg.tempty_bars_off + t * 8;
        body.emit(Line::instruction(Typed::MbarInit { addr: ins::Addr { base: vreg_op("%r_smem"), offset: (tf_off) as i64 }, arrivals: imm(1) }));
        body.emit(Line::instruction(Typed::MbarInit { addr: ins::Addr { base: vreg_op("%r_smem"), offset: (te_off) as i64 }, arrivals: imm(ep_arrivals as u64) }));
    }
    body.emit(Line::Label("L_AFTER_MBAR".into()));
    body.emit(Line::instruction(Typed::ProxyFence { cluster: false }));
    if cta_group == 1 {
        body.emit(Line::instruction(Typed::Tcgen05Fence { after_sync: false }));
    }
    emit_expert_prefix_smem(body, cfg.tile_m, cfg.threads_per_block, cfg.prefix_off);
    if cta_group == 2 {
        body.emit(Line::instruction(Typed::MbarInitFence));
        body.emit(Line::instruction(Typed::Tcgen05Fence { after_sync: false }));
        body.push("barrier.cluster.arrive.release.aligned;".into());
        body.push("barrier.cluster.wait.acquire.aligned;".into());
    }
    body.emit(Line::instruction(Typed::Tcgen05Fence { after_sync: true }));

    body.emit(Line::scalar(Alu::SetpLtU32, "%p_v", [vreg_op("%r_warp"), imm(4)]));
    body.emit(Line::guarded("%p_v", false, Typed::Bra { target: "L_ROLE_EP".into() }));
    if cfg.x_warps == 2 {
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_v", [vreg_op("%r_warp"), imm(6)]));
        body.emit(Line::guarded("%p_v", false, Typed::Bra { target: "L_ROLE_X".into() }));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_v", [vreg_op("%r_warp"), imm(6)]));
        body.emit(Line::guarded("%p_v", false, Typed::Bra { target: cfg.warp5_label.to_string() }));
        body.emit(Line::instruction(Typed::Bra { target: cfg.rest_label.to_string() }));
    } else {
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_v", [vreg_op("%r_warp"), imm(4)]));
        body.emit(Line::guarded("%p_v", false, Typed::Bra { target: "L_ROLE_X".into() }));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_v", [vreg_op("%r_warp"), imm(5)]));
        body.emit(Line::guarded("%p_v", false, Typed::Bra { target: cfg.warp5_label.to_string() }));
        body.emit(Line::instruction(Typed::Bra { target: cfg.rest_label.to_string() }));
    }
}

/// Loads one bounds-checked gather row index at `idx_reg` into `%r_gath_base + idx_reg * 4`
/// (`0xFFFFFFFF` sentinel when out of group/source bounds or negative).
fn emit_was_a_gather_row_load_store(body: &mut Vec<String>, idx_reg: &str) {
    body.emit(Line::scalar(Alu::AddU32, "%r_tmp", [vreg_op("%r_arow"), vreg_op(idx_reg)]));
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_r_in", [vreg_op("%r_tmp"), vreg_op("%r_gend")]));
    body.emit(Line::scalar(Alu::MovU32, "%r_src_row", [ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF))]));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op("%r_tmp"), imm(4)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op("%rd_gath"), vreg_op("%rd_ep_off")]));
    body.emit(Line::guarded("%p_r_in", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_src_row".into()], addr: ins::Addr::from("%rd_ep_ptr") }));
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_k_in", [vreg_op("%r_src_row"), ins::Operand::Imm(ins::Imm::Hex(0x80000000))]));
    body.emit(Line::scalar(Alu::AndPred, "%p_r_in", [vreg_op("%p_r_in"), vreg_op("%p_k_in")]));
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_k_in", [vreg_op("%r_src_row"), vreg_op("%r_M_src")]));
    body.emit(Line::scalar(Alu::AndPred, "%p_r_in", [vreg_op("%p_r_in"), vreg_op("%p_k_in")]));
    body.emit(Line::scalar(Alu::SelpU32, "%r_src_row", [vreg_op("%r_src_row"), ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF)), vreg_op("%p_r_in")]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_dst", [vreg_op(idx_reg), imm(2)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_gath_base"), vreg_op("%r_dst")]));
    body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::U32, src: vec![vreg_op("%r_src_row")], addr: ins::Addr::from("%r_dst") }));
}

/// Caches `tile_m` bounds-checked gather row indices in Warp 4's private SMEM buffer.
fn emit_was_a_x_gather_cache(body: &mut Vec<String>, tile_m: u32, gath_off: u32, tag: &str) {
    body.emit(Line::instruction(Typed::BarWarpSync { mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
    body.emit(Line::scalar(Alu::AddU32, "%r_gath_base", [vreg_op("%r_smem"), imm(gath_off as u64)]));
    for gr_pass in 0..tile_m.div_ceil(32) {
        let base = gr_pass * 32;
        if base == 0 {
            body.emit(Line::scalar(Alu::MovU32, "%r_lr", [vreg_op("%r_lane")]));
        } else {
            body.emit(Line::scalar(Alu::AddU32, "%r_lr", [vreg_op("%r_lane"), imm(base as u64)]));
        }
        if base + 32 > tile_m {
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_v", [vreg_op("%r_lr"), imm(tile_m as u64)]));
            body.emit(Line::guarded("%p_v", true, Typed::Bra { target: format!("L_{tag}_{gr_pass}") }));
        }
        emit_was_a_gather_row_load_store(body, "%r_lr");
        if base + 32 > tile_m {
            body.emit(Line::Label(format!("L_{tag}_{gr_pass}")));
        }
    }
    body.emit(Line::instruction(Typed::BarWarpSync { mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
}

/// Sets up Role-X 16B chunk/row lane coordinates and returns `rows_per_iter`.
fn emit_was_a_x_coords(body: &mut Vec<String>, row_or_atom_bytes: u32) -> u32 {
    let chunks = row_or_atom_bytes / 16; // 8 for B128, 4 for B64
    let shift = chunks.trailing_zeros();
    body.emit(Line::scalar(Alu::AndB32, "%r_x_chk", [vreg_op("%r_lane"), imm((chunks - 1) as u64)]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_x_r0", [vreg_op("%r_lane"), imm(shift as u64)]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_x_c16", [vreg_op("%r_x_chk"), imm(4)]));
    32 / chunks
}

/// Emits batched 16B `ld.global.v4.b32` + swizzled SMEM `st.shared.v4.b32` for `local_m` X rows.
#[allow(clippy::too_many_arguments)]
fn emit_was_a_x_load_batches(
    body: &mut Vec<String>,
    local_m: u32,
    rows_per_iter: u32,
    row_stride_bytes: u32,
    atom_smem_off: u32,
    swizzle: SwizzleMode,
    has_gather: bool,
    cta_group: u32,
) {
    let n_iters = (local_m / rows_per_iter).max(1);
    let batch = 4u32.min(n_iters);
    let mut r_iter = 0u32;
    while r_iter < n_iters {
        let cur_batch = (n_iters - r_iter).min(batch);
        for b in 0..cur_batch {
            let r_off = (r_iter + b) * rows_per_iter;
            if r_off == 0 {
                body.emit(Line::scalar(Alu::MovU32, "%r_lr", [vreg_op("%r_x_r0")]));
            } else {
                body.emit(Line::scalar(Alu::AddU32, "%r_lr", [vreg_op("%r_x_r0"), imm(r_off as u64)]));
            }
            if has_gather {
                if cta_group == 2 {
                    body.emit(Line::scalar(Alu::AddU32, "%r_tmp", [vreg_op("%r_lr"), vreg_op("%r_x_mbase")]));
                    body.emit(Line::scalar(Alu::ShlB32, "%r_dst", [vreg_op("%r_tmp"), imm(2)]));
                } else {
                    body.emit(Line::scalar(Alu::ShlB32, "%r_dst", [vreg_op("%r_lr"), imm(2)]));
                }
                body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_gath_base"), vreg_op("%r_dst")]));
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_src_row".into()], addr: ins::Addr::from("%r_dst") }));
                body.emit(Line::scalar(Alu::SetpNeU32, "%p_r_in", [vreg_op("%r_src_row"), ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF))]));
            } else {
                if cta_group == 2 {
                    body.emit(Line::scalar(Alu::AddU32, "%r_tmp", [vreg_op("%r_lr"), vreg_op("%r_x_mbase")]));
                    body.emit(Line::scalar(Alu::AddU32, "%r_src_row", [vreg_op("%r_arow"), vreg_op("%r_tmp")]));
                } else {
                    body.emit(Line::scalar(Alu::AddU32, "%r_src_row", [vreg_op("%r_arow"), vreg_op("%r_lr")]));
                }
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_r_in", [vreg_op("%r_src_row"), vreg_op("%r_gend")]));
            }
            body.emit(Line::scalar(Alu::AndPred, "%p_r_in", [vreg_op("%p_r_in"), vreg_op("%p_k_in")]));
            body.emit(Line::scalar(Alu::SelpU32, "%r_src_row", [vreg_op("%r_src_row"), imm(0), vreg_op("%p_r_in")]));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op("%r_src_row"), vreg_op("%r_kbytes")]));
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ep_ptr", [vreg_op("%r_kbyte")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), vreg_op("%rd_ep_ptr")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op("%rd_a"), vreg_op("%rd_ep_off")]));
            let (r0, r1, r2, r3) = (
                format!("%b_xl{}", b * 4),
                format!("%b_xl{}", b * 4 + 1),
                format!("%b_xl{}", b * 4 + 2),
                format!("%b_xl{}", b * 4 + 3),
            );
            body.emit(Line::scalar(Alu::MovB32, &r0, [imm(0)]));
            body.emit(Line::scalar(Alu::MovB32, &r1, [imm(0)]));
            body.emit(Line::scalar(Alu::MovB32, &r2, [imm(0)]));
            body.emit(Line::scalar(Alu::MovB32, &r3, [imm(0)]));
            body.emit(Line::guarded("%p_r_in", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::B32, dst: vec![r0.to_string().into(), r1.to_string().into(), r2.to_string().into(), r3.to_string().into()], addr: ins::Addr::from("%rd_ep_ptr") }));
            body.emit(Line::scalar(Alu::MadLoU32, &format!("%r_xdst{b}"), [vreg_op("%r_lr"), imm(row_stride_bytes as u64), vreg_op("%r_x_c16")]));
            emit_tma_swizzle(body, &format!("%r_xdst{b}"), "%r_tmp", swizzle);
            body.emit(Line::scalar(Alu::AddU32, &format!("%r_xdst{b}"), [vreg_op("%r_xbase"), vreg_op(&format!("%r_xdst{b}"))]));
            if atom_smem_off > 0 {
                body.emit(Line::scalar(Alu::AddU32, &format!("%r_xdst{b}"), [vreg_op(&format!("%r_xdst{b}")), imm(atom_smem_off as u64)]));
            }
        }
        for b in 0..cur_batch {
            let (r0, r1, r2, r3) = (
                format!("%b_xl{}", b * 4),
                format!("%b_xl{}", b * 4 + 1),
                format!("%b_xl{}", b * 4 + 2),
                format!("%b_xl{}", b * 4 + 3),
            );
            body.push(format!("st.shared.v4.b32 [%r_xdst{b}], {{{r0}, {r1}, {r2}, {r3}}};"));
        }
        r_iter += cur_batch;
    }
}

/// Emits the shared Role-MMA loop entry (`L_ROLE_MMA`, barrier/TMEM setup, `tempty_bars` wait,
/// `L_MMA_K` header, and `full_bars` wait).
struct WasAMmaCfg {
    groups: u32,
    tile_m: u32,
    out_tile_n: u32,
    bg: BankGroup,
    parted: bool,
    stages: u32,
    stage_stride: u32,
    turns: u32,
    turn_stride: u32,
    active_ctas: u32,
    cta_group: u32,
    full_bars_off: u32,
    empty_bars_off: u32,
    peer_full_bars_off: u32,
    tfull_bars_off: u32,
    tempty_bars_off: u32,
    const_idesc: Option<u32>,
}

fn emit_was_a_mma_begin(body: &mut Vec<String>, cfg: &WasAMmaCfg) {
    let cta_group = cfg.cta_group;
    let sync_scope = if cta_group == 2 { ins::Scope::Cluster } else { ins::Scope::Cta };
    body.emit(Line::Label("L_ROLE_MMA".into()));
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_l0", [vreg_op("%r_lane"), imm(0)]));
    body.emit(Line::guarded("%p_l0", true, Typed::Bra { target: "L_REJOIN".into() }));
    body.emit(Line::scalar(Alu::AddU32, "%r_full_bars", [vreg_op("%r_smem"), imm((cfg.full_bars_off) as u64)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_empty_bars", [vreg_op("%r_smem"), imm((cfg.empty_bars_off) as u64)]));
    if cta_group == 2 {
        body.emit(Line::scalar(Alu::AddU32, "%r_pfull_bars", [vreg_op("%r_smem"), imm((cfg.peer_full_bars_off) as u64)]));
    }
    body.emit(Line::scalar(Alu::AddU32, "%r_tfull_bars", [vreg_op("%r_smem"), imm((cfg.tfull_bars_off) as u64)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_tempty_bars", [vreg_op("%r_smem"), imm((cfg.tempty_bars_off) as u64)]));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_tmem_base".into()], addr: ins::Addr::from("%r_taddr") }));
    body.emit(Line::scalar(Alu::MovU32, "%r_stage", [imm(0)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_par", [imm(0)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_turn", [imm(0)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_tpar", [imm(0)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_tcnt", [imm(0)]));
    if let Some(idesc) = cfg.const_idesc {
        body.emit(Line::scalar(Alu::MovU32, "%r_idesc", [imm(idesc as u64)]));
    }
    emit_role_tile_enter(
        body, "MMA", "L_MMA_DRAIN", cfg.groups, cfg.tile_m, cfg.out_tile_n,
        false, false, false, cfg.bg, cfg.parted, false, false, cta_group,
    );
    if cta_group == 2 {
        body.emit(Line::guarded("%p_leader", true, Typed::Bra { target: "L_MMA_PEER".into() }));
    }
    crate::codegen::gemm::ring::emit_tcgen05_wait_tmem_turn(body, sync_scope, 2, cfg.turn_stride);

    body.emit(Line::scalar(Alu::MovU32, "%r_kidx", [imm(0)]));
    body.emit(Line::Label("L_MMA_K".into()));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_kdone", [vreg_op("%r_kidx"), vreg_op("%r_kt")]));
    body.emit(Line::guarded("%p_kdone", false, Typed::Bra { target: "L_MMA_TILE_END".into() }));

    body.emit(Line::scalar(Alu::ShlB32, "%r_boff", [vreg_op("%r_stage"), imm(3)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_bar", [vreg_op("%r_full_bars"), vreg_op("%r_boff")]));
    body.emit(Line::Label("L_MMA_SPIN_F".into()));
    body.emit(Line::instruction(Typed::MbarTryWait { scope: ins::Scope::Cta, pred: "%p_wait".into(), addr: ins::Addr::from("%r_bar"), parity: vreg_op("%r_par") }));
    body.emit(Line::guarded("%p_wait", true, Typed::Bra { target: "L_MMA_SPIN_F".into() }));
    if cta_group == 2 {
        body.emit(Line::scalar(Alu::AddU32, "%r_bar", [vreg_op("%r_pfull_bars"), vreg_op("%r_boff")]));
        body.emit(Line::Label("L_MMA_SPIN_PF".into()));
        body.push("mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 %p_wait, [%r_bar], %r_par;".into());
        body.emit(Line::guarded("%p_wait", true, Typed::Bra { target: "L_MMA_SPIN_PF".into() }));
    }
    body.emit(Line::instruction(Typed::Tcgen05Fence { after_sync: true }));
    body.emit(Line::scalar(Alu::MadLoU32, "%r_sbase", [vreg_op("%r_stage"), imm((cfg.stage_stride) as u64), vreg_op("%r_smem")]));
}

/// Emits the shared Role-MMA stage/turn commits, persistent tile advance, and TMEM drain loop.
fn emit_was_a_mma_end_and_drain(body: &mut Vec<String>, cfg: &WasAMmaCfg) {
    let turns = cfg.turns;
    let cta_group = cfg.cta_group;
    let sync_scope = if cta_group == 2 { ins::Scope::Cluster } else { ins::Scope::Cta };
    let active_units = cfg.active_ctas / cta_group;
    let mcast_mask = (cta_group == 2).then_some("%rh0");
    body.emit(Line::scalar(Alu::AddU32, "%r_bar", [vreg_op("%r_empty_bars"), vreg_op("%r_boff")]));
    cute::emit_tcgen05_commit(body, cta_group as u8, None, "%r_bar", mcast_mask);
    body.emit(Line::scalar(Alu::AddU32, "%r_tmp", [vreg_op("%r_kidx"), imm(1)]));
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_last_k", [vreg_op("%r_tmp"), vreg_op("%r_kt")]));
    body.emit(Line::guarded("%p_last_k", true, Typed::Bra { target: "L_MMA_K_NEXT".into() }));
    body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_turn"), imm(3)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_bar", [vreg_op("%r_tfull_bars"), vreg_op("%r_tmp")]));
    cute::emit_tcgen05_commit(body, cta_group as u8, None, "%r_bar", mcast_mask);

    body.emit(Line::Label("L_MMA_K_NEXT".into()));
    emit_wo_stage_advance(body, cfg.stages, "L_MMA_K", false);

    body.emit(Line::Label("L_MMA_TILE_END".into()));
    body.emit(Line::scalar(Alu::AddU32, "%r_tcnt", [vreg_op("%r_tcnt"), imm(1)]));
    body.emit(Line::scalar(Alu::XorB32, "%r_turn", [vreg_op("%r_turn"), imm((turns - 1) as u64)]));
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_wrap", [vreg_op("%r_turn"), imm(0)]));
    body.emit(Line::guarded("%p_wrap", false, Typed::Scalar { op: Alu::XorB32, dst: "%r_tpar".into(), srcs: vec![vreg_op("%r_tpar"), imm(1)] }));
    emit_role_tile_exit(body, "MMA", active_units);

    if cta_group == 2 {
        body.emit(Line::Label("L_MMA_PEER".into()));
        body.emit(Line::scalar(Alu::MovU32, "%r_kidx", [imm(0)]));
        body.emit(Line::Label("L_MMA_PEER_K".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_kdone", [vreg_op("%r_kidx"), vreg_op("%r_kt")]));
        body.emit(Line::guarded("%p_kdone", false, Typed::Bra { target: "L_MMA_PEER_NEXT".into() }));
        body.emit(Line::scalar(Alu::ShlB32, "%r_boff", [vreg_op("%r_stage"), imm(3)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_bar", [vreg_op("%r_full_bars"), vreg_op("%r_boff")]));
        body.emit(Line::Label("L_MMA_PEER_SPIN".into()));
        body.emit(Line::instruction(Typed::MbarTryWait { scope: ins::Scope::Cta, pred: "%p_wait".into(), addr: ins::Addr::from("%r_bar"), parity: vreg_op("%r_par") }));
        body.emit(Line::guarded("%p_wait", true, Typed::Bra { target: "L_MMA_PEER_SPIN".into() }));
        body.emit(Line::scalar(Alu::AddU32, "%r_bar", [vreg_op("%r_pfull_bars"), vreg_op("%r_boff")]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_pbar", [vreg_op("%r_bar")]));
        body.emit(Line::instruction(Typed::MapaCluster { dst: "%rd_pbar".into(), addr: vreg_op("%rd_pbar"), cta: vreg_op("%r_lrank"), bits64: true }));
        body.emit(Line::instruction(Typed::MbarArrive { scope: ins::Scope::Cluster, relaxed: false, addr: ins::Addr::from("%rd_pbar"), expect_tx: None }));
        emit_wo_stage_advance(body, cfg.stages, "L_MMA_PEER_K", false);
        body.emit(Line::Label("L_MMA_PEER_NEXT".into()));
        emit_role_tile_exit(body, "MMA", active_units);
    }

    body.emit(Line::Label("L_MMA_DRAIN".into()));
    if cta_group == 2 {
        body.emit(Line::guarded("%p_leader", true, Typed::Bra { target: "L_REJOIN".into() }));
    }
    body.emit(Line::scalar(Alu::SetpGtU32, "%p_wait_t", [vreg_op("%r_tcnt"), imm(turns as u64)]));
    body.emit(Line::scalar(Alu::SubU32, "%r_di", [vreg_op("%r_tcnt"), imm(turns as u64)]));
    body.emit(Line::scalar(Alu::SelpU32, "%r_di", [vreg_op("%r_di"), imm(0), vreg_op("%p_wait_t")]));
    body.emit(Line::Label("L_MMA_DRAIN_LOOP".into()));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_kdone", [vreg_op("%r_di"), vreg_op("%r_tcnt")]));
    body.emit(Line::guarded("%p_kdone", false, Typed::Bra { target: "L_REJOIN".into() }));
    body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_di"), imm((turns - 1) as u64)]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_epar", [vreg_op("%r_di"), imm((turns.trailing_zeros()) as u64)]));
    body.emit(Line::scalar(Alu::AndB32, "%r_epar", [vreg_op("%r_epar"), imm(1)]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_tmp"), imm(3)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_bar", [vreg_op("%r_tempty_bars"), vreg_op("%r_tmp")]));
    emit_mbar_spin_wait(body, "%r_bar", "%r_epar", sync_scope, "L_MMA_DRAIN_SPIN");
    body.emit(Line::scalar(Alu::AddU32, "%r_di", [vreg_op("%r_di"), imm(1)]));
    body.emit(Line::instruction(Typed::Bra { target: "L_MMA_DRAIN_LOOP".into() }));
}

fn finish_was_a_kernel(
    kernel_name: String,
    params: Vec<PtxParam>,
    plan: GemmLaunchPlan,
    ctas_per_sm: u32,
    call: GroupedCall<'_>,
    mut reg_decls: Vec<PtxRegDecl>,
    body: Vec<String>,
) -> PtxKernel {
    extend_bank_group_registers(&mut reg_decls, call.bank_group());
    if call.scatter {
        reg_decls.extend(scatter_registers());
    }
    block_kernel(
        kernel_name, params, [plan.threads_per_block, 1, 1],
        (Some(ctas_per_sm), (plan.cluster_ctas > 1).then_some([plan.cluster_ctas, 1, 1])), Some("smem_pool".into()),
        reg_decls, body.into(),
    )
}

/// Emits the Blackwell (`sm_100a`/`sm_103a`) `tcgen05` weight-only grouped GEMM kernel.
pub(crate) fn build_tcgen05_weight_only(
    spec: GroupedGemmSpec,
    plan: GemmLaunchPlan,
    facts: NvidiaTargetFacts,
    kernel_name: String,
    params: Vec<PtxParam>,
    call: GroupedCall<'_>,
) -> Result<PtxKernel, GemmPlanError> {
    let bg = call.bank_group();
    let req = spec.req;
    let is_nvfp4 = matches!(req.scale_mode, GemmScaleMode::WeightOnlyNvFp4);
    let scale_kind = if is_nvfp4 { BlockScaleKind::NvFp4 } else { BlockScaleKind::MxFp8 };
    let block_shift = scale_kind.scale_group_size().trailing_zeros();
    let has_gather = matches!(req.gather_mode, GemmGatherMode::GatheredRows);
    let is_gated = req.epilogue.is_gated_packed();
    let parted = spec.b_parts == 2;
    let is_bf16 = matches!(req.dtype, MmaDType::Bf16);
    let layout = WeightOnlyCuteLayout::from_plan(req, plan, facts)?;
    let tile_m = layout.tile_m;
    let tile_n = layout.tile_n;
    let tile_k = layout.tile_k;
    let stages = layout.stages;
    let stage_stride = layout.stage_stride_bytes;
    let turns = layout.tmem_turns;
    let turn_stride = tile_m;
    let out_tile_n = if is_gated { tile_n / 2 } else { tile_n };
    let k_subtiles = tile_k / 16;
    let atom_bytes = layout.atom_bytes;
    let num_atoms = (tile_k * 2) / atom_bytes;
    let atom_elems = atom_bytes / 2;
    let (lbo, sbo) = swizzle_lbo_sbo(layout.swizzle);
    let desc_template = encode_tcgen05_smem_desc(0, lbo, sbo, 0, layout.swizzle);
    let tc_atom = tcgen05_atom(req.dtype, 1, tile_n, tile_m, 16, false);
    let idesc = cute::tcgen05_idesc(tc_atom, req.dtype, false, false, None);
    let tc_kind = tcgen05_kind_for(req.dtype, false);
    let ctas_per_sm = super::plan::weight_only_cta_occupancy(
        facts,
        layout.smem_bytes,
        plan.threads_per_block,
    );
    let w_warps = (plan.threads_per_block - 192) / 32;
    let full_arrivals = 32 + w_warps * 32;

    let mut body = Vec::with_capacity(1024);
    let banner = format!(
        "// Stage 4 Blackwell tcgen05 weight-only grouped GEMM on rime-cute ({}, W-as-A {}x{}x{})",
        req.scale_mode.tag(), tile_n, tile_m, tile_k,
    );
    emit_was_a_prologue_and_init(
        &mut body,
        WasAPrologueCfg {
            banner: &banner, uses_pdl: req.uses_pdl, bg, halve_ldo: is_gated && !parted, double_n: false,
            out_tile_n, tile_m, tile_k, threads_per_block: plan.threads_per_block,
            tmem_columns: layout.tmem_columns, stages, turns, full_arrivals,
            full_bars_off: layout.full_bars_off, empty_bars_off: layout.empty_bars_off,
            peer_full_bars_off: 0,
            tfull_bars_off: layout.tfull_bars_off, tempty_bars_off: layout.tempty_bars_off,
            taddr_off: layout.taddr_off, prefix_off: layout.prefix_off,
            cta_group: 1, x_warps: 1,
            warp5_label: "L_ROLE_MMA", rest_label: "L_ROLE_W",
        },
    );

    // ============================================================================================
    // ROLE 1: Warp 4 (threads 128..159) — X[tile_m, tile_k] 128-bit Swizzled Loader
    // ============================================================================================
    body.emit(Line::Label("L_ROLE_X".into()));
    emit_load_global_ptr(&mut body, "%rd_a", "p_a");
    if has_gather {
        emit_load_global_ptr(&mut body, "%rd_gath", "p_gather");
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_M_src".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_m_src".into()), offset: 0 } }));
    }
    body.emit(Line::scalar(Alu::ShlB32, "%r_kbytes", [vreg_op("%r_K"), imm(1)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_full_bars", [vreg_op("%r_smem"), imm(layout.full_bars_off as u64)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_empty_bars", [vreg_op("%r_smem"), imm(layout.empty_bars_off as u64)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_stage", [imm(0)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_par", [imm(0)]));
    emit_role_tile_enter(
        &mut body, "X", "L_REJOIN", req.groups, tile_m, out_tile_n, true, false, false, bg, parted, false, false, 1,
    );
    if has_gather {
        emit_was_a_x_gather_cache(&mut body, tile_m, layout.gath_off, "XG");
    }

    let x_rows_per_iter = emit_was_a_x_coords(&mut body, atom_bytes);

    body.emit(Line::scalar(Alu::MovU32, "%r_kidx", [imm(0)]));
    body.emit(Line::Label("L_X_K".into()));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_kdone", [vreg_op("%r_kidx"), vreg_op("%r_kt")]));
    body.emit(Line::guarded("%p_kdone", false, Typed::Bra { target: "L_X_K_END".into() }));
    emit_wo_stage_wait_empty(&mut body, "X", stage_stride);
    body.emit(Line::scalar(Alu::AddU32, "%r_xbase", [vreg_op("%r_sbase"), imm(layout.x_off as u64)]));
    body.emit(Line::scalar(Alu::MulLoU32, "%r_kbase", [vreg_op("%r_kidx"), imm(tile_k as u64)]));

    for atom in 0..num_atoms {
        let atom_k_off = atom * atom_elems;
        let atom_smem_off = atom * tile_m * atom_bytes;
        if atom_k_off == 0 {
            body.emit(Line::scalar(Alu::MadLoU32, "%r_kcol", [vreg_op("%r_x_chk"), imm(8), vreg_op("%r_kbase")]));
        } else {
            body.emit(Line::scalar(Alu::AddU32, "%r_tmp", [vreg_op("%r_kbase"), imm(atom_k_off as u64)]));
            body.emit(Line::scalar(Alu::MadLoU32, "%r_kcol", [vreg_op("%r_x_chk"), imm(8), vreg_op("%r_tmp")]));
        }
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_k_in", [vreg_op("%r_kcol"), vreg_op("%r_K")]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_kbyte", [vreg_op("%r_kcol"), imm(1)]));
        emit_was_a_x_load_batches(
            &mut body, tile_m, x_rows_per_iter, atom_bytes, atom_smem_off, layout.swizzle, has_gather, 1,
        );
    }

    emit_wo_stage_advance(&mut body, stages, "L_X_K", true);
    body.emit(Line::Label("L_X_K_END".into()));
    emit_role_tile_exit(&mut body, "X", plan.active_ctas);

    // ============================================================================================
    // ROLE 2: Warps 6..(6 + w_warps) — Pipelined Coalesced W Loader + Hardware Decoder (0 bank conf)
    // ============================================================================================
    body.emit(Line::Label("L_ROLE_W".into()));
    emit_load_global_ptrs(&mut body, &[("%rd_w", "p_w"), ("%rd_sfb_all", "p_sfb")]);
    if parted {
        emit_load_global_ptrs(&mut body, &[("%rd_w1", "p_w1"), ("%rd_sfb1_all", "p_sfb1")]);
    }
    if is_nvfp4 {
        body.emit(Line::scalar(Alu::ShrU32, "%r_wkbytes", [vreg_op("%r_K"), imm(1)]));
    } else {
        body.emit(Line::scalar(Alu::MovU32, "%r_wkbytes", [vreg_op("%r_K")]));
    }
    body.emit(Line::scalar(Alu::ShrU32, "%r_kblks", [vreg_op("%r_K"), imm(block_shift as u64)]));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_w_stride", [vreg_op("%r_N"), vreg_op("%r_wkbytes")]));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_sf_stride", [vreg_op("%r_N"), vreg_op("%r_kblks")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_full_bars", [vreg_op("%r_smem"), imm(layout.full_bars_off as u64)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_empty_bars", [vreg_op("%r_smem"), imm(layout.empty_bars_off as u64)]));
    body.emit(Line::scalar(Alu::SubU32, "%r_wtid", [vreg_op("%r_tid"), imm(192)]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_wwarp", [vreg_op("%r_wtid"), imm(5)])); // 0..(w_warps - 1)
    body.emit(Line::scalar(Alu::AndB32, "%r_wlane", [vreg_op("%r_wtid"), imm(31)]));
    let rows_per_pass = w_warps * 8; // 32 for 4 W warps, 64 for 8 W warps
    let row_passes = tile_n / rows_per_pass; // 2 for both (64, 4w) and (128, 8w)
    let fast_nvfp4_k128 = is_nvfp4 && tile_k == 128 && req.k.is_multiple_of(32) && row_passes == 2;
    let async_packed_ring_k64 = layout.packed_stages >= 2
        && is_nvfp4
        && tile_n == 128
        && tile_k == 64
        && req.k.is_multiple_of(64)
        && w_warps == 8;
    if async_packed_ring_k64 {
        // K=64 (`64×128×64`, 2 CTAs/SM): 2 threads/row (`wsub ∈ 0..1`) each own 32 contiguous NVFP4
        // elements (16 B codes + 2 B scales), covering all 128 rows in 1 pass at 8 W-warps.
        body.emit(Line::scalar(Alu::AndB32, "%r_wsub", [vreg_op("%r_wlane"), imm(1)])); // 0..1 (2 threads/row)
        body.emit(Line::scalar(Alu::ShrU32, "%r_wr0", [vreg_op("%r_wlane"), imm(1)])); // 0..15 (16 rows/warp)
        body.emit(Line::scalar(Alu::MadLoU32, "%r_wr0", [vreg_op("%r_wwarp"), imm(16), vreg_op("%r_wr0")])); // 0..127 (8w)
    } else {
        body.emit(Line::scalar(Alu::AndB32, "%r_wsub", [vreg_op("%r_wlane"), imm(3)])); // 0..3 (4 threads/row)
        body.emit(Line::scalar(Alu::ShrU32, "%r_wr0", [vreg_op("%r_wlane"), imm(2)])); // 0..7 (8 rows/warp)
        body.emit(Line::scalar(Alu::MadLoU32, "%r_wr0", [vreg_op("%r_wwarp"), imm(8), vreg_op("%r_wr0")])); // 0..(w_warps * 8 - 1)
    }
    if is_nvfp4 && is_bf16 {
        body.emit(Line::scalar(Alu::MovB32, "%b_pz", [ins::Operand::Imm(ins::Imm::Hex(0x80008000))]));
    }
    if fast_nvfp4_k128 {
        // Each `wsub ∈ 0..3` owns 32 contiguous NVFP4 elements (16 B codes + 2 B scales):
        // `wsub 0,1` fill atom 0 (`+0`), `wsub 2,3` fill atom 1 (`+tile_n*128`) with swapped
        // 32-byte half-order so all 4 `st.shared.v4.b32` stores are strictly 0-bank-conflict.
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_watom1", [vreg_op("%r_wsub"), imm(2)]));
        body.emit(Line::scalar(Alu::SelpU32, "%r_watom_off", [imm((tile_n * atom_bytes) as u64), imm(0), vreg_op("%p_watom1")]));
        body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_wsub"), imm(1)]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_wcol0", [vreg_op("%r_tmp"), imm(6)])); // 0 or 64
        body.emit(Line::scalar(Alu::SelpU32, "%r_tmp", [imm(32), imm(0), vreg_op("%p_watom1")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_wcol0", [vreg_op("%r_wcol0"), vreg_op("%r_tmp")])); // 0,64,32,96
        body.emit(Line::scalar(Alu::XorB32, "%r_wcol1", [vreg_op("%r_wcol0"), imm(32)]));      // 32,96,0,64
    } else if async_packed_ring_k64 {
        // Single 128 B atom (`B128` swizzle): `wsub 0,1` write `0/32` and `64/96` with 0 bank conflicts.
        body.emit(Line::scalar(Alu::ShlB32, "%r_wcol0", [vreg_op("%r_wsub"), imm(6)])); // 0 or 64
        body.emit(Line::scalar(Alu::XorB32, "%r_wcol1", [vreg_op("%r_wcol0"), imm(32)])); // 32 or 96
    }
    body.emit(Line::scalar(Alu::MovU32, "%r_stage", [imm(0)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_par", [imm(0)]));
    emit_role_tile_enter(
        &mut body, "W", "L_REJOIN", req.groups, tile_m, out_tile_n, true, true, false, bg, parted, false, false, 1,
    );

    let elems_per_sub = atom_elems / 4; // 16 for B128, 8 for B64
    let chunks_per_sub = elems_per_sub / 8; // 2 for B128, 1 for B64
    let halves = if is_gated { 2u32 } else { 1u32 };
    let passes_per_half = row_passes / halves;
    let w_batch = if is_nvfp4 { passes_per_half.min(4) } else { passes_per_half.min(2) };
    let default_sc = if is_nvfp4 { 0u32 } else { 127u32 };
    let col_byte_shift = (chunks_per_sub * 16).trailing_zeros();

    let emit_wo_arrive_and_step_stage = |body: &mut Vec<String>, stages: u32| {
        body.emit(Line::instruction(Typed::ProxyFence { cluster: false }));
        body.emit(Line::scalar(Alu::AddU32, "%r_bar", [vreg_op("%r_full_bars"), vreg_op("%r_boff")]));
        body.emit(Line::instruction(Typed::MbarArrive { scope: ins::Scope::Cta, relaxed: false, addr: ins::Addr::from("%r_bar"), expect_tx: None }));
        emit_stage_advance_parity(body, stages, "%r_stage", "%r_par");
    };
    let async_packed_ring_k128 = layout.packed_stages >= 2
        && is_nvfp4
        && tile_n == 128
        && tile_k == 128
        && req.k.is_multiple_of(64)
        && row_passes == 2;
    // Shared NVFP4 hardware-decode helper: converts 1 packed 32-bit word (8 E2M1 codes) into
    // `%b_out0..%b_out3` (BF16x2 via `%b_ps`, or F16x2 via `sc_reg`).
    let emit_nvfp4_decode_word = |body: &mut Vec<String>, code_reg: &str, sc_reg: &str| {
        body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%b8_0".into(), "%b8_1".into(), "%b8_2".into(), "%b8_3".into()], src: code_reg.into() }));
        for j in 0..4u32 {
            let out_reg = format!("%b_out{j}");
            if is_bf16 {
                emit_nvfp4_hw_bf16x2_pair(body, &format!("%b8_{j}"), "%b_ps", &out_reg);
            } else {
                body.emit(Line::scalar(Alu::CvtF16x2E2m1x2, "%b_h", [vreg_op(&format!("%b8_{j}"))]));
                body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%h0".into(), "%h1".into()], src: "%b_h".into() }));
                body.emit(Line::scalar(Alu::CvtF32F16, "%f_w0", [vreg_op("%h0")]));
                body.emit(Line::scalar(Alu::CvtF32F16, "%f_w1", [vreg_op("%h1")]));
                body.emit(Line::scalar(Alu::MulF32, "%f_w0", [vreg_op("%f_w0"), vreg_op(sc_reg)]));
                body.emit(Line::scalar(Alu::MulF32, "%f_w1", [vreg_op("%f_w1"), vreg_op(sc_reg)]));
                body.emit(Line::scalar(Alu::CvtF16x2F32, &out_reg, [vreg_op("%f_w1"), vreg_op("%f_w0")]));
            }
        }
    };
    // Shared 32-element dual-scale NVFP4 decoder storing 2 swizzled 16 B halves (`wst0`/`wst1` + `^16`).
    let emit_nvfp4_decode_32 = |body: &mut Vec<String>,
                                wb_reg: &str,
                                codes: [&str; 4],
                                wst0: &str,
                                wst1: &str,
                                swap_on_atom1: bool| {
        body.emit(Line::scalar(Alu::CvtU16U32, "%uh0", [vreg_op(wb_reg)]));
        body.emit(Line::scalar(Alu::MovB16, "%h0", [vreg_op("%uh0")]));
        body.emit(Line::scalar(Alu::CvtF16x2E4m3x2, "%b_qf", [vreg_op("%h0")]));
        body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%h0".into(), "%h1".into()], src: "%b_qf".into() }));
        let halves = if swap_on_atom1 {
            body.emit(Line::scalar(Alu::CvtF32F16, "%f_w0", [vreg_op("%h0")]));
            body.emit(Line::scalar(Alu::CvtF32F16, "%f_w1", [vreg_op("%h1")]));
            body.emit(Line::scalar(Alu::SelpF32, "%f_sc", [vreg_op("%f_w1"), vreg_op("%f_w0"), vreg_op("%p_watom1")]));
            body.emit(Line::scalar(Alu::SelpF32, "%f_sc1", [vreg_op("%f_w0"), vreg_op("%f_w1"), vreg_op("%p_watom1")]));
            body.emit(Line::scalar(Alu::SelpB32, "%b_wc0", [vreg_op(codes[2]), vreg_op(codes[0]), vreg_op("%p_watom1")]));
            body.emit(Line::scalar(Alu::SelpB32, "%b_wc1", [vreg_op(codes[3]), vreg_op(codes[1]), vreg_op("%p_watom1")]));
            body.emit(Line::scalar(Alu::SelpB32, "%b_wc2", [vreg_op(codes[0]), vreg_op(codes[2]), vreg_op("%p_watom1")]));
            body.emit(Line::scalar(Alu::SelpB32, "%b_wc3", [vreg_op(codes[1]), vreg_op(codes[3]), vreg_op("%p_watom1")]));
            [
                ("%f_sc", wst0, "%b_wc0", "%b_wc1"),
                ("%f_sc1", wst1, "%b_wc2", "%b_wc3"),
            ]
        } else {
            body.emit(Line::scalar(Alu::CvtF32F16, "%f_sc", [vreg_op("%h0")]));
            body.emit(Line::scalar(Alu::CvtF32F16, "%f_sc1", [vreg_op("%h1")]));
            [
                ("%f_sc", wst0, codes[0], codes[1]),
                ("%f_sc1", wst1, codes[2], codes[3]),
            ]
        };
        for (sc_reg, wst_reg, w_lo, w_hi) in halves {
            if is_bf16 {
                body.emit(Line::scalar(Alu::MulF32, "%f_w0", [vreg_op(sc_reg), ins::Operand::Imm(ins::Imm::F32(0x77800000))]));
                body.emit(Line::scalar(Alu::CvtBf16x2F32, "%b_ps", [vreg_op("%f_w0"), vreg_op("%f_w0")]));
            }
            body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_x_r0"), vreg_op(wst_reg)]));
            for (ch, code_reg) in [(0u32, w_lo), (1u32, w_hi)] {
                emit_nvfp4_decode_word(body, code_reg, sc_reg);
                if ch == 1 {
                    body.emit(Line::scalar(Alu::XorB32, "%r_dst", [vreg_op("%r_dst"), imm(16)]));
                }
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B32, src: vec![vreg_op("%b_out0"), vreg_op("%b_out1"), vreg_op("%b_out2"), vreg_op("%b_out3")], addr: ins::Addr::from("%r_dst") }));
            }
        }
    };
    // Shared row-pointer & swizzled-SMEM-offset hoist for 1-pass K=64 and 2-pass K=128 NVFP4 paths.
    let emit_hoist_nvfp4_k128 = |body: &mut Vec<String>| {
        for pass in 0..2u32 {
            let lrow_off = pass * rows_per_pass;
            let use_part1 = is_gated && parted && pass == 1;
            let w_base = if use_part1 { "%rd_wg1" } else { "%rd_wg" };
            let sf_base = if use_part1 { "%rd_sfb1" } else { "%rd_sfb" };
            if lrow_off == 0 {
                body.emit(Line::scalar(Alu::MovU32, "%r_lr", [vreg_op("%r_wr0")]));
            } else {
                body.emit(Line::scalar(Alu::AddU32, "%r_lr", [vreg_op("%r_wr0"), imm(lrow_off as u64)]));
            }
            if is_gated {
                if pass == 0 {
                    body.emit(Line::scalar(Alu::AddU32, "%r_wrow", [vreg_op("%r_bcol"), vreg_op("%r_lr")]));
                    body.emit(Line::scalar(Alu::SetpLtU32, &format!("%p_wr_in{pass}"), [vreg_op("%r_wrow"), vreg_op("%r_ldo")]));
                } else {
                    let rel = tile_n / 2;
                    body.emit(Line::scalar(Alu::SubU32, "%r_tmp", [vreg_op("%r_lr"), imm(rel as u64)]));
                    body.emit(Line::scalar(Alu::AddU32, "%r_tmp", [vreg_op("%r_bcol"), vreg_op("%r_tmp")]));
                    body.emit(Line::scalar(Alu::SetpLtU32, &format!("%p_wr_in{pass}"), [vreg_op("%r_tmp"), vreg_op("%r_ldo")]));
                    if parted {
                        body.emit(Line::scalar(Alu::MovU32, "%r_wrow", [vreg_op("%r_tmp")]));
                    } else {
                        body.emit(Line::scalar(Alu::AddU32, "%r_wrow", [vreg_op("%r_tmp"), vreg_op("%r_ldo")]));
                    }
                }
            } else {
                body.emit(Line::scalar(Alu::AddU32, "%r_wrow", [vreg_op("%r_bcol"), vreg_op("%r_lr")]));
                body.emit(Line::scalar(Alu::SetpLtU32, &format!("%p_wr_in{pass}"), [vreg_op("%r_wrow"), vreg_op("%r_N")]));
            }
            body.emit(Line::scalar(Alu::SelpU32, "%r_wrow", [vreg_op("%r_wrow"), imm(0), vreg_op(&format!("%p_wr_in{pass}"))]));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op("%r_wrow"), vreg_op("%r_wkbytes")]));
            body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_wsub"), imm(4)]));
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ep_ptr", [vreg_op("%r_tmp")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), vreg_op("%rd_ep_ptr")]));
            body.emit(Line::scalar(Alu::AddU64, &format!("%rd_wptr{pass}"), [vreg_op(&w_base), vreg_op("%rd_ep_off")]));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op("%r_wrow"), vreg_op("%r_kblks")]));
            body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_wsub"), imm(1)]));
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ep_ptr", [vreg_op("%r_tmp")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), vreg_op("%rd_ep_ptr")]));
            body.emit(Line::scalar(Alu::AddU64, &format!("%rd_sfptr{pass}"), [vreg_op(&sf_base), vreg_op("%rd_ep_off")]));
            let wst0 = format!("%r_wst{}", pass * 2);
            let wst1 = format!("%r_wst{}", pass * 2 + 1);
            body.emit(Line::scalar(Alu::MadLoU32, &wst0, [vreg_op("%r_lr"), imm(atom_bytes as u64), vreg_op("%r_wcol0")]));
            emit_tma_swizzle(body, &wst0, "%r_tmp", layout.swizzle);
            body.emit(Line::scalar(Alu::MadLoU32, &wst1, [vreg_op("%r_lr"), imm(atom_bytes as u64), vreg_op("%r_wcol1")]));
            emit_tma_swizzle(body, &wst1, "%r_tmp", layout.swizzle);
        }
    };
    if async_packed_ring_k64 || async_packed_ring_k128 {
        // Unified asynchronous multi-stage `cp.async` packed-W + scale SMEM ring (8 W-warps,
        // `passes = 1` for K=64 / `2` for K=128, 0 live prefetch regs, 0 bank conflicts).
        let is_k64 = async_packed_ring_k64;
        let passes = if is_k64 { 1u32 } else { 2u32 };
        let p_stages = layout.packed_stages;
        let p_slot_bytes = layout.packed_slot_bytes;
        let pass_c_bytes = w_warps * 32 * 16; // 4096
        let pass_s_bytes = tile_n / passes * (tile_k / 16); // 512
        let k_shift = tile_k.trailing_zeros();
        let w_step_bytes = tile_k / 2;
        let sf_step_bytes = tile_k / 16;
        let scale_off = passes * pass_c_bytes;
        if is_k64 {
            if is_gated {
                let half = tile_n / 2;
                body.emit(Line::scalar(Alu::SetpGeU32, "%p_watom1", [vreg_op("%r_wr0"), imm(half as u64)]));
                body.emit(Line::scalar(Alu::SubU32, "%r_tmp", [vreg_op("%r_wr0"), imm(half as u64)]));
                body.emit(Line::scalar(Alu::SelpU32, "%r_lr", [vreg_op("%r_tmp"), vreg_op("%r_wr0"), vreg_op("%p_watom1")]));
                body.emit(Line::scalar(Alu::AddU32, "%r_tmp", [vreg_op("%r_bcol"), vreg_op("%r_lr")]));
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_wr_in0", [vreg_op("%r_tmp"), vreg_op("%r_ldo")]));
                if parted {
                    body.emit(Line::scalar(Alu::MovU32, "%r_wrow", [vreg_op("%r_tmp")]));
                    body.emit(Line::scalar(Alu::SelpB64, "%rd_wbase0", [vreg_op("%rd_wg1"), vreg_op("%rd_wg"), vreg_op("%p_watom1")]));
                    body.emit(Line::scalar(Alu::SelpB64, "%rd_sfbase0", [vreg_op("%rd_sfb1"), vreg_op("%rd_sfb"), vreg_op("%p_watom1")]));
                } else {
                    body.emit(Line::scalar(Alu::AddU32, "%r_lr", [vreg_op("%r_tmp"), vreg_op("%r_ldo")]));
                    body.emit(Line::scalar(Alu::SelpU32, "%r_wrow", [vreg_op("%r_lr"), vreg_op("%r_tmp"), vreg_op("%p_watom1")]));
                    body.emit(Line::scalar(Alu::MovB64, "%rd_wbase0", [vreg_op("%rd_wg")]));
                    body.emit(Line::scalar(Alu::MovB64, "%rd_sfbase0", [vreg_op("%rd_sfb")]));
                }
            } else {
                body.emit(Line::scalar(Alu::AddU32, "%r_wrow", [vreg_op("%r_bcol"), vreg_op("%r_wr0")]));
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_wr_in0", [vreg_op("%r_wrow"), vreg_op("%r_N")]));
                body.emit(Line::scalar(Alu::MovB64, "%rd_wbase0", [vreg_op("%rd_wg")]));
                body.emit(Line::scalar(Alu::MovB64, "%rd_sfbase0", [vreg_op("%rd_sfb")]));
            }
            body.emit(Line::scalar(Alu::SelpU32, "%r_wrow", [vreg_op("%r_wrow"), imm(0), vreg_op("%p_wr_in0")]));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op("%r_wrow"), vreg_op("%r_wkbytes")]));
            body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_wsub"), imm(4)]));
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ep_ptr", [vreg_op("%r_tmp")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), vreg_op("%rd_ep_ptr")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_wptr0", [vreg_op("%rd_wbase0"), vreg_op("%rd_ep_off")]));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op("%r_wrow"), vreg_op("%r_kblks")]));
            body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_wsub"), imm(1)]));
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ep_ptr", [vreg_op("%r_tmp")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), vreg_op("%rd_ep_ptr")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_sfptr0", [vreg_op("%rd_sfbase0"), vreg_op("%rd_ep_off")]));
            body.emit(Line::scalar(Alu::MadLoU32, "%r_wst0", [vreg_op("%r_wr0"), imm(atom_bytes as u64), vreg_op("%r_wcol0")]));
            emit_tma_swizzle(&mut body, "%r_wst0", "%r_tmp", layout.swizzle);
            body.emit(Line::scalar(Alu::MadLoU32, "%r_wst1", [vreg_op("%r_wr0"), imm(atom_bytes as u64), vreg_op("%r_wcol1")]));
            emit_tma_swizzle(&mut body, "%r_wst1", "%r_tmp", layout.swizzle);
            body.emit(Line::scalar(Alu::SetpEqU32, "%p_wsc_even", [vreg_op("%r_wsub"), imm(0)]));
        } else {
            emit_hoist_nvfp4_k128(&mut body);
            body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_wsub"), imm(1)]));
            body.emit(Line::scalar(Alu::SetpEqU32, "%p_wsc_even", [vreg_op("%r_tmp"), imm(0)]));
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_pbase", [vreg_op("%r_smem"), imm(layout.packed_off as u64)]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_pc_toff", [vreg_op("%r_wtid"), imm(4)]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_ps_toff", [vreg_op("%r_wr0"), imm(sf_step_bytes.trailing_zeros() as u64)]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_wsub"), imm(1)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_ps_toff", [vreg_op("%r_ps_toff"), vreg_op("%r_tmp")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_ps_toff", [vreg_op("%r_ps_toff"), imm(scale_off as u64)]));

        let emit_async_issue_and_advance = |body: &mut Vec<String>, skip_lbl: &str| {
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_v", [vreg_op("%r_pk"), vreg_op("%r_kt")]));
            body.emit(Line::guarded("%p_v", true, Typed::Bra { target: skip_lbl.to_string() }));
            body.emit(Line::scalar(Alu::MadLoU32, "%r_pslot_base", [vreg_op("%r_pslot_w"), imm(p_slot_bytes as u64), vreg_op("%r_pbase")]));
            body.emit(Line::scalar(Alu::ShlB32, "%r_kbase", [vreg_op("%r_pk"), imm(k_shift as u64)]));
            body.emit(Line::scalar(Alu::MadLoU32, "%r_kcol", [vreg_op("%r_wsub"), imm(32), vreg_op("%r_kbase")]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_k_in", [vreg_op("%r_kcol"), vreg_op("%r_K")]));
            for pass in 0..passes {
                let (w_base, sf_base) = if is_k64 {
                    ("%rd_wbase0", "%rd_sfbase0")
                } else if is_gated && parted && pass == 1 {
                    ("%rd_wg1", "%rd_sfb1")
                } else {
                    ("%rd_wg", "%rd_sfb")
                };
                body.emit(Line::scalar(Alu::AndPred, "%p_r_in", [vreg_op(&format!("%p_wr_in{pass}")), vreg_op("%p_k_in")]));
                body.emit(Line::scalar(Alu::SelpB64, "%rd_ep_ptr", [vreg_op(&format!("%rd_wptr{pass}")), vreg_op(&w_base), vreg_op("%p_r_in")]));
                body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_pslot_base"), vreg_op("%r_pc_toff")]));
                if pass > 0 {
                    body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_dst"), imm((pass * pass_c_bytes) as u64)]));
                }
                body.emit(Line::scalar(Alu::SelpU32, "%r_zbytes", [imm(16), imm(0), vreg_op("%p_r_in")]));
                cute::emit_cp_async(body, CopyAtom::CpAsync { bytes: 16, cache_global: true }, "%r_dst", "%rd_ep_ptr", Some("%r_zbytes"));
                body.emit(Line::scalar(Alu::AddU64, &format!("%rd_wptr{pass}"), [vreg_op(&format!("%rd_wptr{pass}")), imm(w_step_bytes as u64)]));
                body.emit(Line::scalar(Alu::SelpB64, "%rd_ep_ptr", [vreg_op(&format!("%rd_sfptr{pass}")), vreg_op(&sf_base), vreg_op("%p_r_in")]));
                body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_pslot_base"), vreg_op("%r_ps_toff")]));
                if pass > 0 {
                    body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_dst"), imm((pass * pass_s_bytes) as u64)]));
                }
                body.emit(Line::scalar(Alu::SelpU32, "%r_zbytes", [imm(4), imm(0), vreg_op("%p_r_in")]));
                body.push("@%p_wsc_even cp.async.ca.shared.global [%r_dst], [%rd_ep_ptr], 4, %r_zbytes;".into());
                body.emit(Line::scalar(Alu::AddU64, &format!("%rd_sfptr{pass}"), [vreg_op(&format!("%rd_sfptr{pass}")), imm(sf_step_bytes as u64)]));
            }
            body.emit(Line::scalar(Alu::AddU32, "%r_pslot_w", [vreg_op("%r_pslot_w"), imm(1)]));
            body.emit(Line::scalar(Alu::SetpEqU32, "%p_wrap", [vreg_op("%r_pslot_w"), imm(p_stages as u64)]));
            body.emit(Line::guarded("%p_wrap", false, Typed::Scalar { op: Alu::MovU32, dst: "%r_pslot_w".into(), srcs: vec![imm(0)] }));
            body.emit(Line::scalar(Alu::AddU32, "%r_pk", [vreg_op("%r_pk"), imm(1)]));
            body.emit(Line::Label(skip_lbl.to_string()));
            cute::emit_cp_async_commit(body);
        };

        body.emit(Line::scalar(Alu::MovU32, "%r_pk", [imm(0)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_pslot_w", [imm(0)]));
        for pre in 0..(p_stages - 1) {
            emit_async_issue_and_advance(&mut body, &format!("L_WP_SKIP_{pre}"));
        }
        body.emit(Line::scalar(Alu::MovU32, "%r_kidx", [imm(0)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_pslot_r", [imm(0)]));
        body.emit(Line::Label("L_W_K".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_kdone", [vreg_op("%r_kidx"), vreg_op("%r_kt")]));
        body.emit(Line::guarded("%p_kdone", false, Typed::Bra { target: "L_W_K_END".into() }));
        emit_async_issue_and_advance(&mut body, "L_W_ISS_SKIP");
        cute::emit_cp_async_wait(&mut body, p_stages - 1);
        body.emit(Line::instruction(Typed::BarWarpSync { mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));

        emit_wo_stage_wait_empty(&mut body, "W", stage_stride);
        if layout.w_off == 0 {
            if is_k64 {
                body.emit(Line::scalar(Alu::MovU32, "%r_x_r0", [vreg_op("%r_sbase")]));
            } else {
                body.emit(Line::scalar(Alu::AddU32, "%r_x_r0", [vreg_op("%r_sbase"), vreg_op("%r_watom_off")]));
            }
        } else {
            body.emit(Line::scalar(Alu::AddU32, "%r_x_r0", [vreg_op("%r_sbase"), imm(layout.w_off as u64)]));
            if !is_k64 {
                body.emit(Line::scalar(Alu::AddU32, "%r_x_r0", [vreg_op("%r_x_r0"), vreg_op("%r_watom_off")]));
            }
        }
        body.emit(Line::scalar(Alu::MadLoU32, "%r_pslot_base", [vreg_op("%r_pslot_r"), imm(p_slot_bytes as u64), vreg_op("%r_pbase")]));
        for pass in 0..passes {
            body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_pslot_base"), vreg_op("%r_ps_toff")]));
            if pass > 0 {
                body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_dst"), imm((pass * pass_s_bytes) as u64)]));
            }
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U16, dst: vec!["%r_wb0".into()], addr: ins::Addr::from("%r_dst") }));
            body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_pslot_base"), vreg_op("%r_pc_toff")]));
            if pass > 0 {
                body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_dst"), imm((pass * pass_c_bytes) as u64)]));
            }
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::B32, dst: vec!["%b_xl0".into(), "%b_xl1".into(), "%b_xl2".into(), "%b_xl3".into()], addr: ins::Addr::from("%r_dst") }));
            let wst0 = format!("%r_wst{}", pass * 2);
            let wst1 = format!("%r_wst{}", pass * 2 + 1);
            emit_nvfp4_decode_32(
                &mut body,
                "%r_wb0",
                ["%b_xl0", "%b_xl1", "%b_xl2", "%b_xl3"],
                &wst0,
                &wst1,
                !is_k64,
            );
        }
        body.emit(Line::instruction(Typed::BarWarpSync { mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
        emit_wo_arrive_and_step_stage(&mut body, stages);
        body.emit(Line::scalar(Alu::AddU32, "%r_pslot_r", [vreg_op("%r_pslot_r"), imm(1)]));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_wrap", [vreg_op("%r_pslot_r"), imm(p_stages as u64)]));
        body.emit(Line::guarded("%p_wrap", false, Typed::Scalar { op: Alu::MovU32, dst: "%r_pslot_r".into(), srcs: vec![imm(0)] }));
        body.emit(Line::scalar(Alu::AddU32, "%r_kidx", [vreg_op("%r_kidx"), imm(1)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_W_K".into() }));
        body.emit(Line::Label("L_W_K_END".into()));
        cute::emit_cp_async_wait(&mut body, 0);
        body.emit(Line::instruction(Typed::BarWarpSync { mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
    } else if fast_nvfp4_k128 {
        // Cross-K-step double-buffered 128-bit W loader + hoisted dual-scale hardware NVFP4 K=128 decoder.
        emit_hoist_nvfp4_k128(&mut body);
        let emit_load_slot = |body: &mut Vec<String>, slot: u32, kbase_reg: &str| {
            let reg_off = slot * 2;
            let xl_off = slot * 8;
            body.emit(Line::scalar(Alu::MadLoU32, "%r_kcol", [vreg_op("%r_wsub"), imm(32), vreg_op(kbase_reg)]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_k_in", [vreg_op("%r_kcol"), vreg_op("%r_K")]));
            let wb_reg = format!("%r_wb{reg_off}");
            let (c0, c1, c2, c3) = (
                format!("%b_xl{xl_off}"),
                format!("%b_xl{}", xl_off + 1),
                format!("%b_xl{}", xl_off + 2),
                format!("%b_xl{}", xl_off + 3),
            );
            body.emit(Line::scalar(Alu::AndPred, "%p_r_in", [vreg_op(&format!("%p_wr_in{slot}")), vreg_op("%p_k_in")]));
            body.emit(Line::scalar(Alu::MovU32, &wb_reg, [imm(0)]));
            body.emit(Line::guarded("%p_r_in", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::U16, dst: vec![wb_reg.to_string().into()], addr: ins::Addr::from(format!("%rd_sfptr{slot}").as_str()) }));
            body.emit(Line::scalar(Alu::MovB32, &c0, [imm(0)]));
            body.emit(Line::scalar(Alu::MovB32, &c1, [imm(0)]));
            body.emit(Line::scalar(Alu::MovB32, &c2, [imm(0)]));
            body.emit(Line::scalar(Alu::MovB32, &c3, [imm(0)]));
            body.emit(Line::guarded("%p_r_in", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::B32, dst: vec![c0.to_string().into(), c1.to_string().into(), c2.to_string().into(), c3.to_string().into()], addr: ins::Addr::from(format!("%rd_wptr{slot}").as_str()) }));
            body.emit(Line::scalar(Alu::AddU64, &format!("%rd_sfptr{slot}"), [vreg_op(&format!("%rd_sfptr{slot}")), imm(8)]));
            body.emit(Line::scalar(Alu::AddU64, &format!("%rd_wptr{slot}"), [vreg_op(&format!("%rd_wptr{slot}")), imm(64)]));
        };
        let emit_decode_slot = |body: &mut Vec<String>, slot: u32| {
            let wb_reg = format!("%r_wb{}", slot * 2);
            let xl_off = slot * 8;
            let (c0, c1, c2, c3) = (
                format!("%b_xl{xl_off}"),
                format!("%b_xl{}", xl_off + 1),
                format!("%b_xl{}", xl_off + 2),
                format!("%b_xl{}", xl_off + 3),
            );
            let wst0 = format!("%r_wst{}", slot * 2);
            let wst1 = format!("%r_wst{}", slot * 2 + 1);
            emit_nvfp4_decode_32(
                body,
                &wb_reg,
                [c0.as_str(), c1.as_str(), c2.as_str(), c3.as_str()],
                &wst0,
                &wst1,
                true,
            );
        };

        body.emit(Line::scalar(Alu::MovU32, "%r_kidx", [imm(0)]));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_kdone", [vreg_op("%r_kidx"), vreg_op("%r_kt")]));
        body.emit(Line::guarded("%p_kdone", false, Typed::Bra { target: "L_W_K_END".into() }));
        body.emit(Line::scalar(Alu::MovU32, "%r_kbase", [imm(0)]));
        emit_load_slot(&mut body, 0, "%r_kbase");

        body.emit(Line::Label("L_W_K".into()));
        emit_load_slot(&mut body, 1, "%r_kbase");
        emit_wo_stage_wait_empty(&mut body, "W", stage_stride);
        if layout.w_off == 0 {
            body.emit(Line::scalar(Alu::AddU32, "%r_x_r0", [vreg_op("%r_sbase"), vreg_op("%r_watom_off")]));
        } else {
            body.emit(Line::scalar(Alu::AddU32, "%r_x_r0", [vreg_op("%r_sbase"), imm(layout.w_off as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_x_r0", [vreg_op("%r_x_r0"), vreg_op("%r_watom_off")]));
        }
        emit_decode_slot(&mut body, 0);
        body.emit(Line::scalar(Alu::AddU32, "%r_tmp", [vreg_op("%r_kidx"), imm(1)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_v", [vreg_op("%r_tmp"), vreg_op("%r_kt")]));
        body.emit(Line::guarded("%p_v", true, Typed::Bra { target: "L_W_NO_PREF".into() }));
        body.emit(Line::scalar(Alu::AddU32, "%r_kbase_next", [vreg_op("%r_kbase"), imm(tile_k as u64)]));
        emit_load_slot(&mut body, 0, "%r_kbase_next");
        body.emit(Line::Label("L_W_NO_PREF".into()));
        emit_decode_slot(&mut body, 1);

        emit_wo_arrive_and_step_stage(&mut body, stages);
        body.emit(Line::scalar(Alu::AddU32, "%r_kidx", [vreg_op("%r_kidx"), imm(1)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_kbase", [vreg_op("%r_kbase"), imm(tile_k as u64)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_kdone", [vreg_op("%r_kidx"), vreg_op("%r_kt")]));
        body.emit(Line::guarded("%p_kdone", false, Typed::Bra { target: "L_W_K".into() }));
        body.emit(Line::Label("L_W_K_END".into()));
    } else {
        body.emit(Line::scalar(Alu::MovU32, "%r_kidx", [imm(0)]));
        body.emit(Line::Label("L_W_K".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_kdone", [vreg_op("%r_kidx"), vreg_op("%r_kt")]));
        body.emit(Line::guarded("%p_kdone", false, Typed::Bra { target: "L_W_K_END".into() }));
        emit_wo_stage_wait_empty(&mut body, "W", stage_stride);
        body.emit(Line::scalar(Alu::MulLoU32, "%r_kbase", [vreg_op("%r_kidx"), imm(tile_k as u64)]));

        // Runtime atom loop (`%r_x_chk` = atom index, `%r_x_r0` = atom SMEM base) keeps code compact
        // and register count <= 96 (`0 B` spill at `minnctapersm = 2`, 320 threads = 8 W-warps/SM).
        body.emit(Line::scalar(Alu::MovU32, "%r_x_chk", [imm(0)]));
        body.push(if layout.w_off == 0 {
            "mov.u32 %r_x_r0, %r_sbase;".into()
        } else {
            format!("add.u32 %r_x_r0, %r_sbase, {};", layout.w_off)
        });
        body.emit(Line::Label("L_W_ATOM".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_v", [vreg_op("%r_x_chk"), imm(num_atoms as u64)]));
        body.emit(Line::guarded("%p_v", false, Typed::Bra { target: "L_W_ATOM_END".into() }));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_tmp", [vreg_op("%r_x_chk"), imm(atom_elems as u64), vreg_op("%r_kbase")]));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_kcol", [vreg_op("%r_wsub"), imm(elems_per_sub as u64), vreg_op("%r_tmp")]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_k_in", [vreg_op("%r_kcol"), vreg_op("%r_K")]));
        if is_nvfp4 {
            body.emit(Line::scalar(Alu::ShrU32, "%r_kbyte", [vreg_op("%r_kcol"), imm(1)]));
        } else {
            body.emit(Line::scalar(Alu::MovU32, "%r_kbyte", [vreg_op("%r_kcol")]));
        }
        body.emit(Line::scalar(Alu::ShrU32, "%r_kblk", [vreg_op("%r_kcol"), imm(block_shift as u64)]));

        for half in 0..halves {
            let base_lrow = half * (tile_n / 2);
            let use_part1 = is_gated && parted && half == 1;
            let w_base = if use_part1 { "%rd_wg1" } else { "%rd_wg" };
            let sf_base = if use_part1 { "%rd_sfb1" } else { "%rd_sfb" };
            let mut p = 0u32;
            while p < passes_per_half {
                let cur_batch = (passes_per_half - p).min(w_batch);
                // Phase 1: issue `cur_batch` independent scale + code global loads in flight simultaneously
                // (reusing Role 1's `%b_xl0..7` and `%r_xdst0..3` so CTA peak registers do not grow).
                for b in 0..cur_batch {
                    let lrow_off = base_lrow + (p + b) * rows_per_pass;
                    let lr_reg = format!("%r_xdst{b}");
                    if lrow_off == 0 {
                        body.emit(Line::scalar(Alu::MovU32, &lr_reg, [vreg_op("%r_wr0")]));
                    } else {
                        body.emit(Line::scalar(Alu::AddU32, &lr_reg, [vreg_op("%r_wr0"), imm(lrow_off as u64)]));
                    }
                    if is_gated {
                        if half == 0 {
                            body.emit(Line::scalar(Alu::AddU32, "%r_wrow", [vreg_op("%r_bcol"), vreg_op(&lr_reg)]));
                            body.emit(Line::scalar(Alu::SetpLtU32, "%p_r_in", [vreg_op("%r_wrow"), vreg_op("%r_ldo")]));
                        } else {
                            let rel = tile_n / 2;
                            body.emit(Line::scalar(Alu::SubU32, "%r_tmp", [vreg_op(&lr_reg), imm(rel as u64)]));
                            body.emit(Line::scalar(Alu::AddU32, "%r_tmp", [vreg_op("%r_bcol"), vreg_op("%r_tmp")]));
                            body.emit(Line::scalar(Alu::SetpLtU32, "%p_r_in", [vreg_op("%r_tmp"), vreg_op("%r_ldo")]));
                            if parted {
                                body.emit(Line::scalar(Alu::MovU32, "%r_wrow", [vreg_op("%r_tmp")]));
                            } else {
                                body.emit(Line::scalar(Alu::AddU32, "%r_wrow", [vreg_op("%r_tmp"), vreg_op("%r_ldo")]));
                            }
                        }
                    } else {
                        body.emit(Line::scalar(Alu::AddU32, "%r_wrow", [vreg_op("%r_bcol"), vreg_op(&lr_reg)]));
                        body.emit(Line::scalar(Alu::SetpLtU32, "%p_r_in", [vreg_op("%r_wrow"), vreg_op("%r_N")]));
                    }
                    body.emit(Line::scalar(Alu::AndPred, "%p_r_in", [vreg_op("%p_r_in"), vreg_op("%p_k_in")]));
                    body.emit(Line::scalar(Alu::SelpU32, "%r_wrow", [vreg_op("%r_wrow"), imm(0), vreg_op("%p_r_in")]));

                    // Scale byte load into `%r_wb{b}`.
                    let wb_reg = format!("%r_wb{b}");
                    body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op("%r_wrow"), vreg_op("%r_kblks")]));
                    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ep_ptr", [vreg_op("%r_kblk")]));
                    body.emit(Line::scalar(Alu::AddU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), vreg_op("%rd_ep_ptr")]));
                    body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op(&sf_base), vreg_op("%rd_ep_off")]));
                    body.emit(Line::scalar(Alu::MovU32, &wb_reg, [imm(default_sc as u64)]));
                    body.emit(Line::guarded("%p_r_in", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::U8, dst: vec![wb_reg.to_string().into()], addr: ins::Addr::from("%rd_ep_ptr") }));

                    // Packed code load into `%b_xl*`.
                    body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op("%r_wrow"), vreg_op("%r_wkbytes")]));
                    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ep_ptr", [vreg_op("%r_kbyte")]));
                    body.emit(Line::scalar(Alu::AddU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), vreg_op("%rd_ep_ptr")]));
                    body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op(&w_base), vreg_op("%rd_ep_off")]));
                    if is_nvfp4 {
                        if chunks_per_sub == 2 {
                            let (c0, c1) = (format!("%b_xl{}", b * 2), format!("%b_xl{}", b * 2 + 1));
                            body.emit(Line::scalar(Alu::MovB32, &c0, [imm(0)]));
                            body.emit(Line::scalar(Alu::MovB32, &c1, [imm(0)]));
                            body.emit(Line::guarded("%p_r_in", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::B32, dst: vec![c0.to_string().into(), c1.to_string().into()], addr: ins::Addr::from("%rd_ep_ptr") }));
                        } else {
                            let c0 = format!("%b_xl{b}");
                            body.emit(Line::scalar(Alu::MovB32, &c0, [imm(0)]));
                            body.emit(Line::guarded("%p_r_in", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::B32, dst: vec![c0.to_string().into()], addr: ins::Addr::from("%rd_ep_ptr") }));
                        }
                    } else if chunks_per_sub == 2 {
                        let base = b * 4;
                        let (c0, c1, c2, c3) = (
                            format!("%b_xl{base}"),
                            format!("%b_xl{}", base + 1),
                            format!("%b_xl{}", base + 2),
                            format!("%b_xl{}", base + 3),
                        );
                        body.emit(Line::scalar(Alu::MovB32, &c0, [imm(0)]));
                        body.emit(Line::scalar(Alu::MovB32, &c1, [imm(0)]));
                        body.emit(Line::scalar(Alu::MovB32, &c2, [imm(0)]));
                        body.emit(Line::scalar(Alu::MovB32, &c3, [imm(0)]));
                        body.emit(Line::guarded("%p_r_in", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::B32, dst: vec![c0.to_string().into(), c1.to_string().into(), c2.to_string().into(), c3.to_string().into()], addr: ins::Addr::from("%rd_ep_ptr") }));
                    } else {
                        let base = b * 2;
                        let (c0, c1) = (format!("%b_xl{base}"), format!("%b_xl{}", base + 1));
                        body.emit(Line::scalar(Alu::MovB32, &c0, [imm(0)]));
                        body.emit(Line::scalar(Alu::MovB32, &c1, [imm(0)]));
                        body.emit(Line::guarded("%p_r_in", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::B32, dst: vec![c0.to_string().into(), c1.to_string().into()], addr: ins::Addr::from("%rd_ep_ptr") }));
                    }
                }

                // Phase 2: hardware-decode each batched row and store 16B swizzled vectors into SMEM.
                for b in 0..cur_batch {
                    let lr_reg = format!("%r_xdst{b}");
                    let wb_reg = format!("%r_wb{b}");
                    let emit_store_chunk = |body: &mut Vec<String>, ch: u32| {
                        body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_wsub"), imm(col_byte_shift as u64)]));
                        if ch > 0 {
                            body.emit(Line::scalar(Alu::AddU32, "%r_tmp", [vreg_op("%r_tmp"), imm((ch * 16) as u64)]));
                        }
                        body.emit(Line::scalar(Alu::MadLoU32, "%r_dst", [vreg_op(&lr_reg), imm(atom_bytes as u64), vreg_op("%r_tmp")]));
                        emit_tma_swizzle(body, "%r_dst", "%r_tmp", layout.swizzle);
                        body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_x_r0"), vreg_op("%r_dst")]));
                        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B32, src: vec![vreg_op("%b_out0"), vreg_op("%b_out1"), vreg_op("%b_out2"), vreg_op("%b_out3")], addr: ins::Addr::from("%r_dst") }));
                    };
                    if is_nvfp4 {
                        body.emit(Line::scalar(Alu::CvtU16U32, "%uh0", [vreg_op(&wb_reg)]));
                        body.emit(Line::scalar(Alu::MovB16, "%h0", [vreg_op("%uh0")]));
                        body.emit(Line::scalar(Alu::CvtF16x2E4m3x2, "%b_qf", [vreg_op("%h0")]));
                        body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%h0".into(), "%h1".into()], src: "%b_qf".into() }));
                        body.emit(Line::scalar(Alu::CvtF32F16, "%f_sc", [vreg_op("%h0")]));
                        if is_bf16 {
                            body.emit(Line::scalar(Alu::MulF32, "%f_sc", [vreg_op("%f_sc"), ins::Operand::Imm(ins::Imm::F32(0x77800000))]));
                            body.emit(Line::scalar(Alu::CvtBf16x2F32, "%b_ps", [vreg_op("%f_sc"), vreg_op("%f_sc")]));
                        }
                        for ch in 0..chunks_per_sub {
                            let code_reg = if chunks_per_sub == 2 {
                                format!("%b_xl{}", b * 2 + ch)
                            } else {
                                format!("%b_xl{b}")
                            };
                            emit_nvfp4_decode_word(&mut body, &code_reg, "%f_sc");
                            emit_store_chunk(&mut body, ch);
                        }
                    } else {
                        emit_ue8m0_byte_to_f32(&mut body, &wb_reg, "%f_sc");
                        let pack_op = Alu::pack_16x2(is_bf16);
                        let reg_base = if chunks_per_sub == 2 { b * 4 } else { b * 2 };
                        for ch in 0..chunks_per_sub {
                            for w_in_ch in 0..2u32 {
                                let wc = reg_base + ch * 2 + w_in_ch;
                                let out_base = w_in_ch * 2;
                                body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%h0".into(), "%h1".into()], src: format!("%b_xl{wc}").into() }));
                                for (half_reg, out_idx) in [("%h0", out_base), ("%h1", out_base + 1)] {
                                    body.emit(Line::scalar(Alu::CvtF16x2E4m3x2, "%b_qf", [vreg_op(half_reg)]));
                                    body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%h2".into(), "%h3".into()], src: "%b_qf".into() }));
                                    body.emit(Line::scalar(Alu::CvtF32F16, "%f_w0", [vreg_op("%h2")]));
                                    body.emit(Line::scalar(Alu::CvtF32F16, "%f_w1", [vreg_op("%h3")]));
                                    body.emit(Line::scalar(Alu::MulF32, "%f_w0", [vreg_op("%f_w0"), vreg_op("%f_sc")]));
                                    body.emit(Line::scalar(Alu::MulF32, "%f_w1", [vreg_op("%f_w1"), vreg_op("%f_sc")]));
                                    body.emit(Line::scalar(pack_op, &format!("%b_out{out_idx}"), [vreg_op("%f_w1"), vreg_op("%f_w0")]));
                                }
                            }
                            emit_store_chunk(&mut body, ch);
                        }
                    }
                }
                p += cur_batch;
            }
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_x_r0", [vreg_op("%r_x_r0"), imm((tile_n * atom_bytes) as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_x_chk", [vreg_op("%r_x_chk"), imm(1)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_W_ATOM".into() }));
        body.emit(Line::Label("L_W_ATOM_END".into()));

        emit_wo_stage_advance(&mut body, stages, "L_W_K", true);
        body.emit(Line::Label("L_W_K_END".into()));
    }
    emit_role_tile_exit(&mut body, "W", plan.active_ctas);

    // ============================================================================================
    // ROLE 3: Warp 5 (threads 160..191, lane 0) — tcgen05.mma.cta_group::1 Issuer + TMEM Drain
    // ============================================================================================
    let mma_cfg = WasAMmaCfg {
        groups: req.groups,
        tile_m,
        out_tile_n,
        bg,
        parted,
        stages,
        stage_stride,
        turns: WEIGHT_ONLY_TMEM_TURNS,
        turn_stride,
        active_ctas: plan.active_ctas,
        cta_group: 1,
        full_bars_off: layout.full_bars_off,
        empty_bars_off: layout.empty_bars_off,
        peer_full_bars_off: 0,
        tfull_bars_off: layout.tfull_bars_off,
        tempty_bars_off: layout.tempty_bars_off,
        const_idesc: Some(idesc),
    };
    emit_was_a_mma_begin(&mut body, &mma_cfg);

    let wo_offsets: Vec<(u32, u32)> = (0..k_subtiles)
        .map(|ks| {
            (
                layout.w_off + tma_atom_subtile_offset(tile_n, atom_bytes, 32, ks),
                layout.x_off + tma_atom_subtile_offset(tile_m, atom_bytes, 32, ks),
            )
        })
        .collect();
    emit_smem_desc_steps(
        &mut body, "%r_sbase", None, (desc_template, desc_template), &wo_offsets, |body, ks, da, db| {
            if ks == 0 {
                body.emit(Line::scalar(Alu::SetpNeU32, "%p_acc", [vreg_op("%r_kidx"), imm(0)]));
            } else if ks == 1 {
                body.emit(Line::scalar(Alu::SetpEqU32, "%p_acc", [vreg_op("%r_kidx"), vreg_op("%r_kidx")]));
            }
            cute::emit_tcgen05_mma(body, tc_atom, Tcgen05Operands {
                pred: None, d_tmem: "%r_tmem_cur", a: Tcgen05A::SmemDesc(da), b_desc: db,
                idesc_reg: "%r_idesc", acc_pred: "%p_acc", scale_tmem: None, kind: tc_kind, collector: None,
            });
        },
    );

    const _: () = assert!(WEIGHT_ONLY_TMEM_TURNS == 2);
    emit_was_a_mma_end_and_drain(&mut body, &mma_cfg);

    // ============================================================================================
    // ROLE 4: Warps 0..3 (threads 0..127) — TMEM Load + SMEM Transpose + Coalesced Epilogue
    // ============================================================================================
    emit_tcgen05_was_a_epilogue_and_tail(
        &mut body, spec, plan, call,
        WasAEpilogueCfg {
            tile_m, tile_n, out_tile_n, ep_rows: layout.ep_rows, ep_off: layout.ep_off,
            tfull_bars_off: layout.tfull_bars_off, tempty_bars_off: layout.tempty_bars_off,
            tmem_columns: layout.tmem_columns, parted, cta_group: 1, ep_elem_bytes: 4,
        },
    );

    let tmem_chunk: u32 = layout.ep_rows.min(16);
    let reg_decls = vec![
        PtxRegDecl::named(
            PtxType::Pred,
            &[
                "%p_w0", "%p_t0", "%p_l0", "%p_v", "%p_empty",
                "%p_tdone", "%p_kdone", "%p_wait", "%p_wait_t", "%p_wrap", "%p_acc", "%p_last_k",
                "%p_row_base", "%p_r_in", "%p_k_in", "%p_col_ok", "%p_store", "%p_sig_zero",
                "%p_ps0", "%p_n0", "%p_watom1", "%p_wsc_even", "%p_wr_in0", "%p_wr_in1",
            ],
        ),
        PtxRegDecl::named(PtxType::B8, &["%b8_0", "%b8_1", "%b8_2", "%b8_3"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1", "%h2", "%h3"]),
        PtxRegDecl::named(
            PtxType::B32,
            &[
                "%b_wc0", "%b_wc1", "%b_wc2", "%b_wc3", "%b_out0", "%b_out1", "%b_out2", "%b_out3",
                "%b_xl0", "%b_xl1", "%b_xl2", "%b_xl3", "%b_xl4", "%b_xl5", "%b_xl6", "%b_xl7",
                "%b_xl8", "%b_xl9", "%b_xl10", "%b_xl11", "%b_xl12", "%b_xl13", "%b_xl14", "%b_xl15",
                "%b_qf", "%b_h", "%b_sgn", "%b_mag", "%b_t", "%b_ps", "%b_pz",
                "%r_idesc", "%r_tmem_cur",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_G", "%r_N", "%r_K", "%r_M_src", "%r_M_out", "%r_ldo", "%r_kbytes",
                "%r_wkbytes", "%r_kblks", "%r_tn", "%r_kt", "%r_tid", "%r_warp", "%r_lane",
                "%r_cx", "%r_smem", "%r_full_bars", "%r_empty_bars", "%r_tfull_bars",
                "%r_tempty_bars", "%r_taddr", "%r_tmem_base", "%r_tcol",
                "%r_ep_base", "%r_pfx_base", "%r_gath_base", "%r_total_tiles", "%r_bs_i",
                "%r_bs_lo", "%r_bs_hi", "%r_bs_mid", "%r_my_tile", "%r_g", "%r_gtile_base",
                "%r_gtile_end", "%r_gstart", "%r_gend", "%r_glen", "%r_gtm", "%r_gtiles",
                "%r_ltile", "%r_mt", "%r_nt", "%r_arow", "%r_bcol", "%r_stage", "%r_par",
                "%r_epar", "%r_turn", "%r_tpar", "%r_tcnt", "%r_di", "%r_kidx", "%r_boff",
                "%r_bar", "%r_sbase", "%r_xbase", "%r_kbase", "%r_kcol", "%r_kbyte", "%r_kblk",
                "%r_x_chk", "%r_x_r0", "%r_x_c16", "%r_wtid", "%r_wwarp", "%r_wlane", "%r_wsub",
                "%r_wr0", "%r_lr", "%r_src_row", "%r_xdst0", "%r_xdst1", "%r_xdst2", "%r_xdst3", "%r_wrow",
                "%r_wb0", "%r_wb1", "%r_wb2", "%r_wb3", "%r_da", "%r_db", "%r_da_base", "%r_db_base",
                "%r_lrow", "%r_grow", "%r_gcol", "%r_ep_c", "%r_ep_col", "%r_ep_m0", "%r_dst", "%r_cvt",
                "%r_tmp", "%r_ps0", "%r_ps1", "%r_ps2", "%r_ps3", "%r_ps4", "%r_ps5", "%r_ps6",
                "%r_nbits", "%r_watom_off", "%r_wcol0", "%r_wcol1", "%r_kbase_next",
                "%r_pbase", "%r_pc_toff", "%r_ps_toff", "%r_pslot_base", "%r_pk",
                "%r_pslot_w", "%r_pslot_r", "%r_zbytes", "%r_arow_cur",
                "%r_wst0", "%r_wst1", "%r_wst2", "%r_wst3",
            ],
        ),
        PtxRegDecl::named(PtxType::B64, &["%rd_da", "%rd_db"]),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_a", "%rd_w", "%rd_wg", "%rd_w1", "%rd_wg1", "%rd_off", "%rd_sfb_all", "%rd_sfb",
                "%rd_sfb1_all", "%rd_sfb1", "%rd_gath",
                "%rd_bias_all", "%rd_bias", "%rd_b_col_all", "%rd_b_col_s", "%rd_res",
                "%rd_acc_in", "%rd_out", "%rd_smem", "%rd_w_stride", "%rd_sf_stride",
                "%rd_ep_off", "%rd_ep_ptr", "%rd_wptr0", "%rd_wptr1", "%rd_sfptr0", "%rd_sfptr1",
                "%rd_wbase0", "%rd_sfbase0",
            ],
        ),
        PtxRegDecl::bank(PtxType::F32, "%f", tmem_chunk),
        PtxRegDecl::named(
            PtxType::F32,
            &[
                "%f_sc", "%f_sc1", "%f_w0", "%f_w1", "%f_v0", "%f_v1", "%f_ab_ts", "%f_ep_tmp",
                "%f_ep_tmp2", "%f_sig_tmp", "%f_one_m_sig", "%f_hk_x2", "%f_hk_t0", "%f_hk_t1",
                "%f_hk_sig",
            ],
        ),
    ];
    Ok(finish_was_a_kernel(kernel_name, params, plan, ctas_per_sm, call, reg_decls, body))
}

struct WasAEpilogueCfg {
    tile_m: u32,
    tile_n: u32,
    out_tile_n: u32,
    ep_rows: u32,
    ep_off: u32,
    tfull_bars_off: u32,
    tempty_bars_off: u32,
    tmem_columns: u32,
    parted: bool,
    cta_group: u32,
    ep_elem_bytes: u32,
}

/// Whether an epilogue hook program forces scalar stores in `emit_tcgen05_was_a_epilogue_and_tail`
/// (any extra output or row-summed output).
pub(crate) fn hook_blocks_was_a_vec16(program: Option<&crate::codegen::hooks::Program>) -> bool {
    program.is_some_and(|p| p.outputs().len() > 1 || p.sums_rows())
}

/// Whether `emit_tcgen05_was_a_epilogue_and_tail` emits its 16-byte vectorized store path
/// (subject to runtime output-stride alignment and full `out_tile_n` bounds).
pub(crate) fn was_a_epilogue_supports_vec16(
    req: GemmPlanRequest,
    has_b_column_scales: bool,
    blocks_vec16: bool,
) -> bool {
    let is_gated = req.epilogue.is_gated_packed();
    !blocks_vec16
        && !has_b_column_scales
        && !req.accumulate
        && (matches!(req.epilogue, GemmEpilogue::Plain) || is_gated)
        && matches!(
            req.output_dtype,
            GemmOutputDType::Bf16 | GemmOutputDType::F16 | GemmOutputDType::F32
        )
}

/// Shared Role 4 (`L_ROLE_EP`) + Rejoin/Dealloc/Unrouted-Tail emitter for BOTH Blackwell `tcgen05`
/// transposed `W`-as-`A` grouped GEMMs (`build_tcgen05_weight_only` and `build_tcgen05_block_scaled_was_a`).
fn emit_tcgen05_was_a_epilogue_and_tail(
    body: &mut Vec<String>,
    spec: GroupedGemmSpec,
    plan: GemmLaunchPlan,
    call: GroupedCall<'_>,
    cfg: WasAEpilogueCfg,
) {
    let (hooks, bg) = (call.hooks, call.bank_group());
    let hooked = hooks.epilogue();
    let req = spec.req;
    let is_gated = req.epilogue.is_gated_packed();
    let cta_group = cfg.cta_group;
    let (cta_mod, sync_scope) = super::epilogue::tensor_scope(cta_group);
    let active_units = plan.active_ctas / cta_group;
    let tile_m = cfg.tile_m;
    let tile_n = cfg.tile_n / cta_group;
    let out_tile_n = cfg.out_tile_n / cta_group;
    let ep_rows = cfg.ep_rows;
    let turn_stride = tile_m;
    let parted = cfg.parted;

    body.emit(Line::Label("L_ROLE_EP".into()));
    emit_load_scatter(body, call.scatter);
    emit_load_epilogue_scales(body, spec.epilogue_scales, true);
    if req.epilogue.has_bias() {
        emit_load_global_ptr(body, "%rd_bias_all", "p_bias");
    }
    if req.epilogue.has_residual() {
        emit_load_global_ptr(body, "%rd_res", "p_residual");
    }
    if req.accumulate {
        emit_load_global_ptr(body, "%rd_acc_in", "p_acc_in");
    }
    emit_load_global_ptr(body, "%rd_out", "p_out");
    hooks.loads(body);
    body.emit(Line::scalar(Alu::AddU32, "%r_tfull_bars", [vreg_op("%r_smem"), imm((cfg.tfull_bars_off) as u64)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_tempty_bars", [vreg_op("%r_smem"), imm((cfg.tempty_bars_off) as u64)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_ep_base", [vreg_op("%r_smem"), imm((cfg.ep_off) as u64)]));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_tmem_base".into()], addr: ins::Addr::from("%r_taddr") }));
    emit_tcgen05_local_row_map(
        body, tile_n, "%r_tid", "%r_warp", "%r_lrow", "%p_row_base", "%r_tmp",
    );
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_l0", [vreg_op("%r_lane"), imm(0)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_turn", [imm(0)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_tpar", [imm(0)]));
    let bias_ptr = req.epilogue.has_bias().then_some("%rd_bias");
    let res_ptr = req.epilogue.has_residual().then_some("%rd_res");
    let acc_in_ptr = req.accumulate.then_some("%rd_acc_in");
    let b_col_ptr = spec.epilogue_scales.has_b_column_scales.then_some("%rd_b_col_s");

    emit_role_tile_enter(
        body,
        "EP",
        "L_REJOIN",
        req.groups,
        tile_m,
        cfg.out_tile_n,
        true,
        false,
        true,
        bg,
        parted,
        req.epilogue.has_bias(),
        spec.epilogue_scales.has_b_column_scales,
        cta_group,
    );

    body.emit(Line::scalar(Alu::ShlB32, "%r_boff", [vreg_op("%r_turn"), imm(3)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_bar", [vreg_op("%r_tfull_bars"), vreg_op("%r_boff")]));
    emit_mbar_spin_wait(body, "%r_bar", "%r_tpar", sync_scope, "L_EP_SPIN_TF");
    body.emit(Line::instruction(Typed::Tcgen05Fence { after_sync: true }));
    body.emit(Line::scalar(Alu::MadLoU32, "%r_tmem_cur", [vreg_op("%r_turn"), imm(turn_stride as u64), vreg_op("%r_tmem_base")]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_warp"), imm(21)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_tmem_cur", [vreg_op("%r_tmem_cur"), vreg_op("%r_tmp")]));

    let tmem_chunk: u32 = ep_rows.min(16);
    let ep_passes = tile_m / ep_rows;
    let ep_ptrs = (bias_ptr, res_ptr, acc_in_ptr, b_col_ptr);
    let row_hook = hooked.as_ref().filter(|h| h.program.sums_rows());
    let can_vec16 = was_a_epilogue_supports_vec16(
        req,
        spec.epilogue_scales.has_b_column_scales,
        hook_blocks_was_a_vec16(hooked.as_ref().map(|h| h.program)),
    );
    // Plain unhooked BF16/F16 outputs convert F32 -> BF16/F16 in registers before the 2 B/elem
    // SMEM transpose, halving epilogue SMEM bytes & bandwidth when `ep_elem_bytes == 2`.
    let can_b16_transpose = cfg.ep_elem_bytes == 2 && can_vec16 && !is_gated && row_hook.is_none();
    let b16_cvt = if matches!(req.output_dtype, GemmOutputDType::Bf16) {
        "cvt.rn.bf16.f32"
    } else {
        "cvt.rn.f16.f32"
    };
    for ep_pass in 0..ep_passes {
        let m_base = ep_pass * ep_rows;
        let ptag = format!("P{ep_pass}");
        if can_b16_transpose {
            body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_lrow"), imm(1)]));
        } else {
            body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_lrow"), imm(2)]));
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_ep_base"), vreg_op("%r_tmp")]));
        for m_sub in (0..ep_rows).step_by(tmem_chunk as usize) {
            let tcol_off = m_base + m_sub;
            let regs: Vec<String> = (0..tmem_chunk).map(|i| format!("%f{i}")).collect();
            let reg_refs: Vec<&str> = regs.iter().map(String::as_str).collect();
            if tcol_off == 0 {
                body.emit(Line::scalar(Alu::MovU32, "%r_tcol", [vreg_op("%r_tmem_cur")]));
            } else {
                body.emit(Line::scalar(Alu::AddU32, "%r_tcol", [vreg_op("%r_tmem_cur"), imm(tcol_off as u64)]));
            }
            cute::emit_tcgen05_ld(body, Tcgen05LdShape::S32x32b, &reg_refs, "%r_tcol");
            cute::emit_tcgen05_wait_ld(body);
            body.emit(Line::guarded("%p_row_base", true, Typed::Bra { target: format!("L_EP_WR_SKIP_{ptag}_{m_sub}") }));
            if can_b16_transpose {
                for m in 0..tmem_chunk {
                    if spec.epilogue_scales.has_tensor_scale() {
                        body.emit(Line::scalar(Alu::MulF32, &format!("%f{m}"), [vreg_op(&format!("%f{m}")), vreg_op("%f_ab_ts")]));
                    }
                    body.push(format!("{b16_cvt} %h0, %f{m};"));
                    let off = (m_sub + m) * tile_n * 2;
                    if off == 0 {
                        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B16, src: vec![vreg_op("%h0")], addr: ins::Addr::from("%r_dst") }));
                    } else {
                        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B16, src: vec![vreg_op("%h0")], addr: ins::Addr { base: vreg_op("%r_dst"), offset: off as i64 } }));
                    }
                }
            } else {
                for m in 0..tmem_chunk {
                    let off = (m_sub + m) * tile_n * 4;
                    if off == 0 {
                        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f0")], addr: ins::Addr::from("%r_dst") }));
                    } else {
                        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op(&format!("%f{m}"))], addr: ins::Addr { base: vreg_op("%r_dst"), offset: off as i64 } }));
                    }
                }
            }
            body.emit(Line::Label(format!("L_EP_WR_SKIP_{ptag}_{m_sub}")));
        }
        if ep_pass + 1 == ep_passes {
            body.emit(Line::instruction(Typed::Tcgen05Fence { after_sync: false }));
            body.emit(Line::instruction(Typed::BarWarpSync { mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
            body.emit(Line::guarded("%p_l0", true, Typed::Bra { target: "L_EP_REL_DONE".into() }));
            body.emit(Line::scalar(Alu::AddU32, "%r_bar", [vreg_op("%r_tempty_bars"), vreg_op("%r_boff")]));
            if cta_group == 2 {
                body.emit(Line::scalar(Alu::CvtU64U32, "%rd_pbar", [vreg_op("%r_bar")]));
                body.emit(Line::instruction(Typed::MapaCluster { dst: "%rd_pbar".into(), addr: vreg_op("%rd_pbar"), cta: vreg_op("%r_lrank"), bits64: true }));
                body.emit(Line::instruction(Typed::MbarArrive { scope: ins::Scope::Cluster, relaxed: false, addr: ins::Addr::from("%rd_pbar"), expect_tx: None }));
            } else {
                body.emit(Line::instruction(Typed::MbarArrive { scope: ins::Scope::Cta, relaxed: false, addr: ins::Addr::from("%r_bar"), expect_tx: None }));
            }
            body.emit(Line::Label("L_EP_REL_DONE".into()));
        }
        body.emit(Line::instruction(Typed::BarSync { id: 1, threads: Some(128), aligned: false }));
        if m_base == 0 {
            body.emit(Line::scalar(Alu::MovU32, "%r_arow_cur", [vreg_op("%r_arow")]));
        } else {
            body.emit(Line::scalar(Alu::AddU32, "%r_arow_cur", [vreg_op("%r_arow"), imm(m_base as u64)]));
        }

        if let Some(h) = row_hook {
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_v", [vreg_op("%r_tid"), imm(ep_rows as u64)]));
            body.emit(Line::guarded("%p_v", true, Typed::Bra { target: format!("L_EP_SUM_DONE_{ptag}") }));
            body.emit(Line::scalar(Alu::AddU32, "%r_grow", [vreg_op("%r_arow_cur"), vreg_op("%r_tid")]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_r_in", [vreg_op("%r_grow"), vreg_op("%r_gend")]));
            let srow = emit_scattered_row(body, call.scatter, "%r_grow", Some("%p_r_in"), "%r_srow");
            body.emit(Line::guarded("%p_r_in", true, Typed::Bra { target: format!("L_EP_SUM_DONE_{ptag}") }));
            body.emit(Line::scalar(Alu::MulLoU32, "%r_tmp", [vreg_op("%r_tid"), imm((tile_n * 4) as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_ep_base"), vreg_op("%r_tmp")]));
            for c in 0..out_tile_n {
                body.emit(Line::scalar(Alu::AddU32, "%r_gcol", [vreg_op("%r_bcol"), imm(c as u64)]));
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_col_ok", [vreg_op("%r_gcol"), vreg_op("%r_ldo")]));
                body.emit(Line::guarded("%p_col_ok", true, Typed::Bra { target: format!("L_EPS_{ptag}_{c}") }));
                emit_wo_epilogue_elem(
                    body,
                    spec,
                    hooked.as_ref(),
                    is_gated,
                    c * 4,
                    (out_tile_n + c) * 4,
                    srow,
                    Some(Kept { column: c, width: out_tile_n }),
                    ep_ptrs,
                );
                body.emit(Line::Label(format!("L_EPS_{ptag}_{c}")));
            }
            h.store_kept(body, out_tile_n, |body, regs, dtype, base| {
                let btag = base.trim_start_matches('%');
                body.emit(Line::scalar(Alu::MovU32, "%r_ep_c", [vreg_op("%r_bcol")]));
                for (i, reg) in regs.iter().enumerate() {
                    if i > 0 {
                        body.emit(Line::scalar(Alu::AddU32, "%r_ep_c", [vreg_op("%r_ep_c"), imm(1)]));
                    }
                    body.emit(Line::scalar(Alu::SetpLtU32, "%p_col_ok", [vreg_op("%r_ep_c"), vreg_op("%r_ldo")]));
                    body.emit(Line::guarded("%p_col_ok", true, Typed::Bra { target: format!("L_EPK_{ptag}_{btag}_{i}") }));
                    emit_epilogue_store_f32(body, reg, dtype, base, srow, "%r_ep_c", "%r_ldo");
                    body.emit(Line::Label(format!("L_EPK_{ptag}_{btag}_{i}")));
                }
            });
            body.emit(Line::Label(format!("L_EP_SUM_DONE_{ptag}")));
        } else {
            if can_vec16 {
                let out_eb = req.output_dtype.element_bytes();
                let v_elems = 16 / out_eb;
                let vecs_per_row = out_tile_n / v_elems;
                let vec_mask = vecs_per_row - 1;
                let vec_shift = vecs_per_row.trailing_zeros();
                let m_vstride = 128 / vecs_per_row;
                body.emit(Line::scalar(Alu::CvtU32U64, "%r_tmp", [vreg_op("%rd_out")]));
                body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_tmp"), imm(15)]));
                body.emit(Line::scalar(Alu::SetpEqU32, "%p_v", [vreg_op("%r_tmp"), imm(0)]));
                body.emit(Line::guarded("%p_v", true, Typed::Bra { target: format!("L_EPS_SCALAR_{ptag}") }));
                body.emit(Line::scalar(Alu::MulLoU32, "%r_tmp", [vreg_op("%r_ldo"), imm(out_eb as u64)]));
                body.emit(Line::scalar(Alu::AndB32, "%r_tmp", [vreg_op("%r_tmp"), imm(15)]));
                body.emit(Line::scalar(Alu::SetpEqU32, "%p_v", [vreg_op("%r_tmp"), imm(0)]));
                body.emit(Line::guarded("%p_v", true, Typed::Bra { target: format!("L_EPS_SCALAR_{ptag}") }));
                emit_wo_v4_tile_in_bounds(body, out_tile_n, &format!("L_EPS_SCALAR_{ptag}"));

                body.emit(Line::scalar(Alu::AndB32, "%r_ep_c", [vreg_op("%r_tid"), imm(vec_mask as u64)]));
                body.emit(Line::scalar(Alu::ShlB32, "%r_ep_c", [vreg_op("%r_ep_c"), imm(v_elems.trailing_zeros() as u64)]));
                body.emit(Line::scalar(Alu::ShrU32, "%r_ep_m0", [vreg_op("%r_tid"), imm(vec_shift as u64)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_gcol", [vreg_op("%r_bcol"), vreg_op("%r_ep_c")]));
                body.emit(Line::scalar(Alu::MovU32, "%r_lr", [vreg_op("%r_ep_m0")]));
                body.emit(Line::Label(format!("L_EPV_M_{ptag}")));
                body.emit(Line::scalar(Alu::SetpGeU32, "%p_v", [vreg_op("%r_lr"), imm(ep_rows as u64)]));
                body.emit(Line::guarded("%p_v", false, Typed::Bra { target: format!("L_EPS_M_DONE_{ptag}") }));
                body.emit(Line::scalar(Alu::AddU32, "%r_grow", [vreg_op("%r_arow_cur"), vreg_op("%r_lr")]));
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_r_in", [vreg_op("%r_grow"), vreg_op("%r_gend")]));
                let srow = emit_scattered_row(body, call.scatter, "%r_grow", Some("%p_r_in"), "%r_srow");
                body.emit(Line::guarded("%p_r_in", true, Typed::Bra { target: format!("L_EPV_NEXT_{ptag}") }));
                if can_b16_transpose {
                    body.emit(Line::scalar(Alu::MadLoU32, "%r_tmp", [vreg_op("%r_lr"), imm(tile_n as u64), vreg_op("%r_ep_c")]));
                    body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_tmp"), imm(1)]));
                    body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_ep_base"), vreg_op("%r_tmp")]));
                    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::B32, dst: vec!["%b_out0".into(), "%b_out1".into(), "%b_out2".into(), "%b_out3".into()], addr: ins::Addr::from("%r_dst") }));
                    body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op(&srow), vreg_op("%r_ldo")]));
                    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ep_ptr", [vreg_op("%r_gcol")]));
                    body.emit(Line::scalar(Alu::AddU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), vreg_op("%rd_ep_ptr")]));
                    body.emit(Line::scalar(Alu::ShlB64, "%rd_ep_off", [vreg_op("%rd_ep_off"), imm(1)]));
                    body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op("%rd_out"), vreg_op("%rd_ep_off")]));
                    body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::B32, src: vec![vreg_op("%b_out0"), vreg_op("%b_out1"), vreg_op("%b_out2"), vreg_op("%b_out3")], addr: ins::Addr::from("%rd_ep_ptr") }));
                } else {
                    body.emit(Line::scalar(Alu::MadLoU32, "%r_tmp", [vreg_op("%r_lr"), imm(tile_n as u64), vreg_op("%r_ep_c")]));
                    body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_tmp"), imm(2)]));
                    body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_ep_base"), vreg_op("%r_tmp")]));
                    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f0".into(), "%f1".into(), "%f2".into(), "%f3".into()], addr: ins::Addr::from("%r_dst") }));
                    if v_elems == 8 {
                        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f4".into(), "%f5".into(), "%f6".into(), "%f7".into()], addr: ins::Addr { base: vreg_op("%r_dst"), offset: 16 } }));
                    }
                    if is_gated {
                        let u_off = out_tile_n * 4;
                        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f8".into(), "%f9".into(), "%f10".into(), "%f11".into()], addr: ins::Addr { base: vreg_op("%r_dst"), offset: (u_off) as i64 } }));
                        if v_elems == 8 {
                            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f12".into(), "%f13".into(), "%f14".into(), "%f15".into()], addr: ins::Addr { base: vreg_op("%r_dst"), offset: (u_off + 16) as i64 } }));
                        }
                    }
                    let held_nodes = hooked.as_ref().map(|h| {
                        let held = h.held(Run { along: Coordinate::Col, length: v_elems as u16 });
                        let base_el = Element {
                            row: "%r_grow",
                            col: "%r_gcol",
                            stored: srow,
                            group: Some("%r_g"),
                            rows: "%r_M_out",
                            cols: "%r_ldo",
                        };
                        let init_lanes: &[&str] = if is_gated { &["%f0", "%f8"] } else { &["%f0"] };
                        h.hold(body, init_lanes, base_el, req.accurate, &held);
                        held
                    });
                    for e in 0..v_elems {
                        let g_reg = format!("%f{e}");
                        let u_reg = format!("%f{}", 8 + e);
                        if spec.epilogue_scales.has_tensor_scale() {
                            if is_gated {
                                emit_apply_gated_input_scales_f32(
                                    body, &g_reg, &u_reg, "%r_gcol", "%r_ldo", spec.epilogue_scales, None,
                                );
                            } else {
                                emit_apply_epilogue_input_scales_f32(
                                    body, &g_reg, "%r_gcol", spec.epilogue_scales, None,
                                );
                            }
                        }
                        if let (Some(h), Some(held)) = (hooked.as_ref(), held_nodes.as_ref()) {
                            let col_reg = if e == 0 {
                                "%r_gcol"
                            } else {
                                body.emit(Line::scalar(Alu::AddU32, "%r_ep_col", [vreg_op("%r_gcol"), imm(e as u64)]));
                                "%r_ep_col"
                            };
                            let elem = Element {
                                row: "%r_grow",
                                col: col_reg,
                                stored: srow,
                                group: Some("%r_g"),
                                rows: "%r_M_out",
                                cols: "%r_ldo",
                            };
                            let out = if is_gated {
                                h.element_held(body, &[g_reg.as_str(), u_reg.as_str()], elem, req.accurate, held)
                            } else {
                                h.element_held(body, &[g_reg.as_str()], elem, req.accurate, held)
                            };
                            if out != g_reg {
                                body.emit(Line::scalar(Alu::MovF32, &g_reg, [vreg_op(&out)]));
                            }
                        } else if is_gated {
                            emit_gated_pair_f32(
                                body, req.epilogue, req.output_dtype, &g_reg, &u_reg, &g_reg,
                                spec.round_pre_act, req.accurate,
                            );
                        }
                    }
                    body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op(&srow), vreg_op("%r_ldo")]));
                    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ep_ptr", [vreg_op("%r_gcol")]));
                    body.emit(Line::scalar(Alu::AddU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), vreg_op("%rd_ep_ptr")]));
                    if out_eb == 4 {
                        body.emit(Line::scalar(Alu::ShlB64, "%rd_ep_off", [vreg_op("%rd_ep_off"), imm(2)]));
                        body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op("%rd_out"), vreg_op("%rd_ep_off")]));
                        body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op("%f0"), vreg_op("%f1"), vreg_op("%f2"), vreg_op("%f3")], addr: ins::Addr::from("%rd_ep_ptr") }));
                    } else {
                        let cvt = if matches!(req.output_dtype, GemmOutputDType::Bf16) {
                            "cvt.rn.bf16x2.f32"
                        } else {
                            "cvt.rn.f16x2.f32"
                        };
                        for p in 0..4u32 {
                            body.push(format!("{cvt} %b_out{p}, %f{}, %f{};", 2 * p + 1, 2 * p));
                        }
                        body.emit(Line::scalar(Alu::ShlB64, "%rd_ep_off", [vreg_op("%rd_ep_off"), imm(1)]));
                        body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op("%rd_out"), vreg_op("%rd_ep_off")]));
                        body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::B32, src: vec![vreg_op("%b_out0"), vreg_op("%b_out1"), vreg_op("%b_out2"), vreg_op("%b_out3")], addr: ins::Addr::from("%rd_ep_ptr") }));
                    }
                }
                body.emit(Line::Label(format!("L_EPV_NEXT_{ptag}")));
                body.emit(Line::scalar(Alu::AddU32, "%r_lr", [vreg_op("%r_lr"), imm(m_vstride as u64)]));
                body.emit(Line::instruction(Typed::Bra { target: format!("L_EPV_M_{ptag}") }));
                body.emit(Line::Label(format!("L_EPS_SCALAR_{ptag}")));
            }
            let col_mask = out_tile_n - 1;
            let col_shift = out_tile_n.trailing_zeros();
            let m_stride = 128 / out_tile_n;
            body.emit(Line::scalar(Alu::AndB32, "%r_ep_c", [vreg_op("%r_tid"), imm(col_mask as u64)]));
            body.emit(Line::scalar(Alu::ShrU32, "%r_ep_m0", [vreg_op("%r_tid"), imm(col_shift as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_gcol", [vreg_op("%r_bcol"), vreg_op("%r_ep_c")]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_col_ok", [vreg_op("%r_gcol"), vreg_op("%r_ldo")]));
            body.emit(Line::scalar(Alu::MovU32, "%r_lr", [vreg_op("%r_ep_m0")]));
            body.emit(Line::Label(format!("L_EPS_M_{ptag}")));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_v", [vreg_op("%r_lr"), imm(ep_rows as u64)]));
            body.emit(Line::guarded("%p_v", false, Typed::Bra { target: format!("L_EPS_M_DONE_{ptag}") }));
            body.emit(Line::scalar(Alu::AddU32, "%r_grow", [vreg_op("%r_arow_cur"), vreg_op("%r_lr")]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_r_in", [vreg_op("%r_grow"), vreg_op("%r_gend")]));
            body.emit(Line::scalar(Alu::AndPred, "%p_store", [vreg_op("%p_r_in"), vreg_op("%p_col_ok")]));
            let srow = emit_scattered_row(body, call.scatter, "%r_grow", Some("%p_store"), "%r_srow");
            body.emit(Line::guarded("%p_store", true, Typed::Bra { target: format!("L_EPS_NEXT_{ptag}") }));
            if can_b16_transpose {
                body.emit(Line::scalar(Alu::MadLoU32, "%r_tmp", [vreg_op("%r_lr"), imm(tile_n as u64), vreg_op("%r_ep_c")]));
                body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_tmp"), imm(1)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_ep_base"), vreg_op("%r_tmp")]));
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::B16, dst: vec!["%h0".into()], addr: ins::Addr::from("%r_dst") }));
                body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op(&srow), vreg_op("%r_ldo")]));
                body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ep_ptr", [vreg_op("%r_gcol")]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), vreg_op("%rd_ep_ptr")]));
                body.emit(Line::scalar(Alu::ShlB64, "%rd_ep_off", [vreg_op("%rd_ep_off"), imm(1)]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op("%rd_out"), vreg_op("%rd_ep_off")]));
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::B16, src: vec![vreg_op("%h0")], addr: ins::Addr::from("%rd_ep_ptr") }));
            } else {
                body.emit(Line::scalar(Alu::MadLoU32, "%r_tmp", [vreg_op("%r_lr"), imm(tile_n as u64), vreg_op("%r_ep_c")]));
                body.emit(Line::scalar(Alu::ShlB32, "%r_tmp", [vreg_op("%r_tmp"), imm(2)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_ep_base"), vreg_op("%r_tmp")]));
                emit_wo_epilogue_elem(
                    body,
                    spec,
                    hooked.as_ref(),
                    is_gated,
                    0,
                    out_tile_n * 4,
                    srow,
                    None,
                    ep_ptrs,
                );
            }
            body.emit(Line::Label(format!("L_EPS_NEXT_{ptag}")));
            body.emit(Line::scalar(Alu::AddU32, "%r_lr", [vreg_op("%r_lr"), imm(m_stride as u64)]));
            body.emit(Line::instruction(Typed::Bra { target: format!("L_EPS_M_{ptag}") }));
            body.emit(Line::Label(format!("L_EPS_M_DONE_{ptag}")));
        }
        body.emit(Line::instruction(Typed::BarSync { id: 1, threads: Some(128), aligned: false }));
    }
    body.emit(Line::scalar(Alu::XorB32, "%r_turn", [vreg_op("%r_turn"), imm((WEIGHT_ONLY_TMEM_TURNS - 1) as u64)]));
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_wrap", [vreg_op("%r_turn"), imm(0)]));
    body.emit(Line::guarded("%p_wrap", false, Typed::Scalar { op: Alu::XorB32, dst: "%r_tpar".into(), srcs: vec![vreg_op("%r_tpar"), imm(1)] }));
    emit_role_tile_exit(body, "EP", active_units);

    body.emit(Line::Label("L_REJOIN".into()));
    body.emit(Line::instruction(Typed::Tcgen05Fence { after_sync: false }));
    if cta_group == 2 {
        body.push("barrier.cluster.arrive.release.aligned;".into());
        body.push("barrier.cluster.wait.acquire.aligned;".into());
    } else {
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
    }
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_w0", [vreg_op("%r_warp"), imm(0)]));
    body.emit(Line::guarded("%p_w0", true, Typed::Bra { target: "L_AFTER_DEALLOC".into() }));
    body.emit(Line::instruction(Typed::Tcgen05Fence { after_sync: true }));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_tmem_base".into()], addr: ins::Addr::from("%r_taddr") }));
    body.push(format!(
        "tcgen05.dealloc.{cta_mod}.sync.aligned.b32 %r_tmem_base, {};",
        cfg.tmem_columns
    ));
    body.emit(Line::Label("L_AFTER_DEALLOC".into()));
    emit_load_global_ptr(body, "%rd_out", "p_out");
    if req.epilogue.has_residual() {
        emit_load_global_ptr(body, "%rd_res", "p_residual");
    }
    if req.accumulate {
        emit_load_global_ptr(body, "%rd_acc_in", "p_acc_in");
    }
    emit_load_scatter(body, call.scatter);
    if hooked.is_some() {
        hooks.loads(body);
    }
    emit_gmm_unrouted_tail_fill(
        body, req, plan.active_ctas, 0, plan.threads_per_block, res_ptr, acc_in_ptr,
        hooked.as_ref(), call.scatter,
    );
    emit_pdl_barrier_exit(body, req.uses_pdl, Some(crate::codegen::inst::PtxInst::BarSync { id: 0, threads: None, aligned: true }));
}

/// Emits the Blackwell (`sm_100a`/`sm_103a`) transposed `W`-as-`A` native block-scaled grouped GEMM
/// (`BlockScaledNvFp4` `kind::mxf4nvf4.block_scale.scale_vec::4X`, `MxFp4` `scale_vec::2X`, and
/// `BlockScaledMxFp8` `kind::mxf8f6f4.block_scale.scale_vec::1X`) with `cta_group::{1,2}`,
/// `M_mma = tile_n ∈ {128, 256}`, `N_mma = tile_m ∈ {8, 16, 32, 64}`, `tile_k ∈ {128, 256, 512}`,
/// 3D TMA `W`, 2D TMA `X` when ungathered, 1D bulk TMA `b_tiled_scales`, 256-thread 4-role pipeline,
/// direct BF16/F16 transpose epilogue, `b_parts == 2`, and `shared_matrix` support.
pub(crate) fn build_tcgen05_block_scaled_was_a(
    spec: GroupedGemmSpec, plan: GemmLaunchPlan, facts: NvidiaTargetFacts,
    kernel_name: String, params: Vec<PtxParam>, call: GroupedCall<'_>,
) -> Result<PtxKernel, GemmPlanError> {
    let (bg, req) = (call.bank_group(), spec.req);
    let parted = spec.b_parts == 2;
    let is_fp4 = req.dtype.is_block_scaled_fp4();
    let is_nvfp4 = matches!(req.dtype, MmaDType::NvFp4);
    let is_mxfp4 = matches!(req.dtype, MmaDType::MxFp4);
    let (block_shift, unit_byte, scale_vec) = if is_nvfp4 {
        (4u32, 0x38u8, 4u32)
    } else if is_mxfp4 {
        (5u32, 0x7Fu8, 2u32)
    } else {
        (5u32, 0x7Fu8, 1u32)
    };
    let tc_kind = tcgen05_kind_for(req.dtype, true);
    let subtiles_per_slot = (4 / scale_vec).max(1);
    let unit_word: u32 = u32::from_le_bytes([unit_byte; 4]);
    let has_gather = matches!(req.gather_mode, GemmGatherMode::GatheredRows);
    let a_uses_tma = plan.uses_tma && !has_gather;
    let a_tiled_scales = spec.input_tiled_scales;
    let b_tiled_scales = spec.input_tiled_scales || call.b_tiled_scales;
    let cta_group = if plan.uses_cta_group_2 { 2u32 } else { 1u32 };
    let sync_scope = if cta_group == 2 { ins::Scope::Cluster } else { ins::Scope::Cta };
    let active_units = plan.active_ctas / cta_group;
    let tile_m = plan.tile_m;
    let local_m = tile_m / cta_group;
    let tile_n = plan.tile_n; // 128 (1-CTA) or 256 (2-CTA)
    let local_n = tile_n / cta_group; // 128
    let tile_k = plan.tile_k; // 128, 256, or 512 (FP4); 128 or 256 (MXFP8)
    let stages = plan.stages;
    let turns = plan.tmem_turns; // 2
    let turn_stride = tile_m;
    let ep_elem = super::plan::block_scaled_was_a_ep_elem_bytes(
        req,
        spec.epilogue_scales.has_b_column_scales || call.hooks.epilogue.is_some(),
    );
    let (w_off, x_off, sfa_off, sfb_off, stage_stride, sf_slots) =
        super::plan::block_scaled_was_a_stage_layout(req.dtype, local_m, tile_k)?;
    debug_assert_eq!(stage_stride, plan.stage_stride_bytes);
    let (ep_rows, ep_rel, mbar_rel, prefix_rel, gath_rel, trailer_bytes) =
        super::plan::block_scaled_was_a_resolved_layout(
            tile_m, stages, stage_stride, req.groups, plan.tmem_columns, cta_group, ep_elem, facts,
        )?;
    let ring_bytes = stages * stage_stride;
    debug_assert_eq!(ring_bytes + trailer_bytes, plan.smem_bytes);
    let ep_off = ring_bytes + ep_rel;
    let full_bars_off = ring_bytes + mbar_rel;
    let empty_bars_off = full_bars_off + stages * 8;
    let peer_full_bars_off = empty_bars_off + stages * 8;
    let tfull_bars_off = peer_full_bars_off + if cta_group == 2 { stages * 8 } else { 0 };
    let tempty_bars_off = tfull_bars_off + turns * 8;
    let taddr_off = tempty_bars_off + turns * 8;
    let prefix_off = ring_bytes + prefix_rel;
    let gath_off = ring_bytes + gath_rel;

    let k_row_bytes = req.dtype.checked_tile_bytes(tile_k).unwrap_or(64);
    let swizzle = plan.swizzle;
    let atom_bytes = tma_atom_bytes(req.dtype, swizzle, tile_k);
    let k_atoms = k_row_bytes / atom_bytes; // 1 (B64/B128) or 2 (256B row = 2x B128 atoms)
    let (lbo, sbo) = swizzle_lbo_sbo(swizzle);
    let desc_template = encode_tcgen05_smem_desc(0, lbo, sbo, 0, swizzle);
    let desc_sf_template = encode_tcgen05_smem_desc(0, 128, 128, 0, SwizzleMode::None);
    let k_unit = req.dtype.tcgen05_k(); // 64 (FP4) or 32 (MXFP8)
    let k_subtiles = tile_k / k_unit; // 2, 4, or 8
    let sf_tmem_off = turns * tile_m;
    let sfb_tmem_off = sf_tmem_off + 4 * sf_slots;
    let tc_atom = tcgen05_atom(req.dtype, cta_group as u8, tile_n, tile_m, k_unit, true);
    let base_idesc = cute::tcgen05_idesc(tc_atom, req.dtype, false, false, None);
    let ctas_per_sm =
        super::plan::block_scaled_was_a_occupancy(facts, plan.smem_bytes, plan.tmem_columns);
    let w_tma_bytes = local_n * k_row_bytes;
    let x_tma_bytes = local_m * k_row_bytes;
    let base_tma_bytes = w_tma_bytes + if a_uses_tma { x_tma_bytes } else { 0 };
    let gw = bank_group(bg);
    // Warps 4..5 (64 threads: X when gathered + sfb + flat sfa / OOB tail) + Warp 6 lane 0 (TMA) = 65.
    const FULL_ARRIVALS: u32 = 65;

    // Emits vectorized flat-scale loads (`v4.b32` per 4-slot chunk when 16B-aligned, `v2.b32` when
    // 8B-aligned, falling back cleanly to `emit_load_block_scale_word` on partial K tails, unaligned
    // rows, or tiled `a_tiled_scales`) and writes `sf_slots` words into SMEM panels spaced by 512 B.
    let emit_stage_scale_slots = |body: &mut Vec<String>,
                                  is_tiled: bool,
                                  ptr_reg: &str,
                                  row_reg: &str,
                                  row_ok_pred: &str,
                                  panel_base_off: u32,
                                  q_off: u32,
                                  tag: &str| {
        let smem_q_off = panel_base_off + q_off;
        let emit_slot_word = |body: &mut Vec<String>, k_off: u32, slot: u32, tiled: bool, dst: &str, stag: &str| {
            let s_k = k_off + slot * 4;
            if s_k == 0 {
                body.emit(Line::scalar(Alu::MovU32, "%r_kblk_cur", [vreg_op("%r_kblk")]));
            } else {
                body.emit(Line::scalar(Alu::AddU32, "%r_kblk_cur", [vreg_op("%r_kblk"), imm(s_k as u64)]));
            }
            emit_load_block_scale_word(
                body, ptr_reg, row_reg, row_ok_pred, "%r_kblk_cur", "%r_kblks",
                None, 4, true, tiled, unit_byte, dst, &format!("{stag}_s{slot}"),
            );
        };
        if !is_tiled && matches!(sf_slots, 2 | 4 | 8) {
            let chunk_slots = if sf_slots == 2 { 2u32 } else { 4u32 };
            let chunks = sf_slots / chunk_slots;
            for ch in 0..chunks {
                let k_off = ch * 16;
                let s_off = smem_q_off + ch * 2048;
                let ctag = if chunks == 1 { tag.to_string() } else { format!("{tag}_c{ch}") };
                if k_off == 0 {
                    body.emit(Line::scalar(Alu::MovU32, "%r_kblk_chk", [vreg_op("%r_kblk")]));
                } else {
                    body.emit(Line::scalar(Alu::AddU32, "%r_kblk_chk", [vreg_op("%r_kblk"), imm(k_off as u64)]));
                }
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_sf_fast", [vreg_op("%r_kblk_chk"), vreg_op("%r_kblks")]));
                body.emit(Line::scalar(Alu::SubU32, "%r_sb_u", [vreg_op("%r_kblks"), vreg_op("%r_kblk_chk")]));
                body.emit(Line::scalar(Alu::SetpGeU32, "%p_kb_ok", [vreg_op("%r_sb_u"), imm((chunk_slots * 4) as u64)]));
                body.emit(Line::scalar(Alu::AndPred, "%p_sf_fast", [vreg_op("%p_sf_fast"), vreg_op("%p_kb_ok")]));
                body.emit(Line::scalar(Alu::AndPred, "%p_sf_fast", [vreg_op("%p_sf_fast"), vreg_op(row_ok_pred)]));
                body.emit(Line::guarded("%p_sf_fast", true, Typed::Bra { target: format!("L_SF_SL_{ctag}") }));
                body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op(row_reg), vreg_op("%r_kblks")]));
                body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ep_ptr", [vreg_op("%r_kblk_chk")]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), vreg_op("%rd_ep_ptr")]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op(ptr_reg), vreg_op("%rd_ep_off")]));
                body.emit(Line::scalar(Alu::CvtU32U64, "%r_sb_u", [vreg_op("%rd_ep_ptr")]));
                if chunk_slots == 4 {
                    body.emit(Line::scalar(Alu::AndB32, "%r_sb_acc", [vreg_op("%r_sb_u"), imm(15)]));
                    body.emit(Line::scalar(Alu::SetpEqU32, "%p_sf_fast", [vreg_op("%r_sb_acc"), imm(0)]));
                    body.emit(Line::guarded("%p_sf_fast", true, Typed::Bra { target: format!("L_SF_V2_{ctag}") }));
                    body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::B32, dst: vec!["%r_wb0".into(), "%r_wb1".into(), "%r_wb2".into(), "%r_wb3".into()], addr: ins::Addr::from("%rd_ep_ptr") }));
                    body.emit(Line::instruction(Typed::Bra { target: format!("L_SF_ST_{ctag}") }));
                    body.emit(Line::Label(format!("L_SF_V2_{ctag}")));
                }
                body.emit(Line::scalar(Alu::AndB32, "%r_sb_acc", [vreg_op("%r_sb_u"), imm(7)]));
                body.emit(Line::scalar(Alu::SetpEqU32, "%p_sf_v2", [vreg_op("%r_sb_acc"), imm(0)]));
                body.emit(Line::guarded("%p_sf_v2", true, Typed::Bra { target: format!("L_SF_SL_{ctag}") }));
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::B32, dst: vec!["%r_wb0".into(), "%r_wb1".into()], addr: ins::Addr::from("%rd_ep_ptr") }));
                if chunk_slots == 4 {
                    body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::B32, dst: vec!["%r_wb2".into(), "%r_wb3".into()], addr: ins::Addr { base: vreg_op("%rd_ep_ptr"), offset: 8 } }));
                }
                body.emit(Line::instruction(Typed::Bra { target: format!("L_SF_ST_{ctag}") }));
                body.emit(Line::Label(format!("L_SF_SL_{ctag}")));
                for slot in 0..chunk_slots {
                    emit_slot_word(body, k_off, slot, false, &format!("%r_wb{slot}"), &ctag);
                }
                body.emit(Line::Label(format!("L_SF_ST_{ctag}")));
                body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_sf_r16"), imm(s_off as u64)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_sbase"), vreg_op("%r_dst")]));
                for slot in 0..chunk_slots {
                    if slot == 0 {
                        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B32, src: vec![vreg_op("%r_wb0")], addr: ins::Addr::from("%r_dst") }));
                    } else {
                        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B32, src: vec![vreg_op(&format!("%r_wb{slot}"))], addr: ins::Addr { base: vreg_op("%r_dst"), offset: (slot * 512) as i64 } }));
                    }
                }
            }
        } else {
            for slot in 0..sf_slots {
                emit_slot_word(body, 0, slot, is_tiled, "%r_wb0", tag);
                let panel_q_off = smem_q_off + slot * 512;
                body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_sf_r16"), imm(panel_q_off as u64)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_sbase"), vreg_op("%r_dst")]));
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B32, src: vec![vreg_op("%r_wb0")], addr: ins::Addr::from("%r_dst") }));
            }
        }
    };

    let emit_sfb_quarter = |body: &mut Vec<String>, q: u32| {
        if q == 0 {
            body.emit(Line::scalar(Alu::MovU32, "%r_lr", [vreg_op("%r_lane")]));
        } else {
            body.emit(Line::scalar(Alu::AddU32, "%r_lr", [vreg_op("%r_lane"), imm((q * 32) as u64)]));
        }
        if (q + 1) * 32 > tile_m {
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_v", [vreg_op("%r_lr"), imm(tile_m as u64)]));
        }
        if has_gather {
            body.emit(Line::scalar(Alu::MovU32, "%r_src_row", [ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF))]));
            body.emit(Line::scalar(Alu::ShlB32, "%r_dst", [vreg_op("%r_lr"), imm(2)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_gath_base"), vreg_op("%r_dst")]));
            if (q + 1) * 32 > tile_m {
                body.emit(Line::guarded("%p_v", false, Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_src_row".into()], addr: ins::Addr::from("%r_dst") }));
            } else {
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_src_row".into()], addr: ins::Addr::from("%r_dst") }));
            }
            body.emit(Line::scalar(Alu::SetpNeU32, "%p_r_in", [vreg_op("%r_src_row"), ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF))]));
        } else {
            body.emit(Line::scalar(Alu::AddU32, "%r_src_row", [vreg_op("%r_arow"), vreg_op("%r_lr")]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_r_in", [vreg_op("%r_src_row"), vreg_op("%r_gend")]));
            if (q + 1) * 32 > tile_m {
                body.emit(Line::scalar(Alu::AndPred, "%p_r_in", [vreg_op("%p_r_in"), vreg_op("%p_v")]));
            }
        }
        emit_stage_scale_slots(
            body, a_tiled_scales, "%rd_sfa", "%r_src_row", "%p_r_in", sfb_off, q * 4, &format!("bx_q{q}"),
        );
    };

    let mut body = Vec::with_capacity(1400);
    let banner = format!(
        "// Stage 4 Blackwell tcgen05 native block-scaled grouped GEMM ({}, W-as-A {}x{}x{}, cta_group::{cta_group})",
        req.scale_mode.tag(), tile_n, tile_m, tile_k,
    );
    emit_was_a_prologue_and_init(
        &mut body,
        WasAPrologueCfg {
            banner: &banner, uses_pdl: req.uses_pdl, bg, halve_ldo: false, double_n: parted,
            out_tile_n: tile_n, tile_m, tile_k, threads_per_block: plan.threads_per_block,
            tmem_columns: plan.tmem_columns, stages, turns, full_arrivals: FULL_ARRIVALS,
            full_bars_off, empty_bars_off, peer_full_bars_off, tfull_bars_off, tempty_bars_off,
            taddr_off, prefix_off, cta_group, x_warps: 2,
            warp5_label: "L_ROLE_TMA", rest_label: "L_ROLE_MMA",
        },
    );

    // ============================================================================================
    // ROLE 1: Warps 4..5 (64 threads) — X (when gathered) + X scales (`sfb`) + W scales (`sfa`/tail)
    // ============================================================================================
    body.emit(Line::Label("L_ROLE_X".into()));
    body.emit(Line::scalar(Alu::SubU32, "%r_pid", [vreg_op("%r_tid"), imm(128)]));
    body.emit(Line::scalar(Alu::SubU32, "%r_pwarp", [vreg_op("%r_warp"), imm(4)]));
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_pw0", [vreg_op("%r_pwarp"), imm(0)]));
    if !a_uses_tma {
        emit_load_global_ptr(&mut body, "%rd_a", "p_a");
    }
    emit_load_global_ptr(&mut body, "%rd_sfa", "p_sfa");
    let need_x_sfb = !b_tiled_scales || !is_nvfp4;
    if need_x_sfb {
        emit_load_global_ptr(&mut body, "%rd_sfb_all", "p_sfb");
        if parted {
            emit_load_global_ptr(&mut body, "%rd_sfb1_all", "p_sfb1");
            body.emit(Line::scalar(Alu::ShrU32, "%r_part_n", [vreg_op("%r_N"), imm(1)]));
        }
    }
    if has_gather {
        emit_load_global_ptr(&mut body, "%rd_gath", "p_gather");
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_M_src".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_m_src".into()), offset: 0 } }));
    }
    if !a_uses_tma {
        if is_fp4 {
            body.emit(Line::scalar(Alu::ShrU32, "%r_kbytes", [vreg_op("%r_K"), imm(1)]));
        } else {
            body.emit(Line::scalar(Alu::MovU32, "%r_kbytes", [vreg_op("%r_K")]));
        }
    }
    body.emit(Line::scalar(Alu::ShrU32, "%r_kblks", [vreg_op("%r_K"), imm(block_shift as u64)]));
    let sfb_n_reg = if parted { "%r_part_n" } else { "%r_N" };
    if b_tiled_scales {
        body.emit(Line::scalar(Alu::ShrU32, "%r_full_pan", [vreg_op("%r_kblks"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_sf_k_st", [vreg_op("%r_kblks"), imm(3)]));
        body.emit(Line::scalar(Alu::ShrU32, "%r_sf_k_st", [vreg_op("%r_sf_k_st"), imm(2)]));
        if !is_nvfp4 {
            body.emit(Line::scalar(Alu::AddU32, "%r_tmp", [vreg_op(sfb_n_reg), imm(127)]));
            body.emit(Line::scalar(Alu::ShrU32, "%r_tmp", [vreg_op("%r_tmp"), imm(7)]));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_sf_stride", [vreg_op("%r_tmp"), vreg_op("%r_sf_k_st")]));
            body.emit(Line::scalar(Alu::ShlB64, "%rd_sf_stride", [vreg_op("%rd_sf_stride"), imm(9)]));
        }
    } else {
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_sf_stride", [vreg_op(sfb_n_reg), vreg_op("%r_kblks")]));
    }
    let q_x_active = tile_m.div_ceil(32); // 1 for M=8/16/32, 2 for M=64
    body.emit(Line::scalar(Alu::ShlB32, "%r_sf_r16", [vreg_op("%r_lane"), imm(4)]));
    // Hoist static out-of-range `sfb` quarter unit-scale fills (`q >= q_x_active`) out of `L_X_K`,
    // split across Warp 4 (`q = 2`) and Warp 5 (`q = 1` when `q_x_active == 1`, and `q = 3`).
    let emit_hoist_sfb = |body: &mut Vec<String>, q: u32| {
        for s in 0..stages {
            body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_smem"), imm((s * stage_stride + sfb_off + q * 4) as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_dst"), vreg_op("%r_sf_r16")]));
            for slot in 0..sf_slots {
                if slot == 0 {
                    body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B32, src: vec![vreg_op("%r_wb0")], addr: ins::Addr::from("%r_dst") }));
                } else {
                    body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B32, src: vec![vreg_op("%r_wb0")], addr: ins::Addr { base: vreg_op("%r_dst"), offset: (slot * 512) as i64 } }));
                }
            }
        }
    };
    body.emit(Line::scalar(Alu::MovB32, "%r_wb0", [ins::Operand::Imm(ins::Imm::Hex(unit_word as u64))]));
    body.emit(Line::guarded("%p_pw0", true, Typed::Bra { target: "L_X_HOIST_W5".into() }));
    emit_hoist_sfb(&mut body, 2);
    body.emit(Line::instruction(Typed::Bra { target: "L_X_HOIST_DONE".into() }));
    body.emit(Line::Label("L_X_HOIST_W5".into()));
    if q_x_active == 1 {
        emit_hoist_sfb(&mut body, 1);
    }
    emit_hoist_sfb(&mut body, 3);
    body.emit(Line::Label("L_X_HOIST_DONE".into()));

    body.emit(Line::scalar(Alu::AddU32, "%r_full_bars", [vreg_op("%r_smem"), imm(full_bars_off as u64)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_empty_bars", [vreg_op("%r_smem"), imm(empty_bars_off as u64)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_stage", [imm(0)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_par", [imm(0)]));
    emit_role_tile_enter(
        &mut body, "X", "L_REJOIN", req.groups, tile_m, tile_n, true, false, false, bg, false, false, false, cta_group,
    );
    if need_x_sfb {
        body.push(format!("cvt.u64.u32 %rd_ep_off, {gw};"));
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_ep_off", [vreg_op("%rd_ep_off"), vreg_op("%rd_sf_stride")]));
        if parted {
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_hi", [vreg_op("%r_bcol"), vreg_op("%r_part_n")]));
            body.emit(Line::scalar(Alu::SelpB64, "%rd_sfb", [vreg_op("%rd_sfb1_all"), vreg_op("%rd_sfb_all"), vreg_op("%p_hi")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_sfb", [vreg_op("%rd_sfb"), vreg_op("%rd_ep_off")]));
            body.emit(Line::scalar(Alu::SubU32, "%r_bcol_loc", [vreg_op("%r_bcol"), vreg_op("%r_part_n")]));
            body.emit(Line::scalar(Alu::SelpU32, "%r_bcol_loc", [vreg_op("%r_bcol_loc"), vreg_op("%r_bcol"), vreg_op("%p_hi")]));
        } else {
            body.emit(Line::scalar(Alu::AddU64, "%rd_sfb", [vreg_op("%rd_sfb_all"), vreg_op("%rd_ep_off")]));
        }
    }
    if has_gather {
        body.emit(Line::instruction(Typed::BarSync { id: 2, threads: Some(64), aligned: false }));
        body.emit(Line::scalar(Alu::AddU32, "%r_gath_base", [vreg_op("%r_smem"), imm(gath_off as u64)]));
        if tile_m < 64 {
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_v", [vreg_op("%r_pid"), imm(tile_m as u64)]));
            body.emit(Line::guarded("%p_v", true, Typed::Bra { target: "L_BSXG_DONE".into() }));
        }
        emit_was_a_gather_row_load_store(&mut body, "%r_pid");
        if tile_m < 64 {
            body.emit(Line::Label("L_BSXG_DONE".into()));
        }
        body.emit(Line::instruction(Typed::BarSync { id: 2, threads: Some(64), aligned: false }));
    }

    let x_chunks = atom_bytes / 16; // 4 (B64) or 8 (B128)
    let x_chunk_shift = x_chunks.trailing_zeros();
    let x_rows_per_iter = 64 / x_chunks; // 16 (B64) or 8 (B128)
    if !a_uses_tma {
        body.emit(Line::scalar(Alu::AndB32, "%r_x_chk", [vreg_op("%r_pid"), imm((x_chunks - 1) as u64)]));
        body.emit(Line::scalar(Alu::ShrU32, "%r_x_r0", [vreg_op("%r_pid"), imm(x_chunk_shift as u64)]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_x_c16", [vreg_op("%r_x_chk"), imm(4)]));
        if cta_group == 2 {
            body.emit(Line::scalar(Alu::MulLoU32, "%r_x_mbase", [vreg_op("%r_peer"), imm(local_m as u64)]));
        }
    }

    body.emit(Line::scalar(Alu::MovU32, "%r_kidx", [imm(0)]));
    body.emit(Line::Label("L_X_K".into()));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_kdone", [vreg_op("%r_kidx"), vreg_op("%r_kt")]));
    body.emit(Line::guarded("%p_kdone", false, Typed::Bra { target: "L_X_K_END".into() }));
    emit_wo_stage_wait_empty_scoped(&mut body, "X", stage_stride, sync_scope);

    if !a_uses_tma {
        for atom in 0..k_atoms {
            let x_atom_off = x_off + atom * (local_m * atom_bytes);
            let k_atom_off = atom * atom_bytes;
            body.emit(Line::scalar(Alu::AddU32, "%r_xbase", [vreg_op("%r_sbase"), imm(x_atom_off as u64)]));
            body.emit(Line::scalar(Alu::MadLoU32, "%r_kbyte", [vreg_op("%r_kidx"), imm(k_row_bytes as u64), vreg_op("%r_x_c16")]));
            if k_atom_off > 0 {
                body.emit(Line::scalar(Alu::AddU32, "%r_kbyte", [vreg_op("%r_kbyte"), imm(k_atom_off as u64)]));
            }
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_k_in", [vreg_op("%r_kbyte"), vreg_op("%r_kbytes")]));
            let skip_over = x_rows_per_iter > local_m;
            if skip_over {
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_x_act", [vreg_op("%r_x_r0"), imm(local_m as u64)]));
                body.emit(Line::guarded("%p_x_act", true, Typed::Bra { target: format!("L_X_ATOM_DONE_{atom}") }));
            }
            emit_was_a_x_load_batches(
                &mut body, local_m, x_rows_per_iter, atom_bytes, 0, swizzle, has_gather, cta_group,
            );
            if skip_over {
                body.emit(Line::Label(format!("L_X_ATOM_DONE_{atom}")));
            }
        }
    }

    // Split active `sfb` (`X_scales`) + flat `sfa` (`W_scales`) 50/50 across Warp 4 (`q = 0` / `w = 0, 1`)
    // and Warp 5 (`q = 1` if `tile_m == 64` / `w = 2, 3`); when `b_tiled_scales == true`, Warp 6 1D bulk
    // TMA loads all valid `sfa` panels and Warps 4..5 only unit-fill OOB tail panels on partial K-steps.
    let bcol_sf = if parted { "%r_bcol_loc" } else { "%r_bcol" };
    body.emit(Line::scalar(Alu::MulLoU32, "%r_kblk", [vreg_op("%r_kidx"), imm((sf_slots * 4) as u64)]));
    body.emit(Line::guarded("%p_pw0", true, Typed::Bra { target: "L_X_W5".into() }));
    emit_sfb_quarter(&mut body, 0);
    if !b_tiled_scales {
        for q in [0u32, 1u32] {
            if q == 0 {
                body.emit(Line::scalar(Alu::MovU32, "%r_lr", [vreg_op("%r_lane")]));
            } else {
                body.emit(Line::scalar(Alu::AddU32, "%r_lr", [vreg_op("%r_lane"), imm((q * 32) as u64)]));
            }
            body.emit(Line::scalar(Alu::AddU32, "%r_wrow", [vreg_op(&bcol_sf), vreg_op("%r_lr")]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_r_in", [vreg_op("%r_wrow"), vreg_op(sfb_n_reg)]));
            emit_stage_scale_slots(
                &mut body, false, "%rd_sfb", "%r_wrow", "%p_r_in", sfa_off, q * 4, &format!("bw_q{q}"),
            );
        }
    }
    body.emit(Line::instruction(Typed::Bra { target: "L_X_SFA_TAIL".into() }));

    body.emit(Line::Label("L_X_W5".into()));
    if q_x_active > 1 {
        emit_sfb_quarter(&mut body, 1);
    }
    if !b_tiled_scales {
        for q in [2u32, 3u32] {
            body.emit(Line::scalar(Alu::AddU32, "%r_lr", [vreg_op("%r_lane"), imm((q * 32) as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_wrow", [vreg_op(&bcol_sf), vreg_op("%r_lr")]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_r_in", [vreg_op("%r_wrow"), vreg_op(sfb_n_reg)]));
            emit_stage_scale_slots(
                &mut body, false, "%rd_sfb", "%r_wrow", "%p_r_in", sfa_off, q * 4, &format!("bw_q{q}"),
            );
        }
    }

    body.emit(Line::Label("L_X_SFA_TAIL".into()));
    if b_tiled_scales {
        body.emit(Line::scalar(Alu::MulLoU32, "%r_kpan", [vreg_op("%r_kidx"), imm(sf_slots as u64)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_v", [vreg_op("%r_kpan"), vreg_op("%r_full_pan")]));
        body.emit(Line::scalar(Alu::SubU32, "%r_vpan", [vreg_op("%r_full_pan"), vreg_op("%r_kpan")]));
        body.emit(Line::scalar(Alu::SelpU32, "%r_vpan", [vreg_op("%r_vpan"), imm(0), vreg_op("%p_v")]));
        body.emit(Line::scalar(Alu::MinU32, "%r_vpan", [vreg_op("%r_vpan"), imm(sf_slots as u64)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_v", [vreg_op("%r_vpan"), imm(sf_slots as u64)]));
        body.emit(Line::guarded("%p_v", true, Typed::Bra { target: "L_X_ARRIVE".into() }));
        if !is_nvfp4 {
            // Synthesize any partial final quartet (`K_blks % 4 != 0`) byte-by-byte with
            // `unit_byte` padding so unused bytes in the final tiled panel never inject NaN.
            body.emit(Line::scalar(Alu::AddU32, "%r_tmp", [vreg_op("%r_kpan"), vreg_op("%r_vpan")]));
            body.emit(Line::scalar(Alu::SetpEqU32, "%p_v", [vreg_op("%r_tmp"), vreg_op("%r_full_pan")]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_k_in", [vreg_op("%r_full_pan"), vreg_op("%r_sf_k_st")]));
            body.emit(Line::scalar(Alu::AndPred, "%p_v", [vreg_op("%p_v"), vreg_op("%p_k_in")]));
            body.emit(Line::guarded("%p_v", true, Typed::Bra { target: "L_X_PARTIAL_DONE".into() }));
            body.emit(Line::scalar(Alu::ShlB32, "%r_kblk_cur", [vreg_op("%r_full_pan"), imm(2)]));
            body.emit(Line::scalar(Alu::ShlB32, "%r_pan_off", [vreg_op("%r_vpan"), imm(9)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_pan_off", [vreg_op("%r_pan_off"), imm(sfa_off as u64)]));
            let emit_partial_q = |body: &mut Vec<String>, qs: [u32; 2]| {
                for q in qs {
                    if q == 0 {
                        body.emit(Line::scalar(Alu::MovU32, "%r_lr", [vreg_op("%r_lane")]));
                    } else {
                        body.emit(Line::scalar(Alu::AddU32, "%r_lr", [vreg_op("%r_lane"), imm((q * 32) as u64)]));
                    }
                    body.emit(Line::scalar(Alu::AddU32, "%r_wrow", [vreg_op(&bcol_sf), vreg_op("%r_lr")]));
                    body.emit(Line::scalar(Alu::SetpLtU32, "%p_r_in", [vreg_op("%r_wrow"), vreg_op(sfb_n_reg)]));
                    emit_load_block_scale_word(
                        body,
                        "%rd_sfb",
                        "%r_wrow",
                        "%p_r_in",
                        "%r_kblk_cur",
                        "%r_kblks",
                        None,
                        4,
                        false,
                        true,
                        unit_byte,
                        "%r_wb0",
                        &format!("bwp_q{q}"),
                    );
                    body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_pan_off"), imm((q * 4) as u64)]));
                    body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_dst"), vreg_op("%r_sf_r16")]));
                    body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_sbase"), vreg_op("%r_dst")]));
                    body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B32, src: vec![vreg_op("%r_wb0")], addr: ins::Addr::from("%r_dst") }));
                }
            };
            body.emit(Line::guarded("%p_pw0", true, Typed::Bra { target: "L_X_PARTIAL_W5".into() }));
            emit_partial_q(&mut body, [0, 1]);
            body.emit(Line::instruction(Typed::Bra { target: "L_X_PARTIAL_NEXT".into() }));
            body.emit(Line::Label("L_X_PARTIAL_W5".into()));
            emit_partial_q(&mut body, [2, 3]);
            body.emit(Line::Label("L_X_PARTIAL_NEXT".into()));
            body.emit(Line::scalar(Alu::AddU32, "%r_vpan", [vreg_op("%r_vpan"), imm(1)]));
            body.emit(Line::Label("L_X_PARTIAL_DONE".into()));
        }
        body.emit(Line::scalar(Alu::MovB32, "%r_wb0", [ins::Operand::Imm(ins::Imm::Hex(unit_word as u64))]));
        body.emit(Line::scalar(Alu::AddU32, "%r_pan", [vreg_op("%r_vpan"), vreg_op("%r_pwarp")]));
        body.emit(Line::Label("L_X_TAIL_PAN".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_v", [vreg_op("%r_pan"), imm(sf_slots as u64)]));
        body.emit(Line::guarded("%p_v", false, Typed::Bra { target: "L_X_ARRIVE".into() }));
        body.emit(Line::scalar(Alu::ShlB32, "%r_dst", [vreg_op("%r_pan"), imm(9)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_dst"), imm(sfa_off as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_dst"), vreg_op("%r_sf_r16")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_sbase"), vreg_op("%r_dst")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B32, src: vec![vreg_op("%r_wb0"), vreg_op("%r_wb0"), vreg_op("%r_wb0"), vreg_op("%r_wb0")], addr: ins::Addr::from("%r_dst") }));
        body.emit(Line::scalar(Alu::AddU32, "%r_pan", [vreg_op("%r_pan"), imm(2)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_X_TAIL_PAN".into() }));
    }
    body.emit(Line::Label("L_X_ARRIVE".into()));
    emit_wo_stage_advance(&mut body, stages, "L_X_K", true);
    body.emit(Line::Label("L_X_K_END".into()));
    emit_role_tile_exit(&mut body, "X", active_units);

    // ============================================================================================
    // ROLE 2: Warp 6 (lane 0) — 3D TMA W(/W1) + optional 2D TMA X + optional 1D Bulk TMA W_scales
    // ============================================================================================
    body.emit(Line::Label("L_ROLE_TMA".into()));
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_l0", [vreg_op("%r_lane"), imm(0)]));
    body.emit(Line::guarded("%p_l0", true, Typed::Bra { target: "L_REJOIN".into() }));
    emit_load_tma_map(&mut body, "%rd_tmap_w", "tmap_w");
    if parted {
        emit_load_tma_map(&mut body, "%rd_tmap_w1", "tmap_w1");
        body.emit(Line::scalar(Alu::ShrU32, "%r_part_n", [vreg_op("%r_N"), imm(1)]));
    }
    if a_uses_tma {
        emit_load_tma_map(&mut body, "%rd_tmap_a", "tmap_a");
    }
    if b_tiled_scales {
        emit_load_global_ptr(&mut body, "%rd_sfb_all", "p_sfb");
        if parted {
            emit_load_global_ptr(&mut body, "%rd_sfb1_all", "p_sfb1");
        }
        body.emit(Line::scalar(Alu::ShrU32, "%r_kblks", [vreg_op("%r_K"), imm(block_shift as u64)]));
        body.emit(Line::scalar(Alu::ShrU32, "%r_full_pan", [vreg_op("%r_kblks"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_sf_k_st", [vreg_op("%r_kblks"), imm(3)]));
        body.emit(Line::scalar(Alu::ShrU32, "%r_sf_k_st", [vreg_op("%r_sf_k_st"), imm(2)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_n_tiles_128", [vreg_op(sfb_n_reg), imm(127)]));
        body.emit(Line::scalar(Alu::ShrU32, "%r_n_tiles_128", [vreg_op("%r_n_tiles_128"), imm(7)]));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_sf_stride", [vreg_op("%r_n_tiles_128"), vreg_op("%r_sf_k_st")]));
        body.emit(Line::scalar(Alu::ShlB64, "%rd_sf_stride", [vreg_op("%rd_sf_stride"), imm(9)]));
    }
    body.emit(Line::scalar(Alu::AddU32, "%r_full_bars", [vreg_op("%r_smem"), imm(full_bars_off as u64)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_empty_bars", [vreg_op("%r_smem"), imm(empty_bars_off as u64)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_stage", [imm(0)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_par", [imm(0)]));
    emit_role_tile_enter(
        &mut body, "W", "L_REJOIN", req.groups, tile_m, tile_n, true, false, false, bg, false, false, false, cta_group,
    );
    if parted {
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_hi", [vreg_op("%r_bcol"), vreg_op("%r_part_n")]));
        body.emit(Line::scalar(Alu::SubU32, "%r_bcol_loc", [vreg_op("%r_bcol"), vreg_op("%r_part_n")]));
        body.emit(Line::scalar(Alu::SelpU32, "%r_bcol_loc", [vreg_op("%r_bcol_loc"), vreg_op("%r_bcol"), vreg_op("%p_hi")]));
    }
    if a_uses_tma {
        if cta_group == 2 {
            body.emit(Line::scalar(Alu::MadLoU32, "%r_x_arow", [vreg_op("%r_peer"), imm(local_m as u64), vreg_op("%r_arow")]));
        } else {
            body.emit(Line::scalar(Alu::MovU32, "%r_x_arow", [vreg_op("%r_arow")]));
        }
    }
    if b_tiled_scales {
        body.emit(Line::scalar(Alu::ShrU32, "%r_nt128", [vreg_op(&bcol_sf), imm(7)]));
        body.emit(Line::scalar(Alu::SubU32, "%r_tmp", [vreg_op("%r_n_tiles_128"), imm(1)]));
        body.emit(Line::scalar(Alu::MinU32, "%r_nt128", [vreg_op("%r_nt128"), vreg_op("%r_tmp")]));
        body.emit(Line::scalar(Alu::MulLoU32, "%r_tmp", [vreg_op("%r_nt128"), vreg_op("%r_sf_k_st")]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ep_off", [vreg_op("%r_tmp")]));
        body.emit(Line::scalar(Alu::ShlB64, "%rd_ep_off", [vreg_op("%rd_ep_off"), imm(9)]));
        body.push(format!("cvt.u64.u32 %rd_ep_ptr, {gw};"));
        body.emit(Line::scalar(Alu::MulLoU64, "%rd_ep_ptr", [vreg_op("%rd_ep_ptr"), vreg_op("%rd_sf_stride")]));
        if parted {
            body.emit(Line::scalar(Alu::SelpB64, "%rd_sfb_tile", [vreg_op("%rd_sfb1_all"), vreg_op("%rd_sfb_all"), vreg_op("%p_hi")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_sfb_tile", [vreg_op("%rd_sfb_tile"), vreg_op("%rd_ep_ptr")]));
        } else {
            body.emit(Line::scalar(Alu::AddU64, "%rd_sfb_tile", [vreg_op("%rd_sfb_all"), vreg_op("%rd_ep_ptr")]));
        }
        body.emit(Line::scalar(Alu::AddU64, "%rd_sfb_tile", [vreg_op("%rd_sfb_tile"), vreg_op("%rd_ep_off")]));
    }

    body.emit(Line::scalar(Alu::MovU32, "%r_kidx", [imm(0)]));
    body.emit(Line::Label("L_W_K".into()));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_kdone", [vreg_op("%r_kidx"), vreg_op("%r_kt")]));
    body.emit(Line::guarded("%p_kdone", false, Typed::Bra { target: "L_W_K_END".into() }));
    body.emit(Line::scalar(Alu::ShlB32, "%r_boff", [vreg_op("%r_stage"), imm(3)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_bar", [vreg_op("%r_empty_bars"), vreg_op("%r_boff")]));
    body.emit(Line::scalar(Alu::XorB32, "%r_epar", [vreg_op("%r_par"), imm(1)]));
    emit_mbar_spin_wait(&mut body, "%r_bar", "%r_epar", sync_scope, "L_W_SPIN_E");
    body.emit(Line::scalar(Alu::MadLoU32, "%r_sbase", [vreg_op("%r_stage"), imm(stage_stride as u64), vreg_op("%r_smem")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_bar", [vreg_op("%r_full_bars"), vreg_op("%r_boff")]));
    if b_tiled_scales {
        body.emit(Line::scalar(Alu::MulLoU32, "%r_kpan", [vreg_op("%r_kidx"), imm(sf_slots as u64)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_v", [vreg_op("%r_kpan"), vreg_op("%r_full_pan")]));
        body.emit(Line::scalar(Alu::SubU32, "%r_vpan", [vreg_op("%r_full_pan"), vreg_op("%r_kpan")]));
        body.emit(Line::scalar(Alu::SelpU32, "%r_vpan", [vreg_op("%r_vpan"), imm(0), vreg_op("%p_v")]));
        body.emit(Line::scalar(Alu::MinU32, "%r_vpan", [vreg_op("%r_vpan"), imm(sf_slots as u64)]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_wsf_bytes", [vreg_op("%r_vpan"), imm(9)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_tx", [vreg_op("%r_wsf_bytes"), imm(base_tma_bytes as u64)]));
        body.emit(Line::instruction(Typed::MbarArrive { scope: ins::Scope::Cta, relaxed: false, addr: ins::Addr::from("%r_bar"), expect_tx: Some(vreg_op("%r_tx")) }));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_v", [vreg_op("%r_wsf_bytes"), imm(0)]));
        body.emit(Line::guarded("%p_v", false, Typed::Bra { target: "L_W_SKIP_BULK".into() }));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ep_off", [vreg_op("%r_kpan")]));
        body.emit(Line::scalar(Alu::ShlB64, "%rd_ep_off", [vreg_op("%rd_ep_off"), imm(9)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op("%rd_sfb_tile"), vreg_op("%rd_ep_off")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_sbase"), imm(sfa_off as u64)]));
        body.push(
            "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%r_dst], [%rd_ep_ptr], %r_wsf_bytes, [%r_bar];"
                .into(),
        );
        body.emit(Line::Label("L_W_SKIP_BULK".into()));
    } else {
        body.emit(Line::instruction(Typed::MbarArrive { scope: ins::Scope::Cta, relaxed: false, addr: ins::Addr::from("%r_bar"), expect_tx: Some(imm(base_tma_bytes as u64)) }));
    }
    let w_tma_mode = TmaCopyMode::Load { bar: "%r_bar", cluster: TmaClusterMode::Local };
    for atom in 0..k_atoms {
        let w_atom_off = w_off + atom * (local_n * atom_bytes);
        if atom == 0 {
            body.emit(Line::scalar(Alu::MulLoU32, "%r_kbyte", [vreg_op("%r_kidx"), imm(k_row_bytes as u64)]));
        } else {
            body.emit(Line::scalar(Alu::AddU32, "%r_kbyte", [vreg_op("%r_kbyte"), imm(atom_bytes as u64)]));
        }
        let dst = if w_atom_off == 0 {
            "%r_sbase"
        } else {
            body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_sbase"), imm(w_atom_off as u64)]));
            "%r_dst"
        };
        if parted {
            body.emit(Line::guarded("%p_hi", false, Typed::Bra { target: format!("L_W_TMA_P1_{atom}") }));
            cute::emit_tma_copy(&mut body, 3, w_tma_mode, dst, "%rd_tmap_w", &["%r_kbyte", "%r_bcol_loc", gw]);
            body.emit(Line::instruction(Typed::Bra { target: format!("L_W_TMA_DONE_{atom}") }));
            body.emit(Line::Label(format!("L_W_TMA_P1_{atom}")));
            cute::emit_tma_copy(&mut body, 3, w_tma_mode, dst, "%rd_tmap_w1", &["%r_kbyte", "%r_bcol_loc", gw]);
            body.emit(Line::Label(format!("L_W_TMA_DONE_{atom}")));
        } else {
            cute::emit_tma_copy(&mut body, 3, w_tma_mode, dst, "%rd_tmap_w", &["%r_kbyte", "%r_bcol", gw]);
        }
        if a_uses_tma {
            let x_atom_off = x_off + atom * (local_m * atom_bytes);
            body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op("%r_sbase"), imm(x_atom_off as u64)]));
            cute::emit_tma_copy(&mut body, 2, w_tma_mode, "%r_dst", "%rd_tmap_a", &["%r_kbyte", "%r_x_arow"]);
        }
    }
    emit_wo_stage_advance(&mut body, stages, "L_W_K", false);
    body.emit(Line::Label("L_W_K_END".into()));
    emit_role_tile_exit(&mut body, "W", active_units);

    // ============================================================================================
    // ROLE 3: Warp 7 (lane 0) — `tcgen05.cp` + `tcgen05.mma` Leader / 2-CTA Peer-Ready Relay
    // ============================================================================================
    let mma_cfg = WasAMmaCfg {
        groups: req.groups,
        tile_m,
        out_tile_n: tile_n,
        bg,
        parted: false,
        stages,
        stage_stride,
        turns,
        turn_stride,
        active_ctas: plan.active_ctas,
        cta_group,
        full_bars_off,
        empty_bars_off,
        peer_full_bars_off,
        tfull_bars_off,
        tempty_bars_off,
        const_idesc: is_nvfp4.then_some(base_idesc),
    };
    emit_was_a_mma_begin(&mut body, &mma_cfg);

    let total_sf_panels = 2 * sf_slots;
    emit_smem_desc_base(&mut body, "%rd_da", "%r_da", "%r_sbase", None, sfa_off, desc_sf_template);
    body.emit(Line::scalar(Alu::AddU32, "%r_tcol", [vreg_op("%r_tmem_base"), imm(sf_tmem_off as u64)]));
    for p in 0..total_sf_panels {
        if p > 0 {
            body.emit(Line::scalar(Alu::AddU64, "%rd_da", [vreg_op("%rd_da"), imm(32)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_tcol", [vreg_op("%r_tcol"), imm(4)]));
        }
        cute::emit_tcgen05_cp_32x128b(&mut body, cta_group as u8, "%r_tcol", "%rd_da");
    }

    let mma_offsets: Vec<(u32, u32)> = (0..k_subtiles)
        .map(|ks| {
            (
                w_off + tma_atom_subtile_offset(local_n, atom_bytes, 32, ks),
                x_off + tma_atom_subtile_offset(local_m, atom_bytes, 32, ks),
            )
        })
        .collect();
    emit_smem_desc_steps(
        &mut body, "%r_sbase", None, (desc_template, desc_template), &mma_offsets, |body, ks, da, db| {
            if ks == 0 {
                body.emit(Line::scalar(Alu::SetpNeU32, "%p_acc", [vreg_op("%r_kidx"), imm(0)]));
            } else if ks == 1 {
                body.emit(Line::scalar(Alu::SetpEqU32, "%p_acc", [vreg_op("%r_kidx"), vreg_op("%r_kidx")]));
            }
            if !is_nvfp4 {
                let sf_id = ((ks % subtiles_per_slot) * scale_vec) & 3;
                let idesc_k = base_idesc | (sf_id << 29) | (sf_id << 4);
                body.emit(Line::scalar(Alu::MovU32, "%r_idesc", [imm(idesc_k as u64)]));
            }
            let slot = ks / subtiles_per_slot;
            if ks % subtiles_per_slot == 0 {
                body.emit(Line::scalar(Alu::AddU32, "%r_tmem_sfa", [vreg_op("%r_tmem_base"), imm((sf_tmem_off + slot * 4) as u64)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_tmem_sfb", [vreg_op("%r_tmem_base"), imm((sfb_tmem_off + slot * 4) as u64)]));
            }
            cute::emit_tcgen05_mma(body, tc_atom, Tcgen05Operands {
                pred: None, d_tmem: "%r_tmem_cur", a: Tcgen05A::SmemDesc(da), b_desc: db,
                idesc_reg: "%r_idesc", acc_pred: "%p_acc",
                scale_tmem: Some(("%r_tmem_sfa", "%r_tmem_sfb")), kind: tc_kind, collector: None,
            });
        },
    );

    emit_was_a_mma_end_and_drain(&mut body, &mma_cfg);

    // ============================================================================================
    // ROLE 4: Shared Coalesced Epilogue + Rejoin + Dealloc + Tail-Fill
    // ============================================================================================
    emit_tcgen05_was_a_epilogue_and_tail(
        &mut body, spec, plan, call,
        WasAEpilogueCfg {
            tile_m, tile_n, out_tile_n: tile_n, ep_rows, ep_off,
            tfull_bars_off, tempty_bars_off, tmem_columns: plan.tmem_columns, parted: false,
            cta_group, ep_elem_bytes: ep_elem,
        },
    );

    let mut reg_decls = vec![
        PtxRegDecl::named(
            PtxType::Pred,
            &[
                "%p_w0", "%p_t0", "%p_l0", "%p_v", "%p_empty", "%p_leader", "%p_pw0", "%p_x_act",
                "%p_tdone", "%p_kdone", "%p_wait", "%p_wait_t", "%p_wrap", "%p_acc", "%p_last_k",
                "%p_row_base", "%p_r_in", "%p_k_in", "%p_kb_ok", "%p_col_ok", "%p_store",
                "%p_sig_zero", "%p_ps0", "%p_sf_fast", "%p_sf_v2",
            ],
        ),
        PtxRegDecl::named(PtxType::B8, &["%b8_0", "%b8_1", "%b8_2", "%b8_3"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0", "%rh0"]),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1", "%h2", "%h3"]),
        PtxRegDecl::named(
            PtxType::B32,
            &[
                "%b_out0", "%b_out1", "%b_out2", "%b_out3",
                "%b_xl0", "%b_xl1", "%b_xl2", "%b_xl3", "%b_xl4", "%b_xl5", "%b_xl6", "%b_xl7",
                "%b_xl8", "%b_xl9", "%b_xl10", "%b_xl11", "%b_xl12", "%b_xl13", "%b_xl14", "%b_xl15",
                "%r_idesc", "%r_tmem_cur", "%r_tmem_sfa", "%r_tmem_sfb",
                "%r_wb0", "%r_wb1", "%r_wb2", "%r_wb3",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_G", "%r_N", "%r_K", "%r_M_src", "%r_M_out", "%r_ldo", "%r_kbytes",
                "%r_kblks", "%r_kblk_chk", "%r_kblk_cur", "%r_sf_k_st", "%r_n_tiles_128",
                "%r_nt128", "%r_full_pan", "%r_pan_off", "%r_kpan", "%r_vpan", "%r_pan", "%r_wsf_bytes", "%r_tx",
                "%r_tn", "%r_kt", "%r_tid", "%r_warp", "%r_lane", "%r_cx", "%r_pid", "%r_pwarp",
                "%r_rank", "%r_peer", "%r_lrank", "%r_mask",
                "%r_smem", "%r_full_bars", "%r_empty_bars", "%r_pfull_bars", "%r_tfull_bars",
                "%r_tempty_bars", "%r_taddr", "%r_tmem_base", "%r_tcol",
                "%r_ep_base", "%r_pfx_base", "%r_gath_base", "%r_total_tiles", "%r_bs_i",
                "%r_bs_lo", "%r_bs_hi", "%r_bs_mid", "%r_my_tile", "%r_g", "%r_gtile_base",
                "%r_gtile_end", "%r_gstart", "%r_gend", "%r_glen", "%r_gtm", "%r_gtiles",
                "%r_ltile", "%r_mt", "%r_nt", "%r_arow", "%r_x_arow", "%r_x_mbase", "%r_bcol",
                "%r_stage", "%r_par", "%r_epar", "%r_turn", "%r_tpar", "%r_tcnt", "%r_di",
                "%r_kidx", "%r_boff", "%r_bar", "%r_sbase", "%r_xbase", "%r_kbyte", "%r_kblk",
                "%r_x_chk", "%r_x_r0", "%r_x_c16", "%r_lr", "%r_src_row",
                "%r_xdst0", "%r_xdst1", "%r_xdst2", "%r_xdst3",
                "%r_wrow", "%r_sf_r16", "%r_sb_acc", "%r_sb_u", "%r_sb_k",
                "%r_da", "%r_db", "%r_da_base", "%r_db_base", "%r_lrow", "%r_grow", "%r_gcol", "%r_ep_c", "%r_ep_col",
                "%r_ep_m0", "%r_dst", "%r_cvt", "%r_tmp", "%r_arow_cur",
                "%r_ps0", "%r_ps1", "%r_ps2", "%r_ps3", "%r_ps4", "%r_ps5", "%r_ps6",
            ],
        ),
        PtxRegDecl::named(PtxType::B64, &["%rd_da", "%rd_db"]),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_a", "%rd_sfa", "%rd_tmap_a", "%rd_tmap_w", "%rd_off", "%rd_sfb_all",
                "%rd_sfb", "%rd_sfb_tile", "%rd_gath", "%rd_bias_all", "%rd_bias",
                "%rd_b_col_all", "%rd_b_col_s", "%rd_res", "%rd_acc_in", "%rd_out", "%rd_smem",
                "%rd_sf_stride", "%rd_ep_off", "%rd_ep_ptr", "%rd_pbar",
            ],
        ),
        PtxRegDecl::bank(PtxType::F32, "%f", ep_rows.min(16)),
        PtxRegDecl::named(
            PtxType::F32,
            &[
                "%f_v0", "%f_v1", "%f_ab_ts", "%f_ep_tmp", "%f_ep_tmp2", "%f_sig_tmp",
                "%f_one_m_sig", "%f_hk_x2", "%f_hk_t0", "%f_hk_t1", "%f_hk_sig",
            ],
        ),
    ];
    if parted {
        reg_decls.push(PtxRegDecl::named(PtxType::Pred, &["%p_hi"]));
        reg_decls.push(PtxRegDecl::named(PtxType::U32, &["%r_part_n", "%r_bcol_loc"]));
        reg_decls.push(PtxRegDecl::named(PtxType::U64, &["%rd_tmap_w1", "%rd_sfb1_all"]));
    }
    Ok(finish_was_a_kernel(kernel_name, params, plan, ctas_per_sm, call, reg_decls, body))
}
