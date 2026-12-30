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

use rime_cute::{
    BlockScaleKind, MmaAtom, MmaOperandType, SwizzleMode, TiledMma,
    encode_tcgen05_smem_desc, swizzle_lbo_sbo,
};

use crate::codegen::gemm::epilogue::{
    emit_apply_epilogue_input_scales_f32, emit_apply_gated_input_scales_f32,
    emit_epilogue_store_f32, emit_gated_pair_f32, emit_gmm_unrouted_tail_fill,
    emit_load_block_scale_word, emit_load_epilogue_scales,
};
use crate::codegen::gemm::gemv::emit_ue8m0_byte_to_f32;
use crate::codegen::gemm::grouped::{
    GroupedCall, GroupedGemmSpec, bank_group, emit_aligned_vec_in_bounds, emit_bank_group,
    emit_load_first, emit_load_scatter, emit_pos_ceil_div_u32, emit_scattered_row, first_registers,
    scatter_registers,
};
use crate::codegen::gemm::hooked::{Element, Kept, epilogue_element};
use crate::codegen::hooks::Coordinate;
use crate::codegen::hooks::emit::Run;
use crate::codegen::gemm::plan::{
    GemmEpilogue, GemmGatherMode, GemmLaunchPlan, GemmOutputDType, GemmPlanRequest, GemmScaleMode,
    WEIGHT_ONLY_TMEM_TURNS, weight_only_tcgen05_resolved_layout, weight_only_tcgen05_stage_layout,
};
use crate::codegen::ir::{
    KernelDirectives, MmaDType, PtxKernel, PtxParam, PtxRegDecl, PtxType,
    emit_smem_desc_base, emit_smem_desc_steps, emit_tcgen05_local_row_map,
    encode_tcgen05_idesc_major, encode_tcgen05_idesc_scaled,
};
use crate::codegen::legalize::NvidiaTargetFacts;
use crate::codegen::tma::{emit_tma_swizzle, tma_atom_subtile_offset};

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
    ) -> Self {
        let (w_off, x_off, stage_stride_bytes, atom_bytes) =
            weight_only_tcgen05_stage_layout(plan.tile_m, plan.tile_n, plan.tile_k)
                .expect("planned tcgen05 weight-only stage fits SMEM");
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
        .expect("valid tcgen05 TiledMma");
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
        )
        .expect("planned tcgen05 weight-only trailer fits SMEM");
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
        Self {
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
        }
    }
}

/// Register bindings for the shared Blackwell/SM120 hardware NVFP4 (`e2m1x2`) -> `bf16x2` emitter.
/// When `lift_pk` is `None`, `ps` already holds `bf16x2(scale * 2^112)`; when `Some(pk)`, an extra
/// `fma.rn.bf16x2` applies `pk = bf16x2(2^112)` before scaling by `ps = bf16x2(scale)` so scales
/// without 112-bit exponent headroom stay bit-exact (`staging.rs` `!scaled.raised`).
#[derive(Clone, Copy)]
pub(crate) struct Nvfp4HwRegs<'a> {
    pub tmp_a: &'a str,
    pub tmp_b: &'a str,
    pub ps: &'a str,
    pub pz: &'a str,
    pub lift_pk: Option<&'a str>,
}

/// Bit-exact Blackwell/SM120 hardware NVFP4 (`e2m1x2`) -> `bf16x2` decode in 4 SASS instructions:
/// `cvt.rn.f16x2.e2m1x2` yields exact FP16 `{±0, ±0.5..±6.0}` (low 9 mantissa bits always 0);
/// `(h & 0x80008000) | ((h & 0x7FFF7FFF) >> 3)` yields exact `e2m1 * 2^-112` in BF16x2;
/// `fma.rn.bf16x2` with `2^112`-lifted scale (or explicit `lift_pk` + `ps`) yields bit-exact
/// `e2m1 * scale` across every finite E4M3FN scale (`2^-9..448`) and preserves NaN / ±0.
pub(crate) fn emit_nvfp4_hw_bf16x2_pair_with(
    body: &mut Vec<String>,
    byte_reg: &str,
    dst_reg: &str,
    regs: Nvfp4HwRegs<'_>,
) {
    let Nvfp4HwRegs { tmp_a, tmp_b, ps, pz, lift_pk } = regs;
    body.push(format!("cvt.rn.f16x2.e2m1x2 {tmp_a}, {byte_reg};"));
    body.push(format!("and.b32 {tmp_b}, {tmp_a}, 0x80008000;"));
    body.push(format!("and.b32 {tmp_a}, {tmp_a}, 0x7FFF7FFF;"));
    body.push(format!("shr.u32 {tmp_a}, {tmp_a}, 3;"));
    body.push(format!("or.b32 {tmp_a}, {tmp_a}, {tmp_b};"));
    if let Some(pk) = lift_pk {
        body.push(format!("fma.rn.bf16x2 {tmp_a}, {tmp_a}, {pk}, {pz};"));
    }
    body.push(format!("fma.rn.bf16x2 {dst_reg}, {tmp_a}, {ps}, {pz};"));
}

/// Shared 32-bit NVFP4 word (8 contiguous E2M1 nibbles) -> 4 `bf16x2` output registers emitter.
pub(crate) fn emit_nvfp4_hw_bf16x2_word(
    body: &mut Vec<String>,
    code_reg: &str,
    byte_regs: [&str; 4],
    out_regs: [&str; 4],
    regs: Nvfp4HwRegs<'_>,
) {
    body.push(format!(
        "mov.b32 {{{}, {}, {}, {}}}, {code_reg};",
        byte_regs[0], byte_regs[1], byte_regs[2], byte_regs[3]
    ));
    for (b_reg, out_reg) in byte_regs.into_iter().zip(out_regs) {
        emit_nvfp4_hw_bf16x2_pair_with(body, b_reg, out_reg, regs);
    }
}

/// Weight-only convenience wrapper using `%b_h`, `%b_sgn`, and `%b_pz` (`lift_pk = None`).
pub(crate) fn emit_nvfp4_hw_bf16x2_pair(
    body: &mut Vec<String>,
    byte_reg: &str,
    ps_reg: &str,
    dst_reg: &str,
) {
    emit_nvfp4_hw_bf16x2_pair_with(
        body,
        byte_reg,
        dst_reg,
        Nvfp4HwRegs { tmp_a: "%b_h", tmp_b: "%b_sgn", ps: ps_reg, pz: "%b_pz", lift_pk: None },
    );
}

/// Loads and clamps `[gstart, gend]` for expert `grp_reg` from `%rd_off` into `(%r_gstart, %r_gend)`.
fn emit_clamped_group_bounds(body: &mut Vec<String>, grp_reg: &str) {
    body.push(format!("mul.wide.u32 %rd_ep_off, {grp_reg}, 4;"));
    body.push("add.u64 %rd_ep_ptr, %rd_off, %rd_ep_off;".into());
    body.push("ld.global.u32 %r_gstart, [%rd_ep_ptr];".into());
    body.push("ld.global.u32 %r_gend, [%rd_ep_ptr + 4];".into());
    body.push("setp.ge.u32 %p_empty, %r_gstart, 0x80000000;".into());
    body.push("selp.u32 %r_gstart, 0, %r_gstart, %p_empty;".into());
    body.push("setp.ge.u32 %p_empty, %r_gend, 0x80000000;".into());
    body.push("selp.u32 %r_gend, 0, %r_gend, %p_empty;".into());
    body.push("min.u32 %r_gstart, %r_gstart, %r_M_out;".into());
    body.push("min.u32 %r_gend, %r_gend, %r_M_out;".into());
}

/// Waits for `empty_bars[stage]` at inverted parity with acquire scope `sync_scope` (`"cta"` or `"cluster"`)
/// and bridges async proxy before producer refill.
fn emit_wo_stage_wait_empty_scoped(
    body: &mut Vec<String>,
    role: &str,
    stage_stride: u32,
    sync_scope: &str,
) {
    body.push("shl.b32 %r_boff, %r_stage, 3;".into());
    body.push("add.u32 %r_bar, %r_empty_bars, %r_boff;".into());
    body.push("xor.b32 %r_epar, %r_par, 1;".into());
    body.push(format!("L_{role}_SPIN_E:"));
    body.push(format!(
        "mbarrier.try_wait.parity.acquire.{sync_scope}.shared::cta.b64 %p_wait, [%r_bar], %r_epar;"
    ));
    body.push(format!("@!%p_wait bra L_{role}_SPIN_E;"));
    body.push("fence.proxy.async.shared::cta;".into());
    body.push(format!("mad.lo.u32 %r_sbase, %r_stage, {stage_stride}, %r_smem;"));
}

/// Waits for `empty_bars[stage]` at inverted parity (CTA scope) and bridges async proxy before producer refill.
fn emit_wo_stage_wait_empty(body: &mut Vec<String>, role: &str, stage_stride: u32) {
    emit_wo_stage_wait_empty_scoped(body, role, stage_stride, "cta");
}

/// Advances `%r_stage`/`%r_par`/`%r_kidx` and jumps back to `loop_lbl` (arriving on `full_bars` when `arrive_full`).
fn emit_wo_stage_advance(body: &mut Vec<String>, stages: u32, loop_lbl: &str, arrive_full: bool) {
    if arrive_full {
        body.push("fence.proxy.async.shared::cta;".into());
        body.push("add.u32 %r_bar, %r_full_bars, %r_boff;".into());
        body.push("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into());
    }
    body.push("add.u32 %r_stage, %r_stage, 1;".into());
    body.push(format!("setp.eq.u32 %p_wrap, %r_stage, {stages};"));
    body.push("@%p_wrap mov.u32 %r_stage, 0;".into());
    body.push("@%p_wrap xor.b32 %r_par, %r_par, 1;".into());
    body.push("add.u32 %r_kidx, %r_kidx, 1;".into());
    body.push(format!("bra {loop_lbl};"));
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
        body.push(format!("ld.shared.f32 %f_v1, [%r_dst + {u_off}];"));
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
    body.push(format!("add.u32 %r_pfx_base, %r_smem, {prefix_off};"));

    // 1. All threads load and compute per-expert tile counts into `prefix[1..=G]` (`prefix[0] = 0`).
    body.push("setp.eq.u32 %p_v, %r_tid, 0;".into());
    body.push("@%p_v st.shared.u32 [%r_pfx_base], 0;".into());
    body.push("mov.u32 %r_bs_i, %r_tid;".into());
    body.push("L_PFX_LD:".into());
    body.push("setp.ge.u32 %p_v, %r_bs_i, %r_G;".into());
    body.push("@%p_v bra L_PFX_LD_DONE;".into());
    emit_clamped_group_bounds(body, "%r_bs_i");
    body.push("setp.lt.u32 %p_empty, %r_gstart, %r_gend;".into());
    body.push("sub.u32 %r_glen, %r_gend, %r_gstart;".into());
    body.push("selp.u32 %r_glen, %r_glen, 0, %p_empty;".into());
    body.push(format!("add.u32 %r_gtm, %r_glen, {};", tile_m - 1));
    body.push(format!("shr.u32 %r_gtm, %r_gtm, {tile_m_shift};"));
    body.push("mul.lo.u32 %r_gtiles, %r_gtm, %r_tn;".into());
    body.push("add.u32 %r_tmp, %r_bs_i, 1;".into());
    body.push("shl.b32 %r_tmp, %r_tmp, 2;".into());
    body.push("add.u32 %r_dst, %r_pfx_base, %r_tmp;".into());
    body.push("st.shared.u32 [%r_dst], %r_gtiles;".into());
    body.push(format!("add.u32 %r_bs_i, %r_bs_i, {threads_per_block};"));
    body.push("bra L_PFX_LD;".into());
    body.push("L_PFX_LD_DONE:".into());
    body.push("bar.sync 0;".into());

    // 2. Warp 0 computes inclusive prefix sum over `prefix[1..=G]` in 32-element warp-shuffle chunks.
    body.push("setp.eq.u32 %p_v, %r_warp, 0;".into());
    body.push("@!%p_v bra L_PFX_BAR;".into());
    body.push("mov.u32 %r_bs_hi, 0;".into()); // running sum
    body.push("mov.u32 %r_bs_i, 0;".into()); // chunk base
    body.push("L_PFX_SCAN:".into());
    body.push("setp.ge.u32 %p_v, %r_bs_i, %r_G;".into());
    body.push("@%p_v bra L_PFX_BAR;".into());
    body.push("add.u32 %r_bs_lo, %r_bs_i, %r_lane;".into());
    body.push("add.u32 %r_bs_lo, %r_bs_lo, 1;".into()); // 1..=G
    body.push("setp.le.u32 %p_empty, %r_bs_lo, %r_G;".into());
    body.push("mov.u32 %r_bs_mid, 0;".into());
    body.push("shl.b32 %r_dst, %r_bs_lo, 2;".into());
    body.push("add.u32 %r_dst, %r_pfx_base, %r_dst;".into());
    body.push("@%p_empty ld.shared.u32 %r_bs_mid, [%r_dst];".into());
    for delta in [1u32, 2, 4, 8, 16] {
        body.push(format!("shfl.sync.up.b32 %r_tmp, %r_bs_mid, {delta}, 0, 0xffffffff;"));
        body.push(format!("setp.ge.u32 %p_v, %r_lane, {delta};"));
        body.push("@%p_v add.u32 %r_bs_mid, %r_bs_mid, %r_tmp;".into());
    }
    body.push("add.u32 %r_bs_mid, %r_bs_mid, %r_bs_hi;".into());
    body.push("@%p_empty st.shared.u32 [%r_dst], %r_bs_mid;".into());
    body.push("shfl.sync.idx.b32 %r_bs_hi, %r_bs_mid, 31, 31, 0xffffffff;".into());
    body.push("add.u32 %r_bs_i, %r_bs_i, 32;".into());
    body.push("bra L_PFX_SCAN;".into());

    // Convergent CTA barrier: synchronizes `tcgen05.alloc`, `mbarrier.init`, and `prefix[0..=G]`.
    body.push("L_PFX_BAR:".into());
    body.push("bar.sync 0;".into());
    body.push("shl.b32 %r_tmp, %r_G, 2;".into());
    body.push("add.u32 %r_dst, %r_pfx_base, %r_tmp;".into());
    body.push("ld.shared.u32 %r_total_tiles, [%r_dst];".into());
}

/// Branch-free `ceil(log2(G))`-step SMEM binary search mapping `%r_my_tile < %r_total_tiles` to its
/// unique non-empty expert `%r_g` and base tile `%r_gtile_base = prefix[%r_g]`, then loads clamped
/// `(%r_gstart, %r_gend)` from `%rd_off` once.
pub(crate) fn emit_expert_bsearch_smem(body: &mut Vec<String>, groups: u32) {
    let steps = prefix_bsearch_steps(groups);
    body.push("mov.u32 %r_bs_lo, 0;".into());
    body.push("mov.u32 %r_bs_hi, %r_G;".into());
    for _ in 0..steps {
        body.push("add.u32 %r_bs_mid, %r_bs_lo, %r_bs_hi;".into());
        body.push("shr.u32 %r_bs_mid, %r_bs_mid, 1;".into());
        body.push("shl.b32 %r_tmp, %r_bs_mid, 2;".into());
        body.push("add.u32 %r_dst, %r_pfx_base, %r_tmp;".into());
        body.push("ld.shared.u32 %r_tmp, [%r_dst];".into());
        body.push("setp.le.u32 %p_v, %r_tmp, %r_my_tile;".into());
        body.push("selp.u32 %r_bs_lo, %r_bs_mid, %r_bs_lo, %p_v;".into());
        body.push("selp.u32 %r_bs_hi, %r_bs_hi, %r_bs_mid, %p_v;".into());
    }
    body.push("mov.u32 %r_g, %r_bs_lo;".into());
    body.push("shl.b32 %r_tmp, %r_g, 2;".into());
    body.push("add.u32 %r_dst, %r_pfx_base, %r_tmp;".into());
    body.push("ld.shared.u32 %r_gtile_base, [%r_dst];".into());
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
    first: bool,
    parted: bool,
    has_bias: bool,
    has_b_col_scales: bool,
    cta_group: u32,
) {
    let gw = bank_group(first);

    if cta_group == 2 {
        body.push("shr.u32 %r_my_tile, %r_cx, 1;".into());
    } else {
        body.push("mov.u32 %r_my_tile, %r_cx;".into());
    }
    body.push(format!("L_{role}_PTILE:"));
    body.push("setp.ge.u32 %p_tdone, %r_my_tile, %r_total_tiles;".into());
    body.push(format!("@%p_tdone bra {done_lbl};"));
    if need_coords {
        emit_expert_bsearch_smem(body, groups);
        emit_bank_group(body, first);
        if need_w_ptrs {
            body.push(format!("cvt.u64.u32 %rd_ep_off, {gw};"));
            body.push("mul.lo.u64 %rd_ep_off, %rd_ep_off, %rd_w_stride;".into());
            body.push("add.u64 %rd_wg, %rd_w, %rd_ep_off;".into());
            if parted {
                body.push("add.u64 %rd_wg1, %rd_w1, %rd_ep_off;".into());
            }
            body.push(format!("cvt.u64.u32 %rd_ep_off, {gw};"));
            body.push("mul.lo.u64 %rd_ep_off, %rd_ep_off, %rd_sf_stride;".into());
            body.push("add.u64 %rd_sfb, %rd_sfb_all, %rd_ep_off;".into());
            if parted {
                body.push("add.u64 %rd_sfb1, %rd_sfb1_all, %rd_ep_off;".into());
            }
        }
        if need_ep_ptrs && has_bias {
            if parted {
                body.push("shl.b32 %r_tmp, %r_N, 1;".into());
                body.push(format!("mul.wide.u32 %rd_ep_off, {gw}, %r_tmp;"));
            } else {
                body.push(format!("mul.wide.u32 %rd_ep_off, {gw}, %r_N;"));
            }
            body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
            body.push("add.u64 %rd_bias, %rd_bias_all, %rd_ep_off;".into());
        }
        if need_ep_ptrs && has_b_col_scales {
            if parted {
                body.push("shl.b32 %r_tmp, %r_N, 1;".into());
                body.push(format!("mul.wide.u32 %rd_ep_off, {gw}, %r_tmp;"));
            } else {
                body.push(format!("mul.wide.u32 %rd_ep_off, {gw}, %r_N;"));
            }
            body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
            body.push("add.u64 %rd_b_col_s, %rd_b_col_all, %rd_ep_off;".into());
        }
        body.push("sub.u32 %r_ltile, %r_my_tile, %r_gtile_base;".into());
        body.push("div.u32 %r_mt, %r_ltile, %r_tn;".into());
        body.push("rem.u32 %r_nt, %r_ltile, %r_tn;".into());
        body.push(format!("mad.lo.u32 %r_arow, %r_mt, {tile_m}, %r_gstart;"));
        body.push(format!("mul.lo.u32 %r_bcol, %r_nt, {out_tile_n};"));
        if cta_group == 2 {
            let local_out = out_tile_n / 2;
            body.push(format!("mad.lo.u32 %r_bcol, %r_peer, {local_out}, %r_bcol;"));
        }
    }
}

/// Emits the unified tile-walk footer for `role`.
fn emit_role_tile_exit(body: &mut Vec<String>, role: &str, active_ctas: u32) {
    body.push(format!("add.u32 %r_my_tile, %r_my_tile, {active_ctas};"));
    body.push(format!("bra L_{role}_PTILE;"));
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
    body.push(format!("@!%p_v bra {fallback_label};"));
}

/// Emits the Blackwell (`sm_100a`/`sm_103a`) `tcgen05` weight-only grouped GEMM kernel.
pub(crate) fn build_tcgen05_weight_only(
    spec: GroupedGemmSpec,
    plan: GemmLaunchPlan,
    facts: NvidiaTargetFacts,
    kernel_name: String,
    params: Vec<PtxParam>,
    call: GroupedCall<'_>,
) -> PtxKernel {
    let first = call.first;
    let req = spec.req;
    let is_nvfp4 = matches!(req.scale_mode, GemmScaleMode::WeightOnlyNvFp4);
    let scale_kind = if is_nvfp4 { BlockScaleKind::NvFp4 } else { BlockScaleKind::MxFp8 };
    let block_shift = scale_kind.scale_group_size().trailing_zeros();
    let has_gather = matches!(req.gather_mode, GemmGatherMode::GatheredRows);
    let is_gated = req.epilogue.is_gated_packed();
    let parted = spec.b_parts == 2;
    let is_bf16 = matches!(req.dtype, MmaDType::Bf16);
    let layout = WeightOnlyCuteLayout::from_plan(req, plan, facts);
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
    let idesc = encode_tcgen05_idesc_major(req.dtype, tile_n, tile_m, false, false);
    let tc_kind = req.dtype.tcgen05_kind();
    let ctas_per_sm = super::plan::weight_only_cta_occupancy(
        facts,
        layout.smem_bytes,
        plan.threads_per_block,
    );
    let w_warps = (plan.threads_per_block - 192) / 32;
    let full_arrivals = 32 + w_warps * 32;

    let mut body = Vec::with_capacity(1024);
    body.push(format!(
        "// Stage 4 Blackwell tcgen05 weight-only grouped GEMM on rime-cute ({}, W-as-A {}x{}x{})",
        req.scale_mode.tag(),
        tile_n,
        tile_m,
        tile_k
    ));
    if req.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }

    // Load shared kernel parameters (role-private pointers load inside each warp role so
    // `ptxas` does not hold epilogue/X/W pointers live across unrelated warp-specialized loops).
    body.push("ld.param.u64 %rd_off, [p_offsets];".into());
    body.push("cvta.to.global.u64 %rd_off, %rd_off;".into());
    emit_load_first(&mut body, first);
    body.push("ld.param.u32 %r_G, [p_groups];".into());
    body.push("ld.param.u32 %r_N, [p_n];".into());
    body.push("ld.param.u32 %r_K, [p_k];".into());
    body.push("ld.param.u32 %r_M_out, [p_m_out];".into());
    if is_gated && !parted {
        body.push("shr.u32 %r_ldo, %r_N, 1;".into());
    } else {
        body.push("mov.u32 %r_ldo, %r_N;".into());
    }

    emit_wo_tile_counts(&mut body, out_tile_n, tile_k);

    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("shr.u32 %r_warp, %r_tid, 5;".into());
    body.push("and.b32 %r_lane, %r_tid, 31;".into());
    body.push("mov.u32 %r_cx, %ctaid.x;".into());
    body.push("mov.u64 %rd_smem, smem_pool;".into());
    body.push("cvt.u32.u64 %r_smem, %rd_smem;".into());
    body.push(format!("add.u32 %r_taddr, %r_smem, {};", layout.taddr_off));

    // 1. Warp 0 allocates TMEM (`tcgen05.alloc.cta_group::1`) and Thread 0 initializes mbarriers.
    body.push("setp.eq.u32 %p_w0, %r_warp, 0;".into());
    body.push("@!%p_w0 bra L_AFTER_ALLOC;".into());
    body.push(format!(
        "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r_taddr], {};",
        layout.tmem_columns
    ));
    body.push("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;".into());
    body.push("L_AFTER_ALLOC:".into());

    body.push("setp.eq.u32 %p_t0, %r_tid, 0;".into());
    body.push("@!%p_t0 bra L_AFTER_MBAR;".into());
    for s in 0..stages {
        let f_off = layout.full_bars_off + s * 8;
        let e_off = layout.empty_bars_off + s * 8;
        // 32 arrivals from Warp 4 (X loader) + `w_warps * 32` arrivals from W loader/decoder.
        body.push(format!("mbarrier.init.shared::cta.b64 [%r_smem + {f_off}], {full_arrivals};"));
        body.push(format!("mbarrier.init.shared::cta.b64 [%r_smem + {e_off}], 1;"));
    }
    for t in 0..turns {
        let tf_off = layout.tfull_bars_off + t * 8;
        let te_off = layout.tempty_bars_off + t * 8;
        body.push(format!("mbarrier.init.shared::cta.b64 [%r_smem + {tf_off}], 1;"));
        body.push(format!("mbarrier.init.shared::cta.b64 [%r_smem + {te_off}], 4;"));
    }
    body.push("L_AFTER_MBAR:".into());
    body.push("fence.proxy.async.shared::cta;".into());
    body.push("tcgen05.fence::before_thread_sync;".into());

    // 2. Cooperative SMEM expert tile-prefix scan (ends with convergent CTA `bar.sync 0`).
    emit_expert_prefix_smem(&mut body, tile_m, plan.threads_per_block, layout.prefix_off);
    body.push("tcgen05.fence::after_thread_sync;".into());

    // 3. Dispatch into 4 warp-specialized roles.
    body.push("setp.lt.u32 %p_v, %r_warp, 4;".into());
    body.push("@%p_v bra L_ROLE_EP;".into());
    body.push("setp.eq.u32 %p_v, %r_warp, 4;".into());
    body.push("@%p_v bra L_ROLE_X;".into());
    body.push("setp.eq.u32 %p_v, %r_warp, 5;".into());
    body.push("@%p_v bra L_ROLE_MMA;".into());
    body.push("bra L_ROLE_W;".into());

    // ============================================================================================
    // ROLE 1: Warp 4 (threads 128..159) — X[tile_m, tile_k] 128-bit Swizzled Loader
    // ============================================================================================
    body.push("L_ROLE_X:".into());
    body.push("ld.param.u64 %rd_a, [p_a];".into());
    body.push("cvta.to.global.u64 %rd_a, %rd_a;".into());
    if has_gather {
        body.push("ld.param.u64 %rd_gath, [p_gather];".into());
        body.push("cvta.to.global.u64 %rd_gath, %rd_gath;".into());
        body.push("ld.param.u32 %r_M_src, [p_m_src];".into());
    }
    body.push("shl.b32 %r_kbytes, %r_K, 1;".into());
    body.push(format!("add.u32 %r_full_bars, %r_smem, {};", layout.full_bars_off));
    body.push(format!("add.u32 %r_empty_bars, %r_smem, {};", layout.empty_bars_off));
    body.push("mov.u32 %r_stage, 0;".into());
    body.push("mov.u32 %r_par, 0;".into());
    emit_role_tile_enter(
        &mut body, "X", "L_REJOIN", req.groups, tile_m, out_tile_n, true, false, false, first, parted, false, false, 1,
    );
    if has_gather {
        // Cache `tile_m` resolved gather row indices in Warp 4's private SMEM slot; sync warp
        // before overwriting so all lanes finish reading the previous tile's cached indices.
        body.push("bar.warp.sync 0xffffffff;".into());
        body.push(format!("add.u32 %r_gath_base, %r_smem, {};", layout.gath_off));
        for gr_pass in 0..tile_m.div_ceil(32) {
            let base = gr_pass * 32;
            if base == 0 {
                body.push("mov.u32 %r_lr, %r_lane;".into());
            } else {
                body.push(format!("add.u32 %r_lr, %r_lane, {base};"));
            }
            if base + 32 > tile_m {
                body.push(format!("setp.lt.u32 %p_v, %r_lr, {tile_m};"));
                body.push(format!("@!%p_v bra L_XG_{gr_pass};"));
            }
            body.push("add.u32 %r_tmp, %r_arow, %r_lr;".into());
            body.push("setp.lt.u32 %p_r_in, %r_tmp, %r_gend;".into());
            body.push("mov.u32 %r_src_row, 0xFFFFFFFF;".into());
            body.push("mul.wide.u32 %rd_ep_off, %r_tmp, 4;".into());
            body.push("add.u64 %rd_ep_ptr, %rd_gath, %rd_ep_off;".into());
            body.push("@%p_r_in ld.global.u32 %r_src_row, [%rd_ep_ptr];".into());
            body.push("setp.lt.u32 %p_k_in, %r_src_row, 0x80000000;".into());
            body.push("and.pred %p_r_in, %p_r_in, %p_k_in;".into());
            body.push("setp.lt.u32 %p_k_in, %r_src_row, %r_M_src;".into());
            body.push("and.pred %p_r_in, %p_r_in, %p_k_in;".into());
            body.push("selp.u32 %r_src_row, %r_src_row, 0xFFFFFFFF, %p_r_in;".into());
            body.push("shl.b32 %r_dst, %r_lr, 2;".into());
            body.push("add.u32 %r_dst, %r_gath_base, %r_dst;".into());
            body.push("st.shared.u32 [%r_dst], %r_src_row;".into());
            if base + 32 > tile_m {
                body.push(format!("L_XG_{gr_pass}:"));
            }
        }
        body.push("bar.warp.sync 0xffffffff;".into());
    }

    let x_chunks_per_atom = atom_bytes / 16; // 8 for B128, 4 for B64
    let x_chunk_shift = x_chunks_per_atom.trailing_zeros();
    let x_rows_per_iter = 32 / x_chunks_per_atom; // 4 for B128, 8 for B64
    body.push(format!("and.b32 %r_x_chk, %r_lane, {};", x_chunks_per_atom - 1));
    body.push(format!("shr.u32 %r_x_r0, %r_lane, {x_chunk_shift};"));
    body.push("shl.b32 %r_x_c16, %r_x_chk, 4;".into());

    body.push("mov.u32 %r_kidx, 0;".into());
    body.push("L_X_K:".into());
    body.push("setp.ge.u32 %p_kdone, %r_kidx, %r_kt;".into());
    body.push("@%p_kdone bra L_X_K_END;".into());
    emit_wo_stage_wait_empty(&mut body, "X", stage_stride);
    body.push(format!("add.u32 %r_xbase, %r_sbase, {};", layout.x_off));
    body.push(format!("mul.lo.u32 %r_kbase, %r_kidx, {tile_k};"));

    for atom in 0..num_atoms {
        let atom_k_off = atom * atom_elems;
        let atom_smem_off = atom * tile_m * atom_bytes;
        if atom_k_off == 0 {
            body.push("mad.lo.u32 %r_kcol, %r_x_chk, 8, %r_kbase;".into());
        } else {
            body.push(format!("add.u32 %r_tmp, %r_kbase, {atom_k_off};"));
            body.push("mad.lo.u32 %r_kcol, %r_x_chk, 8, %r_tmp;".into());
        }
        body.push("setp.lt.u32 %p_k_in, %r_kcol, %r_K;".into());
        body.push("shl.b32 %r_kbyte, %r_kcol, 1;".into());
        let n_iters = tile_m / x_rows_per_iter;
        let batch = 4u32.min(n_iters);
        let mut r_iter = 0u32;
        while r_iter < n_iters {
            let cur_batch = (n_iters - r_iter).min(batch);
            // Issue `cur_batch` (up to 4) independent 16B `ld.global.v4.b32` in flight before storing to SMEM,
            // hiding L2/HBM latency across rows without triggering `cp.async` needed-waits on multi-stage rings.
            for b in 0..cur_batch {
                let r_off = (r_iter + b) * x_rows_per_iter;
                if r_off == 0 {
                    body.push("mov.u32 %r_lr, %r_x_r0;".into());
                } else {
                    body.push(format!("add.u32 %r_lr, %r_x_r0, {r_off};"));
                }
                if has_gather {
                    body.push("shl.b32 %r_dst, %r_lr, 2;".into());
                    body.push("add.u32 %r_dst, %r_gath_base, %r_dst;".into());
                    body.push("ld.shared.u32 %r_src_row, [%r_dst];".into());
                    body.push("setp.ne.u32 %p_r_in, %r_src_row, 0xFFFFFFFF;".into());
                } else {
                    body.push("add.u32 %r_src_row, %r_arow, %r_lr;".into());
                    body.push("setp.lt.u32 %p_r_in, %r_src_row, %r_gend;".into());
                }
                body.push("and.pred %p_r_in, %p_r_in, %p_k_in;".into());
                body.push("selp.u32 %r_src_row, %r_src_row, 0, %p_r_in;".into());
                body.push("mul.wide.u32 %rd_ep_off, %r_src_row, %r_kbytes;".into());
                body.push("cvt.u64.u32 %rd_ep_ptr, %r_kbyte;".into());
                body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
                body.push("add.u64 %rd_ep_ptr, %rd_a, %rd_ep_off;".into());
                let (r0, r1, r2, r3) = (
                    format!("%b_xl{}", b * 4),
                    format!("%b_xl{}", b * 4 + 1),
                    format!("%b_xl{}", b * 4 + 2),
                    format!("%b_xl{}", b * 4 + 3),
                );
                body.push(format!("mov.b32 {r0}, 0; mov.b32 {r1}, 0; mov.b32 {r2}, 0; mov.b32 {r3}, 0;"));
                body.push(format!("@%p_r_in ld.global.v4.b32 {{{r0}, {r1}, {r2}, {r3}}}, [%rd_ep_ptr];"));
                body.push(format!("mad.lo.u32 %r_xdst{b}, %r_lr, {atom_bytes}, %r_x_c16;"));
                emit_tma_swizzle(&mut body, &format!("%r_xdst{b}"), "%r_tmp", layout.swizzle);
                body.push(format!("add.u32 %r_xdst{b}, %r_xbase, %r_xdst{b};"));
                if atom_smem_off > 0 {
                    body.push(format!("add.u32 %r_xdst{b}, %r_xdst{b}, {atom_smem_off};"));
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

    emit_wo_stage_advance(&mut body, stages, "L_X_K", true);
    body.push("L_X_K_END:".into());
    emit_role_tile_exit(&mut body, "X", plan.active_ctas);

    // ============================================================================================
    // ROLE 2: Warps 6..(6 + w_warps) — Pipelined Coalesced W Loader + Hardware Decoder (0 bank conf)
    // ============================================================================================
    body.push("L_ROLE_W:".into());
    body.push("ld.param.u64 %rd_w, [p_w];".into());
    body.push("cvta.to.global.u64 %rd_w, %rd_w;".into());
    body.push("ld.param.u64 %rd_sfb_all, [p_sfb];".into());
    body.push("cvta.to.global.u64 %rd_sfb_all, %rd_sfb_all;".into());
    if parted {
        body.push("ld.param.u64 %rd_w1, [p_w1];".into());
        body.push("cvta.to.global.u64 %rd_w1, %rd_w1;".into());
        body.push("ld.param.u64 %rd_sfb1_all, [p_sfb1];".into());
        body.push("cvta.to.global.u64 %rd_sfb1_all, %rd_sfb1_all;".into());
    }
    if is_nvfp4 {
        body.push("shr.u32 %r_wkbytes, %r_K, 1;".into());
    } else {
        body.push("mov.u32 %r_wkbytes, %r_K;".into());
    }
    body.push(format!("shr.u32 %r_kblks, %r_K, {block_shift};"));
    body.push("mul.wide.u32 %rd_w_stride, %r_N, %r_wkbytes;".into());
    body.push("mul.wide.u32 %rd_sf_stride, %r_N, %r_kblks;".into());
    body.push(format!("add.u32 %r_full_bars, %r_smem, {};", layout.full_bars_off));
    body.push(format!("add.u32 %r_empty_bars, %r_smem, {};", layout.empty_bars_off));
    body.push("sub.u32 %r_wtid, %r_tid, 192;".into());
    body.push("shr.u32 %r_wwarp, %r_wtid, 5;".into()); // 0..(w_warps - 1)
    body.push("and.b32 %r_wlane, %r_wtid, 31;".into());
    let rows_per_pass = w_warps * 8; // 32 for 4 W warps, 64 for 8 W warps
    let row_passes = tile_n / rows_per_pass; // 2 for both (64, 4w) and (128, 8w)
    let fast_nvfp4_k128 = is_nvfp4 && tile_k == 128 && req.k.is_multiple_of(32) && row_passes == 2;
    let packed_ring = super::plan::weight_only_tcgen05_uses_packed_ring(req, plan, facts);
    let async_packed_ring_k64 = packed_ring && tile_k == 64;
    let async_packed_ring_k128 = packed_ring && tile_k == 128;
    if async_packed_ring_k64 {
        // K=64 (`64×128×64`, 2 CTAs/SM): 2 threads/row (`wsub ∈ 0..1`) each own 32 contiguous NVFP4
        // elements (16 B codes + 2 B scales), covering all 128 rows in 1 pass at 8 W-warps.
        body.push("and.b32 %r_wsub, %r_wlane, 1;".into()); // 0..1 (2 threads/row)
        body.push("shr.u32 %r_wr0, %r_wlane, 1;".into()); // 0..15 (16 rows/warp)
        body.push("mad.lo.u32 %r_wr0, %r_wwarp, 16, %r_wr0;".into()); // 0..127 (8w)
    } else {
        body.push("and.b32 %r_wsub, %r_wlane, 3;".into()); // 0..3 (4 threads/row)
        body.push("shr.u32 %r_wr0, %r_wlane, 2;".into()); // 0..7 (8 rows/warp)
        body.push("mad.lo.u32 %r_wr0, %r_wwarp, 8, %r_wr0;".into()); // 0..(w_warps * 8 - 1)
    }
    if is_nvfp4 && is_bf16 {
        body.push("mov.b32 %b_pz, 0x80008000;".into());
    }
    if fast_nvfp4_k128 {
        // Each `wsub ∈ 0..3` owns 32 contiguous NVFP4 elements (16 B codes + 2 B scales):
        // `wsub 0,1` fill atom 0 (`+0`), `wsub 2,3` fill atom 1 (`+tile_n*128`) with swapped
        // 32-byte half-order so all 4 `st.shared.v4.b32` stores are strictly 0-bank-conflict.
        body.push("setp.ge.u32 %p_watom1, %r_wsub, 2;".into());
        body.push(format!("selp.u32 %r_watom_off, {}, 0, %p_watom1;", tile_n * atom_bytes));
        body.push("and.b32 %r_tmp, %r_wsub, 1;".into());
        body.push("shl.b32 %r_wcol0, %r_tmp, 6;".into()); // 0 or 64
        body.push("selp.u32 %r_tmp, 32, 0, %p_watom1;".into());
        body.push("add.u32 %r_wcol0, %r_wcol0, %r_tmp;".into()); // 0,64,32,96
        body.push("xor.b32 %r_wcol1, %r_wcol0, 32;".into());      // 32,96,0,64
    } else if async_packed_ring_k64 {
        // Single 128 B atom (`B128` swizzle): `wsub 0,1` write `0/32` and `64/96` with 0 bank conflicts.
        body.push("shl.b32 %r_wcol0, %r_wsub, 6;".into()); // 0 or 64
        body.push("xor.b32 %r_wcol1, %r_wcol0, 32;".into()); // 32 or 96
    }
    body.push("mov.u32 %r_stage, 0;".into());
    body.push("mov.u32 %r_par, 0;".into());
    if !packed_ring {
        emit_role_tile_enter(
            &mut body, "W", "L_REJOIN", req.groups, tile_m, out_tile_n, true, true, false, first, parted, false, false, 1,
        );
    }

    let elems_per_sub = atom_elems / 4; // 16 for B128, 8 for B64
    let chunks_per_sub = elems_per_sub / 8; // 2 for B128, 1 for B64
    let halves = if is_gated { 2u32 } else { 1u32 };
    let passes_per_half = row_passes / halves;
    let w_batch = if is_nvfp4 { passes_per_half.min(4) } else { passes_per_half.min(2) };
    let default_sc = if is_nvfp4 { 0u32 } else { 127u32 };
    let col_byte_shift = (chunks_per_sub * 16).trailing_zeros();

    let emit_wo_arrive_and_step_stage = |body: &mut Vec<String>, stages: u32| {
        body.push("fence.proxy.async.shared::cta;".into());
        body.push("add.u32 %r_bar, %r_full_bars, %r_boff;".into());
        body.push("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into());
        body.push("add.u32 %r_stage, %r_stage, 1;".into());
        body.push(format!("setp.eq.u32 %p_wrap, %r_stage, {stages};"));
        body.push("@%p_wrap mov.u32 %r_stage, 0;".into());
        body.push("@%p_wrap xor.b32 %r_par, %r_par, 1;".into());
    };
    // Shared NVFP4 hardware-decode helper: converts 1 packed 32-bit word (8 E2M1 codes) into
    // `%b_out0..%b_out3` (BF16x2 via unified `emit_nvfp4_hw_bf16x2_word`, or F16x2 via `sc_reg`).
    let emit_nvfp4_decode_word = |body: &mut Vec<String>, code_reg: &str, sc_reg: &str| {
        if is_bf16 {
            emit_nvfp4_hw_bf16x2_word(
                body,
                code_reg,
                ["%b8_0", "%b8_1", "%b8_2", "%b8_3"],
                ["%b_out0", "%b_out1", "%b_out2", "%b_out3"],
                Nvfp4HwRegs { tmp_a: "%b_h", tmp_b: "%b_sgn", ps: "%b_ps", pz: "%b_pz", lift_pk: None },
            );
        } else {
            body.push(format!("mov.b32 {{%b8_0, %b8_1, %b8_2, %b8_3}}, {code_reg};"));
            for j in 0..4u32 {
                let out_reg = format!("%b_out{j}");
                body.push(format!("cvt.rn.f16x2.e2m1x2 %b_h, %b8_{j};"));
                body.push("mov.b32 {%h0, %h1}, %b_h;".into());
                body.push("cvt.f32.f16 %f_w0, %h0;".into());
                body.push("cvt.f32.f16 %f_w1, %h1;".into());
                body.push(format!("mul.f32 %f_w0, %f_w0, {sc_reg};"));
                body.push(format!("mul.f32 %f_w1, %f_w1, {sc_reg};"));
                body.push(format!("cvt.rn.f16x2.f32 {out_reg}, %f_w1, %f_w0;"));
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
        body.push(format!("cvt.u16.u32 %uh0, {wb_reg};"));
        body.push("mov.b16 %h0, %uh0;".into());
        body.push("cvt.rn.f16x2.e4m3x2 %b_qf, %h0;".into());
        body.push("mov.b32 {%h0, %h1}, %b_qf;".into());
        let halves = if swap_on_atom1 {
            body.push("cvt.f32.f16 %f_w0, %h0;".into());
            body.push("cvt.f32.f16 %f_w1, %h1;".into());
            body.push("selp.f32 %f_sc, %f_w1, %f_w0, %p_watom1;".into());
            body.push("selp.f32 %f_sc1, %f_w0, %f_w1, %p_watom1;".into());
            body.push(format!("selp.b32 %b_wc0, {}, {}, %p_watom1;", codes[2], codes[0]));
            body.push(format!("selp.b32 %b_wc1, {}, {}, %p_watom1;", codes[3], codes[1]));
            body.push(format!("selp.b32 %b_wc2, {}, {}, %p_watom1;", codes[0], codes[2]));
            body.push(format!("selp.b32 %b_wc3, {}, {}, %p_watom1;", codes[1], codes[3]));
            [
                ("%f_sc", wst0, "%b_wc0", "%b_wc1"),
                ("%f_sc1", wst1, "%b_wc2", "%b_wc3"),
            ]
        } else {
            body.push("cvt.f32.f16 %f_sc, %h0;".into());
            body.push("cvt.f32.f16 %f_sc1, %h1;".into());
            [
                ("%f_sc", wst0, codes[0], codes[1]),
                ("%f_sc1", wst1, codes[2], codes[3]),
            ]
        };
        for (sc_reg, wst_reg, w_lo, w_hi) in halves {
            if is_bf16 {
                body.push(format!("mul.f32 %f_w0, {sc_reg}, 0f77800000;"));
                body.push("cvt.rn.bf16x2.f32 %b_ps, %f_w0, %f_w0;".into());
            }
            body.push(format!("add.u32 %r_dst, %r_x_r0, {wst_reg};"));
            for (ch, code_reg) in [(0u32, w_lo), (1u32, w_hi)] {
                emit_nvfp4_decode_word(body, code_reg, sc_reg);
                if ch == 1 {
                    body.push("xor.b32 %r_dst, %r_dst, 16;".into());
                }
                body.push("st.shared.v4.b32 [%r_dst], {%b_out0, %b_out1, %b_out2, %b_out3};".into());
            }
        }
    };
    // Tile-invariant swizzled SMEM store offsets for 2-pass K=128 NVFP4 paths.
    let emit_hoist_nvfp4_k128_wst = |body: &mut Vec<String>| {
        for pass in 0..2u32 {
            let lrow_off = pass * rows_per_pass;
            if lrow_off == 0 {
                body.push("mov.u32 %r_lr, %r_wr0;".into());
            } else {
                body.push(format!("add.u32 %r_lr, %r_wr0, {lrow_off};"));
            }
            let wst0 = format!("%r_wst{}", pass * 2);
            let wst1 = format!("%r_wst{}", pass * 2 + 1);
            body.push(format!("mad.lo.u32 {wst0}, %r_lr, {atom_bytes}, %r_wcol0;"));
            emit_tma_swizzle(body, &wst0, "%r_tmp", layout.swizzle);
            body.push(format!("mad.lo.u32 {wst1}, %r_lr, {atom_bytes}, %r_wcol1;"));
            emit_tma_swizzle(body, &wst1, "%r_tmp", layout.swizzle);
        }
    };
    // Per-tile global row-pointer hoist for 2-pass K=128 NVFP4 paths (`%rd_wptr*`, `%rd_sfptr*`, `%p_wr_in*`).
    let emit_hoist_nvfp4_k128_ptrs = |body: &mut Vec<String>| {
        for pass in 0..2u32 {
            let lrow_off = pass * rows_per_pass;
            let use_part1 = is_gated && parted && pass == 1;
            let w_base = if use_part1 { "%rd_wg1" } else { "%rd_wg" };
            let sf_base = if use_part1 { "%rd_sfb1" } else { "%rd_sfb" };
            if lrow_off == 0 {
                body.push("mov.u32 %r_lr, %r_wr0;".into());
            } else {
                body.push(format!("add.u32 %r_lr, %r_wr0, {lrow_off};"));
            }
            if is_gated {
                if pass == 0 {
                    body.push("add.u32 %r_wrow, %r_bcol, %r_lr;".into());
                    body.push(format!("setp.lt.u32 %p_wr_in{pass}, %r_wrow, %r_ldo;"));
                } else {
                    let rel = tile_n / 2;
                    body.push(format!("sub.u32 %r_tmp, %r_lr, {rel};"));
                    body.push("add.u32 %r_tmp, %r_bcol, %r_tmp;".into());
                    body.push(format!("setp.lt.u32 %p_wr_in{pass}, %r_tmp, %r_ldo;"));
                    if parted {
                        body.push("mov.u32 %r_wrow, %r_tmp;".into());
                    } else {
                        body.push("add.u32 %r_wrow, %r_tmp, %r_ldo;".into());
                    }
                }
            } else {
                body.push("add.u32 %r_wrow, %r_bcol, %r_lr;".into());
                body.push(format!("setp.lt.u32 %p_wr_in{pass}, %r_wrow, %r_N;"));
            }
            body.push(format!("selp.u32 %r_wrow, %r_wrow, 0, %p_wr_in{pass};"));
            body.push("mul.wide.u32 %rd_ep_off, %r_wrow, %r_wkbytes;".into());
            body.push("shl.b32 %r_tmp, %r_wsub, 4;".into());
            body.push("cvt.u64.u32 %rd_ep_ptr, %r_tmp;".into());
            body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
            body.push(format!("add.u64 %rd_wptr{pass}, {w_base}, %rd_ep_off;"));
            body.push("mul.wide.u32 %rd_ep_off, %r_wrow, %r_kblks;".into());
            body.push("shl.b32 %r_tmp, %r_wsub, 1;".into());
            body.push("cvt.u64.u32 %rd_ep_ptr, %r_tmp;".into());
            body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
            body.push(format!("add.u64 %rd_sfptr{pass}, {sf_base}, %rd_ep_off;"));
        }
    };
    if async_packed_ring_k64 || async_packed_ring_k128 {
        // Cross-tile pipelined asynchronous multi-stage `cp.async` packed-W + scale SMEM ring
        // (8 W-warps, `passes = 1` for K=64 / `2` for K=128, 0 live prefetch regs, 0 bank conflicts).
        // Prefetches seamlessly across expert tile boundaries without per-tile `cp.async.wait_group 0`
        // drains, keeping `p_stages - 1` K-steps in flight across the entire persistent tile stream.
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
        let gw = bank_group(first);

        // 1. Tile-invariant SMEM addressing (`%r_wst*`, `%p_watom1`, `%p_wsc_even`, packed ring offsets).
        if is_k64 {
            if is_gated {
                let half = tile_n / 2;
                body.push(format!("setp.ge.u32 %p_watom1, %r_wr0, {half};"));
            }
            body.push(format!("mad.lo.u32 %r_wst0, %r_wr0, {atom_bytes}, %r_wcol0;"));
            emit_tma_swizzle(&mut body, "%r_wst0", "%r_tmp", layout.swizzle);
            body.push(format!("mad.lo.u32 %r_wst1, %r_wr0, {atom_bytes}, %r_wcol1;"));
            emit_tma_swizzle(&mut body, "%r_wst1", "%r_tmp", layout.swizzle);
            body.push("setp.eq.u32 %p_wsc_even, %r_wsub, 0;".into());
        } else {
            emit_hoist_nvfp4_k128_wst(&mut body);
            body.push("and.b32 %r_tmp, %r_wsub, 1;".into());
            body.push("setp.eq.u32 %p_wsc_even, %r_tmp, 0;".into());
        }
        body.push(format!("add.u32 %r_pbase, %r_smem, {};", layout.packed_off));
        body.push("shl.b32 %r_pc_toff, %r_wtid, 4;".into());
        body.push(format!("shl.b32 %r_ps_toff, %r_wr0, {};", sf_step_bytes.trailing_zeros()));
        body.push("shl.b32 %r_tmp, %r_wsub, 1;".into());
        body.push("add.u32 %r_ps_toff, %r_ps_toff, %r_tmp;".into());
        body.push(format!("add.u32 %r_ps_toff, %r_ps_toff, {scale_off};"));

        // 2. Exit immediately if this CTA owns 0 tiles; otherwise flatten all assigned tiles into
        //    one continuous `%r_w_total_k = cta_tiles * %r_kt` stream (`%r_my_tile` is producer cursor).
        body.push("mov.u32 %r_my_tile, %r_cx;".into());
        body.push("setp.ge.u32 %p_tdone, %r_my_tile, %r_total_tiles;".into());
        body.push("@%p_tdone bra L_REJOIN;".into());
        body.push("sub.u32 %r_tmp, %r_total_tiles, 1;".into());
        body.push("sub.u32 %r_tmp, %r_tmp, %r_cx;".into());
        body.push(format!("div.u32 %r_tmp, %r_tmp, {};", plan.active_ctas));
        body.push("add.u32 %r_tmp, %r_tmp, 1;".into());
        body.push("mul.lo.u32 %r_w_total_k, %r_tmp, %r_kt;".into());
        body.push(format!("add.u32 %r_w_end_k, %r_w_total_k, {};", p_stages - 1));
        body.push("mov.u32 %r_pk, %r_kt;".into());
        body.push("mov.u32 %r_pslot_w, 0;".into());
        body.push("mov.u32 %r_pslot_r, 0;".into());
        body.push("mov.u32 %r_kidx, 0;".into());

        body.push("L_W_K:".into());
        body.push("setp.ge.u32 %p_kdone, %r_kidx, %r_w_end_k;".into());
        body.push("@%p_kdone bra L_W_K_END;".into());

        // Producer: issue next packed K-step, seamlessly advancing to the next expert tile when
        // `%r_pk == %r_kt`; tail steps (`%r_kidx >= %r_w_total_k`) commit empty groups to drain.
        body.push("setp.lt.u32 %p_v, %r_kidx, %r_w_total_k;".into());
        body.push("@!%p_v bra L_W_ISS_SKIP;".into());
        body.push("setp.lt.u32 %p_v, %r_pk, %r_kt;".into());
        body.push("@%p_v bra L_W_HOIST_DONE;".into());
        emit_expert_bsearch_smem(&mut body, req.groups);
        emit_bank_group(&mut body, first);
        body.push(format!("cvt.u64.u32 %rd_ep_off, {gw};"));
        body.push("mul.lo.u64 %rd_ep_off, %rd_ep_off, %rd_w_stride;".into());
        body.push("add.u64 %rd_wg, %rd_w, %rd_ep_off;".into());
        if parted {
            body.push("add.u64 %rd_wg1, %rd_w1, %rd_ep_off;".into());
        }
        body.push(format!("cvt.u64.u32 %rd_ep_off, {gw};"));
        body.push("mul.lo.u64 %rd_ep_off, %rd_ep_off, %rd_sf_stride;".into());
        body.push("add.u64 %rd_sfb, %rd_sfb_all, %rd_ep_off;".into());
        if parted {
            body.push("add.u64 %rd_sfb1, %rd_sfb1_all, %rd_ep_off;".into());
        }
        body.push("sub.u32 %r_ltile, %r_my_tile, %r_gtile_base;".into());
        body.push("rem.u32 %r_nt, %r_ltile, %r_tn;".into());
        body.push(format!("mul.lo.u32 %r_bcol, %r_nt, {out_tile_n};"));
        if is_k64 {
            if is_gated {
                let half = tile_n / 2;
                body.push(format!("sub.u32 %r_tmp, %r_wr0, {half};"));
                body.push("selp.u32 %r_lr, %r_tmp, %r_wr0, %p_watom1;".into());
                body.push("add.u32 %r_tmp, %r_bcol, %r_lr;".into());
                body.push("setp.lt.u32 %p_wr_in0, %r_tmp, %r_ldo;".into());
                if parted {
                    body.push("mov.u32 %r_wrow, %r_tmp;".into());
                    body.push("selp.b64 %rd_wbase0, %rd_wg1, %rd_wg, %p_watom1;".into());
                    body.push("selp.b64 %rd_sfbase0, %rd_sfb1, %rd_sfb, %p_watom1;".into());
                } else {
                    body.push("add.u32 %r_lr, %r_tmp, %r_ldo;".into());
                    body.push("selp.u32 %r_wrow, %r_lr, %r_tmp, %p_watom1;".into());
                    body.push("mov.b64 %rd_wbase0, %rd_wg;".into());
                    body.push("mov.b64 %rd_sfbase0, %rd_sfb;".into());
                }
            } else {
                body.push("add.u32 %r_wrow, %r_bcol, %r_wr0;".into());
                body.push("setp.lt.u32 %p_wr_in0, %r_wrow, %r_N;".into());
                body.push("mov.b64 %rd_wbase0, %rd_wg;".into());
                body.push("mov.b64 %rd_sfbase0, %rd_sfb;".into());
            }
            body.push("selp.u32 %r_wrow, %r_wrow, 0, %p_wr_in0;".into());
            body.push("mul.wide.u32 %rd_ep_off, %r_wrow, %r_wkbytes;".into());
            body.push("shl.b32 %r_tmp, %r_wsub, 4;".into());
            body.push("cvt.u64.u32 %rd_ep_ptr, %r_tmp;".into());
            body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
            body.push("add.u64 %rd_wptr0, %rd_wbase0, %rd_ep_off;".into());
            body.push("mul.wide.u32 %rd_ep_off, %r_wrow, %r_kblks;".into());
            body.push("shl.b32 %r_tmp, %r_wsub, 1;".into());
            body.push("cvt.u64.u32 %rd_ep_ptr, %r_tmp;".into());
            body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
            body.push("add.u64 %rd_sfptr0, %rd_sfbase0, %rd_ep_off;".into());
        } else {
            emit_hoist_nvfp4_k128_ptrs(&mut body);
        }
        body.push(format!("add.u32 %r_my_tile, %r_my_tile, {};", plan.active_ctas));
        body.push("mov.u32 %r_pk, 0;".into());
        body.push("L_W_HOIST_DONE:".into());

        body.push(format!("mad.lo.u32 %r_pslot_base, %r_pslot_w, {p_slot_bytes}, %r_pbase;"));
        body.push(format!("shl.b32 %r_kbase, %r_pk, {k_shift};"));
        body.push("mad.lo.u32 %r_kcol, %r_wsub, 32, %r_kbase;".into());
        body.push("setp.lt.u32 %p_k_in, %r_kcol, %r_K;".into());
        for pass in 0..passes {
            let (w_base, sf_base) = if is_k64 {
                ("%rd_wbase0", "%rd_sfbase0")
            } else if is_gated && parted && pass == 1 {
                ("%rd_wg1", "%rd_sfb1")
            } else {
                ("%rd_wg", "%rd_sfb")
            };
            body.push(format!("and.pred %p_r_in, %p_wr_in{pass}, %p_k_in;"));
            body.push(format!("selp.b64 %rd_ep_ptr, %rd_wptr{pass}, {w_base}, %p_r_in;"));
            body.push("add.u32 %r_dst, %r_pslot_base, %r_pc_toff;".into());
            if pass > 0 {
                body.push(format!("add.u32 %r_dst, %r_dst, {};", pass * pass_c_bytes));
            }
            body.push("selp.u32 %r_zbytes, 16, 0, %p_r_in;".into());
            body.push("cp.async.cg.shared.global [%r_dst], [%rd_ep_ptr], 16, %r_zbytes;".into());
            body.push(format!("add.u64 %rd_wptr{pass}, %rd_wptr{pass}, {w_step_bytes};"));
            body.push(format!("selp.b64 %rd_ep_ptr, %rd_sfptr{pass}, {sf_base}, %p_r_in;"));
            body.push("add.u32 %r_dst, %r_pslot_base, %r_ps_toff;".into());
            if pass > 0 {
                body.push(format!("add.u32 %r_dst, %r_dst, {};", pass * pass_s_bytes));
            }
            body.push("selp.u32 %r_zbytes, 4, 0, %p_r_in;".into());
            body.push("@%p_wsc_even cp.async.ca.shared.global [%r_dst], [%rd_ep_ptr], 4, %r_zbytes;".into());
            body.push(format!("add.u64 %rd_sfptr{pass}, %rd_sfptr{pass}, {sf_step_bytes};"));
        }
        body.push("add.u32 %r_pslot_w, %r_pslot_w, 1;".into());
        body.push(format!("setp.eq.u32 %p_wrap, %r_pslot_w, {p_stages};"));
        body.push("@%p_wrap mov.u32 %r_pslot_w, 0;".into());
        body.push("add.u32 %r_pk, %r_pk, 1;".into());
        body.push("L_W_ISS_SKIP:".into());
        body.push("cp.async.commit_group;".into());

        // Consumer: once `p_stages - 1` prefill steps are in flight, wait on the oldest slot,
        // decode into mainloop SMEM, and advance full/empty stage barrier parity across all tiles.
        body.push(format!("setp.lt.u32 %p_v, %r_kidx, {};", p_stages - 1));
        body.push("@%p_v bra L_W_STEP_NEXT;".into());
        body.push(format!("cp.async.wait_group {};", p_stages - 1));
        body.push("bar.warp.sync 0xffffffff;".into());

        emit_wo_stage_wait_empty(&mut body, "W", stage_stride);
        if layout.w_off == 0 {
            if is_k64 {
                body.push("mov.u32 %r_x_r0, %r_sbase;".into());
            } else {
                body.push("add.u32 %r_x_r0, %r_sbase, %r_watom_off;".into());
            }
        } else {
            body.push(format!("add.u32 %r_x_r0, %r_sbase, {};", layout.w_off));
            if !is_k64 {
                body.push("add.u32 %r_x_r0, %r_x_r0, %r_watom_off;".into());
            }
        }
        body.push(format!("mad.lo.u32 %r_pslot_base, %r_pslot_r, {p_slot_bytes}, %r_pbase;"));
        for pass in 0..passes {
            body.push("add.u32 %r_dst, %r_pslot_base, %r_ps_toff;".into());
            if pass > 0 {
                body.push(format!("add.u32 %r_dst, %r_dst, {};", pass * pass_s_bytes));
            }
            body.push("ld.shared.u16 %r_wb0, [%r_dst];".into());
            body.push("add.u32 %r_dst, %r_pslot_base, %r_pc_toff;".into());
            if pass > 0 {
                body.push(format!("add.u32 %r_dst, %r_dst, {};", pass * pass_c_bytes));
            }
            body.push("ld.shared.v4.b32 {%b_xl0, %b_xl1, %b_xl2, %b_xl3}, [%r_dst];".into());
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
        body.push("bar.warp.sync 0xffffffff;".into());
        emit_wo_arrive_and_step_stage(&mut body, stages);
        body.push("add.u32 %r_pslot_r, %r_pslot_r, 1;".into());
        body.push(format!("setp.eq.u32 %p_wrap, %r_pslot_r, {p_stages};"));
        body.push("@%p_wrap mov.u32 %r_pslot_r, 0;".into());

        body.push("L_W_STEP_NEXT:".into());
        body.push("add.u32 %r_kidx, %r_kidx, 1;".into());
        body.push("bra L_W_K;".into());
        body.push("L_W_K_END:".into());
        body.push("cp.async.wait_group 0;".into());
        body.push("bar.warp.sync 0xffffffff;".into());
        body.push("bra L_REJOIN;".into());
    } else if fast_nvfp4_k128 {
        // Cross-K-step double-buffered 128-bit W loader + hoisted dual-scale hardware NVFP4 K=128 decoder.
        emit_hoist_nvfp4_k128_wst(&mut body);
        emit_hoist_nvfp4_k128_ptrs(&mut body);
        let emit_load_slot = |body: &mut Vec<String>, slot: u32, kbase_reg: &str| {
            let reg_off = slot * 2;
            let xl_off = slot * 8;
            body.push(format!("mad.lo.u32 %r_kcol, %r_wsub, 32, {kbase_reg};"));
            body.push("setp.lt.u32 %p_k_in, %r_kcol, %r_K;".into());
            let wb_reg = format!("%r_wb{reg_off}");
            let (c0, c1, c2, c3) = (
                format!("%b_xl{xl_off}"),
                format!("%b_xl{}", xl_off + 1),
                format!("%b_xl{}", xl_off + 2),
                format!("%b_xl{}", xl_off + 3),
            );
            body.push(format!("and.pred %p_r_in, %p_wr_in{slot}, %p_k_in;"));
            body.push(format!("mov.u32 {wb_reg}, 0;"));
            body.push(format!("@%p_r_in ld.global.u16 {wb_reg}, [%rd_sfptr{slot}];"));
            body.push(format!("mov.b32 {c0}, 0; mov.b32 {c1}, 0; mov.b32 {c2}, 0; mov.b32 {c3}, 0;"));
            body.push(format!("@%p_r_in ld.global.v4.b32 {{{c0}, {c1}, {c2}, {c3}}}, [%rd_wptr{slot}];"));
            body.push(format!("add.u64 %rd_sfptr{slot}, %rd_sfptr{slot}, 8;"));
            body.push(format!("add.u64 %rd_wptr{slot}, %rd_wptr{slot}, 64;"));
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

        body.push("mov.u32 %r_kidx, 0;".into());
        body.push("setp.ge.u32 %p_kdone, %r_kidx, %r_kt;".into());
        body.push("@%p_kdone bra L_W_K_END;".into());
        body.push("mov.u32 %r_kbase, 0;".into());
        emit_load_slot(&mut body, 0, "%r_kbase");

        body.push("L_W_K:".into());
        emit_load_slot(&mut body, 1, "%r_kbase");
        emit_wo_stage_wait_empty(&mut body, "W", stage_stride);
        if layout.w_off == 0 {
            body.push("add.u32 %r_x_r0, %r_sbase, %r_watom_off;".into());
        } else {
            body.push(format!("add.u32 %r_x_r0, %r_sbase, {};", layout.w_off));
            body.push("add.u32 %r_x_r0, %r_x_r0, %r_watom_off;".into());
        }
        emit_decode_slot(&mut body, 0);
        body.push("add.u32 %r_tmp, %r_kidx, 1;".into());
        body.push("setp.lt.u32 %p_v, %r_tmp, %r_kt;".into());
        body.push("@!%p_v bra L_W_NO_PREF;".into());
        body.push(format!("add.u32 %r_kbase_next, %r_kbase, {tile_k};"));
        emit_load_slot(&mut body, 0, "%r_kbase_next");
        body.push("L_W_NO_PREF:".into());
        emit_decode_slot(&mut body, 1);

        emit_wo_arrive_and_step_stage(&mut body, stages);
        body.push("add.u32 %r_kidx, %r_kidx, 1;".into());
        body.push(format!("add.u32 %r_kbase, %r_kbase, {tile_k};"));
        body.push("setp.lt.u32 %p_kdone, %r_kidx, %r_kt;".into());
        body.push("@%p_kdone bra L_W_K;".into());
        body.push("L_W_K_END:".into());
    } else {
        body.push("mov.u32 %r_kidx, 0;".into());
        body.push("L_W_K:".into());
        body.push("setp.ge.u32 %p_kdone, %r_kidx, %r_kt;".into());
        body.push("@%p_kdone bra L_W_K_END;".into());
        emit_wo_stage_wait_empty(&mut body, "W", stage_stride);
        body.push(format!("mul.lo.u32 %r_kbase, %r_kidx, {tile_k};"));

        // Runtime atom loop (`%r_x_chk` = atom index, `%r_x_r0` = atom SMEM base) keeps code compact
        // and register count <= 96 (`0 B` spill at `minnctapersm = 2`, 320 threads = 8 W-warps/SM).
        body.push("mov.u32 %r_x_chk, 0;".into());
        body.push(if layout.w_off == 0 {
            "mov.u32 %r_x_r0, %r_sbase;".into()
        } else {
            format!("add.u32 %r_x_r0, %r_sbase, {};", layout.w_off)
        });
        body.push("L_W_ATOM:".into());
        body.push(format!("setp.ge.u32 %p_v, %r_x_chk, {num_atoms};"));
        body.push("@%p_v bra L_W_ATOM_END;".into());
        body.push(format!("mad.lo.u32 %r_tmp, %r_x_chk, {atom_elems}, %r_kbase;"));
        body.push(format!("mad.lo.u32 %r_kcol, %r_wsub, {elems_per_sub}, %r_tmp;"));
        body.push("setp.lt.u32 %p_k_in, %r_kcol, %r_K;".into());
        if is_nvfp4 {
            body.push("shr.u32 %r_kbyte, %r_kcol, 1;".into());
        } else {
            body.push("mov.u32 %r_kbyte, %r_kcol;".into());
        }
        body.push(format!("shr.u32 %r_kblk, %r_kcol, {block_shift};"));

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
                        body.push(format!("mov.u32 {lr_reg}, %r_wr0;"));
                    } else {
                        body.push(format!("add.u32 {lr_reg}, %r_wr0, {lrow_off};"));
                    }
                    if is_gated {
                        if half == 0 {
                            body.push(format!("add.u32 %r_wrow, %r_bcol, {lr_reg};"));
                            body.push("setp.lt.u32 %p_r_in, %r_wrow, %r_ldo;".into());
                        } else {
                            let rel = tile_n / 2;
                            body.push(format!("sub.u32 %r_tmp, {lr_reg}, {rel};"));
                            body.push("add.u32 %r_tmp, %r_bcol, %r_tmp;".into());
                            body.push("setp.lt.u32 %p_r_in, %r_tmp, %r_ldo;".into());
                            if parted {
                                body.push("mov.u32 %r_wrow, %r_tmp;".into());
                            } else {
                                body.push("add.u32 %r_wrow, %r_tmp, %r_ldo;".into());
                            }
                        }
                    } else {
                        body.push(format!("add.u32 %r_wrow, %r_bcol, {lr_reg};"));
                        body.push("setp.lt.u32 %p_r_in, %r_wrow, %r_N;".into());
                    }
                    body.push("and.pred %p_r_in, %p_r_in, %p_k_in;".into());
                    body.push("selp.u32 %r_wrow, %r_wrow, 0, %p_r_in;".into());

                    // Scale byte load into `%r_wb{b}`.
                    let wb_reg = format!("%r_wb{b}");
                    body.push("mul.wide.u32 %rd_ep_off, %r_wrow, %r_kblks;".into());
                    body.push("cvt.u64.u32 %rd_ep_ptr, %r_kblk;".into());
                    body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
                    body.push(format!("add.u64 %rd_ep_ptr, {sf_base}, %rd_ep_off;"));
                    body.push(format!("mov.u32 {wb_reg}, {default_sc};"));
                    body.push(format!("@%p_r_in ld.global.u8 {wb_reg}, [%rd_ep_ptr];"));

                    // Packed code load into `%b_xl*`.
                    body.push("mul.wide.u32 %rd_ep_off, %r_wrow, %r_wkbytes;".into());
                    body.push("cvt.u64.u32 %rd_ep_ptr, %r_kbyte;".into());
                    body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
                    body.push(format!("add.u64 %rd_ep_ptr, {w_base}, %rd_ep_off;"));
                    if is_nvfp4 {
                        if chunks_per_sub == 2 {
                            let (c0, c1) = (format!("%b_xl{}", b * 2), format!("%b_xl{}", b * 2 + 1));
                            body.push(format!("mov.b32 {c0}, 0; mov.b32 {c1}, 0;"));
                            body.push(format!("@%p_r_in ld.global.v2.b32 {{{c0}, {c1}}}, [%rd_ep_ptr];"));
                        } else {
                            let c0 = format!("%b_xl{b}");
                            body.push(format!("mov.b32 {c0}, 0;"));
                            body.push(format!("@%p_r_in ld.global.b32 {c0}, [%rd_ep_ptr];"));
                        }
                    } else if chunks_per_sub == 2 {
                        let base = b * 4;
                        let (c0, c1, c2, c3) = (
                            format!("%b_xl{base}"),
                            format!("%b_xl{}", base + 1),
                            format!("%b_xl{}", base + 2),
                            format!("%b_xl{}", base + 3),
                        );
                        body.push(format!("mov.b32 {c0}, 0; mov.b32 {c1}, 0; mov.b32 {c2}, 0; mov.b32 {c3}, 0;"));
                        body.push(format!("@%p_r_in ld.global.v4.b32 {{{c0}, {c1}, {c2}, {c3}}}, [%rd_ep_ptr];"));
                    } else {
                        let base = b * 2;
                        let (c0, c1) = (format!("%b_xl{base}"), format!("%b_xl{}", base + 1));
                        body.push(format!("mov.b32 {c0}, 0; mov.b32 {c1}, 0;"));
                        body.push(format!("@%p_r_in ld.global.v2.b32 {{{c0}, {c1}}}, [%rd_ep_ptr];"));
                    }
                }

                // Phase 2: hardware-decode each batched row and store 16B swizzled vectors into SMEM.
                for b in 0..cur_batch {
                    let lr_reg = format!("%r_xdst{b}");
                    let wb_reg = format!("%r_wb{b}");
                    let emit_store_chunk = |body: &mut Vec<String>, ch: u32| {
                        body.push(format!("shl.b32 %r_tmp, %r_wsub, {col_byte_shift};"));
                        if ch > 0 {
                            body.push(format!("add.u32 %r_tmp, %r_tmp, {};", ch * 16));
                        }
                        body.push(format!("mad.lo.u32 %r_dst, {lr_reg}, {atom_bytes}, %r_tmp;"));
                        emit_tma_swizzle(body, "%r_dst", "%r_tmp", layout.swizzle);
                        body.push("add.u32 %r_dst, %r_x_r0, %r_dst;".into());
                        body.push("st.shared.v4.b32 [%r_dst], {%b_out0, %b_out1, %b_out2, %b_out3};".into());
                    };
                    if is_nvfp4 {
                        body.push(format!("cvt.u16.u32 %uh0, {wb_reg};"));
                        body.push("mov.b16 %h0, %uh0;".into());
                        body.push("cvt.rn.f16x2.e4m3x2 %b_qf, %h0;".into());
                        body.push("mov.b32 {%h0, %h1}, %b_qf;".into());
                        body.push("cvt.f32.f16 %f_sc, %h0;".into());
                        if is_bf16 {
                            body.push("mul.f32 %f_sc, %f_sc, 0f77800000;".into());
                            body.push("cvt.rn.bf16x2.f32 %b_ps, %f_sc, %f_sc;".into());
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
                        let pack_op = if is_bf16 { "cvt.rn.bf16x2.f32" } else { "cvt.rn.f16x2.f32" };
                        let reg_base = if chunks_per_sub == 2 { b * 4 } else { b * 2 };
                        for ch in 0..chunks_per_sub {
                            for w_in_ch in 0..2u32 {
                                let wc = reg_base + ch * 2 + w_in_ch;
                                let out_base = w_in_ch * 2;
                                body.push(format!("mov.b32 {{%h0, %h1}}, %b_xl{wc};"));
                                for (half_reg, out_idx) in [("%h0", out_base), ("%h1", out_base + 1)] {
                                    body.push(format!("cvt.rn.f16x2.e4m3x2 %b_qf, {half_reg};"));
                                    body.push("mov.b32 {%h2, %h3}, %b_qf;".into());
                                    body.push("cvt.f32.f16 %f_w0, %h2;".into());
                                    body.push("cvt.f32.f16 %f_w1, %h3;".into());
                                    body.push("mul.f32 %f_w0, %f_w0, %f_sc;".into());
                                    body.push("mul.f32 %f_w1, %f_w1, %f_sc;".into());
                                    body.push(format!("{pack_op} %b_out{out_idx}, %f_w1, %f_w0;"));
                                }
                            }
                            emit_store_chunk(&mut body, ch);
                        }
                    }
                }
                p += cur_batch;
            }
        }
        body.push(format!("add.u32 %r_x_r0, %r_x_r0, {};", tile_n * atom_bytes));
        body.push("add.u32 %r_x_chk, %r_x_chk, 1;".into());
        body.push("bra L_W_ATOM;".into());
        body.push("L_W_ATOM_END:".into());

        emit_wo_stage_advance(&mut body, stages, "L_W_K", true);
        body.push("L_W_K_END:".into());
    }
    if !packed_ring {
        emit_role_tile_exit(&mut body, "W", plan.active_ctas);
    }

    // ============================================================================================
    // ROLE 3: Warp 5 (threads 160..191, lane 0) — tcgen05.mma.cta_group::1 Issuer + TMEM Drain
    // ============================================================================================
    body.push("L_ROLE_MMA:".into());
    body.push("setp.eq.u32 %p_l0, %r_lane, 0;".into());
    body.push("@!%p_l0 bra L_REJOIN;".into());
    body.push(format!("add.u32 %r_full_bars, %r_smem, {};", layout.full_bars_off));
    body.push(format!("add.u32 %r_empty_bars, %r_smem, {};", layout.empty_bars_off));
    body.push(format!("add.u32 %r_tfull_bars, %r_smem, {};", layout.tfull_bars_off));
    body.push(format!("add.u32 %r_tempty_bars, %r_smem, {};", layout.tempty_bars_off));
    body.push("ld.shared.u32 %r_tmem_base, [%r_taddr];".into());
    body.push("mov.u32 %r_stage, 0;".into());
    body.push("mov.u32 %r_par, 0;".into());
    body.push("mov.u32 %r_turn, 0;".into());
    body.push("mov.u32 %r_tpar, 0;".into());
    body.push("mov.u32 %r_tcnt, 0;".into());
    body.push(format!("mov.u32 %r_idesc, {idesc};"));
    emit_role_tile_enter(
        &mut body, "MMA", "L_MMA_DRAIN", req.groups, tile_m, out_tile_n, false, false, false, first, parted, false, false, 1,
    );

    // Wait for epilogue to finish draining this TMEM turn before overwriting it.
    body.push("shl.b32 %r_boff, %r_turn, 3;".into());
    body.push("add.u32 %r_bar, %r_tempty_bars, %r_boff;".into());
    body.push("xor.b32 %r_epar, %r_tpar, 1;".into());
    body.push("L_MMA_SPIN_TE:".into());
    body.push("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_wait, [%r_bar], %r_epar;".into());
    body.push("@!%p_wait bra L_MMA_SPIN_TE;".into());
    body.push("tcgen05.fence::after_thread_sync;".into());
    body.push(format!("mad.lo.u32 %r_tmem_cur, %r_turn, {turn_stride}, %r_tmem_base;"));

    body.push("mov.u32 %r_kidx, 0;".into());
    body.push("L_MMA_K:".into());
    body.push("setp.ge.u32 %p_kdone, %r_kidx, %r_kt;".into());
    body.push("@%p_kdone bra L_MMA_TILE_END;".into());

    body.push("shl.b32 %r_boff, %r_stage, 3;".into());
    body.push("add.u32 %r_bar, %r_full_bars, %r_boff;".into());
    body.push("L_MMA_SPIN_F:".into());
    body.push("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_wait, [%r_bar], %r_par;".into());
    body.push("@!%p_wait bra L_MMA_SPIN_F;".into());
    body.push("tcgen05.fence::after_thread_sync;".into());

    body.push(format!("mad.lo.u32 %r_sbase, %r_stage, {stage_stride}, %r_smem;"));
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
                body.push("setp.ne.u32 %p_acc, %r_kidx, 0;".into());
            } else if ks == 1 {
                body.push("setp.eq.u32 %p_acc, %r_kidx, %r_kidx;".into());
            }
            body.push(format!(
                "tcgen05.mma.cta_group::1.{tc_kind} [%r_tmem_cur], {da}, {db}, %r_idesc, %p_acc;"
            ));
        },
    );

    body.push("add.u32 %r_bar, %r_empty_bars, %r_boff;".into());
    body.push("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r_bar];".into());
    body.push("add.u32 %r_tmp, %r_kidx, 1;".into());
    body.push("setp.eq.u32 %p_last_k, %r_tmp, %r_kt;".into());
    body.push("@!%p_last_k bra L_MMA_K_NEXT;".into());
    body.push("shl.b32 %r_tmp, %r_turn, 3;".into());
    body.push("add.u32 %r_bar, %r_tfull_bars, %r_tmp;".into());
    body.push("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r_bar];".into());

    body.push("L_MMA_K_NEXT:".into());
    emit_wo_stage_advance(&mut body, stages, "L_MMA_K", false);

    body.push("L_MMA_TILE_END:".into());
    body.push("add.u32 %r_tcnt, %r_tcnt, 1;".into());
    const _: () = assert!(WEIGHT_ONLY_TMEM_TURNS == 2);
    body.push(format!("xor.b32 %r_turn, %r_turn, {};", WEIGHT_ONLY_TMEM_TURNS - 1));
    body.push("setp.eq.u32 %p_wrap, %r_turn, 0;".into());
    body.push("@%p_wrap xor.b32 %r_tpar, %r_tpar, 1;".into());
    emit_role_tile_exit(&mut body, "MMA", plan.active_ctas);

    // Drain outstanding TMEM turns before `L_REJOIN` / `tcgen05.dealloc`.
    body.push("L_MMA_DRAIN:".into());
    body.push(format!("setp.gt.u32 %p_wait_t, %r_tcnt, {WEIGHT_ONLY_TMEM_TURNS};"));
    body.push(format!("sub.u32 %r_di, %r_tcnt, {WEIGHT_ONLY_TMEM_TURNS};"));
    body.push("selp.u32 %r_di, %r_di, 0, %p_wait_t;".into());
    body.push("L_MMA_DRAIN_LOOP:".into());
    body.push("setp.ge.u32 %p_kdone, %r_di, %r_tcnt;".into());
    body.push("@%p_kdone bra L_REJOIN;".into());
    body.push(format!("and.b32 %r_tmp, %r_di, {};", WEIGHT_ONLY_TMEM_TURNS - 1));
    body.push(format!("shr.u32 %r_epar, %r_di, {};", WEIGHT_ONLY_TMEM_TURNS.trailing_zeros()));
    body.push("and.b32 %r_epar, %r_epar, 1;".into());
    body.push("shl.b32 %r_tmp, %r_tmp, 3;".into());
    body.push("add.u32 %r_bar, %r_tempty_bars, %r_tmp;".into());
    body.push("L_MMA_DRAIN_SPIN:".into());
    body.push("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_wait, [%r_bar], %r_epar;".into());
    body.push("@!%p_wait bra L_MMA_DRAIN_SPIN;".into());
    body.push("add.u32 %r_di, %r_di, 1;".into());
    body.push("bra L_MMA_DRAIN_LOOP;".into());

    // ============================================================================================
    // ROLE 4: Warps 0..3 (threads 0..127) — TMEM Load + SMEM Transpose + Coalesced Epilogue
    // ============================================================================================
    emit_tcgen05_was_a_epilogue_and_tail(
        &mut body,
        spec,
        plan,
        call,
        WasAEpilogueCfg {
            tile_m,
            tile_n,
            out_tile_n,
            ep_rows: layout.ep_rows,
            ep_off: layout.ep_off,
            tfull_bars_off: layout.tfull_bars_off,
            tempty_bars_off: layout.tempty_bars_off,
            tmem_columns: layout.tmem_columns,
            parted,
            cta_group: 1,
        },
    );

    let mut reg_decls = vec![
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
                "%b_qf", "%b_h", "%b_sgn", "%b_ps", "%b_pz",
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
                "%r_w_total_k", "%r_w_end_k",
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
        PtxRegDecl::bank(PtxType::F32, "%f", layout.ep_rows.min(16)),
        PtxRegDecl::named(
            PtxType::F32,
            &[
                "%f_sc", "%f_sc1", "%f_w0", "%f_w1", "%f_v0", "%f_v1", "%f_ab_ts", "%f_ep_tmp",
                "%f_ep_tmp2", "%f_sig_tmp", "%f_one_m_sig", "%f_hk_x2", "%f_hk_t0", "%f_hk_t1",
                "%f_hk_sig",
            ],
        ),
    ];
    if first {
        reg_decls.extend(first_registers());
    }
    if call.scatter {
        reg_decls.extend(scatter_registers());
    }

    PtxKernel {
        name: kernel_name,
        params,
        directives: KernelDirectives {
            reqntid: Some([plan.threads_per_block, 1, 1]),
            maxntid: None,
            minnctapersm: Some(ctas_per_sm),
            reqnctapercluster: None,
        },
        extern_shared_sym: Some("smem_pool".into()),
        reg_decls,
        body: body.into(),
    }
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
    let (hooks, first) = (call.hooks, call.first);
    let hooked = hooks.epilogue();
    let req = spec.req;
    let is_gated = req.epilogue.is_gated_packed();
    let cta_group = cfg.cta_group;
    let cta_mod = if cta_group == 2 { "cta_group::2" } else { "cta_group::1" };
    let sync_scope = if cta_group == 2 { "cluster" } else { "cta" };
    let active_units = plan.active_ctas / cta_group;
    let tile_m = cfg.tile_m;
    let tile_n = cfg.tile_n / cta_group;
    let out_tile_n = cfg.out_tile_n / cta_group;
    let ep_rows = cfg.ep_rows;
    let turn_stride = tile_m;
    let parted = cfg.parted;

    body.push("L_ROLE_EP:".into());
    emit_load_scatter(body, call.scatter);
    emit_load_epilogue_scales(body, spec.epilogue_scales, true);
    if req.epilogue.has_bias() {
        body.push("ld.param.u64 %rd_bias_all, [p_bias];".into());
        body.push("cvta.to.global.u64 %rd_bias_all, %rd_bias_all;".into());
    }
    if req.epilogue.has_residual() {
        body.push("ld.param.u64 %rd_res, [p_residual];".into());
        body.push("cvta.to.global.u64 %rd_res, %rd_res;".into());
    }
    if req.accumulate {
        body.push("ld.param.u64 %rd_acc_in, [p_acc_in];".into());
        body.push("cvta.to.global.u64 %rd_acc_in, %rd_acc_in;".into());
    }
    body.push("ld.param.u64 %rd_out, [p_out];".into());
    body.push("cvta.to.global.u64 %rd_out, %rd_out;".into());
    hooks.loads(body);
    body.push(format!("add.u32 %r_tfull_bars, %r_smem, {};", cfg.tfull_bars_off));
    body.push(format!("add.u32 %r_tempty_bars, %r_smem, {};", cfg.tempty_bars_off));
    body.push(format!("add.u32 %r_ep_base, %r_smem, {};", cfg.ep_off));
    body.push("ld.shared.u32 %r_tmem_base, [%r_taddr];".into());
    emit_tcgen05_local_row_map(
        body, tile_n, "%r_tid", "%r_warp", "%r_lrow", "%p_row_base", "%r_tmp",
    );
    body.push("setp.eq.u32 %p_l0, %r_lane, 0;".into());
    body.push("mov.u32 %r_turn, 0;".into());
    body.push("mov.u32 %r_tpar, 0;".into());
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
        first,
        parted,
        req.epilogue.has_bias(),
        spec.epilogue_scales.has_b_column_scales,
        cta_group,
    );

    body.push("shl.b32 %r_boff, %r_turn, 3;".into());
    body.push("add.u32 %r_bar, %r_tfull_bars, %r_boff;".into());
    body.push("L_EP_SPIN_TF:".into());
    body.push(format!(
        "mbarrier.try_wait.parity.acquire.{sync_scope}.shared::cta.b64 %p_wait, [%r_bar], %r_tpar;"
    ));
    body.push("@!%p_wait bra L_EP_SPIN_TF;".into());
    body.push("tcgen05.fence::after_thread_sync;".into());
    body.push(format!("mad.lo.u32 %r_tmem_cur, %r_turn, {turn_stride}, %r_tmem_base;"));
    body.push("shl.b32 %r_tmp, %r_warp, 21;".into());
    body.push("add.u32 %r_tmem_cur, %r_tmem_cur, %r_tmp;".into());

    let tmem_chunk: u32 = ep_rows.min(16);
    let ep_passes = tile_m / ep_rows;
    let ep_ptrs = (bias_ptr, res_ptr, acc_in_ptr, b_col_ptr);
    let sums_rows = hooked.as_ref().is_some_and(|h| h.program.sums_rows());
    let can_vec16 = was_a_epilogue_supports_vec16(
        req,
        spec.epilogue_scales.has_b_column_scales,
        hook_blocks_was_a_vec16(hooked.as_ref().map(|h| h.program)),
    );
    // Plain unhooked BF16/F16 outputs convert F32 -> BF16/F16 in registers before the SMEM
    // transpose, halving epilogue SMEM bandwidth and eliminating conversions in the drain loop.
    let can_b16_transpose = can_vec16
        && !is_gated
        && !sums_rows
        && hooked.is_none()
        && matches!(req.epilogue, GemmEpilogue::Plain)
        && matches!(req.output_dtype, GemmOutputDType::Bf16 | GemmOutputDType::F16);
    let b16_cvt = if matches!(req.output_dtype, GemmOutputDType::Bf16) {
        "cvt.rn.bf16.f32"
    } else {
        "cvt.rn.f16.f32"
    };
    for ep_pass in 0..ep_passes {
        let m_base = ep_pass * ep_rows;
        let ptag = format!("P{ep_pass}");
        if can_b16_transpose {
            body.push("shl.b32 %r_tmp, %r_lrow, 1;".into());
        } else {
            body.push("shl.b32 %r_tmp, %r_lrow, 2;".into());
        }
        body.push("add.u32 %r_dst, %r_ep_base, %r_tmp;".into());
        for m_sub in (0..ep_rows).step_by(tmem_chunk as usize) {
            let tcol_off = m_base + m_sub;
            let regs: String = (0..tmem_chunk).map(|i| format!("%f{i}")).collect::<Vec<_>>().join(",");
            if tcol_off == 0 {
                body.push("mov.u32 %r_tcol, %r_tmem_cur;".into());
            } else {
                body.push(format!("add.u32 %r_tcol, %r_tmem_cur, {tcol_off};"));
            }
            body.push(format!("tcgen05.ld.sync.aligned.32x32b.x{tmem_chunk}.b32 {{{regs}}}, [%r_tcol];"));
            body.push("tcgen05.wait::ld.sync.aligned;".into());
            body.push(format!("@!%p_row_base bra L_EP_WR_SKIP_{ptag}_{m_sub};"));
            if can_b16_transpose {
                for m in 0..tmem_chunk {
                    if spec.epilogue_scales.has_tensor_scale() {
                        body.push(format!("mul.f32 %f{m}, %f{m}, %f_ab_ts;"));
                    }
                    body.push(format!("{b16_cvt} %h0, %f{m};"));
                    let off = (m_sub + m) * tile_n * 2;
                    if off == 0 {
                        body.push("st.shared.b16 [%r_dst], %h0;".into());
                    } else {
                        body.push(format!("st.shared.b16 [%r_dst + {off}], %h0;"));
                    }
                }
            } else {
                for m in 0..tmem_chunk {
                    let off = (m_sub + m) * tile_n * 4;
                    if off == 0 {
                        body.push("st.shared.f32 [%r_dst], %f0;".into());
                    } else {
                        body.push(format!("st.shared.f32 [%r_dst + {off}], %f{m};"));
                    }
                }
            }
            body.push(format!("L_EP_WR_SKIP_{ptag}_{m_sub}:"));
        }
        if ep_pass + 1 == ep_passes {
            body.push("tcgen05.fence::before_thread_sync;".into());
            body.push("bar.warp.sync 0xffffffff;".into());
            body.push("@!%p_l0 bra L_EP_REL_DONE;".into());
            body.push("add.u32 %r_bar, %r_tempty_bars, %r_boff;".into());
            if cta_group == 2 {
                body.push("cvt.u64.u32 %rd_pbar, %r_bar;".into());
                body.push("mapa.shared::cluster.u64 %rd_pbar, %rd_pbar, %r_lrank;".into());
                body.push("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%rd_pbar];".into());
            } else {
                body.push("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into());
            }
            body.push("L_EP_REL_DONE:".into());
        }
        body.push("bar.sync 1, 128;".into());
        if m_base == 0 {
            body.push("mov.u32 %r_arow_cur, %r_arow;".into());
        } else {
            body.push(format!("add.u32 %r_arow_cur, %r_arow, {m_base};"));
        }

        if sums_rows {
            let h = hooked.as_ref().expect("sums_rows implies hooked");
            body.push(format!("setp.lt.u32 %p_v, %r_tid, {ep_rows};"));
            body.push(format!("@!%p_v bra L_EP_SUM_DONE_{ptag};"));
            body.push("add.u32 %r_grow, %r_arow_cur, %r_tid;".into());
            body.push("setp.lt.u32 %p_r_in, %r_grow, %r_gend;".into());
            let srow = emit_scattered_row(body, call.scatter, "%r_grow", Some("%p_r_in"), "%r_srow");
            body.push(format!("@!%p_r_in bra L_EP_SUM_DONE_{ptag};"));
            body.push(format!("mul.lo.u32 %r_tmp, %r_tid, {};", tile_n * 4));
            body.push("add.u32 %r_dst, %r_ep_base, %r_tmp;".into());
            for c in 0..out_tile_n {
                body.push(format!("add.u32 %r_gcol, %r_bcol, {c};"));
                body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_ldo;".into());
                body.push(format!("@!%p_col_ok bra L_EPS_{ptag}_{c};"));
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
                body.push(format!("L_EPS_{ptag}_{c}:"));
            }
            h.store_kept(body, out_tile_n, |body, regs, dtype, base| {
                let btag = base.trim_start_matches('%');
                body.push("mov.u32 %r_ep_c, %r_bcol;".into());
                for (i, reg) in regs.iter().enumerate() {
                    if i > 0 {
                        body.push("add.u32 %r_ep_c, %r_ep_c, 1;".into());
                    }
                    body.push("setp.lt.u32 %p_col_ok, %r_ep_c, %r_ldo;".into());
                    body.push(format!("@!%p_col_ok bra L_EPK_{ptag}_{btag}_{i};"));
                    emit_epilogue_store_f32(body, reg, dtype, base, srow, "%r_ep_c", "%r_ldo");
                    body.push(format!("L_EPK_{ptag}_{btag}_{i}:"));
                }
            });
            body.push(format!("L_EP_SUM_DONE_{ptag}:"));
        } else {
            if can_vec16 {
                let out_eb = req.output_dtype.element_bytes();
                let v_elems = 16 / out_eb;
                let vecs_per_row = out_tile_n / v_elems;
                let vec_mask = vecs_per_row - 1;
                let vec_shift = vecs_per_row.trailing_zeros();
                let m_vstride = 128 / vecs_per_row;
                body.push("cvt.u32.u64 %r_tmp, %rd_out;".into());
                body.push("and.b32 %r_tmp, %r_tmp, 15;".into());
                body.push("setp.eq.u32 %p_v, %r_tmp, 0;".into());
                body.push(format!("@!%p_v bra L_EPS_SCALAR_{ptag};"));
                body.push(format!("mul.lo.u32 %r_tmp, %r_ldo, {out_eb};"));
                body.push("and.b32 %r_tmp, %r_tmp, 15;".into());
                body.push("setp.eq.u32 %p_v, %r_tmp, 0;".into());
                body.push(format!("@!%p_v bra L_EPS_SCALAR_{ptag};"));
                emit_wo_v4_tile_in_bounds(body, out_tile_n, &format!("L_EPS_SCALAR_{ptag}"));

                body.push(format!("and.b32 %r_ep_c, %r_tid, {vec_mask};"));
                body.push(format!("shl.b32 %r_ep_c, %r_ep_c, {};", v_elems.trailing_zeros()));
                body.push(format!("shr.u32 %r_ep_m0, %r_tid, {vec_shift};"));
                body.push("add.u32 %r_gcol, %r_bcol, %r_ep_c;".into());
                body.push("mov.u32 %r_lr, %r_ep_m0;".into());
                body.push(format!("L_EPV_M_{ptag}:"));
                body.push(format!("setp.ge.u32 %p_v, %r_lr, {ep_rows};"));
                body.push(format!("@%p_v bra L_EPS_M_DONE_{ptag};"));
                body.push("add.u32 %r_grow, %r_arow_cur, %r_lr;".into());
                body.push("setp.lt.u32 %p_r_in, %r_grow, %r_gend;".into());
                let srow = emit_scattered_row(body, call.scatter, "%r_grow", Some("%p_r_in"), "%r_srow");
                body.push(format!("@!%p_r_in bra L_EPV_NEXT_{ptag};"));
                if can_b16_transpose {
                    body.push(format!("mad.lo.u32 %r_tmp, %r_lr, {tile_n}, %r_ep_c;"));
                    body.push("shl.b32 %r_tmp, %r_tmp, 1;".into());
                    body.push("add.u32 %r_dst, %r_ep_base, %r_tmp;".into());
                    body.push("ld.shared.v4.b32 {%b_out0, %b_out1, %b_out2, %b_out3}, [%r_dst];".into());
                    body.push(format!("mul.wide.u32 %rd_ep_off, {srow}, %r_ldo;"));
                    body.push("cvt.u64.u32 %rd_ep_ptr, %r_gcol;".into());
                    body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
                    body.push("shl.b64 %rd_ep_off, %rd_ep_off, 1;".into());
                    body.push("add.u64 %rd_ep_ptr, %rd_out, %rd_ep_off;".into());
                    body.push("st.global.v4.b32 [%rd_ep_ptr], {%b_out0, %b_out1, %b_out2, %b_out3};".into());
                } else {
                    body.push(format!("mad.lo.u32 %r_tmp, %r_lr, {tile_n}, %r_ep_c;"));
                    body.push("shl.b32 %r_tmp, %r_tmp, 2;".into());
                    body.push("add.u32 %r_dst, %r_ep_base, %r_tmp;".into());
                    body.push("ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%r_dst];".into());
                    if v_elems == 8 {
                        body.push("ld.shared.v4.f32 {%f4, %f5, %f6, %f7}, [%r_dst + 16];".into());
                    }
                    if is_gated {
                        let u_off = out_tile_n * 4;
                        body.push(format!("ld.shared.v4.f32 {{%f8, %f9, %f10, %f11}}, [%r_dst + {u_off}];"));
                        if v_elems == 8 {
                            body.push(format!("ld.shared.v4.f32 {{%f12, %f13, %f14, %f15}}, [%r_dst + {}];", u_off + 16));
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
                                body.push(format!("add.u32 %r_ep_col, %r_gcol, {e};"));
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
                                body.push(format!("mov.f32 {g_reg}, {out};"));
                            }
                        } else if is_gated {
                            emit_gated_pair_f32(
                                body, req.epilogue, req.output_dtype, &g_reg, &u_reg, &g_reg,
                                spec.round_pre_act, req.accurate,
                            );
                        }
                    }
                    body.push(format!("mul.wide.u32 %rd_ep_off, {srow}, %r_ldo;"));
                    body.push("cvt.u64.u32 %rd_ep_ptr, %r_gcol;".into());
                    body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
                    if out_eb == 4 {
                        body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
                        body.push("add.u64 %rd_ep_ptr, %rd_out, %rd_ep_off;".into());
                        body.push("st.global.v4.f32 [%rd_ep_ptr], {%f0, %f1, %f2, %f3};".into());
                    } else {
                        let cvt = if matches!(req.output_dtype, GemmOutputDType::Bf16) {
                            "cvt.rn.bf16x2.f32"
                        } else {
                            "cvt.rn.f16x2.f32"
                        };
                        for p in 0..4u32 {
                            body.push(format!("{cvt} %b_out{p}, %f{}, %f{};", 2 * p + 1, 2 * p));
                        }
                        body.push("shl.b64 %rd_ep_off, %rd_ep_off, 1;".into());
                        body.push("add.u64 %rd_ep_ptr, %rd_out, %rd_ep_off;".into());
                        body.push("st.global.v4.b32 [%rd_ep_ptr], {%b_out0, %b_out1, %b_out2, %b_out3};".into());
                    }
                }
                body.push(format!("L_EPV_NEXT_{ptag}:"));
                body.push(format!("add.u32 %r_lr, %r_lr, {m_vstride};"));
                body.push(format!("bra L_EPV_M_{ptag};"));
                body.push(format!("L_EPS_SCALAR_{ptag}:"));
            }
            let col_mask = out_tile_n - 1;
            let col_shift = out_tile_n.trailing_zeros();
            let m_stride = 128 / out_tile_n;
            body.push(format!("and.b32 %r_ep_c, %r_tid, {col_mask};"));
            body.push(format!("shr.u32 %r_ep_m0, %r_tid, {col_shift};"));
            body.push("add.u32 %r_gcol, %r_bcol, %r_ep_c;".into());
            body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_ldo;".into());
            body.push("mov.u32 %r_lr, %r_ep_m0;".into());
            body.push(format!("L_EPS_M_{ptag}:"));
            body.push(format!("setp.ge.u32 %p_v, %r_lr, {ep_rows};"));
            body.push(format!("@%p_v bra L_EPS_M_DONE_{ptag};"));
            body.push("add.u32 %r_grow, %r_arow_cur, %r_lr;".into());
            body.push("setp.lt.u32 %p_r_in, %r_grow, %r_gend;".into());
            body.push("and.pred %p_store, %p_r_in, %p_col_ok;".into());
            let srow = emit_scattered_row(body, call.scatter, "%r_grow", Some("%p_store"), "%r_srow");
            body.push(format!("@!%p_store bra L_EPS_NEXT_{ptag};"));
            if can_b16_transpose {
                body.push(format!("mad.lo.u32 %r_tmp, %r_lr, {tile_n}, %r_ep_c;"));
                body.push("shl.b32 %r_tmp, %r_tmp, 1;".into());
                body.push("add.u32 %r_dst, %r_ep_base, %r_tmp;".into());
                body.push("ld.shared.b16 %h0, [%r_dst];".into());
                body.push(format!("mul.wide.u32 %rd_ep_off, {srow}, %r_ldo;"));
                body.push("cvt.u64.u32 %rd_ep_ptr, %r_gcol;".into());
                body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
                body.push("shl.b64 %rd_ep_off, %rd_ep_off, 1;".into());
                body.push("add.u64 %rd_ep_ptr, %rd_out, %rd_ep_off;".into());
                body.push("st.global.b16 [%rd_ep_ptr], %h0;".into());
            } else {
                body.push(format!("mad.lo.u32 %r_tmp, %r_lr, {tile_n}, %r_ep_c;"));
                body.push("shl.b32 %r_tmp, %r_tmp, 2;".into());
                body.push("add.u32 %r_dst, %r_ep_base, %r_tmp;".into());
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
            body.push(format!("L_EPS_NEXT_{ptag}:"));
            body.push(format!("add.u32 %r_lr, %r_lr, {m_stride};"));
            body.push(format!("bra L_EPS_M_{ptag};"));
            body.push(format!("L_EPS_M_DONE_{ptag}:"));
        }
        body.push("bar.sync 1, 128;".into());
    }
    body.push(format!("xor.b32 %r_turn, %r_turn, {};", WEIGHT_ONLY_TMEM_TURNS - 1));
    body.push("setp.eq.u32 %p_wrap, %r_turn, 0;".into());
    body.push("@%p_wrap xor.b32 %r_tpar, %r_tpar, 1;".into());
    emit_role_tile_exit(body, "EP", active_units);

    body.push("L_REJOIN:".into());
    body.push("tcgen05.fence::before_thread_sync;".into());
    if cta_group == 2 {
        body.push("barrier.cluster.arrive.release.aligned;".into());
        body.push("barrier.cluster.wait.acquire.aligned;".into());
    } else {
        body.push("bar.sync 0;".into());
    }
    body.push("setp.eq.u32 %p_w0, %r_warp, 0;".into());
    body.push("@!%p_w0 bra L_AFTER_DEALLOC;".into());
    body.push("tcgen05.fence::after_thread_sync;".into());
    body.push("ld.shared.u32 %r_tmem_base, [%r_taddr];".into());
    body.push(format!(
        "tcgen05.dealloc.{cta_mod}.sync.aligned.b32 %r_tmem_base, {};",
        cfg.tmem_columns
    ));
    body.push("L_AFTER_DEALLOC:".into());
    body.push("ld.param.u64 %rd_out, [p_out];".into());
    body.push("cvta.to.global.u64 %rd_out, %rd_out;".into());
    if req.epilogue.has_residual() {
        body.push("ld.param.u64 %rd_res, [p_residual];".into());
        body.push("cvta.to.global.u64 %rd_res, %rd_res;".into());
    }
    if req.accumulate {
        body.push("ld.param.u64 %rd_acc_in, [p_acc_in];".into());
        body.push("cvta.to.global.u64 %rd_acc_in, %rd_acc_in;".into());
    }
    emit_load_scatter(body, call.scatter);
    if hooked.is_some() {
        hooks.loads(body);
    }
    emit_gmm_unrouted_tail_fill(
        body, req, plan.active_ctas, 0, plan.threads_per_block, res_ptr, acc_in_ptr,
        hooked.as_ref(), call.scatter,
    );
    if req.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());
}

/// Emits the Blackwell (`sm_100a`/`sm_103a`) transposed `W`-as-`A` native block-scaled grouped GEMM
/// (`BlockScaledNvFp4` `kind::mxf4nvf4.block_scale.scale_vec::4X` and `BlockScaledMxFp8`
/// `kind::mxf8f6f4.block_scale.scale_vec::1X`) with `M_mma = tile_n = 128`, `N_mma = tile_m ∈ {16, 32, 64}`,
/// zero BF16 expansion, zero 128-row token padding waste, and shared coalesced epilogue/hooks.
pub(crate) fn build_tcgen05_block_scaled_was_a(
    spec: GroupedGemmSpec,
    plan: GemmLaunchPlan,
    facts: NvidiaTargetFacts,
    kernel_name: String,
    params: Vec<PtxParam>,
    call: GroupedCall<'_>,
) -> PtxKernel {
    let first = call.first;
    let req = spec.req;
    let is_fp4 = req.dtype.is_block_scaled_fp4();
    let is_nvfp4 = matches!(req.dtype, MmaDType::NvFp4);
    let is_mxfp4 = matches!(req.dtype, MmaDType::MxFp4);
    let (block_shift, unit_byte, scale_vec, tc_kind) = if is_nvfp4 {
        (4u32, 0x38u8, 4u32, "kind::mxf4nvf4.block_scale.scale_vec::4X")
    } else if is_mxfp4 {
        (5u32, 0x7Fu8, 2u32, "kind::mxf4.block_scale.scale_vec::2X")
    } else {
        (5u32, 0x7Fu8, 1u32, "kind::mxf8f6f4.block_scale.scale_vec::1X")
    };
    let subtiles_per_slot = (4 / scale_vec).max(1);
    let unit_word: u32 = u32::from_le_bytes([unit_byte; 4]);
    let has_gather = matches!(req.gather_mode, GemmGatherMode::GatheredRows);
    let a_uses_tma = plan.uses_tma && !has_gather;
    let a_tiled_scales = spec.input_tiled_scales;
    let b_tiled_scales = spec.input_tiled_scales || call.b_tiled_scales;
    let cta_group = if plan.uses_cta_group_2 { 2u32 } else { 1u32 };
    let cta_mod = if cta_group == 2 { "cta_group::2" } else { "cta_group::1" };
    let sync_scope = if cta_group == 2 { "cluster" } else { "cta" };
    let active_units = plan.active_ctas / cta_group;
    let tile_m = plan.tile_m; // 8 (1-CTA), 16, 32, or 64
    let local_m = tile_m / cta_group; // 8, 16, 32, or 64
    let tile_n = plan.tile_n; // 128 (1-CTA) or 256 (2-CTA)
    let local_n = tile_n / cta_group; // 128
    let tile_k = plan.tile_k; // 128, 256, or 512 (NVFP4); 128 or 256 (MXFP8)
    let stages = plan.stages;
    let turns = plan.tmem_turns; // 2
    let turn_stride = tile_m;
    let (w_off, x_off, sfa_off, sfb_off, stage_stride, sf_slots) =
        super::plan::block_scaled_was_a_stage_layout(req.dtype, local_m, tile_k)
            .expect("planned block-scaled W-as-A stage fits SMEM");
    debug_assert_eq!(stage_stride, plan.stage_stride_bytes);
    let (ep_rows, ep_rel, mbar_rel, prefix_rel, gath_rel, trailer_bytes) =
        super::plan::block_scaled_was_a_resolved_layout(
            tile_m, stages, stage_stride, req.groups, plan.tmem_columns, cta_group, facts,
        )
        .expect("planned block-scaled W-as-A trailer fits SMEM");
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
    let atom_bytes = crate::codegen::tma::tma_atom_bytes(req.dtype, swizzle, tile_k);
    let k_atoms = k_row_bytes / atom_bytes; // 1 (B64/B128) or 2 (256B row = 2x B128 atoms)
    let (lbo, sbo) = swizzle_lbo_sbo(swizzle);
    let desc_template = encode_tcgen05_smem_desc(0, lbo, sbo, 0, swizzle);
    let desc_sf_template = encode_tcgen05_smem_desc(0, 128, 128, 0, SwizzleMode::None);
    let k_unit = req.dtype.tcgen05_k(); // 64 (NVFP4) or 32 (MXFP8)
    let k_subtiles = tile_k / k_unit; // 2, 4, or 8
    let sf_tmem_off = turns * tile_m;
    let sfb_tmem_off = sf_tmem_off + 4 * sf_slots;
    let base_idesc = encode_tcgen05_idesc_scaled(req.dtype, tile_n, tile_m, false, false);
    let ctas_per_sm =
        super::plan::block_scaled_was_a_occupancy(facts, plan.smem_bytes, plan.tmem_columns);
    let w_tma_bytes = local_n * k_row_bytes;
    let x_tma_bytes = local_m * k_row_bytes;
    let base_tma_bytes = w_tma_bytes + if a_uses_tma { x_tma_bytes } else { 0 };
    let gw = bank_group(first);
    // Warps 4..5 (64 threads: X when gathered + sfb + sfa/tail) + Warp 6 lane 0 (1 arrival + TMA TX bytes) = 65.
    const FULL_ARRIVALS: u32 = 65;
    let ep_arrivals = 4 * cta_group;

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
        if !is_tiled && (sf_slots == 4 || sf_slots == 8) {
            let chunks = sf_slots / 4;
            for ch in 0..chunks {
                let k_off = ch * 16;
                let s_off = smem_q_off + ch * 2048;
                let ctag = format!("{tag}_c{ch}");
                if k_off == 0 {
                    body.push("mov.u32 %r_kblk_chk, %r_kblk;".into());
                } else {
                    body.push(format!("add.u32 %r_kblk_chk, %r_kblk, {k_off};"));
                }
                body.push("setp.lt.u32 %p_sf_fast, %r_kblk_chk, %r_kblks;".into());
                body.push("sub.u32 %r_sb_u, %r_kblks, %r_kblk_chk;".into());
                body.push("setp.ge.u32 %p_kb_ok, %r_sb_u, 16;".into());
                body.push("and.pred %p_sf_fast, %p_sf_fast, %p_kb_ok;".into());
                body.push(format!("and.pred %p_sf_fast, %p_sf_fast, {row_ok_pred};"));
                body.push(format!("@!%p_sf_fast bra L_SF_SL_{ctag};"));
                body.push(format!("mul.wide.u32 %rd_ep_off, {row_reg}, %r_kblks;"));
                body.push("cvt.u64.u32 %rd_ep_ptr, %r_kblk_chk;".into());
                body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
                body.push(format!("add.u64 %rd_ep_ptr, {ptr_reg}, %rd_ep_off;"));
                body.push("cvt.u32.u64 %r_sb_u, %rd_ep_ptr;".into());
                body.push("and.b32 %r_sb_acc, %r_sb_u, 15;".into());
                body.push("setp.eq.u32 %p_sf_fast, %r_sb_acc, 0;".into());
                body.push(format!("@!%p_sf_fast bra L_SF_V2_{ctag};"));
                body.push("ld.global.v4.b32 {%r_wb0, %r_wb1, %r_wb2, %r_wb3}, [%rd_ep_ptr];".into());
                body.push(format!("bra L_SF_ST_{ctag};"));
                body.push(format!("L_SF_V2_{ctag}:"));
                body.push("and.b32 %r_sb_acc, %r_sb_u, 7;".into());
                body.push("setp.eq.u32 %p_sf_v2, %r_sb_acc, 0;".into());
                body.push(format!("@!%p_sf_v2 bra L_SF_SL_{ctag};"));
                body.push("ld.global.v2.b32 {%r_wb0, %r_wb1}, [%rd_ep_ptr];".into());
                body.push("ld.global.v2.b32 {%r_wb2, %r_wb3}, [%rd_ep_ptr + 8];".into());
                body.push(format!("bra L_SF_ST_{ctag};"));
                body.push(format!("L_SF_SL_{ctag}:"));
                for slot in 0..4u32 {
                    let s_k = k_off + slot * 4;
                    if s_k == 0 {
                        body.push("mov.u32 %r_kblk_cur, %r_kblk;".into());
                    } else {
                        body.push(format!("add.u32 %r_kblk_cur, %r_kblk, {s_k};"));
                    }
                    emit_load_block_scale_word(
                        body,
                        ptr_reg,
                        row_reg,
                        row_ok_pred,
                        "%r_kblk_cur",
                        "%r_kblks",
                        None,
                        4,
                        true,
                        false,
                        unit_byte,
                        &format!("%r_wb{slot}"),
                        &format!("{ctag}_s{slot}"),
                    );
                }
                body.push(format!("L_SF_ST_{ctag}:"));
                body.push(format!("add.u32 %r_dst, %r_sf_r16, {s_off};"));
                body.push("add.u32 %r_dst, %r_sbase, %r_dst;".into());
                body.push("st.shared.b32 [%r_dst], %r_wb0;".into());
                body.push("st.shared.b32 [%r_dst + 512], %r_wb1;".into());
                body.push("st.shared.b32 [%r_dst + 1024], %r_wb2;".into());
                body.push("st.shared.b32 [%r_dst + 1536], %r_wb3;".into());
            }
        } else if !is_tiled && sf_slots == 2 {
            body.push("setp.lt.u32 %p_sf_fast, %r_kblk, %r_kblks;".into());
            body.push("sub.u32 %r_sb_u, %r_kblks, %r_kblk;".into());
            body.push("setp.ge.u32 %p_kb_ok, %r_sb_u, 8;".into());
            body.push("and.pred %p_sf_fast, %p_sf_fast, %p_kb_ok;".into());
            body.push(format!("and.pred %p_sf_fast, %p_sf_fast, {row_ok_pred};"));
            body.push(format!("@!%p_sf_fast bra L_SF_SL_{tag};"));
            body.push(format!("mul.wide.u32 %rd_ep_off, {row_reg}, %r_kblks;"));
            body.push("cvt.u64.u32 %rd_ep_ptr, %r_kblk;".into());
            body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
            body.push(format!("add.u64 %rd_ep_ptr, {ptr_reg}, %rd_ep_off;"));
            body.push("cvt.u32.u64 %r_sb_u, %rd_ep_ptr;".into());
            body.push("and.b32 %r_sb_acc, %r_sb_u, 7;".into());
            body.push("setp.eq.u32 %p_sf_v2, %r_sb_acc, 0;".into());
            body.push(format!("@!%p_sf_v2 bra L_SF_SL_{tag};"));
            body.push("ld.global.v2.b32 {%r_wb0, %r_wb1}, [%rd_ep_ptr];".into());
            body.push(format!("bra L_SF_ST_{tag};"));
            body.push(format!("L_SF_SL_{tag}:"));
            for slot in 0..2u32 {
                if slot == 0 {
                    body.push("mov.u32 %r_kblk_cur, %r_kblk;".into());
                } else {
                    body.push(format!("add.u32 %r_kblk_cur, %r_kblk, {};", slot * 4));
                }
                emit_load_block_scale_word(
                    body,
                    ptr_reg,
                    row_reg,
                    row_ok_pred,
                    "%r_kblk_cur",
                    "%r_kblks",
                    None,
                    4,
                    true,
                    false,
                    unit_byte,
                    &format!("%r_wb{slot}"),
                    &format!("{tag}_s{slot}"),
                );
            }
            body.push(format!("L_SF_ST_{tag}:"));
            body.push(format!("add.u32 %r_dst, %r_sf_r16, {smem_q_off};"));
            body.push("add.u32 %r_dst, %r_sbase, %r_dst;".into());
            body.push("st.shared.b32 [%r_dst], %r_wb0;".into());
            body.push("st.shared.b32 [%r_dst + 512], %r_wb1;".into());
        } else {
            for slot in 0..sf_slots {
                if slot == 0 {
                    body.push("mov.u32 %r_kblk_cur, %r_kblk;".into());
                } else {
                    body.push(format!("add.u32 %r_kblk_cur, %r_kblk, {};", slot * 4));
                }
                emit_load_block_scale_word(
                    body,
                    ptr_reg,
                    row_reg,
                    row_ok_pred,
                    "%r_kblk_cur",
                    "%r_kblks",
                    None,
                    4,
                    true,
                    is_tiled,
                    unit_byte,
                    "%r_wb0",
                    &format!("{tag}_s{slot}"),
                );
                let panel_q_off = smem_q_off + slot * 512;
                body.push(format!("add.u32 %r_dst, %r_sf_r16, {panel_q_off};"));
                body.push("add.u32 %r_dst, %r_sbase, %r_dst;".into());
                body.push("st.shared.b32 [%r_dst], %r_wb0;".into());
            }
        }
    };

    let q_x_active = tile_m.div_ceil(32);
    let emit_sfb_quarter = |body: &mut Vec<String>, q: u32| {
        if q < q_x_active {
            if q == 0 {
                body.push("mov.u32 %r_lr, %r_lane;".into());
            } else {
                body.push(format!("add.u32 %r_lr, %r_lane, {};", q * 32));
            }
            if (q + 1) * 32 > tile_m {
                body.push(format!("setp.lt.u32 %p_v, %r_lr, {tile_m};"));
            }
            if has_gather {
                body.push("mov.u32 %r_src_row, 0xFFFFFFFF;".into());
                body.push("shl.b32 %r_dst, %r_lr, 2;".into());
                body.push("add.u32 %r_dst, %r_gath_base, %r_dst;".into());
                if (q + 1) * 32 > tile_m {
                    body.push("@%p_v ld.shared.u32 %r_src_row, [%r_dst];".into());
                } else {
                    body.push("ld.shared.u32 %r_src_row, [%r_dst];".into());
                }
                body.push("setp.ne.u32 %p_r_in, %r_src_row, 0xFFFFFFFF;".into());
            } else {
                body.push("add.u32 %r_src_row, %r_arow, %r_lr;".into());
                body.push("setp.lt.u32 %p_r_in, %r_src_row, %r_gend;".into());
                if (q + 1) * 32 > tile_m {
                    body.push("and.pred %p_r_in, %p_r_in, %p_v;".into());
                }
            }
            emit_stage_scale_slots(
                body,
                a_tiled_scales,
                "%rd_sfa",
                "%r_src_row",
                "%p_r_in",
                sfb_off,
                q * 4,
                &format!("bx_q{q}"),
            );
        }
    };

    let mut body = Vec::with_capacity(1400);
    body.push(format!(
        "// Stage 4 Blackwell tcgen05 native block-scaled grouped GEMM ({}, W-as-A {}x{}x{}, {cta_mod})",
        req.scale_mode.tag(),
        tile_n,
        tile_m,
        tile_k
    ));
    if req.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.push("ld.param.u64 %rd_off, [p_offsets];".into());
    body.push("cvta.to.global.u64 %rd_off, %rd_off;".into());
    emit_load_first(&mut body, first);
    body.push("ld.param.u32 %r_G, [p_groups];".into());
    body.push("ld.param.u32 %r_N, [p_n];".into());
    body.push("ld.param.u32 %r_K, [p_k];".into());
    body.push("ld.param.u32 %r_M_out, [p_m_out];".into());
    body.push("mov.u32 %r_ldo, %r_N;".into());
    emit_wo_tile_counts(&mut body, tile_n, tile_k);

    body.push("mov.u32 %r_tid, %tid.x;".into());
    body.push("shr.u32 %r_warp, %r_tid, 5;".into());
    body.push("and.b32 %r_lane, %r_tid, 31;".into());
    body.push("mov.u32 %r_cx, %ctaid.x;".into());
    body.push("mov.u64 %rd_smem, smem_pool;".into());
    body.push("cvt.u32.u64 %r_smem, %rd_smem;".into());
    body.push(format!("add.u32 %r_taddr, %r_smem, {taddr_off};"));

    if cta_group == 2 {
        body.push("mov.u32 %r_rank, %cluster_ctarank;".into());
        body.push("and.b32 %r_peer, %r_rank, 1;".into());
        body.push("and.b32 %r_lrank, %r_rank, 0xFFFFFFFE;".into());
        body.push("setp.eq.u32 %p_leader, %r_peer, 0;".into());
        body.push("mov.u32 %r_mask, 3;".into());
        body.push("shl.b32 %r_mask, %r_mask, %r_lrank;".into());
        body.push("cvt.u16.u32 %rh0, %r_mask;".into());
    }

    body.push("setp.eq.u32 %p_w0, %r_warp, 0;".into());
    body.push("@!%p_w0 bra L_AFTER_ALLOC;".into());
    body.push(format!(
        "tcgen05.alloc.{cta_mod}.sync.aligned.shared::cta.b32 [%r_taddr], {};",
        plan.tmem_columns
    ));
    body.push(format!("tcgen05.relinquish_alloc_permit.{cta_mod}.sync.aligned;"));
    body.push("L_AFTER_ALLOC:".into());

    body.push("setp.eq.u32 %p_t0, %r_tid, 0;".into());
    body.push("@!%p_t0 bra L_AFTER_MBAR;".into());
    for s in 0..stages {
        let f_off = full_bars_off + s * 8;
        let e_off = empty_bars_off + s * 8;
        body.push(format!("mbarrier.init.shared::cta.b64 [%r_smem + {f_off}], {FULL_ARRIVALS};"));
        body.push(format!("mbarrier.init.shared::cta.b64 [%r_smem + {e_off}], 1;"));
        if cta_group == 2 {
            let pf_off = peer_full_bars_off + s * 8;
            body.push(format!("mbarrier.init.shared::cta.b64 [%r_smem + {pf_off}], 1;"));
        }
    }
    for t in 0..turns {
        let tf_off = tfull_bars_off + t * 8;
        let te_off = tempty_bars_off + t * 8;
        body.push(format!("mbarrier.init.shared::cta.b64 [%r_smem + {tf_off}], 1;"));
        body.push(format!("mbarrier.init.shared::cta.b64 [%r_smem + {te_off}], {ep_arrivals};"));
    }
    body.push("L_AFTER_MBAR:".into());
    body.push("fence.proxy.async.shared::cta;".into());
    if cta_group == 1 {
        body.push("tcgen05.fence::before_thread_sync;".into());
    }
    emit_expert_prefix_smem(&mut body, tile_m, plan.threads_per_block, prefix_off);
    if cta_group == 2 {
        body.push("fence.mbarrier_init.release.cluster;".into());
        body.push("tcgen05.fence::before_thread_sync;".into());
        body.push("barrier.cluster.arrive.release.aligned;".into());
        body.push("barrier.cluster.wait.acquire.aligned;".into());
    }
    body.push("tcgen05.fence::after_thread_sync;".into());

    body.push("setp.lt.u32 %p_v, %r_warp, 4;".into());
    body.push("@%p_v bra L_ROLE_EP;".into());
    body.push("setp.lt.u32 %p_v, %r_warp, 6;".into());
    body.push("@%p_v bra L_ROLE_X;".into());
    body.push("setp.eq.u32 %p_v, %r_warp, 6;".into());
    body.push("@%p_v bra L_ROLE_TMA;".into());
    body.push("bra L_ROLE_MMA;".into());

    // ============================================================================================
    // ROLE 1: Warps 4..5 (64 threads) — X (when gathered) + X scales (`sfb`) + W scales (`sfa`/tail)
    // ============================================================================================
    body.push("L_ROLE_X:".into());
    body.push("sub.u32 %r_pid, %r_tid, 128;".into());
    body.push("sub.u32 %r_pwarp, %r_warp, 4;".into());
    body.push("setp.eq.u32 %p_pw0, %r_pwarp, 0;".into());
    if !a_uses_tma {
        body.push("ld.param.u64 %rd_a, [p_a];".into());
        body.push("cvta.to.global.u64 %rd_a, %rd_a;".into());
    }
    body.push("ld.param.u64 %rd_sfa, [p_sfa];".into());
    body.push("cvta.to.global.u64 %rd_sfa, %rd_sfa;".into());
    if !b_tiled_scales {
        body.push("ld.param.u64 %rd_sfb_all, [p_sfb];".into());
        body.push("cvta.to.global.u64 %rd_sfb_all, %rd_sfb_all;".into());
    }
    if has_gather {
        body.push("ld.param.u64 %rd_gath, [p_gather];".into());
        body.push("cvta.to.global.u64 %rd_gath, %rd_gath;".into());
        body.push("ld.param.u32 %r_M_src, [p_m_src];".into());
    }
    if !a_uses_tma {
        if is_fp4 {
            body.push("shr.u32 %r_kbytes, %r_K, 1;".into());
        } else {
            body.push("mov.u32 %r_kbytes, %r_K;".into());
        }
    }
    body.push(format!("shr.u32 %r_kblks, %r_K, {block_shift};"));
    if b_tiled_scales {
        body.push("add.u32 %r_sf_k_st, %r_kblks, 3; shr.u32 %r_sf_k_st, %r_sf_k_st, 2;".into());
    } else {
        body.push("mul.wide.u32 %rd_sf_stride, %r_N, %r_kblks;".into());
    }
    body.push("shl.b32 %r_sf_r16, %r_lane, 4;".into());
    // Hoist static out-of-range `sfb` quarter unit-scale fills (`q >= q_x_active`) out of `L_X_K`:
    // these SMEM words are never overwritten by any role, so initializing all ring stages once per
    // CTA eliminates up to 75% of per-K-step `sfb` SMEM stores (`tile_m = 16`).
    if q_x_active < 4 {
        body.push(format!("mov.b32 %r_wb0, 0x{unit_word:08X};"));
        body.push("@!%p_pw0 bra L_X_INIT_W5;".into());
        for q in [0u32, 2u32] {
            if q >= q_x_active {
                for s in 0..stages {
                    body.push(format!("add.u32 %r_dst, %r_smem, {};", s * stage_stride + sfb_off + q * 4));
                    body.push("add.u32 %r_dst, %r_dst, %r_sf_r16;".into());
                    for slot in 0..sf_slots {
                        if slot == 0 {
                            body.push("st.shared.b32 [%r_dst], %r_wb0;".into());
                        } else {
                            body.push(format!("st.shared.b32 [%r_dst + {}], %r_wb0;", slot * 512));
                        }
                    }
                }
            }
        }
        body.push("bra L_X_INIT_DONE;".into());
        body.push("L_X_INIT_W5:".into());
        for q in [1u32, 3u32] {
            if q >= q_x_active {
                for s in 0..stages {
                    body.push(format!("add.u32 %r_dst, %r_smem, {};", s * stage_stride + sfb_off + q * 4));
                    body.push("add.u32 %r_dst, %r_dst, %r_sf_r16;".into());
                    for slot in 0..sf_slots {
                        if slot == 0 {
                            body.push("st.shared.b32 [%r_dst], %r_wb0;".into());
                        } else {
                            body.push(format!("st.shared.b32 [%r_dst + {}], %r_wb0;", slot * 512));
                        }
                    }
                }
            }
        }
        body.push("L_X_INIT_DONE:".into());
    }
    body.push(format!("add.u32 %r_full_bars, %r_smem, {full_bars_off};"));
    body.push(format!("add.u32 %r_empty_bars, %r_smem, {empty_bars_off};"));
    body.push("mov.u32 %r_stage, 0;".into());
    body.push("mov.u32 %r_par, 0;".into());
    emit_role_tile_enter(
        &mut body, "X", "L_REJOIN", req.groups, tile_m, tile_n, true, false, false, first, false, false, false, cta_group,
    );
    if !b_tiled_scales {
        body.push(format!("cvt.u64.u32 %rd_ep_off, {gw};"));
        body.push("mul.lo.u64 %rd_ep_off, %rd_ep_off, %rd_sf_stride;".into());
        body.push("add.u64 %rd_sfb, %rd_sfb_all, %rd_ep_off;".into());
    }
    if has_gather {
        body.push("bar.sync 2, 64;".into());
        body.push(format!("add.u32 %r_gath_base, %r_smem, {gath_off};"));
        if tile_m < 64 {
            body.push(format!("setp.lt.u32 %p_v, %r_pid, {tile_m};"));
            body.push("@!%p_v bra L_BSXG_DONE;".into());
        }
        body.push("add.u32 %r_tmp, %r_arow, %r_pid;".into());
        body.push("setp.lt.u32 %p_r_in, %r_tmp, %r_gend;".into());
        body.push("mov.u32 %r_src_row, 0xFFFFFFFF;".into());
        body.push("mul.wide.u32 %rd_ep_off, %r_tmp, 4;".into());
        body.push("add.u64 %rd_ep_ptr, %rd_gath, %rd_ep_off;".into());
        body.push("@%p_r_in ld.global.u32 %r_src_row, [%rd_ep_ptr];".into());
        body.push("setp.lt.u32 %p_k_in, %r_src_row, 0x80000000;".into());
        body.push("and.pred %p_r_in, %p_r_in, %p_k_in;".into());
        body.push("setp.lt.u32 %p_k_in, %r_src_row, %r_M_src;".into());
        body.push("and.pred %p_r_in, %p_r_in, %p_k_in;".into());
        body.push("selp.u32 %r_src_row, %r_src_row, 0xFFFFFFFF, %p_r_in;".into());
        body.push("shl.b32 %r_dst, %r_pid, 2;".into());
        body.push("add.u32 %r_dst, %r_gath_base, %r_dst;".into());
        body.push("st.shared.u32 [%r_dst], %r_src_row;".into());
        if tile_m < 64 {
            body.push("L_BSXG_DONE:".into());
        }
        body.push("bar.sync 2, 64;".into());
    }

    let x_chunks = atom_bytes / 16; // 4 (B64) or 8 (B128)
    let x_chunk_shift = x_chunks.trailing_zeros();
    let x_rows_per_iter = 64 / x_chunks; // 16 (B64) or 8 (B128)
    if !a_uses_tma {
        body.push(format!("and.b32 %r_x_chk, %r_pid, {};", x_chunks - 1));
        body.push(format!("shr.u32 %r_x_r0, %r_pid, {x_chunk_shift};"));
        body.push("shl.b32 %r_x_c16, %r_x_chk, 4;".into());
        if cta_group == 2 {
            body.push(format!("mul.lo.u32 %r_x_mbase, %r_peer, {local_m};"));
        }
    }

    body.push("mov.u32 %r_kidx, 0;".into());
    body.push("L_X_K:".into());
    body.push("setp.ge.u32 %p_kdone, %r_kidx, %r_kt;".into());
    body.push("@%p_kdone bra L_X_K_END;".into());
    emit_wo_stage_wait_empty_scoped(&mut body, "X", stage_stride, sync_scope);

    if !a_uses_tma {
        for atom in 0..k_atoms {
            let x_atom_off = x_off + atom * (local_m * atom_bytes);
            let k_atom_off = atom * atom_bytes;
            body.push(format!("add.u32 %r_xbase, %r_sbase, {x_atom_off};"));
            body.push(format!("mad.lo.u32 %r_kbyte, %r_kidx, {k_row_bytes}, %r_x_c16;"));
            if k_atom_off > 0 {
                body.push(format!("add.u32 %r_kbyte, %r_kbyte, {k_atom_off};"));
            }
            body.push("setp.lt.u32 %p_k_in, %r_kbyte, %r_kbytes;".into());
            let skip_over = x_rows_per_iter > local_m;
            if skip_over {
                body.push(format!("setp.lt.u32 %p_x_act, %r_x_r0, {local_m};"));
                body.push(format!("@!%p_x_act bra L_X_ATOM_DONE_{atom};"));
            }
            let x_n_iters = (local_m / x_rows_per_iter).max(1);
            let x_batch = 4u32.min(x_n_iters);
            let mut r_iter = 0u32;
            while r_iter < x_n_iters {
                let cur_batch = (x_n_iters - r_iter).min(x_batch);
                for b in 0..cur_batch {
                    let r_off = (r_iter + b) * x_rows_per_iter;
                    if r_off == 0 {
                        body.push("mov.u32 %r_lr, %r_x_r0;".into());
                    } else {
                        body.push(format!("add.u32 %r_lr, %r_x_r0, {r_off};"));
                    }
                    if has_gather {
                        if cta_group == 2 {
                            body.push("add.u32 %r_tmp, %r_lr, %r_x_mbase;".into());
                            body.push("shl.b32 %r_dst, %r_tmp, 2;".into());
                        } else {
                            body.push("shl.b32 %r_dst, %r_lr, 2;".into());
                        }
                        body.push("add.u32 %r_dst, %r_gath_base, %r_dst;".into());
                        body.push("ld.shared.u32 %r_src_row, [%r_dst];".into());
                        body.push("setp.ne.u32 %p_r_in, %r_src_row, 0xFFFFFFFF;".into());
                    } else {
                        if cta_group == 2 {
                            body.push("add.u32 %r_tmp, %r_lr, %r_x_mbase;".into());
                            body.push("add.u32 %r_src_row, %r_arow, %r_tmp;".into());
                        } else {
                            body.push("add.u32 %r_src_row, %r_arow, %r_lr;".into());
                        }
                        body.push("setp.lt.u32 %p_r_in, %r_src_row, %r_gend;".into());
                    }
                    body.push("and.pred %p_r_in, %p_r_in, %p_k_in;".into());
                    body.push("selp.u32 %r_src_row, %r_src_row, 0, %p_r_in;".into());
                    body.push("mul.wide.u32 %rd_ep_off, %r_src_row, %r_kbytes;".into());
                    body.push("cvt.u64.u32 %rd_ep_ptr, %r_kbyte;".into());
                    body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
                    body.push("add.u64 %rd_ep_ptr, %rd_a, %rd_ep_off;".into());
                    let (r0, r1, r2, r3) = (
                        format!("%b_xl{}", b * 4),
                        format!("%b_xl{}", b * 4 + 1),
                        format!("%b_xl{}", b * 4 + 2),
                        format!("%b_xl{}", b * 4 + 3),
                    );
                    body.push(format!("mov.b32 {r0}, 0; mov.b32 {r1}, 0; mov.b32 {r2}, 0; mov.b32 {r3}, 0;"));
                    body.push(format!("@%p_r_in ld.global.v4.b32 {{{r0}, {r1}, {r2}, {r3}}}, [%rd_ep_ptr];"));
                    body.push(format!("mad.lo.u32 %r_xdst{b}, %r_lr, {atom_bytes}, %r_x_c16;"));
                    emit_tma_swizzle(&mut body, &format!("%r_xdst{b}"), "%r_tmp", swizzle);
                    body.push(format!("add.u32 %r_xdst{b}, %r_xbase, %r_xdst{b};"));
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
            if skip_over {
                body.push(format!("L_X_ATOM_DONE_{atom}:"));
            }
        }
    }

    // Split `sfb` (`X_scales`) + flat `sfa` (`W_scales`) 50/50 across Warp 4 (`q = 0, 2` / `w = 0, 1`)
    // and Warp 5 (`q = 1, 3` / `w = 2, 3`); when `b_tiled_scales == true`, Warp 6 1D bulk TMA loads
    // all valid `sfa` panels and Warps 4..5 only unit-fill OOB tail panels on the final partial K-step.
    body.push(format!("mul.lo.u32 %r_kblk, %r_kidx, {};", sf_slots * 4));
    body.push("@!%p_pw0 bra L_X_W5;".into());
    emit_sfb_quarter(&mut body, 0);
    emit_sfb_quarter(&mut body, 2);
    if !b_tiled_scales {
        for q in [0u32, 1u32] {
            if q == 0 {
                body.push("mov.u32 %r_lr, %r_lane;".into());
            } else {
                body.push(format!("add.u32 %r_lr, %r_lane, {};", q * 32));
            }
            body.push("add.u32 %r_wrow, %r_bcol, %r_lr;".into());
            body.push("setp.lt.u32 %p_r_in, %r_wrow, %r_N;".into());
            emit_stage_scale_slots(
                &mut body,
                false,
                "%rd_sfb",
                "%r_wrow",
                "%p_r_in",
                sfa_off,
                q * 4,
                &format!("bw_q{q}"),
            );
        }
    }
    body.push("bra L_X_SFA_TAIL;".into());

    body.push("L_X_W5:".into());
    emit_sfb_quarter(&mut body, 1);
    emit_sfb_quarter(&mut body, 3);
    if !b_tiled_scales {
        for q in [2u32, 3u32] {
            body.push(format!("add.u32 %r_lr, %r_lane, {};", q * 32));
            body.push("add.u32 %r_wrow, %r_bcol, %r_lr;".into());
            body.push("setp.lt.u32 %p_r_in, %r_wrow, %r_N;".into());
            emit_stage_scale_slots(
                &mut body,
                false,
                "%rd_sfb",
                "%r_wrow",
                "%p_r_in",
                sfa_off,
                q * 4,
                &format!("bw_q{q}"),
            );
        }
    }

    body.push("L_X_SFA_TAIL:".into());
    if b_tiled_scales {
        body.push(format!("mul.lo.u32 %r_kpan, %r_kidx, {sf_slots};"));
        body.push("sub.u32 %r_vpan, %r_sf_k_st, %r_kpan;".into());
        body.push(format!("min.u32 %r_vpan, %r_vpan, {sf_slots};"));
        body.push(format!("setp.lt.u32 %p_v, %r_vpan, {sf_slots};"));
        body.push("@!%p_v bra L_X_ARRIVE;".into());
        body.push(format!("mov.b32 %r_wb0, 0x{unit_word:08X};"));
        body.push("add.u32 %r_pan, %r_vpan, %r_pwarp;".into());
        body.push("L_X_TAIL_PAN:".into());
        body.push(format!("setp.ge.u32 %p_v, %r_pan, {sf_slots};"));
        body.push("@%p_v bra L_X_ARRIVE;".into());
        body.push("shl.b32 %r_dst, %r_pan, 9;".into());
        body.push(format!("add.u32 %r_dst, %r_dst, {sfa_off};"));
        body.push("add.u32 %r_dst, %r_dst, %r_sf_r16;".into());
        body.push("add.u32 %r_dst, %r_sbase, %r_dst;".into());
        body.push("st.shared.v4.b32 [%r_dst], {%r_wb0, %r_wb0, %r_wb0, %r_wb0};".into());
        body.push("add.u32 %r_pan, %r_pan, 2;".into());
        body.push("bra L_X_TAIL_PAN;".into());
    }
    body.push("L_X_ARRIVE:".into());
    emit_wo_stage_advance(&mut body, stages, "L_X_K", true);
    body.push("L_X_K_END:".into());
    emit_role_tile_exit(&mut body, "X", active_units);

    // ============================================================================================
    // ROLE 2: Warp 6 (lane 0) — 3D TMA W + optional 2D TMA X + optional 1D Bulk TMA W_scales
    // ============================================================================================
    body.push("L_ROLE_TMA:".into());
    body.push("setp.eq.u32 %p_l0, %r_lane, 0;".into());
    body.push("@!%p_l0 bra L_REJOIN;".into());
    body.push("mov.u64 %rd_tmap_w, tmap_w;".into());
    body.push("cvta.param.u64 %rd_tmap_w, %rd_tmap_w;".into());
    if a_uses_tma {
        body.push("mov.u64 %rd_tmap_a, tmap_a;".into());
        body.push("cvta.param.u64 %rd_tmap_a, %rd_tmap_a;".into());
    }
    if b_tiled_scales {
        body.push("ld.param.u64 %rd_sfb_all, [p_sfb];".into());
        body.push("cvta.to.global.u64 %rd_sfb_all, %rd_sfb_all;".into());
        body.push(format!("shr.u32 %r_kblks, %r_K, {block_shift};"));
        body.push("add.u32 %r_sf_k_st, %r_kblks, 3; shr.u32 %r_sf_k_st, %r_sf_k_st, 2;".into());
        body.push("add.u32 %r_n_tiles_128, %r_N, 127; shr.u32 %r_n_tiles_128, %r_n_tiles_128, 7;".into());
        body.push("mul.wide.u32 %rd_sf_stride, %r_n_tiles_128, %r_sf_k_st;".into());
        body.push("shl.b64 %rd_sf_stride, %rd_sf_stride, 9;".into());
    }
    body.push(format!("add.u32 %r_full_bars, %r_smem, {full_bars_off};"));
    body.push(format!("add.u32 %r_empty_bars, %r_smem, {empty_bars_off};"));
    body.push("mov.u32 %r_stage, 0;".into());
    body.push("mov.u32 %r_par, 0;".into());
    emit_role_tile_enter(
        &mut body, "W", "L_REJOIN", req.groups, tile_m, tile_n, true, false, false, first, false, false, false, cta_group,
    );
    if a_uses_tma {
        if cta_group == 2 {
            body.push(format!("mad.lo.u32 %r_x_arow, %r_peer, {local_m}, %r_arow;"));
        } else {
            body.push("mov.u32 %r_x_arow, %r_arow;".into());
        }
    }
    if b_tiled_scales {
        body.push("shr.u32 %r_nt128, %r_bcol, 7;".into());
        body.push("sub.u32 %r_tmp, %r_n_tiles_128, 1;".into());
        body.push("min.u32 %r_nt128, %r_nt128, %r_tmp;".into());
        body.push("mul.lo.u32 %r_tmp, %r_nt128, %r_sf_k_st;".into());
        body.push("cvt.u64.u32 %rd_ep_off, %r_tmp; shl.b64 %rd_ep_off, %rd_ep_off, 9;".into());
        body.push(format!("cvt.u64.u32 %rd_ep_ptr, {gw};"));
        body.push("mul.lo.u64 %rd_ep_ptr, %rd_ep_ptr, %rd_sf_stride;".into());
        body.push("add.u64 %rd_sfb_tile, %rd_sfb_all, %rd_ep_ptr;".into());
        body.push("add.u64 %rd_sfb_tile, %rd_sfb_tile, %rd_ep_off;".into());
    }

    body.push("mov.u32 %r_kidx, 0;".into());
    body.push("L_W_K:".into());
    body.push("setp.ge.u32 %p_kdone, %r_kidx, %r_kt;".into());
    body.push("@%p_kdone bra L_W_K_END;".into());
    body.push("shl.b32 %r_boff, %r_stage, 3;".into());
    body.push("add.u32 %r_bar, %r_empty_bars, %r_boff;".into());
    body.push("xor.b32 %r_epar, %r_par, 1;".into());
    body.push("L_W_SPIN_E:".into());
    body.push(format!(
        "mbarrier.try_wait.parity.acquire.{sync_scope}.shared::cta.b64 %p_wait, [%r_bar], %r_epar;"
    ));
    body.push("@!%p_wait bra L_W_SPIN_E;".into());
    body.push(format!("mad.lo.u32 %r_sbase, %r_stage, {stage_stride}, %r_smem;"));
    body.push("add.u32 %r_bar, %r_full_bars, %r_boff;".into());
    if b_tiled_scales {
        body.push(format!("mul.lo.u32 %r_kpan, %r_kidx, {sf_slots};"));
        body.push("sub.u32 %r_vpan, %r_sf_k_st, %r_kpan;".into());
        body.push(format!("min.u32 %r_vpan, %r_vpan, {sf_slots};"));
        body.push("shl.b32 %r_wsf_bytes, %r_vpan, 9;".into());
        body.push(format!("add.u32 %r_tx, %r_wsf_bytes, {base_tma_bytes};"));
        body.push("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_bar], %r_tx;".into());
        body.push("cvt.u64.u32 %rd_ep_off, %r_kpan; shl.b64 %rd_ep_off, %rd_ep_off, 9;".into());
        body.push("add.u64 %rd_ep_ptr, %rd_sfb_tile, %rd_ep_off;".into());
        body.push(format!("add.u32 %r_dst, %r_sbase, {sfa_off};"));
        body.push(
            "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%r_dst], [%rd_ep_ptr], %r_wsf_bytes, [%r_bar];"
                .into(),
        );
    } else {
        body.push(format!("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_bar], {base_tma_bytes};"));
    }
    for atom in 0..k_atoms {
        let k_atom_off = atom * atom_bytes;
        let w_atom_off = w_off + atom * (local_n * atom_bytes);
        if atom == 0 {
            body.push(format!("mul.lo.u32 %r_kbyte, %r_kidx, {k_row_bytes};"));
        } else {
            body.push(format!("add.u32 %r_kbyte, %r_kbyte, {atom_bytes};"));
        }
        if w_atom_off == 0 {
            body.push(format!(
                "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%r_sbase], [%rd_tmap_w, {{%r_kbyte, %r_bcol, {gw}}}], [%r_bar];"
            ));
        } else {
            body.push(format!("add.u32 %r_dst, %r_sbase, {w_atom_off};"));
            body.push(format!(
                "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%r_dst], [%rd_tmap_w, {{%r_kbyte, %r_bcol, {gw}}}], [%r_bar];"
            ));
        }
        if a_uses_tma {
            let x_atom_off = x_off + atom * (local_m * atom_bytes);
            body.push(format!("add.u32 %r_dst, %r_sbase, {x_atom_off};"));
            body.push(
                "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%r_dst], [%rd_tmap_a, {%r_kbyte, %r_x_arow}], [%r_bar];"
                    .into(),
            );
        }
        let _ = k_atom_off;
    }
    emit_wo_stage_advance(&mut body, stages, "L_W_K", false);
    body.push("L_W_K_END:".into());
    emit_role_tile_exit(&mut body, "W", active_units);

    // ============================================================================================
    // ROLE 3: Warp 7 (lane 0) — `tcgen05.cp` + `tcgen05.mma` Leader / 2-CTA Peer-Ready Relay
    // ============================================================================================
    body.push("L_ROLE_MMA:".into());
    body.push("setp.eq.u32 %p_l0, %r_lane, 0;".into());
    body.push("@!%p_l0 bra L_REJOIN;".into());
    body.push(format!("add.u32 %r_full_bars, %r_smem, {full_bars_off};"));
    body.push(format!("add.u32 %r_empty_bars, %r_smem, {empty_bars_off};"));
    if cta_group == 2 {
        body.push(format!("add.u32 %r_pfull_bars, %r_smem, {peer_full_bars_off};"));
    }
    body.push(format!("add.u32 %r_tfull_bars, %r_smem, {tfull_bars_off};"));
    body.push(format!("add.u32 %r_tempty_bars, %r_smem, {tempty_bars_off};"));
    body.push("ld.shared.u32 %r_tmem_base, [%r_taddr];".into());
    body.push("mov.u32 %r_stage, 0;".into());
    body.push("mov.u32 %r_par, 0;".into());
    body.push("mov.u32 %r_turn, 0;".into());
    body.push("mov.u32 %r_tpar, 0;".into());
    body.push("mov.u32 %r_tcnt, 0;".into());
    if is_nvfp4 {
        body.push(format!("mov.u32 %r_idesc, {base_idesc};"));
    }
    emit_role_tile_enter(
        &mut body, "MMA", "L_MMA_DRAIN", req.groups, tile_m, tile_n, false, false, false, first, false, false, false, cta_group,
    );
    if cta_group == 2 {
        body.push("@!%p_leader bra L_MMA_PEER;".into());
    }

    body.push("shl.b32 %r_boff, %r_turn, 3;".into());
    body.push("add.u32 %r_bar, %r_tempty_bars, %r_boff;".into());
    body.push("xor.b32 %r_epar, %r_tpar, 1;".into());
    body.push("L_MMA_SPIN_TE:".into());
    body.push(format!(
        "mbarrier.try_wait.parity.acquire.{sync_scope}.shared::cta.b64 %p_wait, [%r_bar], %r_epar;"
    ));
    body.push("@!%p_wait bra L_MMA_SPIN_TE;".into());
    body.push("tcgen05.fence::after_thread_sync;".into());
    body.push(format!("mad.lo.u32 %r_tmem_cur, %r_turn, {turn_stride}, %r_tmem_base;"));

    body.push("mov.u32 %r_kidx, 0;".into());
    body.push("L_MMA_K:".into());
    body.push("setp.ge.u32 %p_kdone, %r_kidx, %r_kt;".into());
    body.push("@%p_kdone bra L_MMA_TILE_END;".into());

    body.push("shl.b32 %r_boff, %r_stage, 3;".into());
    body.push("add.u32 %r_bar, %r_full_bars, %r_boff;".into());
    body.push("L_MMA_SPIN_F:".into());
    body.push("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_wait, [%r_bar], %r_par;".into());
    body.push("@!%p_wait bra L_MMA_SPIN_F;".into());
    if cta_group == 2 {
        body.push("add.u32 %r_bar, %r_pfull_bars, %r_boff;".into());
        body.push("L_MMA_SPIN_PF:".into());
        body.push("mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 %p_wait, [%r_bar], %r_par;".into());
        body.push("@!%p_wait bra L_MMA_SPIN_PF;".into());
    }
    body.push("tcgen05.fence::after_thread_sync;".into());
    body.push(format!("mad.lo.u32 %r_sbase, %r_stage, {stage_stride}, %r_smem;"));

    // Copy all `sf_slots` of `sfa` and `sfb` (`2 * sf_slots` contiguous 512 B SMEM panels) into TMEM.
    let total_sf_panels = 2 * sf_slots;
    emit_smem_desc_base(&mut body, "%rd_da", "%r_da", "%r_sbase", None, sfa_off, desc_sf_template);
    body.push(format!("add.u32 %r_tcol, %r_tmem_base, {sf_tmem_off};"));
    for p in 0..total_sf_panels {
        if p > 0 {
            body.push("add.u64 %rd_da, %rd_da, 32;".into());
            body.push("add.u32 %r_tcol, %r_tcol, 4;".into());
        }
        body.push(format!("tcgen05.cp.{cta_mod}.32x128b.warpx4 [%r_tcol], %rd_da;"));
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
                body.push("setp.ne.u32 %p_acc, %r_kidx, 0;".into());
            } else if ks == 1 {
                body.push("setp.eq.u32 %p_acc, %r_kidx, %r_kidx;".into());
            }
            if !is_nvfp4 {
                let sf_id = ((ks % subtiles_per_slot) * scale_vec) & 3;
                let idesc_k = base_idesc | (sf_id << 29) | (sf_id << 4);
                body.push(format!("mov.u32 %r_idesc, {idesc_k};"));
            }
            let slot = ks / subtiles_per_slot;
            if ks % subtiles_per_slot == 0 {
                body.push(format!("add.u32 %r_tmem_sfa, %r_tmem_base, {};", sf_tmem_off + slot * 4));
                body.push(format!("add.u32 %r_tmem_sfb, %r_tmem_base, {};", sfb_tmem_off + slot * 4));
            }
            body.push(format!(
                "tcgen05.mma.{cta_mod}.{tc_kind} [%r_tmem_cur], {da}, {db}, %r_idesc, [%r_tmem_sfa], [%r_tmem_sfb], %p_acc;"
            ));
        },
    );

    body.push("add.u32 %r_bar, %r_empty_bars, %r_boff;".into());
    if cta_group == 2 {
        body.push(
            "tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%r_bar], %rh0;"
                .into(),
        );
    } else {
        body.push("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r_bar];".into());
    }
    body.push("add.u32 %r_tmp, %r_kidx, 1;".into());
    body.push("setp.eq.u32 %p_last_k, %r_tmp, %r_kt;".into());
    body.push("@!%p_last_k bra L_MMA_K_NEXT;".into());
    body.push("shl.b32 %r_tmp, %r_turn, 3;".into());
    body.push("add.u32 %r_bar, %r_tfull_bars, %r_tmp;".into());
    if cta_group == 2 {
        body.push(
            "tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%r_bar], %rh0;"
                .into(),
        );
    } else {
        body.push("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r_bar];".into());
    }

    body.push("L_MMA_K_NEXT:".into());
    emit_wo_stage_advance(&mut body, stages, "L_MMA_K", false);

    body.push("L_MMA_TILE_END:".into());
    body.push("add.u32 %r_tcnt, %r_tcnt, 1;".into());
    body.push(format!("xor.b32 %r_turn, %r_turn, {};", turns - 1));
    body.push("setp.eq.u32 %p_wrap, %r_turn, 0;".into());
    body.push("@%p_wrap xor.b32 %r_tpar, %r_tpar, 1;".into());
    emit_role_tile_exit(&mut body, "MMA", active_units);

    if cta_group == 2 {
        body.push("L_MMA_PEER:".into());
        body.push("mov.u32 %r_kidx, 0;".into());
        body.push("L_MMA_PEER_K:".into());
        body.push("setp.ge.u32 %p_kdone, %r_kidx, %r_kt;".into());
        body.push("@%p_kdone bra L_MMA_PEER_NEXT;".into());
        body.push("shl.b32 %r_boff, %r_stage, 3;".into());
        body.push("add.u32 %r_bar, %r_full_bars, %r_boff;".into());
        body.push("L_MMA_PEER_SPIN:".into());
        body.push("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_wait, [%r_bar], %r_par;".into());
        body.push("@!%p_wait bra L_MMA_PEER_SPIN;".into());
        body.push("add.u32 %r_bar, %r_pfull_bars, %r_boff;".into());
        body.push("cvt.u64.u32 %rd_pbar, %r_bar;".into());
        body.push("mapa.shared::cluster.u64 %rd_pbar, %rd_pbar, %r_lrank;".into());
        body.push("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%rd_pbar];".into());
        emit_wo_stage_advance(&mut body, stages, "L_MMA_PEER_K", false);
        body.push("L_MMA_PEER_NEXT:".into());
        emit_role_tile_exit(&mut body, "MMA", active_units);
    }

    body.push("L_MMA_DRAIN:".into());
    if cta_group == 2 {
        body.push("@!%p_leader bra L_REJOIN;".into());
    }
    body.push(format!("setp.gt.u32 %p_wait_t, %r_tcnt, {turns};"));
    body.push(format!("sub.u32 %r_di, %r_tcnt, {turns};"));
    body.push("selp.u32 %r_di, %r_di, 0, %p_wait_t;".into());
    body.push("L_MMA_DRAIN_LOOP:".into());
    body.push("setp.ge.u32 %p_kdone, %r_di, %r_tcnt;".into());
    body.push("@%p_kdone bra L_REJOIN;".into());
    body.push(format!("and.b32 %r_tmp, %r_di, {};", turns - 1));
    body.push(format!("shr.u32 %r_epar, %r_di, {};", turns.trailing_zeros()));
    body.push("and.b32 %r_epar, %r_epar, 1;".into());
    body.push("shl.b32 %r_tmp, %r_tmp, 3;".into());
    body.push("add.u32 %r_bar, %r_tempty_bars, %r_tmp;".into());
    body.push("L_MMA_DRAIN_SPIN:".into());
    body.push(format!(
        "mbarrier.try_wait.parity.acquire.{sync_scope}.shared::cta.b64 %p_wait, [%r_bar], %r_epar;"
    ));
    body.push("@!%p_wait bra L_MMA_DRAIN_SPIN;".into());
    body.push("add.u32 %r_di, %r_di, 1;".into());
    body.push("bra L_MMA_DRAIN_LOOP;".into());

    // ============================================================================================
    // ROLE 4: Shared Coalesced Epilogue + Rejoin + Dealloc + Tail-Fill
    // ============================================================================================
    emit_tcgen05_was_a_epilogue_and_tail(
        &mut body,
        spec,
        plan,
        call,
        WasAEpilogueCfg {
            tile_m,
            tile_n,
            out_tile_n: tile_n,
            ep_rows,
            ep_off,
            tfull_bars_off,
            tempty_bars_off,
            tmem_columns: plan.tmem_columns,
            parted: false,
            cta_group,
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
                "%r_nt128", "%r_kpan", "%r_vpan", "%r_pan", "%r_wsf_bytes", "%r_tx",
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
                "%r_da", "%r_db", "%r_lrow", "%r_grow", "%r_gcol", "%r_ep_c", "%r_ep_col",
                "%r_ep_m0", "%r_dst", "%r_cvt", "%r_tmp", "%r_arow_cur",
                "%r_ps0", "%r_ps1", "%r_ps2", "%r_ps3", "%r_ps4", "%r_ps5", "%r_ps6",
            ],
        ),
        PtxRegDecl::named(PtxType::B64, &["%rd_da", "%rd_db", "%rd_da_base", "%rd_db_base"]),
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
    if first {
        reg_decls.extend(first_registers());
    }
    if call.scatter {
        reg_decls.extend(scatter_registers());
    }

    PtxKernel {
        name: kernel_name,
        params,
        directives: KernelDirectives {
            reqntid: Some([plan.threads_per_block, 1, 1]),
            maxntid: None,
            minnctapersm: Some(ctas_per_sm),
            reqnctapercluster: (plan.cluster_ctas > 1).then_some([plan.cluster_ctas, 1, 1]),
        },
        extern_shared_sym: Some("smem_pool".into()),
        reg_decls,
        body: body.into(),
    }
}
