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
//! - Parallel SMEM expert prefix sum (`G <= 512`) + branch-free 9-step binary search replaces
//!   the serial `L_GRP_LOOP` global scan across empty experts.

use rime_cute::{
    BlockScaleKind, MmaAtom, MmaOperandType, SmemStorage, SwizzleMode, TiledMma,
    encode_tcgen05_smem_desc, swizzle_lbo_sbo,
};

use crate::codegen::gemm::epilogue::{
    emit_apply_epilogue_input_scales_f32, emit_apply_gated_input_scales_f32,
    emit_epilogue_store_f32, emit_gmm_unrouted_tail_fill, emit_load_epilogue_scales,
};
use crate::codegen::gemm::gemv::emit_ue8m0_byte_to_f32;
use crate::codegen::gemm::grouped::{
    GroupedCall, GroupedGemmSpec, bank_group, emit_bank_group, emit_load_first, emit_load_scatter,
    emit_scattered_row, first_registers, scatter_registers,
};
use crate::codegen::gemm::hooked::{Element, Kept, epilogue_element};
use crate::codegen::gemm::plan::{
    GemmGatherMode, GemmLaunchPlan, GemmScaleMode, weight_only_tcgen05_stage_and_trailer,
};
use crate::codegen::ir::{
    KernelDirectives, MmaDType, PtxKernel, PtxParam, PtxRegDecl, PtxType,
    emit_smem_desc_addr, emit_tcgen05_local_row_map, encode_tcgen05_idesc_major,
};
use crate::codegen::legalize::NvidiaTargetFacts;
use crate::codegen::tma::{emit_tma_swizzle, tma_atom_subtile_offset};

/// Maximum expert count cached in the SMEM tile-prefix table (`513 * 4 = 2052 B`).
/// Larger group counts fall back cleanly to the linear group walk.
pub(crate) const PREFIX_MAX_GROUPS: u32 = 512;
/// Fixed binary-search step count (`2^9 = 512 >= PREFIX_MAX_GROUPS`).
const PREFIX_BSEARCH_STEPS: u32 = 9;

/// Complete `rime-cute`-derived SMEM, TMEM, and MMA descriptor layout for one Blackwell
/// `tcgen05` weight-only grouped GEMM tile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct WeightOnlyCuteLayout {
    pub tile_m: u32,
    pub tile_n: u32,
    pub tile_k: u32,
    pub stages: u32,
    pub swizzle: SwizzleMode,
    pub atom_bytes: u32,
    pub w_off: u32,
    pub x_off: u32,
    pub stage_stride_bytes: u32,
    pub ep_off: u32,
    pub full_bars_off: u32,
    pub empty_bars_off: u32,
    pub tfull_bars_off: u32,
    pub tempty_bars_off: u32,
    pub taddr_off: u32,
    pub prefix_off: u32,
    pub gath_off: u32,
    pub smem_bytes: u32,
    pub tmem_turns: u32,
    pub tmem_columns: u32,
}

impl WeightOnlyCuteLayout {
    /// Full byte layout matching a planned `GemmLaunchPlan`.
    pub(crate) fn from_plan(plan: GemmLaunchPlan, dtype: MmaDType) -> Self {
        let (w_off, x_off, stage_stride_bytes, trailer_bytes, atom_bytes) =
            weight_only_tcgen05_stage_and_trailer(plan.tile_m, plan.tile_n, plan.tile_k)
                .expect("planned tcgen05 weight-only tile fits SMEM");
        debug_assert_eq!(stage_stride_bytes, plan.stage_stride_bytes);
        let swizzle = if plan.tile_k >= 64 { SwizzleMode::B128 } else { SwizzleMode::B64 };
        debug_assert_eq!(swizzle, plan.swizzle);
        let op_ty = match dtype {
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
            tiled.tmem_columns(plan.tmem_turns).map(|c| c.next_power_of_two().max(32)),
            Some(plan.tmem_columns)
        );
        let ring_bytes = plan.stages * stage_stride_bytes;
        let mut tail = SmemStorage::new(128).expect("128B alignment");
        let ep_rel = tail.tile(plan.tile_m, plan.tile_n, 4).expect("ep_smem fits");
        let mbar_rel = tail
            .tile(1, (2 * plan.stages + 2 * plan.tmem_turns) * 8 + 16, 1)
            .expect("mbar fits");
        let prefix_rel = tail.tile(PREFIX_MAX_GROUPS + 1, 1, 4).expect("prefix fits");
        let gath_rel = tail.tile(plan.tile_m, 1, 4).expect("gath fits");
        debug_assert!(tail.bytes() <= trailer_bytes);
        let ep_off = ring_bytes + ep_rel;
        let full_bars_off = ring_bytes + mbar_rel;
        let empty_bars_off = full_bars_off + plan.stages * 8;
        let tfull_bars_off = empty_bars_off + plan.stages * 8;
        let tempty_bars_off = tfull_bars_off + plan.tmem_turns * 8;
        let taddr_off = tempty_bars_off + plan.tmem_turns * 8;
        let prefix_off = ring_bytes + prefix_rel;
        let gath_off = ring_bytes + gath_rel;
        let smem_bytes = ring_bytes + trailer_bytes;
        debug_assert_eq!(smem_bytes, plan.smem_bytes);
        Self {
            tile_m: plan.tile_m,
            tile_n: plan.tile_n,
            tile_k: plan.tile_k,
            stages: plan.stages,
            swizzle,
            atom_bytes,
            w_off,
            x_off,
            stage_stride_bytes,
            ep_off,
            full_bars_off,
            empty_bars_off,
            tfull_bars_off,
            tempty_bars_off,
            taddr_off,
            prefix_off,
            gath_off,
            smem_bytes,
            tmem_turns: plan.tmem_turns,
            tmem_columns: plan.tmem_columns,
        }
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
    body.push(format!("cvt.rn.f16x2.e2m1x2 %b_h, {byte_reg};"));
    body.push("and.b32 %b_sgn, %b_h, 0x80008000;".into());
    body.push("and.b32 %b_mag, %b_h, 0x7FFF7FFF;".into());
    body.push("shr.u32 %b_mag, %b_mag, 3;".into());
    body.push("or.b32 %b_t, %b_sgn, %b_mag;".into());
    body.push(format!("fma.rn.bf16x2 {dst_reg}, %b_t, {ps_reg}, %b_pz;"));
}

/// Cooperative CTA-wide SMEM expert tile-prefix builder (`G <= PREFIX_MAX_GROUPS`):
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
    body.push(format!("setp.le.u32 %p_use_pfx, %r_G, {PREFIX_MAX_GROUPS};"));
    body.push("@!%p_use_pfx bra L_PFX_BAR;".into());

    // 1. All threads load and compute per-expert tile counts into `prefix[1..=G]` (`prefix[0] = 0`).
    body.push("setp.eq.u32 %p_v, %r_tid, 0;".into());
    body.push("@%p_v st.shared.u32 [%r_pfx_base], 0;".into());
    body.push("mov.u32 %r_bs_i, %r_tid;".into());
    body.push("L_PFX_LD:".into());
    body.push("setp.ge.u32 %p_v, %r_bs_i, %r_G;".into());
    body.push("@%p_v bra L_PFX_LD_DONE;".into());
    body.push("mul.wide.u32 %rd_ep_off, %r_bs_i, 4;".into());
    body.push("add.u64 %rd_ep_ptr, %rd_off, %rd_ep_off;".into());
    body.push("ld.global.u32 %r_gstart, [%rd_ep_ptr];".into());
    body.push("ld.global.u32 %r_gend, [%rd_ep_ptr + 4];".into());
    body.push("setp.ge.u32 %p_empty, %r_gstart, 0x80000000;".into());
    body.push("selp.u32 %r_gstart, 0, %r_gstart, %p_empty;".into());
    body.push("setp.ge.u32 %p_empty, %r_gend, 0x80000000;".into());
    body.push("selp.u32 %r_gend, 0, %r_gend, %p_empty;".into());
    body.push("min.u32 %r_gstart, %r_gstart, %r_M_out;".into());
    body.push("min.u32 %r_gend, %r_gend, %r_M_out;".into());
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
    body.push("mov.u32 %r_total_tiles, 0;".into());
    body.push("shl.b32 %r_tmp, %r_G, 2;".into());
    body.push("add.u32 %r_dst, %r_pfx_base, %r_tmp;".into());
    body.push("@%p_use_pfx ld.shared.u32 %r_total_tiles, [%r_dst];".into());
}

/// Branch-free 9-step SMEM binary search mapping `%r_my_tile < %r_total_tiles` to its unique
/// non-empty expert `%r_g` and base tile `%r_gtile_base = prefix[%r_g]`, then loads clamped
/// `(%r_gstart, %r_gend)` from `%rd_off` once.
pub(crate) fn emit_expert_bsearch_smem(body: &mut Vec<String>) {
    body.push("mov.u32 %r_bs_lo, 0;".into());
    body.push("mov.u32 %r_bs_hi, %r_G;".into());
    for _ in 0..PREFIX_BSEARCH_STEPS {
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
    body.push("mul.wide.u32 %rd_ep_off, %r_g, 4;".into());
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

/// Emits the unified tile-walk prologue for `role` (`"EP"`, `"X"`, `"MMA"`, `"W"`), supporting
/// both the O(log G) SMEM prefix binary search (`G <= 512`) and linear group-walk fallback (`G > 512`).
/// Falls through into `L_{role}_BODY:` with `%r_g`, `%r_gstart`, `%r_gend`, `%r_arow`, `%r_bcol`
/// (or nothing extra for `"MMA"`).
#[allow(clippy::too_many_arguments)]
fn emit_role_tile_enter(
    body: &mut Vec<String>,
    role: &str,
    done_lbl: &str,
    tile_m: u32,
    out_tile_n: u32,
    need_coords: bool,
    need_w_ptrs: bool,
    need_ep_ptrs: bool,
    first: bool,
    has_bias: bool,
    has_b_col_scales: bool,
) {
    let gw = bank_group(first);
    let tile_m_shift = tile_m.trailing_zeros();

    body.push("mov.u32 %r_my_tile, %r_cx;".into());
    body.push("mov.u32 %r_g, 0;".into());
    body.push("mov.u32 %r_gtile_base, 0;".into());
    body.push(format!("@%p_use_pfx bra L_{role}_PTILE;"));
    body.push(format!("bra L_{role}_GRP;"));

    // --- Fast path: G <= 512 SMEM binary search ---
    body.push(format!("L_{role}_PTILE:"));
    body.push("setp.ge.u32 %p_tdone, %r_my_tile, %r_total_tiles;".into());
    body.push(format!("@%p_tdone bra {done_lbl};"));
    if need_coords {
        emit_expert_bsearch_smem(body);
        emit_bank_group(body, first);
        if need_w_ptrs {
            body.push(format!("cvt.u64.u32 %rd_ep_off, {gw};"));
            body.push("mul.lo.u64 %rd_ep_off, %rd_ep_off, %rd_w_stride;".into());
            body.push("add.u64 %rd_wg, %rd_w, %rd_ep_off;".into());
            body.push(format!("cvt.u64.u32 %rd_ep_off, {gw};"));
            body.push("mul.lo.u64 %rd_ep_off, %rd_ep_off, %rd_sf_stride;".into());
            body.push("add.u64 %rd_sfb, %rd_sfb_all, %rd_ep_off;".into());
        }
        if need_ep_ptrs && has_bias {
            body.push(format!("mul.wide.u32 %rd_ep_off, {gw}, %r_N;"));
            body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
            body.push("add.u64 %rd_bias, %rd_bias_all, %rd_ep_off;".into());
        }
        if need_ep_ptrs && has_b_col_scales {
            body.push(format!("mul.wide.u32 %rd_ep_off, {gw}, %r_N;"));
            body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
            body.push("add.u64 %rd_b_col_s, %rd_b_col_all, %rd_ep_off;".into());
        }
        body.push("sub.u32 %r_ltile, %r_my_tile, %r_gtile_base;".into());
        body.push("div.u32 %r_mt, %r_ltile, %r_tn;".into());
        body.push("rem.u32 %r_nt, %r_ltile, %r_tn;".into());
        body.push(format!("mad.lo.u32 %r_arow, %r_mt, {tile_m}, %r_gstart;"));
        body.push(format!("mul.lo.u32 %r_bcol, %r_nt, {out_tile_n};"));
    }
    body.push(format!("bra L_{role}_BODY;"));

    // --- Fallback path: G > 512 linear group walk ---
    body.push(format!("L_{role}_GRP:"));
    body.push("setp.ge.u32 %p_gdone, %r_g, %r_G;".into());
    body.push(format!("@%p_gdone bra {done_lbl};"));
    body.push("mul.wide.u32 %rd_ep_off, %r_g, 4;".into());
    body.push("add.u64 %rd_ep_ptr, %rd_off, %rd_ep_off;".into());
    body.push("ld.global.u32 %r_gstart, [%rd_ep_ptr];".into());
    body.push("ld.global.u32 %r_gend, [%rd_ep_ptr + 4];".into());
    body.push("setp.ge.u32 %p_empty, %r_gstart, 0x80000000;".into());
    body.push("selp.u32 %r_gstart, 0, %r_gstart, %p_empty;".into());
    body.push("setp.ge.u32 %p_empty, %r_gend, 0x80000000;".into());
    body.push("selp.u32 %r_gend, 0, %r_gend, %p_empty;".into());
    body.push("min.u32 %r_gstart, %r_gstart, %r_M_out;".into());
    body.push("min.u32 %r_gend, %r_gend, %r_M_out;".into());
    body.push("setp.ge.u32 %p_empty, %r_gstart, %r_gend;".into());
    body.push(format!("@%p_empty bra L_{role}_GNEXT;"));
    body.push("sub.u32 %r_glen, %r_gend, %r_gstart;".into());
    body.push(format!("add.u32 %r_gtm, %r_glen, {};", tile_m - 1));
    body.push(format!("shr.u32 %r_gtm, %r_gtm, {tile_m_shift};"));
    body.push("mul.lo.u32 %r_gtiles, %r_gtm, %r_tn;".into());
    body.push("add.u32 %r_gtile_end, %r_gtile_base, %r_gtiles;".into());
    body.push("setp.ge.u32 %p_tdone, %r_my_tile, %r_gtile_end;".into());
    body.push(format!("@%p_tdone bra L_{role}_GADV;"));
    if need_coords {
        emit_bank_group(body, first);
        if need_w_ptrs {
            body.push(format!("cvt.u64.u32 %rd_ep_off, {gw};"));
            body.push("mul.lo.u64 %rd_ep_off, %rd_ep_off, %rd_w_stride;".into());
            body.push("add.u64 %rd_wg, %rd_w, %rd_ep_off;".into());
            body.push(format!("cvt.u64.u32 %rd_ep_off, {gw};"));
            body.push("mul.lo.u64 %rd_ep_off, %rd_ep_off, %rd_sf_stride;".into());
            body.push("add.u64 %rd_sfb, %rd_sfb_all, %rd_ep_off;".into());
        }
        if need_ep_ptrs && has_bias {
            body.push(format!("mul.wide.u32 %rd_ep_off, {gw}, %r_N;"));
            body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
            body.push("add.u64 %rd_bias, %rd_bias_all, %rd_ep_off;".into());
        }
        if need_ep_ptrs && has_b_col_scales {
            body.push(format!("mul.wide.u32 %rd_ep_off, {gw}, %r_N;"));
            body.push("shl.b64 %rd_ep_off, %rd_ep_off, 2;".into());
            body.push("add.u64 %rd_b_col_s, %rd_b_col_all, %rd_ep_off;".into());
        }
    }
    body.push(format!("L_{role}_GTILE:"));
    body.push("setp.ge.u32 %p_tdone, %r_my_tile, %r_gtile_end;".into());
    body.push(format!("@%p_tdone bra L_{role}_GADV;"));
    if need_coords {
        body.push("sub.u32 %r_ltile, %r_my_tile, %r_gtile_base;".into());
        body.push("div.u32 %r_mt, %r_ltile, %r_tn;".into());
        body.push("rem.u32 %r_nt, %r_ltile, %r_tn;".into());
        body.push(format!("mad.lo.u32 %r_arow, %r_mt, {tile_m}, %r_gstart;"));
        body.push(format!("mul.lo.u32 %r_bcol, %r_nt, {out_tile_n};"));
    }
    body.push(format!("L_{role}_BODY:"));
}

/// Emits the unified tile-walk footer for `role`.
fn emit_role_tile_exit(body: &mut Vec<String>, role: &str, active_ctas: u32) {
    body.push(format!("add.u32 %r_my_tile, %r_my_tile, {active_ctas};"));
    body.push(format!("@%p_use_pfx bra L_{role}_PTILE;"));
    body.push(format!("bra L_{role}_GTILE;"));
    body.push(format!("L_{role}_GADV:"));
    body.push("mov.u32 %r_gtile_base, %r_gtile_end;".into());
    body.push(format!("L_{role}_GNEXT:"));
    body.push("add.u32 %r_g, %r_g, 1;".into());
    body.push(format!("bra L_{role}_GRP;"));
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
    let (hooks, first) = (call.hooks, call.first);
    let hooked = hooks.epilogue();
    let req = spec.req;
    let is_nvfp4 = matches!(req.scale_mode, GemmScaleMode::WeightOnlyNvFp4);
    let scale_kind = if is_nvfp4 { BlockScaleKind::NvFp4 } else { BlockScaleKind::MxFp8 };
    let block_shift = scale_kind.scale_group_size().trailing_zeros();
    let has_gather = matches!(req.gather_mode, GemmGatherMode::GatheredRows);
    let is_gated = req.epilogue.is_gated_packed();
    let is_bf16 = matches!(req.dtype, MmaDType::Bf16);
    let layout = WeightOnlyCuteLayout::from_plan(plan, req.dtype);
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
    let ctas_per_sm = super::plan::weight_only_ctas_per_sm(
        facts.max_smem_bytes,
        layout.smem_bytes,
        plan.threads_per_block,
    );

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
    if is_gated {
        body.push("shr.u32 %r_ldo, %r_N, 1;".into());
    } else {
        body.push("mov.u32 %r_ldo, %r_N;".into());
    }

    body.push(format!("add.u32 %r_tn, %r_ldo, {};", out_tile_n - 1));
    body.push(format!("div.u32 %r_tn, %r_tn, {out_tile_n};"));
    body.push(format!("add.u32 %r_kt, %r_K, {};", tile_k - 1));
    body.push(format!("div.u32 %r_kt, %r_kt, {tile_k};"));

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
        // 32 arrivals from Warp 4 (X loader) + 64 arrivals from Warps 6..7 (W loader/decoder) = 96.
        body.push(format!("mbarrier.init.shared::cta.b64 [%r_smem + {f_off}], 96;"));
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
        &mut body, "X", "L_REJOIN", tile_m, out_tile_n, true, false, false, first, false, false,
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
    body.push("shl.b32 %r_boff, %r_stage, 3;".into());
    body.push("add.u32 %r_bar, %r_empty_bars, %r_boff;".into());
    body.push("xor.b32 %r_epar, %r_par, 1;".into());
    body.push("L_X_SPIN_E:".into());
    body.push("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_wait, [%r_bar], %r_epar;".into());
    body.push("@!%p_wait bra L_X_SPIN_E;".into());
    body.push("fence.proxy.async.shared::cta;".into());
    body.push(format!("mad.lo.u32 %r_sbase, %r_stage, {stage_stride}, %r_smem;"));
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
        for r_iter in 0..(tile_m / x_rows_per_iter) {
            let r_off = r_iter * x_rows_per_iter;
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
            body.push("mov.b32 %b_out0, 0; mov.b32 %b_out1, 0; mov.b32 %b_out2, 0; mov.b32 %b_out3, 0;".into());
            body.push("@%p_r_in ld.global.v4.b32 {%b_out0, %b_out1, %b_out2, %b_out3}, [%rd_ep_ptr];".into());
            body.push(format!("mad.lo.u32 %r_dst, %r_lr, {atom_bytes}, %r_x_c16;"));
            emit_tma_swizzle(&mut body, "%r_dst", "%r_tmp", layout.swizzle);
            body.push("add.u32 %r_dst, %r_xbase, %r_dst;".into());
            if atom_smem_off > 0 {
                body.push(format!("add.u32 %r_dst, %r_dst, {atom_smem_off};"));
            }
            body.push("st.shared.v4.b32 [%r_dst], {%b_out0, %b_out1, %b_out2, %b_out3};".into());
        }
    }

    body.push("fence.proxy.async.shared::cta;".into());
    body.push("add.u32 %r_bar, %r_full_bars, %r_boff;".into());
    body.push("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into());
    body.push("add.u32 %r_stage, %r_stage, 1;".into());
    body.push(format!("setp.eq.u32 %p_wrap, %r_stage, {stages};"));
    body.push("@%p_wrap mov.u32 %r_stage, 0;".into());
    body.push("@%p_wrap xor.b32 %r_par, %r_par, 1;".into());
    body.push("add.u32 %r_kidx, %r_kidx, 1;".into());
    body.push("bra L_X_K;".into());
    body.push("L_X_K_END:".into());
    emit_role_tile_exit(&mut body, "X", plan.active_ctas);

    // ============================================================================================
    // ROLE 2: Warps 6..7 (threads 192..255) — Coalesced W Loader + Hardware Decoder (0 bank conf)
    // ============================================================================================
    body.push("L_ROLE_W:".into());
    body.push("ld.param.u64 %rd_w, [p_w];".into());
    body.push("cvta.to.global.u64 %rd_w, %rd_w;".into());
    body.push("ld.param.u64 %rd_sfb_all, [p_sfb];".into());
    body.push("cvta.to.global.u64 %rd_sfb_all, %rd_sfb_all;".into());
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
    body.push("shr.u32 %r_wwarp, %r_wtid, 5;".into()); // 0 or 1
    body.push("and.b32 %r_wlane, %r_wtid, 31;".into());
    body.push("and.b32 %r_wsub, %r_wlane, 3;".into()); // 0..3 (4 threads/row)
    body.push("shr.u32 %r_wr0, %r_wlane, 2;".into()); // 0..7 (8 rows/warp)
    body.push("mad.lo.u32 %r_wr0, %r_wwarp, 8, %r_wr0;".into()); // 0..15 across 2 warps
    if is_nvfp4 && is_bf16 {
        body.push("mov.b32 %b_pz, 0x80008000;".into());
    }
    body.push("mov.u32 %r_stage, 0;".into());
    body.push("mov.u32 %r_par, 0;".into());
    emit_role_tile_enter(
        &mut body, "W", "L_REJOIN", tile_m, out_tile_n, true, true, false, first, false, false,
    );

    let elems_per_sub = atom_elems / 4; // 16 for B128, 8 for B64
    let chunks_per_sub = elems_per_sub / 8; // 2 for B128, 1 for B64
    let row_passes = tile_n / 16; // 4 for tile_n=64, 8 for tile_n=128
    let halves = if is_gated { 2u32 } else { 1u32 };
    let passes_per_half = row_passes / halves;

    body.push("mov.u32 %r_kidx, 0;".into());
    body.push("L_W_K:".into());
    body.push("setp.ge.u32 %p_kdone, %r_kidx, %r_kt;".into());
    body.push("@%p_kdone bra L_W_K_END;".into());
    body.push("shl.b32 %r_boff, %r_stage, 3;".into());
    body.push("add.u32 %r_bar, %r_empty_bars, %r_boff;".into());
    body.push("xor.b32 %r_epar, %r_par, 1;".into());
    body.push("L_W_SPIN_E:".into());
    body.push("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_wait, [%r_bar], %r_epar;".into());
    body.push("@!%p_wait bra L_W_SPIN_E;".into());
    body.push("fence.proxy.async.shared::cta;".into());
    body.push(format!("mad.lo.u32 %r_sbase, %r_stage, {stage_stride}, %r_smem;"));
    body.push(format!("mul.lo.u32 %r_kbase, %r_kidx, {tile_k};"));

    for atom in 0..num_atoms {
        let atom_k_off = atom * atom_elems;
        let atom_smem_off = layout.w_off + atom * tile_n * atom_bytes;
        if atom_k_off == 0 {
            body.push(format!("mad.lo.u32 %r_kcol, %r_wsub, {elems_per_sub}, %r_kbase;"));
        } else {
            body.push(format!("add.u32 %r_tmp, %r_kbase, {atom_k_off};"));
            body.push(format!("mad.lo.u32 %r_kcol, %r_wsub, {elems_per_sub}, %r_tmp;"));
        }
        body.push("setp.lt.u32 %p_k_in, %r_kcol, %r_K;".into());
        if is_nvfp4 {
            body.push("shr.u32 %r_kbyte, %r_kcol, 1;".into());
        } else {
            body.push("mov.u32 %r_kbyte, %r_kcol;".into());
        }
        body.push(format!("shr.u32 %r_kblk, %r_kcol, {block_shift};"));

        for half in 0..halves {
            let base_lrow = half * (tile_n / 2);
            let lbl = format!("L_W_P_{atom}_{half}");
            let end_lbl = format!("L_W_PE_{atom}_{half}");
            if base_lrow == 0 {
                body.push("mov.u32 %r_lr, %r_wr0;".into());
            } else {
                body.push(format!("add.u32 %r_lr, %r_wr0, {base_lrow};"));
            }
            body.push("mov.u32 %r_pass, 0;".into());
            body.push(format!("{lbl}:"));
            body.push(format!("setp.ge.u32 %p_v, %r_pass, {passes_per_half};"));
            body.push(format!("@%p_v bra {end_lbl};"));
            if is_gated {
                if half == 0 {
                    // Gate half: global row = bcol + lrow (< ldo).
                    body.push("add.u32 %r_wrow, %r_bcol, %r_lr;".into());
                    body.push("setp.lt.u32 %p_r_in, %r_wrow, %r_ldo;".into());
                } else {
                    // Up half: local row in [tile_n/2, tile_n) -> global row = bcol + ldo + (lrow - tile_n/2).
                    let rel = tile_n / 2;
                    body.push(format!("sub.u32 %r_tmp, %r_lr, {rel};"));
                    body.push("add.u32 %r_tmp, %r_bcol, %r_tmp;".into());
                    body.push("setp.lt.u32 %p_r_in, %r_tmp, %r_ldo;".into());
                    body.push("add.u32 %r_wrow, %r_tmp, %r_ldo;".into());
                }
            } else {
                body.push("add.u32 %r_wrow, %r_bcol, %r_lr;".into());
                body.push("setp.lt.u32 %p_r_in, %r_wrow, %r_N;".into());
            }
            body.push("and.pred %p_r_in, %p_r_in, %p_k_in;".into());
            body.push("selp.u32 %r_wrow, %r_wrow, 0, %p_r_in;".into());

            // Load weight scale byte (1 scale covers all `elems_per_sub` elements since `elems_per_sub <= block_size`).
            body.push("mul.wide.u32 %rd_ep_off, %r_wrow, %r_kblks;".into());
            body.push("cvt.u64.u32 %rd_ep_ptr, %r_kblk;".into());
            body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
            body.push("add.u64 %rd_ep_ptr, %rd_sfb, %rd_ep_off;".into());
            let default_sc = if is_nvfp4 { 0u32 } else { 127u32 };
            body.push(format!("mov.u32 %r_wb, {default_sc};"));
            body.push("@%p_r_in ld.global.u8 %r_wb, [%rd_ep_ptr];".into());

            // Load packed codes (`8 B` NVFP4 / `16 B` MXFP8 for B128; `4 B` / `8 B` for B64).
            body.push("mul.wide.u32 %rd_ep_off, %r_wrow, %r_wkbytes;".into());
            body.push("cvt.u64.u32 %rd_ep_ptr, %r_kbyte;".into());
            body.push("add.u64 %rd_ep_off, %rd_ep_off, %rd_ep_ptr;".into());
            body.push("add.u64 %rd_ep_ptr, %rd_wg, %rd_ep_off;".into());

            if is_nvfp4 {
                if chunks_per_sub == 2 {
                    body.push("mov.b32 %b_wc0, 0; mov.b32 %b_wc1, 0;".into());
                    body.push("@%p_r_in ld.global.v2.b32 {%b_wc0, %b_wc1}, [%rd_ep_ptr];".into());
                } else {
                    body.push("mov.b32 %b_wc0, 0;".into());
                    body.push("@%p_r_in ld.global.b32 %b_wc0, [%rd_ep_ptr];".into());
                }
                // Decode E4M3 scale byte -> `%f_sc` (and pre-raised `%b_ps` for BF16).
                body.push("cvt.u16.u32 %uh0, %r_wb;".into());
                body.push("mov.b16 %h0, %uh0;".into());
                body.push("cvt.rn.f16x2.e4m3x2 %b_qf, %h0;".into());
                body.push("mov.b32 {%h0, %h1}, %b_qf;".into());
                body.push("cvt.f32.f16 %f_sc, %h0;".into());
                if is_bf16 {
                    body.push("mul.f32 %f_sc, %f_sc, 0f77800000;".into());
                    body.push("cvt.rn.bf16x2.f32 %b_ps, %f_sc, %f_sc;".into());
                }
                for ch in 0..chunks_per_sub {
                    body.push(format!("mov.b32 {{%b8_0, %b8_1, %b8_2, %b8_3}}, %b_wc{ch};"));
                    for j in 0..4u32 {
                        let out_reg = format!("%b_out{j}");
                        if is_bf16 {
                            emit_nvfp4_hw_bf16x2_pair(&mut body, &format!("%b8_{j}"), "%b_ps", &out_reg);
                        } else {
                            body.push(format!("cvt.rn.f16x2.e2m1x2 %b_h, %b8_{j};"));
                            body.push("mov.b32 {%h0, %h1}, %b_h;".into());
                            body.push("cvt.f32.f16 %f_w0, %h0;".into());
                            body.push("cvt.f32.f16 %f_w1, %h1;".into());
                            body.push("mul.f32 %f_w0, %f_w0, %f_sc;".into());
                            body.push("mul.f32 %f_w1, %f_w1, %f_sc;".into());
                            body.push(format!("cvt.rn.f16x2.f32 {out_reg}, %f_w1, %f_w0;"));
                        }
                    }
                    // Store 16B chunk `(lrow, sub * chunks_per_sub + ch)` into swizzled SMEM (0 bank conflicts).
                    let col_byte_shift = (chunks_per_sub * 16).trailing_zeros();
                    body.push(format!("shl.b32 %r_tmp, %r_wsub, {col_byte_shift};"));
                    if ch > 0 {
                        body.push(format!("add.u32 %r_tmp, %r_tmp, {};", ch * 16));
                    }
                    body.push(format!("mad.lo.u32 %r_dst, %r_lr, {atom_bytes}, %r_tmp;"));
                    emit_tma_swizzle(&mut body, "%r_dst", "%r_tmp", layout.swizzle);
                    body.push("add.u32 %r_dst, %r_sbase, %r_dst;".into());
                    if atom_smem_off > 0 {
                        body.push(format!("add.u32 %r_dst, %r_dst, {atom_smem_off};"));
                    }
                    body.push("st.shared.v4.b32 [%r_dst], {%b_out0, %b_out1, %b_out2, %b_out3};".into());
                }
            } else {
                // MXFP8: 8-bit E4M3 codes + UE8M0 block scale.
                if chunks_per_sub == 2 {
                    body.push("mov.b32 %b_wc0, 0; mov.b32 %b_wc1, 0; mov.b32 %b_wc2, 0; mov.b32 %b_wc3, 0;".into());
                    body.push("@%p_r_in ld.global.v4.b32 {%b_wc0, %b_wc1, %b_wc2, %b_wc3}, [%rd_ep_ptr];".into());
                } else {
                    body.push("mov.b32 %b_wc0, 0; mov.b32 %b_wc1, 0;".into());
                    body.push("@%p_r_in ld.global.v2.b32 {%b_wc0, %b_wc1}, [%rd_ep_ptr];".into());
                }
                emit_ue8m0_byte_to_f32(&mut body, "%r_wb", "%f_sc");
                let pack_op = if is_bf16 { "cvt.rn.bf16x2.f32" } else { "cvt.rn.f16x2.f32" };
                for ch in 0..chunks_per_sub {
                    for w_in_ch in 0..2u32 {
                        let wc = ch * 2 + w_in_ch;
                        let out_base = w_in_ch * 2;
                        body.push(format!("mov.b32 {{%h0, %h1}}, %b_wc{wc};"));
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
                    let col_byte_shift = (chunks_per_sub * 16).trailing_zeros();
                    body.push(format!("shl.b32 %r_tmp, %r_wsub, {col_byte_shift};"));
                    if ch > 0 {
                        body.push(format!("add.u32 %r_tmp, %r_tmp, {};", ch * 16));
                    }
                    body.push(format!("mad.lo.u32 %r_dst, %r_lr, {atom_bytes}, %r_tmp;"));
                    emit_tma_swizzle(&mut body, "%r_dst", "%r_tmp", layout.swizzle);
                    body.push("add.u32 %r_dst, %r_sbase, %r_dst;".into());
                    if atom_smem_off > 0 {
                        body.push(format!("add.u32 %r_dst, %r_dst, {atom_smem_off};"));
                    }
                    body.push("st.shared.v4.b32 [%r_dst], {%b_out0, %b_out1, %b_out2, %b_out3};".into());
                }
            }
            body.push("add.u32 %r_lr, %r_lr, 16;".into());
            body.push("add.u32 %r_pass, %r_pass, 1;".into());
            body.push(format!("bra {lbl};"));
            body.push(format!("{end_lbl}:"));
        }
    }

    body.push("fence.proxy.async.shared::cta;".into());
    body.push("add.u32 %r_bar, %r_full_bars, %r_boff;".into());
    body.push("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into());
    body.push("add.u32 %r_stage, %r_stage, 1;".into());
    body.push(format!("setp.eq.u32 %p_wrap, %r_stage, {stages};"));
    body.push("@%p_wrap mov.u32 %r_stage, 0;".into());
    body.push("@%p_wrap xor.b32 %r_par, %r_par, 1;".into());
    body.push("add.u32 %r_kidx, %r_kidx, 1;".into());
    body.push("bra L_W_K;".into());
    body.push("L_W_K_END:".into());
    emit_role_tile_exit(&mut body, "W", plan.active_ctas);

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
        &mut body, "MMA", "L_MMA_DRAIN", tile_m, out_tile_n, false, false, false, first, false, false,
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
    let desc_lit = format!("{desc_template}");
    for ks in 0..k_subtiles {
        let w_sub = layout.w_off + tma_atom_subtile_offset(tile_n, atom_bytes, 32, ks);
        let x_sub = layout.x_off + tma_atom_subtile_offset(tile_m, atom_bytes, 32, ks);
        if w_sub == 0 {
            body.push("mov.u32 %r_da, %r_sbase;".into());
        } else {
            body.push(format!("add.u32 %r_da, %r_sbase, {w_sub};"));
        }
        emit_smem_desc_addr(&mut body, "%rd_da", &desc_lit, "%r_da", "%rd_da");
        body.push(format!("add.u32 %r_db, %r_sbase, {x_sub};"));
        emit_smem_desc_addr(&mut body, "%rd_db", &desc_lit, "%r_db", "%rd_db");
        if ks == 0 {
            body.push("setp.ne.u32 %p_acc, %r_kidx, 0;".into());
        } else {
            body.push("setp.eq.u32 %p_acc, %r_tid, %r_tid;".into());
        }
        body.push(format!(
            "tcgen05.mma.cta_group::1.{tc_kind} [%r_tmem_cur], %rd_da, %rd_db, %r_idesc, %p_acc;"
        ));
    }

    body.push("add.u32 %r_bar, %r_empty_bars, %r_boff;".into());
    body.push("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r_bar];".into());
    body.push("add.u32 %r_tmp, %r_kidx, 1;".into());
    body.push("setp.eq.u32 %p_last_k, %r_tmp, %r_kt;".into());
    body.push("@!%p_last_k bra L_MMA_K_NEXT;".into());
    body.push("shl.b32 %r_tmp, %r_turn, 3;".into());
    body.push("add.u32 %r_bar, %r_tfull_bars, %r_tmp;".into());
    body.push("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r_bar];".into());

    body.push("L_MMA_K_NEXT:".into());
    body.push("add.u32 %r_stage, %r_stage, 1;".into());
    body.push(format!("setp.eq.u32 %p_wrap, %r_stage, {stages};"));
    body.push("@%p_wrap mov.u32 %r_stage, 0;".into());
    body.push("@%p_wrap xor.b32 %r_par, %r_par, 1;".into());
    body.push("add.u32 %r_kidx, %r_kidx, 1;".into());
    body.push("bra L_MMA_K;".into());

    body.push("L_MMA_TILE_END:".into());
    body.push("add.u32 %r_tcnt, %r_tcnt, 1;".into());
    body.push("xor.b32 %r_turn, %r_turn, 1;".into());
    body.push("setp.eq.u32 %p_wrap, %r_turn, 0;".into());
    body.push("@%p_wrap xor.b32 %r_tpar, %r_tpar, 1;".into());
    emit_role_tile_exit(&mut body, "MMA", plan.active_ctas);

    // Drain outstanding TMEM turns before `L_REJOIN` / `tcgen05.dealloc`.
    body.push("L_MMA_DRAIN:".into());
    body.push(format!("setp.gt.u32 %p_wait_t, %r_tcnt, {turns};"));
    body.push(format!("sub.u32 %r_di, %r_tcnt, {turns};"));
    body.push("selp.u32 %r_di, %r_di, 0, %p_wait_t;".into());
    body.push("L_MMA_DRAIN_LOOP:".into());
    body.push("setp.ge.u32 %p_kdone, %r_di, %r_tcnt;".into());
    body.push("@%p_kdone bra L_REJOIN;".into());
    body.push("and.b32 %r_tmp, %r_di, 1;".into());
    body.push("shr.u32 %r_epar, %r_di, 1;".into());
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
    body.push("L_ROLE_EP:".into());
    emit_load_scatter(&mut body, call.scatter);
    emit_load_epilogue_scales(&mut body, spec.epilogue_scales, true);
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
    hooks.loads(&mut body);
    body.push(format!("add.u32 %r_tfull_bars, %r_smem, {};", layout.tfull_bars_off));
    body.push(format!("add.u32 %r_tempty_bars, %r_smem, {};", layout.tempty_bars_off));
    body.push(format!("add.u32 %r_ep_base, %r_smem, {};", layout.ep_off));
    body.push("ld.shared.u32 %r_tmem_base, [%r_taddr];".into());
    emit_tcgen05_local_row_map(
        &mut body, tile_n, "%r_tid", "%r_warp", "%r_lrow", "%p_row_base", "%r_tmp",
    );
    body.push("setp.eq.u32 %p_l0, %r_lane, 0;".into());
    body.push("mov.u32 %r_turn, 0;".into());
    body.push("mov.u32 %r_tpar, 0;".into());
    let bias_ptr = req.epilogue.has_bias().then_some("%rd_bias");
    let res_ptr = req.epilogue.has_residual().then_some("%rd_res");
    let acc_in_ptr = req.accumulate.then_some("%rd_acc_in");
    let b_col_ptr = spec.epilogue_scales.has_b_column_scales.then_some("%rd_b_col_s");

    emit_role_tile_enter(
        &mut body,
        "EP",
        "L_REJOIN",
        tile_m,
        out_tile_n,
        true,
        false,
        true,
        first,
        req.epilogue.has_bias(),
        spec.epilogue_scales.has_b_column_scales,
    );

    // Wait for MMA turn to complete, load all `tile_m` FP32 accumulators from TMEM, release TMEM.
    body.push("shl.b32 %r_boff, %r_turn, 3;".into());
    body.push("add.u32 %r_bar, %r_tfull_bars, %r_boff;".into());
    body.push("L_EP_SPIN_TF:".into());
    body.push("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_wait, [%r_bar], %r_tpar;".into());
    body.push("@!%p_wait bra L_EP_SPIN_TF;".into());
    body.push("tcgen05.fence::after_thread_sync;".into());
    body.push(format!("mad.lo.u32 %r_tmem_cur, %r_turn, {turn_stride}, %r_tmem_base;"));
    body.push("shl.b32 %r_tmp, %r_warp, 21;".into());
    body.push("add.u32 %r_tmem_cur, %r_tmem_cur, %r_tmp;".into());

    // Stream `tile_m` FP32 accumulators from TMEM in 16-column chunks into `ep_smem[m, n]`
    // (0 bank conflicts) so live accumulator regs stay capped at 16 regardless of `tile_m`.
    body.push("shl.b32 %r_tmp, %r_lrow, 2;".into());
    body.push("add.u32 %r_dst, %r_ep_base, %r_tmp;".into());
    for chunk in 0..(tile_m / 16) {
        let base = chunk * 16;
        let regs: String = (0..16u32).map(|i| format!("%f{i}")).collect::<Vec<_>>().join(",");
        if base == 0 {
            body.push("mov.u32 %r_tcol, %r_tmem_cur;".into());
        } else {
            body.push(format!("add.u32 %r_tcol, %r_tmem_cur, {base};"));
        }
        body.push(format!("tcgen05.ld.sync.aligned.32x32b.x16.b32 {{{regs}}}, [%r_tcol];"));
        body.push("tcgen05.wait::ld.sync.aligned;".into());
        body.push(format!("@!%p_row_base bra L_EP_WR_SKIP_{chunk};"));
        for m in 0..16u32 {
            let off = (base + m) * tile_n * 4;
            if off == 0 {
                body.push("st.shared.f32 [%r_dst], %f0;".into());
            } else {
                body.push(format!("st.shared.f32 [%r_dst + {off}], %f{m};"));
            }
        }
        body.push(format!("L_EP_WR_SKIP_{chunk}:"));
    }
    body.push("tcgen05.fence::before_thread_sync;".into());
    body.push("bar.warp.sync 0xffffffff;".into());
    body.push("@!%p_l0 bra L_EP_REL_DONE;".into());
    body.push("add.u32 %r_bar, %r_tempty_bars, %r_boff;".into());
    body.push("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into());
    body.push("L_EP_REL_DONE:".into());
    body.push("bar.sync 1, 128;".into());

    // Drain `ep_smem` coalesced across columns (or 1 thread/row for `SUMMED` epilogue hooks).
    let sums_rows = hooked.as_ref().is_some_and(|h| h.program.sums_rows());
    if sums_rows {
        let h = hooked.as_ref().expect("sums_rows implies hooked");
        body.push(format!("setp.lt.u32 %p_v, %r_tid, {tile_m};"));
        body.push("@!%p_v bra L_EP_SUM_DONE;".into());
        body.push("add.u32 %r_grow, %r_arow, %r_tid;".into());
        body.push("setp.lt.u32 %p_r_in, %r_grow, %r_gend;".into());
        let srow = emit_scattered_row(&mut body, call.scatter, "%r_grow", Some("%p_r_in"), "%r_srow");
        body.push("@!%p_r_in bra L_EP_SUM_DONE;".into());
        body.push(format!("mul.lo.u32 %r_tmp, %r_tid, {};", tile_n * 4));
        body.push("add.u32 %r_dst, %r_ep_base, %r_tmp;".into());
        for c in 0..out_tile_n {
            body.push(format!("add.u32 %r_gcol, %r_bcol, {c};"));
            body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_ldo;".into());
            body.push(format!("@!%p_col_ok bra L_EPS_{c};"));
            let c_off = c * 4;
            if is_gated {
                let u_off = (out_tile_n + c) * 4;
                body.push(format!("ld.shared.f32 %f_v0, [%r_dst + {c_off}];"));
                body.push(format!("ld.shared.f32 %f_v1, [%r_dst + {u_off}];"));
                emit_apply_gated_input_scales_f32(
                    &mut body, "%f_v0", "%f_v1", "%r_gcol", "%r_ldo", spec.epilogue_scales, b_col_ptr,
                );
                let element = Element {
                    row: "%r_grow", col: "%r_gcol", stored: srow, group: Some("%r_g"),
                    rows: "%r_M_out", cols: "%r_ldo",
                };
                let kept = Some(Kept { column: c, width: out_tile_n });
                let out = epilogue_element(
                    &mut body, req, spec.round_pre_act, hooked.as_ref(),
                    &["%f_v0", "%f_v1"], element, kept, None, None, None,
                );
                emit_epilogue_store_f32(&mut body, &out, req.output_dtype, "%rd_out", srow, "%r_gcol", "%r_ldo");
            } else {
                body.push(format!("ld.shared.f32 %f_v0, [%r_dst + {c_off}];"));
                emit_apply_epilogue_input_scales_f32(
                    &mut body, "%f_v0", "%r_gcol", spec.epilogue_scales, b_col_ptr,
                );
                let element = Element {
                    row: "%r_grow", col: "%r_gcol", stored: srow, group: Some("%r_g"),
                    rows: "%r_M_out", cols: "%r_ldo",
                };
                let kept = Some(Kept { column: c, width: out_tile_n });
                let out = epilogue_element(
                    &mut body, req, spec.round_pre_act, hooked.as_ref(),
                    &["%f_v0"], element, kept, bias_ptr, res_ptr, acc_in_ptr,
                );
                emit_epilogue_store_f32(&mut body, &out, req.output_dtype, "%rd_out", srow, "%r_gcol", "%r_ldo");
            }
            body.push(format!("L_EPS_{c}:"));
        }
        h.store_kept(&mut body, out_tile_n, |body, regs, dtype, base| {
            let btag = base.trim_start_matches('%');
            body.push("mov.u32 %r_ep_c, %r_bcol;".into());
            for (i, reg) in regs.iter().enumerate() {
                if i > 0 {
                    body.push("add.u32 %r_ep_c, %r_ep_c, 1;".into());
                }
                body.push("setp.lt.u32 %p_col_ok, %r_ep_c, %r_ldo;".into());
                body.push(format!("@!%p_col_ok bra L_EPK_{btag}_{i};"));
                emit_epilogue_store_f32(body, reg, dtype, base, srow, "%r_ep_c", "%r_ldo");
                body.push(format!("L_EPK_{btag}_{i}:"));
            }
        });
        body.push("L_EP_SUM_DONE:".into());
    } else {
        let col_mask = out_tile_n - 1;
        let col_shift = out_tile_n.trailing_zeros();
        let m_stride = 128 / out_tile_n; // 4 for 32, 2 for 64, 1 for 128
        body.push(format!("and.b32 %r_ep_c, %r_tid, {col_mask};"));
        body.push(format!("shr.u32 %r_ep_m0, %r_tid, {col_shift};"));
        body.push("add.u32 %r_gcol, %r_bcol, %r_ep_c;".into());
        body.push("setp.lt.u32 %p_col_ok, %r_gcol, %r_ldo;".into());
        for m_iter in 0..(tile_m / m_stride) {
            let m_off = m_iter * m_stride;
            if m_off == 0 {
                body.push("mov.u32 %r_lr, %r_ep_m0;".into());
            } else {
                body.push(format!("add.u32 %r_lr, %r_ep_m0, {m_off};"));
            }
            body.push("add.u32 %r_grow, %r_arow, %r_lr;".into());
            body.push("setp.lt.u32 %p_r_in, %r_grow, %r_gend;".into());
            body.push("and.pred %p_store, %p_r_in, %p_col_ok;".into());
            let srow = emit_scattered_row(&mut body, call.scatter, "%r_grow", Some("%p_store"), "%r_srow");
            body.push(format!("@!%p_store bra L_EPS_{m_iter};"));
            body.push(format!("mad.lo.u32 %r_tmp, %r_lr, {tile_n}, %r_ep_c;"));
            body.push("shl.b32 %r_tmp, %r_tmp, 2;".into());
            body.push("add.u32 %r_dst, %r_ep_base, %r_tmp;".into());
            if is_gated {
                let u_off = out_tile_n * 4;
                body.push("ld.shared.f32 %f_v0, [%r_dst];".into());
                body.push(format!("ld.shared.f32 %f_v1, [%r_dst + {u_off}];"));
                emit_apply_gated_input_scales_f32(
                    &mut body, "%f_v0", "%f_v1", "%r_gcol", "%r_ldo", spec.epilogue_scales, b_col_ptr,
                );
                let element = Element {
                    row: "%r_grow", col: "%r_gcol", stored: srow, group: Some("%r_g"),
                    rows: "%r_M_out", cols: "%r_ldo",
                };
                let out = epilogue_element(
                    &mut body, req, spec.round_pre_act, hooked.as_ref(),
                    &["%f_v0", "%f_v1"], element, None, None, None, None,
                );
                emit_epilogue_store_f32(&mut body, &out, req.output_dtype, "%rd_out", srow, "%r_gcol", "%r_ldo");
            } else {
                body.push("ld.shared.f32 %f_v0, [%r_dst];".into());
                emit_apply_epilogue_input_scales_f32(
                    &mut body, "%f_v0", "%r_gcol", spec.epilogue_scales, b_col_ptr,
                );
                let element = Element {
                    row: "%r_grow", col: "%r_gcol", stored: srow, group: Some("%r_g"),
                    rows: "%r_M_out", cols: "%r_ldo",
                };
                let out = epilogue_element(
                    &mut body, req, spec.round_pre_act, hooked.as_ref(),
                    &["%f_v0"], element, None, bias_ptr, res_ptr, acc_in_ptr,
                );
                emit_epilogue_store_f32(&mut body, &out, req.output_dtype, "%rd_out", srow, "%r_gcol", "%r_ldo");
            }
            body.push(format!("L_EPS_{m_iter}:"));
        }
    }
    body.push("bar.sync 1, 128;".into());
    body.push("xor.b32 %r_turn, %r_turn, 1;".into());
    body.push("setp.eq.u32 %p_wrap, %r_turn, 0;".into());
    body.push("@%p_wrap xor.b32 %r_tpar, %r_tpar, 1;".into());
    emit_role_tile_exit(&mut body, "EP", plan.active_ctas);

    // ============================================================================================
    // REJOIN, TMEM DEALLOC, AND UNROUTED TAIL ZERO-FILL
    // ============================================================================================
    body.push("L_REJOIN:".into());
    body.push("tcgen05.fence::before_thread_sync;".into());
    body.push("bar.sync 0;".into());
    body.push("setp.eq.u32 %p_w0, %r_warp, 0;".into());
    body.push("@!%p_w0 bra L_AFTER_DEALLOC;".into());
    body.push("tcgen05.fence::after_thread_sync;".into());
    body.push("ld.shared.u32 %r_tmem_base, [%r_taddr];".into());
    body.push(format!(
        "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r_tmem_base, {};",
        layout.tmem_columns
    ));
    body.push("L_AFTER_DEALLOC:".into());
    // Reload tail-fill output/side pointers here so non-epilogue roles carry none of them.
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
    emit_load_scatter(&mut body, call.scatter);
    if hooked.is_some() {
        hooks.loads(&mut body);
    }
    emit_gmm_unrouted_tail_fill(
        &mut body, req, plan.active_ctas, 0, plan.threads_per_block, res_ptr, acc_in_ptr,
        hooked.as_ref(), call.scatter,
    );
    if req.uses_pdl {
        body.push("bar.sync 0;".into());
        body.push("griddepcontrol.launch_dependents;".into());
    }
    body.push("ret;".into());

    let mut reg_decls = vec![
        PtxRegDecl::named(
            PtxType::Pred,
            &[
                "%p_w0", "%p_t0", "%p_l0", "%p_v", "%p_use_pfx", "%p_empty", "%p_gdone",
                "%p_tdone", "%p_kdone", "%p_wait", "%p_wait_t", "%p_wrap", "%p_acc", "%p_last_k",
                "%p_row_base", "%p_r_in", "%p_k_in", "%p_col_ok", "%p_store", "%p_sig_zero",
                "%p_ps0", "%p_n0",
            ],
        ),
        PtxRegDecl::named(PtxType::B8, &["%b8_0", "%b8_1", "%b8_2", "%b8_3"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1", "%h2", "%h3"]),
        PtxRegDecl::named(
            PtxType::B32,
            &[
                "%b_wc0", "%b_wc1", "%b_wc2", "%b_wc3", "%b_out0", "%b_out1", "%b_out2", "%b_out3",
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
                "%r_wr0", "%r_lr", "%r_pass", "%r_src_row", "%r_wrow", "%r_wb", "%r_da", "%r_db",
                "%r_lrow", "%r_grow", "%r_gcol", "%r_ep_c", "%r_ep_m0", "%r_dst", "%r_cvt",
                "%r_tmp", "%r_ps0", "%r_ps1", "%r_ps2", "%r_ps3", "%r_ps4", "%r_ps5", "%r_ps6",
                "%r_nbits",
            ],
        ),
        PtxRegDecl::named(PtxType::B64, &["%rd_da", "%rd_db"]),
        PtxRegDecl::named(
            PtxType::U64,
            &[
                "%rd_a", "%rd_w", "%rd_wg", "%rd_off", "%rd_sfb_all", "%rd_sfb", "%rd_gath",
                "%rd_bias_all", "%rd_bias", "%rd_b_col_all", "%rd_b_col_s", "%rd_res",
                "%rd_acc_in", "%rd_out", "%rd_smem", "%rd_w_stride", "%rd_sf_stride",
                "%rd_ep_off", "%rd_ep_ptr",
            ],
        ),
        PtxRegDecl::bank(PtxType::F32, "%f", 16),
        PtxRegDecl::named(
            PtxType::F32,
            &[
                "%f_sc", "%f_w0", "%f_w1", "%f_v0", "%f_v1", "%f_ab_ts", "%f_ep_tmp",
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
