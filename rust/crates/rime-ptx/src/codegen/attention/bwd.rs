//! Hardware-exact KV-stationary FlashAttention Backward (`dQ`, `dK`, `dV`) direct PTX emitter
//! across ALL NVIDIA GPU generations (`sm_80`/`sm_86`/`sm_89`, `sm_90a`, `sm_100a`/`sm_103a`, `sm_120a`).
//!
//! Algorithm (exact FlashAttention-2/3/4 KV-stationary single-kernel backward):
//! - Grid: `(%ctaid.x = kv_block_id, %ctaid.y = bid_kv, 1)`.
//! - Loads stationary `K[bid_kv, kv_base.., 0..D]` and `V[bid_kv, kv_base.., 0..D]` ONCE into SMEM.
//! - Holds `dK[block_kv, D]` and `dV[block_kv, D]` stationary in TMEM (Blackwell DC) or registers
//!   (Hopper WGMMA / Ampere-Ada-SM120 `mma.sync`) across ALL `gqa_ratio` query heads and Q blocks.
//! - For each `g in 0..gqa_ratio` (`bid_bh = bid_kv * gqa_ratio + g`) and unmasked Q block:
//!   1. `S  = Q @ K^T` (`[block_q, block_kv]`)
//!   2. Score/prob pass: `s_eff = softcap(S * scale_log2e)`, apply mask (`Full`/`Causal`/`SlidingWindow`),
//!      `P = mask ? ex2(s_eff - LSE[q]) : 0`, `P_scaled = P * dcap * (scale_log2e * ln(2))`;
//!      stage `P` -> `smem_p` and `P_scaled` -> `smem_ds` (swizzled).
//!   3. `dP = dO @ V^T` (`[block_q, block_kv]`)
//!   4. `dS = P_scaled * (dP - D_row[q])`; overwrite `smem_ds` (swizzled).
//!   5. `dV += P^T @ dO` (`[block_kv, D]`, MN-major × MN-major into stationary `dV`).
//!   6. `dK += dS^T @ Q` (`[block_kv, D]`, MN-major × MN-major into stationary `dK`).
//!   7. `dQ_tile = dS @ K` (`[block_q, D]`, K-major × MN-major) -> `red.global.add` into `ptr_dq`.
//! - Epilogue: stores stationary `dK` and `dV` ONCE directly to `ptr_dk` and `ptr_dv` (zero atomics).
//!
//! Pure safe Rust (`#![forbid(unsafe_code)]`), zero stubs, zero forward-code fallback.

use rime_cute::{ComposedLayout, SmemStorage};

use crate::codegen::attention::surface::{self, AttentionSurface, Side};
use crate::codegen::attention::plan::{
    band_scratch_bytes, dq_asym_staged, dq_packs_ds_in_tmem, hopper_bwd_consumers, hopper_dq_buf_bytes,
    hopper_fitted_dq_buf_bytes, hopper_reduces_dq, query_slot_bytes,
    split_bf16_128_bwd, wide_heads,
};
use crate::codegen::attention::{
    AttentionCodegenSpec, AttentionLayout, AttentionMask, attention_params, composed_atom_bytes,
    composed_row_bytes, cute_tcgen05_kind, cute_tile_layout, effective_local_swizzle, emit_composed_place,
    emit_score_mask_pred, emit_split_products, emit_tf32_nearest, emit_tf32_round_tile, emit_tf32_split, grad_tile, halves_tiled,
    lanes_of_four, rounds_tiles, splits_products, tf32_registers,
};
use crate::codegen::cute;
use crate::codegen::gemm::epilogue::emit_tmem_barrier;
use crate::codegen::legalize::NvidiaIsaFamily;
use crate::codegen::ir::{
    KernelDirectives, MmaDType, PtxKernel, PtxParam, PtxRegDecl, PtxType, SwizzleMode, align_up,
    emit_tcgen05_local_row_map, encode_smem_matrix_desc,
    encode_tcgen05_smem_desc, hopper_setmaxnreg_budgets, swizzle_lbo_sbo, swizzle_mn_major_lbo_sbo,
};
use crate::codegen::prefetch::{
    Copies, Emit, StepRing, emit_shared_ring, insert_tmem_free, with_ring_registers,
};
use crate::codegen::tma::{
    TmaCopy, emit_elected_tma_issue, emit_smem_ld_addr, emit_tma_expect_tx, emit_tma_tile_atoms,
    emit_tma_tile_atoms_copy, emit_tma_tile_atoms_offset, emit_tma_tile_atoms_rolled,
    target_reduces_vectors, tma_atom_bytes, tma_atom_loop_registers, tma_atom_subtile_offset,
};

const LN2_F32_HEX: &str = "0f3F317218";

/// Materializes one 64-bit TMA descriptor pointer inside an elected loader branch so it does not occupy
/// 2 uniform registers across softmax/MMA mainloops on SM100.
fn emit_tma_desc(body: &mut Vec<String>, reg: &str, sym: &str) {
    body.push(format!("mov.u64 {reg}, {sym};"));
    body.push(format!("cvta.param.u64 {reg}, {reg};"));
}

/// Loads common sequence lengths, scale, and LSE base pointer for Blackwell TMA backward kernels.
/// (Each TMA tensor-map pointer is materialized inside its elected loader branch via [`emit_tma_desc`]
/// so all 4 descriptors stay dead across softmax/MMA mainloops, saving 8 uniform registers on SM100.)
fn emit_bwd_tma_params(body: &mut Vec<String>) {
    body.extend([
        "ld.param.u32 %r_seq_q, [seq_q];".into(),
        "ld.param.u32 %r_seq_kv, [seq_kv];".into(),
        "ld.param.f32 %f_scale, [scale_log2e];".into(),
        format!("mul.f32 %f_scale_ln, %f_scale, {LN2_F32_HEX};"),
        "ld.param.u64 %rd_lse_base, [ptr_lse];".into(),
        "cvta.to.global.u64 %rd_lse_base, %rd_lse_base;".into(),
    ]);
}

/// Loads sequence lengths, scale, 4 TMA tensor maps, dQ/LSE/D bases, head indices, surface setup, and softcap.
/// (`emit_gradient_bases` is deferred to the epilogue so `%rd_dk_base`/`%rd_dv_base` stay dead across the mainloop,
/// saving 4 uniform registers on SM100.)
fn emit_bwd_common_setup(body: &mut Vec<String>, spec: &AttentionCodegenSpec, heads_yz: Option<(&str, &str)>) {
    emit_bwd_tma_params(body);
    emit_dq_base(body, spec);
    emit_d_rows_base(body, spec);
    if let Some((y, z)) = heads_yz {
        surface::emit_backward_heads_on(body, spec, y, z);
    } else {
        surface::emit_backward_heads(body, spec);
    }
    surface::emit_surface_setup(body, spec);
    emit_softcap_constants(body, spec);
}

/// Issues Blackwell `tcgen05` `dQ = dS_smem @ K_smem` into `dst_tmem` (shared by 1-CTA backward and `BackwardDq`).
fn emit_tcgen05_dq_smem_issue(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    (p_swizzle, d_swizzle): (SwizzleMode, SwizzleMode),
    bases: ((&str, u32), (&str, u32)),
    dst_tmem: (&str, u32),
    acc_pred: &str,
    bar_off: u32,
) {
    emit_tcgen05_gemm_issue(
        body,
        spec.dtype,
        spec.block_q,
        spec.head_cols(),
        spec.block_kv,
        false,
        true,
        p_swizzle,
        d_swizzle,
        &[bases],
        dst_tmem,
        acc_pred,
        bar_off,
    );
}

/// Whether a KV-stationary causal backward kernel remaps its 3D CTA/cluster grid so `kv_blk` is
/// outermost ascending (`0..n_kv-1`, longest causal blocks first) and `(batch, head)` innermost.
fn can_causal_bwd_grid_remap(spec: &AttentionCodegenSpec) -> bool {
    !takes_turns(spec)
        && !spec.surface.deterministic
        && spec.walk_mask() == AttentionMask::Causal
        && spec.surface.spans.is_none()
}

/// Shared L2-bounded copy-band parameters `(max_q_rows, min_band_ctas)` for KV-stationary causal
/// backward grid remapping (shared between PTX emission in `bwd.rs` and `cost.rs` wave pricing).
/// Each logical copy `(batch, kv_head, gqa_split)` streams `gqa_group` query heads of `Q + dO`
/// (+ FP32 `dQ` when `adds_dq`); `min_band_ctas` keeps each band at least one full GPU wave wide.
#[allow(clippy::too_many_arguments)]
pub(crate) fn bwd_causal_l2_band_params(
    target_sm: rime_facts::TargetSm,
    dtype: MmaDType,
    head_cols: u32,
    value_cols: u32,
    split_grads: bool,
    adds_dq: bool,
    gqa_group: u32,
    group_x: u32,
) -> Option<(u32, u32)> {
    let l2_bytes = rime_facts::catalog::target_for_sm(target_sm).ok()?.l2_bytes?;
    if l2_bytes <= 0 {
        return None;
    }
    let sms = crate::codegen::legalize::NvidiaTargetFacts::for_sm(target_sm).ok()?.multiprocessors.max(1);
    let elem = u64::from(dtype.element_bits()) / 8;
    let grad_elem = if split_grads { 4u64 } else { elem };
    let dq_elem = if adds_dq { 4u64 } else { 0u64 };
    let copy_row_bytes = u64::from(gqa_group.max(1)).saturating_mul(
        u64::from(head_cols).saturating_mul(elem + dq_elem) + u64::from(value_cols).saturating_mul(grad_elem),
    );
    if copy_row_bytes == 0 {
        return None;
    }
    let max_rows = ((l2_bytes as u64 / 2) / copy_row_bytes).clamp(1, u64::from(u32::MAX)) as u32;
    let min_band_ctas = sms.div_ceil(group_x.max(1));
    Some((max_rows, min_band_ctas))
}

/// Exact balanced head-band partition emitted by [`surface::emit_causal_tile_outer_remap_banded`]
/// for KV-stationary causal backward grids with L2-bounded `Q + dO + dQ` banding.
pub(crate) fn bwd_causal_l2_bands(
    params: Option<(u32, u32)>,
    seq_q: u32,
    total_tiles: u64,
    logical_copies: u64,
) -> super::CausalBandPartition {
    surface::balanced_l2_band_partition(
        params.map(|(max_rows, min_band)| (max_rows, 1, min_band)),
        seq_q,
        total_tiles,
        logical_copies,
    )
}

fn bwd_causal_l2_band(spec: &AttentionCodegenSpec, group_x: u32) -> Option<(&'static str, u32, u32, u32)> {
    let (max_rows, min_band) = bwd_causal_l2_band_params(
        spec.target_sm,
        spec.dtype,
        spec.head_cols(),
        spec.value_cols(),
        spec.surface.split_grads,
        walk_adds_dq(spec),
        spec.bwd_gqa_group(),
        group_x,
    )?;
    Some(("%r_seq_q", max_rows, 1, min_band))
}

fn dq_causal_l2_band(spec: &AttentionCodegenSpec) -> Option<(&'static str, u32, u32, u32)> {
    let (max_kv_rows, cpk) = super::fwd_causal_l2_band_params(
        spec.target_sm,
        spec.dtype,
        spec.head_cols(),
        spec.value_cols(),
        spec.values_share_keys(),
        spec.gqa_ratio,
        spec.packed_heads,
        1,
        1,
    )?;
    Some(("%r_seq_kv", max_kv_rows, cpk, 0))
}

/// Shared scalar U64 register declarations for TMA backward kernels (common bases + caller-specific pointers).
fn bwd_tma_u64_regs(extra: &[&str]) -> PtxRegDecl {
    let base = [
        "%rd_smem", "%rd_tmap_q", "%rd_tmap_k", "%rd_tmap_v", "%rd_tmap_do",
        "%rd_lse_base", "%rd_drow_base", "%rd_dq_base", "%rd_dk_base", "%rd_dv_base",
        "%rd_tmp", "%rd_off", "%rd_ptr",
    ];
    PtxRegDecl::named(PtxType::U64, &[&base[..], extra].concat())
}

/// Shared scalar F32 register declarations for Blackwell `tcgen05` backward kernels (`1-CTA`, `2-CTA`, and `BackwardDq`).
fn bwd_blackwell_f32_regs() -> PtxRegDecl {
    PtxRegDecl::named(
        PtxType::F32,
        &[
            "%f_scale", "%f_scale_ln", "%f_cap", "%f_sc_z", "%f_sc_e", "%f_sc_den",
            "%f_lse", "%f_neg_lse", "%f_drow", "%f_tmp", "%f_t", "%f_dcap",
        ],
    )
}

/// Whether the composite's caller ABI omits `dQ_zeros`: deterministic calls and calls with query-side rotary
/// pullback pass no `dQ_zeros` operand (`stage4_families::operand_layout`).
pub fn caller_two_passes(surface: &AttentionSurface) -> bool {
    !surface.delta
        && (surface.deterministic || surface.rope_pullback.is_some_and(|back| back.query))
}

/// Whether Hopper query-walking backward splits `block_kv == 128` across two independent 64-key consumer
/// warpgroups at `block_q == 64` (shared by `bwd_d_parts`, `build_hopper_wgmma_attn_bwd_kernel`, and `cost.rs`).
pub(crate) const fn hopper_bwd_kv_split(
    family: NvidiaIsaFamily,
    walks_keys: bool,
    dtype: MmaDType,
    block_q: u32,
    block_kv: u32,
    head_cols: u32,
    value_cols: u32,
) -> bool {
    matches!(family, NvidiaIsaFamily::HopperWgmmaTma)
        && !walks_keys
        && !wide_heads(dtype, head_cols, value_cols)
        && block_q == 64
        && block_kv == 128
}

/// Shared column-group grid and `dK`/`dQ` column partition (`(grid, wg_kv, d_parts)`) used by both
/// `single_pass_query_rope_supported` / `supports_gqa_splits` admission and Hopper/`mma.sync` backward codegen.
fn bwd_d_parts(
    spec: &AttentionCodegenSpec,
    family: NvidiaIsaFamily,
    threads_per_block: u32,
) -> (WarpGrid, u32, Vec<(u32, u32)>) {
    let (head_cols, value_cols) = (spec.head_cols(), spec.value_cols());
    match family {
        NvidiaIsaFamily::HopperWgmmaTma => {
            let wide = wide_heads(spec.dtype, head_cols, value_cols);
            let keys_walk = spec.walks_keys();
            let kv_split =
                hopper_bwd_kv_split(family, keys_walk, spec.dtype, spec.block_q, spec.block_kv, head_cols, value_cols);
            let consumer_threads = 128 * hopper_bwd_consumers(keys_walk, wide, spec.block_q, spec.block_kv);
            let wg_kv = if kv_split { 64 } else { spec.block_kv };
            let wg_grid = if kv_split {
                WarpGrid { rows: 4, cols: 1 }
            } else {
                WarpGrid::of(spec.block_q, consumer_threads)
            };
            let d_swizzle = effective_local_swizzle(spec.dtype, head_cols, spec.swizzle);
            let d_atom = tma_atom_bytes(spec.dtype, d_swizzle, head_cols)
                / spec.dtype.checked_tile_bytes(1).unwrap_or(2);
            (wg_grid, wg_kv, wg_grid.parts(head_cols, d_atom))
        }
        _ => {
            let grid = WarpGrid::of(spec.block_q, threads_per_block);
            (grid, spec.block_kv, grid.parts(head_cols, 8))
        }
    }
}

/// Exact Hopper backward SMEM header bytes (`held_off`), shared by `hopper_bwd_smem_regions` and `bwd_header_bytes`.
fn hopper_bwd_header_bytes(spec: &AttentionCodegenSpec, threads: u32) -> u32 {
    let slots_off = 64u32.saturating_add(16u32.saturating_mul(spec.stages));
    let skip_bits = bwd_skips_bits(spec);
    let stage_meta_off = align_up(slots_off.saturating_add(8 * (threads / 32)), 8);
    let hdr_end = stage_meta_off.saturating_add(if skip_bits { 8u32.saturating_mul(spec.stages) } else { 0 });
    align_up(hdr_end.max(1024), 1024)
}

/// Derives Hopper backward SMEM region offsets via `rime_cute::SmemStorage` (single source of truth
/// shared by `hopper_bwd_staged_dk_rope` admission and `build_hopper_wgmma_attn_bwd_kernel` codegen).
#[allow(clippy::type_complexity)]
fn hopper_bwd_smem_regions(spec: &AttentionCodegenSpec, threads: u32) -> (u32, u32, u32, u32, u32, u32, u32, u32, u32, u32, ((u32, u32), (u32, u32))) {
    let keys_walk = spec.walks_keys();
    let slots_off = 64u32 + 16 * spec.stages;
    let skip_bits = bwd_skips_bits(spec);
    let stage_meta_off = align_up(slots_off + 8 * (threads / 32), 8);
    let hdr_end = stage_meta_off + if skip_bits { 8 * spec.stages } else { 0 };
    let ((ring_a, ring_b), (held_a, held_b)) = ring_slots(spec);
    let p_bytes = products_tile_bytes(spec);
    let band_bytes = band_scratch_bytes(spec.surface.orders_band_grads(), keys_walk, spec.block_q, spec.block_kv).unwrap_or(0);
    let mut smem = SmemStorage::new(1024).expect("1024-byte alignment");
    let _ = smem.tile(1, hopper_bwd_header_bytes(spec, threads), 1).expect("hopper bwd header fits u32");
    let held_off = smem.tile(1, held_a + held_b, 1).expect("hopper bwd held fits u32");
    let q_off = smem.tile(spec.stages, ring_a + ring_b, 1).expect("hopper bwd ring fits u32");
    let p_off = smem.bytes();
    let ds_off = if spec.surface.delta {
        p_off
    } else if keys_walk {
        let _ = smem.tile(1, p_bytes, 1).expect("hopper bwd dS fits u32");
        p_off
    } else {
        let _ = smem.tile(1, p_bytes, 1).expect("hopper bwd P fits u32");
        smem.tile(1, p_bytes, 1).expect("hopper bwd dS fits u32")
    };
    let band_off = smem.tile(1, band_bytes, 1).expect("hopper bwd band fits u32");
    let band_orig_off = band_off + 4 * spec.block_q * spec.block_kv;
    let dq_buf_off = smem.bytes();
    (slots_off, stage_meta_off, hdr_end, held_off, q_off, p_off, ds_off, band_off, band_orig_off, dq_buf_off, ((ring_a, ring_b), (held_a, held_b)))
}

/// Whether Hopper `two_walk_wide` stages `dK` in SMEM (`[held_off .. dq_buf_off)`) for in-SMEM inverse RoPE
/// before issuing `red.global.add.v4.f32` / `st.global.v4.f32`: every admitted wide Hopper backward is `64x64`
/// 16-bit, so `K + Q` (`64*4D`) plus `V` (`>= 64*32`) always covers `64 * query_grads_pitch(D)`.
/// Shared by `supports_gqa_splits_geometry`, `build_hopper_wgmma_attn_bwd_kernel`, and `cost.rs`.
pub(crate) const fn hopper_bwd_staged_dk_rope_fits(
    walks_keys: bool,
    two_walk_wide: bool,
    has_key_rope: bool,
) -> bool {
    !walks_keys && two_walk_wide && has_key_rope
}

fn hopper_bwd_staged_dk_rope(spec: &AttentionCodegenSpec, two_walk_wide: bool) -> bool {
    hopper_bwd_staged_dk_rope_fits(
        spec.walks_keys(),
        two_walk_wide,
        spec.surface.rope_pullback.is_some_and(|b| b.key),
    )
}

/// Surface-level eligibility for `spec.surface.gqa_splits`, checked before output-delta early return and
/// legalization so unsupported surfaces (including output-delta calls) never silently ignore `gqa_splits > 1`.
pub(super) fn supports_gqa_splits_surface(spec: &AttentionCodegenSpec) -> bool {
    let splits = spec.surface.gqa_splits;
    if splits <= 1 {
        return true;
    }
    spec.backward()
        && !spec.walks_keys()
        && spec.makes_key_grads()
        && !spec.surface.delta
        && !spec.surface.deterministic
        && !spec.surface.bias_grads
        && spec.gqa_ratio.is_multiple_of(splits)
}

/// Shared KV-row warp grid and `dK` column partition (`(kv_2frag, kv_grid, dk_parts)`) for `mma.sync` backward,
/// used by both `supports_gqa_splits_geometry` admission and `build_mma_sync_attn_bwd_kernel` codegen.
fn mma_sync_bwd_kv_grid(
    spec: &AttentionCodegenSpec,
    uses_tma: bool,
    threads_per_block: u32,
    q_grid: WarpGrid,
) -> (bool, WarpGrid, Vec<(u32, u32)>) {
    let keys_walk = spec.walks_keys();
    let (head_cols, value_cols) = (spec.head_cols(), spec.value_cols());
    let kv_2frag = mma_sync_bwd_kv_2frag_shape(
        uses_tma,
        keys_walk,
        spec.makes_key_grads(),
        spec.dtype,
        spec.surface.split_grads,
        spec.surface.rope_pullback.is_some_and(|b| b.key),
        threads_per_block,
        spec.block_kv,
        head_cols,
        value_cols,
    );
    let kv_grid = if keys_walk {
        q_grid
    } else if kv_2frag {
        WarpGrid { rows: spec.block_kv / 32, cols: 2 }
    } else {
        WarpGrid::of(spec.block_kv, threads_per_block)
    };
    let dk_parts = kv_grid.parts(head_cols, 8);
    (kv_2frag, kv_grid, dk_parts)
}

/// Geometry-dependent `gqa_splits > 1` admission (key RoPE pullback must run in registers or staged SMEM
/// before atomic `dK` reduction rather than post-store global rotation, which would race across split CTAs).
pub(super) fn supports_gqa_splits_geometry(
    spec: &AttentionCodegenSpec,
    family: NvidiaIsaFamily,
    threads_per_block: u32,
    uses_tma: bool,
) -> bool {
    if !supports_gqa_splits_surface(spec) {
        return false;
    }
    if spec.surface.gqa_splits <= 1 {
        return true;
    }
    if let Some(back) = spec.surface.rope_pullback.filter(|b| b.key)
        && !matches!(family, NvidiaIsaFamily::BlackwellTcgen05Tmem)
    {
        let d_parts = match family {
            NvidiaIsaFamily::HopperWgmmaTma => bwd_d_parts(spec, family, threads_per_block).2,
            _ => {
                let (q_grid, _, _) = bwd_d_parts(spec, family, threads_per_block);
                mma_sync_bwd_kv_grid(spec, uses_tma, threads_per_block, q_grid).2
            }
        };
        let two_walk = matches!(family, NvidiaIsaFamily::HopperWgmmaTma)
            && hopper_bwd_two_walk_wide(
                spec.dtype,
                false,
                true,
                false,
                spec.block_q,
                spec.block_kv,
                spec.head_cols(),
                spec.value_cols(),
                spec.surface.spans.is_some(),
                spec.surface.dropout.is_some(),
                false,
                spec.softcap,
                spec.surface.split_grads,
            );
        let staged = two_walk && hopper_bwd_staged_dk_rope(spec, true);
        if !staged && !rope_fits_in_regs(spec, back.rope, &d_parts) {
            return false;
        }
    }
    true
}

/// Whether a backward call takes two passes (`BackwardDq` + `BackwardDkvDq`): deterministic calls (whose unordered
/// adds into `dQ` are disallowed) and cost-selected stationary-`dQ` schedules (`separate_dq`). Non-deterministic
/// calls with `query_rope` rotate each `dQ_j` tile before reduction (`R^T (sum dQ_j) = sum R^T dQ_j`) and zero `dQ`
/// via `zeroed_ret_indices`, avoiding repeating `S` and `dP` across two launches (P1-8).
pub fn two_passes(surface: &AttentionSurface) -> bool {
    !surface.delta && (surface.deterministic || surface.separate_dq)
}

/// Whether Hopper wide-head (`col_split`, `D > 128`) backward splits into two walks (`dV` then `dK+dQ`)
/// sharing one accumulator bank to stay spill-free within the derived `hopper_setmaxnreg_budgets` consumer budget.
/// `halves_regs` (`split_grads` FP32->BF16 conversion) and `2 * s_regs` (`S` + `dP`) have disjoint live ranges,
/// so peak live registers use `(2 * s_regs).max(halves_regs)` rather than summing both (P1-8).
#[allow(clippy::too_many_arguments)]
pub(crate) fn hopper_bwd_two_walk_wide(
    dtype: MmaDType,
    keys_walk: bool,
    makes_keys: bool,
    delta: bool,
    block_q: u32,
    block_kv: u32,
    head_cols: u32,
    value_cols: u32,
    has_spans: bool,
    has_dropout: bool,
    bias_grads: bool,
    softcap: bool,
    split_grads: bool,
) -> bool {
    let wide = wide_heads(dtype, head_cols, value_cols);
    if !wide || keys_walk || !makes_keys || delta {
        return false;
    }
    let consumer_wgs = hopper_bwd_consumers(false, true, block_q, block_kv);
    let consumer_threads = 128 * consumer_wgs;
    let cons_inc_regs = hopper_setmaxnreg_budgets(1 + consumer_wgs, 1).1;
    let wg_grid = WarpGrid::of(block_q, consumer_threads);
    let elem = dtype.checked_tile_bytes(1).unwrap_or(2);
    let d_swz = effective_local_swizzle(dtype, head_cols, SwizzleMode::B128);
    let v_swz = effective_local_swizzle(dtype, value_cols, SwizzleMode::B128);
    let d_atom = tma_atom_bytes(dtype, d_swz, head_cols) / elem;
    let v_atom = tma_atom_bytes(dtype, v_swz, value_cols) / elem;
    let s_regs = wg_grid.parts(block_kv, 8)[0].1 / 2;
    let d_regs = wg_grid.parts(head_cols, d_atom)[0].1 / 2;
    let dv_regs = wg_grid.parts(value_cols, v_atom)[0].1 / 2;
    let v_atom_bytes = tma_atom_bytes(dtype, v_swz, value_cols);
    let v_row_bytes = dtype.checked_tile_bytes(value_cols).unwrap_or(0);
    let num_v_atoms = v_row_bytes.checked_div(v_atom_bytes).unwrap_or(1).max(1);
    let halves_passes = if split_grads {
        let chunks = if num_v_atoms >= 2 && (block_q * v_row_bytes).is_multiple_of(1024) {
            block_q * (value_cols / num_v_atoms) / 8
        } else {
            block_q * value_cols / 8
        };
        chunks.div_ceil(consumer_threads)
    } else {
        0
    };
    let halves_regs = 8 * halves_passes;
    let surface_regs = u32::from(has_spans) * 24
        + u32::from(has_dropout) * 24
        + u32::from(bias_grads) * 24
        + u32::from(softcap) * 4;
    d_regs + dv_regs + (2 * s_regs).max(halves_regs) + surface_regs + 36 > cons_inc_regs
}

/// Whether single-pass `BackwardDkvDq` supports in-tile inverse RoPE on `dQ` for `spec` on `family`.
/// Blackwell (TMEM) and Hopper TMA-reduce (`reduces_dq`) support every rotary layout; non-TMA-reduce
/// Table-139 paths require the rotary slice to fit inside one register chunk (`rope_fits_in_regs`),
/// letting CM02 (`R10`) fall back to two-pass `separate_dq` only for cross-part half-split cases.
pub(super) fn single_pass_query_rope_supported(
    spec: &AttentionCodegenSpec,
    family: NvidiaIsaFamily,
    threads_per_block: u32,
) -> bool {
    let Some(rope) = spec.surface.rope_pullback.filter(|back| back.query).map(|back| back.rope) else {
        return true;
    };
    match family {
        NvidiaIsaFamily::BlackwellTcgen05Tmem => true,
        NvidiaIsaFamily::HopperWgmmaTma => {
            if hopper_reduces_dq_spec(spec) {
                return true;
            }
            let (wg_grid, wg_kv, d_parts) = bwd_d_parts(spec, family, threads_per_block);
            let s_parts = wg_grid.parts(wg_kv, 8);
            let dq_cap = (4 * (s_parts[0].1 / 2)).max(16);
            let mut chunks: Vec<(u32, u32)> = Vec::new();
            for &(first, len) in &d_parts {
                let mut off = 0u32;
                while off < len {
                    let c = dq_cap.min(len - off);
                    chunks.push((first + off, c));
                    off += c;
                }
            }
            rope_fits_in_regs(spec, rope, &chunks)
        }
        NvidiaIsaFamily::AmpereAdaMmaSync | NvidiaIsaFamily::BlackwellConsumerMmaTma => {
            let (_, _, d_parts) = bwd_d_parts(spec, family, threads_per_block);
            rope_fits_in_regs(spec, rope, &d_parts)
        }
    }
}

/// Whether a walk of the queries adds each tile's part into `dQ` (`ptr_dq`): a backward's of one pass (`two_passes`),
/// unless it is a delta call's, which makes `D` there.
pub(super) fn walk_adds_dq(spec: &AttentionCodegenSpec) -> bool {
    !spec.walks_keys() && !spec.surface.delta && !two_passes(&spec.surface)
}

/// Whether the backward writes `ptr_dq`: its queries' gradient, or a delta call's `D`; not the walk of the queries of a
/// call of two passes, whose other pass makes `dQ`.
pub(super) fn writes_dq(spec: &AttentionCodegenSpec) -> bool {
    spec.walks_keys() || spec.surface.delta || walk_adds_dq(spec)
}

/// Whether a backward's CTAs take turns at the partials of each query tile (`ptr_turns`), in the order of their key tiles,
/// drawing their tiles by a ticket (`ptr_ticket`, `emit_ticket`): a deterministic delta call's, whose partials of `D` add
/// into each row. Every other deterministic call takes two passes, which add into nothing another CTA adds into.
pub(super) fn takes_turns(spec: &AttentionCodegenSpec) -> bool {
    !spec.walks_keys() && spec.surface.deterministic && spec.surface.delta
}

/// Grid coordinate `axis` of a backward CTA: its own, or where it takes turns, that of the ticket it drew (`emit_ticket`),
/// so that a CTA waits only on tiles drawn before it, whose CTAs are already running.
pub(super) fn grid_axis(spec: &AttentionCodegenSpec, axis: char) -> String {
    if takes_turns(spec) { format!("%r_tk_{axis}") } else { format!("%ctaid.{axis}") }
}

fn emit_bwd_tile_qrow(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    active_q_off: Option<u32>,
    with_drow: bool,
    skip_lbl: &str,
) -> surface::QueryRow {
    emit_tile_origin(body, spec, "%r_kidx", ("%r_q", "%r_bid_bh", "%r_q_head"), active_q_off);
    let qrow = if spec.packed_heads > 1 {
        body.push("mov.u32 %r_q_row_base, %r_q;".into());
        surface::emit_query_row(body, spec, "0", "%r_local_q")
    } else {
        body.push("add.u32 %r_q_tok, %r_q, %r_local_q;".into());
        surface::query_row(spec, "0")
    };
    body.extend([
        "setp.lt.u32 %p_in_q, %r_q_tok, %r_seq_q;".into(),
        "mov.f32 %f_lse, 0f00000000;".into(),
    ]);
    if with_drow {
        body.push("mov.f32 %f_drow, 0f00000000;".into());
    }
    body.push("and.pred %p_load_q, %p_active_q, %p_in_q;".into());
    surface::emit_lse_tail_zero(body, spec, "0");
    body.push(format!("@!%p_load_q bra {skip_lbl};"));
    surface::emit_stats_row_offset(body, (&qrow.bh, &qrow.tok), "%rd_tmp");
    body.extend([
        "add.u64 %rd_ptr, %rd_lse_base, %rd_off;".into(),
        "ld.global.f32 %f_lse, [%rd_ptr];".into(),
    ]);
    qrow
}

/// Emits the query-tile origin `%r_q` for key-walking `BackwardDq` passes (`walks_keys == true`),
/// reversing causal Q-tile launch order so the heaviest causal query tiles launch first and hide wave tails.
fn emit_bwd_dq_q_origin(body: &mut Vec<String>, spec: &AttentionCodegenSpec) {
    let tokens = spec.tile_tokens();
    if spec.walk_mask() == AttentionMask::Causal {
        body.extend([
            "mov.u32 %r_q, %nctaid.x;".into(),
            "sub.u32 %r_q, %r_q, 1;".into(),
            "mov.u32 %r_q_end, %ctaid.x;".into(),
            "sub.u32 %r_q, %r_q, %r_q_end;".into(),
            format!("mul.lo.u32 %r_q, %r_q, {tokens};"),
        ]);
    } else {
        body.extend([
            "mov.u32 %r_q, %ctaid.x;".into(),
            format!("mul.lo.u32 %r_q, %r_q, {tokens};"),
        ]);
    }
}

/// Emits a deterministic backward's draw of its tile (`AttentionSurface::deterministic`): thread 0 takes the next ticket
/// (`ptr_ticket`, its zeros the count) and hands it to the CTA's threads through shared byte `slot`, which they read as
/// grid coordinates `%r_tk_x`, `%r_tk_y` and `%r_tk_z`, `x` the fastest. Tickets come in the order CTAs hold all they
/// block for (a CTA draws once it has its tensor memory), so one waits only on CTAs that can run to their end.
pub(super) fn emit_ticket(body: &mut Vec<String>, spec: &AttentionCodegenSpec, slot: u32) {
    if !takes_turns(spec) {
        return;
    }
    body.extend([
        "mov.u64 %rd_tk, smem_buf;".into(),
        "cvt.u32.u64 %r_tk_s, %rd_tk;".into(),
        format!("add.u32 %r_tk_s, %r_tk_s, {slot};"),
        "setp.eq.u32 %p_tk, %r_tid, 0;".into(),
        "@!%p_tk bra L_TICKET_DRAWN;".into(),
        "ld.param.u64 %rd_ticket, [ptr_ticket];".into(),
        "cvta.to.global.u64 %rd_ticket, %rd_ticket;".into(),
        "atom.relaxed.gpu.global.add.u32 %r_tk_x, [%rd_ticket], 1;".into(),
        "st.shared.u32 [%r_tk_s], %r_tk_x;".into(),
        "L_TICKET_DRAWN:".into(),
        "bar.sync 0;".into(),
        "ld.shared.u32 %r_tk_z, [%r_tk_s];".into(),
        "bar.sync 0;".into(),
        "mov.u32 %r_tk_s, %nctaid.x;".into(),
        "rem.u32 %r_tk_x, %r_tk_z, %r_tk_s;".into(),
        "div.u32 %r_tk_z, %r_tk_z, %r_tk_s;".into(),
        "mov.u32 %r_tk_s, %nctaid.y;".into(),
        "rem.u32 %r_tk_y, %r_tk_z, %r_tk_s;".into(),
        "div.u32 %r_tk_z, %r_tk_z, %r_tk_s;".into(),
    ]);
}

/// Emits `%rd_dq_base` (`ptr_dq`), where the backward writes it (`writes_dq`): `dQ`, or a delta call's `D`.
/// When TMA reduces `dQ` (`reduces_dq`), the elected lane materializes `%rd_tmap_dq` inside the reduce block so
/// the 64-bit descriptor pointer is not held live across the main loop.
fn emit_dq_base(body: &mut Vec<String>, spec: &AttentionCodegenSpec) {
    if !hopper_reduces_dq_spec(spec) && writes_dq(spec) {
        body.extend(["ld.param.u64 %rd_dq_base, [ptr_dq];".into(), "cvta.to.global.u64 %rd_dq_base, %rd_dq_base;".into()]);
    }
}

/// Shared configuration record for Blackwell warp-specialized keys-first backward schedulers
/// (`Tcgen05KeysFirst` 1-CTA 4-WG and `Tcgen05PairedKeys64` 2-CTA 3-WG), shared between `bwd.rs` and `cost.rs`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BlackwellBwdCfg {
    pub family: NvidiaIsaFamily,
    pub walks_keys: bool,
    pub uses_cta_group_2: bool,
    pub dtype: MmaDType,
    pub swizzle: SwizzleMode,
    pub block_q: u32,
    pub block_kv: u32,
    pub head_dim: u32,
    pub head_cols: u32,
    pub value_dim: u32,
    pub value_cols: u32,
    pub stages: u32,
    pub packed_heads: u32,
    pub key_grads: bool,
    pub query_grads: bool,
    pub adds_query_grads: bool,
    pub delta: bool,
    pub split_grads: bool,
    pub bias_grads: bool,
    pub has_spans: bool,
    pub pk64_sparse_bits: bool,
    pub has_dropout: bool,
    pub has_fill: bool,
    pub disallowed_surface: bool,
    pub pk64_disallowed_surface: bool,
    pub multi_tile: bool,
}

const fn blackwell_bwd_kf_common(c: BlackwellBwdCfg) -> bool {
    matches!(c.family, NvidiaIsaFamily::BlackwellTcgen05Tmem)
        && !c.walks_keys
        && matches!(c.dtype, MmaDType::Bf16)
        && matches!(c.swizzle, SwizzleMode::B128)
        && c.block_q == 64
        && c.block_kv == 128
        && c.head_dim == c.head_cols
        && c.value_dim == c.value_cols
        && c.key_grads
        && !c.delta
        && !c.split_grads
        && !c.bias_grads
        && !c.has_dropout
        && !c.has_fill
}

/// Single source of truth for whether a 1-CTA Blackwell backward runs the 4-WG (`512`-thread)
/// `Tcgen05KeysFirst` pipeline (`64x128`, `D = Dv ∈ {64, 128}`, BF16, `B128`, `TURNS = 2`).
pub(crate) const fn blackwell_bwd_keys_first_cfg(c: BlackwellBwdCfg) -> bool {
    blackwell_bwd_kf_common(c)
        && !c.uses_cta_group_2
        && c.packed_heads == 1
        && !c.has_spans
        && !c.disallowed_surface
        && c.head_cols == c.value_cols
        && matches!(c.head_cols, 64 | 128)
        && c.stages >= 3
        && c.query_grads
        && c.adds_query_grads
        && c.multi_tile
}

/// Surface flags excluded from `Tcgen05KeysFirst` (shared between `bwd.rs` and `cost.rs`).
pub(crate) fn blackwell_bwd_keys_first_surface_disallowed(surface: &super::AttentionSurface) -> bool {
    surface.bias.is_some()
        || surface.deterministic
        || surface.rope_pullback.is_some()
        || surface.sinks.is_some()
}

/// Surface flags excluded from two-pass `Tcgen05PairedKeys64` (`!adds_dq`, allowing `rope_pullback`
/// whenever `gqa_splits <= 1`).
pub(crate) fn blackwell_bwd_paired_keys64_surface_disallowed(
    surface: &super::AttentionSurface,
    gqa_splits: u32,
) -> bool {
    surface.bias.is_some()
        || surface.deterministic
        || surface.sinks.is_some()
        || (surface.rope_pullback.is_some() && gqa_splits > 1)
}

/// Whether `surface` runs the single-run bitmask-sparse `Tcgen05PairedKeys64` path (`!adds_dq`).
pub(crate) fn blackwell_bwd_paired_keys64_sparse_bits_surface(surface: &super::AttentionSurface) -> bool {
    !surface.output_only
        && !surface.fill
        && surface.spans.is_some_and(|s| s.bits && s.runs == 1 && !s.ids)
        && !surface.key_id_heads.is_some_and(|n| n > 1)
}

pub(super) fn blackwell_bwd_keys_first_for(spec: &AttentionCodegenSpec, max_smem_bytes: u32) -> Option<u32> {
    let Ok((family, _)) = spec.tile_family() else {
        return None;
    };
    let multi_tile = super::mask_may_walk_multiple_tiles(
        spec.walks_keys(),
        spec.walk_mask(),
        spec.tile_tokens(),
        spec.block_kv,
        spec.bwd_gqa_group(),
    );
    let cfg = BlackwellBwdCfg {
        family,
        walks_keys: spec.walks_keys(),
        uses_cta_group_2: spec.uses_cta_group_2,
        dtype: spec.dtype,
        swizzle: spec.swizzle,
        block_q: spec.block_q,
        block_kv: spec.block_kv,
        head_dim: spec.head_dim,
        head_cols: spec.head_cols(),
        value_dim: spec.value_dim,
        value_cols: spec.value_cols(),
        stages: spec.stages,
        packed_heads: spec.packed_heads,
        key_grads: spec.makes_key_grads(),
        query_grads: !spec.surface.delta,
        adds_query_grads: walk_adds_dq(spec),
        delta: spec.surface.delta,
        split_grads: spec.surface.split_grads,
        bias_grads: spec.surface.bias_grads,
        has_spans: spec.surface.spans.is_some(),
        pk64_sparse_bits: spec.pk64_sparse_bits(),
        has_dropout: spec.surface.dropout.is_some(),
        has_fill: spec.surface.fill,
        disallowed_surface: blackwell_bwd_keys_first_surface_disallowed(&spec.surface),
        pk64_disallowed_surface: blackwell_bwd_paired_keys64_surface_disallowed(
            &spec.surface,
            spec.bwd_gqa_splits(),
        ),
        multi_tile,
    };
    if !blackwell_bwd_keys_first_cfg(cfg) {
        return None;
    }
    blackwell_bwd_keys_first_smem(spec.head_cols(), spec.stages, max_smem_bytes)
}

/// Derived header and tile byte offsets for `Tcgen05KeysFirst` & `Tcgen05PairedKeys64` at `stages >= 2`.
struct KfHeaderLayout {
    q_full_off: u32,
    q_empty_off: u32,
    q_col_full_off: u32,
    q_col_empty_off: u32,
    stats_full_off: u32,
    stats_empty_off: u32,
    tmem_slot_off: u32,
    slots_off: u32,
    stats_off: u32,
    hdr_bytes: u32,
}

struct KeysFirstSmemLayout {
    hdr: KfHeaderLayout,
    k_off: u32,
    v_off: u32,
    q_slots_off: u32,
    ds_off: u32,
    dq_off: u32,
    total_bytes: u32,
}

/// Per-stage SMEM bytes for `Tcgen05KeysFirst` & `Tcgen05PairedKeys64` query-row statistics:
/// 64 × F32 `LSE` (`[0..256)`), 64 × F32 `D` (`[256..512)`), and 64 × F32 `lse_tail` (`[512..768)`).
const KF_STATS_STAGE_BYTES: u32 = 768;

fn kf_smem_header_layout(
    q_full_off: u32,
    split_q_col_ring: bool,
    warp_slots_bytes: u32,
    stages: u32,
) -> Option<KfHeaderLayout> {
    let stage_bar = 8u32.checked_mul(stages)?;
    let q_empty_off = q_full_off.checked_add(stage_bar)?;
    let after_q = q_empty_off.checked_add(stage_bar)?;
    let (q_col_full_off, q_col_empty_off, stats_full_off) = if split_q_col_ring {
        let qce = after_q.checked_add(stage_bar)?;
        (after_q, qce, qce.checked_add(stage_bar)?)
    } else {
        (after_q, after_q, after_q)
    };
    let stats_empty_off = stats_full_off.checked_add(stage_bar)?;
    let tmem_slot_off = stats_empty_off.checked_add(stage_bar)?;
    let slots_off = align_up(tmem_slot_off.checked_add(4)?, 8);
    let stats_off = align_up(slots_off.checked_add(warp_slots_bytes)?, 16);
    let hdr_bytes = align_up(stats_off.checked_add(stages.checked_mul(KF_STATS_STAGE_BYTES)?)?, 1024);
    Some(KfHeaderLayout {
        q_full_off,
        q_empty_off,
        q_col_full_off,
        q_col_empty_off,
        stats_full_off,
        stats_empty_off,
        tmem_slot_off,
        slots_off,
        stats_off,
        hdr_bytes,
    })
}

fn keys_first_smem_layout(head_cols: u32, stages: u32, max_smem_bytes: u32) -> Option<KeysFirstSmemLayout> {
    if stages < 3 {
        return None;
    }
    let k_bytes = align_up(128u32.checked_mul(head_cols)?.checked_mul(2)?, 1024);
    let q_bytes = align_up(64u32.checked_mul(head_cols)?.checked_mul(2)?, 1024);
    let dq_bytes = align_up(64u32.checked_mul(head_cols)?.checked_mul(4)?, 1024);
    let stage_bytes = q_bytes.checked_mul(2)?;
    let hdr = kf_smem_header_layout(104, false, 128, stages)?;
    let mut sm = SmemStorage::new(1024).ok()?;
    let _ = sm.tile(1, hdr.hdr_bytes, 1).ok()?;
    let k_off = sm.tile(1, k_bytes, 1).ok()?;
    let v_off = sm.tile(1, k_bytes, 1).ok()?;
    let q_slots_off = sm.tile(stages, stage_bytes, 1).ok()?;
    let ds_off = sm.tile(2, 16_384, 1).ok()?;
    let dq_off = sm.tile(1, dq_bytes, 1).ok()?;
    let total_bytes = sm.bytes();
    (total_bytes <= max_smem_bytes).then_some(KeysFirstSmemLayout {
        hdr,
        k_off,
        v_off,
        q_slots_off,
        ds_off,
        dq_off,
        total_bytes,
    })
}

/// Derives exact `total_smem_bytes` for `Tcgen05KeysFirst` at `stages` (derived from `SmemStorage` and
/// `max_smem_bytes` with no hardcoded stage cap, shared across pricing, legalization, ABI, and emission).
pub(crate) fn blackwell_bwd_keys_first_smem(
    head_cols: u32,
    stages: u32,
    max_smem_bytes: u32,
) -> Option<u32> {
    keys_first_smem_layout(head_cols, stages, max_smem_bytes).map(|l| l.total_bytes)
}

/// Derived header and tile byte offsets for `Tcgen05PairedKeys64` (`cta_group::2`, `M=128`, `64x128`,
/// `TURNS = 2`, `stages >= 2`): both 3-WG (`384t/CTA`) two-pass `dK+dV` (`D, Dv ∈ {128, 256}`, with
/// optional sparse-bits metadata + GQA head packing) and 4-WG (`512t/CTA`) fused single-pass `dK+dV+dQ`.
struct PairedKeys64SmemLayout {
    hdr: KfHeaderLayout,
    act_full_off: u32,
    act_empty_off: u32,
    stage_kidx_off: u32,
    q_bits_off: u32,
    k_off: u32,
    v_off: u32,
    p_t_off: u32,
    q_slots_off: u32,
    q_col_slots_off: u32,
    q_row_bytes: u32,
    half_stage_bytes: u32,
    total_bytes: u32,
}

fn paired_keys64_smem_layout(
    head_cols: u32,
    value_cols: u32,
    stages: u32,
    sparse_bits: bool,
    tile_tokens: u32,
    max_smem_bytes: u32,
) -> Option<PairedKeys64SmemLayout> {
    if stages < 2 {
        return None;
    }
    let k_bytes = align_up(64u32.checked_mul(head_cols)?.checked_mul(2)?, 1024);
    let v_bytes = align_up(64u32.checked_mul(value_cols)?.checked_mul(2)?, 1024);
    let q_row_bytes = align_up(32u32.checked_mul(head_cols)?.checked_mul(2)?, 1024);
    let do_row_bytes = align_up(32u32.checked_mul(value_cols)?.checked_mul(2)?, 1024);
    let half_stage_bytes = q_row_bytes.checked_add(do_row_bytes)?;
    let (act_full_off, act_empty_off, q_full_base) = if sparse_bits {
        let af = 112u32;
        let ae = af.checked_add(8u32.checked_mul(stages)?)?;
        let qf = ae.checked_add(8u32.checked_mul(stages)?)?;
        (af, ae, qf)
    } else {
        (0, 0, 112)
    };
    let mut hdr = kf_smem_header_layout(q_full_base, true, 96, stages)?;
    let (stage_kidx_off, q_bits_off) = if sparse_bits {
        let after_stats = hdr.stats_off.checked_add(stages.checked_mul(KF_STATS_STAGE_BYTES)?)?;
        let sk = align_up(after_stats, 4);
        let qb = align_up(sk.checked_add(4u32.checked_mul(stages)?)?, 8);
        let bits_bytes = stages.checked_mul(tile_tokens.checked_mul(8)?)?;
        hdr.hdr_bytes = align_up(qb.checked_add(bits_bytes)?, 1024);
        (sk, qb)
    } else {
        (0, 0)
    };
    let mut sm = SmemStorage::new(1024).ok()?;
    let _ = sm.tile(1, hdr.hdr_bytes, 1).ok()?;
    let k_off = sm.tile(1, k_bytes, 1).ok()?;
    let v_off = sm.tile(1, v_bytes, 1).ok()?;
    let p_t_off = sm.tile(2, 16_384, 1).ok()?;
    let q_slots_off = sm.tile(stages, half_stage_bytes, 1).ok()?;
    let q_col_slots_off = sm.tile(stages, half_stage_bytes, 1).ok()?;
    let total_bytes = sm.bytes();
    (total_bytes <= max_smem_bytes).then_some(PairedKeys64SmemLayout {
        hdr,
        act_full_off,
        act_empty_off,
        stage_kidx_off,
        q_bits_off,
        k_off,
        v_off,
        p_t_off,
        q_slots_off,
        q_col_slots_off,
        q_row_bytes,
        half_stage_bytes,
        total_bytes,
    })
}

/// Derives exact `total_smem_bytes` for two-pass `Tcgen05PairedKeys64` (`stages >= 2`).
pub(crate) fn blackwell_bwd_paired_keys64_smem(
    head_cols: u32,
    value_cols: u32,
    stages: u32,
    sparse_bits: bool,
    tile_tokens: u32,
    max_smem_bytes: u32,
) -> Option<u32> {
    paired_keys64_smem_layout(
        head_cols, value_cols, stages, sparse_bits, tile_tokens, max_smem_bytes,
    )
    .map(|l| l.total_bytes)
}

/// Single source of truth for whether a 2-CTA Blackwell `64x128` backward runs 3-WG (`384t/CTA`)
/// two-pass `Tcgen05PairedKeys64` (`TURNS = 2`, `stages >= 2`, `D, Dv ∈ {128, 256}`, with optional
/// `rope_pullback.key`, single-run `spans.bits`, and GQA `packed_heads`).
pub(crate) const fn blackwell_bwd_paired_keys64_cfg(c: BlackwellBwdCfg) -> bool {
    let spans_ok = !c.has_spans || c.pk64_sparse_bits;
    let packed_ok = c.packed_heads == 1
        || (c.pk64_sparse_bits
            && c.packed_heads > 1
            && 64u32.is_multiple_of(c.packed_heads)
            && (64 / c.packed_heads) >= 2
            && (64 / c.packed_heads).is_multiple_of(2));
    blackwell_bwd_kf_common(c)
        && c.uses_cta_group_2
        && !c.adds_query_grads
        && c.head_cols.is_multiple_of(128)
        && c.value_cols.is_multiple_of(128)
        && c.head_cols <= 256
        && c.value_cols <= 256
        && spans_ok
        && packed_ok
        && !c.pk64_disallowed_surface
        && c.stages >= 2
}

pub(super) fn blackwell_bwd_paired_keys64_for(spec: &AttentionCodegenSpec, max_smem_bytes: u32) -> Option<u32> {
    if !spec.supports_blackwell_paired_keys64() {
        return None;
    }
    blackwell_bwd_paired_keys64_smem(
        spec.head_cols(),
        spec.value_cols(),
        spec.stages,
        spec.pk64_sparse_bits(),
        spec.tile_tokens(),
        max_smem_bytes,
    )
}

/// Single source of truth for whether Blackwell `cta_group::2` pair backward runs 3-WG (`384`-thread/CTA)
/// warp specialization (Compute WG 0 + dedicated `dQ` Drain WG 1 + Load/MMA WG 2).
pub(crate) const fn blackwell_pair_bwd_ws_3wg_cfg(
    uses_cta_group_2: bool,
    adds_query_grads: bool,
    delta: bool,
) -> bool {
    uses_cta_group_2 && adds_query_grads && !delta
}

pub(super) fn blackwell_pair_bwd_ws_3wg(spec: &AttentionCodegenSpec) -> bool {
    blackwell_pair_bwd_ws_3wg_cfg(spec.uses_cta_group_2, walk_adds_dq(spec), spec.surface.delta)
}

fn hopper_reduces_dq_spec(spec: &AttentionCodegenSpec) -> bool {
    walk_adds_dq(spec)
        && matches!(spec.tile_family(), Ok((NvidiaIsaFamily::HopperWgmmaTma, _)))
        && hopper_reduces_dq(
            NvidiaIsaFamily::HopperWgmmaTma,
            spec.dtype,
            spec.block_q,
            spec.head_cols(),
            spec.value_cols(),
            spec.surface.split_grads,
        )
        .unwrap_or(false)
}

/// Whether the walk of the queries adds each tile's part of `dQ` through a tile of fp32 words in shared memory that TMA
/// adds into `dQ` (`tmap_dq`, `cp.reduce.async.bulk.tensor`): Hopper's `hopper_reduces_dq` and Blackwell's 1-CTA
/// `Tcgen05KeysFirst`.
pub(super) fn reduces_dq(spec: &AttentionCodegenSpec, max_smem_bytes: u32) -> bool {
    blackwell_bwd_keys_first_for(spec, max_smem_bytes).is_some()
        || hopper_reduces_dq_spec(spec)
}

/// `reduces_dq`'s tile of fp32 `dQ`: the widest swizzle whose lines its rows fill, its boxes a line wide, and its bytes,
/// which a stage of 16-bit queries and their gradient as wide holds exactly.
pub(super) fn dq_tile(spec: &AttentionCodegenSpec) -> (SwizzleMode, u32) {
    let swizzle = effective_local_swizzle(MmaDType::Tf32, spec.head_cols(), SwizzleMode::B128);
    (swizzle, 4 * spec.block_q * spec.head_cols())
}

/// Runs can overlap, and validity IDs or packed bits can remove all
/// but one key even in a wide run. Visit distinct keys only until the
/// second, across the entire sequence rather than just this CTA. For
/// a packed mask, skip zero words and jump straight to the next bit.
fn emit_sparse_support(body: &mut Vec<String>, spec: &AttentionCodegenSpec, spans: super::KeySpans, slot: &str, tag: &str) {
    let done = format!("L_SUPPORT_DONE_{tag}");
    body.push(format!("setp.eq.u32 %p_single{slot}, %r_tid, %r_tid;"));
    // Keep the first visible key plus one, zero while there is none.
    body.push("mov.u32 %r_support_seen, 0;".into());
    for run in 0..spans.runs {
        let find = format!("L_SUPPORT_FIND_{tag}_{run}");
        let next = format!("L_SUPPORT_NEXT_{tag}_{run}");
        body.extend([
            format!("max.u32 %r_support_at, %r_support_begin, %r_sf_lo{slot}_{run};"),
            format!("min.u32 %r_support_limit, %r_support_end, %r_sf_hi{slot}_{run};"),
            format!("{find}:"),
            "setp.ge.u32 %p_sf, %r_support_at, %r_support_limit;".into(),
            format!("@%p_sf bra {next};"),
        ]);
        if spans.bits {
            body.extend([
                "shr.u32 %r_sf_t, %r_support_at, 5;".into(),
                "setp.ge.u32 %p_sf, %r_sf_t, %r_sf_words;".into(),
                format!("@%p_sf bra {next};"),
                "mul.wide.u32 %rd_sf, %r_sf_t, %r_seq_q;".into(),
                "shl.b64 %rd_sf, %rd_sf, 2;".into(),
                format!("add.u64 %rd_sf_ptr, %rd_sf_bits{slot}, %rd_sf;"),
                "ld.global.u32 %r_sf_w, [%rd_sf_ptr];".into(),
                "and.b32 %r_sf_t, %r_support_at, 31;".into(),
                "shr.u32 %r_sf_w, %r_sf_w, %r_sf_t;".into(),
                "setp.eq.u32 %p_sf, %r_sf_w, 0;".into(),
                // popc((x-1) XOR x) = 1 + ctz(x) for nonzero x.
                "sub.u32 %r_sf_a, %r_sf_w, 1;".into(),
                "xor.b32 %r_sf_a, %r_sf_a, %r_sf_w;".into(),
                "popc.b32 %r_sf_a, %r_sf_a;".into(),
                "@%p_sf sub.u32 %r_sf_a, 32, %r_sf_t;".into(),
                "add.u32 %r_support_at, %r_support_at, %r_sf_a;".into(),
                format!("@%p_sf bra {find};"),
                "setp.gt.u32 %p_sf, %r_support_at, %r_support_limit;".into(),
                format!("@%p_sf bra {next};"),
            ]);
        } else {
            body.push("add.u32 %r_support_at, %r_support_at, 1;".into());
        }
        if spans.ids {
            body.push("sub.u32 %r_sf_kt, %r_support_at, 1;".into());
            surface::emit_key_id(body, spec, slot, "%r_sf_kt");
            body.push(format!("setp.ne.u32 %p_sf, %r_sf_id{slot}, %r_sf_kid;"));
            body.push(format!("@%p_sf bra {find};"));
        }
        if run != 0 {
            body.push("setp.eq.u32 %p_sf, %r_support_at, %r_support_seen;".into());
            body.push(format!("@%p_sf bra {find};"));
        }
        body.extend([
            format!("setp.eq.u32 %p_single{slot}, %r_support_seen, 0;"),
            format!("@!%p_single{slot} bra {done};"),
            "mov.u32 %r_support_seen, %r_support_at;".into(),
            format!("bra {find};"),
            format!("{next}:"),
        ]);
    }
    body.push(format!("{done}:"));
}

/// An output-only softmax on at most one visible key is constant.
/// Test the support of the whole row, never the part in this CTA or
/// a probability rounded to one. IDs and bits can only remove keys
/// from the intervals. The backward can also accept a caller-supplied
/// delta with earlier mass or a log-normalizer cotangent, in which
/// case the producer must leave output_only unset.
fn emit_gradient_row(body: &mut Vec<String>, spec: &AttentionCodegenSpec, slot: &str, query: &str, tag: &str) {
    surface::emit_span_row(body, spec, slot, query, tag);
    if !spec.surface.output_only { return; }
    if spec.mask == (AttentionMask::SlidingWindow { window_size: 1 }) { return; }
    if spec.surface.precomputed_support {
        let h_eff = spec.surface.support_heads();
        body.extend([
            format!("setp.lt.u32 %p_sf, {query}, %r_seq_q;"),
            format!("setp.eq.u32 %p_single{slot}, %r_tid, %r_tid;"),
            format!("@!%p_sf bra L_SUPPORT_DONE_{tag};"),
        ]);
        let qrow_head = surface::query_row(spec, slot).head;
        let head_reg = if h_eff == 1 {
            ""
        } else {
            let hr = if spec.surface.layout == super::AttentionLayout::Bshd {
                qrow_head.as_str()
            } else {
                body.extend([
                    format!("mul.lo.u32 %r_sf_t, %r_batch, {h_eff};"),
                    "sub.u32 %r_sf_t, %r_bid_bh, %r_sf_t;".into(),
                ]);
                "%r_sf_t"
            };
            body.extend([
                format!("setp.lt.u32 %p_sf, {hr}, {h_eff};"),
                format!("@!%p_sf bra L_SUPPORT_DONE_{tag};"),
            ]);
            hr
        };
        super::emit_row_support_ptr(body, h_eff, head_reg, query);
        body.extend([
            "ld.global.u32 %r_sf_t, [%rd_sup_ptr];".into(),
            format!("setp.eq.u32 %p_single{slot}, %r_sf_t, 0;"),
            format!("L_SUPPORT_DONE_{tag}:"),
        ]);
        return;
    }
    if spec.surface.spans.is_none() && !matches!(spec.mask, AttentionMask::SlidingWindow { .. }) {
        match spec.mask {
            AttentionMask::Full => body.push(format!("setp.le.u32 %p_single{slot}, %r_seq_kv, 1;")),
            AttentionMask::Causal => {
                body.push(format!("setp.eq.u32 %p_single{slot}, {query}, 0;"));
                body.push("setp.le.u32 %p_m2, %r_seq_kv, 1;".into());
                body.push(format!("or.pred %p_single{slot}, %p_single{slot}, %p_m2;"));
            }
            AttentionMask::SlidingWindow { .. } => unreachable!("handled below"),
        }
        return;
    }
    body.push("mov.u32 %r_support_begin, 0;".into());
    body.push("mov.u32 %r_support_end, %r_seq_kv;".into());
    if spec.mask != AttentionMask::Full {
        body.push(format!("add.u32 %r_support_q, {query}, 1;"));
        body.push("min.u32 %r_support_end, %r_support_end, %r_support_q;".into());
        if let AttentionMask::SlidingWindow { window_size } = spec.mask {
            body.push(format!("max.u32 %r_support_q, %r_support_q, {window_size};"));
            body.push(format!("sub.u32 %r_support_q, %r_support_q, {window_size};"));
            body.push("max.u32 %r_support_begin, %r_support_begin, %r_support_q;".into());
        }
    }
    if let Some(spans) = spec.surface.spans {
        if spans.runs > 1 || spans.bits || spans.ids {
            emit_sparse_support(body, spec, spans, slot, tag);
            return;
        }
        body.push(format!("max.u32 %r_support_begin, %r_support_begin, %r_sf_lo{slot}_0;"));
        body.push(format!("min.u32 %r_support_end, %r_support_end, %r_sf_hi{slot}_0;"));
    }
    body.push("add.u32 %r_support_begin, %r_support_begin, 1;".into());
    body.push(format!("setp.le.u32 %p_single{slot}, %r_support_end, %r_support_begin;"));
}

/// Center the probability cotangent before multiplying by P. Without
/// spans or a window only the first column can contribute to a
/// singleton. P itself remains live for dV.
fn emit_centered(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    slot: &str,
    column: u32,
    (out, dp, delta): (&str, &str, &str),
) {
    if spec.surface.output_only && spec.mask == (AttentionMask::SlidingWindow { window_size: 1 }) {
        body.push(format!("mov.f32 {out}, 0f00000000;"));
    } else {
        body.push(format!("sub.f32 {out}, {dp}, {delta};"));
        let any_column = spec.surface.spans.is_some() || matches!(spec.mask, AttentionMask::SlidingWindow { .. });
        if spec.surface.output_only && (column == 0 || any_column) {
            body.push(format!("selp.f32 {out}, 0f00000000, {out}, %p_single{slot};"));
        }
    }
}

/// Emits `%rd_drow_base`, the rows of `D` the backward reads (`ptr_d_row`); a delta over the walk reads none.
fn emit_d_rows_base(body: &mut Vec<String>, spec: &AttentionCodegenSpec) {
    if !spec.delta_walks() {
        body.extend(["ld.param.u64 %rd_drow_base, [ptr_d_row];".into(), "cvta.to.global.u64 %rd_drow_base, %rd_drow_base;".into()]);
    }
}

/// Emits `dst`, the row's `D` at byte offset `%rd_off` (its LSE's); a delta over the walk forms it instead.
fn emit_d_row_load(body: &mut Vec<String>, spec: &AttentionCodegenSpec, dst: &str) {
    if !spec.delta_walks() {
        body.extend(["add.u64 %rd_ptr, %rd_drow_base, %rd_off;".into(), format!("ld.global.f32 {dst}, [%rd_ptr];")]);
    }
}

/// Emits overlapped 2-row (`%r_q_tok`, `%r_q_tok + 8`) statistics loads (`LSE`, `D`, and optional
/// `lse_tail`) shared by Hopper WGMMA and Ampere/Ada/SM120 `mma.sync` backward: guards the load block
/// once on `%r_q_tok < %r_seq_q` (since `q_tok1 = q_tok + 8` is OOB whenever `q_tok` is, preventing
/// `ptxas` from LICM-hoisting `ptr_lse`/`ptr_d_row`/`ptr_lse_tail` across WGMMA under Hopper's 232-reg
/// budget), computes `%rd_off` once, issues all 4–6 global loads back-to-back (`[%rd_ptr]` and
/// `[%rd_ptr + 32]`), and normalizes absent `-inf` LSE only after every load is in flight.
fn emit_two_row_stats_load(body: &mut Vec<String>, spec: &AttentionCodegenSpec, load_bases: bool, normalize_now: bool) {
    let skip_lbl = format!("L_STATS_SKIP_{}", body.len());
    body.extend([
        "add.u32 %r_q_tok, %r_q, %r_local_q;".into(),
        "add.u32 %r_q_tok1, %r_q_tok, 8;".into(),
        "mov.f32 %f_lse0, 0f00000000;".into(),
        "mov.f32 %f_lse1, 0f00000000;".into(),
        "mov.f32 %f_drow0, 0f00000000;".into(),
        "mov.f32 %f_drow1, 0f00000000;".into(),
    ]);
    surface::emit_lse_tail_zero(body, spec, "0");
    surface::emit_lse_tail_zero(body, spec, "1");
    body.extend([
        "setp.lt.u32 %p_in_row, %r_q_tok, %r_seq_q;".into(),
        format!("@!%p_in_row bra {skip_lbl};"),
        "setp.lt.u32 %p_m2, %r_q_tok1, %r_seq_q;".into(),
    ]);
    surface::emit_stats_row_offset(body, ("%r_bid_bh", "%r_q_tok"), "%rd_tmp");
    let load_pair = |body: &mut Vec<String>, param: Option<&str>, base_reg: &str, (dst0, dst1): (&str, &str)| {
        if let Some(param) = param {
            body.extend([
                format!("ld.param.u64 %rd_ptr, [{param}];"),
                "cvta.to.global.u64 %rd_ptr, %rd_ptr;".into(),
                "add.u64 %rd_ptr, %rd_ptr, %rd_off;".into(),
            ]);
        } else {
            body.push(format!("add.u64 %rd_ptr, {base_reg}, %rd_off;"));
        }
        body.extend([
            format!("ld.global.f32 {dst0}, [%rd_ptr];"),
            format!("@%p_m2 ld.global.f32 {dst1}, [%rd_ptr + 32];"),
        ]);
    };
    load_pair(body, load_bases.then_some("ptr_lse"), "%rd_lse_base", ("%f_lse0", "%f_lse1"));
    if !spec.delta_walks() {
        load_pair(body, load_bases.then_some("ptr_d_row"), "%rd_drow_base", ("%f_drow0", "%f_drow1"));
    }
    if spec.keeps_tail() {
        load_pair(body, Some("ptr_lse_tail"), "", ("%f_lse_tail0", "%f_lse_tail1"));
    }
    if normalize_now {
        emit_normalize_lse(body, "%f_lse0", "%p_in_row");
        emit_normalize_lse(body, "%f_lse1", "%p_m2");
    }
    body.push(format!("{skip_lbl}:"));
}

/// Emits the turn of query tile `%r_q` of head `%r_bid_bh` at its partial (`takes_turns`): its counter `%rd_turn` (of
/// `i32 [BH, Sq]`, the tile's index), this CTA's rank among the key tiles whose static mask reaches the tile (`%r_rank`,
/// its key tile's past the first) and their count (`%r_turns`); thread 0 then waits until the counter holds the rank, and
/// the CTA meets (`bar.sync 0`) before any thread adds.
pub(super) fn emit_turn_wait(body: &mut Vec<String>, spec: &AttentionCodegenSpec, tag: &str) {
    emit_turn_wait_bar(body, spec, tag, "bar.sync 0;");
}

fn emit_turn_wait_bar(body: &mut Vec<String>, spec: &AttentionCodegenSpec, tag: &str, bar: &str) {
    if !takes_turns(spec) {
        return;
    }
    let (bq, bkv) = (spec.block_q, spec.block_kv);
    body.extend([
        format!("div.u32 %r_tq, %r_q, {bq};"),
        "mad.lo.u32 %r_rank, %r_bid_bh, %r_seq_q, %r_tq;".into(),
        "ld.param.u64 %rd_turn, [ptr_turns];".into(),
        "cvta.to.global.u64 %rd_turn, %rd_turn;".into(),
        "mul.wide.u32 %rd_tk, %r_rank, 4;".into(),
        "add.u64 %rd_turn, %rd_turn, %rd_tk;".into(),
        // The key tiles: `ceil(Skv / block_kv)`; the last whose static mask reaches the tile, and the first.
        format!("add.u32 %r_turns, %r_seq_kv, {};", bkv - 1),
        format!("div.u32 %r_turns, %r_turns, {bkv};"),
        "mov.u32 %r_tk_first, 0;".into(),
    ]);
    match spec.walk_mask() {
        AttentionMask::Full => {}
        AttentionMask::Causal | AttentionMask::SlidingWindow { .. } => {
            // A key tile reaches query tile `i` where its first key is below the tile's end: `j <= ((i + 1) bq - 1) / bkv`.
            body.extend([
                format!("mad.lo.u32 %r_tk_last, %r_tq, {bq}, {};", bq - 1),
                format!("div.u32 %r_tk_last, %r_tk_last, {bkv};"),
                "add.u32 %r_tk_last, %r_tk_last, 1;".into(),
                "min.u32 %r_turns, %r_turns, %r_tk_last;".into(),
            ]);
            if let AttentionMask::SlidingWindow { window_size } = spec.walk_mask() {
                // And where the tile's last key reaches its first query (`emit_q_loop_bounds`): `(j + 1) bkv > i bq + 1 -
                // window`, so `j >= max(i bq + 1 - window, 0) / bkv`, in unsigned words whatever the window.
                let reach = window_size - 1;
                body.extend([
                    format!("mul.lo.u32 %r_tk_first, %r_tq, {bq};"),
                    format!("max.u32 %r_tk_first, %r_tk_first, {reach};"),
                    format!("sub.u32 %r_tk_first, %r_tk_first, {reach};"),
                    format!("div.u32 %r_tk_first, %r_tk_first, {bkv};"),
                ]);
            }
        }
    }
    // `%r_bid_kv_blk` is the tile of keys, where two CTAs split it as where one takes it whole.
    body.extend([
        "sub.u32 %r_rank, %r_bid_kv_blk, %r_tk_first;".into(),
        "sub.u32 %r_turns, %r_turns, %r_tk_first;".into(),
        "setp.ne.u32 %p_tk, %r_tid, 0;".into(),
        format!("@%p_tk bra L_TURN_{tag};"),
        format!("L_TURN_WAIT_{tag}:"),
        "ld.acquire.gpu.global.u32 %r_tk_s, [%rd_turn];".into(),
        "setp.ne.u32 %p_tk, %r_tk_s, %r_rank;".into(),
        format!("@%p_tk bra L_TURN_WAIT_{tag};"),
        format!("L_TURN_{tag}:"),
        bar.into(),
    ]);
}

/// Emits the end of a tile's turn, once every thread has added its partial (`emit_turn_wait`): the CTA meets, and thread
/// 0 hands the turn on, the counter taking the next rank, a release at GPU scope.
pub(super) fn emit_turn_end(body: &mut Vec<String>, spec: &AttentionCodegenSpec, tag: &str) {
    emit_turn_end_bar(body, spec, tag, "bar.sync 0;");
}

fn emit_turn_end_bar(body: &mut Vec<String>, spec: &AttentionCodegenSpec, tag: &str, bar: &str) {
    if !takes_turns(spec) {
        return;
    }
    body.extend([
        bar.into(),
        "setp.ne.u32 %p_tk, %r_tid, 0;".into(),
        format!("@%p_tk bra L_TURNED_{tag};"),
        "add.u32 %r_tk_next, %r_rank, 1;".into(),
        "st.release.gpu.global.u32 [%rd_turn], %r_tk_next;".into(),
        format!("L_TURNED_{tag}:"),
    ]);
}

/// Emits `%rd_rt_cos` and `%rd_rt_cs` (sin) pointing to token `tok` of head `bh` on `side` in the RoPE tables.
fn emit_rope_row_ptrs(body: &mut Vec<String>, spec: &AttentionCodegenSpec, rope: surface::Rope, side: Side, (tok, bh): (&str, &str)) {
    let (cos, sin) = match side {
        Side::Query => ("ptr_query_cos", "ptr_query_sin"),
        Side::Key => ("ptr_key_cos", "ptr_key_sin"),
    };
    surface::emit_rope_row_byte_offset(body, spec, rope, side, (tok, bh), ("%rd_rt_cs", "%rd_rt_ptr", "%r_rt_b"));
    body.extend([
        format!("ld.param.u64 %rd_rt_ptr, [{cos}];"),
        "cvta.to.global.u64 %rd_rt_ptr, %rd_rt_ptr;".into(),
        "add.u64 %rd_rt_cos, %rd_rt_cs, %rd_rt_ptr;".into(),
        format!("ld.param.u64 %rd_rt_ptr, [{sin}];"),
        "cvta.to.global.u64 %rd_rt_ptr, %rd_rt_ptr;".into(),
        "add.u64 %rd_rt_cs, %rd_rt_cs, %rd_rt_ptr;".into(),
    ]);
}

/// Emits inverse RoPE `(c a + s b, c b - s a)` in place on register pair `(a, b)` with angle `(c, s)`.
fn emit_rope_inv_pair(body: &mut Vec<String>, (a, b): (&str, &str), (c, s): (&str, &str)) {
    body.extend([
        format!("mul.f32 %f_rt_x, {b}, {s};"),
        format!("fma.rn.f32 %f_rt_x, {a}, {c}, %f_rt_x;"),
        format!("mul.f32 %f_rt_y, {a}, {s};"),
        "neg.f32 %f_rt_y, %f_rt_y;".into(),
        format!("fma.rn.f32 {b}, {b}, {c}, %f_rt_y;"),
        format!("mov.f32 {a}, %f_rt_x;"),
    ]);
}

/// Emits the pullback of rotation `rope` over a row of `f32` gradients (`dQ` or `dK`, `head_dim` wide) in place: token
/// `tok` of head `bh` (flattened; `head` of batch row `%r_batch` for `[B, S, H, D]`) of `side` at `base`, pair `p`
/// turned back by its angle, `(c a + s b, c b - s a)`, from its token's row of the side's tables.
pub(super) fn emit_rope_pullback_rows(body: &mut Vec<String>, spec: &AttentionCodegenSpec, rope: surface::Rope, side: Side, (base, tok, bh, head): (&str, &str, &str, &str), tag: &str) {
    let (d, half) = (spec.head_dim, rope.rotary_dim / 2);
    let seq = match side {
        Side::Query => "%r_seq_q",
        Side::Key => "%r_seq_kv",
    };
    surface::emit_row_address(body, spec, side, "%rd_rt_row", base, (tok, seq), (bh, head), 4 * d);
    emit_rope_row_ptrs(body, spec, rope, side, (tok, bh));
    let start = if rope.trailing { d - rope.rotary_dim } else { 0 };
    body.extend([
        "mov.u32 %r_rt_p, 0;".into(),
        format!("L_RT_PAIR_{tag}:"),
        // Four pairs a step, 16 bytes at a time: their angles, and their elements, side by side where pairs interleave
        // and four apart in each half where they do not.
        "mul.wide.u32 %rd_rt_ptr, %r_rt_p, 4;".into(),
        "add.u64 %rd_rt_a, %rd_rt_ptr, %rd_rt_cos;".into(),
        "ld.global.v4.f32 {%f_rt_c0, %f_rt_c1, %f_rt_c2, %f_rt_c3}, [%rd_rt_a];".into(),
        "add.u64 %rd_rt_a, %rd_rt_ptr, %rd_rt_cs;".into(),
        "ld.global.v4.f32 {%f_rt_s0, %f_rt_s1, %f_rt_s2, %f_rt_s3}, [%rd_rt_a];".into(),
    ]);
    // `(a_k, b_k)`: the elements of pair `k`, at `%rd_rt_a` and `%rd_rt_b`.
    let (firsts, seconds): ([String; 4], [String; 4]) = if rope.interleaved {
        body.extend([
            format!("mad.lo.u32 %r_rt_a, %r_rt_p, 2, {start};"),
            "mul.wide.u32 %rd_rt_a, %r_rt_a, 4;".into(),
            "add.u64 %rd_rt_a, %rd_rt_a, %rd_rt_row;".into(),
            "add.u64 %rd_rt_b, %rd_rt_a, 16;".into(),
            "ld.global.v4.f32 {%f_rt_a0, %f_rt_b0, %f_rt_a1, %f_rt_b1}, [%rd_rt_a];".into(),
            "ld.global.v4.f32 {%f_rt_a2, %f_rt_b2, %f_rt_a3, %f_rt_b3}, [%rd_rt_b];".into(),
        ]);
        (std::array::from_fn(|k| format!("%f_rt_a{k}")), std::array::from_fn(|k| format!("%f_rt_b{k}")))
    } else {
        body.extend([
            format!("add.u32 %r_rt_a, %r_rt_p, {start};"),
            "mul.wide.u32 %rd_rt_a, %r_rt_a, 4;".into(),
            "add.u64 %rd_rt_a, %rd_rt_a, %rd_rt_row;".into(),
            format!("add.u64 %rd_rt_b, %rd_rt_a, {};", 4 * half),
            "ld.global.v4.f32 {%f_rt_a0, %f_rt_a1, %f_rt_a2, %f_rt_a3}, [%rd_rt_a];".into(),
            "ld.global.v4.f32 {%f_rt_b0, %f_rt_b1, %f_rt_b2, %f_rt_b3}, [%rd_rt_b];".into(),
        ]);
        (std::array::from_fn(|k| format!("%f_rt_a{k}")), std::array::from_fn(|k| format!("%f_rt_b{k}")))
    };
    // `(c a + s b, c b - s a)`, back into the places of `a` and `b`.
    for k in 0..4 {
        let (a, b) = (&firsts[k], &seconds[k]);
        body.extend([
            format!("mul.f32 %f_rt_x, {b}, %f_rt_s{k};"),
            format!("fma.rn.f32 %f_rt_x, {a}, %f_rt_c{k}, %f_rt_x;"),
            format!("mul.f32 %f_rt_y, {a}, %f_rt_s{k};"),
            "neg.f32 %f_rt_y, %f_rt_y;".into(),
            format!("fma.rn.f32 {b}, {b}, %f_rt_c{k}, %f_rt_y;"),
            format!("mov.f32 {a}, %f_rt_x;"),
        ]);
    }
    body.extend(if rope.interleaved {
        [
            "st.global.v4.f32 [%rd_rt_a], {%f_rt_a0, %f_rt_b0, %f_rt_a1, %f_rt_b1};".to_string(),
            "st.global.v4.f32 [%rd_rt_b], {%f_rt_a2, %f_rt_b2, %f_rt_a3, %f_rt_b3};".to_string(),
        ]
    } else {
        [
            "st.global.v4.f32 [%rd_rt_a], {%f_rt_a0, %f_rt_a1, %f_rt_a2, %f_rt_a3};".to_string(),
            "st.global.v4.f32 [%rd_rt_b], {%f_rt_b0, %f_rt_b1, %f_rt_b2, %f_rt_b3};".to_string(),
        ]
    });
    body.extend([
        "add.u32 %r_rt_p, %r_rt_p, 4;".into(),
        format!("setp.lt.u32 %p_rt, %r_rt_p, {half};"),
        format!("@%p_rt bra L_RT_PAIR_{tag};"),
    ]);
}

/// Registers used by [`emit_rope_pullback_rows`] (without duplicating `%r_rank` on pair kernels).
fn rope_pullback_registers(spec: &AttentionCodegenSpec) -> Vec<PtxRegDecl> {
    if spec.surface.rope_pullback.is_none() {
        return Vec::new();
    }
    vec![
        PtxRegDecl::named(PtxType::U32, &[
            "%r_rt_tok", "%r_rt_b", "%r_rt_t", "%r_rt_p", "%r_rt_a", "%r_rt_bc",
            "%r_rt_r", "%r_rt_j", "%r_rt_swz", "%r_rt_addr_a", "%r_rt_addr_b",
        ]),
        PtxRegDecl::named(PtxType::B32, &["%b_rt_sh"]),
        PtxRegDecl::named(PtxType::U64, &["%rd_rt_row", "%rd_rt_cs", "%rd_rt_cos", "%rd_rt_ptr", "%rd_rt_a", "%rd_rt_b"]),
        PtxRegDecl::named(PtxType::F32, &["%f_rt_x", "%f_rt_y"]),
        PtxRegDecl::bank(PtxType::F32, "%f_rt_a", 4),
        PtxRegDecl::bank(PtxType::F32, "%f_rt_b", 4),
        PtxRegDecl::bank(PtxType::F32, "%f_rt_c", 4),
        PtxRegDecl::bank(PtxType::F32, "%f_rt_s", 4),
        PtxRegDecl::named(PtxType::Pred, &["%p_tk_row", "%p_rt"]),
    ]
}

/// The registers of a backward's turns and pullbacks (`emit_ticket`, `emit_turn_wait`, `emit_turn_end`,
/// `emit_rope_pullback_rows`).
pub(super) fn turn_registers(spec: &AttentionCodegenSpec) -> Vec<PtxRegDecl> {
    let mut decls = rope_pullback_registers(spec);
    if takes_turns(spec) {
        decls.extend([
            PtxRegDecl::named(PtxType::U32, &[
                "%r_tk_x", "%r_tk_y", "%r_tk_z", "%r_tk_s", "%r_tk_next", "%r_tk_first", "%r_tk_last", "%r_tq", "%r_rank", "%r_turns",
            ]),
            PtxRegDecl::named(PtxType::U64, &["%rd_tk", "%rd_ticket", "%rd_turn"]),
            PtxRegDecl::named(PtxType::Pred, &["%p_tk"]),
        ]);
    }
    decls
}

/// Emits Q-block loop bounds `%r_q` and `%r_q_end` (exact dual of `emit_kv_loop_bounds`, skipping
/// Q tiles that cannot attend to `[%r_kv_base, %r_kv_base + block_kv)`).
fn emit_q_loop_bounds(body: &mut Vec<String>, spec: &AttentionCodegenSpec) {
    let tokens = spec.tile_tokens();
    body.push("mov.u32 %r_q, 0;".into());
    body.push("mov.u32 %r_q_end, %r_seq_q;".into());
    match spec.walk_mask() {
        AttentionMask::Full => {}
        AttentionMask::Causal => {
            // Only q_tok >= kv_base can attend to this KV block; round down to `tile_tokens`.
            let mask_align = !(tokens - 1);
            if tokens.is_power_of_two() {
                body.push(format!("and.b32 %r_q, %r_kv_base, {mask_align};"));
            } else {
                body.push(format!("div.u32 %r_q, %r_kv_base, {tokens};"));
                body.push(format!("mul.lo.u32 %r_q, %r_q, {tokens};"));
            }
        }
        AttentionMask::SlidingWindow { window_size } => {
            let mask_align = !(tokens - 1);
            if tokens.is_power_of_two() {
                body.push(format!("and.b32 %r_q, %r_kv_base, {mask_align};"));
            } else {
                body.push(format!("div.u32 %r_q, %r_kv_base, {tokens};"));
                body.push(format!("mul.lo.u32 %r_q, %r_q, {tokens};"));
            }
            // Max q_tok that can attend to kv_base + block_kv - 1 is kv_base + block_kv + window_size - 2.
            if let Some(span) = spec
                .block_kv
                .checked_add(window_size)
                .and_then(|v| v.checked_sub(1))
            {
                body.push(format!("add.u32 %r_q_lim, %r_kv_base, {span};"));
                body.push("setp.lt.u32 %p_m2, %r_q_lim, %r_kv_base;".into());
                body.push("@!%p_m2 min.u32 %r_q_end, %r_q_end, %r_q_lim;".into());
            }
        }
    }
}

/// Counts the tiles the ring walks into `%r_tiles` (`%r_q_tiles` of each head's): of queries, those that reach this key
/// tile, in each of the heads that share it, from query token `%r_q0` on; of keys (`walks_keys`), those this tile of
/// queries reaches, from key token `%r_q0` on, as a forward bounds them. Every one of the CTA's `threads` runs it, with 8
/// bytes a warp of shared memory at `slots_off` for the spans' reach.
fn emit_tile_count(body: &mut Vec<String>, spec: &AttentionCodegenSpec, threads: u32, slots_off: u32) {
    if spec.walks_keys() {
        body.push("mov.u32 %r_q_row_base, %r_q;".into());
        super::emit_kv_loop_bounds(body, spec, threads, slots_off);
        body.extend([
            "mov.u32 %r_q0, %r_kv;".into(),
            "max.u32 %r_kv_end, %r_kv_end, %r_q0;".into(),
            "sub.u32 %r_q_tiles, %r_kv_end, %r_q0;".into(),
            format!("add.u32 %r_q_tiles, %r_q_tiles, {};", spec.block_kv - 1),
            format!("div.u32 %r_q_tiles, %r_q_tiles, {};", spec.block_kv),
            "mov.u32 %r_tiles, %r_q_tiles;".into(),
        ]);
        return;
    }
    let tokens = spec.tile_tokens();
    emit_q_loop_bounds(body, spec);
    // A CTA that takes turns walks every tile its static mask reaches, which its turns count.
    if !takes_turns(spec) {
        surface::emit_query_range(body, spec, threads, slots_off);
    }
    body.extend([
        "mov.u32 %r_q0, %r_q;".into(),
        "max.u32 %r_q_end, %r_q_end, %r_q0;".into(),
        "sub.u32 %r_q_tiles, %r_q_end, %r_q0;".into(),
        format!("add.u32 %r_q_tiles, %r_q_tiles, {};", tokens - 1),
        format!("div.u32 %r_q_tiles, %r_q_tiles, {tokens};"),
        format!("mul.lo.u32 %r_tiles, %r_q_tiles, {};", spec.bwd_gqa_group()),
    ]);
    if TileWalkOrder::of(spec) == TileWalkOrder::CyclicFull {
        // Precompute `%r_bid_kv_blk % max(%r_q_tiles, 1)` once in the prologue so hot Q-tile
        // cyclic wrapping uses 3-instruction `emit_mod_once` instead of a runtime `rem.u32`.
        body.extend([
            "max.u32 %r_cyc_off, %r_q_tiles, 1;".into(),
            "rem.u32 %r_cyc_off, %r_bid_kv_blk, %r_cyc_off;".into(),
        ]);
    }
}

/// Whether `bwd` skips empty query tiles by scanning `spans.bits` in 32-tile chunks.
fn bwd_skips_bits(spec: &AttentionCodegenSpec) -> bool {
    // A Hopper warpgroup's 255 registers hold a dropout's state or the skipped walk's bookkeeping, not both: wide heads
    // with a dropout spilled 288 bytes a thread with both on sm_90a.
    if !spec.surface.spans.is_some_and(|s| s.bits)
        || spec.surface.fill
        || takes_turns(spec)
        || !spec.block_kv.is_multiple_of(32)
    {
        return false;
    }
    !(spec.surface.dropout.is_some() && matches!(spec.tile_family(), Ok((NvidiaIsaFamily::HopperWgmmaTma, _))))
}

pub(super) const BWD_Q_CHUNK: u32 = 32;

/// Derived single-source-of-truth header SMEM layout for backward kernels (placed after `slots_off`,
/// aligned up to 1024 for `k_off` so skip tables, cached `key_ids`, and column sums never overlap).
#[derive(Clone, Copy)]
pub(super) struct BwdSkipSmem {
    pub(super) warp_or_off: u32,
    pub(super) active_q_off: u32,
    pub(super) stage_meta_off: u32,
    pub(super) key_ids_reduce_off: u32,
    pub(super) key_ids_off: u32,
    pub(super) columns_off: u32,
    pub(super) k_off: u32,
}

/// Exact backward SMEM header reservation (`k_off` / `held_off`) shared by `to_isa_request` and all backward emitters.
pub(super) fn bwd_header_bytes(spec: &AttentionCodegenSpec, family: NvidiaIsaFamily, threads: u32) -> u32 {
    match family {
        NvidiaIsaFamily::HopperWgmmaTma => hopper_bwd_header_bytes(spec, threads),
        NvidiaIsaFamily::BlackwellTcgen05Tmem => {
            let slots_off = bwd_blackwell_slots_off(spec);
            BwdSkipSmem::of(spec, slots_off, threads).k_off
        }
        NvidiaIsaFamily::BlackwellConsumerMmaTma | NvidiaIsaFamily::AmpereAdaMmaSync => {
            BwdSkipSmem::of(spec, 64u32.saturating_add(8u32.saturating_mul(spec.stages)), threads).k_off
        }
    }
}

/// Whether 1-CTA Blackwell `BackwardDq` uses asymmetric `2×K + 1×V` staging (`dq_asym_staged`).
fn is_dq_asym_staged(spec: &AttentionCodegenSpec) -> bool {
    dq_asym_staged(
        NvidiaIsaFamily::BlackwellTcgen05Tmem,
        true,
        true,
        spec.dtype,
        spec.block_q,
        spec.block_kv,
        spec.head_cols(),
        spec.value_cols(),
        spec.stages,
        spec.surface.split_grads,
    )
}

/// Whether 1-CTA Blackwell `BackwardDkvDq` uses the `128×64` split-CTA BF16/FP8 pipeline (`split_bf16_128_bwd`).
fn is_split_bf16_128_bwd(spec: &AttentionCodegenSpec) -> bool {
    split_bf16_128_bwd(
        NvidiaIsaFamily::BlackwellTcgen05Tmem,
        true,
        false,
        spec.dtype,
        spec.block_q,
        spec.block_kv,
        spec.head_cols(),
        spec.value_cols(),
        spec.makes_key_grads(),
        !spec.surface.delta,
        walk_adds_dq(spec),
        spec.stages,
        spec.surface.split_grads,
        spec.surface.orders_band_grads(),
    )
}

/// Exact `slots_off` for 1-CTA Blackwell backward kernels (`BackwardDkvDq` and `BackwardDq`), shared between
/// `bwd_header_bytes` and the two Blackwell backward emitters.
fn bwd_blackwell_slots_off(spec: &AttentionCodegenSpec) -> u32 {
    if spec.walks_keys() {
        if is_dq_asym_staged(spec) { 88 } else { 64u32.saturating_add(8u32.saturating_mul(spec.stages)) }
    } else if is_split_bf16_128_bwd(spec) {
        80
    } else {
        64u32.saturating_add(8u32.saturating_mul(spec.stages))
    }
}

impl BwdSkipSmem {
    pub(super) fn of(spec: &AttentionCodegenSpec, slots_off: u32, threads: u32) -> Self {
        let slots_end = slots_off.saturating_add(8 * (threads / 32));
        let warp_or_off = align_up(slots_end, 4);
        let active_q_off = warp_or_off.saturating_add(32);
        let stage_meta_off = active_q_off.saturating_add(4 * BWD_Q_CHUNK);
        let after_skip = if bwd_skips_bits(spec) {
            stage_meta_off.saturating_add(8u32.saturating_mul(spec.stages))
        } else {
            slots_end
        };
        let needs_key_ids = spec.surface.spans.is_some_and(|s| s.ids) && bwd_uses_fast_vis(spec);
        // 16-byte aligned for `ld/st.shared.v2.u32` (2 warps x 8 B = 16 B) and `ld.shared.v4.b32` `key_ids` scans.
        let key_ids_reduce_off = align_up(after_skip, 16);
        let key_ids_off = key_ids_reduce_off.saturating_add(if needs_key_ids { 16 } else { 0 });
        let after_key_ids = key_ids_off.saturating_add(if needs_key_ids { 4u32.saturating_mul(spec.block_kv) } else { 0 });
        let needs_columns = !spec.walks_keys()
            && surface::bias_sums_columns(spec)
            && matches!(spec.tile_family(), Ok((NvidiaIsaFamily::BlackwellTcgen05Tmem, _)));
        let columns_off = align_up(after_key_ids, 4);
        let end = columns_off.saturating_add(if needs_columns { 4u32.saturating_mul(spec.block_kv) } else { 0 });
        Self {
            warp_or_off,
            active_q_off,
            stage_meta_off,
            key_ids_reduce_off,
            key_ids_off,
            columns_off,
            k_off: align_up(end, 1024),
        }
    }
}

/// Scans up to 32 of the ring's tiles `[%r_qchunk .. min(%r_qchunk + 32, %r_q_tiles_tot))` against `spans.bits`,
/// compacting the indices of those that some row sees a key of into SMEM at `smem.active_q_off` and storing their count in
/// `%r_n_active`: query tiles against this key tile's words (`%r_kv_base >> 5` .. `+ block_kv / 32`), each thread a row of
/// the tile; or, walking the keys (forward or `BackwardDq`), key tiles against this tile of queries' rows, each thread its own row.
pub(super) fn emit_scan_active_q_chunk(body: &mut Vec<String>, spec: &AttentionCodegenSpec, smem: BwdSkipSmem, tag: &str) {
    let walks_keys = !spec.backward() || spec.walks_keys();
    let tokens = spec.tile_tokens();
    let scan_warps = tokens.div_ceil(32);
    let words = spec.block_kv / 32;
    let q_base_reg = if spec.backward() { "%r_q" } else { "%r_q_row_base" };
    let start_reg = if spec.backward() { "%r_q0" } else { "%r_kv0" };
    body.extend([
        "sub.u32 %r_bt_len, %r_q_tiles_tot, %r_qchunk;".into(),
        format!("min.u32 %r_bt_len, %r_bt_len, {BWD_Q_CHUNK};"),
        "mov.u32 %r_bt_mask, 0;".into(),
        // Keep full 32-lane warps converged across `vote.sync.ballot.b32`; per-lane `%p_bt_qok` masks `tid >= tokens`.
        format!("setp.lt.u32 %p_bt_w, %r_tid, {};", scan_warps * 32),
        format!("@!%p_bt_w bra L_SCAN_SYNC_{tag};"),
        "mul.wide.u32 %rd_bt_wstride, %r_seq_q, 4;".into(),
    ]);
    if walks_keys {
        // The chunk's first key tile's first word, of the thread's row.
        body.extend([
            format!("mad.lo.u32 %r_bt_w0, %r_qchunk, {}, {start_reg};", spec.block_kv),
            "shr.u32 %r_bt_w0, %r_bt_w0, 5;".into(),
            format!("add.u32 %r_bt_q, {q_base_reg}, %r_tid;"),
            "setp.lt.u32 %p_bt_qok, %r_bt_q, %r_seq_q;".into(),
        ]);
        if tokens < scan_warps * 32 {
            body.extend([
                format!("setp.lt.u32 %p_bt, %r_tid, {tokens};"),
                "and.pred %p_bt_qok, %p_bt_qok, %p_bt;".into(),
            ]);
        }
    } else {
        body.extend([
            "shr.u32 %r_bt_w0, %r_kv_base, 5;".into(),
            format!("mad.lo.u32 %r_bt_q, %r_qchunk, {tokens}, %r_q0;"),
            "add.u32 %r_bt_q, %r_bt_q, %r_tid;".into(),
        ]);
    }
    body.extend([
        "mul.wide.u32 %rd_bt_ptr, %r_bt_w0, %r_seq_q;".into(),
        "cvt.u64.u32 %rd_bt_tmp, %r_bt_q;".into(),
        "add.u64 %rd_bt_ptr, %rd_bt_ptr, %rd_bt_tmp;".into(),
        "shl.b64 %rd_bt_ptr, %rd_bt_ptr, 2;".into(),
        "add.u64 %rd_bt_ptr, %rd_sf_bits, %rd_bt_ptr;".into(),
        "mov.u32 %r_bt_i, 0;".into(),
        format!("L_SCAN_I_{tag}:"),
        "setp.ge.u32 %p_bt, %r_bt_i, %r_bt_len;".into(),
        format!("@%p_bt bra L_SCAN_STORE_{tag};"),
        "mov.u32 %r_bt_any, 0;".into(),
    ]);
    if !walks_keys {
        body.push("setp.lt.u32 %p_bt_qok, %r_bt_q, %r_seq_q;".into());
        if tokens < scan_warps * 32 {
            body.extend([
                format!("setp.lt.u32 %p_bt, %r_tid, {tokens};"),
                "and.pred %p_bt_qok, %p_bt_qok, %p_bt;".into(),
            ]);
        }
    }
    body.push("mov.u64 %rd_bt_cur, %rd_bt_ptr;".into());
    for w in 0..words {
        if w == 0 {
            body.push("mov.u32 %r_bt_t, %r_bt_w0;".into());
        } else {
            body.push(format!("add.u32 %r_bt_t, %r_bt_w0, {w};"));
        }
        body.extend([
            "setp.lt.u32 %p_bt_ld, %r_bt_t, %r_sf_words;".into(),
            "and.pred %p_bt_ld, %p_bt_ld, %p_bt_qok;".into(),
            "mov.u32 %r_bt_v, 0;".into(),
            "@%p_bt_ld ld.global.u32 %r_bt_v, [%rd_bt_cur];".into(),
            "or.b32 %r_bt_any, %r_bt_any, %r_bt_v;".into(),
        ]);
        if w + 1 < words || walks_keys {
            body.push("add.u64 %rd_bt_cur, %rd_bt_cur, %rd_bt_wstride;".into());
        }
    }
    body.extend([
        "setp.ne.u32 %p_bt, %r_bt_any, 0;".into(),
        "vote.sync.ballot.b32 %r_bt_bal, %p_bt, 0xffffffff;".into(),
        "setp.ne.u32 %p_bt, %r_bt_bal, 0;".into(),
        "shl.b32 %r_bt_bit, 1, %r_bt_i;".into(),
        "@%p_bt or.b32 %r_bt_mask, %r_bt_mask, %r_bt_bit;".into(),
    ]);
    // The next tile: of keys, the row's words past these; of queries, the rows a tile on.
    if walks_keys {
        body.extend([format!("add.u32 %r_bt_w0, %r_bt_w0, {words};"), "mov.u64 %rd_bt_ptr, %rd_bt_cur;".into()]);
    } else {
        body.extend([
            format!("add.u32 %r_bt_q, %r_bt_q, {tokens};"),
            format!("add.u64 %rd_bt_ptr, %rd_bt_ptr, {};", 4 * tokens),
        ]);
    }
    body.extend([
        "add.u32 %r_bt_i, %r_bt_i, 1;".into(),
        format!("bra L_SCAN_I_{tag};"),
        format!("L_SCAN_STORE_{tag}:"),
        "and.b32 %r_bt_t, %r_tid, 31;".into(),
        "setp.eq.u32 %p_bt, %r_bt_t, 0;".into(),
        "shr.u32 %r_bt_i, %r_tid, 5;".into(),
        "shl.b32 %r_bt_i, %r_bt_i, 2;".into(),
        "add.u32 %r_bt_i, %r_bt_i, %r_smem32;".into(),
        format!("@%p_bt st.shared.u32 [%r_bt_i + {}], %r_bt_mask;", smem.warp_or_off),
        format!("L_SCAN_SYNC_{tag}:"),
        "bar.sync 0;".into(),
        "mov.u32 %r_bt_mask, 0;".into(),
    ]);
    for w in 0..scan_warps {
        body.extend([
            format!("ld.shared.u32 %r_bt_t, [%r_smem32 + {}];", smem.warp_or_off + 4 * w),
            "or.b32 %r_bt_mask, %r_bt_mask, %r_bt_t;".into(),
        ]);
    }
    body.extend([
        "popc.b32 %r_n_active, %r_bt_mask;".into(),
        format!("setp.lt.u32 %p_bt, %r_tid, {BWD_Q_CHUNK};"),
        format!("@!%p_bt bra L_SCAN_COMP_DONE_{tag};"),
        "shl.b32 %r_bt_bit, 1, %r_tid;".into(),
        "and.b32 %r_bt_t, %r_bt_mask, %r_bt_bit;".into(),
        "setp.ne.u32 %p_bt, %r_bt_t, 0;".into(),
        format!("@!%p_bt bra L_SCAN_COMP_DONE_{tag};"),
        "sub.u32 %r_bt_bit, %r_bt_bit, 1;".into(),
        "and.b32 %r_bt_t, %r_bt_mask, %r_bt_bit;".into(),
        "popc.b32 %r_bt_slot, %r_bt_t;".into(),
        "shl.b32 %r_bt_slot, %r_bt_slot, 2;".into(),
        "add.u32 %r_bt_slot, %r_bt_slot, %r_smem32;".into(),
        "add.u32 %r_bt_t, %r_qchunk, %r_tid;".into(),
        format!("st.shared.u32 [%r_bt_slot + {}], %r_bt_t;", smem.active_q_off),
        format!("L_SCAN_COMP_DONE_{tag}:"),
        "bar.sync 0;".into(),
    ]);
}

/// Finds the first query token `q`, the head `bh` (flattened) and, where operands give each batch row its own, the head
/// `head` of its batch row `%r_batch`, of query tile number `tile`. When `active_q_off` is `Some(off)`, `tile % q_tiles`
/// indexes the compacted active query-tile table at `[%r_smem32 + off]`.
/// Emits the query-tile/head origin of step `tile`, with optional `cyclic_full` shift (`(qt + kv_blk) % q_tiles`)
/// to avoid L2 `dQ` atomic contention across `kv_blk` CTAs on `AttentionMask::Full`.
/// Order in which a KV-stationary backward walks a head's query tiles.
#[derive(Clone, Copy, PartialEq, Eq)]
enum TileWalkOrder {
    Forward,
    CyclicFull,
    ReverseCausal,
}

impl TileWalkOrder {
    fn of(spec: &AttentionCodegenSpec) -> Self {
        if spec.walks_keys() || spec.surface.deterministic || spec.surface.spans.is_some() {
            Self::Forward
        } else if spec.mask == AttentionMask::Full && spec.bwd_gqa_splits() == 1 {
            Self::CyclicFull
        } else if spec.walk_mask() == AttentionMask::Causal && !walk_adds_dq(spec) {
            Self::ReverseCausal
        } else {
            Self::Forward
        }
    }
}

/// Computes `dst = src % limit` without `rem.u32` when `0 <= src < 2 * limit`.
fn emit_mod_once(body: &mut Vec<String>, dst: &str, src: &str, limit: &str, pred: &str, tmp: &str) {
    body.extend([
        format!("setp.ge.u32 {pred}, {src}, {limit};"),
        format!("sub.u32 {tmp}, {src}, {limit};"),
        format!("selp.u32 {dst}, {tmp}, {src}, {pred};"),
    ]);
}

/// Maps logical query-tile index `qt` (`0..%r_q_tiles`) to its walked query token offset in `dst`
/// (`%r_q0 + walked_qt * tile_tokens`). `dst` may alias `qt`.
fn emit_walk_q_origin(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    qt: &str,
    dst: &str,
    order: TileWalkOrder,
) {
    let tokens = spec.tile_tokens();
    match order {
        TileWalkOrder::Forward => {
            body.push(format!("mad.lo.u32 {dst}, {qt}, {tokens}, %r_q0;"));
        }
        TileWalkOrder::CyclicFull => {
            body.push(format!("add.u32 {dst}, {qt}, %r_cyc_off;"));
            emit_mod_once(body, dst, dst, "%r_q_tiles", "%p_cyc", "%r_cyc_tmp");
            body.push(format!("mad.lo.u32 {dst}, {dst}, {tokens}, %r_q0;"));
        }
        TileWalkOrder::ReverseCausal => {
            body.extend([
                format!("sub.u32 {dst}, %r_q_tiles, {qt};"),
                format!("sub.u32 {dst}, {dst}, 1;"),
                format!("mad.lo.u32 {dst}, {dst}, {tokens}, %r_q0;"),
            ]);
        }
    }
}

fn emit_tile_origin_order(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    tile: &str,
    (q, bh, head): (&str, &str, &str),
    active_q_off: Option<u32>,
    order: TileWalkOrder,
) {
    // A tile of keys: its first key in `q`, of the CTA's key head (`bh`, `head`).
    if spec.walks_keys() {
        let index = match active_q_off {
            Some(off) => {
                body.extend([
                    format!("shl.b32 {q}, {tile}, 2;"),
                    format!("add.u32 {q}, {q}, %r_smem32;"),
                    format!("ld.shared.u32 {q}, [{q} + {off}];"),
                ]);
                q
            }
            None => tile,
        };
        body.extend([format!("mad.lo.u32 {q}, {index}, {}, %r_q0;", spec.block_kv), format!("mov.u32 {bh}, %r_bid_kv;")]);
        if spec.reads_rows() {
            body.push(format!("mov.u32 {head}, %r_kv_head;"));
        }
        return;
    }
    let tokens = spec.tile_tokens();
    let group = spec.bwd_gqa_group();
    let kv_base = if spec.bwd_gqa_splits() > 1 { "%r_bid_dkv" } else { "%r_bid_kv" };
    if group == 1 {
        if let Some(off) = active_q_off {
            body.extend([
                format!("shl.b32 {q}, {tile}, 2;"),
                format!("add.u32 {q}, {q}, %r_smem32;"),
                format!("ld.shared.u32 {q}, [{q} + {off}];"),
                format!("mad.lo.u32 {q}, {q}, {tokens}, %r_q0;"),
            ]);
        } else {
            emit_walk_q_origin(body, spec, tile, q, order);
        }
        if spec.packed_heads > 1 {
            body.extend([
                format!("mul.lo.u32 {head}, %r_kv_head, {};", spec.gqa_ratio),
                format!("mad.lo.u32 {bh}, %r_batch, {}, {head};", spec.surface.heads),
            ]);
            return;
        }
        body.push(format!("mov.u32 {bh}, {kv_base};"));
    } else {
        body.extend([
            format!("div.u32 {bh}, {tile}, %r_q_tiles;"),
            format!("mul.lo.u32 {q}, {bh}, %r_q_tiles;"),
            format!("sub.u32 {q}, {tile}, {q};"),
        ]);
        if let Some(off) = active_q_off {
            body.extend([
                format!("shl.b32 {q}, {q}, 2;"),
                format!("add.u32 {q}, {q}, %r_smem32;"),
                format!("ld.shared.u32 {q}, [{q} + {off}];"),
                format!("mad.lo.u32 {q}, {q}, {tokens}, %r_q0;"),
            ]);
        } else {
            emit_walk_q_origin(body, spec, q, q, order);
        }
        body.push(format!("mad.lo.u32 {bh}, {kv_base}, {group}, {bh};"));
    }
    if spec.reads_rows() {
        body.extend([
            format!("mul.lo.u32 {head}, %r_batch, {};", spec.surface.heads),
            format!("sub.u32 {head}, {bh}, {head};"),
        ]);
    }
}

fn emit_tile_origin(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    tile: &str,
    out: (&str, &str, &str),
    active_q_off: Option<u32>,
) {
    emit_tile_origin_order(body, spec, tile, out, active_q_off, TileWalkOrder::Forward);
}

/// Shared-memory bytes of a query tile (`head_cols` wide) and its output gradient (`value_cols`, of its own words,
/// `grad_tile`): a stage of a ring of queries, or the tiles that a walk of the keys holds.
fn query_slots(spec: &AttentionCodegenSpec) -> (u32, u32) {
    query_slot_bytes(spec.dtype, spec.block_q, spec.head_cols(), spec.value_cols(), spec.surface.split_grads)
        .unwrap_or((0, 0))
}

/// Shared-memory bytes of a key tile and its values' (`value_cols` wide): the tiles a walk of the queries holds, or a
/// stage of a ring of keys (`walks_keys`).
fn key_slots(spec: &AttentionCodegenSpec) -> (u32, u32) {
    let tile = |width: u32| align_up(spec.dtype.checked_tile_bytes(spec.block_kv * width).unwrap_or(0), 1024);
    (tile(spec.head_cols()), tile(spec.value_cols()))
}

/// The shared-memory bytes of a stage of the backward's ring and of the tiles it holds beside it: a query tile and its
/// output gradient a stage beside a key tile and its values, or the other way round where it walks the keys.
fn ring_slots(spec: &AttentionCodegenSpec) -> ((u32, u32), (u32, u32)) {
    if spec.walks_keys() { (key_slots(spec), query_slots(spec)) } else { (query_slots(spec), key_slots(spec)) }
}

/// The registers that hold a stage's two tiles while a step multiplies them: a query tile and its output gradient, or a
/// key tile and its values where the ring walks the keys.
fn ring_tiles(spec: &AttentionCodegenSpec) -> [&'static str; 2] {
    if spec.walks_keys() { ["%r_k_addr", "%r_v_addr"] } else { ["%r_q_addr", "%r_do_addr"] }
}

/// Loads query tile number `tile` and its output gradient into `slots` with TMA from thread 0, completing
/// `bar`. When `stage_meta` is `Some((stage_reg, off))`, records `(%r_load_q, %r_load_bh)` at
/// `[%r_smem32 + stage_reg * 8 + off]` before the releasing `mbarrier.arrive.expect_tx`.
/// Computes `(q, bh, head)` from sequential `(qt, g)` counters without integer `div.u32`/`rem.u32`
/// on `Forward`/`ReverseCausal` (or cyclic `%r_q_tiles` on `CyclicFull`).
fn emit_tile_origin_stepped(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    (qt, g): (&str, &str),
    (q, bh, head): (&str, &str, &str),
    order: TileWalkOrder,
) {
    if spec.walks_keys() {
        body.extend([format!("mad.lo.u32 {q}, {qt}, {}, %r_q0;", spec.block_kv), format!("mov.u32 {bh}, %r_bid_kv;")]);
        if spec.reads_rows() {
            body.push(format!("mov.u32 {head}, %r_kv_head;"));
        }
        return;
    }
    emit_walk_q_origin(body, spec, qt, q, order);
    let group = spec.bwd_gqa_group();
    let kv_base = if spec.bwd_gqa_splits() > 1 { "%r_bid_dkv" } else { "%r_bid_kv" };
    if group == 1 {
        if spec.packed_heads > 1 {
            body.extend([
                format!("mul.lo.u32 {head}, %r_kv_head, {};", spec.gqa_ratio),
                format!("mad.lo.u32 {bh}, %r_batch, {}, {head};", spec.surface.heads),
            ]);
            return;
        }
        body.push(format!("mov.u32 {bh}, {kv_base};"));
    } else {
        body.push(format!("mad.lo.u32 {bh}, {kv_base}, {group}, {g};"));
    }
    if spec.reads_rows() {
        body.extend([
            format!("mul.lo.u32 {head}, %r_batch, {};", spec.surface.heads),
            format!("sub.u32 {head}, {bh}, {head};"),
        ]);
    }
}

/// Emits one backward TMA load into `slot`, using packed 4D query-group TMA when `is_query && spec.packed_heads > 1`.
#[allow(clippy::too_many_arguments)]
fn emit_bwd_tma_load(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    is_query: bool,
    dtype: MmaDType,
    width: u32,
    rows: u32,
    slot: &str,
    map: &str,
    (row, bh, head): (&str, &str, &str),
    bar: &str,
) {
    let swizzle = effective_local_swizzle(dtype, width, spec.swizzle);
    if is_query && spec.packed_heads > 1 {
        let tokens = spec.tile_tokens();
        emit_tma_tile_atoms_rolled(
            body,
            (dtype, swizzle),
            (width, rows, tokens, tokens),
            (slot, map),
            None,
            crate::codegen::tma::TileRows::Tokens { head, row, batch: "%r_batch" },
            crate::codegen::tma::TmaCopy::Load(bar),
        );
    } else {
        emit_tma_tile_atoms(
            body,
            dtype,
            swizzle,
            width,
            rows,
            slot,
            map,
            surface::tile_rows(spec, row, bh, head),
            bar,
        );
    }
}

/// Emits TMA loads into `slots` from already-computed `%r_load_q`, `%r_load_bh`, `%r_load_head`.
fn emit_tile_tma_from_origin(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    slots: [&str; 2],
    bar: &str,
    stage_meta: Option<(&str, u32)>,
    load_descs: bool,
) {
    let bytes = |dtype: MmaDType, rows: u32, width: u32| dtype.checked_tile_bytes(rows * width).unwrap_or(0);
    let grad = grad_tile(spec).0;
    if let Some((stage_reg, off)) = stage_meta {
        body.extend([
            format!("shl.b32 %r_boff, {stage_reg}, 3;"),
            "add.u32 %r_boff, %r_smem32, %r_boff;".into(),
            format!("st.shared.u32 [%r_boff + {off}], %r_load_q;"),
            format!("st.shared.u32 [%r_boff + {}], %r_load_bh;", off + 4),
        ]);
    }
    let (rows, tiles) = if spec.walks_keys() {
        (
            spec.block_kv,
            [("%rd_tmap_k", "tmap_k", spec.dtype, spec.head_cols()), ("%rd_tmap_v", "tmap_v", spec.dtype, spec.value_cols())],
        )
    } else {
        (
            spec.block_q,
            [("%rd_tmap_q", "tmap_q", spec.dtype, spec.head_cols()), ("%rd_tmap_do", "tmap_do", grad, spec.value_cols())],
        )
    };
    body.push(format!(
        "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [{bar}], {};",
        tiles.iter().map(|&(_, _, dtype, width)| bytes(dtype, rows, width)).sum::<u32>()
    ));
    let is_query = !spec.walks_keys();
    for (slot, (map, sym, dtype, width)) in slots.into_iter().zip(tiles) {
        if load_descs {
            emit_tma_desc(body, map, sym);
        }
        emit_bwd_tma_load(body, spec, is_query, dtype, width, rows, slot, map, ("%r_load_q", "%r_load_bh", "%r_load_head"), bar);
    }
}

fn emit_tile_tma(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    tile: &str,
    slots: [&str; 2],
    bar: &str,
    active_q_off: Option<u32>,
    stage_meta: Option<(&str, u32)>,
) {
    emit_tile_origin(body, spec, tile, ("%r_load_q", "%r_load_bh", "%r_load_head"), active_q_off);
    emit_tile_tma_from_origin(body, spec, slots, bar, stage_meta, true);
}

/// Which single tile `emit_single_tile_tma` loads.
#[derive(Clone, Copy)]
enum SingleTile {
    Q,
    Do,
    K,
    V,
}

/// Loads a single tile (`Q`/`dO` for a walk of queries, `K`/`V` for a walk of keys) `tile` into `slot`
/// with TMA from an elected lane, arriving on `bar` with exact transaction bytes.
fn emit_single_tile_tma(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    tile: &str,
    slot: &str,
    bar: &str,
    active_q_off: Option<u32>,
    kind: SingleTile,
) {
    emit_tile_origin(body, spec, tile, ("%r_load_q", "%r_load_bh", "%r_load_head"), active_q_off);
    let (map, sym, dtype, width, rows) = match kind {
        SingleTile::Q => ("%rd_tmap_q", "tmap_q", spec.dtype, spec.head_cols(), spec.block_q),
        SingleTile::Do => ("%rd_tmap_do", "tmap_do", grad_tile(spec).0, spec.value_cols(), spec.block_q),
        SingleTile::K => ("%rd_tmap_k", "tmap_k", spec.dtype, spec.head_cols(), spec.block_kv),
        SingleTile::V => ("%rd_tmap_v", "tmap_v", spec.dtype, spec.value_cols(), spec.block_kv),
    };
    let tx = dtype.checked_tile_bytes(rows * width).unwrap_or(0);
    body.push(format!("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [{bar}], {tx};"));
    let is_query = matches!(kind, SingleTile::Q | SingleTile::Do);
    emit_tma_desc(body, map, sym);
    emit_bwd_tma_load(body, spec, is_query, dtype, width, rows, slot, map, ("%r_load_q", "%r_load_bh", "%r_load_head"), bar);
}

/// Copies the query tile of head `%r_load_bh` from token `%r_load_q` on, and its output gradient, into two
/// slots; the suffix keeps its labels apart.
type CopyTile<'c> = &'c dyn Fn(&mut Vec<String>, [&str; 2], &str);

/// Runs `step` for each query tile on a ring of `spec.stages` slots at `q_off` that each hold a query tile
/// (`%r_q_addr`) and its output gradient (`%r_do_addr`), or a key/value tile when `walks_keys`. A step finds
/// the tile's first token in `%r_q` (or `%r_kv_base`) and its head in `%r_bid_bh`. The held tile, loaded before
/// with the barrier or copy group ahead of the ring's, has arrived when the first step runs and when the ring
/// ends. Without `copy` TMA loads the tiles.
#[allow(clippy::too_many_arguments)]
fn emit_query_ring(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    (q_off, q_bars_off): (u32, u32),
    (threads, slots_off): (u32, u32),
    copy: Option<CopyTile<'_>>,
    step: &Emit<'_>,
    store: &Emit<'_>,
) {
    let uses_tma = copy.is_none();
    let skip_bits = bwd_skips_bits(spec);
    let skip_smem = BwdSkipSmem::of(spec, slots_off, threads);
    let active_q_off = skip_bits.then_some(skip_smem.active_q_off);
    let ((slot_bytes, do_bytes), _) = ring_slots(spec);
    let stage_stride = slot_bytes + do_bytes;
    // The step's tiles, and where it finds the tile's first token: of queries, with its head; of keys, of the CTA's head.
    let [first_tile, second_tile] = ring_tiles(spec);
    let tile_token = if spec.walks_keys() { "%r_kv_base" } else { "%r_q" };
    let await_keys = |body: &mut Vec<String>, tag: &str| {
        if uses_tma {
            body.extend([
                format!("L_WAIT_KV_{tag}:"),
                "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_done, [%r_smem32 + 0], 0;".into(),
                format!("@!%p_done bra L_WAIT_KV_{tag};"),
            ]);
        }
    };
    emit_tile_count(body, spec, threads, slots_off);
    body.push(format!("add.u32 %r_q_slots, %r_smem32, {q_off};"));
    if uses_tma {
        body.push(format!("add.u32 %r_q_bars, %r_smem32, {q_bars_off};"));
    }
    if skip_bits {
        body.extend([
            "mov.u32 %r_q_tiles_tot, %r_q_tiles;".into(),
            "mov.u32 %r_load_stage, 0;".into(),
            "mov.u32 %r_stage, 0;".into(),
            "mov.u32 %r_par, 0;".into(),
            "mov.u32 %r_qchunk, 0;".into(),
            "mov.u32 %r_load_tile, 0;".into(),
            "mov.u32 %r_tiles, 0;".into(),
            "mov.u32 %r_rem0, 0;".into(),
            format!("mov.u32 %r_pre_left, {};", spec.stages),
            "setp.lt.u32 %p_keys_waited, %r_tid, 0;".into(),
            // Unified ring loop: prefills `stages` tiles seamlessly across chunks, then refills
            // one tile per consumed step so >=2 loads stay in flight across chunk boundaries.
            "L_QR_MAIN:".into(),
            "L_QR_CHK:".into(),
            "setp.lt.u32 %p_loads, %r_load_tile, %r_tiles;".into(),
            "@%p_loads bra L_QR_HAVE;".into(),
            "setp.ge.u32 %p_loads, %r_qchunk, %r_q_tiles_tot;".into(),
            "@%p_loads bra L_QR_NONE;".into(),
        ]);
        emit_scan_active_q_chunk(body, spec, skip_smem, "QR");
        body.extend([
            format!("add.u32 %r_qchunk, %r_qchunk, {BWD_Q_CHUNK};"),
            "setp.eq.u32 %p_loads, %r_n_active, 0;".into(),
            "@%p_loads bra L_QR_CHK;".into(),
            "mov.u32 %r_q_tiles, %r_n_active;".into(),
            format!("mul.lo.u32 %r_tiles, %r_q_tiles, {};", if spec.walks_keys() { 1 } else { spec.bwd_gqa_group() }),
            "mov.u32 %r_load_tile, 0;".into(),
            "L_QR_HAVE:".into(),
            "add.u32 %r_rem0, %r_rem0, 1;".into(),
            format!("mad.lo.u32 %r_load_slot, %r_load_stage, {stage_stride}, %r_q_slots;"),
            format!("add.u32 %r_load_do, %r_load_slot, {slot_bytes};"),
        ]);
        match copy {
            None => {
                emit_elected_tma_issue(body, "%p_loads", "L_QR_TMA_DONE", false, |body| {
                    body.extend([
                        "shl.b32 %r_boff, %r_load_stage, 3;".into(),
                        "add.u32 %r_load_bar, %r_q_bars, %r_boff;".into(),
                    ]);
                    emit_tile_tma(
                        body,
                        spec,
                        "%r_load_tile",
                        ["%r_load_slot", "%r_load_do"],
                        "%r_load_bar",
                        active_q_off,
                        Some(("%r_load_stage", skip_smem.stage_meta_off)),
                    );
                });
            }
            Some(copy) => {
                emit_tile_origin(body, spec, "%r_load_tile", ("%r_load_q", "%r_load_bh", "%r_load_head"), active_q_off);
                body.extend([
                    "shl.b32 %r_boff, %r_load_stage, 3;".into(),
                    "add.u32 %r_boff, %r_smem32, %r_boff;".into(),
                    format!("@%p_w0 st.shared.u32 [%r_boff + {}], %r_load_q;", skip_smem.stage_meta_off),
                    format!("@%p_w0 st.shared.u32 [%r_boff + {}], %r_load_bh;", skip_smem.stage_meta_off + 4),
                ]);
                copy(body, ["%r_load_slot", "%r_load_do"], "QR");
            }
        }
        body.push("L_QR_LD_DONE:".into());
        if uses_tma {
            body.push("bar.warp.sync 0xffffffff;".into());
        } else {
            cute::emit_cp_async_commit(body);
        }
        body.extend([
            "add.u32 %r_load_tile, %r_load_tile, 1;".into(),
            "add.u32 %r_load_stage, %r_load_stage, 1;".into(),
            format!("setp.eq.u32 %p_loads, %r_load_stage, {};", spec.stages),
            "@%p_loads mov.u32 %r_load_stage, 0;".into(),
            "bra L_QR_PRE_CHK;".into(),
            "L_QR_NONE:".into(),
        ]);
        if !uses_tma {
            cute::emit_cp_async_commit(body);
        }
        // The ring's first loads, one a stage: a ring of one stage has no more to make before its first step.
        body.push("L_QR_PRE_CHK:".into());
        if spec.stages > 1 {
            body.extend([
                "setp.gt.u32 %p_loads, %r_pre_left, 1;".into(),
                "@%p_loads sub.u32 %r_pre_left, %r_pre_left, 1;".into(),
                "@%p_loads bra L_QR_MAIN;".into(),
            ]);
        }
        body.extend([
            "setp.eq.u32 %p_kdone, %r_rem0, 0;".into(),
            "@%p_kdone bra L_BWD_EPILOGUE;".into(),
            format!("mad.lo.u32 %r_sbase, %r_stage, {stage_stride}, %r_q_slots;"),
        ]);
        if uses_tma {
            body.extend([
                "shl.b32 %r_boff, %r_stage, 3;".into(),
                "add.u32 %r_q_bar, %r_q_bars, %r_boff;".into(),
                "L_QR_WAIT:".into(),
                "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_wait, [%r_q_bar], %r_par;".into(),
                "@!%p_wait bra L_QR_WAIT;".into(),
                "@%p_keys_waited bra L_QR_KEYS_OK;".into(),
            ]);
            await_keys(body, "QR");
            body.extend([
                "setp.eq.u32 %p_keys_waited, %r_tid, %r_tid;".into(),
                "L_QR_KEYS_OK:".into(),
            ]);
        } else {
            let pending = (spec.stages - 1).min(7);
            cute::emit_cp_async_wait(body, pending);
            body.push("bar.sync 0;".into());
        }
        body.extend([
            format!("mov.u32 {first_tile}, %r_sbase;"),
            format!("add.u32 {second_tile}, %r_sbase, {slot_bytes};"),
            "shl.b32 %r_boff, %r_stage, 3;".into(),
            "add.u32 %r_boff, %r_smem32, %r_boff;".into(),
            format!("ld.shared.u32 {tile_token}, [%r_boff + {}];", skip_smem.stage_meta_off),
        ]);
        if !spec.walks_keys() {
            body.push(format!("ld.shared.u32 %r_bid_bh, [%r_boff + {}];", skip_smem.stage_meta_off + 4));
        }
        if spec.reads_rows() && !spec.walks_keys() {
            body.extend([
                format!("mul.lo.u32 %r_q_head, %r_batch, {};", spec.surface.heads),
                "sub.u32 %r_q_head, %r_bid_bh, %r_q_head;".into(),
            ]);
        }
        step(body);
        body.push("sub.u32 %r_rem0, %r_rem0, 1;".into());
        if uses_tma {
            body.push("fence.proxy.async.shared::cta;".into());
        }
        body.push("bar.sync 0;".into());
        store(body);
        body.extend([
            "add.u32 %r_stage, %r_stage, 1;".into(),
            format!("setp.eq.u32 %p_wrap, %r_stage, {};", spec.stages),
            "@%p_wrap mov.u32 %r_stage, 0;".into(),
            "@%p_wrap xor.b32 %r_par, %r_par, 1;".into(),
            "bra L_QR_MAIN;".into(),
            "L_BWD_EPILOGUE:".into(),
        ]);
        await_keys(body, "LAST");
        if !uses_tma {
            cute::emit_cp_async_wait(body, 0);
        }
        return;
    }
    let ring = StepRing {
        stages: spec.stages,
        stage_stride,
        steps: "%r_tiles",
        smem: "%r_q_slots",
        refills: spec.most_tiles() > spec.stages,
    };
    let copies = if uses_tma {
        Copies::Tma { bars: "%r_q_bars", bar: "%r_q_bar" }
    } else {
        Copies::CpAsync { tensor_cores: false }
    };
    let walk_order = if !uses_tma {
        TileWalkOrder::of(spec)
    } else {
        TileWalkOrder::Forward
    };
    let load = |body: &mut Vec<String>, tile: &str, suffix: &str| {
        let slots = ["%r_sbase", "%r_load_do"];
        body.push(format!("add.u32 %r_load_do, %r_sbase, {slot_bytes};"));
        match copy {
            None => emit_tile_tma(body, spec, tile, slots, "%r_q_bar", None, None),
            Some(copy) => {
                emit_tile_origin_order(body, spec, tile, ("%r_load_q", "%r_load_bh", "%r_load_head"), None, walk_order);
                copy(body, slots, suffix);
            }
        }
    };
    emit_shared_ring(body, ring, copies, "L_BWD_EPILOGUE", &load, &|body| {
        if uses_tma {
            // The key tile loads beside the first query tiles.
            body.push("setp.ne.u32 %p_done, %r_kidx, 0;".into());
            body.push("@%p_done bra L_KEYS_HERE;".into());
            await_keys(body, "FIRST");
            body.push("L_KEYS_HERE:".into());
        }
        body.push(format!("mov.u32 {first_tile}, %r_sbase;"));
        body.push(format!("add.u32 {second_tile}, %r_sbase, {slot_bytes};"));
        if spec.walks_keys() {
            body.push(format!("mad.lo.u32 %r_kv_base, %r_kidx, {}, %r_q0;", spec.block_kv));
        } else {
            emit_tile_origin_order(body, spec, "%r_kidx", ("%r_q", "%r_bid_bh", "%r_q_head"), None, walk_order);
        }
        step(body);
    }, store);
    body.push("L_BWD_EPILOGUE:".into());
    // Without a query tile nothing waited for the key tile, which still lands in this CTA.
    await_keys(body, "LAST");
    if !uses_tma {
        cute::emit_cp_async_wait(body, 0);
    }
}

/// A kernel's registers and those of its ring of query tiles.
fn with_query_ring(mut registers: Vec<PtxRegDecl>) -> Vec<PtxRegDecl> {
    registers.extend([
        PtxRegDecl::named(
            PtxType::Pred,
            &[
                "%p_t0",
                "%p_kdone",
                "%p_wait",
                "%p_wrap",
                "%p_cyc",
                "%p_loads",
                "%p_bt",
                "%p_bt_w",
                "%p_bt_qok",
                "%p_bt_ld",
                "%p_in_flight",
                "%p_keys_waited",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_q0",
                "%r_q_tiles",
                "%r_cyc_off",
                "%r_cyc_tmp",
                "%r_q_tiles_tot",
                "%r_qchunk",
                "%r_n_active",
                "%r_rem0",
                "%r_pre_left",
                "%r_tiles",
                "%r_q_slots",
                "%r_q_bars",
                "%r_q_bar",
                "%r_load_q",
                "%r_load_bh",
                "%r_load_head",
                "%r_load_do",
                "%r_load_tile",
                "%r_load_stage",
                "%r_load_slot",
                "%r_load_bar",
                "%r_kidx",
                "%r_stage",
                "%r_par",
                "%r_boff",
                "%r_sbase",
                "%r_bt_len",
                "%r_bt_w0",
                "%r_bt_q",
                "%r_bt_i",
                "%r_bt_any",
                "%r_bt_t",
                "%r_bt_v",
                "%r_bt_bal",
                "%r_bt_bit",
                "%r_bt_mask",
                "%r_bt_slot",
            ],
        ),
        PtxRegDecl::named(
            PtxType::U64,
            &["%rd_bt_ptr", "%rd_bt_cur", "%rd_bt_tmp", "%rd_bt_wstride"],
        ),
    ]);
    registers.extend(tma_atom_loop_registers());
    with_ring_registers(registers)
}

/// The shared address `%r_p_off` of the 8-element chunk of row `row_reg` from column `col_base` of a `[rows, block_kv]`
/// tile at `base_reg`, laid out as the tensor cores' loaders read it (`emit_smem_ld_addr`): atoms of `swizzle` where
/// TMA lands the family's tiles (`uses_tma`), plain rows where copies do.
#[allow(clippy::too_many_arguments)]
fn emit_chunk_addr(
    body: &mut Vec<String>,
    dtype: MmaDType,
    (uses_tma, swizzle): (bool, SwizzleMode),
    rows: u32,
    block_kv: u32,
    base_reg: &str,
    row_reg: &str,
    col_base: u32,
) {
    let row_bytes = dtype.checked_tile_bytes(block_kv).unwrap_or(0);
    let atom_bytes = tma_atom_bytes(dtype, swizzle, block_kv);
    let byte_col = dtype.checked_tile_bytes(col_base).unwrap_or(0);
    emit_smem_ld_addr(body, "%r_p_off", base_reg, row_reg, "0", rows, row_bytes, atom_bytes, byte_col, uses_tma, swizzle, "%r_swz");
}

/// Emits the 8-element row chunk store of `%f_v0..%f_v7` into SMEM (`dst_base_reg`, row `row_reg`, column `col_base`
/// inside `[rows, block_kv]`) in `spec.dtype`, laid out as `layout` has it (`emit_chunk_addr`).
#[allow(clippy::too_many_arguments)]
fn emit_store_8_elems_swizzled(
    body: &mut Vec<String>,
    dtype: MmaDType,
    layout: (bool, SwizzleMode),
    rows: u32,
    block_kv: u32,
    dst_base_reg: &str,
    row_reg: &str,
    col_base: u32,
    val_prefix: &str,
    pred: Option<&str>,
) {
    emit_store_8_elems_swizzled_at(
        body, dtype, layout, rows, block_kv, dst_base_reg, row_reg, col_base, val_prefix, 0, pred,
    );
}

#[allow(clippy::too_many_arguments)]
fn emit_store_8_elems_swizzled_at(
    body: &mut Vec<String>,
    dtype: MmaDType,
    layout: (bool, SwizzleMode),
    rows: u32,
    block_kv: u32,
    dst_base_reg: &str,
    row_reg: &str,
    col_base: u32,
    val_prefix: &str,
    val_off: u32,
    pred: Option<&str>,
) {
    let pfx = pred.map_or_else(String::new, |p| format!("@{p} "));
    emit_chunk_addr(body, dtype, layout, rows, block_kv, dst_base_reg, row_reg, col_base);
    match dtype {
        MmaDType::Bf16 | MmaDType::F16 => {
            let cvt = if matches!(dtype, MmaDType::F16) {
                "cvt.rn.f16x2.f32"
            } else {
                "cvt.rn.bf16x2.f32"
            };
            for pair in 0..4u32 {
                let lo = val_off + pair * 2;
                let hi = lo + 1;
                body.push(format!("{cvt} %r_p{pair}, {val_prefix}{hi}, {val_prefix}{lo};"));
            }
            body.push(format!(
                "{pfx}st.shared.v4.b32 [%r_p_off], {{%r_p0, %r_p1, %r_p2, %r_p3}};"
            ));
        }
        MmaDType::F8E4M3 | MmaDType::F8E5M2 => {
            let cvt = if matches!(dtype, MmaDType::F8E5M2) {
                "cvt.rn.satfinite.e5m2x2.f32"
            } else {
                "cvt.rn.satfinite.e4m3x2.f32"
            };
            for pair in 0..4u32 {
                let lo = val_off + pair * 2;
                let hi = lo + 1;
                body.push(format!("{cvt} %h_p{pair}, {val_prefix}{hi}, {val_prefix}{lo};"));
            }
            body.push(format!(
                "{pfx}st.shared.v4.b16 [%r_p_off], {{%h_p0, %h_p1, %h_p2, %h_p3}};"
            ));
        }
        MmaDType::Tf32 => {
            body.push(format!(
                "{pfx}st.shared.v4.f32 [%r_p_off], {{{val_prefix}{}, {val_prefix}{}, {val_prefix}{}, {val_prefix}{}}};",
                val_off, val_off + 1, val_off + 2, val_off + 3
            ));
            emit_chunk_addr(body, dtype, layout, rows, block_kv, dst_base_reg, row_reg, col_base + 4);
            body.push(format!(
                "{pfx}st.shared.v4.f32 [%r_p_off], {{{val_prefix}{}, {val_prefix}{}, {val_prefix}{}, {val_prefix}{}}};",
                val_off + 4, val_off + 5, val_off + 6, val_off + 7
            ));
        }
        MmaDType::NvFp4 | MmaDType::MxFp4 => unreachable!("FP4 attention rejected in to_isa_request"),
    }
}

/// Emits the 8-element row chunk load from SMEM into `%f_p0..%f_p7` (`f32`) at the address its store takes
/// (`emit_chunk_addr`).
#[allow(clippy::too_many_arguments)]
fn emit_load_8_elems_swizzled(
    body: &mut Vec<String>,
    dtype: MmaDType,
    layout: (bool, SwizzleMode),
    rows: u32,
    block_kv: u32,
    src_base_reg: &str,
    row_reg: &str,
    col_base: u32,
    dst_prefix: &str,
    pred: Option<&str>,
) {
    emit_load_8_elems_swizzled_at(
        body, dtype, layout, rows, block_kv, src_base_reg, row_reg, col_base, dst_prefix, 0, pred,
    );
}

#[allow(clippy::too_many_arguments)]
fn emit_load_8_elems_swizzled_at(
    body: &mut Vec<String>,
    dtype: MmaDType,
    layout: (bool, SwizzleMode),
    rows: u32,
    block_kv: u32,
    src_base_reg: &str,
    row_reg: &str,
    col_base: u32,
    dst_prefix: &str,
    dst_off: u32,
    pred: Option<&str>,
) {
    let pfx = pred.map_or_else(String::new, |p| format!("@{p} "));
    emit_chunk_addr(body, dtype, layout, rows, block_kv, src_base_reg, row_reg, col_base);
    match dtype {
        MmaDType::Bf16 => {
            body.push(format!(
                "{pfx}ld.shared.v4.b32 {{%r_p0, %r_p1, %r_p2, %r_p3}}, [%r_p_off];"
            ));
            for pair in 0..4u32 {
                let lo = dst_off + pair * 2;
                let hi = lo + 1;
                body.push(format!("shl.b32 %r_cvt, %r_p{pair}, 16;"));
                body.push(format!("mov.b32 {dst_prefix}{lo}, %r_cvt;"));
                body.push(format!("and.b32 %r_cvt, %r_p{pair}, 0xFFFF0000;"));
                body.push(format!("mov.b32 {dst_prefix}{hi}, %r_cvt;"));
            }
        }
        MmaDType::F16 => {
            body.push(format!(
                "{pfx}ld.shared.v4.b32 {{%r_p0, %r_p1, %r_p2, %r_p3}}, [%r_p_off];"
            ));
            for pair in 0..4u32 {
                let lo = dst_off + pair * 2;
                let hi = lo + 1;
                body.push(format!("mov.b32 {{%h_p0, %h_p1}}, %r_p{pair};"));
                body.push(format!("cvt.f32.f16 {dst_prefix}{lo}, %h_p0;"));
                body.push(format!("cvt.f32.f16 {dst_prefix}{hi}, %h_p1;"));
            }
        }
        MmaDType::F8E4M3 | MmaDType::F8E5M2 => {
            let cvt = if matches!(dtype, MmaDType::F8E5M2) {
                "cvt.rn.f16x2.e5m2x2"
            } else {
                "cvt.rn.f16x2.e4m3x2"
            };
            body.push(format!(
                "{pfx}ld.shared.v4.b16 {{%h_p0, %h_p1, %h_p2, %h_p3}}, [%r_p_off];"
            ));
            for pair in 0..4u32 {
                let lo = dst_off + pair * 2;
                let hi = lo + 1;
                body.push(format!("{cvt} %r_cvt, %h_p{pair};"));
                body.push("mov.b32 {%h_u0, %h_u1}, %r_cvt;".into());
                body.push(format!("cvt.f32.f16 {dst_prefix}{lo}, %h_u0;"));
                body.push(format!("cvt.f32.f16 {dst_prefix}{hi}, %h_u1;"));
            }
        }
        MmaDType::Tf32 => {
            body.push(format!(
                "{pfx}ld.shared.v4.f32 {{{dst_prefix}{}, {dst_prefix}{}, {dst_prefix}{}, {dst_prefix}{}}}, [%r_p_off];",
                dst_off, dst_off + 1, dst_off + 2, dst_off + 3
            ));
            emit_chunk_addr(body, dtype, layout, rows, block_kv, src_base_reg, row_reg, col_base + 4);
            body.push(format!(
                "{pfx}ld.shared.v4.f32 {{{dst_prefix}{}, {dst_prefix}{}, {dst_prefix}{}, {dst_prefix}{}}}, [%r_p_off];",
                dst_off + 4, dst_off + 5, dst_off + 6, dst_off + 7
            ));
        }
        MmaDType::NvFp4 | MmaDType::MxFp4 => unreachable!("FP4 attention rejected in to_isa_request"),
    }
}

/// A tile with no contributing queries writes a row of zeros. Reuse
/// one store descriptor across the row instead of keeping a separate
/// address tuple live for every vector.
fn emit_empty_gradient(
    body: &mut Vec<String>,
    (ptr, op): (&str, &str),
    (in_row, done): (&str, &str),
    bank: (&str, u32),
    from: u32,
    limit: u32,
) {
    let count = limit.saturating_sub(from).div_ceil(4);
    if count == 0 {
        return;
    }
    body.push(format!("@!{in_row} bra {done};"));
    body.extend((0..4).map(|c| format!("mov.f32 {}{}, 0f00000000;", bank.0, bank.1 + c)));
    let zeros = lanes_of_four(bank.0, bank.1);
    body.extend([
        format!("add.u64 %rd_zero_dst, {ptr}, {};", from * 4),
        format!("mov.u32 %r_zero_left, {count};"),
        format!("{done}_STORE:"),
        ".pragma \"nounroll\";".into(),
        format!("{op} [%rd_zero_dst], {zeros};"),
        "add.u64 %rd_zero_dst, %rd_zero_dst, 16;".into(),
        "sub.u32 %r_zero_left, %r_zero_left, 1;".into(),
        "setp.ne.u32 %p_zero_more, %r_zero_left, 0;".into(),
        format!("@%p_zero_more bra {done}_STORE;"),
    ]);
}

/// Emits Blackwell TMEM gradient drain (`tcgen05.ld` + optional FP16 `dS` rescale + optional in-register
/// inverse RoPE pullback + vectorized `st.global.v4.f32` or `red.global.add.v4.f32`), returning the body
/// index immediately after the final `tcgen05.wait::ld.sync.aligned` so callers can insert `tcgen05.dealloc`
/// (for `dK`/`dV`) or `emit_tmem_barrier` (for `dQ`) before the final global transaction.
#[allow(clippy::too_many_arguments)]
fn emit_blackwell_tmem_grad_out(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    side: Side,
    (tmem_row, ptr, base): (&str, &str, &str),
    (tok_reg, seq_reg): (&str, &str),
    (bh_reg, head_reg): (&str, &str),
    width: u32,
    what: &str,
    drain_step: u32,
    drain_banks: [(&str, u32); 2],
    acc_pred: Option<&str>,
    in_pred: &str,
    store_op: &str,
    scale_f16_ds: bool,
    rope: Option<surface::Rope>,
) -> usize {
    let mut drained = body.len();
    surface::emit_row_address(
        body,
        spec,
        side,
        ptr,
        base,
        (tok_reg, seq_reg),
        (bh_reg, head_reg),
        4 * width,
    );
    let total_w = width.div_ceil(8).max(1) * 8;
    if let Some(rope) = rope {
        emit_rope_row_ptrs(body, spec, rope, side, (tok_reg, bh_reg));
    }
    let emit_zero_range = |body: &mut Vec<String>, done: &str, from: u32, limit: u32| {
        emit_empty_gradient(body, (ptr, store_op), (in_pred, done), drain_banks[0], from, limit);
    };
    let emit_plain_range = |body: &mut Vec<String>, from: u32, to: u32, chunk: &mut u32, drained: &mut usize| {
        let range_tag = format!("BW_{what}_{from}");
        let limit = to.min(width);
        if let Some(d) = emit_tmem_double_buf_drain(
            body,
            tmem_row,
            (from, to, drain_step),
            drain_banks,
            acc_pred,
            &range_tag,
            |body, col_base, step, (bank, off), _| {
                let cid = *chunk;
                *chunk += 1;
                if scale_f16_ds {
                    emit_f16_ds_scale_slice(body, bank, off, step, "%f_ds_scale", &format!("BW_{what}_{cid}"));
                }
                if let Some(rope) = rope.filter(|r| r.interleaved) {
                    let first = if rope.trailing { width - rope.rotary_dim } else { 0 };
                    let last = first + rope.rotary_dim;
                    if col_base < last && col_base + step > first {
                        body.push(format!("@!{in_pred} bra L_STORE_END_{what}_{cid};"));
                        for c in (0..step).step_by(8) {
                            let col = col_base + c;
                            if col >= first && col < last {
                                let p_off = 2 * (col - first);
                                body.extend([
                                    format!("ld.global.v4.f32 {{%f_rt_c0, %f_rt_c1, %f_rt_c2, %f_rt_c3}}, [%rd_rt_cos + {p_off}];"),
                                    format!("ld.global.v4.f32 {{%f_rt_s0, %f_rt_s1, %f_rt_s2, %f_rt_s3}}, [%rd_rt_cs + {p_off}];"),
                                ]);
                                for k in 0..4u32 {
                                    emit_rope_inv_pair(
                                        body,
                                        (&format!("{bank}{}", off + c + 2 * k), &format!("{bank}{}", off + c + 2 * k + 1)),
                                        (&format!("%f_rt_c{k}"), &format!("%f_rt_s{k}")),
                                    );
                                }
                            }
                        }
                        for c in (0..step).step_by(4) {
                            if col_base + c >= limit {
                                break;
                            }
                            body.push(format!(
                                "{store_op} [{ptr} + {}], {};",
                                (col_base + c) * 4,
                                lanes_of_four(bank, off + c)
                            ));
                        }
                        body.push(format!("L_STORE_END_{what}_{cid}:"));
                        return;
                    }
                }
                for c in (0..step).step_by(4) {
                    if col_base + c >= limit {
                        break;
                    }
                    body.push(format!(
                        "@{in_pred} {store_op} [{ptr} + {}], {};",
                        (col_base + c) * 4,
                        lanes_of_four(bank, off + c)
                    ));
                }
            },
            |body, done_lbl| emit_zero_range(body, done_lbl, from, limit),
        ) {
            *drained = d;
        }
    };
    let mut chunk = 0u32;
    match rope {
        Some(rope) if !rope.interleaved => {
            let first = if rope.trailing { width - rope.rotary_dim } else { 0 };
            let last = first + rope.rotary_dim;
            let half = rope.rotary_dim / 2;
            emit_plain_range(body, 0, first, &mut chunk, &mut drained);
            let mut rope_chunks = Vec::new();
            let mut off = 0u32;
            while off < half {
                let w = if half == 4 {
                    4
                } else if half - off >= 8 && (first + half + off).is_multiple_of(8) && drain_step >= 16 {
                    8
                } else {
                    4
                };
                rope_chunks.push((off, w));
                off += w;
            }
            if let Some(d) = emit_tmem_double_buf_drain_chunks(
                body,
                &rope_chunks,
                drain_banks,
                acc_pred,
                &format!("BW_{what}_ROPE"),
                |body, &(off, w), (bank, bank_off)| {
                    if half == 4 {
                        emit_tmem_ld_issue_at(body, tmem_row, first, 8, (bank, bank_off));
                    } else {
                        emit_tmem_ld_issue_at(body, tmem_row, first + off, w, (bank, bank_off));
                        emit_tmem_ld_issue_at(body, tmem_row, first + half + off, w, (bank, bank_off + w));
                    }
                },
                |body, &(off, w), (bank, bank_off), _| {
                    let cid = chunk;
                    chunk += 1;
                    if scale_f16_ds {
                        emit_f16_ds_scale_slice(body, bank, bank_off, 2 * w, "%f_ds_scale", &format!("BW_{what}_{cid}"));
                    }
                    body.push(format!("@!{in_pred} bra L_STORE_END_{what}_{cid};"));
                    for c in (0..w).step_by(4) {
                        let p_off = 4 * (off + c);
                        body.extend([
                            format!("ld.global.v4.f32 {{%f_rt_c0, %f_rt_c1, %f_rt_c2, %f_rt_c3}}, [%rd_rt_cos + {p_off}];"),
                            format!("ld.global.v4.f32 {{%f_rt_s0, %f_rt_s1, %f_rt_s2, %f_rt_s3}}, [%rd_rt_cs + {p_off}];"),
                        ]);
                        for k in 0..4u32 {
                            emit_rope_inv_pair(
                                body,
                                (&format!("{bank}{}", bank_off + c + k), &format!("{bank}{}", bank_off + w + c + k)),
                                (&format!("%f_rt_c{k}"), &format!("%f_rt_s{k}")),
                            );
                        }
                        body.push(format!(
                            "{store_op} [{ptr} + {}], {};",
                            (first + off + c) * 4,
                            lanes_of_four(bank, bank_off + c)
                        ));
                        body.push(format!(
                            "{store_op} [{ptr} + {}], {};",
                            (first + half + off + c) * 4,
                            lanes_of_four(bank, bank_off + w + c)
                        ));
                    }
                    body.push(format!("L_STORE_END_{what}_{cid}:"));
                },
                |body, done_lbl| emit_zero_range(body, done_lbl, first, last.min(width)),
            ) {
                drained = d;
            }
            emit_plain_range(body, last, total_w, &mut chunk, &mut drained);
        }
        _ => emit_plain_range(body, 0, total_w, &mut chunk, &mut drained),
    }
    drained
}

/// Comma-separated register list `{prefix}{start}, ..., {prefix}{start + count - 1}`.
fn regs_range(prefix: &str, start: u32, count: u32) -> String {
    (start..start + count).map(|i| format!("{prefix}{i}")).collect::<Vec<_>>().join(", ")
}

/// Issues back-to-back `tcgen05.ld.sync.aligned.32x32b.x{32,16,8,4}.b32` loads of `count` FP32
/// columns (multiple of 4) into `{bank}{bank_off}..{bank}{bank_off + count - 1}` without waiting.
fn emit_tmem_ld_issue_at(
    body: &mut Vec<String>,
    tmem_row: &str,
    col_base: u32,
    count: u32,
    (bank, bank_off): (&str, u32),
) {
    let mut off = 0u32;
    while off < count {
        let step = if count - off >= 32 {
            32
        } else if count - off >= 16 {
            16
        } else if count - off >= 8 {
            8
        } else {
            4
        };
        let regs: Vec<String> = (0..step).map(|i| format!("{bank}{}", bank_off + off + i)).collect();
        let reg_refs: Vec<&str> = regs.iter().map(String::as_str).collect();
        body.push(format!("add.u32 %r_tmem_col, {tmem_row}, {};", col_base + off));
        cute::emit_tcgen05_ld(body, cute::Tcgen05LdShape::S32x32b, &reg_refs, "%r_tmem_col");
        off += step;
    }
}

/// Issues one `tcgen05.st.sync.aligned.32x32b.x{count}.b32` store of `{bank}0..{count-1}` to `tmem_row + col_base`.
fn emit_tmem_st_at(body: &mut Vec<String>, tmem_row: &str, col_base: u32, count: u32, bank: &str) {
    let regs: Vec<String> = (0..count).map(|i| format!("{bank}{i}")).collect();
    let reg_refs: Vec<&str> = regs.iter().map(String::as_str).collect();
    body.push(format!("add.u32 %r_tmem_col, {tmem_row}, {col_base};"));
    cute::emit_tcgen05_st(body, cute::Tcgen05LdShape::S32x32b, "%r_tmem_col", &reg_refs);
}

/// Generic 2-bank double-buffered TMEM drain over arbitrary chunk descriptors `chunks`:
/// overlaps `issue_chunk(i + 1)` into `banks[(i + 1) % 2]` with `emit_chunk(i)` on `banks[i % 2]`,
/// issues both final chunks before one `tcgen05.wait::ld`, and returns the index right after that
/// final wait (before the final 1–2 chunks' stores) so TMEM release satisfies `ReleaseBeforeStore`.
/// When `acc_pred` is `Some(acc)` and `!acc`, skips all TMEM loads, converges before `drained` so
/// barriers/dealloc stay uniform, then runs `emit_zero` after `drained`.
#[allow(clippy::too_many_arguments)]
fn emit_tmem_double_buf_drain_chunks<C>(
    body: &mut Vec<String>,
    chunks: &[C],
    banks: [(&str, u32); 2],
    acc_pred: Option<&str>,
    tag: &str,
    mut issue_chunk: impl FnMut(&mut Vec<String>, &C, (&str, u32)),
    mut emit_chunk: impl FnMut(&mut Vec<String>, &C, (&str, u32), u32),
    mut emit_zero: impl FnMut(&mut Vec<String>, &str),
) -> Option<usize> {
    if chunks.is_empty() {
        return None;
    }
    if let Some(acc) = acc_pred {
        body.push(format!("@!{acc} bra L_TMEM_SKIP_LD_{tag};"));
    }
    let double = chunks.len() >= 2;
    if double {
        issue_chunk(body, &chunks[0], banks[0]);
        for i in 0..chunks.len() - 2 {
            cute::emit_tcgen05_wait_ld(body);
            issue_chunk(body, &chunks[i + 1], banks[(i + 1) % 2]);
            emit_chunk(body, &chunks[i], banks[i % 2], i as u32);
        }
        let last = chunks.len() - 1;
        issue_chunk(body, &chunks[last], banks[last % 2]);
        cute::emit_tcgen05_wait_ld(body);
    } else {
        issue_chunk(body, &chunks[0], banks[0]);
        cute::emit_tcgen05_wait_ld(body);
    }
    if acc_pred.is_some() {
        body.push(format!("L_TMEM_SKIP_LD_{tag}:"));
    }
    let drained = body.len();
    let done_lbl = format!("L_TMEM_DONE_{tag}");
    if let Some(acc) = acc_pred {
        body.push(format!("@!{acc} bra L_TMEM_ZERO_{tag};"));
    }
    if double {
        let penult = chunks.len() - 2;
        let last = chunks.len() - 1;
        emit_chunk(body, &chunks[penult], banks[penult % 2], penult as u32);
        emit_chunk(body, &chunks[last], banks[last % 2], last as u32);
    } else {
        emit_chunk(body, &chunks[0], banks[0], 0);
    }
    if acc_pred.is_some() {
        body.push(format!("bra {done_lbl};"));
        body.push(format!("L_TMEM_ZERO_{tag}:"));
        emit_zero(body, &done_lbl);
        body.push(format!("{done_lbl}:"));
    }
    Some(drained)
}

#[allow(clippy::too_many_arguments)]
fn emit_tmem_double_buf_drain(
    body: &mut Vec<String>,
    tmem_row: &str,
    (from, to, max_step): (u32, u32, u32),
    banks: [(&str, u32); 2],
    acc_pred: Option<&str>,
    tag: &str,
    mut emit_chunk: impl FnMut(&mut Vec<String>, u32, u32, (&str, u32), u32),
    emit_zero: impl FnMut(&mut Vec<String>, &str),
) -> Option<usize> {
    let mut chunks = Vec::new();
    let mut col = from;
    while col < to {
        let rem = to - col;
        let step = if rem >= 32 && max_step >= 32 {
            32
        } else if rem >= 16 && max_step >= 16 {
            16
        } else if rem >= 8 && max_step >= 8 {
            8
        } else {
            4
        };
        chunks.push((col, step));
        col += step;
    }
    emit_tmem_double_buf_drain_chunks(
        body,
        &chunks,
        banks,
        acc_pred,
        tag,
        |b, &(col, step), bank| emit_tmem_ld_issue_at(b, tmem_row, col, step, bank),
        |b, &(col, step), bank, i| emit_chunk(b, col, step, bank, i),
        emit_zero,
    )
}

/// Computes `(desc_base, atom_bytes)` for both `A` and `B` SMEM matrix operands via `cute::smem_desc_template`,
/// shared across Blackwell `tcgen05` (`tcgen05 = true`) and Hopper `wgmma` (`tcgen05 = false`).
fn smem_gemm_desc_bases(
    dtype: MmaDType,
    (m_rows, tile_n, k_dim): (u32, u32, u32),
    (a_mn_major, b_mn_major): (bool, bool),
    (a_swizzle, b_swizzle): (SwizzleMode, SwizzleMode),
    tcgen05: bool,
) -> ((u64, u32), (u64, u32)) {
    let a_desc = cute::smem_desc_template(a_swizzle, k_dim, a_mn_major, tcgen05);
    let b_desc = cute::smem_desc_template(b_swizzle, k_dim, b_mn_major, tcgen05);
    let a_atom = tma_atom_bytes(dtype, a_swizzle, if a_mn_major { m_rows } else { k_dim });
    let b_atom = tma_atom_bytes(dtype, b_swizzle, if b_mn_major { tile_n } else { k_dim });
    ((a_desc, a_atom), (b_desc, b_atom))
}

/// Issues one unscaled `tcgen05.mma` instruction onto `%rd_desc_b` / `%r_idesc` via `codegen::cute`.
fn emit_tcgen05_mma_op(
    body: &mut Vec<String>,
    tiled: cute::TiledMma,
    pred: Option<&str>,
    d_tmem: &str,
    a: cute::Tcgen05A<'_>,
    acc_pred: &str,
    kind: cute::Tcgen05Kind,
) {
    cute::emit_tcgen05_mma(
        body,
        tiled,
        cute::Tcgen05Operands {
            pred, d_tmem, a, b_desc: "%rd_desc_b", idesc_reg: "%r_idesc",
            acc_pred, scale_tmem: None, kind, collector: None,
        },
    );
}

type SmemPair<'a> = ((&'a str, u32), (&'a str, u32));

fn emit_tcgen05_issue_setup<'a>(
    body: &mut Vec<String>,
    idesc: u32,
    tmem_dst: (&'a str, u32),
    (a_desc_base, b_desc_base): (u64, u64),
) -> (&'a str, String, String) {
    body.push(format!("mov.u32 %r_idesc, {idesc:#010x};"));
    let tmem_dst_reg = if tmem_dst.1 == 0 {
        tmem_dst.0
    } else {
        body.push(format!("add.u32 %r_tmem_dst, {}, {};", tmem_dst.0, tmem_dst.1));
        "%r_tmem_dst"
    };
    (tmem_dst_reg, format!("{a_desc_base:#018x}"), format!("{b_desc_base:#018x}"))
}

/// Finds the smallest period `p` dividing `n` (`1 <= p < n`) where both offset sequences advance by
/// constant 16-byte-aligned non-negative steps across `n / p >= 2` outer iterations, letting a rolled
/// `.pragma "nounroll"` K-step loop replace `n` unrolled descriptors (eliminating SM100 UR LICM spills).
fn periodic_step_plan(a: &[u32], b: &[u32]) -> Option<(usize, usize)> {
    let n = a.len();
    if n < 2 || b.len() != n {
        return None;
    }
    let aligned_inc = |xs: &[u32]| {
        (1..n).all(|s| xs[s] >= xs[s - 1] && (xs[s] - xs[s - 1]).is_multiple_of(16))
    };
    if !aligned_inc(a) || !aligned_inc(b) {
        return None;
    }
    for p in 1..n {
        if !n.is_multiple_of(p) {
            continue;
        }
        let da = a[p] - a[0];
        let db = b[p] - b[0];
        if (p..n).all(|s| a[s] - a[s - p] == da && b[s] - b[s - p] == db) {
            return Some((p, n / p));
        }
    }
    None
}

/// Emits one SS-form `tcgen05.mma` K-step contraction over `(a_offs, b_offs)` via a rolled
/// `.pragma "nounroll"` loop when periodic (`outer >= 2`), keeping only one 64-bit descriptor pair
/// live instead of hoisting `steps` loop-invariant SMEM descriptors into SM100 uniform registers.
#[allow(clippy::too_many_arguments)]
fn emit_tcgen05_ss_k_steps(
    body: &mut Vec<String>,
    tiled: cute::TiledMma,
    kind: cute::Tcgen05Kind,
    tmem_dst_reg: &str,
    (a_base_reg, a_desc_expr, a_offs): (&str, &str, &[u32]),
    (b_base_reg, b_desc_expr, b_offs): (&str, &str, &[u32]),
    acc_pred: &str,
) {
    if let Some((p, outer)) = periodic_step_plan(a_offs, b_offs) {
        let uid = body.len();
        super::emit_smem_desc_step(body, ("%rd_desc_a", a_desc_expr), (a_base_reg, a_offs[0], None), ("%r_step_a", "%rd_tmp"));
        super::emit_smem_desc_step(body, ("%rd_desc_b", b_desc_expr), (b_base_reg, b_offs[0], None), ("%r_step_b", "%rd_tmp"));
        body.extend([
            format!("mov.pred %p_mma_acc, {acc_pred};"),
            "mov.u32 %r_step_a, 0;".into(),
            format!("L_TC_K_{uid}:"),
            ".pragma \"nounroll\";".into(),
        ]);
        for j in 0..p {
            if j > 0 {
                let da = (a_offs[j] - a_offs[j - 1]) / 16;
                let db = (b_offs[j] - b_offs[j - 1]) / 16;
                if da != 0 {
                    body.push(format!("add.u64 %rd_desc_a, %rd_desc_a, {da};"));
                }
                if db != 0 {
                    body.push(format!("add.u64 %rd_desc_b, %rd_desc_b, {db};"));
                }
            }
            let acc = if j == 0 { "%p_mma_acc" } else { "%p_acc_one" };
            emit_tcgen05_mma_op(body, tiled, None, tmem_dst_reg, cute::Tcgen05A::SmemDesc("%rd_desc_a"), acc, kind);
        }
        let tail_da = (a_offs[p] - a_offs[p - 1]) / 16;
        let tail_db = (b_offs[p] - b_offs[p - 1]) / 16;
        if tail_da != 0 {
            body.push(format!("add.u64 %rd_desc_a, %rd_desc_a, {tail_da};"));
        }
        if tail_db != 0 {
            body.push(format!("add.u64 %rd_desc_b, %rd_desc_b, {tail_db};"));
        }
        body.extend([
            "mov.pred %p_mma_acc, %p_acc_one;".into(),
            "add.u32 %r_step_a, %r_step_a, 1;".into(),
            format!("setp.lt.u32 %p_mma_k, %r_step_a, {outer};"),
            format!("@%p_mma_k bra L_TC_K_{uid};"),
        ]);
        return;
    }
    let (mut prev_a, mut prev_b) = (None, None);
    for (s, (&a_off, &b_off)) in a_offs.iter().zip(b_offs).enumerate() {
        let acc = if s == 0 { acc_pred } else { "%p_acc_one" };
        super::emit_smem_desc_step(body, ("%rd_desc_a", a_desc_expr), (a_base_reg, a_off, prev_a), ("%r_step_a", "%rd_tmp"));
        super::emit_smem_desc_step(body, ("%rd_desc_b", b_desc_expr), (b_base_reg, b_off, prev_b), ("%r_step_b", "%rd_tmp"));
        prev_a = Some(a_off);
        prev_b = Some(b_off);
        emit_tcgen05_mma_op(body, tiled, None, tmem_dst_reg, cute::Tcgen05A::SmemDesc("%rd_desc_a"), acc, kind);
    }
}

/// Issues one complete Blackwell `tcgen05.mma.cta_group::1` contraction loop + `tcgen05.commit`
/// onto dynamic shared barrier address `bar_addr` without waiting, folding constant SMEM/TMEM offsets
/// directly into descriptor stepping so static base registers never occupy SM100 uniform registers.
#[allow(clippy::too_many_arguments)]
fn emit_tcgen05_gemm_issue_bar(
    body: &mut Vec<String>,
    dtype: MmaDType,
    (m_rows, n_cols, k_dim): (u32, u32, u32),
    (a_mn_major, b_mn_major): (bool, bool),
    (a_swizzle, b_swizzle): (SwizzleMode, SwizzleMode),
    bases: &[SmemPair<'_>],
    tmem_dst: (&str, u32),
    acc_pred: &str,
    bar_addr: &str,
) {
    let tk = dtype.tcgen05_k();
    let kind = cute_tcgen05_kind(dtype);
    let steps = (k_dim / tk).max(1);
    let sub_k_bytes = dtype.checked_tile_bytes(tk).unwrap_or(32);

    let ((a_desc_base, a_atom_bytes), (b_desc_base, b_atom_bytes)) =
        smem_gemm_desc_bases(dtype, (m_rows, n_cols, k_dim), (a_mn_major, b_mn_major), (a_swizzle, b_swizzle), true);
    let atom = cute::MmaAtom::tcgen05(cute::mma_operand_type(dtype), 1, m_rows, n_cols, tk, false);
    let tiled = cute::TiledMma::new(atom, [1, 1, 1], [1, 1, 1]).expect("valid tcgen05 1-CTA TiledMma");
    let idesc = cute::tcgen05_idesc(atom, dtype, a_mn_major, b_mn_major, None);

    let skip_uid = body.len();
    body.push(format!("@!%p_mma bra L_TC_SKIP_{skip_uid};"));
    let (tmem_dst_reg, a_desc_expr, b_desc_expr) =
        emit_tcgen05_issue_setup(body, idesc, tmem_dst, (a_desc_base, b_desc_base));
    // Each pair of operands' products in turn onto the first's (an fp32 gradient's halves, `halves_tiled`).
    for (pair, &((a_base_reg, a_const_off), (b_base_reg, b_const_off))) in bases.iter().enumerate() {
        let a_offs: Vec<u32> = (0..steps)
            .map(|s| {
                a_const_off
                    + if a_mn_major {
                        s * tk * a_atom_bytes
                    } else {
                        tma_atom_subtile_offset(m_rows, a_atom_bytes, sub_k_bytes, s)
                    }
            })
            .collect();
        let b_offs: Vec<u32> = (0..steps)
            .map(|s| {
                b_const_off
                    + if b_mn_major {
                        s * tk * b_atom_bytes
                    } else {
                        tma_atom_subtile_offset(n_cols, b_atom_bytes, sub_k_bytes, s)
                    }
            })
            .collect();
        let pair_acc = if pair == 0 { acc_pred } else { "%p_acc_one" };
        emit_tcgen05_ss_k_steps(
            body,
            tiled,
            kind,
            tmem_dst_reg,
            (a_base_reg, &a_desc_expr, &a_offs),
            (b_base_reg, &b_desc_expr, &b_offs),
            pair_acc,
        );
    }
    cute::emit_tcgen05_commit(body, 1, None, bar_addr, None);
    body.push(format!("L_TC_SKIP_{skip_uid}:"));
}

/// Issues one complete Blackwell `tcgen05.mma.cta_group::1` contraction loop + `tcgen05.commit`
/// onto `bar_off` without waiting (allowing independent MMAs on disjoint TMEM columns to pipeline).
#[allow(clippy::too_many_arguments)]
fn emit_tcgen05_gemm_issue(
    body: &mut Vec<String>,
    dtype: MmaDType,
    m_rows: u32,
    n_cols: u32,
    k_dim: u32,
    a_mn_major: bool,
    b_mn_major: bool,
    a_swizzle: SwizzleMode,
    b_swizzle: SwizzleMode,
    bases: &[SmemPair<'_>],
    tmem_dst: (&str, u32),
    acc_pred: &str,
    bar_off: u32,
) {
    emit_tcgen05_gemm_issue_bar(
        body,
        dtype,
        (m_rows, n_cols, k_dim),
        (a_mn_major, b_mn_major),
        (a_swizzle, b_swizzle),
        bases,
        tmem_dst,
        acc_pred,
        &format!("%r_smem32 + {bar_off}"),
    );
}

/// Issues one Blackwell `tcgen05.mma.cta_group::1` contraction reading K-major `A` directly from
/// tensor memory (`tmem_a`) and MN-major `B` from shared memory (`b_base`), committing onto `bar_off`.
#[allow(clippy::too_many_arguments)]
fn emit_tcgen05_tmem_a_gemm_issue(
    body: &mut Vec<String>,
    dtype: MmaDType,
    m_rows: u32,
    n_cols: u32,
    k_dim: u32,
    b_swizzle: SwizzleMode,
    tmem_a: (&str, u32),
    b_base: (&str, u32),
    tmem_dst: (&str, u32),
    acc_pred: &str,
    bar_off: u32,
) {
    let tk = dtype.tcgen05_k();
    let kind = cute_tcgen05_kind(dtype);
    let steps = (k_dim / tk).max(1);
    let a_step_cols = (tk * dtype.element_bits()) / 32;
    let (b_lbo, b_sbo) = swizzle_mn_major_lbo_sbo(b_swizzle, k_dim);
    let b_desc_base = encode_tcgen05_smem_desc(0, b_lbo, b_sbo, 0, b_swizzle);
    let b_atom_bytes = tma_atom_bytes(dtype, b_swizzle, n_cols);
    let atom = cute::MmaAtom::tcgen05(cute::mma_operand_type(dtype), 1, m_rows, n_cols, tk, false);
    let tiled = cute::TiledMma::new(atom, [1, 1, 1], [1, 1, 1]).expect("valid tcgen05 TS TiledMma");
    let idesc = cute::tcgen05_idesc(atom, dtype, false, true, None);

    let skip_uid = body.len();
    body.push(format!("@!%p_mma bra L_TC_SKIP_{skip_uid};"));
    body.push(format!("mov.u32 %r_idesc, {idesc:#010x};"));
    let tmem_dst_reg = if tmem_dst.1 == 0 {
        tmem_dst.0
    } else {
        body.push(format!("add.u32 %r_tmem_dst, {}, {};", tmem_dst.0, tmem_dst.1));
        "%r_tmem_dst"
    };
    let b_desc_expr = format!("{b_desc_base:#018x}");
    let b_step = tk * b_atom_bytes;
    super::emit_smem_desc_step(body, ("%rd_desc_b", &b_desc_expr), (b_base.0, b_base.1, None), ("%r_step_b", "%rd_tmp"));
    if steps >= 2 && b_step.is_multiple_of(16) {
        let uid = body.len();
        body.extend([
            format!("add.u32 %r_tmem_a, {}, {};", tmem_a.0, tmem_a.1),
            format!("mov.pred %p_mma_acc, {acc_pred};"),
            "mov.u32 %r_step_a, 0;".into(),
            format!("L_TC_K_{uid}:"),
            ".pragma \"nounroll\";".into(),
        ]);
        emit_tcgen05_mma_op(body, tiled, None, tmem_dst_reg, cute::Tcgen05A::TmemAddr("%r_tmem_a"), "%p_mma_acc", kind);
        body.extend([
            format!("add.u32 %r_tmem_a, %r_tmem_a, {a_step_cols};"),
            format!("add.u64 %rd_desc_b, %rd_desc_b, {};", b_step / 16),
            "mov.pred %p_mma_acc, %p_acc_one;".into(),
            "add.u32 %r_step_a, %r_step_a, 1;".into(),
            format!("setp.lt.u32 %p_mma_k, %r_step_a, {steps};"),
            format!("@%p_mma_k bra L_TC_K_{uid};"),
        ]);
    } else {
        let mut prev_b = Some(b_base.1);
        for s in 0..steps {
            let a_col = tmem_a.1 + s * a_step_cols;
            let b_off = b_base.1 + s * b_step;
            let acc = if s == 0 { acc_pred } else { "%p_acc_one" };
            body.push(format!("add.u32 %r_tmem_a, {}, {a_col};", tmem_a.0));
            if s > 0 {
                super::emit_smem_desc_step(body, ("%rd_desc_b", &b_desc_expr), (b_base.0, b_off, prev_b), ("%r_step_b", "%rd_tmp"));
                prev_b = Some(b_off);
            }
            emit_tcgen05_mma_op(body, tiled, None, tmem_dst_reg, cute::Tcgen05A::TmemAddr("%r_tmem_a"), acc, kind);
        }
    }
    cute::emit_tcgen05_commit(body, 1, None, &format!("%r_smem32 + {bar_off}"), None);
    body.push(format!("L_TC_SKIP_{skip_uid}:"));
}

/// Spins on barrier address `bar_addr` for `phase_reg` parity completion, optionally toggling `phase_reg`.
fn emit_mbarrier_wait_addr(
    body: &mut Vec<String>,
    bar_addr: &str,
    phase_reg: &str,
    toggle_phase: bool,
    tag: &str,
) {
    body.extend([
        format!("L_WAIT_{tag}:"),
        format!("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_done, [{bar_addr}], {phase_reg};"),
        format!("@!%p_done bra L_WAIT_{tag};"),
        // The products read shared memory that later steps rewrite with ordinary stores.
        "fence.proxy.async.shared::cta;".into(),
    ]);
    if toggle_phase {
        body.push(format!("xor.b32 {phase_reg}, {phase_reg}, 1;"));
    }
}

/// Spins on `bar_off` for `phase_reg` parity completion, optionally toggling `phase_reg`.
fn emit_mbarrier_wait_phase(
    body: &mut Vec<String>,
    bar_off: u32,
    phase_reg: &str,
    toggle_phase: bool,
    tag: &str,
) {
    emit_mbarrier_wait_addr(body, &format!("%r_smem32 + {bar_off}"), phase_reg, toggle_phase, tag);
}

/// Header SMEM slot holding up to 128 cached `key_ids` of a stationary Hopper KV tile (`512..1024`),
/// preceded by up to 4 per-warp `(min_doc, max_doc)` reduction pairs (`480..512`, 16B-aligned).
const HOPPER_KEY_IDS_OFF: u32 = 512;
const HOPPER_KEY_IDS_RED_OFF: u32 = HOPPER_KEY_IDS_OFF - 32;

/// Cached stationary `key_ids` layout in Hopper backward header SMEM: `off` holds 8B-aligned key doc IDs
/// and `red_off` (when present) holds per-32-key-warp `(min_doc, max_doc)` pairs for uniform-doc fast paths.
#[derive(Debug, Clone, Copy)]
struct CachedKeyIds {
    off: u32,
    red_off: Option<u32>,
}

/// Hoists the 8-byte-aligned base address `%r_sf_a` into a stationary SMEM `key_ids` cache for the current
/// warp's columns starting at `(%r_kv_w - %r_kv_base) + %r_kv_col`.
fn emit_bwd_cached_kids_setup(body: &mut Vec<String>) {
    body.extend([
        "sub.u32 %r_sf_a, %r_kv_w, %r_kv_base;".into(),
        "add.u32 %r_sf_a, %r_sf_a, %r_kv_col;".into(),
        "shl.b32 %r_sf_a, %r_sf_a, 2;".into(),
        "add.u32 %r_sf_a, %r_smem32, %r_sf_a;".into(),
    ]);
}

/// Loads adjacent `(col_delta=0, 1)` cached key IDs into `(%r_sf_kid, %r_sf_b)` once per group `g`.
fn emit_bwd_cached_kids_pair(body: &mut Vec<String>, off: u32, base_col: u32) {
    body.push(format!(
        "ld.shared.v2.b32 {{%r_sf_kid, %r_sf_b}}, [%r_sf_a + {}];",
        off + base_col * 4
    ));
}

/// Computes `%r_kv_tok = %r_kv_w + %r_kv_col + col_off` and (when `cut`) supplies key doc ID in `%r_sf_kid`
/// from the already-loaded cached `v2.b32` pair (`%r_sf_kid`/`%r_sf_b`) or `surface::emit_key_id`.
fn emit_bwd_col_tok_and_key_id(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    col_off: u32,
    cut: bool,
    cached_key_ids: Option<CachedKeyIds>,
    col_delta: u32,
) {
    body.push("add.u32 %r_kv_tok, %r_kv_w, %r_kv_col;".into());
    if col_off > 0 {
        body.push(format!("add.u32 %r_kv_tok, %r_kv_tok, {col_off};"));
    }
    if cut {
        if cached_key_ids.is_some() {
            if col_delta == 1 {
                body.push("mov.u32 %r_sf_kid, %r_sf_b;".into());
            }
        } else {
            surface::emit_key_id(body, spec, "0", "%r_kv_tok");
        }
    }
}

/// Whether a Blackwell backward kernel uses the unified 64-bit tile visibility mask `(%r_vm0, %r_vm1)`
/// (eliminating per-element causal/bounds/span/doc checks and global `key_ids` loads inside softmax).
fn bwd_uses_fast_vis(spec: &AttentionCodegenSpec) -> bool {
    matches!(spec.tile_family(), Ok((NvidiaIsaFamily::BlackwellTcgen05Tmem, _)))
        && spec.block_kv == 64
        && !spec.surface.fill
        && !spec.surface.spans.is_some_and(|s| s.runs > 1)
}

/// Cooperatively loads the 64 `key_ids` of KV tile `%r_kv_base` into `smem.key_ids_off` (threads `0..63`)
/// and computes CTA-wide uniform-document predicate `%p_kv_uni_doc` and doc ID `%r_kv_uni_doc` via
/// `smem.key_ids_reduce_off`. Zero global `key_ids` loads remain inside softmax.
fn emit_cache_tile_key_ids(body: &mut Vec<String>, spec: &AttentionCodegenSpec, smem: BwdSkipSmem, tag: &str) {
    if !(bwd_uses_fast_vis(spec) && spec.surface.spans.is_some_and(|s| s.ids)) {
        return;
    }
    let kids_off = smem.key_ids_off;
    let red_off = smem.key_ids_reduce_off;
    body.extend([
        "setp.lt.u32 %p_vm, %r_tid, 64;".into(),
        format!("@!%p_vm bra L_CKID_SYNC_{tag};"),
        "add.u32 %r_vm_t, %r_kv_base, %r_tid;".into(),
        "min.u32 %r_vm_t, %r_vm_t, %r_sf_kv_last;".into(),
        "mul.wide.u32 %rd_sf, %r_vm_t, 4;".into(),
        "add.u64 %rd_sf_ptr, %rd_sf_kids, %rd_sf;".into(),
        "ld.global.u32 %r_sf_kid, [%rd_sf_ptr];".into(),
        "shl.b32 %r_vm_t, %r_tid, 2;".into(),
        "add.u32 %r_vm_t, %r_smem32, %r_vm_t;".into(),
        format!("st.shared.u32 [%r_vm_t + {kids_off}], %r_sf_kid;"),
        "mov.u32 %r_vm_lo, %r_sf_kid;".into(),
        "mov.u32 %r_vm_hi, %r_sf_kid;".into(),
    ]);
    for lanes in [16u32, 8, 4, 2, 1] {
        body.extend([
            format!("shfl.sync.bfly.b32 %r_sf_a, %r_vm_lo, {lanes}, 31, 0xffffffff;"),
            "min.s32 %r_vm_lo, %r_vm_lo, %r_sf_a;".into(),
            format!("shfl.sync.bfly.b32 %r_sf_a, %r_vm_hi, {lanes}, 31, 0xffffffff;"),
            "max.s32 %r_vm_hi, %r_vm_hi, %r_sf_a;".into(),
        ]);
    }
    body.extend([
        "and.b32 %r_vm_t, %r_tid, 31;".into(),
        "setp.eq.u32 %p_vm, %r_vm_t, 0;".into(),
        "mad.lo.u32 %r_vm_t, %r_warp, 8, %r_smem32;".into(),
        format!("@%p_vm st.shared.v2.u32 [%r_vm_t + {red_off}], {{%r_vm_lo, %r_vm_hi}};"),
        format!("L_CKID_SYNC_{tag}:"),
        "bar.sync 0;".into(),
        format!("ld.shared.v2.u32 {{%r_kv_uni_doc, %r_vm_hi}}, [%r_smem32 + {red_off}];"),
        format!("ld.shared.v2.u32 {{%r_sf_a, %r_sf_b}}, [%r_smem32 + {}];", red_off + 8),
        "min.s32 %r_kv_uni_doc, %r_kv_uni_doc, %r_sf_a;".into(),
        "max.s32 %r_vm_hi, %r_vm_hi, %r_sf_b;".into(),
        "setp.eq.u32 %p_kv_uni_doc, %r_kv_uni_doc, %r_vm_hi;".into(),
    ]);
}

/// Builds the exact 64-bit per-row tile visibility mask `(%r_vm0, %r_vm1)` ONCE per tile before softmax,
/// combining `seq_q`, `seq_kv`, `Causal`/`SlidingWindow`, `spans.runs` (`== 1`), `spans.bits`, and cached
/// `spans.ids` (3-instruction uniform-doc fast path on uniform tiles, zero-global-load SMEM loop on doc edges).
fn emit_build_tile_vis_mask(body: &mut Vec<String>, spec: &AttentionCodegenSpec, smem: BwdSkipSmem, tag: &str) {
    if !bwd_uses_fast_vis(spec) {
        return;
    }
    if spec.varying_key_ids() {
        emit_cache_tile_key_ids(body, spec, smem, tag);
    }
    body.extend([
        "mov.u32 %r_vm_lo, 0;".into(),
        "mov.u32 %r_vm_hi, %r_seq_kv;".into(),
    ]);
    match spec.mask {
        AttentionMask::Full => {}
        AttentionMask::Causal => {
            body.extend([
                "add.u32 %r_vm_t, %r_q_tok, 1;".into(),
                "min.u32 %r_vm_hi, %r_vm_hi, %r_vm_t;".into(),
            ]);
        }
        AttentionMask::SlidingWindow { window_size } => {
            body.extend([
                "add.u32 %r_vm_t, %r_q_tok, 1;".into(),
                "min.u32 %r_vm_hi, %r_vm_hi, %r_vm_t;".into(),
                format!("sub.u32 %r_vm_lo, %r_vm_t, {window_size};"),
                format!("setp.lt.u32 %p_vm, %r_vm_t, {window_size};"),
                "selp.u32 %r_vm_lo, 0, %r_vm_lo, %p_vm;".into(),
            ]);
        }
    }
    if let Some(spans) = spec.surface.spans
        && spans.runs == 1
    {
        body.extend([
            "max.u32 %r_vm_lo, %r_vm_lo, %r_sf_lo0_0;".into(),
            "min.u32 %r_vm_hi, %r_vm_hi, %r_sf_hi0_0;".into(),
        ]);
    }
    body.extend([
        "max.u32 %r_vm_lo, %r_vm_lo, %r_kv_base;".into(),
        "add.u32 %r_vm_t, %r_kv_base, 64;".into(),
        "min.u32 %r_vm_hi, %r_vm_hi, %r_vm_t;".into(),
        "setp.lt.u32 %p_vm, %r_vm_lo, %r_vm_hi;".into(),
        "and.pred %p_vm, %p_vm, %p_in_q;".into(),
        "sub.u32 %r_vm_t, %r_vm_hi, %r_vm_lo;".into(),
        "sub.u32 %r_vm_lo, %r_vm_lo, %r_kv_base;".into(),
        "sub.u32 %r_vm_hi, 64, %r_vm_t;".into(),
        "shr.u64 %rd_vm, 0xFFFFFFFFFFFFFFFF, %r_vm_hi;".into(),
        "shl.b64 %rd_vm, %rd_vm, %r_vm_lo;".into(),
        "selp.b64 %rd_vm, %rd_vm, 0, %p_vm;".into(),
        "cvt.u32.u64 %r_vm0, %rd_vm;".into(),
        "shr.u64 %rd_vm, %rd_vm, 32;".into(),
        "cvt.u32.u64 %r_vm1, %rd_vm;".into(),
    ]);
    if let Some(spans) = spec.surface.spans {
        if spans.bits {
            body.extend([
                "and.b32 %r_vm0, %r_vm0, %r_sf_m0_0;".into(),
                "and.b32 %r_vm1, %r_vm1, %r_sf_m0_1;".into(),
            ]);
        }
        if spans.ids {
            body.extend([
                format!("@!%p_kv_uni_doc bra L_VM_DOC_{tag};"),
                "setp.eq.u32 %p_vm, %r_sf_id0, %r_kv_uni_doc;".into(),
                "selp.b32 %r_vm0, %r_vm0, 0, %p_vm;".into(),
                "selp.b32 %r_vm1, %r_vm1, 0, %p_vm;".into(),
                format!("bra L_VM_DONE_{tag};"),
                format!("L_VM_DOC_{tag}:"),
            ]);
            // 4-wide vectorized `ld.shared.v4.b32` scan of cached 16B-aligned `key_ids` (8 iters/half instead of 32),
            // skipping each 32-key half completely when its interval/bit mask is already zero.
            for (half_idx, vm_word, acc_reg, byte_off) in [
                (0u32, "%r_vm0", "%r_vm_lo", smem.key_ids_off),
                (1u32, "%r_vm1", "%r_vm_hi", smem.key_ids_off + 128),
            ] {
                body.extend([
                    format!("setp.eq.u32 %p_vm, {vm_word}, 0;"),
                    format!("@%p_vm bra L_VM_DH{half_idx}_SKIP_{tag};"),
                    format!("mov.u32 {acc_reg}, 0;"),
                    "mov.u32 %r_vm_t, 0;".into(),
                    format!("add.u32 %r_sf_a, %r_smem32, {byte_off};"),
                    format!("L_VM_DH{half_idx}_{tag}:"),
                    "setp.ge.u32 %p_vm, %r_vm_t, 32;".into(),
                    format!("@%p_vm bra L_VM_DH{half_idx}_END_{tag};"),
                    "ld.shared.v4.b32 {%r_sf_kid, %r_sf_t, %r_sf_w, %r_sf_l}, [%r_sf_a];".into(),
                    "setp.eq.u32 %p_vm, %r_sf_id0, %r_sf_kid;".into(),
                    "selp.u32 %r_sf_b, 1, 0, %p_vm;".into(),
                    "setp.eq.u32 %p_vm, %r_sf_id0, %r_sf_t;".into(),
                    "@%p_vm or.b32 %r_sf_b, %r_sf_b, 2;".into(),
                    "setp.eq.u32 %p_vm, %r_sf_id0, %r_sf_w;".into(),
                    "@%p_vm or.b32 %r_sf_b, %r_sf_b, 4;".into(),
                    "setp.eq.u32 %p_vm, %r_sf_id0, %r_sf_l;".into(),
                    "@%p_vm or.b32 %r_sf_b, %r_sf_b, 8;".into(),
                    "shl.b32 %r_sf_b, %r_sf_b, %r_vm_t;".into(),
                    format!("or.b32 {acc_reg}, {acc_reg}, %r_sf_b;"),
                    "add.u32 %r_sf_a, %r_sf_a, 16;".into(),
                    "add.u32 %r_vm_t, %r_vm_t, 4;".into(),
                    format!("bra L_VM_DH{half_idx}_{tag};"),
                    format!("L_VM_DH{half_idx}_END_{tag}:"),
                    format!("and.b32 {vm_word}, {vm_word}, {acc_reg};"),
                    format!("L_VM_DH{half_idx}_SKIP_{tag}:"),
                ]);
            }
            body.push(format!("L_VM_DONE_{tag}:"));
        }
    }
}

/// Computes `p_reg = exp2(score_to_logit(sv) - lse)` masked by column visibility when `masked`,
/// shared across all 1-CTA Blackwell backward softmax/dS paths (`split_bf16_128` dK/dV, `fast_p`, `BackwardDq`).
#[allow(clippy::too_many_arguments)]
fn emit_blackwell_bwd_score_to_prob(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    col: u32,
    sv: &str,
    p_reg: &str,
    fast_logit: bool,
    masked: bool,
    ex2: &str,
) {
    let stands = if fast_logit {
        body.push(format!("fma.rn.f32 {p_reg}, {sv}, %f_scale, %f_neg_lse;"));
        if masked { emit_bwd_col_vis(body, spec, col, sv) } else { "%p_mask" }
    } else {
        body.push(format!("mul.rn.f32 {sv}, {sv}, %f_scale;"));
        if spec.softcap {
            super::emit_softcap_z(body, spec, sv, "%f_sc_z");
            super::emit_softcap_from_z_f32(body, "%f_sc_z", sv, "%f_cap", Some("%f_dcap"), super::exact_softcap(spec));
        }
        surface::emit_bias(body, spec, "0", "%r_kv_tok", sv);
        let stands = emit_bwd_col_vis(body, spec, col, sv);
        body.push(format!("sub.f32 {p_reg}, {sv}, %f_lse;"));
        stands
    };
    surface::emit_lse_tail(body, spec, "0", p_reg);
    body.push(format!("{ex2} {p_reg}, {p_reg};"));
    if masked {
        body.push(format!("selp.f32 {p_reg}, {p_reg}, 0f00000000, {stands};"));
    }
}

/// Computes warp-uniform predicate `%p_vm`: true iff every lane's 64-bit tile visibility mask
/// `(%r_vm0, %r_vm1)` is all-ones (`0xFFFFFFFF_FFFFFFFF`), letting interior tiles skip all per-column mask tests.
fn emit_bwd_warp_all_vis(body: &mut Vec<String>) {
    body.extend([
        "and.b32 %r_vm_t, %r_vm0, %r_vm1;".into(),
        "setp.eq.u32 %p_vm, %r_vm_t, 0xFFFFFFFF;".into(),
        "vote.sync.ballot.b32 %r_vm_t, %p_vm, 0xffffffff;".into(),
        "setp.eq.u32 %p_vm, %r_vm_t, 0xFFFFFFFF;".into(),
    ]);
}

/// Emits per-column visibility predicate `%p_mask` (and returns the `stands` predicate for `P`):
/// 2 instructions from precomputed `(%r_vm0, %r_vm1)` when `fast_vis`, else full fallback.
fn emit_bwd_col_vis(body: &mut Vec<String>, spec: &AttentionCodegenSpec, col: u32, score_reg: &str) -> &'static str {
    if bwd_uses_fast_vis(spec) {
        let word = if col < 32 { "%r_vm0" } else { "%r_vm1" };
        let bit = 1u32 << (col & 31);
        body.extend([
            format!("and.b32 %r_vm_t, {word}, {bit};"),
            "setp.ne.u32 %p_mask, %r_vm_t, 0;".into(),
        ]);
        "%p_mask"
    } else {
        emit_score_mask_pred(body, spec, ("%r_q_tok", "%r_q_tok"), "%r_kv_tok");
        surface::emit_key_id(body, spec, "0", "%r_kv_tok");
        surface::emit_span_pred(body, spec, ("0", false), "%r_kv_tok", (col / 32, col % 32));
        surface::emit_hide_backward(body, spec, score_reg, ("%r_q_tok", "%r_kv_tok"))
    }
}

/// Blackwell Datacenter (`sm_100a`/`sm_103a`) KV-stationary FlashAttention-4 Backward (`dQ`, `dK`, `dV`).
///
/// TMEM layout (`plan::backward_columns`):
/// - `[0 .. head_dim)`: stationary `dK[block_kv, head_dim]`
/// - `[head_dim .. head_dim + value_dim)`: stationary `dV[block_kv, value_dim]`
/// - past them: scratch reused sequentially for `S`, `dP`, and `dQ_tile`; a delta call's, the probabilities it makes
///   exact over `S`, and `dP` past them
///
/// Where the columns hold not all three, each tile of keys takes two CTAs (`splits_key_gradients`): the first
/// (`ctaid.x` even) accumulates `dK` and `dQ`, the second `dV` from `P` alone; either's gradient lies at column 0 and the
/// scratch past the wider.
pub(super) fn build_blackwell_tcgen05_attn_bwd_kernel(
    spec: &AttentionCodegenSpec,
    tmem_columns: u32,
    threads_per_block: u32,
    max_smem_bytes: u32,
) -> PtxKernel {
    let (head_cols, value_cols) = (spec.head_cols(), spec.value_cols());
    let raw_k_tile = spec.dtype.checked_tile_bytes(spec.block_kv * head_cols).unwrap_or(0);
    let raw_v_tile = spec.dtype.checked_tile_bytes(spec.block_kv * value_cols).unwrap_or(0);
    let (q_slot, do_slot) = query_slots(spec);
    let p_bytes = products_tile_bytes(spec);
    let p_swizzle = effective_local_swizzle(spec.dtype, spec.block_kv, spec.swizzle);
    let d_swizzle = effective_local_swizzle(spec.dtype, head_cols, spec.swizzle);
    let v_swizzle = effective_local_swizzle(spec.dtype, value_cols, spec.swizzle);
    let split = spec.splits_key_gradients();
    let keys_too = !spec.surface.dq_only;
    let adds_dq = walk_adds_dq(spec);
    // The bias's gradient reads each visible key's probability, before the scale, the cap's derivative and the dropout,
    // from `P`'s tile: unless `P` holds what `dV` takes in this CTA and that differs (a fill's hidden keys, a dropout);
    // then from a tile of their own (`own_p`).
    let bias_grads = spec.surface.bias_grads;
    let own_p = spec.owns_probabilities();
    let dropout = spec.surface.dropout.is_some();

    // SMEM layout: [barriers + tmem_slot + the spans' reach (1024B) | K | V | stages x (Q | dO) | P | dS | own P]
    // Asymmetric `2×Q + 1×dO` ring (`asym_q_ring`, e.g. `128×128 D=128 st=1` in `230,400 B`): `[K | V | 2×Q | 1×dO | P | dS]`.
    let kv_bar_off = 0u32;
    let s_bar_off = 8u32;
    let dp_bar_off = 16u32;
    // The word a deterministic call's ticket passes through.
    let ticket_off = 24u32;
    let tmem_slot_off = 32u32;
    let dq_bar_off = 40u32;
    let dv_bar_off = 48u32;
    let dk_bar_off = 56u32;
    let split_bf16_128 = is_split_bf16_128_bwd(spec);
    let q_bars_off = 64u32;
    let std_slots_off = bwd_blackwell_slots_off(spec);
    let std_skip_smem = BwdSkipSmem::of(spec, std_slots_off, threads_per_block);
    let std_k_off = std_skip_smem.k_off;
    let std_v_off = std_k_off + align_up(raw_k_tile, 1024);
    let std_q_off = std_v_off + align_up(raw_v_tile, 1024);
    let std_p_off = std_q_off + (q_slot + do_slot) * spec.stages;
    let std_base_smem = std_p_off + if spec.surface.delta { 0 } else { 2 * p_bytes } + if own_p { p_bytes } else { 0 };
    let multi_tile = super::mask_may_walk_multiple_tiles(
        spec.walks_keys(),
        spec.walk_mask(),
        spec.tile_tokens(),
        spec.block_kv,
        spec.bwd_gqa_group(),
    );
    let asym_q_ring = super::blackwell_bwd_asym_q_ring(
        NvidiaIsaFamily::BlackwellTcgen05Tmem,
        spec.walks_keys(),
        spec.uses_cta_group_2,
        spec.dtype,
        spec.block_q,
        spec.block_kv,
        head_cols,
        value_cols,
        spec.stages,
        keys_too,
        adds_dq,
        spec.surface.delta,
        spec.surface.split_grads,
        bias_grads,
        spec.surface.spans.is_some(),
        multi_tile,
        tmem_columns,
        std_base_smem,
        max_smem_bytes,
    )
    .is_some();
    let do_bars_off = if asym_q_ring { 80u32 } else { 72u32 };
    let slots_off = if asym_q_ring { 88u32 } else { std_slots_off };
    let skip_smem = if asym_q_ring {
        BwdSkipSmem::of(spec, slots_off, threads_per_block)
    } else {
        std_skip_smem
    };
    let k_off = skip_smem.k_off;
    let v_off = k_off + align_up(raw_k_tile, 1024);
    let q_off = v_off + align_up(raw_v_tile, 1024);
    let do_off = q_off + 2 * q_slot;
    let ring = StepRing {
        stages: if asym_q_ring { 2 } else { spec.stages },
        stage_stride: if asym_q_ring { q_slot } else { q_slot + do_slot },
        steps: "%r_tiles",
        smem: "%r_q_slots",
        refills: spec.most_tiles() > if asym_q_ring { 2 } else { spec.stages },
    };
    let p_off = if asym_q_ring { do_off + do_slot } else { q_off + ring.stage_stride * ring.stages };
    let ds_off = p_off + p_bytes;
    let own_off = ds_off + p_bytes;
    // An fp32 output gradient (`split_grads`) converts in-place into its two 16-bit halves (`dhi`, `dlo`) inside
    // its own `do_bytes` slot (`emit_halves_tiles`), consuming zero extra SMEM.
    let halves = spec.surface.split_grads;
    let half_tile = align_up(spec.dtype.checked_tile_bytes(spec.block_q * value_cols).unwrap_or(0), 1024);
    let band_off = p_off + if spec.surface.delta { 0 } else { 2 * p_bytes } + if own_p { p_bytes } else { 0 };
    let band_orig_off = band_off + 4 * spec.block_q * spec.block_kv;
    let grad_addr = if halves { "%r_dhi_addr" } else { "%r_do_addr" };

    let kv_tx_bytes = raw_k_tile + raw_v_tile;
    let s_col_chunks = (spec.block_kv / 8).max(1);
    // Tensor memory: `dK` (`head_cols` columns), `dV` (`value_cols`), then `S` and optional separate `dP`
    // (`dp_tmem_off = block_kv` when `scratch + 2*block_kv <= scratch_end`, overlapping `dP` with Step 2 softmax),
    // with `dQ` reusing `%r_tmem_scr` after Step 4.
    let single = spec.single_visit().is_some();
    let (dv_tmem_off, scratch_tmem_off) = if spec.surface.dq_only {
        (0, 0)
    } else if single {
        (if split { 0 } else { head_cols }, 0)
    } else if split {
        (0, head_cols.max(value_cols))
    } else {
        (head_cols, head_cols + value_cols)
    };
    let scratch_end = if single && !split { dv_tmem_off } else { tmem_columns };
    let separate_dp = spec.surface.delta || (!halves && scratch_tmem_off + 2 * spec.block_kv <= scratch_end);
    let dp_tmem_off = if separate_dp { spec.block_kv } else { 0 };
    let causal_remap = can_causal_bwd_grid_remap(spec);

    let mut body: Vec<String> = Vec::with_capacity(256);
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.extend([
        "mov.u32 %r_tid, %tid.x;".into(),
        "shr.u32 %r_warp, %r_tid, 5;".into(),
        "setp.eq.u32 %p_w0, %r_tid, 0;".into(),
        "setp.eq.u32 %p_alloc, %r_warp, 0;".into(),
    ]);
    body.extend([
        "mov.u64 %rd_smem, smem_buf;".into(),
        "cvt.u32.u64 %r_smem32, %rd_smem;".into(),
        format!("add.u32 %r_q_slots, %r_smem32, {q_off};"),
        format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {kv_bar_off}], 1;"),
        format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {s_bar_off}], 1;"),
        format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {dp_bar_off}], 1;"),
        format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {dq_bar_off}], 1;"),
        format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {dv_bar_off}], 1;"),
        format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {dk_bar_off}], 1;"),
    ]);
    if split_bf16_128 {
        for bar in [q_bars_off, do_bars_off] {
            body.push(format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {bar}], 1;"));
        }
    } else if asym_q_ring {
        for bar in [q_bars_off, q_bars_off + 8, do_bars_off] {
            body.push(format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {bar}], 1;"));
        }
    } else {
        for stage in 0..spec.stages {
            let bar = q_bars_off + stage * 8;
            body.push(format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {bar}], 1;"));
        }
    }
    cute::emit_tmem_alloc(&mut body, 1, "%p_alloc", "L_BWD_AFTER_ALLOC", &format!("%r_smem32 + {tmem_slot_off}"), tmem_columns);
    body.extend([
        "fence.proxy.async.shared::cta;".into(),
        "tcgen05.fence::before_thread_sync;".into(),
        "bar.sync 0;".into(),
        "tcgen05.fence::after_thread_sync;".into(),
        format!("ld.shared.u32 %r_tmem_dk, [%r_smem32 + {tmem_slot_off}];"),
        "shl.b32 %r_tmem_row, %r_warp, 21;".into(),
        "add.u32 %r_tmem_scr_row, %r_tmem_row, %r_tmem_dk;".into(),
        format!("add.u32 %r_tmem_scr_row, %r_tmem_scr_row, {scratch_tmem_off};"),
    ]);
    // A deterministic call draws its tile once its tensor memory is its own, so that a CTA it waits on holds its own: the
    // ticket passes through a word of the header no barrier holds.
    emit_ticket(&mut body, spec, ticket_off);
    if causal_remap {
        body.push("ld.param.u32 %r_seq_q, [seq_q];".into());
        if split {
            body.extend([
                "mov.u32 %r_kv_base, %ctaid.x;".into(),
                "and.b32 %r_kv_base, %r_kv_base, 1;".into(),
                "setp.ne.u32 %p_values, %r_kv_base, 0;".into(),
                "not.pred %p_keys, %p_values;".into(),
            ]);
        }
        let gx = if split { 2 } else { 1 };
        surface::emit_causal_tile_outer_remap_banded(&mut body, gx, 1, false, "%r_bid_kv_blk", bwd_causal_l2_band(spec, gx));
    } else {
        body.push(format!("mov.u32 %r_bid_kv_blk, {};", grid_axis(spec, 'x')));
        if split {
            // Of the two CTAs of a tile of keys, the second accumulates `dV`, the first `dK` and `dQ`.
            body.extend([
                "and.b32 %r_kv_base, %r_bid_kv_blk, 1;".into(),
                "setp.ne.u32 %p_values, %r_kv_base, 0;".into(),
                "not.pred %p_keys, %p_values;".into(),
                "shr.u32 %r_bid_kv_blk, %r_bid_kv_blk, 1;".into(),
            ]);
        }
    }
    body.push(format!("mul.lo.u32 %r_kv_base, %r_bid_kv_blk, {};", spec.block_kv));
    emit_bwd_common_setup(&mut body, spec, causal_remap.then_some(("%r_cg_y", "%r_cg_z")));
    emit_f16_ds_init(&mut body, spec);
    emit_tcgen05_local_row_map(
        &mut body,
        spec.block_q,
        "%r_tid",
        "%r_warp",
        "%r_local_q",
        "%p_active_q",
        "%r_lane",
    );
    emit_tcgen05_local_row_map(
        &mut body,
        spec.block_kv,
        "%r_tid",
        "%r_warp",
        "%r_local_kv",
        "%p_active_kv",
        "%r_lane",
    );
    // The rows whose `P` (for `dV`, and the bias's gradient) and scaled `P` (for `dS`) this CTA keeps.
    let (p_rows, ds_rows) = if split && !bias_grads {
        body.extend([
            "and.pred %p_p_rows, %p_active_q, %p_values;".into(),
            "and.pred %p_ds_rows, %p_active_q, %p_keys;".into(),
        ]);
        ("%p_p_rows", "%p_ds_rows")
    } else if split {
        body.push("and.pred %p_ds_rows, %p_active_q, %p_keys;".into());
        ("%p_active_q", "%p_ds_rows")
    } else {
        ("%p_active_q", "%p_active_q")
    };
    if surface::bias_sums_columns(spec) {
        surface::emit_lane_columns(&mut body, "%r_tid");
    }
    // Waits for the products of the tile before into the gradients of the keys, toggling the phase where `toggle`: `dV`
    // and `dK`, or where each tile of keys takes two CTAs, the one that this CTA holds.
    let wait_key_grads = |body: &mut Vec<String>, toggle: bool, tag: &str| {
        if split {
            body.push(format!("@%p_values bra L_{tag}VALUES_WAIT;"));
            emit_mbarrier_wait_phase(body, dk_bar_off, "%r_iter_phase", toggle, &format!("{tag}DK"));
            body.push(format!("bra L_{tag}KEYS_WAITED;"));
            body.push(format!("L_{tag}VALUES_WAIT:"));
            emit_mbarrier_wait_phase(body, dv_bar_off, "%r_iter_phase", toggle, &format!("{tag}DV"));
            body.push(format!("L_{tag}KEYS_WAITED:"));
        } else {
            emit_mbarrier_wait_phase(body, dv_bar_off, "%r_iter_phase", false, &format!("{tag}DV"));
            emit_mbarrier_wait_phase(body, dk_bar_off, "%r_iter_phase", toggle, &format!("{tag}DK"));
        }
    };
    body.extend([
        "setp.lt.u32 %p_acc_zero, %r_tid, 0;".into(),
        "setp.eq.u32 %p_acc_one, %r_tid, %r_tid;".into(),
        "setp.lt.u32 %p_acc_kv, %r_tid, 0;".into(),
        "setp.eq.u32 %p_mma, %r_tid, 32;".into(),
    ]);
    // Load stationary K (and V only where needed: split dV-only CTA skips V TMA completely).
    if split {
        body.push("@%p_values bra L_KV_TMA_VAL;".into());
        emit_key_tiles(&mut body, spec, (d_swizzle, v_swizzle), Some((k_off, v_off)), &format!("%r_smem32 + {kv_bar_off}"), kv_tx_bytes, true, "L_KV_ISSUED_K");
        body.extend(["bra L_KV_TMA_DONE;".into(), "L_KV_TMA_VAL:".into()]);
        emit_key_tiles(&mut body, spec, (d_swizzle, v_swizzle), Some((k_off, v_off)), &format!("%r_smem32 + {kv_bar_off}"), raw_k_tile, false, "L_KV_ISSUED_V");
        body.push("L_KV_TMA_DONE:".into());
    } else {
        emit_key_tiles(&mut body, spec, (d_swizzle, v_swizzle), Some((k_off, v_off)), &format!("%r_smem32 + {kv_bar_off}"), kv_tx_bytes, true, "L_KV_ISSUED");
    }
    let skip_bits = bwd_skips_bits(spec);
    let active_q_off = skip_bits.then_some(skip_smem.active_q_off);
    let fast_vis = bwd_uses_fast_vis(spec);
    let needs_kv_tok = !fast_vis || spec.surface.bias.is_some() || dropout;
    emit_tile_count(&mut body, spec, threads_per_block, slots_off);
    // Cache the stationary KV tile's 64 `key_ids` ONCE for all query tiles (overlaps K/V TMA).
    if !spec.varying_key_ids() {
        emit_cache_tile_key_ids(&mut body, spec, skip_smem, "DKV");
    }
    // Thread 0 loads and thread 32 multiplies, so that neither waits for what only the other needs: a tile's
    // scores multiply while the tile before it still accumulates `dV` and `dK`, which hold its stage.
    let load_tile = |body: &mut Vec<String>, done: &str| {
        // Loads query tile `%r_load_tile`, if there is one, into stage `%r_load_stage`.
        emit_elected_tma_issue(body, "%p_loads", done, false, |body| {
            body.extend([
                "setp.lt.u32 %p_loads, %r_load_tile, %r_tiles;".into(),
                format!("@!%p_loads bra {done};"),
                format!("mad.lo.u32 %r_load_slot, %r_load_stage, {}, %r_q_slots;", ring.stage_stride),
                format!("add.u32 %r_load_do, %r_load_slot, {q_slot};"),
                "mad.lo.u32 %r_load_bar, %r_load_stage, 8, %r_smem32;".into(),
                format!("add.u32 %r_load_bar, %r_load_bar, {q_bars_off};"),
            ]);
            emit_tile_tma(body, spec, "%r_load_tile", ["%r_load_slot", "%r_load_do"], "%r_load_bar", active_q_off, None);
            body.extend([
                "add.u32 %r_load_tile, %r_load_tile, 1;".into(),
                "add.u32 %r_load_stage, %r_load_stage, 1;".into(),
                format!("setp.eq.u32 %p_loads, %r_load_stage, {};", spec.stages),
                "@%p_loads mov.u32 %r_load_stage, 0;".into(),
            ]);
        });
    };
    let load_q_asym = |body: &mut Vec<String>, done: &str| {
        emit_elected_tma_issue(body, "%p_loads", done, false, |body| {
            body.extend([
                "setp.lt.u32 %p_loads, %r_load_tile, %r_tiles;".into(),
                format!("@!%p_loads bra {done};"),
                format!("mad.lo.u32 %r_load_slot, %r_load_stage, {q_slot}, %r_q_slots;"),
                "mad.lo.u32 %r_load_bar, %r_load_stage, 8, %r_smem32;".into(),
                format!("add.u32 %r_load_bar, %r_load_bar, {q_bars_off};"),
            ]);
            emit_single_tile_tma(body, spec, "%r_load_tile", "%r_load_slot", "%r_load_bar", active_q_off, SingleTile::Q);
            body.extend([
                "add.u32 %r_load_tile, %r_load_tile, 1;".into(),
                "xor.b32 %r_load_stage, %r_load_stage, 1;".into(),
            ]);
        });
    };
    let load_do_asym = |body: &mut Vec<String>, tile_reg: &str, done: &str| {
        emit_elected_tma_issue(body, "%p_loads", done, false, |body| {
            body.extend([
                format!("setp.lt.u32 %p_loads, {tile_reg}, %r_tiles;"),
                format!("@!%p_loads bra {done};"),
                format!("add.u32 %r_load_bar, %r_smem32, {do_bars_off};"),
            ]);
            emit_single_tile_tma(body, spec, tile_reg, "%r_do_addr", "%r_load_bar", active_q_off, SingleTile::Do);
        });
    };
    let emit_spin = |body: &mut Vec<String>, bar: &str, parity: &str, label: &str| {
        body.extend([
            format!("{label}:"),
            format!("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_done, [{bar}], {parity};"),
            format!("@!%p_done bra {label};"),
        ]);
    };
    // An fp32 output gradient's halves (`halves_tiled`), converted in-place inside `%r_do_addr` (`dhi = %r_do_addr`,
    // `dlo = %r_do_addr + half_tile`) once the stage has landed (`%r_stage`'s barrier, of phase `%r_par`).
    let convert_halves = |body: &mut Vec<String>, tag: &str, meets: (bool, bool)| {
        body.extend([
            "mad.lo.u32 %r_q_bar, %r_stage, 8, %r_smem32;".into(),
            format!("add.u32 %r_q_bar, %r_q_bar, {q_bars_off};"),
        ]);
        emit_spin(body, "%r_q_bar", "%r_par", &format!("L_WAIT_HALVES_{tag}"));
        body.extend([
            "mov.u32 %r_dhi_addr, %r_do_addr;".into(),
            format!("add.u32 {LO_HALF}, %r_do_addr, {half_tile};"),
        ]);
        emit_halves_tiles(body, spec, ("%r_do_addr", "%r_dhi_addr", LO_HALF), threads_per_block, tag, meets);
    };
    // A delta call's `dP` follows its scores at once (`multiply_scores`), on the halves of the tile about to be
    // multiplied, which the tile before is done with (its `dP` waited for), and every thread meets after them.
    let delta_halves = |body: &mut Vec<String>, tag: &str| {
        if !(halves && spec.surface.delta) {
            return;
        }
        body.extend([
            "setp.lt.u32 %p_multiplies, %r_kidx, %r_tiles;".into(),
            format!("@!%p_multiplies bra L_HALVES_SKIP_{tag};"),
        ]);
        ring.emit_stage_address(body);
        body.push(format!("add.u32 %r_do_addr, %r_sbase, {q_slot};"));
        convert_halves(body, tag, (false, true));
        body.push(format!("L_HALVES_SKIP_{tag}:"));
    };
    let dp_tmem_abs = scratch_tmem_off + dp_tmem_off;
    let tc_dp_family = DpFamily::Tcgen05 { bar_off: dp_bar_off, a_off: 0, a_lo_off: 0, b_off: v_off, dst_off: dp_tmem_abs };
    // Step 1: `S = Q @ K^T` of tile `%r_kidx`, if there is one -> TMEM scratch `[0..block_kv)`, optionally
    // followed immediately by `dP = dO @ V^T` into `dp_tmem_abs` when `with_dp` (`separate_dp`).
    let emit_scores_step = |body: &mut Vec<String>, tag: &str, with_dp: bool| {
        body.extend([
            "setp.lt.u32 %p_multiplies, %r_kidx, %r_tiles;".into(),
            "and.pred %p_multiplies, %p_multiplies, %p_mma;".into(),
            format!("@!%p_multiplies bra L_SCORES_{tag};"),
        ]);
        ring.emit_stage_address(body);
        body.push("mad.lo.u32 %r_q_bar, %r_stage, 8, %r_smem32;".into());
        body.push(format!("add.u32 %r_q_bar, %r_q_bar, {q_bars_off};"));
        emit_spin(body, "%r_q_bar", "%r_par", &format!("L_WAIT_Q_{tag}"));
        emit_tcgen05_gemm_issue(
            body,
            spec.dtype,
            spec.block_q,
            spec.block_kv,
            head_cols,
            false,
            false,
            d_swizzle,
            d_swizzle,
            &[(("%r_sbase", 0), ("%r_smem32", k_off))],
            ("%r_tmem_dk", scratch_tmem_off),
            "%p_acc_zero",
            s_bar_off,
        );
        if with_dp {
            if split {
                body.push(format!("@%p_values bra L_SCORES_{tag};"));
            }
            body.push(format!("add.u32 %r_do_addr, %r_sbase, {q_slot};"));
            emit_dp_product(body, spec, tc_dp_family, (grad_addr, "%r_smem32"), "%r_tmem_dk", (0, spec.block_kv));
        }
        body.push(format!("L_SCORES_{tag}:"));
    };
    let issue_s_only = |body: &mut Vec<String>, tag: &str| emit_scores_step(body, tag, false);
    let multiply_scores = |body: &mut Vec<String>, tag: &str| emit_scores_step(body, tag, separate_dp);
    let issue_dp_asym = |body: &mut Vec<String>, tag: &str, do_par: &str| {
        body.extend([
            "setp.lt.u32 %p_multiplies, %r_kidx, %r_tiles;".into(),
            "and.pred %p_multiplies, %p_multiplies, %p_mma;".into(),
            format!("@!%p_multiplies bra L_DP_ISS_{tag};"),
        ]);
        emit_spin(body, &format!("%r_smem32 + {do_bars_off}"), do_par, &format!("L_WAIT_DO_{tag}"));
        emit_dp_product(body, spec, tc_dp_family, (grad_addr, "%r_smem32"), "%r_tmem_dk", (0, spec.block_kv));
        body.push(format!("L_DP_ISS_{tag}:"));
    };
    // Shared 8-wide batched `fma -> lse_tail -> ex2 -> optional mask` probability helper for 4-warp Blackwell
    // backward loops (`split_bf16_128` dV and `fast_p` Step 2), saturating MUFU on 1 warp/sub-partition.
    let emit_fast_probs_8 = |body: &mut Vec<String>, col_base: u32, s_off: u32, p_off: u32, masked: bool, ex2: &str| {
        for i in 0..8u32 {
            body.push(format!("fma.rn.f32 %f_p{}, %f_s{}, %f_scale, %f_neg_lse;", p_off + i, s_off + i));
        }
        for i in 0..8u32 {
            surface::emit_lse_tail(body, spec, "0", &format!("%f_p{}", p_off + i));
        }
        for i in 0..8u32 {
            let p = p_off + i;
            body.push(format!("{ex2} %f_p{p}, %f_p{p};"));
        }
        if masked {
            for i in 0..8u32 {
                let col = col_base + i;
                let p = p_off + i;
                if needs_kv_tok {
                    body.push(format!("add.u32 %r_kv_tok, %r_kv_base, {col};"));
                }
                let stands = emit_bwd_col_vis(body, spec, col, &format!("%f_s{}", s_off + i));
                body.push(format!("selp.f32 %f_p{p}, %f_p{p}, 0f00000000, {stands};"));
            }
        }
    };
    let fast_p = !spec.softcap
        && spec.surface.bias.is_none()
        && !spec.surface.fill
        && spec.surface.dropout.is_none()
        && !bias_grads
        && !spec.surface.delta
        && keys_too;
    let keep_p_regs = fast_p && spec.block_kv == 64;
    let dk_step = if bias_grads { 8u32 } else { 16u32 };
    let dp_bank_len = if split_bf16_128 { 2 * dk_step } else { 0 };
    let step_cols: u32 = if keep_p_regs { 64 } else if fast_p { 32 } else { 8 };
    let d_batch: u32 = if head_cols >= 32 || value_cols >= 32 { 32 } else if head_cols >= 16 || value_cols >= 16 { 16 } else { 8 };
    let s_bank_len: u32 = step_cols.max(d_batch).max(if split_bf16_128 { 2 * dk_step } else { 0 });
    let p_bank_len: u32 = step_cols.max(if split_bf16_128 { 16 } else { 0 });
    let (drain_step, drain_banks): (u32, [(&str, u32); 2]) = if s_bank_len >= 64 {
        (32, [("%f_s", 0), ("%f_s", 32)])
    } else if s_bank_len >= 32 && p_bank_len >= 32 {
        (32, [("%f_s", 0), ("%f_p", 0)])
    } else if s_bank_len >= 32 && dp_bank_len >= 32 {
        (32, [("%f_s", 0), ("%f_dp", 0)])
    } else if s_bank_len >= 32 {
        (16, [("%f_s", 0), ("%f_s", 16)])
    } else if s_bank_len >= 16 && p_bank_len >= 16 {
        (16, [("%f_s", 0), ("%f_p", 0)])
    } else if s_bank_len >= 16 {
        (8, [("%f_s", 0), ("%f_s", 8)])
    } else {
        (8, [("%f_s", 0), ("%f_p", 0)])
    };
    let f16_ds = uses_f16_ds_scale(spec);

    if split_bf16_128 {
        debug_assert!(separate_dp && dp_tmem_off == 64, "split_bf16_128 requires disjoint S and dP TMEM slices");
        debug_assert!(!f16_ds, "split_bf16_128_bwd excludes F16");
        // Blackwell `128x64` BF16/FP8 split-CTA pipeline (`D > 192`, `tmem_columns = 512`):
        // - `dK` CTA (`<= 209 KiB`): zero-bubble `Q`/`dO` TMA + `dK(t) -> dP(t+1) -> S(t+1)` back-to-back
        //   `tcgen05` pipeline (`Q(t+1)` TMA overlaps `dP(t+1)`, `dO(t+2)` TMA overlaps `S(t+1)` + softmax),
        //   double-buffered `x16`/`x8` `S+dP -> dS` with zero intermediate `P` SMEM.
        // - `dV` CTA (`<= 177 KiB`): mid-softmax TMEM double-buffered `S_0`/`S_1` (`s_bar_off`/`dq_bar_off`)
        //   overlapping `S(t+1)` MMA with the second half of Softmax `t` and `Q(t+1)`/`dO(t+1)` TMA.
        let dk_q_off = v_off + align_up(raw_v_tile, 1024);
        let dk_do_off = dk_q_off + q_slot;
        let dk_ds_off = dk_do_off + do_slot;
        let dv_q_off = k_off + align_up(raw_k_tile, 1024);
        let dv_do_off = dv_q_off + q_slot;
        let dv_p_off = dv_do_off + do_slot;
        let x16_chunks = spec.block_kv / 16;
        let dk_chunks = spec.block_kv / dk_step;
        let ex2 = if spec.surface.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };
        let fast_logit = !spec.softcap && spec.surface.bias.is_none() && !spec.surface.fill;

        let load_single = |body: &mut Vec<String>, tile_reg: &str, slot_reg: &str, bar_off: u32, kind: SingleTile, tag: &str| {
            let done = format!("L_S128_LD_{tag}");
            emit_elected_tma_issue(body, "%p_loads", &done, false, |body| {
                body.push(format!("add.u32 %r_load_bar, %r_smem32, {bar_off};"));
                emit_single_tile_tma(body, spec, tile_reg, slot_reg, "%r_load_bar", active_q_off, kind);
            });
            body.push("bar.warp.sync 0xffffffff;".into());
        };
        let add_bias_grads_s128 = |body: &mut Vec<String>, col_base: u32| {
            body.push(format!("add.u32 %r_kv_tok, %r_kv_base, {col_base};"));
            let place = (col_base == 0, col_base + 8 >= spec.block_kv);
            surface::emit_bias_grad_points(body, spec, "0", "%r_kv_tok", "%f_pu", place);
            if surface::bias_sums_columns(spec) {
                let keep = spec.surface.deterministic.then(|| format!("%f_gcol{}", col_base / 8));
                surface::emit_bias_grad_columns(body, "%r_kv_tok", "%f_pu", keep.as_deref());
            }
        };

        body.push("@%p_values bra L_S128_DV_ENTRY;".into());

        // ==================== dK CTA (128x64, zero-bubble dK -> dP -> S + Q/dO TMA overlap) ====================
        body.extend([
            format!("add.u32 %r_q_addr, %r_smem32, {dk_q_off};"),
            format!("add.u32 %r_do_addr, %r_smem32, {dk_do_off};"),
            format!("add.u32 %r_ds_addr, %r_smem32, {dk_ds_off};"),
            "mov.u32 %r_q_par, 0;".into(),
            "mov.u32 %r_do_par, 0;".into(),
            "mov.u32 %r_dp_par, 0;".into(),
            "mov.u32 %r_s_par, 0;".into(),
            "mov.u32 %r_iter_phase, 0;".into(),
            "@!%p_mma bra L_S128_DK_KV_OK;".into(),
        ]);
        emit_spin(&mut body, &format!("%r_smem32 + {kv_bar_off}"), "0", "L_S128_DK_WKV");
        body.extend(["L_S128_DK_KV_OK:".into(), "bar.warp.sync 0xffffffff;".into()]);
        if skip_bits {
            body.extend([
                "mov.u32 %r_q_tiles_tot, %r_q_tiles;".into(),
                "mov.u32 %r_qchunk, 0;".into(),
                "L_S128_DK_QCHUNK:".into(),
                "setp.ge.u32 %p_q_end, %r_qchunk, %r_q_tiles_tot;".into(),
                "@%p_q_end bra L_NO_TILE;".into(),
            ]);
            emit_scan_active_q_chunk(&mut body, spec, skip_smem, "S128_DK");
            body.extend([
                "setp.eq.u32 %p_q_end, %r_n_active, 0;".into(),
                "@%p_q_end bra L_S128_DK_QCHUNK_NEXT;".into(),
                "mov.u32 %r_q_tiles, %r_n_active;".into(),
                format!("mul.lo.u32 %r_tiles, %r_q_tiles, {};", spec.bwd_gqa_group()),
            ]);
        }
        body.extend([
            "mov.u32 %r_kidx, 0;".into(),
            "setp.ge.u32 %p_q_end, %r_kidx, %r_tiles;".into(),
            "@%p_q_end bra L_S128_DK_CHUNK_END;".into(),
        ]);
        load_single(&mut body, "%r_kidx", "%r_do_addr", do_bars_off, SingleTile::Do, "DK_DO0");
        load_single(&mut body, "%r_kidx", "%r_q_addr", q_bars_off, SingleTile::Q, "DK_Q0");
        body.push("@!%p_mma bra L_S128_DK_P0_ISSUED;".into());
        emit_spin(&mut body, &format!("%r_smem32 + {do_bars_off}"), "%r_do_par", "L_S128_DK_WDO0");
        emit_dp_product(&mut body, spec, tc_dp_family, ("%r_do_addr", "%r_smem32"), "%r_tmem_dk", (0, spec.block_kv));
        emit_spin(&mut body, &format!("%r_smem32 + {q_bars_off}"), "%r_q_par", "L_S128_DK_WQ0");
        emit_tcgen05_gemm_issue(
            &mut body, spec.dtype, spec.block_q, spec.block_kv, head_cols,
            false, false, d_swizzle, d_swizzle,
            &[(("%r_q_addr", 0), ("%r_smem32", k_off))], ("%r_tmem_dk", scratch_tmem_off), "%p_acc_zero", s_bar_off,
        );
        body.extend([
            "L_S128_DK_P0_ISSUED:".into(),
            "bar.warp.sync 0xffffffff;".into(),
            "xor.b32 %r_do_par, %r_do_par, 1;".into(),
            "xor.b32 %r_q_par, %r_q_par, 1;".into(),
        ]);
        emit_mbarrier_wait_phase(&mut body, dp_bar_off, "%r_dp_par", true, "S128_DK_DP0");
        let visits = spec.most_tiles();
        if visits > 1 {
            body.extend([
                "mov.u32 %r_next_kidx, 1;".into(),
                "setp.lt.u32 %p_has_next, %r_next_kidx, %r_tiles;".into(),
                "@!%p_has_next bra L_S128_DK_NO_DO1;".into(),
            ]);
            load_single(&mut body, "%r_next_kidx", "%r_do_addr", do_bars_off, SingleTile::Do, "DK_DO1");
            body.push("L_S128_DK_NO_DO1:".into());
        }
        body.push("L_S128_DK_LOOP:".into());
        let _qrow_dk = emit_bwd_tile_qrow(&mut body, spec, active_q_off, true, "L_S128_DK_SKIP_LSE");
        emit_d_row_load(&mut body, spec, "%f_drow");
        surface::emit_lse_tail_load(&mut body, spec, "0");
        body.push("L_S128_DK_SKIP_LSE:".into());
        emit_gradient_row(&mut body, spec, "0", "%r_q_tok", "S128_DK");
        surface::emit_row_terms(&mut body, spec, "0");
        surface::emit_span_bits(&mut body, spec, "0", "%r_kv_base", None);
        emit_build_tile_vis_mask(&mut body, spec, skip_smem, "S128_DK");
        emit_mbarrier_wait_phase(&mut body, s_bar_off, "%r_s_par", true, "S128_DK_S");
        body.push("tcgen05.fence::after_thread_sync;".into());
        emit_normalize_lse(&mut body, "%f_lse", "%p_m2");
        if fast_logit {
            body.push("neg.f32 %f_neg_lse, %f_lse;".into());
        }
        let sparse_bits = spec.surface.spans.is_some_and(|s| s.bits);
        let s128_dk_unmasked = fast_vis && fast_logit && !bias_grads && !dropout && !sparse_bits;
        if s128_dk_unmasked {
            emit_bwd_warp_all_vis(&mut body);
        }
        let emit_s128_dk_ld = |body: &mut Vec<String>, col_base: u32, reg_off: u32| {
            emit_tmem_ld_issue_at(body, "%r_tmem_scr_row", col_base, dk_step, ("%f_s", reg_off));
            emit_tmem_ld_issue_at(body, "%r_tmem_scr_row", dp_tmem_off + col_base, dk_step, ("%f_dp", reg_off));
        };
        let emit_s128_dk_half_alu = |body: &mut Vec<String>, reg_off: u32, col8: u32, masked: bool| {
            for i in 0..8u32 {
                let c = reg_off + i;
                let col = col8 + i;
                if needs_kv_tok {
                    body.push(format!("add.u32 %r_kv_tok, %r_kv_base, {col};"));
                }
                emit_blackwell_bwd_score_to_prob(body, spec, col, &format!("%f_s{c}"), "%f_p0", fast_logit, masked, ex2);
                if dropout {
                    surface::emit_drop(body, spec, "0", "%r_kv_tok");
                    body.push(format!("mul.rn.f32 %f_dp{c}, %f_dp{c}, %f_drop;"));
                }
                let dp = format!("%f_dp{c}");
                emit_centered(body, spec, "0", col, (&dp, &dp, "%f_drow"));
                if bias_grads {
                    body.extend([
                        "selp.f32 %f_tmp, %f_p0, 0f00000000, %p_mask;".into(),
                        format!("mul.f32 %f_pu{i}, %f_tmp, %f_dp{c};"),
                        format!("selp.f32 %f_pu{i}, %f_pu{i}, 0f00000000, %p_active_q;"),
                    ]);
                }
                if spec.softcap {
                    body.push("mul.f32 %f_p0, %f_p0, %f_dcap;".into());
                }
                body.push("mul.f32 %f_p0, %f_p0, %f_scale_ln;".into());
                if masked && !fast_logit {
                    body.push("selp.f32 %f_p0, %f_p0, 0f00000000, %p_mask;".into());
                }
                body.extend([
                    "setp.eq.f32 %p_m2, %f_p0, 0f00000000;".into(),
                    format!("mul.f32 %f_s{c}, %f_p0, %f_dp{c};"),
                    format!("selp.f32 %f_s{c}, 0f00000000, %f_s{c}, %p_m2;"),
                ]);
            }
        };
        emit_s128_dk_ld(&mut body, 0, 0);
        for chunk in 0..dk_chunks {
            let col_base = chunk * dk_step;
            let cur_off = (chunk % 2) * dk_step;
            cute::emit_tcgen05_wait_ld(&mut body);
            if chunk + 1 < dk_chunks {
                emit_s128_dk_ld(&mut body, (chunk + 1) * dk_step, ((chunk + 1) % 2) * dk_step);
            }
            for half in 0..(dk_step / 8) {
                let c_off = half * 8;
                let reg_off = cur_off + c_off;
                let col8 = col_base + c_off;
                if s128_dk_unmasked {
                    body.push(format!("@!%p_vm bra L_S128_DK_MASK_{chunk}_{half};"));
                    emit_s128_dk_half_alu(&mut body, reg_off, col8, false);
                    body.extend([
                        format!("bra L_S128_DK_STOR_{chunk}_{half};"),
                        format!("L_S128_DK_MASK_{chunk}_{half}:"),
                    ]);
                    emit_s128_dk_half_alu(&mut body, reg_off, col8, true);
                    body.push(format!("L_S128_DK_STOR_{chunk}_{half}:"));
                } else {
                    emit_s128_dk_half_alu(&mut body, reg_off, col8, true);
                }
                emit_store_8_elems_swizzled_at(
                    &mut body, spec.dtype, (true, p_swizzle), spec.block_q, spec.block_kv,
                    "%r_ds_addr", "%r_local_q", col8, "%f_s", reg_off, Some("%p_active_q"),
                );
                if bias_grads && col8 + 8 < spec.block_kv {
                    add_bias_grads_s128(&mut body, col8);
                }
            }
        }
        body.extend([
            "fence.proxy.async.shared::cta;".into(),
            "tcgen05.fence::before_thread_sync;".into(),
            "bar.sync 0;".into(),
            "tcgen05.fence::after_thread_sync;".into(),
            "add.u32 %r_next_kidx, %r_kidx, 1;".into(),
            "setp.lt.u32 %p_has_next, %r_next_kidx, %r_tiles;".into(),
            "@!%p_mma bra L_S128_DK_ISSUE_DONE;".into(),
        ]);
        emit_tcgen05_gemm_issue(
            &mut body, spec.dtype, spec.block_kv, head_cols, spec.block_q,
            true, true, p_swizzle, d_swizzle,
            &[(("%r_ds_addr", 0), ("%r_q_addr", 0))], ("%r_tmem_dk", 0), "%p_acc_kv", dk_bar_off,
        );
        if visits > 1 {
            body.push("@!%p_has_next bra L_S128_DK_ISSUE_DONE;".into());
            emit_spin(&mut body, &format!("%r_smem32 + {do_bars_off}"), "%r_do_par", "L_S128_DK_WDON");
            emit_dp_product(&mut body, spec, tc_dp_family, ("%r_do_addr", "%r_smem32"), "%r_tmem_dk", (0, spec.block_kv));
        }
        body.extend([
            "L_S128_DK_ISSUE_DONE:".into(),
            "bar.warp.sync 0xffffffff;".into(),
            "@%p_has_next xor.b32 %r_do_par, %r_do_par, 1;".into(),
            "setp.eq.u32 %p_acc_kv, %r_tid, %r_tid;".into(),
        ]);
        if bias_grads {
            add_bias_grads_s128(&mut body, spec.block_kv - 8);
        }
        emit_mbarrier_wait_phase(&mut body, dk_bar_off, "%r_iter_phase", true, "S128_DK_DK");
        emit_ordered_row_columns(&mut body, spec, skip_smem.columns_off, threads_per_block / 32);
        if visits > 1 {
            body.push("@!%p_has_next bra L_S128_DK_CHUNK_END;".into());
            load_single(&mut body, "%r_next_kidx", "%r_q_addr", q_bars_off, SingleTile::Q, "DK_QN");
            body.push("@!%p_mma bra L_S128_DK_SN_DONE;".into());
            emit_spin(&mut body, &format!("%r_smem32 + {q_bars_off}"), "%r_q_par", "L_S128_DK_WQN");
            emit_tcgen05_gemm_issue(
                &mut body, spec.dtype, spec.block_q, spec.block_kv, head_cols,
                false, false, d_swizzle, d_swizzle,
                &[(("%r_q_addr", 0), ("%r_smem32", k_off))], ("%r_tmem_dk", scratch_tmem_off), "%p_acc_zero", s_bar_off,
            );
            body.extend([
                "L_S128_DK_SN_DONE:".into(),
                "bar.warp.sync 0xffffffff;".into(),
                "xor.b32 %r_q_par, %r_q_par, 1;".into(),
            ]);
            emit_mbarrier_wait_phase(&mut body, dp_bar_off, "%r_dp_par", true, "S128_DK_DPN");
            if visits > 2 {
                body.extend([
                    "add.u32 %r_vm_t, %r_next_kidx, 1;".into(),
                    "setp.lt.u32 %p_vm, %r_vm_t, %r_tiles;".into(),
                    "@!%p_vm bra L_S128_DK_NO_DO2;".into(),
                ]);
                load_single(&mut body, "%r_vm_t", "%r_do_addr", do_bars_off, SingleTile::Do, "DK_DO2");
                body.push("L_S128_DK_NO_DO2:".into());
            }
            body.push("mov.u32 %r_kidx, %r_next_kidx;".into());
            body.push("bra L_S128_DK_LOOP;".into());
        }
        body.push("L_S128_DK_CHUNK_END:".into());
        if skip_bits {
            body.extend([
                "bar.sync 0;".into(),
                "L_S128_DK_QCHUNK_NEXT:".into(),
                format!("add.u32 %r_qchunk, %r_qchunk, {BWD_Q_CHUNK};"),
                "bra L_S128_DK_QCHUNK;".into(),
            ]);
        } else {
            body.push("bra L_NO_TILE;".into());
        }

        // ==================== dV CTA (128x64, mid-softmax TMEM double-buffered S_0 / S_1) ====================
        body.extend([
            "L_S128_DV_ENTRY:".into(),
            format!("add.u32 %r_q_addr, %r_smem32, {dv_q_off};"),
            format!("add.u32 %r_do_addr, %r_smem32, {dv_do_off};"),
            format!("add.u32 %r_p_addr, %r_smem32, {dv_p_off};"),
            format!("add.u32 %r_s_tmem, %r_tmem_dk, {scratch_tmem_off};"),
            format!("add.u32 %r_s_tmem_nxt, %r_tmem_dk, {dp_tmem_abs};"),
            format!("add.u32 %r_s_bar, %r_smem32, {s_bar_off};"),
            format!("add.u32 %r_s_bar_nxt, %r_smem32, {dq_bar_off};"),
            "mov.u32 %r_s_par, 0;".into(),
            "mov.u32 %r_s_par_nxt, 0;".into(),
            "mov.u32 %r_q_par, 0;".into(),
            "mov.u32 %r_do_par, 0;".into(),
            "mov.u32 %r_iter_phase, 0;".into(),
            "@!%p_mma bra L_S128_DV_KV_OK;".into(),
        ]);
        emit_spin(&mut body, &format!("%r_smem32 + {kv_bar_off}"), "0", "L_S128_DV_WKV");
        body.extend(["L_S128_DV_KV_OK:".into(), "bar.warp.sync 0xffffffff;".into()]);
        if skip_bits {
            body.extend([
                "mov.u32 %r_q_tiles_tot, %r_q_tiles;".into(),
                "mov.u32 %r_qchunk, 0;".into(),
                "L_S128_DV_QCHUNK:".into(),
                "setp.ge.u32 %p_q_end, %r_qchunk, %r_q_tiles_tot;".into(),
                "@%p_q_end bra L_NO_TILE;".into(),
            ]);
            emit_scan_active_q_chunk(&mut body, spec, skip_smem, "S128_DV");
            body.extend([
                "setp.eq.u32 %p_q_end, %r_n_active, 0;".into(),
                "@%p_q_end bra L_S128_DV_QCHUNK_NEXT;".into(),
                "mov.u32 %r_q_tiles, %r_n_active;".into(),
                format!("mul.lo.u32 %r_tiles, %r_q_tiles, {};", spec.bwd_gqa_group()),
            ]);
        }
        body.extend([
            "mov.u32 %r_kidx, 0;".into(),
            "setp.ge.u32 %p_q_end, %r_kidx, %r_tiles;".into(),
            "@%p_q_end bra L_S128_DV_CHUNK_END;".into(),
        ]);
        load_single(&mut body, "%r_kidx", "%r_q_addr", q_bars_off, SingleTile::Q, "DV_Q0");
        load_single(&mut body, "%r_kidx", "%r_do_addr", do_bars_off, SingleTile::Do, "DV_DO0");
        body.push("@!%p_mma bra L_S128_DV_P0_ISSUED;".into());
        emit_spin(&mut body, &format!("%r_smem32 + {q_bars_off}"), "%r_q_par", "L_S128_DV_WQ0");
        emit_tcgen05_gemm_issue_bar(
            &mut body, spec.dtype, (spec.block_q, spec.block_kv, head_cols),
            (false, false), (d_swizzle, d_swizzle),
            &[(("%r_q_addr", 0), ("%r_smem32", k_off))], ("%r_s_tmem", 0), "%p_acc_zero", "%r_s_bar",
        );
        body.extend([
            "L_S128_DV_P0_ISSUED:".into(),
            "bar.warp.sync 0xffffffff;".into(),
            "xor.b32 %r_q_par, %r_q_par, 1;".into(),
            "L_S128_DV_LOOP:".into(),
        ]);
        let _qrow_dv = emit_bwd_tile_qrow(&mut body, spec, active_q_off, false, "L_S128_DV_SKIP_LSE");
        surface::emit_lse_tail_load(&mut body, spec, "0");
        body.push("L_S128_DV_SKIP_LSE:".into());
        surface::emit_span_row(&mut body, spec, "0", "%r_q_tok", "S128_DV");
        surface::emit_row_terms(&mut body, spec, "0");
        surface::emit_span_bits(&mut body, spec, "0", "%r_kv_base", None);
        emit_build_tile_vis_mask(&mut body, spec, skip_smem, "S128_DV");
        emit_mbarrier_wait_addr(&mut body, "%r_s_bar", "%r_s_par", true, "S128_DV_S");
        body.push("tcgen05.fence::after_thread_sync;".into());
        emit_normalize_lse(&mut body, "%f_lse", "%p_m2");
        if visits > 1 {
            body.extend([
                "add.u32 %r_next_kidx, %r_kidx, 1;".into(),
                "setp.lt.u32 %p_has_next, %r_next_kidx, %r_tiles;".into(),
                "@!%p_has_next bra L_S128_DV_NOQ;".into(),
            ]);
            load_single(&mut body, "%r_next_kidx", "%r_q_addr", q_bars_off, SingleTile::Q, "DV_QN");
            body.push("L_S128_DV_NOQ:".into());
        }
        body.push("add.u32 %r_s_row, %r_tmem_row, %r_s_tmem;".into());
        if fast_logit {
            body.push("neg.f32 %f_neg_lse, %f_lse;".into());
        }
        let s128_dv_unmasked = fast_vis && fast_logit && !dropout && !sparse_bits;
        if s128_dv_unmasked {
            emit_bwd_warp_all_vis(&mut body);
        }
        let emit_s128_dv_chunk_alu = |body: &mut Vec<String>, col_base: u32, cur_off: u32, masked: bool| {
            if fast_logit && !dropout {
                for g8 in 0..2u32 {
                    let base8 = g8 * 8;
                    emit_fast_probs_8(body, col_base + base8, cur_off + base8, base8, masked, ex2);
                }
            } else {
                for c in 0..16u32 {
                    let col = col_base + c;
                    let sv = format!("%f_s{}", cur_off + c);
                    if needs_kv_tok {
                        body.push(format!("add.u32 %r_kv_tok, %r_kv_base, {col};"));
                    }
                    emit_blackwell_bwd_score_to_prob(body, spec, col, &sv, &format!("%f_p{c}"), fast_logit, masked, ex2);
                    if dropout {
                        surface::emit_drop(body, spec, "0", "%r_kv_tok");
                        body.push(format!("mul.f32 %f_p{c}, %f_p{c}, %f_drop;"));
                    }
                }
            }
        };
        let mid_chunk = x16_chunks / 2;
        emit_tmem_ld_issue_at(&mut body, "%r_s_row", 0, 16, ("%f_s", 0));
        for chunk in 0..x16_chunks {
            if visits > 1 && chunk == mid_chunk {
                body.extend([
                    "and.pred %p_multiplies, %p_has_next, %p_mma;".into(),
                    "@!%p_multiplies bra L_S128_DV_MID_DONE;".into(),
                ]);
                emit_spin(&mut body, &format!("%r_smem32 + {q_bars_off}"), "%r_q_par", "L_S128_DV_WQN");
                emit_tcgen05_gemm_issue_bar(
                    &mut body, spec.dtype, (spec.block_q, spec.block_kv, head_cols),
                    (false, false), (d_swizzle, d_swizzle),
                    &[(("%r_q_addr", 0), ("%r_smem32", k_off))], ("%r_s_tmem_nxt", 0), "%p_acc_zero", "%r_s_bar_nxt",
                );
                body.extend([
                    "L_S128_DV_MID_DONE:".into(),
                    "bar.warp.sync 0xffffffff;".into(),
                    "@%p_has_next xor.b32 %r_q_par, %r_q_par, 1;".into(),
                ]);
            }
            let col_base = chunk * 16;
            let cur_off = (chunk % 2) * 16;
            cute::emit_tcgen05_wait_ld(&mut body);
            if chunk + 1 < x16_chunks {
                emit_tmem_ld_issue_at(&mut body, "%r_s_row", (chunk + 1) * 16, 16, ("%f_s", ((chunk + 1) % 2) * 16));
            }
            if s128_dv_unmasked {
                body.push(format!("@!%p_vm bra L_S128_DV_MASK_{chunk};"));
                emit_s128_dv_chunk_alu(&mut body, col_base, cur_off, false);
                body.extend([
                    format!("bra L_S128_DV_STOR_{chunk};"),
                    format!("L_S128_DV_MASK_{chunk}:"),
                ]);
                emit_s128_dv_chunk_alu(&mut body, col_base, cur_off, true);
                body.push(format!("L_S128_DV_STOR_{chunk}:"));
            } else {
                emit_s128_dv_chunk_alu(&mut body, col_base, cur_off, true);
            }
            for half in 0..2u32 {
                let c_off = half * 8;
                emit_store_8_elems_swizzled_at(
                    &mut body, spec.dtype, (true, p_swizzle), spec.block_q, spec.block_kv,
                    "%r_p_addr", "%r_local_q", col_base + c_off, "%f_p", c_off, Some("%p_active_q"),
                );
            }
        }
        body.extend([
            "fence.proxy.async.shared::cta;".into(),
            "tcgen05.fence::before_thread_sync;".into(),
            "bar.sync 0;".into(),
            "tcgen05.fence::after_thread_sync;".into(),
            "@!%p_mma bra L_S128_DV_ISSUE_DONE;".into(),
        ]);
        emit_spin(&mut body, &format!("%r_smem32 + {do_bars_off}"), "%r_do_par", "L_S128_DV_WDO");
        emit_tcgen05_gemm_issue(
            &mut body, spec.dtype, spec.block_kv, value_cols, spec.block_q,
            true, true, p_swizzle, v_swizzle,
            &[(("%r_p_addr", 0), ("%r_do_addr", 0))], ("%r_tmem_dk", dv_tmem_off), "%p_acc_kv", dv_bar_off,
        );
        body.extend([
            "L_S128_DV_ISSUE_DONE:".into(),
            "bar.warp.sync 0xffffffff;".into(),
            "xor.b32 %r_do_par, %r_do_par, 1;".into(),
            "setp.eq.u32 %p_acc_kv, %r_tid, %r_tid;".into(),
        ]);
        emit_mbarrier_wait_phase(&mut body, dv_bar_off, "%r_iter_phase", true, "S128_DV_DV");
        if visits > 1 {
            body.push("@!%p_has_next bra L_S128_DV_CHUNK_END;".into());
            load_single(&mut body, "%r_next_kidx", "%r_do_addr", do_bars_off, SingleTile::Do, "DV_DON");
            body.extend([
                "mov.b32 %r_vm_t, %r_s_tmem;".into(),
                "mov.b32 %r_s_tmem, %r_s_tmem_nxt;".into(),
                "mov.b32 %r_s_tmem_nxt, %r_vm_t;".into(),
                "mov.u32 %r_vm_t, %r_s_bar;".into(),
                "mov.u32 %r_s_bar, %r_s_bar_nxt;".into(),
                "mov.u32 %r_s_bar_nxt, %r_vm_t;".into(),
                "mov.u32 %r_vm_t, %r_s_par;".into(),
                "mov.u32 %r_s_par, %r_s_par_nxt;".into(),
                "mov.u32 %r_s_par_nxt, %r_vm_t;".into(),
                "mov.u32 %r_kidx, %r_next_kidx;".into(),
                "bra L_S128_DV_LOOP;".into(),
            ]);
        }
        body.push("L_S128_DV_CHUNK_END:".into());
        if skip_bits {
            body.extend([
                "bar.sync 0;".into(),
                "L_S128_DV_QCHUNK_NEXT:".into(),
                format!("add.u32 %r_qchunk, %r_qchunk, {BWD_Q_CHUNK};"),
                "bra L_S128_DV_QCHUNK;".into(),
            ]);
        }
    } else {
    let loop_exit = if skip_bits { "L_CHUNK_DRAIN" } else { "L_BWD_DRAIN" };
    let in_flight_pred = if skip_bits { "%p_in_flight" } else { "%p_acc_kv" };
    if skip_bits {
        body.extend([
            "mov.u32 %r_q_tiles_tot, %r_q_tiles;".into(),
            "mov.u32 %r_load_stage, 0;".into(),
            "mov.u32 %r_stage, 0;".into(),
            "mov.u32 %r_par, 0;".into(),
            "mov.u32 %r_iter_phase, 0;".into(),
            "mov.u32 %r_qchunk, 0;".into(),
            "@!%p_mma bra L_KEYS_HERE;".into(),
        ]);
        emit_spin(&mut body, &format!("%r_smem32 + {kv_bar_off}"), "0", "L_WAIT_KV");
        body.extend([
            "L_KEYS_HERE:".into(),
            "L_QCHUNK:".into(),
            "setp.ge.u32 %p_q_end, %r_qchunk, %r_q_tiles_tot;".into(),
            "@%p_q_end bra L_BWD_DRAIN;".into(),
        ]);
        emit_scan_active_q_chunk(&mut body, spec, skip_smem, "BK");
        body.extend([
            "setp.eq.u32 %p_q_end, %r_n_active, 0;".into(),
            "@%p_q_end bra L_QCHUNK_NEXT;".into(),
            "mov.u32 %r_q_tiles, %r_n_active;".into(),
            format!("mul.lo.u32 %r_tiles, %r_q_tiles, {};", spec.bwd_gqa_group()),
            "mov.u32 %r_load_tile, 0;".into(),
            "mov.u32 %r_kidx, 0;".into(),
            "setp.lt.u32 %p_in_flight, %r_tid, 0;".into(),
        ]);
        for stage in 0..spec.stages {
            load_tile(&mut body, &format!("L_PREFILLED_{stage}"));
        }
        delta_halves(&mut body, "FIRST");
        multiply_scores(&mut body, "FIRST");
    } else if asym_q_ring {
        body.extend([
            format!("add.u32 %r_do_addr, %r_smem32, {do_off};"),
            "mov.u32 %r_kidx, 0;".into(),
            "mov.u32 %r_load_tile, 0;".into(),
            "mov.u32 %r_load_stage, 0;".into(),
        ]);
        load_q_asym(&mut body, "L_PRE_Q0");
        load_do_asym(&mut body, "%r_kidx", "L_PRE_DO0");
        load_q_asym(&mut body, "L_PRE_Q1");
        body.extend([
            "mov.u32 %r_stage, 0;".into(),
            "mov.u32 %r_par, 0;".into(),
            "mov.u32 %r_iter_phase, 0;".into(),
            "mov.u32 %r_do_par, 1;".into(),
            "@!%p_mma bra L_KEYS_HERE;".into(),
        ]);
        emit_spin(&mut body, &format!("%r_smem32 + {kv_bar_off}"), "0", "L_WAIT_KV");
        body.push("L_KEYS_HERE:".into());
        issue_s_only(&mut body, "FIRST");
        issue_dp_asym(&mut body, "FIRST", "0");
    } else {
        body.extend([
            "mov.u32 %r_load_tile, 0;".into(),
            "mov.u32 %r_load_stage, 0;".into(),
        ]);
        for stage in 0..spec.stages {
            load_tile(&mut body, &format!("L_PREFILLED_{stage}"));
        }
        body.extend([
            "mov.u32 %r_kidx, 0;".into(),
            "mov.u32 %r_stage, 0;".into(),
            "mov.u32 %r_par, 0;".into(),
            "mov.u32 %r_iter_phase, 0;".into(),
            "@!%p_mma bra L_KEYS_HERE;".into(),
        ]);
        emit_spin(&mut body, &format!("%r_smem32 + {kv_bar_off}"), "0", "L_WAIT_KV");
        body.push("L_KEYS_HERE:".into());
        delta_halves(&mut body, "FIRST");
        multiply_scores(&mut body, "FIRST");
    }
    body.extend([
        "L_Q_LOOP:".into(),
        "setp.ge.u32 %p_q_end, %r_kidx, %r_tiles;".into(),
        format!("@%p_q_end bra {loop_exit};"),
    ]);
    ring.emit_stage_address(&mut body);
    body.push("mov.u32 %r_q_addr, %r_sbase;".into());
    if !asym_q_ring {
        body.push(format!("add.u32 %r_do_addr, %r_sbase, {q_slot};"));
    }
    let repeats = spec.most_tiles() > 1;
    if repeats {
        // `dV` and `dK` of the tile before have read its stage, `P` and `dS`, which this one rewrites; a backward of the
        // queries alone has only `dQ`, which the tile before waited for, and refills the stage once `dP` has read it.
        body.push(format!("@!{in_flight_pred} bra L_FIRST_TILE;"));
        if asym_q_ring {
            // `dV` of the tile before was already waited on before launching this tile's `dO`; wait `dK` now to
            // free the opposite `Q` slot and immediately prefetch `Q_{t+1}` behind Step 2 + `dV` + Step 4.
            emit_mbarrier_wait_phase(&mut body, dk_bar_off, "%r_iter_phase", true, "DK");
            if ring.refills {
                load_q_asym(&mut body, "L_REFILLED");
            }
        } else if keys_too {
            wait_key_grads(&mut body, true, "");
            if ring.refills {
                load_tile(&mut body, "L_REFILLED");
            }
        } else {
            body.push("xor.b32 %r_iter_phase, %r_iter_phase, 1;".into());
        }
        body.push("L_FIRST_TILE:".into());
    }
    let _qrow_main = emit_bwd_tile_qrow(&mut body, spec, active_q_off, true, "L_SKIP_LSE_DROW");
    emit_d_row_load(&mut body, spec, "%f_drow");
    surface::emit_lse_tail_load(&mut body, spec, "0");
    body.extend([
        "L_SKIP_LSE_DROW:".into(),
    ]);
    emit_gradient_row(&mut body, spec, "0", "%r_q_tok", "BWD");
    surface::emit_row_terms(&mut body, spec, "0");
    surface::emit_span_bits(&mut body, spec, "0", "%r_kv_base", None);
    emit_build_tile_vis_mask(&mut body, spec, skip_smem, "BWD");

    // When `dO` arrives in fp32 (`halves`), convert `stage[t].do` in-place into `(dhi, dlo)` while `S = Q @ K^T`
    // is still running in Tensor Cores — before Step 2 populates `%f_p0..63`, cutting 64 live regs on `D=256`.
    if halves && !spec.surface.delta {
        convert_halves(&mut body, "BW", (false, false));
    }
    emit_mbarrier_wait_phase(&mut body, s_bar_off, "%r_iter_phase", false, "S");
    body.push("tcgen05.fence::after_thread_sync;".into());
    emit_normalize_lse(&mut body, "%f_lse", "%p_m2");
    // Step 2: compute P (and P_scaled = P * dcap * scale_ln when needed); in `fast_p`, batch `tcgen05.ld.x16`
    // loads (64 cols in 1 wait for bkv=64, 32 cols in 1 wait for bkv=128), fuse `S*scale - lse` into 1 `fma.rn`,
    // and skip storing `P_scaled` to `smem_ds` (either kept in `%f_p0..63` for bkv=64 or read from read-only `smem_p` in Step 4).
    if fast_p {
        let ex2 = if spec.surface.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };
        let fast_p_store_pred = if keep_p_regs { p_rows } else { "%p_active_q" };
        let p_chunks = spec.block_kv / step_cols;
        body.push("neg.f32 %f_neg_lse, %f_lse;".into());
        let fast_p_unmasked = fast_vis && !spec.surface.spans.is_some_and(|s| s.bits);
        if fast_p_unmasked {
            emit_bwd_warp_all_vis(&mut body);
        }
        let emit_fast_p_alu = |body: &mut Vec<String>, col_base: u32, masked: bool| {
            for g8 in 0..(step_cols / 8) {
                let base8 = g8 * 8;
                emit_fast_probs_8(body, col_base + base8, base8, base8, masked, ex2);
            }
        };
        emit_tmem_ld_issue_at(&mut body, "%r_tmem_scr_row", 0, step_cols, ("%f_s", 0));
        body.push(format!("add.u32 %r_p_addr, %r_smem32, {p_off};"));
        for chunk in 0..p_chunks {
            let col_base = chunk * step_cols;
            cute::emit_tcgen05_wait_ld(&mut body);
            if fast_p_unmasked {
                body.push(format!("@!%p_vm bra L_FP_MASK_{chunk};"));
                emit_fast_p_alu(&mut body, col_base, false);
                body.extend([format!("bra L_FP_STOR_{chunk};"), format!("L_FP_MASK_{chunk}:")]);
                emit_fast_p_alu(&mut body, col_base, true);
                body.push(format!("L_FP_STOR_{chunk}:"));
            } else {
                emit_fast_p_alu(&mut body, col_base, true);
            }
            // `%f_s` is dead once `%f_p` is computed; issue next chunk's TMEM `S` load behind SMEM `P` stores.
            if chunk + 1 < p_chunks {
                emit_tmem_ld_issue_at(&mut body, "%r_tmem_scr_row", (chunk + 1) * step_cols, step_cols, ("%f_s", 0));
            }
            for sub in 0..(step_cols / 8) {
                emit_store_8_elems_swizzled_at(
                    &mut body,
                    spec.dtype,
                    (true, p_swizzle),
                    spec.block_q,
                    spec.block_kv,
                    "%r_p_addr",
                    "%r_local_q",
                    col_base + sub * 8,
                    "%f_p",
                    sub * 8,
                    Some(fast_p_store_pred),
                );
            }
        }
    } else {
    if keys_too || bias_grads {
        body.push(format!("add.u32 %r_p_addr, %r_smem32, {p_off};"));
    }
    if own_p {
        body.push(format!("add.u32 %r_own_addr, %r_smem32, {own_off};"));
    }
    if !spec.surface.delta {
        body.push(format!("add.u32 %r_ds_addr, %r_smem32, {ds_off};"));
    }
    for chunk in 0..s_col_chunks {
        let col_base = chunk * 8;
        emit_tmem_ld_issue_at(&mut body, "%r_tmem_scr_row", col_base, 8, ("%f_s", 0));
        cute::emit_tcgen05_wait_ld(&mut body);
        if spec.surface.delta && chunk > 0 {
            cute::emit_tcgen05_wait_st(&mut body);
        }
        let ex2 = if spec.surface.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };
        for c in 0..8u32 {
            let col = col_base + c;
            if needs_kv_tok {
                body.push(format!("add.u32 %r_kv_tok, %r_kv_base, {col};"));
            }
            emit_blackwell_bwd_score_to_prob(&mut body, spec, col, &format!("%f_s{c}"), &format!("%f_p{c}"), false, true, ex2);
            if spec.softcap {
                body.push(format!("mul.f32 %f_s{c}, %f_p{c}, %f_dcap;"));
                body.push(format!("mul.f32 %f_s{c}, %f_s{c}, %f_scale_ln;"));
            } else {
                body.push(format!("mul.f32 %f_s{c}, %f_p{c}, %f_scale_ln;"));
            }
            body.push(format!("selp.f32 %f_s{c}, %f_s{c}, 0f00000000, %p_mask;"));
            // The bias's gradient takes the visible keys' probabilities; `dV`, what the dropout keeps of every key's that
            // stands, where this CTA makes it. `P`'s tile holds the former where no `dV` is made here.
            if bias_grads {
                body.push(format!("selp.f32 %f_pu{c}, %f_p{c}, 0f00000000, %p_mask;"));
            }
            if dropout && keys_too {
                surface::emit_drop(&mut body, spec, "0", "%r_kv_tok");
                body.push(format!("mul.f32 %f_p{c}, %f_p{c}, %f_drop;"));
            }
            if bias_grads && split {
                body.push(format!("@!%p_values mov.f32 %f_p{c}, %f_pu{c};"));
            } else if bias_grads && !keys_too {
                body.push(format!("mov.f32 %f_p{c}, %f_pu{c};"));
            }
        }
        if keys_too || bias_grads {
            emit_store_8_elems_swizzled(
                &mut body,
                spec.dtype,
                (true, p_swizzle),
                spec.block_q,
                spec.block_kv,
                "%r_p_addr",
                "%r_local_q",
                col_base,
                "%f_p",
                Some(p_rows),
            );
        }
        if own_p {
            emit_store_8_elems_swizzled(
                &mut body,
                spec.dtype,
                (true, p_swizzle),
                spec.block_q,
                spec.block_kv,
                "%r_own_addr",
                "%r_local_q",
                col_base,
                "%f_pu",
                Some("%p_active_q"),
            );
        }
        if spec.surface.delta {
            // A delta call keeps `P` itself over its scores, exact, which its sum of `P z dP` takes: a store holds its
            // registers until `tcgen05.wait::st`, which the next chunk's probabilities wait for.
            emit_tmem_st_at(&mut body, "%r_tmem_scr_row", col_base, 8, "%f_p");
            continue;
        }
        emit_store_8_elems_swizzled(
            &mut body,
            spec.dtype,
            (true, p_swizzle),
            spec.block_q,
            spec.block_kv,
            "%r_ds_addr",
            "%r_local_q",
            col_base,
            "%f_s",
            Some(ds_rows),
        );
    }
    }
    if spec.surface.delta {
        cute::emit_tcgen05_wait_st(&mut body);
    }
    body.extend([
        "fence.proxy.async.shared::cta;".into(),
        "tcgen05.fence::before_thread_sync;".into(),
        "bar.sync 0;".into(),
        "tcgen05.fence::after_thread_sync;".into(),
    ]);
    // `dV += P^T @ dO`, of an fp32 gradient's halves where it arrives in fp32, the second's first.
    let values_bases: &[SmemPair<'_>] = if halves {
        &[(("%r_smem32", p_off), (LO_HALF, 0)), (("%r_smem32", p_off), ("%r_dhi_addr", 0))]
    } else {
        &[(("%r_smem32", p_off), ("%r_do_addr", 0))]
    };
    let accumulate_values = |body: &mut Vec<String>| {
        emit_tcgen05_gemm_issue(
            body,
            spec.dtype,
            spec.block_kv,
            value_cols,
            spec.block_q,
            true,
            true,
            p_swizzle,
            v_swizzle,
            values_bases,
            ("%r_tmem_dk", dv_tmem_off),
            "%p_acc_kv",
            dv_bar_off,
        );
    };
    // Issue `dP` first, then overlap `dV += P^T @ dO` (disjoint TMEM `dv_tmem_off`, read-only `P`/`dO`) behind `dP`
    // so Tensor Cores execute `dV` while threads run Step 4 (`dS = P_scaled * (dP - D_row)`).
    let adds_dq = walk_adds_dq(spec);
    let values_overlapped = keys_too && !split;
    if split {
        body.push("@%p_values bra L_VALUES_STEP;".into());
    }

    // Step 3: dP = dO @ V^T -> TMEM scratch [0..block_kv), unless already issued behind `S` (`separate_dp`).
    if !separate_dp {
        emit_dp_product(&mut body, spec, tc_dp_family, (grad_addr, "%r_smem32"), "%r_tmem_dk", (0, spec.block_kv));
    }
    if values_overlapped {
        accumulate_values(&mut body);
    }
    emit_mbarrier_wait_phase(&mut body, dp_bar_off, "%r_iter_phase", false, "DP");
    body.push("tcgen05.fence::after_thread_sync;".into());
    if !keys_too && ring.refills {
        // The scores and `dP` were the last to read this tile's queries and output gradient (including in-place halves).
        load_tile(&mut body, "L_REFILLED");
    }
    // Step 4: dS = P_scaled * (dP - D_row) -> overwrite smem_ds (swizzled); the bias's gradient takes the logits'
    // gradients `P (dP - D_row)`, of `P` itself, into `%f_pu`. Each chunk's go to memory once its `dS` is stored; the
    // last chunk's once the barrier that hands tensor memory back has passed and the products that follow are issued.
    let bias_grads = spec.surface.bias_grads;
    // A separable bias's rows' sums, where this walk makes `dQ` (`walk_adds_dq`).
    let rows = surface::bias_sums_rows(spec) && adds_dq;
    if rows {
        body.push("mov.f32 %f_grow0, 0f00000000;".into());
    }
    if spec.surface.delta {
        body.push("mov.f32 %f_dsum0, 0f00000000;".into());
    }
    let add_bias_grads = |body: &mut Vec<String>, col_base: u32| {
        body.push(format!("add.u32 %r_kv_tok, %r_kv_base, {col_base};"));
        let place = (col_base == 0, col_base + 8 >= spec.block_kv);
        surface::emit_bias_grad_points(body, spec, "0", "%r_kv_tok", "%f_pu", place);
        if surface::bias_sums_columns(spec) {
            // A deterministic call keeps the chunk's sums until its warps add them in order (`emit_ordered_columns`).
            let keep = spec.surface.deterministic.then(|| format!("%f_gcol{}", col_base / 8));
            surface::emit_bias_grad_columns(body, "%r_kv_tok", "%f_pu", keep.as_deref());
        }
    };
    let orders_band = spec.surface.orders_band_grads();
    if orders_band {
        body.extend([
            "shl.b32 %r_bd_at, %r_local_q, 2;".into(),
            "add.u32 %r_bd_at, %r_bd_at, %r_smem32;".into(),
            format!("@%p_active_q st.shared.u32 [%r_bd_at + {band_orig_off}], %r_bias_o0;"),
        ]);
    }
    if fast_p {
        // A spill-free step can keep P in registers. Otherwise issue TMEM `dP` before SMEM `P`
        // loads/unpacks so `tcgen05.ld` latency overlaps SMEM reads with zero extra registers.
        let gradient_chunk = |body: &mut Vec<String>, col_base: u32, measure: bool| {
            emit_tmem_ld_issue_at(body, "%r_tmem_scr_row", dp_tmem_off + col_base, step_cols, ("%f_s", 0));
            if !keep_p_regs {
                for sub in 0..(step_cols / 8) {
                    emit_load_8_elems_swizzled_at(
                        body, spec.dtype, (true, p_swizzle), spec.block_q, spec.block_kv,
                        "%r_p_addr", "%r_local_q", col_base + sub * 8, "%f_p", sub * 8, Some("%p_active_q"),
                    );
                }
            }
            cute::emit_tcgen05_wait_ld(body);
            // Batch 8-wide centering, probability multiply, scale, and zero-P guard for FMA ILP on 4-warp CTAs.
            for g8 in 0..(step_cols / 8) {
                let base8 = g8 * 8;
                for i in 0..8u32 {
                    let c = base8 + i;
                    let dp = format!("%f_s{c}");
                    emit_centered(body, spec, "0", col_base + c, (&dp, &dp, "%f_drow"));
                }
                for i in 0..8u32 {
                    let c = base8 + i;
                    body.push(format!("mul.f32 %f_s{c}, %f_s{c}, %f_p{c};"));
                }
                for i in 0..8u32 {
                    let c = base8 + i;
                    body.push(format!("mul.f32 %f_s{c}, %f_s{c}, %f_scale_ln;"));
                }
                for i in 0..8u32 {
                    let c = base8 + i;
                    body.extend([
                        format!("setp.eq.f32 %p_m2, %f_p{c}, 0f00000000;"),
                        format!("selp.f32 %f_s{c}, 0f00000000, %f_s{c}, %p_m2;"),
                    ]);
                    if measure {
                        body.extend([
                            format!("abs.f32 %f_ds_tmp, %f_s{c};"),
                            "max.f32 %f_ds_max, %f_ds_max, %f_ds_tmp;".into(),
                        ]);
                    }
                }
            }
        };
        let grow = |body: &mut Vec<String>| {
            body.push("selp.f32 %f_ds_max, %f_ds_max, 0f00000000, %p_load_q;".into());
            body.push(format!("add.u32 %r_ds_w, %r_smem32, {slots_off};"));
            emit_f16_ds_reduce_and_grow(
                body, "%r_warp", threads_per_block / 32, "%r_ds_w",
                |b, _| b.push("bar.sync 0;".into()),
                "BW_FP",
                |b| {
                    if keys_too {
                        b.push("add.u32 %r_tmem_dk_row, %r_tmem_row, %r_tmem_dk;".into());
                        emit_tmem_rescale_f16_ds(b, "%r_tmem_dk_row", head_cols, "%p_acc_kv", "BW_FP");
                    }
                },
            );
        };
        if !keep_p_regs {
            body.push(format!("add.u32 %r_p_addr, %r_smem32, {p_off};"));
        }
        body.push(format!("add.u32 %r_ds_addr, %r_smem32, {ds_off};"));
        if f16_ds && !keep_p_regs {
            body.push("mov.f32 %f_ds_max, 0f00000000;".into());
            for chunk in 0..(spec.block_kv / step_cols) {
                gradient_chunk(&mut body, chunk * step_cols, true);
            }
            grow(&mut body);
        }
        for chunk in 0..(spec.block_kv / step_cols) {
            let col_base = chunk * step_cols;
            if f16_ds && keep_p_regs {
                body.push("mov.f32 %f_ds_max, 0f00000000;".into());
            }
            gradient_chunk(&mut body, col_base, f16_ds && keep_p_regs);
            if f16_ds && keep_p_regs {
                grow(&mut body);
            }
            if f16_ds {
                emit_f16_ds_scale_bank(&mut body, "%f_s", step_cols, "%f_ds_inv", &format!("BW_FP_{chunk}"));
            }
            for sub in 0..(step_cols / 8) {
                emit_store_8_elems_swizzled_at(
                    &mut body,
                    spec.dtype,
                    (true, p_swizzle),
                    spec.block_q,
                    spec.block_kv,
                    "%r_ds_addr",
                    "%r_local_q",
                    col_base + sub * 8,
                    "%f_s",
                    sub * 8,
                    Some("%p_active_q"),
                );
            }
        }
    } else {
    let load_smem_8 = |body: &mut Vec<String>, src: &str, col_base: u32, dst: &str| {
        emit_load_8_elems_swizzled(
            body, spec.dtype, (true, p_swizzle), spec.block_q, spec.block_kv, src, "%r_local_q", col_base, dst,
            Some("%p_active_q"),
        );
    };
    let prepare_dp_elem = |body: &mut Vec<String>, col_base: u32, c: u32| {
        body.push(format!("setp.eq.f32 %p_m2, %f_p{c}, 0f00000000;"));
        if dropout {
            body.push(format!("add.u32 %r_kv_tok, %r_kv_base, {};", col_base + c));
            surface::emit_drop(body, spec, "0", "%r_kv_tok");
            body.push(format!("mul.rn.f32 %f_s{c}, %f_s{c}, %f_drop;"));
        }
    };
    if f16_ds {
        // Pre-scan exact FP32 `dS` magnitude before overwriting `%r_ds_addr` (`P_scaled`) with FP16 `dS`.
        body.push("mov.f32 %f_ds_max, 0f00000000;".into());
        for chunk in 0..s_col_chunks {
            let col_base = chunk * 8;
            emit_tmem_ld_issue_at(&mut body, "%r_tmem_scr_row", dp_tmem_off + col_base, 8, ("%f_s", 0));
            load_smem_8(&mut body, "%r_ds_addr", col_base, "%f_p");
            cute::emit_tcgen05_wait_ld(&mut body);
            for c in 0..8u32 {
                prepare_dp_elem(&mut body, col_base, c);
                let dp = format!("%f_s{c}");
                emit_centered(&mut body, spec, "0", col_base + c, (&dp, &dp, "%f_drow"));
                body.extend([
                    format!("mul.f32 %f_s{c}, %f_p{c}, %f_s{c};"),
                    format!("selp.f32 %f_s{c}, 0f00000000, %f_s{c}, %p_m2;"),
                    format!("abs.f32 %f_ds_tmp, %f_s{c};"),
                    "max.f32 %f_ds_max, %f_ds_max, %f_ds_tmp;".into(),
                ]);
            }
        }
        body.push("selp.f32 %f_ds_max, %f_ds_max, 0f00000000, %p_load_q;".into());
        body.push(format!("add.u32 %r_ds_w, %r_smem32, {slots_off};"));
        emit_f16_ds_reduce_and_grow(
            &mut body,
            "%r_warp",
            threads_per_block / 32,
            "%r_ds_w",
            |b, _| b.push("bar.sync 0;".into()),
            "BW_SL",
            |b| {
                if keys_too {
                    b.push("add.u32 %r_tmem_dk_row, %r_tmem_row, %r_tmem_dk;".into());
                    emit_tmem_rescale_f16_ds(b, "%r_tmem_dk_row", head_cols, "%p_acc_kv", "BW_SL");
                }
            },
        );
    }
    for chunk in 0..s_col_chunks {
        let col_base = chunk * 8;
        emit_tmem_ld_issue_at(&mut body, "%r_tmem_scr_row", dp_tmem_off + col_base, 8, ("%f_s", 0));
        if spec.surface.delta {
            emit_tmem_ld_issue_at(&mut body, "%r_tmem_scr_row", col_base, 8, ("%f_p", 0));
        } else {
            load_smem_8(&mut body, "%r_ds_addr", col_base, "%f_p");
        }
        if bias_grads {
            load_smem_8(&mut body, if own_p { "%r_own_addr" } else { "%r_p_addr" }, col_base, "%f_pu");
        }
        cute::emit_tcgen05_wait_ld(&mut body);
        for c in 0..8u32 {
            // `dP` of what the dropout keeps, rounded on its own (`.rn`, which no fused add takes in): the very `z dP` a delta
            // sums into `D` and a backward subtracts it from.
            prepare_dp_elem(&mut body, col_base, c);
            // A delta call sums `P z dP` of the row, with the very `z dP` its backward subtracts `D` from.
            if spec.surface.delta {
                body.push(format!("fma.rn.f32 %f_dsum0, %f_p{c}, %f_s{c}, %f_dsum0;"));
                continue;
            }
            let dp = format!("%f_s{c}");
            emit_centered(&mut body, spec, "0", col_base + c, (&dp, &dp, "%f_drow"));
            if bias_grads {
                // A hidden key's probability is none here; a row the CTA lacks takes no gradient.
                let g = format!("%f_pu{c}");
                body.extend([
                    format!("mul.f32 {g}, {g}, %f_s{c};"),
                    format!("selp.f32 {g}, {g}, 0f00000000, %p_active_q;"),
                ]);
                if rows {
                    body.push(format!("add.f32 %f_grow0, %f_grow0, {g};"));
                }
            }
            body.push(format!("mul.f32 %f_s{c}, %f_p{c}, %f_s{c};"));
            body.push(format!("selp.f32 %f_s{c}, 0f00000000, %f_s{c}, %p_m2;"));
        }
        if !spec.surface.delta {
            if f16_ds {
                emit_f16_ds_scale_bank(&mut body, "%f_s", 8, "%f_ds_inv", &format!("BW_SL_{chunk}"));
            }
            emit_store_8_elems_swizzled(
                &mut body,
                spec.dtype,
                (true, p_swizzle),
                spec.block_q,
                spec.block_kv,
                "%r_ds_addr",
                "%r_local_q",
                col_base,
                "%f_s",
                Some("%p_active_q"),
            );
            if orders_band {
                let bkv = spec.block_kv;
                body.extend([
                    format!("mad.lo.u32 %r_bd_at, %r_local_q, {bkv}, {col_base};"),
                    "shl.b32 %r_bd_at, %r_bd_at, 2;".into(),
                    "add.u32 %r_bd_at, %r_bd_at, %r_smem32;".into(),
                    format!("@%p_active_q st.shared.v4.f32 [%r_bd_at + {band_off}], {{%f_pu0, %f_pu1, %f_pu2, %f_pu3}};"),
                    format!("@%p_active_q st.shared.v4.f32 [%r_bd_at + {}], {{%f_pu4, %f_pu5, %f_pu6, %f_pu7}};", band_off + 16),
                ]);
            }
        }
        if bias_grads && chunk + 1 < s_col_chunks {
            add_bias_grads(&mut body, col_base);
        }
    }
    }
    body.extend([
        "fence.proxy.async.shared::cta;".into(),
        "tcgen05.fence::before_thread_sync;".into(),
        "bar.sync 0;".into(),
        "tcgen05.fence::after_thread_sync;".into(),
    ]);

    // A delta call adds the row's part of `D` into it (`ptr_dq`) and leaves the products of gradients out.
    if spec.surface.delta {
        emit_turn_wait(&mut body, spec, "BD");
        surface::emit_stats_row_offset(&mut body, ("%r_bid_bh", "%r_q_tok"), "%rd_tmp");
        body.extend([
            "add.u64 %rd_ptr, %rd_dq_base, %rd_off;".into(),
            "@%p_load_q red.global.add.f32 [%rd_ptr], %f_dsum0;".into(),
            // A tile has been walked: the next one toggles the phases of the products it waits for.
            "setp.eq.u32 %p_acc_kv, %r_tid, %r_tid;".into(),
            "setp.eq.u32 %p_in_flight, %r_tid, %r_tid;".into(),
        ]);
        emit_turn_end(&mut body, spec, "BD");
    } else {
        // Steps 5–7 write disjoint TMEM slices (`tmem_scr`, `tmem_dv`, `tmem_dk`) from read-only SMEM
        // (`dS`, `K`, `P`, `dO`, `Q`) and commit to dedicated mbarriers (`dq_bar`, `dv_bar`, `dk_bar`)
        // so that `dQ`, issued first, is added to memory while `tcgen05` still runs `dV` and `dK`; a walk of two passes
        // leaves `dQ` to the other.
        if adds_dq {
            emit_tcgen05_dq_smem_issue(
                &mut body,
                spec,
                (p_swizzle, d_swizzle),
                (("%r_smem32", ds_off), ("%r_smem32", k_off)),
                ("%r_tmem_dk", scratch_tmem_off),
                "%p_acc_zero",
                dq_bar_off,
            );
        }
        if keys_too {
            if !split && !values_overlapped {
                accumulate_values(&mut body);
            }
            emit_tcgen05_gemm_issue(
                &mut body,
                spec.dtype,
                spec.block_kv,
                head_cols,
                spec.block_q,
                true,
                true,
                p_swizzle,
                d_swizzle,
                &[(("%r_smem32", ds_off), ("%r_q_addr", 0))],
                ("%r_tmem_dk", 0),
                "%p_acc_kv",
                dk_bar_off,
            );
        }
        body.push("setp.eq.u32 %p_acc_kv, %r_tid, %r_tid;".into());
        body.push("setp.eq.u32 %p_in_flight, %r_tid, %r_tid;".into());
        if bias_grads {
            add_bias_grads(&mut body, (s_col_chunks - 1) * 8);
        }
        if asym_q_ring {
            // Wait `dV_t` (issued before Step 4, so already done) and launch `dO_{t+1}` TMA BEFORE draining `dQ_t`,
            // overlapping `dO_{t+1}` TMA with `dQ_t`'s TMEM drain and HBM atomics without stalling `Q` prefetch.
            body.extend([
                "add.u32 %r_next_kidx, %r_kidx, 1;".into(),
                "setp.lt.u32 %p_has_next, %r_next_kidx, %r_tiles;".into(),
                "@!%p_has_next bra L_SKIP_DO_NEXT;".into(),
            ]);
            emit_mbarrier_wait_phase(&mut body, dv_bar_off, "%r_iter_phase", false, "DV_ASYM");
            body.push("fence.proxy.async.shared::cta;".into());
            load_do_asym(&mut body, "%r_next_kidx", "L_DO_NEXT_ISSUED");
            body.push("L_SKIP_DO_NEXT:".into());
        }
        if adds_dq {
            // A separable bias's query term, as `dQ` adds.
            if rows {
                surface::emit_bias_grad_row(&mut body, "0", "%r_q_tok", "%f_grow0", "%p_load_q");
            }
            emit_mbarrier_wait_phase(&mut body, dq_bar_off, "%r_iter_phase", false, "DQ");
            body.push("tcgen05.fence::after_thread_sync;".into());
            let query_rope = spec.surface.rope_pullback.filter(|back| back.query).map(|back| back.rope);
            let dq_drained = emit_blackwell_tmem_grad_out(
                &mut body,
                spec,
                Side::Query,
                ("%r_tmem_scr_row", "%rd_ptr", "%rd_dq_base"),
                ("%r_q_tok", "%r_seq_q"),
                ("%r_bid_bh", "%r_q_head"),
                spec.head_dim,
                "DQ",
                drain_step,
                drain_banks,
                None,
                "%p_load_q",
                "red.global.add.v4.f32",
                f16_ds,
                query_rope,
            );
            let mut tmem_bar = Vec::new();
            emit_tmem_barrier(&mut tmem_bar, 1);
            body.splice(dq_drained..dq_drained, tmem_bar);
        }
        // The tile's columns, in the order of the warps, through the header's words past the spans' reach.
        emit_ordered_row_columns(&mut body, spec, skip_smem.columns_off, threads_per_block / 32);
        emit_ordered_band_step(&mut body, spec, (band_off, band_orig_off), threads_per_block, "BW");
    }
    if split {
        body.extend(["bra L_STEP_DONE;".into(), "L_VALUES_STEP:".into()]);
        accumulate_values(&mut body);
        body.extend([
            "setp.eq.u32 %p_acc_kv, %r_tid, %r_tid;".into(),
            "setp.eq.u32 %p_in_flight, %r_tid, %r_tid;".into(),
            "L_STEP_DONE:".into(),
        ]);
    }
    ring.emit_next_step(&mut body);
    if repeats {
        if asym_q_ring {
            issue_s_only(&mut body, "NEXT");
            issue_dp_asym(&mut body, "NEXT", "%r_do_par");
            body.push("@%p_has_next xor.b32 %r_do_par, %r_do_par, 1;".into());
        } else {
            delta_halves(&mut body, "NEXT");
            multiply_scores(&mut body, "NEXT");
        }
    }
    body.push("bra L_Q_LOOP;".into());
    if skip_bits {
        body.push("L_CHUNK_DRAIN:".into());
        if keys_too && !spec.surface.delta {
            wait_key_grads(&mut body, true, "CHUNK_");
        } else {
            body.push("xor.b32 %r_iter_phase, %r_iter_phase, 1;".into());
        }
        body.extend([
            "bar.sync 0;".into(),
            "L_QCHUNK_NEXT:".into(),
            format!("add.u32 %r_qchunk, %r_qchunk, {BWD_Q_CHUNK};"),
            "bra L_QCHUNK;".into(),
            "L_BWD_DRAIN:".into(),
        ]);
    } else {
        body.extend([
            "L_BWD_DRAIN:".into(),
            "@!%p_acc_kv bra L_NO_TILE;".into(),
        ]);
        if keys_too {
            wait_key_grads(&mut body, false, "LAST_");
        }
    }
    }
    // Without a query tile nothing else waited for the key tile, which still lands in this CTA.
    body.push("L_NO_TILE:".into());
    emit_spin(&mut body, &format!("%r_smem32 + {kv_bar_off}"), "0", "L_WAIT_KV_LAST");
    // Epilogue: store stationary dK and dV once directly to ptr_dk and ptr_dv; zeros where no query tile came.
    body.push("tcgen05.fence::after_thread_sync;".into());
    let mut drained = body.len();
    if keys_too {
        let atomic_dkv = spec.bwd_gqa_splits() > 1;
        body.extend([
            "add.u32 %r_kv_tok, %r_kv_base, %r_local_kv;".into(),
            "setp.lt.u32 %p_in_kv, %r_kv_tok, %r_seq_kv;".into(),
            "and.pred %p_in_kv, %p_in_kv, %p_active_kv;".into(),
        ]);
        if atomic_dkv {
            // Skip redundant atomic adds on CTAs whose split saw zero active query tiles.
            body.push("and.pred %p_in_kv, %p_in_kv, %p_acc_kv;".into());
        }
        let key_rope = spec.surface.rope_pullback.filter(|back| back.key).map(|back| back.rope);
        let store_op = if atomic_dkv { "red.global.add.v4.f32" } else { "st.global.v4.f32" };
        // Stores one gradient of the keys; where its last read of tensor memory ends.
        // For `dK` with key RoPE pullback, rotates pairs in registers before the single global store (zero HBM reload).
        let store = |body: &mut Vec<String>, (tmem_row, ptr, base, width, what): (&str, &str, &str, u32, &str)| {
            emit_blackwell_tmem_grad_out(
                body,
                spec,
                Side::Key,
                (tmem_row, ptr, base),
                ("%r_kv_tok", "%r_seq_kv"),
                ("%r_bid_kv", "%r_kv_head"),
                width,
                what,
                drain_step,
                drain_banks,
                Some("%p_acc_kv"),
                "%p_in_kv",
                store_op,
                f16_ds && what == "DK",
                (what == "DK").then_some(key_rope).flatten(),
            )
        };
        emit_gradient_bases(&mut body, spec);
        body.push("add.u32 %r_tmem_dk_row, %r_tmem_row, %r_tmem_dk;".into());
        if !split {
            body.push(format!("add.u32 %r_tmem_dv_row, %r_tmem_dk_row, {dv_tmem_off};"));
        }
        let keys = ("%r_tmem_dk_row", "%rd_dk_ptr", "%rd_dk_base", spec.head_dim, "DK");
        let values = ("%r_tmem_dv_row", "%rd_dv_ptr", "%rd_dv_base", spec.value_dim, "DV");
        if split {
            // In 2-CTA split mode, each CTA holds its own gradient at column 0 (`%r_tmem_dk_row`),
            // reusing the same vectorized `.x32`/`.x16` + in-register `dK` RoPE store path.
            // Release TMEM immediately after each branch's last `tcgen05.ld` (before its final store)
            // so `OverlapRule::ReleaseBeforeStore` holds on both the keys CTA and values CTA.
            let insert_free_tagged = |body: &mut Vec<String>, at: usize, lbl: &str| {
                let mut free = Vec::new();
                emit_tmem_barrier(&mut free, 1);
                free.push(format!("@!%p_alloc bra {lbl};"));
                free.push(format!("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r_tmem_dk, {tmem_columns};"));
                free.push(format!("{lbl}:"));
                body.splice(at..at, free);
            };
            body.push("@%p_values bra L_STORE_SPLIT_DV;".into());
            let drained_k = store(&mut body, keys);
            insert_free_tagged(&mut body, drained_k, "L_TMEM_FREED_K");
            body.extend(["bra L_STORE_SPLIT_DONE;".into(), "L_STORE_SPLIT_DV:".into()]);
            let drained_v = store(&mut body, ("%r_tmem_dk_row", "%rd_dv_ptr", "%rd_dv_base", spec.value_dim, "DV"));
            insert_free_tagged(&mut body, drained_v, "L_TMEM_FREED_V");
            body.push("L_STORE_SPLIT_DONE:".into());
        } else {
            store(&mut body, keys);
            drained = store(&mut body, values);
        }
    }
    if !(keys_too && split) {
        insert_tmem_free(&mut body, drained, ("%r_tmem_dk", tmem_columns), 1, "%p_alloc");
    }
    super::emit_pdl_exit(&mut body, spec.uses_pdl, Some("bar.sync 0;"));

    blackwell_bwd_ptx_kernel(
        spec,
        threads_per_block,
        None,
        false,
        with_query_ring([surface::surface_registers(spec, &["0"]), halves_registers(spec, threads_per_block), f16_ds_registers(spec), vec![
            PtxRegDecl::named(
                PtxType::Pred,
                &[
                    &[
                        "%p_w0",
                        "%p_alloc",
                        "%p_done",
                        "%p_active_q",
                        "%p_active_kv",
                        "%p_acc_zero",
                        "%p_acc_one",
                        "%p_acc_kv",
                        "%p_mma",
                        "%p_mma_acc",
                        "%p_mma_k",
                        "%p_multiplies",
                        "%p_q_end",
                        "%p_in_q",
                        "%p_in_kv",
                        "%p_load_q",
                        "%p_mask",
                        "%p_m2",
                        "%p_kv_uni_doc",
                        "%p_vm",
                    ][..],
                    if split { &["%p_values", "%p_keys", "%p_p_rows", "%p_ds_rows"][..] } else { &[] },
                    if split_bf16_128 || asym_q_ring { &["%p_has_next"][..] } else { &[] },
                ]
                .concat(),
            ),
            PtxRegDecl::bank(PtxType::B32, "%r_p", 4),
            PtxRegDecl::named(
                PtxType::B32,
                &[
                    &["%r_tmem_dk", "%r_tmem_dst", "%r_idesc"][..],
                    if split_bf16_128 { &["%r_s_tmem", "%r_s_tmem_nxt"][..] } else { &[] },
                ]
                .concat(),
            ),
            PtxRegDecl::bank(PtxType::B16, "%h_p", 4),
            PtxRegDecl::named(PtxType::B16, &["%h_u0", "%h_u1"]),
            PtxRegDecl::named(
                PtxType::U32,
                &[
                    &[
                        "%r_tid",
                        "%r_lane",
                        "%r_local_q",
                        "%r_local_kv",
                        "%r_bid_kv_blk",
                        "%r_bid_kv",
                        "%r_bid_bh",
                        "%r_kv_base",
                        "%r_kv_tok",
                        "%r_warp",
                        "%r_seq_q",
                        "%r_seq_kv",
                        "%r_q",
                        "%r_q_end",
                        "%r_q_lim",
                        "%r_q_tok",
                        "%r_q_row_base",
                        "%r_win_hi",
                        "%r_smem32",
                        "%r_k_addr",
                        "%r_v_addr",
                        "%r_q_addr",
                        "%r_do_addr",
                        "%r_p_addr",
                        "%r_ds_addr",
                        "%r_own_addr",
                        "%r_tmem_row",
                        "%r_tmem_dk_row",
                        "%r_tmem_dv_row",
                        "%r_tmem_scr_row",
                        "%r_tmem_col",
                        "%r_iter_phase",
                        "%r_step_a",
                        "%r_step_b",
                        "%r_a_wg",
                        "%r_b_wg",
                        "%r_wg_idx",
                        "%r_p_off",
                        "%r_swz",
                        "%r_kv_uni_doc",
                        "%r_vm0",
                        "%r_vm1",
                        "%r_vm_lo",
                        "%r_vm_hi",
                        "%r_vm_t",
                    ][..],
                    if split_bf16_128 {
                        &[
                            "%r_q_par",
                            "%r_do_par",
                            "%r_dp_par",
                            "%r_next_kidx",
                            "%r_s_bar",
                            "%r_s_bar_nxt",
                            "%r_s_par",
                            "%r_s_par_nxt",
                            "%r_s_row",
                        ][..]
                    } else if asym_q_ring {
                        &["%r_do_par", "%r_next_kidx"][..]
                    } else {
                        &[]
                    },
                ]
                .concat(),
            ),
            PtxRegDecl::named(PtxType::B32, &["%r_cvt"]),
            PtxRegDecl::named(PtxType::B64, &["%rd_desc_a", "%rd_desc_b"]),
            bwd_tma_u64_regs(&["%rd_dk_ptr", "%rd_dv_ptr", "%rd_vm"]),
            PtxRegDecl::bank(PtxType::F32, "%f_s", s_bank_len),
            PtxRegDecl::bank(PtxType::F32, "%f_p", p_bank_len),
            bwd_blackwell_f32_regs(),
        ], surface::causal_grid_remap_registers(causal_remap), if dp_bank_len > 0 { vec![PtxRegDecl::bank(PtxType::F32, "%f_dp", dp_bank_len)] } else { Vec::new() }, if spec.surface.bias_grads { vec![PtxRegDecl::bank(PtxType::F32, "%f_pu", 8)] } else { Vec::new() }]
        .concat()),
        body,
    )
}

/// Emits the `tcgen05.mma.cta_group::2` Layout B (`M=128`) contraction loop without committing.
/// For K-major B (`!b_mn_major`), each CTA holds `n_cols / 2` rows (`64` at `N=128`, `32` at `N=64`);
/// for MN-major B (`b_mn_major`), B holds `(n_cols / 128)` `64x64` B128 atoms per 64-row K block.
#[allow(clippy::too_many_arguments)]
fn emit_tcgen05_pair_gemm_mma_only(
    body: &mut Vec<String>,
    n_cols: u32,
    k_dim: u32,
    a_mn_major: bool,
    b_mn_major: bool,
    (a_base_reg, a_const_off): (&str, u32),
    (b_base_reg, b_const_off): (&str, u32),
    tmem_dst: (&str, u32),
    acc_pred: &str,
) {
    let steps = (k_dim / 16).max(1);
    let (a_lbo, a_sbo) = if a_mn_major {
        swizzle_mn_major_lbo_sbo(SwizzleMode::B128, k_dim)
    } else {
        swizzle_lbo_sbo(SwizzleMode::B128)
    };
    let (b_lbo, b_sbo) = if b_mn_major {
        swizzle_mn_major_lbo_sbo(SwizzleMode::B128, 64)
    } else {
        swizzle_lbo_sbo(SwizzleMode::B128)
    };
    let a_desc_base = encode_tcgen05_smem_desc(0, a_lbo, a_sbo, 0, SwizzleMode::B128);
    let b_desc_base = encode_tcgen05_smem_desc(0, b_lbo, b_sbo, 0, SwizzleMode::B128);
    let atom = cute::MmaAtom::tcgen05(cute::MmaOperandType::Bf16, 2, 128, n_cols, 16, false);
    let tiled = cute::TiledMma::new(atom, [1, 1, 1], [1, 1, 1]).expect("valid tcgen05 2-CTA TiledMma");
    let idesc = cute::tcgen05_idesc(atom, MmaDType::Bf16, a_mn_major, b_mn_major, None);
    let b_block_bytes = (n_cols / 128) * 8192;

    let (tmem_dst_reg, a_desc_expr, b_desc_expr) =
        emit_tcgen05_issue_setup(body, idesc, tmem_dst, (a_desc_base, b_desc_base));
    let a_offs: Vec<u32> = (0..steps)
        .map(|s| {
            a_const_off
                + if a_mn_major {
                    s * 2048
                } else {
                    tma_atom_subtile_offset(64, 128, 32, s)
                }
        })
        .collect();
    let b_offs: Vec<u32> = (0..steps)
        .map(|s| {
            b_const_off
                + if b_mn_major {
                    (s / 4) * b_block_bytes + (s % 4) * 2048
                } else {
                    tma_atom_subtile_offset(n_cols / 2, 128, 32, s)
                }
        })
        .collect();
    emit_tcgen05_ss_k_steps(
        body,
        tiled,
        cute::Tcgen05Kind::F16,
        tmem_dst_reg,
        (a_base_reg, &a_desc_expr, &a_offs),
        (b_base_reg, &b_desc_expr, &b_offs),
        acc_pred,
    );
}

/// Emits one Blackwell `tcgen05.mma.cta_group::2` Layout B (`M=128`) contraction loop + multicast
/// `tcgen05.commit.cta_group::2` onto `bar_off` for BF16 `B128` operands.
#[allow(clippy::too_many_arguments)]
fn emit_tcgen05_pair_gemm_issue(
    body: &mut Vec<String>,
    n_cols: u32,
    k_dim: u32,
    a_mn_major: bool,
    b_mn_major: bool,
    a_base: (&str, u32),
    b_base: (&str, u32),
    tmem_dst: (&str, u32),
    acc_pred: &str,
    bar_off: u32,
) {
    emit_tcgen05_pair_gemm_mma_only(body, n_cols, k_dim, a_mn_major, b_mn_major, a_base, b_base, tmem_dst, acc_pred);
    body.push(format!("add.u32 %r_bar_a, %r_smem32, {bar_off};"));
    cute::emit_tcgen05_commit(body, 2, None, "%r_bar_a", Some("%rh_mcast"));
}

/// Emits Layout B (`cta_group::2`, `M=128`) double-buffered TMEM gradient drain across `%f_s` and
/// `%f_dp`: warps 0..1 write columns `[0..width/2)` and warps 2..3 write columns `[width/2..width)`
/// of local rows `0..63`, returning the body index right after the final `tcgen05.wait::ld.sync.aligned`
/// (before the final 1–2 chunks' global stores, satisfying `OverlapRule::ReleaseBeforeStore`).
#[allow(clippy::too_many_arguments)]
fn emit_pair_tmem_grad_out(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    side: Side,
    addrs: (&str, &str, &str),
    coords: ((&str, &str), (&str, &str)),
    width: u32,
    max_step: u32,
    what: &str,
    preds: (Option<&str>, &str),
    store_op: &str,
) -> usize {
    let ((tmem_row, ptr, base), ((tok_reg, seq_reg), (bh_reg, head_reg)), (acc_pred, in_pred)) =
        (addrs, coords, preds);
    let half_w = width / 2;
    surface::emit_row_address(body, spec, side, ptr, base, (tok_reg, seq_reg), (bh_reg, head_reg), 4 * width);
    body.extend([
        format!("mul.wide.u32 %rd_tmp, %r_half, {};", 4 * half_w),
        format!("add.u64 {ptr}, {ptr}, %rd_tmp;"),
    ]);
    let drained = emit_tmem_double_buf_drain(
        body,
        tmem_row,
        (0, half_w, max_step),
        [("%f_s", 0), ("%f_dp", 0)],
        acc_pred,
        &format!("P2_{what}"),
        |body, col_base, step, (bank, off), _| {
            for c in (0..step).step_by(4) {
                body.push(format!(
                    "@{in_pred} {store_op} [{ptr} + {}], {};",
                    (col_base + c) * 4,
                    lanes_of_four(bank, off + c),
                ));
            }
        },
        |body, done| emit_empty_gradient(body, (ptr, store_op), (in_pred, done), ("%f_s", 0), 0, half_w),
    );
    drained.unwrap_or(body.len())
}

/// Shared `PtxKernel` wrapper for Blackwell `tcgen05` backward kernels (`1-CTA`, `Tcgen05KeysFirst`, `cta_group::2`).
fn blackwell_bwd_ptx_kernel(
    spec: &AttentionCodegenSpec,
    threads_per_block: u32,
    reqnctapercluster: Option<[u32; 3]>,
    tma_dq: bool,
    mut reg_decls: Vec<PtxRegDecl>,
    body: Vec<String>,
) -> PtxKernel {
    reg_decls.extend([
        PtxRegDecl::named(PtxType::Pred, &["%p_zero_more"]),
        PtxRegDecl::named(PtxType::U32, &["%r_zero_left"]),
        PtxRegDecl::named(PtxType::U64, &["%rd_zero_dst"]),
    ]);
    PtxKernel {
        name: spec.symbol.clone(),
        params: attention_params(spec, true, tma_dq),
        directives: KernelDirectives {
            reqntid: Some([threads_per_block, 1, 1]),
            maxntid: None,
            minnctapersm: Some(1),
            reqnctapercluster,
        },
        extern_shared_sym: Some("smem_buf".into()),
        reg_decls,
        body: body.into(),
    }
}

/// Converts `[%r_vm_lo, %r_vm_hi)` relative to `base_reg` (guarded by `in_pred`) into a 64-bit visibility
/// bitmask `(%r_vm0, %r_vm1)` across 64 columns (`Tcgen05KeysFirst` & `cta_group::2` pair backward).
fn emit_64bit_range_mask(body: &mut Vec<String>, in_pred: &str, base_reg: &str) {
    body.extend([
        "setp.lt.u32 %p_vm, %r_vm_lo, %r_vm_hi;".into(),
        format!("and.pred %p_vm, %p_vm, {in_pred};"),
        "sub.u32 %r_vm_t, %r_vm_hi, %r_vm_lo;".into(),
        format!("sub.u32 %r_vm_lo, %r_vm_lo, {base_reg};"),
        "sub.u32 %r_vm_hi, 64, %r_vm_t;".into(),
        "shr.u64 %rd_vm, 0xFFFFFFFFFFFFFFFF, %r_vm_hi;".into(),
        "shl.b64 %rd_vm, %rd_vm, %r_vm_lo;".into(),
        "selp.b64 %rd_vm, %rd_vm, 0, %p_vm;".into(),
        "cvt.u32.u64 %r_vm0, %rd_vm;".into(),
        "shr.u64 %rd_vm, %rd_vm, 32;".into(),
        "cvt.u32.u64 %r_vm1, %rd_vm;".into(),
    ]);
}

/// Loads global base pointers for `LSE`, `D`, and (when `spec.keeps_tail()`) `lse_tail` once in a
/// keys-first loader warp prologue.
fn emit_kf_stats_bases(body: &mut Vec<String>, spec: &AttentionCodegenSpec) {
    body.extend([
        "ld.param.u64 %rd_lse_base, [ptr_lse];".into(),
        "cvta.to.global.u64 %rd_lse_base, %rd_lse_base;".into(),
        "ld.param.u64 %rd_drow_base, [ptr_d_row];".into(),
        "cvta.to.global.u64 %rd_drow_base, %rd_drow_base;".into(),
    ]);
    if spec.keeps_tail() {
        body.extend([
            "ld.param.u64 %rd_lse_tail, [ptr_lse_tail];".into(),
            "cvta.to.global.u64 %rd_lse_tail, %rd_lse_tail;".into(),
        ]);
    }
}

/// Stages 64 query rows of negated normalized `LSE`, negated `D`, and (when `spec.keeps_tail()`)
/// negated `lse_tail` into SMEM (`KF_STATS_STAGE_BYTES` at `stats_off + stage * KF_STATS_STAGE_BYTES`)
/// cooperatively across a 32-lane loader warp and arrives `stats_full`. Issues both 32-row halves'
/// independent global loads before normalizing and storing either.
fn emit_kf_stats_stage_load(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    stats_off: u32,
    stats_full_off: u32,
    (q_reg, bh_reg, stage_reg): (&str, &str, &str),
    tag: &str,
) {
    // For power-of-2 `packed_heads` (`2..=32`), map contiguous lanes across contiguous query tokens
    // (`t = lane & (tile_tokens - 1)`, `head = h * heads_per_half + (lane >> shift)`) so adjacent
    // lanes coalesce `[B, Hq, S]` statistics into 1 L2 sector per head (`8x` fewer sectors at GQA=8)
    // while storing into the exact `t * packed_heads + head` SMEM layout expected by compute WGs.
    let packed_coalesced = spec.packed_heads > 1
        && spec.packed_heads.is_power_of_two()
        && spec.packed_heads <= 32
        && 64u32.is_multiple_of(spec.packed_heads);
    let (co_toks, co_shift, co_heads_half, half_st_off) = if packed_coalesced {
        let toks = 64 / spec.packed_heads;
        let h_half = 32 / toks;
        (toks, toks.trailing_zeros(), h_half, h_half * 4)
    } else {
        (0, 0, 0, 128)
    };
    body.push(format!("mad.lo.u32 %r_st_addr, {stage_reg}, {KF_STATS_STAGE_BYTES}, %r_smem32;"));
    if packed_coalesced {
        body.extend([
            format!("and.b32 %r_step_a, %r_lane, {};", co_toks - 1),
            format!("shr.u32 %r_step_b, %r_lane, {co_shift};"),
            format!("mad.lo.u32 %r_step_a, %r_step_a, {}, %r_step_b;", spec.packed_heads),
            "shl.b32 %r_step_a, %r_step_a, 2;".into(),
        ]);
    } else {
        body.push("shl.b32 %r_step_a, %r_lane, 2;".into());
    }
    body.extend([
        "add.u32 %r_st_addr, %r_st_addr, %r_step_a;".into(),
        format!("add.u32 %r_st_addr, %r_st_addr, {stats_off};"),
    ]);
    let halves: [(u32, &str, &str, &str); 2] = [
        (0, "%f_st_lse", "%f_st_d", "0"),
        (1, "%f_st_lse1", "%f_st_d1", "1"),
    ];
    for &(h, f_lse, f_d, tail_slot) in &halves {
        let stats_bh = if packed_coalesced {
            body.extend([
                format!("and.b32 %r_q_tok, %r_lane, {};", co_toks - 1),
                format!("add.u32 %r_q_tok, {q_reg}, %r_q_tok;"),
                format!("shr.u32 %r_step_b, %r_lane, {co_shift};"),
            ]);
            if h == 1 {
                body.push(format!("add.u32 %r_step_b, %r_step_b, {co_heads_half};"));
            }
            body.push(format!("add.u32 %r_step_b, {bh_reg}, %r_step_b;"));
            "%r_step_b"
        } else if spec.packed_heads > 1 {
            if h == 0 {
                body.push("mov.u32 %r_step_a, %r_lane;".into());
            } else {
                body.push("add.u32 %r_step_a, %r_lane, 32;".into());
            }
            surface::emit_div_rem_const(body, ("%r_q_tok", "%r_step_b"), "%r_step_a", spec.packed_heads);
            body.extend([
                format!("add.u32 %r_q_tok, {q_reg}, %r_q_tok;"),
                format!("add.u32 %r_step_b, {bh_reg}, %r_step_b;"),
            ]);
            "%r_step_b"
        } else {
            body.push(format!("add.u32 %r_q_tok, {q_reg}, %r_lane;"));
            if h == 1 {
                body.push("add.u32 %r_q_tok, %r_q_tok, 32;".into());
            }
            bh_reg
        };
        body.extend([
            "setp.lt.u32 %p_in_q, %r_q_tok, %r_seq_q;".into(),
            format!("mov.f32 {f_lse}, 0f00000000;"),
            format!("mov.f32 {f_d}, 0f00000000;"),
        ]);
        surface::emit_lse_tail_zero(body, spec, tail_slot);
        body.push(format!("@!%p_in_q bra L_{tag}_ST_SK_{h};"));
        surface::emit_stats_row_offset(body, (stats_bh, "%r_q_tok"), "%rd_tmp");
        body.extend([
            "add.u64 %rd_ptr, %rd_lse_base, %rd_off;".into(),
            format!("ld.global.f32 {f_lse}, [%rd_ptr];"),
            "add.u64 %rd_ptr, %rd_drow_base, %rd_off;".into(),
            format!("ld.global.f32 {f_d}, [%rd_ptr];"),
        ]);
        if spec.keeps_tail() {
            body.extend([
                "add.u64 %rd_ptr, %rd_lse_tail, %rd_off;".into(),
                format!("ld.global.f32 %f_lse_tail{tail_slot}, [%rd_ptr];"),
            ]);
        }
        body.push(format!("L_{tag}_ST_SK_{h}:"));
    }
    for &(h, f_lse, f_d, tail_slot) in &halves {
        emit_normalize_lse(body, f_lse, "%p_m2");
        let off = h * half_st_off;
        body.extend([
            format!("neg.f32 {f_lse}, {f_lse};"),
            format!("neg.f32 {f_d}, {f_d};"),
            format!("st.shared.f32 [%r_st_addr + {off}], {f_lse};"),
            format!("st.shared.f32 [%r_st_addr + {}], {f_d};", 256 + off),
        ]);
        if spec.keeps_tail() {
            body.extend([
                format!("neg.f32 %f_lse_tail{tail_slot}, %f_lse_tail{tail_slot};"),
                format!("st.shared.f32 [%r_st_addr + {}], %f_lse_tail{tail_slot};", 512 + off),
            ]);
        }
    }
    body.extend([
        "bar.warp.sync 0xffffffff;".into(),
        format!("@!%p_l0 bra L_{tag}_ST_ARR_DONE;"),
        format!("mad.lo.u32 %r_bar, {stage_reg}, 8, %r_smem32;"),
        format!("add.u32 %r_bar, %r_bar, {stats_full_off};"),
        "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into(),
        format!("L_{tag}_ST_ARR_DONE:"),
    ]);
}

/// Computes the 64-bit query visibility mask `(%r_vm0, %r_vm1)` over `q ∈ [q_reg, q_reg + 64)` for
/// key `%r_kv_tok` (guarded by `%p_in_kv`), optionally folding `output_only` single-key-row guard
/// into `%p_vm` (`Tcgen05KeysFirst` & `Tcgen05PairedKeys64`).
fn emit_kf_64col_vis_mask(body: &mut Vec<String>, spec: &AttentionCodegenSpec, q_reg: &str, sg_q_reg: &str, single_word: bool) {
    match spec.walk_mask() {
        AttentionMask::Full => body.extend([
            format!("mov.u32 %r_vm_lo, {q_reg};"),
            format!("add.u32 %r_vm_hi, {q_reg}, 64;"),
            "min.u32 %r_vm_hi, %r_vm_hi, %r_seq_q;".into(),
        ]),
        AttentionMask::Causal => body.extend([
            format!("max.u32 %r_vm_lo, {q_reg}, %r_kv_tok;"),
            format!("add.u32 %r_vm_hi, {q_reg}, 64;"),
            "min.u32 %r_vm_hi, %r_vm_hi, %r_seq_q;".into(),
        ]),
        AttentionMask::SlidingWindow { window_size } => body.extend([
            format!("max.u32 %r_vm_lo, {q_reg}, %r_kv_tok;"),
            format!("add.u32 %r_vm_t, %r_kv_tok, {window_size};"),
            format!("add.u32 %r_vm_hi, {q_reg}, 64;"),
            "min.u32 %r_vm_hi, %r_vm_hi, %r_vm_t;".into(),
            "min.u32 %r_vm_hi, %r_vm_hi, %r_seq_q;".into(),
        ]),
    }
    emit_64bit_range_mask(body, "%p_in_kv", q_reg);
    if single_word {
        body.extend([
            "setp.ne.u32 %p_m2, %r_half, 0;".into(),
            "selp.b32 %r_vm0, %r_vm1, %r_vm0, %p_m2;".into(),
            "setp.eq.u32 %p_vm, %r_vm0, 0xFFFFFFFF;".into(),
            "vote.sync.ballot.b32 %r_vm_t, %p_vm, 0xffffffff;".into(),
            "setp.eq.u32 %p_vm, %r_vm_t, 0xFFFFFFFF;".into(),
        ]);
    } else {
        emit_bwd_warp_all_vis(body);
    }
    if spec.surface.output_only {
        body.push("setp.le.u32 %p_kv_le1, %r_seq_kv, 1;".into());
        match spec.walk_mask() {
            AttentionMask::Full => body.extend([
                "mov.pred %p_any_sg, %p_kv_le1;".into(),
                "not.pred %p_m2, %p_any_sg;".into(),
                "and.pred %p_vm, %p_vm, %p_m2;".into(),
            ]),
            AttentionMask::Causal => body.extend([
                format!("setp.eq.u32 %p_any_sg, {sg_q_reg}, 0;"),
                "or.pred %p_any_sg, %p_any_sg, %p_kv_le1;".into(),
                "not.pred %p_m2, %p_any_sg;".into(),
                "and.pred %p_vm, %p_vm, %p_m2;".into(),
            ]),
            AttentionMask::SlidingWindow { window_size: 1 } => {
                body.push("setp.lt.u32 %p_vm, %r_tid, 0;".into());
            }
            AttentionMask::SlidingWindow { .. } => body.extend([
                format!("setp.eq.u32 %p_any_sg, {sg_q_reg}, 0;"),
                "or.pred %p_any_sg, %p_any_sg, %p_kv_le1;".into(),
                format!("add.u32 %r_vm_t, {sg_q_reg}, {};", if single_word { 31 } else { 63 }),
                "setp.ge.u32 %p_m2, %r_vm_t, %r_sg_cut;".into(),
                "or.pred %p_any_sg, %p_any_sg, %p_m2;".into(),
                "not.pred %p_m2, %p_any_sg;".into(),
                "and.pred %p_vm, %p_vm, %p_m2;".into(),
            ]),
        }
    }
}

/// Preloads 8 columns of negated `LSE` (and negated `lse_tail` when `spec.keeps_tail()`) as packed
/// `.b64` `f32x2` pairs outside `@!%p_vm` branching so SMEM loads overlap TMEM waits and BF16 packing.
fn emit_kf_stats_preload(body: &mut Vec<String>, spec: &AttentionCodegenSpec, col8: u32) {
    if spec.softcap {
        return;
    }
    body.extend([
        format!("ld.shared.v2.b64 {{%rd_l0, %rd_l1}}, [%r_st_addr + {}];", col8 * 4),
        format!("ld.shared.v2.b64 {{%rd_l2, %rd_l3}}, [%r_st_addr + {}];", (col8 + 4) * 4),
    ]);
    if spec.keeps_tail() {
        body.extend([
            format!("ld.shared.v2.b64 {{%rd_lt0, %rd_lt1}}, [%r_st_addr + {}];", 512 + col8 * 4),
            format!("ld.shared.v2.b64 {{%rd_lt2, %rd_lt3}}, [%r_st_addr + {}];", 512 + (col8 + 4) * 4),
        ]);
    }
}

/// Applies per-column visibility masking to `%f_p0..7`.
fn emit_kf_mask_p_8col(body: &mut Vec<String>, col8: u32) {
    for i in 0..8u32 {
        let col = col8 + i;
        let word = if col < 32 { "%r_vm0" } else { "%r_vm1" };
        body.extend([
            format!("and.b32 %r_vm_t, {word}, {};", 1u32 << (col & 31)),
            "setp.ne.u32 %p_mask, %r_vm_t, 0;".into(),
            format!("selp.f32 %f_p{i}, %f_p{i}, 0f00000000, %p_mask;"),
        ]);
    }
}

/// Applies `output_only` single-key zeroing to `%f_dp{reg_off..reg_off+8}`.
fn emit_kf_mask_dp_sg_8col(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    q_base_reg: &str,
    reg_off: u32,
    col8: u32,
) {
    if !spec.surface.output_only {
        return;
    }
    for i in 0..8u32 {
        let col = col8 + i;
        let c = reg_off + i;
        match spec.walk_mask() {
            AttentionMask::Full => body.push(format!("@%p_any_sg mov.f32 %f_dp{c}, 0f00000000;")),
            AttentionMask::Causal => {
                let pred = if col == 0 { "%p_any_sg" } else { "%p_kv_le1" };
                body.push(format!("@{pred} mov.f32 %f_dp{c}, 0f00000000;"));
            }
            AttentionMask::SlidingWindow { window_size: 1 } => {
                body.push(format!("mov.f32 %f_dp{c}, 0f00000000;"));
            }
            AttentionMask::SlidingWindow { .. } => body.extend([
                format!("add.u32 %r_vm_t, {q_base_reg}, {col};"),
                "setp.eq.u32 %p_m2, %r_vm_t, 0;".into(),
                "or.pred %p_m2, %p_m2, %p_kv_le1;".into(),
                "setp.ge.u32 %p_mask, %r_vm_t, %r_sg_cut;".into(),
                "or.pred %p_m2, %p_m2, %p_mask;".into(),
                format!("selp.f32 %f_dp{c}, 0f00000000, %f_dp{c}, %p_m2;"),
            ]),
        }
    }
}

/// Applies per-column visibility masking to `%f_p0..7` and (when `spec.surface.output_only`)
/// single-key zeroing to `%f_dp{reg_off..reg_off+8}`.
fn emit_kf_mask_8col(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    q_base_reg: &str,
    reg_off: u32,
    col8: u32,
) {
    emit_kf_mask_p_8col(body, col8);
    emit_kf_mask_dp_sg_8col(body, spec, q_base_reg, reg_off, col8);
}

/// Evaluates 8 contiguous query columns (`col8..col8+8`) of keys-first `P` and `dS` from SMEM-staged
/// negated `LSE`/`D`/`lse_tail` at `[%r_st_addr]` (`Tcgen05KeysFirst` & `Tcgen05PairedKeys64`).
/// Non-softcap paths execute native Blackwell dual-FP32 (`fma.rn.f32x2`/`add.rn.f32x2`/`mul.rn.f32x2`)
/// using preloaded `%rd_l0..3` / `%rd_lt0..3` from [`emit_kf_stats_preload`].
fn emit_kf_8col_alu(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    ex2: &str,
    q_base_reg: &str,
    reg_off: u32,
    col8: u32,
    skip_mask_lbl: Option<&str>,
) {
    if !spec.softcap {
        for p in 0..4u32 {
            let c = reg_off + p * 2;
            body.push(format!("mov.b64 %rd_v{p}, {{%f_s{c}, %f_s{}}};", c + 1));
        }
        for p in 0..4u32 {
            body.push(format!("fma.rn.f32x2 %rd_v{p}, %rd_v{p}, %rd_scale2, %rd_l{p};"));
        }
        // `%rd_l0..3` are dead; issue negated `D` loads early to hide SMEM latency behind `lse_tail` + `ex2`.
        body.extend([
            format!("ld.shared.v2.b64 {{%rd_l0, %rd_l1}}, [%r_st_addr + {}];", 256 + col8 * 4),
            format!("ld.shared.v2.b64 {{%rd_l2, %rd_l3}}, [%r_st_addr + {}];", 256 + (col8 + 4) * 4),
        ]);
        if spec.keeps_tail() {
            for p in 0..4u32 {
                body.push(format!("add.rn.f32x2 %rd_v{p}, %rd_v{p}, %rd_lt{p};"));
            }
        }
        for p in 0..4u32 {
            body.push(format!("mov.b64 {{%f_p{}, %f_p{}}}, %rd_v{p};", p * 2, p * 2 + 1));
        }
        for i in 0..8u32 {
            body.push(format!("{ex2} %f_p{i}, %f_p{i};"));
        }
        for p in 0..4u32 {
            let c = reg_off + p * 2;
            body.push(format!("mov.b64 %rd_v{p}, {{%f_dp{c}, %f_dp{}}};", c + 1));
        }
        for p in 0..4u32 {
            body.push(format!("add.rn.f32x2 %rd_v{p}, %rd_v{p}, %rd_l{p};"));
        }
        if let Some(skip_lbl) = skip_mask_lbl {
            body.push(format!("@%p_vm bra {skip_lbl};"));
            if spec.surface.output_only {
                for p in 0..4u32 {
                    let c = reg_off + p * 2;
                    body.push(format!("mov.b64 {{%f_dp{c}, %f_dp{}}}, %rd_v{p};", c + 1));
                }
            }
            emit_kf_mask_8col(body, spec, q_base_reg, reg_off, col8);
            if spec.surface.output_only {
                for p in 0..4u32 {
                    let c = reg_off + p * 2;
                    body.push(format!("mov.b64 %rd_v{p}, {{%f_dp{c}, %f_dp{}}};", c + 1));
                }
            }
            body.push(format!("{skip_lbl}:"));
        }
        for p in 0..4u32 {
            body.push(format!("mov.b64 %rd_l{p}, {{%f_p{}, %f_p{}}};", p * 2, p * 2 + 1));
        }
        for p in 0..4u32 {
            body.push(format!("mul.rn.f32x2 %rd_l{p}, %rd_l{p}, %rd_scale_ln2;"));
        }
        for p in 0..4u32 {
            body.push(format!("mul.rn.f32x2 %rd_v{p}, %rd_l{p}, %rd_v{p};"));
        }
        for p in 0..4u32 {
            let c0 = reg_off + p * 2;
            let c1 = c0 + 1;
            body.extend([
                format!("mov.b64 {{%f_tmp, %f_t}}, %rd_l{p};"),
                format!("mov.b64 {{%f_s{c0}, %f_s{c1}}}, %rd_v{p};"),
                "setp.eq.f32 %p_m2, %f_tmp, 0f00000000;".into(),
                format!("selp.f32 %f_s{c0}, 0f00000000, %f_s{c0}, %p_m2;"),
                "setp.eq.f32 %p_m2, %f_t, 0f00000000;".into(),
                format!("selp.f32 %f_s{c1}, 0f00000000, %f_s{c1}, %p_m2;"),
            ]);
        }
        return;
    }
    body.extend([
        format!("ld.shared.v4.f32 {{%f_l0, %f_l1, %f_l2, %f_l3}}, [%r_st_addr + {}];", col8 * 4),
        format!("ld.shared.v4.f32 {{%f_l4, %f_l5, %f_l6, %f_l7}}, [%r_st_addr + {}];", (col8 + 4) * 4),
        format!("ld.shared.v4.f32 {{%f_d0, %f_d1, %f_d2, %f_d3}}, [%r_st_addr + {}];", 256 + col8 * 4),
        format!("ld.shared.v4.f32 {{%f_d4, %f_d5, %f_d6, %f_d7}}, [%r_st_addr + {}];", 256 + (col8 + 4) * 4),
    ]);
    if spec.keeps_tail() {
        body.extend([
            format!("ld.shared.v4.f32 {{%f_lt0, %f_lt1, %f_lt2, %f_lt3}}, [%r_st_addr + {}];", 512 + col8 * 4),
            format!("ld.shared.v4.f32 {{%f_lt4, %f_lt5, %f_lt6, %f_lt7}}, [%r_st_addr + {}];", 512 + (col8 + 4) * 4),
        ]);
    }
    for i in 0..8u32 {
        let c = reg_off + i;
        body.push(format!("mul.rn.f32 %f_s{c}, %f_s{c}, %f_scale;"));
        super::emit_softcap_z(body, spec, &format!("%f_s{c}"), "%f_sc_z");
        super::emit_softcap_from_z_f32(
            body, "%f_sc_z", &format!("%f_s{c}"), "%f_cap", Some(&format!("%f_dcap{i}")), super::exact_softcap(spec),
        );
        body.push(format!("add.f32 %f_p{i}, %f_s{c}, %f_l{i};"));
        if spec.keeps_tail() {
            body.push(format!("add.f32 %f_p{i}, %f_p{i}, %f_lt{i};"));
        }
        body.push(format!("{ex2} %f_p{i}, %f_p{i};"));
        body.push(format!("add.f32 %f_dp{c}, %f_dp{c}, %f_d{i};"));
    }
    if let Some(skip_lbl) = skip_mask_lbl {
        body.push(format!("@%p_vm bra {skip_lbl};"));
        emit_kf_mask_8col(body, spec, q_base_reg, reg_off, col8);
        body.push(format!("{skip_lbl}:"));
    }
    for i in 0..8u32 {
        let c = reg_off + i;
        body.extend([
            format!("mul.f32 %f_tmp, %f_p{i}, %f_dcap{i};"),
            "mul.f32 %f_tmp, %f_tmp, %f_scale_ln;".into(),
            "setp.eq.f32 %p_m2, %f_tmp, 0f00000000;".into(),
            format!("mul.f32 %f_s{c}, %f_tmp, %f_dp{c};"),
            format!("selp.f32 %f_s{c}, 0f00000000, %f_s{c}, %p_m2;"),
        ]);
    }
}

/// Shared loop mode `(walk_order, causal_remap, ex2)` for Blackwell keys-first backward kernels.
fn kf_loop_mode(spec: &AttentionCodegenSpec) -> (TileWalkOrder, bool, &'static str) {
    (
        TileWalkOrder::of(spec),
        can_causal_bwd_grid_remap(spec),
        if spec.surface.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" },
    )
}

/// Advances a keys-first stage ring index `st_reg` modulo `stages`, flipping `par_reg` on wrap.
fn emit_kf_advance_ring(body: &mut Vec<String>, stages: u32, st_reg: &str, par_reg: &str) {
    body.extend([
        format!("add.u32 {st_reg}, {st_reg}, 1;"),
        format!("setp.eq.u32 %p_wrap, {st_reg}, {stages};"),
        format!("@%p_wrap mov.u32 {st_reg}, 0;"),
        format!("@%p_wrap xor.b32 {par_reg}, {par_reg}, 1;"),
    ]);
}

/// Shared compute register banks for keys-first Compute WGs (`Tcgen05KeysFirst` & `Tcgen05PairedKeys64`).
fn kf_compute_f32_regs(softcap: bool, keeps_tail: bool) -> Vec<PtxRegDecl> {
    let mut decls = vec![
        PtxRegDecl::bank(PtxType::F32, "%f_s", 32),
        PtxRegDecl::bank(PtxType::F32, "%f_dp", 32),
        PtxRegDecl::bank(PtxType::F32, "%f_p", 8),
        PtxRegDecl::named(
            PtxType::F32,
            &[
                "%f_st_lse", "%f_st_lse1", "%f_st_d", "%f_st_d1", "%f_scale", "%f_scale_ln",
                "%f_cap", "%f_sc_z", "%f_sc_e", "%f_sc_den", "%f_t", "%f_tmp",
            ],
        ),
    ];
    if softcap {
        decls.extend([
            PtxRegDecl::bank(PtxType::F32, "%f_l", 8),
            PtxRegDecl::bank(PtxType::F32, "%f_d", 8),
            PtxRegDecl::bank(PtxType::F32, "%f_dcap", 8),
        ]);
        if keeps_tail {
            decls.push(PtxRegDecl::bank(PtxType::F32, "%f_lt", 8));
        }
    } else {
        decls.extend([
            PtxRegDecl::bank(PtxType::B64, "%rd_l", 4),
            PtxRegDecl::bank(PtxType::B64, "%rd_v", 4),
            PtxRegDecl::named(PtxType::B64, &["%rd_scale2", "%rd_scale_ln2"]),
        ]);
        if keeps_tail {
            decls.push(PtxRegDecl::bank(PtxType::B64, "%rd_lt", 4));
        }
    }
    decls
}

/// Only barrier initialisation and TMEM allocation precede the rendezvous.
fn emit_pair_init(body: &mut Vec<String>, spec: &AttentionCodegenSpec, w0_tid: u32) {
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.extend([
        "mov.u32 %r_tid, %tid.x;".into(),
        "shr.u32 %r_warp, %r_tid, 5;".into(),
        format!("setp.eq.u32 %p_w0, %r_tid, {w0_tid};"),
        "setp.eq.u32 %p_alloc, %r_warp, 0;".into(),
        "mov.u64 %rd_smem, smem_buf;".into(),
        "cvt.u32.u64 %r_smem32, %rd_smem;".into(),
    ]);
}

fn emit_pair_heads(
    body: &mut Vec<String>, spec: &AttentionCodegenSpec, causal_remap: bool,
    mma_tid: u32, with_peer: bool, with_turn: bool,
) {
    body.extend([
        "and.b32 %r_lane, %r_tid, 31;".into(),
        "and.b32 %r_wq, %r_warp, 3;".into(),
        "and.b32 %r_local_row, %r_tid, 63;".into(),
        "shr.u32 %r_half, %r_wq, 1;".into(),
        "setp.eq.u32 %p_l0, %r_lane, 0;".into(),
    ]);
    if with_turn {
        body.push("shr.u32 %r_turn, %r_warp, 2;".into());
    }
    body.extend([
        "mov.u32 %r_ctarank, %cluster_ctarank;".into(),
        "and.b32 %r_rank, %r_ctarank, 1;".into(),
    ]);
    if with_peer {
        body.push("xor.b32 %r_peer, %r_rank, 1;".into());
    }
    body.extend([
        "setp.eq.u32 %p_leader, %r_rank, 0;".into(),
        format!("setp.eq.u32 %p_mma, %r_tid, {mma_tid};"),
        "and.pred %p_mma, %p_mma, %p_leader;".into(),
        "mov.u16 %rh_mcast, 3;".into(),
        "ld.param.u32 %r_seq_q, [seq_q];".into(),
        "ld.param.u32 %r_seq_kv, [seq_kv];".into(),
    ]);
    if causal_remap {
        surface::emit_causal_tile_outer_remap_banded(body, 2, 1, false, "%r_bid_kv_blk", bwd_causal_l2_band(spec, 2));
    } else {
        body.extend([
            format!("mov.u32 %r_bid_kv_blk, {};", grid_axis(spec, 'x')),
            "shr.u32 %r_bid_kv_blk, %r_bid_kv_blk, 1;".into(),
        ]);
    }
    body.push("mul.lo.u32 %r_kv_base, %r_bid_kv_blk, 128;".into());
    if causal_remap {
        surface::emit_backward_heads_on(body, spec, "%r_cg_y", "%r_cg_z");
    } else {
        surface::emit_backward_heads(body, spec);
    }
}

/// Blackwell Datacenter (`sm_100a`/`sm_103a`) 4-WG (`512`-thread) `Tcgen05KeysFirst` 1-CTA Backward.
///
/// Key-stationary `64x128` (`D = Dv ∈ {64, 128}`, BF16, `B128`, `TURNS = 2`, `512` TMEM columns):
/// - WG 0 & WG 1 (`warps 0..8`, `setmaxnreg.inc 192`): 2 ping-pong Compute WGs owning turns `0` & `1`.
///   Computes `P^T`/`dS^T` from TMEM `S^T = K @ Q^T` & `dP^T = V @ dO^T` (`M=128` full TC width),
///   packs BF16 `P^T` & `dS^T` back into TMEM for TS-form `dV`/`dK` (zero `P` SMEM), and writes
///   `[128, 64]` MN-major `dS` into SMEM `ds_buf[turn]`.
/// - WG 2 (`warps 8..12`, `setmaxnreg.dec 80`): Dedicated `dQ` Reducer draining `dQ^T = K^T @ dS`
///   from TMEM through a bank-conflict-free 8-base-register B128 transpose into `dQ_buf` and firing
///   asynchronous `tmap_dq` `TmaCopy::ReduceAdd` (`cp.reduce.async.bulk.tensor.add`).
/// - WG 3 (`warps 12..16`, `setmaxnreg.dec 40`): Warp 12 loads TMA `K`/`V` + ringed `Q`/`dO` and
///   stages `LSE`+`D` into SMEM once per query tile; Warp 13 issues all 5 pipelined `tcgen05.mma`s
///   with 1-turn-lagged `dq_empty` lookahead so `dQ` drains overlap completely behind the next tile.
pub(super) fn build_blackwell_keys_first_attn_bwd_kernel(
    spec: &AttentionCodegenSpec,
    tmem_columns: u32,
    threads_per_block: u32,
    max_smem_bytes: u32,
) -> PtxKernel {
    let head_cols = spec.head_cols();
    let kf_stages = spec.stages;
    let KeysFirstSmemLayout {
        hdr: KfHeaderLayout {
            q_full_off, q_empty_off, stats_full_off, stats_empty_off, tmem_slot_off, slots_off, stats_off, ..
        },
        k_off, v_off, q_slots_off, ds_off, dq_off, ..
    } = keys_first_smem_layout(head_cols, kf_stages, max_smem_bytes)
        .expect("legalized Tcgen05KeysFirst SMEM fits");
    let k_bytes = align_up(128 * head_cols * 2, 1024);
    let q_bytes = align_up(64 * head_cols * 2, 1024);
    let stage_bytes = q_bytes * 2;

    // Header barriers derived by `keys_first_smem_layout`.
    let (kv_bar, dk_done_bar, dq_done_bar) = (0u32, 8u32, 16u32);
    let (s_full_off, dp_full_off, p_full_off, dq_full_off, dq_empty_off) = (24u32, 40u32, 56u32, 72u32, 88u32);
    let (dv_tmem_off, s0_tmem_off) = (head_cols, 2 * head_cols);
    let (walk_order, causal_remap, ex2) = kf_loop_mode(spec);

    let wait_cta = |body: &mut Vec<String>, bar_reg: &str, par: &str, tag: &str| {
        body.extend([
            format!("L_KF_W_{tag}:"),
            format!("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_done, [{bar_reg}], {par};"),
            format!("@!%p_done bra L_KF_W_{tag};"),
        ]);
    };
    let wait_off = |body: &mut Vec<String>, off: u32, par: &str, tag: &str| {
        body.push(format!("add.u32 %r_bar, %r_smem32, {off};"));
        wait_cta(body, "%r_bar", par, tag);
    };

    // MMA helpers for Warp 13 (`L_KF_MMA`).
    let (km_lbo, km_sbo) = swizzle_lbo_sbo(SwizzleMode::B128);
    let km_desc_hi = format!("{:#018x}", encode_tcgen05_smem_desc(0, km_lbo, km_sbo, 0, SwizzleMode::B128));
    let (mn64_lbo, mn64_sbo) = swizzle_mn_major_lbo_sbo(SwizzleMode::B128, 64);
    let mn64_desc_hi = format!("{:#018x}", encode_tcgen05_smem_desc(0, mn64_lbo, mn64_sbo, 0, SwizzleMode::B128));
    let (mn128_lbo, mn128_sbo) = swizzle_mn_major_lbo_sbo(SwizzleMode::B128, 128);
    let mn128_desc_hi = format!("{:#018x}", encode_tcgen05_smem_desc(0, mn128_lbo, mn128_sbo, 0, SwizzleMode::B128));
    let kf_sq_atom = cute::MmaAtom::tcgen05(cute::MmaOperandType::Bf16, 1, 128, 64, 16, false);
    let kf_dkv_atom = cute::MmaAtom::tcgen05(cute::MmaOperandType::Bf16, 1, 128, head_cols, 16, false);
    let kf_dq_atom = cute::MmaAtom::tcgen05(cute::MmaOperandType::Bf16, 1, head_cols, 64, 16, false);
    let kf_sq_tiled = cute::TiledMma::new(kf_sq_atom, [1, 1, 1], [1, 1, 1]).expect("valid KeysFirst SQ TiledMma");
    let kf_dkv_tiled = cute::TiledMma::new(kf_dkv_atom, [1, 1, 1], [1, 1, 1]).expect("valid KeysFirst dKV TiledMma");
    let kf_dq_tiled = cute::TiledMma::new(kf_dq_atom, [1, 1, 1], [1, 1, 1]).expect("valid KeysFirst dQ TiledMma");
    let idesc_sq = cute::tcgen05_idesc(kf_sq_atom, MmaDType::Bf16, false, false, None);
    let idesc_dkv = cute::tcgen05_idesc(kf_dkv_atom, MmaDType::Bf16, false, true, None);
    let idesc_dq = cute::tcgen05_idesc(kf_dq_atom, MmaDType::Bf16, true, true, None);
    let qk_steps = head_cols / 16;

    let emit_kf_ss_sq = |body: &mut Vec<String>, a_reg: &str, b_reg: &str, dst_tmem: &str, bar_reg: &str| {
        body.push(format!("mov.u32 %r_idesc, {idesc_sq:#010x};"));
        let (mut prev_a, mut prev_b) = (None, None);
        for s in 0..qk_steps {
            let a_off = tma_atom_subtile_offset(128, 128, 32, s);
            let b_off = tma_atom_subtile_offset(64, 128, 32, s);
            let acc = if s == 0 { "%p_acc_zero" } else { "%p_acc_one" };
            super::emit_smem_desc_step(body, ("%rd_desc_a", &km_desc_hi), (a_reg, a_off, prev_a), ("%r_step_a", "%rd_tmp"));
            super::emit_smem_desc_step(body, ("%rd_desc_b", &km_desc_hi), (b_reg, b_off, prev_b), ("%r_step_b", "%rd_tmp"));
            prev_a = Some(a_off);
            prev_b = Some(b_off);
            emit_tcgen05_mma_op(body, kf_sq_tiled, None, dst_tmem, cute::Tcgen05A::SmemDesc("%rd_desc_a"), acc, cute::Tcgen05Kind::F16);
        }
        cute::emit_tcgen05_commit(body, 1, None, bar_reg, None);
    };
    let emit_kf_ts_dkv = |body: &mut Vec<String>, a_tmem: &str, b_reg: &str, dst_tmem: &str, acc0: &str| {
        body.push(format!("mov.u32 %r_idesc, {idesc_dkv:#010x};"));
        let mut prev_b = None;
        for s in 0..4u32 {
            let b_off = s * 2048;
            let acc = if s == 0 { acc0 } else { "%p_acc_one" };
            body.push(format!("add.u32 %r_mma_a, {a_tmem}, {};", s * 8));
            super::emit_smem_desc_step(body, ("%rd_desc_b", &mn64_desc_hi), (b_reg, b_off, prev_b), ("%r_step_b", "%rd_tmp"));
            prev_b = Some(b_off);
            emit_tcgen05_mma_op(body, kf_dkv_tiled, None, dst_tmem, cute::Tcgen05A::TmemAddr("%r_mma_a"), acc, cute::Tcgen05Kind::F16);
        }
    };
    let emit_kf_ss_dq = |body: &mut Vec<String>, a_reg: &str, b_reg: &str, dst_tmem: &str, bar_reg: &str| {
        body.push(format!("mov.u32 %r_idesc, {idesc_dq:#010x};"));
        let (mut prev_a, mut prev_b) = (None, None);
        for s in 0..8u32 {
            let off = s * 2048;
            let acc = if s == 0 { "%p_acc_zero" } else { "%p_acc_one" };
            super::emit_smem_desc_step(body, ("%rd_desc_a", &mn128_desc_hi), (a_reg, off, prev_a), ("%r_step_a", "%rd_tmp"));
            super::emit_smem_desc_step(body, ("%rd_desc_b", &mn128_desc_hi), (b_reg, off, prev_b), ("%r_step_b", "%rd_tmp"));
            prev_a = Some(off);
            prev_b = Some(off);
            emit_tcgen05_mma_op(body, kf_dq_tiled, None, dst_tmem, cute::Tcgen05A::SmemDesc("%rd_desc_a"), acc, cute::Tcgen05Kind::F16);
        }
        cute::emit_tcgen05_commit(body, 1, None, bar_reg, None);
    };

    let mut body: Vec<String> = Vec::with_capacity(640);
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.extend([
        "mov.u32 %r_tid, %tid.x;".into(),
        "shr.u32 %r_warp, %r_tid, 5;".into(),
        "and.b32 %r_lane, %r_tid, 31;".into(),
        "and.b32 %r_sm_tid, %r_tid, 127;".into(),
        "and.b32 %r_wq, %r_warp, 3;".into(),
        "setp.eq.u32 %p_l0, %r_lane, 0;".into(),
        "setp.eq.u32 %p_w0, %r_tid, 384;".into(),
        "setp.eq.u32 %p_alloc, %r_warp, 0;".into(),
        "mov.u64 %rd_smem, smem_buf;".into(),
        "cvt.u32.u64 %r_smem32, %rd_smem;".into(),
        "ld.param.u32 %r_seq_q, [seq_q];".into(),
        "ld.param.u32 %r_seq_kv, [seq_kv];".into(),
    ]);
    if causal_remap {
        surface::emit_causal_tile_outer_remap_banded(&mut body, 1, 1, false, "%r_bid_kv_blk", bwd_causal_l2_band(spec, 1));
    } else {
        body.push(format!("mov.u32 %r_bid_kv_blk, {};", grid_axis(spec, 'x')));
    }
    body.push("mul.lo.u32 %r_kv_base, %r_bid_kv_blk, 128;".into());
    if causal_remap {
        surface::emit_backward_heads_on(&mut body, spec, "%r_cg_y", "%r_cg_z");
    } else {
        surface::emit_backward_heads(&mut body, spec);
    }
    emit_tile_count(&mut body, spec, threads_per_block, slots_off);
    for &(off, count) in &[
        (kv_bar, 1u32),
        (dk_done_bar, 1),
        (dq_done_bar, 4),
    ] {
        body.push(format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {off}], {count};"));
    }
    for t in 0..2u32 {
        for &(base, count) in &[
            (s_full_off, 1u32),
            (dp_full_off, 1),
            (p_full_off, 4),
            (dq_full_off, 1),
            (dq_empty_off, 4),
        ] {
            body.push(format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {}], {count};", base + 8 * t));
        }
    }
    for st in 0..kf_stages {
        for &(base, count) in &[
            (q_full_off, 1u32),
            (q_empty_off, 1),
            (stats_full_off, 1),
            (stats_empty_off, 4),
        ] {
            body.push(format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {}], {count};", base + 8 * st));
        }
    }
    cute::emit_tmem_alloc(&mut body, 1, "%p_alloc", "L_KF_AFTER_ALLOC", &format!("%r_smem32 + {tmem_slot_off}"), tmem_columns);
    body.extend([
        "fence.proxy.async.shared::cta;".into(),
        "tcgen05.fence::before_thread_sync;".into(),
        "bar.sync 0;".into(),
        "tcgen05.fence::after_thread_sync;".into(),
        format!("ld.shared.u32 %r_tmem_dk, [%r_smem32 + {tmem_slot_off}];"),
        "setp.lt.u32 %p_role, %r_warp, 8;".into(),
        "@%p_role bra L_KF_COMP;".into(),
        "setp.lt.u32 %p_role, %r_warp, 12;".into(),
        "@%p_role bra L_KF_DQ;".into(),
        "setmaxnreg.dec.sync.aligned.u32 40;".into(),
        "setp.eq.u32 %p_role, %r_warp, 12;".into(),
        "@%p_role bra L_KF_LOAD;".into(),
        "setp.eq.u32 %p_role, %r_warp, 13;".into(),
        "@%p_role bra L_KF_MMA;".into(),
        "setp.eq.u32 %p_role, %r_warp, 14;".into(),
        "@%p_role bra L_KF_STATS;".into(),
        "bra L_KF_ROLE_EXIT;".into(),
    ]);

    // ============================================================================================
    // Warp 12 (TMA Load Warp, 40 regs): loads stationary K/V and ringed Q/dO via TMA (decoupled from stats).
    // ============================================================================================
    let kv_tx = k_bytes * 2;
    let q_do_tx = q_bytes * 2;
    body.extend([
        "L_KF_LOAD:".into(),
        "mov.u64 %rd_tmap_k, tmap_k;".into(),
        "cvta.param.u64 %rd_tmap_k, %rd_tmap_k;".into(),
        "mov.u64 %rd_tmap_v, tmap_v;".into(),
        "cvta.param.u64 %rd_tmap_v, %rd_tmap_v;".into(),
        format!("add.u32 %r_k_addr, %r_smem32, {k_off};"),
        format!("add.u32 %r_v_addr, %r_smem32, {v_off};"),
    ]);
    emit_elected_tma_issue(&mut body, "%p_done", "L_KF_KV_ISSUED", true, |body| {
        body.push(format!("add.u32 %r_bar, %r_smem32, {kv_bar};"));
        emit_tma_expect_tx(body, "%r_bar", kv_tx, false);
        emit_tma_tile_atoms_copy(
            body, (MmaDType::Bf16, SwizzleMode::B128), (head_cols, 128),
            ("%r_k_addr", "%rd_tmap_k"), surface::tile_rows(spec, "%r_kv_base", "%r_bid_kv", "%r_kv_head"),
            TmaCopy::Load("%r_bar"),
        );
        emit_tma_tile_atoms_copy(
            body, (MmaDType::Bf16, SwizzleMode::B128), (head_cols, 128),
            ("%r_v_addr", "%rd_tmap_v"), surface::tile_rows(spec, "%r_kv_base", "%r_bid_kv", "%r_kv_head"),
            TmaCopy::Load("%r_bar"),
        );
    });
    body.extend([
        "mov.u64 %rd_tmap_q, tmap_q;".into(),
        "cvta.param.u64 %rd_tmap_q, %rd_tmap_q;".into(),
        "mov.u64 %rd_tmap_do, tmap_do;".into(),
        "cvta.param.u64 %rd_tmap_do, %rd_tmap_do;".into(),
    ]);
    emit_kf_ring_loop(&mut body, spec, (walk_order, kf_stages), "KF_LD", "L_KF_ROLE_EXIT", (q_empty_off, false), |body| {
        body.extend([
            format!("mad.lo.u32 %r_q_addr, %r_stage, {stage_bytes}, %r_smem32;"),
            format!("add.u32 %r_q_addr, %r_q_addr, {q_slots_off};"),
            format!("add.u32 %r_do_addr, %r_q_addr, {q_bytes};"),
        ]);
        emit_elected_tma_issue(body, "%p_done", "L_KF_Q_ISSUED", true, |body| {
            body.extend([
                "mad.lo.u32 %r_bar, %r_stage, 8, %r_smem32;".into(),
                format!("add.u32 %r_bar, %r_bar, {q_full_off};"),
            ]);
            emit_tma_expect_tx(body, "%r_bar", q_do_tx, false);
            emit_tma_tile_atoms_copy(
                body, (MmaDType::Bf16, SwizzleMode::B128), (head_cols, 64),
                ("%r_q_addr", "%rd_tmap_q"), surface::tile_rows(spec, "%r_q", "%r_bid_bh", "%r_q_head"),
                TmaCopy::Load("%r_bar"),
            );
            emit_tma_tile_atoms_copy(
                body, (MmaDType::Bf16, SwizzleMode::B128), (head_cols, 64),
                ("%r_do_addr", "%rd_tmap_do"), surface::tile_rows(spec, "%r_q", "%r_bid_bh", "%r_q_head"),
                TmaCopy::Load("%r_bar"),
            );
        });
    });

    // ============================================================================================
    // Warp 14 (Stats Stager, 40 regs): stages LSE/D/lse_tail into SMEM independently of Q/dO TMA.
    // ============================================================================================
    body.push("L_KF_STATS:".into());
    emit_kf_stats_bases(&mut body, spec);
    emit_kf_ring_loop(&mut body, spec, (walk_order, kf_stages), "KF_ST", "L_KF_ROLE_EXIT", (stats_empty_off, false), |body| {
        emit_kf_stats_stage_load(body, spec, stats_off, stats_full_off, ("%r_q", "%r_bid_bh", "%r_stage"), "KF_LD");
    });

    // ============================================================================================
    // Warp 13 (MMA Warp, 40 regs): lane 0 issues pipelined S^T/dP^T/dV/dK/dQ^T across 2 turns.
    // ============================================================================================
    body.extend([
        "L_KF_MMA:".into(),
        "bar.warp.sync 0xffffffff;".into(),
        "elect.sync _|%p_role, 0xffffffff;".into(),
        "@!%p_role bra L_KF_ROLE_EXIT;".into(),
    ]);
    wait_off(&mut body, kv_bar, "0", "MMA_KV");
    body.extend([
        "setp.eq.u32 %p_done, %r_tiles, 0;".into(),
        "@%p_done bra L_KF_MMA_EMPTY;".into(),
        "setp.lt.u32 %p_acc_zero, %r_tid, 0;".into(),
        "setp.eq.u32 %p_acc_one, %r_tid, %r_tid;".into(),
        "setp.lt.u32 %p_acc_kv, %r_tid, 0;".into(),
        format!("add.u32 %r_k_addr, %r_smem32, {k_off};"),
        format!("add.u32 %r_v_addr, %r_smem32, {v_off};"),
        format!("add.u32 %r_tmem_dv, %r_tmem_dk, {dv_tmem_off};"),
        format!("add.u32 %r_tmem_s0, %r_tmem_dk, {s0_tmem_off};"),
    ]);
    // Prologue: pre-issue S^T & dP^T for Tile 0 (Turn 0) and, if tiles >= 2, Tile 1 (Turn 1).
    for pre in 0..2u32 {
        if pre == 1 {
            body.extend([
                "setp.lt.u32 %p_done, %r_tiles, 2;".into(),
                "@%p_done bra L_KF_MMA_PRE_DONE;".into(),
            ]);
        }
        wait_off(&mut body, q_full_off + 8 * pre, "0", &format!("MMA_PQ{pre}"));
        body.extend([
            format!("add.u32 %r_q_addr, %r_smem32, {};", q_slots_off + pre * stage_bytes),
            format!("add.u32 %r_do_addr, %r_q_addr, {q_bytes};"),
            format!("add.u32 %r_mma_col, %r_tmem_s0, {};", pre * 128),
            format!("add.u32 %r_bar, %r_smem32, {};", s_full_off + 8 * pre),
        ]);
        emit_kf_ss_sq(&mut body, "%r_k_addr", "%r_q_addr", "%r_mma_col", "%r_bar");
        body.extend([
            "add.u32 %r_mma_col, %r_mma_col, 64;".into(),
            format!("add.u32 %r_bar, %r_smem32, {};", dp_full_off + 8 * pre),
        ]);
        emit_kf_ss_sq(&mut body, "%r_v_addr", "%r_do_addr", "%r_mma_col", "%r_bar");
    }
    body.extend([
        "L_KF_MMA_PRE_DONE:".into(),
        "mov.u32 %r_kidx, 0;".into(),
        "mov.u32 %r_turn, 0;".into(),
        "mov.u32 %r_tpar, 0;".into(),
        "mov.u32 %r_stage, 0;".into(),
        "mov.u32 %r_nk_stage, 2;".into(),
        "mov.u32 %r_nk_par, 0;".into(),
        "L_KF_MMA_LOOP:".into(),
        "setp.ge.u32 %p_done, %r_kidx, %r_tiles;".into(),
        "@%p_done bra L_KF_MMA_DONE;".into(),
        "mad.lo.u32 %r_bar, %r_turn, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {p_full_off};"),
    ]);
    wait_cta(&mut body, "%r_bar", "%r_tpar", "MMA_P");
    body.extend([
        "tcgen05.fence::after_thread_sync;".into(),
        "mad.lo.u32 %r_mma_col, %r_turn, 128, %r_tmem_s0;".into(),
        format!("mad.lo.u32 %r_q_addr, %r_stage, {stage_bytes}, %r_smem32;"),
        format!("add.u32 %r_q_addr, %r_q_addr, {q_slots_off};"),
        format!("add.u32 %r_do_addr, %r_q_addr, {q_bytes};"),
    ]);
    emit_kf_ts_dkv(&mut body, "%r_mma_col", "%r_do_addr", "%r_tmem_dv", "%p_acc_kv");
    body.push("add.u32 %r_mma_dp, %r_mma_col, 64;".into());
    emit_kf_ts_dkv(&mut body, "%r_mma_dp", "%r_q_addr", "%r_tmem_dk", "%p_acc_kv");
    // Release Q/dO stage immediately after dV & dK issue (before dQ^T starts).
    body.extend([
        format!("add.u32 %r_step_a, %r_kidx, {kf_stages};"),
        "setp.lt.u32 %p_refill, %r_step_a, %r_tiles;".into(),
        "@!%p_refill bra L_KF_MMA_Q_KEPT;".into(),
        "mad.lo.u32 %r_bar, %r_stage, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {q_empty_off};"),
    ]);
    cute::emit_tcgen05_commit(&mut body, 1, None, "%r_bar", None);
    body.extend([
        "L_KF_MMA_Q_KEPT:".into(),
        "mad.lo.u32 %r_ds_addr, %r_turn, 16384, %r_smem32;".into(),
        format!("add.u32 %r_ds_addr, %r_ds_addr, {ds_off};"),
        "mad.lo.u32 %r_bar, %r_turn, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {dq_full_off};"),
    ]);
    emit_kf_ss_dq(&mut body, "%r_k_addr", "%r_ds_addr", "%r_mma_col", "%r_bar");
    body.extend([
        "setp.eq.u32 %p_acc_kv, %r_tid, %r_tid;".into(),
        // 1-turn-lagged lookahead: issue S^T_{kidx+1} & dP^T_{kidx+1} into `prev_turn = turn ^ 1`
        // once WG 2 has finished draining `dQ^T_{kidx-1}` (already overlapped behind dV/dK/dQ^T of `turn`).
        "setp.eq.u32 %p_done, %r_kidx, 0;".into(),
        "@%p_done bra L_KF_MMA_NEXT;".into(),
        "add.u32 %r_step_a, %r_kidx, 1;".into(),
        "setp.ge.u32 %p_done, %r_step_a, %r_tiles;".into(),
        "@%p_done bra L_KF_MMA_NEXT;".into(),
        "xor.b32 %r_prev_turn, %r_turn, 1;".into(),
        "sub.u32 %r_prev_par, %r_kidx, 1;".into(),
        "shr.u32 %r_prev_par, %r_prev_par, 1;".into(),
        "and.b32 %r_prev_par, %r_prev_par, 1;".into(),
        "mad.lo.u32 %r_bar, %r_prev_turn, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {dq_empty_off};"),
    ]);
    wait_cta(&mut body, "%r_bar", "%r_prev_par", "MMA_DQE");
    body.extend([
        "tcgen05.fence::after_thread_sync;".into(),
        "mad.lo.u32 %r_bar, %r_nk_stage, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {q_full_off};"),
    ]);
    wait_cta(&mut body, "%r_bar", "%r_nk_par", "MMA_NQ");
    body.extend([
        format!("mad.lo.u32 %r_q_addr, %r_nk_stage, {stage_bytes}, %r_smem32;"),
        format!("add.u32 %r_q_addr, %r_q_addr, {q_slots_off};"),
        format!("add.u32 %r_do_addr, %r_q_addr, {q_bytes};"),
        "mad.lo.u32 %r_mma_col, %r_prev_turn, 128, %r_tmem_s0;".into(),
        "mad.lo.u32 %r_bar, %r_prev_turn, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {s_full_off};"),
    ]);
    emit_kf_ss_sq(&mut body, "%r_k_addr", "%r_q_addr", "%r_mma_col", "%r_bar");
    body.extend([
        "add.u32 %r_mma_col, %r_mma_col, 64;".into(),
        "mad.lo.u32 %r_bar, %r_prev_turn, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {dp_full_off};"),
    ]);
    emit_kf_ss_sq(&mut body, "%r_v_addr", "%r_do_addr", "%r_mma_col", "%r_bar");
    emit_kf_advance_ring(&mut body, kf_stages, "%r_nk_stage", "%r_nk_par");
    body.extend([
        "L_KF_MMA_NEXT:".into(),
        "add.u32 %r_kidx, %r_kidx, 1;".into(),
        "xor.b32 %r_turn, %r_turn, 1;".into(),
        "setp.eq.u32 %p_wrap, %r_turn, 0;".into(),
        "@%p_wrap xor.b32 %r_tpar, %r_tpar, 1;".into(),
    ]);
    body.extend([
        "add.u32 %r_stage, %r_stage, 1;".into(),
        format!("setp.eq.u32 %p_wrap, %r_stage, {kf_stages};"),
        "@%p_wrap mov.u32 %r_stage, 0;".into(),
        "bra L_KF_MMA_LOOP;".into(),
        "L_KF_MMA_DONE:".into(),
        format!("add.u32 %r_bar, %r_smem32, {dk_done_bar};"),
    ]);
    cute::emit_tcgen05_commit(&mut body, 1, None, "%r_bar", None);
    body.extend([
        "bra L_KF_ROLE_EXIT;".into(),
        "L_KF_MMA_EMPTY:".into(),
        format!("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_smem32 + {dk_done_bar}];"),
        "L_KF_ROLE_EXIT:".into(),
        "ret;".into(),
    ]);

    // ============================================================================================
    // WG 2 (dQ Reducer, 80 regs, warps 8..12): transposes dQ^T from TMEM into B128 dQ_buf via
    // 8 precomputed bank-conflict-free base regs and fires async `tmap_dq` `TmaCopy::ReduceAdd`.
    // ============================================================================================
    body.extend([
        "L_KF_DQ:".into(),
        "setmaxnreg.dec.sync.aligned.u32 80;".into(),
        "setp.eq.u32 %p_w8, %r_tid, 256;".into(),
        "mov.u64 %rd_tmap_dq, tmap_dq;".into(),
        "cvta.param.u64 %rd_tmap_dq, %rd_tmap_dq;".into(),
        format!("add.u32 %r_dq_addr, %r_smem32, {dq_off};"),
        "shl.b32 %r_tmem_row, %r_wq, 21;".into(),
        "add.u32 %r_tmem_row, %r_tmem_row, %r_tmem_dk;".into(),
        format!("add.u32 %r_tmem_s0, %r_tmem_row, {s0_tmem_off};"),
    ]);
    if head_cols == 128 {
        body.extend([
            "mad.lo.u32 %r_step_a, %r_wq, 8192, %r_dq_addr;".into(),
            "shl.b32 %r_step_b, %r_lane, 2;".into(),
        ]);
        for r in 0..8u32 {
            body.extend([
                format!("xor.b32 %r_swz, %r_step_b, {};", r << 4),
                format!("add.u32 %r_dq_w{r}, %r_step_a, %r_swz;"),
                format!("add.u32 %r_dq_w{r}, %r_dq_w{r}, {};", r * 128),
            ]);
        }
    } else {
        // D=64 Layout F via `.16x256b.x8` (all 32 lanes active, 32 regs/lane covering 16x64):
        //   d = 16*wq + lane/4 + 8*d_half,  q = 8*blk + 2*(lane%4) + q_odd
        //   base `%r_dq_w{2*d_half + q_odd}` = atom_base + q_mod8*128 + ((d_in*4) ^ (q_mod8<<4))
        //   B128 bank `(d_in) ^ (q_mod8<<2)` is bijective across all 32 lanes for every `i`.
        body.extend([
            "shr.u32 %r_step_a, %r_wq, 1;".into(),
            "mad.lo.u32 %r_step_a, %r_step_a, 8192, %r_dq_addr;".into(),
            "and.b32 %r_step_b, %r_wq, 1;".into(),
            "shl.b32 %r_step_b, %r_step_b, 4;".into(),
            "shr.u32 %r_swz, %r_lane, 2;".into(),
            "or.b32 %r_step_b, %r_step_b, %r_swz;".into(),
            "shl.b32 %r_step_b, %r_step_b, 2;".into(),
            "and.b32 %r_p_off, %r_lane, 3;".into(),
            "shl.b32 %r_p_off, %r_p_off, 1;".into(),
        ]);
        for k in 0..4u32 {
            let d_half = k >> 1;
            let q_odd = k & 1;
            let d_reg = if d_half == 0 {
                "%r_step_b"
            } else {
                body.push("add.u32 %r_tmem_col, %r_step_b, 32;".into());
                "%r_tmem_col"
            };
            if q_odd == 0 {
                body.push("mov.u32 %r_swz, %r_p_off;".into());
            } else {
                body.push("add.u32 %r_swz, %r_p_off, 1;".into());
            }
            body.extend([
                "shl.b32 %r_row_swz, %r_swz, 4;".into(),
                format!("xor.b32 %r_row_swz, %r_row_swz, {d_reg};"),
                "shl.b32 %r_swz, %r_swz, 7;".into(),
                format!("add.u32 %r_dq_w{k}, %r_step_a, %r_swz;"),
                format!("add.u32 %r_dq_w{k}, %r_dq_w{k}, %r_row_swz;"),
            ]);
        }
    }
    body.extend([
        "setp.eq.u32 %p_done, %r_tiles, 0;".into(),
        "@%p_done bra L_KF_DQ_EXIT;".into(),
        "mov.u32 %r_kidx, 0;".into(),
        "mov.u32 %r_turn, 0;".into(),
        "mov.u32 %r_tpar, 0;".into(),
        "L_KF_DQ_LOOP:".into(),
        "setp.ge.u32 %p_done, %r_kidx, %r_tiles;".into(),
        "@%p_done bra L_KF_DQ_DRAIN_END;".into(),
        "mad.lo.u32 %r_bar, %r_turn, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {dq_full_off};"),
    ]);
    wait_cta(&mut body, "%r_bar", "%r_tpar", "DQ_FULL");
    body.extend([
        "tcgen05.fence::after_thread_sync;".into(),
        "mad.lo.u32 %r_tmem_s_row, %r_turn, 128, %r_tmem_s0;".into(),
    ]);
    if head_cols == 64 {
        let s_regs: Vec<String> = (0..32u32).map(|i| format!("%f_s{i}")).collect();
        let s_refs: Vec<&str> = s_regs.iter().map(String::as_str).collect();
        // Overlap the single full-warp `.16x256b.x8` TMEM load behind prior TMA `dQ_buf` drain.
        cute::emit_tcgen05_ld(&mut body, cute::Tcgen05LdShape::S16x256b, &s_refs, "%r_tmem_s_row");
    }
    body.extend([
        "setp.eq.u32 %p_done, %r_kidx, 0;".into(),
        "@%p_done bra L_KF_DQ_BUF_READY;".into(),
        "@!%p_w8 bra L_KF_DQ_W0_SKIP;".into(),
        "cp.async.bulk.wait_group.read 0;".into(),
        "L_KF_DQ_W0_SKIP:".into(),
        "barrier.sync 2, 128;".into(),
        "fence.proxy.async.shared::cta;".into(),
        "L_KF_DQ_BUF_READY:".into(),
    ]);
    // Release TMEM immediately after final `tcgen05.wait::ld` (`ReleaseBeforeStore`).
    let emit_kf_dq_release = |body: &mut Vec<String>| {
        body.extend([
            "tcgen05.fence::before_thread_sync;".into(),
            "bar.warp.sync 0xffffffff;".into(),
            "@!%p_l0 bra L_KF_DQ_REL_DONE;".into(),
            "mad.lo.u32 %r_bar, %r_turn, 8, %r_smem32;".into(),
            format!("add.u32 %r_bar, %r_bar, {dq_empty_off};"),
            "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into(),
            "L_KF_DQ_REL_DONE:".into(),
        ]);
    };
    if head_cols == 64 {
        cute::emit_tcgen05_wait_ld(&mut body);
        emit_kf_dq_release(&mut body);
        for i in 0..32u32 {
            let k = i & 3;
            let off = (i >> 2) * 1024;
            if off == 0 {
                body.push(format!("st.shared.f32 [%r_dq_w{k}], %f_s{i};"));
            } else {
                body.push(format!("st.shared.f32 [%r_dq_w{k} + {off}], %f_s{i};"));
            }
        }
    } else {
        let dq_banks = [("%f_s", 0u32), ("%f_dp", 0u32)];
        emit_tmem_ld_issue_at(&mut body, "%r_tmem_s_row", 0, 16, dq_banks[0]);
        for ch in 0..4u32 {
            let (bank, _) = dq_banks[(ch & 1) as usize];
            cute::emit_tcgen05_wait_ld(&mut body);
            if ch + 1 < 4 {
                emit_tmem_ld_issue_at(&mut body, "%r_tmem_s_row", (ch + 1) * 16, 16, dq_banks[((ch + 1) & 1) as usize]);
            } else {
                emit_kf_dq_release(&mut body);
            }
            for i in 0..16u32 {
                let r = i & 7;
                let blk = ch * 2 + (i >> 3);
                let off = blk * 1024;
                body.push(format!("st.shared.f32 [%r_dq_w{r} + {off}], {bank}{i};"));
            }
        }
    }
    body.extend([
        "fence.proxy.async.shared::cta;".into(),
        "barrier.sync 2, 128;".into(),
    ]);
    emit_tile_origin_order(&mut body, spec, "%r_kidx", ("%r_q", "%r_bid_bh", "%r_q_head"), None, walk_order);
    body.push("@!%p_w8 bra L_KF_DQ_NEXT;".into());
    emit_tma_tile_atoms_offset(
        &mut body,
        MmaDType::Tf32,
        SwizzleMode::B128,
        head_cols,
        (64, 64, 64),
        "%r_dq_addr",
        "%rd_tmap_dq",
        None,
        "",
        surface::tile_rows(spec, "%r_q", "%r_bid_bh", "%r_q_head"),
        TmaCopy::ReduceAdd,
    );
    body.extend([
        "cp.async.bulk.commit_group;".into(),
        "L_KF_DQ_NEXT:".into(),
        "add.u32 %r_kidx, %r_kidx, 1;".into(),
        "xor.b32 %r_turn, %r_turn, 1;".into(),
        "setp.eq.u32 %p_wrap, %r_turn, 0;".into(),
        "@%p_wrap xor.b32 %r_tpar, %r_tpar, 1;".into(),
        "bra L_KF_DQ_LOOP;".into(),
        "L_KF_DQ_DRAIN_END:".into(),
        "@!%p_w8 bra L_KF_DQ_W1_SKIP;".into(),
        "cp.async.bulk.wait_group.read 0;".into(),
        "L_KF_DQ_W1_SKIP:".into(),
        "barrier.sync 2, 128;".into(),
        "L_KF_DQ_EXIT:".into(),
        "tcgen05.fence::before_thread_sync;".into(),
        "bar.warp.sync 0xffffffff;".into(),
        format!("@%p_l0 mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_smem32 + {dq_done_bar}];"),
        "ret;".into(),
    ]);

    // ============================================================================================
    // WG 0 & WG 1 (Compute WGs, 192 regs, warps 0..8): ping-pong turns 0 & 1, then dK/dV epilogue.
    // ============================================================================================
    body.extend([
        "L_KF_COMP:".into(),
        "setmaxnreg.inc.sync.aligned.u32 192;".into(),
        "shr.u32 %r_turn, %r_warp, 2;".into(),
        "setp.ne.u32 %p_is_wg1, %r_turn, 0;".into(),
        "add.u32 %r_kv_tok, %r_kv_base, %r_sm_tid;".into(),
        "setp.lt.u32 %p_in_kv, %r_kv_tok, %r_seq_kv;".into(),
        "ld.param.f32 %f_scale, [scale_log2e];".into(),
        format!("mul.f32 %f_scale_ln, %f_scale, {LN2_F32_HEX};"),
    ]);
    if !spec.softcap {
        body.extend([
            "mov.b64 %rd_scale2, {%f_scale, %f_scale};".into(),
            "mov.b64 %rd_scale_ln2, {%f_scale_ln, %f_scale_ln};".into(),
        ]);
    }
    emit_softcap_constants(&mut body, spec);
    emit_smem_ld_addr(
        &mut body, "%r_row_swz", "0", "%r_sm_tid", "0", 128, 128, 128, 0, true, SwizzleMode::B128, "%r_swz",
    );
    body.extend([
        "mad.lo.u32 %r_ds_addr, %r_turn, 16384, %r_smem32;".into(),
        format!("add.u32 %r_ds_addr, %r_ds_addr, {ds_off};"),
        "shl.b32 %r_tmem_row, %r_wq, 21;".into(),
        "add.u32 %r_tmem_dk_row, %r_tmem_row, %r_tmem_dk;".into(),
        format!("add.u32 %r_tmem_dv_row, %r_tmem_dk_row, {dv_tmem_off};"),
        format!("add.u32 %r_tmem_s0, %r_tmem_dk_row, {s0_tmem_off};"),
        "mad.lo.u32 %r_tmem_s_row, %r_turn, 128, %r_tmem_s0;".into(),
        "add.u32 %r_tmem_dp_row, %r_tmem_s_row, 64;".into(),
        "mov.u32 %r_kidx, %r_turn;".into(),
        "mov.u32 %r_tpar, 0;".into(),
        "mov.u32 %r_stage, %r_turn;".into(),
        "mov.u32 %r_par, 0;".into(),
    ]);
    if let AttentionMask::SlidingWindow { window_size } = spec.walk_mask()
        && spec.surface.output_only
        && window_size >= 2
    {
        body.push(format!("add.u32 %r_sg_cut, %r_seq_kv, {};", window_size - 2));
    }
    let emit_kf_tmem_ld = |body: &mut Vec<String>, col_base: u32, bank_off: u32| {
        emit_tmem_ld_issue_at(body, "%r_tmem_s_row", col_base, 16, ("%f_s", bank_off));
        emit_tmem_ld_issue_at(body, "%r_tmem_dp_row", col_base, 16, ("%f_dp", bank_off));
    };

    body.extend([
        "L_KF_COMP_LOOP:".into(),
        "setp.ge.u32 %p_done, %r_kidx, %r_tiles;".into(),
        "@%p_done bra L_KF_EPILOGUE;".into(),
    ]);
    emit_tile_origin_order(&mut body, spec, "%r_kidx", ("%r_q", "%r_bid_bh", "%r_q_head"), None, walk_order);
    body.extend([
        "mad.lo.u32 %r_bar, %r_stage, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {stats_full_off};"),
    ]);
    wait_cta(&mut body, "%r_bar", "%r_par", "COMP_ST");
    body.extend([
        "mad.lo.u32 %r_bar, %r_turn, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {s_full_off};"),
    ]);
    wait_cta(&mut body, "%r_bar", "%r_tpar", "COMP_S");
    body.extend([
        "mad.lo.u32 %r_bar, %r_turn, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {dp_full_off};"),
    ]);
    wait_cta(&mut body, "%r_bar", "%r_tpar", "COMP_DP");
    body.extend([
        "fence.proxy.async.shared::cta;".into(),
        "tcgen05.fence::after_thread_sync;".into(),
        format!("mad.lo.u32 %r_st_addr, %r_stage, {KF_STATS_STAGE_BYTES}, %r_smem32;"),
        format!("add.u32 %r_st_addr, %r_st_addr, {stats_off};"),
    ]);
    emit_kf_64col_vis_mask(&mut body, spec, "%r_q", "%r_q", false);
    emit_kf_tmem_ld(&mut body, 0, 0);
    for ch in 0..4u32 {
        let col_base = ch * 16;
        let cur_off = (ch & 1) * 16;
        emit_kf_stats_preload(&mut body, spec, col_base);
        cute::emit_tcgen05_wait_ld(&mut body);
        if ch + 1 < 4 {
            emit_kf_tmem_ld(&mut body, (ch + 1) * 16, ((ch + 1) & 1) * 16);
        }
        for half in 0..2u32 {
            let reg_off = cur_off + half * 8;
            let col8 = col_base + half * 8;
            let p_dst = half * 4;
            let skip_mask = format!("L_KF_NOMASK_{ch}_{half}");
            emit_kf_8col_alu(&mut body, spec, ex2, "%r_q", reg_off, col8, Some(&skip_mask));
            if half == 0 {
                emit_kf_stats_preload(&mut body, spec, col_base + 8);
            }
            if ch > 0 && half == 0 {
                cute::emit_tcgen05_wait_st(&mut body);
            }
            for p in 0..4u32 {
                body.push(format!("cvt.rn.bf16x2.f32 %r_p{}, %f_p{}, %f_p{};", p_dst + p, p * 2 + 1, p * 2));
                body.push(format!(
                    "cvt.rn.bf16x2.f32 %r_ds{}, %f_s{}, %f_s{};",
                    p_dst + p,
                    reg_off + p * 2 + 1,
                    reg_off + p * 2,
                ));
            }
            if col8 == 0 {
                body.push("add.u32 %r_p_off, %r_ds_addr, %r_row_swz;".into());
            } else {
                body.extend([
                    format!("xor.b32 %r_swz, %r_row_swz, {};", col8 * 2),
                    "add.u32 %r_p_off, %r_ds_addr, %r_swz;".into(),
                ]);
            }
            body.push(format!(
                "st.shared.v4.b32 [%r_p_off], {{{}}};",
                regs_range("%r_ds", p_dst, 4)
            ));
        }
        emit_tmem_st_at(&mut body, "%r_tmem_s_row", ch * 8, 8, "%r_p");
        emit_tmem_st_at(&mut body, "%r_tmem_dp_row", ch * 8, 8, "%r_ds");
    }
    cute::emit_tcgen05_wait_st(&mut body);
    body.extend([
        "fence.proxy.async.shared::cta;".into(),
        "tcgen05.fence::before_thread_sync;".into(),
        "bar.warp.sync 0xffffffff;".into(),
        "@!%p_l0 bra L_KF_COMP_NEXT;".into(),
        "mad.lo.u32 %r_bar, %r_turn, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {p_full_off};"),
        "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into(),
        format!("add.u32 %r_step_a, %r_kidx, {kf_stages};"),
        "setp.lt.u32 %p_refill, %r_step_a, %r_tiles;".into(),
        "@!%p_refill bra L_KF_COMP_NEXT;".into(),
        "mad.lo.u32 %r_bar, %r_stage, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {stats_empty_off};"),
        "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into(),
        "L_KF_COMP_NEXT:".into(),
        "add.u32 %r_kidx, %r_kidx, 2;".into(),
        "xor.b32 %r_tpar, %r_tpar, 1;".into(),
    ]);
    body.extend([
        "add.u32 %r_stage, %r_stage, 2;".into(),
        format!("setp.ge.u32 %p_wrap, %r_stage, {kf_stages};"),
        format!("@%p_wrap sub.u32 %r_stage, %r_stage, {kf_stages};"),
        "@%p_wrap xor.b32 %r_par, %r_par, 1;".into(),
        "bra L_KF_COMP_LOOP;".into(),
    ]);

    // Epilogue: wait all MMA + dQ drain complete, WG 0 drains dK/dV, WG 0 + WG 1 synchronize TMEM free.
    body.push("L_KF_EPILOGUE:".into());
    wait_off(&mut body, dk_done_bar, "0", "EP_DK");
    wait_off(&mut body, dq_done_bar, "0", "EP_DQ");
    body.extend([
        "tcgen05.fence::after_thread_sync;".into(),
        "setp.gt.u32 %p_acc_kv, %r_tiles, 0;".into(),
        "@%p_is_wg1 bra L_KF_EP_WG1;".into(),
    ]);
    emit_gradient_bases(&mut body, spec);
    let atomic_dkv = spec.bwd_gqa_splits() > 1;
    if atomic_dkv {
        body.push("and.pred %p_in_kv, %p_in_kv, %p_acc_kv;".into());
    }
    let store_op = if atomic_dkv { "red.global.add.v4.f32" } else { "st.global.v4.f32" };
    emit_blackwell_tmem_grad_out(
        &mut body,
        spec,
        Side::Key,
        ("%r_tmem_dk_row", "%rd_dk_ptr", "%rd_dk_base"),
        ("%r_kv_tok", "%r_seq_kv"),
        ("%r_bid_kv", "%r_kv_head"),
        spec.head_dim,
        "KF_DK",
        32,
        [("%f_s", 0), ("%f_dp", 0)],
        Some("%p_acc_kv"),
        "%p_in_kv",
        store_op,
        false,
        None,
    );
    let drained = emit_blackwell_tmem_grad_out(
        &mut body,
        spec,
        Side::Key,
        ("%r_tmem_dv_row", "%rd_dv_ptr", "%rd_dv_base"),
        ("%r_kv_tok", "%r_seq_kv"),
        ("%r_bid_kv", "%r_kv_head"),
        spec.value_dim,
        "KF_DV",
        32,
        [("%f_s", 0), ("%f_dp", 0)],
        Some("%p_acc_kv"),
        "%p_in_kv",
        store_op,
        false,
        None,
    );
    let free = vec![
        "L_KF_EP_WG1:".into(),
        "tcgen05.fence::before_thread_sync;".into(),
        "barrier.sync 1, 256;".into(),
        "@!%p_alloc bra L_KF_TMEM_FREED;".into(),
        "tcgen05.fence::after_thread_sync;".into(),
        format!("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r_tmem_dk, {tmem_columns};"),
        "L_KF_TMEM_FREED:".into(),
        "@%p_is_wg1 bra L_KF_EXIT;".into(),
    ];
    body.splice(drained..drained, free);
    body.push("L_KF_EXIT:".into());
    super::emit_pdl_exit(&mut body, spec.uses_pdl, Some("barrier.sync 1, 256;"));

    let mut preds = vec![
        "%p_l0",
        "%p_w0",
        "%p_w8",
        "%p_alloc",
        "%p_role",
        "%p_done",
        "%p_wrap",
        "%p_refill",
        "%p_first_round",
        "%p_acc_zero",
        "%p_acc_one",
        "%p_acc_kv",
        "%p_in_q",
        "%p_in_kv",
        "%p_is_wg1",
        "%p_vm",
        "%p_mask",
        "%p_m2",
        "%p_cyc",
    ];
    if spec.surface.output_only {
        preds.extend(["%p_kv_le1", "%p_any_sg"]);
    }
    let mut u32s = vec![
        "%r_tid",
        "%r_warp",
        "%r_lane",
        "%r_sm_tid",
        "%r_wq",
        "%r_smem32",
        "%r_seq_q",
        "%r_seq_kv",
        "%r_bid_kv_blk",
        "%r_bid_kv",
        "%r_bid_bh",
        "%r_kv_base",
        "%r_kv_tok",
        "%r_q",
        "%r_q0",
        "%r_q_end",
        "%r_q_lim",
        "%r_q_tiles",
        "%r_q_tok",
        "%r_cyc_off",
        "%r_cyc_tmp",
        "%r_tiles",
        "%r_kidx",
        "%r_turn",
        "%r_tpar",
        "%r_prev_turn",
        "%r_prev_par",
        "%r_stage",
        "%r_par",
        "%r_parity",
        "%r_nk_stage",
        "%r_nk_par",
        "%r_bar",
        "%r_k_addr",
        "%r_v_addr",
        "%r_q_addr",
        "%r_do_addr",
        "%r_ds_addr",
        "%r_dq_addr",
        "%r_st_addr",
        "%r_tmem_row",
        "%r_tmem_dk_row",
        "%r_tmem_dv_row",
        "%r_tmem_s0",
        "%r_tmem_s_row",
        "%r_tmem_dp_row",
        "%r_tmem_col",
        "%r_step_a",
        "%r_step_b",
        "%r_row_swz",
        "%r_swz",
        "%r_p_off",
        "%r_vm_lo",
        "%r_vm_hi",
        "%r_vm_t",
        "%r_vm0",
        "%r_vm1",
        "%r_dq_w0",
        "%r_dq_w1",
        "%r_dq_w2",
        "%r_dq_w3",
        "%r_dq_w4",
        "%r_dq_w5",
        "%r_dq_w6",
        "%r_dq_w7",
    ];
    if spec.surface.output_only && matches!(spec.walk_mask(), AttentionMask::SlidingWindow { window_size } if window_size >= 2) {
        u32s.push("%r_sg_cut");
    }
    let mut reg_decls = surface::surface_registers(spec, &["0", "1"]);
    reg_decls.extend(tma_atom_loop_registers());
    reg_decls.extend(surface::causal_grid_remap_registers(causal_remap));
    reg_decls.extend([
        PtxRegDecl::named(PtxType::Pred, &preds),
        PtxRegDecl::bank(PtxType::B32, "%r_p", 8),
        PtxRegDecl::bank(PtxType::B32, "%r_ds", 8),
        // `tcgen05.mma` takes its tensor-memory operand addresses in `.b32` registers.
        PtxRegDecl::named(PtxType::B32, &["%r_tmem_dk", "%r_tmem_dv", "%r_mma_col", "%r_mma_dp", "%r_mma_a", "%r_idesc"]),
        PtxRegDecl::named(PtxType::U32, &u32s),
        PtxRegDecl::named(PtxType::B64, &["%rd_desc_a", "%rd_desc_b"]),
        bwd_tma_u64_regs(&["%rd_tmap_dq", "%rd_dk_ptr", "%rd_dv_ptr", "%rd_vm"]),
    ]);
    reg_decls.extend(kf_compute_f32_regs(spec.softcap, spec.keeps_tail()));
    blackwell_bwd_ptx_kernel(spec, threads_per_block, None, true, reg_decls, body)
}

/// Shared Layout B (`cta_group::2`, `M=128`) 3-WG `dK`/`dV` TMEM epilogue with `ReleaseBeforeStore`
/// cluster sync and `tcgen05.dealloc.cta_group::2`, used by both `pair_bwd` and `Tcgen05PairedKeys64`.
fn emit_pair_dkv_epilogue_and_dealloc(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    tmem_columns: u32,
    tag: &str,
) {
    let atomic_dkv = spec.bwd_gqa_splits() > 1;
    if atomic_dkv {
        body.push("and.pred %p_in_kv, %p_in_kv, %p_acc_kv;".into());
    }
    let store_op = if atomic_dkv { "red.global.add.v4.f32" } else { "st.global.v4.f32" };
    emit_pair_tmem_grad_out(
        body,
        spec,
        Side::Key,
        ("%r_tmem_dk_row", "%rd_dk_ptr", "%rd_dk_base"),
        (("%r_kv_tok", "%r_seq_kv"), ("%r_bid_kv", "%r_kv_head")),
        spec.head_dim,
        32,
        "DK",
        (Some("%p_acc_kv"), "%p_in_kv"),
        store_op,
    );
    let drained = emit_pair_tmem_grad_out(
        body,
        spec,
        Side::Key,
        ("%r_tmem_dv_row", "%rd_dv_ptr", "%rd_dv_base"),
        (("%r_kv_tok", "%r_seq_kv"), ("%r_bid_kv", "%r_kv_head")),
        spec.value_dim,
        32,
        "DV",
        (Some("%p_acc_kv"), "%p_in_kv"),
        store_op,
    );
    let free = vec![
        "fence.proxy.async.shared::cta;".into(),
        "tcgen05.fence::before_thread_sync;".into(),
        "barrier.cluster.arrive.release.aligned;".into(),
        "barrier.cluster.wait.acquire.aligned;".into(),
        "tcgen05.fence::after_thread_sync;".into(),
        format!("@!%p_alloc bra L_{tag}_DEALLOC;"),
        format!("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %r_tmem_dk, {tmem_columns};"),
        format!("L_{tag}_DEALLOC:"),
    ];
    body.splice(drained..drained, free);
    if spec.surface.rope_pullback.is_some_and(|back| back.key) && !atomic_dkv {
        // Recompute `%r_kv_local_base` from `%r_kv_tok - (%r_tid & 63)` in the epilogue so it
        // does not stay live across the entire `L_PK64_COMP_LOOP` (`232`-reg budget at `D=256`).
        body.extend([
            "and.b32 %r_step_a, %r_tid, 63;".into(),
            "sub.u32 %r_kv_local_base, %r_kv_tok, %r_step_a;".into(),
        ]);
    }
    emit_key_rope_pullback_rows(body, spec, !atomic_dkv, 64, "%r_kv_local_base", None, tag);
    super::emit_pdl_exit(body, spec.uses_pdl, Some("barrier.sync 1, 128;"));
}

type PairTmaArg<'a> = (&'a str, (u32, u32, u32, u32), Option<(&'a str, &'a str)>);

fn emit_kf_ring_loop<F: FnMut(&mut Vec<String>)>(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    (walk_order, stages): (TileWalkOrder, u32),
    tag: &str,
    exit_lbl: &str,
    (empty_off, empty_cluster): (u32, bool),
    mut emit_iter: F,
) {
    let scope = if empty_cluster { "cluster" } else { "cta" };
    body.extend([
        "mov.u32 %r_kidx, 0;".into(),
        "mov.u32 %r_stage, 0;".into(),
        "mov.u32 %r_par, 0;".into(),
        format!("L_{tag}_LOOP:"),
        "setp.ge.u32 %p_done, %r_kidx, %r_tiles;".into(),
        format!("@%p_done bra {exit_lbl};"),
    ]);
    emit_tile_origin_order(body, spec, "%r_kidx", ("%r_q", "%r_bid_bh", "%r_q_head"), None, walk_order);
    body.extend([
        format!("setp.lt.u32 %p_first_round, %r_kidx, {stages};"),
        format!("@%p_first_round bra L_{tag}_GO;"),
        "mad.lo.u32 %r_bar, %r_stage, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {empty_off};"),
        "xor.b32 %r_parity, %r_par, 1;".into(),
        format!("L_W_{tag}_E:"),
        format!("mbarrier.try_wait.parity.acquire.{scope}.shared::cta.b64 %p_done, [%r_bar], %r_parity;"),
        format!("@!%p_done bra L_W_{tag}_E;"),
        format!("L_{tag}_GO:"),
    ]);
    emit_iter(body);
    body.push("add.u32 %r_kidx, %r_kidx, 1;".into());
    emit_kf_advance_ring(body, stages, "%r_stage", "%r_par");
    body.push(format!("bra L_{tag}_LOOP;"));
}

/// Blackwell Datacenter (`sm_100a`/`sm_103a`) 3-WG (`384`-thread/CTA) `Tcgen05PairedKeys64` Backward.
///
/// Key-stationary two-pass `dK+dV` over a 2-CTA cluster (`cta_group::2`, Layout B `M=128`, `64` key
/// rows/CTA = `128` key rows/pair, `block_q = 64`, `D, Dv ∈ {128, 256}`, BF16, `B128`, `TURNS = 2`,
/// `stages >= 2`):
/// - WG 0 & WG 1 (`warps 0..8`, `setmaxnreg.inc 232`): 2 ping-pong Compute WGs owning turns `0` & `1`.
///   Reads `S^T = K @ Q^T` & `dP^T = V @ dO^T` (`32` TMEM cols each) in Layout B `.32x32b`, evaluates
///   `P^T` & `dS^T` from SMEM-staged `LSE`/`D`, and writes local `64x64` `B128` `P_t`/`dS_t` with zero
///   cross-CTA `st.shared::cluster` traffic and zero `dQ` atomics.
/// - WG 2 (`warps 8..12`, `setmaxnreg.dec 40`): Warp 8 loads paired `K`/`V` + `Q_row`/`dO_row` TMA
///   (freed right after `S^T`/`dP^T`), Warp 10 loads independent `Q_col`/`dO_col` TMA (freed after `dV`/`dK`),
///   Warp 11 stages `LSE`/`D`/`lse_tail` into SMEM, and CTA 0 Warp 9 issues pipelined `S^T`/`dP^T`
///   lookahead and `dV`/`dK` `cta_group::2` MMAs with multicast commits.
pub(super) fn build_blackwell_paired_keys64_attn_bwd_kernel(
    spec: &AttentionCodegenSpec,
    tmem_columns: u32,
    threads_per_block: u32,
    max_smem_bytes: u32,
) -> PtxKernel {
    let pk_sparse_bits = spec.pk64_sparse_bits();
    let tile_tokens = spec.tile_tokens();
    let half_tokens = tile_tokens / 2;
    let (head_cols, value_cols) = (spec.head_cols(), spec.value_cols());
    let (half_d, half_dv) = (head_cols / 2, value_cols / 2);
    let pk_stages = spec.stages;
    let PairedKeys64SmemLayout {
        hdr: KfHeaderLayout {
            q_full_off, q_empty_off, q_col_full_off, q_col_empty_off,
            stats_full_off, stats_empty_off, tmem_slot_off, slots_off, stats_off, ..
        },
        act_full_off, act_empty_off, stage_kidx_off, q_bits_off,
        k_off, v_off, p_t_off,
        q_slots_off, q_col_slots_off, q_row_bytes, half_stage_bytes, ..
    } = paired_keys64_smem_layout(
        head_cols, value_cols, pk_stages, pk_sparse_bits, tile_tokens, max_smem_bytes,
    )
    .expect("legalized Tcgen05PairedKeys64 SMEM fits");
    let k_bytes = align_up(64 * head_cols * 2, 1024);
    let v_bytes = align_up(64 * value_cols * 2, 1024);

    // Header mbarriers inside `[0 .. 112)` + Layout B TMEM offsets (`dK | dV | Turn 0 | Turn 1`).
    // Splitting `s_full`/`dp_full`, `p_full`/`ds_full`, and `p_empty`/`ds_empty` lets compute WGs
    // start `S -> P` as soon as `K @ Q^T` finishes and publish `P` before `dP` completes, overlapping
    // `dV = P^T @ dO` directly with `dP -> dS` computation.
    let (kv_bar, dk_done_bar) = (0u32, 8u32);
    let (s_full_off, dp_full_off) = (16u32, 32u32);
    let (p_full_off, ds_full_off) = (48u32, 64u32);
    let (p_empty_off, ds_empty_off) = (80u32, 96u32);
    let (dv_tmem_off, s0_tmem_off) = (half_d, half_d + half_dv);
    let (walk_order, causal_remap, ex2) = kf_loop_mode(spec);

    let wait_bar = |body: &mut Vec<String>, bar_reg: &str, par: &str, cluster: bool, tag: &str| {
        let scope = if cluster { "cluster" } else { "cta" };
        body.extend([
            format!("L_PK64_W_{tag}:"),
            format!("mbarrier.try_wait.parity.acquire.{scope}.shared::cta.b64 %p_done, [{bar_reg}], {par};"),
            format!("@!%p_done bra L_PK64_W_{tag};"),
        ]);
    };
    let emit_sdp_pair = |body: &mut Vec<String>,
                         (q_reg, do_reg): (&str, &str),
                         (s_tmem, s_bar): (&str, &str),
                         (qe_stage, refill_k_plus, qe_tag): (Option<&str>, u32, &str)| {
        emit_tcgen05_pair_gemm_mma_only(body, 64, head_cols, false, false, ("%r_smem32", k_off), (q_reg, 0), (s_tmem, 0), "%p_acc_zero");
        cute::emit_tcgen05_commit(body, 2, None, s_bar, Some("%rh_mcast"));
        emit_tcgen05_pair_gemm_mma_only(body, 64, value_cols, false, false, ("%r_smem32", v_off), (do_reg, 0), (s_tmem, 32), "%p_acc_zero");
        body.push(format!("add.u32 %r_bar, {s_bar}, {};", dp_full_off - s_full_off));
        cute::emit_tcgen05_commit(body, 2, None, "%r_bar", Some("%rh_mcast"));
        if pk_sparse_bits {
            if let Some(st_reg) = qe_stage {
                body.extend([
                    format!("mad.lo.u32 %r_bar, {st_reg}, 8, %r_smem32;"),
                    format!("add.u32 %r_bar, %r_bar, {q_empty_off};"),
                ]);
            } else {
                body.push(format!("add.u32 %r_bar, %r_smem32, {q_empty_off};"));
            }
            cute::emit_tcgen05_commit(body, 2, None, "%r_bar", Some("%rh_mcast"));
        } else {
            if let Some(st_reg) = qe_stage {
                body.extend([
                    format!("add.u32 %r_step_a, %r_kidx, {refill_k_plus};"),
                    "setp.lt.u32 %p_refill, %r_step_a, %r_tiles;".into(),
                    format!("@!%p_refill bra L_PK64_MMA_{qe_tag}_SKIP;"),
                    format!("mad.lo.u32 %r_bar, {st_reg}, 8, %r_smem32;"),
                    format!("add.u32 %r_bar, %r_bar, {q_empty_off};"),
                ]);
            } else {
                body.extend([
                    format!("setp.lt.u32 %p_refill, {refill_k_plus}, %r_tiles;"),
                    format!("@!%p_refill bra L_PK64_MMA_{qe_tag}_SKIP;"),
                    format!("add.u32 %r_bar, %r_smem32, {q_empty_off};"),
                ]);
            }
            cute::emit_tcgen05_commit(body, 2, None, "%r_bar", Some("%rh_mcast"));
            body.push(format!("L_PK64_MMA_{qe_tag}_SKIP:"));
        }
    };
    let emit_pair_q_do_tma = |body: &mut Vec<String>,
                              done_lbl: &str,
                              full_off: u32,
                              row_reg: &str,
                              is_col: bool,
                              (q_addr, q_shape, q_col): PairTmaArg<'_>,
                              (do_addr, do_shape, do_col): PairTmaArg<'_>| {
        emit_elected_tma_issue(body, "%p_done", done_lbl, true, |body| {
            body.extend([
                "mad.lo.u32 %r_bar, %r_stage, 8, %r_smem32;".into(),
                format!("add.u32 %r_bar, %r_bar, {full_off};"),
            ]);
            emit_tma_expect_tx(body, "%r_bar", half_stage_bytes, true);
            if spec.packed_heads > 1 {
                let emit_packed = |body: &mut Vec<String>,
                                   (addr, (cols, pitch, _, _), col_off): PairTmaArg<'_>,
                                   map: &str,
                                   sym: &str| {
                    emit_tma_desc(body, map, sym);
                    emit_tma_tile_atoms_rolled(
                        body,
                        (MmaDType::Bf16, SwizzleMode::B128),
                        (cols, pitch, half_tokens, half_tokens),
                        (addr, map),
                        col_off,
                        crate::codegen::tma::TileRows::Tokens { head: "%r_q_head", row: row_reg, batch: "%r_batch" },
                        TmaCopy::PairedLoad("%r_bar"),
                    );
                    if is_col {
                        emit_tma_desc(body, map, sym);
                        body.extend([
                            format!("add.u32 %r_q_hi, {row_reg}, {half_tokens};"),
                            format!("add.u32 %r_tma_row, {addr}, 4096;"),
                        ]);
                        emit_tma_tile_atoms_rolled(
                            body,
                            (MmaDType::Bf16, SwizzleMode::B128),
                            (cols, pitch, half_tokens, half_tokens),
                            ("%r_tma_row", map),
                            col_off,
                            crate::codegen::tma::TileRows::Tokens { head: "%r_q_head", row: "%r_q_hi", batch: "%r_batch" },
                            TmaCopy::PairedLoad("%r_bar"),
                        );
                    }
                };
                emit_packed(body, (q_addr, q_shape, q_col), "%rd_tmap_q", "tmap_q");
                emit_packed(body, (do_addr, do_shape, do_col), "%rd_tmap_do", "tmap_do");
            } else {
                emit_tma_desc(body, "%rd_tmap_q", "tmap_q");
                emit_tma_tile_atoms_rolled(
                    body, (MmaDType::Bf16, SwizzleMode::B128), q_shape,
                    (q_addr, "%rd_tmap_q"), q_col,
                    surface::tile_rows(spec, row_reg, "%r_bid_bh", "%r_q_head"),
                    TmaCopy::PairedLoad("%r_bar"),
                );
                emit_tma_desc(body, "%rd_tmap_do", "tmap_do");
                emit_tma_tile_atoms_rolled(
                    body, (MmaDType::Bf16, SwizzleMode::B128), do_shape,
                    (do_addr, "%rd_tmap_do"), do_col,
                    surface::tile_rows(spec, row_reg, "%r_bid_bh", "%r_q_head"),
                    TmaCopy::PairedLoad("%r_bar"),
                );
            }
        });
    };

    let mut body: Vec<String> = Vec::with_capacity(760);
    emit_pair_init(&mut body, spec, 256);
    for &(off, cnt) in &[(kv_bar, 1u32), (dk_done_bar, 1)] {
        body.push(format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {off}], {cnt};"));
    }
    for t in 0..2u32 {
        body.extend([
            format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {}], 1;", s_full_off + 8 * t),
            format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {}], 1;", dp_full_off + 8 * t),
            format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {}], 8;", p_full_off + 8 * t),
            format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {}], 8;", ds_full_off + 8 * t),
            format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {}], 1;", p_empty_off + 8 * t),
            format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {}], 1;", ds_empty_off + 8 * t),
        ]);
    }
    if pk_sparse_bits {
        body.extend([
            "mov.u32 %r_ctarank, %cluster_ctarank;".into(),
            "and.b32 %r_rank, %r_ctarank, 1;".into(),
            "setp.eq.u32 %p_leader, %r_rank, 0;".into(),
            "not.pred %p_wrap, %p_leader;".into(),
            "and.pred %p_done, %p_w0, %p_leader;".into(),
            "and.pred %p_refill, %p_w0, %p_wrap;".into(),
        ]);
        for st in 0..pk_stages {
            body.extend([
                format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {}], 1;", act_full_off + 8 * st),
                format!("@%p_done mbarrier.init.shared::cta.b64 [%r_smem32 + {}], 7;", act_empty_off + 8 * st),
                format!("@%p_refill mbarrier.init.shared::cta.b64 [%r_smem32 + {}], 6;", act_empty_off + 8 * st),
            ]);
        }
    }
    for st in 0..pk_stages {
        body.extend([
            format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {}], 1;", q_full_off + 8 * st),
            format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {}], 1;", q_empty_off + 8 * st),
            format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {}], 1;", q_col_full_off + 8 * st),
            format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {}], 1;", q_col_empty_off + 8 * st),
            format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {}], 1;", stats_full_off + 8 * st),
            format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {}], 4;", stats_empty_off + 8 * st),
        ]);
    }
    cute::emit_tmem_alloc(&mut body, 2, "%p_alloc", "L_PK64_AFTER_ALLOC", &format!("%r_smem32 + {tmem_slot_off}"), tmem_columns);
    body.extend([
        "fence.mbarrier_init.release.cluster;".into(),
        "fence.proxy.async.shared::cta;".into(),
        "tcgen05.fence::before_thread_sync;".into(),
        "barrier.cluster.arrive.release.aligned;".into(),
        "barrier.cluster.wait.acquire.aligned;".into(),
        "tcgen05.fence::after_thread_sync;".into(),
        format!("ld.shared.u32 %r_tmem_dk, [%r_smem32 + {tmem_slot_off}];"),
    ]);
    emit_pair_heads(&mut body, spec, causal_remap, 288, false, true);
    if pk_sparse_bits {
        surface::emit_span_bound_pointers(&mut body, spec);
    }
    emit_tile_count(&mut body, spec, threads_per_block, slots_off);
    body.extend([
        "setp.lt.u32 %p_role, %r_warp, 8;".into(),
        "@%p_role bra L_PK64_COMP;".into(),
        "setmaxnreg.dec.sync.aligned.u32 40;".into(),
        "setp.eq.u32 %p_role, %r_warp, 8;".into(),
        "@%p_role bra L_PK64_LOAD;".into(),
        "setp.eq.u32 %p_role, %r_warp, 10;".into(),
        "@%p_role bra L_PK64_LOAD_COL;".into(),
        "setp.eq.u32 %p_role, %r_warp, 11;".into(),
        "@%p_role bra L_PK64_LOAD_STATS;".into(),
        "bra L_PK64_MMA;".into(),
    ]);

    // ---- Producer Load Warp (K/V + Q_row/dO_row TMA Loader, BOTH CTAs, 40 regs) ----
    body.extend([
        "L_PK64_LOAD:".into(),
        "setp.eq.u32 %p_done, %r_tiles, 0;".into(),
        "@%p_done bra L_PK64_ROLE_EXIT;".into(),
        "mad.lo.u32 %r_kv_local_base, %r_rank, 64, %r_kv_base;".into(),
    ]);
    emit_elected_tma_issue(&mut body, "%p_done", "L_PK64_KV_ISSUED", true, |body| {
        body.extend([
            format!("add.u32 %r_k_addr, %r_smem32, {k_off};"),
            format!("add.u32 %r_v_addr, %r_smem32, {v_off};"),
            format!("add.u32 %r_bar, %r_smem32, {kv_bar};"),
        ]);
        emit_tma_expect_tx(body, "%r_bar", k_bytes + v_bytes, true);
        emit_tma_desc(body, "%rd_tmap_k", "tmap_k");
        emit_tma_tile_atoms_copy(
            body, (MmaDType::Bf16, SwizzleMode::B128), (head_cols, 64),
            ("%r_k_addr", "%rd_tmap_k"), surface::tile_rows(spec, "%r_kv_local_base", "%r_bid_kv", "%r_kv_head"),
            TmaCopy::PairedLoad("%r_bar"),
        );
        emit_tma_desc(body, "%rd_tmap_v", "tmap_v");
        emit_tma_tile_atoms_copy(
            body, (MmaDType::Bf16, SwizzleMode::B128), (value_cols, 64),
            ("%r_v_addr", "%rd_tmap_v"), surface::tile_rows(spec, "%r_kv_local_base", "%r_bid_kv", "%r_kv_head"),
            TmaCopy::PairedLoad("%r_bar"),
        );
    });
    if pk_sparse_bits {
        // Sparse-bits Warp 8 (40-reg budget): hoist span-bound and key-bit pointers into a tight
        // `L_PK64_FAST_SCAN` loop (dead across TMA issue to stay 0 B spill under `setmaxnreg 40`).
        // When `bwd_gqa_group == 1` and `tile_tokens < 32` divides 32 (e.g. `packed_heads=8`,
        // `tile_tokens=8`), all 32 lanes scan `batch = 32 / tile_tokens` consecutive Q-tiles in
        // one coalesced 128B pass and skip empty 32-token batches in a single ballot.
        let batch = if spec.bwd_gqa_group() == 1 && tile_tokens < 32 && 32u32.is_multiple_of(tile_tokens) {
            32 / tile_tokens
        } else {
            1
        };
        let q_iters = if batch > 1 { 1 } else { tile_tokens.div_ceil(32) };
        let q_bits_stage_bytes = tile_tokens * 8;
        let emit_scan_bits_lane = |body: &mut Vec<String>, qi: u32| {
            body.extend([
                "mul.wide.u32 %rd_sf, %r_q_tok, 4;".into(),
                "add.u64 %rd_sf_ptr, %rd_sf_start, %rd_sf;".into(),
                "ld.global.u32 %r_bt_lo, [%rd_sf_ptr];".into(),
                "max.s32 %r_bt_lo, %r_bt_lo, 0;".into(),
                "add.u64 %rd_sf_ptr, %rd_sf_end, %rd_sf;".into(),
                "ld.global.u32 %r_bt_hi, [%rd_sf_ptr];".into(),
                "max.s32 %r_bt_hi, %r_bt_hi, 0;".into(),
                "min.u32 %r_bt_hi, %r_bt_hi, %r_seq_kv;".into(),
            ]);
            match spec.walk_mask() {
                AttentionMask::Full => {}
                AttentionMask::Causal => {
                    body.extend([
                        "add.u32 %r_step_b, %r_q_tok, 1;".into(),
                        "min.u32 %r_bt_hi, %r_bt_hi, %r_step_b;".into(),
                    ]);
                }
                AttentionMask::SlidingWindow { window_size } => {
                    body.extend([
                        "add.u32 %r_step_b, %r_q_tok, 1;".into(),
                        "min.u32 %r_bt_hi, %r_bt_hi, %r_step_b;".into(),
                        format!("sub.u32 %r_step_a, %r_step_b, {window_size};"),
                        format!("setp.lt.u32 %p_m2, %r_step_b, {window_size};"),
                        "selp.u32 %r_step_a, 0, %r_step_a, %p_m2;".into(),
                        "max.u32 %r_bt_lo, %r_bt_lo, %r_step_a;".into(),
                    ]);
                }
            }
            body.extend([
                "mul.wide.u32 %rd_bt_ptr, %r_bt_w0, %r_seq_q;".into(),
                "cvt.u64.u32 %rd_sf, %r_q_tok;".into(),
                "add.u64 %rd_bt_ptr, %rd_bt_ptr, %rd_sf;".into(),
                "shl.b64 %rd_bt_ptr, %rd_bt_ptr, 2;".into(),
                "add.u64 %rd_bt_ptr, %rd_sf_bits, %rd_bt_ptr;".into(),
            ]);
            for w in 0..4u32 {
                let k0_off = w * 32;
                let k1_off = (w + 1) * 32;
                if k0_off == 0 {
                    body.push("mov.u32 %r_vm_lo, %r_kv_base;".into());
                } else {
                    body.push(format!("add.u32 %r_vm_lo, %r_kv_base, {k0_off};"));
                }
                body.extend([
                    format!("add.u32 %r_vm_hi, %r_kv_base, {k1_off};"),
                    "max.u32 %r_step_a, %r_bt_lo, %r_vm_lo;".into(),
                    "min.u32 %r_step_b, %r_bt_hi, %r_vm_hi;".into(),
                    "setp.lt.u32 %p_mask, %r_step_a, %r_step_b;".into(),
                    "sub.u32 %r_vm_t, %r_step_b, %r_step_a;".into(),
                    "selp.u32 %r_vm_t, %r_vm_t, 1, %p_mask;".into(),
                    "sub.u32 %r_vm_t, 32, %r_vm_t;".into(),
                    "shr.u32 %r_bt_rm, 0xFFFFFFFF, %r_vm_t;".into(),
                    "sub.u32 %r_step_a, %r_step_a, %r_vm_lo;".into(),
                    "selp.u32 %r_step_a, %r_step_a, 0, %p_mask;".into(),
                    "shl.b32 %r_bt_rm, %r_bt_rm, %r_step_a;".into(),
                    "selp.u32 %r_bt_rm, %r_bt_rm, 0, %p_mask;".into(),
                    format!("add.u32 %r_step_a, %r_bt_w0, {w};"),
                    "setp.lt.u32 %p_m2, %r_step_a, %r_sf_words;".into(),
                    "and.pred %p_m2, %p_m2, %p_mask;".into(),
                    "mov.u32 %r_bt_bw, 0;".into(),
                    "@%p_m2 ld.global.u32 %r_bt_bw, [%rd_bt_ptr];".into(),
                    "and.b32 %r_bt_bw, %r_bt_bw, %r_bt_rm;".into(),
                    "or.b32 %r_bt_any, %r_bt_any, %r_bt_bw;".into(),
                ]);
                match w {
                    0 => body.push(format!("@%p_leader mov.u32 %r_bt_s{qi}_0, %r_bt_bw;")),
                    1 => body.push(format!("@%p_leader mov.u32 %r_bt_s{qi}_1, %r_bt_bw;")),
                    2 => body.push(format!("@!%p_leader mov.u32 %r_bt_s{qi}_0, %r_bt_bw;")),
                    3 => body.push(format!("@!%p_leader mov.u32 %r_bt_s{qi}_1, %r_bt_bw;")),
                    _ => unreachable!(),
                }
                if w < 3 {
                    body.extend([
                        "mul.wide.u32 %rd_sf, %r_seq_q, 4;".into(),
                        "add.u64 %rd_bt_ptr, %rd_bt_ptr, %rd_sf;".into(),
                    ]);
                }
            }
        };
        let emit_publish_active_tile = |body: &mut Vec<String>, emit_store_bits: &mut dyn FnMut(&mut Vec<String>)| {
            body.extend([
                format!("setp.lt.u32 %p_first_round, %r_act_cnt, {pk_stages};"),
                "@%p_first_round bra L_PK64_LD_R_GO;".into(),
                "mad.lo.u32 %r_bar, %r_stage, 8, %r_smem32;".into(),
                format!("add.u32 %r_bar, %r_bar, {act_empty_off};"),
                "xor.b32 %r_parity, %r_par, 1;".into(),
            ]);
            wait_bar(body, "%r_bar", "%r_parity", false, "LD_R_AE");
            body.extend([
                "mad.lo.u32 %r_bar, %r_stage, 8, %r_smem32;".into(),
                format!("add.u32 %r_bar, %r_bar, {q_empty_off};"),
            ]);
            wait_bar(body, "%r_bar", "%r_parity", true, "LD_R_E");
            body.extend([
                "L_PK64_LD_R_GO:".into(),
                "shl.b32 %r_step_a, %r_stage, 2;".into(),
                "add.u32 %r_step_a, %r_step_a, %r_smem32;".into(),
                format!("@%p_l0 st.shared.u32 [%r_step_a + {stage_kidx_off}], %r_kidx;"),
                format!("mad.lo.u32 %r_qb_addr, %r_stage, {q_bits_stage_bytes}, %r_smem32;"),
                format!("add.u32 %r_qb_addr, %r_qb_addr, {q_bits_off};"),
            ]);
            emit_store_bits(body);
            body.extend([
                "bar.warp.sync 0xffffffff;".into(),
                "@!%p_l0 bra L_PK64_LD_R_AF_DONE;".into(),
                "mad.lo.u32 %r_bar, %r_stage, 8, %r_smem32;".into(),
                format!("add.u32 %r_bar, %r_bar, {act_full_off};"),
                "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into(),
                "L_PK64_LD_R_AF_DONE:".into(),
                format!("mad.lo.u32 %r_load_q, %r_rank, {half_tokens}, %r_q;"),
                format!("mad.lo.u32 %r_q_addr, %r_stage, {half_stage_bytes}, %r_smem32;"),
                format!("add.u32 %r_q_addr, %r_q_addr, {q_slots_off};"),
                format!("add.u32 %r_do_addr, %r_q_addr, {q_row_bytes};"),
            ]);
            emit_pair_q_do_tma(
                body,
                "L_PK64_QR_ISSUED",
                q_full_off,
                "%r_load_q",
                false,
                ("%r_q_addr", (head_cols, 32, 32, 32), None),
                ("%r_do_addr", (value_cols, 32, 32, 32), None),
            );
            body.push("add.u32 %r_act_cnt, %r_act_cnt, 1;".into());
            emit_kf_advance_ring(body, pk_stages, "%r_stage", "%r_par");
        };
        body.extend([
            "mov.u32 %r_kidx, 0;".into(),
            "mov.u32 %r_act_cnt, 0;".into(),
            "mov.u32 %r_stage, 0;".into(),
            "mov.u32 %r_par, 0;".into(),
            "shr.u32 %r_bt_w0, %r_kv_base, 5;".into(),
            "L_PK64_LD_R_LOOP:".into(),
            "setp.ge.u32 %p_done, %r_kidx, %r_tiles;".into(),
            "@%p_done bra L_PK64_LD_R_FIN;".into(),
        ]);
        surface::emit_span_bound_pointers(&mut body, spec);
        surface::emit_span_bit_pointers(&mut body, spec);
        body.push("L_PK64_FAST_SCAN:".into());
        if batch > 1 {
            let sub_mask = (1u32 << tile_tokens) - 1;
            body.extend([
                format!("mad.lo.u32 %r_q, %r_kidx, {tile_tokens}, %r_q0;"),
                "mov.u32 %r_bt_any, 0;".into(),
                "mov.u32 %r_bt_s0_0, 0;".into(),
                "mov.u32 %r_bt_s0_1, 0;".into(),
                "add.u32 %r_q_tok, %r_q, %r_lane;".into(),
                "setp.lt.u32 %p_in_q, %r_q_tok, %r_seq_q;".into(),
                "sub.u32 %r_step_a, %r_tiles, %r_kidx;".into(),
                format!("mul.lo.u32 %r_step_a, %r_step_a, {tile_tokens};"),
                "setp.lt.u32 %p_bt_ok, %r_lane, %r_step_a;".into(),
                "and.pred %p_in_q, %p_in_q, %p_bt_ok;".into(),
                "@!%p_in_q bra L_PK64_SC_SK_0;".into(),
            ]);
            emit_scan_bits_lane(&mut body, 0);
            body.extend([
                "L_PK64_SC_SK_0:".into(),
                "setp.ne.u32 %p_done, %r_bt_any, 0;".into(),
                "vote.sync.ballot.b32 %r_bt_any, %p_done, 0xffffffff;".into(),
                "setp.eq.u32 %p_done, %r_bt_any, 0;".into(),
                "@!%p_done bra L_PK64_LD_R_HIT;".into(),
                format!("add.u32 %r_kidx, %r_kidx, {batch};"),
                "setp.lt.u32 %p_done, %r_kidx, %r_tiles;".into(),
                "@%p_done bra L_PK64_FAST_SCAN;".into(),
                "bra L_PK64_LD_R_FIN;".into(),
                "L_PK64_LD_R_HIT:".into(),
            ]);
            if spec.packed_heads > 1 {
                body.extend([
                    format!("mul.lo.u32 %r_q_head, %r_kv_head, {};", spec.gqa_ratio),
                    format!("mad.lo.u32 %r_bid_bh, %r_batch, {}, %r_q_head;", spec.surface.heads),
                ]);
            } else {
                let kv_base = if spec.bwd_gqa_splits() > 1 { "%r_bid_dkv" } else { "%r_bid_kv" };
                body.push(format!("mov.u32 %r_bid_bh, {kv_base};"));
                if spec.reads_rows() {
                    body.extend([
                        format!("mul.lo.u32 %r_q_head, %r_batch, {};", spec.surface.heads),
                        "sub.u32 %r_q_head, %r_bid_bh, %r_q_head;".into(),
                    ]);
                }
            }
            body.extend([
                "mov.u32 %r_bt_lo, 0;".into(),
                "L_PK64_SUB_LOOP:".into(),
                format!("and.b32 %r_step_a, %r_bt_any, 0x{sub_mask:X};"),
                "setp.eq.u32 %p_done, %r_step_a, 0;".into(),
                "@%p_done bra L_PK64_SUB_SKIP;".into(),
            ]);
            emit_publish_active_tile(&mut body, &mut |body| {
                body.extend([
                    "sub.u32 %r_step_a, %r_lane, %r_bt_lo;".into(),
                    format!("setp.lt.u32 %p_bt_ok, %r_step_a, {tile_tokens};"),
                    "selp.u32 %r_step_a, %r_step_a, 0, %p_bt_ok;".into(),
                    "shl.b32 %r_step_a, %r_step_a, 3;".into(),
                    "add.u32 %r_qb_addr, %r_qb_addr, %r_step_a;".into(),
                    "@%p_bt_ok st.shared.v2.u32 [%r_qb_addr], {%r_bt_s0_0, %r_bt_s0_1};".into(),
                ]);
            });
            body.extend([
                "L_PK64_SUB_SKIP:".into(),
                "add.u32 %r_kidx, %r_kidx, 1;".into(),
                format!("add.u32 %r_q, %r_q, {tile_tokens};"),
                format!("add.u32 %r_bt_lo, %r_bt_lo, {tile_tokens};"),
                format!("shr.u32 %r_bt_any, %r_bt_any, {tile_tokens};"),
                "setp.lt.u32 %p_done, %r_bt_lo, 32;".into(),
                "@%p_done bra L_PK64_SUB_LOOP;".into(),
                "bra L_PK64_LD_R_LOOP;".into(),
                "L_PK64_LD_R_FIN:".into(),
            ]);
        } else {
            emit_tile_origin_order(&mut body, spec, "%r_kidx", ("%r_q", "%r_bid_bh", "%r_q_head"), None, walk_order);
            body.push("mov.u32 %r_bt_any, 0;".into());
            for qi in 0..q_iters {
                let off_q = qi * 32;
                body.extend([
                    format!("mov.u32 %r_bt_s{qi}_0, 0;"),
                    format!("mov.u32 %r_bt_s{qi}_1, 0;"),
                ]);
                if off_q == 0 {
                    body.push("mov.u32 %r_step_a, %r_lane;".into());
                } else {
                    body.push(format!("add.u32 %r_step_a, %r_lane, {off_q};"));
                }
                body.extend([
                    "add.u32 %r_q_tok, %r_q, %r_step_a;".into(),
                    "setp.lt.u32 %p_in_q, %r_q_tok, %r_seq_q;".into(),
                ]);
                if tile_tokens < (qi + 1) * 32 {
                    body.extend([
                        format!("setp.lt.u32 %p_bt_ok, %r_step_a, {tile_tokens};"),
                        "and.pred %p_in_q, %p_in_q, %p_bt_ok;".into(),
                    ]);
                }
                body.push(format!("@!%p_in_q bra L_PK64_SC_SK_{qi};"));
                emit_scan_bits_lane(&mut body, qi);
                body.push(format!("L_PK64_SC_SK_{qi}:"));
            }
            body.extend([
                "setp.ne.u32 %p_done, %r_bt_any, 0;".into(),
                "vote.sync.ballot.b32 %r_bt_any, %p_done, 0xffffffff;".into(),
                "setp.eq.u32 %p_done, %r_bt_any, 0;".into(),
                "@!%p_done bra L_PK64_LD_R_HIT;".into(),
                "add.u32 %r_kidx, %r_kidx, 1;".into(),
                "setp.lt.u32 %p_done, %r_kidx, %r_tiles;".into(),
                "@%p_done bra L_PK64_FAST_SCAN;".into(),
                "bra L_PK64_LD_R_FIN;".into(),
                "L_PK64_LD_R_HIT:".into(),
            ]);
            emit_publish_active_tile(&mut body, &mut |body| {
                body.extend([
                    "shl.b32 %r_step_a, %r_lane, 3;".into(),
                    "add.u32 %r_qb_addr, %r_qb_addr, %r_step_a;".into(),
                ]);
                for qi in 0..q_iters {
                    let off_q = qi * 32;
                    if tile_tokens < (qi + 1) * 32 {
                        body.extend([
                            format!("add.u32 %r_step_a, %r_lane, {off_q};"),
                            format!("setp.lt.u32 %p_bt_ok, %r_step_a, {tile_tokens};"),
                            format!("@%p_bt_ok st.shared.v2.u32 [%r_qb_addr + {}], {{%r_bt_s{qi}_0, %r_bt_s{qi}_1}};", off_q * 8),
                        ]);
                    } else {
                        body.push(format!(
                            "st.shared.v2.u32 [%r_qb_addr + {}], {{%r_bt_s{qi}_0, %r_bt_s{qi}_1}};",
                            off_q * 8
                        ));
                    }
                }
            });
            body.extend([
                "add.u32 %r_kidx, %r_kidx, 1;".into(),
                "bra L_PK64_LD_R_LOOP;".into(),
                "L_PK64_LD_R_FIN:".into(),
            ]);
        }
        // Publish 2 sentinel slots (`0xFFFFFFFF`) so both ping-pong Compute WGs and all consumers exit cleanly.
        for s_idx in 0..2u32 {
            body.extend([
                format!("setp.lt.u32 %p_first_round, %r_act_cnt, {pk_stages};"),
                format!("@%p_first_round bra L_PK64_SENT_{s_idx};"),
                "mad.lo.u32 %r_bar, %r_stage, 8, %r_smem32;".into(),
                format!("add.u32 %r_bar, %r_bar, {act_empty_off};"),
                "xor.b32 %r_parity, %r_par, 1;".into(),
            ]);
            wait_bar(&mut body, "%r_bar", "%r_parity", false, &format!("SENT_AE_{s_idx}"));
            body.extend([
                format!("L_PK64_SENT_{s_idx}:"),
                "shl.b32 %r_step_a, %r_stage, 2;".into(),
                "add.u32 %r_step_a, %r_step_a, %r_smem32;".into(),
                "mov.u32 %r_step_b, 0xFFFFFFFF;".into(),
                format!("@%p_l0 st.shared.u32 [%r_step_a + {stage_kidx_off}], %r_step_b;"),
                "bar.warp.sync 0xffffffff;".into(),
                format!("@!%p_l0 bra L_PK64_SENT_D_{s_idx};"),
                "mad.lo.u32 %r_bar, %r_stage, 8, %r_smem32;".into(),
                format!("add.u32 %r_bar, %r_bar, {act_full_off};"),
                "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into(),
                format!("L_PK64_SENT_D_{s_idx}:"),
            ]);
            if s_idx == 0 {
                body.push("add.u32 %r_act_cnt, %r_act_cnt, 1;".into());
                emit_kf_advance_ring(&mut body, pk_stages, "%r_stage", "%r_par");
            }
        }
        body.push("bra L_PK64_ROLE_EXIT;".into());
    } else {
        emit_kf_ring_loop(&mut body, spec, (walk_order, pk_stages), "PK64_LD_R", "L_PK64_ROLE_EXIT", (q_empty_off, true), |body| {
            body.extend([
                format!("mad.lo.u32 %r_load_q, %r_rank, {half_tokens}, %r_q;"),
                format!("mad.lo.u32 %r_q_addr, %r_stage, {half_stage_bytes}, %r_smem32;"),
                format!("add.u32 %r_q_addr, %r_q_addr, {q_slots_off};"),
                format!("add.u32 %r_do_addr, %r_q_addr, {q_row_bytes};"),
            ]);
            emit_pair_q_do_tma(
                body,
                "L_PK64_QR_ISSUED",
                q_full_off,
                "%r_load_q",
                false,
                ("%r_q_addr", (head_cols, 32, 32, 32), None),
                ("%r_do_addr", (value_cols, 32, 32, 32), None),
            );
        });
    }

    let emit_sparse_consumer_loop = |body: &mut Vec<String>,
                                     tag: &str,
                                     (empty_off, empty_cluster): (u32, bool),
                                     emit_body: &mut dyn FnMut(&mut Vec<String>)| {
        body.extend([
            "mov.u32 %r_act_cnt, 0;".into(),
            "mov.u32 %r_stage, 0;".into(),
            "mov.u32 %r_par, 0;".into(),
            format!("L_PK64_{tag}_LOOP:"),
            "mad.lo.u32 %r_bar, %r_stage, 8, %r_smem32;".into(),
            format!("add.u32 %r_bar, %r_bar, {act_full_off};"),
        ]);
        wait_bar(body, "%r_bar", "%r_par", false, &format!("{tag}_AF"));
        body.extend([
            "shl.b32 %r_step_a, %r_stage, 2;".into(),
            "add.u32 %r_step_a, %r_step_a, %r_smem32;".into(),
            format!("ld.shared.u32 %r_kidx, [%r_step_a + {stage_kidx_off}];"),
            "setp.eq.u32 %p_done, %r_kidx, 0xFFFFFFFF;".into(),
            "@%p_done bra L_PK64_ROLE_EXIT;".into(),
            // Release `act_empty[stage]` as soon as `stage_kidx[stage]` is latched in `%r_kidx`
            // so Warp 8 can scan ahead and overlap `Q_row[k+2]` TMA behind `stats`/`Q_col` waits.
            "bar.warp.sync 0xffffffff;".into(),
            format!("@!%p_l0 bra L_PK64_{tag}_AE_DONE;"),
            "mad.lo.u32 %r_bar, %r_stage, 8, %r_smem32;".into(),
            format!("add.u32 %r_bar, %r_bar, {act_empty_off};"),
            "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into(),
            format!("L_PK64_{tag}_AE_DONE:"),
            format!("setp.lt.u32 %p_first_round, %r_act_cnt, {pk_stages};"),
            format!("@%p_first_round bra L_PK64_{tag}_GO;"),
            "mad.lo.u32 %r_bar, %r_stage, 8, %r_smem32;".into(),
            format!("add.u32 %r_bar, %r_bar, {empty_off};"),
            "xor.b32 %r_parity, %r_par, 1;".into(),
        ]);
        wait_bar(body, "%r_bar", "%r_parity", empty_cluster, &format!("{tag}_E"));
        body.push(format!("L_PK64_{tag}_GO:"));
        emit_tile_origin_order(body, spec, "%r_kidx", ("%r_q", "%r_bid_bh", "%r_q_head"), None, walk_order);
        emit_body(body);
        body.push("add.u32 %r_act_cnt, %r_act_cnt, 1;".into());
        emit_kf_advance_ring(body, pk_stages, "%r_stage", "%r_par");
        body.push(format!("bra L_PK64_{tag}_LOOP;"));
    };

    // ---- Warp 10 (Q_col/dO_col TMA Loader, BOTH CTAs, 40 regs): independent dV/dK ring ----
    body.extend([
        "L_PK64_LOAD_COL:".into(),
        "setp.eq.u32 %p_done, %r_tiles, 0;".into(),
        "@%p_done bra L_PK64_ROLE_EXIT;".into(),
        format!("mul.lo.u32 %r_k_col_base, %r_rank, {half_d};"),
    ]);
    let v_col_reg = if half_dv == half_d {
        "%r_k_col_base"
    } else {
        body.push(format!("mul.lo.u32 %r_v_col_base, %r_rank, {half_dv};"));
        "%r_v_col_base"
    };
    let mut emit_col_tma = |body: &mut Vec<String>| {
        body.extend([
            format!("mad.lo.u32 %r_q_col_addr, %r_stage, {half_stage_bytes}, %r_smem32;"),
            format!("add.u32 %r_q_col_addr, %r_q_col_addr, {q_col_slots_off};"),
            format!("add.u32 %r_do_col_addr, %r_q_col_addr, {q_row_bytes};"),
        ]);
        emit_pair_q_do_tma(
            body,
            "L_PK64_QC_ISSUED",
            q_col_full_off,
            "%r_q",
            true,
            ("%r_q_col_addr", (half_d, 64, 64, 32), Some(("%r_k_col_base", "%r_tma_col"))),
            ("%r_do_col_addr", (half_dv, 64, 64, 32), Some((v_col_reg, "%r_tma_col"))),
        );
    };
    if pk_sparse_bits {
        emit_sparse_consumer_loop(&mut body, "LD_C", (q_col_empty_off, true), &mut emit_col_tma);
    } else {
        emit_kf_ring_loop(&mut body, spec, (walk_order, pk_stages), "PK64_LD_C", "L_PK64_ROLE_EXIT", (q_col_empty_off, true), emit_col_tma);
    }

    // ---- Warp 11 (SMEM LSE/D/lse_tail Stats Stager, BOTH CTAs, 40 regs) ----
    body.extend([
        "L_PK64_LOAD_STATS:".into(),
        "setp.eq.u32 %p_done, %r_tiles, 0;".into(),
        "@%p_done bra L_PK64_ROLE_EXIT;".into(),
    ]);
    emit_kf_stats_bases(&mut body, spec);
    let mut emit_stats_load = |body: &mut Vec<String>| {
        emit_kf_stats_stage_load(body, spec, stats_off, stats_full_off, ("%r_q", "%r_bid_bh", "%r_stage"), "PK64_LD");
    };
    if pk_sparse_bits {
        emit_sparse_consumer_loop(&mut body, "LD_S", (stats_empty_off, false), &mut emit_stats_load);
    } else {
        emit_kf_ring_loop(&mut body, spec, (walk_order, pk_stages), "PK64_LD_S", "L_PK64_ROLE_EXIT", (stats_empty_off, false), emit_stats_load);
    }

    // ---- Warp 9 (CTA 0 Leader MMA Issuer, 40 regs): 2-turn lookahead S^T/dP^T + dV/dK ----
    body.extend([
        "L_PK64_MMA:".into(),
        "@!%p_leader bra L_PK64_ROLE_EXIT;".into(),
        "bar.warp.sync 0xffffffff;".into(),
        "elect.sync _|%p_role, 0xffffffff;".into(),
        "@!%p_role bra L_PK64_ROLE_EXIT;".into(),
        "setp.eq.u32 %p_done, %r_tiles, 0;".into(),
        "@%p_done bra L_PK64_ROLE_EXIT;".into(),
        format!("add.u32 %r_bar, %r_smem32, {kv_bar};"),
    ]);
    wait_bar(&mut body, "%r_bar", "0", true, "MMA_KV");
    body.extend([
        "setp.lt.u32 %p_acc_zero, %r_tid, 0;".into(),
        "setp.eq.u32 %p_acc_one, %r_tid, %r_tid;".into(),
        "setp.lt.u32 %p_acc_kv, %r_tid, 0;".into(),
    ]);
    if pk_sparse_bits {
        body.push(format!("add.u32 %r_bar, %r_smem32, {act_full_off};"));
        wait_bar(&mut body, "%r_bar", "0", false, "MMA_AF0");
        body.extend([
            format!("ld.shared.u32 %r_step_a, [%r_smem32 + {stage_kidx_off}];"),
            "setp.eq.u32 %p_done, %r_step_a, 0xFFFFFFFF;".into(),
            "@%p_done bra L_PK64_MMA_DONE;".into(),
            format!("add.u32 %r_bar, %r_smem32, {act_empty_off};"),
            "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into(),
        ]);
    }
    body.push(format!("add.u32 %r_bar, %r_smem32, {q_full_off};"));
    wait_bar(&mut body, "%r_bar", "0", true, "MMA_Q0");
    body.extend([
        format!("add.u32 %r_q_addr, %r_smem32, {q_slots_off};"),
        format!("add.u32 %r_do_addr, %r_q_addr, {q_row_bytes};"),
        format!("add.u32 %r_mma_s, %r_tmem_dk, {s0_tmem_off};"),
        format!("add.u32 %r_bar, %r_smem32, {s_full_off};"),
    ]);
    emit_sdp_pair(&mut body, ("%r_q_addr", "%r_do_addr"), ("%r_mma_s", "%r_bar"), (None, pk_stages, "QRE0"));
    body.extend([
        "mov.u32 %r_kidx, 0;".into(),
        "mov.u32 %r_turn, 0;".into(),
        "mov.u32 %r_tpar, 0;".into(),
        "mov.u32 %r_stage, 0;".into(),
        "mov.u32 %r_par, 0;".into(),
        "mov.u32 %r_nk_stage, 1;".into(),
        "mov.u32 %r_nk_par, 0;".into(),
        "L_PK64_MMA_LOOP:".into(),
    ]);
    if pk_sparse_bits {
        body.extend([
            "mad.lo.u32 %r_bar, %r_nk_stage, 8, %r_smem32;".into(),
            format!("add.u32 %r_bar, %r_bar, {act_full_off};"),
        ]);
        wait_bar(&mut body, "%r_bar", "%r_nk_par", false, "MMA_AFN");
        body.extend([
            "shl.b32 %r_step_a, %r_nk_stage, 2;".into(),
            "add.u32 %r_step_a, %r_step_a, %r_smem32;".into(),
            format!("ld.shared.u32 %r_step_b, [%r_step_a + {stage_kidx_off}];"),
            "setp.ne.u32 %p_has_next, %r_step_b, 0xFFFFFFFF;".into(),
            "@!%p_has_next bra L_PK64_MMA_NO_LA;".into(),
            "mad.lo.u32 %r_bar, %r_nk_stage, 8, %r_smem32;".into(),
            format!("add.u32 %r_bar, %r_bar, {act_empty_off};"),
            "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into(),
        ]);
    } else {
        body.extend([
            "setp.ge.u32 %p_done, %r_kidx, %r_tiles;".into(),
            "@%p_done bra L_PK64_MMA_DONE;".into(),
            // Lookahead `k + 1` onto `next_turn = turn ^ 1` (free: tile `0` is fresh; tile `k >= 1` already waited `p_full[next_turn]`).
            "add.u32 %r_step_a, %r_kidx, 1;".into(),
            "setp.ge.u32 %p_done, %r_step_a, %r_tiles;".into(),
            "@%p_done bra L_PK64_MMA_NO_LA;".into(),
        ]);
    }
    body.extend([
        "mad.lo.u32 %r_bar, %r_nk_stage, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {q_full_off};"),
    ]);
    wait_bar(&mut body, "%r_bar", "%r_nk_par", true, "MMA_QN");
    body.extend([
        "xor.b32 %r_next_turn, %r_turn, 1;".into(),
        format!("mad.lo.u32 %r_q_addr, %r_nk_stage, {half_stage_bytes}, %r_smem32;"),
        format!("add.u32 %r_q_addr, %r_q_addr, {q_slots_off};"),
        format!("add.u32 %r_do_addr, %r_q_addr, {q_row_bytes};"),
        "mad.lo.u32 %r_mma_s, %r_next_turn, 64, %r_tmem_dk;".into(),
        format!("add.u32 %r_mma_s, %r_mma_s, {s0_tmem_off};"),
        "mad.lo.u32 %r_bar, %r_next_turn, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {s_full_off};"),
    ]);
    emit_sdp_pair(
        &mut body,
        ("%r_q_addr", "%r_do_addr"),
        ("%r_mma_s", "%r_bar"),
        (Some("%r_nk_stage"), pk_stages + 1, "QRE"),
    );
    emit_kf_advance_ring(&mut body, pk_stages, "%r_nk_stage", "%r_nk_par");
    body.extend([
        "L_PK64_MMA_NO_LA:".into(),
        "mad.lo.u32 %r_bar, %r_turn, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {p_full_off};"),
    ]);
    wait_bar(&mut body, "%r_bar", "%r_tpar", true, "MMA_P");
    body.extend([
        "mad.lo.u32 %r_bar, %r_stage, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {q_col_full_off};"),
    ]);
    wait_bar(&mut body, "%r_bar", "%r_par", true, "MMA_QC");
    body.extend([
        "fence.proxy.async::generic.acquire.sync_restrict::shared::cluster.cluster;".into(),
        "tcgen05.fence::after_thread_sync;".into(),
        "mad.lo.u32 %r_p_addr, %r_turn, 16384, %r_smem32;".into(),
        format!("add.u32 %r_p_addr, %r_p_addr, {p_t_off};"),
        format!("mad.lo.u32 %r_q_col_addr, %r_stage, {half_stage_bytes}, %r_smem32;"),
        format!("add.u32 %r_q_col_addr, %r_q_col_addr, {q_col_slots_off};"),
        format!("add.u32 %r_do_col_addr, %r_q_col_addr, {q_row_bytes};"),
    ]);
    emit_tcgen05_pair_gemm_mma_only(&mut body, value_cols, 64, false, true, ("%r_p_addr", 0), ("%r_do_col_addr", 0), ("%r_tmem_dk", dv_tmem_off), "%p_acc_kv");
    if pk_sparse_bits {
        body.extend([
            "mad.lo.u32 %r_bar, %r_turn, 8, %r_smem32;".into(),
            format!("add.u32 %r_bar, %r_bar, {p_empty_off};"),
        ]);
        cute::emit_tcgen05_commit(&mut body, 2, None, "%r_bar", Some("%rh_mcast"));
    } else {
        body.extend([
            "add.u32 %r_step_a, %r_kidx, 2;".into(),
            "setp.lt.u32 %p_refill, %r_step_a, %r_tiles;".into(),
            "@!%p_refill bra L_PK64_MMA_PE_SKIP;".into(),
            "mad.lo.u32 %r_bar, %r_turn, 8, %r_smem32;".into(),
            format!("add.u32 %r_bar, %r_bar, {p_empty_off};"),
        ]);
        cute::emit_tcgen05_commit(&mut body, 2, None, "%r_bar", Some("%rh_mcast"));
        body.push("L_PK64_MMA_PE_SKIP:".into());
    }
    body.extend([
        "mad.lo.u32 %r_bar, %r_turn, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {ds_full_off};"),
    ]);
    wait_bar(&mut body, "%r_bar", "%r_tpar", true, "MMA_DS");
    body.extend([
        "fence.proxy.async::generic.acquire.sync_restrict::shared::cluster.cluster;".into(),
        "tcgen05.fence::after_thread_sync;".into(),
    ]);
    emit_tcgen05_pair_gemm_mma_only(&mut body, head_cols, 64, false, true, ("%r_p_addr", 8192), ("%r_q_col_addr", 0), ("%r_tmem_dk", 0), "%p_acc_kv");
    body.push("setp.eq.u32 %p_acc_kv, %r_tid, %r_tid;".into());
    if pk_sparse_bits {
        body.extend([
            "mad.lo.u32 %r_bar, %r_stage, 8, %r_smem32;".into(),
            format!("add.u32 %r_bar, %r_bar, {q_col_empty_off};"),
        ]);
        cute::emit_tcgen05_commit(&mut body, 2, None, "%r_bar", Some("%rh_mcast"));
        body.extend([
            "mad.lo.u32 %r_bar, %r_turn, 8, %r_smem32;".into(),
            format!("add.u32 %r_bar, %r_bar, {ds_empty_off};"),
        ]);
        cute::emit_tcgen05_commit(&mut body, 2, None, "%r_bar", Some("%rh_mcast"));
        body.extend([
            "xor.b32 %r_turn, %r_turn, 1;".into(),
            "setp.eq.u32 %p_wrap, %r_turn, 0;".into(),
            "@%p_wrap xor.b32 %r_tpar, %r_tpar, 1;".into(),
        ]);
        emit_kf_advance_ring(&mut body, pk_stages, "%r_stage", "%r_par");
        body.extend([
            "@%p_has_next bra L_PK64_MMA_LOOP;".into(),
            "L_PK64_MMA_DONE:".into(),
            format!("add.u32 %r_bar, %r_smem32, {dk_done_bar};"),
        ]);
    } else {
        body.extend([
            format!("add.u32 %r_step_a, %r_kidx, {pk_stages};"),
            "setp.lt.u32 %p_refill, %r_step_a, %r_tiles;".into(),
            "@!%p_refill bra L_PK64_MMA_QE_SKIP;".into(),
            "mad.lo.u32 %r_bar, %r_stage, 8, %r_smem32;".into(),
            format!("add.u32 %r_bar, %r_bar, {q_col_empty_off};"),
        ]);
        cute::emit_tcgen05_commit(&mut body, 2, None, "%r_bar", Some("%rh_mcast"));
        body.push("L_PK64_MMA_QE_SKIP:".into());
        body.extend([
            "add.u32 %r_step_a, %r_kidx, 2;".into(),
            "setp.lt.u32 %p_refill, %r_step_a, %r_tiles;".into(),
            "@!%p_refill bra L_PK64_MMA_DSE_SKIP;".into(),
            "mad.lo.u32 %r_bar, %r_turn, 8, %r_smem32;".into(),
            format!("add.u32 %r_bar, %r_bar, {ds_empty_off};"),
        ]);
        cute::emit_tcgen05_commit(&mut body, 2, None, "%r_bar", Some("%rh_mcast"));
        body.extend([
            "L_PK64_MMA_DSE_SKIP:".into(),
            "add.u32 %r_kidx, %r_kidx, 1;".into(),
            "xor.b32 %r_turn, %r_turn, 1;".into(),
            "setp.eq.u32 %p_wrap, %r_turn, 0;".into(),
            "@%p_wrap xor.b32 %r_tpar, %r_tpar, 1;".into(),
        ]);
        emit_kf_advance_ring(&mut body, pk_stages, "%r_stage", "%r_par");
        body.extend([
            "bra L_PK64_MMA_LOOP;".into(),
            "L_PK64_MMA_DONE:".into(),
            format!("add.u32 %r_bar, %r_smem32, {dk_done_bar};"),
        ]);
    }
    cute::emit_tcgen05_commit(&mut body, 2, None, "%r_bar", Some("%rh_mcast"));
    body.extend([
        "L_PK64_ROLE_EXIT:".into(),
        "tcgen05.fence::before_thread_sync;".into(),
        "barrier.cluster.arrive.release.aligned;".into(),
        "barrier.cluster.wait.acquire.aligned;".into(),
        "ret;".into(),
    ]);

    // ---- WG 0 & WG 1 (2 Ping-Pong Compute WGs, 232 regs, warps 0..8) ----
    body.extend([
        "L_PK64_COMP:".into(),
        "setmaxnreg.inc.sync.aligned.u32 232;".into(),
        "ld.param.f32 %f_scale, [scale_log2e];".into(),
        format!("mul.f32 %f_scale_ln, %f_scale, {LN2_F32_HEX};"),
    ]);
    if !spec.softcap {
        body.extend([
            "mov.b64 %rd_scale2, {%f_scale, %f_scale};".into(),
            "mov.b64 %rd_scale_ln2, {%f_scale_ln, %f_scale_ln};".into(),
        ]);
    }
    emit_softcap_constants(&mut body, spec);
    body.extend([
        "mad.lo.u32 %r_kv_local_base, %r_rank, 64, %r_kv_base;".into(),
        "add.u32 %r_kv_tok, %r_kv_local_base, %r_local_row;".into(),
        "setp.lt.u32 %p_in_kv, %r_kv_tok, %r_seq_kv;".into(),
        "mad.lo.u32 %r_p_st_base, %r_turn, 16384, %r_smem32;".into(),
        format!("add.u32 %r_p_st_base, %r_p_st_base, {p_t_off};"),
        "shl.b32 %r_tmem_row, %r_wq, 21;".into(),
        "add.u32 %r_tmem_s0, %r_tmem_row, %r_tmem_dk;".into(),
        format!("add.u32 %r_tmem_s0, %r_tmem_s0, {s0_tmem_off};"),
        "mad.lo.u32 %r_tmem_s_row, %r_turn, 64, %r_tmem_s0;".into(),
        "add.u32 %r_tmem_dp_row, %r_tmem_s_row, 32;".into(),
        "mov.u32 %r_kidx, %r_turn;".into(),
        "mov.u32 %r_tpar, 0;".into(),
        "mov.u32 %r_stage, %r_turn;".into(),
        "mov.u32 %r_par, 0;".into(),
    ]);
    emit_smem_ld_addr(&mut body, "%r_row_swz", "0", "%r_local_row", "0", 64, 64, 128, 0, true, SwizzleMode::B128, "%r_swz");
    body.extend([
        "shl.b32 %r_swz, %r_half, 6;".into(),
        "xor.b32 %r_row_swz, %r_row_swz, %r_swz;".into(),
    ]);
    if let AttentionMask::SlidingWindow { window_size } = spec.walk_mask()
        && spec.surface.output_only
        && window_size >= 2
    {
        body.push(format!("add.u32 %r_sg_cut, %r_seq_kv, {};", window_size - 2));
    }
    if pk_sparse_bits {
        body.extend([
            "shr.u32 %r_kv_woff, %r_local_row, 5;".into(),
            "shl.b32 %r_kv_woff, %r_kv_woff, 2;".into(),
            "and.b32 %r_vm_t, %r_local_row, 31;".into(),
            "shl.b32 %r_kv_bit, 1, %r_vm_t;".into(),
            "mov.u32 %r_act_cnt, %r_turn;".into(),
            "setp.eq.u32 %p_done, %r_tiles, 0;".into(),
            "@%p_done bra L_PK64_EPILOGUE;".into(),
        ]);
    }
    body.push("L_PK64_COMP_LOOP:".into());
    if pk_sparse_bits {
        let q_bits_stage_bytes = tile_tokens * 8;
        let head_mask = if spec.packed_heads == 32 { 0xFFFF_FFFFu32 } else { (1u32 << spec.packed_heads) - 1 };
        body.extend([
            "mad.lo.u32 %r_bar, %r_stage, 8, %r_smem32;".into(),
            format!("add.u32 %r_bar, %r_bar, {act_full_off};"),
        ]);
        wait_bar(&mut body, "%r_bar", "%r_par", false, "COMP_AF");
        body.extend([
            "shl.b32 %r_step_a, %r_stage, 2;".into(),
            "add.u32 %r_step_a, %r_step_a, %r_smem32;".into(),
            format!("ld.shared.u32 %r_kidx, [%r_step_a + {stage_kidx_off}];"),
            "setp.eq.u32 %p_done, %r_kidx, 0xFFFFFFFF;".into(),
            "@%p_done bra L_PK64_EPILOGUE;".into(),
            // Latch `q_bits[stage]` into `%r_vm0`/`%p_vm` and release `act_empty[stage]` before
            // `COMP_ST`/`COMP_S`/`COMP_PE` so Warp 8 can scan and issue `Q_row[k+2]` immediately
            // when `S_k/dP_k` releases `q_empty[stage]`, overlapping TMA behind softmax.
            format!("mad.lo.u32 %r_qb_addr, %r_stage, {q_bits_stage_bytes}, %r_smem32;"),
            format!("add.u32 %r_qb_addr, %r_qb_addr, {q_bits_off};"),
            format!("mad.lo.u32 %r_qb_addr, %r_half, {}, %r_qb_addr;", half_tokens * 8),
            "add.u32 %r_qb_addr, %r_qb_addr, %r_kv_woff;".into(),
            "mov.u32 %r_vm0, 0;".into(),
        ]);
        if half_tokens <= 8 {
            for t in 0..half_tokens {
                let bits_m = head_mask << (t * spec.packed_heads);
                body.extend([
                    format!("ld.shared.u32 %r_vm_t, [%r_qb_addr + {}];", t * 8),
                    "and.b32 %r_vm_t, %r_vm_t, %r_kv_bit;".into(),
                    "setp.ne.u32 %p_mask, %r_vm_t, 0;".into(),
                    format!("@%p_mask or.b32 %r_vm0, %r_vm0, 0x{bits_m:08X};"),
                ]);
            }
        } else {
            body.extend([
                "mov.u32 %r_vm_lo, 0;".into(),
                format!("mov.u32 %r_vm_hi, 0x{head_mask:08X};"),
                "L_PK64_SV:".into(),
                ".pragma \"nounroll\";".into(),
                "ld.shared.u32 %r_vm_t, [%r_qb_addr];".into(),
                "and.b32 %r_vm_t, %r_vm_t, %r_kv_bit;".into(),
                "setp.ne.u32 %p_mask, %r_vm_t, 0;".into(),
                "@%p_mask or.b32 %r_vm0, %r_vm0, %r_vm_hi;".into(),
                "add.u32 %r_qb_addr, %r_qb_addr, 8;".into(),
                format!("shl.b32 %r_vm_hi, %r_vm_hi, {};", spec.packed_heads),
                "add.u32 %r_vm_lo, %r_vm_lo, 1;".into(),
                format!("setp.lt.u32 %p_mask, %r_vm_lo, {half_tokens};"),
                "@%p_mask bra L_PK64_SV;".into(),
            ]);
        }
        body.extend([
            "selp.u32 %r_vm0, %r_vm0, 0, %p_in_kv;".into(),
            "setp.eq.u32 %p_vm, %r_vm0, 0xFFFFFFFF;".into(),
            "vote.sync.ballot.b32 %r_vm_t, %p_vm, 0xffffffff;".into(),
            "setp.eq.u32 %p_vm, %r_vm_t, 0xFFFFFFFF;".into(),
            "bar.warp.sync 0xffffffff;".into(),
            "@!%p_l0 bra L_PK64_COMP_AE_DONE;".into(),
            "mad.lo.u32 %r_bar, %r_stage, 8, %r_smem32;".into(),
            format!("add.u32 %r_bar, %r_bar, {act_empty_off};"),
            "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into(),
            "L_PK64_COMP_AE_DONE:".into(),
        ]);
    } else {
        body.extend([
            "setp.ge.u32 %p_done, %r_kidx, %r_tiles;".into(),
            "@%p_done bra L_PK64_EPILOGUE;".into(),
        ]);
    }
    if !pk_sparse_bits {
        emit_tile_origin_order(&mut body, spec, "%r_kidx", ("%r_q", "%r_bid_bh", "%r_q_head"), None, walk_order);
        body.push("mad.lo.u32 %r_q_half, %r_half, 32, %r_q;".into());
    }
    body.extend([
        "mad.lo.u32 %r_bar, %r_stage, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {stats_full_off};"),
    ]);
    wait_bar(&mut body, "%r_bar", "%r_par", false, "COMP_ST");
    body.extend([
        "mad.lo.u32 %r_bar, %r_turn, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {s_full_off};"),
    ]);
    wait_bar(&mut body, "%r_bar", "%r_tpar", true, "COMP_S");
    let first_round_cnt = if pk_sparse_bits { "%r_act_cnt" } else { "%r_kidx" };
    body.extend([
        "tcgen05.fence::after_thread_sync;".into(),
        format!("mad.lo.u32 %r_st_addr, %r_stage, {KF_STATS_STAGE_BYTES}, %r_smem32;"),
        "shl.b32 %r_step_a, %r_half, 7;".into(),
        "add.u32 %r_st_addr, %r_st_addr, %r_step_a;".into(),
        format!("add.u32 %r_st_addr, %r_st_addr, {stats_off};"),
    ]);
    if !pk_sparse_bits {
        emit_kf_64col_vis_mask(&mut body, spec, "%r_q", "%r_q_half", true);
    }
    // Phase 1 (`S -> P`): starts as soon as `K @ Q^T` commits `s_full[turn]`, retains FP32
    // `P * scale_ln [* dcap]` in `%f_s0..31`, and publishes `P_t` onto `p_full[turn]` BEFORE
    // waiting on `dP`, letting Warp 9 overlap `dV = P^T @ dO` directly with Phase 2 (`dP -> dS`).
    emit_tmem_ld_issue_at(&mut body, "%r_tmem_s_row", 0, 32, ("%f_s", 0));
    emit_kf_stats_preload(&mut body, spec, 0);
    cute::emit_tcgen05_wait_ld(&mut body);
    for g in 0..4u32 {
        let col8 = g * 8;
        if !spec.softcap {
            for p in 0..4u32 {
                let c = col8 + p * 2;
                body.push(format!("mov.b64 %rd_v{p}, {{%f_s{c}, %f_s{}}};", c + 1));
            }
            for p in 0..4u32 {
                body.push(format!("fma.rn.f32x2 %rd_v{p}, %rd_v{p}, %rd_scale2, %rd_l{p};"));
            }
            if spec.keeps_tail() {
                for p in 0..4u32 {
                    body.push(format!("add.rn.f32x2 %rd_v{p}, %rd_v{p}, %rd_lt{p};"));
                }
            }
            if g < 3 {
                emit_kf_stats_preload(&mut body, spec, col8 + 8);
            }
            for p in 0..4u32 {
                body.push(format!("mov.b64 {{%f_p{}, %f_p{}}}, %rd_v{p};", p * 2, p * 2 + 1));
            }
            for i in 0..8u32 {
                body.push(format!("{ex2} %f_p{i}, %f_p{i};"));
            }
        } else {
            body.extend([
                format!("ld.shared.v4.f32 {{%f_l0, %f_l1, %f_l2, %f_l3}}, [%r_st_addr + {}];", col8 * 4),
                format!("ld.shared.v4.f32 {{%f_l4, %f_l5, %f_l6, %f_l7}}, [%r_st_addr + {}];", (col8 + 4) * 4),
            ]);
            if spec.keeps_tail() {
                body.extend([
                    format!("ld.shared.v4.f32 {{%f_lt0, %f_lt1, %f_lt2, %f_lt3}}, [%r_st_addr + {}];", 512 + col8 * 4),
                    format!("ld.shared.v4.f32 {{%f_lt4, %f_lt5, %f_lt6, %f_lt7}}, [%r_st_addr + {}];", 512 + (col8 + 4) * 4),
                ]);
            }
            for i in 0..8u32 {
                let c = col8 + i;
                body.push(format!("mul.rn.f32 %f_s{c}, %f_s{c}, %f_scale;"));
                super::emit_softcap_z(&mut body, spec, &format!("%f_s{c}"), "%f_sc_z");
                super::emit_softcap_from_z_f32(
                    &mut body, "%f_sc_z", &format!("%f_s{c}"), "%f_cap", Some(&format!("%f_dcap{i}")), super::exact_softcap(spec),
                );
                body.push(format!("add.f32 %f_p{i}, %f_s{c}, %f_l{i};"));
                if spec.keeps_tail() {
                    body.push(format!("add.f32 %f_p{i}, %f_p{i}, %f_lt{i};"));
                }
                body.push(format!("{ex2} %f_p{i}, %f_p{i};"));
            }
        }
        body.push(format!("@%p_vm bra L_PK64_P_NOMASK_{g};"));
        emit_kf_mask_p_8col(&mut body, col8);
        body.push(format!("L_PK64_P_NOMASK_{g}:"));
        for p in 0..4u32 {
            body.push(format!("cvt.rn.bf16x2.f32 %r_p{p}, %f_p{}, %f_p{};", p * 2 + 1, p * 2));
        }
        if !spec.softcap {
            for p in 0..4u32 {
                let c = col8 + p * 2;
                body.extend([
                    format!("mov.b64 %rd_v{p}, {{%f_p{}, %f_p{}}};", p * 2, p * 2 + 1),
                    format!("mul.rn.f32x2 %rd_v{p}, %rd_v{p}, %rd_scale_ln2;"),
                    format!("mov.b64 {{%f_s{c}, %f_s{}}}, %rd_v{p};", c + 1),
                ]);
            }
        } else {
            for i in 0..8u32 {
                let c = col8 + i;
                body.extend([
                    format!("mul.f32 %f_s{c}, %f_p{i}, %f_dcap{i};"),
                    format!("mul.f32 %f_s{c}, %f_s{c}, %f_scale_ln;"),
                ]);
            }
        }
        if g == 0 {
            body.extend([
                format!("setp.lt.u32 %p_first_round, {first_round_cnt}, 2;"),
                "@%p_first_round bra L_PK64_COMP_P_FREE;".into(),
                "mad.lo.u32 %r_bar, %r_turn, 8, %r_smem32;".into(),
                format!("add.u32 %r_bar, %r_bar, {p_empty_off};"),
                "xor.b32 %r_parity, %r_tpar, 1;".into(),
            ]);
            wait_bar(&mut body, "%r_bar", "%r_parity", true, "COMP_PE");
            body.extend([
                "fence.proxy.async.shared::cta;".into(),
                "L_PK64_COMP_P_FREE:".into(),
            ]);
        }
        if col8 == 0 {
            body.push("add.u32 %r_p_off, %r_p_st_base, %r_row_swz;".into());
        } else {
            body.extend([
                format!("xor.b32 %r_swz, %r_row_swz, {};", col8 * 2),
                "add.u32 %r_p_off, %r_p_st_base, %r_swz;".into(),
            ]);
        }
        body.push("st.shared.v4.b32 [%r_p_off], {%r_p0, %r_p1, %r_p2, %r_p3};".into());
    }
    body.extend([
        "bar.warp.sync 0xffffffff;".into(),
        "@!%p_l0 bra L_PK64_P_PUB;".into(),
        "fence.proxy.async::generic.release.sync_restrict::shared::cta.cluster;".into(),
        "mad.lo.u32 %r_bar, %r_turn, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {p_full_off};"),
        "cvt.u64.u32 %rd_ptr, %r_bar;".into(),
        "mapa.shared::cluster.u64 %rd_ptr, %rd_ptr, 0;".into(),
        "mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%rd_ptr];".into(),
        "L_PK64_P_PUB:".into(),
    ]);

    // Phase 2 (`dP -> dS`): runs overlapped while Warp 9 issues `dV = P^T @ dO`.
    body.extend([
        "mad.lo.u32 %r_bar, %r_turn, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {dp_full_off};"),
    ]);
    wait_bar(&mut body, "%r_bar", "%r_tpar", true, "COMP_DP");
    body.push("tcgen05.fence::after_thread_sync;".into());
    emit_tmem_ld_issue_at(&mut body, "%r_tmem_dp_row", 0, 32, ("%f_dp", 0));
    if !spec.softcap {
        body.extend([
            "ld.shared.v2.b64 {%rd_l0, %rd_l1}, [%r_st_addr + 256];".into(),
            "ld.shared.v2.b64 {%rd_l2, %rd_l3}, [%r_st_addr + 272];".into(),
        ]);
    }
    cute::emit_tcgen05_wait_ld(&mut body);
    for g in 0..4u32 {
        let col8 = g * 8;
        if !spec.softcap {
            for p in 0..4u32 {
                let c = col8 + p * 2;
                body.push(format!("mov.b64 %rd_v{p}, {{%f_dp{c}, %f_dp{}}};", c + 1));
            }
            for p in 0..4u32 {
                body.push(format!("add.rn.f32x2 %rd_v{p}, %rd_v{p}, %rd_l{p};"));
            }
            if spec.surface.output_only {
                body.push(format!("@%p_vm bra L_PK64_DP_NOSG_{g};"));
                for p in 0..4u32 {
                    let c = col8 + p * 2;
                    body.push(format!("mov.b64 {{%f_dp{c}, %f_dp{}}}, %rd_v{p};", c + 1));
                }
                emit_kf_mask_dp_sg_8col(&mut body, spec, "%r_q_half", col8, col8);
                for p in 0..4u32 {
                    let c = col8 + p * 2;
                    body.push(format!("mov.b64 %rd_v{p}, {{%f_dp{c}, %f_dp{}}};", c + 1));
                }
                body.push(format!("L_PK64_DP_NOSG_{g}:"));
            }
            for p in 0..4u32 {
                let c0 = col8 + p * 2;
                let c1 = c0 + 1;
                body.extend([
                    format!("mov.b64 %rd_l{p}, {{%f_s{c0}, %f_s{c1}}};"),
                    format!("mul.rn.f32x2 %rd_v{p}, %rd_l{p}, %rd_v{p};"),
                    format!("mov.b64 {{%f_p{}, %f_p{}}}, %rd_v{p};", p * 2, p * 2 + 1),
                    format!("setp.eq.f32 %p_m2, %f_s{c0}, 0f00000000;"),
                    format!("selp.f32 %f_p{}, 0f00000000, %f_p{}, %p_m2;", p * 2, p * 2),
                    format!("setp.eq.f32 %p_m2, %f_s{c1}, 0f00000000;"),
                    format!("selp.f32 %f_p{}, 0f00000000, %f_p{}, %p_m2;", p * 2 + 1, p * 2 + 1),
                ]);
            }
            if g < 3 {
                body.extend([
                    format!("ld.shared.v2.b64 {{%rd_l0, %rd_l1}}, [%r_st_addr + {}];", 256 + (col8 + 8) * 4),
                    format!("ld.shared.v2.b64 {{%rd_l2, %rd_l3}}, [%r_st_addr + {}];", 256 + (col8 + 12) * 4),
                ]);
            }
        } else {
            body.extend([
                format!("ld.shared.v4.f32 {{%f_d0, %f_d1, %f_d2, %f_d3}}, [%r_st_addr + {}];", 256 + col8 * 4),
                format!("ld.shared.v4.f32 {{%f_d4, %f_d5, %f_d6, %f_d7}}, [%r_st_addr + {}];", 256 + (col8 + 4) * 4),
            ]);
            for i in 0..8u32 {
                body.push(format!("add.f32 %f_dp{}, %f_dp{}, %f_d{i};", col8 + i, col8 + i));
            }
            if spec.surface.output_only {
                body.push(format!("@%p_vm bra L_PK64_DP_NOSG_{g};"));
                emit_kf_mask_dp_sg_8col(&mut body, spec, "%r_q_half", col8, col8);
                body.push(format!("L_PK64_DP_NOSG_{g}:"));
            }
            for i in 0..8u32 {
                let c = col8 + i;
                body.extend([
                    format!("setp.eq.f32 %p_m2, %f_s{c}, 0f00000000;"),
                    format!("mul.f32 %f_p{i}, %f_s{c}, %f_dp{c};"),
                    format!("selp.f32 %f_p{i}, 0f00000000, %f_p{i}, %p_m2;"),
                ]);
            }
        }
        for p in 0..4u32 {
            body.push(format!("cvt.rn.bf16x2.f32 %r_ds{p}, %f_p{}, %f_p{};", p * 2 + 1, p * 2));
        }
        if g == 0 {
            body.extend([
                format!("setp.lt.u32 %p_first_round, {first_round_cnt}, 2;"),
                "@%p_first_round bra L_PK64_COMP_DS_FREE;".into(),
                "mad.lo.u32 %r_bar, %r_turn, 8, %r_smem32;".into(),
                format!("add.u32 %r_bar, %r_bar, {ds_empty_off};"),
                "xor.b32 %r_parity, %r_tpar, 1;".into(),
            ]);
            wait_bar(&mut body, "%r_bar", "%r_parity", true, "COMP_DSE");
            body.extend([
                "fence.proxy.async.shared::cta;".into(),
                "L_PK64_COMP_DS_FREE:".into(),
            ]);
        }
        if col8 == 0 {
            body.push("add.u32 %r_p_off, %r_p_st_base, %r_row_swz;".into());
        } else {
            body.extend([
                format!("xor.b32 %r_swz, %r_row_swz, {};", col8 * 2),
                "add.u32 %r_p_off, %r_p_st_base, %r_swz;".into(),
            ]);
        }
        body.push("st.shared.v4.b32 [%r_p_off + 8192], {%r_ds0, %r_ds1, %r_ds2, %r_ds3};".into());
    }
    // Publish local `dS_t` + fenced TMEM reads (`S` & `dP`) via PTX 8.6+ directional restricted
    // proxy release + `.relaxed.cluster` arrival, then release `stats_empty`.
    body.extend([
        "tcgen05.fence::before_thread_sync;".into(),
        "bar.warp.sync 0xffffffff;".into(),
        "@!%p_l0 bra L_PK64_COMP_NEXT;".into(),
        "fence.proxy.async::generic.release.sync_restrict::shared::cta.cluster;".into(),
        "mad.lo.u32 %r_bar, %r_turn, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {ds_full_off};"),
        "cvt.u64.u32 %rd_ptr, %r_bar;".into(),
        "mapa.shared::cluster.u64 %rd_ptr, %rd_ptr, 0;".into(),
        "mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%rd_ptr];".into(),
    ]);
    if !pk_sparse_bits {
        body.extend([
            format!("add.u32 %r_step_a, %r_kidx, {pk_stages};"),
            "setp.lt.u32 %p_refill, %r_step_a, %r_tiles;".into(),
            "@!%p_refill bra L_PK64_COMP_NEXT;".into(),
        ]);
    }
    body.extend([
        "mad.lo.u32 %r_bar, %r_stage, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {stats_empty_off};"),
        "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into(),
        "L_PK64_COMP_NEXT:".into(),
        if pk_sparse_bits { "add.u32 %r_act_cnt, %r_act_cnt, 2;".into() } else { "add.u32 %r_kidx, %r_kidx, 2;".into() },
        "xor.b32 %r_tpar, %r_tpar, 1;".into(),
        "add.u32 %r_stage, %r_stage, 2;".into(),
        format!("setp.ge.u32 %p_wrap, %r_stage, {pk_stages};"),
        format!("@%p_wrap sub.u32 %r_stage, %r_stage, {pk_stages};"),
        "@%p_wrap xor.b32 %r_par, %r_par, 1;".into(),
        "bra L_PK64_COMP_LOOP;".into(),
        "L_PK64_EPILOGUE:".into(),
        "setp.ne.u32 %p_role, %r_turn, 0;".into(),
        "@%p_role bra L_PK64_WG1_EXIT;".into(),
        "setp.gt.u32 %p_done, %r_tiles, 0;".into(),
        "@!%p_done bra L_PK64_NO_WAIT_DK;".into(),
        format!("add.u32 %r_bar, %r_smem32, {dk_done_bar};"),
    ]);
    wait_bar(&mut body, "%r_bar", "0", true, "EP_DK");
    body.extend([
        "tcgen05.fence::after_thread_sync;".into(),
        "L_PK64_NO_WAIT_DK:".into(),
        // Reconstruct epilogue-only `%r_tid`, `%r_tmem_dk`, `%r_tmem_dk_row`, `%r_tmem_dv_row`
        // after `L_PK64_COMP_LOOP` so none of those 4 registers stay live across the 232-reg loop.
        "mov.u32 %r_tid, %tid.x;".into(),
        "shr.u32 %r_warp, %r_tid, 5;".into(),
        "and.b32 %r_wq, %r_warp, 3;".into(),
        format!("ld.shared.u32 %r_tmem_dk, [%r_smem32 + {tmem_slot_off}];"),
        "shl.b32 %r_tmem_row, %r_wq, 21;".into(),
        "add.u32 %r_tmem_dk_row, %r_tmem_row, %r_tmem_dk;".into(),
        format!("add.u32 %r_tmem_dv_row, %r_tmem_dk_row, {dv_tmem_off};"),
        if pk_sparse_bits {
            "setp.gt.u32 %p_acc_kv, %r_act_cnt, 0;".into()
        } else {
            "setp.gt.u32 %p_acc_kv, %r_tiles, 0;".into()
        },
    ]);
    emit_gradient_bases(&mut body, spec);
    emit_pair_dkv_epilogue_and_dealloc(&mut body, spec, tmem_columns, "PK64");
    body.extend([
        "L_PK64_WG1_EXIT:".into(),
        "tcgen05.fence::before_thread_sync;".into(),
        "barrier.cluster.arrive.release.aligned;".into(),
        "barrier.cluster.wait.acquire.aligned;".into(),
        "ret;".into(),
    ]);

    let mut preds = vec![
        "%p_w0", "%p_l0", "%p_role", "%p_alloc", "%p_leader", "%p_mma", "%p_mma_acc", "%p_mma_k",
        "%p_done", "%p_wrap", "%p_first_round", "%p_refill", "%p_acc_zero", "%p_acc_one",
        "%p_acc_kv", "%p_in_q", "%p_in_kv", "%p_mask", "%p_m2", "%p_vm", "%p_cyc",
    ];
    if spec.surface.output_only {
        preds.extend(["%p_kv_le1", "%p_any_sg"]);
    }
    if pk_sparse_bits {
        preds.extend(["%p_has_next", "%p_bt_ok"]);
    }
    let mut u32s = vec![
        "%r_tid", "%r_warp", "%r_lane", "%r_turn", "%r_next_turn", "%r_wq", "%r_half", "%r_local_row",
        "%r_ctarank", "%r_rank", "%r_smem32", "%r_bar", "%r_k_addr", "%r_v_addr", "%r_q_addr",
        "%r_do_addr", "%r_q_col_addr", "%r_do_col_addr", "%r_p_addr", "%r_p_st_base", "%r_p_off",
        "%r_st_addr", "%r_k_col_base", "%r_v_col_base", "%r_tma_col", "%r_tma_row", "%r_load_q",
        "%r_row_swz", "%r_swz", "%r_step_a", "%r_step_b", "%r_tmem_row", "%r_tmem_dk_row",
        "%r_tmem_dv_row", "%r_tmem_s0", "%r_tmem_s_row", "%r_tmem_dp_row", "%r_tmem_col",
        "%r_bid_kv_blk", "%r_bid_kv", "%r_bid_bh", "%r_kv_base", "%r_kv_local_base", "%r_kv_tok",
        "%r_seq_q", "%r_seq_kv", "%r_q0", "%r_q_end", "%r_q_lim", "%r_q_tiles", "%r_tiles",
        "%r_kidx", "%r_stage", "%r_par", "%r_tpar", "%r_parity", "%r_nk_stage", "%r_nk_par",
        "%r_q", "%r_q_half", "%r_q_tok", "%r_cyc_off", "%r_cyc_tmp", "%r_vm_lo", "%r_vm_hi",
        "%r_vm_t", "%r_vm0", "%r_vm1",
    ];
    if spec.packed_heads > 1 {
        u32s.push("%r_q_hi");
    }
    if pk_sparse_bits {
        u32s.extend([
            "%r_act_cnt", "%r_bt_w0", "%r_bt_any", "%r_bt_s0_0", "%r_bt_s0_1", "%r_bt_s1_0",
            "%r_bt_s1_1", "%r_bt_lo", "%r_bt_hi", "%r_bt_bw", "%r_bt_rm", "%r_kv_bit",
            "%r_kv_woff", "%r_qb_addr",
        ]);
    }
    if spec.surface.output_only && matches!(spec.walk_mask(), AttentionMask::SlidingWindow { window_size } if window_size >= 2) {
        u32s.push("%r_sg_cut");
    }
    let mut extra_u64s: Vec<&str> = vec!["%rd_dk_ptr", "%rd_dv_ptr", "%rd_vm"];
    if pk_sparse_bits {
        extra_u64s.push("%rd_bt_ptr");
    }
    let mut reg_decls = surface::surface_registers(spec, &["0", "1"]);
    reg_decls.extend(tma_atom_loop_registers());
    reg_decls.extend(surface::causal_grid_remap_registers(causal_remap));
    reg_decls.extend([
        PtxRegDecl::named(PtxType::Pred, &preds),
        PtxRegDecl::named(PtxType::B16, &["%rh_mcast"]),
        PtxRegDecl::bank(PtxType::B32, "%r_p", 4),
        PtxRegDecl::bank(PtxType::B32, "%r_ds", 4),
        PtxRegDecl::named(PtxType::B32, &["%r_tmem_dk", "%r_tmem_dst", "%r_mma_s", "%r_idesc"]),
        PtxRegDecl::named(PtxType::U32, &u32s),
        PtxRegDecl::named(PtxType::B64, &["%rd_desc_a", "%rd_desc_b"]),
        bwd_tma_u64_regs(&extra_u64s),
    ]);
    reg_decls.extend(kf_compute_f32_regs(spec.softcap, spec.keeps_tail()));
    blackwell_bwd_ptx_kernel(spec, threads_per_block, Some([2, 1, 1]), false, reg_decls, body)
}

/// Blackwell Datacenter (`sm_100a`/`sm_103a`) `cta_group::2` Layout B (`M=128`) 128×128 Single-Pass Backward.
///
/// Cluster of 2 CTAs (`reqnctapercluster = [2, 1, 1]`, BF16, `B128`, `D, Dv ∈ {128, 256}`),
/// running 3-WG warp specialization: WG 0 (`224` regs) Compute + local/peer `P_t`/`dS_t`/`dS_q`
/// stores (`ds_ready_bar`, zero main-loop `barrier.cluster`), WG 1 (`80` regs) dedicated `dQ` TMEM
/// drain + `red.global.add.v4.f32` (`dq_empty_bar`), WG 2 (`40` regs) Warp 8 paired TMA loader
/// (`K_s`/`K_dq`/`V`, `Q`/`dO`, `dO_col`/`Q_col`) + Warp 9 leader MMA.
pub(super) fn build_blackwell_pair_attn_bwd_kernel(
    spec: &AttentionCodegenSpec,
    tmem_columns: u32,
    threads_per_block: u32,
) -> PtxKernel {
    debug_assert!(
        blackwell_pair_bwd_ws_3wg(spec),
        "single-pass cta_group::2 pair backward always runs 3-WG warp specialization"
    );
    let (head_cols, value_cols) = (spec.head_cols(), spec.value_cols());
    let (half_d, half_dv) = (head_cols / 2, value_cols / 2);
    let k_s_bytes = align_up(64 * head_cols * 2, 1024);
    let k_dq_bytes = align_up(128 * half_d * 2, 1024);
    let v_bytes = align_up(64 * value_cols * 2, 1024);
    let q_bytes = align_up(64 * head_cols * 2, 1024);
    let do_bytes = align_up(64 * value_cols * 2, 1024);
    let half_q_bytes = q_bytes / 2;
    let half_do_bytes = do_bytes / 2;
    let half_kdq_bytes = k_dq_bytes / 2;

    // Header barriers & slots inside `[0 .. 1024)`. Direct `.cta_group::2.shared::cluster` TMA completes
    // CTA 0's `kv_bar`, `q_row_bar`, and (in 3-WG mode) `do_col_bar`/`q_col_bar` directly with zero peer relays.
    let kv_bar_off = 0u32;
    let s_bar_off = 8u32;
    let dp_bar_off = 16u32;
    let dq_bar_off = 24u32;
    let dv_bar_off = 32u32;
    let dk_bar_off = 40u32;
    let stages = spec.stages;
    let q_stage_stride = if stages == 2 { 2 * (q_bytes + do_bytes) } else { q_bytes + do_bytes };
    let q_row_bar_off = 48u32;
    let do_col_bar_off = q_row_bar_off + 8 * stages;
    let q_col_bar_off = do_col_bar_off + 8;
    let ds_ready_bar_off = q_col_bar_off + 8;
    let dq_empty_bar_off = ds_ready_bar_off + 8;
    let s_empty_bar_off = dq_empty_bar_off + 8;
    let dk_done_bar_off = s_empty_bar_off + 8;
    let q_empty_bar_off = dk_done_bar_off + 8;
    let tmem_slot_off = 128u32;
    let slots_off = 136u32;
    let walk_order = TileWalkOrder::of(spec);
    let causal_remap = can_causal_bwd_grid_remap(spec);

    // Derive exact SMEM offsets via `rime_cute::SmemStorage` (matching `plan::bwd_pair_smem_bytes`).
    let mut smem = SmemStorage::new(1024).expect("1024-byte alignment");
    let _ = smem.tile(1, 1024, 1).expect("pair bwd header");
    let k_s_off = smem.tile(1, k_s_bytes, 1).expect("pair bwd K_s");
    let k_dq_off = smem.tile(1, k_dq_bytes, 1).expect("pair bwd K_dq");
    let v_off = smem.tile(1, v_bytes, 1).expect("pair bwd V");
    let q_slots_off = smem.tile(stages, q_stage_stride, 1).expect("pair bwd Q/dO ring");
    let p_t_off = smem.tile(1, 16_384, 1).expect("pair bwd P_t");
    let ds_q_off = smem.tile(1, 16_384, 1).expect("pair bwd dS_q");
    let ds_t_off = smem.tile(1, 16_384, 1).expect("pair bwd dS_t");

    // Layout B TMEM offsets (`dK | dV | S | dP | dQ`).
    let dv_tmem_off = half_d;
    let s_tmem_off = dv_tmem_off + half_dv;
    let dp_tmem_off = s_tmem_off + 64;
    let dq_tmem_off = dp_tmem_off + 64;

    let emit_wait = |body: &mut Vec<String>, bar_off: u32, parity: &str, cluster: bool, tag: &str| {
        let scope = if cluster { "cluster" } else { "cta" };
        body.extend([
            format!("L_P2_W_{tag}:"),
            format!("mbarrier.try_wait.parity.acquire.{scope}.shared::cta.b64 %p_done, [%r_smem32 + {bar_off}], {parity};"),
            format!("@!%p_done bra L_P2_W_{tag};"),
        ]);
    };
    let emit_arrive_leader = |body: &mut Vec<String>, bar_off: u32| {
        body.extend([
            format!("add.u32 %r_bar_a, %r_smem32, {bar_off};"),
            "cvt.u64.u32 %rd_p_peer, %r_bar_a;".into(),
            "mapa.shared::cluster.u64 %rd_p_peer, %rd_p_peer, 0;".into(),
            "mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%rd_p_peer];".into(),
        ]);
    };
    let emit_stage_tma_addrs = |body: &mut Vec<String>, tile_reg: &str, stage_reg: &str| {
        emit_tile_origin_order(body, spec, tile_reg, ("%r_load_q0", "%r_load_bh", "%r_load_head"), None, walk_order);
        body.extend([
            "mad.lo.u32 %r_load_q, %r_rank, 64, %r_load_q0;".into(),
            format!("mad.lo.u32 %r_load_slot, {stage_reg}, {q_stage_stride}, %r_smem32;"),
            format!("add.u32 %r_load_slot, %r_load_slot, {q_slots_off};"),
            format!("add.u32 %r_load_do, %r_load_slot, {q_bytes};"),
            format!("mad.lo.u32 %r_load_bar, {stage_reg}, 8, %r_smem32;"),
            format!("add.u32 %r_load_bar, %r_load_bar, {q_row_bar_off};"),
        ]);
    };
    let emit_load_do_row_raw = |body: &mut Vec<String>| {
        emit_tma_desc(body, "%rd_tmap_do", "tmap_do");
        emit_tma_expect_tx(body, "%r_load_bar", do_bytes, true);
        emit_tma_tile_atoms_copy(
            body, (MmaDType::Bf16, SwizzleMode::B128), (value_cols, 64),
            ("%r_load_do", "%rd_tmap_do"), surface::tile_rows(spec, "%r_load_q", "%r_load_bh", "%r_load_head"),
            TmaCopy::PairedLoad("%r_load_bar"),
        );
    };
    let emit_load_q_row_raw = |body: &mut Vec<String>| {
        emit_tma_desc(body, "%rd_tmap_q", "tmap_q");
        emit_tma_expect_tx(body, "%r_load_bar", q_bytes, true);
        emit_tma_tile_atoms_copy(
            body, (MmaDType::Bf16, SwizzleMode::B128), (head_cols, 64),
            ("%r_load_slot", "%rd_tmap_q"), surface::tile_rows(spec, "%r_load_q", "%r_load_bh", "%r_load_head"),
            TmaCopy::PairedLoad("%r_load_bar"),
        );
    };
    let q_row_tx_bytes = 2 * (q_bytes + do_bytes);
    let emit_load_q_do_stage_raw = |body: &mut Vec<String>, tile_reg: &str, stage_reg: &str| {
        if stages == 1 {
            emit_stage_tma_addrs(body, tile_reg, stage_reg);
            emit_load_do_row_raw(body);
            emit_stage_tma_addrs(body, tile_reg, stage_reg);
            emit_load_q_row_raw(body);
            return;
        }
        emit_tma_desc(body, "%rd_tmap_q", "tmap_q");
        emit_tma_desc(body, "%rd_tmap_do", "tmap_do");
        emit_stage_tma_addrs(body, tile_reg, stage_reg);
        body.extend([
            "add.u32 %r_load_q64, %r_load_q0, 64;".into(),
            format!("add.u32 %r_load_qcol, %r_load_do, {do_bytes};"),
            format!("add.u32 %r_load_qcol_hi, %r_load_qcol, {half_q_bytes};"),
            format!("add.u32 %r_load_docol, %r_load_qcol, {q_bytes};"),
            format!("add.u32 %r_load_docol_hi, %r_load_docol, {half_do_bytes};"),
        ]);
        emit_tma_expect_tx(body, "%r_load_bar", q_row_tx_bytes, true);
        emit_tma_tile_atoms_copy(
            body, (MmaDType::Bf16, SwizzleMode::B128), (head_cols, 64),
            ("%r_load_slot", "%rd_tmap_q"), surface::tile_rows(spec, "%r_load_q", "%r_load_bh", "%r_load_head"),
            TmaCopy::PairedLoad("%r_load_bar"),
        );
        emit_tma_tile_atoms_copy(
            body, (MmaDType::Bf16, SwizzleMode::B128), (value_cols, 64),
            ("%r_load_do", "%rd_tmap_do"), surface::tile_rows(spec, "%r_load_q", "%r_load_bh", "%r_load_head"),
            TmaCopy::PairedLoad("%r_load_bar"),
        );
        emit_tma_tile_atoms_offset(
            body, MmaDType::Bf16, SwizzleMode::B128, half_d, (64, 64, 64),
            "%r_load_qcol", "%rd_tmap_q", Some("%r_k_col_base"), "%r_tma_col",
            surface::tile_rows(spec, "%r_load_q0", "%r_load_bh", "%r_load_head"),
            TmaCopy::PairedLoad("%r_load_bar"),
        );
        emit_tma_tile_atoms_offset(
            body, MmaDType::Bf16, SwizzleMode::B128, half_d, (64, 64, 64),
            "%r_load_qcol_hi", "%rd_tmap_q", Some("%r_k_col_base"), "%r_tma_col",
            surface::tile_rows(spec, "%r_load_q64", "%r_load_bh", "%r_load_head"),
            TmaCopy::PairedLoad("%r_load_bar"),
        );
        emit_tma_tile_atoms_offset(
            body, MmaDType::Bf16, SwizzleMode::B128, half_dv, (64, 64, 64),
            "%r_load_docol", "%rd_tmap_do", Some("%r_v_col_base"), "%r_tma_col",
            surface::tile_rows(spec, "%r_load_q0", "%r_load_bh", "%r_load_head"),
            TmaCopy::PairedLoad("%r_load_bar"),
        );
        emit_tma_tile_atoms_offset(
            body, MmaDType::Bf16, SwizzleMode::B128, half_dv, (64, 64, 64),
            "%r_load_docol_hi", "%rd_tmap_do", Some("%r_v_col_base"), "%r_tma_col",
            surface::tile_rows(spec, "%r_load_q64", "%r_load_bh", "%r_load_head"),
            TmaCopy::PairedLoad("%r_load_bar"),
        );
    };
    let kv_tx_bytes = 64 * head_cols * 2 + 128 * half_d * 2 + 64 * value_cols * 2;
    let emit_load_kv_raw = |body: &mut Vec<String>| {
        emit_tma_desc(body, "%rd_tmap_k", "tmap_k");
        body.extend([
            format!("add.u32 %r_load_bar, %r_smem32, {kv_bar_off};"),
            format!("add.u32 %r_k_addr, %r_smem32, {k_s_off};"),
            format!("add.u32 %r_kdq_addr, %r_smem32, {k_dq_off};"),
            format!("add.u32 %r_kdq_hi_addr, %r_kdq_addr, {half_kdq_bytes};"),
        ]);
        emit_tma_expect_tx(body, "%r_load_bar", kv_tx_bytes, true);
        emit_tma_tile_atoms_copy(
            body, (MmaDType::Bf16, SwizzleMode::B128), (head_cols, 64),
            ("%r_k_addr", "%rd_tmap_k"), surface::tile_rows(spec, "%r_kv_local_base", "%r_bid_kv", "%r_kv_head"),
            TmaCopy::PairedLoad("%r_load_bar"),
        );
        emit_tma_tile_atoms_offset(
            body, MmaDType::Bf16, SwizzleMode::B128, half_d, (64, 64, 64),
            "%r_kdq_addr", "%rd_tmap_k", Some("%r_k_col_base"), "%r_tma_col",
            surface::tile_rows(spec, "%r_kv_base", "%r_bid_kv", "%r_kv_head"),
            TmaCopy::PairedLoad("%r_load_bar"),
        );
        emit_tma_tile_atoms_offset(
            body, MmaDType::Bf16, SwizzleMode::B128, half_d, (64, 64, 64),
            "%r_kdq_hi_addr", "%rd_tmap_k", Some("%r_k_col_base"), "%r_tma_col",
            surface::tile_rows(spec, "%r_kv_hi_base", "%r_bid_kv", "%r_kv_head"),
            TmaCopy::PairedLoad("%r_load_bar"),
        );
        emit_tma_desc(body, "%rd_tmap_v", "tmap_v");
        body.push(format!("add.u32 %r_v_addr, %r_smem32, {v_off};"));
        emit_tma_tile_atoms_copy(
            body, (MmaDType::Bf16, SwizzleMode::B128), (value_cols, 64),
            ("%r_v_addr", "%rd_tmap_v"), surface::tile_rows(spec, "%r_kv_local_base", "%r_bid_kv", "%r_kv_head"),
            TmaCopy::PairedLoad("%r_load_bar"),
        );
    };
    let emit_pair_prefetch_stats = |body: &mut Vec<String>, tile_reg: &str, tag: &str| {
        emit_tile_origin_order(body, spec, tile_reg, ("%r_pf_q", "%r_pf_bh", "%r_pf_head"), None, walk_order);
        body.extend([
            "mad.lo.u32 %r_pf_tok, %r_rank, 64, %r_pf_q;".into(),
            "add.u32 %r_pf_tok, %r_pf_tok, %r_local_row;".into(),
            "setp.lt.u32 %p_pf_in_q, %r_pf_tok, %r_seq_q;".into(),
            "mov.f32 %f_lse_next, 0f00000000;".into(),
            "mov.f32 %f_drow_next, 0f00000000;".into(),
        ]);
        surface::emit_lse_tail_zero(body, spec, "1");
        body.push(format!("@!%p_pf_in_q bra L_P2_SKIP_PF_{tag};"));
        surface::emit_stats_row_offset(body, ("%r_pf_bh", "%r_pf_tok"), "%rd_tmp");
        body.extend([
            "add.u64 %rd_ptr, %rd_lse_base, %rd_off;".into(),
            "ld.global.f32 %f_lse_next, [%rd_ptr];".into(),
        ]);
        emit_d_row_load(body, spec, "%f_drow_next");
        surface::emit_lse_tail_load(body, spec, "1");
        body.push(format!("L_P2_SKIP_PF_{tag}:"));
    };
    let ex2 = if spec.surface.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };
    let ds_t_delta = ds_t_off - p_t_off;
    let emit_pair_tmem_ld = |body: &mut Vec<String>, col_base: u32, bank_off: u32| {
        emit_tmem_ld_issue_at(body, "%r_tmem_s_row", col_base, 16, ("%f_s", bank_off));
        emit_tmem_ld_issue_at(body, "%r_tmem_s_row", (dp_tmem_off - s_tmem_off) + col_base, 16, ("%f_dp", bank_off));
    };
    let emit_pair_half_alu = |body: &mut Vec<String>, reg_off: u32, col8: u32, masked: bool| {
        if !spec.softcap {
            for i in 0..8u32 {
                body.push(format!("fma.rn.f32 %f_p{i}, %f_s{}, %f_scale, %f_neg_lse;", reg_off + i));
            }
            for i in 0..8u32 {
                surface::emit_lse_tail(body, spec, "0", &format!("%f_p{i}"));
            }
            for i in 0..8u32 {
                body.push(format!("{ex2} %f_p{i}, %f_p{i};"));
            }
            for i in 0..8u32 {
                let dp = format!("%f_dp{}", reg_off + i);
                emit_centered(body, spec, "0", col8 + i, (&dp, &dp, "%f_drow"));
            }
            if masked {
                for i in 0..8u32 {
                    let col = col8 + i;
                    let word = if col < 32 { "%r_vm0" } else { "%r_vm1" };
                    let bit = 1u32 << (col & 31);
                    body.extend([
                        format!("and.b32 %r_vm_t, {word}, {bit};"),
                        "setp.ne.u32 %p_mask, %r_vm_t, 0;".into(),
                        format!("selp.f32 %f_p{i}, %f_p{i}, 0f00000000, %p_mask;"),
                    ]);
                }
            }
            for i in 0..8u32 {
                let c = reg_off + i;
                body.extend([
                    format!("mul.f32 %f_tmp, %f_p{i}, %f_scale_ln;"),
                    "setp.eq.f32 %p_m2, %f_tmp, 0f00000000;".into(),
                    format!("mul.f32 %f_s{c}, %f_tmp, %f_dp{c};"),
                    format!("selp.f32 %f_s{c}, 0f00000000, %f_s{c}, %p_m2;"),
                ]);
            }
            return;
        }
        for i in 0..8u32 {
            let c = reg_off + i;
            let col = col8 + i;
            if masked {
                let word = if col < 32 { "%r_vm0" } else { "%r_vm1" };
                let bit = 1u32 << (col & 31);
                body.extend([
                    format!("and.b32 %r_vm_t, {word}, {bit};"),
                    "setp.ne.u32 %p_mask, %r_vm_t, 0;".into(),
                ]);
            }
            body.push(format!("mul.rn.f32 %f_s{c}, %f_s{c}, %f_scale;"));
            super::emit_softcap_z(body, spec, &format!("%f_s{c}"), "%f_sc_z");
            super::emit_softcap_from_z_f32(
                body, "%f_sc_z", &format!("%f_s{c}"), "%f_cap", Some("%f_dcap"), super::exact_softcap(spec),
            );
            body.push(format!("sub.f32 %f_p{i}, %f_s{c}, %f_lse;"));
            surface::emit_lse_tail(body, spec, "0", &format!("%f_p{i}"));
            body.push(format!("{ex2} %f_p{i}, %f_p{i};"));
            if masked {
                body.push(format!("selp.f32 %f_p{i}, %f_p{i}, 0f00000000, %p_mask;"));
            }
            let dp = format!("%f_dp{c}");
            emit_centered(body, spec, "0", col, (&dp, &dp, "%f_drow"));
            body.extend([
                format!("mul.f32 %f_tmp, %f_p{i}, %f_dcap;"),
                "mul.f32 %f_tmp, %f_tmp, %f_scale_ln;".into(),
                "setp.eq.f32 %p_m2, %f_tmp, 0f00000000;".into(),
                format!("mul.f32 %f_s{c}, %f_tmp, %f_dp{c};"),
                format!("selp.f32 %f_s{c}, 0f00000000, %f_s{c}, %p_m2;"),
            ]);
        }
    };
    let emit_pair_softmax_ds = |body: &mut Vec<String>| {
        emit_bwd_warp_all_vis(body);
        if !spec.softcap {
            body.push("neg.f32 %f_neg_lse, %f_lse;".into());
        }
        emit_pair_tmem_ld(body, 0, 0);
        for chunk in 0..4u32 {
            let col_base = chunk * 16;
            let cur_off = (chunk % 2) * 16;
            cute::emit_tcgen05_wait_ld(body);
            if chunk + 1 < 4 {
                emit_pair_tmem_ld(body, (chunk + 1) * 16, ((chunk + 1) % 2) * 16);
            } else {
                body.extend([
                    "tcgen05.fence::before_thread_sync;".into(),
                    "bar.warp.sync 0xffffffff;".into(),
                    "@!%p_l0 bra L_P2_SE_DONE;".into(),
                ]);
                emit_arrive_leader(body, s_empty_bar_off);
                body.push("L_P2_SE_DONE:".into());
            }
            for half in 0..2u32 {
                let c_off = half * 8;
                let reg_off = cur_off + c_off;
                let col8 = col_base + c_off;
                body.push(format!("@!%p_vm bra L_P2_MASK_{chunk}_{half};"));
                emit_pair_half_alu(body, reg_off, col8, false);
                body.extend([
                    format!("bra L_P2_STOR_{chunk}_{half};"),
                    format!("L_P2_MASK_{chunk}_{half}:"),
                ]);
                emit_pair_half_alu(body, reg_off, col8, true);
                body.push(format!("L_P2_STOR_{chunk}_{half}:"));
                let rel_reg = if col8 == 0 {
                    "%r_row_swz"
                } else {
                    body.push(format!("xor.b32 %r_swz, %r_row_swz, {};", col8 * 2));
                    "%r_swz"
                };
                body.extend([
                    format!("@%p_same_cta add.u32 %r_p_off, %r_p_st_base, {rel_reg};"),
                    format!("@%p_peer_cta cvt.u64.u32 %rd_p_peer, {rel_reg};"),
                    "@%p_peer_cta add.u64 %rd_p_peer, %rd_p_peer_base, %rd_p_peer;".into(),
                ]);
                for pair in 0..4u32 {
                    body.push(format!("cvt.rn.bf16x2.f32 %r_p{pair}, %f_p{}, %f_p{};", pair * 2 + 1, pair * 2));
                }
                body.extend([
                    "@%p_same_cta st.shared.v4.b32 [%r_p_off], {%r_p0, %r_p1, %r_p2, %r_p3};".into(),
                    "@%p_peer_cta st.shared::cluster.v4.b32 [%rd_p_peer], {%r_p0, %r_p1, %r_p2, %r_p3};".into(),
                ]);
                for pair in 0..4u32 {
                    body.push(format!(
                        "cvt.rn.bf16x2.f32 %r_p{pair}, %f_s{}, %f_s{};",
                        reg_off + pair * 2 + 1,
                        reg_off + pair * 2,
                    ));
                }
                body.extend([
                    format!("@%p_same_cta st.shared.v4.b32 [%r_p_off + {ds_t_delta}], {{%r_p0, %r_p1, %r_p2, %r_p3}};"),
                    format!("@%p_peer_cta st.shared::cluster.v4.b32 [%rd_p_peer + {ds_t_delta}], {{%r_p0, %r_p1, %r_p2, %r_p3}};"),
                    format!("add.u32 %r_p_off, %r_ds_q_half, {rel_reg};"),
                    "st.shared.v4.b32 [%r_p_off], {%r_p0, %r_p1, %r_p2, %r_p3};".into(),
                ]);
            }
        }
    };
    let emit_pair_vis_mask = |body: &mut Vec<String>| {
        match spec.walk_mask() {
            AttentionMask::Full => body.extend([
                "mov.u32 %r_vm_lo, %r_kv_half_base;".into(),
                "mov.u32 %r_vm_hi, %r_seq_kv;".into(),
            ]),
            AttentionMask::Causal => body.extend([
                "mov.u32 %r_vm_lo, %r_kv_half_base;".into(),
                "add.u32 %r_vm_hi, %r_q_tok, 1;".into(),
                "min.u32 %r_vm_hi, %r_vm_hi, %r_seq_kv;".into(),
            ]),
            AttentionMask::SlidingWindow { window_size } => body.extend([
                "add.u32 %r_vm_hi, %r_q_tok, 1;".into(),
                format!("setp.ge.u32 %p_vm, %r_vm_hi, {window_size};"),
                format!("sub.u32 %r_vm_lo, %r_vm_hi, {window_size};"),
                "selp.u32 %r_vm_lo, %r_vm_lo, 0, %p_vm;".into(),
                "max.u32 %r_vm_lo, %r_vm_lo, %r_kv_half_base;".into(),
                "min.u32 %r_vm_hi, %r_vm_hi, %r_seq_kv;".into(),
            ]),
        }
        body.extend([
            "add.u32 %r_vm_t, %r_kv_half_base, 64;".into(),
            "min.u32 %r_vm_hi, %r_vm_hi, %r_vm_t;".into(),
        ]);
        emit_64bit_range_mask(body, "%p_in_q", "%r_kv_half_base");
    };
    let emit_pair_col_addrs = |body: &mut Vec<String>| {
        if stages == 2 {
            body.extend([
                format!("add.u32 %r_q_col_addr, %r_do_addr, {do_bytes};"),
                format!("add.u32 %r_do_col_addr, %r_q_col_addr, {q_bytes};"),
            ]);
        } else {
            body.extend([
                "mov.u32 %r_q_col_addr, %r_q_addr;".into(),
                "mov.u32 %r_do_col_addr, %r_do_addr;".into(),
            ]);
        }
    };
    let emit_pair_advance_q_stage = |body: &mut Vec<String>| {
        body.extend([
            "xor.b32 %r_par, %r_par, 1;".into(),
            "add.u32 %r_kidx, %r_kidx, 1;".into(),
        ]);
        if stages == 2 {
            body.extend([
                "xor.b32 %r_q_stage, %r_q_stage, 1;".into(),
                "setp.eq.u32 %p_q_end, %r_q_stage, 0;".into(),
                "@%p_q_end xor.b32 %r_q_par, %r_q_par, 1;".into(),
            ]);
        } else {
            body.push("xor.b32 %r_q_par, %r_q_par, 1;".into());
        }
    };
    let emit_pair_tile_stats = |body: &mut Vec<String>| {
        body.extend([
            "add.u32 %r_q_tok, %r_q_local_base, %r_local_row;".into(),
            "setp.lt.u32 %p_in_q, %r_q_tok, %r_seq_q;".into(),
            "mov.f32 %f_lse, %f_lse_next;".into(),
            "mov.f32 %f_drow, %f_drow_next;".into(),
        ]);
        if spec.keeps_tail() {
            body.push("mov.f32 %f_lse_tail0, %f_lse_tail1;".into());
        }
        emit_normalize_lse(body, "%f_lse", "%p_m2");
        emit_gradient_row(body, spec, "0", "%r_q_tok", "P2");
        emit_pair_vis_mask(body);
    };

    let mut body: Vec<String> = Vec::with_capacity(640);
    emit_pair_init(&mut body, spec, 256);
    for &(off, count) in &[
        (kv_bar_off, 1u32),
        (s_bar_off, 1),
        (dp_bar_off, 1),
        (dq_bar_off, 1),
        (dv_bar_off, 1),
        (dk_bar_off, 1),
        (ds_ready_bar_off, 8),
        (dq_empty_bar_off, 8),
        (s_empty_bar_off, 8),
        (dk_done_bar_off, 1),
    ] {
        body.push(format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {off}], {count};"));
    }
    if stages == 1 {
        body.push(format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {do_col_bar_off}], 1;"));
        body.push(format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {q_col_bar_off}], 1;"));
    } else {
        for st in 0..stages {
            body.push(format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {}], 1;", q_empty_bar_off + 8 * st));
        }
    }
    let q_row_init_count = if stages == 1 { 2u32 } else { 1u32 };
    for st in 0..stages {
        body.push(format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {}], {q_row_init_count};", q_row_bar_off + 8 * st));
    }
    cute::emit_tmem_alloc(&mut body, 2, "%p_alloc", "L_P2_AFTER_ALLOC", &format!("%r_smem32 + {tmem_slot_off}"), tmem_columns);
    body.extend([
        "fence.mbarrier_init.release.cluster;".into(),
        "fence.proxy.async.shared::cta;".into(),
        "tcgen05.fence::before_thread_sync;".into(),
        "barrier.cluster.arrive.release.aligned;".into(),
        "barrier.cluster.wait.acquire.aligned;".into(),
        "tcgen05.fence::after_thread_sync;".into(),
        format!("ld.shared.u32 %r_tmem_dk, [%r_smem32 + {tmem_slot_off}];"),
    ]);
    emit_pair_heads(&mut body, spec, causal_remap, 288, true, false);
    emit_tile_count(&mut body, spec, threads_per_block, slots_off);

    // 3-WG warp specialization: WG 0 (224 regs) Compute + dK/dV, WG 1 (80 regs) dQ drain, WG 2 (40 regs) Load/MMA.
    body.extend([
        "setp.lt.u32 %p_role, %r_warp, 4;".into(),
        "@%p_role bra L_P2_COMP;".into(),
        "setp.lt.u32 %p_role, %r_warp, 8;".into(),
        "@%p_role bra L_P2_DQ;".into(),
        "setmaxnreg.dec.sync.aligned.u32 40;".into(),
        "setp.eq.u32 %p_role, %r_warp, 8;".into(),
        "@%p_role bra L_P2_LOAD;".into(),
        "setp.eq.u32 %p_role, %r_warp, 9;".into(),
        "@%p_role bra L_P2_MMA;".into(),
        "bra L_P2_ROLE_EXIT;".into(),
    ]);

    // ---- Warp 8 (Load Warp, BOTH CTAs, 40 regs) ----
    body.extend([
        "L_P2_LOAD:".into(),
        "bar.warp.sync 0xffffffff;".into(),
        "elect.sync _|%p_done, 0xffffffff;".into(),
        "@!%p_done bra L_P2_ROLE_EXIT;".into(),
        "mad.lo.u32 %r_kv_local_base, %r_rank, 64, %r_kv_base;".into(),
        "add.u32 %r_kv_hi_base, %r_kv_base, 64;".into(),
        format!("mul.lo.u32 %r_k_col_base, %r_rank, {half_d};"),
        format!("mul.lo.u32 %r_v_col_base, %r_rank, {half_dv};"),
    ]);
    emit_load_kv_raw(&mut body);
    body.extend([
        "setp.eq.u32 %p_q_end, %r_tiles, 0;".into(),
        "@%p_q_end bra L_P2_ROLE_EXIT;".into(),
    ]);
    for pre in 0..stages {
        body.extend([
            format!("mov.u32 %r_pre_idx, {pre};"),
            format!("mov.u32 %r_pre_st, {pre};"),
            "setp.ge.u32 %p_q_end, %r_pre_idx, %r_tiles;".into(),
            format!("@%p_q_end bra L_P2_LD_PRE_{pre};"),
        ]);
        emit_load_q_do_stage_raw(&mut body, "%r_pre_idx", "%r_pre_st");
        body.push(format!("L_P2_LD_PRE_{pre}:"));
    }
    if stages == 1 {
        let do_col_tx = 64 * half_dv * 2;
        let q_col_tx = 64 * half_d * 2;
        body.extend([
            "mov.u32 %r_kidx, 0;".into(),
            "mov.u32 %r_par, 0;".into(),
            "mov.u32 %r_q_stage, 0;".into(),
            "L_P2_LD1_LOOP:".into(),
            "setp.ge.u32 %p_q_end, %r_kidx, %r_tiles;".into(),
            "@%p_q_end bra L_P2_ROLE_EXIT;".into(),
        ]);
        emit_tile_origin_order(&mut body, spec, "%r_kidx", ("%r_q", "%r_bid_bh", "%r_q_head"), None, walk_order);
        body.push("mad.lo.u32 %r_q_peer_base, %r_peer, 64, %r_q;".into());
        emit_wait(&mut body, dp_bar_off, "%r_par", true, "LD1_DP");
        emit_tma_desc(&mut body, "%rd_tmap_do", "tmap_do");
        body.extend([
            format!("mad.lo.u32 %r_do_other_dst, %r_peer, {half_do_bytes}, %r_smem32;"),
            format!("add.u32 %r_do_other_dst, %r_do_other_dst, {};", q_slots_off + q_bytes),
            format!("add.u32 %r_load_bar, %r_smem32, {do_col_bar_off};"),
        ]);
        emit_tma_expect_tx(&mut body, "%r_load_bar", do_col_tx, true);
        emit_tma_tile_atoms_offset(
            &mut body, MmaDType::Bf16, SwizzleMode::B128, half_dv, (64, 64, 64),
            "%r_do_other_dst", "%rd_tmap_do", Some("%r_v_col_base"), "%r_tma_col",
            surface::tile_rows(spec, "%r_q_peer_base", "%r_bid_bh", "%r_q_head"),
            TmaCopy::PairedLoad("%r_load_bar"),
        );
        emit_wait(&mut body, s_bar_off, "%r_par", true, "LD1_S");
        emit_tma_desc(&mut body, "%rd_tmap_q", "tmap_q");
        body.extend([
            format!("mad.lo.u32 %r_q_other_dst, %r_peer, {half_q_bytes}, %r_smem32;"),
            format!("add.u32 %r_q_other_dst, %r_q_other_dst, {q_slots_off};"),
            format!("add.u32 %r_load_bar, %r_smem32, {q_col_bar_off};"),
        ]);
        emit_tma_expect_tx(&mut body, "%r_load_bar", q_col_tx, true);
        emit_tma_tile_atoms_offset(
            &mut body, MmaDType::Bf16, SwizzleMode::B128, half_d, (64, 64, 64),
            "%r_q_other_dst", "%rd_tmap_q", Some("%r_k_col_base"), "%r_tma_col",
            surface::tile_rows(spec, "%r_q_peer_base", "%r_bid_bh", "%r_q_head"),
            TmaCopy::PairedLoad("%r_load_bar"),
        );
        body.extend([
            "add.u32 %r_pre_idx, %r_kidx, 1;".into(),
            "setp.ge.u32 %p_q_end, %r_pre_idx, %r_tiles;".into(),
            "@%p_q_end bra L_P2_ROLE_EXIT;".into(),
        ]);
        emit_wait(&mut body, dv_bar_off, "%r_par", true, "LD1_DV");
        emit_stage_tma_addrs(&mut body, "%r_pre_idx", "%r_q_stage");
        emit_load_do_row_raw(&mut body);
        emit_wait(&mut body, dk_bar_off, "%r_par", true, "LD1_DK");
        emit_stage_tma_addrs(&mut body, "%r_pre_idx", "%r_q_stage");
        emit_load_q_row_raw(&mut body);
        body.extend([
            "mov.u32 %r_kidx, %r_pre_idx;".into(),
            "xor.b32 %r_par, %r_par, 1;".into(),
            "bra L_P2_LD1_LOOP;".into(),
        ]);
    } else {
        body.extend([
            "mov.u32 %r_kidx, 2;".into(),
            "mov.u32 %r_q_stage, 0;".into(),
            "mov.u32 %r_q_par, 0;".into(),
            "L_P2_LD2_LOOP:".into(),
            "setp.ge.u32 %p_q_end, %r_kidx, %r_tiles;".into(),
            "@%p_q_end bra L_P2_ROLE_EXIT;".into(),
            "mad.lo.u32 %r_bar_a, %r_q_stage, 8, %r_smem32;".into(),
            format!("add.u32 %r_bar_a, %r_bar_a, {q_empty_bar_off};"),
            "L_P2_W_LD2_QE:".into(),
            "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 %p_done, [%r_bar_a], %r_q_par;".into(),
            "@!%p_done bra L_P2_W_LD2_QE;".into(),
        ]);
        emit_load_q_do_stage_raw(&mut body, "%r_kidx", "%r_q_stage");
        body.extend([
            "add.u32 %r_kidx, %r_kidx, 1;".into(),
            "xor.b32 %r_q_stage, %r_q_stage, 1;".into(),
            "setp.eq.u32 %p_q_end, %r_q_stage, 0;".into(),
            "@%p_q_end xor.b32 %r_q_par, %r_q_par, 1;".into(),
            "bra L_P2_LD2_LOOP;".into(),
        ]);
    }

    // ---- Warp 9 (MMA Warp, CTA 0 leader lane 0 ONLY, 40 regs) ----
    body.extend([
        "L_P2_MMA:".into(),
        "@!%p_leader bra L_P2_ROLE_EXIT;".into(),
        "bar.warp.sync 0xffffffff;".into(),
        "elect.sync _|%p_role, 0xffffffff;".into(),
        "@!%p_role bra L_P2_ROLE_EXIT;".into(),
    ]);
    emit_wait(&mut body, kv_bar_off, "0", true, "MMA_KV");
    body.extend([
        "setp.eq.u32 %p_q_end, %r_tiles, 0;".into(),
        "@%p_q_end bra L_P2_MMA_EMPTY;".into(),
        "setp.lt.u32 %p_acc_zero, %r_tid, 0;".into(),
        "setp.eq.u32 %p_acc_one, %r_tid, %r_tid;".into(),
        "setp.lt.u32 %p_acc_kv, %r_tid, 0;".into(),
        "mov.u32 %r_kidx, 0;".into(),
        "mov.u32 %r_par, 0;".into(),
        "mov.u32 %r_q_stage, 0;".into(),
        "mov.u32 %r_q_par, 0;".into(),
        "L_P2_MMA_LOOP:".into(),
        "setp.ge.u32 %p_q_end, %r_kidx, %r_tiles;".into(),
        "@%p_q_end bra L_P2_MMA_DONE;".into(),
        format!("mad.lo.u32 %r_q_addr, %r_q_stage, {q_stage_stride}, %r_smem32;"),
        format!("add.u32 %r_q_addr, %r_q_addr, {q_slots_off};"),
        format!("add.u32 %r_do_addr, %r_q_addr, {q_bytes};"),
        "mad.lo.u32 %r_bar_a, %r_q_stage, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar_a, %r_bar_a, {q_row_bar_off};"),
        "L_P2_W_MMA_QR:".into(),
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 %p_done, [%r_bar_a], %r_q_par;".into(),
        "@!%p_done bra L_P2_W_MMA_QR;".into(),
        "@!%p_acc_kv bra L_P2_MMA_SE_OK;".into(),
        "xor.b32 %r_prev_par, %r_par, 1;".into(),
    ]);
    emit_wait(&mut body, s_empty_bar_off, "%r_prev_par", true, "MMA_SE");
    body.extend([
        "tcgen05.fence::after_thread_sync;".into(),
        "L_P2_MMA_SE_OK:".into(),
    ]);
    emit_tcgen05_pair_gemm_issue(
        &mut body, 128, value_cols, false, false, ("%r_do_addr", 0), ("%r_smem32", v_off), ("%r_tmem_dk", dp_tmem_off), "%p_acc_zero", dp_bar_off,
    );
    emit_tcgen05_pair_gemm_issue(
        &mut body, 128, head_cols, false, false, ("%r_q_addr", 0), ("%r_smem32", k_s_off), ("%r_tmem_dk", s_tmem_off), "%p_acc_zero", s_bar_off,
    );
    emit_wait(&mut body, ds_ready_bar_off, "%r_par", true, "MMA_DS");
    body.push("tcgen05.fence::after_thread_sync;".into());
    emit_pair_col_addrs(&mut body);
    if stages == 1 {
        emit_wait(&mut body, do_col_bar_off, "%r_par", true, "MMA_DOCOL");
    }
    emit_tcgen05_pair_gemm_issue(
        &mut body, value_cols, 128, true, true, ("%r_smem32", p_t_off), ("%r_do_col_addr", 0), ("%r_tmem_dk", dv_tmem_off), "%p_acc_kv", dv_bar_off,
    );
    if stages == 1 {
        emit_wait(&mut body, q_col_bar_off, "%r_par", true, "MMA_QCOL");
    }
    emit_tcgen05_pair_gemm_issue(
        &mut body, head_cols, 128, true, true, ("%r_smem32", ds_t_off), ("%r_q_col_addr", 0), ("%r_tmem_dk", 0), "%p_acc_kv", dk_bar_off,
    );
    if stages == 2 {
        body.extend([
            "add.u32 %r_pre_idx, %r_kidx, 2;".into(),
            "setp.lt.u32 %p_q_end, %r_pre_idx, %r_tiles;".into(),
            "@!%p_q_end bra L_P2_MMA_QE_KEPT;".into(),
            "mad.lo.u32 %r_bar_a, %r_q_stage, 8, %r_smem32;".into(),
            format!("add.u32 %r_bar_a, %r_bar_a, {q_empty_bar_off};"),
        ]);
        cute::emit_tcgen05_commit(&mut body, 2, None, "%r_bar_a", Some("%rh_mcast"));
        body.push("L_P2_MMA_QE_KEPT:".into());
    }
    body.extend([
        "@!%p_acc_kv bra L_P2_MMA_DQE_OK;".into(),
        "xor.b32 %r_prev_par, %r_par, 1;".into(),
    ]);
    emit_wait(&mut body, dq_empty_bar_off, "%r_prev_par", true, "MMA_DQE");
    body.extend([
        "tcgen05.fence::after_thread_sync;".into(),
        "L_P2_MMA_DQE_OK:".into(),
    ]);
    emit_tcgen05_pair_gemm_issue(
        &mut body, head_cols, 128, false, true, ("%r_smem32", ds_q_off), ("%r_smem32", k_dq_off), ("%r_tmem_dk", dq_tmem_off), "%p_acc_zero", dq_bar_off,
    );
    body.push("setp.eq.u32 %p_acc_kv, %r_tid, %r_tid;".into());
    emit_pair_advance_q_stage(&mut body);
    body.extend([
        "bra L_P2_MMA_LOOP;".into(),
        "L_P2_MMA_DONE:".into(),
        format!("add.u32 %r_bar_a, %r_smem32, {dk_done_bar_off};"),
    ]);
    cute::emit_tcgen05_commit(&mut body, 2, None, "%r_bar_a", Some("%rh_mcast"));
    body.extend([
        "bra L_P2_ROLE_EXIT;".into(),
        "L_P2_MMA_EMPTY:".into(),
        format!("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_smem32 + {dk_done_bar_off}];"),
        format!("add.u32 %r_bar_a, %r_smem32, {dk_done_bar_off};"),
        "cvt.u64.u32 %rd_p_peer, %r_bar_a;".into(),
        "mapa.shared::cluster.u64 %rd_p_peer, %rd_p_peer, 1;".into(),
        "mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%rd_p_peer];".into(),
        "L_P2_ROLE_EXIT:".into(),
        "barrier.cluster.arrive.release.aligned;".into(),
        "barrier.cluster.wait.acquire.aligned;".into(),
        "ret;".into(),
    ]);

    // ---- WG 1 (Dedicated dQ Drain WG, 80 regs, warps 4..8) ----
    body.extend([
        "L_P2_DQ:".into(),
        "setmaxnreg.dec.sync.aligned.u32 80;".into(),
        "shl.b32 %r_tmem_row, %r_wq, 21;".into(),
        "add.u32 %r_tmem_row, %r_tmem_row, %r_tmem_dk;".into(),
        format!("add.u32 %r_tmem_dq_row, %r_tmem_row, {dq_tmem_off};"),
    ]);
    emit_dq_base(&mut body, spec);
    body.extend([
        "mov.u32 %r_kidx, 0;".into(),
        "mov.u32 %r_par, 0;".into(),
        "L_P2_DQ_LOOP:".into(),
        "setp.ge.u32 %p_q_end, %r_kidx, %r_tiles;".into(),
        "@%p_q_end bra L_P2_DQ_EXIT;".into(),
    ]);
    emit_wait(&mut body, dq_bar_off, "%r_par", true, "DQ_WG");
    body.push("tcgen05.fence::after_thread_sync;".into());
    emit_tile_origin_order(&mut body, spec, "%r_kidx", ("%r_q", "%r_bid_bh", "%r_q_head"), None, walk_order);
    body.extend([
        "mad.lo.u32 %r_q_tok, %r_rank, 64, %r_q;".into(),
        "add.u32 %r_q_tok, %r_q_tok, %r_local_row;".into(),
        "setp.lt.u32 %p_in_q, %r_q_tok, %r_seq_q;".into(),
    ]);
    let dq_drained = emit_pair_tmem_grad_out(
        &mut body,
        spec,
        Side::Query,
        ("%r_tmem_dq_row", "%rd_ptr", "%rd_dq_base"),
        (("%r_q_tok", "%r_seq_q"), ("%r_bid_bh", "%r_q_head")),
        spec.head_dim,
        16,
        "DQ_WS",
        (None, "%p_in_q"),
        "red.global.add.v4.f32",
    );
    let mut dq_rel = vec![
        "tcgen05.fence::before_thread_sync;".into(),
        "bar.warp.sync 0xffffffff;".into(),
        "@!%p_l0 bra L_P2_DQ_REL_DONE;".into(),
    ];
    emit_arrive_leader(&mut dq_rel, dq_empty_bar_off);
    dq_rel.push("L_P2_DQ_REL_DONE:".into());
    body.splice(dq_drained..dq_drained, dq_rel);
    body.extend([
        "add.u32 %r_kidx, %r_kidx, 1;".into(),
        "xor.b32 %r_par, %r_par, 1;".into(),
        "bra L_P2_DQ_LOOP;".into(),
        "L_P2_DQ_EXIT:".into(),
        "tcgen05.fence::before_thread_sync;".into(),
        "barrier.cluster.arrive.release.aligned;".into(),
        "barrier.cluster.wait.acquire.aligned;".into(),
        "ret;".into(),
    ]);

    // ---- WG 0 (Compute WG, 224 regs, warps 0..4) ----
    body.extend([
        "L_P2_COMP:".into(),
        "setmaxnreg.inc.sync.aligned.u32 224;".into(),
        "setp.eq.u32 %p_same_cta, %r_half, %r_rank;".into(),
        "not.pred %p_peer_cta, %p_same_cta;".into(),
        "ld.param.f32 %f_scale, [scale_log2e];".into(),
        format!("mul.f32 %f_scale_ln, %f_scale, {LN2_F32_HEX};"),
        "ld.param.u64 %rd_lse_base, [ptr_lse];".into(),
        "cvta.to.global.u64 %rd_lse_base, %rd_lse_base;".into(),
    ]);
    emit_d_rows_base(&mut body, spec);
    emit_softcap_constants(&mut body, spec);
    body.extend([
        "mad.lo.u32 %r_ds_q_half, %r_half, 8192, %r_smem32;".into(),
        format!("add.u32 %r_ds_q_half, %r_ds_q_half, {ds_q_off};"),
        "mad.lo.u32 %r_p_st_base, %r_rank, 8192, %r_smem32;".into(),
        format!("add.u32 %r_p_st_base, %r_p_st_base, {p_t_off};"),
        "cvt.u64.u32 %rd_p_peer_base, %r_p_st_base;".into(),
        "mapa.shared::cluster.u64 %rd_p_peer_base, %rd_p_peer_base, %r_peer;".into(),
        "mad.lo.u32 %r_kv_local_base, %r_rank, 64, %r_kv_base;".into(),
        "mad.lo.u32 %r_kv_half_base, %r_half, 64, %r_kv_base;".into(),
        "add.u32 %r_kv_tok, %r_kv_local_base, %r_local_row;".into(),
        "shl.b32 %r_tmem_row, %r_wq, 21;".into(),
        "add.u32 %r_tmem_s_row, %r_tmem_row, %r_tmem_dk;".into(),
        format!("add.u32 %r_tmem_s_row, %r_tmem_s_row, {s_tmem_off};"),
    ]);
    emit_smem_ld_addr(
        &mut body, "%r_row_swz", "0", "%r_local_row", "0", 64, 128, 128, 0, true, SwizzleMode::B128, "%r_swz",
    );
    body.extend([
        "mov.u32 %r_kidx, 0;".into(),
        "mov.u32 %r_par, 0;".into(),
        "setp.ge.u32 %p_q_end, %r_kidx, %r_tiles;".into(),
        "@%p_q_end bra L_P2_NO_TILE;".into(),
    ]);
    emit_pair_prefetch_stats(&mut body, "%r_kidx", "0");
    body.push("L_P2_LOOP:".into());
    emit_tile_origin_order(&mut body, spec, "%r_kidx", ("%r_q", "%r_bid_bh", "%r_q_head"), None, walk_order);
    body.push("mad.lo.u32 %r_q_local_base, %r_rank, 64, %r_q;".into());
    emit_pair_tile_stats(&mut body);
    emit_wait(&mut body, dp_bar_off, "%r_par", true, "DP");
    emit_wait(&mut body, s_bar_off, "%r_par", true, "S");
    body.extend([
        "tcgen05.fence::after_thread_sync;".into(),
        "setp.eq.u32 %p_q_end, %r_kidx, 0;".into(),
        "@%p_q_end bra L_P2_SMEM_OK;".into(),
        "xor.b32 %r_prev_par, %r_par, 1;".into(),
    ]);
    emit_wait(&mut body, dv_bar_off, "%r_prev_par", true, "COMP_DV");
    emit_wait(&mut body, dk_bar_off, "%r_prev_par", true, "COMP_DK");
    emit_wait(&mut body, dq_bar_off, "%r_prev_par", true, "COMP_DQ");
    body.extend([
        "fence.proxy.async.shared::cluster;".into(),
        "L_P2_SMEM_OK:".into(),
    ]);
    emit_pair_softmax_ds(&mut body);
    body.extend([
        "fence.proxy.async.shared::cluster;".into(),
        "bar.warp.sync 0xffffffff;".into(),
        "@!%p_l0 bra L_P2_DS_SENT;".into(),
    ]);
    emit_arrive_leader(&mut body, ds_ready_bar_off);
    body.extend([
        "L_P2_DS_SENT:".into(),
        "add.u32 %r_pre_idx, %r_kidx, 1;".into(),
        "setp.lt.u32 %p_q_end, %r_pre_idx, %r_tiles;".into(),
        "@!%p_q_end bra L_P2_NO_TILE;".into(),
    ]);
    emit_pair_prefetch_stats(&mut body, "%r_pre_idx", "NEXT");
    body.extend([
        "mov.u32 %r_kidx, %r_pre_idx;".into(),
        "xor.b32 %r_par, %r_par, 1;".into(),
        "bra L_P2_LOOP;".into(),
        "L_P2_NO_TILE:".into(),
    ]);
    emit_wait(&mut body, dk_done_bar_off, "0", true, "DK_DONE");
    body.extend([
        "tcgen05.fence::after_thread_sync;".into(),
        "setp.gt.u32 %p_acc_kv, %r_tiles, 0;".into(),
    ]);

    // Epilogue (WG 0): store stationary dK and dV, release TMEM before final store.
    emit_gradient_bases(&mut body, spec);
    body.extend([
        "add.u32 %r_tmem_dk_row, %r_tmem_row, %r_tmem_dk;".into(),
        format!("add.u32 %r_tmem_dv_row, %r_tmem_dk_row, {dv_tmem_off};"),
        "setp.lt.u32 %p_in_kv, %r_kv_tok, %r_seq_kv;".into(),
    ]);
    emit_pair_dkv_epilogue_and_dealloc(&mut body, spec, tmem_columns, "P2");

    blackwell_bwd_ptx_kernel(
        spec,
        threads_per_block,
        Some([2, 1, 1]),
        false,
        [
            surface::surface_registers(spec, &["0", "1"]),
            vec![
                PtxRegDecl::named(
                    PtxType::Pred,
                    &[
                        "%p_w0",
                        "%p_l0",
                        "%p_role",
                        "%p_alloc",
                        "%p_leader",
                        "%p_mma",
                        "%p_mma_acc",
                        "%p_mma_k",
                        "%p_same_cta",
                        "%p_peer_cta",
                        "%p_done",
                        "%p_acc_zero",
                        "%p_acc_one",
                        "%p_acc_kv",
                        "%p_q_end",
                        "%p_in_q",
                        "%p_pf_in_q",
                        "%p_in_kv",
                        "%p_mask",
                        "%p_m2",
                        "%p_vm",
                        "%p_cyc",
                    ],
                ),
                PtxRegDecl::named(PtxType::B16, &["%rh_mcast"]),
                PtxRegDecl::bank(PtxType::B32, "%r_p", 4),
                PtxRegDecl::named(
                    PtxType::B32,
                    &["%r_tmem_dk", "%r_tmem_dst", "%r_idesc"],
                ),
                PtxRegDecl::named(
                    PtxType::U32,
                    &[
                        "%r_tid",
                        "%r_warp",
                        "%r_lane",
                        "%r_wq",
                        "%r_local_row",
                        "%r_half",
                        "%r_ctarank",
                        "%r_rank",
                        "%r_peer",
                        "%r_smem32",
                        "%r_k_addr",
                        "%r_kdq_addr",
                        "%r_kdq_hi_addr",
                        "%r_v_addr",
                        "%r_q_slots",
                        "%r_q_addr",
                        "%r_do_addr",
                        "%r_q_col_addr",
                        "%r_do_col_addr",
                        "%r_q_stage",
                        "%r_q_par",
                        "%r_pre_idx",
                        "%r_pre_st",
                        "%r_prev_par",
                        "%r_prev_st",
                        "%r_load_q0",
                        "%r_load_q64",
                        "%r_load_q",
                        "%r_load_bh",
                        "%r_load_head",
                        "%r_load_slot",
                        "%r_load_do",
                        "%r_load_qcol",
                        "%r_load_qcol_hi",
                        "%r_load_docol",
                        "%r_load_docol_hi",
                        "%r_load_bar",
                        "%r_p_addr",
                        "%r_ds_q_addr",
                        "%r_ds_q_half",
                        "%r_ds_t_addr",
                        "%r_q_other_dst",
                        "%r_do_other_dst",
                        "%r_k_col_base",
                        "%r_v_col_base",
                        "%r_tma_col",
                        "%r_tmem_row",
                        "%r_tmem_dk_row",
                        "%r_tmem_dv_row",
                        "%r_tmem_s_row",
                        "%r_tmem_dp_row",
                        "%r_tmem_dq_row",
                        "%r_tmem_col",
                        "%r_bid_kv_blk",
                        "%r_bid_kv",
                        "%r_bid_bh",
                        "%r_kv_base",
                        "%r_kv_local_base",
                        "%r_kv_hi_base",
                        "%r_kv_half_base",
                        "%r_p_st_base",
                        "%r_row_swz",
                        "%r_kv_tok",
                        "%r_seq_q",
                        "%r_seq_kv",
                        "%r_q0",
                        "%r_q_end",
                        "%r_q_lim",
                        "%r_q_tiles",
                        "%r_cyc_off",
                        "%r_cyc_tmp",
                        "%r_tiles",
                        "%r_kidx",
                        "%r_par",
                        "%r_q",
                        "%r_q_local_base",
                        "%r_q_peer_base",
                        "%r_q_tok",
                        "%r_pf_q",
                        "%r_pf_bh",
                        "%r_pf_head",
                        "%r_pf_tok",
                        "%r_bar_a",
                        "%r_step_a",
                        "%r_step_b",
                        "%r_p_off",
                        "%r_swz",
                        "%r_vm_lo",
                        "%r_vm_hi",
                        "%r_vm_t",
                        "%r_vm0",
                        "%r_vm1",
                    ],
                ),
                bwd_tma_u64_regs(&[
                    "%rd_dk_ptr", "%rd_dv_ptr", "%rd_p_peer_base", "%rd_p_peer", "%rd_desc_a", "%rd_desc_b", "%rd_vm",
                ]),
                PtxRegDecl::bank(PtxType::F32, "%f_s", 32),
                PtxRegDecl::bank(PtxType::F32, "%f_p", 8),
                PtxRegDecl::bank(PtxType::F32, "%f_dp", 32),
                PtxRegDecl::named(PtxType::F32, &["%f_lse_next", "%f_drow_next"]),
                bwd_blackwell_f32_regs(),
            ],
            tma_atom_loop_registers(),
            surface::causal_grid_remap_registers(causal_remap),
        ]
        .concat(),
        body,
    )
}

/// Builds a Blackwell (`sm_100a`/`sm_103a`) backward's pass of the queries' gradient (`AttentionDirection::BackwardDq`):
/// the CTA holds a tile of queries and their output gradient, a row a thread, and walks the tiles of keys and values they
/// reach on the ring of `emit_query_ring`, which thread 0 loads. Each tile thread 32 issues its scores and `dP` side by
/// side in tensor memory past `dQ`'s columns; every thread takes its row's probabilities and `dS` of both at once into
/// `dS`'s tile; thread 32 adds the tile's part of `dQ` (`dS · K`) into its columns, which hold it across the walk. Once
/// through, `dQ` goes out through its staged rows (`emit_staged_query_grads`), each written once.
///
/// Tensor memory (`plan::walk_columns`): `[0, head_cols)` `dQ`, then the scores' `block_kv` columns and `dP`'s.
pub(super) fn build_blackwell_tcgen05_attn_dq_kernel(spec: &AttentionCodegenSpec, tmem_columns: u32, threads: u32) -> PtxKernel {
    let head_cols = spec.head_cols();
    let value_cols = spec.value_cols();
    let ((ring_a, ring_b), (held_a, held_b)) = ring_slots(spec);
    let p_swizzle = effective_local_swizzle(spec.dtype, spec.block_kv, spec.swizzle);
    let d_swizzle = effective_local_swizzle(spec.dtype, head_cols, spec.swizzle);
    let halves = spec.surface.split_grads;
    let rows = surface::bias_sums_rows(spec);
    // Shared memory: the barriers (the held tiles', the scores', `dP`'s, `dQ`'s; the ring's from `q_bars_off`), the
    // tensor memory's slot, the spans' reach and the skipped tiles' words; the held query tile and output gradient; the
    // ring's stages of keys and values; `dS`; an fp32 output gradient's halves (`plan::compute_prefill_smem_for_cfg`).
    let (held_bar, s_bar, dp_bar, dq_bar, tmem_slot) = (0u32, 8u32, 16u32, 24u32, 32u32);
    let dq_asym = is_dq_asym_staged(spec);
    let (q_bars_off, v_bar_off) = (64u32, 80u32);
    let slots_off = bwd_blackwell_slots_off(spec);
    let skip_smem = BwdSkipSmem::of(spec, slots_off, threads);
    let (held_off, q_off) = (skip_smem.k_off, skip_smem.k_off + held_a + held_b);
    let ds_off = q_off + spec.stages * (ring_a + ring_b);
    let ds_tmem = dq_packs_ds_in_tmem(NvidiaIsaFamily::BlackwellTcgen05Tmem, spec.dtype, spec.block_kv, head_cols);
    let half_tile = align_up(spec.dtype.checked_tile_bytes(spec.block_q * value_cols).unwrap_or(0), 1024);
    let x16_chunks = spec.block_kv / 16;
    let single = spec.single_visit();
    let (s_tmem_off, ds_tmem_off, dq_tmem_off) = match single {
        Some(one) => (0, 0, one.dq),
        None => (head_cols, head_cols + 2 * spec.block_kv, 0),
    };
    let dp_tmem_off = s_tmem_off + spec.block_kv;

    let mut body: Vec<String> = Vec::with_capacity(256);
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.extend([
        "mov.u32 %r_tid, %tid.x;".into(),
        "shr.u32 %r_warp, %r_tid, 5;".into(),
        "setp.eq.u32 %p_w0, %r_tid, 0;".into(),
        "setp.eq.u32 %p_alloc, %r_warp, 0;".into(),
        "setp.eq.u32 %p_mma, %r_tid, 32;".into(),
        "setp.lt.u32 %p_acc_zero, %r_tid, 0;".into(),
        "setp.eq.u32 %p_acc_one, %r_tid, %r_tid;".into(),
        "setp.lt.u32 %p_acc_dq, %r_tid, 0;".into(),
        "mov.u64 %rd_smem, smem_buf;".into(),
        "cvt.u32.u64 %r_smem32, %rd_smem;".into(),
    ]);
    for bar in [held_bar, s_bar, dp_bar, dq_bar] {
        body.push(format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {bar}], 1;"));
    }
    if dq_asym {
        for bar in [q_bars_off, q_bars_off + 8, v_bar_off] {
            body.push(format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {bar}], 1;"));
        }
    } else {
        for stage in 0..spec.stages {
            body.push(format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {}], 1;", q_bars_off + stage * 8));
        }
    }
    cute::emit_tmem_alloc(&mut body, 1, "%p_alloc", "L_DQ_AFTER_ALLOC", &format!("%r_smem32 + {tmem_slot}"), tmem_columns);
    body.extend([
        "fence.proxy.async.shared::cta;".into(),
        "tcgen05.fence::before_thread_sync;".into(),
        "bar.sync 0;".into(),
        "tcgen05.fence::after_thread_sync;".into(),
        format!("ld.shared.u32 %r_tmem_base, [%r_smem32 + {tmem_slot}];"),
        "shl.b32 %r_tmem_row, %r_warp, 21;".into(),
        "add.u32 %r_tmem_s_row, %r_tmem_row, %r_tmem_base;".into(),
        format!("add.u32 %r_tmem_s_row, %r_tmem_s_row, {s_tmem_off};"),
    ]);
    let dq_causal_remap =
        spec.walk_mask() == AttentionMask::Causal && spec.surface.spans.is_none();
    if dq_causal_remap {
        body.push("ld.param.u32 %r_seq_kv, [seq_kv];".into());
        surface::emit_causal_tile_outer_remap_banded(&mut body, 1, 1, true, "%r_q", dq_causal_l2_band(spec));
        body.push(format!("mul.lo.u32 %r_q, %r_q, {};", spec.tile_tokens()));
    } else {
        emit_bwd_dq_q_origin(&mut body, spec);
    }
    emit_bwd_tma_params(&mut body);
    emit_d_rows_base(&mut body, spec);
    if dq_causal_remap {
        surface::emit_query_heads_on(&mut body, spec, "%r_cg_y", "%r_cg_z");
    } else {
        surface::emit_query_heads(&mut body, spec);
    }
    surface::emit_surface_setup(&mut body, spec);
    emit_softcap_constants(&mut body, spec);
    emit_f16_ds_init(&mut body, spec);
    emit_tcgen05_local_row_map(&mut body, spec.block_q, "%r_tid", "%r_warp", "%r_local_q", "%p_active_q", "%r_lane");
    // The thread's row: its statistics and terms, once.
    let qrow_dq = if spec.packed_heads > 1 {
        body.push("mov.u32 %r_q_row_base, %r_q;".into());
        surface::emit_query_row(&mut body, spec, "0", "%r_local_q")
    } else {
        body.push("add.u32 %r_q_tok, %r_q, %r_local_q;".into());
        surface::query_row(spec, "0")
    };
    body.extend([
        "setp.lt.u32 %p_in_q, %r_q_tok, %r_seq_q;".into(),
        "and.pred %p_load_q, %p_active_q, %p_in_q;".into(),
        "mov.f32 %f_lse, 0f00000000;".into(),
        "mov.f32 %f_drow, 0f00000000;".into(),
    ]);
    surface::emit_lse_tail_zero(&mut body, spec, "0");
    body.push("@!%p_load_q bra L_DQ_ROW_LOADED;".into());
    surface::emit_stats_row_offset(&mut body, (&qrow_dq.bh, &qrow_dq.tok), "%rd_tmp");
    body.extend(["add.u64 %rd_ptr, %rd_lse_base, %rd_off;".into(), "ld.global.f32 %f_lse, [%rd_ptr];".into()]);
    emit_d_row_load(&mut body, spec, "%f_drow");
    surface::emit_lse_tail_load(&mut body, spec, "0");
    body.push("L_DQ_ROW_LOADED:".into());
    emit_gradient_row(&mut body, spec, "0", "%r_q_tok", "DQ");
    surface::emit_row_terms(&mut body, spec, "0");
    if rows {
        body.push("mov.f32 %f_grow0, 0f00000000;".into());
    }
    let held_do_off = held_off + held_a;
    emit_held_query_tiles(&mut body, spec, Some((held_off, held_do_off)), &format!("%r_smem32 + {held_bar}"));
    emit_normalize_lse(&mut body, "%f_lse", "%p_m2");
    // An fp32 output gradient's halves come of its tile once it lands, for every tile's `dP`.
    if halves {
        body.extend([
            "L_WAIT_HELD:".into(),
            format!("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_done, [%r_smem32 + {held_bar}], 0;"),
            "@!%p_done bra L_WAIT_HELD;".into(),
            format!("add.u32 %r_do_addr, %r_smem32, {held_do_off};"),
            "mov.u32 %r_dhi_addr, %r_do_addr;".into(),
            format!("add.u32 {LO_HALF}, %r_do_addr, {half_tile};"),
        ]);
        emit_halves_tiles(&mut body, spec, ("%r_do_addr", "%r_dhi_addr", LO_HALF), threads, "DQH", (false, true));
    }
    let dq_dp_family = |b_off| DpFamily::Tcgen05 {
        bar_off: dp_bar,
        a_off: held_do_off,
        a_lo_off: if halves { held_do_off + half_tile } else { 0 },
        b_off,
        dst_off: dp_tmem_off,
    };
    // A tile's scores and `dP`, side by side, from thread 32, of the keys and values at `k` and `v`.
    let score = |body: &mut Vec<String>, (k, v): (&str, &str)| {
        emit_tcgen05_gemm_issue(
            body,
            spec.dtype,
            spec.block_q,
            spec.block_kv,
            head_cols,
            false,
            false,
            d_swizzle,
            d_swizzle,
            &[(("%r_smem32", held_off), (k, 0))],
            ("%r_tmem_base", s_tmem_off),
            "%p_acc_zero",
            s_bar,
        );
        emit_dp_product(body, spec, dq_dp_family(0), ("%r_smem32", v), "%r_tmem_base", (0, spec.block_kv));
    };
    // The ring of tiles of keys and values: thread 0 loads, thread 32 multiplies, and no meeting of the CTA comes between
    // a stage's refill and the next tile's scores, so that neither waits for what only the other needs (as the walk of
    // the queries' ring, `build_blackwell_tcgen05_attn_bwd_kernel`). A tile's scores issue as the tile before's part of
    // `dQ` multiplies; its stage refills once that part has read it, and `dS` is rewritten once it has.
    let skip = bwd_skips_bits(spec);
    let active = skip.then_some(skip_smem.active_q_off);
    let stride = ring_a + ring_b;
    emit_tile_count(&mut body, spec, threads, slots_off);
    body.extend([
        "mov.u32 %r_iter_phase, 0;".into(),
        "mov.u32 %r_load_stage, 0;".into(),
        "mov.u32 %r_stage, 0;".into(),
        "mov.u32 %r_par, 0;".into(),
        // Thread 32's products read the held query tile and output gradient.
        "@!%p_mma bra L_DQ_HELD;".into(),
        "L_DQ_HELD_WAIT:".into(),
        format!("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_done, [%r_smem32 + {held_bar}], 0;"),
        "@!%p_done bra L_DQ_HELD_WAIT;".into(),
        "L_DQ_HELD:".into(),
    ]);
    // Thread 0 loads tile `%r_load_tile`, if there is one, into stage `%r_load_stage`.
    let load_tile = |body: &mut Vec<String>, done: &str| {
        emit_elected_tma_issue(body, "%p_loads", done, false, |body| {
            body.extend([
                "setp.lt.u32 %p_loads, %r_load_tile, %r_tiles;".into(),
                format!("@!%p_loads bra {done};"),
                format!("mad.lo.u32 %r_load_slot, %r_load_stage, {stride}, %r_smem32;"),
                format!("add.u32 %r_load_slot, %r_load_slot, {q_off};"),
                format!("add.u32 %r_load_do, %r_load_slot, {ring_a};"),
                "mad.lo.u32 %r_load_bar, %r_load_stage, 8, %r_smem32;".into(),
                format!("add.u32 %r_load_bar, %r_load_bar, {q_bars_off};"),
            ]);
            emit_tile_tma(body, spec, "%r_load_tile", ["%r_load_slot", "%r_load_do"], "%r_load_bar", active, None);
            body.extend([
                "add.u32 %r_load_tile, %r_load_tile, 1;".into(),
                "add.u32 %r_load_stage, %r_load_stage, 1;".into(),
                format!("setp.eq.u32 %p_loads, %r_load_stage, {};", spec.stages),
                "@%p_loads mov.u32 %r_load_stage, 0;".into(),
            ]);
        });
    };
    // Thread 32 issues tile `%r_kidx`'s scores and `dP`, if there is one, once its stage (`%r_stage`) lands.
    let score_tile = |body: &mut Vec<String>, tag: &str| {
        body.extend([
            "setp.lt.u32 %p_dq_next, %r_kidx, %r_tiles;".into(),
            "and.pred %p_dq_next, %p_dq_next, %p_mma;".into(),
            format!("@!%p_dq_next bra L_DQ_SCORED_{tag};"),
            format!("mad.lo.u32 %r_k_addr, %r_stage, {stride}, %r_smem32;"),
            format!("add.u32 %r_k_addr, %r_k_addr, {q_off};"),
            format!("add.u32 %r_v_addr, %r_k_addr, {ring_a};"),
            "mad.lo.u32 %r_dq_nbar, %r_stage, 8, %r_smem32;".into(),
            format!("add.u32 %r_dq_nbar, %r_dq_nbar, {q_bars_off};"),
            format!("L_DQ_LANDS_{tag}:"),
            "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_done, [%r_dq_nbar], %r_par;".into(),
            format!("@!%p_done bra L_DQ_LANDS_{tag};"),
        ]);
        score(body, ("%r_k_addr", "%r_v_addr"));
        body.push(format!("L_DQ_SCORED_{tag}:"));
    };
    // The tile before's part of `dQ` has landed: its stage refills and `dS` is free.
    let landed = |body: &mut Vec<String>, tag: &str| {
        emit_mbarrier_wait_phase(body, dq_bar, "%r_iter_phase", true, tag);
        body.push("tcgen05.fence::after_thread_sync;".into());
    };
    let f16_ds = uses_f16_ds_scale(spec);
    let fast_vis = bwd_uses_fast_vis(spec);
    let needs_kv_tok = !fast_vis || spec.surface.bias.is_some() || spec.surface.dropout.is_some();
    let ex2 = if spec.surface.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };
    let fast_logit = !spec.softcap && spec.surface.bias.is_none() && !spec.surface.fill;
    let emit_dq_tmem_ld = |body: &mut Vec<String>, col_base: u32, bank_off: u32| {
        emit_tmem_ld_issue_at(body, "%r_tmem_s_row", col_base, 16, ("%f_s", bank_off));
        emit_tmem_ld_issue_at(body, "%r_tmem_s_row", (dp_tmem_off - s_tmem_off) + col_base, 16, ("%f_dp", bank_off));
    };
    let dq_unmasked = fast_vis
        && fast_logit
        && !rows
        && spec.surface.dropout.is_none()
        && !spec.surface.spans.is_some_and(|s| s.bits);
    let emit_dq_ds_alu_16_body = |body: &mut Vec<String>, col_base: u32, reg_off: u32, accumulate_rows: bool, masked: bool| {
        if fast_logit && !rows && spec.surface.dropout.is_none() {
            for g8 in 0..2u32 {
                let base8 = g8 * 8;
                for i in 0..8u32 {
                    let s = format!("%f_s{}", reg_off + base8 + i);
                    body.push(format!("fma.rn.f32 {s}, {s}, %f_scale, %f_neg_lse;"));
                }
                for i in 0..8u32 {
                    surface::emit_lse_tail(body, spec, "0", &format!("%f_s{}", reg_off + base8 + i));
                }
                for i in 0..8u32 {
                    let s = format!("%f_s{}", reg_off + base8 + i);
                    body.push(format!("{ex2} {s}, {s};"));
                }
                for i in 0..8u32 {
                    let dp = format!("%f_dp{}", reg_off + base8 + i);
                    emit_centered(body, spec, "0", col_base + base8 + i, (&dp, &dp, "%f_drow"));
                }
                if masked {
                    for i in 0..8u32 {
                        let c = base8 + i;
                        let col = col_base + c;
                        let s = format!("%f_s{}", reg_off + c);
                        if needs_kv_tok {
                            body.push(format!("add.u32 %r_kv_tok, %r_kv_base, {col};"));
                        }
                        let stands = emit_bwd_col_vis(body, spec, col, &s);
                        body.push(format!("selp.f32 {s}, {s}, 0f00000000, {stands};"));
                    }
                }
                for i in 0..8u32 {
                    let idx = reg_off + base8 + i;
                    body.extend([
                        format!("setp.eq.f32 %p_m2, %f_s{idx}, 0f00000000;"),
                        format!("mul.f32 %f_s{idx}, %f_s{idx}, %f_dp{idx};"),
                        format!("mul.f32 %f_s{idx}, %f_s{idx}, %f_scale_ln;"),
                        format!("selp.f32 %f_s{idx}, 0f00000000, %f_s{idx}, %p_m2;"),
                    ]);
                }
            }
            return;
        }
        for c in 0..16u32 {
            let col = col_base + c;
            let (sv, dp) = (format!("%f_s{}", reg_off + c), format!("%f_dp{}", reg_off + c));
            if needs_kv_tok {
                body.push(format!("add.u32 %r_kv_tok, %r_kv_base, {col};"));
            }
            emit_blackwell_bwd_score_to_prob(body, spec, col, &sv, "%f_p0", fast_logit, masked, ex2);
            if spec.surface.dropout.is_some() {
                surface::emit_drop(body, spec, "0", "%r_kv_tok");
                body.push(format!("mul.rn.f32 {dp}, {dp}, %f_drop;"));
            }
            emit_centered(body, spec, "0", col, (&dp, &dp, "%f_drow"));
            body.push(format!("mul.f32 {dp}, %f_p0, {dp};"));
            if accumulate_rows && rows {
                body.extend([format!("selp.f32 %f_g, {dp}, 0f00000000, %p_mask;"), "add.f32 %f_grow0, %f_grow0, %f_g;".into()]);
            }
            if spec.softcap {
                body.push(format!("mul.f32 {dp}, {dp}, %f_dcap;"));
            }
            if masked {
                body.extend([format!("mul.f32 {dp}, {dp}, %f_scale_ln;"), format!("selp.f32 {sv}, {dp}, 0f00000000, %p_mask;")]);
            } else {
                body.push(format!("mul.f32 {sv}, {dp}, %f_scale_ln;"));
            }
        }
    };
    let emit_dq_ds_alu_16 = |body: &mut Vec<String>, col_base: u32, reg_off: u32, accumulate_rows: bool, tag: &str| {
        if dq_unmasked {
            body.push(format!("@!%p_vm bra L_DQ_MASK_{tag};"));
            emit_dq_ds_alu_16_body(body, col_base, reg_off, accumulate_rows, false);
            body.extend([format!("bra L_DQ_STOR_{tag};"), format!("L_DQ_MASK_{tag}:")]);
            emit_dq_ds_alu_16_body(body, col_base, reg_off, accumulate_rows, true);
            body.push(format!("L_DQ_STOR_{tag}:"));
        } else {
            emit_dq_ds_alu_16_body(body, col_base, reg_off, accumulate_rows, true);
        }
    };
    let emit_dq_softmax_ds = |body: &mut Vec<String>, path_tag: &str| {
        if fast_logit {
            body.push("neg.f32 %f_neg_lse, %f_lse;".into());
        }
        if dq_unmasked {
            emit_bwd_warp_all_vis(body);
        }
        if f16_ds {
            body.push("mov.f32 %f_ds_max, 0f00000000;".into());
            emit_dq_tmem_ld(body, 0, 0);
            for chunk in 0..x16_chunks {
                let cur_off = (chunk % 2) * 16;
                cute::emit_tcgen05_wait_ld(body);
                if chunk + 1 < x16_chunks {
                    emit_dq_tmem_ld(body, (chunk + 1) * 16, ((chunk + 1) % 2) * 16);
                }
                emit_dq_ds_alu_16(body, chunk * 16, cur_off, false, &format!("{path_tag}_M_{chunk}"));
                for c in 0..16u32 {
                    body.extend([
                        format!("abs.f32 %f_ds_tmp, %f_s{};", cur_off + c),
                        "max.f32 %f_ds_max, %f_ds_max, %f_ds_tmp;".into(),
                    ]);
                }
            }
            body.push("selp.f32 %f_ds_max, %f_ds_max, 0f00000000, %p_load_q;".into());
            body.push(format!("add.u32 %r_ds_w, %r_smem32, {slots_off};"));
            emit_f16_ds_reduce_and_grow(
                body,
                "%r_warp",
                threads / 32,
                "%r_ds_w",
                |b, _| b.push("bar.sync 0;".into()),
                "BWDQ",
                |b| {
                    b.extend([
                        "add.u32 %r_tmem_dq_row, %r_tmem_row, %r_tmem_base;".into(),
                        format!("add.u32 %r_tmem_dq_row, %r_tmem_dq_row, {dq_tmem_off};"),
                    ]);
                    emit_tmem_rescale_f16_ds(b, "%r_tmem_dq_row", head_cols, "%p_acc_dq", "BWDQ");
                },
            );
        }
        if !ds_tmem {
            body.push(format!("add.u32 %r_ds_addr, %r_smem32, {ds_off};"));
        }
        emit_dq_tmem_ld(body, 0, 0);
        for chunk in 0..x16_chunks {
            let col_base = chunk * 16;
            let cur_off = (chunk % 2) * 16;
            cute::emit_tcgen05_wait_ld(body);
            if chunk + 1 < x16_chunks {
                emit_dq_tmem_ld(body, (chunk + 1) * 16, ((chunk + 1) % 2) * 16);
            }
            emit_dq_ds_alu_16(body, col_base, cur_off, true, &format!("{path_tag}_S_{chunk}"));
            if f16_ds {
                emit_f16_ds_scale_slice(body, "%f_s", cur_off, 16, "%f_ds_inv", &format!("BWDQ_{chunk}"));
            }
            if ds_tmem {
                if chunk > 0 {
                    cute::emit_tcgen05_wait_st(body);
                }
                match spec.dtype {
                    MmaDType::Bf16 | MmaDType::F16 => {
                        let op = if spec.dtype == MmaDType::F16 { "cvt.rn.f16x2.f32" } else { "cvt.rn.bf16x2.f32" };
                        for i in 0..8u32 {
                            body.push(format!("{op} %r_p{i}, %f_s{}, %f_s{};", cur_off + 2 * i + 1, cur_off + 2 * i));
                        }
                        emit_tmem_st_at(body, "%r_tmem_s_row", (ds_tmem_off - s_tmem_off) + chunk * 8, 8, "%r_p");
                    }
                    MmaDType::F8E4M3 | MmaDType::F8E5M2 => {
                        let op = if spec.dtype == MmaDType::F8E4M3 { "cvt.rn.satfinite.e4m3x2.f32" } else { "cvt.rn.satfinite.e5m2x2.f32" };
                        for i in 0..8u32 {
                            body.push(format!("{op} %h_p{i}, %f_s{}, %f_s{};", cur_off + 2 * i + 1, cur_off + 2 * i));
                        }
                        for k in 0..4u32 {
                            body.push(format!("mov.b32 %r_p{k}, {{%h_p{}, %h_p{}}};", 2 * k, 2 * k + 1));
                        }
                        emit_tmem_st_at(body, "%r_tmem_s_row", (ds_tmem_off - s_tmem_off) + chunk * 4, 4, "%r_p");
                    }
                    MmaDType::Tf32 | MmaDType::NvFp4 | MmaDType::MxFp4 => unreachable!("rejected in to_isa_request"),
                }
            } else {
                for half in 0..2u32 {
                    let c_off = half * 8;
                    emit_store_8_elems_swizzled_at(
                        body,
                        spec.dtype,
                        (true, p_swizzle),
                        spec.block_q,
                        spec.block_kv,
                        "%r_ds_addr",
                        "%r_local_q",
                        col_base + c_off,
                        "%f_s",
                        cur_off + c_off,
                        Some("%p_active_q"),
                    );
                }
            }
        }
        if ds_tmem {
            cute::emit_tcgen05_wait_st(body);
        }
    };
    if dq_asym {
        // Asymmetric `2*K + 1*V` (early-refilled after `dP`) pipeline for `128x64` `D<=256` (`225 KiB <= 227 KiB`):
        // all 128 threads active, all three MMAs (`S`, `dP`, `dQ`) at `M=128` full rate, `dS` in TMEM.
        let v_off = q_off + 2 * ring_a;
        let load_k = |body: &mut Vec<String>, tag: &str| {
            let done = format!("L_DQA_LK_{tag}");
            emit_elected_tma_issue(body, "%p_loads", &done, false, |body| {
                body.extend([
                    "setp.lt.u32 %p_loads, %r_load_tile, %r_tiles;".into(),
                    format!("@!%p_loads bra {done};"),
                    format!("mad.lo.u32 %r_load_slot, %r_load_stage, {ring_a}, %r_smem32;"),
                    format!("add.u32 %r_load_slot, %r_load_slot, {q_off};"),
                    "mad.lo.u32 %r_load_bar, %r_load_stage, 8, %r_smem32;".into(),
                    format!("add.u32 %r_load_bar, %r_load_bar, {q_bars_off};"),
                ]);
                emit_single_tile_tma(body, spec, "%r_load_tile", "%r_load_slot", "%r_load_bar", active, SingleTile::K);
            });
            body.extend([
                "bar.warp.sync 0xffffffff;".into(),
                "setp.lt.u32 %p_loads, %r_load_tile, %r_tiles;".into(),
                "@%p_loads add.u32 %r_load_tile, %r_load_tile, 1;".into(),
                "@%p_loads xor.b32 %r_load_stage, %r_load_stage, 1;".into(),
            ]);
        };
        let load_v = |body: &mut Vec<String>, tile_reg: &str, tag: &str| {
            let done = format!("L_DQA_LV_{tag}");
            emit_elected_tma_issue(body, "%p_loads", &done, false, |body| {
                body.extend([
                    format!("add.u32 %r_v_addr, %r_smem32, {v_off};"),
                    format!("add.u32 %r_load_bar, %r_smem32, {v_bar_off};"),
                ]);
                emit_single_tile_tma(body, spec, tile_reg, "%r_v_addr", "%r_load_bar", active, SingleTile::V);
            });
            body.push("bar.warp.sync 0xffffffff;".into());
        };
        let score_asym = |body: &mut Vec<String>, tag: &str| {
            body.extend([
                format!("@!%p_mma bra L_DQA_SC_{tag};"),
                format!("mad.lo.u32 %r_k_addr, %r_stage, {ring_a}, %r_smem32;"),
                format!("add.u32 %r_k_addr, %r_k_addr, {q_off};"),
                "mad.lo.u32 %r_dq_nbar, %r_stage, 8, %r_smem32;".into(),
                format!("add.u32 %r_dq_nbar, %r_dq_nbar, {q_bars_off};"),
                format!("L_DQA_WK_{tag}:"),
                "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_done, [%r_dq_nbar], %r_par;".into(),
                format!("@!%p_done bra L_DQA_WK_{tag};"),
            ]);
            emit_tcgen05_gemm_issue(
                body, spec.dtype, spec.block_q, spec.block_kv, head_cols,
                false, false, d_swizzle, d_swizzle,
                &[(("%r_smem32", held_off), ("%r_k_addr", 0))], ("%r_tmem_base", s_tmem_off), "%p_acc_zero", s_bar,
            );
            body.extend([
                format!("L_DQA_WV_{tag}:"),
                format!("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_done, [%r_smem32 + {v_bar_off}], %r_v_par;"),
                format!("@!%p_done bra L_DQA_WV_{tag};"),
            ]);
            emit_dp_product(body, spec, dq_dp_family(v_off), ("%r_smem32", "%r_smem32"), "%r_tmem_base", (0, spec.block_kv));
            body.extend([format!("L_DQA_SC_{tag}:"), "bar.warp.sync 0xffffffff;".into()]);
        };
        body.extend([
            "mov.u32 %r_v_par, 0;".into(),
            "mov.u32 %r_dq_par, 0;".into(),
            "setp.lt.u32 %p_in_flight, %r_tid, 0;".into(),
        ]);
        if skip {
            body.extend([
                "mov.u32 %r_q_tiles_tot, %r_q_tiles;".into(),
                "mov.u32 %r_qchunk, 0;".into(),
                "L_DQA_CHUNK:".into(),
                "setp.ge.u32 %p_q_end, %r_qchunk, %r_q_tiles_tot;".into(),
                "@%p_q_end bra L_DQ_WALKED;".into(),
            ]);
            emit_scan_active_q_chunk(&mut body, spec, skip_smem, "DQA");
            body.extend([
                "setp.eq.u32 %p_q_end, %r_n_active, 0;".into(),
                "@%p_q_end bra L_DQA_CHUNK_NEXT;".into(),
                "mov.u32 %r_q_tiles, %r_n_active;".into(),
                "mov.u32 %r_tiles, %r_n_active;".into(),
            ]);
        }
        body.extend([
            "mov.u32 %r_load_tile, 0;".into(),
            "mov.u32 %r_kidx, 0;".into(),
            "setp.ge.u32 %p_q_end, %r_kidx, %r_tiles;".into(),
            "@%p_q_end bra L_DQA_CHUNK_END;".into(),
        ]);
        load_k(&mut body, "P0");
        load_v(&mut body, "%r_kidx", "P0");
        load_k(&mut body, "P1");
        score_asym(&mut body, "FIRST");
        body.extend([
            "xor.b32 %r_v_par, %r_v_par, 1;".into(),
            "L_DQA_LOOP:".into(),
        ]);
        emit_mbarrier_wait_phase(&mut body, dp_bar, "%r_iter_phase", false, "DQA_DP");
        body.extend([
            "add.u32 %r_next_kidx, %r_kidx, 1;".into(),
            "setp.lt.u32 %p_has_next, %r_next_kidx, %r_tiles;".into(),
            "@!%p_has_next bra L_DQA_NOV;".into(),
        ]);
        load_v(&mut body, "%r_next_kidx", "NEXT");
        body.extend([
            "L_DQA_NOV:".into(),
            "@!%p_in_flight bra L_DQA_FIRST;".into(),
        ]);
        emit_mbarrier_wait_phase(&mut body, dq_bar, "%r_dq_par", true, "DQA_DQ_PREV");
        body.push("tcgen05.fence::after_thread_sync;".into());
        // Both K slots were primed before the first score.
        if spec.most_tiles() > 2 {
            load_k(&mut body, "REFILL");
        }
        body.push("L_DQA_FIRST:".into());
        emit_tile_origin(&mut body, spec, "%r_kidx", ("%r_kv_base", "%r_load_bh", "%r_load_head"), active);
        surface::emit_span_bits(&mut body, spec, "0", "%r_kv_base", None);
        emit_cache_tile_key_ids(&mut body, spec, skip_smem, "DQA");
        emit_build_tile_vis_mask(&mut body, spec, skip_smem, "DQA");
        emit_mbarrier_wait_phase(&mut body, s_bar, "%r_iter_phase", false, "DQA_S");
        body.push("tcgen05.fence::after_thread_sync;".into());
        emit_dq_softmax_ds(&mut body, "DQA");
        body.extend([
            "tcgen05.fence::before_thread_sync;".into(),
            "bar.sync 0;".into(),
            "tcgen05.fence::after_thread_sync;".into(),
            format!("mad.lo.u32 %r_k_addr, %r_stage, {ring_a}, %r_smem32;"),
            format!("add.u32 %r_k_addr, %r_k_addr, {q_off};"),
        ]);
        emit_tcgen05_tmem_a_gemm_issue(
            &mut body, spec.dtype, spec.block_q, head_cols, spec.block_kv,
            d_swizzle, ("%r_tmem_base", ds_tmem_off), ("%r_k_addr", 0), ("%r_tmem_base", dq_tmem_off), "%p_acc_dq", dq_bar,
        );
        body.extend([
            "setp.eq.u32 %p_acc_dq, %r_tid, %r_tid;".into(),
            "setp.eq.u32 %p_in_flight, %r_tid, %r_tid;".into(),
            "xor.b32 %r_iter_phase, %r_iter_phase, 1;".into(),
            "xor.b32 %r_stage, %r_stage, 1;".into(),
            "setp.eq.u32 %p_wrap, %r_stage, 0;".into(),
            "@%p_wrap xor.b32 %r_par, %r_par, 1;".into(),
            "mov.u32 %r_kidx, %r_next_kidx;".into(),
            "@!%p_has_next bra L_DQA_DRAIN;".into(),
        ]);
        score_asym(&mut body, "NEXT");
        body.extend([
            "xor.b32 %r_v_par, %r_v_par, 1;".into(),
            "bra L_DQA_LOOP;".into(),
            "L_DQA_DRAIN:".into(),
        ]);
        emit_mbarrier_wait_phase(&mut body, dq_bar, "%r_dq_par", true, "DQA_DQ_LAST");
        body.extend([
            "tcgen05.fence::after_thread_sync;".into(),
            "setp.lt.u32 %p_in_flight, %r_tid, 0;".into(),
            "L_DQA_CHUNK_END:".into(),
        ]);
        if skip {
            body.extend([
                "bar.sync 0;".into(),
                "L_DQA_CHUNK_NEXT:".into(),
                format!("add.u32 %r_qchunk, %r_qchunk, {BWD_Q_CHUNK};"),
                "bra L_DQA_CHUNK;".into(),
            ]);
        }
    } else {
    if skip {
        // Each chunk of `BWD_Q_CHUNK` tiles of keys, those its bits reach (`emit_scan_active_q_chunk`), the ring drained
        // between chunks, whose list of tiles the next scan writes over.
        body.extend([
            "mov.u32 %r_q_tiles_tot, %r_q_tiles;".into(),
            "mov.u32 %r_qchunk, 0;".into(),
            "L_DQ_CHUNK:".into(),
            "setp.ge.u32 %p_q_end, %r_qchunk, %r_q_tiles_tot;".into(),
            "@%p_q_end bra L_DQ_WALKED;".into(),
        ]);
        emit_scan_active_q_chunk(&mut body, spec, skip_smem, "DQ");
        body.extend([
            "setp.eq.u32 %p_q_end, %r_n_active, 0;".into(),
            "@%p_q_end bra L_DQ_CHUNK_NEXT;".into(),
            "mov.u32 %r_q_tiles, %r_n_active;".into(),
            "mov.u32 %r_tiles, %r_n_active;".into(),
        ]);
    }
    body.extend(["mov.u32 %r_load_tile, 0;".into(), "mov.u32 %r_kidx, 0;".into()]);
    for stage in 0..spec.stages {
        load_tile(&mut body, &format!("L_DQ_PREFILLED_{stage}"));
    }
    score_tile(&mut body, "FIRST");
    body.extend([
        "L_DQ_LOOP:".into(),
        "setp.ge.u32 %p_q_end, %r_kidx, %r_tiles;".into(),
        "@%p_q_end bra L_DQ_DRAIN;".into(),
    ]);
    if spec.most_tiles() > 1 {
        body.push("setp.eq.u32 %p_q_end, %r_kidx, 0;".into());
        body.push("@%p_q_end bra L_DQ_FIRST;".into());
        landed(&mut body, "DQ_BEFORE");
        if spec.most_tiles() > spec.stages {
            load_tile(&mut body, "L_DQ_REFILLED");
        }
        body.push("L_DQ_FIRST:".into());
    }
    body.extend([
        format!("mad.lo.u32 %r_k_addr, %r_stage, {stride}, %r_smem32;"),
        format!("add.u32 %r_k_addr, %r_k_addr, {q_off};"),
    ]);
    emit_tile_origin(&mut body, spec, "%r_kidx", ("%r_kv_base", "%r_load_bh", "%r_load_head"), active);
    surface::emit_span_bits(&mut body, spec, "0", "%r_kv_base", None);
    emit_cache_tile_key_ids(&mut body, spec, skip_smem, "DQ");
    emit_build_tile_vis_mask(&mut body, spec, skip_smem, "DQ");
    emit_mbarrier_wait_phase(&mut body, s_bar, "%r_iter_phase", false, "DQ_S");
    emit_mbarrier_wait_phase(&mut body, dp_bar, "%r_iter_phase", false, "DQ_DP");
    body.push("tcgen05.fence::after_thread_sync;".into());
    emit_dq_softmax_ds(&mut body, "DQ");
    body.extend([
        "fence.proxy.async.shared::cta;".into(),
        "tcgen05.fence::before_thread_sync;".into(),
        "bar.sync 0;".into(),
        "tcgen05.fence::after_thread_sync;".into(),
    ]);
    // The tile's part of `dQ`, onto the walk's so far, then the next tile's scores while it multiplies.
    if ds_tmem {
        emit_tcgen05_tmem_a_gemm_issue(
            &mut body,
            spec.dtype,
            spec.block_q,
            head_cols,
            spec.block_kv,
            d_swizzle,
            ("%r_tmem_base", ds_tmem_off),
            ("%r_k_addr", 0),
            ("%r_tmem_base", dq_tmem_off),
            "%p_acc_dq",
            dq_bar,
        );
    } else {
        emit_tcgen05_dq_smem_issue(
            &mut body,
            spec,
            (p_swizzle, d_swizzle),
            (("%r_smem32", ds_off), ("%r_k_addr", 0)),
            ("%r_tmem_base", dq_tmem_off),
            "%p_acc_dq",
            dq_bar,
        );
    }
    body.extend([
        "setp.eq.u32 %p_acc_dq, %r_tid, %r_tid;".into(),
        "add.u32 %r_stage, %r_stage, 1;".into(),
        format!("setp.eq.u32 %p_wrap, %r_stage, {};", spec.stages),
        "@%p_wrap mov.u32 %r_stage, 0;".into(),
        "@%p_wrap xor.b32 %r_par, %r_par, 1;".into(),
        "add.u32 %r_kidx, %r_kidx, 1;".into(),
    ]);
    if spec.most_tiles() > 1 {
        score_tile(&mut body, "NEXT");
    }
    body.extend(["bra L_DQ_LOOP;".into(), "L_DQ_DRAIN:".into(), "setp.eq.u32 %p_q_end, %r_kidx, 0;".into(), "@%p_q_end bra L_DQ_DRAINED;".into()]);
    landed(&mut body, "DQ_LAST");
    body.push("L_DQ_DRAINED:".into());
    if skip {
        body.extend([
            "bar.sync 0;".into(),
            "L_DQ_CHUNK_NEXT:".into(),
            format!("add.u32 %r_qchunk, %r_qchunk, {BWD_Q_CHUNK};"),
            "bra L_DQ_CHUNK;".into(),
        ]);
    }
    }
    body.push("L_DQ_WALKED:".into());
    // The held tiles have landed before `dQ`'s stage writes over them, which a CTA that walked no tile has not seen.
    body.extend([
        "L_DQ_HELD_LAST:".into(),
        format!("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_done, [%r_smem32 + {held_bar}], 0;"),
        "@!%p_done bra L_DQ_HELD_LAST;".into(),
    ]);
    // Once through: the row's sum of a separable bias's gradient, which no other CTA adds into, then `dQ` staged a row a
    // thread over the tiles the walk held and its ring, nothing where it walked no tile.
    if rows {
        surface::emit_bias_grad_row(&mut body, "0", "%r_q_tok", "%f_grow0", "%p_load_q");
    }
    let pitch = query_grads_pitch(head_cols);
    body.extend([
        "tcgen05.fence::after_thread_sync;".into(),
        "add.u32 %r_tmem_dq_row, %r_tmem_row, %r_tmem_base;".into(),
        format!("add.u32 %r_tmem_dq_row, %r_tmem_dq_row, {dq_tmem_off};"),
        format!("add.u32 %r_go_stage, %r_smem32, {held_off};"),
        format!("mad.lo.u32 %r_go_row0, %r_local_q, {pitch}, %r_go_stage;"),
    ]);
    let drained = emit_tmem_double_buf_drain(
        &mut body,
        "%r_tmem_dq_row",
        (0, head_cols, 32),
        [("%f_s", 0), ("%f_dp", 0)],
        Some("%p_acc_dq"),
        "DQ_EP",
        |body, col_base, step, (bank, off), chunk| {
            if f16_ds {
                emit_f16_ds_scale_slice(body, bank, off, step, "%f_ds_scale", &format!("BWDQ_OUT_{chunk}"));
            }
            for c in (0..step).step_by(4) {
                body.push(format!(
                    "@%p_active_q st.shared.v4.f32 [%r_go_row0 + {}], {};",
                    4 * (col_base + c),
                    lanes_of_four(bank, off + c),
                ));
            }
        },
        |body, done_lbl| {
            body.push(format!("@!%p_active_q bra {done_lbl};"));
            body.extend((0..4).map(|c| format!("mov.f32 %f_s{c}, 0f00000000;")));
            for col in (0..head_cols).step_by(4) {
                body.push(format!(
                    "st.shared.v4.f32 [%r_go_row0 + {}], {{%f_s0, %f_s1, %f_s2, %f_s3}};",
                    4 * col,
                ));
            }
        },
    );
    let drained = drained.unwrap_or(body.len());
    insert_tmem_free(&mut body, drained, ("%r_tmem_base", tmem_columns), 1, "%p_alloc");
    emit_dq_base(&mut body, spec);
    emit_staged_query_grads(&mut body, spec, threads);
    super::emit_pdl_exit(&mut body, spec.uses_pdl, Some("bar.sync 0;"));

    PtxKernel {
        name: spec.symbol.clone(),
        params: attention_params(spec, true, false),
        directives: KernelDirectives {
            reqntid: Some([threads, 1, 1]),
            maxntid: None,
            minnctapersm: Some(1),
            reqnctapercluster: None,
        },
        extern_shared_sym: Some("smem_buf".into()),
        reg_decls: with_query_ring([surface::surface_registers(spec, &["0"]), halves_registers(spec, threads), key_walk_registers(spec), f16_ds_registers(spec), vec![
            PtxRegDecl::named(
                PtxType::Pred,
                &[
                    "%p_w0", "%p_alloc", "%p_done", "%p_active_q", "%p_acc_zero", "%p_acc_one", "%p_acc_dq", "%p_mma", "%p_mma_acc", "%p_mma_k", "%p_in_q", "%p_load_q",
                    "%p_mask", "%p_m2", "%p_dq_next", "%p_q_end", "%p_has_next", "%p_kv_uni_doc", "%p_vm",
                ],
            ),
            PtxRegDecl::named(
                PtxType::U32,
                &["%r_dq_nbar", "%r_v_par", "%r_dq_par", "%r_next_kidx", "%r_kv_uni_doc", "%r_vm0", "%r_vm1", "%r_vm_lo", "%r_vm_hi", "%r_vm_t"],
            ),
            PtxRegDecl::bank(PtxType::B32, "%r_p", 8),
            PtxRegDecl::named(PtxType::B32, &["%r_tmem_base", "%r_tmem_dst", "%r_tmem_a", "%r_idesc", "%r_cvt"]),
            PtxRegDecl::bank(PtxType::B16, "%h_p", 8),
            PtxRegDecl::named(PtxType::B16, &["%h_u0", "%h_u1"]),
            PtxRegDecl::named(
                PtxType::U32,
                &[
                    "%r_tid", "%r_lane", "%r_local_q", "%r_bid_kv", "%r_bid_bh", "%r_kv_base", "%r_kv_tok", "%r_warp", "%r_seq_q",
                    "%r_seq_kv", "%r_q", "%r_q_end", "%r_q_lim", "%r_q_tok", "%r_win_hi", "%r_smem32", "%r_k_addr", "%r_v_addr",
                    "%r_q_addr", "%r_do_addr", "%r_ds_addr", "%r_tmem_row", "%r_tmem_dq_row", "%r_tmem_s_row", "%r_tmem_dp_row",
                    "%r_tmem_ds_row", "%r_tmem_col", "%r_iter_phase", "%r_step_a", "%r_step_b", "%r_p_off", "%r_swz",
                ],
            ),
            PtxRegDecl::named(PtxType::B64, &["%rd_desc_a", "%rd_desc_b"]),
            PtxRegDecl::named(
                PtxType::U64,
                &["%rd_smem", "%rd_tmap_q", "%rd_tmap_k", "%rd_tmap_v", "%rd_tmap_do", "%rd_lse_base", "%rd_drow_base", "%rd_dq_base", "%rd_tmp", "%rd_off", "%rd_ptr", "%rd_vm"],
            ),
            PtxRegDecl::bank(PtxType::F32, "%f_s", 32),
            PtxRegDecl::bank(PtxType::F32, "%f_dp", 32),
            PtxRegDecl::bank(PtxType::F32, "%f_p", if f16_ds { 8 } else { 1 }),
            bwd_blackwell_f32_regs(),
        ], surface::causal_grid_remap_registers(dq_causal_remap)]
        .concat()),
        body: body.into(),
    }
}

/// Computes the SMEM address (`%r_p_off`) of a Table-139 lane's 2-element pair at `(row_reg, g)` in a
/// `[rows, block_kv]` tile rooted at `base_reg`, given `%r_col_b` initialized by `emit_two_row_smem_pair_setup`.
#[allow(clippy::too_many_arguments)]
fn emit_two_row_smem_pair_addr(
    body: &mut Vec<String>,
    dtype: MmaDType,
    uses_tma: bool,
    swizzle: SwizzleMode,
    rows: u32,
    block_kv: u32,
    grid: WarpGrid,
    base_reg: &str,
    row_reg: &str,
    g: u32,
) {
    let elem = dtype.checked_tile_bytes(1).unwrap_or(2);
    let row_bytes = dtype.checked_tile_bytes(block_kv).unwrap_or(0);
    let atom_bytes = tma_atom_bytes(dtype, swizzle, block_kv);
    let split_atoms = grid.cols > 1 && uses_tma && atom_bytes < row_bytes;
    let byte_col = g * 8 * elem;
    if split_atoms {
        let layout = cute_tile_layout(row_bytes, swizzle, atom_bytes, rows, true);
        body.push(format!("add.u32 %r_fs_col, %r_col_b, {byte_col};"));
        emit_composed_place(body, &layout, ("%r_p_off", base_reg), (row_reg, "%r_fs_col", "%r_fs_atom"));
    } else {
        emit_smem_ld_addr(
            body,
            "%r_p_off",
            base_reg,
            row_reg,
            "%r_col_b",
            rows,
            row_bytes,
            atom_bytes,
            byte_col,
            uses_tma,
            swizzle,
            "%r_swz",
        );
    }
}

/// Whether `!uses_tma` 16-bit pair addressing can hoist `row_base0` (`%r_fs_col`) and `(row & 7) << 4`
/// (`%r_fs_atom`) once per pass and share `%r_p_off` between row 0 and row 1 (`+ 8 * row_bytes`).
fn can_hoist_two_row_smem_pair(dtype: MmaDType, uses_tma: bool, block_kv: u32, part: u32) -> bool {
    let elem = dtype.checked_tile_bytes(1).unwrap_or(2);
    let row_bytes = dtype.checked_tile_bytes(block_kv).unwrap_or(0);
    !uses_tma
        && dtype != MmaDType::Tf32
        && row_bytes >= 128
        && row_bytes.is_power_of_two()
        && (part * elem).is_multiple_of(128)
}

fn emit_two_row_smem_pair_setup(
    body: &mut Vec<String>,
    dtype: MmaDType,
    uses_tma: bool,
    block_kv: u32,
    grid: WarpGrid,
    part: u32,
) {
    let elem = dtype.checked_tile_bytes(1).unwrap_or(2);
    body.push(format!("mul.lo.u32 %r_col_b, %r_col_lane, {};", 2 * elem));
    if grid.cols > 1 {
        body.push(format!("mad.lo.u32 %r_col_b, %r_wcol, {}, %r_col_b;", part * elem));
    }
    if can_hoist_two_row_smem_pair(dtype, uses_tma, block_kv, part) {
        let row_bytes = dtype.checked_tile_bytes(block_kv).unwrap_or(0);
        body.extend([
            format!("mad.lo.u32 %r_fs_col, %r_local_q, {row_bytes}, %r_col_b;"),
            "shl.b32 %r_fs_atom, %r_local_q, 4;".into(),
            "and.b32 %r_fs_atom, %r_fs_atom, 0x70;".into(),
        ]);
    }
}

/// Emits hoisted base pointer `%r_p_off` for group `g` (row 0 at `[%r_p_off + g_hi]`, row 1 at
/// `[%r_p_off + g_hi + 8 * row_bytes]`) when `can_hoist_two_row_smem_pair` holds; returns `(off0, off1)`.
fn emit_hoisted_two_row_smem_pair_base(
    body: &mut Vec<String>,
    row_bytes: u32,
    base_reg: &str,
    g: u32,
) -> (u32, u32) {
    let col = g * 16;
    let g_lo = col & 0x70;
    let g_hi = col & !0x70;
    if g_lo == 0 {
        body.push("add.u32 %r_p_off, %r_fs_col, %r_fs_atom;".into());
    } else {
        body.extend([
            format!("xor.b32 %r_p_off, %r_fs_atom, {g_lo};"),
            "add.u32 %r_p_off, %r_fs_col, %r_p_off;".into(),
        ]);
    }
    body.push(format!("add.u32 %r_p_off, {base_reg}, %r_p_off;"));
    (g_hi, g_hi + 8 * row_bytes)
}

/// Emits swizzled 2-row (`row0 = %r_local_q`, `row1 = %r_local_q + 8`) SMEM pair store, a pair packed in BF16/F16 or
/// two fp32s of a `tf32` call, from Table-139 4-lane fragment registers (`%f_v{r0..r0+3}` for every 8-col group
/// `g in 0..s_groups`).
#[allow(clippy::too_many_arguments)]
fn emit_two_row_fragment_store_smem(
    body: &mut Vec<String>,
    dtype: MmaDType,
    uses_tma: bool,
    swizzle: SwizzleMode,
    rows: u32,
    block_kv: u32,
    (grid, part): (WarpGrid, u32),
    dst_base_reg: &str,
    val_prefix: &str,
) {
    let s_groups = part / 8;
    let pack_op = match dtype {
        MmaDType::F16 => "cvt.rn.f16x2.f32",
        _ => "cvt.rn.bf16x2.f32",
    };
    emit_two_row_smem_pair_setup(body, dtype, uses_tma, block_kv, grid, part);
    let hoisted = can_hoist_two_row_smem_pair(dtype, uses_tma, block_kv, part);
    let row_bytes = dtype.checked_tile_bytes(block_kv).unwrap_or(0);
    for g in 0..s_groups {
        let r0 = g * 4;
        if hoisted {
            let (off0, off1) = emit_hoisted_two_row_smem_pair_base(body, row_bytes, dst_base_reg, g);
            for (off, lo, hi) in [(off0, r0, r0 + 1), (off1, r0 + 2, r0 + 3)] {
                body.push(format!("{pack_op} %r_pack, {val_prefix}{hi}, {val_prefix}{lo};"));
                if off == 0 {
                    body.push("st.shared.b32 [%r_p_off], %r_pack;".into());
                } else {
                    body.push(format!("st.shared.b32 [%r_p_off + {off}], %r_pack;"));
                }
            }
            continue;
        }
        for (row_reg, lo, hi) in [
            ("%r_local_q", r0, r0 + 1),
            ("%r_local_q1", r0 + 2, r0 + 3),
        ] {
            if dtype != MmaDType::Tf32 {
                body.push(format!("{pack_op} %r_pack, {val_prefix}{hi}, {val_prefix}{lo};"));
            }
            emit_two_row_smem_pair_addr(body, dtype, uses_tma, swizzle, rows, block_kv, grid, dst_base_reg, row_reg, g);
            body.push(if dtype == MmaDType::Tf32 {
                format!("st.shared.v2.f32 [%r_p_off], {{{val_prefix}{lo}, {val_prefix}{hi}}};")
            } else {
                "st.shared.b32 [%r_p_off], %r_pack;".into()
            });
        }
    }
}

/// Packs and stores a lane's two 2-element row pairs (`r0..r0+4`) into SMEM (`dst_base`) for group `g`,
/// using hoisted pointer offsets when `hoisted` holds.
#[allow(clippy::too_many_arguments)]
fn emit_two_row_pair_pack_store(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    uses_tma: bool,
    p_swizzle: SwizzleMode,
    grid: WarpGrid,
    (tile_kv, row_bytes): (u32, u32),
    (dst_base, pack_op, hoisted): (&str, &str, bool),
    (g, r0): (u32, u32),
) {
    if hoisted {
        let (off0, off1) = emit_hoisted_two_row_smem_pair_base(body, row_bytes, dst_base, g);
        for (off, lo, hi) in [(off0, r0, r0 + 1), (off1, r0 + 2, r0 + 3)] {
            body.push(format!("{pack_op} %r_pack, %f_s{hi}, %f_s{lo};"));
            if off == 0 {
                body.push("st.shared.b32 [%r_p_off], %r_pack;".into());
            } else {
                body.push(format!("st.shared.b32 [%r_p_off + {off}], %r_pack;"));
            }
        }
    } else {
        for (row_reg, lo, hi) in [("%r_local_q", r0, r0 + 1), ("%r_local_q1", r0 + 2, r0 + 3)] {
            body.push(format!("{pack_op} %r_pack, %f_s{hi}, %f_s{lo};"));
            emit_two_row_smem_pair_addr(body, spec.dtype, uses_tma, p_swizzle, spec.block_q, tile_kv, grid, dst_base, row_reg, g);
            body.push("st.shared.b32 [%r_p_off], %r_pack;".into());
        }
    }
}

/// Scales logit `%f_s{idx}`, applies optional softcap + bias + mask/span/fill hiding, and writes probability `%f_p_val`.
#[allow(clippy::too_many_arguments)]
fn emit_bwd_score_to_prob(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    (slot, q_reg, lse_reg, ex2): (&str, &str, &str, &str),
    (idx, col_off, cut): (u32, u32, bool),
) {
    body.push(format!("mul.rn.f32 %f_s{idx}, %f_s{idx}, %f_scale;"));
    if spec.softcap {
        super::emit_softcap_z(body, spec, &format!("%f_s{idx}"), "%f_sc_z");
        super::emit_softcap_from_z_f32(
            body,
            "%f_sc_z",
            &format!("%f_s{idx}"),
            "%f_cap",
            Some("%f_dcap"),
            super::exact_softcap(spec),
        );
    }
    surface::emit_bias(body, spec, slot, "%r_kv_tok", &format!("%f_s{idx}"));
    if cut {
        emit_score_mask_pred(body, spec, (q_reg, q_reg), "%r_kv_tok");
        surface::emit_span_pred(body, spec, (slot, false), "%r_kv_tok", (col_off / 32, col_off % 32));
        let stands = surface::emit_hide_backward(body, spec, &format!("%f_s{idx}"), (q_reg, "%r_kv_tok"));
        body.push(format!("sub.f32 %f_p_val, %f_s{idx}, {lse_reg};"));
        surface::emit_lse_tail(body, spec, slot, "%f_p_val");
        body.push(format!("{ex2} %f_p_val, %f_p_val;"));
        body.push(format!("selp.f32 %f_p_val, %f_p_val, 0f00000000, {stands};"));
    } else {
        body.push(format!("sub.f32 %f_p_val, %f_s{idx}, {lse_reg};"));
        surface::emit_lse_tail(body, spec, slot, "%f_p_val");
        body.push(format!("{ex2} %f_p_val, %f_p_val;"));
    }
}

/// Emits shared per-tile band-origin store + column/row bias-gradient setup before a 2-row `dS` loop.
fn emit_bwd_bias_setup(
    body: &mut Vec<String>,
    orders_band: Option<(u32, u32)>,
    ord_grid: WarpGrid,
    columns: bool,
    rows: bool,
    keys_walk: bool,
) {
    if let Some((_, band_orig_off)) = orders_band {
        body.push("setp.eq.u32 %p_bd_hit, %r_col_lane, 0;".into());
        if ord_grid.cols > 1 {
            body.extend([
                "setp.eq.u32 %p_bd_loop, %r_wcol, 0;".into(),
                "and.pred %p_bd_hit, %p_bd_hit, %p_bd_loop;".into(),
            ]);
        }
        for (row_reg, orig_reg) in [("%r_local_q", "%r_bias_o0"), ("%r_local_q1", "%r_bias_o1")] {
            body.extend([
                format!("shl.b32 %r_bd_at, {row_reg}, 2;"),
                "add.u32 %r_bd_at, %r_bd_at, %r_smem32;".into(),
                format!("@%p_bd_hit st.shared.u32 [%r_bd_at + {band_orig_off}], {orig_reg};"),
            ]);
        }
    }
    if columns {
        body.push("setp.lt.u32 %p_lead, %r_lane, 4;".into());
    }
    if rows && !keys_walk {
        body.extend([
            "setp.eq.u32 %p_lead_row, %r_col_lane, 0;".into(),
            "mov.f32 %f_grow0, 0f00000000;".into(),
            "mov.f32 %f_grow1, 0f00000000;".into(),
        ]);
    }
}

/// Unpacks element `col_delta` (`0` = low 16 bits, `1` = high 16 bits) from packed `bf16x2` word `src_word` into `dst_f32`.
fn emit_unpack_bf16_pair_elem(body: &mut Vec<String>, src_word: &str, col_delta: u32, dst_f32: &str) {
    if col_delta == 0 {
        body.extend([
            format!("shl.b32 %r_swz, {src_word}, 16;"),
            format!("mov.b32 {dst_f32}, %r_swz;"),
        ]);
    } else {
        body.extend([
            format!("and.b32 %r_swz, {src_word}, 0xFFFF0000;"),
            format!("mov.b32 {dst_f32}, %r_swz;"),
        ]);
    }
}

/// Accumulates one element's bias gradient `%f_g` (already loaded) into band scratch / point / column / row targets.
fn emit_bwd_bias_grad_elem(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    slot: &str,
    orders_band: Option<(u32, u32)>,
    (keys_walk, columns, rows): (bool, bool, bool),
) {
    if let Some((band_off, _)) = orders_band {
        let row_reg = if slot == "0" { "%r_local_q" } else { "%r_local_q1" };
        body.extend([
            "sub.u32 %r_bd_c, %r_kv_tok, %r_kv_base;".into(),
            format!("mad.lo.u32 %r_bd_at, {row_reg}, {}, %r_bd_c;", spec.block_kv),
            "shl.b32 %r_bd_at, %r_bd_at, 2;".into(),
            "add.u32 %r_bd_at, %r_bd_at, %r_smem32;".into(),
            format!("st.shared.f32 [%r_bd_at + {band_off}], %f_g;"),
        ]);
    } else if !keys_walk {
        surface::emit_bias_grad_point(body, spec, slot, "%r_kv_tok", "%f_g");
    }
    if columns {
        body.push(if slot == "0" {
            "mov.f32 %f_gsum, %f_g;".into()
        } else {
            "add.f32 %f_gsum, %f_gsum, %f_g;".into()
        });
    }
    if rows {
        body.push(format!("add.f32 %f_grow{slot}, %f_grow{slot}, %f_g;"));
    }
}

/// Reduces a column's bias gradient across the 8 rows of a warp and stores or atomically adds it.
fn emit_bwd_bias_grad_col_reduce(body: &mut Vec<String>, spec: &AttentionCodegenSpec, g: u32, col_delta: u32) {
    surface::emit_lane_sum(body, "%f_gsum", &[4, 8, 16]);
    if spec.surface.deterministic {
        body.push(format!("mov.f32 %f_gcol{}, %f_gsum;", g * 2 + col_delta));
    } else {
        surface::emit_bias_grad_column(body, "%r_kv_tok", "%f_gsum", "%p_lead");
    }
}

/// PTX instruction packing two F32 values into a 16-bit pair for `dtype`.
const fn pack_16x2_op(dtype: MmaDType) -> &'static str {
    match dtype {
        MmaDType::F16 => "cvt.rn.f16x2.f32",
        _ => "cvt.rn.bf16x2.f32",
    }
}

/// Phase 1 of 2-phase `mma.sync` backward staging (`S -> P` to SMEM before `dP = dO @ V^T`):
/// computes `P` from `%f_s`, writes `P` (with dropout if active, or BF16 `P_raw` when `softcap && bias_grads`)
/// into `%r_p_addr` (unless `keys_walk`), and when needed (`keys_walk`, `softcap`, `dropout`, or `F16`) writes
/// BF16 scratch (`P_raw`, `P_raw * dcap`, or `dcap`) into `%r_ds_addr` so `%f_s` dies completely before `dP`.
#[allow(clippy::too_many_arguments)]
fn emit_two_row_bwd_p_stage_phase1(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    uses_tma: bool,
    p_swizzle: SwizzleMode,
    grid: WarpGrid,
    tile_kv: u32,
    kv_base_reg: &str,
) {
    let keys_walk = spec.walks_keys();
    let has_p_slot = !keys_walk;
    let dq_only_p_in_p = has_p_slot && !spec.makes_key_grads();
    let read_dcap_separate = has_p_slot && spec.softcap && spec.surface.bias_grads;
    let writes_p = (has_p_slot && spec.makes_key_grads()) || read_dcap_separate;
    let part = tile_kv / grid.cols;
    let s_groups = part / 8;
    let pack_op = pack_16x2_op(spec.dtype);
    let p_in_p_as_bf16 =
        read_dcap_separate && (spec.surface.dropout.is_some() || spec.dtype == MmaDType::F16 || !spec.makes_key_grads());
    let scratch_ds = !writes_p || spec.softcap || spec.surface.dropout.is_some() || spec.dtype == MmaDType::F16;
    let scratch_dst = if dq_only_p_in_p && !read_dcap_separate { "%r_p_addr" } else { "%r_ds_addr" };
    let ex2 = if spec.surface.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };
    body.push("shl.b32 %r_kv_col, %r_col_lane, 1;".into());
    body.push(if grid.cols > 1 {
        format!("mad.lo.u32 %r_kv_w, %r_wcol, {part}, {kv_base_reg};")
    } else {
        format!("mov.u32 %r_kv_w, {kv_base_reg};")
    });
    for (slot, q_tok) in [("0", "%r_q_tok"), ("1", "%r_q_tok1")] {
        emit_gradient_row(body, spec, slot, q_tok, &format!("BWD{slot}_{}", body.len()));
        surface::emit_row_terms(body, spec, slot);
        surface::emit_span_bits(body, spec, slot, "%r_kv_w", Some("%r_kv_col"));
    }
    emit_two_row_smem_pair_setup(body, spec.dtype, uses_tma, tile_kv, grid, part);
    let hoisted = can_hoist_two_row_smem_pair(spec.dtype, uses_tma, tile_kv, part);
    let row_bytes = spec.dtype.checked_tile_bytes(tile_kv).unwrap_or(0);
    // Fast scalar path for plain Full/Causal BF16 attention: fuses `fma(s, scale, -lse)`, hoists
    // `q_tok < seq_q` once per row and `kv_tok < seq_kv` once per column across both rows, and
    // shares a single swizzled SMEM pointer across row 0 and row 1 (`+ 8 * row_bytes`).
    let fast_plain = !spec.softcap
        && spec.surface.bias.is_none()
        && spec.surface.spans.is_none()
        && !spec.surface.fill
        && spec.surface.dropout.is_none()
        && spec.dtype == MmaDType::Bf16
        && matches!(spec.mask, AttentionMask::Full | AttentionMask::Causal);
    if fast_plain {
        let dst_base = if has_p_slot { "%r_p_addr" } else { "%r_ds_addr" };
        let end_q = spec.block_q;
        let end_kv = tile_kv;
        body.extend([
            "neg.f32 %f_neg_lse0, %f_lse0;".into(),
            "neg.f32 %f_neg_lse1, %f_lse1;".into(),
            format!("add.u32 %r_off, %r_q, {end_q};"),
            "setp.le.u32 %p_v, %r_off, %r_seq_q;".into(),
            format!("add.u32 %r_off, %r_kv_base, {end_kv};"),
            "setp.le.u32 %p_in, %r_off, %r_seq_kv;".into(),
            "and.pred %p_v, %p_v, %p_in;".into(),
        ]);
        if spec.mask == AttentionMask::Causal {
            body.extend([
                format!("add.u32 %r_off, %r_kv_base, {};", end_kv - 1),
                "setp.le.u32 %p_in, %r_off, %r_q;".into(),
                "and.pred %p_v, %p_v, %p_in;".into(),
            ]);
        }
        let p1_id = body.len();
        body.push(format!("@!%p_v bra L_P1_MASKED_{p1_id};"));
        // Whole-interior fast path: every (q, k) in the tile is in-bounds and unmasked; elides per-element
        // bounds/causal predicates while killing `%f_s` before `L_P1_DONE` (zero SSA PHI pressure).
        for g in 0..s_groups {
            let r0 = g * 4;
            for (slot, neg_lse, lo, hi) in [
                ("0", "%f_neg_lse0", r0, r0 + 1),
                ("1", "%f_neg_lse1", r0 + 2, r0 + 3),
            ] {
                for idx in [lo, hi] {
                    body.push(format!("fma.rn.f32 %f_s{idx}, %f_s{idx}, %f_scale, {neg_lse};"));
                    surface::emit_lse_tail(body, spec, slot, &format!("%f_s{idx}"));
                    body.push(format!("{ex2} %f_s{idx}, %f_s{idx};"));
                }
            }
            emit_two_row_pair_pack_store(
                body, spec, uses_tma, p_swizzle, grid, (tile_kv, row_bytes), (dst_base, "cvt.rn.bf16x2.f32", hoisted), (g, r0),
            );
            if s_groups >= 8 && (g & 3) == 3 && g + 1 < s_groups {
                body.push("bar.warp.sync 0xffffffff;".into());
            }
        }
        body.extend([format!("bra L_P1_DONE_{p1_id};"), format!("L_P1_MASKED_{p1_id}:")]);
        body.extend([
            "setp.lt.u32 %p_part, %r_q_tok, %r_seq_q;".into(),
            "setp.lt.u32 %p_or_first, %r_q_tok1, %r_seq_q;".into(),
        ]);
        for g in 0..s_groups {
            let base_col = g * 8;
            let r0 = g * 4;
            for (col_delta, top_r, bot_r) in [(0u32, r0, r0 + 2), (1u32, r0 + 1, r0 + 3)] {
                let col_off = base_col + col_delta;
                body.push("add.u32 %r_kv_tok, %r_kv_w, %r_kv_col;".into());
                if col_off > 0 {
                    body.push(format!("add.u32 %r_kv_tok, %r_kv_tok, {col_off};"));
                }
                body.push("setp.lt.u32 %p_in, %r_kv_tok, %r_seq_kv;".into());
                for (slot, q_reg, q_in, neg_lse, idx) in [
                    ("0", "%r_q_tok", "%p_part", "%f_neg_lse0", top_r),
                    ("1", "%r_q_tok1", "%p_or_first", "%f_neg_lse1", bot_r),
                ] {
                    body.push(format!("fma.rn.f32 %f_p_val, %f_s{idx}, %f_scale, {neg_lse};"));
                    surface::emit_lse_tail(body, spec, slot, "%f_p_val");
                    body.push(format!("{ex2} %f_p_val, %f_p_val;"));
                    if spec.mask == AttentionMask::Causal {
                        body.extend([
                            format!("setp.le.s32 %p_m2, %r_kv_tok, {q_reg};"),
                            format!("and.pred %p_mask, %p_in, {q_in};"),
                            "and.pred %p_mask, %p_mask, %p_m2;".into(),
                        ]);
                    } else {
                        body.push(format!("and.pred %p_mask, %p_in, {q_in};"));
                    }
                    body.push(format!("selp.f32 %f_s{idx}, %f_p_val, 0f00000000, %p_mask;"));
                }
            }
            emit_two_row_pair_pack_store(
                body, spec, uses_tma, p_swizzle, grid, (tile_kv, row_bytes), (dst_base, "cvt.rn.bf16x2.f32", hoisted), (g, r0),
            );
            if s_groups >= 8 && (g & 3) == 3 && g + 1 < s_groups {
                body.push("bar.warp.sync 0xffffffff;".into());
            }
        }
        body.extend([format!("L_P1_DONE_{p1_id}:"), "bar.warp.sync 0xffffffff;".into()]);
        return;
    }
    for g in 0..s_groups {
        let base_col = g * 8;
        let r0 = g * 4;
        for (row_reg, slot, q_reg, lse_reg, lo, hi) in [
            ("%r_local_q", "0", "%r_q_tok", "%f_lse0", r0, r0 + 1),
            ("%r_local_q1", "1", "%r_q_tok1", "%f_lse1", r0 + 2, r0 + 3),
        ] {
            for (col_delta, idx) in [(0u32, lo), (1u32, hi)] {
                let col_off = base_col + col_delta;
                body.push("add.u32 %r_kv_tok, %r_kv_w, %r_kv_col;".into());
                if col_off > 0 {
                    body.push(format!("add.u32 %r_kv_tok, %r_kv_tok, {col_off};"));
                }
                surface::emit_key_id(body, spec, "0", "%r_kv_tok");
                emit_bwd_score_to_prob(body, spec, (slot, q_reg, lse_reg, ex2), (idx, col_off, true));
                if writes_p {
                    if spec.surface.dropout.is_some() && !p_in_p_as_bf16 {
                        surface::emit_drop(body, spec, slot, "%r_kv_tok");
                        body.push(format!("mul.f32 %f_s{idx}, %f_p_val, %f_drop;"));
                    } else {
                        body.push(format!("mov.f32 %f_s{idx}, %f_p_val;"));
                    }
                }
                if scratch_ds {
                    let dst = if col_delta == 0 { "%f_ds_val" } else { "%f_p_val" };
                    if read_dcap_separate {
                        body.push(format!("mov.f32 {dst}, %f_dcap;"));
                    } else if spec.softcap {
                        body.push(format!("mul.f32 {dst}, %f_p_val, %f_dcap;"));
                    } else if col_delta == 0 {
                        body.push("mov.f32 %f_ds_val, %f_p_val;".into());
                    }
                }
            }
            if writes_p {
                let p_pack = if p_in_p_as_bf16 { "cvt.rn.bf16x2.f32" } else { pack_op };
                body.push(format!("{p_pack} %r_pack, %f_s{hi}, %f_s{lo};"));
                emit_two_row_smem_pair_addr(body, spec.dtype, uses_tma, p_swizzle, spec.block_q, tile_kv, grid, "%r_p_addr", row_reg, g);
                body.push("st.shared.b32 [%r_p_off], %r_pack;".into());
            }
            if scratch_ds {
                body.push("cvt.rn.bf16x2.f32 %r_pack, %f_p_val, %f_ds_val;".into());
                emit_two_row_smem_pair_addr(body, spec.dtype, uses_tma, p_swizzle, spec.block_q, tile_kv, grid, scratch_dst, row_reg, g);
                body.push("st.shared.b32 [%r_p_off], %r_pack;".into());
            }
        }
        if s_groups >= 8 && (g & 3) == 3 && g + 1 < s_groups {
            body.push("bar.warp.sync 0xffffffff;".into());
        }
    }
    body.push("bar.warp.sync 0xffffffff;".into());
}

/// Phase 2 of 2-phase `mma.sync` backward staging (`dP -> dS` using `%f_s` and Phase-1 staged `P`):
/// reads each lane's own BF16 `P` (or scratch `P_raw`/`P_raw*dcap`/`dcap`) from SMEM, overwrites `%f_s`
/// in-place with `dS`, stages `dS` into `%r_ds_addr`, and synchronizes the CTA.
#[allow(clippy::too_many_arguments)]
fn emit_two_row_bwd_ds_stage_phase2(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    uses_tma: bool,
    p_swizzle: SwizzleMode,
    grid: WarpGrid,
    tile_kv: u32,
    band_offs: Option<(u32, u32)>,
    f16_ds_hook: impl FnOnce(&mut Vec<String>, u32),
) {
    let keys_walk = spec.walks_keys();
    let has_p_slot = !keys_walk;
    let dq_only_p_in_p = has_p_slot && !spec.makes_key_grads();
    let writes_p = has_p_slot && spec.makes_key_grads();
    let part = tile_kv / grid.cols;
    let s_groups = part / 8;
    let pack_op = pack_16x2_op(spec.dtype);
    let orders_band = band_offs.filter(|_| spec.surface.orders_band_grads() && !keys_walk);
    let makes_dq = keys_walk || walk_adds_dq(spec);
    let (columns, rows) = (surface::bias_sums_columns(spec) && !keys_walk, surface::bias_sums_rows(spec) && makes_dq);
    let read_dcap_separate = has_p_slot && spec.softcap && spec.surface.bias_grads;
    let rewrite_p_dv = writes_p && read_dcap_separate && (spec.surface.dropout.is_some() || spec.dtype == MmaDType::F16);
    let scratch_ds = !writes_p || spec.softcap || spec.surface.dropout.is_some() || spec.dtype == MmaDType::F16;
    let p_src_base = if scratch_ds && !read_dcap_separate && !dq_only_p_in_p { "%r_ds_addr" } else { "%r_p_addr" };

    emit_bwd_bias_setup(body, orders_band, grid, columns, rows, keys_walk);
    if spec.surface.fill {
        for slot in ["0", "1"] {
            surface::emit_span_bits(body, spec, slot, "%r_kv_w", Some("%r_kv_col"));
        }
    }
    emit_two_row_smem_pair_setup(body, spec.dtype, uses_tma, tile_kv, grid, part);
    let hoisted = can_hoist_two_row_smem_pair(spec.dtype, uses_tma, tile_kv, part);
    let row_bytes = spec.dtype.checked_tile_bytes(tile_kv).unwrap_or(0);
    let guard_zero_p = spec.surface.output_only || spec.surface.spans.is_some() || spec.surface.bias.is_some() || spec.surface.bias_grads;
    // Inline `dS` SMEM store inside each group `g` on high-register heavy-surface `128x128` kernels
    // (`s_groups >= 16` with bias/dropout/bias_grads) and non-`q_2frag` 160-accumulator `64x64 D=128` kernels
    // to prevent spills without interleaving `LDS`/`STS` on fast paths.
    let heavy_surface = spec.surface.dropout.is_some() || spec.surface.bias.is_some() || spec.surface.bias_grads;
    let inline_ds_store = ((heavy_surface && s_groups >= 16)
        || (!uses_tma && s_groups >= 8 && spec.head_cols() >= 128 && spec.block_kv == 64))
        && !uses_f16_ds_scale(spec)
        && !(rows && !keys_walk && spec.surface.deterministic && grid.cols > 1);
    for g in 0..s_groups {
        let base_col = g * 8;
        let r0 = g * 4;
        if hoisted && !read_dcap_separate {
            let (off0, off1) = emit_hoisted_two_row_smem_pair_base(body, row_bytes, p_src_base, g);
            body.push(if off0 == 0 {
                "ld.shared.b32 %r_a0, [%r_p_off];".into()
            } else {
                format!("ld.shared.b32 %r_a0, [%r_p_off + {off0}];")
            });
            body.push(format!("ld.shared.b32 %r_a1, [%r_p_off + {off1}];"));
        } else {
            for (row_reg, dst_p, dst_dcap) in [
                ("%r_local_q", "%r_a0", "%r_a2"),
                ("%r_local_q1", "%r_a1", "%r_a3"),
            ] {
                emit_two_row_smem_pair_addr(body, spec.dtype, uses_tma, p_swizzle, spec.block_q, tile_kv, grid, p_src_base, row_reg, g);
                body.push(format!("ld.shared.b32 {dst_p}, [%r_p_off];"));
                if read_dcap_separate {
                    emit_two_row_smem_pair_addr(body, spec.dtype, uses_tma, p_swizzle, spec.block_q, tile_kv, grid, "%r_ds_addr", row_reg, g);
                    body.push(format!("ld.shared.b32 {dst_dcap}, [%r_p_off];"));
                }
            }
        }
        for (col_delta, top_r, bot_r) in [(0u32, r0, r0 + 2), (1u32, r0 + 1, r0 + 3)] {
            let col_off = base_col + col_delta;
            if spec.surface.dropout.is_some() || spec.surface.bias_grads || columns || spec.surface.fill {
                body.push("add.u32 %r_kv_tok, %r_kv_w, %r_kv_col;".into());
                if col_off > 0 {
                    body.push(format!("add.u32 %r_kv_tok, %r_kv_tok, {col_off};"));
                }
                if spec.surface.fill {
                    surface::emit_key_id(body, spec, "0", "%r_kv_tok");
                }
            }
            for (slot, idx, p_word, dcap_word, drow_reg, pdv_dst) in [
                ("0", top_r, "%r_a0", "%r_a2", "%f_drow0", if col_delta == 0 { "%f_tmp" } else { "%f_sc_z" }),
                ("1", bot_r, "%r_a1", "%r_a3", "%f_drow1", if col_delta == 0 { "%f_t" } else { "%f_sc_e" }),
            ] {
                emit_unpack_bf16_pair_elem(body, p_word, col_delta, "%f_p_val");
                if spec.surface.dropout.is_some() {
                    surface::emit_drop(body, spec, slot, "%r_kv_tok");
                    body.push(format!("mul.rn.f32 %f_s{idx}, %f_s{idx}, %f_drop;"));
                    if rewrite_p_dv {
                        body.push(format!("mul.f32 {pdv_dst}, %f_p_val, %f_drop;"));
                    }
                } else if rewrite_p_dv {
                    body.push(format!("mov.f32 {pdv_dst}, %f_p_val;"));
                }
                emit_centered(body, spec, slot, col_off, ("%f_ds_val", &format!("%f_s{idx}"), drow_reg));
                body.push("mul.f32 %f_ds_val, %f_p_val, %f_ds_val;".into());
                if guard_zero_p {
                    body.extend([
                        "setp.eq.f32 %p_mask, %f_p_val, 0f00000000;".into(),
                        "selp.f32 %f_ds_val, 0f00000000, %f_ds_val, %p_mask;".into(),
                    ]);
                }
                if spec.surface.fill {
                    // Under finite fill, hidden keys retain probability mass in `%r_p_addr` for `dV`,
                    // but their logit is constant so their derivative w.r.t. scores and biases is 0.
                    let q_reg = if slot == "0" { "%r_q_tok" } else { "%r_q_tok1" };
                    emit_score_mask_pred(body, spec, (q_reg, q_reg), "%r_kv_tok");
                    surface::emit_span_pred(body, spec, (slot, false), "%r_kv_tok", (col_off / 32, col_off % 32));
                    body.push("selp.f32 %f_ds_val, %f_ds_val, 0f00000000, %p_mask;".into());
                }
                if spec.surface.bias_grads {
                    body.push("mov.f32 %f_g, %f_ds_val;".into());
                    emit_bwd_bias_grad_elem(body, spec, slot, orders_band, (keys_walk, columns, rows));
                }
                if read_dcap_separate {
                    emit_unpack_bf16_pair_elem(body, dcap_word, col_delta, "%f_dcap");
                    body.push("mul.f32 %f_ds_val, %f_ds_val, %f_dcap;".into());
                }
                body.push(format!("mul.f32 %f_s{idx}, %f_ds_val, %f_scale_ln;"));
            }
            if columns {
                emit_bwd_bias_grad_col_reduce(body, spec, g, col_delta);
            }
        }
        if rewrite_p_dv {
            for (row_reg, lo_r, hi_r) in [
                ("%r_local_q", "%f_tmp", "%f_sc_z"),
                ("%r_local_q1", "%f_t", "%f_sc_e"),
            ] {
                body.push(format!("{pack_op} %r_pack, {hi_r}, {lo_r};"));
                emit_two_row_smem_pair_addr(body, spec.dtype, uses_tma, p_swizzle, spec.block_q, tile_kv, grid, "%r_p_addr", row_reg, g);
                body.push("st.shared.b32 [%r_p_off], %r_pack;".into());
            }
        }
        if inline_ds_store {
            emit_two_row_pair_pack_store(
                body, spec, uses_tma, p_swizzle, grid, (tile_kv, row_bytes), ("%r_ds_addr", pack_op, hoisted), (g, r0),
            );
        }
        if s_groups >= 8 && (g & 3) == 3 && g + 1 < s_groups {
            body.push("bar.warp.sync 0xffffffff;".into());
        }
    }
    if rows && !keys_walk {
        if scratch_ds && spec.surface.deterministic && grid.cols > 1 {
            body.push("bar.sync 0;".into());
        }
        emit_two_row_bias_rows_bar(body, spec, grid, "%r_ds_addr", "BWD", "bar.sync 0;");
    }
    f16_ds_hook(body, s_groups * 4);
    if !inline_ds_store {
        emit_two_row_fragment_store_smem(
            body, spec.dtype, uses_tma, p_swizzle, spec.block_q, tile_kv, (grid, part), "%r_ds_addr", "%f_s",
        );
    }
    if uses_tma {
        body.push("fence.proxy.async.shared::cta;".into());
    }
    body.push("bar.sync 0;".into());
    if let Some(offs) = orders_band {
        emit_ordered_band_step_bar(body, spec, offs, grid.rows * grid.cols * 32, "TR", "bar.sync 0;");
    }
}

/// What a walk of a backward's query tiles makes: every gradient at once (`Whole`), values alone (`Values`),
/// or keys/queries alone (`Keys`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Pass {
    Whole,
    Values,
    Keys,
}

impl Pass {
    const fn tag(self) -> &'static str {
        match self {
            Pass::Values => "_VALUES",
            Pass::Whole | Pass::Keys => "",
        }
    }

    /// Whether the walk makes `dV`, of the probabilities `P`.
    const fn values(self) -> bool {
        !matches!(self, Pass::Keys)
    }

    /// Whether the walk makes `dS`, and of it `dK`, `dQ` and the bias's gradient.
    const fn keys(self) -> bool {
        !matches!(self, Pass::Values)
    }
}

/// Branches the warp to `masked_lbl` unless every lane's two rows (`%r_q_tok`, `%r_q_tok1`) see all `part`
/// keys from `%r_kv_w` inside both sequences, static masks, span bounds, and (when `cached_doc_red` is set)
/// one uniform document matching both rows' query doc IDs.
fn emit_bwd_tile_cut_check(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    part: u32,
    masked_lbl: &str,
    cached_doc_red: Option<u32>,
) {
    body.extend([
        format!("add.u32 %r_kv_tok, %r_kv_w, {part};"),
        "setp.gt.u32 %p_mask, %r_kv_tok, %r_seq_kv;".into(),
        "setp.ge.u32 %p_m2, %r_q_tok1, %r_seq_q;".into(),
        "or.pred %p_mask, %p_mask, %p_m2;".into(),
    ]);
    if let AttentionMask::Causal | AttentionMask::SlidingWindow { .. } = spec.mask {
        body.extend([
            format!("add.u32 %r_kv_tok, %r_kv_w, {};", part - 1),
            "setp.gt.s32 %p_m2, %r_kv_tok, %r_q_tok;".into(),
            "or.pred %p_mask, %p_mask, %p_m2;".into(),
        ]);
    }
    if let AttentionMask::SlidingWindow { window_size } = spec.mask {
        body.extend([
            "sub.u32 %r_win_hi, %r_q_tok1, %r_kv_w;".into(),
            format!("setp.ge.u32 %p_m2, %r_win_hi, {window_size};"),
            "or.pred %p_mask, %p_mask, %p_m2;".into(),
        ]);
    }
    surface::emit_span_cut(body, spec, "0", "%r_kv_w", part);
    surface::emit_span_cut(body, spec, "1", "%r_kv_w", part);
    if let Some(red_off) = cached_doc_red {
        let n_warps = part / 32;
        body.extend([
            "sub.u32 %r_sf_t, %r_kv_w, %r_kv_base;".into(),
            "shr.u32 %r_sf_t, %r_sf_t, 2;".into(),
            "add.u32 %r_sf_t, %r_smem32, %r_sf_t;".into(),
            format!("ld.shared.v2.b32 {{%r_sf_a, %r_sf_b}}, [%r_sf_t + {red_off}];"),
        ]);
        for j in 1..n_warps {
            body.extend([
                format!("ld.shared.v2.b32 {{%r_sf_w, %r_sf_l}}, [%r_sf_t + {}];", red_off + 8 * j),
                "min.s32 %r_sf_a, %r_sf_a, %r_sf_w;".into(),
                "max.s32 %r_sf_b, %r_sf_b, %r_sf_l;".into(),
            ]);
        }
        body.extend([
            "setp.ne.u32 %p_m2, %r_sf_a, %r_sf_b;".into(),
            "or.pred %p_mask, %p_mask, %p_m2;".into(),
            "setp.ne.u32 %p_m2, %r_sf_id0, %r_sf_a;".into(),
            "or.pred %p_mask, %p_mask, %p_m2;".into(),
            "setp.ne.u32 %p_m2, %r_sf_id1, %r_sf_a;".into(),
            "or.pred %p_mask, %p_mask, %p_m2;".into(),
        ]);
    }
    body.extend([
        "vote.sync.ballot.b32 %r_bwd_bal, %p_mask, 0xffffffff;".into(),
        "setp.ne.u32 %p_mask, %r_bwd_bal, 0;".into(),
        format!("@%p_mask bra {masked_lbl};"),
    ]);
}

/// Shared 2-row backward softmax + softcap derivative + mask + `P`/`dS` SMEM staging for Hopper
/// WGMMA (`sm_90a`) and Ampere/Ada/SM120 `mma.sync` (identical Table-139 4-lane fragment layout). A warp holds the scores
/// of its column group's part of the keys (`grid`, parts of the tile's keys alike), from `%r_kv_w` on.
/// What it makes is its walk's (`pass`).
#[allow(clippy::too_many_arguments)]
fn emit_two_row_bwd_p_and_ds_stage_bar(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    uses_tma: bool,
    p_swizzle: SwizzleMode,
    grid: WarpGrid,
    ord_grid: WarpGrid,
    pass: Pass,
    tile_kv: u32,
    kv_base_reg: &str,
    stage_bar: &str,
    cta_bar: &str,
    band_offs: Option<(u32, u32)>,
    cached_key_ids: Option<CachedKeyIds>,
    f16_ds_hook: impl FnOnce(&mut Vec<String>, u32),
) {
    let part = tile_kv / grid.cols;
    let s_groups = part / 8;
    let orders_band = band_offs.filter(|_| spec.surface.orders_band_grads() && pass.keys() && !spec.walks_keys());
    body.push("shl.b32 %r_kv_col, %r_col_lane, 1;".into());
    body.push(if grid.cols > 1 {
        format!("mad.lo.u32 %r_kv_w, %r_wcol, {part}, {kv_base_reg};")
    } else {
        format!("mov.u32 %r_kv_w, {kv_base_reg};")
    });
    for (slot, q_tok) in [("0", "%r_q_tok"), ("1", "%r_q_tok1")] {
        let tag = format!("BWD{slot}{}_{}", pass.tag(), body.len());
        if pass.keys() {
            emit_gradient_row(body, spec, slot, q_tok, &tag);
        } else {
            surface::emit_span_row(body, spec, slot, q_tok, &tag);
        }
        surface::emit_row_terms(body, spec, slot);
        surface::emit_span_bits(body, spec, slot, "%r_kv_w", Some("%r_kv_col"));
    }
    // A column's eight lanes share `%r_col_lane`, which the first four lead; a row's four lanes share a group, which
    // its first leads. A walk of the keys makes the rows' sums alone, over the whole walk (`emit_query_grads_out`): a
    // key's terms and each logit's are the walk of the queries'.
    let keys_walk = spec.walks_keys();
    let makes_dq = keys_walk || walk_adds_dq(spec);
    let (columns, rows) = (surface::bias_sums_columns(spec) && pass.keys() && !keys_walk, surface::bias_sums_rows(spec) && pass.keys() && makes_dq);
    emit_bwd_bias_setup(body, orders_band, ord_grid, columns, rows, keys_walk);
    if spec.surface.delta {
        body.extend(["mov.f32 %f_dsum0, 0f00000000;".into(), "mov.f32 %f_dsum1, 0f00000000;".into()]);
    }
    let emit_bwd_scores = |body: &mut Vec<String>, cut: bool| {
        let fuse_lse = !cut && !spec.softcap && spec.surface.bias.is_none();
        if fuse_lse {
            body.extend(["neg.f32 %f_neg_lse0, %f_lse0;".into(), "neg.f32 %f_neg_lse1, %f_lse1;".into()]);
        }
        if cut && cached_key_ids.is_some() {
            emit_bwd_cached_kids_setup(body);
        }
        for g in 0..s_groups {
            let base_col = g * 8;
            let r0 = g * 4;
            if cut && let Some(kids) = cached_key_ids {
                emit_bwd_cached_kids_pair(body, kids.off, base_col);
            }
            for (col_delta, top_r, bot_r) in [(0u32, r0, r0 + 2), (1u32, r0 + 1, r0 + 3)] {
                let col_off = base_col + col_delta;
                if cut || spec.surface.bias.is_some() || spec.surface.dropout.is_some() || columns {
                    emit_bwd_col_tok_and_key_id(body, spec, col_off, cut, cached_key_ids, col_delta);
                }
                for (q_reg, slot, idx, lse_reg, neg_lse_reg, drow_reg) in [
                    ("%r_q_tok", "0", top_r, "%f_lse0", "%f_neg_lse0", "%f_drow0"),
                    ("%r_q_tok1", "1", bot_r, "%f_lse1", "%f_neg_lse1", "%f_drow1"),
                ] {
                    let ex2 = if spec.surface.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };
                    if fuse_lse {
                        body.push(format!("fma.rn.f32 %f_p_val, %f_s{idx}, %f_scale, {neg_lse_reg};"));
                        surface::emit_lse_tail(body, spec, slot, "%f_p_val");
                        body.push(format!("{ex2} %f_p_val, %f_p_val;"));
                    } else {
                        emit_bwd_score_to_prob(body, spec, (slot, q_reg, lse_reg, ex2), (idx, col_off, cut));
                    }
                    // `dP` of what the dropout keeps; `dV` takes the probabilities it keeps.
                    if spec.surface.dropout.is_some() {
                        surface::emit_drop(body, spec, slot, "%r_kv_tok");
                        // Rounded on its own (`.rn`, which no fused add takes in): the very `z dP` a delta sums into `D`.
                        if pass.keys() {
                            body.push(format!("mul.rn.f32 %f_dp{idx}, %f_dp{idx}, %f_drop;"));
                        }
                    }
                    // A walk of the values' gradient alone takes the probabilities it keeps, and no `dP`.
                    if !pass.keys() {
                        if spec.surface.dropout.is_some() {
                            body.push(format!("mul.f32 %f_s{idx}, %f_p_val, %f_drop;"));
                        } else {
                            body.push(format!("mov.f32 %f_s{idx}, %f_p_val;"));
                        }
                        continue;
                    }
                    // A delta call sums `P z dP` of the row, with the very `z dP` its backward subtracts `D` from.
                    if spec.surface.delta {
                        body.push(format!("fma.rn.f32 %f_dsum{slot}, %f_p_val, %f_dp{idx}, %f_dsum{slot};"));
                        continue;
                    }
                    emit_centered(body, spec, slot, col_off, ("%f_ds_val", &format!("%f_dp{idx}"), drow_reg));
                    body.push("mul.f32 %f_ds_val, %f_p_val, %f_ds_val;".into());
                    if spec.surface.bias_grads {
                        // A hidden key's logit takes no gradient.
                        body.push("selp.f32 %f_g, %f_ds_val, 0f00000000, %p_mask;".into());
                        emit_bwd_bias_grad_elem(body, spec, slot, orders_band, (keys_walk, columns, rows));
                    }
                    if spec.softcap {
                        body.push("mul.f32 %f_ds_val, %f_ds_val, %f_dcap;".into());
                    }
                    body.push("mul.f32 %f_ds_val, %f_ds_val, %f_scale_ln;".into());
                    if cut {
                        body.push("selp.f32 %f_ds_val, %f_ds_val, 0f00000000, %p_mask;".into());
                    }
                    if pass.values() {
                        if spec.surface.dropout.is_some() {
                            body.push(format!("mul.f32 %f_s{idx}, %f_p_val, %f_drop;"));
                        } else {
                            body.push(format!("mov.f32 %f_s{idx}, %f_p_val;"));
                        }
                    }
                    body.push(format!("mov.f32 %f_dp{idx}, %f_ds_val;"));
                }
                if columns {
                    emit_bwd_bias_grad_col_reduce(body, spec, g, col_delta);
                }
            }
            if ((s_groups >= 16 && (g & 3) == 3)
                || (s_groups >= 8 && keys_walk && spec.softcap && spec.surface.bias_grads && (g & 3) == 3))
                && g + 1 < s_groups
            {
                body.push("bar.warp.sync 0xffffffff;".into());
            }
        }
    };
    let cached_doc_red = cached_key_ids
        .and_then(|c| c.red_off)
        .filter(|_| spec.surface.spans.is_some_and(|s| s.ids && !s.bits) && !spec.surface.fill && part.is_multiple_of(32));
    if (spec.tiles_may_be_whole() || cached_doc_red.is_some()) && !spec.surface.bias_grads {
        let lbl_id = body.len();
        let (masked_lbl, done_lbl) = (format!("L_BWD_SM_MASKED_{lbl_id}"), format!("L_BWD_SM_DONE_{lbl_id}"));
        emit_bwd_tile_cut_check(body, spec, part, &masked_lbl, cached_doc_red);
        emit_bwd_scores(body, false);
        body.extend([format!("bra {done_lbl};"), format!("{masked_lbl}:")]);
        emit_bwd_scores(body, true);
        body.push(format!("{done_lbl}:"));
    } else {
        emit_bwd_scores(body, true);
    }
    // Each step's, in a walk of the queries of one pass (a walk of the keys adds its rows' once, `emit_query_grads_out`).
    if rows && !keys_walk {
        emit_two_row_bias_rows_bar(body, spec, ord_grid, "%r_ds_addr", "BWD", cta_bar);
    }
    // A delta call adds each row's part of `D` into it (`ptr_dq`), from the row's leading lane.
    if spec.surface.delta {
        emit_turn_wait_bar(body, spec, "TD", cta_bar);
        body.push("setp.eq.u32 %p_dlead, %r_col_lane, 0;".into());
        for slot in ["0", "1"] {
            surface::emit_lane_sum(body, &format!("%f_dsum{slot}"), &[1, 2]);
        }
        // The tile's slot of queries, which the products are done with, holds the column groups' parts: a delta call has no
        // tile of `P` or `dS` (`plan::compute_prefill_smem_for_cfg`, of `query_grads`), and the ring refills the slot only
        // once the step ends.
        let lead = emit_ordered_rows_bar(body, spec, ord_grid, "%r_q_addr", ["%f_dsum0", "%f_dsum1"], "%p_dlead", "TD", cta_bar);
        for (slot, q_tok) in [("0", "%r_q_tok"), ("1", "%r_q_tok1")] {
            let sum = format!("%f_dsum{slot}");
            body.extend([
                format!("setp.lt.u32 %p_dvalid, {q_tok}, %r_seq_q;"),
                format!("and.pred %p_dvalid, %p_dvalid, {lead};"),
            ]);
            surface::emit_stats_row_offset(body, ("%r_bid_bh", q_tok), "%rd_tmp");
            body.extend([
                "add.u64 %rd_ptr, %rd_dq_base, %rd_off;".into(),
                format!("@%p_dvalid red.global.add.f32 [%rd_ptr], {sum};"),
            ]);
        }
        body.push(cta_bar.into());
        emit_turn_end_bar(body, spec, "TD", cta_bar);
        return;
    }
    // `P` is read only by the gradient of the values, `dS` by the keys' and the queries'.
    if spec.makes_key_grads() && pass.values() {
        emit_two_row_fragment_store_smem(
            body, spec.dtype, uses_tma, p_swizzle, spec.block_q, tile_kv, (grid, part), "%r_p_addr", "%f_s",
        );
    }
    if pass.keys() {
        f16_ds_hook(body, s_groups * 4);
        emit_two_row_fragment_store_smem(
            body, spec.dtype, uses_tma, p_swizzle, spec.block_q, tile_kv, (grid, part), "%r_ds_addr", "%f_dp",
        );
    }
    if uses_tma {
        body.push("fence.proxy.async.shared::cta;".into());
    }
    if !stage_bar.is_empty() {
        body.push(stage_bar.into());
    }
    if let Some(offs) = orders_band {
        if stage_bar.is_empty() {
            body.push(cta_bar.into());
        }
        emit_ordered_band_step_bar(body, spec, offs, ord_grid.rows * ord_grid.cols * 32, &format!("TR{}", pass.tag()), cta_bar);
    }
}

/// Emits Table-139 2-row global store or atomic-add (`is_atomic`) of `[rows, width]` registers: rows from token `row0` on
/// of head `bh` (flattened; `head` of batch row `%r_batch` for `[B, S, H, D]`) of `side`, a warp's `d_groups` groups of 8
/// columns from column `col0` on (its column group's part, `WarpGrid::parts`) that lie within the head: a tile's columns
/// past a narrower head (`head_cols`) go nowhere.
#[allow(clippy::too_many_arguments)]
fn emit_two_row_matrix_write(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    side: Side,
    (width, col0, d_groups): (u32, u32, u32),
    base_ptr_reg: &str,
    heads: (&str, &str),
    (seq_reg, row0_tok_reg): (&str, &str),
    reg_prefix: &str,
    is_atomic: bool,
    lbl_prefix: &str,
) {
    emit_two_row_matrix_write_regs(
        body,
        spec,
        side,
        (width, col0, d_groups),
        base_ptr_reg,
        heads,
        (seq_reg, row0_tok_reg),
        |i| format!("{reg_prefix}{i}"),
        is_atomic,
        lbl_prefix,
    );
}

/// Emits one Table-139 2-column FP32 store or atomic add at hoisted row+lane pointer `%rd_out`
/// plus `base_col * 4`, guarding lanes past `width` when `base_col + 8 > width`.
fn emit_two_row_pair_store(
    body: &mut Vec<String>,
    base_col: u32,
    width: u32,
    (r0, r1): (&str, &str),
    is_atomic: bool,
    vec_atomic: bool,
) {
    let guard = if base_col + 8 > width {
        body.extend([
            format!("add.u32 %r_col_cur, %r_col_base, {base_col};"),
            format!("setp.lt.u32 %p_mask, %r_col_cur, {width};"),
        ]);
        "@%p_mask "
    } else {
        ""
    };
    let byte_off = base_col * 4;
    let addr = if byte_off == 0 { "[%rd_out]".to_string() } else { format!("[%rd_out + {byte_off}]") };
    if !is_atomic {
        body.push(format!("{guard}st.global.v2.f32 {addr}, {{{r0}, {r1}}};"));
    } else if vec_atomic {
        body.push(format!("{guard}red.global.add.v2.f32 {addr}, {{{r0}, {r1}}};"));
    } else {
        body.extend([
            format!("{guard}red.global.add.f32 {addr}, {r0};"),
            format!("{guard}red.global.add.f32 [%rd_out + {}], {r1};", byte_off + 4),
        ]);
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_two_row_matrix_write_regs(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    side: Side,
    (width, col0, d_groups): (u32, u32, u32),
    base_ptr_reg: &str,
    heads: (&str, &str),
    (seq_reg, row0_tok_reg): (&str, &str),
    reg_at: impl Fn(u32) -> String,
    is_atomic: bool,
    lbl_prefix: &str,
) {
    // A thread's two columns side by side go as one vector of fp32 where the target takes it (`target_reduces_vectors`
    // for an atomic add, every target for a store): an even column of a row of even width, 8-byte aligned.
    let vec_atomic = is_atomic && target_reduces_vectors(spec.target_sm);
    body.push("shl.b32 %r_col_base, %r_col_lane, 1;".into());
    for (dr, first) in [(0u32, 0u32), (8, 2)] {
        let lbl = format!("{lbl_prefix}_{dr}");
        body.extend([
            format!("add.u32 %r_row_cur, {row0_tok_reg}, {dr};"),
            format!("setp.lt.u32 %p_in_row, %r_row_cur, {seq_reg};"),
            format!("@!%p_in_row bra {lbl};"),
        ]);
        surface::emit_row_address(body, spec, side, "%rd_out", base_ptr_reg, ("%r_row_cur", seq_reg), heads, 4 * width);
        body.extend([
            "mul.wide.u32 %rd_off, %r_col_base, 4;".into(),
            "add.u64 %rd_out, %rd_out, %rd_off;".into(),
        ]);
        for g in (0..d_groups).take_while(|g| col0 + g * 8 < width) {
            let (even, odd) = (reg_at(g * 4 + first), reg_at(g * 4 + first + 1));
            emit_two_row_pair_store(body, col0 + g * 8, width, (&even, &odd), is_atomic, vec_atomic);
        }
        body.push(format!("{lbl}:"));
    }
}

/// Normalizes absent LSE (`-inf`, from a fully masked row or all-`-inf` additive bias) once at load to `+inf` so
/// `s - lse` yields `-inf` (`ex2 = 0`) rather than `(-inf) - (-inf) = NaN` (P0-1).
fn emit_normalize_lse(body: &mut Vec<String>, lse_reg: &str, pred: &str) {
    body.extend([
        format!("setp.eq.f32 {pred}, {lse_reg}, 0fFF800000;"),
        format!("@{pred} neg.f32 {lse_reg}, {lse_reg};"),
    ]);
}

/// Whether `spec` needs dynamic power-of-2 FP16 `dS` scaling (P0-2): guards against FP16 narrowing overflow
/// (`|dS| > 65504`) while `dQ`/`dK` remain finite, with zero instructions emitted on BF16/TF32 or deltas.
const fn uses_f16_ds_scale(spec: &AttentionCodegenSpec) -> bool {
    matches!(spec.dtype, MmaDType::F16) && !spec.surface.delta
}

/// Registers for dynamic monotonic power-of-2 FP16 `dS` scaling (`uses_f16_ds_scale`).
fn f16_ds_registers(spec: &AttentionCodegenSpec) -> Vec<PtxRegDecl> {
    if !uses_f16_ds_scale(spec) {
        return Vec::new();
    }
    vec![
        PtxRegDecl::named(PtxType::Pred, &["%p_ds_grow", "%p_ds_fin", "%p_ds_s"]),
        PtxRegDecl::named(PtxType::B32, &["%r_ds_bits", "%r_ds_k", "%r_ds_ik", "%r_ds_bal", "%r_ds_w", "%r_ds_at"]),
        PtxRegDecl::named(PtxType::B16, &["%h_ds_lo", "%h_ds_hi"]),
        PtxRegDecl::named(
            PtxType::F32,
            &["%f_ds_scale", "%f_ds_inv", "%f_ds_max", "%f_ds_tmp", "%f_ds_step", "%f_ds_inv_step"],
        ),
    ]
}

fn emit_f16_ds_init(body: &mut Vec<String>, spec: &AttentionCodegenSpec) {
    if uses_f16_ds_scale(spec) {
        body.extend([
            "mov.f32 %f_ds_scale, 0f3f800000;".into(),
            "mov.f32 %f_ds_inv, 0f3f800000;".into(),
        ]);
    }
}

/// Scales a contiguous register slice `prefix{start..start + count}` by `scale_reg` when `scale_reg != 1.0`.
fn emit_f16_ds_scale_slice(
    body: &mut Vec<String>,
    prefix: &str,
    start: u32,
    count: u32,
    scale_reg: &str,
    tag: &str,
) {
    emit_f16_ds_scale_regs(body, count, |i| format!("{prefix}{}", start + i), scale_reg, tag);
}

/// Scales a contiguous register bank `prefix{0..count}` by `scale_reg` when `scale_reg != 1.0`.
fn emit_f16_ds_scale_bank(
    body: &mut Vec<String>,
    prefix: &str,
    count: u32,
    scale_reg: &str,
    tag: &str,
) {
    emit_f16_ds_scale_slice(body, prefix, 0, count, scale_reg, tag);
}

/// Scales registers indexed by `reg_at(0..count)` by `scale_reg` when `scale_reg != 1.0`.
fn emit_f16_ds_scale_regs(
    body: &mut Vec<String>,
    count: u32,
    reg_at: impl Fn(u32) -> String,
    scale_reg: &str,
    tag: &str,
) {
    if count == 0 {
        return;
    }
    body.extend([
        format!("setp.ne.f32 %p_ds_s, {scale_reg}, 0f3f800000;"),
        format!("@!%p_ds_s bra L_DS_SC_{tag};"),
    ]);
    for i in 0..count {
        let r = reg_at(i);
        body.push(format!("mul.f32 {r}, {r}, {scale_reg};"));
    }
    body.push(format!("L_DS_SC_{tag}:"));
}

/// Reduces thread-local `%f_ds_max` across `warps` warps via 4-byte warp slots starting at `slots_base_reg`
/// and `emit_bar`, and if `%f_ds_max * %f_ds_inv > 32768.0` (finite), grows the monotonic exact power-of-2
/// `%f_ds_scale` / `%f_ds_inv` and runs `on_grow` to rescale accumulated FP32 gradients by `%f_ds_inv_step`.
#[allow(clippy::too_many_arguments)]
fn emit_f16_ds_reduce_and_grow(
    body: &mut Vec<String>,
    warp_local_reg: &str,
    warps: u32,
    slots_base_reg: &str,
    emit_bar: impl Fn(&mut Vec<String>, &str),
    tag: &str,
    on_grow: impl FnOnce(&mut Vec<String>),
) {
    for delta in [16u32, 8, 4, 2, 1] {
        body.extend([
            "mov.b32 %r_ds_bits, %f_ds_max;".into(),
            format!("shfl.sync.bfly.b32 %r_ds_bits, %r_ds_bits, {delta}, 31, 0xffffffff;"),
            "mov.b32 %f_ds_tmp, %r_ds_bits;".into(),
            "max.f32 %f_ds_max, %f_ds_max, %f_ds_tmp;".into(),
        ]);
    }
    body.extend([
        "mov.u32 %r_ds_bits, %laneid;".into(),
        "setp.eq.u32 %p_ds_s, %r_ds_bits, 0;".into(),
        format!("shl.b32 %r_ds_at, {warp_local_reg}, 2;"),
        format!("add.u32 %r_ds_at, %r_ds_at, {slots_base_reg};"),
        "@%p_ds_s st.shared.f32 [%r_ds_at], %f_ds_max;".into(),
    ]);
    emit_bar(body, &format!("DS_WR_{tag}"));
    for w in 0..warps {
        body.extend([
            format!("ld.shared.f32 %f_ds_tmp, [{slots_base_reg} + {}];", w * 4),
            "max.f32 %f_ds_max, %f_ds_max, %f_ds_tmp;".into(),
        ]);
    }
    emit_bar(body, &format!("DS_RD_{tag}"));
    body.extend([
        "mul.f32 %f_ds_tmp, %f_ds_max, %f_ds_inv;".into(),
        "setp.gt.f32 %p_ds_grow, %f_ds_tmp, 0f47000000;".into(),
        "setp.lt.f32 %p_ds_fin, %f_ds_tmp, 0f7F800000;".into(),
        "and.pred %p_ds_grow, %p_ds_grow, %p_ds_fin;".into(),
        "vote.sync.ballot.b32 %r_ds_bal, %p_ds_grow, 0xffffffff;".into(),
        "setp.ne.u32 %p_ds_grow, %r_ds_bal, 0;".into(),
        format!("@!%p_ds_grow bra L_DS_NO_GROW_{tag};"),
        "mov.b32 %r_ds_bits, %f_ds_tmp;".into(),
        "and.b32 %r_ds_bits, %r_ds_bits, 0x7F800000;".into(),
        "sub.u32 %r_ds_k, %r_ds_bits, 0x06800000;".into(),
        "sub.u32 %r_ds_ik, 0x7F000000, %r_ds_k;".into(),
        "mov.b32 %f_ds_step, %r_ds_k;".into(),
        "mov.b32 %f_ds_inv_step, %r_ds_ik;".into(),
        "mul.f32 %f_ds_scale, %f_ds_scale, %f_ds_step;".into(),
        "mul.f32 %f_ds_inv, %f_ds_inv, %f_ds_inv_step;".into(),
    ]);
    on_grow(body);
    body.push(format!("L_DS_NO_GROW_{tag}:"));
}

/// Rescales `cols` TMEM columns starting at `tmem_row_reg` in place by `%f_ds_inv_step` using dead `%f_p0..7`,
/// gated by CTA-uniform `acc_pred` (only when prior tiles have already accumulated into TMEM).
fn emit_tmem_rescale_f16_ds(body: &mut Vec<String>, tmem_row_reg: &str, cols: u32, acc_pred: &str, tag: &str) {
    body.push(format!("@!{acc_pred} bra L_DS_TMEM_SKIP_{tag};"));
    for chunk in 0..cols / 8 {
        if chunk > 0 {
            cute::emit_tcgen05_wait_st(body);
        }
        emit_tmem_ld_issue_at(body, tmem_row_reg, chunk * 8, 8, ("%f_p", 0));
        cute::emit_tcgen05_wait_ld(body);
        for c in 0..8 {
            body.push(format!("mul.f32 %f_p{c}, %f_p{c}, %f_ds_inv_step;"));
        }
        emit_tmem_st_at(body, tmem_row_reg, chunk * 8, 8, "%f_p");
    }
    cute::emit_tcgen05_wait_st(body);
    body.push(format!("L_DS_TMEM_SKIP_{tag}:"));
}

/// Loads the pointers of the keys' and values' gradients, which a kernel of the queries' gradient alone has none of.
fn emit_gradient_bases(body: &mut Vec<String>, spec: &AttentionCodegenSpec) {
    if !spec.makes_key_grads() {
        return;
    }
    body.extend([
        "ld.param.u64 %rd_dk_base, [ptr_dk];".into(),
        "cvta.to.global.u64 %rd_dk_base, %rd_dk_base;".into(),
        "ld.param.u64 %rd_dv_base, [ptr_dv];".into(),
        "cvta.to.global.u64 %rd_dv_base, %rd_dv_base;".into(),
    ]);
}

/// The cap times `log2(e)` in `%f_cap`, which each score divides by as its forward's did (`emit_softcap_z`).
fn emit_softcap_constants(body: &mut Vec<String>, spec: &AttentionCodegenSpec) {
    if !spec.softcap {
        return;
    }
    body.extend(["ld.param.f32 %f_cap, [softcap_val];".into(), "mul.f32 %f_cap, %f_cap, 0f3FB8AA3B;".into()]);
}

/// Loads the CTA's tile of keys (`head_cols` wide) and optionally values (`value_cols` wide) by TMA from warp 0's
/// elected lane, completing `bar`: the columns past a narrower head the tensor fills with zeros.
/// When `smem_offs` is `Some((k_off, v_off))`, materializes `%r_k_addr`/`%r_v_addr` inside the elected
/// branch so neither stays live in SM100 uniform registers past the prologue.
#[allow(clippy::too_many_arguments)]
fn emit_key_tiles(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    (k_swz, v_swz): (SwizzleMode, SwizzleMode),
    smem_offs: Option<(u32, u32)>,
    bar: &str,
    tx_bytes: u32,
    load_v: bool,
    tag: &str,
) {
    type KeyTileSpec<'a> = (&'a str, &'a str, &'a str, u32, SwizzleMode, Option<u32>);
    let tiles: &[KeyTileSpec<'_>] = if load_v {
        &[
            ("%r_k_addr", "%rd_tmap_k", "tmap_k", spec.head_cols(), k_swz, smem_offs.map(|(k, _)| k)),
            ("%r_v_addr", "%rd_tmap_v", "tmap_v", spec.value_cols(), v_swz, smem_offs.map(|(_, v)| v)),
        ]
    } else {
        &[("%r_k_addr", "%rd_tmap_k", "tmap_k", spec.head_cols(), k_swz, smem_offs.map(|(k, _)| k))]
    };
    emit_elected_tma_issue(body, "%p_done", tag, false, |body| {
        body.push(format!("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [{bar}], {tx_bytes};"));
        for &(slot, map, sym, width, swizzle, off) in tiles {
            if let Some(off) = off {
                body.push(format!("add.u32 {slot}, %r_smem32, {off};"));
            }
            emit_tma_desc(body, map, sym);
            emit_tma_tile_atoms(
                body,
                spec.dtype,
                swizzle,
                width,
                spec.block_kv,
                slot,
                map,
                surface::tile_rows(spec, "%r_kv_base", "%r_bid_kv", "%r_kv_head"),
                bar,
            );
        }
    });
}

/// Loads the tiles a backward's walk of the keys holds (`AttentionCodegenSpec::walks_keys`) by TMA from warp 0's
/// elected lane, completing `bar`: its query tile (`%r_q_addr`) and their output gradient (`%r_do_addr`, of its own
/// words, `grad_tile`), from token `%r_q` of head `%r_bid_bh`.
fn emit_held_query_tiles(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    smem_offs: Option<(u32, u32)>,
    bar: &str,
) {
    let grad = grad_tile(spec).0;
    let tiles = [
        ("%r_q_addr", "%rd_tmap_q", "tmap_q", spec.dtype, spec.head_cols(), smem_offs.map(|(q, _)| q)),
        ("%r_do_addr", "%rd_tmap_do", "tmap_do", grad, spec.value_cols(), smem_offs.map(|(_, d)| d)),
    ];
    let bytes: u32 = tiles.iter().map(|&(_, _, _, dtype, width, _)| dtype.checked_tile_bytes(spec.block_q * width).unwrap_or(0)).sum();
    emit_elected_tma_issue(body, "%p_done", "L_HELD_ISSUED", false, |body| {
        body.push(format!("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [{bar}], {bytes};"));
        for (slot, map, sym, dtype, width, off) in tiles {
            if let Some(off) = off {
                body.push(format!("add.u32 {slot}, %r_smem32, {off};"));
            }
            emit_tma_desc(body, map, sym);
            emit_bwd_tma_load(body, spec, true, dtype, width, spec.block_q, slot, map, ("%r_q", "%r_bid_bh", "%r_q_head"), bar);
        }
    });
}

/// The bytes a row of a walk of the keys' fp32 tile of `dQ` takes in shared memory (`emit_query_grads_out`): its
/// `head_cols` words and 8 more, so that the eight rows a warp writes at once fall on every bank once a pair of columns.
pub(super) const fn query_grads_pitch(head_cols: u32) -> u32 {
    4 * head_cols + 32
}

/// Writes a walk of the keys' `dQ` (`AttentionCodegenSpec::walks_keys`) once the walk is through, which no other CTA
/// adds into: the rows' sums of a separable bias's gradient first (through `scratch`, `emit_two_row_bias_rows`), then each
/// thread's part of `dQ` into an fp32 tile at `stage_off` (over the tiles the walk held and its ring, which it is done
/// with; `query_grads_pitch` bytes a row), then the tile's rows four columns a thread, turned back by the queries'
/// rotations where the call pulls them back (`AttentionSurface::rope_pullback`), and stored 16 bytes at a time into
/// `ptr_dq`, consecutive threads along a row.
fn part_widths(parts: &[(u32, u32)]) -> Vec<u32> {
    let mut ws: Vec<u32> = parts.iter().filter_map(|&(_, len)| (len > 0).then_some(len)).collect();
    ws.sort_unstable();
    ws.dedup();
    ws
}

fn part_bank_prefix(base: &str, parts: &[(u32, u32)], len: u32, split_by_width: bool) -> String {
    if split_by_width && part_widths(parts).len() > 1 {
        format!("{base}{len}_")
    } else {
        base.into()
    }
}

fn emit_query_grads_out(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    grid: WarpGrid,
    d_parts: &ColumnParts,
    (scratch, stage_off): (&str, u32),
    threads: u32,
) {
    emit_query_grads_out_bar(body, spec, grid, d_parts, (scratch, stage_off), threads, "bar.sync 0;", false, None);
}

#[allow(clippy::too_many_arguments)]
fn emit_query_grads_out_bar(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    grid: WarpGrid,
    d_parts: &ColumnParts,
    (scratch, stage_off): (&str, u32),
    threads: u32,
    bar: &str,
    split_by_width: bool,
    dk_overlap_off: Option<u32>,
) {
    body.push(bar.into());
    // A row's four lanes share a group, which its first leads (as a walk of the queries' steps set it).
    if surface::bias_sums_rows(spec) {
        body.push("setp.eq.u32 %p_lead_row, %r_col_lane, 0;".into());
    }
    emit_two_row_bias_rows_bar(body, spec, grid, scratch, "QG", bar);
    let pitch = query_grads_pitch(spec.head_cols());
    body.extend([
        bar.into(),
        format!("add.u32 %r_go_stage, %r_smem32, {stage_off};"),
        "shl.b32 %r_go_t, %r_col_lane, 3;".into(),
        format!("mad.lo.u32 %r_go_row0, %r_local_q, {pitch}, %r_go_stage;"),
        "add.u32 %r_go_row0, %r_go_row0, %r_go_t;".into(),
        format!("add.u32 %r_go_row1, %r_go_row0, {};", 8 * pitch),
    ]);
    grid.emit_parts(body, d_parts, "QG_ST", |body, first, len| {
        let (bank, reg_off) = match dk_overlap_off {
            Some(off) => ("%f_dq".to_string(), if first > 0 { off } else { 0 }),
            None => (part_bank_prefix("%f_dq", d_parts, len, split_by_width), 0),
        };
        for g in 0..len / 8 {
            let at = 4 * (first + 8 * g);
            let r0 = reg_off + 4 * g;
            body.extend([
                format!("st.shared.v2.f32 [%r_go_row0 + {at}], {{{bank}{r0}, {bank}{}}};", r0 + 1),
                format!("st.shared.v2.f32 [%r_go_row1 + {at}], {{{bank}{}, {bank}{}}};", r0 + 2, r0 + 3),
            ]);
        }
    });
    emit_staged_grads_bar(
        body,
        spec,
        Side::Query,
        ("%rd_dq_base", "%r_q", "%r_bid_bh", "%r_q_head"),
        spec.block_q,
        threads,
        bar,
    );
}

fn emit_staged_query_grads(body: &mut Vec<String>, spec: &AttentionCodegenSpec, threads: u32) {
    emit_staged_grads_bar(
        body,
        spec,
        Side::Query,
        ("%rd_dq_base", "%r_q", "%r_bid_bh", "%r_q_head"),
        spec.block_q,
        threads,
        "bar.sync 0;",
    );
}

/// Stages Table-139 `[rows, head_cols]` `dK` registers (`%f_dk`) into free epilogue SMEM at `stage_off`, then
/// rotates and writes `dK` once in coalesced 16-byte `st.global.v4.f32` transactions (zero HBM reload, zero
/// `%f_dk` live registers during RoPE pullback, works even when `rotary_dim` spans `col_split` warpgroups).
#[allow(clippy::too_many_arguments)]
fn emit_staged_key_grads_out_bar(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    grid: WarpGrid,
    d_parts: &ColumnParts,
    stage_off: u32,
    threads: u32,
    bar: &str,
    dk_overlap_off: Option<u32>,
) {
    let pitch = query_grads_pitch(spec.head_cols());
    body.extend([
        bar.into(),
        format!("add.u32 %r_go_stage, %r_smem32, {stage_off};"),
        "shl.b32 %r_go_t, %r_col_lane, 3;".into(),
        format!("mad.lo.u32 %r_go_row0, %r_local_q, {pitch}, %r_go_stage;"),
        "add.u32 %r_go_row0, %r_go_row0, %r_go_t;".into(),
        format!("add.u32 %r_go_row1, %r_go_row0, {};", 8 * pitch),
    ]);
    grid.emit_parts(body, d_parts, "KG_ST", |body, first, len| {
        let (bank, reg_off) = match dk_overlap_off {
            Some(off) => ("%f_dk".to_string(), if first > 0 { off } else { 0 }),
            None => (part_bank_prefix("%f_dk", d_parts, len, true), 0),
        };
        for g in 0..len / 8 {
            let at = 4 * (first + 8 * g);
            let r0 = reg_off + 4 * g;
            body.extend([
                format!("st.shared.v2.f32 [%r_go_row0 + {at}], {{{bank}{r0}, {bank}{}}};", r0 + 1),
                format!("st.shared.v2.f32 [%r_go_row1 + {at}], {{{bank}{}, {bank}{}}};", r0 + 2, r0 + 3),
            ]);
        }
    });
    body.extend([
        "ld.param.u64 %rd_dk_base, [ptr_dk];".into(),
        "cvta.to.global.u64 %rd_dk_base, %rd_dk_base;".into(),
    ]);
    emit_staged_grads_bar(
        body,
        spec,
        Side::Key,
        ("%rd_dk_base", "%r_kv_base", "%r_bid_kv", "%r_kv_head"),
        spec.block_kv,
        threads,
        bar,
    );
}

#[allow(clippy::too_many_arguments)]
fn emit_staged_grads_bar(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    side: Side,
    (base_ptr, tok_base, bh, head): (&str, &str, &str, &str),
    rows: u32,
    threads: u32,
    bar: &str,
) {
    let pitch = query_grads_pitch(spec.head_cols());
    body.push(bar.into());
    // A row's chunks of four columns: those before the rotated columns, the rotated ones (each chunk of the first half
    // with its partner in the second where pairs lie half the rotation apart, else two whole pairs), and those after.
    let d = spec.head_dim;
    let (seq, cos_param, sin_param, rope) = match side {
        Side::Query => (
            "%r_seq_q",
            "ptr_query_cos",
            "ptr_query_sin",
            spec.surface.rope_pullback.filter(|back| back.query).map(|back| back.rope),
        ),
        Side::Key => (
            "%r_seq_kv",
            "ptr_key_cos",
            "ptr_key_sin",
            spec.surface.rope_pullback.filter(|back| back.key).map(|back| back.rope),
        ),
    };
    let (start, rotary, interleaved) = rope.map_or((0, 0, false), |rope| (if rope.trailing { d - rope.rotary_dim } else { 0 }, rope.rotary_dim, rope.interleaved));
    let (lead_lo, lead_n) = (start / 4, if interleaved { rotary / 4 } else { rotary / 8 });
    let per_row = (d - rotary) / 4 + lead_n;
    let total = rows * per_row;
    if rope.is_some() {
        body.extend([
            format!("ld.param.u64 %rd_go_cos, [{cos_param}];"),
            "cvta.to.global.u64 %rd_go_cos, %rd_go_cos;".into(),
            format!("ld.param.u64 %rd_go_sin, [{sin_param}];"),
            "cvta.to.global.u64 %rd_go_sin, %rd_go_sin;".into(),
        ]);
    }
    body.extend([
        "mov.u32 %r_go_i, %r_tid;".into(),
        "L_QG_ITEM:".into(),
        format!("setp.ge.u32 %p_go, %r_go_i, {total};"),
        "@%p_go bra L_QG_DONE;".into(),
    ]);
    surface::emit_div_rem_const(body, ("%r_go_row", "%r_go_j"), "%r_go_i", per_row);
    let eff_head = if side == Side::Query && spec.packed_heads > 1 {
        surface::emit_div_rem_const(body, ("%r_go_tok", "%r_go_t"), "%r_go_row", spec.packed_heads);
        body.extend([
            format!("add.u32 %r_go_tok, {tok_base}, %r_go_tok;"),
            format!("add.u32 %r_go_t, {head}, %r_go_t;"),
        ]);
        "%r_go_t"
    } else {
        body.push(format!("add.u32 %r_go_tok, {tok_base}, %r_go_row;"));
        head
    };
    body.extend([
        format!("setp.ge.u32 %p_go, %r_go_tok, {seq};"),
        "@%p_go bra L_QG_NEXT;".into(),
        format!("mad.lo.u32 %r_go_srow, %r_go_row, {pitch}, %r_go_stage;"),
    ]);
    surface::emit_row_address(body, spec, side, "%rd_go_row", base_ptr, ("%r_go_tok", seq), (bh, eff_head), 4 * d);
    if let Some(rope) = rope {
        let half = rotary / 2;
        body.extend([
            format!("setp.lt.u32 %p_go, %r_go_j, {lead_lo};"),
            "@%p_go bra L_QG_PLAIN_LO;".into(),
            format!("setp.lt.u32 %p_go, %r_go_j, {};", lead_lo + lead_n),
            "@!%p_go bra L_QG_PLAIN_HI;".into(),
            // The chunk's first pair, and its token's row of the tables (of its batch row where they have rows).
            format!("sub.u32 %r_go_c, %r_go_j, {lead_lo};"),
        ]);
        surface::emit_rope_row_byte_offset(body, spec, rope, side, ("%r_go_tok", bh), ("%rd_go_cs", "%rd_go_ptr", "%r_go_t"));
        let (a, b, c, sn) = (
            "{%f_go_a0, %f_go_a1, %f_go_a2, %f_go_a3}",
            "{%f_go_b0, %f_go_b1, %f_go_b2, %f_go_b3}",
            "{%f_go_c0, %f_go_c1, %f_go_c2, %f_go_c3}",
            "{%f_go_s0, %f_go_s1, %f_go_s2, %f_go_s3}",
        );
        // `(a_k, b_k)` of the chunk's pairs and their angles.
        let pairs: Vec<(String, String, String, String)> = if interleaved {
            // Four columns are two pairs side by side, from pair `2c` on.
            body.extend([
                "shl.b32 %r_go_c, %r_go_c, 1;".into(),
                "mul.wide.u32 %rd_go_ptr, %r_go_c, 4;".into(),
                "add.u64 %rd_go_cs, %rd_go_cs, %rd_go_ptr;".into(),
                "add.u64 %rd_go_ptr, %rd_go_cs, %rd_go_cos;".into(),
                "ld.global.v2.f32 {%f_go_c0, %f_go_c1}, [%rd_go_ptr];".into(),
                "add.u64 %rd_go_ptr, %rd_go_cs, %rd_go_sin;".into(),
                "ld.global.v2.f32 {%f_go_s0, %f_go_s1}, [%rd_go_ptr];".into(),
                // The chunk's columns: `start + 2c` on.
                format!("mad.lo.u32 %r_go_c, %r_go_c, 8, {};", 4 * start),
                "add.u32 %r_go_t, %r_go_srow, %r_go_c;".into(),
                format!("ld.shared.v4.f32 {a}, [%r_go_t];"),
            ]);
            vec![
                ("%f_go_a0".into(), "%f_go_a1".into(), "%f_go_c0".into(), "%f_go_s0".into()),
                ("%f_go_a2".into(), "%f_go_a3".into(), "%f_go_c1".into(), "%f_go_s1".into()),
            ]
        } else {
            // Four pairs from pair `4c` on: columns `start + 4c` and `half` past them.
            body.extend([
                "shl.b32 %r_go_c, %r_go_c, 2;".into(),
                "mul.wide.u32 %rd_go_ptr, %r_go_c, 4;".into(),
                "add.u64 %rd_go_cs, %rd_go_cs, %rd_go_ptr;".into(),
                "add.u64 %rd_go_ptr, %rd_go_cs, %rd_go_cos;".into(),
                format!("ld.global.v4.f32 {c}, [%rd_go_ptr];"),
                "add.u64 %rd_go_ptr, %rd_go_cs, %rd_go_sin;".into(),
                format!("ld.global.v4.f32 {sn}, [%rd_go_ptr];"),
                format!("mad.lo.u32 %r_go_c, %r_go_c, 4, {};", 4 * start),
                "add.u32 %r_go_t, %r_go_srow, %r_go_c;".into(),
                format!("ld.shared.v4.f32 {a}, [%r_go_t];"),
                format!("ld.shared.v4.f32 {b}, [%r_go_t + {}];", 4 * half),
            ]);
            (0..4).map(|k| (format!("%f_go_a{k}"), format!("%f_go_b{k}"), format!("%f_go_c{k}"), format!("%f_go_s{k}"))).collect()
        };
        // `(c a + s b, c b - s a)`, back into the places of `a` and `b`.
        for (pa, pb, pc, ps) in &pairs {
            body.extend([
                format!("mul.f32 %f_go_x, {pb}, {ps};"),
                format!("fma.rn.f32 %f_go_x, {pa}, {pc}, %f_go_x;"),
                format!("mul.f32 %f_go_y, {pa}, {ps};"),
                "neg.f32 %f_go_y, %f_go_y;".into(),
                format!("fma.rn.f32 {pb}, {pb}, {pc}, %f_go_y;"),
                format!("mov.f32 {pa}, %f_go_x;"),
            ]);
        }
        let store_v4 = if side == Side::Key && spec.bwd_gqa_splits() > 1 {
            "red.global.add.v4.f32"
        } else {
            "st.global.v4.f32"
        };
        body.extend(["cvt.u64.u32 %rd_go_ptr, %r_go_c;".into(), "add.u64 %rd_go_ptr, %rd_go_ptr, %rd_go_row;".into()]);
        body.push(format!("{store_v4} [%rd_go_ptr], {a};"));
        if !interleaved {
            body.push(format!("{store_v4} [%rd_go_ptr + {}], {b};", 4 * half));
        }
        body.extend([
            "bra L_QG_NEXT;".into(),
            "L_QG_PLAIN_HI:".into(),
            format!("sub.u32 %r_go_c, %r_go_j, {};", lead_lo + lead_n),
            format!("mad.lo.u32 %r_go_c, %r_go_c, 16, {};", 4 * (start + rotary)),
            "bra L_QG_PLAIN;".into(),
            "L_QG_PLAIN_LO:".into(),
        ]);
    }
    let store_v4 = if side == Side::Key && spec.bwd_gqa_splits() > 1 {
        "red.global.add.v4.f32"
    } else {
        "st.global.v4.f32"
    };
    body.extend([
        "shl.b32 %r_go_c, %r_go_j, 4;".into(),
        "L_QG_PLAIN:".into(),
        "add.u32 %r_go_t, %r_go_srow, %r_go_c;".into(),
        "ld.shared.v4.f32 {%f_go_a0, %f_go_a1, %f_go_a2, %f_go_a3}, [%r_go_t];".into(),
        "cvt.u64.u32 %rd_go_ptr, %r_go_c;".into(),
        "add.u64 %rd_go_ptr, %rd_go_ptr, %rd_go_row;".into(),
        format!("{store_v4} [%rd_go_ptr], {{%f_go_a0, %f_go_a1, %f_go_a2, %f_go_a3}};"),
        "L_QG_NEXT:".into(),
        format!("add.u32 %r_go_i, %r_go_i, {threads};"),
        "bra L_QG_ITEM;".into(),
        "L_QG_DONE:".into(),
    ]);
}

/// Registers used by `emit_staged_grads_bar` (`%r_go_*`, `%rd_go_*`, `%f_go_*`, `%p_go`).
fn staged_grad_registers() -> Vec<PtxRegDecl> {
    vec![
        PtxRegDecl::named(
            PtxType::U32,
            &["%r_go_stage", "%r_go_row0", "%r_go_row1", "%r_go_i", "%r_go_row", "%r_go_j", "%r_go_tok", "%r_go_srow", "%r_go_c", "%r_go_t"],
        ),
        PtxRegDecl::named(PtxType::U64, &["%rd_go_row", "%rd_go_ptr", "%rd_go_cs", "%rd_go_cos", "%rd_go_sin"]),
        PtxRegDecl::named(PtxType::F32, &["%f_go_x", "%f_go_y"]),
        PtxRegDecl::bank(PtxType::F32, "%f_go_a", 4),
        PtxRegDecl::bank(PtxType::F32, "%f_go_b", 4),
        PtxRegDecl::bank(PtxType::F32, "%f_go_c", 4),
        PtxRegDecl::bank(PtxType::F32, "%f_go_s", 4),
        PtxRegDecl::named(PtxType::Pred, &["%p_go"]),
    ]
}

/// The registers of a walk of the keys: its bounds (`super::emit_kv_loop_bounds`) and its writes of `dQ`
/// (`emit_query_grads_out`); none of a walk of the queries.
fn key_walk_registers(spec: &AttentionCodegenSpec) -> Vec<PtxRegDecl> {
    if !spec.walks_keys() {
        return Vec::new();
    }
    let mut regs = vec![PtxRegDecl::named(PtxType::U32, &["%r_kv", "%r_kv_end", "%r_q_last", "%r_q_row_base"])];
    regs.extend(staged_grad_registers());
    regs
}

/// Stores the stationary gradients of the keys and values, unless the backward is of the queries alone: each column
/// group of `grid` its parts of their columns (`dk`, `dv`).
fn emit_two_row_gradient_writes_on(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    grid: WarpGrid,
    wcol: &str,
    (dk, dv): (&ColumnParts, &ColumnParts),
    tag: &str,
) {
    emit_two_row_gradient_writes_bar_on(body, spec, grid, wcol, (dk, dv), tag, "bar.sync 0;", false, (None, None));
}

/// Whether a Table-139 column part list can apply inverse RoPE purely in registers before global store/reduce:
/// interleaved RoPE pairs `(2p, 2p+1)` live in the same lane; half-split RoPE fits when `[start, end)` lies inside
/// one column part with `start % 8 == 0` and either `half % 8 == 0` (same lane) or `half == 4` (warp quad shuffle).
fn rope_fits_in_regs(spec: &AttentionCodegenSpec, rope: surface::Rope, parts: &ColumnParts) -> bool {
    if rope.interleaved {
        return true;
    }
    let half = rope.rotary_dim / 2;
    let start = if rope.trailing { spec.head_dim - rope.rotary_dim } else { 0 };
    let end = start + rope.rotary_dim;
    start.is_multiple_of(8)
        && (half.is_multiple_of(8) || half == 4)
        && parts.iter().any(|&(first, len)| start >= first && end <= first + len)
}

/// Emits fused in-register inverse RoPE + `st.global.v2.f32` / `red.global.add.v2.f32` of `dK` or `dQ` for
/// column slice `[first, first + len)`. Stores non-rotary columns first (immediately freeing their registers)
/// and rotates each rotary group/pair before its global write, supporting interleaved, `half % 8 == 0`, and
/// `half == 4` (via warp-uniform `shfl.sync.bfly.b32` across the 4-lane row quad).
#[allow(clippy::too_many_arguments)]
fn emit_two_row_fused_rope_write(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    side: Side,
    rope: surface::Rope,
    (first, len): (u32, u32),
    base_ptr: &str,
    (bh_reg, head_reg): (&str, &str),
    (seq_reg, row0_reg): (&str, &str),
    reg_at: impl Fn(u32) -> String,
    is_atomic: bool,
    tag: &str,
) {
    let width = spec.head_dim;
    let d_groups = len / 8;
    let start = if rope.trailing { width - rope.rotary_dim } else { 0 };
    let end = start + rope.rotary_dim;
    let half = rope.rotary_dim / 2;
    let overlaps = first < end && first + len > start;
    let (cos_param, sin_param) = match side {
        Side::Query => ("ptr_query_cos", "ptr_query_sin"),
        Side::Key => ("ptr_key_cos", "ptr_key_sin"),
    };
    let vec_atomic = is_atomic && target_reduces_vectors(spec.target_sm);
    body.push("shl.b32 %r_col_base, %r_col_lane, 1;".into());
    let emit_store_group = |body: &mut Vec<String>, g: u32, row_off: u32| {
        let r0 = reg_at(g * 4 + row_off);
        let r1 = reg_at(g * 4 + row_off + 1);
        emit_two_row_pair_store(body, first + g * 8, width, (&r0, &r1), is_atomic, vec_atomic);
    };
    for (dr, row_off) in [(0u32, 0u32), (8, 2)] {
        let lbl = format!("{tag}_{dr}");
        // For `half == 4` split-half RoPE, execute the warp-uniform `shfl.sync.bfly.b32` BEFORE any
        // row-validity branch so all 32 lanes converge even on partial tail tiles (`seq % 16 != 0`).
        let half4_g = if overlaps && !rope.interleaved && half == 4 {
            let g = (start - first) / 8;
            let r0 = reg_at(4 * g + row_off);
            let r1 = reg_at(4 * g + row_off + 1);
            body.extend([
                format!("mov.b32 %b_rt_sh, {r0};"),
                "shfl.sync.bfly.b32 %b_rt_sh, %b_rt_sh, 2, 31, 0xffffffff;".into(),
                "mov.b32 %f_rt_a0, %b_rt_sh;".into(),
                format!("mov.b32 %b_rt_sh, {r1};"),
                "shfl.sync.bfly.b32 %b_rt_sh, %b_rt_sh, 2, 31, 0xffffffff;".into(),
                "mov.b32 %f_rt_a1, %b_rt_sh;".into(),
            ]);
            Some(g)
        } else {
            None
        };
        body.extend([
            format!("add.u32 %r_row_cur, {row0_reg}, {dr};"),
            format!("setp.lt.u32 %p_in_row, %r_row_cur, {seq_reg};"),
            format!("@!%p_in_row bra {lbl};"),
        ]);
        if side == Side::Key {
            body.extend([
                format!("ld.param.u64 {base_ptr}, [ptr_dk];"),
                format!("cvta.to.global.u64 {base_ptr}, {base_ptr};"),
            ]);
        }
        surface::emit_row_address(
            body,
            spec,
            side,
            "%rd_out",
            base_ptr,
            ("%r_row_cur", seq_reg),
            (bh_reg, head_reg),
            4 * width,
        );
        body.extend([
            "mul.wide.u32 %rd_off, %r_col_base, 4;".into(),
            "add.u64 %rd_out, %rd_out, %rd_off;".into(),
        ]);
        // 1. Store every non-rotary group first so its registers are freed before loading cos/sin.
        for g in (0..d_groups).take_while(|g| first + g * 8 < width) {
            let col0 = first + g * 8;
            if col0 < start || col0 >= end {
                emit_store_group(body, g, row_off);
            }
        }
        // 2. Hoist row + lane cos/sin pointers ONCE per row, then rotate and write each rotary group/pair.
        if overlaps {
            surface::emit_rope_row_byte_offset(body, spec, rope, side, ("%r_row_cur", bh_reg), ("%rd_rt_row", "%rd_rt_ptr", "%r_rt_b"));
            if rope.interleaved {
                body.push("shl.b32 %r_rt_a, %r_col_lane, 2;".into());
            } else if half4_g.is_some() {
                body.extend([
                    "and.b32 %r_rt_a, %r_col_lane, 1;".into(),
                    "shl.b32 %r_rt_a, %r_rt_a, 3;".into(),
                ]);
            } else {
                body.push("shl.b32 %r_rt_a, %r_col_lane, 3;".into());
            }
            body.extend([
                "cvt.u64.u32 %rd_rt_ptr, %r_rt_a;".into(),
                "add.u64 %rd_rt_row, %rd_rt_row, %rd_rt_ptr;".into(),
                format!("ld.param.u64 %rd_rt_cos, [{cos_param}];"),
                "cvta.to.global.u64 %rd_rt_cos, %rd_rt_cos;".into(),
                "add.u64 %rd_rt_cos, %rd_rt_cos, %rd_rt_row;".into(),
                format!("ld.param.u64 %rd_rt_cs, [{sin_param}];"),
                "cvta.to.global.u64 %rd_rt_cs, %rd_rt_cs;".into(),
                "add.u64 %rd_rt_cs, %rd_rt_cs, %rd_rt_row;".into(),
            ]);
            let rt_addr = |base: &str, p_byte: u32| {
                if p_byte == 0 { format!("[{base}]") } else { format!("[{base} + {p_byte}]") }
            };
            if rope.interleaved {
                for g in (0..d_groups).take_while(|g| first + g * 8 < width) {
                    let col0 = first + g * 8;
                    if col0 >= start && col0 < end {
                        let p_byte = 4 * ((col0 - start) / 2);
                        body.extend([
                            format!("ld.global.f32 %f_rt_c0, {};", rt_addr("%rd_rt_cos", p_byte)),
                            format!("ld.global.f32 %f_rt_s0, {};", rt_addr("%rd_rt_cs", p_byte)),
                        ]);
                        let r0 = reg_at(4 * g + row_off);
                        let r1 = reg_at(4 * g + row_off + 1);
                        emit_rope_inv_pair(body, (&r0, &r1), ("%f_rt_c0", "%f_rt_s0"));
                        emit_store_group(body, g, row_off);
                    }
                }
            } else if let Some(g) = half4_g {
                // `col_lane < 2` holds first half `a`, `col_lane >= 2` holds second half `b`;
                // `%f_rt_a0..1` holds the partner from `col_lane ^ 2`.
                let r0 = reg_at(4 * g + row_off);
                let r1 = reg_at(4 * g + row_off + 1);
                body.extend([
                    "ld.global.v2.f32 {%f_rt_c0, %f_rt_c1}, [%rd_rt_cos];".into(),
                    "ld.global.v2.f32 {%f_rt_s0, %f_rt_s1}, [%rd_rt_cs];".into(),
                    "setp.lt.u32 %p_rt, %r_col_lane, 2;".into(),
                    "@!%p_rt neg.f32 %f_rt_s0, %f_rt_s0;".into(),
                    "@!%p_rt neg.f32 %f_rt_s1, %f_rt_s1;".into(),
                    "mul.f32 %f_rt_x, %f_rt_a0, %f_rt_s0;".into(),
                    format!("fma.rn.f32 {r0}, {r0}, %f_rt_c0, %f_rt_x;"),
                    "mul.f32 %f_rt_y, %f_rt_a1, %f_rt_s1;".into(),
                    format!("fma.rn.f32 {r1}, {r1}, %f_rt_c1, %f_rt_y;"),
                ]);
                emit_store_group(body, g, row_off);
            } else {
                let gp_delta = half / 8;
                for g in (0..d_groups).take_while(|g| first + g * 8 < width) {
                    let col0 = first + g * 8;
                    if col0 >= start && col0 < start + half {
                        let gp = g + gp_delta;
                        let p_byte = 4 * (col0 - start);
                        body.extend([
                            format!("ld.global.v2.f32 {{%f_rt_c0, %f_rt_c1}}, {};", rt_addr("%rd_rt_cos", p_byte)),
                            format!("ld.global.v2.f32 {{%f_rt_s0, %f_rt_s1}}, {};", rt_addr("%rd_rt_cs", p_byte)),
                        ]);
                        for lane_el in 0..2u32 {
                            let ra = reg_at(4 * g + row_off + lane_el);
                            let rb = reg_at(4 * gp + row_off + lane_el);
                            emit_rope_inv_pair(
                                body,
                                (&ra, &rb),
                                (&format!("%f_rt_c{lane_el}"), &format!("%f_rt_s{lane_el}")),
                            );
                        }
                        emit_store_group(body, g, row_off);
                        emit_store_group(body, gp, row_off);
                    }
                }
            }
        }
        body.push(format!("{lbl}:"));
    }
}

/// Applies inverse query RoPE in place on Hopper's swizzled FP32 `dQ` SMEM staging buffer (`dq_stage_base`,
/// `[block_q, head_cols]` in `dq_swizzle` TMA atom layout) across all `consumer_threads` before TMA `ReduceAdd`.
/// Uses only `%r_rt_*`/`%rd_rt_*`/`%f_rt_*`/`%p_rt` registers so `%f_dk`/`%f_dv` suffer zero extra pressure.
#[allow(clippy::too_many_arguments)]
fn emit_smem_swizzled_dq_rope_in_place(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    rope: surface::Rope,
    dq_stage_base: &str,
    dq_swizzle: SwizzleMode,
    head_cols: u32,
    consumer_threads: u32,
    consumer_bar: &str,
    tag: &str,
) {
    let d = spec.head_dim;
    let start = if rope.trailing { d - rope.rotary_dim } else { 0 };
    let half = rope.rotary_dim / 2;
    let per_row = if rope.interleaved { rope.rotary_dim / 4 } else { half / 4 };
    let total = spec.block_q * per_row;
    let span = tma_atom_bytes(MmaDType::Tf32, dq_swizzle, head_cols);
    let xor_mask = dq_swizzle.tma_xor_mask();
    let atom_stride = spec.block_q * span;
    let emit_col_addr = |body: &mut Vec<String>, byte_col_reg: &str, dst: &str| {
        surface::emit_div_rem_const(body, ("%r_rt_bc", dst), byte_col_reg, span);
        if xor_mask != 0 {
            body.push(format!("xor.b32 {dst}, {dst}, %r_rt_swz;"));
        }
        body.extend([
            format!("add.u32 {dst}, {dst}, %r_rt_a;"),
            format!("mad.lo.u32 {dst}, %r_rt_bc, {atom_stride}, {dst};"),
        ]);
    };
    body.extend([
        consumer_bar.into(),
        "ld.param.u64 %rd_rt_cos, [ptr_query_cos];".into(),
        "cvta.to.global.u64 %rd_rt_cos, %rd_rt_cos;".into(),
        "ld.param.u64 %rd_rt_cs, [ptr_query_sin];".into(),
        "cvta.to.global.u64 %rd_rt_cs, %rd_rt_cs;".into(),
        "mov.u32 %r_rt_p, %r_tid;".into(),
        format!("L_DQ_RT_LOOP_{tag}:"),
        format!("setp.ge.u32 %p_rt, %r_rt_p, {total};"),
        format!("@%p_rt bra L_DQ_RT_DONE_{tag};"),
    ]);
    surface::emit_div_rem_const(body, ("%r_rt_r", "%r_rt_j"), "%r_rt_p", per_row);
    body.extend([
        "add.u32 %r_rt_tok, %r_q, %r_rt_r;".into(),
        "setp.ge.u32 %p_rt, %r_rt_tok, %r_seq_q;".into(),
        format!("@%p_rt bra L_DQ_RT_NEXT_{tag};"),
    ]);
    surface::emit_rope_row_byte_offset(body, spec, rope, Side::Query, ("%r_rt_tok", "%r_bid_bh"), ("%rd_rt_row", "%rd_rt_ptr", "%r_rt_b"));
    body.push(format!("mul.lo.u32 %r_rt_a, %r_rt_r, {span};"));
    if xor_mask != 0 {
        body.extend([
            "shr.u32 %r_rt_swz, %r_rt_a, 3;".into(),
            format!("and.b32 %r_rt_swz, %r_rt_swz, {xor_mask};"),
        ]);
    }
    body.push(format!("add.u32 %r_rt_a, %r_rt_a, {dq_stage_base};"));
    if rope.interleaved {
        body.extend([
            "mul.wide.u32 %rd_rt_ptr, %r_rt_j, 8;".into(),
            "add.u64 %rd_rt_ptr, %rd_rt_row, %rd_rt_ptr;".into(),
            "add.u64 %rd_rt_a, %rd_rt_cos, %rd_rt_ptr;".into(),
            "ld.global.v2.f32 {%f_rt_c0, %f_rt_c1}, [%rd_rt_a];".into(),
            "add.u64 %rd_rt_a, %rd_rt_cs, %rd_rt_ptr;".into(),
            "ld.global.v2.f32 {%f_rt_s0, %f_rt_s1}, [%rd_rt_a];".into(),
            format!("mad.lo.u32 %r_rt_j, %r_rt_j, 16, {};", 4 * start),
        ]);
        emit_col_addr(body, "%r_rt_j", "%r_rt_addr_a");
        body.push("ld.shared.v4.f32 {%f_rt_a0, %f_rt_a1, %f_rt_a2, %f_rt_a3}, [%r_rt_addr_a];".into());
        emit_rope_inv_pair(body, ("%f_rt_a0", "%f_rt_a1"), ("%f_rt_c0", "%f_rt_s0"));
        emit_rope_inv_pair(body, ("%f_rt_a2", "%f_rt_a3"), ("%f_rt_c1", "%f_rt_s1"));
        body.push("st.shared.v4.f32 [%r_rt_addr_a], {%f_rt_a0, %f_rt_a1, %f_rt_a2, %f_rt_a3};".into());
    } else {
        body.extend([
            "mul.wide.u32 %rd_rt_ptr, %r_rt_j, 16;".into(),
            "add.u64 %rd_rt_ptr, %rd_rt_row, %rd_rt_ptr;".into(),
            "add.u64 %rd_rt_a, %rd_rt_cos, %rd_rt_ptr;".into(),
            "ld.global.v4.f32 {%f_rt_c0, %f_rt_c1, %f_rt_c2, %f_rt_c3}, [%rd_rt_a];".into(),
            "add.u64 %rd_rt_a, %rd_rt_cs, %rd_rt_ptr;".into(),
            "ld.global.v4.f32 {%f_rt_s0, %f_rt_s1, %f_rt_s2, %f_rt_s3}, [%rd_rt_a];".into(),
            format!("mad.lo.u32 %r_rt_j, %r_rt_j, 16, {};", 4 * start),
        ]);
        emit_col_addr(body, "%r_rt_j", "%r_rt_addr_a");
        body.push(format!("add.u32 %r_rt_j, %r_rt_j, {};", 4 * half));
        emit_col_addr(body, "%r_rt_j", "%r_rt_addr_b");
        body.extend([
            "ld.shared.v4.f32 {%f_rt_a0, %f_rt_a1, %f_rt_a2, %f_rt_a3}, [%r_rt_addr_a];".into(),
            "ld.shared.v4.f32 {%f_rt_b0, %f_rt_b1, %f_rt_b2, %f_rt_b3}, [%r_rt_addr_b];".into(),
        ]);
        for k in 0..4u32 {
            emit_rope_inv_pair(
                body,
                (&format!("%f_rt_a{k}"), &format!("%f_rt_b{k}")),
                (&format!("%f_rt_c{k}"), &format!("%f_rt_s{k}")),
            );
        }
        body.extend([
            "st.shared.v4.f32 [%r_rt_addr_a], {%f_rt_a0, %f_rt_a1, %f_rt_a2, %f_rt_a3};".into(),
            "st.shared.v4.f32 [%r_rt_addr_b], {%f_rt_b0, %f_rt_b1, %f_rt_b2, %f_rt_b3};".into(),
        ]);
    }
    body.extend([
        format!("L_DQ_RT_NEXT_{tag}:"),
        format!("add.u32 %r_rt_p, %r_rt_p, {consumer_threads};"),
        format!("bra L_DQ_RT_LOOP_{tag};"),
        format!("L_DQ_RT_DONE_{tag}:"),
    ]);
}

/// Writes `dK` (rotating in registers before store whenever `rope_fits_in_regs`, falling back to post-store
/// pullback only for cross-part half-split cases).
#[allow(clippy::too_many_arguments)]
fn emit_two_row_dk_write_bar(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    grid: WarpGrid,
    dk: &ColumnParts,
    tag: &str,
    bar: &str,
    split_by_width: bool,
    dk_overlap_off: Option<u32>,
) {
    emit_two_row_dk_write_bar_on(body, spec, grid, "%r_wcol", dk, tag, bar, split_by_width, dk_overlap_off);
}

/// Shared Table-139 `Side::Key` gradient tile writer (`dK` or `dV` at `base` from register bank `bank[reg_off..]`).
#[allow(clippy::too_many_arguments)]
fn emit_kv_matrix_write(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    (cols, first, len): (u32, u32, u32),
    base: &str,
    (bank, reg_off): (&str, u32),
    atomic: bool,
    tag: &str,
) {
    emit_two_row_matrix_write_regs(
        body,
        spec,
        Side::Key,
        (cols, first, len / 8),
        base,
        ("%r_bid_kv", "%r_kv_head"),
        ("%r_seq_kv", "%r_kv_row0"),
        |i| format!("{bank}{}", reg_off + i),
        atomic,
        tag,
    );
}

#[allow(clippy::too_many_arguments)]
fn emit_two_row_dk_write_bar_on(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    grid: WarpGrid,
    wcol: &str,
    dk: &ColumnParts,
    tag: &str,
    bar: &str,
    split_by_width: bool,
    dk_overlap_off: Option<u32>,
) {
    let key_rope = spec.surface.rope_pullback.filter(|back| back.key && !dk.is_empty()).map(|back| back.rope);
    let in_reg_rope = key_rope.filter(|&rope| rope_fits_in_regs(spec, rope, dk));
    if in_reg_rope.is_some() {
        // Scheduling fence so `ptxas` does not hoist epilogue RoPE table base pointers into the mainloop.
        body.push(bar.into());
    }
    let label = format!("{tag}_DK");
    let atomic_dkv = spec.bwd_gqa_splits() > 1;
    grid.emit_parts_on(body, wcol, dk, &label, |body, first, len| {
        let (bank, reg_off) = match dk_overlap_off {
            Some(off) => ("%f_dk".to_string(), if first > 0 { off } else { 0 }),
            None => (part_bank_prefix("%f_dk", dk, len, split_by_width), 0),
        };
        if let Some(rope) = in_reg_rope {
            emit_two_row_fused_rope_write(
                body,
                spec,
                Side::Key,
                rope,
                (first, len),
                "%rd_dk_base",
                ("%r_bid_kv", "%r_kv_head"),
                ("%r_seq_kv", "%r_kv_row0"),
                |i| format!("{bank}{}", reg_off + i),
                atomic_dkv,
                &format!("{label}_{first}"),
            );
        } else {
            body.extend([
                "ld.param.u64 %rd_dk_base, [ptr_dk];".into(),
                "cvta.to.global.u64 %rd_dk_base, %rd_dk_base;".into(),
            ]);
            emit_kv_matrix_write(body, spec, (spec.head_dim, first, len), "%rd_dk_base", (&bank, reg_off), atomic_dkv, &format!("{label}_{first}"));
        }
    });
    if key_rope.is_some() && in_reg_rope.is_none() {
        emit_two_row_key_rope_pullback_bar(body, spec, true, tag, bar);
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_two_row_gradient_writes_bar(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    grid: WarpGrid,
    (dk, dv): (&ColumnParts, &ColumnParts),
    tag: &str,
    bar: &str,
    split_by_width: bool,
    overlap_offs: (Option<u32>, Option<u32>),
) {
    emit_two_row_gradient_writes_bar_on(body, spec, grid, "%r_wcol", (dk, dv), tag, bar, split_by_width, overlap_offs);
}

#[allow(clippy::too_many_arguments)]
fn emit_two_row_dv_write_bar_on(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    grid: WarpGrid,
    wcol: &str,
    dv: &ColumnParts,
    tag: &str,
    split_by_width: bool,
    dv_overlap_off: Option<u32>,
) {
    let label = format!("{tag}_DV");
    let atomic_dkv = spec.bwd_gqa_splits() > 1;
    grid.emit_parts_on(body, wcol, dv, &label, |body, first, len| {
        let (bank, reg_off) = match dv_overlap_off {
            Some(off) => ("%f_dv".to_string(), if first > 0 { off } else { 0 }),
            None => (part_bank_prefix("%f_dv", dv, len, split_by_width), 0),
        };
        emit_kv_matrix_write(body, spec, (spec.value_dim, first, len), "%rd_dv_base", (&bank, reg_off), atomic_dkv, &format!("{label}_{first}"));
    });
}

#[allow(clippy::too_many_arguments)]
fn emit_two_row_gradient_writes_bar_on(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    grid: WarpGrid,
    wcol: &str,
    (dk, dv): (&ColumnParts, &ColumnParts),
    tag: &str,
    bar: &str,
    split_by_width: bool,
    (dk_overlap_off, dv_overlap_off): (Option<u32>, Option<u32>),
) {
    if !spec.makes_key_grads() {
        return;
    }
    emit_two_row_dk_write_bar_on(body, spec, grid, wcol, dk, tag, bar, split_by_width, dk_overlap_off);
    emit_two_row_dv_write_bar_on(body, spec, grid, wcol, dv, tag, split_by_width, dv_overlap_off);
}

/// Turns `dK` back by its rotations once the CTA's writes of `dK` are done (one row per thread `0..rows`).
fn emit_key_rope_pullback_rows(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    has_dk: bool,
    rows: u32,
    kv_base_reg: &str,
    bar: Option<&str>,
    tag: &str,
) {
    if let Some(back) = spec.surface.rope_pullback.filter(|back| back.key && has_dk) {
        if let Some(bar) = bar {
            body.push(bar.into());
        }
        body.extend([
            format!("setp.lt.u32 %p_tk_row, %r_tid, {rows};"),
            format!("add.u32 %r_rt_tok, {kv_base_reg}, %r_tid;"),
            "setp.lt.u32 %p_rt, %r_rt_tok, %r_seq_kv;".into(),
            "and.pred %p_tk_row, %p_tk_row, %p_rt;".into(),
            format!("@!%p_tk_row bra L_{tag}_DK_ROTATED;"),
        ]);
        emit_rope_pullback_rows(
            body,
            spec,
            back.rope,
            Side::Key,
            ("%rd_dk_base", "%r_rt_tok", "%r_bid_kv", "%r_kv_head"),
            &format!("{tag}_DK"),
        );
        body.push(format!("L_{tag}_DK_ROTATED:"));
    }
}

/// Turns `dK` back by its rotations once the CTA's writes of `dK` are done (one row per thread `0..block_kv`).
fn emit_two_row_key_rope_pullback_bar(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    has_dk: bool,
    tag: &str,
    bar: &str,
) {
    emit_key_rope_pullback_rows(body, spec, has_dk, spec.block_kv, "%r_kv_base", Some(bar), tag);
}

/// When a 2-WG Hopper column partition is non-uniform (`[(0, len0), (len0, len1)]` with `len0 > len1 > 0`,
/// `len0 + len1 == tile_n`, and `len1` is a whole TMA atom — e.g. MLA `Dqk = 192` -> `[(0, 128), (128, 64)]`),
/// both WGs issue the exact same branchless `m64n{len0}k16` WGMMA: WG 0 at col `0`, WG 1 at in-bounds atom
/// boundary `col = tile_n - len0 = len1`, with WG 1's `[len0..tile_n)` slice at accumulator register offset
/// `(len0 - len1) / 2`. Eliminates conditional `wgmma.mma_async` branches (`ptxas` `C7519` WG.AR serialization).
fn hopper_bwd_overlap_parts(parts: &[(u32, u32)], dtype: MmaDType, swizzle: SwizzleMode, tile_n: u32) -> Option<(u32, u32)> {
    let [(0, len0), (first1, len1)] = parts else {
        return None;
    };
    let (len0, first1, len1) = (*len0, *first1, *len1);
    if len0 <= len1 || len1 == 0 || first1 != len0 || len0 + len1 != tile_n {
        return None;
    }
    let elem = dtype.checked_tile_bytes(1)?;
    let atom = tma_atom_bytes(dtype, swizzle, tile_n);
    if !(len1 * elem).is_multiple_of(atom) {
        return None;
    }
    Some((len0, (len0 - len1) / 2))
}

/// Shared eligibility for non-uniform 2-WG Hopper `col_split` `dQ` overlap (`Dqk = 192 -> [(0, 128), (128, 64)]`),
/// returning `Some(len0)` when `dk_overlap` pairs with `d_parts = [(0, 2*dq_cap), (_, dq_cap)]`.
fn hopper_bwd_col_split_dq_overlap(
    dk_overlap: Option<(u32, u32)>,
    d_parts: &[(u32, u32)],
    dq_cap: u32,
) -> Option<u32> {
    let (len0, _) = dk_overlap?;
    (len0 == 2 * dq_cap && d_parts.len() == 2 && d_parts[1].1 == dq_cap).then_some(len0)
}

/// Effective WGMMA output widths `(dk_cols, dv_cols, dq_cols)` emitted across Hopper backward consumer
/// warpgroups, accounting for [`hopper_bwd_overlap_parts`] where a non-uniform 2-WG partition (e.g.
/// `192 -> [(0, 128), (128, 64)]`) issues `len0 = 128` on both WGs (`2 * len0 = 256` total columns)
/// for `dK`/`dV`, `walks_keys` `dQ`, and [`hopper_bwd_col_split_dq_overlap`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn hopper_bwd_emitted_grad_widths(
    family: NvidiaIsaFamily,
    walks_keys: bool,
    dtype: MmaDType,
    swizzle: SwizzleMode,
    block_q: u32,
    block_kv: u32,
    head_cols: u32,
    value_cols: u32,
) -> (u32, u32, u32) {
    if family != NvidiaIsaFamily::HopperWgmmaTma || !wide_heads(dtype, head_cols, value_cols) {
        return (head_cols, value_cols, head_cols);
    }
    let elem = dtype.checked_tile_bytes(1).unwrap_or(2);
    let consumer_threads = 128 * super::plan::hopper_bwd_consumers(walks_keys, true, block_q, block_kv);
    let wg_grid = WarpGrid::of(block_q, consumer_threads);
    let overlap_for = |tile_n: u32| {
        let local_swz = effective_local_swizzle(dtype, tile_n, swizzle);
        let atom_elems = tma_atom_bytes(dtype, local_swz, tile_n) / elem;
        let parts = wg_grid.parts(tile_n, atom_elems);
        let overlap = hopper_bwd_overlap_parts(&parts, dtype, local_swz, tile_n);
        (parts, overlap)
    };
    let (d_parts, dk_overlap) = overlap_for(head_cols);
    let (_, dv_overlap) = overlap_for(value_cols);
    let dk_cols = dk_overlap.map_or(head_cols, |(len0, _)| 2 * len0);
    let dv_cols = dv_overlap.map_or(value_cols, |(len0, _)| 2 * len0);
    let dq_cols = if walks_keys {
        dk_cols
    } else {
        let s_regs = wg_grid.parts(block_kv, 8)[0].1 / 2;
        let dq_cap = (4 * s_regs).max(16);
        hopper_bwd_col_split_dq_overlap(dk_overlap, &d_parts, dq_cap).map_or(head_cols, |len0| 2 * len0)
    };
    (dk_cols, dv_cols, dq_cols)
}

#[allow(clippy::too_many_arguments)]
fn emit_hopper_wgmma_ss_opt(
    body: &mut Vec<String>,
    dtype: MmaDType,
    ((m_rows, a_pitch), (first, n_cols, tile_n), k_dim): ((u32, u32), (u32, u32, u32), u32),
    (a_mn_major, b_mn_major): (bool, bool),
    (a_swizzle, b_swizzle): (SwizzleMode, SwizzleMode),
    ((a_base_reg, a_const_off), (b_base_reg, b_const_off)): ((&str, u32), (&str, u32)),
    acc_prefix: &str,
    accumulate: bool,
    fence: bool,
    (a_wg_stride, b_wg_stride, split_a_delta): (u32, u32, Option<u32>),
) {
    let wk = dtype.wgmma_k();
    let steps = (k_dim / wk).max(1);
    let sub_k_bytes = dtype.checked_tile_bytes(wk).unwrap_or(32);
    let ((a_desc_base, a_atom_bytes), (b_desc_base, b_atom_bytes)) =
        smem_gemm_desc_bases(dtype, (m_rows, tile_n, k_dim), (a_mn_major, b_mn_major), (a_swizzle, b_swizzle), false);
    let elem = dtype.checked_tile_bytes(1).unwrap_or(2);
    let b_part = if b_mn_major { first * elem / b_atom_bytes * k_dim * b_atom_bytes } else { first * b_atom_bytes };
    let atom = cute::MmaAtom::wgmma(cute::mma_operand_type(dtype), n_cols, wk);

    let a_src = if a_wg_stride > 0 {
        body.push(format!("mad.lo.u32 %r_a_wg, %r_wg_idx, {a_wg_stride}, {a_base_reg};"));
        "%r_a_wg"
    } else {
        a_base_reg
    };
    let b_src = if b_wg_stride > 0 {
        body.push(format!("mad.lo.u32 %r_b_wg, %r_wcol, {b_wg_stride}, {b_base_reg};"));
        "%r_b_wg"
    } else {
        b_base_reg
    };
    if fence {
        cute::emit_wgmma_fence(body);
    }
    let a_desc_expr = format!("{a_desc_base:#018x}");
    let b_desc_expr = format!("{b_desc_base:#018x}");
    let emit_atom = |body: &mut Vec<String>, scale_d: bool| {
        cute::emit_wgmma_atom(
            body,
            atom,
            dtype,
            cute::WgmmaA::SmemDesc("%rd_desc_a"),
            "%rd_desc_b",
            acc_prefix,
            0,
            scale_d,
            a_mn_major,
            b_mn_major,
        );
    };
    let (mut prev_a, mut prev_b) = (None, None);
    for s in 0..steps {
        let a_off = a_const_off
            + if a_mn_major {
                s * wk * a_atom_bytes
            } else {
                tma_atom_subtile_offset(a_pitch, a_atom_bytes, sub_k_bytes, s)
            };
        let b_off = b_const_off
            + b_part
            + if b_mn_major { s * wk * b_atom_bytes } else { tma_atom_subtile_offset(tile_n, b_atom_bytes, sub_k_bytes, s) };
        let scale_d = accumulate || s > 0;
        super::emit_smem_desc_step(body, ("%rd_desc_b", &b_desc_expr), (b_src, b_off, prev_b), ("%r_step_b", "%rd_tmp"));
        prev_b = Some(b_off);
        if let Some(half_delta) = split_a_delta {
            // Fused split-grad A halves (`dO_lo` at `+half_delta`, then `dO_hi` at `+0`): shares `%rd_desc_b`
            // per K-step and emits one commit group, preventing `ptxas` CSE from hoisting 64-bit B descriptors.
            super::emit_smem_desc_step(
                body,
                ("%rd_desc_a", &a_desc_expr),
                (a_src, a_off + half_delta, prev_a),
                ("%r_step_a", "%rd_tmp"),
            );
            emit_atom(body, scale_d);
            body.push(format!("sub.u64 %rd_desc_a, %rd_desc_a, {};", half_delta >> 4));
            prev_a = Some(a_off);
            emit_atom(body, true);
        } else {
            super::emit_smem_desc_step(body, ("%rd_desc_a", &a_desc_expr), (a_src, a_off, prev_a), ("%r_step_a", "%rd_tmp"));
            prev_a = Some(a_off);
            emit_atom(body, scale_d);
        }
    }
    cute::emit_wgmma_commit(body);
}

/// Emits a Hopper SS WGMMA over `parts`: emits straight-line `%r_wcol` offset arithmetic for uniform parts
/// (`D = 64/128/256`, every `s_parts`) AND for atom-aligned 2-WG overlapping parts (`D = 192` via
/// [`hopper_bwd_overlap_parts`]), eliminating conditional WGMMA branches (`C7515`/`C7519`).
#[allow(clippy::too_many_arguments)]
fn emit_hopper_wgmma_ss_parts(
    body: &mut Vec<String>,
    wg_grid: WarpGrid,
    parts: &[(u32, u32)],
    tag: &str,
    dtype: MmaDType,
    ((m_rows, a_pitch), tile_n, k_dim): ((u32, u32), u32, u32),
    (a_mn_major, b_mn_major): (bool, bool),
    (a_swizzle, b_swizzle): (SwizzleMode, SwizzleMode),
    (a_base, b_base): ((&str, u32), (&str, u32)),
    acc_prefix_fn: impl Fn(u32) -> String,
    accumulate: bool,
    fence: bool,
    a_wg_stride: u32,
    split_a_delta: Option<u32>,
) {
    let uniform = !parts.is_empty() && parts.iter().all(|&(_, len)| len == parts[0].1);
    if uniform {
        let len = parts[0].1;
        let b_wg_stride = if parts.len() > 1 {
            let b_atom_bytes = tma_atom_bytes(dtype, b_swizzle, if b_mn_major { tile_n } else { k_dim });
            let elem = dtype.checked_tile_bytes(1).unwrap_or(2);
            if b_mn_major {
                len * elem / b_atom_bytes * k_dim * b_atom_bytes
            } else {
                len * b_atom_bytes
            }
        } else {
            0
        };
        emit_hopper_wgmma_ss_opt(
            body,
            dtype,
            ((m_rows, a_pitch), (0, len, tile_n), k_dim),
            (a_mn_major, b_mn_major),
            (a_swizzle, b_swizzle),
            (a_base, b_base),
            &acc_prefix_fn(len),
            accumulate,
            fence,
            (a_wg_stride, b_wg_stride, split_a_delta),
        );
    } else if b_mn_major
        && let Some((len0, _)) = hopper_bwd_overlap_parts(parts, dtype, b_swizzle, tile_n)
    {
        let len1 = tile_n - len0;
        let b_atom_bytes = tma_atom_bytes(dtype, b_swizzle, tile_n);
        let elem = dtype.checked_tile_bytes(1).unwrap_or(2);
        let b_wg_stride = len1 * elem / b_atom_bytes * k_dim * b_atom_bytes;
        emit_hopper_wgmma_ss_opt(
            body,
            dtype,
            ((m_rows, a_pitch), (0, len0, tile_n), k_dim),
            (a_mn_major, b_mn_major),
            (a_swizzle, b_swizzle),
            (a_base, b_base),
            &acc_prefix_fn(len0),
            accumulate,
            fence,
            (a_wg_stride, b_wg_stride, split_a_delta),
        );
    } else {
        wg_grid.emit_parts(body, parts, tag, |body, first, len| {
            emit_hopper_wgmma_ss_opt(
                body,
                dtype,
                ((m_rows, a_pitch), (first, len, tile_n), k_dim),
                (a_mn_major, b_mn_major),
                (a_swizzle, b_swizzle),
                (a_base, b_base),
                &acc_prefix_fn(len),
                accumulate,
                fence,
                (a_wg_stride, 0, split_a_delta),
            );
        });
    }
}

/// Emits one Hopper RS-mode `wgmma.mma_async` (`A` in registers `{a_prefix}{4*s..4*s+4}`, `B` MN-major in SMEM at
/// `b_base_reg`) across `k_dim` into `{acc_prefix}0..`, committing its group. Used for `dQ = dS_reg @ K_smem` without
/// reading `dS` back from shared memory.
#[allow(clippy::too_many_arguments)]
fn emit_hopper_wgmma_rs(
    body: &mut Vec<String>,
    dtype: MmaDType,
    (n_cols, k_dim): (u32, u32),
    b_swizzle: SwizzleMode,
    b_base_reg: &str,
    a_prefix: &str,
    acc_prefix: &str,
    accumulate: bool,
) {
    let wk = dtype.wgmma_k();
    let steps = (k_dim / wk).max(1);
    let (b_lbo, b_sbo) = swizzle_mn_major_lbo_sbo(b_swizzle, k_dim);
    let b_desc_base = encode_smem_matrix_desc(0, b_lbo, b_sbo, 0, b_swizzle);
    let b_atom_bytes = tma_atom_bytes(dtype, b_swizzle, n_cols);
    let atom = cute::MmaAtom::wgmma(cute::mma_operand_type(dtype), n_cols, wk);

    cute::emit_wgmma_fence(body);
    let b_desc_expr = format!("{b_desc_base:#018x}");
    let mut prev_b = None;
    for s in 0..steps {
        let b_off = s * wk * b_atom_bytes;
        let scale_d = accumulate || s > 0;
        super::emit_smem_desc_step(body, ("%rd_desc_b", &b_desc_expr), (b_base_reg, b_off, prev_b), ("%r_step_b", "%rd_tmp"));
        prev_b = Some(b_off);
        let a_base = s * 4;
        let a_regs = [
            format!("{a_prefix}{a_base}"),
            format!("{a_prefix}{}", a_base + 1),
            format!("{a_prefix}{}", a_base + 2),
            format!("{a_prefix}{}", a_base + 3),
        ];
        cute::emit_wgmma_atom(
            body,
            atom,
            dtype,
            cute::WgmmaA::Regs([&a_regs[0], &a_regs[1], &a_regs[2], &a_regs[3]]),
            "%rd_desc_b",
            acc_prefix,
            0,
            scale_d,
            false,
            true,
        );
    }
    cute::emit_wgmma_commit(body);
}

/// Packs Table-139 `[64, k_dim]` fp32 fragment `{src_prefix}0..` into RS-mode `wgmma` A-operand registers
/// `{dst_prefix}0..{4 * (k_dim / 16)}`.
fn emit_hopper_pack_rs(body: &mut Vec<String>, dtype: MmaDType, k_dim: u32, src_prefix: &str, dst_prefix: &str) {
    let pack_op = match dtype {
        MmaDType::F16 => "cvt.rn.f16x2.f32",
        _ => "cvt.rn.bf16x2.f32",
    };
    let steps = (k_dim / dtype.wgmma_k()).max(1);
    for step in 0..steps {
        for (pair_idx, g) in [step * 2, step * 2 + 1].into_iter().enumerate() {
            let r0 = g * 4;
            for (is_bot, r_even, r_odd) in [(false, r0, r0 + 1), (true, r0 + 2, r0 + 3)] {
                let dst_idx = step * 4 + (pair_idx as u32) * 2 + u32::from(is_bot);
                body.push(format!("{pack_op} {dst_prefix}{dst_idx}, {src_prefix}{r_odd}, {src_prefix}{r_even};"));
            }
        }
    }
}

/// Overlapped Hopper backward Phase 1: computes `P = exp2(S * scale - lse)` (with mask, spans, read-only bias, and
/// `lse_tail`), stages `P` to SMEM if `makes_key_grads()`, and scales `%f_s` by `scale_ln` in place — executing while
/// `dP = dO @ V^T` is still in flight in the Tensor Cores (`wgmma.wait_group.sync.aligned 1`).
#[allow(clippy::too_many_arguments)]
fn emit_hopper_bwd_phase1_p(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    p_swizzle: SwizzleMode,
    grid: WarpGrid,
    tile_kv: u32,
    kv_base_reg: &str,
    cached_key_ids: Option<CachedKeyIds>,
    negate_lse_in_place: bool,
) {
    let part = tile_kv / grid.cols;
    let s_groups = part / 8;
    let ex2 = if spec.surface.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };
    let fuse_lse = spec.surface.bias.is_none();
    body.push("shl.b32 %r_kv_col, %r_col_lane, 1;".into());
    body.push(if grid.cols > 1 {
        format!("mad.lo.u32 %r_kv_w, %r_wcol, {part}, {kv_base_reg};")
    } else {
        format!("mov.u32 %r_kv_w, {kv_base_reg};")
    });
    for (slot, q_tok) in [("0", "%r_q_tok"), ("1", "%r_q_tok1")] {
        emit_gradient_row(body, spec, slot, q_tok, &format!("HP1_{slot}"));
        surface::emit_row_terms(body, spec, slot);
        surface::emit_span_bits(body, spec, slot, "%r_kv_w", Some("%r_kv_col"));
    }
    if fuse_lse && negate_lse_in_place {
        // Negate `%f_lse0/1` in place so `fma.rn` needs zero extra live FP32 registers under 232-reg Hopper caps.
        body.extend(["neg.f32 %f_lse0, %f_lse0;".into(), "neg.f32 %f_lse1, %f_lse1;".into()]);
    }
    let emit_probs = |body: &mut Vec<String>, cut: bool| {
        if cut && cached_key_ids.is_some() {
            emit_bwd_cached_kids_setup(body);
        }
        for g in 0..s_groups {
            let base_col = g * 8;
            let r0 = g * 4;
            if !cut && fuse_lse {
                for (idx, lse_reg) in [(r0, "%f_lse0"), (r0 + 1, "%f_lse0"), (r0 + 2, "%f_lse1"), (r0 + 3, "%f_lse1")] {
                    body.push(format!("fma.rn.f32 %f_s{idx}, %f_s{idx}, %f_scale, {lse_reg};"));
                }
                for (idx, slot) in [(r0, "0"), (r0 + 1, "0"), (r0 + 2, "1"), (r0 + 3, "1")] {
                    surface::emit_lse_tail(body, spec, slot, &format!("%f_s{idx}"));
                }
                for idx in r0..r0 + 4 {
                    body.push(format!("{ex2} %f_s{idx}, %f_s{idx};"));
                }
                continue;
            }
            if cut && let Some(kids) = cached_key_ids {
                emit_bwd_cached_kids_pair(body, kids.off, base_col);
            }
            for (col_delta, top_r, bot_r) in [(0u32, r0, r0 + 2), (1u32, r0 + 1, r0 + 3)] {
                let col_off = base_col + col_delta;
                if cut || !fuse_lse {
                    emit_bwd_col_tok_and_key_id(body, spec, col_off, cut, cached_key_ids, col_delta);
                }
                for (q_reg, slot, idx, lse_reg) in [
                    ("%r_q_tok", "0", top_r, "%f_lse0"),
                    ("%r_q_tok1", "1", bot_r, "%f_lse1"),
                ] {
                    if !cut {
                        let dst = format!("%f_s{idx}");
                        body.push(format!("mul.rn.f32 {dst}, {dst}, %f_scale;"));
                        surface::emit_bias(body, spec, slot, "%r_kv_tok", &dst);
                        body.push(format!("sub.f32 {dst}, {dst}, {lse_reg};"));
                        surface::emit_lse_tail(body, spec, slot, &dst);
                        body.push(format!("{ex2} {dst}, {dst};"));
                        continue;
                    }
                    if !fuse_lse {
                        body.push(format!("mul.rn.f32 %f_s{idx}, %f_s{idx}, %f_scale;"));
                        surface::emit_bias(body, spec, slot, "%r_kv_tok", &format!("%f_s{idx}"));
                    }
                    emit_score_mask_pred(body, spec, (q_reg, q_reg), "%r_kv_tok");
                    surface::emit_span_pred(body, spec, (slot, false), "%r_kv_tok", (col_off / 32, col_off % 32));
                    if fuse_lse {
                        body.push(format!("fma.rn.f32 %f_p_val, %f_s{idx}, %f_scale, {lse_reg};"));
                    } else {
                        body.push(format!("sub.f32 %f_p_val, %f_s{idx}, {lse_reg};"));
                    }
                    surface::emit_lse_tail(body, spec, slot, "%f_p_val");
                    body.push(format!("{ex2} %f_p_val, %f_p_val;"));
                    body.push(format!("selp.f32 %f_s{idx}, %f_p_val, 0f00000000, %p_mask;"));
                }
            }
        }
    };
    let cached_doc_red = cached_key_ids
        .and_then(|c| c.red_off)
        .filter(|_| spec.surface.spans.is_some_and(|s| s.ids && !s.bits) && part.is_multiple_of(32));
    if spec.tiles_may_be_whole() || cached_doc_red.is_some() {
        let lbl_id = body.len();
        let (masked_lbl, done_lbl) = (format!("L_HP1_MASKED_{lbl_id}"), format!("L_HP1_DONE_{lbl_id}"));
        emit_bwd_tile_cut_check(body, spec, part, &masked_lbl, cached_doc_red);
        emit_probs(body, false);
        body.extend([format!("bra {done_lbl};"), format!("{masked_lbl}:")]);
        emit_probs(body, true);
        body.push(format!("{done_lbl}:"));
    } else {
        emit_probs(body, true);
    }
    if spec.makes_key_grads() {
        emit_two_row_fragment_store_smem(
            body,
            spec.dtype,
            true,
            p_swizzle,
            spec.block_q,
            tile_kv,
            (grid, part),
            "%r_p_addr",
            "%f_s",
        );
    }
    body.push(format!("mul.f32 %f_scale_ln, %f_scale, {LN2_F32_HEX};"));
    for idx in 0..s_groups * 4 {
        body.push(format!("mul.f32 %f_s{idx}, %f_s{idx}, %f_scale_ln;"));
    }
}

/// Overlapped Hopper backward Phase 2 (after `dP` completes): `dS = (P * scale_ln) * (dP - D_row)` -> SMEM `dS` and
/// optional RS-mode register packing `%r_ds` for `dQ = dS_reg @ K_smem`.
#[allow(clippy::too_many_arguments)]
fn emit_hopper_bwd_phase2_ds(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    p_swizzle: SwizzleMode,
    grid: WarpGrid,
    tile_kv: u32,
    pack_rs: bool,
    f16_ds_hook: impl FnOnce(&mut Vec<String>, u32),
) {
    let part = tile_kv / grid.cols;
    let s_groups = part / 8;
    for g in 0..s_groups {
        let r0 = g * 4;
        for (idx, slot, drow_reg) in [
            (r0, "0", "%f_drow0"),
            (r0 + 1, "0", "%f_drow0"),
            (r0 + 2, "1", "%f_drow1"),
            (r0 + 3, "1", "%f_drow1"),
        ] {
            let dp = format!("%f_dp{idx}");
            emit_centered(body, spec, slot, g * 8 + idx % 2, (&dp, &dp, drow_reg));
            body.push(format!("mul.f32 %f_dp{idx}, %f_s{idx}, %f_dp{idx};"));
        }
    }
    f16_ds_hook(body, s_groups * 4);
    emit_two_row_fragment_store_smem(
        body,
        spec.dtype,
        true,
        p_swizzle,
        spec.block_q,
        tile_kv,
        (grid, part),
        "%r_ds_addr",
        "%f_dp",
    );
    if pack_rs {
        emit_hopper_pack_rs(body, spec.dtype, tile_kv, "%f_dp", "%r_ds");
    }
}

/// Hopper (`sm_90a`) warp-specialized FlashAttention-3 Backward (`dQ`, `dK`, `dV`) via TMA + `setmaxnreg` +
/// overlapped WGMMA (`S`/`dP` overlapped via `wait_group 1`, RS-mode `dQ` overlapped with `dV`/`dK` via `wait_group 2`,
/// and cross-iteration `S_{t+1}`/`dP_{t+1}` overlap):
/// - Warpgroup 0 (`setmaxnreg.dec 40`): dedicated TMA producer loading held `K`/`V` (or `Q`/`dO` for `walks_keys`)
///   and driving the `stages`-deep ring (`full_bars` / `empty_bars`).
/// - Warpgroups `1..=consumer_wgs` (`setmaxnreg.inc 232/248`):
///   - `kv_split` (`block_kv == 128`, `D <= 128`, 2 consumer WGs): each WG owns 64 keys (`K_g`, `V_g`, `P_g`, `dS_g`)
///     and syncs on its own named barrier (`barrier.sync 2/3, 128`) with zero cross-WG stall.
///   - `col_split` (`D > 128`, 2 consumer WGs): each WG owns half of the head columns in a single pass.
///   - single-WG (`block_kv == 64`, `D <= 128`, 1 consumer WG): same producer/consumer split + overlapped pipeline.
pub(super) fn build_hopper_wgmma_attn_bwd_kernel(
    spec: &AttentionCodegenSpec,
    threads: u32,
    allocated_smem: u32,
) -> PtxKernel {
    let (head_cols, value_cols) = (spec.head_cols(), spec.value_cols());
    let wide = wide_heads(spec.dtype, head_cols, value_cols);
    let keys_walk = spec.walks_keys();
    let q_split = spec.block_q == 128;
    let kv_split = hopper_bwd_kv_split(
        NvidiaIsaFamily::HopperWgmmaTma,
        keys_walk,
        spec.dtype,
        spec.block_q,
        spec.block_kv,
        head_cols,
        value_cols,
    );
    let col_split = wide;
    let consumer_wgs = hopper_bwd_consumers(keys_walk, wide, spec.block_q, spec.block_kv);
    let consumer_threads = 128 * consumer_wgs;
    debug_assert_eq!(threads, 128 * (1 + consumer_wgs));
    let wg_q = if q_split { 64 } else { spec.block_q };
    let wg_kv = if kv_split { 64 } else { spec.block_kv };
    let wg_kv_grad = if q_split { 64 } else { wg_kv };

    let raw_k_tile = spec.dtype.checked_tile_bytes(spec.block_kv * head_cols).unwrap_or(0);
    let raw_v_tile = spec.dtype.checked_tile_bytes(spec.block_kv * value_cols).unwrap_or(0);
    let raw_k_half = spec.dtype.checked_tile_bytes(wg_kv * head_cols).unwrap_or(0);
    let raw_v_half = spec.dtype.checked_tile_bytes(wg_kv * value_cols).unwrap_or(0);
    let p_half = align_up(spec.dtype.checked_tile_bytes(spec.block_q * wg_kv).unwrap_or(0), 1024);
    let p_swizzle = effective_local_swizzle(spec.dtype, wg_kv, spec.swizzle);
    let d_swizzle = effective_local_swizzle(spec.dtype, head_cols, spec.swizzle);
    let v_swizzle = effective_local_swizzle(spec.dtype, value_cols, spec.swizzle);
    let elem = spec.dtype.checked_tile_bytes(1).unwrap_or(2);
    let (q_wg_a_stride, do_wg_a_stride, ds_wg_a_stride, kv_wg_a_stride) = if q_split {
        (
            64 * tma_atom_bytes(spec.dtype, d_swizzle, head_cols),
            64 * tma_atom_bytes(spec.dtype, v_swizzle, value_cols),
            64 * tma_atom_bytes(spec.dtype, p_swizzle, wg_kv),
            spec.block_q * 64 * elem,
        )
    } else {
        (0, 0, 0, 0)
    };

    let kv_bar_off = 0u32;
    let ticket_off = 24u32;
    let full_bars_off = 64u32;
    let empty_bars_off = full_bars_off + 8 * spec.stages;
    let skip_bits = bwd_skips_bits(spec);
    let (
        slots_off,
        stage_meta_off,
        hdr_end,
        held_off,
        q_off,
        p_off,
        ds_off,
        band_off,
        band_orig_off,
        dq_buf_off,
        ((ring_a, ring_b), (held_a, _)),
    ) = hopper_bwd_smem_regions(spec, threads);
    // Cache stationary KV tile's `key_ids` once inside the spare `[512..1024)` header bytes before
    // the role split (zero extra SMEM, zero extra barriers, eliminates per-column global loads and
    // frees `%rd_sf_kids`/`%r_sf_kv_last` across consumer WGs).
    let cache_key_ids = !keys_walk
        && !spec.varying_key_ids()
        && spec.surface.spans.is_some_and(|s| s.ids)
        && spec.block_kv <= 128
        && hdr_end <= HOPPER_KEY_IDS_OFF;
    let cache_key_ids_red = cache_key_ids
        && spec.surface.spans.is_some_and(|s| s.ids && !s.bits)
        && !spec.surface.fill
        && spec.block_kv.is_multiple_of(32)
        && hdr_end <= HOPPER_KEY_IDS_RED_OFF;
    let cached_key_ids = cache_key_ids.then_some(CachedKeyIds {
        off: HOPPER_KEY_IDS_OFF,
        red_off: cache_key_ids_red.then_some(HOPPER_KEY_IDS_RED_OFF),
    });

    let stage_stride = ring_a + ring_b;
    let (held_first, held_second) = if keys_walk { ("%r_q_addr", "%r_do_addr") } else { ("%r_k_addr", "%r_v_addr") };
    let split = spec.surface.split_grads;
    let half_tile = align_up(spec.dtype.checked_tile_bytes(spec.block_q * value_cols).unwrap_or(0), 1024);
    let grad_addr = "%r_do_addr";
    // `dQ`'s tile of fp32 words, where the walk adds each tile's part by TMA (`reduces_dq`): uses a dedicated SMEM
    // buffer (`dedicated_dq`) when allocated by `hopper_dq_buf_bytes` so `dQ` staging and TMA bulk reduction overlap
    // with `dV`+`dK` and `S_{t+1}`+`dP_{t+1}` without draining WGMMA; otherwise reuses the finished stage `t`.
    let reduces = hopper_reduces_dq_spec(spec);
    let (dq_swizzle, _) = dq_tile(spec);
    let span = tma_atom_bytes(MmaDType::Tf32, dq_swizzle, head_cols);
    let adds_dq = walk_adds_dq(spec);
    let dq_want = hopper_dq_buf_bytes(
        NvidiaIsaFamily::HopperWgmmaTma,
        spec.dtype,
        keys_walk,
        adds_dq,
        split,
        spec.surface.orders_band_grads(),
        spec.block_q,
        head_cols,
        value_cols,
    )
    .unwrap_or(0);
    let dedicated_dq = reduces && hopper_fitted_dq_buf_bytes(dq_buf_off, dq_want, allocated_smem) > 0;
    let dq_stage_base = if dedicated_dq { "%r_dq_buf" } else { "%r_q_addr" };

    let kv_tx_bytes = raw_k_tile + raw_v_tile;
    let ord_grid = WarpGrid::of(spec.block_q, consumer_threads);
    // In `kv_split`, each consumer WG operates independently on its 64 keys (`cols = 1`); in `col_split`, 2 WGs split
    // head columns (`cols = 2`), sharing `bwd_d_parts` with admission checks.
    let (wg_grid, _, d_parts) = bwd_d_parts(spec, NvidiaIsaFamily::HopperWgmmaTma, threads);
    let atom = |swizzle: SwizzleMode, width: u32| {
        tma_atom_bytes(spec.dtype, swizzle, width) / spec.dtype.checked_tile_bytes(1).unwrap_or(2)
    };
    let s_parts = wg_grid.parts(wg_kv, 8);
    let v_parts = wg_grid.parts(value_cols, atom(v_swizzle, value_cols));
    let s_regs = s_parts[0].1 / 2;
    let dk_overlap = hopper_bwd_overlap_parts(&d_parts, spec.dtype, d_swizzle, head_cols);
    let dk_overlap_off = dk_overlap.map(|(_, off)| off);
    let dv_overlap = hopper_bwd_overlap_parts(&v_parts, spec.dtype, v_swizzle, value_cols);
    let dv_overlap_off = dv_overlap.map(|(_, off)| off);
    let d_widths = if let Some((len0, _)) = dk_overlap { vec![len0] } else { part_widths(&d_parts) };
    let v_widths = if let Some((len0, _)) = dv_overlap { vec![len0] } else { part_widths(&v_parts) };
    let makes_keys = spec.makes_key_grads();
    let dense_kv_split_rs_dq = kv_split
        && head_cols == 128
        && !split
        && !skip_bits
        && spec.surface.spans.is_none()
        && !spec.surface.bias_grads
        && !spec.surface.deterministic
        && spec.surface.dropout.is_none();
    let use_rs_dq = !col_split
        && !q_split
        && !(kv_split && head_cols > 64 && !dense_kv_split_rs_dq)
        && !keys_walk
        && !spec.surface.delta
        && adds_dq;
    let rs_regs = if use_rs_dq { (wg_kv / spec.dtype.wgmma_k()).max(1) * 4 } else { 0 };
    let dq_cap = (4 * s_regs).max(16);
    let dq_widths: Vec<u32> = if keys_walk {
        d_widths.clone()
    } else if adds_dq && !spec.surface.delta {
        let mut ws = Vec::new();
        if use_rs_dq {
            ws.push(head_cols);
        } else {
            for &(_, len) in &d_parts {
                let mut off = 0u32;
                while off < len {
                    let chunk = dq_cap.min(len - off);
                    ws.push(chunk);
                    off += chunk;
                }
            }
        }
        ws.sort_unstable();
        ws.dedup();
        ws
    } else {
        Vec::new()
    };
    let fast_softmax = !spec.surface.bias_grads
        && !spec.surface.delta
        && spec.surface.dropout.is_none()
        && !spec.surface.fill
        && !spec.softcap;
    // Derive Hopper `setmaxnreg` budgets strictly within the CTA's allocated entry pool
    // (`3 * 168 = 504` WG-regs -> `(40, 232)` default; for simple `!skip_bits` split-grad `kv_split`,
    // shift 16 producer regs across the 2 consumers (`(40 - 16, 232 + 8) = (24, 240)`, exact same `504` pool)).
    let (base_prod_regs, base_cons_regs) = hopper_setmaxnreg_budgets(1 + consumer_wgs, 1);
    let (prod_dec_regs, cons_inc_regs) =
        if consumer_wgs == 2 && !skip_bits && ((kv_split && (split || dense_kv_split_rs_dq)) || q_split) {
            (base_prod_regs - 16, base_cons_regs + 8)
        } else {
            (base_prod_regs, base_cons_regs)
        };
    let two_walk_wide = hopper_bwd_two_walk_wide(
        spec.dtype,
        keys_walk,
        makes_keys,
        spec.surface.delta,
        spec.block_q,
        spec.block_kv,
        head_cols,
        value_cols,
        spec.surface.spans.is_some(),
        spec.surface.dropout.is_some(),
        spec.surface.bias_grads,
        spec.softcap,
        split,
    );
    // Cross-iteration WGMMA overlap holds two ring stages (`t` and `t+1`) simultaneously, so it requires
    // `stages >= 3` (leaving a third slot for concurrent TMA loads) and post-softmax work that actually
    // reads or stages into stage `t` (`keys_walk`, `makes_keys`, or stage-reusing `reduces && !dedicated_dq`).
    // Bias-only and non-stage-reusing `dq_only` passes release stage `t` immediately after `S_t`+`dP_t`.
    let post_sm_uses_stage = keys_walk || makes_keys || (reduces && !dedicated_dq);
    let overlapped_next = spec.stages >= 3
        && post_sm_uses_stage
        && !two_walk_wide
        && !spec.surface.delta
        && !spec.surface.orders_band_grads()
        && !(spec.surface.deterministic && surface::bias_sums_columns(spec))
        && spec.most_tiles() >= 2;
    let consumer_bar = format!("barrier.sync 1, {consumer_threads};");

    // Keep WGMMA virtual accumulator banks strictly disjoint per N-width (and disjoint from `%f_s`/`%f_dp`):
    // aliasing smaller and larger WGMMA tuples on overlapping virtual register names triggers `ptxas` `C7511`
    // and serializes every `HGMMA` 1:1 with `WARPGROUP.DEPBAR`, while disjoint virtual banks with non-overlapping
    // live ranges share the exact same physical registers at zero spill cost.
    let dk_bank = |len: u32| {
        if dk_overlap.is_some() {
            "%f_dk".to_string()
        } else {
            part_bank_prefix("%f_dk", &d_parts, len, true)
        }
    };
    let dv_bank = |len: u32| {
        if dv_overlap.is_some() {
            "%f_dv".to_string()
        } else {
            part_bank_prefix("%f_dv", &v_parts, len, true)
        }
    };
    let dq_bank = |len: u32| -> String {
        if keys_walk {
            if dk_overlap.is_some() {
                "%f_dq".to_string()
            } else {
                part_bank_prefix("%f_dq", &d_parts, len, true)
            }
        } else {
            format!("%f_dq{len}_")
        }
    };

    let mut body: Vec<String> = Vec::with_capacity(384);
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.extend([
        "mov.u32 %r_tid, %tid.x;".into(),
        "shr.u32 %r_wg, %r_tid, 7;".into(),
        "and.b32 %r_lane, %r_tid, 31;".into(),
        "setp.eq.u32 %p_w0, %r_tid, 0;".into(),
        "mov.u64 %rd_smem, smem_buf;".into(),
        "cvt.u32.u64 %r_smem32, %rd_smem;".into(),
    ]);
    emit_ticket(&mut body, spec, ticket_off);
    let hopper_causal_remap = if keys_walk {
        spec.walk_mask() == AttentionMask::Causal && spec.surface.spans.is_none()
    } else {
        can_causal_bwd_grid_remap(spec)
    };
    body.extend([
        "ld.param.u32 %r_seq_q, [seq_q];".into(),
        "ld.param.u32 %r_seq_kv, [seq_kv];".into(),
    ]);
    if keys_walk {
        if hopper_causal_remap {
            surface::emit_causal_tile_outer_remap_banded(&mut body, 1, 1, true, "%r_q", dq_causal_l2_band(spec));
            body.push(format!("mul.lo.u32 %r_q, %r_q, {};", spec.tile_tokens()));
        } else {
            emit_bwd_dq_q_origin(&mut body, spec);
        }
    } else if hopper_causal_remap {
        surface::emit_causal_tile_outer_remap_banded(&mut body, 1, 1, false, "%r_bid_kv_blk", bwd_causal_l2_band(spec, 1));
        body.push(format!("mul.lo.u32 %r_kv_base, %r_bid_kv_blk, {};", spec.block_kv));
    } else {
        body.extend([
            format!("mov.u32 %r_bid_kv_blk, {};", grid_axis(spec, 'x')),
            format!("mul.lo.u32 %r_kv_base, %r_bid_kv_blk, {};", spec.block_kv),
        ]);
    }
    if keys_walk {
        if hopper_causal_remap {
            surface::emit_query_heads_on(&mut body, spec, "%r_cg_y", "%r_cg_z");
        } else {
            surface::emit_query_heads(&mut body, spec);
        }
    } else if hopper_causal_remap {
        surface::emit_backward_heads_on(&mut body, spec, "%r_cg_y", "%r_cg_z");
    } else {
        surface::emit_backward_heads(&mut body, spec);
    }
    surface::emit_span_pointers(&mut body, spec);
    body.extend([
        format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {kv_bar_off}], 1;"),
    ]);
    for stage in 0..spec.stages {
        body.push(format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {}], 1;", full_bars_off + stage * 8));
        body.push(format!(
            "@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {}], {consumer_threads};",
            empty_bars_off + stage * 8
        ));
    }
    if cache_key_ids {
        let bkv = spec.block_kv;
        body.extend([
            format!("setp.lt.u32 %p_done, %r_tid, {bkv};"),
            "@!%p_done bra L_HKID_DONE;".into(),
            "add.u32 %r_sf_kid, %r_kv_base, %r_tid;".into(),
            "min.u32 %r_sf_kid, %r_sf_kid, %r_sf_kv_last;".into(),
            "mul.wide.u32 %rd_sf, %r_sf_kid, 4;".into(),
            "add.u64 %rd_sf_ptr, %rd_sf_kids, %rd_sf;".into(),
            "ld.global.u32 %r_sf_kid, [%rd_sf_ptr];".into(),
            "shl.b32 %r_sf_a, %r_tid, 2;".into(),
            "add.u32 %r_sf_a, %r_smem32, %r_sf_a;".into(),
            format!("st.shared.u32 [%r_sf_a + {HOPPER_KEY_IDS_OFF}], %r_sf_kid;"),
        ]);
        if cache_key_ids_red {
            // `bkv` is a multiple of 32 (`<= threads`), so every warp `0..bkv/32` is full and converged;
            // store per-warp `(min_doc, max_doc)` before the existing `bar.sync 0` for uniform-doc fast paths.
            body.extend([
                "mov.u32 %r_sf_lo, %r_sf_kid;".into(),
                "mov.u32 %r_sf_hi, %r_sf_kid;".into(),
            ]);
            for lanes in [16u32, 8, 4, 2, 1] {
                body.extend([
                    format!("shfl.sync.bfly.b32 %r_sf_a, %r_sf_lo, {lanes}, 31, 0xffffffff;"),
                    "min.s32 %r_sf_lo, %r_sf_lo, %r_sf_a;".into(),
                    format!("shfl.sync.bfly.b32 %r_sf_a, %r_sf_hi, {lanes}, 31, 0xffffffff;"),
                    "max.s32 %r_sf_hi, %r_sf_hi, %r_sf_a;".into(),
                ]);
            }
            body.extend([
                "setp.eq.u32 %p_done, %r_lane, 0;".into(),
                "shr.u32 %r_sf_t, %r_tid, 5;".into(),
                "shl.b32 %r_sf_t, %r_sf_t, 3;".into(),
                "add.u32 %r_sf_t, %r_smem32, %r_sf_t;".into(),
                format!("@%p_done st.shared.v2.b32 [%r_sf_t + {HOPPER_KEY_IDS_RED_OFF}], {{%r_sf_lo, %r_sf_hi}};"),
            ]);
        }
        body.push("L_HKID_DONE:".into());
    }
    body.extend([
        "fence.proxy.async.shared::cta;".into(),
        "bar.sync 0;".into(),
    ]);
    emit_tile_count(&mut body, spec, threads, slots_off);

    // ============================================================================================
    // Role split: WG 0 = dedicated TMA producer (`setmaxnreg.dec`), WGs 1..=C = consumers (`inc`).
    // ============================================================================================
    body.extend([
        "setp.eq.u32 %p_prod, %r_wg, 0;".into(),
        "@!%p_prod bra L_H_CONSUMER;".into(),
        format!("setmaxnreg.dec.sync.aligned.u32 {prod_dec_regs};"),
        "setp.lt.u32 %p_prod, %r_tid, 32;".into(),
        "@!%p_prod bra L_H_PROD_EXIT;".into(),
        format!("add.u32 {held_first}, %r_smem32, {held_off};"),
        format!("add.u32 {held_second}, %r_smem32, {};", held_off + held_a),
    ]);
    // Load held K/V (two 64-row halves when `kv_split`, else single tile) or held Q/dO (`keys_walk`) from one
    // converged elected lane of warp 0, keeping Producer WG 0 well inside its 32-register budget.
    if keys_walk {
        let grad = grad_tile(spec).0;
        let held_q_bytes = spec.dtype.checked_tile_bytes(spec.block_q * head_cols).unwrap_or(0)
            + grad.checked_tile_bytes(spec.block_q * value_cols).unwrap_or(0);
        emit_elected_tma_issue(&mut body, "%p_done", "L_HP_HELD_DONE", true, |body| {
            body.extend([
                "mov.u64 %rd_tmap_q, tmap_q;".into(),
                "cvta.param.u64 %rd_tmap_q, %rd_tmap_q;".into(),
                "mov.u64 %rd_tmap_do, tmap_do;".into(),
                "cvta.param.u64 %rd_tmap_do, %rd_tmap_do;".into(),
                format!("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_smem32 + {kv_bar_off}], {held_q_bytes};"),
            ]);
            for (slot, map, dtype, width) in [
                ("%r_q_addr", "%rd_tmap_q", spec.dtype, head_cols),
                ("%r_do_addr", "%rd_tmap_do", grad, value_cols),
            ] {
                emit_tma_tile_atoms(
                    body,
                    dtype,
                    effective_local_swizzle(dtype, width, spec.swizzle),
                    width,
                    spec.block_q,
                    slot,
                    map,
                    surface::tile_rows(spec, "%r_q", "%r_bid_bh", "%r_q_head"),
                    &format!("%r_smem32 + {kv_bar_off}"),
                );
            }
        });
        if !skip_bits {
            body.extend([
                "bar.warp.sync 0xffffffff;".into(),
                "elect.sync _|%p_prod, 0xffffffff;".into(),
                "@!%p_prod bra L_H_PROD_EXIT;".into(),
            ]);
        }
        emit_tma_desc(&mut body, "%rd_tmap_k", "tmap_k");
        emit_tma_desc(&mut body, "%rd_tmap_v", "tmap_v");
    } else {
        emit_elected_tma_issue(&mut body, "%p_done", "L_HP_HELD_DONE", true, |body| {
            emit_tma_desc(body, "%rd_tmap_k", "tmap_k");
            emit_tma_desc(body, "%rd_tmap_v", "tmap_v");
            body.push(format!(
                "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%r_smem32 + {kv_bar_off}], {kv_tx_bytes};"
            ));
            let emit_held_kv = |body: &mut Vec<String>, k_slot: &str, v_slot: &str, kv_row: &str, rows: u32| {
                for (slot, map, width, swz) in [
                    (k_slot, "%rd_tmap_k", head_cols, d_swizzle),
                    (v_slot, "%rd_tmap_v", value_cols, v_swizzle),
                ] {
                    emit_tma_tile_atoms(
                        body,
                        spec.dtype,
                        swz,
                        width,
                        rows,
                        slot,
                        map,
                        surface::tile_rows(spec, kv_row, "%r_bid_kv", "%r_kv_head"),
                        &format!("%r_smem32 + {kv_bar_off}"),
                    );
                }
            };
            if kv_split {
                emit_held_kv(body, "%r_k_addr", "%r_v_addr", "%r_kv_base", 64);
                body.extend([
                    "add.u32 %r_kv_hi, %r_kv_base, 64;".into(),
                    format!("add.u32 %r_k_hi, %r_k_addr, {raw_k_half};"),
                    format!("add.u32 %r_v_hi, %r_v_addr, {raw_v_half};"),
                ]);
                emit_held_kv(body, "%r_k_hi", "%r_v_hi", "%r_kv_hi", 64);
            } else {
                emit_held_kv(body, "%r_k_addr", "%r_v_addr", "%r_kv_base", spec.block_kv);
            }
        });
        if !skip_bits {
            body.extend([
                "bar.warp.sync 0xffffffff;".into(),
                "elect.sync _|%p_prod, 0xffffffff;".into(),
                "@!%p_prod bra L_H_PROD_EXIT;".into(),
            ]);
        }
        emit_tma_desc(&mut body, "%rd_tmap_q", "tmap_q");
        emit_tma_desc(&mut body, "%rd_tmap_do", "tmap_do");
    }
    let prod_done = if skip_bits {
        "L_H_PROD_SENTINEL"
    } else if two_walk_wide {
        "L_H_PROD_PASS_END"
    } else {
        "L_H_PROD_EXIT"
    };
    body.extend([
        "mov.u32 %r_iter, 0;".into(),
        "mov.u32 %r_stage, 0;".into(),
        "mov.u32 %r_par, 0;".into(),
    ]);
    if two_walk_wide {
        body.extend(["mov.u32 %r_pass, 0;".into(), "L_H_PROD_PASS:".into()]);
    }
    body.extend([
        "mov.u32 %r_qt, 0;".into(),
        "mov.u32 %r_g, 0;".into(),
        "setp.eq.u32 %p_done, %r_q_tiles, 0;".into(),
        format!("@%p_done bra {prod_done};"),
        "L_H_PROD_LOOP:".into(),
        if keys_walk {
            "setp.ge.u32 %p_done, %r_qt, %r_q_tiles;".into()
        } else {
            format!("setp.ge.u32 %p_done, %r_g, {};", spec.bwd_gqa_group())
        },
        format!("@%p_done bra {prod_done};"),
    ]);
    let hopper_walk_order = TileWalkOrder::of(spec);
    emit_tile_origin_stepped(&mut body, spec, ("%r_qt", "%r_g"), ("%r_load_q", "%r_load_bh", "%r_load_head"), hopper_walk_order);
    let tile_refills = spec
        .most_tiles()
        .saturating_mul(1 + u32::from(two_walk_wide))
        .saturating_add(u32::from(two_walk_wide && skip_bits))
        > spec.stages;
    let sentinel_refills = spec
        .most_tiles()
        .saturating_add(u32::from(skip_bits))
        .saturating_mul(1 + u32::from(two_walk_wide))
        > spec.stages;
    let emit_prod_advance = |body: &mut Vec<String>| {
        if spec.stages == 1 {
            body.extend([
                "setp.ge.u32 %p_wrap, %r_iter, 1;".into(),
                "@%p_wrap xor.b32 %r_par, %r_par, 1;".into(),
            ]);
        } else {
            body.extend([
                "add.u32 %r_stage, %r_stage, 1;".into(),
                format!("setp.eq.u32 %p_wrap, %r_stage, {};", spec.stages),
                "@%p_wrap mov.u32 %r_stage, 0;".into(),
                format!("setp.ge.u32 %p_loads, %r_iter, {};", spec.stages),
                "and.pred %p_wrap, %p_wrap, %p_loads;".into(),
                "@%p_wrap xor.b32 %r_par, %r_par, 1;".into(),
            ]);
        }
        body.push("add.u32 %r_iter, %r_iter, 1;".into());
    };
    if skip_bits {
        // Warp-0 32-lane `spans.bits` check over all 64 query rows (2 passes of 32 lanes) -> zero `bar.sync 0`.
        let words = spec.block_kv / 32;
        body.extend([
            "mov.u32 %r_bt_any, 0;".into(),
            "mul.wide.u32 %rd_bt_wstride, %r_seq_q, 4;".into(),
        ]);
        if keys_walk {
            body.push("shr.u32 %r_bt_w0, %r_load_q, 5;".into());
        } else {
            body.push("shr.u32 %r_bt_w0, %r_kv_base, 5;".into());
        }
        let q_base = if keys_walk { "%r_q" } else { "%r_load_q" };
        for chunk in 0..spec.block_q / 32 {
            body.push(format!("add.u32 %r_bt_q, {q_base}, %r_lane;"));
            if chunk > 0 {
                body.push(format!("add.u32 %r_bt_q, %r_bt_q, {};", chunk * 32));
            }
            body.extend([
                "setp.lt.u32 %p_bt_qok, %r_bt_q, %r_seq_q;".into(),
                "mul.wide.u32 %rd_bt_tmp, %r_bt_w0, %r_seq_q;".into(),
                "cvt.u64.u32 %rd_bt_cur, %r_bt_q;".into(),
                "add.u64 %rd_bt_cur, %rd_bt_cur, %rd_bt_tmp;".into(),
                "shl.b64 %rd_bt_cur, %rd_bt_cur, 2;".into(),
                "add.u64 %rd_bt_cur, %rd_sf_bits, %rd_bt_cur;".into(),
            ]);
            for j in 0..words {
                if j > 0 {
                    body.push("add.u64 %rd_bt_cur, %rd_bt_cur, %rd_bt_wstride;".into());
                }
                body.extend([
                    format!("add.u32 %r_bt_t, %r_bt_w0, {j};"),
                    "setp.lt.u32 %p_bt_ld, %r_bt_t, %r_sf_words;".into(),
                    "and.pred %p_bt_ld, %p_bt_ld, %p_bt_qok;".into(),
                    "mov.u32 %r_bt_v, 0;".into(),
                    "@%p_bt_ld ld.global.u32 %r_bt_v, [%rd_bt_cur];".into(),
                    "or.b32 %r_bt_any, %r_bt_any, %r_bt_v;".into(),
                ]);
            }
        }
        body.extend([
            "setp.ne.u32 %p_bt, %r_bt_any, 0;".into(),
            "vote.sync.ballot.b32 %r_bt_bal, %p_bt, 0xffffffff;".into(),
            "setp.ne.u32 %p_bt, %r_bt_bal, 0;".into(),
            "@!%p_bt bra L_H_PROD_SKIP;".into(),
            "bar.warp.sync 0xffffffff;".into(),
            "elect.sync _|%p_done, 0xffffffff;".into(),
            "@!%p_done bra L_H_PROD_AFTER_TMA;".into(),
        ]);
    }
    body.extend([
        "shl.b32 %r_boff, %r_stage, 3;".into(),
        format!("add.u32 %r_load_bar, %r_smem32, {full_bars_off};"),
        "add.u32 %r_load_bar, %r_load_bar, %r_boff;".into(),
        format!("add.u32 %r_empty_bar, %r_load_bar, {};", empty_bars_off - full_bars_off),
    ]);
    if tile_refills {
        body.extend([
            format!("setp.lt.u32 %p_loads, %r_iter, {};", spec.stages),
            "@%p_loads bra L_H_PROD_ISSUE;".into(),
            "L_H_SPIN_EMPTY:".into(),
            "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_wait, [%r_empty_bar], %r_par;".into(),
            "@!%p_wait bra L_H_SPIN_EMPTY;".into(),
            "L_H_PROD_ISSUE:".into(),
        ]);
    }
    body.extend([
        format!("add.u32 %r_load_slot, %r_smem32, {q_off};"),
        format!("mad.lo.u32 %r_load_slot, %r_stage, {stage_stride}, %r_load_slot;"),
        format!("add.u32 %r_load_do, %r_load_slot, {ring_a};"),
    ]);
    emit_tile_tma_from_origin(
        &mut body,
        spec,
        ["%r_load_slot", "%r_load_do"],
        "%r_load_bar",
        skip_bits.then_some(("%r_stage", stage_meta_off)),
        false,
    );
    if skip_bits {
        body.extend(["L_H_PROD_AFTER_TMA:".into(), "bar.warp.sync 0xffffffff;".into()]);
    }
    emit_prod_advance(&mut body);
    if skip_bits {
        body.push("L_H_PROD_SKIP:".into());
    }
    body.push("add.u32 %r_qt, %r_qt, 1;".into());
    if !keys_walk {
        body.extend([
            "setp.eq.u32 %p_wrap, %r_qt, %r_q_tiles;".into(),
            "@%p_wrap mov.u32 %r_qt, 0;".into(),
            "@%p_wrap add.u32 %r_g, %r_g, 1;".into(),
        ]);
    }
    body.push("bra L_H_PROD_LOOP;".into());
    if skip_bits {
        body.extend([
            "L_H_PROD_SENTINEL:".into(),
            "bar.warp.sync 0xffffffff;".into(),
            "elect.sync _|%p_done, 0xffffffff;".into(),
            format!("@!%p_done bra {};", if two_walk_wide { "L_H_PROD_SENT_DONE" } else { "L_H_PROD_EXIT" }),
            "shl.b32 %r_boff, %r_stage, 3;".into(),
            format!("add.u32 %r_load_bar, %r_smem32, {full_bars_off};"),
            "add.u32 %r_load_bar, %r_load_bar, %r_boff;".into(),
            format!("add.u32 %r_empty_bar, %r_load_bar, {};", empty_bars_off - full_bars_off),
        ]);
        if sentinel_refills {
            body.extend([
                format!("setp.lt.u32 %p_loads, %r_iter, {};", spec.stages),
                "@%p_loads bra L_H_PROD_SENT_WR;".into(),
                "L_H_SPIN_SENT_EMPTY:".into(),
                "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_wait, [%r_empty_bar], %r_par;".into(),
                "@!%p_wait bra L_H_SPIN_SENT_EMPTY;".into(),
                "L_H_PROD_SENT_WR:".into(),
            ]);
        }
        body.extend([
            "add.u32 %r_boff, %r_smem32, %r_boff;".into(),
            format!("st.shared.u32 [%r_boff + {stage_meta_off}], 0xFFFFFFFF;"),
            "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_load_bar];".into(),
        ]);
        if two_walk_wide {
            body.extend(["L_H_PROD_SENT_DONE:".into(), "bar.warp.sync 0xffffffff;".into()]);
            emit_prod_advance(&mut body);
        }
    }
    if two_walk_wide {
        body.extend([
            "L_H_PROD_PASS_END:".into(),
            "add.u32 %r_pass, %r_pass, 1;".into(),
            "setp.lt.u32 %p_done, %r_pass, 2;".into(),
            "@%p_done bra L_H_PROD_PASS;".into(),
        ]);
    }
    body.extend([
        "L_H_PROD_EXIT:".into(),
        "ret;".into(),
    ]);

    // ============================================================================================
    // Consumers (`wg >= 1`): claim derived registers (`setmaxnreg.inc`), re-index `%r_tid` to
    // `0..consumer_threads`, wait on held tiles once, and run the overlapped WGMMA loop.
    // ============================================================================================
    body.extend([
        "L_H_CONSUMER:".into(),
        format!("setmaxnreg.inc.sync.aligned.u32 {cons_inc_regs};"),
    ]);
    if !kv_split {
        body.extend([
            format!("add.u32 {held_first}, %r_smem32, {held_off};"),
            format!("add.u32 {held_second}, %r_smem32, {};", held_off + held_a),
        ]);
    }
    if dedicated_dq {
        body.push(format!("add.u32 %r_dq_buf, %r_smem32, {dq_buf_off};"));
    }
    let f16_ds = uses_f16_ds_scale(spec);
    emit_softcap_constants(&mut body, spec);
    emit_f16_ds_init(&mut body, spec);
    if spec.surface.delta {
        emit_dq_base(&mut body, spec);
    }
    surface::emit_consumer_surface_setup(&mut body, spec);
    body.extend([
        "sub.u32 %r_tid, %r_tid, 128;".into(),
        "shr.u32 %r_warp, %r_tid, 5;".into(),
        "shr.u32 %r_group, %r_lane, 2;".into(),
        "and.b32 %r_col_lane, %r_lane, 3;".into(),
    ]);
    ord_grid.emit(&mut body);
    if q_split {
        body.push("shr.u32 %r_wg_idx, %r_warp, 2;".into());
    }
    body.push("mad.lo.u32 %r_local_q, %r_wrow, 16, %r_group;".into());
    let kv_base_reg = if kv_split && spec.surface.orders_band_grads() {
        // Ordered band-grad helpers (`bwd.rs:10653,18681`) read CTA-wide `%r_kv_base`.
        body.push("mad.lo.u32 %r_wg_kv_base, %r_wcol, 64, %r_kv_base;".into());
        "%r_wg_kv_base"
    } else {
        if kv_split {
            body.push("mad.lo.u32 %r_kv_base, %r_wcol, 64, %r_kv_base;".into());
        }
        "%r_kv_base"
    };
    let emit_kv_split_k_addr = |body: &mut Vec<String>| {
        if kv_split {
            body.extend([
                format!("mad.lo.u32 %r_k_addr, %r_wcol, {raw_k_half}, %r_smem32;"),
                format!("add.u32 %r_k_addr, %r_k_addr, {held_off};"),
            ]);
            if raw_k_half != raw_v_half {
                body.extend([
                    format!("mad.lo.u32 %r_v_addr, %r_wcol, {raw_v_half}, %r_smem32;"),
                    format!("add.u32 %r_v_addr, %r_v_addr, {};", held_off + held_a),
                ]);
            }
        }
    };
    let emit_kv_split_p_addr = |body: &mut Vec<String>| {
        if kv_split {
            body.extend([
                format!("mad.lo.u32 %r_p_addr, %r_wcol, {p_half}, %r_smem32;"),
                format!("add.u32 %r_p_addr, %r_p_addr, {p_off};"),
            ]);
        }
    };
    let zero = |body: &mut Vec<String>, bank: &str, regs: u32| {
        body.extend((0..regs).map(|i| format!("mov.f32 {bank}{i}, 0f00000000;")));
    };
    if keys_walk {
        for &w in &d_widths {
            zero(&mut body, &dq_bank(w), w / 2);
        }
        surface::emit_bias_rows_zero(&mut body, spec);
    } else if makes_keys {
        if two_walk_wide {
            for &w in &v_widths {
                zero(&mut body, &dv_bank(w), w / 2);
            }
        } else {
            for &w in &d_widths {
                zero(&mut body, &dk_bank(w), w / 2);
            }
            for &w in &v_widths {
                zero(&mut body, &dv_bank(w), w / 2);
            }
        }
    }
    // Wait once for held K/V (or Q/dO) to land.
    body.extend([
        "L_H_WAIT_HELD:".into(),
        format!("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_done, [%r_smem32 + {kv_bar_off}], 0;"),
        "@!%p_done bra L_H_WAIT_HELD;".into(),
    ]);
    let convert_halves = |body: &mut Vec<String>, tag: &str| {
        if split {
            body.push(format!("add.u32 {LO_HALF}, %r_do_addr, {half_tile};"));
            emit_halves_tiles_bar(
                body,
                spec,
                ("%r_do_addr", "%r_do_addr", LO_HALF),
                consumer_threads,
                &format!("HP_{tag}"),
                (false, true),
                &consumer_bar,
            );
        }
    };
    if keys_walk {
        emit_two_row_stats_load(&mut body, spec, true, true);
        if fast_softmax && spec.surface.bias.is_none() {
            body.extend(["neg.f32 %f_lse0, %f_lse0;".into(), "neg.f32 %f_lse1, %f_lse1;".into()]);
        }
        convert_halves(&mut body, "HELD");
        for slot in ["0", "1"] {
            surface::emit_row_terms(&mut body, spec, slot);
        }
    }
    // Helper: per-WG barrier (`barrier.sync 2/3, 128`) in `kv_split` mode, else `consumer_bar`.
    let emit_wg_bar = |body: &mut Vec<String>, tag: &str| {
        if kv_split {
            body.extend([
                "setp.eq.u32 %p_part, %r_wcol, 0;".into(),
                format!("@%p_part bra L_H_WGB0_{tag};"),
                "barrier.sync 3, 128;".into(),
                format!("bra L_H_WGBD_{tag};"),
                format!("L_H_WGB0_{tag}:"),
                "barrier.sync 2, 128;".into(),
                format!("L_H_WGBD_{tag}:"),
            ]);
        } else {
            body.push(consumer_bar.clone());
        }
    };
    // Helper: wait for stage `%r_stage` at parity `%r_par`, set `%r_q_addr`/`%r_do_addr` (or `%r_k_addr`/`%r_v_addr`),
    // set tile origin, and compute `%r_empty_bar`.
    let [first_tile, second_tile] = ring_tiles(spec);
    let emit_acquire_stage = |body: &mut Vec<String>, tag: &str, exit_lbl: &str| {
        body.extend([
            "shl.b32 %r_boff, %r_stage, 3;".into(),
            format!("add.u32 %r_q_bar, %r_smem32, {full_bars_off};"),
            "add.u32 %r_q_bar, %r_q_bar, %r_boff;".into(),
        ]);
        if overlapped_next {
            body.push(format!("add.u32 %r_empty_bar, %r_q_bar, {};", empty_bars_off - full_bars_off));
        }
        body.extend([
            format!("L_H_WAIT_{tag}:"),
            "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_wait, [%r_q_bar], %r_par;".into(),
            format!("@!%p_wait bra L_H_WAIT_{tag};"),
        ]);
        if skip_bits {
            let tile_token = if keys_walk { "%r_kv_base" } else { "%r_q" };
            body.extend([
                "add.u32 %r_boff, %r_smem32, %r_boff;".into(),
                format!("ld.shared.u32 {tile_token}, [%r_boff + {stage_meta_off}];"),
                format!("setp.eq.u32 %p_kdone, {tile_token}, 0xFFFFFFFF;"),
                format!("@%p_kdone bra {exit_lbl};"),
            ]);
            if !keys_walk {
                body.push(format!("ld.shared.u32 %r_bid_bh, [%r_boff + {}];", stage_meta_off + 4));
                if spec.reads_rows() {
                    body.extend([
                        format!("mul.lo.u32 %r_q_head, %r_batch, {};", spec.surface.heads),
                        "sub.u32 %r_q_head, %r_bid_bh, %r_q_head;".into(),
                    ]);
                }
            }
        } else if keys_walk {
            body.push(format!("mad.lo.u32 %r_kv_base, %r_kidx, {}, %r_q0;", spec.block_kv));
        } else {
            emit_tile_origin_order(body, spec, "%r_kidx", ("%r_q", "%r_bid_bh", "%r_q_head"), None, hopper_walk_order);
        }
        body.extend([
            format!("add.u32 {first_tile}, %r_smem32, {q_off};"),
            format!("mad.lo.u32 {first_tile}, %r_stage, {stage_stride}, {first_tile};"),
            format!("add.u32 {second_tile}, {first_tile}, {ring_a};"),
        ]);
        if !keys_walk {
            convert_halves(body, tag);
        }
    };
    // Fold constant SMEM offsets into `%r_smem32` for WGMMA descriptors when `!kv_split` (and ring bases when
    // `stages == 1`), keeping up to 7 base-address registers dead across all WGMMA stages.
    let wgmma_q_base: (&str, u32) = if !kv_split && keys_walk {
        ("%r_smem32", held_off)
    } else if !kv_split && spec.stages == 1 {
        ("%r_smem32", q_off)
    } else {
        ("%r_q_addr", 0)
    };
    let wgmma_do_base: (&str, u32) = if !kv_split && keys_walk {
        ("%r_smem32", held_off + held_a)
    } else if !kv_split && spec.stages == 1 {
        ("%r_smem32", q_off + ring_a)
    } else if !keys_walk {
        ("%r_q_addr", ring_a)
    } else {
        (grad_addr, 0)
    };
    let wgmma_dlo_base: (&str, u32) = if !kv_split && keys_walk {
        ("%r_smem32", held_off + held_a + half_tile)
    } else if !kv_split && spec.stages == 1 {
        ("%r_smem32", q_off + ring_a + half_tile)
    } else if !keys_walk {
        ("%r_q_addr", ring_a + half_tile)
    } else {
        (grad_addr, half_tile)
    };
    let wgmma_k_base: (&str, u32) = if !kv_split && !keys_walk {
        ("%r_smem32", held_off)
    } else if !kv_split && spec.stages == 1 {
        ("%r_smem32", q_off)
    } else {
        ("%r_k_addr", 0)
    };
    let wgmma_v_base: (&str, u32) = if !kv_split && !keys_walk {
        ("%r_smem32", held_off + held_a)
    } else if kv_split && raw_k_half == raw_v_half {
        ("%r_k_addr", held_a)
    } else if !kv_split && spec.stages == 1 {
        ("%r_smem32", q_off + ring_a)
    } else {
        ("%r_v_addr", 0)
    };
    let wgmma_p_base: (&str, u32) = if !kv_split { ("%r_smem32", p_off) } else { ("%r_p_addr", 0) };
    let wgmma_ds_base: (&str, u32) = if !kv_split { ("%r_smem32", ds_off) } else { ("%r_p_addr", ds_off - p_off) };
    let emit_issue_s_dp = |body: &mut Vec<String>, tag: &str, with_dp: bool| {
        emit_kv_split_k_addr(body);
        cute::emit_wgmma_fence(body);
        emit_hopper_wgmma_ss_parts(
            body,
            wg_grid,
            &s_parts,
            &format!("HP_S_{tag}"),
            spec.dtype,
            ((wg_q, spec.block_q), wg_kv, head_cols),
            (false, false),
            (d_swizzle, d_swizzle),
            (wgmma_q_base, wgmma_k_base),
            |_| "%f_s".to_string(),
            false,
            false,
            q_wg_a_stride,
            None,
        );
        if with_dp {
            emit_hopper_wgmma_ss_parts(
                body,
                wg_grid,
                &s_parts,
                &format!("HP_DP_{tag}"),
                spec.dtype,
                ((wg_q, spec.block_q), wg_kv, value_cols),
                (false, false),
                (v_swizzle, v_swizzle),
                (wgmma_do_base, wgmma_v_base),
                |_| "%f_dp".to_string(),
                false,
                false,
                do_wg_a_stride,
                split.then_some(half_tile),
            );
        }
    };
    let emit_stage_step = |body: &mut Vec<String>| {
        body.push("add.u32 %r_kidx, %r_kidx, 1;".into());
        if spec.stages == 1 {
            body.push("xor.b32 %r_par, %r_par, 1;".into());
        } else {
            body.extend([
                "add.u32 %r_stage, %r_stage, 1;".into(),
                format!("setp.eq.u32 %p_wrap, %r_stage, {};", spec.stages),
                "@%p_wrap mov.u32 %r_stage, 0;".into(),
                "@%p_wrap xor.b32 %r_par, %r_par, 1;".into(),
            ]);
        }
    };
    let emit_stage_dq_slice = |body: &mut Vec<String>, col0: u32, len: u32, reg_g0: u32, accumulate: bool, bank_width: u32| {
        let bank = dq_bank(bank_width);
        body.extend([
            format!("mul.lo.u32 %r_dq_line0, %r_local_q, {span};"),
            "shr.u32 %r_dq_y, %r_dq_line0, 3;".into(),
            format!("and.b32 %r_dq_y, %r_dq_y, {};", dq_swizzle.tma_xor_mask()),
            "shl.b32 %r_dq_at, %r_col_lane, 3;".into(),
            "xor.b32 %r_dq_y, %r_dq_y, %r_dq_at;".into(),
            format!("add.u32 %r_dq_l0, %r_dq_line0, {dq_stage_base};"),
        ]);
        for g in 0..len / 8 {
            let at = 4 * (col0 + 8 * g);
            let (boxed, in_line) = (at / span * spec.block_q * span, at % span);
            if in_line == 0 {
                body.push("add.u32 %r_dq_at, %r_dq_y, %r_dq_l0;".into());
            } else {
                body.extend([
                    format!("xor.b32 %r_dq_at, %r_dq_y, {in_line};"),
                    "add.u32 %r_dq_at, %r_dq_at, %r_dq_l0;".into(),
                ]);
            }
            for (row_off, row) in [(0u32, 0u32), (8 * span, 2u32)] {
                let off = boxed + row_off;
                let (even, odd) = (
                    format!("{bank}{}", 4 * (reg_g0 + g) + row),
                    format!("{bank}{}", 4 * (reg_g0 + g) + row + 1),
                );
                if accumulate {
                    body.push(format!("ld.shared.v2.f32 {{%f_dq_add0, %f_dq_add1}}, [%r_dq_at + {off}];"));
                    if f16_ds {
                        body.extend([
                            format!("fma.rn.f32 %f_dq_add0, {even}, %f_ds_scale, %f_dq_add0;"),
                            format!("fma.rn.f32 %f_dq_add1, {odd}, %f_ds_scale, %f_dq_add1;"),
                        ]);
                    } else {
                        body.extend([
                            format!("add.f32 %f_dq_add0, {even}, %f_dq_add0;"),
                            format!("add.f32 %f_dq_add1, {odd}, %f_dq_add1;"),
                        ]);
                    }
                    body.push(format!("st.shared.v2.f32 [%r_dq_at + {off}], {{%f_dq_add0, %f_dq_add1}};"));
                } else if f16_ds {
                    body.extend([
                        format!("mul.f32 %f_dq_add0, {even}, %f_ds_scale;"),
                        format!("mul.f32 %f_dq_add1, {odd}, %f_ds_scale;"),
                        format!("st.shared.v2.f32 [%r_dq_at + {off}], {{%f_dq_add0, %f_dq_add1}};"),
                    ]);
                } else {
                    body.push(format!("st.shared.v2.f32 [%r_dq_at + {off}], {{{even}, {odd}}};"));
                }
            }
        }
    };
    let emit_tma_dq_commit = |body: &mut Vec<String>, tag: &str, wait_now: bool| {
        body.extend([
            "fence.proxy.async.shared::cta;".into(),
            consumer_bar.clone(),
            "setp.lt.u32 %p_done, %r_tid, 32;".into(),
        ]);
        emit_elected_tma_issue(body, "%p_done", &format!("L_DQ_REDUCE_{tag}"), false, |body| {
            body.extend(["mov.u64 %rd_tmap_dq, tmap_dq;".into(), "cvta.param.u64 %rd_tmap_dq, %rd_tmap_dq;".into()]);
            let dq_rows = if kv_split && !skip_bits && !keys_walk {
                // Recompute the tile origin on the elected TMA lane in `kv_split` (192+ live accum regs)
                // so `%r_q_head`/`%r_q` stay dead across softmax/WGMMA with 0 B spill under `barrier.sync`,
                // without adding a GQA divide on non-`kv_split` (`q_split` D=64) TMA commits.
                emit_tile_origin_order(
                    body,
                    spec,
                    "%r_kidx",
                    ("%r_dq_y", "%r_dq_l0", "%r_dq_at"),
                    None,
                    hopper_walk_order,
                );
                surface::tile_rows(spec, "%r_dq_y", "%r_dq_l0", "%r_dq_at")
            } else {
                surface::tile_rows(spec, "%r_q", "%r_bid_bh", "%r_q_head")
            };
            emit_tma_tile_atoms_offset(
                body,
                MmaDType::Tf32,
                dq_swizzle,
                head_cols,
                (spec.block_q, spec.block_q, spec.block_q),
                dq_stage_base,
                "%rd_tmap_dq",
                None,
                "",
                dq_rows,
                TmaCopy::ReduceAdd,
            );
            body.push("cp.async.bulk.commit_group;".into());
            if wait_now {
                body.push("cp.async.bulk.wait_group.read 0;".into());
            }
        });
        if wait_now {
            body.push(consumer_bar.clone());
        }
    };
    let emit_tma_dq_wait = |body: &mut Vec<String>, tag: &str| {
        body.push("setp.lt.u32 %p_done, %r_tid, 32;".into());
        emit_elected_tma_issue(body, "%p_done", &format!("L_DQ_WAIT_{tag}"), false, |body| {
            body.push("cp.async.bulk.wait_group.read 0;".into());
        });
        body.push(consumer_bar.clone());
    };
    // Shared `col_split` Hopper `dQ` WGMMA chunk issuer (`dS @ K`), used across overlapping-atom and generic paths.
    let emit_col_dq_wgmma = |body: &mut Vec<String>, first: u32, chunk: u32, b_wg_stride: u32| {
        emit_hopper_wgmma_ss_opt(
            body,
            spec.dtype,
            ((wg_q, spec.block_q), (first, chunk, head_cols), wg_kv),
            (false, true),
            (p_swizzle, d_swizzle),
            (wgmma_ds_base, wgmma_k_base),
            &dq_bank(chunk),
            false,
            true,
            (ds_wg_a_stride, b_wg_stride, None),
        );
    };
    // Shared branchless overlapping-atom `dQ` emitter for non-uniform 2-WG `col_split` (`Dqk = 192`):
    // issues both `dq_cap` WGMMAs unconditionally (zero `C7519`), running `on_chunk` strictly after `wait_group 0`.
    type OnDqChunk<'a> = &'a mut dyn FnMut(&mut Vec<String>, u32, u32, &str);
    let emit_col_split_dq_overlap = |body: &mut Vec<String>, tag: &str, on_chunk: OnDqChunk<'_>| -> bool {
        let Some(len0) = hopper_bwd_col_split_dq_overlap(dk_overlap, &d_parts, dq_cap) else {
            return false;
        };
        let b_atom = tma_atom_bytes(spec.dtype, d_swizzle, head_cols);
        let elem = spec.dtype.checked_tile_bytes(1).unwrap_or(2);
        let c0_stride = len0 * elem / b_atom * wg_kv * b_atom;
        emit_col_dq_wgmma(body, 0, dq_cap, c0_stride);
        cute::emit_wgmma_wait(body, 0);
        wg_grid.emit_parts(body, &[(0, dq_cap), (len0, dq_cap)], &format!("HP_DQ0_{tag}"), |body, first, chunk| {
            on_chunk(body, first, chunk, &format!("{tag}_0_{first}"));
        });
        emit_col_dq_wgmma(body, dq_cap, dq_cap, 0);
        cute::emit_wgmma_wait(body, 0);
        body.extend([
            "setp.ne.u32 %p_part, %r_wcol, 0;".into(),
            format!("@%p_part bra L_HP_DQ1_SKIP_{tag};"),
        ]);
        on_chunk(body, dq_cap, dq_cap, &format!("{tag}_1_{dq_cap}"));
        body.push(format!("L_HP_DQ1_SKIP_{tag}:"));
        true
    };
    let emit_stage_and_reduce_dq = |body: &mut Vec<String>, tag: &str, wait_now: bool| {
        if dedicated_dq {
            // Caller already ran `emit_tma_dq_wait` (ending in `consumer_bar`); fence async->generic before staging.
            body.push("fence.proxy.async.shared::cta;".into());
        } else {
            body.extend(["fence.proxy.async.shared::cta;".into(), consumer_bar.clone()]);
        }
        if col_split {
            // Stage `t` (`%r_q_addr..`) is free after `dV`+`dK` drained; compute chunked `dQ` in its own
            // disjoint per-width virtual bank (`%f_dq{chunk}_*`) directly into its swizzled slice of `%r_q_addr`.
            if !emit_col_split_dq_overlap(
                body,
                &format!("STG_{tag}"),
                &mut |b, first, chunk, _| emit_stage_dq_slice(b, first, chunk, 0, false, chunk),
            ) {
                wg_grid.emit_parts(body, &d_parts, &format!("HP_DQ_{tag}"), |body, first, len| {
                    let mut off = 0u32;
                    while off < len {
                        let chunk = dq_cap.min(len - off);
                        emit_col_dq_wgmma(body, first + off, chunk, 0);
                        cute::emit_wgmma_wait(body, 0);
                        emit_stage_dq_slice(body, first + off, chunk, 0, false, chunk);
                        off += chunk;
                    }
                });
            }
        } else if kv_split && head_cols >= 16 && (head_cols / 2).is_multiple_of(8) {
            // Both consumer WGs combine `dQ` in parallel at 2× SMEM bandwidth:
            // Phase 1: WG 1 stores cols `[0..D/2)`, WG 2 stores cols `[D/2..D)`.
            // Phase 2: WG 1 adds cols `[D/2..D)`, WG 2 adds cols `[0..D/2)`.
            let half = head_cols / 2;
            body.extend([
                "setp.eq.u32 %p_done, %r_wcol, 0;".into(),
                format!("@!%p_done bra L_DQ_P1_WG2_{tag};"),
            ]);
            emit_stage_dq_slice(body, 0, half, 0, false, head_cols);
            body.extend([
                format!("bra L_DQ_P1_END_{tag};"),
                format!("L_DQ_P1_WG2_{tag}:"),
            ]);
            emit_stage_dq_slice(body, half, half, half / 8, false, head_cols);
            body.extend([
                format!("L_DQ_P1_END_{tag}:"),
                consumer_bar.clone(),
                "setp.eq.u32 %p_done, %r_wcol, 0;".into(),
                format!("@!%p_done bra L_DQ_P2_WG2_{tag};"),
            ]);
            emit_stage_dq_slice(body, half, half, half / 8, true, head_cols);
            body.extend([
                format!("bra L_DQ_P2_END_{tag};"),
                format!("L_DQ_P2_WG2_{tag}:"),
            ]);
            emit_stage_dq_slice(body, 0, half, 0, true, head_cols);
            body.push(format!("L_DQ_P2_END_{tag}:"));
        } else if kv_split {
            body.extend([
                "setp.eq.u32 %p_done, %r_wcol, 0;".into(),
                format!("@!%p_done bra L_DQ_WG1_SKIP_{tag};"),
            ]);
            emit_stage_dq_slice(body, 0, head_cols, 0, false, head_cols);
            body.extend([
                format!("L_DQ_WG1_SKIP_{tag}:"),
                consumer_bar.clone(),
                "setp.ne.u32 %p_done, %r_wcol, 0;".into(),
                format!("@!%p_done bra L_DQ_WG2_SKIP_{tag};"),
            ]);
            emit_stage_dq_slice(body, 0, head_cols, 0, true, head_cols);
            body.push(format!("L_DQ_WG2_SKIP_{tag}:"));
        } else {
            emit_stage_dq_slice(body, 0, head_cols, 0, false, head_cols);
        }
        if let Some(rope) = spec.surface.rope_pullback.filter(|back| back.query).map(|back| back.rope) {
            emit_smem_swizzled_dq_rope_in_place(
                body,
                spec,
                rope,
                dq_stage_base,
                dq_swizzle,
                head_cols,
                consumer_threads,
                &consumer_bar,
                tag,
            );
        }
        emit_tma_dq_commit(body, tag, wait_now);
    };
    let emit_hp_dq_chunk = |body: &mut Vec<String>, first_col: u32, chunk_len: u32, tag: &str| {
        let bank = dq_bank(chunk_len);
        let reg = |i: u32| format!("{bank}{i}");
        if let Some(rope) = spec.surface.rope_pullback.filter(|back| back.query).map(|back| back.rope) {
            emit_two_row_fused_rope_write(
                body,
                spec,
                Side::Query,
                rope,
                (first_col, chunk_len),
                "%rd_dq_base",
                ("%r_bid_bh", "%r_q_head"),
                ("%r_seq_q", "%r_q_tok"),
                reg,
                true,
                tag,
            );
        } else {
            emit_two_row_matrix_write_regs(
                body,
                spec,
                Side::Query,
                (spec.head_dim, first_col, chunk_len / 8),
                "%rd_dq_base",
                ("%r_bid_bh", "%r_q_head"),
                ("%r_seq_q", "%r_q_tok"),
                reg,
                true,
                tag,
            );
        }
    };
    let scale_dq = |body: &mut Vec<String>, len: u32, t: &str| {
        if f16_ds {
            let bank = dq_bank(len);
            emit_f16_ds_scale_regs(body, len / 2, |i| format!("{bank}{i}"), "%f_ds_scale", t);
        }
    };
    let emit_dv_wgmma = |body: &mut Vec<String>, tag: &str| {
        let halves: &[(&str, u32)] = if split { &[wgmma_dlo_base, wgmma_do_base] } else { &[wgmma_do_base] };
        for (hi, &half) in halves.iter().enumerate() {
            emit_hopper_wgmma_ss_parts(
                body,
                wg_grid,
                &v_parts,
                &format!("HP_DV_{tag}_{hi}"),
                spec.dtype,
                ((wg_kv_grad, wg_kv_grad), value_cols, spec.block_q),
                (true, true),
                (p_swizzle, v_swizzle),
                (wgmma_p_base, half),
                dv_bank,
                true,
                false,
                kv_wg_a_stride,
                None,
            );
        }
    };
    let emit_issue_dq_dv_dk = |body: &mut Vec<String>, tag: &str| {
        // When `!reduces`, issue `dQ` FIRST so `wgmma.wait_group 2` lets `dQ` global adds overlap with `dV` + `dK`.
        // When `col_split && reduces`, defer chunked `dQ` until `dV`+`dK` finish so `%r_q_addr` can stage `dQ` at 0 extra regs.
        if keys_walk || (adds_dq && !(col_split && reduces)) {
            emit_kv_split_k_addr(body);
            if use_rs_dq {
                emit_hopper_wgmma_rs(
                    body,
                    spec.dtype,
                    (head_cols, wg_kv),
                    d_swizzle,
                    "%r_k_addr",
                    "%r_ds",
                    &dq_bank(head_cols),
                    false,
                );
            } else if keys_walk {
                emit_hopper_wgmma_ss_parts(
                    body,
                    wg_grid,
                    &d_parts,
                    &format!("HP_DQ_{tag}"),
                    spec.dtype,
                    ((wg_q, spec.block_q), head_cols, wg_kv),
                    (false, true),
                    (p_swizzle, d_swizzle),
                    (wgmma_ds_base, wgmma_k_base),
                    dq_bank,
                    true,
                    true,
                    ds_wg_a_stride,
                    None,
                );
            } else {
                if col_split {
                    emit_dq_base(body, spec);
                }
                if !(col_split
                    && emit_col_split_dq_overlap(
                        body,
                        &format!("DIR_{tag}"),
                        &mut |b, first, chunk, sub| {
                            scale_dq(b, chunk, &format!("HP_DQO_{sub}"));
                            emit_hp_dq_chunk(b, first, chunk, &format!("L_HP_DQO_{sub}"));
                        },
                    ))
                {
                    wg_grid.emit_parts(body, &d_parts, &format!("HP_DQ_{tag}"), |body, first, len| {
                        let mut off = 0u32;
                        while off + dq_cap < len {
                            emit_col_dq_wgmma(body, first + off, dq_cap, 0);
                            cute::emit_wgmma_wait(body, 0);
                            scale_dq(body, dq_cap, &format!("HP_DQP_{tag}_{first}_{off}"));
                            emit_hp_dq_chunk(body, first + off, dq_cap, &format!("L_HP_DQP_{tag}_{}_{}", first, off));
                            off += dq_cap;
                        }
                        let last_len = len - off;
                        emit_col_dq_wgmma(body, first + off, last_len, 0);
                        if col_split {
                            // Flush final `dQ` chunk before `dV`/`dK` so its physical registers are dead across the
                            // wide `dV`+`dK` WGMMA pipeline (`D=256` with full surface compiles at 0 B spill).
                            cute::emit_wgmma_wait(body, 0);
                            scale_dq(body, last_len, &format!("HP_DQC_{tag}_{first}"));
                            emit_hp_dq_chunk(body, first + off, last_len, &format!("L_HP_DQ_{tag}_{first}"));
                        }
                    });
                }
            }
        }
        if makes_keys {
            // One unconditional warpgroup fence outside partition branches so every WG (even one whose
            // `v_parts` slice is empty on asymmetric `D > Dv`, e.g. `D=256, Dv=64`) fences any prior
            // register update (such as F16 `dS` scale growth on `%f_dk`) before entering `dV`/`dK` WGMMA.
            cute::emit_wgmma_fence(body);
            if !two_walk_wide {
                emit_dv_wgmma(body, tag);
            }
            emit_hopper_wgmma_ss_parts(
                body,
                wg_grid,
                &d_parts,
                &format!("HP_DK_{tag}"),
                spec.dtype,
                ((wg_kv_grad, wg_kv_grad), head_cols, spec.block_q),
                (true, true),
                (p_swizzle, d_swizzle),
                (wgmma_ds_base, wgmma_q_base),
                dk_bank,
                true,
                false,
                kv_wg_a_stride,
                None,
            );
        }
    };
    let emit_dq_adds = |body: &mut Vec<String>, tag: &str| {
        if !keys_walk && adds_dq && !col_split {
            emit_dq_base(body, spec);
            wg_grid.emit_parts(body, &d_parts, &format!("HP_DQW_{tag}"), |body, first, len| {
                let last_off = ((len - 1) / dq_cap) * dq_cap;
                let last_len = len - last_off;
                scale_dq(body, last_len, &format!("HP_DQW_{tag}_{first}"));
                emit_hp_dq_chunk(body, first + last_off, last_len, &format!("L_HP_DQ_{tag}_{first}"));
            });
        }
    };
    let emit_scale_acc = |body: &mut Vec<String>, scale_reg: &str, tag: &str| {
        if !keys_walk && !makes_keys {
            return;
        }
        let bank_for = |len: u32| if keys_walk { dq_bank(len) } else { dk_bank(len) };
        if d_widths.len() == 1 {
            let w = d_widths[0];
            emit_f16_ds_scale_bank(body, &bank_for(w), w / 2, scale_reg, tag);
        } else {
            wg_grid.emit_parts(body, &d_parts, &format!("HDS_{tag}"), |b, first, len| {
                emit_f16_ds_scale_bank(b, &bank_for(len), len / 2, scale_reg, &format!("{tag}_{first}"));
            });
        }
    };
    let emit_hopper_f16_ds = |body: &mut Vec<String>, ds_count: u32, tag: &str| {
        if !f16_ds {
            return;
        }
        body.push("mov.f32 %f_ds_max, 0f00000000;".into());
        for i in 0..ds_count {
            body.extend([
                format!("abs.f32 %f_ds_tmp, %f_dp{i};"),
                "max.f32 %f_ds_max, %f_ds_max, %f_ds_tmp;".into(),
            ]);
        }
        if kv_split {
            body.extend([
                "mad.lo.u32 %r_ds_w, %r_wcol, 16, %r_smem32;".into(),
                format!("add.u32 %r_ds_w, %r_ds_w, {slots_off};"),
                "and.b32 %r_ds_k, %r_warp, 3;".into(),
            ]);
            emit_f16_ds_reduce_and_grow(
                body,
                "%r_ds_k",
                4,
                "%r_ds_w",
                |b, t| emit_wg_bar(b, t),
                tag,
                |b| emit_scale_acc(b, "%f_ds_inv_step", &format!("HG_{tag}")),
            );
        } else {
            body.push(format!("add.u32 %r_ds_w, %r_smem32, {slots_off};"));
            emit_f16_ds_reduce_and_grow(
                body,
                "%r_warp",
                consumer_threads / 32,
                "%r_ds_w",
                |b, _| b.push(consumer_bar.clone()),
                tag,
                |b| emit_scale_acc(b, "%f_ds_inv_step", &format!("HG_{tag}")),
            );
        }
        emit_f16_ds_scale_bank(body, "%f_dp", ds_count, "%f_ds_inv", &format!("HS_{tag}"));
    };
    let emit_softmax_and_sync = |body: &mut Vec<String>, tag: &str, pass: Pass| {
        if fast_softmax && pass == Pass::Whole {
            // Issue global `LSE`/`D`/`lse_tail` loads BEFORE `wgmma.wait_group 1` so their memory latency
            // hides behind in-flight `S` + `dP` WGMMA execution (same peak live register set as `phase1_p`).
            if !keys_walk {
                emit_two_row_stats_load(body, spec, true, true);
            }
            cute::emit_wgmma_wait(body, 1);
            body.extend([
                "ld.param.f32 %f_scale, [scale_log2e];".into(),
                "add.u32 %r_local_q1, %r_local_q, 8;".into(),
            ]);
            if !cache_key_ids {
                surface::emit_key_ids_pointer(body, spec);
            }
            if kv_split {
                emit_kv_split_p_addr(body);
            } else if spec.makes_key_grads() {
                body.push(format!("add.u32 %r_p_addr, %r_smem32, {p_off};"));
            }
            emit_hopper_bwd_phase1_p(body, spec, p_swizzle, wg_grid, wg_kv, kv_base_reg, cached_key_ids, !keys_walk);
            cute::emit_wgmma_wait(body, 0);
            if kv_split {
                body.push(format!("add.u32 %r_ds_addr, %r_p_addr, {};", ds_off - p_off));
            } else {
                body.push(format!("add.u32 %r_ds_addr, %r_smem32, {ds_off};"));
            }
            emit_hopper_bwd_phase2_ds(body, spec, p_swizzle, wg_grid, wg_kv, use_rs_dq, |b, n| emit_hopper_f16_ds(b, n, tag));
            body.push("fence.proxy.async.shared::cta;".into());
            emit_wg_bar(body, tag);
        } else {
            if !keys_walk {
                emit_two_row_stats_load(body, spec, true, true);
            }
            cute::emit_wgmma_wait(body, 0);
            body.extend([
                "ld.param.f32 %f_scale, [scale_log2e];".into(),
                format!("mul.f32 %f_scale_ln, %f_scale, {LN2_F32_HEX};"),
                "add.u32 %r_local_q1, %r_local_q, 8;".into(),
            ]);
            if !cache_key_ids {
                surface::emit_key_ids_pointer(body, spec);
            }
            if kv_split {
                emit_kv_split_p_addr(body);
                body.push(format!("add.u32 %r_ds_addr, %r_p_addr, {};", ds_off - p_off));
            } else {
                body.extend([
                    format!("add.u32 %r_p_addr, %r_smem32, {p_off};"),
                    format!("add.u32 %r_ds_addr, %r_smem32, {ds_off};"),
                ]);
            }
            let stage_bar = if kv_split { "" } else { consumer_bar.as_str() };
            emit_two_row_bwd_p_and_ds_stage_bar(
                body,
                spec,
                true,
                p_swizzle,
                wg_grid,
                ord_grid,
                pass,
                wg_kv,
                kv_base_reg,
                stage_bar,
                &consumer_bar,
                Some((band_off, band_orig_off)),
                cached_key_ids,
                |b, n| emit_hopper_f16_ds(b, n, tag),
            );
            if !spec.surface.delta && use_rs_dq && pass.keys() {
                emit_hopper_pack_rs(body, spec.dtype, wg_kv, "%f_dp", "%r_ds");
            }
            if !spec.surface.delta && kv_split {
                emit_wg_bar(body, tag);
            }
        }
    };

    body.extend([
        "mov.u32 %r_kidx, 0;".into(),
        "mov.u32 %r_stage, 0;".into(),
        "mov.u32 %r_par, 0;".into(),
    ]);
    if overlapped_next {
        // Non-draining cross-iteration overlapped pipeline (stages >= 2, including split_grads, 2-pass dQ/dKV, and skip_bits):
        // Prologue acquires tile 0 and issues `S_0` + `dP_0`; each iteration overlaps `P_t` with `dP_t`,
        // `dQ_t` adds/TMA-reduce with `dV_t`+`dK_t`, and `S_{t+1}`+`dP_{t+1}` with draining `dV_t`+`dK_t` (or `dQ_t`).
        let s_dp_groups = 2u32;
        let kv_groups = if makes_keys { if split { 3u32 } else { 2u32 } } else { 0u32 };
        if !skip_bits {
            body.extend([
                "setp.ge.u32 %p_kdone, %r_kidx, %r_tiles;".into(),
                "@%p_kdone bra L_H_BWD_EPILOGUE;".into(),
            ]);
        }
        emit_acquire_stage(&mut body, "FIRST", "L_H_BWD_EPILOGUE");
        emit_issue_s_dp(&mut body, "FIRST", true);
        body.push("L_H_OV_STEP:".into());
        emit_softmax_and_sync(&mut body, "OV", Pass::Whole);
        emit_issue_dq_dv_dk(&mut body, "OV");
        if reduces && !dedicated_dq {
            // Stage-reuse fallback (e.g. `D=256` `col_split`): drain `dV`+`dK`, stage `dQ_t` into `%r_q_addr`,
            // fire TMA bulk reduce asynchronously, overlap with `S_{t+1}` + `dP_{t+1}`, then wait before releasing stage `t`.
            cute::emit_wgmma_wait(&mut body, 0);
            emit_stage_and_reduce_dq(&mut body, "OV", false);
            body.push("mov.u32 %r_empty_prev, %r_empty_bar;".into());
            emit_stage_step(&mut body);
            if !skip_bits {
                body.extend([
                    "setp.ge.u32 %p_kdone, %r_kidx, %r_tiles;".into(),
                    "@%p_kdone bra L_H_OV_WAIT;".into(),
                ]);
            }
            emit_acquire_stage(&mut body, "NEXT", "L_H_OV_WAIT");
            emit_issue_s_dp(&mut body, "NEXT", true);
            body.push("L_H_OV_WAIT:".into());
            emit_tma_dq_wait(&mut body, "OV");
            body.extend([
                "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_empty_prev];".into(),
                "@!%p_kdone bra L_H_OV_STEP;".into(),
            ]);
        } else {
            if dedicated_dq {
                // Wait ONLY for `dQ_t`, keeping `dV_t` + `dK_t` running in Tensor Cores while
                // staging combined `dQ_t` into dedicated `%r_dq_buf` and firing async TMA bulk reduce.
                cute::emit_wgmma_wait(&mut body, kv_groups);
                emit_tma_dq_wait(&mut body, "REUSE");
                emit_stage_and_reduce_dq(&mut body, "OV", false);
            } else if !keys_walk && adds_dq && !col_split {
                // Wait ONLY for `dQ_t` while `dV_t` and `dK_t` still execute in Tensor Cores.
                cute::emit_wgmma_wait(&mut body, kv_groups);
                emit_dq_adds(&mut body, "OV");
            }
            // `%f_s` and `%f_dp` are free; advance to `t + 1` and issue `S_{t+1}` + `dP_{t+1}` BEFORE draining `dV_t`+`dK_t` (or `dQ_t`).
            body.push("mov.u32 %r_empty_prev, %r_empty_bar;".into());
            emit_stage_step(&mut body);
            if !skip_bits {
                body.extend([
                    "setp.ge.u32 %p_kdone, %r_kidx, %r_tiles;".into(),
                    "@%p_kdone bra L_H_OV_LAST;".into(),
                ]);
            }
            emit_acquire_stage(&mut body, "NEXT", "L_H_OV_LAST");
            emit_issue_s_dp(&mut body, "NEXT", true);
            // Drain prior tile's gradient WGMMAs while `S_{t+1}` + `dP_{t+1}` (and any `dQ_t` TMA reduce) run.
            cute::emit_wgmma_wait(&mut body, s_dp_groups);
            body.push("fence.proxy.async.shared::cta;".into());
            emit_wg_bar(&mut body, "OV_REUSE");
            body.extend([
                "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_empty_prev];".into(),
                "bra L_H_OV_STEP;".into(),
                "L_H_OV_LAST:".into(),
            ]);
            cute::emit_wgmma_wait(&mut body, 0);
            body.push("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_empty_prev];".into());
        }
    } else {
        // Recompute `%r_empty_bar` from `%r_stage` at stage release so it stays dead across WGMMA+softmax.
        let emit_arrive_empty_stage = |body: &mut Vec<String>| {
            body.extend([
                "shl.b32 %r_boff, %r_stage, 3;".into(),
                format!("add.u32 %r_empty_bar, %r_smem32, {empty_bars_off};"),
                "add.u32 %r_empty_bar, %r_empty_bar, %r_boff;".into(),
                "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_empty_bar];".into(),
            ]);
        };
        if two_walk_wide {
            // Pass 0 (`dV` only, accumulating into disjoint `%f_dv*` whose live range ends before Pass 1 zeroes `%f_dk*`).
            body.push("L_H_BWD_VAL_LOOP:".into());
            if !skip_bits {
                body.extend([
                    "setp.ge.u32 %p_kdone, %r_kidx, %r_tiles;".into(),
                    "@%p_kdone bra L_H_BWD_VAL_DONE;".into(),
                ]);
            }
            emit_acquire_stage(&mut body, "VAL", "L_H_BWD_VAL_DONE");
            emit_issue_s_dp(&mut body, "VAL", false);
            emit_softmax_and_sync(&mut body, "VAL", Pass::Values);
            cute::emit_wgmma_fence(&mut body);
            emit_dv_wgmma(&mut body, "VAL");
            cute::emit_wgmma_wait(&mut body, 0);
            body.push("fence.proxy.async.shared::cta;".into());
            emit_wg_bar(&mut body, "VAL_REUSE");
            emit_arrive_empty_stage(&mut body);
            emit_stage_step(&mut body);
            body.extend([
                "bra L_H_BWD_VAL_LOOP;".into(),
                "L_H_BWD_VAL_DONE:".into(),
            ]);
            if skip_bits {
                // Release Pass 0's sentinel stage and advance to Pass 1's starting stage/parity.
                emit_arrive_empty_stage(&mut body);
                emit_stage_step(&mut body);
            }
            body.extend([
                format!("add.u32 %r_kv_row0, {kv_base_reg}, %r_local_q;"),
                "ld.param.u64 %rd_dv_base, [ptr_dv];".into(),
                "cvta.to.global.u64 %rd_dv_base, %rd_dv_base;".into(),
            ]);
            emit_two_row_dv_write_bar_on(&mut body, spec, wg_grid, "%r_wcol", &v_parts, "L_HP", true, dv_overlap_off);
            for &w in &d_widths {
                zero(&mut body, &dk_bank(w), w / 2);
            }
            body.push("mov.u32 %r_kidx, 0;".into());
        }
        body.push("L_H_BWD_LOOP:".into());
        if !skip_bits {
            body.extend([
                "setp.ge.u32 %p_kdone, %r_kidx, %r_tiles;".into(),
                "@%p_kdone bra L_H_BWD_EPILOGUE;".into(),
            ]);
        }
        emit_acquire_stage(&mut body, "STEP", "L_H_BWD_EPILOGUE");
        emit_issue_s_dp(&mut body, "STEP", true);
        emit_softmax_and_sync(&mut body, "STEP", if two_walk_wide { Pass::Keys } else { Pass::Whole });
        if !spec.surface.delta {
            emit_issue_dq_dv_dk(&mut body, "STEP");
            if dedicated_dq {
                cute::emit_wgmma_wait(&mut body, if makes_keys { if split { 3 } else { 2 } } else { 0 });
                emit_tma_dq_wait(&mut body, "REUSE");
                emit_stage_and_reduce_dq(&mut body, "STEP", false);
                if makes_keys {
                    cute::emit_wgmma_wait(&mut body, 0);
                }
            } else if reduces {
                cute::emit_wgmma_wait(&mut body, 0);
                emit_stage_and_reduce_dq(&mut body, "STEP", true);
            } else if !keys_walk && adds_dq && makes_keys && !col_split {
                // Still overlap `dQ` global adds with `dV` + `dK` in Tensor Cores!
                cute::emit_wgmma_wait(&mut body, if split { 3 } else { 2 });
                emit_dq_adds(&mut body, "STEP");
                cute::emit_wgmma_wait(&mut body, 0);
            } else {
                cute::emit_wgmma_wait(&mut body, 0);
                emit_dq_adds(&mut body, "STEP");
            }
            if !keys_walk {
                if kv_split {
                    if spec.surface.deterministic && surface::bias_sums_columns(spec) {
                        body.extend([
                            format!("mad.lo.u32 %r_ds_addr, %r_wcol, {p_half}, %r_smem32;"),
                            format!("add.u32 %r_ds_addr, %r_ds_addr, {ds_off};"),
                            "and.b32 %r_wg_tid, %r_tid, 127;".into(),
                        ]);
                    }
                    emit_ordered_columns_bar(
                        &mut body,
                        spec,
                        wg_grid,
                        "%r_ds_addr",
                        false,
                        "HP_WG0",
                        wg_kv,
                        kv_base_reg,
                        "%r_wg_tid",
                        &consumer_bar,
                    );
                } else {
                    if spec.surface.deterministic && surface::bias_sums_columns(spec) {
                        body.push(format!("add.u32 %r_ds_addr, %r_smem32, {ds_off};"));
                    }
                    emit_ordered_columns_bar(
                        &mut body,
                        spec,
                        wg_grid,
                        "%r_ds_addr",
                        wg_grid.cols > 1,
                        "HP",
                        wg_kv,
                        kv_base_reg,
                        "%r_tid",
                        &consumer_bar,
                    );
                }
            }
            body.push("fence.proxy.async.shared::cta;".into());
            emit_wg_bar(&mut body, "STEP_REUSE");
        } else {
            body.push("fence.proxy.async.shared::cta;".into());
        }
        emit_arrive_empty_stage(&mut body);
        emit_stage_step(&mut body);
        body.push("bra L_H_BWD_LOOP;".into());
    }

    body.push("L_H_BWD_EPILOGUE:".into());
    if !keys_walk {
        body.push(format!("add.u32 %r_kv_row0, {kv_base_reg}, %r_local_q;"));
    }
    if dedicated_dq {
        emit_tma_dq_wait(&mut body, "LAST");
    }
    if keys_walk {
        emit_dq_base(&mut body, spec);
    } else if !two_walk_wide {
        emit_gradient_bases(&mut body, spec);
    }
    if f16_ds {
        if keys_walk {
            emit_scale_acc(&mut body, "%f_ds_scale", "HP_OUT_DQ");
        } else if makes_keys {
            emit_scale_acc(&mut body, "%f_ds_scale", "HP_OUT_DK");
        }
    }
    let staged_dk_rope = hopper_bwd_staged_dk_rope(spec, two_walk_wide);
    if keys_walk {
        body.push(format!("add.u32 %r_ds_addr, %r_smem32, {ds_off};"));
        emit_query_grads_out_bar(&mut body, spec, wg_grid, &d_parts, ("%r_ds_addr", held_off), consumer_threads, &consumer_bar, true, dk_overlap_off);
    } else if staged_dk_rope {
        emit_staged_key_grads_out_bar(&mut body, spec, wg_grid, &d_parts, held_off, consumer_threads, &consumer_bar, dk_overlap_off);
    } else if two_walk_wide {
        emit_two_row_dk_write_bar(&mut body, spec, wg_grid, &d_parts, "L_HP", &consumer_bar, true, dk_overlap_off);
    } else {
        emit_two_row_gradient_writes_bar(&mut body, spec, wg_grid, (&d_parts, &v_parts), "L_HP", &consumer_bar, true, (dk_overlap_off, dv_overlap_off));
    }
    super::emit_pdl_exit(&mut body, spec.uses_pdl, Some(&consumer_bar));

    let mut banks = vec![
        PtxRegDecl::bank(PtxType::F32, "%f_s", s_regs),
        PtxRegDecl::bank(PtxType::F32, "%f_dp", s_regs),
    ];
    if makes_keys {
        for &w in &d_widths {
            banks.push(PtxRegDecl::bank(PtxType::F32, dk_bank(w), w / 2));
        }
        for &w in &v_widths {
            banks.push(PtxRegDecl::bank(PtxType::F32, dv_bank(w), w / 2));
        }
    }
    for &w in &dq_widths {
        banks.push(PtxRegDecl::bank(PtxType::F32, dq_bank(w), w / 2));
    }
    if rs_regs > 0 {
        banks.push(PtxRegDecl::bank(PtxType::B32, "%r_ds", rs_regs));
    }

    PtxKernel {
        name: spec.symbol.clone(),
        params: attention_params(spec, true, reduces),
        directives: KernelDirectives {
            reqntid: Some([threads, 1, 1]),
            maxntid: None,
            minnctapersm: Some(1),
            reqnctapercluster: None,
        },
        extern_shared_sym: Some("smem_buf".into()),
        reg_decls: with_query_ring([
            surface::surface_registers(spec, &["0", "1"]),
            halves_registers(spec, consumer_threads),
            f16_ds_registers(spec),
            banks,
            vec![
                PtxRegDecl::named(
                    PtxType::Pred,
                    &["%p_w0", "%p_prod", "%p_done", "%p_in_row", "%p_mask", "%p_m2"],
                ),
                PtxRegDecl::named(
                    PtxType::U32,
                    &[
                        "%r_tid",
                        "%r_wg",
                        "%r_lane",
                        "%r_local_q",
                        "%r_local_kv",
                        "%r_bid_kv_blk",
                        "%r_bid_kv",
                        "%r_bid_bh",
                        "%r_kv_base",
                        "%r_wg_kv_base",
                        "%r_wg_tid",
                        "%r_kv_hi",
                        "%r_k_hi",
                        "%r_v_hi",
                        "%r_iter",
                        "%r_pass",
                        "%r_qt",
                        "%r_g",
                        "%r_empty_bar",
                        "%r_empty_prev",
                        "%r_kv_row0",
                        "%r_kv_col",
                        "%r_kv_tok",
                        "%r_warp",
                        "%r_group",
                        "%r_col_lane",
                        "%r_col_base",
                        "%r_col_cur",
                        "%r_col_b",
                        "%r_row_cur",
                        "%r_local_q1",
                        "%r_q",
                        "%r_q_end",
                        "%r_q_lim",
                        "%r_q_tok",
                        "%r_q_tok1",
                        "%r_win_hi",
                        "%r_seq_q",
                        "%r_seq_kv",
                        "%r_smem32",
                        "%r_k_addr",
                        "%r_v_addr",
                        "%r_q_addr",
                        "%r_do_addr",
                        "%r_p_addr",
                        "%r_ds_addr",
                        "%r_step_a",
                        "%r_step_b",
                        "%r_a_wg",
                        "%r_b_wg",
                        "%r_wg_idx",
                        "%r_p_off",
                        "%r_swz",
                        "%r_dq_line0",
                        "%r_dq_l0",
                        "%r_dq_y",
                        "%r_dq_at",
                        "%r_dq_buf",
                    ],
                ),
                PtxRegDecl::named(PtxType::B32, &["%r_pack"]),
                bwd_tma_u64_regs(&["%rd_tmap_dq", "%rd_desc_a", "%rd_desc_b", "%rd_bh_off", "%rd_out"]),
                PtxRegDecl::named(
                    PtxType::F32,
                    &[
                        "%f_scale",
                        "%f_scale_ln",
                        "%f_cap",
                        "%f_sc_z",
                        "%f_sc_e",
                        "%f_sc_den",
                        "%f_lse0",
                        "%f_lse1",
                        "%f_drow0",
                        "%f_drow1",
                        "%f_tmp",
                        "%f_t",
                        "%f_dcap",
                        "%f_p_val",
                        "%f_ds_val",
                        "%f_dq_add0",
                        "%f_dq_add1",
                    ],
                ),
            ],
            grid_registers().to_vec(),
            surface::causal_grid_remap_registers(hopper_causal_remap),
            if staged_dk_rope { staged_grad_registers() } else { key_walk_registers(spec) },
        ]
        .concat()),
        body: body.into(),
    }
}

/// The parts of a product's columns that a warp grid's column groups take, `(first, len)` each (`WarpGrid::parts`).
type ColumnParts = [(u32, u32)];

/// How a backward CTA's warps cover a product: `rows` warps of 16 rows each in every one of `cols` column groups, warp
/// `w` at row `w % rows` (`%r_wrow`) of column group `w / rows` (`%r_wcol`), each column group taking a part of the
/// product's columns (`WarpGrid::parts`). A Hopper warpgroup is a column group of four warps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct WarpGrid {
    pub rows: u32,
    pub cols: u32,
}

impl WarpGrid {
    /// The grid of a CTA of `threads` threads over a tile of `block_rows` rows (a power of two from 32 on).
    pub(crate) const fn of(block_rows: u32, threads: u32) -> Self {
        let rows = block_rows / 16;
        Self { rows, cols: threads / 32 / rows }
    }

    /// `%r_wrow` and `%r_wcol` of warp `%r_warp`.
    fn emit(self, body: &mut Vec<String>) {
        self.emit_on(body, "%r_wrow", "%r_wcol");
    }

    fn emit_on(self, body: &mut Vec<String>, wrow: &str, wcol: &str) {
        body.extend([
            format!("and.b32 {wrow}, %r_warp, {};", self.rows - 1),
            format!("shr.u32 {wcol}, %r_warp, {};", self.rows.trailing_zeros()),
        ]);
    }

    /// The parts of `n` columns its column groups take, `(first, len)` each, in whole `granule`s, the first the widest
    /// (a part may be empty).
    fn parts(self, n: u32, granule: u32) -> Vec<(u32, u32)> {
        let units = n / granule;
        let mut first = 0;
        (0..self.cols)
            .map(|group| {
                let take = units / self.cols + u32::from(group < units % self.cols);
                let part = (first * granule, take * granule);
                first += take;
                part
            })
            .collect()
    }

    /// Emits `each(body, first, len)` for the part of the columns that each column group takes, under a branch on
    /// `%r_wcol` where there are several (labels from `tag`).
    fn emit_parts(self, body: &mut Vec<String>, parts: &[(u32, u32)], tag: &str, each: impl FnMut(&mut Vec<String>, u32, u32)) {
        self.emit_parts_on(body, "%r_wcol", parts, tag, each);
    }

    fn emit_parts_on(self, body: &mut Vec<String>, wcol: &str, parts: &[(u32, u32)], tag: &str, mut each: impl FnMut(&mut Vec<String>, u32, u32)) {
        if let [(first, len)] = parts {
            each(body, *first, *len);
            return;
        }
        for (group, &(first, len)) in parts.iter().enumerate() {
            if len == 0 {
                continue;
            }
            body.extend([format!("setp.ne.u32 %p_part, {wcol}, {group};"), format!("@%p_part bra L_{tag}_PART{group};")]);
            each(body, first, len);
            body.push(format!("L_{tag}_PART{group}:"));
        }
    }
}

/// The registers of a warp grid's place (`WarpGrid::emit`), its parts' branches and a two-row stage's first key
/// (`emit_two_row_bwd_p_and_ds_stage_bar`).
fn grid_registers() -> [PtxRegDecl; 3] {
    [
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_wrow", "%r_wcol", "%r_kv_wrow", "%r_kv_wcol", "%r_kv_warp_arow",
                "%r_kv_w", "%r_bwd_bal", "%r_fs_col", "%r_fs_atom", "%r_or_at", "%r_or_row",
            ],
        ),
        PtxRegDecl::named(PtxType::Pred, &["%p_part", "%p_or_first"]),
        PtxRegDecl::named(PtxType::F32, &["%f_or_t", "%f_neg_lse0", "%f_neg_lse1"]),
    ]
}

/// The `ldmatrix` lane offsets every `emit_mma_sync_gemm` reads, from `%r_lane` and the warp's row `%r_wrow`.
fn emit_mma_sync_lanes(body: &mut Vec<String>) {
    body.extend([
        // - K-major A x4: row = warp row*16 + (lane & 15), col = (lane & 16) ? 16B : 0B
        "and.b32 %r_lm_arow, %r_lane, 15;".into(),
        "mad.lo.u32 %r_warp_arow, %r_wrow, 16, %r_lm_arow;".into(),
        "and.b32 %r_lm_acol, %r_lane, 16;".into(),
        // - K-major B x2: row = lane & 7, col = ((lane >> 3) & 1) * 16B
        "and.b32 %r_lm_n_row, %r_lane, 7;".into(),
        "shr.u32 %r_lm_bcol, %r_lane, 3;".into(),
        "and.b32 %r_lm_bcol, %r_lm_bcol, 1;".into(),
        "shl.b32 %r_lm_bcol, %r_lm_bcol, 4;".into(),
        // - MN-major A x4.trans: row_in_k = (lane & 7) + ((lane & 16) >> 1), col8_b = ((lane >> 3) & 1) * 16B
        "and.b32 %r_lm_b_row, %r_lane, 7;".into(),
        "and.b32 %r_lm_hi, %r_lane, 16;".into(),
        "shr.u32 %r_lm_hi, %r_lm_hi, 1;".into(),
        "add.u32 %r_lm_b_row, %r_lm_b_row, %r_lm_hi;".into(),
        "mov.u32 %r_lm_col8_b, %r_lm_bcol;".into(),
        // - MN-major B x2.trans: row_in_k = lane & 15
        "mov.u32 %r_lm_b_krow, %r_lm_arow;".into(),
    ]);
}

/// Which instructions form a backward's products.
#[derive(Debug, Clone, Copy)]
pub(super) enum DpFamily {
    /// `tcgen05.mma` into tensor memory, completing the barrier at `bar_off`, with folded SMEM/TMEM offsets.
    Tcgen05 { bar_off: u32, a_off: u32, a_lo_off: u32, b_off: u32, dst_off: u32 },
    Wgmma,
    /// `mma.sync`, its operands from tiles already rounded to TF32 where `staged` (`emit_tf32_round_tile`).
    MmaSync { uses_tma: bool, staged: bool, double_b: bool },
}

/// The product that forms `dP = dO · Vᵀ` of a tile in every backward (`[block_q, block_kv]` over the values' columns),
/// from `dO` at `a` and `V`'s rows at `b` into `dst` (the registers `%f_dp`, or the tensor memory at `dst`).
/// `rime.attention_delta` forms `D` by this same product (instruction, operand roles and order of accumulation over the
/// columns, no wider than its queries) with the rows of `O` in those of `V`: an element is a function of its row of `dO`,
/// its row of `V` and that order alone, whatever the product's width, so a row of `O` that is bitwise one key's values
/// gives that key's `dP` bitwise.
/// A column group's part `(first, len)` of the keys (`WarpGrid::parts`) takes the product's columns `first..first + len`
/// (Blackwell's takes them all).
fn emit_dp_product(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    family: DpFamily,
    (a, b): (&str, &str),
    dst: &str,
    (first, len): (u32, u32),
) {
    let v_swizzle = effective_local_swizzle(spec.dtype, spec.value_cols(), spec.swizzle);
    let (m, n, k) = (spec.block_q, spec.block_kv, spec.value_cols());
    // `dO` is the product's A: on `mma.sync` an fp32 tile of its own swizzle where the gradient arrives in fp32
    // (`grad_tile`), whose halves it takes from registers.
    let (halved, grad_swizzle) = (if spec.surface.split_grads { Halved::A } else { Halved::Neither }, grad_tile(spec).1);
    match family {
        // An fp32 gradient's halves' tiles (`halves_tiled`): `a` the first's, `LO_HALF` (or `a + a_lo_off`)
        // the second's, whose product comes first, one commit for both.
        DpFamily::Tcgen05 { bar_off, a_off, a_lo_off, b_off, dst_off } => {
            let bases: &[SmemPair<'_>] = if spec.surface.split_grads {
                let lo = if a_lo_off > 0 { (a, a_lo_off) } else { (LO_HALF, 0) };
                &[(lo, (b, b_off)), ((a, a_off), (b, b_off))]
            } else {
                &[((a, a_off), (b, b_off))]
            };
            emit_tcgen05_gemm_issue(
                body, spec.dtype, m, n, k, false, false, v_swizzle, v_swizzle,
                bases, (dst, dst_off), "%p_acc_zero", bar_off,
            );
        }
        // An fp32 gradient's halves' tiles (`halves_tiled`): `a` is `dO_hi` and `a + half_tile` is `dO_lo`,
        // fused per K-step via `split_a_delta` to match Hopper backward `dP` accumulation order bitwise.
        DpFamily::Wgmma => {
            let half_tile = align_up(spec.dtype.checked_tile_bytes(m * k).unwrap_or(0), 1024);
            let (wg_q, a_wg_stride) = if m == 128 {
                (64, 64 * tma_atom_bytes(spec.dtype, v_swizzle, k))
            } else {
                (m, 0)
            };
            emit_hopper_wgmma_ss_opt(
                body,
                spec.dtype,
                ((wg_q, m), (first, len, n), k),
                (false, false),
                (v_swizzle, v_swizzle),
                ((a, 0), (b, 0)),
                dst,
                false,
                true,
                (a_wg_stride, 0, spec.surface.split_grads.then_some(half_tile)),
            );
        }
        DpFamily::MmaSync { uses_tma, staged, double_b } => {
            emit_mma_sync_gemm_on(
                body,
                ("%r_wrow", "%r_warp_arow"),
                (spec.dtype, splits_products(spec), halved),
                uses_tma,
                (grad_swizzle, v_swizzle),
                (m, (first, len, n), k),
                (false, false),
                (a, b),
                dst,
                true,
                (staged, staged),
                double_b,
            );
        }
    }
}

/// Emits one complete `mma.sync.aligned.m16n8k16` contraction from SMEM on `%r_wrow`/`%r_warp_arow`.
#[allow(clippy::too_many_arguments)]
fn emit_mma_sync_gemm(
    body: &mut Vec<String>,
    ops: (MmaDType, bool, Halved),
    uses_tma: bool,
    swz: (SwizzleMode, SwizzleMode),
    dims: (u32, (u32, u32, u32), u32),
    majors: (bool, bool),
    bases: (&str, &str),
    acc_prefix: &str,
    zero_acc: bool,
    staged: (bool, bool),
    double_b: bool,
) {
    emit_mma_sync_gemm_on(body, ("%r_wrow", "%r_warp_arow"), ops, uses_tma, swz, dims, majors, bases, acc_prefix, zero_acc, staged, double_b);
}

#[allow(clippy::too_many_arguments)]
fn emit_mma_sync_gemm_on(
    body: &mut Vec<String>,
    (wrow_reg, warp_arow_reg): (&str, &str),
    (dtype, split, halved): (MmaDType, bool, Halved),
    uses_tma: bool,
    (a_swizzle, b_swizzle): (SwizzleMode, SwizzleMode),
    (m_rows, (first, n_cols, tile_n), k_dim): (u32, (u32, u32, u32), u32),
    (a_mn_major, b_mn_major): (bool, bool),
    (a_base_reg, b_base_reg): (&str, &str),
    acc_prefix: &str,
    zero_acc: bool,
    staged: (bool, bool),
    double_b: bool,
) {
    let mk = dtype.mma_sync_k(); // 16 for BF16/F16
    let k_steps = (k_dim / mk).max(1);
    let n_groups = (n_cols / 8).max(1);
    let acc_regs = n_groups * 4;
    if zero_acc {
        for i in 0..acc_regs {
            body.push(format!("mov.f32 {acc_prefix}{i}, 0f00000000;"));
        }
    }
    let (a_tile_rows, a_inner_elems) = if a_mn_major { (k_dim, m_rows) } else { (m_rows, k_dim) };
    let (b_tile_rows, b_inner_elems) = if b_mn_major { (k_dim, tile_n) } else { (tile_n, k_dim) };
    // A halved operand's tile holds fp32 words (`Halved`).
    let (a_words, b_words) = match halved {
        Halved::A => (MmaDType::Tf32, dtype),
        Halved::B => (dtype, MmaDType::Tf32),
        Halved::Neither => (dtype, dtype),
    };
    let a_row_bytes = a_words.checked_tile_bytes(a_inner_elems).unwrap_or(0);
    let b_row_bytes = b_words.checked_tile_bytes(b_inner_elems).unwrap_or(0);
    let a_atom_bytes = tma_atom_bytes(a_words, a_swizzle, a_inner_elems);
    let b_atom_bytes = tma_atom_bytes(b_words, b_swizzle, b_inner_elems);
    let ld_a = cute::CopyAtom::LdMatrix { matrices: 4, transpose: a_mn_major };
    let ld_b = cute::CopyAtom::LdMatrix { matrices: 2, transpose: b_mn_major };
    let ld_b4 = cute::CopyAtom::LdMatrix { matrices: 4, transpose: b_mn_major };

    let tf32 = dtype == MmaDType::Tf32;
    let (elem, mk_bytes) = (dtype.checked_tile_bytes(1).unwrap_or(2), dtype.checked_tile_bytes(mk).unwrap_or(32));
    let a_layout = cute_tile_layout(a_row_bytes, a_swizzle, a_atom_bytes, a_tile_rows, uses_tma);
    let b_layout = cute_tile_layout(b_row_bytes, b_swizzle, b_atom_bytes, b_tile_rows, uses_tma);
    let use_x4_b = !split
        && halved == Halved::Neither
        && !tf32
        && n_groups.is_multiple_of(2)
        && (!b_mn_major || !uses_tma || (b_atom_bytes >= 32 && (first * elem).is_multiple_of(32)));
    let emit_a_x4 = |body: &mut Vec<String>, ks: u32, bank: usize| {
        let k_elem_off = ks * mk;
        let k_byte_off = ks * mk_bytes;
        if a_mn_major {
            body.push(format!("add.u32 %r_row_ld, %r_lm_b_row, {k_elem_off};"));
            body.push(format!("shl.b32 %r_col_ld, {wrow_reg}, 5;"));
            body.push("add.u32 %r_col_ld, %r_col_ld, %r_lm_col8_b;".into());
            emit_composed_place(body, &a_layout, ("%r_ld_a", a_base_reg), ("%r_row_ld", "%r_col_ld", "%r_atom"));
        } else {
            emit_smem_ld_addr(
                body, "%r_ld_a", a_base_reg, warp_arow_reg, "%r_lm_acol",
                a_tile_rows, a_row_bytes, a_atom_bytes, k_byte_off, uses_tma, a_swizzle, "%r_swz",
            );
        }
        let a = if bank == 0 { ["%r_a0", "%r_a1", "%r_a2", "%r_a3"] } else { ["%r_a4", "%r_a5", "%r_a6", "%r_a7"] };
        cute::emit_ldmatrix(body, ld_a, &a, "%r_ld_a");
    };
    let emit_b_x4 = |body: &mut Vec<String>, ks: u32, pair: u32, bank: usize| {
        let k_elem_off = ks * mk;
        let k_byte_off = ks * mk_bytes;
        let n_elem_off = first + pair * 16;
        let n_byte_off = n_elem_off * elem;
        if b_mn_major {
            body.push(format!("add.u32 %r_row_ld, %r_lm_b_krow, {k_elem_off};"));
            emit_smem_ld_addr(
                body, "%r_ld_b", b_base_reg, "%r_row_ld", "%r_lm_acol",
                b_tile_rows, b_row_bytes, b_atom_bytes, n_byte_off, uses_tma, b_swizzle, "%r_swz",
            );
        } else {
            if n_elem_off == 0 {
                body.push("mov.u32 %r_row_ld, %r_lm_b_row;".into());
            } else {
                body.push(format!("add.u32 %r_row_ld, %r_lm_b_row, {n_elem_off};"));
            }
            emit_smem_ld_addr(
                body, "%r_ld_b", b_base_reg, "%r_row_ld", "%r_lm_bcol",
                b_tile_rows, b_row_bytes, b_atom_bytes, k_byte_off, uses_tma, b_swizzle, "%r_swz",
            );
        }
        let b = if bank == 0 { ["%r_b0", "%r_b1", "%r_b2", "%r_b3"] } else { ["%r_b4", "%r_b5", "%r_b6", "%r_b7"] };
        cute::emit_ldmatrix(body, ld_b4, &b, "%r_ld_b");
    };
    let emit_mma_x2 = |body: &mut Vec<String>, a_regs: &str, p: u32, cur_b: usize| {
        let (lo_b, hi_b) = if cur_b == 0 {
            ("{%r_b0, %r_b1}", "{%r_b2, %r_b3}")
        } else {
            ("{%r_b4, %r_b5}", "{%r_b6, %r_b7}")
        };
        for (sub, b_regs) in [(0u32, lo_b), (1u32, hi_b)] {
            let r0 = (p * 2 + sub) * 4;
            let acc_quad = format!("{{{acc_prefix}{r0}, {acc_prefix}{}, {acc_prefix}{}, {acc_prefix}{}}}", r0 + 1, r0 + 2, r0 + 3);
            body.push(dtype.mma_sync_instruction(&acc_quad, a_regs, b_regs, &acc_quad, "%r_zero", "%r_zero"));
        }
    };
    // K-step pipelined `A[ks+1]` + `B[ks+1, 0]` double-buffering across `k_steps` (eliminates cold
    // `ldmatrix` A and B stalls at every `ks` boundary for `S`, `dP`, and `dQ`).
    if use_x4_b && double_b && k_steps > 0 {
        let n_pairs = n_groups / 2;
        let double_a = n_pairs <= 4;
        if double_a {
            emit_a_x4(body, 0, 0);
        }
        emit_b_x4(body, 0, 0, 0);
        for ks in 0..k_steps {
            let cur_a = if double_a { (ks as usize) & 1 } else { 0 };
            if !double_a {
                emit_a_x4(body, ks, 0);
            }
            let a_regs = if cur_a == 0 {
                "{%r_a0, %r_a1, %r_a2, %r_a3}"
            } else {
                "{%r_a4, %r_a5, %r_a6, %r_a7}"
            };
            for p in 0..n_pairs {
                let cur_b = ((ks * n_pairs + p) as usize) & 1;
                if double_a && ks + 1 < k_steps && ((n_pairs >= 2 && p + 2 == n_pairs) || n_pairs == 1) {
                    emit_a_x4(body, ks + 1, cur_a ^ 1);
                }
                if p + 1 < n_pairs {
                    emit_b_x4(body, ks, p + 1, cur_b ^ 1);
                } else if ks + 1 < k_steps {
                    emit_b_x4(body, ks + 1, 0, cur_b ^ 1);
                }
                emit_mma_x2(body, a_regs, p, cur_b);
            }
        }
        return;
    }
    for ks in 0..k_steps {
        if ks > 0 && !double_b && !use_x4_b && n_groups >= 16 {
            body.push("bar.warp.sync 0xffffffff;".into());
        }
        let k_elem_off = ks * mk;
        let k_byte_off = ks * mk_bytes;
        if halved == Halved::A {
            for i in 0..4u32 {
                body.extend([
                    format!("mad.lo.u32 %r_row_ld, {wrow_reg}, 16, %r_group;"),
                    format!("add.u32 %r_row_ld, %r_row_ld, {};", 8 * (i & 1)),
                    "shl.b32 %r_col_ld, %r_col_lane, 1;".into(),
                    format!("add.u32 %r_col_ld, %r_col_ld, {};", k_elem_off + 8 * (i >> 1)),
                ]);
                emit_halved_pair(
                    body,
                    dtype,
                    (&a_layout, a_base_reg, "%r_ld_a"),
                    ("%r_row_ld", "%r_col_ld", a_mn_major),
                    (&format!("%r_a{i}"), &format!("%r_ga{i}")),
                );
            }
        } else if a_mn_major && tf32 {
            for (reg, dk, dm) in [("%r_a0", 0, 0), ("%r_a1", 0, 8), ("%r_a2", 4, 0), ("%r_a3", 4, 8)] {
                body.extend([
                    format!("add.u32 %r_row_ld, %r_col_lane, {};", k_elem_off + dk),
                    format!("mad.lo.u32 %r_col_ld, {wrow_reg}, 16, %r_group;"),
                    format!("add.u32 %r_col_ld, %r_col_ld, {dm};"),
                    format!("mul.lo.u32 %r_col_ld, %r_col_ld, {elem};"),
                ]);
                emit_composed_place(body, &a_layout, ("%r_ld_a", a_base_reg), ("%r_row_ld", "%r_col_ld", "%r_atom"));
                body.push(format!("ld.shared.b32 {reg}, [%r_ld_a];"));
            }
        } else {
            emit_a_x4(body, ks, 0);
        }
        if split {
            emit_tf32_split(body, &["%r_a0", "%r_a1", "%r_a2", "%r_a3"], "%r_sa");
        } else if tf32 && !staged.0 {
            emit_tf32_nearest(body, &["%r_a0", "%r_a1", "%r_a2", "%r_a3"]);
        }
        if use_x4_b {
            let n_pairs = n_groups / 2;
            for p in 0..n_pairs {
                emit_b_x4(body, ks, p, 0);
                emit_mma_x2(body, "{%r_a0, %r_a1, %r_a2, %r_a3}", p, 0);
                if p == 3 && n_pairs >= 8 {
                    body.push("bar.warp.sync 0xffffffff;".into());
                }
            }
            body.push("bar.warp.sync 0xffffffff;".into());
            continue;
        }
        for ng in 0..n_groups {
            let n_elem_off = first + ng * 8;
            let n_byte_off = n_elem_off * elem;
            if halved == Halved::B {
                // `b0`, `b1` the pairs at `(k, n)` `(2t, g)`, `(2t + 8, g)` and the next `k`.
                for j in 0..2u32 {
                    body.extend([
                        "shl.b32 %r_row_ld, %r_col_lane, 1;".into(),
                        format!("add.u32 %r_row_ld, %r_row_ld, {};", k_elem_off + 8 * j),
                        format!("add.u32 %r_col_ld, %r_group, {n_elem_off};"),
                    ]);
                    emit_halved_pair(
                        body,
                        dtype,
                        (&b_layout, b_base_reg, "%r_ld_b"),
                        ("%r_col_ld", "%r_row_ld", b_mn_major),
                        (&format!("%r_b{j}"), &format!("%r_gb{j}")),
                    );
                }
            } else if b_mn_major && tf32 {
                for (reg, dk) in [("%r_b0", 0), ("%r_b1", 4)] {
                    body.extend([
                        format!("add.u32 %r_row_ld, %r_col_lane, {};", k_elem_off + dk),
                        format!("add.u32 %r_col_ld, %r_group, {n_elem_off};"),
                        format!("mul.lo.u32 %r_col_ld, %r_col_ld, {elem};"),
                    ]);
                    emit_composed_place(body, &b_layout, ("%r_ld_b", b_base_reg), ("%r_row_ld", "%r_col_ld", "%r_atom"));
                    body.push(format!("ld.shared.b32 {reg}, [%r_ld_b];"));
                }
            } else if b_mn_major {
                // MN-major B[k_dim, n_cols]: ldmatrix.x2.trans rows = k + (lane & 15), col = ng * 16B.
                body.push(format!("add.u32 %r_row_ld, %r_lm_b_krow, {k_elem_off};"));
                emit_smem_ld_addr(
                    body, "%r_ld_b", b_base_reg, "%r_row_ld", "%r_zero",
                    b_tile_rows, b_row_bytes, b_atom_bytes, n_byte_off, uses_tma, b_swizzle, "%r_swz",
                );
            } else {
                // K-major B[n_cols, k_dim]
                body.push(format!("add.u32 %r_row_ld, %r_lm_n_row, {n_elem_off};"));
                emit_smem_ld_addr(
                    body, "%r_ld_b", b_base_reg, "%r_row_ld", "%r_lm_bcol",
                    b_tile_rows, b_row_bytes, b_atom_bytes, k_byte_off, uses_tma, b_swizzle, "%r_swz",
                );
            }
            if !(b_mn_major && tf32) && halved != Halved::B {
                cute::emit_ldmatrix(body, ld_b, &["%r_b0", "%r_b1"], "%r_ld_b");
            }
            let r0 = ng * 4;
            let [d0, d1, d2, d3] = [0, 1, 2, 3].map(|o| format!("{acc_prefix}{}", r0 + o));
            let acc_quad = format!("{{{d0}, {d1}, {d2}, {d3}}}");
            if split {
                emit_tf32_split(body, &["%r_b0", "%r_b1"], "%r_sb");
                emit_split_products(body, dtype, [&d0, &d1, &d2, &d3]);
            } else if halved != Halved::Neither {
                // The halved operand's `lo` first, then its `hi` onto it.
                let (a_lo, b_lo) = match halved {
                    Halved::A => ("{%r_ga0, %r_ga1, %r_ga2, %r_ga3}", "{%r_b0, %r_b1}"),
                    _ => ("{%r_a0, %r_a1, %r_a2, %r_a3}", "{%r_gb0, %r_gb1}"),
                };
                body.extend([
                    dtype.mma_sync_instruction(&acc_quad, a_lo, b_lo, &acc_quad, "%r_zero", "%r_zero"),
                    dtype.mma_sync_instruction(&acc_quad, "{%r_a0, %r_a1, %r_a2, %r_a3}", "{%r_b0, %r_b1}", &acc_quad, "%r_zero", "%r_zero"),
                ]);
            } else {
                if tf32 && !staged.1 {
                    emit_tf32_nearest(body, &["%r_b0", "%r_b1"]);
                }
                body.push(dtype.mma_sync_instruction(
                    &acc_quad,
                    "{%r_a0, %r_a1, %r_a2, %r_a3}",
                    "{%r_b0, %r_b1}",
                    &acc_quad,
                    "%r_zero",
                    "%r_zero",
                ));
            }
        }
    }
}

/// 2-fragment-per-warp `4x2` KV contraction (`dV += P^T @ dO` and `dK += dS^T @ Q`) for non-TMA 16-bit
/// `block_kv = 128` tiles: each warp owns 32 KV rows (`2 x 16`-row fragments) x `D/2` cols, sharing every
/// `ldmatrix.x4.trans` of `Q`/`dO` across both KV fragments (cutting `Q`/`dO` SMEM reloads 2x, `1.50x` total SMEM
/// reduction on `D=128`) and pipelining BOTH `A_m0[ks+1]`, `A_m1[ks+1]`, and `B[ks+1, 0]` across K steps.
/// Shared double-buffered 2-fragment `mma.sync` contraction loop (`A` frags 0/1 in `%r_a0..3` / `%r_a4..7`,
/// shared `B` double-buffered in `%r_b0..3` / `%r_b4..7`), used by both `emit_mma_sync_gemm_2frag_q` and
/// `emit_mma_sync_gemm_2frag_kv`.
#[allow(clippy::too_many_arguments)]
fn emit_mma_sync_2frag_loop(
    body: &mut Vec<String>,
    dtype: MmaDType,
    k_steps: u32,
    n_pairs: u32,
    half_regs: u32,
    acc_prefix: &str,
    emit_a: impl Fn(&mut Vec<String>, u32, u32),
    emit_b: impl Fn(&mut Vec<String>, u32, u32, usize),
    mut on_pair: impl FnMut(&mut Vec<String>, u32, u32),
) {
    emit_a(body, 0, 0);
    emit_a(body, 0, 1);
    emit_b(body, 0, 0, 0);
    for ks in 0..k_steps {
        for p in 0..n_pairs {
            let cur = ((ks * n_pairs + p) as usize) & 1;
            let (lo_b, hi_b) = if cur == 0 {
                ("{%r_b0, %r_b1}", "{%r_b2, %r_b3}")
            } else {
                ("{%r_b4, %r_b5}", "{%r_b6, %r_b7}")
            };
            if p + 1 < n_pairs {
                emit_b(body, ks, p + 1, cur ^ 1);
                for (sub, b_regs) in [(0u32, lo_b), (1u32, hi_b)] {
                    let r0 = (p * 2 + sub) * 4;
                    let r1 = half_regs + r0;
                    let q0 = format!("{{{acc_prefix}{r0}, {acc_prefix}{}, {acc_prefix}{}, {acc_prefix}{}}}", r0 + 1, r0 + 2, r0 + 3);
                    let q1 = format!("{{{acc_prefix}{r1}, {acc_prefix}{}, {acc_prefix}{}, {acc_prefix}{}}}", r1 + 1, r1 + 2, r1 + 3);
                    body.push(dtype.mma_sync_instruction(&q0, "{%r_a0, %r_a1, %r_a2, %r_a3}", b_regs, &q0, "%r_zero", "%r_zero"));
                    body.push(dtype.mma_sync_instruction(&q1, "{%r_a4, %r_a5, %r_a6, %r_a7}", b_regs, &q1, "%r_zero", "%r_zero"));
                }
            } else {
                if ks + 1 < k_steps {
                    emit_b(body, ks + 1, 0, cur ^ 1);
                }
                for (sub, b_regs) in [(0u32, lo_b), (1u32, hi_b)] {
                    let r0 = (p * 2 + sub) * 4;
                    let q0 = format!("{{{acc_prefix}{r0}, {acc_prefix}{}, {acc_prefix}{}, {acc_prefix}{}}}", r0 + 1, r0 + 2, r0 + 3);
                    body.push(dtype.mma_sync_instruction(&q0, "{%r_a0, %r_a1, %r_a2, %r_a3}", b_regs, &q0, "%r_zero", "%r_zero"));
                }
                if ks + 1 < k_steps {
                    emit_a(body, ks + 1, 0);
                }
                for (sub, b_regs) in [(0u32, lo_b), (1u32, hi_b)] {
                    let r1 = half_regs + (p * 2 + sub) * 4;
                    let q1 = format!("{{{acc_prefix}{r1}, {acc_prefix}{}, {acc_prefix}{}, {acc_prefix}{}}}", r1 + 1, r1 + 2, r1 + 3);
                    body.push(dtype.mma_sync_instruction(&q1, "{%r_a4, %r_a5, %r_a6, %r_a7}", b_regs, &q1, "%r_zero", "%r_zero"));
                }
                if ks + 1 < k_steps {
                    emit_a(body, ks + 1, 1);
                }
            }
            on_pair(body, ks, p);
        }
    }
}

/// Emits batched 32-lane 128B `ld.shared.f32` + `red.global.add.f32` across `chunks` 128B stripes
/// starting at `[%r_sptr + base_s]` into `[%rd_ptr]`.
fn emit_smem_f32_atomic_chunks(body: &mut Vec<String>, base_s: u32, chunks: u32) {
    let regs = ["%f_tmp", "%f_t", "%f_p_val", "%f_ds_val"];
    let mut c0 = 0;
    while c0 < chunks {
        let batch = (chunks - c0).min(4);
        for j in 0..batch {
            let s_off = base_s + (c0 + j) * 128;
            if s_off == 0 {
                body.push(format!("ld.shared.f32 {}, [%r_sptr];", regs[j as usize]));
            } else {
                body.push(format!("ld.shared.f32 {}, [%r_sptr + {s_off}];", regs[j as usize]));
            }
        }
        for j in 0..batch {
            let g_off = (c0 + j) * 128;
            if g_off == 0 {
                body.push(format!("red.global.add.f32 [%rd_ptr], {};", regs[j as usize]));
            } else {
                body.push(format!("red.global.add.f32 [%rd_ptr + {g_off}], {};", regs[j as usize]));
            }
        }
        c0 += batch;
    }
}

/// Single source of truth for `AmpereAdaMmaSync` `4x2`/`2x2` 2-fragment KV backward eligibility (`bwd.rs` + `cost.rs`).
#[allow(clippy::too_many_arguments)]
pub(crate) const fn mma_sync_bwd_kv_2frag_shape(
    uses_tma: bool,
    walks_keys: bool,
    makes_key_grads: bool,
    dtype: MmaDType,
    split_grads: bool,
    has_key_rope: bool,
    threads: u32,
    block_kv: u32,
    head_cols: u32,
    value_cols: u32,
) -> bool {
    !uses_tma
        && !walks_keys
        && makes_key_grads
        && matches!(dtype, MmaDType::Bf16 | MmaDType::F16)
        && !split_grads
        && !has_key_rope
        && ((threads == 256 && block_kv == 128) || (threads == 128 && block_kv == 64))
        && head_cols >= 32
        && value_cols >= 32
        && head_cols.is_multiple_of(32)
        && value_cols.is_multiple_of(32)
}

/// Single source of truth for `AmpereAdaMmaSync` 2-fragment Q-stationary backward surface eligibility
/// (`bwd.rs` + `cost::AttentionCostSurface::from_surface`).
pub(crate) fn mma_sync_bwd_q2f_surface_ok(surface: &AttentionSurface) -> bool {
    !surface.delta
        && !surface.deterministic
        && !surface.bias_grads
        && surface.bias.is_none()
        && surface.spans.is_none()
        && !surface.fill
        && surface.dropout.is_none()
        && surface.rope_pullback.is_none_or(|b| !b.query)
}

/// Single source of truth for `AmpereAdaMmaSync` 2-fragment Q-stationary backward tile/geometry eligibility
/// (`bwd.rs` + `cost.rs`).
#[allow(clippy::too_many_arguments)]
pub(crate) const fn mma_sync_bwd_q_2frag_shape(
    kv_2frag: bool,
    adds_dq: bool,
    dtype: MmaDType,
    stages: u32,
    mask: AttentionMask,
    softcap: bool,
    packed_heads: u32,
    block_q: u32,
    block_kv: u32,
    head_dim: u32,
    head_cols: u32,
    value_dim: u32,
    value_cols: u32,
) -> bool {
    let st2_ok = stages == 2
        && ((block_kv == 128
            && ((block_q == 64 && head_cols == 128 && value_cols == 128)
                || (block_q == 128 && head_cols == 64 && value_cols == 64)
                || (block_q == 64 && head_cols == 64 && value_cols == 64)))
            || (block_kv == 64 && block_q == 64 && head_cols == 64 && value_cols == 64));
    let st1_ok = stages == 1
        && block_q == 64
        && block_kv == 64
        && head_cols == 128
        && value_cols == 128;
    kv_2frag
        && adds_dq
        && matches!(dtype, MmaDType::Bf16)
        && (st2_ok || st1_ok)
        && matches!(mask, AttentionMask::Full | AttentionMask::Causal)
        && !softcap
        && packed_heads <= 1
        && head_dim == head_cols
        && value_dim == value_cols
}

/// Two-fragment Q-stationary `mma.sync` contraction (`S = Q @ K^T`, `dP = dO @ V^T`, `dQ = dS @ K`) matching
/// FlashAttention-2's `2x4` (`64x128`) and `4x2` (`128x128`) warp layouts: each warp owns two 16-row Q fragments
/// (`%r_a0..3`, `%r_a4..7`) sharing every `ldmatrix.x4` B load (`%r_b0..3` / `%r_b4..7`), cutting SMEM reads by
/// `96 KiB/step`, double-buffering `A` and `B` across `k_steps`, and indexing `q_wcol` dynamically so all column
/// warps share one compact instruction body with zero per-warp code duplication.
#[allow(clippy::too_many_arguments)]
fn emit_mma_sync_gemm_2frag_q(
    body: &mut Vec<String>,
    (q_wrow, q_wcol): (&str, &str),
    dtype: MmaDType,
    (block_q, n_cols_per_warp, n_total, k_dim): (u32, u32, u32, u32),
    b_mn_major: bool,
    (a_base_reg, b_base_reg): (&str, &str),
    acc_prefix: &str,
) {
    let elem = dtype.checked_tile_bytes(1).unwrap_or(2);
    let a_row_bytes = k_dim * elem;
    let b_row_bytes = if b_mn_major { n_total * elem } else { k_dim * elem };
    let k_steps = k_dim / 16;
    let n_pairs = n_cols_per_warp / 16;
    let half_regs = n_cols_per_warp / 2;
    for i in 0..(2 * half_regs) {
        body.push(format!("mov.f32 {acc_prefix}{i}, 0f00000000;"));
    }
    body.push(format!("mad.lo.u32 %r_col_ld, {q_wrow}, 32, %r_lm_arow;"));
    if b_mn_major {
        body.extend([
            format!("mul.lo.u32 %r_col_base, {q_wcol}, {};", n_cols_per_warp * elem),
            "add.u32 %r_col_base, %r_col_base, %r_lm_acol;".into(),
        ]);
    } else {
        body.push(format!("mad.lo.u32 %r_col_base, {q_wcol}, {n_cols_per_warp}, %r_lm_b_row;"));
    }
    let emit_a = |body: &mut Vec<String>, ks: u32, frag: u32| {
        if frag == 0 {
            body.push("mov.u32 %r_row_ld, %r_col_ld;".into());
        } else {
            body.push("add.u32 %r_row_ld, %r_col_ld, 16;".into());
        }
        emit_smem_ld_addr(
            body,
            "%r_ld_a",
            a_base_reg,
            "%r_row_ld",
            "%r_lm_acol",
            block_q,
            a_row_bytes,
            a_row_bytes,
            ks * 16 * elem,
            false,
            SwizzleMode::None,
            "%r_swz",
        );
        let a_regs = if frag == 0 { ["%r_a0", "%r_a1", "%r_a2", "%r_a3"] } else { ["%r_a4", "%r_a5", "%r_a6", "%r_a7"] };
        cute::emit_ldmatrix(body, cute::CopyAtom::LdMatrix { matrices: 4, transpose: false }, &a_regs, "%r_ld_a");
    };
    let ld_b4 = cute::CopyAtom::LdMatrix { matrices: 4, transpose: b_mn_major };
    let emit_b = |body: &mut Vec<String>, ks: u32, pair: u32, bank: usize| {
        if b_mn_major {
            let k_off = ks * 16;
            if k_off == 0 {
                body.push("mov.u32 %r_row_ld, %r_lm_b_krow;".into());
            } else {
                body.push(format!("add.u32 %r_row_ld, %r_lm_b_krow, {k_off};"));
            }
            emit_smem_ld_addr(
                body,
                "%r_ld_b",
                b_base_reg,
                "%r_row_ld",
                "%r_col_base",
                k_dim,
                b_row_bytes,
                b_row_bytes,
                pair * 16 * elem,
                false,
                SwizzleMode::None,
                "%r_swz",
            );
        } else {
            let p_off = pair * 16;
            if p_off == 0 {
                body.push("mov.u32 %r_row_ld, %r_col_base;".into());
            } else {
                body.push(format!("add.u32 %r_row_ld, %r_col_base, {p_off};"));
            }
            emit_smem_ld_addr(
                body,
                "%r_ld_b",
                b_base_reg,
                "%r_row_ld",
                "%r_lm_bcol",
                n_total,
                b_row_bytes,
                b_row_bytes,
                ks * 16 * elem,
                false,
                SwizzleMode::None,
                "%r_swz",
            );
        }
        let b_regs = if bank == 0 { ["%r_b0", "%r_b1", "%r_b2", "%r_b3"] } else { ["%r_b4", "%r_b5", "%r_b6", "%r_b7"] };
        cute::emit_ldmatrix(body, ld_b4, &b_regs, "%r_ld_b");
    };
    emit_mma_sync_2frag_loop(body, dtype, k_steps, n_pairs, half_regs, acc_prefix, emit_a, emit_b, |_, _, _| {});
}

#[allow(clippy::too_many_arguments)]
fn emit_mma_sync_gemm_2frag_kv(
    body: &mut Vec<String>,
    wrow_reg: &str,
    dtype: MmaDType,
    (block_q, block_kv, (first, n_cols, d_cols)): (u32, u32, (u32, u32, u32)),
    (a_base_reg, b_base_reg): (&str, &str),
    acc_prefix: &str,
    on_pair: impl FnMut(&mut Vec<String>, u32, u32),
) {
    let elem = dtype.checked_tile_bytes(1).unwrap_or(2);
    let a_row_bytes = block_kv * elem;
    let b_row_bytes = d_cols * elem;
    let k_steps = block_q / 16;
    let n_pairs = n_cols / 16;
    let half_regs = n_cols / 2;
    body.extend([
        format!("shl.b32 %r_col_ld, {wrow_reg}, 6;"),
        "add.u32 %r_col_ld, %r_col_ld, %r_lm_col8_b;".into(),
    ]);
    let emit_a = |body: &mut Vec<String>, ks: u32, frag: u32| {
        let k_off = ks * 16;
        if k_off == 0 {
            body.push("mov.u32 %r_row_ld, %r_lm_b_row;".into());
        } else {
            body.push(format!("add.u32 %r_row_ld, %r_lm_b_row, {k_off};"));
        }
        emit_smem_ld_addr(
            body,
            "%r_ld_a",
            a_base_reg,
            "%r_row_ld",
            "%r_col_ld",
            block_q,
            a_row_bytes,
            a_row_bytes,
            frag * 32,
            false,
            SwizzleMode::None,
            "%r_swz",
        );
        let a_regs = if frag == 0 { ["%r_a0", "%r_a1", "%r_a2", "%r_a3"] } else { ["%r_a4", "%r_a5", "%r_a6", "%r_a7"] };
        cute::emit_ldmatrix(body, cute::CopyAtom::LdMatrix { matrices: 4, transpose: true }, &a_regs, "%r_ld_a");
    };
    let emit_b = |body: &mut Vec<String>, ks: u32, pair: u32, bank: usize| {
        let k_off = ks * 16;
        if k_off == 0 {
            body.push("mov.u32 %r_row_ld, %r_lm_b_krow;".into());
        } else {
            body.push(format!("add.u32 %r_row_ld, %r_lm_b_krow, {k_off};"));
        }
        let n_byte_off = (first + pair * 16) * elem;
        emit_smem_ld_addr(
            body,
            "%r_ld_b",
            b_base_reg,
            "%r_row_ld",
            "%r_lm_acol",
            block_q,
            b_row_bytes,
            b_row_bytes,
            n_byte_off,
            false,
            SwizzleMode::None,
            "%r_swz",
        );
        let b_regs = if bank == 0 { ["%r_b0", "%r_b1", "%r_b2", "%r_b3"] } else { ["%r_b4", "%r_b5", "%r_b6", "%r_b7"] };
        cute::emit_ldmatrix(body, cute::CopyAtom::LdMatrix { matrices: 4, transpose: true }, &b_regs, "%r_ld_b");
    };
    emit_mma_sync_2frag_loop(body, dtype, k_steps, n_pairs, half_regs, acc_prefix, emit_a, emit_b, on_pair);
}

/// Which operand of a 16-bit product is an output gradient in fp32 (`AttentionSurface::split_grads`), its tile of fp32
/// words: its products take its two halves of the call's type (`emit_halved_pair`), `lo`'s first and `hi`'s onto it.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Halved {
    Neither,
    A,
    B,
}

/// Emits the halves of a fragment register's pair of fp32 elements of a halved operand (`Halved`): row `m` of the
/// product's M or N, at `k` and `k + 1`, whose tile `layout` lays out at `base` (`dst` the address) with `k` along its rows
/// where `k_rows`, else along its columns, where the pair is one 8-byte load. `hi` packs the pair's nearest values of
/// `dtype` and `lo` the nearest of what `hi` leaves of each, exact in fp32 (the leading 16 of fp32's 24 bits of a BF16
/// pair, 22 of an F16's). `m` and `k` are registers it overwrites.
fn emit_halved_pair(
    body: &mut Vec<String>,
    dtype: MmaDType,
    (layout, base, dst): (&ComposedLayout, &str, &str),
    (m, k, k_rows): (&str, &str, bool),
    (hi, lo): (&str, &str),
) {
    if k_rows {
        // The pair lies in rows `k` and `k + 1` of column `m`.
        body.push(format!("shl.b32 {m}, {m}, 2;"));
        body.push(format!("mov.u32 %r_gk, {m};"));
        emit_composed_place(body, layout, (dst, base), (k, m, "%r_atom"));
        body.extend([format!("ld.shared.f32 %f_gx0, [{dst}];"), format!("add.u32 {k}, {k}, 1;")]);
        emit_composed_place(body, layout, (dst, base), (k, "%r_gk", "%r_atom"));
        body.push(format!("ld.shared.f32 %f_gx1, [{dst}];"));
    } else {
        body.push(format!("shl.b32 {k}, {k}, 2;"));
        emit_composed_place(body, layout, (dst, base), (m, k, "%r_atom"));
        body.push(format!("ld.shared.v2.f32 {{%f_gx0, %f_gx1}}, [{dst}];"));
    }
    emit_halves(body, dtype, ("%f_gx0", "%f_gx1"), (hi, lo));
}

/// Emits the halves of the fp32 pair `(x0, x1)` (`emit_halved_pair`) into `hi` and `lo`, each two packed elements of
/// `dtype` (`x0` the low): `hi` their nearest values, and `lo` the nearest of what `hi` leaves, which `x0` and `x1` are
/// left holding (`emit_rest_of`).
fn emit_halves(body: &mut Vec<String>, dtype: MmaDType, (x0, x1): (&str, &str), (hi, lo): (&str, &str)) {
    let cvt = if dtype == MmaDType::F16 { "cvt.rn.f16x2.f32" } else { "cvt.rn.bf16x2.f32" };
    body.push(format!("{cvt} {hi}, {x1}, {x0};"));
    emit_rest_of(body, dtype, hi, (x0, x1));
    body.push(format!("{cvt} {lo}, {x1}, {x0};"));
}

/// Emits what the packed pair `hi` of `dtype` leaves of the fp32 pair `(x0, x1)` it is the nearest of, into `x0` and `x1`:
/// exact in fp32.
fn emit_rest_of(body: &mut Vec<String>, dtype: MmaDType, hi: &str, (x0, x1): (&str, &str)) {
    match dtype {
        MmaDType::F16 => body.extend([
            format!("mov.b32 {{%h_gx0, %h_gx1}}, {hi};"),
            "cvt.f32.f16 %f_gh0, %h_gx0;".into(),
            "cvt.f32.f16 %f_gh1, %h_gx1;".into(),
        ]),
        _ => body.extend([
            format!("shl.b32 %r_gk, {hi}, 16;"),
            "mov.b32 %f_gh0, %r_gk;".into(),
            format!("and.b32 %r_gk, {hi}, 0xFFFF0000;"),
            "mov.b32 %f_gh1, %r_gk;".into(),
        ]),
    }
    body.extend([format!("sub.f32 {x0}, {x0}, %f_gh0;"), format!("sub.f32 {x1}, {x1}, %f_gh1;")]);
}

/// Emits the conversion of a step's fp32 output gradient (`src`, `block_q` rows of `value_cols` fp32 words as TMA lands
/// them, `grad_tile`) into its halves' tiles of the call's type at `hi` and `lo` (registers of their addresses), laid out
/// as the call's own gradient's tile is (`halves_tiled`), 8 elements a thread at a time over `threads` threads (each
/// pair's `emit_halves`). Where `meets` says, the CTA meets first, every warpgroup's products done with the halves before,
/// and after the async proxy's fence, so that every product reads them whole; else the caller's own barriers order them.
fn emit_halves_tiles(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    (src, hi, lo): (&str, &str, &str),
    threads: u32,
    tag: &str,
    meets: (bool, bool),
) {
    emit_halves_tiles_bar(body, spec, (src, hi, lo), threads, tag, meets, "bar.sync 0;");
}

#[derive(Clone, Copy)]
enum HalvesMode {
    PerAtom { passes: u32 },
    PerRowSlab { slab_rows: u32, n_slabs: u32 },
    Flat { passes: u32 },
}

impl HalvesMode {
    const fn passes(self) -> u32 {
        match self {
            Self::PerAtom { passes } | Self::Flat { passes } => passes,
            Self::PerRowSlab { .. } => 1,
        }
    }
}

/// Conversion schedule and per-thread register pass count for `emit_halves_tiles_bar`:
/// - `PerAtom` (`num_v_atoms >= 2`): rolled loop over 16-bit TMA atoms, holding `1/n` regs live.
/// - `PerRowSlab` (`num_v_atoms == 1`, `words_atom == halves_atom`, `rows * halves_atom % 1024 == 0`):
///   rolled loop over disjoint whole-row slabs (`1` pass = 8 regs), preventing `ptxas` LICM hoisting
///   across outer backward loops under tight `setmaxnreg` budgets.
/// - `Flat`: unrolled fallback for small/irregular tiles.
fn halves_mode(spec: &AttentionCodegenSpec, threads: u32) -> HalvesMode {
    let (rows, cols) = (spec.block_q, spec.value_cols());
    let (grad, grad_swz) = grad_tile(spec);
    let v_swz = effective_local_swizzle(spec.dtype, cols, spec.swizzle);
    let words_row = grad.checked_tile_bytes(cols).unwrap_or(0);
    let words_atom = tma_atom_bytes(grad, grad_swz, cols);
    let halves_row = spec.dtype.checked_tile_bytes(cols).unwrap_or(0);
    let halves_atom = tma_atom_bytes(spec.dtype, v_swz, cols);
    let num_v_atoms = halves_row.checked_div(halves_atom).unwrap_or(1).max(1);
    let atom_tile_bytes = rows * halves_atom;
    let per_atom = num_v_atoms >= 2
        && (num_v_atoms * atom_tile_bytes).is_multiple_of(1024)
        && words_row == 2 * halves_row
        && (2 * halves_atom).is_multiple_of(words_atom)
        && cols.is_multiple_of(num_v_atoms);
    if per_atom {
        let chunks = rows * (cols / num_v_atoms) / 8;
        return HalvesMode::PerAtom { passes: chunks.div_ceil(threads.max(1)).max(1) };
    }
    let row_chunks = cols / 8;
    if num_v_atoms == 1
        && words_row == 2 * halves_row
        && words_atom == halves_atom
        && atom_tile_bytes.is_multiple_of(1024)
        && row_chunks > 0
        && threads.is_multiple_of(row_chunks)
    {
        let slab_rows = threads / row_chunks;
        if slab_rows > 0 && rows > slab_rows && rows.is_multiple_of(slab_rows) {
            return HalvesMode::PerRowSlab { slab_rows, n_slabs: rows / slab_rows };
        }
    }
    let chunks = rows * cols / 8;
    HalvesMode::Flat { passes: chunks.div_ceil(threads.max(1)).max(1) }
}

fn emit_halves_tiles_bar(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    (src, hi, lo): (&str, &str, &str),
    threads: u32,
    tag: &str,
    (meets_first, meets_after): (bool, bool),
    bar: &str,
) {
    let (rows, cols) = (spec.block_q, spec.value_cols());
    let (grad, grad_swz) = grad_tile(spec);
    let v_swz = effective_local_swizzle(spec.dtype, cols, spec.swizzle);
    let tile = |dtype: MmaDType, swizzle: SwizzleMode| {
        cute_tile_layout(
            dtype.checked_tile_bytes(cols).unwrap_or(0),
            swizzle,
            tma_atom_bytes(dtype, swizzle, cols),
            rows,
            true,
        )
    };
    let (words, halves) = (tile(grad, grad_swz), tile(spec.dtype, v_swz));
    let mode = halves_mode(spec, threads);
    if meets_first {
        body.push(bar.into());
    }
    let emit_convert_chunk = |body: &mut Vec<String>, base: u32| {
        for half in 0..2u32 {
            body.push(format!("mad.lo.u32 %r_hf_col, %r_hf_c, 32, {};", 16 * half));
            emit_composed_place(body, &words, ("%r_hf_addr", src), ("%r_hf_r", "%r_hf_col", "%r_hf_atom"));
            body.push(format!(
                "ld.shared.v4.f32 {{%f_hf{}, %f_hf{}, %f_hf{}, %f_hf{}}}, [%r_hf_addr];",
                4 * half,
                4 * half + 1,
                4 * half + 2,
                4 * half + 3
            ));
        }
        for pair in 0..4u32 {
            emit_halves(
                body,
                spec.dtype,
                (&format!("%f_hf{}", 2 * pair), &format!("%f_hf{}", 2 * pair + 1)),
                (&format!("%r_hf_hi{}", base + pair), &format!("%r_hf_lo{}", base + pair)),
            );
        }
    };
    let emit_read_pass = |body: &mut Vec<String>, pass: u32, chunks: u32, row_chunks: u32, col8_base: Option<&str>, label: &str| {
        body.extend([
            format!("add.u32 %r_hf_c, %r_tid, {};", pass * threads),
            format!("setp.ge.u32 %p_hf, %r_hf_c, {chunks};"),
            format!("@%p_hf bra {label};"),
        ]);
        surface::emit_div_rem_const(body, ("%r_hf_r", "%r_hf_c"), "%r_hf_c", row_chunks);
        if let Some(base_reg) = col8_base {
            body.push(format!("add.u32 %r_hf_c, %r_hf_c, {base_reg};"));
        }
        emit_convert_chunk(body, pass * 4);
        body.push(format!("{label}:"));
    };
    let emit_write_halves = |body: &mut Vec<String>, base: u32| {
        for (at, regs) in [(hi, "%r_hf_hi"), (lo, "%r_hf_lo")] {
            body.push("shl.b32 %r_hf_col, %r_hf_c, 4;".into());
            emit_composed_place(body, &halves, ("%r_hf_addr", at), ("%r_hf_r", "%r_hf_col", "%r_hf_atom"));
            body.push(format!(
                "st.shared.v4.b32 [%r_hf_addr], {{{regs}{}, {regs}{}, {regs}{}, {regs}{}}};",
                base,
                base + 1,
                base + 2,
                base + 3
            ));
        }
    };
    match mode {
    HalvesMode::PerRowSlab { slab_rows, n_slabs } => {
        surface::emit_div_rem_const(body, ("%r_hf_base", "%r_hf_c"), "%r_tid", cols / 8);
        body.extend([
            "mov.u32 %r_hf_k, 0;".into(),
            format!("L_HALVES_R_{tag}:"),
            ".pragma \"nounroll\";".into(),
            format!("mad.lo.u32 %r_hf_r, %r_hf_k, {slab_rows}, %r_hf_base;"),
        ]);
        emit_convert_chunk(body, 0);
        body.push(bar.into());
        emit_write_halves(body, 0);
        body.extend([
            "add.u32 %r_hf_k, %r_hf_k, 1;".into(),
            format!("setp.lt.u32 %p_hf, %r_hf_k, {n_slabs};"),
            format!("@%p_hf bra L_HALVES_R_{tag};"),
        ]);
    }
    HalvesMode::PerAtom { passes } => {
        // Per-atom in-place conversion in a rolled `.pragma "nounroll"` loop over `k in 0..n`:
        // each 16-bit atom occupies two contiguous FP32 atoms `[2k, 2k+2) * atom_tile_bytes`, holding
        // `1/n` live registers and preventing cross-atom address hoisting under tight `setmaxnreg` budgets,
        // followed by minimal in-place block swaps to produce `[hi_0..hi_{n-1}, lo_0..lo_{n-1}]` at `(hi, lo)`.
        let v_atom_bytes = composed_atom_bytes(&halves);
        let num_v_atoms = composed_row_bytes(&halves) / v_atom_bytes;
        let v_atom_cols = cols / num_v_atoms;
        let atom_tile_bytes = rows * v_atom_bytes;
        let atom_chunks = rows * v_atom_cols / 8;
        let single_atom = cute_tile_layout(v_atom_bytes, v_swz, v_atom_bytes, rows, true);
        body.extend([
            "mov.u32 %r_hf_k, 0;".into(),
            format!("L_HALVES_K_{tag}:"),
            ".pragma \"nounroll\";".into(),
            format!("mul.lo.u32 %r_hf_base, %r_hf_k, {};", v_atom_cols / 8),
        ]);
        for pass in 0..passes {
            emit_read_pass(body, pass, atom_chunks, v_atom_cols / 8, Some("%r_hf_base"), &format!("L_HALVES_RD_{tag}_{pass}"));
        }
        body.extend([
            bar.into(),
            format!("mul.lo.u32 %r_hf_base, %r_hf_k, {};", 2 * atom_tile_bytes),
            format!("add.u32 %r_hf_base, {src}, %r_hf_base;"),
        ]);
        for pass in 0..passes {
            let base = pass * 4;
            body.extend([
                format!("add.u32 %r_hf_c, %r_tid, {};", pass * threads),
                format!("setp.ge.u32 %p_hf, %r_hf_c, {atom_chunks};"),
                format!("@%p_hf bra L_HALVES_WR_{tag}_{pass};"),
            ]);
            surface::emit_div_rem_const(body, ("%r_hf_r", "%r_hf_c"), "%r_hf_c", v_atom_cols / 8);
            body.push("shl.b32 %r_hf_col, %r_hf_c, 4;".into());
            emit_composed_place(body, &single_atom, ("%r_hf_addr", "%r_hf_base"), ("%r_hf_r", "%r_hf_col", "%r_hf_atom"));
            body.extend([
                format!(
                    "st.shared.v4.b32 [%r_hf_addr], {{%r_hf_hi{}, %r_hf_hi{}, %r_hf_hi{}, %r_hf_hi{}}};",
                    base,
                    base + 1,
                    base + 2,
                    base + 3
                ),
                format!(
                    "st.shared.v4.b32 [%r_hf_addr + {atom_tile_bytes}], {{%r_hf_lo{}, %r_hf_lo{}, %r_hf_lo{}, %r_hf_lo{}}};",
                    base,
                    base + 1,
                    base + 2,
                    base + 3
                ),
                format!("L_HALVES_WR_{tag}_{pass}:"),
            ]);
        }
        body.extend([
            "add.u32 %r_hf_k, %r_hf_k, 1;".into(),
            format!("setp.lt.u32 %p_hf, %r_hf_k, {num_v_atoms};"),
            format!("@%p_hf bra L_HALVES_K_{tag};"),
        ]);
        // Permute `[hi_0, lo_0, ..., hi_{n-1}, lo_{n-1}]` in-place to `[hi_0..hi_{n-1}, lo_0..lo_{n-1}]`.
        let n = num_v_atoms as usize;
        let mut cur: Vec<usize> = (0..n).flat_map(|k| [k, n + k]).collect();
        let mut swaps: Vec<(usize, usize)> = Vec::new();
        for target in 0..2 * n {
            while cur[target] != target {
                let dst = cur[target];
                swaps.push((target, dst));
                cur.swap(target, dst);
            }
        }
        let vecs = atom_tile_bytes / 16;
        for (si, (a, b)) in swaps.into_iter().enumerate() {
            let off_a = (a as u32) * atom_tile_bytes;
            let off_b = (b as u32) * atom_tile_bytes;
            body.extend([
                bar.into(),
                "mov.u32 %r_hf_c, %r_tid;".into(),
                format!("L_HALVES_SW_{tag}_{si}:"),
                format!("setp.ge.u32 %p_hf, %r_hf_c, {vecs};"),
                format!("@%p_hf bra L_HALVES_SWE_{tag}_{si};"),
                "shl.b32 %r_hf_col, %r_hf_c, 4;".into(),
                format!("add.u32 %r_hf_addr, {src}, %r_hf_col;"),
                format!("ld.shared.v4.b32 {{%r_hf_hi0, %r_hf_hi1, %r_hf_hi2, %r_hf_hi3}}, [%r_hf_addr + {off_a}];"),
                format!("ld.shared.v4.b32 {{%r_hf_lo0, %r_hf_lo1, %r_hf_lo2, %r_hf_lo3}}, [%r_hf_addr + {off_b}];"),
                format!("st.shared.v4.b32 [%r_hf_addr + {off_a}], {{%r_hf_lo0, %r_hf_lo1, %r_hf_lo2, %r_hf_lo3}};"),
                format!("st.shared.v4.b32 [%r_hf_addr + {off_b}], {{%r_hf_hi0, %r_hf_hi1, %r_hf_hi2, %r_hf_hi3}};"),
                format!("add.u32 %r_hf_c, %r_hf_c, {threads};"),
                format!("bra L_HALVES_SW_{tag}_{si};"),
                format!("L_HALVES_SWE_{tag}_{si}:"),
            ]);
        }
    }
    HalvesMode::Flat { passes } => {
        let chunks = rows * cols / 8;
        // Phase 1: read all fp32 chunks out of `src` into per-pass registers before overwriting `src` in-place.
        for pass in 0..passes {
            emit_read_pass(body, pass, chunks, cols / 8, None, &format!("L_HALVES_RD_{tag}_{pass}"));
        }
        // Barrier ensures every thread finished reading fp32 `src` before in-place `(dhi, dlo)` stores begin.
        body.push(bar.into());
        // Phase 2: write packed 16-bit `(dhi, dlo)` halves in-place into `(hi, lo)`.
        for pass in 0..passes {
            body.extend([
                format!("add.u32 %r_hf_c, %r_tid, {};", pass * threads),
                format!("setp.ge.u32 %p_hf, %r_hf_c, {chunks};"),
                format!("@%p_hf bra L_HALVES_WR_{tag}_{pass};"),
            ]);
            surface::emit_div_rem_const(body, ("%r_hf_r", "%r_hf_c"), "%r_hf_c", cols / 8);
            emit_write_halves(body, pass * 4);
            body.push(format!("L_HALVES_WR_{tag}_{pass}:"));
        }
    }
    }
    if meets_after {
        body.extend(["fence.proxy.async.shared::cta;".into(), bar.into()]);
    }
}

/// The second half's address of an fp32 output gradient whose products read its halves from tiles of their own
/// (`halves_tiled`), the first's given: `%r_dlo_addr`.
const LO_HALF: &str = "%r_dlo_addr";

/// The registers of a call's halved output gradient (`Halved`, `emit_halved_pair`), none where it arrives in the call's
/// type.
fn halves_registers(spec: &AttentionCodegenSpec, threads: u32) -> Vec<PtxRegDecl> {
    if !spec.surface.split_grads {
        return Vec::new();
    }
    let passes = halves_mode(spec, threads).passes();
    vec![
        PtxRegDecl::named(PtxType::B32, &["%r_ga0", "%r_ga1", "%r_ga2", "%r_ga3", "%r_gb0", "%r_gb1"]),
        PtxRegDecl::bank(PtxType::B32, "%r_hf_hi", 4 * passes),
        PtxRegDecl::bank(PtxType::B32, "%r_hf_lo", 4 * passes),
        PtxRegDecl::named(PtxType::U32, &["%r_gk", "%r_hf_k", "%r_hf_base", "%r_hf_c", "%r_hf_r", "%r_hf_col", "%r_hf_addr", "%r_hf_atom", "%r_dhi_addr", "%r_dlo_addr"]),
        PtxRegDecl::named(PtxType::Pred, &["%p_hf"]),
        PtxRegDecl::named(PtxType::F32, &["%f_gx0", "%f_gx1", "%f_gh0", "%f_gh1"]),
        PtxRegDecl::bank(PtxType::F32, "%f_hf", 8),
        PtxRegDecl::named(PtxType::B16, &["%h_gx0", "%h_gx1"]),
    ]
}

/// Emits 16-byte `cp.async.cg` load of `[rows, width]` BF16/F16 (`row_bytes` a row in shared memory) from global pointer
/// `src_base_reg`, whose rows of `side` lie `src_row_bytes` apart, of head `bh` (flattened; `head` of batch row `%r_batch`
/// for `[B, S, H, D]`), into SMEM `dst_base_reg` for Ampere/Ada (`!uses_tma`). A row past the sequence is zeros, and so
/// are a row's columns past its head.
#[allow(clippy::too_many_arguments)]
fn emit_cp_async_tile(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    side: Side,
    (row_bytes, src_row_bytes, tile_bytes): (u32, u32, u32),
    threads_per_block: u32,
    src_base_reg: &str,
    heads: (&str, &str),
    seq_reg: &str,
    row_start_reg: &str,
    dst_base_reg: &str,
    tag: &str,
) {
    let tile_rows = tile_bytes.checked_div(row_bytes).unwrap_or(0);
    if row_bytes == src_row_bytes
        && tile_bytes == tile_rows * row_bytes
        && super::can_emit_dense_cp_async(row_bytes, tile_rows, threads_per_block)
    {
        surface::emit_row_address(body, spec, side, "%rd_safe", src_base_reg, ("%r_zero", seq_reg), heads, src_row_bytes);
        super::emit_dense_cp_async_waves(
            body,
            spec,
            side,
            (tile_rows, row_bytes, threads_per_block),
            ("%rd_safe", row_start_reg, seq_reg, dst_base_reg),
            ("%r_lc", "%r_lr", "%r_gr", "%r_off", "%r_sptr", "%r_src_sz", "%p_in"),
        );
        return;
    }
    let vec_stride = threads_per_block * 16;
    let n_vecs = tile_bytes.div_ceil(vec_stride).max(1);
    for v in 0..n_vecs {
        let off = v * vec_stride;
        if off == 0 {
            body.push("mov.u32 %r_off, %r_tid16;".into());
        } else {
            body.push(format!("add.u32 %r_off, %r_tid16, {off};"));
        }
        body.push(format!("setp.lt.u32 %p_v, %r_off, {tile_bytes};"));
        body.push(format!("@!%p_v bra L_SKIP_{tag}_{v};"));
        surface::emit_div_rem_const(body, ("%r_lr", "%r_lc"), "%r_off", row_bytes);
        body.push(format!("add.u32 %r_gr, {row_start_reg}, %r_lr;"));
        body.push(format!("setp.lt.u32 %p_in, %r_gr, {seq_reg};"));
        body.push("selp.u32 %r_gr, %r_gr, 0, %p_in;".into());
        // The tile's columns past a narrower head (`head_cols`) are zeros.
        if row_bytes > src_row_bytes {
            body.extend([format!("setp.lt.u32 %p_col, %r_lc, {src_row_bytes};"), "and.pred %p_in, %p_in, %p_col;".into()]);
        }
        surface::emit_row_address(body, spec, side, "%rd_ptr", src_base_reg, ("%r_gr", seq_reg), heads, src_row_bytes);
        body.push("cvt.u64.u32 %rd_tmp, %r_lc;".into());
        body.push("add.u64 %rd_ptr, %rd_ptr, %rd_tmp;".into());
        crate::codegen::tma::emit_swizzle(body, "%r_off", "%r_swz", crate::codegen::tma::row_bank_swizzle(row_bytes));
        body.push(format!("add.u32 %r_sptr, {dst_base_reg}, %r_off;"));
        body.push("selp.u32 %r_src_sz, 16, 0, %p_in;".into());
        cute::emit_cp_async(
            body,
            cute::CopyAtom::CpAsync { bytes: 16, cache_global: true },
            "%r_sptr",
            "%rd_ptr",
            Some("%r_src_sz"),
        );
        body.push(format!("L_SKIP_{tag}_{v}:"));
    }
}

/// Ampere/Ada (`sm_80`/`sm_86`/`sm_89`) and Blackwell Consumer (`sm_120a`) KV-stationary
/// FlashAttention-2 Backward (`dQ`, `dK`, `dV`) using `mma.sync.aligned.m16n8k16` + `ldmatrix`.
pub(super) fn build_mma_sync_attn_bwd_kernel(
    spec: &AttentionCodegenSpec,
    threads_per_block: u32,
    uses_tma: bool,
) -> PtxKernel {
    let (head_cols, value_cols) = (spec.head_cols(), spec.value_cols());
    let raw_k_tile = spec.dtype.checked_tile_bytes(spec.block_kv * head_cols).unwrap_or(0);
    let raw_v_tile = spec.dtype.checked_tile_bytes(spec.block_kv * value_cols).unwrap_or(0);
    let raw_q_tile = spec.dtype.checked_tile_bytes(spec.block_q * head_cols).unwrap_or(0);
    // The output gradient's tile, of its own words (`grad_tile`): fp32 where it arrives in fp32, which its products halve.
    let (grad, grad_swizzle) = grad_tile(spec);
    let halved = |operand: Halved| if spec.surface.split_grads { operand } else { Halved::Neither };
    let raw_do_tile = grad.checked_tile_bytes(spec.block_q * value_cols).unwrap_or(0);
    let p_bytes = products_tile_bytes(spec);
    // A row of the tiles, and of the heads in memory, which the tiles' columns pass where a head is narrower.
    let row_bytes = spec.dtype.checked_tile_bytes(head_cols).unwrap_or(0);
    let v_row_bytes = spec.dtype.checked_tile_bytes(value_cols).unwrap_or(0);
    let (head_bytes, value_bytes) = (spec.dtype.checked_tile_bytes(spec.head_dim).unwrap_or(0), spec.dtype.checked_tile_bytes(spec.value_dim).unwrap_or(0));
    let grad_rows = (grad.checked_tile_bytes(value_cols).unwrap_or(0), grad.checked_tile_bytes(spec.value_dim).unwrap_or(0));
    // The values' rows in memory: the keys' where the values are their leading columns.
    let v_src_row_bytes = if spec.surface.values_in_key { head_bytes } else { value_bytes };
    let p_swizzle = effective_local_swizzle(spec.dtype, spec.block_kv, spec.swizzle);
    let d_swizzle = effective_local_swizzle(spec.dtype, head_cols, spec.swizzle);
    let v_swizzle = effective_local_swizzle(spec.dtype, value_cols, spec.swizzle);

    let kv_bar_off = 0u32;
    let q_bars_off = 64u32;
    // 8 bytes a warp for the spans' reach.
    let slots_off = q_bars_off + 8 * spec.stages;
    // The tiles the CTA holds (a key tile and its values, or where it walks the keys a query tile and its output
    // gradient, `walks_keys`), its ring's stages of the others, then `dS` (and `P` where it makes `dV`).
    let keys_walk = spec.walks_keys();
    let ((ring_a, ring_b), (held_a, held_b)) = ring_slots(spec);
    let held_off = BwdSkipSmem::of(spec, slots_off, threads_per_block).k_off;
    let (held_first, held_second) = if keys_walk { ("%r_q_addr", "%r_do_addr") } else { ("%r_k_addr", "%r_v_addr") };
    let q_off = held_off + held_a + held_b;
    let p_off = q_off + spec.stages * (ring_a + ring_b);
    let ds_off = if keys_walk { p_off } else { p_off + p_bytes };
    let band_off = p_off + if spec.surface.delta { 0 } else if keys_walk { p_bytes } else { 2 * p_bytes };
    let band_orig_off = band_off + 4 * spec.block_q * spec.block_kv;

    let kv_tx_bytes = raw_k_tile + raw_v_tile;
    // Separate Q-row warp grid (`grid`, for `S`, `dP`, `P`/`dS` store, `dQ`) and KV-row warp grid (`kv_grid`,
    // for `dV`, `dK`, and `dK`/`dV` global writes). On non-TMA 16-bit `block_kv = 128`, use FA2's `4x2` 2-frag
    // KV ownership (two 16-row KV fragments per warp sharing each `Q`/`dO` `ldmatrix.x4.trans`, cutting `Q`/`dO`
    // SMEM reads 2x and matching `q_grid = 4x2` on `64x128` with zero extra warp-grid registers).
    let (base_grid, _, dq_parts) = bwd_d_parts(spec, NvidiaIsaFamily::AmpereAdaMmaSync, threads_per_block);
    let (kv_2frag, kv_grid, dk_parts) = mma_sync_bwd_kv_grid(spec, uses_tma, threads_per_block, base_grid);
    // FA2-layout 2-fragment Q-stationary warp grid (`2x4` on `64x128`, `4x2` on `128x128`) + uniform 2-group
    // split-prologue ring (`K+Q0` / `V+dO0`): shares each K/V `ldmatrix.x4` across two 16-row Q fragments
    // (`-96 KiB/step` SMEM reads, single unbranched code body across column warps) and starts `S0` 3x earlier.
    let q_2frag = mma_sync_bwd_q_2frag_shape(
        kv_2frag,
        walk_adds_dq(spec),
        spec.dtype,
        spec.stages,
        spec.mask,
        spec.softcap,
        spec.packed_heads,
        spec.block_q,
        spec.block_kv,
        spec.head_dim,
        head_cols,
        spec.value_dim,
        value_cols,
    ) && mma_sync_bwd_q2f_surface_ok(&spec.surface)
        && !uses_f16_ds_scale(spec)
        && !rounds_tiles(spec);
    let grid = if q_2frag {
        if spec.block_q == 128 {
            WarpGrid { rows: 4, cols: 2 }
        } else if threads_per_block == 256 {
            WarpGrid { rows: 2, cols: 4 }
        } else {
            WarpGrid { rows: 2, cols: 2 }
        }
    } else {
        base_grid
    };
    let rect_kv = !keys_walk && kv_grid != grid;
    let (kv_wrow, kv_wcol, kv_warp_arow) = if rect_kv {
        ("%r_kv_wrow", "%r_kv_wcol", "%r_kv_warp_arow")
    } else {
        ("%r_wrow", "%r_wcol", "%r_warp_arow")
    };
    let s_parts = grid.parts(spec.block_kv, 8);
    let dv_parts = kv_grid.parts(value_cols, 8);
    let q_frag_mult = if q_2frag { 2 } else { 1 };
    let kv_frag_mult = if kv_2frag { 2 } else { 1 };
    let (s_regs, dk_regs, dv_regs, dq_regs) = (
        q_frag_mult * (s_parts[0].1 / 2),
        kv_frag_mult * (dk_parts[0].1 / 2),
        kv_frag_mult * (dv_parts[0].1 / 2),
        if q_2frag { q_frag_mult * ((head_cols / grid.cols) / 2) } else { dq_parts[0].1 / 2 },
    );
    // Two-phase `S -> P` (SMEM) then `dP -> dS` (SMEM) reuses `%f_s` for `dP` so `128x128 D=64`, `64x128 D=128`,
    // and dropped `64x64 D=64` hold `32..64` fewer live FP32 registers without spilling.
    let acc_plus_2s = (if keys_walk { dq_regs } else if spec.makes_key_grads() { dk_regs + dv_regs } else { dq_regs }) + 2 * s_regs;
    let split_sdp = q_2frag
        || (!spec.surface.delta
            && matches!(spec.dtype, MmaDType::Bf16 | MmaDType::F16)
            && ((!keys_walk && spec.makes_key_grads()) || !(spec.softcap && spec.surface.bias_grads))
            && (acc_plus_2s > 128 || (spec.surface.dropout.is_some() && acc_plus_2s >= 128)));
    // For 128x128 `BackwardDq` (`keys_walk`) where `softcap + bias_grads` precludes `split_sdp`, run
    // `S`/`dP -> dS` in two 64-key halves so `%f_s` and `%f_dp` allocate 32+32 regs instead of 64+64 (`-64` regs).
    let split_keys_halves =
        keys_walk && !split_sdp && !spec.surface.delta && s_regs >= 64 && spec.block_kv == 128 && grid.cols == 1;
    // Run `split_sdp` Phases 1 and 2 in two `block_kv / 2` halves so `%f_s` allocates half as many regs
    // (`-32` regs on `128x128` `bias_grads`, `-16` regs on `160`-accumulator `64x64 D=128` -> `144` accs, `0 B` spill).
    let split_sdp_halves = split_sdp
        && !q_2frag
        && !keys_walk
        && !uses_f16_ds_scale(spec)
        && !spec.surface.deterministic
        && !spec.surface.orders_band_grads()
        && grid.cols == 1
        && ((spec.surface.bias_grads && spec.block_kv == 128 && s_regs >= 64)
            || (spec.makes_key_grads()
                && spec.block_kv >= 64
                && (spec.block_kv / 2).is_multiple_of(16)
                && s_regs >= 32
                && dk_regs + dv_regs + s_regs >= 160));
    let s_regs_alloc = if q_2frag {
        s_regs.max(dq_regs)
    } else if split_keys_halves || split_sdp_halves {
        s_regs / 2
    } else {
        s_regs
    };

    let mut body: Vec<String> = Vec::with_capacity(256);
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.extend([
        "mov.u32 %r_tid, %tid.x;".into(),
        "mov.u32 %r_zero, 0;".into(),
        "shl.b32 %r_tid16, %r_tid, 4;".into(),
    ]);
    emit_ticket(&mut body, spec, 0);
    // For non-deterministic causal KV-stationary backward, remap linear CTA launch order into L2-resident head
    // bands (~128 CTAs/band when total CTAs > 256, single band otherwise) with `kv_blk` (`0..tiles-1`) outermost
    // inside each band: preserves L2 `Q`+`dO` sharing across concurrent `kv_blk`s of the same head while launching
    // longest causal key tiles first and shortest in the wave tail.
    let causal_outer_kv = !keys_walk
        && !takes_turns(spec)
        && !spec.surface.deterministic
        && spec.walk_mask() == AttentionMask::Causal
        && spec.surface.spans.is_none();
    if keys_walk {
        emit_bwd_dq_q_origin(&mut body, spec);
    } else if causal_outer_kv {
        body.extend([
            "mov.u32 %r_off, %nctaid.x;".into(),
            "mov.u32 %r_row_ld, %nctaid.y;".into(),
            "mov.u32 %r_col_ld, %nctaid.z;".into(),
            "mov.u32 %r_gr, %ctaid.z;".into(),
            "mov.u32 %r_src_sz, %ctaid.y;".into(),
            "mad.lo.u32 %r_gr, %r_gr, %r_row_ld, %r_src_sz;".into(),
            "mov.u32 %r_src_sz, %ctaid.x;".into(),
            "mad.lo.u32 %r_gr, %r_gr, %r_off, %r_src_sz;".into(),
            "mul.lo.u32 %r_sptr, %r_row_ld, %r_col_ld;".into(),
            "mul.lo.u32 %r_atom, %r_sptr, %r_off;".into(),
            "mov.u32 %r_swz, 128;".into(),
            "div.u32 %r_swz, %r_swz, %r_off;".into(),
            "max.u32 %r_swz, %r_swz, 1;".into(),
            "setp.le.u32 %p_in, %r_atom, 256;".into(),
            "selp.u32 %r_swz, %r_sptr, %r_swz, %p_in;".into(),
            "min.u32 %r_swz, %r_swz, %r_sptr;".into(),
            "mul.lo.u32 %r_p_off, %r_swz, %r_off;".into(),
            "div.u32 %r_atom, %r_gr, %r_p_off;".into(),
            "rem.u32 %r_gr, %r_gr, %r_p_off;".into(),
            "mul.lo.u32 %r_atom, %r_atom, %r_swz;".into(),
            "sub.u32 %r_p_off, %r_sptr, %r_atom;".into(),
            "min.u32 %r_p_off, %r_p_off, %r_swz;".into(),
            "div.u32 %r_bid_kv_blk, %r_gr, %r_p_off;".into(),
            "rem.u32 %r_bid_kv_blk, %r_bid_kv_blk, %r_off;".into(),
            "rem.u32 %r_src_sz, %r_gr, %r_p_off;".into(),
            "add.u32 %r_src_sz, %r_src_sz, %r_atom;".into(),
            "rem.u32 %r_src_sz, %r_src_sz, %r_sptr;".into(),
            "div.u32 %r_lr, %r_src_sz, %r_col_ld;".into(),
            "rem.u32 %r_lr, %r_lr, %r_row_ld;".into(),
            "rem.u32 %r_lc, %r_src_sz, %r_col_ld;".into(),
            format!("mul.lo.u32 %r_kv_base, %r_bid_kv_blk, {};", spec.block_kv),
        ]);
    } else {
        body.extend([
            format!("mov.u32 %r_bid_kv_blk, {};", grid_axis(spec, 'x')),
            format!("mul.lo.u32 %r_kv_base, %r_bid_kv_blk, {};", spec.block_kv),
        ]);
    }
    body.extend([
        "and.b32 %r_lane, %r_tid, 31;".into(),
        "shr.u32 %r_warp, %r_tid, 5;".into(),
        "shr.u32 %r_group, %r_lane, 2;".into(),
        "and.b32 %r_col_lane, %r_lane, 3;".into(),
    ]);
    grid.emit(&mut body);
    if rect_kv {
        kv_grid.emit_on(&mut body, kv_wrow, kv_wcol);
    }
    let q_row_stride = if q_2frag { 32 } else { 16 };
    body.extend([
        format!("mad.lo.u32 %r_local_q, %r_wrow, {q_row_stride}, %r_group;"),
        "add.u32 %r_local_q1, %r_local_q, 8;".into(),
    ]);
    emit_mma_sync_lanes(&mut body);
    if rect_kv {
        body.push(format!("mad.lo.u32 {kv_warp_arow}, {kv_wrow}, 16, %r_lm_arow;"));
    }
    body.extend([
        "setp.eq.u32 %p_w0, %r_tid, 0;".into(),
        "ld.param.u32 %r_seq_q, [seq_q];".into(),
        "ld.param.u32 %r_seq_kv, [seq_kv];".into(),
        "ld.param.f32 %f_scale, [scale_log2e];".into(),
        format!("mul.f32 %f_scale_ln, %f_scale, {LN2_F32_HEX};"),
        "ld.param.u64 %rd_lse_base, [ptr_lse];".into(),
        "cvta.to.global.u64 %rd_lse_base, %rd_lse_base;".into(),
    ]);
    if !keys_walk {
        emit_dq_base(&mut body, spec);
    }
    emit_d_rows_base(&mut body, spec);
    if keys_walk {
        surface::emit_query_heads(&mut body, spec);
    } else if causal_outer_kv {
        surface::emit_backward_heads_on(&mut body, spec, "%r_lr", "%r_lc");
    } else {
        surface::emit_backward_heads(&mut body, spec);
    }
    let f16_ds = uses_f16_ds_scale(spec);
    surface::emit_surface_setup(&mut body, spec);
    emit_softcap_constants(&mut body, spec);
    emit_f16_ds_init(&mut body, spec);
    body.extend([
        "mov.u64 %rd_smem, smem_buf;".into(),
        "cvt.u32.u64 %r_smem32, %rd_smem;".into(),
        format!("add.u32 {held_first}, %r_smem32, {held_off};"),
        format!("add.u32 {held_second}, %r_smem32, {};", held_off + held_a),
        format!("add.u32 %r_p_addr, %r_smem32, {p_off};"),
        format!("add.u32 %r_ds_addr, %r_smem32, {ds_off};"),
    ]);
    if !keys_walk && spec.makes_key_grads() {
        for i in 0..dk_regs {
            body.push(format!("mov.f32 %f_dk{i}, 0f00000000;"));
        }
        for i in 0..dv_regs {
            body.push(format!("mov.f32 %f_dv{i}, 0f00000000;"));
        }
    }
    let emit_cp_k = |body: &mut Vec<String>, tag: &str| {
        emit_cp_async_tile(
            body, spec, Side::Key, (row_bytes, head_bytes, raw_k_tile), threads_per_block,
            "%rd_k_base", ("%r_bid_kv", "%r_kv_head"), "%r_seq_kv", "%r_kv_base", "%r_k_addr", tag,
        );
    };
    let emit_cp_v = |body: &mut Vec<String>, tag: &str| {
        emit_cp_async_tile(
            body, spec, Side::Key, (v_row_bytes, v_src_row_bytes, raw_v_tile), threads_per_block,
            "%rd_v_base", ("%r_bid_kv", "%r_kv_head"), "%r_seq_kv", "%r_kv_base", "%r_v_addr", tag,
        );
    };
    let emit_cp_q_slot = |body: &mut Vec<String>, dst: &str, tag: &str| {
        emit_cp_async_tile(
            body, spec, Side::Query, (row_bytes, head_bytes, raw_q_tile), threads_per_block,
            "%rd_q_base", ("%r_load_bh", "%r_load_head"), "%r_seq_q", "%r_load_q", dst, tag,
        );
    };
    let emit_cp_do_slot = |body: &mut Vec<String>, dst: &str, tag: &str| {
        emit_cp_async_tile(
            body, spec, Side::Query, (grad_rows.0, grad_rows.1, raw_do_tile), threads_per_block,
            "%rd_do_base", ("%r_load_bh", "%r_load_head"), "%r_seq_q", "%r_load_q", dst, tag,
        );
    };
    let emit_smem_f32_stage_part = |body: &mut Vec<String>, acc: &str, base: u32, first: u32, len: u32, r_bytes: u32| {
        let row8 = 8 * r_bytes;
        let blocks = len / 32;
        for g_sub in 0..4u32 {
            if g_sub == 0 {
                body.push("add.u32 %r_sptr, %r_p_off, %r_swz;".into());
            } else {
                body.extend([
                    format!("xor.b32 %r_off, %r_swz, {};", g_sub * 32),
                    "add.u32 %r_sptr, %r_p_off, %r_off;".into(),
                ]);
            }
            for g_blk in 0..blocks {
                let g = g_blk * 4 + g_sub;
                let r0 = base + g * 4;
                let off0 = first * 4 + g_blk * 128;
                let off1 = off0 + row8;
                let dst0 = if off0 == 0 { "[%r_sptr]".to_string() } else { format!("[%r_sptr + {off0}]") };
                body.extend([
                    format!("st.shared.v2.f32 {dst0}, {{{acc}{r0}, {acc}{}}};", r0 + 1),
                    format!("st.shared.v2.f32 [%r_sptr + {off1}], {{{acc}{}, {acc}{}}};", r0 + 2, r0 + 3),
                ]);
            }
        }
    };
    let emit_smem_f32_dq_read_setup = |body: &mut Vec<String>, base_reg: &str, smem_stride: u32, dq_row_f32: u32, split_do: bool| {
        let global_row_stride = match spec.surface.layout {
            AttentionLayout::Bhsd => u64::from(dq_row_f32),
            AttentionLayout::Bshd => u64::from(spec.surface.heads.max(1)) * u64::from(dq_row_f32),
        };
        body.extend([
            "and.b32 %r_swz, %r_warp, 3;".into(),
            "shl.b32 %r_swz, %r_swz, 5;".into(),
            "shl.b32 %r_off, %r_lane, 2;".into(),
            "xor.b32 %r_off, %r_off, %r_swz;".into(),
            format!("mad.lo.u32 %r_sptr, %r_warp, {smem_stride}, {base_reg};"),
            "add.u32 %r_sptr, %r_sptr, %r_off;".into(),
        ]);
        if split_do {
            body.extend([
                format!("mad.lo.u32 %r_p_off, %r_warp, {smem_stride}, %r_do_addr;"),
                "add.u32 %r_p_off, %r_p_off, %r_off;".into(),
            ]);
        }
        body.push("add.u32 %r_gr, %r_q, %r_warp;".into());
        surface::emit_row_address(
            body, spec, Side::Query, "%rd_safe", "%rd_dq_base", ("%r_zero", "%r_seq_q"), ("%r_bid_bh", "%r_q_head"), dq_row_f32,
        );
        body.extend([
            format!("mul.wide.u32 %rd_ptr, %r_gr, {global_row_stride};"),
            "mul.wide.u32 %rd_off, %r_lane, 4;".into(),
            "add.u64 %rd_ptr, %rd_ptr, %rd_safe;".into(),
            "add.u64 %rd_ptr, %rd_ptr, %rd_off;".into(),
        ]);
        global_row_stride
    };
    if uses_tma {
        body.extend([
            "mov.u64 %rd_tmap_q, tmap_q;".into(),
            "cvta.param.u64 %rd_tmap_q, %rd_tmap_q;".into(),
            "mov.u64 %rd_tmap_k, tmap_k;".into(),
            "cvta.param.u64 %rd_tmap_k, %rd_tmap_k;".into(),
            "mov.u64 %rd_tmap_v, tmap_v;".into(),
            "cvta.param.u64 %rd_tmap_v, %rd_tmap_v;".into(),
            "mov.u64 %rd_tmap_do, tmap_do;".into(),
            "cvta.param.u64 %rd_tmap_do, %rd_tmap_do;".into(),
            format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {kv_bar_off}], 1;"),
        ]);
        for stage in 0..spec.stages {
            let bar = q_bars_off + stage * 8;
            body.push(format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {bar}], 1;"));
        }
        body.extend(["fence.proxy.async.shared::cta;".into(), "bar.sync 0;".into()]);
        if keys_walk {
            emit_held_query_tiles(&mut body, spec, None, &format!("%r_smem32 + {kv_bar_off}"));
        } else {
            emit_key_tiles(&mut body, spec, (d_swizzle, v_swizzle), None, &format!("%r_smem32 + {kv_bar_off}"), kv_tx_bytes, true, "L_KV_ISSUED");
        }
    } else if keys_walk {
        // The query tile and its output gradient the CTA holds, a group of copies ahead of its ring's.
        body.extend([
            "ld.param.u64 %rd_q_base, [ptr_q];".into(),
            "cvta.to.global.u64 %rd_q_base, %rd_q_base;".into(),
            "ld.param.u64 %rd_k_base, [ptr_k];".into(),
            "cvta.to.global.u64 %rd_k_base, %rd_k_base;".into(),
            "ld.param.u64 %rd_v_base, [ptr_v];".into(),
            "cvta.to.global.u64 %rd_v_base, %rd_v_base;".into(),
            "ld.param.u64 %rd_do_base, [ptr_do];".into(),
            "cvta.to.global.u64 %rd_do_base, %rd_do_base;".into(),
        ]);
        for (slot, source, what, rows) in
            [("%r_q_addr", "%rd_q_base", "HQ", (row_bytes, head_bytes, raw_q_tile)), ("%r_do_addr", "%rd_do_base", "HDO", (grad_rows.0, grad_rows.1, raw_do_tile))]
        {
            emit_cp_async_tile(&mut body, spec, Side::Query, rows, threads_per_block, source, ("%r_bid_bh", "%r_q_head"), "%r_seq_q", "%r_q", slot, what);
        }
        cute::emit_cp_async_commit(&mut body);
    } else {
        body.extend([
            "ld.param.u64 %rd_q_base, [ptr_q];".into(),
            "cvta.to.global.u64 %rd_q_base, %rd_q_base;".into(),
            "ld.param.u64 %rd_k_base, [ptr_k];".into(),
            "cvta.to.global.u64 %rd_k_base, %rd_k_base;".into(),
            "ld.param.u64 %rd_v_base, [ptr_v];".into(),
            "cvta.to.global.u64 %rd_v_base, %rd_v_base;".into(),
            "ld.param.u64 %rd_do_base, [ptr_do];".into(),
            "cvta.to.global.u64 %rd_do_base, %rd_do_base;".into(),
        ]);
        if !q_2frag {
            emit_cp_k(&mut body, "K");
            emit_cp_v(&mut body, "V");
            cute::emit_cp_async_commit(&mut body);
        }
    }

    // TF32 operands round to their nearest in their staged tiles, once (`rounds_tiles`): the keys and values on the first
    // step, the queries and their gradients on each; `P` and `dS`, which the products read beside, round as they load.
    let staged = rounds_tiles(spec);
    // Each row's statistics: a step's (deferring `emit_normalize_lse` until after `S = Q @ K^T` so all 4
    // independent global loads overlap `S`), or once where the CTA holds its queries (`keys_walk`).
    let rows = |body: &mut Vec<String>, normalize_now: bool| {
        emit_two_row_stats_load(body, spec, false, normalize_now);
    };
    let adds_dq_outer = walk_adds_dq(spec);
    // On non-`q_2frag` KV-stationary backward where `dK + dV + dQ > 160` accumulators (e.g. `sm_86`
    // `64x64 D=128` at `grid.cols == 1` or `sm_80` `64x64 D=224/256` at `grid.cols == 2`), derive the
    // widest 8-column-aligned chunk (`<= 2 * s_regs_alloc`) per column group reusing `%f_s` with zero
    // separate `%f_dq` bank (handling arbitrary remainders such as `112 = 32+32+32+16` at `D=224`).
    let max_dq_chunk = (2 * s_regs_alloc) & !7;
    let dq_chunk_cap = if !q_2frag
        && !keys_walk
        && adds_dq_outer
        && split_sdp
        && spec.makes_key_grads()
        && !spec.surface.delta
        && dk_regs + dv_regs + dq_regs > 160
        && max_dq_chunk >= 8
        && dq_regs > s_regs_alloc
        && dq_parts.iter().all(|&(_, len)| len.is_multiple_of(8))
        && spec.surface.rope_pullback.is_none_or(|b| !b.query || b.rope.interleaved)
    {
        max_dq_chunk
    } else {
        0
    };
    let split_dq_slices = dq_chunk_cap > 0;
    let dq_bank_outer = if split_dq_slices || (!keys_walk && split_sdp && dq_regs <= s_regs_alloc) {
        "%f_s"
    } else {
        "%f_dq"
    };
    let dq_row_f32_bytes = head_cols * 4;
    let dq_tile_f32_bytes = spec.block_q * dq_row_f32_bytes;
    // 128B-coalesced SMEM-staged `dQ` reduction reusing the now-free `P + dS` region (`2 * p_bytes`) inside
    // `dq_store` for non-`q_2frag` backward kernels (e.g. `64x64 D=64`, softcap/F16) with zero SMEM bank
    // conflicts via `(row & 3) << 5` XOR swizzle.
    let coalesced_smem_dq = !uses_tma
        && !keys_walk
        && !split_dq_slices
        && adds_dq_outer
        && spec.makes_key_grads()
        && !spec.surface.delta
        && spec.packed_heads == 1
        && !target_reduces_vectors(spec.target_sm)
        && !spec.surface.deterministic
        && !spec.surface.bias_grads
        && spec.surface.rope_pullback.is_none_or(|b| !b.query)
        && spec.head_dim == head_cols
        && head_cols.is_multiple_of(32)
        && (threads_per_block / 32).is_multiple_of(4)
        && spec.block_q.is_multiple_of(threads_per_block / 32)
        && dq_parts.iter().all(|&(first, len)| first.is_multiple_of(32) && len.is_multiple_of(32))
        && dq_tile_f32_bytes <= 2 * p_bytes;
    let dq_fits_p = dq_tile_f32_bytes <= p_bytes;
    // The held tiles round on the first step, the ring's on each.
    let (held_tiles, ring_tiles) = if keys_walk {
        ([("%r_q_addr", raw_q_tile, "Q"), ("%r_do_addr", raw_do_tile, "DO")], [("%r_k_addr", raw_k_tile, "K"), ("%r_v_addr", raw_v_tile, "V")])
    } else {
        ([("%r_k_addr", raw_k_tile, "K"), ("%r_v_addr", raw_v_tile, "V")], [("%r_q_addr", raw_q_tile, "Q"), ("%r_do_addr", raw_do_tile, "DO")])
    };
    let emit_dq_atomic_slice = |body: &mut Vec<String>, first: u32, len: u32| {
        if let Some(rope) = spec.surface.rope_pullback.filter(|back| back.query).map(|back| back.rope) {
            emit_two_row_fused_rope_write(
                body,
                spec,
                Side::Query,
                rope,
                (first, len),
                "%rd_dq_base",
                ("%r_bid_bh", "%r_q_head"),
                ("%r_seq_q", "%r_q_tok"),
                |i| format!("{dq_bank_outer}{i}"),
                true,
                &format!("L_MS_DQ_{first}"),
            );
        } else {
            emit_two_row_matrix_write(
                body,
                spec,
                Side::Query,
                (spec.head_dim, first, len / 8),
                "%rd_dq_base",
                ("%r_bid_bh", "%r_q_head"),
                ("%r_seq_q", "%r_q_tok"),
                dq_bank_outer,
                true,
                &format!("L_MS_DQ_{first}"),
            );
        }
    };
    let step = |body: &mut Vec<String>| {
        if staged {
            body.extend(["setp.ne.u32 %p_tf_first, %r_kidx, 0;".into(), "@%p_tf_first bra L_TF_KV_DONE;".into()]);
            for (tile, bytes, tag) in held_tiles {
                emit_tf32_round_tile(body, (tile, bytes), ("%r_tid", threads_per_block), tag);
            }
            body.push("L_TF_KV_DONE:".into());
            for (tile, bytes, tag) in ring_tiles {
                emit_tf32_round_tile(body, (tile, bytes), ("%r_tid", threads_per_block), tag);
            }
            // Copies of later tiles into these slots write through the async proxy, after these stores.
            if uses_tma {
                body.push("fence.proxy.async.shared::cta;".into());
            }
            body.push("bar.sync 0;".into());
        }
        if !keys_walk {
            rows(body, false);
        }

        let emit_f16_ds_hook = |b: &mut Vec<String>, dp_bank: &str, ds_count: u32, tag: &str, on_grow_extra: &dyn Fn(&mut Vec<String>)| {
            if !f16_ds {
                return;
            }
            b.push("mov.f32 %f_ds_max, 0f00000000;".into());
            for i in 0..ds_count {
                b.extend([
                    format!("abs.f32 %f_ds_tmp, {dp_bank}{i};"),
                    "max.f32 %f_ds_max, %f_ds_max, %f_ds_tmp;".into(),
                ]);
            }
            let acc_bank = if keys_walk { "%f_dq" } else { "%f_dk" };
            let acc_regs = if keys_walk { dq_regs } else if spec.makes_key_grads() { dk_regs } else { 0 };
            b.push(format!("add.u32 %r_ds_w, %r_smem32, {slots_off};"));
            emit_f16_ds_reduce_and_grow(
                b,
                "%r_warp",
                threads_per_block / 32,
                "%r_ds_w",
                |b, _| b.push("bar.sync 0;".into()),
                tag,
                |b| {
                    emit_f16_ds_scale_bank(b, acc_bank, acc_regs, "%f_ds_inv_step", &format!("{tag}_G"));
                    on_grow_extra(b);
                },
            );
            emit_f16_ds_scale_bank(b, dp_bank, ds_count, "%f_ds_inv", &format!("{tag}_S"));
        };
        let heavy_surface = spec.surface.dropout.is_some() || spec.surface.bias.is_some() || spec.surface.bias_grads;
        let tight_surface = heavy_surface && (s_regs >= 64 || spec.softcap);
        let s_double_b = (dk_regs + dv_regs + s_regs_alloc) < 160 && !tight_surface;
        let dkv_double_b = (dk_regs + dv_regs) <= 128 && !tight_surface;
        let dq_live_regs = if split_dq_slices { dq_chunk_cap / 2 } else { dq_regs };
        let dq_double_b = (dk_regs + dv_regs + dq_live_regs) < 160 && !tight_surface;
        let emit_s_gemm = |body: &mut Vec<String>, first: u32, len: u32| {
            emit_mma_sync_gemm(
                body, (spec.dtype, splits_products(spec), Halved::Neither), uses_tma,
                (d_swizzle, d_swizzle), (spec.block_q, (first, len, spec.block_kv), spec.head_cols()),
                (false, false), ("%r_q_addr", "%r_k_addr"), "%f_s", true, (staged, staged), s_double_b,
            );
        };
        let emit_dp_gemm = |body: &mut Vec<String>, dst: &str, first: u32, len: u32| {
            emit_dp_product(
                body, spec, DpFamily::MmaSync { uses_tma, staged, double_b: s_double_b },
                ("%r_do_addr", "%r_v_addr"), dst, (first, len),
            );
        };
        if split_sdp_halves {
            let half_grid = WarpGrid { rows: grid.rows, cols: 2 };
            let half_kv = spec.block_kv / 2;
            // Phase 1 in two `half_kv`-key halves (`%f_s0..s_regs_alloc` reused across halves).
            for half in 0..2u32 {
                let first = half * half_kv;
                emit_s_gemm(body, first, half_kv);
                if half == 0 {
                    emit_normalize_lse(body, "%f_lse0", "%p_in_row");
                    emit_normalize_lse(body, "%f_lse1", "%p_in_row");
                }
                body.push(format!("mov.u32 %r_wcol, {half};"));
                emit_two_row_bwd_p_stage_phase1(body, spec, uses_tma, p_swizzle, half_grid, spec.block_kv, "%r_kv_base");
            }
            // Phase 2 in two `half_kv`-key halves (`%f_s0..s_regs_alloc` reused across halves).
            for half in 0..2u32 {
                let first = half * half_kv;
                emit_dp_gemm(body, "%f_s", first, half_kv);
                body.push(format!("mov.u32 %r_wcol, {half};"));
                if first == 0 {
                    body.push("mov.u32 %r_kv_w, %r_kv_base;".into());
                } else {
                    body.push(format!("add.u32 %r_kv_w, %r_kv_base, {first};"));
                }
                emit_two_row_bwd_ds_stage_phase2(
                    body, spec, uses_tma, p_swizzle, half_grid, spec.block_kv, Some((band_off, band_orig_off)), |_, _| {},
                );
            }
            body.push("mov.u32 %r_wcol, 0;".into());
        } else if split_sdp {
            // Phase 1: S = Q @ K^T -> normalize deferred LSE -> softmax -> stage P to SMEM; `%f_s` dies.
            grid.emit_parts(body, &s_parts, "MS_S", emit_s_gemm);
            if !keys_walk {
                emit_normalize_lse(body, "%f_lse0", "%p_in_row");
                emit_normalize_lse(body, "%f_lse1", "%p_in_row");
            }
            emit_two_row_bwd_p_stage_phase1(body, spec, uses_tma, p_swizzle, grid, spec.block_kv, "%r_kv_base");
            // Phase 2: dP = dO @ V^T into `%f_s` -> compute dS from staged P -> stage dS to SMEM + CTA sync.
            grid.emit_parts(body, &s_parts, "MS_DP", |body, first, len| emit_dp_gemm(body, "%f_s", first, len));
            emit_two_row_bwd_ds_stage_phase2(
                body, spec, uses_tma, p_swizzle, grid, spec.block_kv, Some((band_off, band_orig_off)),
                |b, ds_count| emit_f16_ds_hook(b, "%f_s", ds_count, "MS", &|_| {}),
            );
        } else if split_keys_halves {
            let half_grid = WarpGrid { rows: grid.rows, cols: 2 };
            for half in 0..2u32 {
                let first = half * 64;
                emit_s_gemm(body, first, 64);
                body.push("bar.warp.sync 0xffffffff;".into());
                emit_dp_gemm(body, "%f_dp", first, 64);
                body.push("bar.warp.sync 0xffffffff;".into());
                body.push(format!("mov.u32 %r_wcol, {half};"));
                let end_bar = if half == 1 { "bar.sync 0;" } else { "" };
                let tag = if half == 0 { "MS0" } else { "MS1" };
                // When the second 64-key half grows the F16 dynamic `dS` scale, rescale this lane's
                // already-stored first-half `dS[:, 0..64]` in `%r_ds_addr` in place by `%f_ds_inv_step`
                // so both halves share the updated scale before `dQ += dS @ K`.
                let rescale_half0 = |b: &mut Vec<String>| {
                    if half == 0 {
                        return;
                    }
                    let half0_grid = WarpGrid { rows: grid.rows, cols: 1 };
                    emit_two_row_smem_pair_setup(b, spec.dtype, uses_tma, spec.block_kv, half0_grid, 64);
                    for g in 0..(64 / 8) {
                        for row_reg in ["%r_local_q", "%r_local_q1"] {
                            emit_two_row_smem_pair_addr(
                                b, spec.dtype, uses_tma, p_swizzle, spec.block_q, spec.block_kv,
                                half0_grid, "%r_ds_addr", row_reg, g,
                            );
                            b.extend([
                                "ld.shared.b32 %r_pack, [%r_p_off];".into(),
                                "mov.b32 {%h_ds_lo, %h_ds_hi}, %r_pack;".into(),
                                "cvt.f32.f16 %f_tmp, %h_ds_lo;".into(),
                                "cvt.f32.f16 %f_t, %h_ds_hi;".into(),
                                "mul.f32 %f_tmp, %f_tmp, %f_ds_inv_step;".into(),
                                "mul.f32 %f_t, %f_t, %f_ds_inv_step;".into(),
                                "cvt.rn.f16x2.f32 %r_pack, %f_t, %f_tmp;".into(),
                                "st.shared.b32 [%r_p_off], %r_pack;".into(),
                            ]);
                        }
                    }
                };
                emit_two_row_bwd_p_and_ds_stage_bar(
                    body, spec, uses_tma, p_swizzle, half_grid, grid, Pass::Keys, spec.block_kv,
                    "%r_kv_base", end_bar, "bar.sync 0;", Some((band_off, band_orig_off)), None,
                    |b, ds_count| emit_f16_ds_hook(b, "%f_dp", ds_count, tag, &rescale_half0),
                );
            }
            body.push("mov.u32 %r_wcol, 0;".into());
        } else {
            grid.emit_parts(body, &s_parts, "MS_S", |body, first, len| {
                emit_s_gemm(body, first, len);
                emit_dp_gemm(body, "%f_dp", first, len);
            });
            if !keys_walk {
                emit_normalize_lse(body, "%f_lse0", "%p_in_row");
                emit_normalize_lse(body, "%f_lse1", "%p_in_row");
            }
            // 3. Softmax + softcap deriv + mask -> stage P & dS to SMEM; a walk of the keys stages `dS` alone.
            emit_two_row_bwd_p_and_ds_stage_bar(
                body, spec, uses_tma, p_swizzle, grid, grid,
                if keys_walk { Pass::Keys } else { Pass::Whole }, spec.block_kv,
                "%r_kv_base", "bar.sync 0;", "bar.sync 0;", Some((band_off, band_orig_off)), None,
                |b, ds_count| emit_f16_ds_hook(b, "%f_dp", ds_count, "MS", &|_| {}),
            );
        }
        let emit_dv = |body: &mut Vec<String>| {
            if !spec.makes_key_grads() {
                return;
            }
            kv_grid.emit_parts_on(body, kv_wcol, &dv_parts, "MS_DV", |body, first, len| {
                if kv_2frag {
                    emit_mma_sync_gemm_2frag_kv(
                        body,
                        kv_wrow,
                        spec.dtype,
                        (spec.block_q, spec.block_kv, (first, len, spec.value_cols())),
                        ("%r_p_addr", "%r_do_addr"),
                        "%f_dv",
                        |_, _, _| {},
                    );
                } else {
                    emit_mma_sync_gemm_on(
                        body,
                        (kv_wrow, kv_warp_arow),
                        (spec.dtype, splits_products(spec), halved(Halved::B)),
                        uses_tma,
                        (p_swizzle, grad_swizzle),
                        (spec.block_kv, (first, len, spec.value_cols()), spec.block_q),
                        (true, true),
                        ("%r_p_addr", "%r_do_addr"),
                        "%f_dv",
                        false,
                        (false, staged),
                        dkv_double_b,
                    );
                }
            });
        };
        let emit_dk = |body: &mut Vec<String>| {
            if !spec.makes_key_grads() {
                return;
            }
            kv_grid.emit_parts_on(body, kv_wcol, &dk_parts, "MS_DK", |body, first, len| {
                if kv_2frag {
                    emit_mma_sync_gemm_2frag_kv(
                        body,
                        kv_wrow,
                        spec.dtype,
                        (spec.block_q, spec.block_kv, (first, len, spec.head_cols())),
                        ("%r_ds_addr", "%r_q_addr"),
                        "%f_dk",
                        |_, _, _| {},
                    );
                } else {
                    emit_mma_sync_gemm_on(
                        body,
                        (kv_wrow, kv_warp_arow),
                        (spec.dtype, splits_products(spec), Halved::Neither),
                        uses_tma,
                        (p_swizzle, d_swizzle),
                        (spec.block_kv, (first, len, spec.head_cols()), spec.block_q),
                        (true, true),
                        ("%r_ds_addr", "%r_q_addr"),
                        "%f_dk",
                        false,
                        (false, staged),
                        dkv_double_b,
                    );
                }
            });
        };
        // 4. dV += P^T @ dO, 5. dK += dS^T @ Q, 6. dQ = dS @ K.
        emit_dv(body);
        if spec.surface.delta {
            emit_dk(body);
            return;
        }
        emit_dk(body);
        if !keys_walk && !adds_dq_outer {
            emit_ordered_columns(body, spec, grid, "%r_ds_addr", true, "MS");
            return;
        }
        if split_dq_slices {
            grid.emit_parts(body, &dq_parts, "MS_DQ_SL", |body, first, len| {
                let mut off = 0u32;
                while off < len {
                    let slice_cols = dq_chunk_cap.min(len - off);
                    let slice_first = first + off;
                    let slice_regs = slice_cols / 2;
                    emit_mma_sync_gemm(
                        body,
                        (spec.dtype, splits_products(spec), Halved::Neither),
                        uses_tma,
                        (p_swizzle, d_swizzle),
                        (spec.block_q, (slice_first, slice_cols, spec.head_cols()), spec.block_kv),
                        (false, true),
                        ("%r_ds_addr", "%r_k_addr"),
                        dq_bank_outer,
                        true,
                        (false, staged),
                        dq_double_b,
                    );
                    if f16_ds {
                        emit_f16_ds_scale_bank(body, dq_bank_outer, slice_regs, "%f_ds_scale", &format!("MS_DQ_{slice_first}"));
                    }
                    emit_dq_atomic_slice(body, slice_first, slice_cols);
                    off += slice_cols;
                }
            });
            emit_ordered_columns(body, spec, grid, "%r_ds_addr", true, "MS");
            return;
        }
        grid.emit_parts(body, &dq_parts, "MS_DQ", |body, first, len| {
            emit_mma_sync_gemm(
                body,
                (spec.dtype, splits_products(spec), Halved::Neither),
                uses_tma,
                (p_swizzle, d_swizzle),
                (spec.block_q, (first, len, spec.head_cols()), spec.block_kv),
                (false, true),
                ("%r_ds_addr", "%r_k_addr"),
                dq_bank_outer,
                !keys_walk,
                (false, staged),
                dq_double_b,
            );
        });
        // A walk of the keys holds `dQ` until the walk is through; its products read `dS` before the next tile's stage.
        if keys_walk {
            body.push("bar.sync 0;".into());
            return;
        }
        // Each warp's products read `dS` until they end, apart from the others'.
        emit_ordered_columns(body, spec, grid, "%r_ds_addr", true, "MS");
        if f16_ds {
            emit_f16_ds_scale_bank(body, dq_bank_outer, dq_regs, "%f_ds_scale", "MS_DQ");
        }
    };
    let dq_store = |body: &mut Vec<String>| {
        if spec.surface.delta || keys_walk || !adds_dq_outer || split_dq_slices {
            return;
        }
        if coalesced_smem_dq {
            // Stage `dQ` into the now-free `P + dS` region at `%r_p_addr` with `(row & 3) << 5` XOR swizzle
            // (zero SMEM bank conflicts on both 8B `st.shared.v2.f32` and 32-lane `ld.shared.f32`), then emit
            // 128B-coalesced full-cache-line `red.global.add.f32` overlapped with the `cp.async` refill.
            body.extend([
                format!("mad.lo.u32 %r_p_off, %r_local_q, {dq_row_f32_bytes}, %r_p_addr;"),
                "and.b32 %r_swz, %r_local_q, 3;".into(),
                "shl.b32 %r_swz, %r_swz, 5;".into(),
                "shl.b32 %r_off, %r_col_lane, 3;".into(),
                "or.b32 %r_swz, %r_swz, %r_off;".into(),
            ]);
            grid.emit_parts(body, &dq_parts, "MS_DQ_ST", |body, first, len| {
                emit_smem_f32_stage_part(body, dq_bank_outer, 0, first, len, dq_row_f32_bytes);
            });
            body.push("bar.sync 0;".into());
            let warps = threads_per_block / 32;
            let rows_per_warp = spec.block_q / warps;
            let chunks = head_cols / 32;
            let global_row_stride = emit_smem_f32_dq_read_setup(body, "%r_p_addr", dq_row_f32_bytes, dq_row_f32_bytes, false);
            let warp_row_g_stride = u64::from(warps) * global_row_stride;
            let warp_row_s_stride = warps * dq_row_f32_bytes;
            for k in 0..rows_per_warp {
                if k > 0 {
                    body.extend([
                        format!("add.u32 %r_gr, %r_gr, {warps};"),
                        format!("add.u64 %rd_ptr, %rd_ptr, {warp_row_g_stride};"),
                    ]);
                }
                body.extend([
                    "setp.lt.u32 %p_in, %r_gr, %r_seq_q;".into(),
                    "@!%p_in bra L_MS_DQ_SMEM_DONE;".into(),
                ]);
                emit_smem_f32_atomic_chunks(body, k * warp_row_s_stride, chunks);
            }
            body.push("L_MS_DQ_SMEM_DONE:".into());
            return;
        }
        grid.emit_parts(body, &dq_parts, "MS_DQW", &emit_dq_atomic_slice);
    };
    // A stage's copies: a query tile and its output gradient, or where the CTA walks the keys a key tile and its values.
    let (side, seq, copies) = if keys_walk {
        (Side::Key, "%r_seq_kv", [("%rd_k_base", "K", (row_bytes, head_bytes, raw_k_tile)), ("%rd_v_base", "V", (v_row_bytes, v_src_row_bytes, raw_v_tile))])
    } else {
        (Side::Query, "%r_seq_q", [("%rd_q_base", "Q", (row_bytes, head_bytes, raw_q_tile)), ("%rd_do_base", "DO", (grad_rows.0, grad_rows.1, raw_do_tile))])
    };
    let copy = |body: &mut Vec<String>, slots: [&str; 2], suffix: &str| {
        for (slot, (source, what, rows)) in slots.into_iter().zip(copies) {
            emit_cp_async_tile(
                body,
                spec,
                side,
                rows,
                threads_per_block,
                source,
                ("%r_load_bh", "%r_load_head"),
                seq,
                "%r_load_q",
                slot,
                &format!("{what}_{suffix}"),
            );
        }
    };
    let copy: Option<CopyTile<'_>> = if uses_tma { None } else { Some(&copy) };
    if keys_walk {
        // A walk of the keys holds its rows' statistics and terms, `dQ` and the rows' sums of the bias's gradient from
        // the start.
        rows(&mut body, true);
        for slot in ["0", "1"] {
            surface::emit_row_terms(&mut body, spec, slot);
        }
        for i in 0..dq_regs {
            body.push(format!("mov.f32 %f_dq{i}, 0f00000000;"));
        }
        surface::emit_bias_rows_zero(&mut body, spec);
    }
    if q_2frag {
        // Uniform 2-group split-prologue ring for FA2 2-fragment Q-stationary backward (`2x4` on `64x128`, `4x2` on
        // `128x128`): Group 0 loads `K + Q_0 + LSE_0` and Group 1 loads `V + dO_0 + D_0`, letting `S_0` begin after
        // only 2 tiles while `V + dO_0` arrive behind `S_0 + P_0`. Every steady-state iteration preserves the exact
        // 2-group invariant (`Q_{t+1}` committed after `P_t`, `dO_{t+1}` committed after `dQ_st`), needing only 4
        // `bar.sync 0` per step with zero `cp.async` SMEM contention during `S_t`.
        let q2f_st1 = spec.stages == 1;
        let p_row_bytes = spec.block_kv * 2;
        let p_row8_stride = 8 * p_row_bytes;
        let p_frag_stride = 16 * p_row_bytes;
        let stage_stride = ring_a + ring_b;
        let walk_order = TileWalkOrder::of(spec);
        let n_cols_s = spec.block_kv / grid.cols;
        let s_g_count = n_cols_s / 8;
        let s_half = n_cols_s / 2;
        let n_cols_dq = head_cols / grid.cols;
        let dq_g_count = n_cols_dq / 8;
        let dq_half = n_cols_dq / 2;
        let q2f_dq_split = !q2f_st1 && !dq_fits_p;
        let half_row_bytes = if q2f_dq_split { dq_row_f32_bytes / 2 } else { dq_row_f32_bytes };
        let ex2 = if spec.surface.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };
        let emit_load_global_stat_pair = |b: &mut Vec<String>, frag: u32, base_reg: &str, (r0, r1): (&str, &str), with_lse: bool| {
            let off0 = frag * 16;
            b.push("add.u32 %r_q_tok, %r_q, %r_local_q;".into());
            if off0 > 0 {
                b.push(format!("add.u32 %r_q_tok, %r_q_tok, {off0};"));
            }
            b.push("add.u32 %r_q_tok1, %r_q_tok, 8;".into());
            for (q_tok, dst_r, tail_r) in [
                ("%r_q_tok", r0, "%f_lse_tail0"),
                ("%r_q_tok1", r1, "%f_lse_tail1"),
            ] {
                b.extend([
                    format!("setp.lt.u32 %p_in_row, {q_tok}, %r_seq_q;"),
                    format!("selp.u32 %r_gr, {q_tok}, 0, %p_in_row;"),
                ]);
                surface::emit_stats_row_offset(b, ("%r_bid_bh", "%r_gr"), "%rd_tmp");
                b.extend([
                    format!("add.u64 %rd_ptr, {base_reg}, %rd_off;"),
                    format!("ld.global.f32 {dst_r}, [%rd_ptr];"),
                    format!("selp.f32 {dst_r}, {dst_r}, 0f00000000, %p_in_row;"),
                ]);
                if with_lse && spec.keeps_tail() {
                    b.extend([
                        "ld.param.u64 %rd_lse_tail, [ptr_lse_tail];".into(),
                        "cvta.to.global.u64 %rd_lse_tail, %rd_lse_tail;".into(),
                        "add.u64 %rd_lse_tail, %rd_lse_tail, %rd_off;".into(),
                        format!("ld.global.f32 {tail_r}, [%rd_lse_tail];"),
                        format!("selp.f32 {tail_r}, {tail_r}, 0f00000000, %p_in_row;"),
                    ]);
                }
                if with_lse {
                    emit_normalize_lse(b, dst_r, "%p_in_row");
                }
            }
            if with_lse {
                b.extend([
                    "neg.f32 %f_neg_lse0, %f_lse0;".into(),
                    "neg.f32 %f_neg_lse1, %f_lse1;".into(),
                ]);
            }
        };

        emit_tile_count(&mut body, spec, threads_per_block, slots_off);
        body.extend([
            "setp.eq.u32 %p_kdone, %r_tiles, 0;".into(),
            "@%p_kdone bra L_BWD_EPILOGUE;".into(),
            format!("add.u32 %r_q_slots, %r_smem32, {q_off};"),
            "mov.u32 %r_load_tile, 0;".into(),
            "mov.u32 %r_load_slot, %r_q_slots;".into(),
            format!("add.u32 %r_load_do, %r_q_slots, {ring_a};"),
        ]);
        emit_tile_origin_order(&mut body, spec, "%r_load_tile", ("%r_load_q", "%r_load_bh", "%r_load_head"), None, walk_order);
        // Prologue Group 0: K + Q_0[stage 0] (S_0 begins as soon as these 2 tiles land).
        emit_cp_k(&mut body, "K");
        emit_cp_q_slot(&mut body, "%r_load_slot", "Q_PRE");
        cute::emit_cp_async_commit(&mut body);
        // Prologue Group 1: V + dO_0[stage 0] (overlaps S_0 + P_0).
        emit_cp_v(&mut body, "V");
        emit_cp_do_slot(&mut body, "%r_load_do", "DO_PRE");
        cute::emit_cp_async_commit(&mut body);
        // On 2-stage rings, preload stage 1 (`Q_1 + dO_1`) right in the prologue (`known = ∅`),
        // so every in-loop refill writes strictly back into the consumed stage `t & 1` (`NeededWaits`).
        if !q2f_st1 {
            body.extend([
                "mov.u32 %r_load_tile, 1;".into(),
                "setp.lt.u32 %p_loads, %r_load_tile, %r_tiles;".into(),
                "@!%p_loads bra L_Q2F_SKIP_PRE1;".into(),
                format!("add.u32 %r_load_slot, %r_q_slots, {stage_stride};"),
                format!("add.u32 %r_load_do, %r_load_slot, {ring_a};"),
            ]);
            emit_tile_origin_order(&mut body, spec, "%r_load_tile", ("%r_load_q", "%r_load_bh", "%r_load_head"), None, walk_order);
            emit_cp_q_slot(&mut body, "%r_load_slot", "Q_PRE1");
            emit_cp_do_slot(&mut body, "%r_load_do", "DO_PRE1");
            body.push("L_Q2F_SKIP_PRE1:".into());
            cute::emit_cp_async_commit(&mut body);
        }
        body.extend([
            "mov.u32 %r_kidx, 0;".into(),
            "mov.u32 %r_stage, 0;".into(),
            "L_K_LOOP:".into(),
            format!("mad.lo.u32 %r_q_addr, %r_stage, {stage_stride}, %r_q_slots;"),
            format!("add.u32 %r_do_addr, %r_q_addr, {ring_a};"),
        ]);
        emit_tile_origin_order(&mut body, spec, "%r_kidx", ("%r_q", "%r_bid_bh", "%r_q_head"), None, walk_order);
        // On `t == 0`, wait only for `K + Q_0` (`wait_group 2` on 2-stage, `1` on 1-stage) so `V + dO_0`
        // (and `Q_1 + dO_1`) stay in flight; on `t >= 1`, `Q_t + dO_t` arrive together in one group.
        body.extend([
            "setp.eq.u32 %p_loads, %r_kidx, 0;".into(),
            "@!%p_loads bra L_Q2F_W_STEADY;".into(),
        ]);
        cute::emit_cp_async_wait(&mut body, if q2f_st1 { 1 } else { 2 });
        body.extend(["bra L_Q2F_W_DONE;".into(), "L_Q2F_W_STEADY:".into()]);
        cute::emit_cp_async_wait(&mut body, if q2f_st1 { 0 } else { 1 });
        body.extend(["L_Q2F_W_DONE:".into(), "bar.sync 0;".into()]);

        // 1. S = Q @ K^T (2-frag Q, single unbranched body across column warps).
        emit_mma_sync_gemm_2frag_q(
            &mut body,
            ("%r_wrow", "%r_wcol"),
            spec.dtype,
            (spec.block_q, n_cols_s, spec.block_kv, head_cols),
            false,
            ("%r_q_addr", "%r_k_addr"),
            "%f_s",
        );

        // 2. LSE + softmax -> P in `%r_p_addr` (2-frag sequential reusing `%f_lse0/1`, whole-interior fast path).
        body.extend([
            format!("mul.lo.u32 %r_fs_col, %r_wcol, {};", n_cols_s * 2),
            "shl.b32 %r_off, %r_col_lane, 2;".into(),
            "add.u32 %r_fs_col, %r_fs_col, %r_off;".into(),
            "shl.b32 %r_fs_atom, %r_group, 4;".into(),
            format!("mul.lo.u32 %r_or_row, %r_local_q, {p_row_bytes};"),
            format!("add.u32 %r_off, %r_q, {};", spec.block_q),
            "setp.le.u32 %p_v, %r_off, %r_seq_q;".into(),
            format!("add.u32 %r_off, %r_kv_base, {};", spec.block_kv),
            "setp.le.u32 %p_in, %r_off, %r_seq_kv;".into(),
            "and.pred %p_v, %p_v, %p_in;".into(),
        ]);
        if spec.mask == AttentionMask::Causal {
            body.extend([
                format!("add.u32 %r_off, %r_kv_base, {};", spec.block_kv - 1),
                "setp.le.u32 %p_in, %r_off, %r_q;".into(),
                "and.pred %p_v, %p_v, %p_in;".into(),
            ]);
        }
        let emit_q2f_p_addr = |body: &mut Vec<String>, g: u32| {
            if g == 0 {
                body.push("xor.b32 %r_off, %r_fs_col, %r_fs_atom;".into());
            } else {
                body.extend([
                    format!("add.u32 %r_off, %r_fs_col, {};", g * 16),
                    "xor.b32 %r_off, %r_off, %r_fs_atom;".into(),
                ]);
            }
            body.extend([
                "add.u32 %r_p_off, %r_or_row, %r_off;".into(),
                "add.u32 %r_p_off, %r_p_addr, %r_p_off;".into(),
            ]);
        };
        let emit_q2f_store_bf16_pair = |body: &mut Vec<String>, r0: u32, p_row_off: u32| {
            body.extend([
                format!("cvt.rn.bf16x2.f32 %r_pack, %f_s{}, %f_s{r0};", r0 + 1),
                if p_row_off == 0 {
                    "st.shared.b32 [%r_p_off], %r_pack;".into()
                } else {
                    format!("st.shared.b32 [%r_p_off + {p_row_off}], %r_pack;")
                },
                format!("cvt.rn.bf16x2.f32 %r_pack, %f_s{}, %f_s{};", r0 + 3, r0 + 2),
                format!("st.shared.b32 [%r_p_off + {}], %r_pack;", p_row_off + p_row8_stride),
            ]);
        };
        body.push("@!%p_v bra L_Q2F_P1_MASKED;".into());
        for frag in 0..2u32 {
            let p_row_off = frag * p_frag_stride;
            let base_r = frag * s_half;
            emit_load_global_stat_pair(&mut body, frag, "%rd_lse_base", ("%f_lse0", "%f_lse1"), true);
            for g in 0..s_g_count {
                let r0 = base_r + g * 4;
                for (slot, neg_lse, lo, hi) in [("0", "%f_neg_lse0", r0, r0 + 1), ("1", "%f_neg_lse1", r0 + 2, r0 + 3)] {
                    for idx in [lo, hi] {
                        body.push(format!("fma.rn.f32 %f_s{idx}, %f_s{idx}, %f_scale, {neg_lse};"));
                        surface::emit_lse_tail(&mut body, spec, slot, &format!("%f_s{idx}"));
                        body.push(format!("{ex2} %f_s{idx}, %f_s{idx};"));
                    }
                }
                emit_q2f_p_addr(&mut body, g);
                emit_q2f_store_bf16_pair(&mut body, r0, p_row_off);
            }
        }
        body.extend([
            "bra L_Q2F_P1_DONE;".into(),
            "L_Q2F_P1_MASKED:".into(),
            format!("mad.lo.u32 %r_kv_w, %r_wcol, {n_cols_s}, %r_kv_base;"),
            "shl.b32 %r_kv_col, %r_col_lane, 1;".into(),
            "add.u32 %r_kv_w, %r_kv_w, %r_kv_col;".into(),
        ]);
        for frag in 0..2u32 {
            let p_row_off = frag * p_frag_stride;
            let base_r = frag * s_half;
            emit_load_global_stat_pair(&mut body, frag, "%rd_lse_base", ("%f_lse0", "%f_lse1"), true);
            body.extend([
                "setp.lt.u32 %p_part, %r_q_tok, %r_seq_q;".into(),
                "setp.lt.u32 %p_or_first, %r_q_tok1, %r_seq_q;".into(),
            ]);
            for g in 0..s_g_count {
                let base_col = g * 8;
                let r0 = base_r + g * 4;
                for (col_delta, top_r, bot_r) in [(0u32, r0, r0 + 2), (1u32, r0 + 1, r0 + 3)] {
                    let col_off = base_col + col_delta;
                    if col_off == 0 {
                        body.push("mov.u32 %r_kv_tok, %r_kv_w;".into());
                    } else {
                        body.push(format!("add.u32 %r_kv_tok, %r_kv_w, {col_off};"));
                    }
                    body.push("setp.lt.u32 %p_in, %r_kv_tok, %r_seq_kv;".into());
                    for (slot, q_reg, q_in, neg_lse, idx) in [
                        ("0", "%r_q_tok", "%p_part", "%f_neg_lse0", top_r),
                        ("1", "%r_q_tok1", "%p_or_first", "%f_neg_lse1", bot_r),
                    ] {
                        body.push(format!("fma.rn.f32 %f_p_val, %f_s{idx}, %f_scale, {neg_lse};"));
                        surface::emit_lse_tail(&mut body, spec, slot, "%f_p_val");
                        body.push(format!("{ex2} %f_p_val, %f_p_val;"));
                        if spec.mask == AttentionMask::Causal {
                            body.extend([
                                format!("setp.le.u32 %p_m2, %r_kv_tok, {q_reg};"),
                                format!("and.pred %p_mask, %p_in, {q_in};"),
                                "and.pred %p_mask, %p_mask, %p_m2;".into(),
                            ]);
                        } else {
                            body.push(format!("and.pred %p_mask, %p_in, {q_in};"));
                        }
                        body.push(format!("selp.f32 %f_s{idx}, %f_p_val, 0f00000000, %p_mask;"));
                    }
                }
                emit_q2f_p_addr(&mut body, g);
                emit_q2f_store_bf16_pair(&mut body, r0, p_row_off);
                if s_g_count >= 8 && (g & 3) == 3 && (g + 1 < s_g_count || frag == 0) {
                    body.push("bar.warp.sync 0xffffffff;".into());
                }
            }
        }
        // On `t == 0`, wait for prologue Group 1 (`V + dO_0`) while keeping `Q_1 + dO_1` in flight;
        // on `t >= 1`, `dO_t` already landed with `Q_t` at the top of `L_K_LOOP`.
        body.extend([
            "L_Q2F_P1_DONE:".into(),
            "setp.eq.u32 %p_loads, %r_kidx, 0;".into(),
            "@!%p_loads bra L_Q2F_HAVE_DO;".into(),
        ]);
        cute::emit_cp_async_wait(&mut body, if q2f_st1 { 0 } else { 1 });
        body.extend(["bar.sync 0;".into(), "L_Q2F_HAVE_DO:".into()]);

        // Issue all 4 branchless global `D` loads (frag 0 into `%f_drow0/1`, frag 1 into `%f_sc_z/%f_sc_e`)
        // before `dP` so their global latency hides behind `dP = dO @ V^T`.
        emit_load_global_stat_pair(&mut body, 0, "%rd_drow_base", ("%f_drow0", "%f_drow1"), false);
        emit_load_global_stat_pair(&mut body, 1, "%rd_drow_base", ("%f_sc_z", "%f_sc_e"), false);

        // 3. dP = dO @ V^T (2-frag Q).
        emit_mma_sync_gemm_2frag_q(
            &mut body,
            ("%r_wrow", "%r_wcol"),
            spec.dtype,
            (spec.block_q, n_cols_s, spec.block_kv, value_cols),
            false,
            ("%r_do_addr", "%r_v_addr"),
            "%f_s",
        );

        // 4. dS = P * (dP - D) * scale_ln -> fused per-group `4 × LDS P` + `4 × STS dS` reusing `%r_p_off + q2f_ds_delta`.
        let q2f_ds_delta = ds_off - p_off;
        if spec.surface.output_only {
            // Exact closed-form singleton zeroing for `output_only` (`Full` or `Causal`, no spans):
            // `seq_kv <= 1` makes every row singleton; under `Causal`, `q_tok == 0` (`frag == 0`, `top_r`) is also singleton.
            body.push("setp.le.u32 %p_m2, %r_seq_kv, 1;".into());
            if spec.mask == AttentionMask::Causal {
                body.extend([
                    "or.b32 %r_off, %r_q, %r_local_q;".into(),
                    "setp.eq.u32 %p_part, %r_off, 0;".into(),
                    "or.pred %p_part, %p_part, %p_m2;".into(),
                ]);
            }
        }
        for g in 0..s_g_count {
            emit_q2f_p_addr(&mut body, g);
            body.extend([
                "ld.shared.b32 %r_a0, [%r_p_off];".into(),
                format!("ld.shared.b32 %r_a1, [%r_p_off + {p_row8_stride}];"),
                format!("ld.shared.b32 %r_a2, [%r_p_off + {p_frag_stride}];"),
                format!("ld.shared.b32 %r_a3, [%r_p_off + {}];", p_frag_stride + p_row8_stride),
            ]);
            for (frag, p_w0, p_w1, d0_reg, d1_reg) in [
                (0u32, "%r_a0", "%r_a1", "%f_drow0", "%f_drow1"),
                (1u32, "%r_a2", "%r_a3", "%f_sc_z", "%f_sc_e"),
            ] {
                let r0 = frag * s_half + g * 4;
                for (col_delta, top_r, bot_r) in [(0u32, r0, r0 + 2), (1u32, r0 + 1, r0 + 3)] {
                    for (idx, p_word, drow_reg) in [(top_r, p_w0, d0_reg), (bot_r, p_w1, d1_reg)] {
                        emit_unpack_bf16_pair_elem(&mut body, p_word, col_delta, "%f_p_val");
                        body.push(format!("sub.f32 %f_ds_val, %f_s{idx}, {drow_reg};"));
                        if spec.surface.output_only && g == 0 && col_delta == 0 {
                            let single_p = if spec.mask == AttentionMask::Causal && frag == 0 && idx == top_r {
                                "%p_part"
                            } else {
                                "%p_m2"
                            };
                            body.push(format!("selp.f32 %f_ds_val, 0f00000000, %f_ds_val, {single_p};"));
                        }
                        body.push("mul.f32 %f_ds_val, %f_p_val, %f_ds_val;".into());
                        if spec.surface.output_only {
                            body.extend([
                                "setp.eq.f32 %p_mask, %f_p_val, 0f00000000;".into(),
                                "selp.f32 %f_ds_val, 0f00000000, %f_ds_val, %p_mask;".into(),
                            ]);
                        }
                        body.push(format!("mul.f32 %f_s{idx}, %f_ds_val, %f_scale_ln;"));
                    }
                }
                emit_q2f_store_bf16_pair(&mut body, r0, q2f_ds_delta + frag * p_frag_stride);
            }
        }
        body.push("bar.sync 0;".into());

        // 5. dV += P^T @ dO (2-frag KV).
        kv_grid.emit_parts_on(&mut body, kv_wcol, &dv_parts, "MS_DV", |body, first, len| {
            emit_mma_sync_gemm_2frag_kv(
                body,
                kv_wrow,
                spec.dtype,
                (spec.block_q, spec.block_kv, (first, len, value_cols)),
                ("%r_p_addr", "%r_do_addr"),
                "%f_dv",
                |_, _, _| {},
            );
        });

        let emit_q2f_dq_stage_to = |b: &mut Vec<String>, dst_base: &str| {
            b.extend([
                format!("mad.lo.u32 %r_p_off, %r_local_q, {half_row_bytes}, {dst_base};"),
                "and.b32 %r_swz, %r_group, 3;".into(),
                "shl.b32 %r_swz, %r_swz, 5;".into(),
            ]);
            if q2f_dq_split {
                if grid.cols > 2 {
                    b.extend([
                        "and.b32 %r_lc, %r_wcol, 1;".into(),
                        format!("mul.lo.u32 %r_lc, %r_lc, {};", n_cols_dq * 4),
                    ]);
                } else {
                    b.push("mov.u32 %r_lc, 0;".into());
                }
            } else {
                b.push(format!("mul.lo.u32 %r_lc, %r_wcol, {};", n_cols_dq * 4));
            }
            b.extend([
                "shl.b32 %r_off, %r_col_lane, 3;".into(),
                "add.u32 %r_lc, %r_lc, %r_off;".into(),
            ]);
            for g in 0..dq_g_count {
                if g == 0 {
                    b.push("xor.b32 %r_off, %r_lc, %r_swz;".into());
                } else {
                    b.extend([
                        format!("add.u32 %r_off, %r_lc, {};", g * 32),
                        "xor.b32 %r_off, %r_off, %r_swz;".into(),
                    ]);
                }
                b.push("add.u32 %r_sptr, %r_p_off, %r_off;".into());
                for frag in 0..2u32 {
                    let row_off = frag * 16 * half_row_bytes;
                    let r0 = frag * dq_half + g * 4;
                    let dst0 = if row_off == 0 { "[%r_sptr]".to_string() } else { format!("[%r_sptr + {row_off}]") };
                    b.extend([
                        format!("st.shared.v2.f32 {dst0}, {{%f_s{r0}, %f_s{}}};", r0 + 1),
                        format!(
                            "st.shared.v2.f32 [%r_sptr + {}], {{%f_s{}, %f_s{}}};",
                            row_off + 8 * half_row_bytes,
                            r0 + 2,
                            r0 + 3
                        ),
                    ]);
                }
            }
        };
        let emit_q2f_dq_gemm = |b: &mut Vec<String>| {
            emit_mma_sync_gemm_2frag_q(
                b,
                ("%r_wrow", "%r_wcol"),
                spec.dtype,
                (spec.block_q, n_cols_dq, head_cols, spec.block_kv),
                true,
                ("%r_ds_addr", "%r_k_addr"),
                "%f_s",
            );
        };
        let emit_q2f_refill_consumed = |b: &mut Vec<String>, lookahead: u32| {
            b.extend([
                "bar.sync 0;".into(),
                format!("add.u32 %r_load_tile, %r_kidx, {lookahead};"),
                "setp.lt.u32 %p_loads, %r_load_tile, %r_tiles;".into(),
                "@!%p_loads bra L_Q2F_SKIP_QD;".into(),
            ]);
            emit_tile_origin_order(b, spec, "%r_load_tile", ("%r_load_q", "%r_load_bh", "%r_load_head"), None, walk_order);
            emit_cp_q_slot(b, "%r_q_addr", "Q_NEXT");
            emit_cp_do_slot(b, "%r_do_addr", "DO_NEXT");
            b.push("L_Q2F_SKIP_QD:".into());
            cute::emit_cp_async_commit(b);
        };
        if q2f_st1 {
            // Single-stage tight-SMEM (`64x64 D=128` on `99 KiB`): finish `dK` and `dQ` while `Q`/`dS` stay resident,
            // stage `32 KiB` `dQ` contiguously over dead `dO + P + dS` for 128B-coalesced `red.global.add.f32`,
            // then refill `Q_{t+1} + dO_{t+1}` together into the freed stage (`known == needed`).
            kv_grid.emit_parts_on(&mut body, kv_wcol, &dk_parts, "MS_DK", |body, first, len| {
                emit_mma_sync_gemm_2frag_kv(
                    body,
                    kv_wrow,
                    spec.dtype,
                    (spec.block_q, spec.block_kv, (first, len, head_cols)),
                    ("%r_ds_addr", "%r_q_addr"),
                    "%f_dk",
                    |_, _, _| {},
                );
            });
            emit_q2f_dq_gemm(&mut body);
            body.push("bar.sync 0;".into());
            emit_q2f_dq_stage_to(&mut body, "%r_do_addr");
            body.push("bar.sync 0;".into());
            let warps = threads_per_block / 32;
            let rows_per_warp = spec.block_q / warps;
            let chunks = head_cols / 32;
            let global_row_stride = emit_smem_f32_dq_read_setup(&mut body, "%r_do_addr", half_row_bytes, dq_row_f32_bytes, false);
            let warp_row_g_stride = u64::from(warps) * global_row_stride;
            let warp_row_s_stride = warps * half_row_bytes;
            body.extend([
                "mov.u32 %r_lr, 0;".into(),
                "L_Q2F_ST1_DQ_LOOP:".into(),
                format!("setp.ge.u32 %p_done, %r_lr, {rows_per_warp};"),
                "@%p_done bra L_Q2F_ST1_DQ_DONE;".into(),
                "setp.lt.u32 %p_in, %r_gr, %r_seq_q;".into(),
                "@!%p_in bra L_Q2F_ST1_DQ_DONE;".into(),
            ]);
            emit_smem_f32_atomic_chunks(&mut body, 0, chunks);
            body.extend([
                "add.u32 %r_lr, %r_lr, 1;".into(),
                format!("add.u32 %r_gr, %r_gr, {warps};"),
                format!("add.u64 %rd_ptr, %rd_ptr, {warp_row_g_stride};"),
                format!("add.u32 %r_sptr, %r_sptr, {warp_row_s_stride};"),
                "bra L_Q2F_ST1_DQ_LOOP;".into(),
                "L_Q2F_ST1_DQ_DONE:".into(),
            ]);
            emit_q2f_refill_consumed(&mut body, 1);
            body.extend([
                "add.u32 %r_kidx, %r_kidx, 1;".into(),
                "setp.lt.u32 %p_kdone, %r_kidx, %r_tiles;".into(),
                "@%p_kdone bra L_K_LOOP;".into(),
                "L_BWD_EPILOGUE:".into(),
            ]);
            cute::emit_cp_async_wait(&mut body, 0);
        } else {
            // 6. dQ = dS @ K (2-frag Q) -> wait for all warps to finish `dV` reads of `P`/`dO` -> stage `dQ` into SMEM.
            emit_q2f_dq_gemm(&mut body);
            body.push("bar.sync 0;".into());
            if q2f_dq_split {
                body.extend([
                    format!("setp.lt.u32 %p_part, %r_wcol, {};", grid.cols / 2),
                    "@!%p_part bra L_Q2F_DQ_HI;".into(),
                ]);
                emit_q2f_dq_stage_to(&mut body, "%r_p_addr");
                body.extend(["bra L_Q2F_DQ_ST_DONE;".into(), "L_Q2F_DQ_HI:".into()]);
                emit_q2f_dq_stage_to(&mut body, "%r_do_addr");
                body.push("L_Q2F_DQ_ST_DONE:".into());
            } else {
                emit_q2f_dq_stage_to(&mut body, "%r_p_addr");
            }
            body.push("bar.sync 0;".into());

            // 7. dK += dS^T @ Q with interleaved 128B `dQ` `red.global.add.f32`.
            let warps = threads_per_block / 32;
            let chunks = head_cols / 32;
            let half_chunks = head_cols / 64;
            let global_row_stride = emit_smem_f32_dq_read_setup(&mut body, "%r_p_addr", half_row_bytes, dq_row_f32_bytes, q2f_dq_split);
            let warp_row_g_stride = u64::from(warps) * global_row_stride;
            let warp_row_s_stride = warps * half_row_bytes;
            let emit_q2f_dq_row = |b: &mut Vec<String>, first: u32, k: u32| {
                if k > 0 {
                    b.extend([
                        format!("add.u32 %r_gr, %r_gr, {warps};"),
                        format!("add.u64 %rd_ptr, %rd_ptr, {warp_row_g_stride};"),
                    ]);
                }
                b.extend([
                    "setp.lt.u32 %p_in, %r_gr, %r_seq_q;".into(),
                    format!("@!%p_in bra L_Q2F_DQ_SKIP_{first}_{k};"),
                ]);
                let base_s = k * warp_row_s_stride;
                if q2f_dq_split {
                    let s0 = if base_s == 0 { "[%r_sptr]".to_string() } else { format!("[%r_sptr + {base_s}]") };
                    let p0 = if base_s == 0 { "[%r_p_off]".to_string() } else { format!("[%r_p_off + {base_s}]") };
                    if half_chunks == 1 {
                        b.extend([
                            format!("ld.shared.f32 %f_tmp, {s0};"),
                            format!("ld.shared.f32 %f_p_val, {p0};"),
                            "red.global.add.f32 [%rd_ptr], %f_tmp;".into(),
                            "red.global.add.f32 [%rd_ptr + 128], %f_p_val;".into(),
                        ]);
                    } else {
                        b.extend([
                            format!("ld.shared.f32 %f_tmp, {s0};"),
                            format!("ld.shared.f32 %f_t, [%r_sptr + {}];", base_s + 128),
                            format!("ld.shared.f32 %f_p_val, {p0};"),
                            format!("ld.shared.f32 %f_ds_val, [%r_p_off + {}];", base_s + 128),
                            "red.global.add.f32 [%rd_ptr], %f_tmp;".into(),
                            "red.global.add.f32 [%rd_ptr + 128], %f_t;".into(),
                            "red.global.add.f32 [%rd_ptr + 256], %f_p_val;".into(),
                            "red.global.add.f32 [%rd_ptr + 384], %f_ds_val;".into(),
                        ]);
                    }
                } else {
                    emit_smem_f32_atomic_chunks(b, base_s, chunks);
                }
                b.push(format!("L_Q2F_DQ_SKIP_{first}_{k}:"));
            };
            let rows_per_ks = (spec.block_q / warps) / (spec.block_q / 16);
            let rows_per_half_ks = (rows_per_ks / 2).max(1);
            kv_grid.emit_parts_on(&mut body, kv_wcol, &dk_parts, "MS_DK", |body, first, len| {
                let n_pairs = len / 16;
                let p_mid = (n_pairs / 2).max(1);
                emit_mma_sync_gemm_2frag_kv(
                    body,
                    kv_wrow,
                    spec.dtype,
                    (spec.block_q, spec.block_kv, (first, len, head_cols)),
                    ("%r_ds_addr", "%r_q_addr"),
                    "%f_dk",
                    |b, ks, p| {
                        if p == 0 {
                            for r in 0..rows_per_half_ks {
                                emit_q2f_dq_row(b, first, ks * rows_per_ks + r);
                            }
                        }
                        if p == p_mid {
                            for r in 0..rows_per_half_ks {
                                emit_q2f_dq_row(b, first, ks * rows_per_ks + rows_per_half_ks + r);
                            }
                        }
                    },
                );
            });
            // Refill the consumed stage `t & 1` (`%r_q_addr` + `%r_do_addr`) with `Q_{t+2} + dO_{t+2}`
            // while `Q_{t+1} + dO_{t+1}` remains in flight in `stage ^ 1`.
            emit_q2f_refill_consumed(&mut body, 2);
            body.extend([
                "add.u32 %r_kidx, %r_kidx, 1;".into(),
                "xor.b32 %r_stage, %r_stage, 1;".into(),
                "setp.lt.u32 %p_kdone, %r_kidx, %r_tiles;".into(),
                "@%p_kdone bra L_K_LOOP;".into(),
                "L_BWD_EPILOGUE:".into(),
            ]);
            cute::emit_cp_async_wait(&mut body, 0);
        }
    } else {
        emit_query_ring(&mut body, spec, (q_off, q_bars_off), (threads_per_block, slots_off), copy, &step, &dq_store);
    }
    if f16_ds {
        if keys_walk {
            emit_f16_ds_scale_bank(&mut body, "%f_dq", dq_regs, "%f_ds_scale", "MS_OUT_DQ");
        } else if spec.makes_key_grads() {
            emit_f16_ds_scale_bank(&mut body, "%f_dk", dk_regs, "%f_ds_scale", "MS_OUT_DK");
        }
    }
    if keys_walk {
        emit_dq_base(&mut body, spec);
        emit_query_grads_out(&mut body, spec, grid, &dq_parts, ("%r_ds_addr", held_off), threads_per_block);
    } else {
        let is_atomic = spec.bwd_gqa_splits() > 1;
        let dk_f32_row = head_cols * 4;
        let dv_f32_row = value_cols * 4;
        let dk_f32_bytes = spec.block_kv * dk_f32_row;
        let dv_f32_bytes = spec.block_kv * dv_f32_row;
        let ep_avail_bytes = held_a
            + held_b
            + spec.stages * (ring_a + ring_b)
            + if spec.surface.delta {
                0
            } else if keys_walk {
                p_bytes
            } else {
                2 * p_bytes
            };
        let coalesced_dkv_epilogue = !uses_tma
            && (kv_2frag || (head_cols <= 64 && value_cols <= 64 && !spec.softcap))
            && spec.makes_key_grads()
            && spec.surface.rope_pullback.is_none_or(|b| !b.key)
            && spec.head_dim == head_cols
            && spec.value_dim == value_cols
            && head_cols.is_multiple_of(32)
            && value_cols.is_multiple_of(32)
            && (threads_per_block / 32).is_multiple_of(4)
            && spec.block_kv.is_multiple_of(threads_per_block / 32)
            && (dk_f32_row / 16).is_power_of_two()
            && (dv_f32_row / 16).is_power_of_two()
            && (dk_f32_row / 16) <= threads_per_block
            && (dv_f32_row / 16) <= threads_per_block
            && (threads_per_block / (dk_f32_row / 16)).is_multiple_of(4)
            && (threads_per_block / (dv_f32_row / 16)).is_multiple_of(4)
            && spec.block_kv.is_multiple_of(threads_per_block / (dk_f32_row / 16))
            && spec.block_kv.is_multiple_of(threads_per_block / (dv_f32_row / 16))
            && dk_parts.iter().all(|&(first, len)| first.is_multiple_of(32) && len.is_multiple_of(32))
            && dv_parts.iter().all(|&(first, len)| first.is_multiple_of(32) && len.is_multiple_of(32))
            && dk_f32_bytes + dv_f32_bytes <= ep_avail_bytes;
        if coalesced_dkv_epilogue {
            // Stage FP32 `dK` (at `%r_k_addr`) and `dV` (at `%r_k_addr + dk_f32_bytes`) into the now-dead SMEM
            // arena with `(row & 3) << 5` XOR swizzle BEFORE loading `%rd_dk_base`/`%rd_dv_base` (keeping global
            // gradient pointers dead while all accumulators are live), then emit 128B-coalesced `st.global.v4.b32`
            // (or looped 128B-coalesced `red.global.add.f32` for `gqa_splits > 1`).
            let frags = if kv_2frag { 2u32 } else { 1u32 };
            let kv_row_stride = if kv_2frag { 32u32 } else { 16u32 };
            body.push("bar.sync 0;".into());
            body.push(format!("add.u32 %r_v_addr, %r_k_addr, {dk_f32_bytes};"));
            for (acc_prefix, parts, smem_base, r_bytes, tag) in [
                ("%f_dk", &dk_parts, "%r_k_addr", dk_f32_row, "DK"),
                ("%f_dv", &dv_parts, "%r_v_addr", dv_f32_row, "DV"),
            ] {
                for frag in 0..frags {
                    let f_row_off = frag * 16;
                    body.push(format!("mad.lo.u32 %r_lr, {kv_wrow}, {kv_row_stride}, %r_group;"));
                    if f_row_off > 0 {
                        body.push(format!("add.u32 %r_lr, %r_lr, {f_row_off};"));
                    }
                    body.extend([
                        format!("mad.lo.u32 %r_p_off, %r_lr, {r_bytes}, {smem_base};"),
                        "and.b32 %r_swz, %r_lr, 3;".into(),
                        "shl.b32 %r_swz, %r_swz, 5;".into(),
                        "shl.b32 %r_off, %r_col_lane, 3;".into(),
                        "or.b32 %r_swz, %r_swz, %r_off;".into(),
                    ]);
                    kv_grid.emit_parts_on(&mut body, kv_wcol, parts, &format!("MS_{tag}_EP_F{frag}"), |body, first, len| {
                        emit_smem_f32_stage_part(body, acc_prefix, frag * (len / 2), first, len, r_bytes);
                    });
                }
            }
            body.push("bar.sync 0;".into());
            emit_gradient_bases(&mut body, spec);
            for (dst_base, smem_base, r_bytes, tag) in [
                ("%rd_dk_base", "%r_k_addr", dk_f32_row, "DK"),
                ("%rd_dv_base", "%r_v_addr", dv_f32_row, "DV"),
            ] {
                let global_row_stride = match spec.surface.layout {
                    AttentionLayout::Bhsd => u64::from(r_bytes),
                    AttentionLayout::Bshd => u64::from(spec.kv_heads()) * u64::from(r_bytes),
                };
                surface::emit_row_address(
                    &mut body,
                    spec,
                    Side::Key,
                    "%rd_safe",
                    dst_base,
                    ("%r_zero", "%r_seq_kv"),
                    ("%r_bid_kv", "%r_kv_head"),
                    r_bytes,
                );
                if is_atomic {
                    let warps = threads_per_block / 32;
                    let rows_per_warp = spec.block_kv / warps;
                    let chunks = r_bytes / 128;
                    let warp_row_s_stride = warps * r_bytes;
                    body.extend([
                        "and.b32 %r_swz, %r_warp, 3;".into(),
                        "shl.b32 %r_swz, %r_swz, 5;".into(),
                        "shl.b32 %r_off, %r_lane, 2;".into(),
                        "xor.b32 %r_off, %r_off, %r_swz;".into(),
                        format!("mad.lo.u32 %r_p_off, %r_warp, {r_bytes}, {smem_base};"),
                        "add.u32 %r_p_off, %r_p_off, %r_off;".into(),
                        "mul.wide.u32 %rd_off, %r_lane, 4;".into(),
                        "add.u64 %rd_safe, %rd_safe, %rd_off;".into(),
                        "mov.u32 %r_kidx, 0;".into(),
                        format!("L_MS_EP_LOOP_{tag}:"),
                        format!("setp.ge.u32 %p_done, %r_kidx, {rows_per_warp};"),
                        format!("@%p_done bra L_MS_EP_DONE_{tag};"),
                        format!("mad.lo.u32 %r_gr, %r_kidx, {warps}, %r_warp;"),
                        "add.u32 %r_gr, %r_kv_base, %r_gr;".into(),
                        "setp.lt.u32 %p_in, %r_gr, %r_seq_kv;".into(),
                        format!("@!%p_in bra L_MS_EP_DONE_{tag};"),
                        format!("mad.lo.u32 %r_sptr, %r_kidx, {warp_row_s_stride}, %r_p_off;"),
                        format!("mul.wide.u32 %rd_ptr, %r_gr, {global_row_stride};"),
                        "add.u64 %rd_ptr, %rd_ptr, %rd_safe;".into(),
                    ]);
                    emit_smem_f32_atomic_chunks(&mut body, 0, chunks);
                    body.extend([
                        "add.u32 %r_kidx, %r_kidx, 1;".into(),
                        format!("bra L_MS_EP_LOOP_{tag};"),
                        format!("L_MS_EP_DONE_{tag}:"),
                    ]);
                } else {
                    let chunks_per_row = r_bytes / 16;
                    let rows_per_wave = threads_per_block / chunks_per_row;
                    let waves = spec.block_kv / rows_per_wave;
                    let c_mask = chunks_per_row - 1;
                    let r_shift = chunks_per_row.trailing_zeros();
                    let wave_g_bytes = u64::from(rows_per_wave) * global_row_stride;
                    let wave_s_bytes = rows_per_wave * r_bytes;
                    body.extend([
                        format!("and.b32 %r_lc, %r_tid, {c_mask};"),
                        "shl.b32 %r_lc, %r_lc, 4;".into(),
                        format!("shr.u32 %r_lr, %r_tid, {r_shift};"),
                        "add.u32 %r_gr, %r_kv_base, %r_lr;".into(),
                        format!("mul.wide.u32 %rd_ptr, %r_gr, {global_row_stride};"),
                        "cvt.u64.u32 %rd_tmp, %r_lc;".into(),
                        "add.u64 %rd_ptr, %rd_ptr, %rd_safe;".into(),
                        "add.u64 %rd_ptr, %rd_ptr, %rd_tmp;".into(),
                        "and.b32 %r_swz, %r_lr, 3;".into(),
                        "shl.b32 %r_swz, %r_swz, 5;".into(),
                        "xor.b32 %r_off, %r_lc, %r_swz;".into(),
                        format!("mad.lo.u32 %r_sptr, %r_lr, {r_bytes}, {smem_base};"),
                        "add.u32 %r_sptr, %r_sptr, %r_off;".into(),
                    ]);
                    for w in 0..waves {
                        if w > 0 {
                            body.extend([
                                format!("add.u32 %r_gr, %r_gr, {rows_per_wave};"),
                                format!("add.u64 %rd_ptr, %rd_ptr, {wave_g_bytes};"),
                            ]);
                        }
                        let s_op = if w == 0 {
                            "[%r_sptr]".to_string()
                        } else {
                            format!("[%r_sptr + {}]", w * wave_s_bytes)
                        };
                        body.extend([
                            "setp.lt.u32 %p_in, %r_gr, %r_seq_kv;".into(),
                            format!("@!%p_in bra L_MS_EP_DONE_{tag};"),
                            format!("ld.shared.v4.b32 {{%r_a0, %r_a1, %r_a2, %r_a3}}, {s_op};"),
                            "st.global.v4.b32 [%rd_ptr], {%r_a0, %r_a1, %r_a2, %r_a3};".into(),
                        ]);
                    }
                    body.push(format!("L_MS_EP_DONE_{tag}:"));
                }
            }
        } else if kv_2frag {
            emit_gradient_bases(&mut body, spec);
            body.extend([
                format!("mad.lo.u32 %r_kv_row0, {kv_wrow}, 32, %r_group;"),
                "add.u32 %r_kv_row0, %r_kv_base, %r_kv_row0;".into(),
            ]);
            for (frag, row_off, tag_s) in [(0u32, 0u32, "F0"), (1u32, 16u32, "F1")] {
                if row_off > 0 {
                    body.push("add.u32 %r_kv_row0, %r_kv_row0, 16;".into());
                }
                kv_grid.emit_parts_on(&mut body, kv_wcol, &dk_parts, &format!("MS_DKW_{tag_s}"), |body, first, len| {
                    emit_kv_matrix_write(body, spec, (spec.head_dim, first, len), "%rd_dk_base", ("%f_dk", frag * (len / 2)), is_atomic, &format!("L_MS_DK_{tag_s}_{first}"));
                });
                kv_grid.emit_parts_on(&mut body, kv_wcol, &dv_parts, &format!("MS_DVW_{tag_s}"), |body, first, len| {
                    emit_kv_matrix_write(body, spec, (spec.value_dim, first, len), "%rd_dv_base", ("%f_dv", frag * (len / 2)), is_atomic, &format!("L_MS_DV_{tag_s}_{first}"));
                });
            }
        } else {
            if rect_kv {
                body.extend([
                    format!("mad.lo.u32 %r_kv_row0, {kv_wrow}, 16, %r_group;"),
                    "add.u32 %r_kv_row0, %r_kv_base, %r_kv_row0;".into(),
                ]);
            } else {
                body.push("add.u32 %r_kv_row0, %r_kv_base, %r_local_q;".into());
            }
            emit_gradient_bases(&mut body, spec);
            emit_two_row_gradient_writes_on(&mut body, spec, kv_grid, kv_wcol, (&dk_parts, &dv_parts), "L_MS");
        }
    }
    super::emit_pdl_exit(&mut body, spec.uses_pdl, Some("bar.sync 0;"));

    PtxKernel {
        name: spec.symbol.clone(),
        params: attention_params(spec, uses_tma, false),
        directives: KernelDirectives {
            reqntid: Some([threads_per_block, 1, 1]),
            maxntid: None,
            minnctapersm: Some(1),
            reqnctapercluster: None,
        },
        extern_shared_sym: Some("smem_buf".into()),
        reg_decls: with_query_ring([surface::surface_registers(spec, &["0", "1"]), tf32_registers(spec), halves_registers(spec, threads_per_block), f16_ds_registers(spec), vec![
            PtxRegDecl::named(
                PtxType::Pred,
                &[
                    "%p_w0",
                    "%p_done",
                    "%p_in_row",
                    "%p_mask",
                    "%p_m2",
                    "%p_v",
                    "%p_in",
                    "%p_col",
                ],
            ),
            PtxRegDecl::named(
                PtxType::U32,
                &[
                    "%r_tid",
                    "%r_zero",
                    "%r_tid16",
                    "%r_bid_kv_blk",
                    "%r_bid_kv",
                    "%r_bid_bh",
                    "%r_kv_base",
                    "%r_kv_row0",
                    "%r_kv_col",
                    "%r_kv_tok",
                    "%r_lane",
                    "%r_warp",
                    "%r_group",
                    "%r_col_lane",
                    "%r_col_base",
                    "%r_col_cur",
                    "%r_col_b",
                    "%r_row_cur",
                    "%r_local_q",
                    "%r_local_q1",
                    "%r_lm_arow",
                    "%r_warp_arow",
                    "%r_lm_acol",
                    "%r_lm_n_row",
                    "%r_lm_bcol",
                    "%r_lm_b_row",
                    "%r_lm_hi",
                    "%r_lm_col8_b",
                    "%r_lm_b_krow",
                    "%r_row_ld",
                    "%r_col_ld",
                    "%r_atom",
                    "%r_ld_a",
                    "%r_ld_b",
                    "%r_q",
                    "%r_q_end",
                    "%r_q_lim",
                    "%r_q_tok",
                    "%r_q_tok1",
                    "%r_win_hi",
                    "%r_seq_q",
                    "%r_seq_kv",
                    "%r_smem32",
                    "%r_k_addr",
                    "%r_v_addr",
                    "%r_q_addr",
                    "%r_do_addr",
                    "%r_p_addr",
                    "%r_ds_addr",
                    "%r_p_off",
                    "%r_swz",
                    "%r_off",
                    "%r_lr",
                    "%r_lc",
                    "%r_gr",
                    "%r_sptr",
                    "%r_src_sz",
                ],
            ),
            PtxRegDecl::named(
                PtxType::B32,
                &["%r_pack", "%r_a0", "%r_a1", "%r_a2", "%r_a3", "%r_a4", "%r_a5", "%r_a6", "%r_a7", "%r_b0", "%r_b1", "%r_b2", "%r_b3", "%r_b4", "%r_b5", "%r_b6", "%r_b7"],
            ),
            bwd_tma_u64_regs(&["%rd_q_base", "%rd_k_base", "%rd_v_base", "%rd_do_base", "%rd_bh_off", "%rd_out", "%rd_safe", "%rd_use"]),
            PtxRegDecl::bank(PtxType::F32, "%f_s", s_regs_alloc),
            PtxRegDecl::bank(PtxType::F32, "%f_dp", if split_sdp { 1 } else { s_regs_alloc }),
            PtxRegDecl::bank(PtxType::F32, "%f_dk", if keys_walk || !spec.makes_key_grads() { 1 } else { dk_regs }),
            PtxRegDecl::bank(PtxType::F32, "%f_dv", if keys_walk || !spec.makes_key_grads() { 1 } else { dv_regs }),
            PtxRegDecl::bank(PtxType::F32, "%f_dq", if dq_bank_outer == "%f_s" { 1 } else { dq_regs }),
            PtxRegDecl::named(
                PtxType::F32,
                &[
                    "%f_scale",
                    "%f_scale_ln",
                    "%f_cap",
                    "%f_sc_z",
                    "%f_sc_e",
                    "%f_sc_den",
                    "%f_lse0",
                    "%f_lse1",
                    "%f_drow0",
                    "%f_drow1",
                    "%f_tmp",
                    "%f_t",
                    "%f_dcap",
                    "%f_p_val",
                    "%f_ds_val",
                ],
            ),
        ], grid_registers().to_vec(), key_walk_registers(spec)]
        .concat()),
        body: body.into(),
    }
}

/// The bytes of a backward's tile of `P` or `dS` (`[block_q, block_kv]`), each staged for the products of gradients.
pub(super) fn products_tile_bytes(spec: &AttentionCodegenSpec) -> u32 {
    align_up(spec.dtype.checked_tile_bytes(spec.block_q * spec.block_kv).unwrap_or(0), 1024)
}

/// The kernel of a delta call without a dropout for the backward `spec` on `family`, its `params` the call's
/// (`attention_params`): `D = rowsum(dO ∘ O)` of each query row, added into the call's other terms, formed by that backward's own
/// `dP` product (`emit_dp_product`) over a tile of `dO` and the rows of `O` in `V`'s place, and read off its diagonal.
/// One CTA a tile of `block_q` queries of a head, as the forward's grid; 128 threads, with the tensor memory the planner
/// gives it (`plan::output_delta_resources`, whose shared memory its two tiles fill).
/// Unpacks `words` packed 16-bit pairs (`{src_prefix}0..{words}`) into `2 * words` FP32 registers (`{dst_prefix}0..`).
fn emit_unpack_16_pairs(body: &mut Vec<String>, dtype: MmaDType, words: u32, src_prefix: &str, dst_prefix: &str) {
    for i in 0..words {
        match dtype {
            MmaDType::F16 => body.extend([
                format!("mov.b32 {{%h_lo, %h_hi}}, {src_prefix}{i};"),
                format!("cvt.f32.f16 {dst_prefix}{}, %h_lo;", 2 * i),
                format!("cvt.f32.f16 {dst_prefix}{}, %h_hi;", 2 * i + 1),
            ]),
            _ => body.extend([
                format!("shl.b32 %r_cvt, {src_prefix}{i}, 16;"),
                format!("mov.b32 {dst_prefix}{}, %r_cvt;", 2 * i),
                format!("and.b32 %r_cvt, {src_prefix}{i}, 0xFFFF0000;"),
                format!("mov.b32 {dst_prefix}{}, %r_cvt;", 2 * i + 1),
            ]),
        }
    }
}

/// Loads `n ∈ {4, 8}` contiguous 16-bit elements (`n / 2` packed 32-bit words) from `[{ptr} + {byte_off}]`.
fn emit_load_16_vec(body: &mut Vec<String>, pred: &str, ptr: &str, byte_off: u32, words_prefix: &str, n: u32) {
    debug_assert!(matches!(n, 4 | 8));
    let words = n / 2;
    body.extend((0..words).map(|i| format!("mov.b32 {words_prefix}{i}, 0;")));
    if words == 4 {
        body.push(format!(
            "@{pred} ld.global.v4.b32 {{{words_prefix}0, {words_prefix}1, {words_prefix}2, {words_prefix}3}}, [{ptr} + {byte_off}];"
        ));
    } else {
        body.push(format!(
            "@{pred} ld.global.v2.b32 {{{words_prefix}0, {words_prefix}1}}, [{ptr} + {byte_off}];"
        ));
    }
}

/// Loads `n ∈ {4, 8}` contiguous FP32 elements from `[{ptr} + {byte_off}]` into `{dst}0..{n}`.
fn emit_load_f32_vec(body: &mut Vec<String>, pred: &str, ptr: &str, byte_off: u32, dst: &str, n: u32) {
    debug_assert!(matches!(n, 4 | 8));
    body.extend((0..n).map(|i| format!("mov.f32 {dst}{i}, 0f00000000;")));
    body.push(format!(
        "@{pred} ld.global.v4.f32 {{{dst}0, {dst}1, {dst}2, {dst}3}}, [{ptr} + {byte_off}];"
    ));
    if n == 8 {
        body.push(format!(
            "@{pred} ld.global.v4.f32 {{{dst}4, {dst}5, {dst}6, {dst}7}}, [{ptr} + {}];",
            byte_off + 16
        ));
    }
}

/// Coalesced subwarp-per-row FP32 vector dot-product + fused gate pullback kernel for default (`!accurate`)
/// `rime.attention_delta`: zero SMEM, zero TMEM, 512 threads packed into warp-converged subwarps (`row_lanes ∈ {4, 8, 16, 32}`),
/// 100%-coalesced 16-byte `LDG.E.128`/`STG.E.128` vector loads/stores with overlapped `dO`/`O`/`gate` reads, hoisted `D_init`
/// overlapping vector loads and subwarp butterfly reduction, and exact rounded 16-bit `dO_eff` matching `ptr_do_eff` when gated.
fn build_attention_delta_vector_kernel(spec: &AttentionCodegenSpec, params: Vec<PtxParam>, threads: u32) -> PtxKernel {
    let (bq, dv) = (spec.block_q, spec.value_dim);
    let grad = grad_tile(spec).0;
    let do_wide = grad == MmaDType::Tf32;
    let o_wide = !spec.narrow_output();
    let gate = spec.surface.gate;
    let elem = spec.dtype.checked_tile_bytes(1).unwrap_or(2);
    let do_elem = if do_wide { 4 } else { elem };
    let o_elem = if o_wide { 4 } else { elem };
    let g_elem = gate.map_or(elem, |g| g.dtype.element_bytes());
    let g_wide = gate.is_some_and(|g| g.dtype == crate::codegen::reduction::ReductionIoDType::F32);
    // `tile_family` guarantees `dv % (16 / elem) == 0`, so `vec_w = 16 / max(do_elem, o_elem, g_elem) ∈ {4, 8}`
    // always divides `dv` and issues full 16-byte `LDG.E.128`/`STG.E.128` transactions.
    let vec_w = 16 / do_elem.max(o_elem).max(g_elem);
    debug_assert!(matches!(vec_w, 4 | 8) && dv.is_multiple_of(vec_w));
    let mut row_lanes = (dv / vec_w).clamp(1, 32).next_power_of_two().max(4);
    while row_lanes < 32 && !bq.is_multiple_of(32 / row_lanes) {
        row_lanes *= 2;
    }
    let subwarps = threads / row_lanes;
    let iters = dv.div_ceil(row_lanes * vec_w);
    let need_col_check = !dv.is_multiple_of(row_lanes * vec_w);

    let emit_store_16_vec = |body: &mut Vec<String>, pred: &str, ptr: &str, words_prefix: &str, n: u32| {
        debug_assert!(matches!(n, 4 | 8));
        if n == 8 {
            body.push(format!(
                "@{pred} st.global.v4.b32 [{ptr} + 0], {{{words_prefix}0, {words_prefix}1, {words_prefix}2, {words_prefix}3}};"
            ));
        } else {
            body.push(format!(
                "@{pred} st.global.v2.b32 [{ptr} + 0], {{{words_prefix}0, {words_prefix}1}};"
            ));
        }
    };
    let emit_store_f32_vec = |body: &mut Vec<String>, pred: &str, ptr: &str, src: &str, n: u32| {
        debug_assert_eq!(n, 4);
        body.push(format!(
            "@{pred} st.global.v4.f32 [{ptr} + 0], {{{src}0, {src}1, {src}2, {src}3}};"
        ));
    };

    let mut body: Vec<String> = Vec::with_capacity(256);
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.extend([
        "mov.u32 %r_tid, %tid.x;".into(),
        format!("and.b32 %r_slane, %r_tid, {};", row_lanes - 1),
        format!("shr.u32 %r_sub, %r_tid, {};", row_lanes.trailing_zeros()),
        "setp.eq.u32 %p_w0, %r_slane, 0;".into(),
        "mov.u32 %r_bid_q, %ctaid.x;".into(),
        format!("mul.lo.u32 %r_q_row_base, %r_bid_q, {bq};"),
        "ld.param.u32 %r_seq_q, [seq_q];".into(),
        "ld.param.u64 %rd_do_base, [ptr_do];".into(),
        "cvta.to.global.u64 %rd_do_base, %rd_do_base;".into(),
        "ld.param.u64 %rd_o_base, [ptr_d_row];".into(),
        "cvta.to.global.u64 %rd_o_base, %rd_o_base;".into(),
        "ld.param.u64 %rd_dq_base, [ptr_dq];".into(),
        "cvta.to.global.u64 %rd_dq_base, %rd_dq_base;".into(),
    ]);
    if gate.is_some() {
        body.extend([
            "ld.param.u64 %rd_g_base, [ptr_gate];".into(),
            "cvta.to.global.u64 %rd_g_base, %rd_g_base;".into(),
            "ld.param.u64 %rd_dg_base, [ptr_dgate];".into(),
            "cvta.to.global.u64 %rd_dg_base, %rd_dg_base;".into(),
            "ld.param.u64 %rd_de_base, [ptr_do_eff];".into(),
            "cvta.to.global.u64 %rd_de_base, %rd_de_base;".into(),
        ]);
    }
    surface::emit_forward_heads(&mut body, spec);
    body.extend([
        "mov.u32 %r_row, %r_sub;".into(),
        "L_DV_ROW:".into(),
        format!("setp.ge.u32 %p_done, %r_row, {bq};"),
        "@%p_done bra L_DV_EXIT;".into(),
        "add.u32 %r_tok, %r_q_row_base, %r_row;".into(),
        "setp.lt.u32 %p_in_q, %r_tok, %r_seq_q;".into(),
        "and.pred %p_w0_q, %p_in_q, %p_w0;".into(),
    ]);
    // Hoist subwarp leader's `D_init` load before the row's `dO`/`O`/`gate` vector loads and butterfly reduction.
    surface::emit_stats_row_offset(&mut body, ("%r_bid_bh", "%r_tok"), "%rd_dq_ptr");
    body.extend([
        "add.u64 %rd_dq_ptr, %rd_dq_base, %rd_off;".into(),
        "mov.f32 %f_dinit, 0f00000000;".into(),
        "@%p_w0_q ld.global.f32 %f_dinit, [%rd_dq_ptr];".into(),
    ]);
    surface::emit_row_address(&mut body, spec, Side::Query, "%rd_do_row", "%rd_do_base", ("%r_tok", "%r_seq_q"), ("%r_bid_bh", "%r_q_head"), do_elem * dv);
    surface::emit_row_address(&mut body, spec, Side::Query, "%rd_o_row", "%rd_o_base", ("%r_tok", "%r_seq_q"), ("%r_bid_bh", "%r_q_head"), o_elem * dv);
    if let Some(gate) = gate {
        let g_width = if gate.per_head { 1 } else { dv };
        surface::emit_row_address(&mut body, spec, Side::Query, "%rd_gate_row", "%rd_g_base", ("%r_tok", "%r_seq_q"), ("%r_bid_bh", "%r_q_head"), g_elem * g_width);
        surface::emit_row_address(&mut body, spec, Side::Query, "%rd_dg_row", "%rd_dg_base", ("%r_tok", "%r_seq_q"), ("%r_bid_bh", "%r_q_head"), g_elem * g_width);
        surface::emit_row_address(&mut body, spec, Side::Query, "%rd_de_row", "%rd_de_base", ("%r_tok", "%r_seq_q"), ("%r_bid_bh", "%r_q_head"), do_elem * dv);
        if gate.per_head {
            if g_wide {
                body.extend([
                    "mov.f32 %f_gx, 0f00000000;".into(),
                    "@%p_in_q ld.global.f32 %f_gx, [%rd_gate_row];".into(),
                ]);
            } else {
                body.extend([
                    "mov.b16 %h_glo, 0;".into(),
                    "@%p_in_q ld.global.b16 %h_glo, [%rd_gate_row];".into(),
                    "mov.b32 %r_gw, {%h_glo, %h_glo};".into(),
                ]);
                surface::emit_gate_element(&mut body, gate.dtype, "%r_gw", false);
            }
            surface::emit_gate_act(&mut body, gate.act, true);
            body.push("mov.f32 %f_gsum, 0f00000000;".into());
        }
    }
    body.push("mov.f32 %f_dsum, 0f00000000;".into());

    let cvt2 = if spec.dtype == MmaDType::F16 { "cvt.rn.f16x2.f32" } else { "cvt.rn.bf16x2.f32" };
    let g_cvt2 = if gate.is_some_and(|g| g.dtype == crate::codegen::reduction::ReductionIoDType::F16) {
        "cvt.rn.f16x2.f32"
    } else {
        "cvt.rn.bf16x2.f32"
    };
    let g_cvt1 = if gate.is_some_and(|g| g.dtype == crate::codegen::reduction::ReductionIoDType::F16) {
        "cvt.rn.f16.f32"
    } else {
        "cvt.rn.bf16.f32"
    };
    for step in 0..iters {
        let base_c = step * row_lanes * vec_w;
        body.push(format!("shl.b32 %r_col, %r_slane, {};", vec_w.trailing_zeros()));
        if base_c > 0 {
            body.push(format!("add.u32 %r_col, %r_col, {base_c};"));
        }
        let pred = if need_col_check {
            body.extend([
                format!("setp.lt.u32 %p_in_c, %r_col, {dv};"),
                "and.pred %p_in_c, %p_in_c, %p_in_q;".into(),
            ]);
            "%p_in_c"
        } else {
            "%p_in_q"
        };
        // Issue `dO`, `O`, and optional elementwise `gate` loads back-to-back into disjoint registers
        // before any unpack instruction so all HBM reads overlap in flight.
        body.extend([
            format!("mul.wide.u32 %rd_off, %r_col, {do_elem};"),
            "add.u64 %rd_ptr, %rd_do_row, %rd_off;".into(),
        ]);
        if do_wide {
            emit_load_f32_vec(&mut body, pred, "%rd_ptr", 0, "%f_p", vec_w);
        } else {
            emit_load_16_vec(&mut body, pred, "%rd_ptr", 0, "%r_dv", vec_w);
        }
        body.extend([
            format!("mul.wide.u32 %rd_off, %r_col, {o_elem};"),
            "add.u64 %rd_ptr, %rd_o_row, %rd_off;".into(),
        ]);
        if o_wide {
            emit_load_f32_vec(&mut body, pred, "%rd_ptr", 0, "%f_x", vec_w);
        } else {
            emit_load_16_vec(&mut body, pred, "%rd_ptr", 0, "%r_ov", vec_w);
        }
        if gate.is_some_and(|g| !g.per_head) {
            body.extend([
                format!("mul.wide.u32 %rd_off, %r_col, {g_elem};"),
                "add.u64 %rd_ptr, %rd_gate_row, %rd_off;".into(),
            ]);
            if g_wide {
                body.extend((0..4).map(|k| format!("mov.b32 %r_gw{k}, 0;")));
                body.push(format!("@{pred} ld.global.v4.b32 {{%r_gw0, %r_gw1, %r_gw2, %r_gw3}}, [%rd_ptr + 0];"));
            } else {
                emit_load_16_vec(&mut body, pred, "%rd_ptr", 0, "%r_gw", vec_w);
            }
        }
        if !do_wide {
            emit_unpack_16_pairs(&mut body, spec.dtype, vec_w / 2, "%r_dv", "%f_p");
        }
        if !o_wide {
            emit_unpack_16_pairs(&mut body, spec.dtype, vec_w / 2, "%r_ov", "%f_x");
        }

        if let Some(gate) = gate {
            let scale = format!("0f{:08X}", gate.scale);
            for i in 0..vec_w {
                if !gate.per_head {
                    if g_wide {
                        body.push(format!("mov.b32 %f_gx, %r_gw{i};"));
                    } else {
                        surface::emit_gate_element(&mut body, gate.dtype, &format!("%r_gw{}", i / 2), (i & 1) == 1);
                    }
                    surface::emit_gate_act(&mut body, gate.act, true);
                }
                body.extend([
                    format!("mul.f32 %f_gt0, %f_p{i}, {scale};"),
                    format!("mul.f32 %f_p{i}, %f_gt0, %f_ga;"),
                    format!("mul.f32 %f_gt0, %f_gt0, %f_x{i};"),
                    format!("mul.f32 %f_dg{i}, %f_gt0, %f_gd;"),
                ]);
                if gate.per_head {
                    body.push(format!("add.f32 %f_gsum, %f_gsum, %f_dg{i};"));
                }
            }
            if !gate.per_head {
                body.extend([
                    format!("mul.wide.u32 %rd_off, %r_col, {g_elem};"),
                    "add.u64 %rd_ptr, %rd_dg_row, %rd_off;".into(),
                ]);
                if g_wide {
                    emit_store_f32_vec(&mut body, pred, "%rd_ptr", "%f_dg", vec_w);
                } else {
                    for pair in 0..vec_w / 2 {
                        body.push(format!("{g_cvt2} %r_dg{pair}, %f_dg{}, %f_dg{};", 2 * pair + 1, 2 * pair));
                    }
                    emit_store_16_vec(&mut body, pred, "%rd_ptr", "%r_dg", vec_w);
                }
            }
            body.extend([
                format!("mul.wide.u32 %rd_off, %r_col, {do_elem};"),
                "add.u64 %rd_ptr, %rd_de_row, %rd_off;".into(),
            ]);
            if do_wide {
                emit_store_f32_vec(&mut body, pred, "%rd_ptr", "%f_p", vec_w);
            } else {
                for pair in 0..vec_w / 2 {
                    body.push(format!("{cvt2} %r_dv{pair}, %f_p{}, %f_p{};", 2 * pair + 1, 2 * pair));
                }
                emit_store_16_vec(&mut body, pred, "%rd_ptr", "%r_dv", vec_w);
                // Match `D` to the exact rounded 16-bit `dO_eff` just written to `ptr_do_eff`.
                emit_unpack_16_pairs(&mut body, spec.dtype, vec_w / 2, "%r_dv", "%f_p");
            }
        }

        for i in 0..vec_w {
            body.push(format!("fma.rn.f32 %f_dsum, %f_p{i}, %f_x{i}, %f_dsum;"));
        }
    }

    // Subwarp butterfly reduction across `row_lanes` lanes (`delta = row_lanes/2 .. 1`).
    let mut delta = row_lanes / 2;
    while delta >= 1 {
        body.extend([
            "mov.b32 %r_shfl, %f_dsum;".into(),
            format!("shfl.sync.bfly.b32 %r_shfl, %r_shfl, {delta}, 31, 0xffffffff;"),
            "mov.b32 %f_tmp, %r_shfl;".into(),
            "add.f32 %f_dsum, %f_dsum, %f_tmp;".into(),
        ]);
        if gate.is_some_and(|g| g.per_head) {
            body.extend([
                "mov.b32 %r_shfl, %f_gsum;".into(),
                format!("shfl.sync.bfly.b32 %r_shfl, %r_shfl, {delta}, 31, 0xffffffff;"),
                "mov.b32 %f_tmp, %r_shfl;".into(),
                "add.f32 %f_gsum, %f_gsum, %f_tmp;".into(),
            ]);
        }
        delta /= 2;
    }
    body.extend([
        "@%p_w0_q add.f32 %f_dsum, %f_dsum, %f_dinit;".into(),
        "@%p_w0_q st.global.f32 [%rd_dq_ptr], %f_dsum;".into(),
    ]);
    if gate.is_some_and(|g| g.per_head) {
        if g_wide {
            body.push("@%p_w0_q st.global.f32 [%rd_dg_row], %f_gsum;".into());
        } else {
            body.extend([
                format!("{g_cvt1} %h_glo, %f_gsum;"),
                "@%p_w0_q st.global.b16 [%rd_dg_row], %h_glo;".into(),
            ]);
        }
    }
    body.extend([
        format!("add.u32 %r_row, %r_row, {subwarps};"),
        "bra L_DV_ROW;".into(),
        "L_DV_EXIT:".into(),
    ]);
    super::emit_pdl_exit(&mut body, spec.uses_pdl, None);

    let mut u64_regs = vec!["%rd_do_base", "%rd_o_base", "%rd_dq_base", "%rd_dq_ptr", "%rd_do_row", "%rd_o_row", "%rd_off", "%rd_ptr"];
    if gate.is_some() {
        u64_regs.extend(["%rd_g_base", "%rd_dg_base", "%rd_de_base"]);
    }
    let dg_bank = if gate.is_some() {
        vec![PtxRegDecl::bank(PtxType::F32, "%f_dg", vec_w)]
    } else {
        Vec::new()
    };

    PtxKernel {
        name: spec.symbol.clone(),
        params,
        directives: KernelDirectives {
            reqntid: Some([threads, 1, 1]),
            maxntid: None,
            minnctapersm: Some(1),
            reqnctapercluster: None,
        },
        extern_shared_sym: None,
        reg_decls: [
            surface::surface_registers(spec, &["0"]),
            dg_bank,
            vec![
                PtxRegDecl::named(PtxType::Pred, &["%p_w0", "%p_w0_q", "%p_done", "%p_in_q", "%p_in_c"]),
                PtxRegDecl::named(
                    PtxType::U32,
                    &[
                        "%r_tid",
                        "%r_slane",
                        "%r_sub",
                        "%r_bid_q",
                        "%r_bid_bh",
                        "%r_bid_kv",
                        "%r_q_row_base",
                        "%r_seq_q",
                        "%r_row",
                        "%r_tok",
                        "%r_col",
                        "%r_cvt",
                    ],
                ),
                PtxRegDecl::named(
                    PtxType::B32,
                    &["%r_dv0", "%r_dv1", "%r_dv2", "%r_dv3", "%r_ov0", "%r_ov1", "%r_ov2", "%r_ov3", "%r_shfl"],
                ),
                PtxRegDecl::named(PtxType::B16, &["%h_lo", "%h_hi"]),
                PtxRegDecl::named(PtxType::U64, &u64_regs),
                PtxRegDecl::bank(PtxType::F32, "%f_p", vec_w),
                PtxRegDecl::bank(PtxType::F32, "%f_x", vec_w),
                PtxRegDecl::named(PtxType::F32, &["%f_dsum", "%f_dinit", "%f_tmp"]),
            ],
        ]
        .concat(),
        body: body.into(),
    }
}

pub(super) fn build_attention_delta_kernel(
    spec: &AttentionCodegenSpec,
    family: NvidiaIsaFamily,
    params: Vec<PtxParam>,
    tmem: u32,
    threads: u32,
) -> PtxKernel {
    if !spec.surface.accurate {
        return build_attention_delta_vector_kernel(spec, params, threads);
    }
    // A tile's diagonal lies in the rows of `O` of its own queries: its products are no wider than its queries.
    let spec = &AttentionCodegenSpec { block_kv: spec.block_kv.min(spec.block_q), ..spec.clone() };
    // The tiles span the value head's columns (`value_cols`), zeros past a narrower head.
    let (bq, bkv, dv, cols) = (spec.block_q, spec.block_kv, spec.value_dim, spec.value_cols());
    let v_swz = effective_local_swizzle(spec.dtype, cols, spec.swizzle);
    // `dO`'s tile of its own words (`grad_tile`), or an fp32 gradient's halves' tiles where the products read them from
    // tiles (`halves_tiled`); `O`'s of the call's type.
    let (grad, grad_swz) = grad_tile(spec);
    let tiled = spec.surface.split_grads && halves_tiled(family);
    let half_tile = align_up(spec.dtype.checked_tile_bytes(bq * cols).unwrap_or(0), 1024);
    let do_bytes = if tiled { 2 * half_tile } else { align_up(grad.checked_tile_bytes(bq * cols).unwrap_or(0), 1024) };
    let (do_off, o_off) = (1024u32, 1024 + do_bytes);
    let blackwell = matches!(family, NvidiaIsaFamily::BlackwellTcgen05Tmem);
    let dp_family = match family {
        NvidiaIsaFamily::BlackwellTcgen05Tmem => DpFamily::Tcgen05 { bar_off: 0, a_off: 0, a_lo_off: 0, b_off: 0, dst_off: 0 },
        NvidiaIsaFamily::HopperWgmmaTma => DpFamily::Wgmma,
        NvidiaIsaFamily::BlackwellConsumerMmaTma => DpFamily::MmaSync { uses_tma: true, staged: false, double_b: true },
        NvidiaIsaFamily::AmpereAdaMmaSync => DpFamily::MmaSync { uses_tma: false, staged: false, double_b: true },
    };
    // `dO` and `O` as the backward's loaders land them, which its product reads: atoms where TMA lands them, plain rows where
    // copies do.
    let atoms = !matches!(dp_family, DpFamily::MmaSync { uses_tma: false, .. });
    // Where the product is in registers, each column group's part of its columns (`WarpGrid`): 32 rows of queries take
    // two column groups of the four warps.
    let s_parts = if blackwell { vec![(0, bkv)] } else { WarpGrid::of(bq, threads).parts(bkv, 8) };
    let s_regs = s_parts[0].1 / 2;
    let elem = spec.dtype.checked_tile_bytes(1).unwrap_or(2);

    let mut body: Vec<String> = Vec::new();
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.extend([
        "mov.u32 %r_tid, %tid.x;".into(),
        "and.b32 %r_lane, %r_tid, 31;".into(),
        "shr.u32 %r_warp, %r_tid, 5;".into(),
        "shr.u32 %r_group, %r_lane, 2;".into(),
        "and.b32 %r_col_lane, %r_lane, 3;".into(),
        "mov.u32 %r_bid_q, %ctaid.x;".into(),
        format!("mul.lo.u32 %r_q_row_base, %r_bid_q, {bq};"),
        "ld.param.u32 %r_seq_q, [seq_q];".into(),
        "mov.u64 %rd_smem, smem_buf;".into(),
        "cvt.u32.u64 %r_smem32, %rd_smem;".into(),
        format!("add.u32 %r_do_addr, %r_smem32, {do_off};"),
        format!("add.u32 %r_o_addr, %r_smem32, {o_off};"),
        "setp.eq.u32 %p_w0, %r_tid, 0;".into(),
    ]);
    if tiled {
        body.push(format!("add.u32 {LO_HALF}, %r_smem32, {};", do_off + half_tile));
    }
    surface::emit_forward_heads(&mut body, spec);
    if blackwell {
        body.extend([
            "@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + 0], 1;".into(),
            "setp.lt.u32 %p_alloc, %r_tid, 32;".into(),
        ]);
        cute::emit_tmem_alloc(&mut body, 1, "%p_alloc", "L_DELTA_ALLOCATED", "%r_smem32 + 8", tmem);
    }
    // Rows `q0 + j * bkv` on of `O` take `V`'s place in tile `j`; every tile's queries are some tile of `O`'s rows.
    for j in 0..bq.div_ceil(bkv) {
        // The tile of `dO` once, then this tile of `O` (each `wide` where it arrives in fp32): a row a thread, eight columns at
        // a time, zeros past the queries.
        for (what, rows, param, addr, first, wide, (words, swizzle)) in [
            ("DO", bq, "ptr_do", "%r_do_addr", 0, grad == MmaDType::Tf32, if tiled { (spec.dtype, v_swz) } else { (grad, grad_swz) }),
            ("O", bkv, "ptr_d_row", "%r_o_addr", j * bkv, !spec.narrow_output(), (spec.dtype, v_swz)),
        ] {
            if what == "DO" && j > 0 {
                continue;
            }
            body.extend([
                format!("setp.lt.u32 %p_stage, %r_tid, {rows};"),
                "add.u32 %r_tok, %r_q_row_base, %r_tid;".into(),
                format!("add.u32 %r_tok, %r_tok, {first};"),
                "setp.lt.u32 %p_in_q, %r_tok, %r_seq_q;".into(),
                "and.pred %p_in_q, %p_in_q, %p_stage;".into(),
                format!("ld.param.u64 %rd_base, [{param}];"),
                "cvta.to.global.u64 %rd_base, %rd_base;".into(),
            ]);
            let row_bytes = if wide { 4 * dv } else { elem * dv };
            surface::emit_row_address(&mut body, spec, Side::Query, "%rd_row", "%rd_base", ("%r_tok", "%r_seq_q"), ("%r_bid_bh", "%r_q_head"), row_bytes);
            let gate = spec.surface.gate.filter(|_| what == "DO");
            if let Some(gate) = gate {
                emit_delta_gate_rows(&mut body, spec, gate);
            }
            for c in 0..cols / 8 {
                // The tile's columns past the head stay zeros.
                let inside = c < dv / 8;
                if inside && wide {
                    emit_load_f32_vec(&mut body, "%p_in_q", "%rd_row", c * 32, "%f_p", 8);
                } else if inside {
                    emit_load_16_vec(&mut body, "%p_in_q", "%rd_row", c * 16, "%r_v", 8);
                    emit_unpack_16_pairs(&mut body, spec.dtype, 4, "%r_v", "%f_p");
                } else {
                    body.extend((0..8).map(|i| format!("mov.f32 %f_p{i}, 0f00000000;")));
                }
                if let Some(gate) = gate.filter(|_| inside) {
                    emit_delta_gate_chunk(&mut body, spec, gate, c);
                }
                emit_store_8_elems_swizzled(&mut body, words, (atoms, swizzle), rows, cols, addr, "%r_tid", c * 8, "%f_p", Some("%p_stage"));
                // An fp32 gradient's second half (`halves_tiled`): what each element's nearest, `%r_p0..3`, leaves of it.
                if tiled && what == "DO" {
                    for pair in 0..4u32 {
                        emit_rest_of(&mut body, spec.dtype, &format!("%r_p{pair}"), (&format!("%f_p{}", 2 * pair), &format!("%f_p{}", 2 * pair + 1)));
                    }
                    emit_store_8_elems_swizzled(&mut body, words, (atoms, swizzle), rows, cols, LO_HALF, "%r_tid", c * 8, "%f_p", Some("%p_stage"));
                }
            }
            if let Some(gate) = gate.filter(|gate| gate.per_head) {
                if gate.dtype == crate::codegen::reduction::ReductionIoDType::F32 {
                    body.push("@%p_in_q st.global.f32 [%rd_dg_row], %f_gsum;".into());
                } else {
                    let cvt = if gate.dtype == crate::codegen::reduction::ReductionIoDType::F16 { "cvt.rn.f16.f32" } else { "cvt.rn.bf16.f32" };
                    body.extend([format!("{cvt} %h_glo, %f_gsum;"), "@%p_in_q st.global.b16 [%rd_dg_row], %h_glo;".into()]);
                }
            }
        }
        // The tensor cores of Hopper and Blackwell read shared memory through the async proxy, after these stores.
        if matches!(dp_family, DpFamily::Tcgen05 { .. } | DpFamily::Wgmma) {
            body.push("fence.proxy.async.shared::cta;".into());
        }
        body.push("bar.sync 0;".into());
        if j == 0 && blackwell {
            body.extend([
                "tcgen05.fence::after_thread_sync;".into(),
                "ld.shared.u32 %r_tmem, [%r_smem32 + 8];".into(),
                "setp.eq.u32 %p_mma, %r_tid, 0;".into(),
                "setp.ne.u32 %p_acc_zero, %r_tid, %r_tid;".into(),
                "setp.eq.u32 %p_acc_one, %r_tid, %r_tid;".into(),
            ]);
        }
        if j == 0 && !blackwell {
            WarpGrid::of(bq, threads).emit(&mut body);
            if matches!(dp_family, DpFamily::Wgmma) && bq == 128 {
                body.push("shr.u32 %r_wg_idx, %r_warp, 2;".into());
            }
        }
        if j == 0 && matches!(dp_family, DpFamily::MmaSync { .. }) {
            emit_mma_sync_lanes(&mut body);
        }
        // The backward's own product, then each row's element of its diagonal into `%f_d`, `%p_diag` where the thread
        // holds it.
        match dp_family {
            DpFamily::Tcgen05 { .. } => {
                emit_dp_product(&mut body, spec, dp_family, ("%r_do_addr", "%r_o_addr"), "%r_tmem", (0, bkv));
                emit_mbarrier_wait_phase(&mut body, 0, &(j % 2).to_string(), false, &format!("DELTA{j}"));
                body.push("tcgen05.fence::after_thread_sync;".into());
                emit_tcgen05_local_row_map(&mut body, bq, "%r_tid", "%r_warp", "%r_local_q", "%p_active_q", "%r_lane");
                // A warp holds `bq / 4` rows from its first one on; those of this tile of columns lie in a window of
                // `width` of the product's columns, from the first row's column, kept within the columns it wrote.
                let width = (bq / 4).min(bkv);
                body.extend([
                    "shfl.sync.idx.b32 %r_first, %r_local_q, 0, 31, 0xffffffff;".into(),
                    format!("sub.u32 %r_dcol, %r_first, {};", j * bkv),
                    "max.s32 %r_dcol, %r_dcol, 0;".into(),
                    format!("min.s32 %r_dcol, %r_dcol, {};", bkv - width),
                    "shl.b32 %r_trow, %r_warp, 21;".into(),
                    "add.u32 %r_trow, %r_trow, %r_tmem;".into(),
                    "add.u32 %r_trow, %r_trow, %r_dcol;".into(),
                ]);
                let x_regs: Vec<String> = (0..width).map(|i| format!("%f_x{i}")).collect();
                let x_refs: Vec<&str> = x_regs.iter().map(String::as_str).collect();
                cute::emit_tcgen05_ld(&mut body, cute::Tcgen05LdShape::S32x32b, &x_refs, "%r_trow");
                cute::emit_tcgen05_wait_ld(&mut body);
                body.extend([
                    // The row's column of this tile, and its place in the window.
                    format!("sub.u32 %r_at, %r_local_q, {};", j * bkv),
                    "setp.lt.u32 %p_diag, %r_at, 0x80000000;".into(),
                    format!("setp.lt.u32 %p_stage, %r_at, {bkv};"),
                    "and.pred %p_diag, %p_diag, %p_stage;".into(),
                    "and.pred %p_diag, %p_diag, %p_active_q;".into(),
                    "sub.u32 %r_at, %r_at, %r_dcol;".into(),
                ]);
                for i in 0..width {
                    body.extend([format!("setp.eq.u32 %p_stage, %r_at, {i};"), format!("@%p_stage mov.f32 %f_d0, %f_x{i};")]);
                }
                // Every warp's reads of the diagonal come before the next tile's product, and the last before the free:
                // tensor memory goes back before the store.
                emit_tmem_barrier(&mut body, 1);
                emit_delta_store(&mut body, "%r_local_q", "%f_d0", "%p_diag");
            }
            DpFamily::Wgmma | DpFamily::MmaSync { .. } => {
                let grid = WarpGrid::of(bq, threads);
                grid.emit_parts(&mut body, &s_parts, &format!("DELTA{j}"), |body, first, len| {
                    emit_dp_product(body, spec, dp_family, ("%r_do_addr", "%r_o_addr"), "%f_dp", (first, len));
                });
                if matches!(dp_family, DpFamily::Wgmma) {
                    cute::emit_wgmma_wait(&mut body, 0);
                }
                // A thread's columns: its lane's pair in each group of 8 of its column group's part (parts alike).
                body.extend(["mad.lo.u32 %r_local_q, %r_wrow, 16, %r_group;".into(), "shl.b32 %r_dcol, %r_col_lane, 1;".into()]);
                if grid.cols > 1 {
                    body.push(format!("mad.lo.u32 %r_dcol, %r_wcol, {}, %r_dcol;", s_parts[0].1));
                }
                for (slot, row) in [(0u32, "%r_local_q"), (1, "%r_local_q1")] {
                    if slot == 1 {
                        body.push("add.u32 %r_local_q1, %r_local_q, 8;".into());
                    }
                    body.extend([format!("sub.u32 %r_at, {row}, {};", j * bkv), "setp.ne.u32 %p_diag, %r_tid, %r_tid;".into()]);
                    for g in 0..s_parts[0].1 / 8 {
                        for sub in 0..2u32 {
                            body.extend([
                                format!("add.u32 %r_first, %r_dcol, {};", 8 * g + sub),
                                "setp.eq.u32 %p_stage, %r_first, %r_at;".into(),
                                format!("@%p_stage mov.f32 %f_d{slot}, %f_dp{};", g * 4 + 2 * slot + sub),
                                "or.pred %p_diag, %p_diag, %p_stage;".into(),
                            ]);
                        }
                    }
                    emit_delta_store(&mut body, row, &format!("%f_d{slot}"), "%p_diag");
                }
            }
        }
        // Every warp's reads of the diagonal come before the next tile's stores into shared memory.
        if !blackwell {
            body.push("bar.sync 0;".into());
        }
    }
    if blackwell {
        body.extend([
            "@!%p_alloc bra L_DELTA_FREED;".into(),
            format!("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r_tmem, {tmem};"),
            "L_DELTA_FREED:".into(),
        ]);
    }
    super::emit_pdl_exit(&mut body, spec.uses_pdl, None);

    PtxKernel {
        name: spec.symbol.clone(),
        params,
        directives: KernelDirectives { reqntid: Some([threads, 1, 1]), maxntid: None, minnctapersm: Some(1), reqnctapercluster: None },
        extern_shared_sym: Some("smem_buf".into()),
        reg_decls: [surface::surface_registers(spec, &["0"]), tf32_registers(spec), halves_registers(spec, threads), vec![
            PtxRegDecl::named(PtxType::Pred, &["%p_w0", "%p_alloc", "%p_stage", "%p_in_q", "%p_diag", "%p_mma", "%p_mma_acc", "%p_mma_k", "%p_acc_zero", "%p_acc_one", "%p_done", "%p_active_q"]),
            PtxRegDecl::named(PtxType::U32, &[
                "%r_tid", "%r_lane", "%r_warp", "%r_group", "%r_col_lane", "%r_bid_q", "%r_bid_bh", "%r_bid_kv", "%r_q_row_base",
                "%r_seq_q", "%r_smem32", "%r_do_addr", "%r_o_addr", "%r_tok", "%r_local_q", "%r_local_q1", "%r_first",
                "%r_dcol", "%r_trow", "%r_at", "%r_step_a", "%r_step_b", "%r_p_off", "%r_swz", "%r_cvt",
                "%r_lm_arow", "%r_warp_arow", "%r_lm_acol", "%r_lm_n_row", "%r_lm_bcol", "%r_lm_b_row", "%r_lm_hi", "%r_lm_col8_b",
                "%r_lm_b_krow", "%r_ld_a", "%r_ld_b", "%r_zero", "%r_row_ld", "%r_col_ld", "%r_atom",
                "%r_wg_idx", "%r_a_wg", "%r_b_wg",
            ]),
            PtxRegDecl::named(PtxType::B32, &["%r_v0", "%r_v1", "%r_v2", "%r_v3", "%r_p0", "%r_p1", "%r_p2", "%r_p3", "%r_a0", "%r_a1", "%r_a2", "%r_a3", "%r_a4", "%r_a5", "%r_a6", "%r_a7", "%r_b0", "%r_b1", "%r_b2", "%r_b3", "%r_b4", "%r_b5", "%r_b6", "%r_b7"]),
            PtxRegDecl::named(PtxType::B16, &["%h_lo", "%h_hi", "%h_p0", "%h_p1", "%h_p2", "%h_p3"]),
            PtxRegDecl::named(PtxType::U64, &["%rd_smem", "%rd_base", "%rd_row", "%rd_tmp", "%rd_off", "%rd_ptr"]),
            // `tcgen05.mma` takes its descriptors, tensor memory address and instruction descriptor untyped.
            PtxRegDecl::named(PtxType::B64, &["%rd_desc_a", "%rd_desc_b"]),
            PtxRegDecl::named(PtxType::B32, &["%r_tmem", "%r_idesc"]),
            PtxRegDecl::bank(PtxType::F32, "%f_p", 8),
            PtxRegDecl::bank(PtxType::F32, "%f_dp", s_regs),
            PtxRegDecl::bank(PtxType::F32, "%f_x", 32),
            PtxRegDecl::named(PtxType::F32, &["%f_d0", "%f_d1", "%f_terms"]),
        ], grid_registers().to_vec()]
        .concat(),
        body: body.into(),
    }
}

/// Emits, where a deterministic call sums its bias's gradient over each key's rows (`Bias::grads_sum_columns`), the adds of
/// a tile's columns once its products have read `dS` (after a meeting of the CTA's `threads` where `meet_first`, as when
/// each warp's products finish apart): each warp's sums of the columns its leading lanes hold (`%f_gcol`, two of each
/// group of eight of its column group's part of the keys, `emit_two_row_bwd_p_and_ds_stage_bar`) into its row of warps' row of
/// the tile of `dS` at `scratch` (`grid`), and once the CTA meets, thread `t`'s column summed over the rows of warps in
/// their order and added by it alone. Each word of the
/// gradient, which one CTA alone adds into, so takes its adds in one order.
fn emit_ordered_columns(body: &mut Vec<String>, spec: &AttentionCodegenSpec, grid: WarpGrid, scratch: &str, meet_first: bool, tag: &str) {
    emit_ordered_columns_bar(body, spec, grid, scratch, meet_first, tag, spec.block_kv, "%r_kv_base", "%r_tid", "bar.sync 0;");
}

#[allow(clippy::too_many_arguments)]
fn emit_ordered_columns_bar(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    grid: WarpGrid,
    scratch: &str,
    meet_first: bool,
    tag: &str,
    tile_kv: u32,
    kv_base_reg: &str,
    tid_reg: &str,
    bar: &str,
) {
    if !(spec.surface.deterministic && surface::bias_sums_columns(spec)) {
        return;
    }
    // A row of the scratch for each row of warps, whose column groups' parts of the keys lie side by side in it.
    let (row_bytes, part) = (4 * tile_kv, tile_kv / grid.cols);
    if meet_first {
        body.push(bar.into());
    }
    body.extend([
        format!("mul.lo.u32 %r_gc_at, %r_wrow, {row_bytes};"),
        if grid.cols > 1 {
            format!("mad.lo.u32 %r_gc_at, %r_wcol, {}, %r_gc_at;", 4 * part)
        } else {
            "mov.u32 %r_gc_at, %r_gc_at;".into()
        },
        "mad.lo.u32 %r_gc_at, %r_col_lane, 8, %r_gc_at;".into(),
        format!("add.u32 %r_gc_at, %r_gc_at, {scratch};"),
    ]);
    for g in 0..part / 8 {
        for delta in 0..2 {
            body.push(format!("@%p_lead st.shared.f32 [%r_gc_at + {}], %f_gcol{};", (g * 8 + delta) * 4, g * 2 + delta));
        }
    }
    body.extend([
        bar.into(),
        format!("setp.lt.u32 %p_gc, {tid_reg}, {tile_kv};"),
        format!("@!%p_gc bra L_GC_DONE_{tag};"),
        format!("shl.b32 %r_gc_at, {tid_reg}, 2;"),
        format!("add.u32 %r_gc_at, %r_gc_at, {scratch};"),
        "ld.shared.f32 %f_gsum, [%r_gc_at];".into(),
    ]);
    for w in 1..grid.rows {
        body.extend([format!("ld.shared.f32 %f_gshfl, [%r_gc_at + {}];", w * row_bytes), "add.f32 %f_gsum, %f_gsum, %f_gshfl;".into()]);
    }
    body.push(format!("add.u32 %r_bias_c, {kv_base_reg}, {tid_reg};"));
    surface::emit_bias_grad_column(body, "%r_bias_c", "%f_gsum", "%p_gc");
    // The next tile writes its `dS` over the sums once every thread has read them.
    body.extend([format!("L_GC_DONE_{tag}:"), bar.into()]);
}

/// Emits the Blackwell form of `emit_ordered_columns`, whose threads hold a row each and whose leading lanes keep the
/// sum of column `%r_gcol` of each chunk of eight (`surface::emit_bias_grad_columns`, `%f_gcol`): each of the `warps`
/// warps in turn adds them into the words at byte `at` of shared memory, the first storing them, the CTA meeting after
/// each; then thread `t` adds column `t` alone, and the CTA meets before the next tile writes the words again.
fn emit_ordered_row_columns(body: &mut Vec<String>, spec: &AttentionCodegenSpec, at: u32, warps: u32) {
    if !(spec.surface.deterministic && surface::bias_sums_columns(spec)) {
        return;
    }
    body.extend(["shr.u32 %r_gc_w, %r_tid, 5;".into(), "shl.b32 %r_gc_at, %r_gcol, 2;".into(), "add.u32 %r_gc_at, %r_gc_at, %r_smem32;".into()]);
    for w in 0..warps {
        body.extend([format!("setp.eq.u32 %p_gc, %r_gc_w, {w};"), "and.pred %p_gc, %p_gc, %p_lead;".into()]);
        for chunk in 0..spec.block_kv / 8 {
            let word = format!("[%r_gc_at + {}]", at + chunk * 32);
            if w == 0 {
                body.push(format!("@%p_gc st.shared.f32 {word}, %f_gcol{chunk};"));
            } else {
                body.extend([
                    format!("@%p_gc ld.shared.f32 %f_gshfl, {word};"),
                    format!("@%p_gc add.f32 %f_gshfl, %f_gshfl, %f_gcol{chunk};"),
                    format!("@%p_gc st.shared.f32 {word}, %f_gshfl;"),
                ]);
            }
        }
        body.push("bar.sync 0;".into());
    }
    body.extend([
        format!("setp.lt.u32 %p_gc, %r_tid, {};", spec.block_kv),
        "shl.b32 %r_gc_at, %r_tid, 2;".into(),
        "add.u32 %r_gc_at, %r_gc_at, %r_smem32;".into(),
        "mov.f32 %f_gsum, 0f00000000;".into(),
        format!("@%p_gc ld.shared.f32 %f_gsum, [%r_gc_at + {at}];"),
        "add.u32 %r_bias_c, %r_kv_base, %r_tid;".into(),
    ]);
    surface::emit_bias_grad_column(body, "%r_bias_c", "%f_gsum", "%p_gc");
    body.push("bar.sync 0;".into());
}

/// Sums the step's staged fp32 logits' gradients (`band_off`, `[block_q, block_kv]`) and row origins (`band_orig_off`,
/// `[block_q]`) along each band column `j` in exact row order `0..valid_q`, adding into this key-tile CTA's exclusive
/// gathered slice (`%rd_dbias_row0`). Thread `t` owns all `j ≡ t (mod threads)` across every step, so each global word
/// is updated in program order with zero atomics or cross-CTA contention.
fn emit_ordered_band_step(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    offs: (u32, u32),
    threads: u32,
    tag: &str,
) {
    emit_ordered_band_step_bar(body, spec, offs, threads, tag, "bar.sync 0;");
}

fn emit_ordered_band_step_bar(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    (band_off, band_orig_off): (u32, u32),
    threads: u32,
    tag: &str,
    bar: &str,
) {
    let Some(surface::Bias::Band { width, queries: false, .. }) = spec.surface.bias else {
        return;
    };
    if !(spec.surface.deterministic && spec.surface.bias_grads) || spec.walks_keys() {
        return;
    }
    let (bq, bkv) = (spec.block_q, spec.block_kv);
    debug_assert!(bkv.is_power_of_two());
    let bkv_mask = bkv - 1;
    body.extend([
        "setp.lt.u32 %p_bd_loop, %r_q, %r_seq_q;".into(),
        format!("@!%p_bd_loop bra L_BD_DONE_{tag};"),
        "setp.lt.u32 %p_bd_loop, %r_kv_base, %r_seq_kv;".into(),
        format!("@!%p_bd_loop bra L_BD_DONE_{tag};"),
        "sub.u32 %r_bd_vq, %r_seq_q, %r_q;".into(),
        format!("min.u32 %r_bd_vq, %r_bd_vq, {bq};"),
        "sub.u32 %r_bd_vk, %r_seq_kv, %r_kv_base;".into(),
        format!("min.u32 %r_bd_vk, %r_bd_vk, {bkv};"),
        format!("add.u32 %r_bd_at, %r_smem32, {band_orig_off};"),
        "ld.shared.u32 %r_bd_omin, [%r_bd_at];".into(),
        "mov.u32 %r_bd_omax, %r_bd_omin;".into(),
        "mov.u32 %r_bd_r, 1;".into(),
        format!("L_BD_MM_{tag}:"),
        "setp.ge.u32 %p_bd_loop, %r_bd_r, %r_bd_vq;".into(),
        format!("@%p_bd_loop bra L_BD_MM_END_{tag};"),
        "shl.b32 %r_bd_at, %r_bd_r, 2;".into(),
        "add.u32 %r_bd_at, %r_bd_at, %r_smem32;".into(),
        format!("ld.shared.u32 %r_bd_o, [%r_bd_at + {band_orig_off}];"),
        "min.s32 %r_bd_omin, %r_bd_omin, %r_bd_o;".into(),
        "max.s32 %r_bd_omax, %r_bd_omax, %r_bd_o;".into(),
        "add.u32 %r_bd_r, %r_bd_r, 1;".into(),
        format!("bra L_BD_MM_{tag};"),
        format!("L_BD_MM_END_{tag}:"),
        "cvt.u64.u32 %rd_bd_k0, %r_kv_base;".into(),
        "cvt.s64.s32 %rd_bd_o, %r_bd_omax;".into(),
        "sub.u64 %rd_bd_lo, %rd_bd_k0, %rd_bd_o;".into(),
        "max.s64 %rd_bd_lo, %rd_bd_lo, 0;".into(),
        format!("min.s64 %rd_bd_lo, %rd_bd_lo, {width};"),
        "cvt.u32.u64 %r_bd_jlo, %rd_bd_lo;".into(),
        "add.u32 %r_bd_c, %r_kv_base, %r_bd_vk;".into(),
        "cvt.u64.u32 %rd_bd_hi, %r_bd_c;".into(),
        "cvt.s64.s32 %rd_bd_o, %r_bd_omin;".into(),
        "sub.u64 %rd_bd_hi, %rd_bd_hi, %rd_bd_o;".into(),
        "max.s64 %rd_bd_hi, %rd_bd_hi, 0;".into(),
        format!("min.s64 %rd_bd_hi, %rd_bd_hi, {width};"),
        "cvt.u32.u64 %r_bd_jhi, %rd_bd_hi;".into(),
        "mov.u32 %r_bd_j, %r_tid;".into(),
        format!("L_BD_J_{tag}:"),
        format!("setp.ge.u32 %p_bd_loop, %r_bd_j, {width};"),
        format!("@%p_bd_loop bra L_BD_DONE_{tag};"),
        "setp.lt.u32 %p_bd_hit, %r_bd_j, %r_bd_jlo;".into(),
        "setp.ge.u32 %p_bias, %r_bd_j, %r_bd_jhi;".into(),
        "or.pred %p_bd_hit, %p_bd_hit, %p_bias;".into(),
        format!("@%p_bd_hit bra L_BD_NEXT_{tag};"),
        "mov.f32 %f_gsum, 0f00000000;".into(),
        "setp.lt.u32 %p_bd_hit, %r_tid, 0;".into(),
        "mov.u32 %r_bd_r, 0;".into(),
        format!("L_BD_R_{tag}:"),
        "setp.ge.u32 %p_bd_loop, %r_bd_r, %r_bd_vq;".into(),
        format!("@%p_bd_loop bra L_BD_R_END_{tag};"),
        "shl.b32 %r_bd_at, %r_bd_r, 2;".into(),
        "add.u32 %r_bd_at, %r_bd_at, %r_smem32;".into(),
        format!("ld.shared.u32 %r_bd_o, [%r_bd_at + {band_orig_off}];"),
        "add.u32 %r_bd_c, %r_bd_j, %r_bd_o;".into(),
        "sub.u32 %r_bd_c, %r_bd_c, %r_kv_base;".into(),
        "setp.lt.u32 %p_bias, %r_bd_c, %r_bd_vk;".into(),
        format!("and.b32 %r_bd_c, %r_bd_c, {bkv_mask};"),
        format!("mad.lo.u32 %r_bd_at, %r_bd_r, {bkv}, %r_bd_c;"),
        "shl.b32 %r_bd_at, %r_bd_at, 2;".into(),
        "add.u32 %r_bd_at, %r_bd_at, %r_smem32;".into(),
        format!("ld.shared.f32 %f_g, [%r_bd_at + {band_off}];"),
        "selp.f32 %f_g, %f_g, 0f00000000, %p_bias;".into(),
        "add.f32 %f_gsum, %f_gsum, %f_g;".into(),
        "or.pred %p_bd_hit, %p_bd_hit, %p_bias;".into(),
        "add.u32 %r_bd_r, %r_bd_r, 1;".into(),
        format!("bra L_BD_R_{tag};"),
        format!("L_BD_R_END_{tag}:"),
        "mul.wide.u32 %rd_sf, %r_bd_j, 4;".into(),
        "add.u64 %rd_dbias_at, %rd_dbias_row0, %rd_sf;".into(),
        "@%p_bd_hit red.global.add.f32 [%rd_dbias_at], %f_gsum;".into(),
        format!("L_BD_NEXT_{tag}:"),
        format!("add.u32 %r_bd_j, %r_bd_j, {threads};"),
        format!("bra L_BD_J_{tag};"),
        format!("L_BD_DONE_{tag}:"),
        bar.into(),
    ]);
}

fn emit_two_row_bias_rows_bar(body: &mut Vec<String>, spec: &AttentionCodegenSpec, grid: WarpGrid, scratch: &str, tag: &str, bar: &str) {
    if !surface::bias_sums_rows(spec) {
        return;
    }
    for slot in ["0", "1"] {
        surface::emit_lane_sum(body, &format!("%f_grow{slot}"), &[1, 2]);
    }
    let lead = emit_ordered_rows_bar(body, spec, grid, scratch, ["%f_grow0", "%f_grow1"], "%p_lead_row", tag, bar);
    for (slot, q_tok) in [("0", "%r_q_tok"), ("1", "%r_q_tok1")] {
        surface::emit_bias_grad_row(body, slot, q_tok, &format!("%f_grow{slot}"), lead);
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_ordered_rows_bar<'a>(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    grid: WarpGrid,
    scratch: &str,
    sums: [&str; 2],
    lead: &'a str,
    tag: &str,
    bar: &str,
) -> &'a str {
    if !spec.surface.deterministic || grid.cols == 1 {
        return lead;
    }
    // The second row of a thread lies 8 rows on (`%r_local_q1`); the scratch is the CTA's once its products are done with
    // it.
    let stride = 4 * spec.block_q;
    body.extend([
        bar.into(),
        "shl.b32 %r_or_row, %r_local_q, 2;".into(),
        format!("mad.lo.u32 %r_or_at, %r_wcol, {stride}, {scratch};"),
        "add.u32 %r_or_at, %r_or_at, %r_or_row;".into(),
        format!("@{lead} st.shared.f32 [%r_or_at], {};", sums[0]),
        format!("@{lead} st.shared.f32 [%r_or_at + 32], {};", sums[1]),
        bar.into(),
        "setp.eq.u32 %p_or_first, %r_wcol, 0;".into(),
        format!("and.pred %p_or_first, %p_or_first, {lead};"),
        format!("@!%p_or_first bra L_ORDERED_ROWS_{tag};"),
        format!("add.u32 %r_or_at, %r_or_row, {scratch};"),
    ]);
    for (k, sum) in sums.iter().enumerate() {
        body.push(format!("ld.shared.f32 {sum}, [%r_or_at + {}];", 32 * k));
        for c in 1..grid.cols {
            body.extend([
                format!("ld.shared.f32 %f_or_t, [%r_or_at + {}];", c * stride + 32 * k as u32),
                format!("add.f32 {sum}, {sum}, %f_or_t;"),
            ]);
        }
    }
    // The scratch is the next products' once every row is read.
    body.extend([format!("L_ORDERED_ROWS_{tag}:"), bar.into()]);
    "%p_or_first"
}

/// Emits a gated delta call's rows for its thread's query `%r_tok` (`emit_delta_gate_chunk`): the gate's (`%rd_gate_row`),
/// its gradient's (`%rd_dg_row`), the output gradient through the gate's (`%rd_de_row`) and the ungated output's in `D`'s
/// place (`%rd_ou_row`); a gate of each head is read here once, its activation and derivative kept.
fn emit_delta_gate_rows(body: &mut Vec<String>, spec: &AttentionCodegenSpec, gate: surface::Gate) {
    let elem = spec.dtype.checked_tile_bytes(1).unwrap_or(2);
    let g_elem = gate.dtype.element_bytes();
    let grad_elem = grad_tile(spec).0.checked_tile_bytes(1).unwrap_or(2);
    let o_elem = if spec.narrow_output() { elem } else { 4 };
    let (dv, width) = (spec.value_dim, if gate.per_head { 1 } else { spec.value_dim });
    let row = surface::QueryRow { tok: "%r_tok".into(), pos: "%r_tok".into(), head: "%r_q_head".into(), bh: "%r_bid_bh".into() };
    surface::emit_gate_rows(body, spec, &row, 0);
    for (reg, param, bytes) in [("%rd_dg_row", "ptr_dgate", g_elem * width), ("%rd_de_row", "ptr_do_eff", grad_elem * dv), ("%rd_ou_row", "ptr_d_row", o_elem * dv)] {
        body.extend([format!("ld.param.u64 %rd_gate_at, [{param}];"), "cvta.to.global.u64 %rd_gate_at, %rd_gate_at;".into()]);
        surface::emit_row_address(body, spec, Side::Query, reg, "%rd_gate_at", ("%r_tok", "%r_seq_q"), ("%r_bid_bh", "%r_q_head"), bytes);
    }
    if gate.per_head {
        if gate.dtype == crate::codegen::reduction::ReductionIoDType::F32 {
            body.extend(["mov.f32 %f_gx, 0f00000000;".into(), "@%p_in_q ld.global.f32 %f_gx, [%rd_gate_row];".into()]);
        } else {
            body.extend(["mov.b16 %h_glo, 0;".into(), "@%p_in_q ld.global.b16 %h_glo, [%rd_gate_row];".into(), "mov.b32 %r_gw, {%h_glo, %h_glo};".into()]);
            surface::emit_gate_element(body, gate.dtype, "%r_gw", false);
        }
        surface::emit_gate_act(body, gate.act, true);
        body.push("mov.f32 %f_gsum, 0f00000000;".into());
    }
}

/// Emits a gated delta call's chunk `c` of eight columns of its row's output gradient `%f_p0..7` (`f32`): with the
/// gate's scale `s`, its activation `a` and derivative `a'`, `dO a s` in their place, written out in `dO`'s type (fp32
/// where it came in fp32, `AttentionSurface::split_grads`), and `dO s O_u a'`, the gate's gradient in `gate.dtype`
/// (summed over the row for a gate of each head).
fn emit_delta_gate_chunk(body: &mut Vec<String>, spec: &AttentionCodegenSpec, gate: surface::Gate, c: u32) {
    let elem = spec.dtype.checked_tile_bytes(1).unwrap_or(2);
    let g_elem = gate.dtype.element_bytes();
    let o_narrow = spec.narrow_output();
    let cvt = if spec.dtype == MmaDType::F16 { "cvt.rn.f16x2.f32" } else { "cvt.rn.bf16x2.f32" };
    let g_cvt = if gate.dtype == crate::codegen::reduction::ReductionIoDType::F16 { "cvt.rn.f16x2.f32" } else { "cvt.rn.bf16x2.f32" };
    let scale = format!("0f{:08X}", gate.scale);
    if o_narrow {
        emit_load_16_vec(body, "%p_in_q", "%rd_ou_row", c * 8 * elem, "%r_v", 8);
    } else {
        emit_load_f32_vec(body, "%p_in_q", "%rd_ou_row", c * 32, "%f_x", 8);
    }
    if o_narrow {
        emit_unpack_16_pairs(body, spec.dtype, 4, "%r_v", "%f_x");
    }
    let apply_lane = |body: &mut Vec<String>, i: u32| {
        body.extend([
            format!("mul.f32 %f_gt0, %f_p{i}, {scale};"),
            format!("mul.f32 %f_p{i}, %f_gt0, %f_ga;"),
            format!("mul.f32 %f_gt0, %f_gt0, %f_x{i};"),
            format!("mul.f32 %f_x{i}, %f_gt0, %f_gd;"),
        ]);
        if gate.per_head {
            body.push(format!("add.f32 %f_gsum, %f_gsum, %f_x{i};"));
        }
    };
    if gate.dtype == crate::codegen::reduction::ReductionIoDType::F32 {
        for half in 0..2u32 {
            let off = c * 32 + half * 16;
            if !gate.per_head {
                body.extend((0..4).map(|k| format!("mov.b32 %r_gw{k}, 0;")));
                body.push(format!("@%p_in_q ld.global.v4.b32 {{%r_gw0, %r_gw1, %r_gw2, %r_gw3}}, [%rd_gate_row + {off}];"));
            }
            for k in 0..4u32 {
                if !gate.per_head {
                    body.push(format!("mov.b32 %f_gx, %r_gw{k};"));
                    surface::emit_gate_act(body, gate.act, true);
                }
                apply_lane(body, half * 4 + k);
            }
            if !gate.per_head {
                let b = half * 4;
                body.push(format!(
                    "@%p_in_q st.global.v4.f32 [%rd_dg_row + {off}], {{%f_x{b}, %f_x{}, %f_x{}, %f_x{}}};",
                    b + 1, b + 2, b + 3
                ));
            }
        }
    } else {
        // A 16-bit gate of each column: its eight elements, and their gradients, 16 bytes at a time.
        if !gate.per_head {
            emit_load_16_vec(body, "%p_in_q", "%rd_gate_row", c * 8 * g_elem, "%r_gw", 8);
        }
        for pair in 0..4u32 {
            for high in 0..2u32 {
                if !gate.per_head {
                    surface::emit_gate_element(body, gate.dtype, &format!("%r_gw{pair}"), high == 1);
                    surface::emit_gate_act(body, gate.act, true);
                }
                apply_lane(body, 2 * pair + high);
            }
            if !gate.per_head {
                body.push(format!("{g_cvt} %r_dg{pair}, %f_x{}, %f_x{};", 2 * pair + 1, 2 * pair));
            }
        }
        if !gate.per_head {
            body.push(format!("@%p_in_q st.global.v4.b32 [%rd_dg_row + {}], {{%r_dg0, %r_dg1, %r_dg2, %r_dg3}};", c * 8 * g_elem));
        }
    }
    if grad_tile(spec).0 == MmaDType::Tf32 {
        body.extend([
            format!("@%p_in_q st.global.v4.f32 [%rd_de_row + {}], {{%f_p0, %f_p1, %f_p2, %f_p3}};", c * 32),
            format!("@%p_in_q st.global.v4.f32 [%rd_de_row + {}], {{%f_p4, %f_p5, %f_p6, %f_p7}};", c * 32 + 16),
        ]);
        return;
    }
    for k in 0..4u32 {
        body.push(format!("{cvt} %r_v{k}, %f_p{}, %f_p{};", 2 * k + 1, 2 * k));
    }
    body.push(format!("@%p_in_q st.global.v4.b32 [%rd_de_row + {}], {{%r_v0, %r_v1, %r_v2, %r_v3}};", c * 16));
}

/// Stores row `row` of the tile's `D`, `value` plus the call's other terms (`ptr_dq`, where `D` goes), where `held` holds
/// and the query is one.
fn emit_delta_store(body: &mut Vec<String>, row: &str, value: &str, held: &str) {
    body.extend([
        format!("add.u32 %r_tok, %r_q_row_base, {row};"),
        "setp.lt.u32 %p_in_q, %r_tok, %r_seq_q;".into(),
        format!("and.pred %p_in_q, %p_in_q, {held};"),
    ]);
    surface::emit_stats_row_offset(body, ("%r_bid_bh", "%r_tok"), "%rd_ptr");
    body.extend([
        "ld.param.u64 %rd_ptr, [ptr_dq];".into(),
        "cvta.to.global.u64 %rd_ptr, %rd_ptr;".into(),
        "add.u64 %rd_ptr, %rd_ptr, %rd_off;".into(),
        "@%p_in_q ld.global.f32 %f_terms, [%rd_ptr];".into(),
        format!("@%p_in_q add.f32 {value}, {value}, %f_terms;"),
        format!("@%p_in_q st.global.f32 [%rd_ptr], {value};"),
    ]);
}
