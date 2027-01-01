//! Blackwell Datacenter (`sm_100a`/`sm_103a`) `TiledProgram` backward lowerers:
//! - 1-CTA 4-WG (`512t`) `128Q × 128K` backward (`D ∈ {64, 128}`, `GappedHalfK` + `TmaBulkWait`).
//! - 1-CTA 2-WG (`256t`) warp-specialized `BackwardDq` (`3K+2V`, `dO`-in-TMEM + overlay epilogue).
//! - 2-CTA (`cta_group::2`, Layout B `M=64`/CTA) 5-MMA `Pair64Q` single-pass & `PK64` two-pass.
//!
//! All physical SMEM offsets, TMEM columns, and TMA box shapes come strictly from [`VerifiedAttentionProgram`].

use rime_schedule::ir::Scope;

use super::{self as tc, VerifiedAttentionProgram};
use crate::codegen::attention::bwd::*;
use crate::codegen::attention::plan::dq_packs_ds_in_tmem;
use crate::codegen::attention::surface::{self, Side};
use crate::codegen::attention::{
    self as attn, AttentionCodegenSpec, AttentionMask, attention_params, effective_local_swizzle,
    lanes_of_four,
};
use crate::codegen::cute;
use crate::codegen::ir::{
    KernelDirectives, MmaDType, PtxKernel, PtxRegDecl, PtxType, SwizzleMode, align_up,
    emit_tcgen05_local_row_map,
};
use crate::codegen::legalize::NvidiaIsaFamily;
use crate::codegen::prefetch::insert_tmem_free;
use crate::codegen::tma::{
    TmaCopy, emit_elected_tma_issue, emit_tma_expect_tx, emit_tma_tile_atoms_copy,
    emit_tma_tile_atoms_offset, emit_tma_tile_atoms_rolled, tma_atom_loop_registers,
    tma_atom_subtile_offset,
};

const BWD128_K_BAR: u32 = 0;
const BWD128_V_BAR: u32 = 8;
const BWD128_DK_DONE_BAR: u32 = 16;
const BWD128_DQ_DONE_BAR: u32 = 24;
const BWD128_Q_FULL_OFF: u32 = 32;
const BWD128_Q_EMPTY_OFF: u32 = 48;
const BWD128_DO_FULL_BAR: u32 = 64;
const BWD128_DO_EMPTY_BAR: u32 = 72;
const BWD128_LSE_FULL_OFF: u32 = 80;
const BWD128_LSE_EMPTY_OFF: u32 = 96;
const BWD128_D_FULL_BAR: u32 = 112;
const BWD128_D_EMPTY_BAR: u32 = 120;
const BWD128_S_FULL_BAR: u32 = 128;
const BWD128_DP_FULL_BAR: u32 = 136;
const BWD128_P_FULL_BAR: u32 = 144;
const BWD128_DS_TMEM_FULL_BAR: u32 = 152;
const BWD128_DS_SMEM_FULL_BAR: u32 = 160;
const BWD128_DQ_FULL_BAR: u32 = 168;
const BWD128_DQ_TMEM_EMPTY_BAR: u32 = 176;
const BWD128_DQ_SMEM_FULL_BAR: u32 = 184;
const BWD128_DS_SMEM_EMPTY_BAR: u32 = 192;
const BWD128_DQ_SMEM_EMPTY_BAR: u32 = 200;
const BWD128_TMEM_SLOT_OFF: u32 = 208;
const BWD128_SLOTS_OFF: u32 = 216;
const BWD128_D_OFF: u32 = 352;
const BWD128_LSE_OFF: u32 = 864;

const DQWS_HELD_BAR: u32 = 0;
const DQWS_DO_READY_BAR: u32 = 8;
const DQWS_S_FULL_BAR: u32 = 16;
const DQWS_DP_FULL_BAR: u32 = 24;
const DQWS_DS_FULL_BAR: u32 = 32;
const DQWS_DQ_DONE_BAR: u32 = 40;
const DQWS_K_FULL_OFF: u32 = 48;
const DQWS_K_EMPTY_OFF: u32 = 72;
const DQWS_V_FULL_OFF: u32 = 96;
const DQWS_V_EMPTY_OFF: u32 = 112;
const DQWS_TMEM_SLOT_OFF: u32 = 128;
const DQWS_STAGE_KV_OFF: u32 = 132;
const DQWS_S_KV_OFF: u32 = 144;
const DQWS_SLOTS_OFF: u32 = 152;

const PAIR64Q_KV_BAR: u32 = 0;
const PAIR64Q_DK_DONE_BAR: u32 = 8;
const PAIR64Q_DQ_BAR: u32 = 16;
const PAIR64Q_DQ_EMPTY_BAR: u32 = 24;
const PAIR64Q_S_FULL_OFF: u32 = 32;
const PAIR64Q_P_FULL_OFF: u32 = 48;
const PAIR64Q_Q_ROW_FULL_OFF: u32 = 64;
const PAIR64Q_DO_COL_FULL_OFF: u32 = 80;
const PAIR64Q_Q_COL_FULL_OFF: u32 = 96;
const PAIR64Q_DV_DONE_OFF: u32 = 112;
const PAIR64Q_DK_COL_DONE_OFF: u32 = 128;
const PAIR64Q_STATS_FULL_OFF: u32 = 144;
const PAIR64Q_STATS_EMPTY_OFF: u32 = 160;
const PAIR64Q_TMEM_SLOT_OFF: u32 = 176;
const PAIR64Q_SLOTS_OFF: u32 = 184;
const PAIR64Q_STATS_OFF: u32 = 512;

#[derive(Debug, Clone, Copy)]
struct Bwd128SmemLayout {
    k_off: u32,
    v_off: u32,
    q_slots_off: u32,
    do_off: u32,
    ds_off: u32,
    dq_p0_off: u32,
    dq_p1_off: u32,
    k_bytes: u32,
    dq_half_bytes: u32,
    ds_overlaps_dq: bool,
}

#[derive(Debug, Clone, Copy)]
struct DqWsSmemLayout {
    q_off: u32,
    overlay_off: u32,
    v_ring_off: u32,
    k_bytes: u32,
}

#[derive(Debug, Clone, Copy)]
struct Pair64qSmemLayout {
    k_s_off: u32,
    k_dq_off: u32,
    v_off: u32,
    q_row_slots_off: u32,
    q_col_slots_off: u32,
    p_t_slots_off: u32,
    ds_dq_off: u32,
    q_row_bytes: u32,
    row_stage_bytes: u32,
    q_col_bytes: u32,
    do_col_bytes: u32,
    col_stage_bytes: u32,
    k_s_bytes: u32,
    k_dq_bytes: u32,
    v_bytes: u32,
}

fn emit_128_stats_load_regs(body: &mut Vec<String>, spec: &AttentionCodegenSpec, tag: &str) {
    for chunk in 0..4u32 {
        body.push("add.u32 %r_q_tok, %r_q, %r_lane;".into());
        if chunk > 0 {
            body.push(format!("add.u32 %r_q_tok, %r_q_tok, {};", chunk * 32));
        }
        body.extend([
            "setp.lt.u32 %p_in_q, %r_q_tok, %r_seq_q;".into(),
            format!("mov.f32 %f_st_lse{chunk}, 0f00000000;"),
            format!("mov.f32 %f_st_d{chunk}, 0f00000000;"),
        ]);
        if spec.keeps_tail() {
            body.push(format!("mov.f32 %f_st_lt{chunk}, 0f00000000;"));
        }
        body.push(format!("@!%p_in_q bra L_{tag}_SK_{chunk};"));
        surface::emit_stats_row_offset(body, ("%r_bid_bh", "%r_q_tok"), "%rd_tmp");
        body.extend([
            "add.u64 %rd_ptr, %rd_lse_base, %rd_off;".into(),
            format!("ld.global.f32 %f_st_lse{chunk}, [%rd_ptr];"),
            "add.u64 %rd_ptr, %rd_drow_base, %rd_off;".into(),
            format!("ld.global.f32 %f_st_d{chunk}, [%rd_ptr];"),
        ]);
        if spec.keeps_tail() {
            body.extend([
                "add.u64 %rd_ptr, %rd_lse_tail, %rd_off;".into(),
                format!("ld.global.f32 %f_st_lt{chunk}, [%rd_ptr];"),
            ]);
        }
        body.push(format!("L_{tag}_SK_{chunk}:"));
    }
    for chunk in 0..4u32 {
        emit_normalize_lse(body, &format!("%f_st_lse{chunk}"), "%p_m2");
        body.extend([
            format!("neg.f32 %f_st_lse{chunk}, %f_st_lse{chunk};"),
            format!("neg.f32 %f_st_d{chunk}, %f_st_d{chunk};"),
        ]);
        if spec.keeps_tail() {
            body.push(format!("neg.f32 %f_st_lt{chunk}, %f_st_lt{chunk};"));
        }
    }
}

/// Emits Warp 15's SMEM store of `%f_st_lse{0..3}` (+ `%f_st_lt{0..3}`) into `LSE_OFF[stage]`.
fn emit_128_store_lse_stage(body: &mut Vec<String>, spec: &AttentionCodegenSpec, stage_reg: Option<&str>) {
    body.extend([
        "shl.b32 %r_step_a, %r_lane, 2;".into(),
        if let Some(st) = stage_reg {
            format!("shl.b32 %r_lse_addr, {st}, 10;")
        } else {
            "mov.u32 %r_lse_addr, 0;".into()
        },
        format!("add.u32 %r_lse_addr, %r_lse_addr, {BWD128_LSE_OFF};"),
        "add.u32 %r_lse_addr, %r_lse_addr, %r_smem32;".into(),
        "add.u32 %r_lse_addr, %r_lse_addr, %r_step_a;".into(),
    ]);
    for chunk in 0..4u32 {
        let off = chunk * 128;
        body.push(format!("st.shared.f32 [%r_lse_addr + {off}], %f_st_lse{chunk};"));
        if spec.keeps_tail() {
            body.push(format!("st.shared.f32 [%r_lse_addr + {}], %f_st_lt{chunk};", 512 + off));
        }
    }
}

/// Emits Warp 15's SMEM store of register-prefetched `%f_st_d{0..3}` into `D_OFF` (4 cycles).
fn emit_128_store_d_regs(body: &mut Vec<String>) {
    for chunk in 0..4u32 {
        body.push(format!("st.shared.f32 [%r_d_addr + {}], %f_st_d{chunk};", chunk * 128));
    }
}

/// Builds the cuDNN-matched 1-CTA 4-WG (`512t`, `144/144/144/80`) `128Q × 128K` Blackwell backward kernel
/// (`D = Dv ∈ {64, 128}`, BF16, B128) using the `TiledProgram::prepare_access`-verified overlay layout.
pub(super) fn lower_128x128(
    verified: &VerifiedAttentionProgram,
    spec: &AttentionCodegenSpec,
) -> PtxKernel {
    let head_cols = spec.head_cols();
    let tmem_columns = verified.tmem_columns;
    let threads_per_block = verified.threads_per_block;
    let ds_off = verified.req_offset(verified.handles.ds_region);
    let dq_p0_off = verified.req_offset(verified.handles.dq_region);
    let lay = Bwd128SmemLayout {
        k_off: verified.req_offset(verified.handles.k_region),
        v_off: verified.req_offset(verified.handles.v_region),
        q_slots_off: verified.req_offset(verified.handles.q_region),
        do_off: verified.req_offset(verified.handles.do_region),
        ds_off,
        dq_p0_off,
        dq_p1_off: verified.req_offset(verified.handles.dq_p1_region),
        k_bytes: 128 * head_cols * 2,
        dq_half_bytes: 64 * head_cols * 4,
        ds_overlaps_dq: dq_p0_off < ds_off + 32_768,
    };
    let (dv_tmem_off, dk_tmem_off) = (256u32, 256 + head_cols);
    let (walk_order, causal_remap, ex2) = kf_loop_mode(spec);

    let wait_cta = |body: &mut Vec<String>, bar_reg: &str, par: &str, tag: &str| {
        tc::emit_mbar_wait(body, &format!("L_128_W_{tag}"), "%p_done", bar_reg, par, Scope::Cta);
    };
    let wait_off = |body: &mut Vec<String>, off: u32, par: &str, tag: &str| {
        tc::emit_mbar_wait_off(body, &format!("L_128_W_{tag}"), "%p_done", "%r_smem32", off, "%r_bar", par, Scope::Cta);
    };
    let arrive_warp_bar = |body: &mut Vec<String>, off: u32| {
        tc::emit_mbar_arrive_warp(body, "%p_l0", "%r_smem32", off);
    };

    // MMA descriptors & `rime-cute` TiledMmas (`S^T`/`dP^T`: 128×128, `dV`/`dK`: 128×D TS GappedHalfK, `dQ`: 128×D SS MN-major).
    let (km_desc_hi, mn128_desc_hi) = tc::tcgen05_b128_desc_pair(128);
    let (sq_tiled, idesc_sq) = tc::tcgen05_bf16_1cta_spec(128, false, false);
    let (dkv_tiled, idesc_dkv) = tc::tcgen05_bf16_1cta_spec(head_cols, false, true);
    let (_, idesc_dq) = tc::tcgen05_bf16_1cta_spec(head_cols, true, true);
    let qk_offs: Vec<u32> = (0..head_cols / 16).map(|s| tma_atom_subtile_offset(128, 128, 32, s)).collect();
    let gapped_cols: Vec<u32> = (0..8u32).map(|s| GAPPED_HALF_K_128.physical_col(s * 8)).collect();
    let mn128_offs: Vec<u32> = (0..8u32).map(|s| s * 2048).collect();

    let emit_ss_128 = |body: &mut Vec<String>, a_reg: &str, b_reg: &str, dst_tmem: &str, bar_off: u32| {
        tc::emit_tcgen05_ss_kloop(
            body, sq_tiled, cute::Tcgen05Kind::F16, idesc_sq,
            (a_reg, &km_desc_hi, &qk_offs), (b_reg, &km_desc_hi, &qk_offs),
            dst_tmem, "%p_acc_zero", Some(bar_off),
        );
    };
    let emit_ts_gapped_dkv = |body: &mut Vec<String>, a_base: &str, b_reg: &str, dst_tmem: &str, acc0: &str| {
        tc::emit_tcgen05_ts_kloop(
            body, dkv_tiled, cute::Tcgen05Kind::F16, idesc_dkv,
            (a_base, &gapped_cols), (b_reg, &mn128_desc_hi, &mn128_offs),
            dst_tmem, acc0,
        );
    };
    let emit_ss_mn_dq = |body: &mut Vec<String>, a_reg: &str, b_reg: &str, dst_tmem: &str, bar_off: u32| {
        tc::emit_tcgen05_ss_kloop(
            body, dkv_tiled, cute::Tcgen05Kind::F16, idesc_dq,
            (a_reg, &mn128_desc_hi, &mn128_offs), (b_reg, &mn128_desc_hi, &mn128_offs),
            dst_tmem, "%p_acc_zero", Some(bar_off),
        );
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
    ]);
    tc::emit_mbar_init_table(&mut body, "%p_w0", "%r_smem32", &[
        (BWD128_K_BAR, 1), (BWD128_V_BAR, 1), (BWD128_DK_DONE_BAR, 1), (BWD128_DQ_DONE_BAR, 1),
        (BWD128_Q_FULL_OFF, 1), (BWD128_Q_FULL_OFF + 8, 1),
        (BWD128_Q_EMPTY_OFF, 1), (BWD128_Q_EMPTY_OFF + 8, 1),
        (BWD128_DO_FULL_BAR, 1), (BWD128_DO_EMPTY_BAR, 1),
        (BWD128_LSE_FULL_OFF, 1), (BWD128_LSE_FULL_OFF + 8, 1),
        (BWD128_LSE_EMPTY_OFF, 8), (BWD128_LSE_EMPTY_OFF + 8, 8),
        (BWD128_D_FULL_BAR, 1), (BWD128_D_EMPTY_BAR, 8),
        (BWD128_S_FULL_BAR, 1), (BWD128_DP_FULL_BAR, 1),
        (BWD128_P_FULL_BAR, 8), (BWD128_DS_TMEM_FULL_BAR, 8), (BWD128_DS_SMEM_FULL_BAR, 4),
        (BWD128_DQ_FULL_BAR, 1), (BWD128_DQ_TMEM_EMPTY_BAR, 4), (BWD128_DQ_SMEM_FULL_BAR, 4),
        (BWD128_DS_SMEM_EMPTY_BAR, 1), (BWD128_DQ_SMEM_EMPTY_BAR, 1),
    ]);
    cute::emit_tmem_alloc(&mut body, 1, "%p_alloc", "L_128_AFTER_ALLOC", &format!("%r_smem32 + {BWD128_TMEM_SLOT_OFF}"), tmem_columns);
    body.extend([
        "fence.proxy.async.shared::cta;".into(),
        "tcgen05.fence::before_thread_sync;".into(),
        "bar.sync 0;".into(),
        "tcgen05.fence::after_thread_sync;".into(),
        format!("ld.shared.u32 %r_tmem_s0, [%r_smem32 + {BWD128_TMEM_SLOT_OFF}];"),
        "add.u32 %r_tmem_dp0, %r_tmem_s0, 128;".into(),
        format!("add.u32 %r_tmem_dv, %r_tmem_s0, {dv_tmem_off};"),
        format!("add.u32 %r_tmem_dk, %r_tmem_s0, {dk_tmem_off};"),
    ]);
    body.extend([
        "ld.param.u32 %r_seq_q, [seq_q];".into(),
        "ld.param.u32 %r_seq_kv, [seq_kv];".into(),
    ]);
    emit_bwd_kv_grid_and_heads(&mut body, spec, causal_remap, 128);
    emit_tile_count(&mut body, spec, threads_per_block, BWD128_SLOTS_OFF);

    // 4-WG dispatch (`512t`, `144/144/144/80`): WG0+WG1 compute (`0..255`), WG2 dS/dQ (`256..383`), WG3 control (`384..511`).
    body.extend([
        "setp.lt.u32 %p_role, %r_warp, 8;".into(),
        "@%p_role bra L_128_COMP;".into(),
        "setp.lt.u32 %p_role, %r_warp, 12;".into(),
        "@%p_role bra L_128_DSDQ;".into(),
        "setmaxnreg.dec.sync.aligned.u32 80;".into(),
        "setp.eq.u32 %p_role, %r_warp, 12;".into(),
        "@%p_role bra L_128_LOAD;".into(),
        "setp.eq.u32 %p_role, %r_warp, 13;".into(),
        "@%p_role bra L_128_MMA;".into(),
        "setp.eq.u32 %p_role, %r_warp, 14;".into(),
        "@%p_role bra L_128_TMA_DQ;".into(),
        "bra L_128_STATS;".into(),
    ]);

    // ---- Role 3: Warp 12 (TMA Load K/V once, then 2-stage Q ring + 1-stage dO) ----
    let emit_load_q_stage = |body: &mut Vec<String>, tile_reg: &str, stage_reg: &str, tag: &str| {
        emit_tile_origin_order(body, spec, tile_reg, ("%r_q", "%r_bid_bh", "%r_q_head"), None, walk_order);
        emit_elected_tma_issue(body, "%p_loads", &format!("L_128_LQ_{tag}"), true, |body| {
            body.extend([
                format!("mad.lo.u32 %r_q_addr, {stage_reg}, {}, %r_smem32;", lay.k_bytes),
                format!("add.u32 %r_q_addr, %r_q_addr, {};", lay.q_slots_off),
                format!("mad.lo.u32 %r_bar, {stage_reg}, 8, %r_smem32;"),
                format!("add.u32 %r_bar, %r_bar, {BWD128_Q_FULL_OFF};"),
            ]);
            emit_tma_expect_tx(body, "%r_bar", lay.k_bytes, false);
            emit_tma_desc(body, "%rd_tmap_q", "tmap_q");
            emit_tma_tile_atoms_copy(
                body, (MmaDType::Bf16, SwizzleMode::B128), (head_cols, 128),
                ("%r_q_addr", "%rd_tmap_q"), surface::tile_rows(spec, "%r_q", "%r_bid_bh", "%r_q_head"),
                TmaCopy::Load("%r_bar"),
            );
        });
    };
    let emit_load_do = |body: &mut Vec<String>, tile_reg: &str, tag: &str| {
        emit_tile_origin_order(body, spec, tile_reg, ("%r_q", "%r_bid_bh", "%r_q_head"), None, walk_order);
        emit_elected_tma_issue(body, "%p_loads", &format!("L_128_LDO_{tag}"), true, |body| {
            body.extend([
                format!("add.u32 %r_do_addr, %r_smem32, {};", lay.do_off),
                format!("add.u32 %r_bar, %r_smem32, {BWD128_DO_FULL_BAR};"),
            ]);
            emit_tma_expect_tx(body, "%r_bar", lay.k_bytes, false);
            emit_tma_desc(body, "%rd_tmap_do", "tmap_do");
            emit_tma_tile_atoms_copy(
                body, (MmaDType::Bf16, SwizzleMode::B128), (head_cols, 128),
                ("%r_do_addr", "%rd_tmap_do"), surface::tile_rows(spec, "%r_q", "%r_bid_bh", "%r_q_head"),
                TmaCopy::Load("%r_bar"),
            );
        });
    };
    body.extend([
        "L_128_LOAD:".into(),
        "setp.eq.u32 %p_done, %r_tiles, 0;".into(),
        "@%p_done bra L_128_ROLE_EXIT;".into(),
    ]);
    // Issue K -> Q_0 -> V -> dO_0 -> Q_1 so `S^T_0 = K @ Q_0` starts while `V` and `dO_0` are still in flight.
    emit_elected_tma_issue(&mut body, "%p_loads", "L_128_K_DONE", true, |body| {
        body.extend([
            format!("add.u32 %r_k_addr, %r_smem32, {};", lay.k_off),
            format!("add.u32 %r_bar, %r_smem32, {BWD128_K_BAR};"),
        ]);
        emit_tma_expect_tx(body, "%r_bar", lay.k_bytes, false);
        emit_tma_desc(body, "%rd_tmap_k", "tmap_k");
        emit_tma_tile_atoms_copy(
            body, (MmaDType::Bf16, SwizzleMode::B128), (head_cols, 128),
            ("%r_k_addr", "%rd_tmap_k"), surface::tile_rows(spec, "%r_kv_base", "%r_bid_kv", "%r_kv_head"),
            TmaCopy::Load("%r_bar"),
        );
    });
    body.extend(["mov.u32 %r_kidx, 0;".into(), "mov.u32 %r_stage, 0;".into()]);
    emit_load_q_stage(&mut body, "%r_kidx", "%r_stage", "P0");
    emit_elected_tma_issue(&mut body, "%p_loads", "L_128_V_DONE", true, |body| {
        body.extend([
            format!("add.u32 %r_v_addr, %r_smem32, {};", lay.v_off),
            format!("add.u32 %r_bar, %r_smem32, {BWD128_V_BAR};"),
        ]);
        emit_tma_expect_tx(body, "%r_bar", lay.k_bytes, false);
        emit_tma_desc(body, "%rd_tmap_v", "tmap_v");
        emit_tma_tile_atoms_copy(
            body, (MmaDType::Bf16, SwizzleMode::B128), (head_cols, 128),
            ("%r_v_addr", "%rd_tmap_v"), surface::tile_rows(spec, "%r_kv_base", "%r_bid_kv", "%r_kv_head"),
            TmaCopy::Load("%r_bar"),
        );
    });
    emit_load_do(&mut body, "%r_kidx", "P0");
    body.extend([
        "setp.le.u32 %p_done, %r_tiles, 1;".into(),
        "@%p_done bra L_128_ROLE_EXIT;".into(),
        "mov.u32 %r_q_load, 1;".into(),
        "mov.u32 %r_stage, 1;".into(),
    ]);
    emit_load_q_stage(&mut body, "%r_q_load", "%r_stage", "P1");
    body.extend([
        "mov.u32 %r_kidx, 1;".into(),
        "L_128_LD_LOOP:".into(),
        "setp.ge.u32 %p_done, %r_kidx, %r_tiles;".into(),
        "@%p_done bra L_128_ROLE_EXIT;".into(),
        "sub.u32 %r_step_a, %r_kidx, 1;".into(),
        "and.b32 %r_par, %r_step_a, 1;".into(),
    ]);
    wait_off(&mut body, BWD128_DO_EMPTY_BAR, "%r_par", "LD_DOE");
    emit_load_do(&mut body, "%r_kidx", "LP");
    if spec.most_tiles() > 2 {
        body.extend([
            "add.u32 %r_q_load, %r_kidx, 1;".into(),
            "setp.ge.u32 %p_done, %r_q_load, %r_tiles;".into(),
            "@%p_done bra L_128_LD_NEXT;".into(),
            "and.b32 %r_stage, %r_q_load, 1;".into(),
            "sub.u32 %r_step_a, %r_kidx, 1;".into(),
            "shr.u32 %r_parity, %r_step_a, 1;".into(),
            "and.b32 %r_parity, %r_parity, 1;".into(),
            "mad.lo.u32 %r_bar, %r_stage, 8, %r_smem32;".into(),
            format!("add.u32 %r_bar, %r_bar, {BWD128_Q_EMPTY_OFF};"),
        ]);
        wait_cta(&mut body, "%r_bar", "%r_parity", "LD_QE");
        emit_load_q_stage(&mut body, "%r_q_load", "%r_stage", "LP");
    }
    body.extend([
        "L_128_LD_NEXT:".into(),
        "add.u32 %r_kidx, %r_kidx, 1;".into(),
        "bra L_128_LD_LOOP;".into(),
    ]);

    // ---- Role 6: Warp 15 (2-stage `LSE+tail` + Register-Prefetched `D` Stats Stager) ----
    body.extend([
        "L_128_STATS:".into(),
        "setp.eq.u32 %p_done, %r_tiles, 0;".into(),
        "@%p_done bra L_128_ROLE_EXIT;".into(),
        "ld.param.u64 %rd_lse_base, [ptr_lse];".into(),
        "cvta.to.global.u64 %rd_lse_base, %rd_lse_base;".into(),
        "ld.param.u64 %rd_drow_base, [ptr_d_row];".into(),
        "cvta.to.global.u64 %rd_drow_base, %rd_drow_base;".into(),
        "shl.b32 %r_step_a, %r_lane, 2;".into(),
        format!("add.u32 %r_d_addr, %r_smem32, {BWD128_D_OFF};"),
        "add.u32 %r_d_addr, %r_d_addr, %r_step_a;".into(),
    ]);
    if spec.keeps_tail() {
        body.extend([
            "ld.param.u64 %rd_lse_tail, [ptr_lse_tail];".into(),
            "cvta.to.global.u64 %rd_lse_tail, %rd_lse_tail;".into(),
        ]);
    }
    body.push("mov.u32 %r_kidx, 0;".into());
    emit_tile_origin_order(&mut body, spec, "%r_kidx", ("%r_q", "%r_bid_bh", "%r_q_head"), None, walk_order);
    emit_128_stats_load_regs(&mut body, spec, "128_ST0");
    emit_128_store_lse_stage(&mut body, spec, None);
    emit_128_store_d_regs(&mut body);
    body.extend([
        "bar.warp.sync 0xffffffff;".into(),
        "@!%p_l0 bra L_128_ST_P0_DONE;".into(),
        format!("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_smem32 + {BWD128_LSE_FULL_OFF}];"),
        format!("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_smem32 + {BWD128_D_FULL_BAR}];"),
        "L_128_ST_P0_DONE:".into(),
    ]);
    if spec.most_tiles() > 1 {
        body.extend([
            "mov.u32 %r_kidx, 1;".into(),
            "L_128_ST_LOOP:".into(),
            "setp.ge.u32 %p_done, %r_kidx, %r_tiles;".into(),
            "@%p_done bra L_128_ROLE_EXIT;".into(),
        ]);
        // Issue tile `kidx` global loads immediately into registers while tile `kidx - 1` computes!
        emit_tile_origin_order(&mut body, spec, "%r_kidx", ("%r_q", "%r_bid_bh", "%r_q_head"), None, walk_order);
        emit_128_stats_load_regs(&mut body, spec, "128_STL");
        body.push("and.b32 %r_stage, %r_kidx, 1;".into());
        if spec.most_tiles() > 2 {
            body.extend([
                "setp.lt.u32 %p_done, %r_kidx, 2;".into(),
                "@%p_done bra L_128_ST_LSE_GO;".into(),
                "sub.u32 %r_step_a, %r_kidx, 2;".into(),
                "shr.u32 %r_lse_par, %r_step_a, 1;".into(),
                "and.b32 %r_lse_par, %r_lse_par, 1;".into(),
                "mad.lo.u32 %r_bar, %r_stage, 8, %r_smem32;".into(),
                format!("add.u32 %r_bar, %r_bar, {BWD128_LSE_EMPTY_OFF};"),
            ]);
            wait_cta(&mut body, "%r_bar", "%r_lse_par", "ST_LE");
            body.push("L_128_ST_LSE_GO:".into());
        }
        emit_128_store_lse_stage(&mut body, spec, Some("%r_stage"));
        body.extend([
            "mad.lo.u32 %r_bar, %r_stage, 8, %r_smem32;".into(),
            format!("add.u32 %r_bar, %r_bar, {BWD128_LSE_FULL_OFF};"),
            "bar.warp.sync 0xffffffff;".into(),
            "@%p_l0 mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into(),
            "sub.u32 %r_step_a, %r_kidx, 1;".into(),
            "and.b32 %r_par, %r_step_a, 1;".into(),
        ]);
        wait_off(&mut body, BWD128_D_EMPTY_BAR, "%r_par", "ST_DE");
        emit_128_store_d_regs(&mut body);
        arrive_warp_bar(&mut body, BWD128_D_FULL_BAR);
        body.extend([
            "add.u32 %r_kidx, %r_kidx, 1;".into(),
            "bra L_128_ST_LOOP;".into(),
        ]);
    } else {
        body.push("bra L_128_ROLE_EXIT;".into());
    }

    // ---- Role 4: Warp 13 (Detached 32t MMA Issuer: S^T_0 -> dP^T_t -> dV_t -> S^T_{t+1} -> dK_t -> dQ_t) ----
    body.extend([
        "L_128_MMA:".into(),
        "bar.warp.sync 0xffffffff;".into(),
        "elect.sync _|%p_done, 0xffffffff;".into(),
        "@!%p_done bra L_128_ROLE_EXIT;".into(),
        "setp.eq.u32 %p_done, %r_tiles, 0;".into(),
        "@%p_done bra L_128_MMA_DONE;".into(),
        "setp.ne.u32 %p_acc_zero, %r_tid, %r_tid;".into(),
        "setp.eq.u32 %p_acc_one, %r_tid, %r_tid;".into(),
        "setp.ne.u32 %p_acc_kv, %r_tid, %r_tid;".into(),
        format!("add.u32 %r_k_addr, %r_smem32, {};", lay.k_off),
        format!("add.u32 %r_v_addr, %r_smem32, {};", lay.v_off),
        format!("add.u32 %r_do_addr, %r_smem32, {};", lay.do_off),
        format!("add.u32 %r_ds_addr, %r_smem32, {};", lay.ds_off),
    ]);
    wait_off(&mut body, BWD128_K_BAR, "0", "MMA_K");
    wait_off(&mut body, BWD128_Q_FULL_OFF, "0", "MMA_Q0");
    body.push(format!("add.u32 %r_q_addr, %r_smem32, {};", lay.q_slots_off));
    emit_ss_128(&mut body, "%r_k_addr", "%r_q_addr", "%r_tmem_s0", BWD128_S_FULL_BAR);
    body.extend([
        "mov.u32 %r_kidx, 0;".into(),
        "L_128_MMA_LOOP:".into(),
        "setp.ge.u32 %p_done, %r_kidx, %r_tiles;".into(),
        "@%p_done bra L_128_MMA_DONE;".into(),
        "and.b32 %r_par, %r_kidx, 1;".into(),
        "setp.eq.u32 %p_done, %r_kidx, 0;".into(),
        "@%p_done bra L_128_MMA_V0;".into(),
        "xor.b32 %r_parity, %r_par, 1;".into(),
    ]);
    wait_off(&mut body, BWD128_DQ_TMEM_EMPTY_BAR, "%r_parity", "MMA_DQE");
    body.extend([
        "tcgen05.fence::after_thread_sync;".into(),
        "bra L_128_MMA_DP_GO;".into(),
        "L_128_MMA_V0:".into(),
    ]);
    wait_off(&mut body, BWD128_V_BAR, "0", "MMA_V");
    body.push("L_128_MMA_DP_GO:".into());
    wait_off(&mut body, BWD128_DO_FULL_BAR, "%r_par", "MMA_DO");
    emit_ss_128(&mut body, "%r_v_addr", "%r_do_addr", "%r_tmem_dp0", BWD128_DP_FULL_BAR);
    wait_off(&mut body, BWD128_P_FULL_BAR, "%r_par", "MMA_PF");
    body.push("tcgen05.fence::after_thread_sync;".into());
    emit_ts_gapped_dkv(&mut body, "%r_tmem_s0", "%r_do_addr", "%r_tmem_dv", "%p_acc_kv");
    body.push(format!("add.u32 %r_bar, %r_smem32, {BWD128_DO_EMPTY_BAR};"));
    cute::emit_tcgen05_commit(&mut body, 1, None, "%r_bar", None);
    // 1-tile-ahead `S^T_{t+1}` overlaps behind `dK_t` and `dQ_t`.
    body.extend([
        "add.u32 %r_q_load, %r_kidx, 1;".into(),
        "setp.ge.u32 %p_done, %r_q_load, %r_tiles;".into(),
        "@%p_done bra L_128_MMA_NO_NEXT_S;".into(),
        "and.b32 %r_stage, %r_q_load, 1;".into(),
        "shr.u32 %r_parity, %r_q_load, 1;".into(),
        "and.b32 %r_parity, %r_parity, 1;".into(),
        "mad.lo.u32 %r_bar, %r_stage, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {BWD128_Q_FULL_OFF};"),
    ]);
    wait_cta(&mut body, "%r_bar", "%r_parity", "MMA_NQ");
    body.extend([
        format!("mad.lo.u32 %r_q_addr, %r_stage, {}, %r_smem32;", lay.k_bytes),
        format!("add.u32 %r_q_addr, %r_q_addr, {};", lay.q_slots_off),
    ]);
    emit_ss_128(&mut body, "%r_k_addr", "%r_q_addr", "%r_tmem_s0", BWD128_S_FULL_BAR);
    body.push("L_128_MMA_NO_NEXT_S:".into());
    wait_off(&mut body, BWD128_DS_TMEM_FULL_BAR, "%r_par", "MMA_DST");
    body.extend([
        "tcgen05.fence::after_thread_sync;".into(),
        format!("mad.lo.u32 %r_q_addr, %r_par, {}, %r_smem32;", lay.k_bytes),
        format!("add.u32 %r_q_addr, %r_q_addr, {};", lay.q_slots_off),
    ]);
    emit_ts_gapped_dkv(&mut body, "%r_tmem_dp0", "%r_q_addr", "%r_tmem_dk", "%p_acc_kv");
    body.extend([
        "mad.lo.u32 %r_bar, %r_par, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {BWD128_Q_EMPTY_OFF};"),
    ]);
    cute::emit_tcgen05_commit(&mut body, 1, None, "%r_bar", None);
    wait_off(&mut body, BWD128_DS_SMEM_FULL_BAR, "%r_par", "MMA_DSS");
    body.push("tcgen05.fence::after_thread_sync;".into());
    emit_ss_mn_dq(&mut body, "%r_ds_addr", "%r_k_addr", "%r_tmem_dp0", BWD128_DQ_FULL_BAR);
    body.extend([
        "setp.eq.u32 %p_acc_kv, %r_tid, %r_tid;".into(),
        "add.u32 %r_kidx, %r_kidx, 1;".into(),
        "bra L_128_MMA_LOOP;".into(),
        "L_128_MMA_DONE:".into(),
        format!("add.u32 %r_bar, %r_smem32, {BWD128_DK_DONE_BAR};"),
    ]);
    cute::emit_tcgen05_commit(&mut body, 1, None, "%r_bar", None);
    body.push("bra L_128_ROLE_EXIT;".into());

    // ---- Role 5: Warp 14 (TMA dQ ReduceAdd: Panel 0 + Panel 1 -> wait_group.read 1 / 0) ----
    body.extend([
        "L_128_TMA_DQ:".into(),
        "bar.warp.sync 0xffffffff;".into(),
        "elect.sync _|%p_done, 0xffffffff;".into(),
        "@!%p_done bra L_128_ROLE_EXIT;".into(),
        "setp.eq.u32 %p_done, %r_tiles, 0;".into(),
        "@%p_done bra L_128_TMA_DQ_DONE;".into(),
        "mov.u64 %rd_tmap_dq, tmap_dq;".into(),
        "cvta.param.u64 %rd_tmap_dq, %rd_tmap_dq;".into(),
        format!("add.u32 %r_dq_addr, %r_smem32, {};", lay.dq_p0_off),
        format!("add.u32 %r_ds_addr, %r_smem32, {};", lay.dq_p1_off),
        "mov.u32 %r_kidx, 0;".into(),
        "L_128_TDQ_LOOP:".into(),
        "setp.ge.u32 %p_done, %r_kidx, %r_tiles;".into(),
        "@%p_done bra L_128_TMA_DQ_DONE;".into(),
        "and.b32 %r_par, %r_kidx, 1;".into(),
    ]);
    wait_off(&mut body, BWD128_DQ_SMEM_FULL_BAR, "%r_par", "TDQ_F");
    emit_tile_origin_order(&mut body, spec, "%r_kidx", ("%r_q", "%r_bid_bh", "%r_q_head"), None, walk_order);
    emit_tma_tile_atoms_offset(
        &mut body, MmaDType::Tf32, SwizzleMode::B128, head_cols, (64, 64, 64),
        "%r_dq_addr", "%rd_tmap_dq", None, "P0",
        surface::tile_rows(spec, "%r_q", "%r_bid_bh", "%r_q_head"), TmaCopy::ReduceAdd,
    );
    body.extend([
        "cp.async.bulk.commit_group;".into(),
        "add.u32 %r_q_tok, %r_q, 64;".into(),
    ]);
    emit_tma_tile_atoms_offset(
        &mut body, MmaDType::Tf32, SwizzleMode::B128, head_cols, (64, 64, 64),
        "%r_ds_addr", "%rd_tmap_dq", None, "P1",
        surface::tile_rows(spec, "%r_q_tok", "%r_bid_bh", "%r_q_head"), TmaCopy::ReduceAdd,
    );
    body.extend([
        "cp.async.bulk.commit_group;".into(),
        "cp.async.bulk.wait_group.read 1;".into(),
    ]);
    if lay.ds_overlaps_dq {
        body.push(format!("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_smem32 + {BWD128_DS_SMEM_EMPTY_BAR}];"));
    }
    body.extend([
        "cp.async.bulk.wait_group.read 0;".into(),
        format!("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_smem32 + {BWD128_DQ_SMEM_EMPTY_BAR}];"),
        "add.u32 %r_kidx, %r_kidx, 1;".into(),
        "bra L_128_TDQ_LOOP;".into(),
        "L_128_TMA_DQ_DONE:".into(),
        format!("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_smem32 + {BWD128_DQ_DONE_BAR}];"),
        "L_128_ROLE_EXIT:".into(),
        "ret;".into(),
    ]);

    // ---- Role 2: WG2 (`warps 8..11`, 144 regs — dS^T TMEM->SMEM stager + zero-transpose dQ TMEM->SMEM drainer) ----
    let r_p32: Vec<String> = (0..32u32).map(|i| format!("%r_p{i}")).collect();
    let r_p32_ref: Vec<&str> = r_p32.iter().map(String::as_str).collect();
    let f_s64: Vec<String> = (0..64u32).map(|i| format!("%f_s{i}")).collect();
    let f_s64_ref: Vec<&str> = f_s64.iter().map(String::as_str).collect();
    let emit_b128_store_row_v4 = |body: &mut Vec<String>, base_reg: &str, atom_off: u32, reg_prefix: &str, reg_start: u32, is_f32: bool| {
        let ty = if is_f32 { "f32" } else { "b32" };
        tc::emit_b128_smem_v4_row_io(body, base_reg, "%r_row_swz", "%r_swz", "%r_p_off", atom_off, reg_prefix, reg_start, ty, false);
    };
    body.extend([
        "L_128_DSDQ:".into(),
        "setmaxnreg.inc.sync.aligned.u32 144;".into(),
        "setp.eq.u32 %p_is_wg1, %r_tid, %r_tid;".into(),
        "setp.eq.u32 %p_done, %r_tiles, 0;".into(),
        "@%p_done bra L_128_EP_JOIN;".into(),
        "shl.b32 %r_tmem_row, %r_wq, 21;".into(),
        "add.u32 %r_tmem_dp_row, %r_tmem_row, %r_tmem_dp0;".into(),
        // `k = %r_sm_tid` for `dS^T` (`128K × 128Q` B128), `q = %r_sm_tid` for `dQ` (Panel 0: `0..63`, Panel 1: `64..127`).
        "mad.lo.u32 %r_ds_addr, %r_sm_tid, 128, %r_smem32;".into(),
        format!("add.u32 %r_ds_addr, %r_ds_addr, {};", lay.ds_off),
        "and.b32 %r_step_a, %r_sm_tid, 63;".into(),
        "shr.u32 %r_step_b, %r_sm_tid, 6;".into(),
        format!("mad.lo.u32 %r_dq_addr, %r_step_b, {}, %r_smem32;", lay.dq_half_bytes),
        format!("add.u32 %r_dq_addr, %r_dq_addr, {};", lay.dq_p0_off),
        "mad.lo.u32 %r_dq_addr, %r_step_a, 128, %r_dq_addr;".into(),
        "and.b32 %r_row_swz, %r_sm_tid, 7;".into(),
        "shl.b32 %r_row_swz, %r_row_swz, 4;".into(),
        "mov.u32 %r_kidx, 0;".into(),
        "L_128_DSDQ_LOOP:".into(),
        "setp.ge.u32 %p_done, %r_kidx, %r_tiles;".into(),
        "@%p_done bra L_128_EP_JOIN;".into(),
        "and.b32 %r_par, %r_kidx, 1;".into(),
    ]);
    wait_off(&mut body, BWD128_DS_TMEM_FULL_BAR, "%r_par", "WG2_DST");
    body.push("tcgen05.fence::after_thread_sync;".into());
    if lay.ds_overlaps_dq {
        body.extend([
            "setp.eq.u32 %p_done, %r_kidx, 0;".into(),
            "@%p_done bra L_128_WG2_DS_GO;".into(),
            "xor.b32 %r_parity, %r_par, 1;".into(),
        ]);
        wait_off(&mut body, BWD128_DS_SMEM_EMPTY_BAR, "%r_parity", "WG2_DSE");
        body.extend(["fence.proxy.async.shared::cta;".into(), "L_128_WG2_DS_GO:".into()]);
    }
    // Load packed BF16 `dS^T` from gapped TMEM `[128..160)` and `[192..224)` -> SMEM overlay `[0..32 KiB)`.
    cute::emit_tcgen05_ld(&mut body, cute::Tcgen05LdShape::S32x32b, &r_p32_ref, "%r_tmem_dp_row");
    cute::emit_tcgen05_wait_ld(&mut body);
    emit_b128_store_row_v4(&mut body, "%r_ds_addr", 0, "%r_p", 0, false);
    body.push("add.u32 %r_tmem_col, %r_tmem_dp_row, 64;".into());
    cute::emit_tcgen05_ld(&mut body, cute::Tcgen05LdShape::S32x32b, &r_p32_ref, "%r_tmem_col");
    cute::emit_tcgen05_wait_ld(&mut body);
    emit_b128_store_row_v4(&mut body, "%r_ds_addr", 16_384, "%r_p", 0, false);
    body.extend([
        "fence.proxy.async.shared::cta;".into(),
        "tcgen05.fence::before_thread_sync;".into(),
    ]);
    arrive_warp_bar(&mut body, BWD128_DS_SMEM_FULL_BAR);
    wait_off(&mut body, BWD128_DQ_FULL_BAR, "%r_par", "WG2_DQF");
    body.extend([
        "tcgen05.fence::after_thread_sync;".into(),
        "setp.eq.u32 %p_done, %r_kidx, 0;".into(),
        "@%p_done bra L_128_WG2_DQ_GO;".into(),
        "xor.b32 %r_parity, %r_par, 1;".into(),
    ]);
    wait_off(&mut body, BWD128_DQ_SMEM_EMPTY_BAR, "%r_parity", "WG2_DQSE");
    body.extend(["L_128_WG2_DQ_GO:".into(), "fence.proxy.async.shared::cta;".into()]);
    // Zero-transpose `dQ` drain via `LDTM.x64` with `ReleaseBeforeStore` (`dq_tmem_empty` arrives before final SMEM stores).
    cute::emit_tcgen05_ld(&mut body, cute::Tcgen05LdShape::S32x32b, &f_s64_ref, "%r_tmem_dp_row");
    cute::emit_tcgen05_wait_ld(&mut body);
    if head_cols == 64 {
        body.push("tcgen05.fence::before_thread_sync;".into());
        arrive_warp_bar(&mut body, BWD128_DQ_TMEM_EMPTY_BAR);
        emit_b128_store_row_v4(&mut body, "%r_dq_addr", 0, "%f_s", 0, true);
        emit_b128_store_row_v4(&mut body, "%r_dq_addr", 8_192, "%f_s", 32, true);
    } else {
        emit_b128_store_row_v4(&mut body, "%r_dq_addr", 0, "%f_s", 0, true);
        emit_b128_store_row_v4(&mut body, "%r_dq_addr", 8_192, "%f_s", 32, true);
        body.push("add.u32 %r_tmem_col, %r_tmem_dp_row, 64;".into());
        cute::emit_tcgen05_ld(&mut body, cute::Tcgen05LdShape::S32x32b, &f_s64_ref, "%r_tmem_col");
        cute::emit_tcgen05_wait_ld(&mut body);
        body.push("tcgen05.fence::before_thread_sync;".into());
        arrive_warp_bar(&mut body, BWD128_DQ_TMEM_EMPTY_BAR);
        emit_b128_store_row_v4(&mut body, "%r_dq_addr", 16_384, "%f_s", 0, true);
        emit_b128_store_row_v4(&mut body, "%r_dq_addr", 24_576, "%f_s", 32, true);
    }
    body.push("fence.proxy.async.shared::cta;".into());
    arrive_warp_bar(&mut body, BWD128_DQ_SMEM_FULL_BAR);
    body.extend([
        "add.u32 %r_kidx, %r_kidx, 1;".into(),
        "bra L_128_DSDQ_LOOP;".into(),
    ]);

    // ---- Roles 0 & 1: WG0 (`q = 0..63`) + WG1 (`q = 64..127`), 144 regs each ----
    body.extend([
        "L_128_COMP:".into(),
        "setmaxnreg.inc.sync.aligned.u32 144;".into(),
        "setp.ge.u32 %p_is_wg1, %r_warp, 4;".into(),
        "selp.u32 %r_wg_q_off, 64, 0, %p_is_wg1;".into(),
        "shl.b32 %r_tmem_row, %r_wq, 21;".into(),
        "add.u32 %r_tmem_s_row, %r_tmem_row, %r_tmem_s0;".into(),
        "add.u32 %r_tmem_s_row, %r_tmem_s_row, %r_wg_q_off;".into(),
        "add.u32 %r_tmem_dp_row, %r_tmem_row, %r_tmem_dp0;".into(),
        "add.u32 %r_tmem_dp_row, %r_tmem_dp_row, %r_wg_q_off;".into(),
        "add.u32 %r_tmem_dv_row, %r_tmem_row, %r_tmem_dv;".into(),
        "add.u32 %r_tmem_dk_row, %r_tmem_row, %r_tmem_dk;".into(),
        "selp.u32 %r_step_a, 256, 0, %p_is_wg1;".into(),
        format!("add.u32 %r_d_addr, %r_smem32, {BWD128_D_OFF};"),
        "add.u32 %r_d_addr, %r_d_addr, %r_step_a;".into(),
        format!("add.u32 %r_st_addr, %r_smem32, {BWD128_LSE_OFF};"),
        "add.u32 %r_st_addr, %r_st_addr, %r_step_a;".into(),
        "add.u32 %r_kv_tok, %r_kv_base, %r_sm_tid;".into(),
        "setp.lt.u32 %p_in_kv, %r_kv_tok, %r_seq_kv;".into(),
        "ld.param.f32 %f_scale, [scale_log2e];".into(),
        format!("mul.f32 %f_scale_ln, %f_scale, 0f{:08X};", std::f32::consts::LN_2.to_bits()),
        "mov.b64 %rd_scale2, {%f_scale, %f_scale};".into(),
        "mov.b64 %rd_scale_ln2, {%f_scale_ln, %f_scale_ln};".into(),
    ]);
    emit_softcap_constants(&mut body, spec);
    if spec.surface.output_only {
        body.push("setp.le.u32 %p_kv_le1, %r_seq_kv, 1;".into());
        if let AttentionMask::SlidingWindow { window_size } = spec.walk_mask()
            && window_size >= 2
        {
            body.push(format!("add.u32 %r_sg_cut, %r_seq_kv, {};", window_size - 1));
        }
    }
    body.extend([
        "mov.u32 %r_kidx, 0;".into(),
        "L_128_COMP_LOOP:".into(),
        "setp.ge.u32 %p_done, %r_kidx, %r_tiles;".into(),
        "@%p_done bra L_128_EPILOGUE;".into(),
        "and.b32 %r_par, %r_kidx, 1;".into(),
    ]);
    emit_tile_origin_order(&mut body, spec, "%r_kidx", ("%r_q", "%r_bid_bh", "%r_q_head"), None, walk_order);
    body.push("add.u32 %r_q_tok, %r_q, %r_wg_q_off;".into());
    emit_kf_64col_vis_mask(&mut body, spec, "%r_q_tok", "%r_q_tok", false);
    wait_off(&mut body, BWD128_S_FULL_BAR, "%r_par", "COMP_S");
    body.extend([
        "shr.u32 %r_lse_par, %r_kidx, 1;".into(),
        "and.b32 %r_lse_par, %r_lse_par, 1;".into(),
        "mad.lo.u32 %r_bar, %r_par, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {BWD128_LSE_FULL_OFF};"),
    ]);
    wait_cta(&mut body, "%r_bar", "%r_lse_par", "COMP_LSE");
    body.extend([
        "shl.b32 %r_lse_addr, %r_par, 10;".into(),
        "add.u32 %r_lse_addr, %r_lse_addr, %r_st_addr;".into(),
        "tcgen05.fence::after_thread_sync;".into(),
    ]);

    if !spec.softcap {
        // Phase 1: `S^T -> P^T` with overlapped `LDTM.x32` (`half 1` TMEM load hides behind `half 0` ALU).
        emit_tmem_ld_issue_at(&mut body, "%r_tmem_s_row", 0, 32, ("%f_p", 0));
        for half in 0..2u32 {
            let p_base = half * 32;
            let col_base = half * 32;
            cute::emit_tcgen05_wait_ld(&mut body);
            if half == 0 {
                emit_tmem_ld_issue_at(&mut body, "%r_tmem_s_row", 32, 32, ("%f_p", 32));
            }
            for g8 in 0..4u32 {
                let c8 = col_base + g8 * 8;
                let r0 = p_base + g8 * 8;
                body.extend([
                    format!("ld.shared.v2.b64 {{%rd_l0, %rd_l1}}, [%r_lse_addr + {}];", c8 * 4),
                    format!("ld.shared.v2.b64 {{%rd_l2, %rd_l3}}, [%r_lse_addr + {}];", (c8 + 4) * 4),
                ]);
                if spec.keeps_tail() {
                    body.extend([
                        format!("ld.shared.v2.b64 {{%rd_lt0, %rd_lt1}}, [%r_lse_addr + {}];", 512 + c8 * 4),
                        format!("ld.shared.v2.b64 {{%rd_lt2, %rd_lt3}}, [%r_lse_addr + {}];", 512 + (c8 + 4) * 4),
                    ]);
                }
                for p in 0..4u32 {
                    let c = r0 + p * 2;
                    body.extend([
                        format!("mov.b64 %rd_v{p}, {{%f_p{c}, %f_p{}}};", c + 1),
                        format!("fma.rn.f32x2 %rd_v{p}, %rd_v{p}, %rd_scale2, %rd_l{p};"),
                    ]);
                }
                if spec.keeps_tail() {
                    for p in 0..4u32 {
                        body.push(format!("add.rn.f32x2 %rd_v{p}, %rd_v{p}, %rd_lt{p};"));
                    }
                }
                for p in 0..4u32 {
                    let c = r0 + p * 2;
                    body.push(format!("mov.b64 {{%f_p{c}, %f_p{}}}, %rd_v{p};", c + 1));
                }
                for i in 0..8u32 {
                    body.push(format!("{ex2} %f_p{}, %f_p{};", r0 + i, r0 + i));
                }
                let skip_lbl = format!("L_128_PM_{half}_{g8}");
                body.push(format!("@%p_vm bra {skip_lbl};"));
                for i in 0..8u32 {
                    let col = c8 + i;
                    let word = if col < 32 { "%r_vm0" } else { "%r_vm1" };
                    body.extend([
                        format!("and.b32 %r_vm_t, {word}, {};", 1u32 << (col & 31)),
                        "setp.ne.u32 %p_mask, %r_vm_t, 0;".into(),
                        format!("selp.f32 %f_p{}, %f_p{}, 0f00000000, %p_mask;", r0 + i, r0 + i),
                    ]);
                }
                body.push(format!("{skip_lbl}:"));
                for p in 0..4u32 {
                    let c = r0 + p * 2;
                    body.push(format!("cvt.rn.bf16x2.f32 %r_p{}, %f_p{}, %f_p{c};", half * 16 + g8 * 4 + p, c + 1));
                }
            }
        }
        cute::emit_tcgen05_st(&mut body, cute::Tcgen05LdShape::S32x32b, "%r_tmem_s_row", &r_p32_ref);
        cute::emit_tcgen05_wait_st(&mut body);
        body.extend([
            "tcgen05.fence::before_thread_sync;".into(),
            "mad.lo.u32 %r_bar, %r_par, 8, %r_smem32;".into(),
            format!("add.u32 %r_bar, %r_bar, {BWD128_LSE_EMPTY_OFF};"),
            "bar.warp.sync 0xffffffff;".into(),
            "@!%p_l0 bra L_128_P1_DONE;".into(),
            format!("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_smem32 + {BWD128_P_FULL_BAR}];"),
            "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into(),
            "L_128_P1_DONE:".into(),
        ]);

        // Phase 2: Wait `dP^T` + `D`, compute `dS^T` with overlapped `LDTM.x32` across `%f_s0..31`/`%f_s32..63`.
        wait_off(&mut body, BWD128_DP_FULL_BAR, "%r_par", "COMP_DP");
        wait_off(&mut body, BWD128_D_FULL_BAR, "%r_par", "COMP_D");
        body.push("tcgen05.fence::after_thread_sync;".into());
        emit_tmem_ld_issue_at(&mut body, "%r_tmem_dp_row", 0, 32, ("%f_s", 0));
        for half in 0..2u32 {
            let p_base = half * 32;
            let s_base = half * 32;
            let col_base = half * 32;
            cute::emit_tcgen05_wait_ld(&mut body);
            if half == 0 {
                emit_tmem_ld_issue_at(&mut body, "%r_tmem_dp_row", 32, 32, ("%f_s", 32));
            }
            for g8 in 0..4u32 {
                let c8 = col_base + g8 * 8;
                let s0 = s_base + g8 * 8;
                let p0 = p_base + g8 * 8;
                body.extend([
                    format!("ld.shared.v2.b64 {{%rd_l0, %rd_l1}}, [%r_d_addr + {}];", c8 * 4),
                    format!("ld.shared.v2.b64 {{%rd_l2, %rd_l3}}, [%r_d_addr + {}];", (c8 + 4) * 4),
                ]);
                for p in 0..4u32 {
                    let c = s0 + p * 2;
                    body.extend([
                        format!("mov.b64 %rd_v{p}, {{%f_s{c}, %f_s{}}};", c + 1),
                        format!("add.rn.f32x2 %rd_v{p}, %rd_v{p}, %rd_l{p};"),
                    ]);
                }
                if spec.surface.output_only {
                    let skip_lbl = format!("L_128_SG_{half}_{g8}");
                    body.push(format!("@%p_vm bra {skip_lbl};"));
                    for p in 0..4u32 {
                        let c = s0 + p * 2;
                        body.push(format!("mov.b64 {{%f_s{c}, %f_s{}}}, %rd_v{p};", c + 1));
                    }
                    for i in 0..8u32 {
                        let col = c8 + i;
                        let c = s0 + i;
                        match spec.walk_mask() {
                            AttentionMask::Full => body.push(format!("@%p_any_sg mov.f32 %f_s{c}, 0f00000000;")),
                            AttentionMask::Causal => {
                                let pred = if col == 0 { "%p_any_sg" } else { "%p_kv_le1" };
                                body.push(format!("@{pred} mov.f32 %f_s{c}, 0f00000000;"));
                            }
                            AttentionMask::SlidingWindow { window_size: 1 } => body.push(format!("mov.f32 %f_s{c}, 0f00000000;")),
                            AttentionMask::SlidingWindow { .. } => body.extend([
                                format!("add.u32 %r_vm_t, %r_q_tok, {col};"),
                                "setp.eq.u32 %p_m2, %r_vm_t, 0;".into(),
                                "or.pred %p_m2, %p_m2, %p_kv_le1;".into(),
                                "setp.ge.u32 %p_mask, %r_vm_t, %r_sg_cut;".into(),
                                "or.pred %p_m2, %p_m2, %p_mask;".into(),
                                format!("selp.f32 %f_s{c}, 0f00000000, %f_s{c}, %p_m2;"),
                            ]),
                        }
                    }
                    for p in 0..4u32 {
                        let c = s0 + p * 2;
                        body.push(format!("mov.b64 %rd_v{p}, {{%f_s{c}, %f_s{}}};", c + 1));
                    }
                    body.push(format!("{skip_lbl}:"));
                }
                for p in 0..4u32 {
                    let pc = p0 + p * 2;
                    body.extend([
                        format!("mov.b64 %rd_l{p}, {{%f_p{pc}, %f_p{}}};", pc + 1),
                        format!("mul.rn.f32x2 %rd_l{p}, %rd_l{p}, %rd_scale_ln2;"),
                        format!("mul.rn.f32x2 %rd_v{p}, %rd_l{p}, %rd_v{p};"),
                        format!("mov.b64 {{%f_tmp, %f_t}}, %rd_l{p};"),
                        format!("mov.b64 {{%f_s{}, %f_s{}}}, %rd_v{p};", s0 + p * 2, s0 + p * 2 + 1),
                        "setp.eq.f32 %p_m2, %f_tmp, 0f00000000;".into(),
                        format!("selp.f32 %f_s{}, 0f00000000, %f_s{}, %p_m2;", s0 + p * 2, s0 + p * 2),
                        "setp.eq.f32 %p_m2, %f_t, 0f00000000;".into(),
                        format!("selp.f32 %f_s{}, 0f00000000, %f_s{}, %p_m2;", s0 + p * 2 + 1, s0 + p * 2 + 1),
                        format!("cvt.rn.bf16x2.f32 %r_p{}, %f_s{}, %f_s{};", half * 16 + g8 * 4 + p, s0 + p * 2 + 1, s0 + p * 2),
                    ]);
                }
            }
        }
        cute::emit_tcgen05_st(&mut body, cute::Tcgen05LdShape::S32x32b, "%r_tmem_dp_row", &r_p32_ref);
        cute::emit_tcgen05_wait_st(&mut body);
        body.push("tcgen05.fence::before_thread_sync;".into());
        body.extend([
            "bar.warp.sync 0xffffffff;".into(),
            "@!%p_l0 bra L_128_COMP_NEXT;".into(),
            format!("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_smem32 + {BWD128_DS_TMEM_FULL_BAR}];"),
            format!("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_smem32 + {BWD128_D_EMPTY_BAR}];"),
        ]);
    } else {
        // Softcap path: wait `dP^T` + `D` alongside `S^T` + `LSE` so `%f_dcap0..7` never spills across phases.
        wait_off(&mut body, BWD128_DP_FULL_BAR, "%r_par", "COMP_DP_SC");
        wait_off(&mut body, BWD128_D_FULL_BAR, "%r_par", "COMP_D_SC");
        body.push("tcgen05.fence::after_thread_sync;".into());
        for ch in 0..4u32 {
            let col_base = ch * 16;
            emit_tmem_ld_issue_at(&mut body, "%r_tmem_s_row", col_base, 16, ("%f_s", 0));
            emit_tmem_ld_issue_at(&mut body, "%r_tmem_dp_row", col_base, 16, ("%f_dp", 0));
            cute::emit_tcgen05_wait_ld(&mut body);
            for half in 0..2u32 {
                let c8 = col_base + half * 8;
                let r0 = half * 8;
                body.extend([
                    format!("ld.shared.v4.f32 {{%f_l0, %f_l1, %f_l2, %f_l3}}, [%r_lse_addr + {}];", c8 * 4),
                    format!("ld.shared.v4.f32 {{%f_l4, %f_l5, %f_l6, %f_l7}}, [%r_lse_addr + {}];", (c8 + 4) * 4),
                    format!("ld.shared.v4.f32 {{%f_d0, %f_d1, %f_d2, %f_d3}}, [%r_d_addr + {}];", c8 * 4),
                    format!("ld.shared.v4.f32 {{%f_d4, %f_d5, %f_d6, %f_d7}}, [%r_d_addr + {}];", (c8 + 4) * 4),
                ]);
                if spec.keeps_tail() {
                    body.extend([
                        format!("ld.shared.v4.f32 {{%f_lt0, %f_lt1, %f_lt2, %f_lt3}}, [%r_lse_addr + {}];", 512 + c8 * 4),
                        format!("ld.shared.v4.f32 {{%f_lt4, %f_lt5, %f_lt6, %f_lt7}}, [%r_lse_addr + {}];", 512 + (c8 + 4) * 4),
                    ]);
                }
                for i in 0..8u32 {
                    let c = r0 + i;
                    body.push(format!("mul.rn.f32 %f_s{c}, %f_s{c}, %f_scale;"));
                    attn::emit_softcap_z(&mut body, spec, &format!("%f_s{c}"), "%f_sc_z");
                    attn::emit_softcap_from_z_f32(
                        &mut body, "%f_sc_z", &format!("%f_s{c}"), "%f_cap", Some(&format!("%f_dcap{i}")), attn::exact_softcap(spec),
                    );
                    body.push(format!("add.f32 %f_p{i}, %f_s{c}, %f_l{i};"));
                    if spec.keeps_tail() {
                        body.push(format!("add.f32 %f_p{i}, %f_p{i}, %f_lt{i};"));
                    }
                    body.push(format!("{ex2} %f_p{i}, %f_p{i};"));
                    body.push(format!("add.f32 %f_dp{c}, %f_dp{c}, %f_d{i};"));
                }
                let skip_lbl = format!("L_128_SCNM_{ch}_{half}");
                body.push(format!("@%p_vm bra {skip_lbl};"));
                emit_kf_mask_8col(&mut body, spec, "%r_q_tok", r0, c8);
                body.push(format!("{skip_lbl}:"));
                for i in 0..8u32 {
                    let c = r0 + i;
                    body.extend([
                        format!("mul.f32 %f_tmp, %f_p{i}, %f_dcap{i};"),
                        "mul.f32 %f_tmp, %f_tmp, %f_scale_ln;".into(),
                        "setp.eq.f32 %p_m2, %f_tmp, 0f00000000;".into(),
                        format!("mul.f32 %f_s{c}, %f_tmp, %f_dp{c};"),
                        format!("selp.f32 %f_s{c}, 0f00000000, %f_s{c}, %p_m2;"),
                    ]);
                }
                if ch > 0 && half == 0 {
                    cute::emit_tcgen05_wait_st(&mut body);
                }
                for p in 0..4u32 {
                    body.push(format!("cvt.rn.bf16x2.f32 %r_p{}, %f_p{}, %f_p{};", half * 4 + p, p * 2 + 1, p * 2));
                    body.push(format!("cvt.rn.bf16x2.f32 %r_p{}, %f_s{}, %f_s{};", 8 + half * 4 + p, r0 + p * 2 + 1, r0 + p * 2));
                }
            }
            emit_tmem_st_at(&mut body, "%r_tmem_s_row", ch * 8, 8, "%r_p");
            body.push(format!("add.u32 %r_tmem_col, %r_tmem_dp_row, {};", ch * 8));
            cute::emit_tcgen05_st(&mut body, cute::Tcgen05LdShape::S32x32b, "%r_tmem_col", &r_p32_ref[8..16]);
        }
        cute::emit_tcgen05_wait_st(&mut body);
        body.extend([
            "tcgen05.fence::before_thread_sync;".into(),
            "mad.lo.u32 %r_bar, %r_par, 8, %r_smem32;".into(),
            format!("add.u32 %r_bar, %r_bar, {BWD128_LSE_EMPTY_OFF};"),
            "bar.warp.sync 0xffffffff;".into(),
            "@!%p_l0 bra L_128_COMP_NEXT;".into(),
            format!("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_smem32 + {BWD128_P_FULL_BAR}];"),
            format!("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_smem32 + {BWD128_DS_TMEM_FULL_BAR}];"),
            "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into(),
            format!("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_smem32 + {BWD128_D_EMPTY_BAR}];"),
        ]);
    }
    body.extend([
        "L_128_COMP_NEXT:".into(),
        "add.u32 %r_kidx, %r_kidx, 1;".into(),
        "bra L_128_COMP_LOOP;".into(),
    ]);

    // ---- Epilogue: WG0 drains dK/dV, WG0+WG1+WG2 sync TMEM free (`barrier.sync 1, 384`) ----
    body.extend([
        "L_128_EPILOGUE:".into(),
        "@%p_is_wg1 bra L_128_EP_JOIN;".into(),
    ]);
    wait_off(&mut body, BWD128_DK_DONE_BAR, "0", "EP_DK");
    wait_off(&mut body, BWD128_DQ_DONE_BAR, "0", "EP_DQ");
    body.extend([
        "tcgen05.fence::after_thread_sync;".into(),
        "setp.gt.u32 %p_acc_kv, %r_tiles, 0;".into(),
    ]);
    emit_gradient_bases(&mut body, spec);
    let atomic_dkv = spec.bwd_gqa_splits() > 1;
    if atomic_dkv {
        body.push("and.pred %p_in_kv, %p_in_kv, %p_acc_kv;".into());
    }
    let store_op = if atomic_dkv { "red.global.add.v4.f32" } else { "st.global.v4.f32" };
    let ep_bufs = [("%f_s", 0), ("%f_s", 32)];
    emit_blackwell_tmem_grad_out(
        &mut body, spec, Side::Key,
        ("%r_tmem_dk_row", "%rd_dk_ptr", "%rd_dk_base"),
        ("%r_kv_tok", "%r_seq_kv"), ("%r_bid_kv", "%r_kv_head"),
        spec.head_dim, "B128_DK", 32, ep_bufs, Some("%p_acc_kv"), "%p_in_kv", store_op, false, None,
    );
    let drained = emit_blackwell_tmem_grad_out(
        &mut body, spec, Side::Key,
        ("%r_tmem_dv_row", "%rd_dv_ptr", "%rd_dv_base"),
        ("%r_kv_tok", "%r_seq_kv"), ("%r_bid_kv", "%r_kv_head"),
        spec.value_dim, "B128_DV", 32, ep_bufs, Some("%p_acc_kv"), "%p_in_kv", store_op, false, None,
    );
    let free = vec![
        "L_128_EP_JOIN:".into(),
        "tcgen05.fence::before_thread_sync;".into(),
        "barrier.sync 1, 384;".into(),
        "@!%p_alloc bra L_128_TMEM_FREED;".into(),
        "tcgen05.fence::after_thread_sync;".into(),
        format!("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r_tmem_s0, {tmem_columns};"),
        "L_128_TMEM_FREED:".into(),
        "@%p_is_wg1 bra L_128_EXIT;".into(),
    ];
    body.splice(drained..drained, free);
    body.push("L_128_EXIT:".into());
    attn::emit_pdl_exit(&mut body, spec.uses_pdl, Some("barrier.sync 1, 384;"));

    let mut preds = vec![
        "%p_l0", "%p_w0", "%p_alloc", "%p_role", "%p_done", "%p_loads", "%p_acc_zero",
        "%p_acc_one", "%p_acc_kv", "%p_in_q", "%p_in_kv", "%p_is_wg1", "%p_vm", "%p_mask",
        "%p_m2", "%p_cyc",
    ];
    if spec.surface.output_only {
        preds.extend(["%p_kv_le1", "%p_any_sg"]);
    }
    let mut u32s = vec![
        "%r_tid", "%r_warp", "%r_lane", "%r_sm_tid", "%r_wq", "%r_smem32", "%r_seq_q", "%r_seq_kv",
        "%r_bid_kv_blk", "%r_bid_kv", "%r_bid_bh", "%r_kv_base", "%r_kv_tok", "%r_q", "%r_q0",
        "%r_q_end", "%r_q_lim", "%r_q_tiles", "%r_q_tok", "%r_cyc_off", "%r_cyc_tmp", "%r_tiles",
        "%r_kidx", "%r_q_load", "%r_stage", "%r_par", "%r_parity", "%r_bar", "%r_k_addr",
        "%r_v_addr", "%r_q_addr", "%r_do_addr", "%r_ds_addr", "%r_dq_addr", "%r_st_addr",
        "%r_lse_addr", "%r_d_addr", "%r_lse_par",
        "%r_tmem_row", "%r_tmem_dk_row", "%r_tmem_dv_row", "%r_tmem_s_row", "%r_tmem_dp_row",
        "%r_tmem_col", "%r_step_a", "%r_step_b", "%r_row_swz", "%r_swz", "%r_p_off", "%r_vm_lo",
        "%r_vm_hi", "%r_vm_t", "%r_vm0", "%r_vm1", "%r_wg_q_off",
    ];
    if spec.surface.output_only && matches!(spec.walk_mask(), AttentionMask::SlidingWindow { window_size } if window_size >= 2) {
        u32s.push("%r_sg_cut");
    }
    let mut reg_decls = surface::surface_registers(spec, &[]);
    reg_decls.extend(tma_atom_loop_registers());
    reg_decls.extend(surface::causal_grid_remap_registers(causal_remap));
    reg_decls.extend([
        PtxRegDecl::named(PtxType::Pred, &preds),
        PtxRegDecl::bank(PtxType::B32, "%r_p", 32),
        PtxRegDecl::named(PtxType::B32, &["%r_tmem_s0", "%r_tmem_dp0", "%r_tmem_dk", "%r_tmem_dv", "%r_mma_a", "%r_idesc"]),
        PtxRegDecl::named(PtxType::U32, &u32s),
        PtxRegDecl::named(PtxType::B64, &["%rd_desc_a", "%rd_desc_b", "%rd_scale2", "%rd_scale_ln2"]),
        PtxRegDecl::bank(PtxType::B64, "%rd_l", 4),
        PtxRegDecl::bank(PtxType::B64, "%rd_v", 4),
        bwd_tma_u64_regs(&["%rd_tmap_dq", "%rd_dk_ptr", "%rd_dv_ptr", "%rd_vm"]),
        PtxRegDecl::bank(PtxType::F32, "%f_s", 64),
        PtxRegDecl::bank(PtxType::F32, "%f_p", if spec.softcap { 8 } else { 64 }),
        PtxRegDecl::bank(PtxType::F32, "%f_st_lse", 4),
        PtxRegDecl::bank(PtxType::F32, "%f_st_d", 4),
        PtxRegDecl::named(PtxType::F32, &[
            "%f_scale", "%f_scale_ln", "%f_cap", "%f_sc_z", "%f_sc_e", "%f_sc_den", "%f_t", "%f_tmp",
        ]),
    ]);
    if spec.keeps_tail() {
        reg_decls.extend([
            PtxRegDecl::bank(PtxType::B64, "%rd_lt", 4),
            PtxRegDecl::bank(PtxType::F32, "%f_st_lt", 4),
        ]);
    }
    if spec.softcap {
        reg_decls.extend([
            PtxRegDecl::bank(PtxType::F32, "%f_dp", 16),
            PtxRegDecl::bank(PtxType::F32, "%f_dcap", 8),
            PtxRegDecl::bank(PtxType::F32, "%f_l", 8),
            PtxRegDecl::bank(PtxType::F32, "%f_d", 8),
        ]);
        if spec.keeps_tail() {
            reg_decls.push(PtxRegDecl::bank(PtxType::F32, "%f_lt", 8));
        }
    }
    blackwell_bwd_ptx_kernel(spec, threads_per_block, None, true, reg_decls, body)
}

// ================================================================================================
// 2. 1-CTA 2-WG (`256t`, `208/40`) Warp-Specialized `BackwardDq` (`dO`-in-TMEM `3K + 2V` ring)
//    + Compact General-Surface `BackwardDq`
// ================================================================================================


fn emit_dq_query_row_stats_load(body: &mut Vec<String>, spec: &AttentionCodegenSpec, done_lbl: &str) {
    let qrow_dq = if spec.packed_heads > 1 {
        body.push("mov.u32 %r_q_row_base, %r_q;".into());
        surface::emit_query_row(body, spec, "0", "%r_local_q")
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
    surface::emit_lse_tail_zero(body, spec, "0");
    body.push(format!("@!%p_load_q bra {done_lbl};"));
    surface::emit_stats_row_offset(body, (&qrow_dq.bh, &qrow_dq.tok), "%rd_tmp");
    body.extend(["add.u64 %rd_ptr, %rd_lse_base, %rd_off;".into(), "ld.global.f32 %f_lse, [%rd_ptr];".into()]);
    emit_d_row_load(body, spec, "%f_drow");
    surface::emit_lse_tail_load(body, spec, "0");
    body.push(format!("{done_lbl}:"));
}

/// Wraps a Blackwell `BackwardDq` PTX body and register declarations into a `PtxKernel`.
fn blackwell_dq_ptx_kernel(
    spec: &AttentionCodegenSpec,
    threads: u32,
    reg_decls: Vec<PtxRegDecl>,
    body: Vec<String>,
) -> PtxKernel {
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
        reg_decls,
        body: body.into(),
    }
}


fn emit_dq_ws_check_kv_tile_bits(body: &mut Vec<String>, spec: &AttentionCodegenSpec, kv_reg: &str) {
    let tokens = spec.tile_tokens();
    let q_iters = tokens.div_ceil(32);
    body.extend([
        "mov.u32 %r_bt_any, 0;".into(),
        format!("shr.u32 %r_bt_w0, {kv_reg}, 5;"),
        "mul.wide.u32 %rd_bt_wstride, %r_seq_q, 4;".into(),
    ]);
    for qi in 0..q_iters {
        let base_q = qi * 32;
        body.push("add.u32 %r_bt_q, %r_q, %r_lane;".into());
        if base_q > 0 {
            body.push(format!("add.u32 %r_bt_q, %r_bt_q, {base_q};"));
        }
        body.push("setp.lt.u32 %p_bt_qok, %r_bt_q, %r_seq_q;".into());
        if (qi + 1) * 32 > tokens {
            let rem = tokens - base_q;
            body.extend([
                format!("setp.lt.u32 %p_bt, %r_lane, {rem};"),
                "and.pred %p_bt_qok, %p_bt_qok, %p_bt;".into(),
            ]);
        }
        body.extend([
            "mul.wide.u32 %rd_bt_ptr, %r_bt_w0, %r_seq_q;".into(),
            "cvt.u64.u32 %rd_bt_tmp, %r_bt_q;".into(),
            "add.u64 %rd_bt_ptr, %rd_bt_ptr, %rd_bt_tmp;".into(),
            "shl.b64 %rd_bt_ptr, %rd_bt_ptr, 2;".into(),
            "add.u64 %rd_bt_ptr, %rd_sf_bits, %rd_bt_ptr;".into(),
        ]);
        for w in 0..2u32 {
            body.extend([
                if w == 0 { "mov.u32 %r_bt_t, %r_bt_w0;".into() } else { "add.u32 %r_bt_t, %r_bt_w0, 1;".into() },
                "setp.lt.u32 %p_bt_ld, %r_bt_t, %r_sf_words;".into(),
                "and.pred %p_bt_ld, %p_bt_ld, %p_bt_qok;".into(),
                "mov.u32 %r_bt_v, 0;".into(),
                "@%p_bt_ld ld.global.u32 %r_bt_v, [%rd_bt_ptr];".into(),
                "or.b32 %r_bt_any, %r_bt_any, %r_bt_v;".into(),
            ]);
            if w == 0 {
                body.push("add.u64 %rd_bt_ptr, %rd_bt_ptr, %rd_bt_wstride;".into());
            }
        }
    }
    body.extend([
        "setp.ne.u32 %p_bt, %r_bt_any, 0;".into(),
        "vote.sync.ballot.b32 %r_bt_bal, %p_bt, 0xffffffff;".into(),
        "setp.ne.u32 %p_bt, %r_bt_bal, 0;".into(),
    ]);
}

/// Builds the 2-WG (`256t`) warp-specialized `dO`-in-TMEM `3K + 2V` Blackwell `BackwardDq` kernel.
pub(super) fn lower_ws_dq(
    verified: &VerifiedAttentionProgram,
    spec: &AttentionCodegenSpec,
    prod_regs: u32,
    cons_regs: u32,
    _hdr_bytes: u32,
) -> PtxKernel {
    let head_cols = spec.head_cols();
    let tmem_columns = verified.tmem_columns;
    let threads = verified.threads_per_block;
    let lay = DqWsSmemLayout {
        q_off: verified.req_offset(verified.handles.q_region),
        overlay_off: verified.req_offset(verified.handles.k_region),
        v_ring_off: verified.req_offset(verified.handles.v_region),
        k_bytes: 64 * head_cols * 2,
    };
    let do_tmem_off = head_cols;
    let s_tmem_off = head_cols + head_cols / 2;
    let dp_tmem_off = s_tmem_off + 64;
    let skip_bits = spec.surface.spans.is_some_and(|s| s.bits);
    let ex2 = if spec.surface.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };
    let fast_vis = bwd_uses_fast_vis(spec);
    let dq_unmasked = fast_vis && !skip_bits;
    let dq_causal_remap = spec.walk_mask() == AttentionMask::Causal && spec.surface.spans.is_none();

    let wait_cta = |body: &mut Vec<String>, bar_reg: &str, par: &str, tag: &str| {
        tc::emit_mbar_wait(body, &format!("L_DQWS_W_{tag}"), "%p_done", bar_reg, par, Scope::Cta);
    };
    let wait_off = |body: &mut Vec<String>, off: u32, par: &str, tag: &str| {
        tc::emit_mbar_wait_off(body, &format!("L_DQWS_W_{tag}"), "%p_done", "%r_smem32", off, "%r_bar", par, Scope::Cta);
    };

    // MMA descriptors & `rime-cute` TiledMmas (`S`: SS 128×64, `dP`: TS 128×64 from `dO` TMEM, `dQ`: TS 128×D from `dS` TMEM).
    let (km_desc_hi, mn64_desc_hi) = tc::tcgen05_b128_desc_pair(64);
    let (sk_tiled, idesc_s) = tc::tcgen05_bf16_1cta_spec(64, false, false);
    let (dq_tiled, idesc_dq) = tc::tcgen05_bf16_1cta_spec(head_cols, false, true);
    let q_offs: Vec<u32> = (0..head_cols / 16).map(|s| tma_atom_subtile_offset(128, 128, 32, s)).collect();
    let kv_offs: Vec<u32> = (0..head_cols / 16).map(|s| tma_atom_subtile_offset(64, 128, 32, s)).collect();
    let do_cols: Vec<u32> = (0..head_cols / 16).map(|s| s * 8).collect();
    let ds_cols: Vec<u32> = (0..4u32).map(|s| s * 8).collect();
    let mn64_offs: Vec<u32> = (0..4u32).map(|s| s * 2048).collect();

    let emit_s_mma = |body: &mut Vec<String>, k_reg: &str| {
        tc::emit_tcgen05_ss_kloop(
            body, sk_tiled, cute::Tcgen05Kind::F16, idesc_s,
            ("%r_q_addr", &km_desc_hi, &q_offs), (k_reg, &km_desc_hi, &kv_offs),
            "%r_tmem_s0", "%p_acc_zero", Some(DQWS_S_FULL_BAR),
        );
    };
    let emit_dp_ts_mma = |body: &mut Vec<String>, v_reg: &str, v_st_reg: &str| {
        tc::emit_tcgen05_ts_kloop(
            body, sk_tiled, cute::Tcgen05Kind::F16, idesc_s,
            ("%r_tmem_do0", &do_cols), (v_reg, &km_desc_hi, &kv_offs),
            "%r_tmem_dp0", "%p_acc_zero",
        );
        body.extend([
            format!("mad.lo.u32 %r_bar, {v_st_reg}, 8, %r_smem32;"),
            format!("add.u32 %r_bar, %r_bar, {DQWS_V_EMPTY_OFF};"),
        ]);
        cute::emit_tcgen05_commit(body, 1, None, "%r_bar", None);
        body.push(format!("add.u32 %r_bar, %r_smem32, {DQWS_DP_FULL_BAR};"));
        cute::emit_tcgen05_commit(body, 1, None, "%r_bar", None);
    };
    let emit_dq_ts_mma = |body: &mut Vec<String>, k_reg: &str, k_st_reg: &str| {
        tc::emit_tcgen05_ts_kloop(
            body, dq_tiled, cute::Tcgen05Kind::F16, idesc_dq,
            ("%r_tmem_s0", &ds_cols), (k_reg, &mn64_desc_hi, &mn64_offs),
            "%r_tmem_base", "%p_acc_dq",
        );
        body.extend([
            format!("mad.lo.u32 %r_bar, {k_st_reg}, 8, %r_smem32;"),
            format!("add.u32 %r_bar, %r_bar, {DQWS_K_EMPTY_OFF};"),
        ]);
        cute::emit_tcgen05_commit(body, 1, None, "%r_bar", None);
    };

    let mut body: Vec<String> = Vec::with_capacity(512);
    if spec.uses_pdl {
        body.push("griddepcontrol.wait;".into());
    }
    body.extend([
        "mov.u32 %r_tid, %tid.x;".into(),
        "shr.u32 %r_warp, %r_tid, 5;".into(),
        "and.b32 %r_lane, %r_tid, 31;".into(),
        "setp.eq.u32 %p_l0, %r_lane, 0;".into(),
        "setp.eq.u32 %p_w0, %r_tid, 128;".into(),
        "setp.eq.u32 %p_alloc, %r_warp, 0;".into(),
        "mov.u64 %rd_smem, smem_buf;".into(),
        "cvt.u32.u64 %r_smem32, %rd_smem;".into(),
    ]);
    tc::emit_mbar_init_table(&mut body, "%p_w0", "%r_smem32", &[
        (DQWS_HELD_BAR, 1), (DQWS_DO_READY_BAR, 4),
        (DQWS_S_FULL_BAR, if skip_bits { 2 } else { 1 }),
        (DQWS_DP_FULL_BAR, 1), (DQWS_DS_FULL_BAR, 4), (DQWS_DQ_DONE_BAR, 1),
        (DQWS_K_FULL_OFF, 1), (DQWS_K_FULL_OFF + 8, 1), (DQWS_K_FULL_OFF + 16, 1),
        (DQWS_K_EMPTY_OFF, 1), (DQWS_K_EMPTY_OFF + 8, 1), (DQWS_K_EMPTY_OFF + 16, 1),
        (DQWS_V_FULL_OFF, 1), (DQWS_V_FULL_OFF + 8, 1),
        (DQWS_V_EMPTY_OFF, 1), (DQWS_V_EMPTY_OFF + 8, 1),
    ]);
    cute::emit_tmem_alloc(&mut body, 1, "%p_alloc", "L_DQWS_AFTER_ALLOC", &format!("%r_smem32 + {DQWS_TMEM_SLOT_OFF}"), tmem_columns);
    body.extend([
        "fence.proxy.async.shared::cta;".into(),
        "tcgen05.fence::before_thread_sync;".into(),
        "bar.sync 0;".into(),
        "tcgen05.fence::after_thread_sync;".into(),
        format!("ld.shared.u32 %r_tmem_base, [%r_smem32 + {DQWS_TMEM_SLOT_OFF}];"),
        format!("add.u32 %r_tmem_do0, %r_tmem_base, {do_tmem_off};"),
        format!("add.u32 %r_tmem_s0, %r_tmem_base, {s_tmem_off};"),
        format!("add.u32 %r_tmem_dp0, %r_tmem_base, {dp_tmem_off};"),
    ]);
    if dq_causal_remap {
        body.push("ld.param.u32 %r_seq_kv, [seq_kv];".into());
        surface::emit_causal_tile_outer_remap_banded(&mut body, 1, 1, true, "%r_q", dq_causal_l2_band(spec));
        body.push(format!("mul.lo.u32 %r_q, %r_q, {};", spec.tile_tokens()));
    } else {
        emit_bwd_dq_q_origin(&mut body, spec);
    }
    emit_bwd_tma_params(&mut body);
    if dq_causal_remap {
        surface::emit_query_heads_on(&mut body, spec, "%r_cg_y", "%r_cg_z");
    } else {
        surface::emit_query_heads(&mut body, spec);
    }
    surface::emit_surface_setup(&mut body, spec);
    emit_tile_count(&mut body, spec, threads, DQWS_SLOTS_OFF);

    // 2-WG dispatch: WG0 (`warps 0..3`, `cons_regs`) Compute + Epilogue; WG1 (`warps 4..7`, `prod_regs`): Warp 4 Load, Warp 5 MMA.
    body.extend([
        "setp.lt.u32 %p_role, %r_warp, 4;".into(),
        "@%p_role bra L_DQWS_COMP;".into(),
        format!("setmaxnreg.dec.sync.aligned.u32 {prod_regs};"),
        "setp.eq.u32 %p_role, %r_warp, 4;".into(),
        "@%p_role bra L_DQWS_LOAD;".into(),
        "setp.eq.u32 %p_role, %r_warp, 5;".into(),
        "@%p_role bra L_DQWS_MMA;".into(),
        "ret;".into(),
    ]);

    // ---- Role 1: Warp 4 (TMA Load Q/dO -> wait do_ready -> stream 3K + 2V ring with optional sparse-bits filter) ----
    body.extend([
        "L_DQWS_LOAD:".into(),
        "setp.eq.u32 %p_done, %r_tiles, 0;".into(),
        "@%p_done bra L_DQWS_ROLE_EXIT;".into(),
    ]);
    let held_tx = 2 * 128 * head_cols * 2;
    emit_elected_tma_issue(&mut body, "%p_loads", "L_DQWS_HELD_DONE", true, |body| {
        body.extend([
            format!("add.u32 %r_bar, %r_smem32, {DQWS_HELD_BAR};"),
            format!("add.u32 %r_q_addr, %r_smem32, {};", lay.q_off),
            format!("add.u32 %r_do_addr, %r_smem32, {};", lay.overlay_off),
        ]);
        emit_tma_expect_tx(body, "%r_bar", held_tx, false);
        emit_tma_desc(body, "%rd_tmap_q", "tmap_q");
        emit_bwd_tma_load(body, spec, true, MmaDType::Bf16, head_cols, 128, "%r_q_addr", "%rd_tmap_q", ("%r_q", "%r_bid_bh", "%r_q_head"), "%r_bar");
        emit_tma_desc(body, "%rd_tmap_do", "tmap_do");
        emit_bwd_tma_load(body, spec, true, MmaDType::Bf16, head_cols, 128, "%r_do_addr", "%rd_tmap_do", ("%r_q", "%r_bid_bh", "%r_q_head"), "%r_bar");
    });
    wait_off(&mut body, DQWS_DO_READY_BAR, "0", "LD_DOR");
    body.extend([
        "mov.u32 %r_kidx, 0;".into(),
        "mov.u32 %r_act_cnt, 0;".into(),
        "mov.u32 %r_k_st, 0;".into(),
        "mov.u32 %r_k_par, 0;".into(),
        "mov.u32 %r_v_st, 0;".into(),
        "mov.u32 %r_v_par, 0;".into(),
        "L_DQWS_LD_LOOP:".into(),
        "setp.ge.u32 %p_done, %r_kidx, %r_tiles;".into(),
        "@%p_done bra L_DQWS_LD_END;".into(),
        "mad.lo.u32 %r_kv_base, %r_kidx, 64, %r_q0;".into(),
    ]);
    if skip_bits {
        emit_dq_ws_check_kv_tile_bits(&mut body, spec, "%r_kv_base");
        body.push("@!%p_bt bra L_DQWS_LD_SKIP;".into());
    }
    let k_refills = spec.most_tiles() > 3;
    let v_refills = spec.most_tiles() > 2;
    let multi_kv = spec.most_tiles() > 1;
    if k_refills {
        body.extend([
            "setp.lt.u32 %p_done, %r_act_cnt, 3;".into(),
            "@%p_done bra L_DQWS_LD_K_GO;".into(),
            "mad.lo.u32 %r_bar, %r_k_st, 8, %r_smem32;".into(),
            format!("add.u32 %r_bar, %r_bar, {DQWS_K_EMPTY_OFF};"),
            "xor.b32 %r_parity, %r_k_par, 1;".into(),
        ]);
        wait_cta(&mut body, "%r_bar", "%r_parity", "LD_KE");
        body.push("L_DQWS_LD_K_GO:".into());
    }
    if skip_bits {
        body.extend([
            "shl.b32 %r_step_a, %r_k_st, 2;".into(),
            "add.u32 %r_step_a, %r_step_a, %r_smem32;".into(),
            format!("@%p_l0 st.shared.u32 [%r_step_a + {DQWS_STAGE_KV_OFF}], %r_kv_base;"),
            "bar.warp.sync 0xffffffff;".into(),
        ]);
    }
    emit_elected_tma_issue(&mut body, "%p_loads", "L_DQWS_LK_DONE", true, |body| {
        body.extend([
            format!("mad.lo.u32 %r_k_addr, %r_k_st, {}, %r_smem32;", lay.k_bytes),
            format!("add.u32 %r_k_addr, %r_k_addr, {};", lay.overlay_off),
            "mad.lo.u32 %r_bar, %r_k_st, 8, %r_smem32;".into(),
            format!("add.u32 %r_bar, %r_bar, {DQWS_K_FULL_OFF};"),
        ]);
        emit_tma_expect_tx(body, "%r_bar", lay.k_bytes, false);
        emit_tma_desc(body, "%rd_tmap_k", "tmap_k");
        emit_bwd_tma_load(body, spec, false, MmaDType::Bf16, head_cols, 64, "%r_k_addr", "%rd_tmap_k", ("%r_kv_base", "%r_bid_kv", "%r_kv_head"), "%r_bar");
    });
    if v_refills {
        body.extend([
            "setp.lt.u32 %p_done, %r_act_cnt, 2;".into(),
            "@%p_done bra L_DQWS_LD_V_GO;".into(),
            "mad.lo.u32 %r_bar, %r_v_st, 8, %r_smem32;".into(),
            format!("add.u32 %r_bar, %r_bar, {DQWS_V_EMPTY_OFF};"),
            "xor.b32 %r_parity, %r_v_par, 1;".into(),
        ]);
        wait_cta(&mut body, "%r_bar", "%r_parity", "LD_VE");
        body.push("L_DQWS_LD_V_GO:".into());
    }
    emit_elected_tma_issue(&mut body, "%p_loads", "L_DQWS_LV_DONE", true, |body| {
        body.extend([
            format!("mad.lo.u32 %r_v_addr, %r_v_st, {}, %r_smem32;", lay.k_bytes),
            format!("add.u32 %r_v_addr, %r_v_addr, {};", lay.v_ring_off),
            "mad.lo.u32 %r_bar, %r_v_st, 8, %r_smem32;".into(),
            format!("add.u32 %r_bar, %r_bar, {DQWS_V_FULL_OFF};"),
        ]);
        emit_tma_expect_tx(body, "%r_bar", lay.k_bytes, false);
        emit_tma_desc(body, "%rd_tmap_v", "tmap_v");
        emit_bwd_tma_load(body, spec, false, MmaDType::Bf16, head_cols, 64, "%r_v_addr", "%rd_tmap_v", ("%r_kv_base", "%r_bid_kv", "%r_kv_head"), "%r_bar");
    });
    body.push("add.u32 %r_act_cnt, %r_act_cnt, 1;".into());
    emit_kf_advance_ring(&mut body, 3, "%r_k_st", "%r_k_par");
    emit_kf_advance_ring(&mut body, 2, "%r_v_st", "%r_v_par");
    if skip_bits {
        body.push("L_DQWS_LD_SKIP:".into());
    }
    body.extend([
        "add.u32 %r_kidx, %r_kidx, 1;".into(),
        "bra L_DQWS_LD_LOOP;".into(),
        "L_DQWS_LD_END:".into(),
    ]);
    if skip_bits {
        if spec.most_tiles() >= 3 {
            body.extend([
                "setp.lt.u32 %p_done, %r_act_cnt, 3;".into(),
                "@%p_done bra L_DQWS_LD_SENT_GO;".into(),
                "mad.lo.u32 %r_bar, %r_k_st, 8, %r_smem32;".into(),
                format!("add.u32 %r_bar, %r_bar, {DQWS_K_EMPTY_OFF};"),
                "xor.b32 %r_parity, %r_k_par, 1;".into(),
            ]);
            wait_cta(&mut body, "%r_bar", "%r_parity", "LD_SE");
            body.push("L_DQWS_LD_SENT_GO:".into());
        }
        body.extend([
            "@!%p_l0 bra L_DQWS_ROLE_EXIT;".into(),
            "shl.b32 %r_step_a, %r_k_st, 2;".into(),
            "add.u32 %r_step_a, %r_step_a, %r_smem32;".into(),
            format!("st.shared.u32 [%r_step_a + {DQWS_STAGE_KV_OFF}], 0xFFFFFFFF;"),
            "mad.lo.u32 %r_bar, %r_k_st, 8, %r_smem32;".into(),
            format!("add.u32 %r_bar, %r_bar, {DQWS_K_FULL_OFF};"),
            "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into(),
        ]);
    }
    body.extend(["L_DQWS_ROLE_EXIT:".into(), "ret;".into()]);

    // ---- Role 2: Warp 5 (Detached 32t MMA Issuer: S_0/dP_0 -> non-stop dQ_t -> S_{t+1} -> dP_{t+1}) ----
    body.extend([
        "L_DQWS_MMA:".into(),
        "bar.warp.sync 0xffffffff;".into(),
        "elect.sync _|%p_done, 0xffffffff;".into(),
        "@!%p_done bra L_DQWS_ROLE_EXIT;".into(),
        "setp.eq.u32 %p_done, %r_tiles, 0;".into(),
        "@%p_done bra L_DQWS_MMA_FIN;".into(),
        "setp.ne.u32 %p_acc_zero, %r_tid, %r_tid;".into(),
        "setp.eq.u32 %p_acc_one, %r_tid, %r_tid;".into(),
        "setp.ne.u32 %p_acc_dq, %r_tid, %r_tid;".into(),
        format!("add.u32 %r_q_addr, %r_smem32, {};", lay.q_off),
    ]);
    wait_off(&mut body, DQWS_DO_READY_BAR, "0", "MMA_DOR");
    body.extend([
        "tcgen05.fence::after_thread_sync;".into(),
        "mov.u32 %r_kidx, 0;".into(),
        "mov.u32 %r_k_st, 0;".into(),
        "mov.u32 %r_k_par, 0;".into(),
        "mov.u32 %r_v_st, 0;".into(),
        "mov.u32 %r_v_par, 0;".into(),
        "mov.u32 %r_par, 0;".into(),
    ]);
    // Prime tile 0 (`S_0` + `dP_0`).
    wait_off(&mut body, DQWS_K_FULL_OFF, "0", "MMA_K0");
    if skip_bits {
        body.extend([
            format!("ld.shared.u32 %r_kv_base, [%r_smem32 + {DQWS_STAGE_KV_OFF}];"),
            format!("st.shared.u32 [%r_smem32 + {DQWS_S_KV_OFF}], %r_kv_base;"),
            format!("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_smem32 + {DQWS_S_FULL_BAR}];"),
            "setp.eq.u32 %p_done, %r_kv_base, 0xFFFFFFFF;".into(),
            "@!%p_done bra L_DQWS_MMA_K0_GO;".into(),
            format!("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_smem32 + {DQWS_S_FULL_BAR}];"),
            format!("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_smem32 + {DQWS_DP_FULL_BAR}];"),
            "bra L_DQWS_MMA_FIN;".into(),
            "L_DQWS_MMA_K0_GO:".into(),
        ]);
    }
    body.push(format!("add.u32 %r_k_addr, %r_smem32, {};", lay.overlay_off));
    emit_s_mma(&mut body, "%r_k_addr");
    wait_off(&mut body, DQWS_V_FULL_OFF, "0", "MMA_V0");
    body.push(format!("add.u32 %r_v_addr, %r_smem32, {};", lay.v_ring_off));
    emit_dp_ts_mma(&mut body, "%r_v_addr", "%r_v_st");
    // Steady-state loop: `dQ_t -> S_{t+1} -> dP_{t+1}` back-to-back in one FIFO stream.
    body.push("L_DQWS_MMA_LOOP:".into());
    wait_off(&mut body, DQWS_DS_FULL_BAR, "%r_par", "MMA_DS");
    body.extend([
        "tcgen05.fence::after_thread_sync;".into(),
        format!("mad.lo.u32 %r_k_addr, %r_k_st, {}, %r_smem32;", lay.k_bytes),
        format!("add.u32 %r_k_addr, %r_k_addr, {};", lay.overlay_off),
    ]);
    emit_dq_ts_mma(&mut body, "%r_k_addr", "%r_k_st");
    body.extend([
        "setp.eq.u32 %p_acc_dq, %r_tid, %r_tid;".into(),
        "xor.b32 %r_par, %r_par, 1;".into(),
        "add.u32 %r_kidx, %r_kidx, 1;".into(),
    ]);
    emit_kf_advance_ring(&mut body, 3, "%r_k_st", "%r_k_par");
    emit_kf_advance_ring(&mut body, 2, "%r_v_st", "%r_v_par");
    if multi_kv {
        if !skip_bits {
            body.extend([
                "setp.ge.u32 %p_done, %r_kidx, %r_tiles;".into(),
                "@%p_done bra L_DQWS_MMA_FIN;".into(),
            ]);
        }
        body.extend([
            "mad.lo.u32 %r_bar, %r_k_st, 8, %r_smem32;".into(),
            format!("add.u32 %r_bar, %r_bar, {DQWS_K_FULL_OFF};"),
        ]);
        wait_cta(&mut body, "%r_bar", "%r_k_par", "MMA_KN");
        if skip_bits {
            body.extend([
                "shl.b32 %r_step_a, %r_k_st, 2;".into(),
                "add.u32 %r_step_a, %r_step_a, %r_smem32;".into(),
                format!("ld.shared.u32 %r_kv_base, [%r_step_a + {DQWS_STAGE_KV_OFF}];"),
                format!("st.shared.u32 [%r_smem32 + {DQWS_S_KV_OFF}], %r_kv_base;"),
                format!("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_smem32 + {DQWS_S_FULL_BAR}];"),
                "setp.eq.u32 %p_done, %r_kv_base, 0xFFFFFFFF;".into(),
                "@!%p_done bra L_DQWS_MMA_KN_GO;".into(),
                format!("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_smem32 + {DQWS_S_FULL_BAR}];"),
                format!("mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_smem32 + {DQWS_DP_FULL_BAR}];"),
                "bra L_DQWS_MMA_FIN;".into(),
                "L_DQWS_MMA_KN_GO:".into(),
            ]);
        }
        body.extend([
            format!("mad.lo.u32 %r_k_addr, %r_k_st, {}, %r_smem32;", lay.k_bytes),
            format!("add.u32 %r_k_addr, %r_k_addr, {};", lay.overlay_off),
        ]);
        emit_s_mma(&mut body, "%r_k_addr");
        body.extend([
            "mad.lo.u32 %r_bar, %r_v_st, 8, %r_smem32;".into(),
            format!("add.u32 %r_bar, %r_bar, {DQWS_V_FULL_OFF};"),
        ]);
        wait_cta(&mut body, "%r_bar", "%r_v_par", "MMA_VN");
        body.extend([
            format!("mad.lo.u32 %r_v_addr, %r_v_st, {}, %r_smem32;", lay.k_bytes),
            format!("add.u32 %r_v_addr, %r_v_addr, {};", lay.v_ring_off),
        ]);
        emit_dp_ts_mma(&mut body, "%r_v_addr", "%r_v_st");
        body.push("bra L_DQWS_MMA_LOOP;".into());
    }
    body.extend([
        "L_DQWS_MMA_FIN:".into(),
        format!("add.u32 %r_bar, %r_smem32, {DQWS_DQ_DONE_BAR};"),
    ]);
    cute::emit_tcgen05_commit(&mut body, 1, None, "%r_bar", None);
    body.push("bra L_DQWS_ROLE_EXIT;".into());

    // ---- Role 0: WG0 (`warps 0..3`, `cons_regs` — copy dO->TMEM once, softmax/dS loop, XOR-swizzled dQ epilogue) ----
    body.extend([
        "L_DQWS_COMP:".into(),
        format!("setmaxnreg.inc.sync.aligned.u32 {cons_regs};"),
        "mov.u32 %r_local_q, %r_tid;".into(),
        "shl.b32 %r_tmem_row, %r_warp, 21;".into(),
        "add.u32 %r_tmem_s_row, %r_tmem_row, %r_tmem_s0;".into(),
        "add.u32 %r_tmem_dp_row, %r_tmem_row, %r_tmem_dp0;".into(),
        "add.u32 %r_tmem_do_row, %r_tmem_row, %r_tmem_do0;".into(),
        "setp.ne.u32 %p_acc_dq, %r_tid, %r_tid;".into(),
        "setp.eq.u32 %p_active_q, %r_tid, %r_tid;".into(),
    ]);
    emit_d_rows_base(&mut body, spec);
    emit_dq_query_row_stats_load(&mut body, spec, "L_DQWS_ROW_LD");
    emit_normalize_lse(&mut body, "%f_lse", "%p_m2");
    emit_gradient_row(&mut body, spec, "0", "%r_q_tok", "DQWS");
    body.extend([
        "ld.param.f32 %f_scale, [scale_log2e];".into(),
        format!("mul.f32 %f_scale_ln, %f_scale, 0f{:08X};", std::f32::consts::LN_2.to_bits()),
    ]);
    if spec.surface.output_only {
        match spec.walk_mask() {
            AttentionMask::Full => body.push("setp.le.u32 %p_m2, %r_seq_kv, 1;".into()),
            AttentionMask::Causal => body.extend([
                "setp.le.u32 %p_m2, %r_seq_kv, 1;".into(),
                "setp.eq.u32 %p_mask, %r_q_tok, 0;".into(),
                "or.pred %p_m2, %p_m2, %p_mask;".into(),
            ]),
            AttentionMask::SlidingWindow { window_size: 1 } => {
                body.push("setp.eq.u32 %p_m2, %r_tid, %r_tid;".into());
            }
            AttentionMask::SlidingWindow { window_size } => body.extend([
                "setp.le.u32 %p_m2, %r_seq_kv, 1;".into(),
                "setp.eq.u32 %p_mask, %r_q_tok, 0;".into(),
                "or.pred %p_m2, %p_m2, %p_mask;".into(),
                format!("add.u32 %r_step_a, %r_seq_kv, {};", window_size - 1),
                "setp.ge.u32 %p_mask, %r_q_tok, %r_step_a;".into(),
                "or.pred %p_m2, %p_m2, %p_mask;".into(),
            ]),
        }
        body.push("selp.f32 %f_scale_ln, 0f00000000, %f_scale_ln, %p_m2;".into());
    }
    body.extend([
        "neg.f32 %f_neg_lse, %f_lse;".into(),
        "mov.b64 %rd_dq_sc2, {%f_scale, %f_scale};".into(),
        "mov.b64 %rd_dq_nlse2, {%f_neg_lse, %f_neg_lse};".into(),
        "neg.f32 %f_go_x, %f_drow;".into(),
        "mov.b64 %rd_dq_nd2, {%f_go_x, %f_go_x};".into(),
        "mov.b64 %rd_dq_scln2, {%f_scale_ln, %f_scale_ln};".into(),
    ]);
    if spec.keeps_tail() {
        body.extend([
            "neg.f32 %f_go_x, %f_lse_tail0;".into(),
            "mov.b64 %rd_dq_nlt2, {%f_go_x, %f_go_x};".into(),
        ]);
    }
    body.extend([
        "setp.eq.u32 %p_done, %r_tiles, 0;".into(),
        "@%p_done bra L_DQWS_EP;".into(),
    ]);
    // Wait held Q+dO TMA -> copy stationary `dO` SMEM -> TMEM `[do_tmem_off .. +D/2)` via `STTM.x32`, then release `dO` SMEM!
    wait_off(&mut body, DQWS_HELD_BAR, "0", "COMP_HELD");
    let r_p32: Vec<String> = (0..32u32).map(|i| format!("%r_p{i}")).collect();
    let r_p32_ref: Vec<&str> = r_p32.iter().map(String::as_str).collect();
    body.extend([
        "mad.lo.u32 %r_do_addr, %r_local_q, 128, %r_smem32;".into(),
        format!("add.u32 %r_do_addr, %r_do_addr, {};", lay.overlay_off),
        "and.b32 %r_swz, %r_local_q, 7;".into(),
        "shl.b32 %r_swz, %r_swz, 4;".into(),
    ]);
    for atom in 0..(head_cols / 64) {
        if atom > 0 {
            cute::emit_tcgen05_wait_st(&mut body);
        }
        tc::emit_b128_smem_v4_row_io(&mut body, "%r_do_addr", "%r_swz", "%r_step_a", "%r_p_off", atom * 16_384, "%r_p", 0, "b32", true);
        body.push(format!("add.u32 %r_tmem_col, %r_tmem_do_row, {};", atom * 32));
        cute::emit_tcgen05_st(&mut body, cute::Tcgen05LdShape::S32x32b, "%r_tmem_col", &r_p32_ref);
    }
    cute::emit_tcgen05_wait_st(&mut body);
    body.extend([
        "tcgen05.fence::before_thread_sync;".into(),
        "fence.proxy.async.shared::cta;".into(),
        "bar.warp.sync 0xffffffff;".into(),
        format!("@%p_l0 mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_smem32 + {DQWS_DO_READY_BAR}];"),
        "mov.u32 %r_kidx, 0;".into(),
        "mov.u32 %r_par, 0;".into(),
        "L_DQWS_COMP_LOOP:".into(),
    ]);
    if !skip_bits {
        body.extend([
            "setp.ge.u32 %p_done, %r_kidx, %r_tiles;".into(),
            "@%p_done bra L_DQWS_EP;".into(),
        ]);
    }
    wait_off(&mut body, DQWS_S_FULL_BAR, "%r_par", "COMP_S");
    wait_off(&mut body, DQWS_DP_FULL_BAR, "%r_par", "COMP_DP");
    body.push("tcgen05.fence::after_thread_sync;".into());
    if skip_bits {
        body.extend([
            format!("ld.shared.u32 %r_kv_base, [%r_smem32 + {DQWS_S_KV_OFF}];"),
            "setp.eq.u32 %p_done, %r_kv_base, 0xFFFFFFFF;".into(),
            "@%p_done bra L_DQWS_EP;".into(),
        ]);
    } else {
        body.push("mad.lo.u32 %r_kv_base, %r_kidx, 64, %r_q0;".into());
    }
    surface::emit_span_bits(&mut body, spec, "0", "%r_kv_base", None);
    emit_build_tile_vis_mask(&mut body, spec, BwdSkipSmem::of(spec, DQWS_SLOTS_OFF, 128), "DQWS");
    if dq_unmasked {
        emit_bwd_warp_all_vis(&mut body);
    }
    // 2× `LDTM.x32` + dual-FP32 `f32x2` softmax & `dS` + `STTM.x32` packed BF16 `dS` into `[s_tmem_off .. +32)`.
    for half in 0..2u32 {
        let col_base = half * 32;
        emit_tmem_ld_issue_at(&mut body, "%r_tmem_s_row", col_base, 32, ("%f_s", 0));
        emit_tmem_ld_issue_at(&mut body, "%r_tmem_dp_row", col_base, 32, ("%f_dp", 0));
        cute::emit_tcgen05_wait_ld(&mut body);
        for g8 in 0..4u32 {
            let r0 = g8 * 8;
            let c8 = col_base + g8 * 8;
            for p in 0..4u32 {
                let c = r0 + p * 2;
                body.extend([
                    format!("mov.b64 %rd_v{p}, {{%f_s{c}, %f_s{}}};", c + 1),
                    format!("fma.rn.f32x2 %rd_v{p}, %rd_v{p}, %rd_dq_sc2, %rd_dq_nlse2;"),
                ]);
            }
            if spec.keeps_tail() {
                for p in 0..4u32 {
                    body.push(format!("add.rn.f32x2 %rd_v{p}, %rd_v{p}, %rd_dq_nlt2;"));
                }
            }
            for p in 0..4u32 {
                let c = r0 + p * 2;
                body.push(format!("mov.b64 {{%f_s{c}, %f_s{}}}, %rd_v{p};", c + 1));
            }
            for i in 0..8u32 {
                body.push(format!("{ex2} %f_s{}, %f_s{};", r0 + i, r0 + i));
            }
            for p in 0..4u32 {
                let c = r0 + p * 2;
                body.extend([
                    format!("mov.b64 %rd_v{p}, {{%f_dp{c}, %f_dp{}}};", c + 1),
                    format!("add.rn.f32x2 %rd_v{p}, %rd_v{p}, %rd_dq_nd2;"),
                ]);
            }
            if dq_unmasked {
                body.push(format!("@%p_vm bra L_DQWS_NM_{half}_{g8};"));
            }
            for i in 0..8u32 {
                let col = c8 + i;
                let s = format!("%f_s{}", r0 + i);
                if !fast_vis {
                    body.push(format!("add.u32 %r_kv_tok, %r_kv_base, {col};"));
                }
                let stands = emit_bwd_col_vis(&mut body, spec, col, &s);
                body.push(format!("selp.f32 {s}, {s}, 0f00000000, {stands};"));
            }
            if dq_unmasked {
                body.push(format!("L_DQWS_NM_{half}_{g8}:"));
            }
            for p in 0..4u32 {
                let c0 = r0 + p * 2;
                let c1 = c0 + 1;
                body.extend([
                    format!("mov.b64 %rd_dq_t, {{%f_s{c0}, %f_s{c1}}};"),
                    format!("mul.rn.f32x2 %rd_v{p}, %rd_dq_t, %rd_v{p};"),
                    format!("mul.rn.f32x2 %rd_v{p}, %rd_v{p}, %rd_dq_scln2;"),
                    format!("setp.eq.f32 %p_m2, %f_s{c0}, 0f00000000;"),
                    format!("setp.eq.f32 %p_mask, %f_s{c1}, 0f00000000;"),
                    format!("mov.b64 {{%f_s{c0}, %f_s{c1}}}, %rd_v{p};"),
                    format!("selp.f32 %f_s{c0}, 0f00000000, %f_s{c0}, %p_m2;"),
                    format!("selp.f32 %f_s{c1}, 0f00000000, %f_s{c1}, %p_mask;"),
                    format!("cvt.rn.bf16x2.f32 %r_p{}, %f_s{c1}, %f_s{c0};", half * 16 + g8 * 4 + p),
                ]);
            }
        }
    }
    cute::emit_tcgen05_st(&mut body, cute::Tcgen05LdShape::S32x32b, "%r_tmem_s_row", &r_p32_ref);
    cute::emit_tcgen05_wait_st(&mut body);
    body.extend([
        "tcgen05.fence::before_thread_sync;".into(),
        "bar.warp.sync 0xffffffff;".into(),
        format!("@%p_l0 mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_smem32 + {DQWS_DS_FULL_BAR}];"),
        "setp.eq.u32 %p_acc_dq, %r_tid, %r_tid;".into(),
        "xor.b32 %r_par, %r_par, 1;".into(),
        "add.u32 %r_kidx, %r_kidx, 1;".into(),
        "bra L_DQWS_COMP_LOOP;".into(),
    ]);

    // Epilogue: wait `dq_done_bar`, drain `dQ` [0..D) into XOR-swizzled overlay SMEM, free TMEM, warp-coalesced RoPE+write.
    body.push("L_DQWS_EP:".into());
    wait_off(&mut body, DQWS_DQ_DONE_BAR, "0", "COMP_DONE");
    let pitch = 4 * head_cols;
    body.extend([
        "tcgen05.fence::after_thread_sync;".into(),
        "fence.proxy.async.shared::cta;".into(),
        "add.u32 %r_tmem_dq_row, %r_tmem_row, %r_tmem_base;".into(),
        format!("add.u32 %r_go_stage, %r_smem32, {};", lay.overlay_off),
        format!("mad.lo.u32 %r_go_row0, %r_local_q, {pitch}, %r_go_stage;"),
        "and.b32 %r_swz, %r_local_q, 7;".into(),
        "shl.b32 %r_swz, %r_swz, 4;".into(),
    ]);
    let drained = emit_tmem_double_buf_drain(
        &mut body, "%r_tmem_dq_row", (0, head_cols, 32),
        [("%f_s", 0), ("%f_dp", 0)], Some("%p_acc_dq"), "DQWS_EP",
        |body, col_base, step, (bank, off), _| {
            for c in (0..step).step_by(4) {
                let byte_off = 4 * (col_base + c);
                body.extend([
                    format!("xor.b32 %r_go_t, %r_swz, {byte_off};"),
                    "add.u32 %r_go_t, %r_go_row0, %r_go_t;".into(),
                    format!("st.shared.v4.f32 [%r_go_t], {};", lanes_of_four(bank, off + c)),
                ]);
            }
        },
        |body, _| {
            body.extend((0..4).map(|c| format!("mov.f32 %f_s{c}, 0f00000000;")));
            for col in (0..head_cols).step_by(4) {
                let byte_off = 4 * col;
                body.extend([
                    format!("xor.b32 %r_go_t, %r_swz, {byte_off};"),
                    "add.u32 %r_go_t, %r_go_row0, %r_go_t;".into(),
                    "st.shared.v4.f32 [%r_go_t], {%f_s0, %f_s1, %f_s2, %f_s3};".into(),
                ]);
            }
        },
    );
    let drained = drained.unwrap_or(body.len());
    let free = vec![
        "tcgen05.fence::before_thread_sync;".into(),
        "barrier.sync 1, 128;".into(),
        "@!%p_alloc bra L_DQWS_FREED;".into(),
        "tcgen05.fence::after_thread_sync;".into(),
        format!("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r_tmem_base, {tmem_columns};"),
        "L_DQWS_FREED:".into(),
    ];
    body.splice(drained..drained, free);
    emit_dq_base(&mut body, spec);
    emit_staged_grads_bar(
        &mut body, spec, Side::Query,
        ("%rd_dq_base", "%r_q", "%r_bid_bh", "%r_q_head"),
        spec.block_q, 128, "barrier.sync 1, 128;", true,
    );
    attn::emit_pdl_exit(&mut body, spec.uses_pdl, Some("barrier.sync 1, 128;"));

    let mut reg_decls = surface::surface_registers(spec, &["0"]);
    reg_decls.extend(tma_atom_loop_registers());
    reg_decls.extend(staged_grad_registers());
    reg_decls.extend(surface::causal_grid_remap_registers(dq_causal_remap));
    reg_decls.extend([
        PtxRegDecl::named(PtxType::Pred, &[
            "%p_l0", "%p_w0", "%p_alloc", "%p_role", "%p_done", "%p_loads", "%p_active_q",
            "%p_acc_zero", "%p_acc_one", "%p_acc_dq", "%p_in_q", "%p_load_q", "%p_mask", "%p_m2",
            "%p_vm", "%p_wrap", "%p_bt", "%p_bt_qok", "%p_bt_ld", "%p_kv_uni_doc",
        ]),
        PtxRegDecl::bank(PtxType::B32, "%r_p", 32),
        PtxRegDecl::named(PtxType::B32, &["%r_tmem_base", "%r_tmem_do0", "%r_tmem_s0", "%r_tmem_dp0", "%r_mma_a", "%r_idesc"]),
        PtxRegDecl::named(PtxType::U32, &[
            "%r_tid", "%r_warp", "%r_lane", "%r_local_q", "%r_smem32", "%r_seq_q", "%r_seq_kv",
            "%r_bid_kv", "%r_bid_bh", "%r_kv_base", "%r_kv_tok", "%r_q", "%r_q0", "%r_q_end",
            "%r_q_lim", "%r_q_tiles", "%r_q_tok", "%r_tiles", "%r_kidx", "%r_act_cnt",
            "%r_k_st", "%r_k_par", "%r_v_st", "%r_v_par", "%r_par", "%r_parity", "%r_bar",
            "%r_q_addr", "%r_do_addr", "%r_k_addr", "%r_v_addr", "%r_tmem_row", "%r_tmem_dq_row",
            "%r_tmem_s_row", "%r_tmem_dp_row", "%r_tmem_do_row", "%r_tmem_col", "%r_step_a",
            "%r_step_b", "%r_p_off", "%r_swz", "%r_bt_any", "%r_bt_w0", "%r_bt_q", "%r_bt_t",
            "%r_bt_v", "%r_bt_bal", "%r_kv", "%r_kv_end", "%r_q_last", "%r_q_row_base",
            "%r_vm0", "%r_vm1", "%r_vm_lo", "%r_vm_hi", "%r_vm_t", "%r_win_hi", "%r_kv_uni_doc",
        ]),
        PtxRegDecl::named(PtxType::B64, &["%rd_desc_a", "%rd_desc_b", "%rd_dq_sc2", "%rd_dq_nlse2", "%rd_dq_nlt2", "%rd_dq_nd2", "%rd_dq_scln2", "%rd_dq_t"]),
        PtxRegDecl::bank(PtxType::B64, "%rd_v", 4),
        PtxRegDecl::named(PtxType::U64, &[
            "%rd_smem", "%rd_tmap_q", "%rd_tmap_k", "%rd_tmap_v", "%rd_tmap_do",
            "%rd_lse_base", "%rd_drow_base", "%rd_dq_base", "%rd_tmp", "%rd_off", "%rd_ptr",
            "%rd_bt_ptr", "%rd_bt_tmp", "%rd_bt_wstride", "%rd_vm",
        ]),
        PtxRegDecl::bank(PtxType::F32, "%f_s", 32),
        PtxRegDecl::bank(PtxType::F32, "%f_dp", 32),
        bwd_blackwell_f32_regs(),
    ]);
    blackwell_dq_ptx_kernel(spec, threads, reg_decls, body)
}


pub(crate) fn lower_blackwell_general_dq_kernel(spec: &AttentionCodegenSpec, tmem_columns: u32, threads: u32) -> PtxKernel {
    let head_cols = spec.head_cols();
    let value_cols = spec.value_cols();
    let ((ring_a, ring_b), (held_a, held_b)) = ring_slots(spec);
    let p_swizzle = effective_local_swizzle(spec.dtype, spec.block_kv, spec.swizzle);
    let d_swizzle = effective_local_swizzle(spec.dtype, head_cols, spec.swizzle);
    let halves = spec.surface.split_grads;
    let rows = surface::bias_sums_rows(spec);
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
    let (s_tmem_off, ds_tmem_off, dq_tmem_off) = match spec.single_visit() {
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
    let stage_bars: Vec<u32> = if dq_asym {
        vec![q_bars_off, q_bars_off + 8, v_bar_off]
    } else {
        (0..spec.stages).map(|st| q_bars_off + st * 8).collect()
    };
    for bar in stage_bars {
        body.push(format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {bar}], 1;"));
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
    let dq_causal_remap = spec.walk_mask() == AttentionMask::Causal && spec.surface.spans.is_none();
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
    emit_dq_query_row_stats_load(&mut body, spec, "L_DQ_ROW_LOADED");
    emit_gradient_row(&mut body, spec, "0", "%r_q_tok", "DQ");
    surface::emit_row_terms(&mut body, spec, "0");
    if rows {
        body.push("mov.f32 %f_grow0, 0f00000000;".into());
    }
    let held_do_off = held_off + held_a;
    emit_held_query_tiles(&mut body, spec, Some((held_off, held_do_off)), &format!("%r_smem32 + {held_bar}"));
    emit_normalize_lse(&mut body, "%f_lse", "%p_m2");
    if halves {
        body.extend([
            "L_DQ_HELD_HALVES:".into(),
            format!("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_done, [%r_smem32 + {held_bar}], 0;"),
            "@!%p_done bra L_DQ_HELD_HALVES;".into(),
            format!("add.u32 %r_do_addr, %r_smem32, {held_do_off};"),
            "mov.u32 %r_dhi_addr, %r_do_addr;".into(),
            format!("add.u32 {LO_HALF}, %r_do_addr, {half_tile};"),
        ]);
        emit_halves_tiles(&mut body, spec, ("%r_do_addr", "%r_dhi_addr", LO_HALF), threads, "DQH", (false, true));
    }
    let dq_dp_family = |b_off: u32| DpFamily::Tcgen05 {
        bar_off: dp_bar,
        a_off: held_do_off,
        a_lo_off: if halves { held_do_off + half_tile } else { 0 },
        b_off,
        dst_off: dp_tmem_off,
    };
    let skip = bwd_skips_bits(spec);
    let active = skip.then_some(skip_smem.active_q_off);
    let stride = ring_a + ring_b;
    let v_off = q_off + 2 * ring_a;
    let k_stages = if dq_asym { 2 } else { spec.stages };
    let k_stride = if dq_asym { ring_a } else { stride };
    emit_tile_count(&mut body, spec, threads, slots_off);
    body.extend([
        "mov.u32 %r_iter_phase, 0;".into(),
        "mov.u32 %r_load_stage, 0;".into(),
        "mov.u32 %r_stage, 0;".into(),
        "mov.u32 %r_par, 0;".into(),
        "mov.u32 %r_v_par, 0;".into(),
        "mov.u32 %r_dq_par, 0;".into(),
        "@!%p_mma bra L_DQ_HELD;".into(),
        "L_DQ_HELD_WAIT:".into(),
        format!("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_done, [%r_smem32 + {held_bar}], 0;"),
        "@!%p_done bra L_DQ_HELD_WAIT;".into(),
        "L_DQ_HELD:".into(),
    ]);
    let load_stage = |body: &mut Vec<String>, done: &str| {
        emit_elected_tma_issue(body, "%p_loads", done, false, |body| {
            body.extend([
                "setp.lt.u32 %p_loads, %r_load_tile, %r_tiles;".into(),
                format!("@!%p_loads bra {done};"),
                format!("mad.lo.u32 %r_load_slot, %r_load_stage, {k_stride}, %r_smem32;"),
                format!("add.u32 %r_load_slot, %r_load_slot, {q_off};"),
                "mad.lo.u32 %r_load_bar, %r_load_stage, 8, %r_smem32;".into(),
                format!("add.u32 %r_load_bar, %r_load_bar, {q_bars_off};"),
            ]);
            if dq_asym {
                emit_single_tile_tma(body, spec, "%r_load_tile", "%r_load_slot", "%r_load_bar", active, SingleTile::K);
            } else {
                body.push(format!("add.u32 %r_load_do, %r_load_slot, {ring_a};"));
                emit_tile_tma(body, spec, "%r_load_tile", ["%r_load_slot", "%r_load_do"], "%r_load_bar", active, None);
            }
            body.extend([
                "add.u32 %r_load_tile, %r_load_tile, 1;".into(),
                "add.u32 %r_load_stage, %r_load_stage, 1;".into(),
                format!("setp.eq.u32 %p_loads, %r_load_stage, {k_stages};"),
                "@%p_loads mov.u32 %r_load_stage, 0;".into(),
            ]);
        });
    };
    let load_v_asym = |body: &mut Vec<String>, tile_reg: &str, tag: &str| {
        emit_elected_tma_issue(body, "%p_loads", &format!("L_DQ_LV_{tag}"), false, |body| {
            body.extend([
                format!("add.u32 %r_v_addr, %r_smem32, {v_off};"),
                format!("add.u32 %r_load_bar, %r_smem32, {v_bar_off};"),
            ]);
            emit_single_tile_tma(body, spec, tile_reg, "%r_v_addr", "%r_load_bar", active, SingleTile::V);
        });
    };
    let score_tile = |body: &mut Vec<String>, tag: &str| {
        body.extend([
            "setp.lt.u32 %p_dq_next, %r_kidx, %r_tiles;".into(),
            "and.pred %p_dq_next, %p_dq_next, %p_mma;".into(),
            format!("@!%p_dq_next bra L_DQ_SCORED_{tag};"),
            format!("mad.lo.u32 %r_k_addr, %r_stage, {k_stride}, %r_smem32;"),
            format!("add.u32 %r_k_addr, %r_k_addr, {q_off};"),
            "mad.lo.u32 %r_dq_nbar, %r_stage, 8, %r_smem32;".into(),
            format!("add.u32 %r_dq_nbar, %r_dq_nbar, {q_bars_off};"),
            format!("L_DQ_LANDS_{tag}:"),
            "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_done, [%r_dq_nbar], %r_par;".into(),
            format!("@!%p_done bra L_DQ_LANDS_{tag};"),
        ]);
        emit_tcgen05_gemm_issue(
            body, spec.dtype, spec.block_q, spec.block_kv, head_cols,
            false, false, d_swizzle, d_swizzle,
            &[(("%r_smem32", held_off), ("%r_k_addr", 0))], ("%r_tmem_base", s_tmem_off), "%p_acc_zero", s_bar,
        );
        if dq_asym {
            body.extend([
                format!("L_DQ_WV_{tag}:"),
                format!("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_done, [%r_smem32 + {v_bar_off}], %r_v_par;"),
                format!("@!%p_done bra L_DQ_WV_{tag};"),
                "xor.b32 %r_v_par, %r_v_par, 1;".into(),
            ]);
            emit_dp_product(body, spec, dq_dp_family(v_off), ("%r_smem32", "%r_smem32"), "%r_tmem_base", (0, spec.block_kv));
        } else {
            body.push(format!("add.u32 %r_v_addr, %r_k_addr, {ring_a};"));
            emit_dp_product(body, spec, dq_dp_family(0), ("%r_smem32", "%r_v_addr"), "%r_tmem_base", (0, spec.block_kv));
        }
        body.push(format!("L_DQ_SCORED_{tag}:"));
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
    let emit_dq_ds_16 = |body: &mut Vec<String>, col_base: u32, reg_off: u32, accumulate_rows: bool| {
        for c in 0..16u32 {
            let col = col_base + c;
            let (sv, dp) = (format!("%f_s{}", reg_off + c), format!("%f_dp{}", reg_off + c));
            if needs_kv_tok {
                body.push(format!("add.u32 %r_kv_tok, %r_kv_base, {col};"));
            }
            emit_blackwell_bwd_score_to_prob(body, spec, col, &sv, "%f_p0", fast_logit, true, ex2);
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
            body.extend([format!("mul.f32 {dp}, {dp}, %f_scale_ln;"), format!("selp.f32 {sv}, {dp}, 0f00000000, %p_mask;")]);
        }
    };

    if skip {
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
    for st in 0..k_stages {
        load_stage(&mut body, &format!("L_DQ_PF_{st}"));
    }
    if dq_asym {
        body.extend([
            "setp.ge.u32 %p_q_end, %r_kidx, %r_tiles;".into(),
            "@%p_q_end bra L_DQ_DRAINED;".into(),
        ]);
        load_v_asym(&mut body, "%r_kidx", "P0");
    }
    score_tile(&mut body, "FIRST");
    body.extend([
        "L_DQ_LOOP:".into(),
        "setp.ge.u32 %p_q_end, %r_kidx, %r_tiles;".into(),
        "@%p_q_end bra L_DQ_DRAIN;".into(),
    ]);
    if dq_asym {
        emit_mbarrier_wait_phase(&mut body, dp_bar, "%r_iter_phase", false, "DQ_DP");
        body.extend([
            "add.u32 %r_next_kidx, %r_kidx, 1;".into(),
            "setp.lt.u32 %p_has_next, %r_next_kidx, %r_tiles;".into(),
            "@!%p_has_next bra L_DQ_NOV;".into(),
        ]);
        load_v_asym(&mut body, "%r_next_kidx", "NX");
        body.push("L_DQ_NOV:".into());
    }
    if spec.most_tiles() > 1 {
        body.extend(["setp.eq.u32 %p_q_end, %r_kidx, 0;".into(), "@%p_q_end bra L_DQ_FIRST;".into()]);
        let dq_p = if dq_asym { "%r_dq_par" } else { "%r_iter_phase" };
        emit_mbarrier_wait_phase(&mut body, dq_bar, dq_p, true, "DQ_PREV");
        body.push("tcgen05.fence::after_thread_sync;".into());
        if spec.most_tiles() > k_stages {
            load_stage(&mut body, "L_DQ_REFILL");
        }
        body.push("L_DQ_FIRST:".into());
    }
    body.extend([
        format!("mad.lo.u32 %r_k_addr, %r_stage, {k_stride}, %r_smem32;"),
        format!("add.u32 %r_k_addr, %r_k_addr, {q_off};"),
    ]);
    emit_tile_origin(&mut body, spec, "%r_kidx", ("%r_kv_base", "%r_load_bh", "%r_load_head"), active);
    surface::emit_span_bits(&mut body, spec, "0", "%r_kv_base", None);
    emit_cache_tile_key_ids(&mut body, spec, skip_smem, "DQ");
    emit_build_tile_vis_mask(&mut body, spec, skip_smem, "DQ");
    emit_mbarrier_wait_phase(&mut body, s_bar, "%r_iter_phase", false, "DQ_S");
    if !dq_asym {
        emit_mbarrier_wait_phase(&mut body, dp_bar, "%r_iter_phase", false, "DQ_DP");
    }
    body.push("tcgen05.fence::after_thread_sync;".into());
    if fast_logit {
        body.push("neg.f32 %f_neg_lse, %f_lse;".into());
    }
    if f16_ds {
        body.push("mov.f32 %f_ds_max, 0f00000000;".into());
        emit_dq_tmem_ld(&mut body, 0, 0);
        for chunk in 0..x16_chunks {
            let cur_off = (chunk % 2) * 16;
            cute::emit_tcgen05_wait_ld(&mut body);
            if chunk + 1 < x16_chunks {
                emit_dq_tmem_ld(&mut body, (chunk + 1) * 16, ((chunk + 1) % 2) * 16);
            }
            emit_dq_ds_16(&mut body, chunk * 16, cur_off, false);
            for c in 0..16u32 {
                body.extend([format!("abs.f32 %f_ds_tmp, %f_s{};", cur_off + c), "max.f32 %f_ds_max, %f_ds_max, %f_ds_tmp;".into()]);
            }
        }
        body.extend(["selp.f32 %f_ds_max, %f_ds_max, 0f00000000, %p_load_q;".into(), format!("add.u32 %r_ds_w, %r_smem32, {slots_off};")]);
        emit_f16_ds_reduce_and_grow(&mut body, "%r_warp", threads / 32, "%r_ds_w", |b, _| b.push("bar.sync 0;".into()), "BWDQ", |b| {
            b.extend(["add.u32 %r_tmem_dq_row, %r_tmem_row, %r_tmem_base;".into(), format!("add.u32 %r_tmem_dq_row, %r_tmem_dq_row, {dq_tmem_off};")]);
            emit_tmem_rescale_f16_ds(b, "%r_tmem_dq_row", head_cols, "%p_acc_dq", "BWDQ");
        });
    }
    if !ds_tmem {
        body.push(format!("add.u32 %r_ds_addr, %r_smem32, {ds_off};"));
    }
    emit_dq_tmem_ld(&mut body, 0, 0);
    for chunk in 0..x16_chunks {
        let col_base = chunk * 16;
        let cur_off = (chunk % 2) * 16;
        cute::emit_tcgen05_wait_ld(&mut body);
        if chunk + 1 < x16_chunks {
            emit_dq_tmem_ld(&mut body, (chunk + 1) * 16, ((chunk + 1) % 2) * 16);
        }
        emit_dq_ds_16(&mut body, col_base, cur_off, true);
        if f16_ds {
            emit_f16_ds_scale_slice(&mut body, "%f_s", cur_off, 16, "%f_ds_inv", &format!("BWDQ_{chunk}"));
        }
        if ds_tmem {
            if chunk > 0 {
                cute::emit_tcgen05_wait_st(&mut body);
            }
            match spec.dtype {
                MmaDType::Bf16 | MmaDType::F16 => {
                    let op = if spec.dtype == MmaDType::F16 { "cvt.rn.f16x2.f32" } else { "cvt.rn.bf16x2.f32" };
                    for i in 0..8u32 {
                        body.push(format!("{op} %r_p{i}, %f_s{}, %f_s{};", cur_off + 2 * i + 1, cur_off + 2 * i));
                    }
                    emit_tmem_st_at(&mut body, "%r_tmem_s_row", (ds_tmem_off - s_tmem_off) + chunk * 8, 8, "%r_p");
                }
                MmaDType::F8E4M3 | MmaDType::F8E5M2 => {
                    let op = if spec.dtype == MmaDType::F8E4M3 { "cvt.rn.satfinite.e4m3x2.f32" } else { "cvt.rn.satfinite.e5m2x2.f32" };
                    for i in 0..8u32 {
                        body.push(format!("{op} %h_p{i}, %f_s{}, %f_s{};", cur_off + 2 * i + 1, cur_off + 2 * i));
                    }
                    for k in 0..4u32 {
                        body.push(format!("mov.b32 %r_p{k}, {{%h_p{}, %h_p{}}};", 2 * k, 2 * k + 1));
                    }
                    emit_tmem_st_at(&mut body, "%r_tmem_s_row", (ds_tmem_off - s_tmem_off) + chunk * 4, 4, "%r_p");
                }
                MmaDType::Tf32 | MmaDType::NvFp4 | MmaDType::MxFp4 => unreachable!("rejected in to_isa_request"),
            }
        } else {
            for half in 0..2u32 {
                emit_store_8_elems_swizzled_at(
                    &mut body, spec.dtype, (true, p_swizzle), spec.block_q, spec.block_kv,
                    "%r_ds_addr", "%r_local_q", col_base + half * 8, "%f_s", cur_off + half * 8, Some("%p_active_q"),
                );
            }
        }
    }
    if ds_tmem {
        cute::emit_tcgen05_wait_st(&mut body);
    }
    body.extend([
        "fence.proxy.async.shared::cta;".into(),
        "tcgen05.fence::before_thread_sync;".into(),
        "bar.sync 0;".into(),
        "tcgen05.fence::after_thread_sync;".into(),
    ]);
    if ds_tmem {
        emit_tcgen05_tmem_a_gemm_issue(
            &mut body, spec.dtype, spec.block_q, head_cols, spec.block_kv, d_swizzle,
            ("%r_tmem_base", ds_tmem_off), ("%r_k_addr", 0), ("%r_tmem_base", dq_tmem_off), "%p_acc_dq", dq_bar,
        );
    } else {
        emit_tcgen05_dq_smem_issue(
            &mut body, spec, (p_swizzle, d_swizzle),
            (("%r_smem32", ds_off), ("%r_k_addr", 0)), ("%r_tmem_base", dq_tmem_off), "%p_acc_dq", dq_bar,
        );
    }
    body.extend([
        "setp.eq.u32 %p_acc_dq, %r_tid, %r_tid;".into(),
        "add.u32 %r_stage, %r_stage, 1;".into(),
        format!("setp.eq.u32 %p_wrap, %r_stage, {k_stages};"),
        "@%p_wrap mov.u32 %r_stage, 0;".into(),
        "@%p_wrap xor.b32 %r_par, %r_par, 1;".into(),
        "add.u32 %r_kidx, %r_kidx, 1;".into(),
    ]);
    if dq_asym {
        body.push("xor.b32 %r_iter_phase, %r_iter_phase, 1;".into());
    }
    if spec.most_tiles() > 1 {
        score_tile(&mut body, "NEXT");
    }
    body.extend([
        "bra L_DQ_LOOP;".into(),
        "L_DQ_DRAIN:".into(),
        "setp.eq.u32 %p_q_end, %r_kidx, 0;".into(),
        "@%p_q_end bra L_DQ_DRAINED;".into(),
    ]);
    let dq_last_p = if dq_asym { "%r_dq_par" } else { "%r_iter_phase" };
    emit_mbarrier_wait_phase(&mut body, dq_bar, dq_last_p, true, "DQ_LAST");
    body.extend(["tcgen05.fence::after_thread_sync;".into(), "L_DQ_DRAINED:".into()]);
    if skip {
        body.extend([
            "bar.sync 0;".into(),
            "L_DQ_CHUNK_NEXT:".into(),
            format!("add.u32 %r_qchunk, %r_qchunk, {BWD_Q_CHUNK};"),
            "bra L_DQ_CHUNK;".into(),
        ]);
    }
    body.extend([
        "L_DQ_WALKED:".into(),
        "L_DQ_HELD_LAST:".into(),
        format!("mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 %p_done, [%r_smem32 + {held_bar}], 0;"),
        "@!%p_done bra L_DQ_HELD_LAST;".into(),
    ]);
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
        &mut body, "%r_tmem_dq_row", (0, head_cols, 32),
        [("%f_s", 0), ("%f_dp", 0)], Some("%p_acc_dq"), "DQ_EP",
        |body, col_base, step, (bank, off), chunk| {
            if f16_ds {
                emit_f16_ds_scale_slice(body, bank, off, step, "%f_ds_scale", &format!("BWDQ_OUT_{chunk}"));
            }
            for c in (0..step).step_by(4) {
                body.push(format!("@%p_active_q st.shared.v4.f32 [%r_go_row0 + {}], {};", 4 * (col_base + c), lanes_of_four(bank, off + c)));
            }
        },
        |body, done_lbl| {
            body.push(format!("@!%p_active_q bra {done_lbl};"));
            body.extend((0..4).map(|c| format!("mov.f32 %f_s{c}, 0f00000000;")));
            for col in (0..head_cols).step_by(4) {
                body.push(format!("st.shared.v4.f32 [%r_go_row0 + {}], {{%f_s0, %f_s1, %f_s2, %f_s3}};", 4 * col));
            }
        },
    );
    let drained = drained.unwrap_or(body.len());
    insert_tmem_free(&mut body, drained, ("%r_tmem_base", tmem_columns), 1, "%p_alloc");
    emit_dq_base(&mut body, spec);
    emit_staged_grads_bar(
        &mut body, spec, Side::Query,
        ("%rd_dq_base", "%r_q", "%r_bid_bh", "%r_q_head"),
        spec.block_q, threads, "bar.sync 0;", false,
    );
    attn::emit_pdl_exit(&mut body, spec.uses_pdl, Some("bar.sync 0;"));

    blackwell_dq_ptx_kernel(
        spec,
        threads,
        with_query_ring([surface::surface_registers(spec, &["0"]), halves_registers(spec, threads), key_walk_registers(spec), f16_ds_registers(spec), vec![
            PtxRegDecl::named(PtxType::Pred, &[
                "%p_w0", "%p_alloc", "%p_done", "%p_active_q", "%p_acc_zero", "%p_acc_one", "%p_acc_dq",
                "%p_mma", "%p_mma_acc", "%p_mma_k", "%p_in_q", "%p_load_q", "%p_mask", "%p_m2",
                "%p_dq_next", "%p_q_end", "%p_has_next", "%p_kv_uni_doc", "%p_vm",
            ]),
            PtxRegDecl::named(PtxType::U32, &[
                "%r_dq_nbar", "%r_v_par", "%r_dq_par", "%r_next_kidx", "%r_kv_uni_doc",
                "%r_vm0", "%r_vm1", "%r_vm_lo", "%r_vm_hi", "%r_vm_t",
            ]),
            PtxRegDecl::bank(PtxType::B32, "%r_p", 8),
            PtxRegDecl::named(PtxType::B32, &["%r_tmem_base", "%r_tmem_dst", "%r_tmem_a", "%r_idesc", "%r_cvt"]),
            PtxRegDecl::bank(PtxType::B16, "%h_p", 8),
            PtxRegDecl::named(PtxType::B16, &["%h_u0", "%h_u1"]),
            PtxRegDecl::named(PtxType::U32, &[
                "%r_tid", "%r_lane", "%r_local_q", "%r_bid_kv", "%r_bid_bh", "%r_kv_base", "%r_kv_tok",
                "%r_warp", "%r_seq_q", "%r_seq_kv", "%r_q", "%r_q_end", "%r_q_lim", "%r_q_tok",
                "%r_win_hi", "%r_smem32", "%r_k_addr", "%r_v_addr", "%r_q_addr", "%r_do_addr",
                "%r_ds_addr", "%r_tmem_row", "%r_tmem_dq_row", "%r_tmem_s_row", "%r_tmem_dp_row",
                "%r_tmem_ds_row", "%r_tmem_col", "%r_iter_phase", "%r_step_a", "%r_step_b", "%r_p_off", "%r_swz",
            ]),
            PtxRegDecl::named(PtxType::B64, &["%rd_desc_a", "%rd_desc_b"]),
            PtxRegDecl::named(PtxType::U64, &[
                "%rd_smem", "%rd_tmap_q", "%rd_tmap_k", "%rd_tmap_v", "%rd_tmap_do",
                "%rd_lse_base", "%rd_drow_base", "%rd_dq_base", "%rd_tmp", "%rd_off", "%rd_ptr", "%rd_vm",
            ]),
            PtxRegDecl::bank(PtxType::F32, "%f_s", 32),
            PtxRegDecl::bank(PtxType::F32, "%f_dp", 32),
            PtxRegDecl::bank(PtxType::F32, "%f_p", if f16_ds { 8 } else { 1 }),
            bwd_blackwell_f32_regs(),
        ], surface::causal_grid_remap_registers(dq_causal_remap)].concat()),
        body,
    )
}

pub(super) fn lower_pair_64q(
    verified: &VerifiedAttentionProgram,
    spec: &AttentionCodegenSpec,
    col_stages: u32,
) -> PtxKernel {
    debug_assert!(
        blackwell_pair_bwd_ws_3wg(spec),
        "single-pass cta_group::2 pair backward always runs 3-WG warp specialization"
    );
    let tmem_columns = verified.tmem_columns;
    let threads_per_block = verified.threads_per_block;
    let (head_cols, value_cols) = (spec.head_cols(), spec.value_cols());
    let (half_d, half_dv) = (head_cols / 2, value_cols / 2);
    let sz = Pair64qTileSizes::try_of(head_cols, value_cols, verified.max_smem_bytes)
        .expect("legalized pair 64Q SMEM fits");
    let layout = Pair64qSmemLayout {
        k_s_off: verified.req_offset(verified.handles.k_region),
        k_dq_off: verified.req_offset(verified.handles.k_dq_region),
        v_off: verified.req_offset(verified.handles.v_region),
        q_row_slots_off: verified.req_offset(verified.handles.q_region),
        q_col_slots_off: verified.req_offset(verified.handles.q_col_region),
        p_t_slots_off: verified.req_offset(verified.handles.p_region),
        ds_dq_off: verified.req_offset(verified.handles.ds_dq_region),
        q_row_bytes: sz.q_row_bytes,
        row_stage_bytes: sz.row_stage_bytes,
        q_col_bytes: sz.q_col_bytes,
        do_col_bytes: sz.do_col_bytes,
        col_stage_bytes: sz.col_stage_bytes,
        k_s_bytes: sz.k_s_bytes,
        k_dq_bytes: sz.k_dq_bytes,
        v_bytes: sz.v_bytes,
    };
    let half_kdq_bytes = layout.k_dq_bytes / 2;
    let dv_tmem_off = half_d;
    let s0_tmem_off = half_d + half_dv;
    let dq_tmem_off = s0_tmem_off + 128;
    let (walk_order, causal_remap, ex2) = kf_loop_mode(spec);

    let wait_reg = |body: &mut Vec<String>, bar_reg: &str, par: &str, cluster: bool, tag: &str| {
        let scope = if cluster { Scope::Cluster } else { Scope::Cta };
        tc::emit_mbar_wait(body, &format!("L_P2_W_{tag}"), "%p_done", bar_reg, par, scope);
    };
    let wait_off = |body: &mut Vec<String>, off: u32, par: &str, cluster: bool, tag: &str| {
        let scope = if cluster { Scope::Cluster } else { Scope::Cta };
        tc::emit_mbar_wait_off(body, &format!("L_P2_W_{tag}"), "%p_done", "%r_smem32", off, "%r_bar", par, scope);
    };
    let emit_turn_origin = |body: &mut Vec<String>, idx_reg: &str, turn_reg: &str| {
        body.push(format!("shr.u32 %r_pair_idx, {idx_reg}, 1;"));
        emit_tile_origin_order(body, spec, "%r_pair_idx", ("%r_q", "%r_bid_bh", "%r_q_head"), None, walk_order);
        body.extend([
            format!("shl.b32 %r_step_a, {turn_reg}, 6;"),
            "add.u32 %r_q, %r_q, %r_step_a;".into(),
        ]);
    };
    let emit_adv_col = |body: &mut Vec<String>| {
        if col_stages == 1 {
            body.push("xor.b32 %r_par, %r_par, 1;".into());
        } else {
            emit_kf_advance_ring(body, col_stages, "%r_stage", "%r_par");
        }
    };
    let emit_col_bar = |body: &mut Vec<String>, base_off: u32| {
        if col_stages == 1 {
            body.push(format!("add.u32 %r_bar, %r_smem32, {base_off};"));
        } else {
            body.extend([
                "mad.lo.u32 %r_bar, %r_stage, 8, %r_smem32;".into(),
                format!("add.u32 %r_bar, %r_bar, {base_off};"),
            ]);
        }
    };
    let emit_sdp_pair = |body: &mut Vec<String>, q_reg: &str, do_reg: &str, s_tmem: &str, s_bar: &str| {
        emit_tcgen05_pair_gemm_mma_only(
            body, 64, head_cols, false, false, ("%r_smem32", layout.k_s_off), (q_reg, 0), (s_tmem, 0), "%p_acc_zero",
        );
        emit_tcgen05_pair_gemm_mma_only(
            body, 64, value_cols, false, false, ("%r_smem32", layout.v_off), (do_reg, 0), (s_tmem, 32), "%p_acc_zero",
        );
        cute::emit_tcgen05_commit(body, 2, None, s_bar, Some("%rh_mcast"));
    };

    let mut body: Vec<String> = Vec::with_capacity(640);
    emit_pair_init(&mut body, spec, 256);
    let mut bar_inits: Vec<(u32, u32)> = vec![
        (PAIR64Q_KV_BAR, 1),
        (PAIR64Q_DK_DONE_BAR, 1),
        (PAIR64Q_DQ_BAR, 1),
        (PAIR64Q_DQ_EMPTY_BAR, 8),
    ];
    for t in 0..2u32 {
        bar_inits.extend([
            (PAIR64Q_S_FULL_OFF + 8 * t, 1),
            (PAIR64Q_P_FULL_OFF + 8 * t, 8),
            (PAIR64Q_Q_ROW_FULL_OFF + 8 * t, 1),
            (PAIR64Q_STATS_FULL_OFF + 8 * t, 1),
            (PAIR64Q_STATS_EMPTY_OFF + 8 * t, 4),
        ]);
    }
    for cs in 0..col_stages {
        bar_inits.extend([
            (PAIR64Q_DO_COL_FULL_OFF + 8 * cs, 1),
            (PAIR64Q_Q_COL_FULL_OFF + 8 * cs, 1),
            (PAIR64Q_DV_DONE_OFF + 8 * cs, 1),
            (PAIR64Q_DK_COL_DONE_OFF + 8 * cs, 1),
        ]);
    }
    tc::emit_mbar_init_table(&mut body, "%p_w0", "%r_smem32", &bar_inits);
    emit_pair_tmem_alloc_and_sync(&mut body, "L_P2_AFTER_ALLOC", PAIR64Q_TMEM_SLOT_OFF, tmem_columns);
    emit_pair_heads(&mut body, spec, causal_remap, 288, true, false);
    emit_tile_count(&mut body, spec, threads_per_block, PAIR64Q_SLOTS_OFF);
    body.extend([
        "shl.b32 %r_total_turns, %r_tiles, 1;".into(),
        "setp.lt.u32 %p_role, %r_warp, 4;".into(),
        "@%p_role bra L_P2_COMP;".into(),
        "setp.lt.u32 %p_role, %r_warp, 8;".into(),
        "@%p_role bra L_P2_DQ;".into(),
        "setmaxnreg.dec.sync.aligned.u32 40;".into(),
        "setp.eq.u32 %p_role, %r_warp, 8;".into(),
        "@%p_role bra L_P2_LOAD_ROW;".into(),
        "setp.eq.u32 %p_role, %r_warp, 10;".into(),
        "@%p_role bra L_P2_LOAD_COL;".into(),
        "setp.eq.u32 %p_role, %r_warp, 11;".into(),
        "@%p_role bra L_P2_LOAD_STATS;".into(),
        "bra L_P2_MMA;".into(),
    ]);

    // ---- Warp 8: Stationary K_s/K_dq/V + 2-stage Q_row/dO_row TMA (BOTH CTAs, 40 regs) ----
    body.extend([
        "L_P2_LOAD_ROW:".into(),
        "setp.eq.u32 %p_done, %r_tiles, 0;".into(),
        "@%p_done bra L_P2_ROLE_EXIT;".into(),
        "bar.warp.sync 0xffffffff;".into(),
        "elect.sync _|%p_done, 0xffffffff;".into(),
        "@!%p_done bra L_P2_ROLE_EXIT;".into(),
        "mad.lo.u32 %r_kv_local_base, %r_rank, 64, %r_kv_base;".into(),
        "add.u32 %r_kv_hi_base, %r_kv_base, 64;".into(),
        format!("mul.lo.u32 %r_k_col_base, %r_rank, {half_d};"),
        format!("add.u32 %r_bar, %r_smem32, {PAIR64Q_KV_BAR};"),
        format!("add.u32 %r_k_addr, %r_smem32, {};", layout.k_s_off),
        format!("add.u32 %r_kdq_addr, %r_smem32, {};", layout.k_dq_off),
        format!("add.u32 %r_kdq_hi_addr, %r_kdq_addr, {half_kdq_bytes};"),
        format!("add.u32 %r_v_addr, %r_smem32, {};", layout.v_off),
    ]);
    emit_tma_expect_tx(&mut body, "%r_bar", layout.k_s_bytes + layout.k_dq_bytes + layout.v_bytes, true);
    emit_tma_desc(&mut body, "%rd_tmap_k", "tmap_k");
    emit_tma_tile_atoms_copy(
        &mut body, (MmaDType::Bf16, SwizzleMode::B128), (head_cols, 64),
        ("%r_k_addr", "%rd_tmap_k"), surface::tile_rows(spec, "%r_kv_local_base", "%r_bid_kv", "%r_kv_head"),
        TmaCopy::PairedLoad("%r_bar"),
    );
    emit_tma_tile_atoms_offset(
        &mut body, MmaDType::Bf16, SwizzleMode::B128, half_d, (64, 64, 64),
        "%r_kdq_addr", "%rd_tmap_k", Some("%r_k_col_base"), "%r_tma_col",
        surface::tile_rows(spec, "%r_kv_base", "%r_bid_kv", "%r_kv_head"),
        TmaCopy::PairedLoad("%r_bar"),
    );
    emit_tma_tile_atoms_offset(
        &mut body, MmaDType::Bf16, SwizzleMode::B128, half_d, (64, 64, 64),
        "%r_kdq_hi_addr", "%rd_tmap_k", Some("%r_k_col_base"), "%r_tma_col",
        surface::tile_rows(spec, "%r_kv_hi_base", "%r_bid_kv", "%r_kv_head"),
        TmaCopy::PairedLoad("%r_bar"),
    );
    emit_tma_desc(&mut body, "%rd_tmap_v", "tmap_v");
    emit_tma_tile_atoms_copy(
        &mut body, (MmaDType::Bf16, SwizzleMode::B128), (value_cols, 64),
        ("%r_v_addr", "%rd_tmap_v"), surface::tile_rows(spec, "%r_kv_local_base", "%r_bid_kv", "%r_kv_head"),
        TmaCopy::PairedLoad("%r_bar"),
    );
    body.extend([
        "mov.u32 %r_kidx, 0;".into(),
        "mov.u32 %r_turn, 0;".into(),
        "mov.u32 %r_tpar, 0;".into(),
        "L_P2_LD_R_LOOP:".into(),
        "setp.ge.u32 %p_done, %r_kidx, %r_total_turns;".into(),
        "@%p_done bra L_P2_ROLE_EXIT;".into(),
        "setp.lt.u32 %p_first, %r_kidx, 2;".into(),
        "@%p_first bra L_P2_LD_R_GO;".into(),
        "mad.lo.u32 %r_bar, %r_turn, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {PAIR64Q_S_FULL_OFF};"),
        "xor.b32 %r_prev_par, %r_tpar, 1;".into(),
    ]);
    wait_reg(&mut body, "%r_bar", "%r_prev_par", true, "LD_R_E");
    body.push("L_P2_LD_R_GO:".into());
    emit_turn_origin(&mut body, "%r_kidx", "%r_turn");
    body.extend([
        "mad.lo.u32 %r_load_q, %r_rank, 32, %r_q;".into(),
        format!("mad.lo.u32 %r_q_addr, %r_turn, {}, %r_smem32;", layout.row_stage_bytes),
        format!("add.u32 %r_q_addr, %r_q_addr, {};", layout.q_row_slots_off),
        format!("add.u32 %r_do_addr, %r_q_addr, {};", layout.q_row_bytes),
        "mad.lo.u32 %r_bar, %r_turn, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {PAIR64Q_Q_ROW_FULL_OFF};"),
    ]);
    emit_tma_expect_tx(&mut body, "%r_bar", layout.row_stage_bytes, true);
    emit_tma_desc(&mut body, "%rd_tmap_q", "tmap_q");
    emit_tma_tile_atoms_rolled(
        &mut body, (MmaDType::Bf16, SwizzleMode::B128), (head_cols, 32, 32, 32),
        ("%r_q_addr", "%rd_tmap_q"), None,
        surface::tile_rows(spec, "%r_load_q", "%r_bid_bh", "%r_q_head"),
        TmaCopy::PairedLoad("%r_bar"),
    );
    emit_tma_desc(&mut body, "%rd_tmap_do", "tmap_do");
    emit_tma_tile_atoms_rolled(
        &mut body, (MmaDType::Bf16, SwizzleMode::B128), (value_cols, 32, 32, 32),
        ("%r_do_addr", "%rd_tmap_do"), None,
        surface::tile_rows(spec, "%r_load_q", "%r_bid_bh", "%r_q_head"),
        TmaCopy::PairedLoad("%r_bar"),
    );
    body.extend([
        "add.u32 %r_kidx, %r_kidx, 1;".into(),
        "xor.b32 %r_turn, %r_turn, 1;".into(),
        "setp.eq.u32 %p_wrap, %r_turn, 0;".into(),
        "@%p_wrap xor.b32 %r_tpar, %r_tpar, 1;".into(),
        "bra L_P2_LD_R_LOOP;".into(),
    ]);

    // ---- Warp 10: Independent dO_col (dv_done) + Q_col (dk_col_done) TMA (BOTH CTAs, 40 regs) ----
    body.extend([
        "L_P2_LOAD_COL:".into(),
        "setp.eq.u32 %p_done, %r_tiles, 0;".into(),
        "@%p_done bra L_P2_ROLE_EXIT;".into(),
        "bar.warp.sync 0xffffffff;".into(),
        "elect.sync _|%p_done, 0xffffffff;".into(),
        "@!%p_done bra L_P2_ROLE_EXIT;".into(),
        format!("mul.lo.u32 %r_k_col_base, %r_rank, {half_d};"),
    ]);
    let v_col_reg = if half_dv == half_d {
        "%r_k_col_base"
    } else {
        body.push(format!("mul.lo.u32 %r_v_col_base, %r_rank, {half_dv};"));
        "%r_v_col_base"
    };
    body.extend([
        "mov.u32 %r_kidx, 0;".into(),
        "mov.u32 %r_turn, 0;".into(),
        "mov.u32 %r_stage, 0;".into(),
        "mov.u32 %r_par, 0;".into(),
        "L_P2_LD_C_LOOP:".into(),
        "setp.ge.u32 %p_done, %r_kidx, %r_total_turns;".into(),
        "@%p_done bra L_P2_ROLE_EXIT;".into(),
    ]);
    emit_turn_origin(&mut body, "%r_kidx", "%r_turn");
    body.extend([
        format!("mad.lo.u32 %r_q_col_addr, %r_stage, {}, %r_smem32;", layout.col_stage_bytes),
        format!("add.u32 %r_q_col_addr, %r_q_col_addr, {};", layout.q_col_slots_off),
        format!("add.u32 %r_do_col_addr, %r_q_col_addr, {};", layout.q_col_bytes),
        format!("setp.lt.u32 %p_first, %r_kidx, {col_stages};"),
        "@%p_first bra L_P2_LD_DOC_GO;".into(),
    ]);
    emit_col_bar(&mut body, PAIR64Q_DV_DONE_OFF);
    body.push("xor.b32 %r_prev_par, %r_par, 1;".into());
    wait_reg(&mut body, "%r_bar", "%r_prev_par", true, "LD_DOC_E");
    body.push("L_P2_LD_DOC_GO:".into());
    emit_col_bar(&mut body, PAIR64Q_DO_COL_FULL_OFF);
    emit_tma_expect_tx(&mut body, "%r_bar", layout.do_col_bytes, true);
    emit_tma_desc(&mut body, "%rd_tmap_do", "tmap_do");
    emit_tma_tile_atoms_rolled(
        &mut body, (MmaDType::Bf16, SwizzleMode::B128), (half_dv, 64, 64, 32),
        ("%r_do_col_addr", "%rd_tmap_do"), Some((v_col_reg, "%r_tma_col")),
        surface::tile_rows(spec, "%r_q", "%r_bid_bh", "%r_q_head"),
        TmaCopy::PairedLoad("%r_bar"),
    );
    body.push("@%p_first bra L_P2_LD_QC_GO;".into());
    emit_col_bar(&mut body, PAIR64Q_DK_COL_DONE_OFF);
    wait_reg(&mut body, "%r_bar", "%r_prev_par", true, "LD_QC_E");
    body.push("L_P2_LD_QC_GO:".into());
    emit_col_bar(&mut body, PAIR64Q_Q_COL_FULL_OFF);
    emit_tma_expect_tx(&mut body, "%r_bar", layout.q_col_bytes, true);
    emit_tma_desc(&mut body, "%rd_tmap_q", "tmap_q");
    emit_tma_tile_atoms_rolled(
        &mut body, (MmaDType::Bf16, SwizzleMode::B128), (half_d, 64, 64, 32),
        ("%r_q_col_addr", "%rd_tmap_q"), Some(("%r_k_col_base", "%r_tma_col")),
        surface::tile_rows(spec, "%r_q", "%r_bid_bh", "%r_q_head"),
        TmaCopy::PairedLoad("%r_bar"),
    );
    body.extend([
        "add.u32 %r_kidx, %r_kidx, 1;".into(),
        "xor.b32 %r_turn, %r_turn, 1;".into(),
    ]);
    emit_adv_col(&mut body);
    body.push("bra L_P2_LD_C_LOOP;".into());

    // ---- Warp 11: 2-stage SMEM LSE/D/lse_tail Stats Stager (BOTH CTAs, 40 regs) ----
    body.extend([
        "L_P2_LOAD_STATS:".into(),
        "setp.eq.u32 %p_done, %r_tiles, 0;".into(),
        "@%p_done bra L_P2_ROLE_EXIT;".into(),
    ]);
    emit_kf_stats_bases(&mut body, spec);
    body.extend([
        "mov.u32 %r_kidx, 0;".into(),
        "mov.u32 %r_turn, 0;".into(),
        "mov.u32 %r_tpar, 0;".into(),
        "L_P2_LD_S_LOOP:".into(),
        "setp.ge.u32 %p_done, %r_kidx, %r_total_turns;".into(),
        "@%p_done bra L_P2_ROLE_EXIT;".into(),
        "setp.lt.u32 %p_first, %r_kidx, 2;".into(),
        "@%p_first bra L_P2_LD_S_GO;".into(),
        "mad.lo.u32 %r_bar, %r_turn, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {PAIR64Q_STATS_EMPTY_OFF};"),
        "xor.b32 %r_prev_par, %r_tpar, 1;".into(),
    ]);
    wait_reg(&mut body, "%r_bar", "%r_prev_par", false, "LD_S_E");
    body.push("L_P2_LD_S_GO:".into());
    emit_turn_origin(&mut body, "%r_kidx", "%r_turn");
    emit_kf_stats_stage_load(&mut body, spec, PAIR64Q_STATS_OFF, PAIR64Q_STATS_FULL_OFF, ("%r_q", "%r_bid_bh", "%r_turn"), "P2_LD");
    body.extend([
        "add.u32 %r_kidx, %r_kidx, 1;".into(),
        "xor.b32 %r_turn, %r_turn, 1;".into(),
        "setp.eq.u32 %p_wrap, %r_turn, 0;".into(),
        "@%p_wrap xor.b32 %r_tpar, %r_tpar, 1;".into(),
        "bra L_P2_LD_S_LOOP;".into(),
    ]);

    // ---- Warp 9: CTA 0 Leader MMA Issuer (1-turn lookahead S^T/dP^T + dV/dK + 1×128Q dQ, 40 regs) ----
    body.extend([
        "L_P2_MMA:".into(),
        "@!%p_leader bra L_P2_ROLE_EXIT;".into(),
        "bar.warp.sync 0xffffffff;".into(),
        "elect.sync _|%p_role, 0xffffffff;".into(),
        "@!%p_role bra L_P2_ROLE_EXIT;".into(),
        "setp.eq.u32 %p_done, %r_tiles, 0;".into(),
        "@%p_done bra L_P2_ROLE_EXIT;".into(),
    ]);
    wait_off(&mut body, PAIR64Q_KV_BAR, "0", true, "MMA_KV");
    wait_off(&mut body, PAIR64Q_Q_ROW_FULL_OFF, "0", true, "MMA_Q0");
    body.extend([
        "setp.lt.u32 %p_acc_zero, %r_tid, 0;".into(),
        "setp.eq.u32 %p_acc_one, %r_tid, %r_tid;".into(),
        "setp.lt.u32 %p_acc_kv, %r_tid, 0;".into(),
        format!("add.u32 %r_q_addr, %r_smem32, {};", layout.q_row_slots_off),
        format!("add.u32 %r_do_addr, %r_q_addr, {};", layout.q_row_bytes),
        format!("add.u32 %r_mma_s, %r_tmem_dk, {s0_tmem_off};"),
        format!("add.u32 %r_bar, %r_smem32, {PAIR64Q_S_FULL_OFF};"),
    ]);
    emit_sdp_pair(&mut body, "%r_q_addr", "%r_do_addr", "%r_mma_s", "%r_bar");
    body.extend([
        "mov.u32 %r_kidx, 0;".into(),
        "mov.u32 %r_turn, 0;".into(),
        "mov.u32 %r_tpar, 0;".into(),
        "mov.u32 %r_stage, 0;".into(),
        "mov.u32 %r_par, 0;".into(),
        "L_P2_MMA_LOOP:".into(),
        "setp.ge.u32 %p_done, %r_kidx, %r_total_turns;".into(),
        "@%p_done bra L_P2_MMA_DONE;".into(),
        // Lookahead `kidx + 1` onto `next_turn = turn ^ 1`: S^T[next_turn] TMEM is guaranteed free
        // (fresh at kidx == 0; already waited p_full[next_turn] on kidx - 1 for kidx >= 1).
        "add.u32 %r_step_a, %r_kidx, 1;".into(),
        "setp.ge.u32 %p_done, %r_step_a, %r_total_turns;".into(),
        "@%p_done bra L_P2_MMA_NO_LA;".into(),
        "xor.b32 %r_next_turn, %r_turn, 1;".into(),
        "xor.b32 %r_prev_par, %r_tpar, %r_turn;".into(),
        "mad.lo.u32 %r_bar, %r_next_turn, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {PAIR64Q_Q_ROW_FULL_OFF};"),
    ]);
    wait_reg(&mut body, "%r_bar", "%r_prev_par", true, "MMA_QN");
    body.extend([
        format!("mad.lo.u32 %r_q_addr, %r_next_turn, {}, %r_smem32;", layout.row_stage_bytes),
        format!("add.u32 %r_q_addr, %r_q_addr, {};", layout.q_row_slots_off),
        format!("add.u32 %r_do_addr, %r_q_addr, {};", layout.q_row_bytes),
        "mad.lo.u32 %r_mma_s, %r_next_turn, 64, %r_tmem_dk;".into(),
        format!("add.u32 %r_mma_s, %r_mma_s, {s0_tmem_off};"),
        "mad.lo.u32 %r_bar, %r_next_turn, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {PAIR64Q_S_FULL_OFF};"),
    ]);
    emit_sdp_pair(&mut body, "%r_q_addr", "%r_do_addr", "%r_mma_s", "%r_bar");
    body.extend([
        "L_P2_MMA_NO_LA:".into(),
        "mad.lo.u32 %r_bar, %r_turn, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {PAIR64Q_P_FULL_OFF};"),
    ]);
    wait_reg(&mut body, "%r_bar", "%r_tpar", true, "MMA_P");
    body.extend([
        "fence.proxy.async::generic.acquire.sync_restrict::shared::cluster.cluster;".into(),
        "tcgen05.fence::after_thread_sync;".into(),
        "mad.lo.u32 %r_p_addr, %r_stage, 16384, %r_smem32;".into(),
        format!("add.u32 %r_p_addr, %r_p_addr, {};", layout.p_t_slots_off),
        format!("mad.lo.u32 %r_q_col_addr, %r_stage, {}, %r_smem32;", layout.col_stage_bytes),
        format!("add.u32 %r_q_col_addr, %r_q_col_addr, {};", layout.q_col_slots_off),
        format!("add.u32 %r_do_col_addr, %r_q_col_addr, {};", layout.q_col_bytes),
    ]);
    emit_col_bar(&mut body, PAIR64Q_DO_COL_FULL_OFF);
    wait_reg(&mut body, "%r_bar", "%r_par", true, "MMA_DOC");
    emit_tcgen05_pair_gemm_mma_only(
        &mut body, value_cols, 64, false, true, ("%r_p_addr", 0), ("%r_do_col_addr", 0), ("%r_tmem_dk", dv_tmem_off), "%p_acc_kv",
    );
    emit_col_bar(&mut body, PAIR64Q_DV_DONE_OFF);
    cute::emit_tcgen05_commit(&mut body, 2, None, "%r_bar", Some("%rh_mcast"));
    emit_col_bar(&mut body, PAIR64Q_Q_COL_FULL_OFF);
    wait_reg(&mut body, "%r_bar", "%r_par", true, "MMA_QC");
    emit_tcgen05_pair_gemm_mma_only(
        &mut body, head_cols, 64, false, true, ("%r_p_addr", 8192), ("%r_q_col_addr", 0), ("%r_tmem_dk", 0), "%p_acc_kv",
    );
    emit_col_bar(&mut body, PAIR64Q_DK_COL_DONE_OFF);
    cute::emit_tcgen05_commit(&mut body, 2, None, "%r_bar", Some("%rh_mcast"));
    body.extend([
        "setp.eq.u32 %p_acc_kv, %r_tid, %r_tid;".into(),
        "setp.eq.u32 %p_wrap, %r_turn, 1;".into(),
        "@!%p_wrap bra L_P2_MMA_AFTER_DQ;".into(),
        "setp.lt.u32 %p_first, %r_kidx, 2;".into(),
        "@%p_first bra L_P2_MMA_DQE_OK;".into(),
        "xor.b32 %r_prev_par, %r_tpar, 1;".into(),
    ]);
    wait_off(&mut body, PAIR64Q_DQ_EMPTY_BAR, "%r_prev_par", true, "MMA_DQE");
    body.extend([
        "fence.proxy.async::generic.acquire.sync_restrict::shared::cluster.cluster;".into(),
        "tcgen05.fence::after_thread_sync;".into(),
        "L_P2_MMA_DQE_OK:".into(),
    ]);
    emit_tcgen05_pair_gemm_mma_only(
        &mut body, head_cols, 128, true, true,
        ("%r_smem32", layout.ds_dq_off), ("%r_smem32", layout.k_dq_off),
        ("%r_tmem_dk", dq_tmem_off), "%p_acc_zero",
    );
    body.push(format!("add.u32 %r_bar, %r_smem32, {PAIR64Q_DQ_BAR};"));
    cute::emit_tcgen05_commit(&mut body, 2, None, "%r_bar", Some("%rh_mcast"));
    body.extend([
        "L_P2_MMA_AFTER_DQ:".into(),
        "add.u32 %r_kidx, %r_kidx, 1;".into(),
        "xor.b32 %r_turn, %r_turn, 1;".into(),
        "setp.eq.u32 %p_wrap, %r_turn, 0;".into(),
        "@%p_wrap xor.b32 %r_tpar, %r_tpar, 1;".into(),
    ]);
    emit_adv_col(&mut body);
    body.extend([
        "bra L_P2_MMA_LOOP;".into(),
        "L_P2_MMA_DONE:".into(),
        format!("add.u32 %r_bar, %r_smem32, {PAIR64Q_DK_DONE_BAR};"),
    ]);
    cute::emit_tcgen05_commit(&mut body, 2, None, "%r_bar", Some("%rh_mcast"));
    body.extend([
        "L_P2_ROLE_EXIT:".into(),
        "tcgen05.fence::before_thread_sync;".into(),
        "barrier.cluster.arrive.release.aligned;".into(),
        "barrier.cluster.wait.acquire.aligned;".into(),
        "ret;".into(),
    ]);

    // ---- WG 1: Dedicated dQ TMEM Drain + red.global.add.v4.f32 (warps 4..8, 96 regs) ----
    body.extend([
        "L_P2_DQ:".into(),
        "setmaxnreg.dec.sync.aligned.u32 96;".into(),
        "shl.b32 %r_tmem_row, %r_wq, 21;".into(),
        "add.u32 %r_tmem_row, %r_tmem_row, %r_tmem_dk;".into(),
        format!("add.u32 %r_tmem_dq_row, %r_tmem_row, {dq_tmem_off};"),
    ]);
    emit_dq_base(&mut body, spec);
    body.extend([
        "mov.u32 %r_kidx, 0;".into(),
        "mov.u32 %r_par, 0;".into(),
        "L_P2_DQ_LOOP:".into(),
        "setp.ge.u32 %p_done, %r_kidx, %r_tiles;".into(),
        "@%p_done bra L_P2_ROLE_EXIT;".into(),
    ]);
    wait_off(&mut body, PAIR64Q_DQ_BAR, "%r_par", true, "DQ_WG");
    body.push("tcgen05.fence::after_thread_sync;".into());
    emit_tile_origin_order(&mut body, spec, "%r_kidx", ("%r_q", "%r_bid_bh", "%r_q_head"), None, walk_order);
    body.extend([
        "mad.lo.u32 %r_q_tok, %r_rank, 64, %r_q;".into(),
        "add.u32 %r_q_tok, %r_q_tok, %r_local_row;".into(),
        "setp.lt.u32 %p_in_q, %r_q_tok, %r_seq_q;".into(),
    ]);
    let dq_drained = emit_pair_tmem_grad_out(
        &mut body, spec, Side::Query,
        ("%r_tmem_dq_row", "%rd_ptr", "%rd_dq_base"),
        (("%r_q_tok", "%r_seq_q"), ("%r_bid_bh", "%r_q_head")),
        spec.head_dim, 16, "DQ_WS", (None, "%p_in_q"), "red.global.add.v4.f32",
    );
    let mut dq_rel = vec![
        "tcgen05.fence::before_thread_sync;".into(),
        "bar.warp.sync 0xffffffff;".into(),
        "@!%p_l0 bra L_P2_DQ_REL_DONE;".into(),
        format!("add.u32 %r_bar, %r_smem32, {PAIR64Q_DQ_EMPTY_BAR};"),
    ];
    tc::emit_mbar_arrive_cluster_restricted(&mut dq_rel, "%r_bar", "%rd_p_peer");
    dq_rel.push("L_P2_DQ_REL_DONE:".into());
    body.splice(dq_drained..dq_drained, dq_rel);
    body.extend([
        "add.u32 %r_kidx, %r_kidx, 1;".into(),
        "xor.b32 %r_par, %r_par, 1;".into(),
        "bra L_P2_DQ_LOOP;".into(),
    ]);

    // ---- WG 0: Compute WG (warps 0..4, 232 regs) + Stationary dK/dV Epilogue ----
    body.extend([
        "L_P2_COMP:".into(),
        "setmaxnreg.inc.sync.aligned.u32 232;".into(),
    ]);
    emit_pair_64q_comp_setup(&mut body, spec);
    body.extend([
        "setp.eq.u32 %p_same_cta, %r_rank, 0;".into(),
        "not.pred %p_peer_cta, %p_same_cta;".into(),
        "mad.lo.u32 %r_ds_dq_local, %r_rank, 8192, %r_smem32;".into(),
        format!("add.u32 %r_ds_dq_local, %r_ds_dq_local, {};", layout.ds_dq_off),
        "cvt.u64.u32 %rd_ds_dq_peer, %r_ds_dq_local;".into(),
        "mapa.shared::cluster.u64 %rd_ds_dq_peer, %rd_ds_dq_peer, %r_peer;".into(),
        "mad.lo.u32 %r_kv_local_base, %r_rank, 64, %r_kv_base;".into(),
        "add.u32 %r_kv_tok, %r_kv_local_base, %r_local_row;".into(),
        "setp.lt.u32 %p_in_kv, %r_kv_tok, %r_seq_kv;".into(),
        "shl.b32 %r_tmem_row, %r_wq, 21;".into(),
        "add.u32 %r_tmem_s0, %r_tmem_row, %r_tmem_dk;".into(),
        format!("add.u32 %r_tmem_s0, %r_tmem_s0, {s0_tmem_off};"),
    ]);
    body.extend([
        "mov.u32 %r_kidx, 0;".into(),
        "mov.u32 %r_turn, 0;".into(),
        "mov.u32 %r_tpar, 0;".into(),
        "mov.u32 %r_stage, 0;".into(),
        "mov.u32 %r_par, 0;".into(),
        "L_P2_COMP_LOOP:".into(),
        "setp.ge.u32 %p_done, %r_kidx, %r_total_turns;".into(),
        "@%p_done bra L_P2_EPILOGUE;".into(),
    ]);
    emit_turn_origin(&mut body, "%r_kidx", "%r_turn");
    body.extend([
        "mad.lo.u32 %r_q_half, %r_half, 32, %r_q;".into(),
        "mad.lo.u32 %r_bar, %r_turn, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {PAIR64Q_STATS_FULL_OFF};"),
    ]);
    wait_reg(&mut body, "%r_bar", "%r_tpar", false, "COMP_ST");
    body.extend([
        "mad.lo.u32 %r_bar, %r_turn, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {PAIR64Q_S_FULL_OFF};"),
    ]);
    wait_reg(&mut body, "%r_bar", "%r_tpar", true, "COMP_S");
    body.extend([
        "tcgen05.fence::after_thread_sync;".into(),
        format!("mad.lo.u32 %r_st_addr, %r_turn, {KF_STATS_STAGE_BYTES}, %r_smem32;"),
        "shl.b32 %r_step_a, %r_half, 7;".into(),
        "add.u32 %r_st_addr, %r_st_addr, %r_step_a;".into(),
        format!("add.u32 %r_st_addr, %r_st_addr, {PAIR64Q_STATS_OFF};"),
        "mad.lo.u32 %r_tmem_s_row, %r_turn, 64, %r_tmem_s0;".into(),
        "add.u32 %r_tmem_dp_row, %r_tmem_s_row, 32;".into(),
        "mad.lo.u32 %r_p_st_base, %r_stage, 16384, %r_smem32;".into(),
        format!("add.u32 %r_p_st_base, %r_p_st_base, {};", layout.p_t_slots_off),
    ]);
    emit_kf_64col_vis_mask(&mut body, spec, "%r_q", "%r_q_half", true);
    emit_pair_64q_comp_chunks(
        &mut body,
        spec,
        ex2,
        "P2",
        |body| {
            body.extend([
                format!("setp.lt.u32 %p_first, %r_kidx, {col_stages};"),
                "@%p_first bra L_P2_COMP_SMEM_OK;".into(),
            ]);
            emit_col_bar(body, PAIR64Q_DK_COL_DONE_OFF);
            body.push("xor.b32 %r_prev_par, %r_par, 1;".into());
            wait_reg(body, "%r_bar", "%r_prev_par", true, "COMP_PE");
            body.extend([
                "setp.eq.u32 %p_wrap, %r_turn, 0;".into(),
                "setp.ge.u32 %p_first, %r_kidx, 2;".into(),
                "and.pred %p_wrap, %p_wrap, %p_first;".into(),
                "@!%p_wrap bra L_P2_COMP_CTA_FENCE;".into(),
                "xor.b32 %r_prev_par, %r_tpar, 1;".into(),
            ]);
            wait_off(body, PAIR64Q_DQ_BAR, "%r_prev_par", true, "COMP_DQ");
            body.extend([
                "fence.proxy.async.shared::cluster;".into(),
                "bra L_P2_COMP_SMEM_OK;".into(),
                "L_P2_COMP_CTA_FENCE:".into(),
                "fence.proxy.async.shared::cta;".into(),
                "L_P2_COMP_SMEM_OK:".into(),
            ]);
        },
        |body, swz_reg| {
            body.extend([
                format!("add.u32 %r_p_off, %r_p_st_base, {swz_reg};"),
                "st.shared.v4.b32 [%r_p_off], {%r_p0, %r_p1, %r_p2, %r_p3};".into(),
                "st.shared.v4.b32 [%r_p_off + 8192], {%r_ds0, %r_ds1, %r_ds2, %r_ds3};".into(),
                format!("@%p_same_cta add.u32 %r_p_off, %r_ds_dq_local, {swz_reg};"),
                "@%p_same_cta st.shared.v4.b32 [%r_p_off], {%r_ds0, %r_ds1, %r_ds2, %r_ds3};".into(),
                format!("@%p_peer_cta cvt.u64.u32 %rd_p_peer, {swz_reg};"),
                "@%p_peer_cta add.u64 %rd_p_peer, %rd_ds_dq_peer, %rd_p_peer;".into(),
                "@%p_peer_cta st.shared::cluster.v4.b32 [%rd_p_peer], {%r_ds0, %r_ds1, %r_ds2, %r_ds3};".into(),
            ]);
        },
    );
    // Turn 0 publishes local P_t/dS_t with zero-stall restricted cluster arrival; Turn 1 runs ONE
    // cluster proxy fence covering both CTAs' Turn-0 + Turn-1 peer `ds_dq` deposits before `p_full[1]`.
    body.extend([
        "tcgen05.fence::before_thread_sync;".into(),
        "setp.eq.u32 %p_wrap, %r_turn, 1;".into(),
        "@%p_wrap bra L_P2_COMP_PUB1;".into(),
        "bar.warp.sync 0xffffffff;".into(),
        "@!%p_l0 bra L_P2_COMP_AFTER_PUB;".into(),
        format!("add.u32 %r_bar, %r_smem32, {PAIR64Q_P_FULL_OFF};"),
    ]);
    tc::emit_mbar_arrive_cluster_restricted(&mut body, "%r_bar", "%rd_p_peer");
    body.extend([
        "bra L_P2_COMP_AFTER_PUB;".into(),
        "L_P2_COMP_PUB1:".into(),
        "fence.proxy.async.shared::cluster;".into(),
        "bar.warp.sync 0xffffffff;".into(),
        "@!%p_l0 bra L_P2_COMP_AFTER_PUB;".into(),
        format!("add.u32 %r_bar, %r_smem32, {};", PAIR64Q_P_FULL_OFF + 8),
        "cvt.u64.u32 %rd_p_peer, %r_bar;".into(),
        "mapa.shared::cluster.u64 %rd_p_peer, %rd_p_peer, 0;".into(),
        "mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%rd_p_peer];".into(),
        "L_P2_COMP_AFTER_PUB:".into(),
        "add.u32 %r_step_a, %r_kidx, 2;".into(),
        "setp.lt.u32 %p_first, %r_step_a, %r_total_turns;".into(),
        "and.pred %p_first, %p_first, %p_l0;".into(),
        "@!%p_first bra L_P2_COMP_NEXT;".into(),
        "mad.lo.u32 %r_bar, %r_turn, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {PAIR64Q_STATS_EMPTY_OFF};"),
        "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into(),
        "L_P2_COMP_NEXT:".into(),
        "not.pred %p_same_cta, %p_same_cta;".into(),
        "not.pred %p_peer_cta, %p_peer_cta;".into(),
        "add.u32 %r_kidx, %r_kidx, 1;".into(),
        "xor.b32 %r_turn, %r_turn, 1;".into(),
        "setp.eq.u32 %p_wrap, %r_turn, 0;".into(),
        "@%p_wrap xor.b32 %r_tpar, %r_tpar, 1;".into(),
    ]);
    emit_adv_col(&mut body);
    body.extend([
        "bra L_P2_COMP_LOOP;".into(),
        "L_P2_EPILOGUE:".into(),
        "setp.gt.u32 %p_done, %r_tiles, 0;".into(),
        "@!%p_done bra L_P2_NO_WAIT_DK;".into(),
    ]);
    wait_off(&mut body, PAIR64Q_DK_DONE_BAR, "0", true, "EP_DK");
    body.extend([
        "tcgen05.fence::after_thread_sync;".into(),
        "L_P2_NO_WAIT_DK:".into(),
        "mov.u32 %r_tid, %tid.x;".into(),
        "shr.u32 %r_warp, %r_tid, 5;".into(),
        "and.b32 %r_wq, %r_warp, 3;".into(),
        format!("ld.shared.u32 %r_tmem_dk, [%r_smem32 + {PAIR64Q_TMEM_SLOT_OFF}];"),
        "shl.b32 %r_tmem_row, %r_wq, 21;".into(),
        "add.u32 %r_tmem_dk_row, %r_tmem_row, %r_tmem_dk;".into(),
        format!("add.u32 %r_tmem_dv_row, %r_tmem_dk_row, {dv_tmem_off};"),
        "setp.gt.u32 %p_acc_kv, %r_tiles, 0;".into(),
    ]);
    emit_gradient_bases(&mut body, spec);
    emit_pair_dkv_epilogue_and_dealloc(&mut body, spec, tmem_columns, "P2");

    let mut preds = vec![
        "%p_w0", "%p_l0", "%p_role", "%p_alloc", "%p_leader", "%p_mma", "%p_mma_acc", "%p_mma_k",
        "%p_same_cta", "%p_peer_cta", "%p_done", "%p_first", "%p_wrap", "%p_acc_zero",
        "%p_acc_one", "%p_acc_kv", "%p_in_q", "%p_in_kv", "%p_mask", "%p_m2", "%p_vm", "%p_cyc",
    ];
    if spec.surface.output_only {
        preds.extend(["%p_kv_le1", "%p_any_sg"]);
    }
    let mut u32s = vec![
        "%r_tid", "%r_warp", "%r_lane", "%r_wq", "%r_local_row", "%r_half", "%r_ctarank",
        "%r_rank", "%r_peer", "%r_smem32", "%r_k_addr", "%r_kdq_addr", "%r_kdq_hi_addr",
        "%r_v_addr", "%r_q_addr", "%r_do_addr", "%r_q_col_addr", "%r_do_col_addr",
        "%r_p_addr", "%r_p_st_base", "%r_ds_dq_local", "%r_st_addr", "%r_bar",
        "%r_k_col_base", "%r_v_col_base", "%r_tma_col", "%r_tma_row", "%r_load_q", "%r_tmem_row",
        "%r_tmem_dk_row", "%r_tmem_dv_row", "%r_tmem_s0", "%r_tmem_s_row",
        "%r_tmem_dp_row", "%r_tmem_dq_row", "%r_tmem_col",
        "%r_bid_kv_blk", "%r_bid_kv", "%r_bid_bh", "%r_kv_base", "%r_kv_local_base",
        "%r_kv_hi_base", "%r_kv_tok", "%r_seq_q", "%r_seq_kv", "%r_q0", "%r_q_end",
        "%r_q_lim", "%r_q_tiles", "%r_cyc_off", "%r_cyc_tmp", "%r_tiles", "%r_total_turns",
        "%r_kidx", "%r_pair_idx", "%r_turn", "%r_next_turn", "%r_tpar", "%r_stage",
        "%r_par", "%r_prev_par", "%r_q", "%r_q_half", "%r_q_tok", "%r_row_swz",
        "%r_step_a", "%r_step_b", "%r_p_off", "%r_swz", "%r_vm_lo", "%r_vm_hi",
        "%r_vm_t", "%r_vm0", "%r_vm1",
    ];
    if spec.surface.output_only
        && matches!(spec.walk_mask(), AttentionMask::SlidingWindow { window_size } if window_size >= 2)
    {
        u32s.push("%r_sg_cut");
    }
    let mut regs = surface::surface_registers(spec, &["0", "1"]);
    regs.extend(tma_atom_loop_registers());
    regs.extend(surface::causal_grid_remap_registers(causal_remap));
    regs.extend([
        PtxRegDecl::named(PtxType::Pred, &preds),
        PtxRegDecl::named(PtxType::B16, &["%rh_mcast"]),
        PtxRegDecl::bank(PtxType::B32, "%r_p", 4),
        PtxRegDecl::bank(PtxType::B32, "%r_ds", 4),
        PtxRegDecl::named(PtxType::B32, &["%r_tmem_dk", "%r_tmem_dst", "%r_mma_s", "%r_idesc"]),
        PtxRegDecl::named(PtxType::U32, &u32s),
        PtxRegDecl::named(PtxType::B64, &["%rd_desc_a", "%rd_desc_b"]),
        bwd_tma_u64_regs(&["%rd_dk_ptr", "%rd_dv_ptr", "%rd_ds_dq_peer", "%rd_p_peer", "%rd_vm"]),
    ]);
    regs.extend(kf_compute_f32_regs(spec.softcap, spec.keeps_tail()));

    blackwell_bwd_ptx_kernel(spec, threads_per_block, Some([2, 1, 1]), false, regs, body)
}

pub(super) fn lower_pk64(
    verified: &VerifiedAttentionProgram,
    spec: &AttentionCodegenSpec,
    pk_stages: u32,
    pk_sparse_bits: bool,
) -> PtxKernel {
    let tmem_columns = verified.tmem_columns;
    let threads_per_block = verified.threads_per_block;
    let tile_tokens = spec.tile_tokens();
    let half_tokens = tile_tokens / 2;
    let (head_cols, value_cols) = (spec.head_cols(), spec.value_cols());
    let (half_d, half_dv) = (head_cols / 2, value_cols / 2);
    let PairedKeys64SmemLayout {
        hdr: KfHeaderLayout {
            q_full_off, q_empty_off, q_col_full_off, q_col_empty_off,
            stats_full_off, stats_empty_off, tmem_slot_off, slots_off, stats_off, ..
        },
        act_full_off, act_empty_off, stage_kidx_off, q_bits_off,
        q_row_bytes, half_stage_bytes, ..
    } = paired_keys64_smem_layout(
        head_cols, value_cols, pk_stages, pk_sparse_bits, tile_tokens, verified.max_smem_bytes,
    )
    .expect("legalized Tcgen05PairedKeys64 SMEM fits");
    let k_off = verified.req_offset(verified.handles.k_region);
    let v_off = verified.req_offset(verified.handles.v_region);
    let p_t_off = verified.req_offset(verified.handles.p_region);
    let q_slots_off = verified.req_offset(verified.handles.q_region);
    let q_col_slots_off = verified.req_offset(verified.handles.q_col_region);
    let k_bytes = align_up(64 * head_cols * 2, 1024);
    let v_bytes = align_up(64 * value_cols * 2, 1024);

    // Header mbarriers inside `[0 .. tmem_slot_off)` + Layout B TMEM offsets (`dK | dV | Turn 0 | Turn 1`).
    // When `pk_stages == 2`, `stage == turn` on every tile, so `s_full[turn]` directly serves as
    // `Q_row/dO_row`'s empty barrier (`Warp 8`) and `p_empty[turn]` directly serves as `Q_col/dO_col`'s
    // empty barrier (`Warp 10`), cutting Warp 9 from 4 `tcgen05.commit` (`UTCBAR`) per tile down to 2.
    let (kv_bar, dk_done_bar, s_full_off, p_full_off, p_empty_off) = (0u32, 8u32, 16u32, 32u32, 48u32);
    let share_empty_bars = pk_stages == 2;
    let q_row_empty_bar = if share_empty_bars { s_full_off } else { q_empty_off };
    let q_col_empty_bar = if share_empty_bars { p_empty_off } else { q_col_empty_off };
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
        emit_tcgen05_pair_gemm_mma_only(body, 64, value_cols, false, false, ("%r_smem32", v_off), (do_reg, 0), (s_tmem, 32), "%p_acc_zero");
        cute::emit_tcgen05_commit(body, 2, None, s_bar, Some("%rh_mcast"));
        if share_empty_bars {
            return;
        }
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
            format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {}], 8;", p_full_off + 8 * t),
            format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {}], 1;", p_empty_off + 8 * t),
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
            format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {}], 1;", q_col_full_off + 8 * st),
            format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {}], 1;", stats_full_off + 8 * st),
            format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {}], 4;", stats_empty_off + 8 * st),
        ]);
        if !share_empty_bars {
            body.extend([
                format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {}], 1;", q_empty_off + 8 * st),
                format!("@%p_w0 mbarrier.init.shared::cta.b64 [%r_smem32 + {}], 1;", q_col_empty_off + 8 * st),
            ]);
        }
    }
    emit_pair_tmem_alloc_and_sync(&mut body, "L_PK64_AFTER_ALLOC", tmem_slot_off, tmem_columns);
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
    let emit_pk64_load_row_tma = |body: &mut Vec<String>| {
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
    };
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
                format!("add.u32 %r_bar, %r_bar, {q_row_empty_bar};"),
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
            ]);
            emit_pk64_load_row_tma(body);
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
        emit_kf_ring_loop(&mut body, spec, (walk_order, pk_stages), "PK64_LD_R", "L_PK64_ROLE_EXIT", (q_row_empty_bar, true), emit_pk64_load_row_tma);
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
        emit_sparse_consumer_loop(&mut body, "LD_C", (q_col_empty_bar, true), &mut emit_col_tma);
    } else {
        emit_kf_ring_loop(&mut body, spec, (walk_order, pk_stages), "PK64_LD_C", "L_PK64_ROLE_EXIT", (q_col_empty_bar, true), emit_col_tma);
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
    emit_tcgen05_pair_gemm_mma_only(&mut body, head_cols, 64, false, true, ("%r_p_addr", 8192), ("%r_q_col_addr", 0), ("%r_tmem_dk", 0), "%p_acc_kv");
    body.push("setp.eq.u32 %p_acc_kv, %r_tid, %r_tid;".into());
    if pk_sparse_bits {
        if !share_empty_bars {
            body.extend([
                "mad.lo.u32 %r_bar, %r_stage, 8, %r_smem32;".into(),
                format!("add.u32 %r_bar, %r_bar, {q_col_empty_off};"),
            ]);
            cute::emit_tcgen05_commit(&mut body, 2, None, "%r_bar", Some("%rh_mcast"));
        }
        body.extend([
            "mad.lo.u32 %r_bar, %r_turn, 8, %r_smem32;".into(),
            format!("add.u32 %r_bar, %r_bar, {p_empty_off};"),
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
        if !share_empty_bars {
            body.extend([
                format!("add.u32 %r_step_a, %r_kidx, {pk_stages};"),
                "setp.lt.u32 %p_refill, %r_step_a, %r_tiles;".into(),
                "@!%p_refill bra L_PK64_MMA_QE_SKIP;".into(),
                "mad.lo.u32 %r_bar, %r_stage, 8, %r_smem32;".into(),
                format!("add.u32 %r_bar, %r_bar, {q_col_empty_off};"),
            ]);
            cute::emit_tcgen05_commit(&mut body, 2, None, "%r_bar", Some("%rh_mcast"));
            body.push("L_PK64_MMA_QE_SKIP:".into());
        }
        body.extend([
            "add.u32 %r_step_a, %r_kidx, 2;".into(),
            "setp.lt.u32 %p_refill, %r_step_a, %r_tiles;".into(),
            "@!%p_refill bra L_PK64_MMA_PE_SKIP;".into(),
            "mad.lo.u32 %r_bar, %r_turn, 8, %r_smem32;".into(),
            format!("add.u32 %r_bar, %r_bar, {p_empty_off};"),
        ]);
        cute::emit_tcgen05_commit(&mut body, 2, None, "%r_bar", Some("%rh_mcast"));
        body.extend([
            "L_PK64_MMA_PE_SKIP:".into(),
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
    ]);
    emit_pair_64q_comp_setup(&mut body, spec);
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
    emit_pair_64q_comp_chunks(
        &mut body,
        spec,
        ex2,
        "PK64",
        |body| {
            // Defer `p_empty[turn]` wait until right before the first `P`/`dS` SMEM store so
            // `tcgen05.ld` + stats preload + first-chunk softmax ALU overlap behind `dV`/`dK` MMA.
            body.extend([
                format!("setp.lt.u32 %p_first_round, {first_round_cnt}, 2;"),
                "@%p_first_round bra L_PK64_COMP_P_FREE;".into(),
                "mad.lo.u32 %r_bar, %r_turn, 8, %r_smem32;".into(),
                format!("add.u32 %r_bar, %r_bar, {p_empty_off};"),
                "xor.b32 %r_parity, %r_tpar, 1;".into(),
            ]);
            wait_bar(body, "%r_bar", "%r_parity", true, "COMP_PE");
            body.extend([
                "fence.proxy.async.shared::cta;".into(),
                "L_PK64_COMP_P_FREE:".into(),
            ]);
        },
        |body, swz_reg| {
            body.extend([
                format!("add.u32 %r_p_off, %r_p_st_base, {swz_reg};"),
                "st.shared.v4.b32 [%r_p_off], {%r_p0, %r_p1, %r_p2, %r_p3};".into(),
                "st.shared.v4.b32 [%r_p_off + 8192], {%r_ds0, %r_ds1, %r_ds2, %r_ds3};".into(),
            ]);
        },
    );
    // Publish local `P_t`/`dS_t` + fenced TMEM reads via PTX 8.6+ directional restricted proxy
    // release + `.relaxed.cluster` arrival (`MEMBAR.ALL.CTA; FENCE.VIEW.ASYNC.S; SYNCS.ARRIVE.RED`,
    // zero `MEMBAR.ALL.GPU` draining in-flight TMA copies), then release `stats_empty`.
    body.extend([
        "tcgen05.fence::before_thread_sync;".into(),
        "bar.warp.sync 0xffffffff;".into(),
        "@!%p_l0 bra L_PK64_COMP_NEXT;".into(),
        "fence.proxy.async::generic.release.sync_restrict::shared::cta.cluster;".into(),
        "mad.lo.u32 %r_bar, %r_turn, 8, %r_smem32;".into(),
        format!("add.u32 %r_bar, %r_bar, {p_full_off};"),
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

