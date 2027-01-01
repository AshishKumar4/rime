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
    super::ops::emit_dq_query_row_stats_load(&mut body, spec, "L_DQ_ROW_LOADED");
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

