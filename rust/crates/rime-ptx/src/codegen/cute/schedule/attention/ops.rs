//! Pure single-operation attention lowering helpers invoked directly by `cute::schedule`'s
//! `lower_tiled_schedule` operation walker.
//!
//! Strictly single-op (NO family dispatchers, NO shadow verifiers, NO whole-kernel builders):
//! every control-flow edge, barrier, ring cursor, SMEM offset, and TMEM column comes directly from
//! the verified `TiledProgram` walked by `lower_tiled_schedule`.

use rime_schedule::ir::{RoleKind, Scope};
use rime_schedule::tile_graph::{
    AttentionCopyKind, AttentionStatsKind, LoopDomain, LoopWalkOrder, ReduceKind,
};

use super::super::tma_ring::{RingBinding, TmaViewPlan, emit_ring_cursor, emit_ring_stage_offset};
use super::super::{AttentionViewCoordRole, RoleCtx, ScheduleLowerError, TmemSlice};
use super as tc;
use crate::codegen::attention::bwd::*;
use crate::codegen::attention::surface::{self, Side};
use crate::codegen::attention::{self as attn, AttentionCodegenSpec, AttentionMask, lanes_of_four};
use crate::codegen::cute;
use crate::codegen::ir::{MmaDType, PtxRegDecl, PtxType};
use crate::codegen::tma::{
    TmaCopy, emit_elected_tma_issue, emit_tma_tile_atoms_offset, tma_atom_loop_registers,
};

/// Auxiliary SMEM scratch layout for attention kernels lowered via `lower_tiled_schedule`.
/// Derived strictly from the resolved SMEM offset of the `aux_smem_view` in `SmemStorage`:
/// - `[aux_off .. aux_off + 12)`: `stage_kv[3]` (`u32` active KV origin per K-ring stage when sparse)
/// - `[aux_off + 12 .. aux_off + 16)`: `s_kv` (`u32` active KV origin broadcast from MMA -> compute)
/// - `[aux_off + 16 ..)`: `BwdSkipSmem` (`slots_off = aux_off + 16`, 16B-aligned for `key_ids` v4)
#[derive(Debug, Clone, Copy)]
pub(crate) struct AttentionAuxSmem {
    pub(crate) stage_kv_off: u32,
    pub(crate) s_kv_off: u32,
    pub(crate) slots_off: u32,
}

impl AttentionAuxSmem {
    pub(crate) const fn at(base_off: u32) -> Self {
        Self {
            stage_kv_off: base_off,
            s_kv_off: base_off + 12,
            slots_off: base_off + 16,
        }
    }

    /// Required byte extent for the `aux_smem_view` declared in `TiledProgram`.
    pub(crate) fn required_bytes(spec: &AttentionCodegenSpec, threads: u32) -> u32 {
        let skip = BwdSkipSmem::of(spec, 16, threads);
        let slots_end = 16u32.saturating_add(8 * (threads / 32));
        let needs_key_ids = spec.surface.spans.is_some_and(|s| s.ids) && bwd_uses_fast_vis(spec);
        let end = if needs_key_ids {
            skip.key_ids_off.saturating_add(4u32.saturating_mul(spec.block_kv))
        } else {
            slots_end
        };
        crate::codegen::ir::align_up(end.max(32), 16)
    }
}

/// Emits the CTA-uniform attention prologue right after `BarrierInit` + `TmemAlloc` and BEFORE
/// `setmaxnreg` warpgroup dispatch: initializes `%r_smem32`, `%r_warp`, `%r_lane`, `%p_l0`,
/// tile coordinates (`%r_q`, `%r_q0`, `%r_bid_bh`, `%r_bid_kv`, `%r_q_head`, `%r_kv_head`),
/// surface setup, and `%r_tiles` (`emit_tile_count`).
pub(crate) fn emit_attention_prologue(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    threads: u32,
    aux_off: u32,
) {
    let aux = AttentionAuxSmem::at(aux_off);
    body.extend([
        "mov.u32 %r_smem32, %r_smem;".into(),
        "shr.u32 %r_warp, %r_tid, 5;".into(),
        "and.b32 %r_lane, %r_tid, 31;".into(),
        "setp.eq.u32 %p_l0, %r_lane, 0;".into(),
    ]);
    match spec.direction {
        attn::AttentionDirection::BackwardDq => {
            let dq_causal_remap =
                spec.walk_mask() == AttentionMask::Causal && spec.surface.spans.is_none();
            if dq_causal_remap {
                body.push("ld.param.u32 %r_seq_kv, [seq_kv];".into());
                surface::emit_causal_tile_outer_remap_banded(
                    body,
                    1,
                    1,
                    true,
                    "%r_q",
                    dq_causal_l2_band(spec),
                );
                body.push(format!("mul.lo.u32 %r_q, %r_q, {};", spec.tile_tokens()));
            } else {
                emit_bwd_dq_q_origin(body, spec);
            }
            emit_bwd_tma_params(body);
            if dq_causal_remap {
                surface::emit_query_heads_on(body, spec, "%r_cg_y", "%r_cg_z");
            } else {
                surface::emit_query_heads(body, spec);
            }
            surface::emit_surface_setup(body, spec);
            emit_tile_count(body, spec, threads, aux.slots_off);
        }
        attn::AttentionDirection::BackwardDkvDq => {
            let (_, causal_remap, _) = kf_loop_mode(spec);
            body.extend([
                "ld.param.u32 %r_seq_q, [seq_q];".into(),
                "ld.param.u32 %r_seq_kv, [seq_kv];".into(),
            ]);
            emit_bwd_kv_grid_and_heads(body, spec, causal_remap, spec.block_kv);
            emit_tile_count(body, spec, threads, aux.slots_off);
        }
        attn::AttentionDirection::Forward => {}
    }
}

/// Emits per-role constant & per-query-row statistics setup on entry to a consumer role executing
/// `ReduceKind::SoftmaxBwdDsOnly` (runs once per CTA before the KV loop).
pub(crate) fn emit_dq_compute_role_setup(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    span_start: u32,
) {
    if span_start == 0 {
        body.push("mov.u32 %r_local_q, %r_tid;".into());
    } else {
        body.push(format!("sub.u32 %r_local_q, %r_tid, {span_start};"));
    }
    body.extend([
        "and.b32 %r_wq, %r_warp, 3;".into(),
        "shl.b32 %r_tmem_row, %r_wq, 21;".into(),
        "setp.eq.u32 %p_active_q, %r_tid, %r_tid;".into(),
    ]);
    emit_d_rows_base(body, spec);
    emit_dq_query_row_stats_load(body, spec, "L_TDQ_ROW_LD");
    emit_normalize_lse(body, "%f_lse", "%p_m2");
    emit_gradient_row(body, spec, "0", "%r_q_tok", "TDQ");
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
}

/// Emits per-role constant & TMEM row setup on entry to the 256t compute role (`WG0 + WG1`)
/// executing keys-first `SoftmaxBwdProbs` / `SoftmaxBwdFromProbs` / `SoftmaxBwdJoint`.
pub(crate) fn emit_128_comp_role_setup(body: &mut Vec<String>, spec: &AttentionCodegenSpec) {
    body.extend([
        "and.b32 %r_sm_tid, %r_tid, 127;".into(),
        "and.b32 %r_wq, %r_warp, 3;".into(),
        "setp.ge.u32 %p_is_wg1, %r_warp, 4;".into(),
        "selp.u32 %r_wg_q_off, 64, 0, %p_is_wg1;".into(),
        "shl.b32 %r_tmem_row, %r_wq, 21;".into(),
        "add.u32 %r_kv_tok, %r_kv_base, %r_sm_tid;".into(),
        "setp.lt.u32 %p_in_kv, %r_kv_tok, %r_seq_kv;".into(),
        "ld.param.f32 %f_scale, [scale_log2e];".into(),
        format!("mul.f32 %f_scale_ln, %f_scale, 0f{:08X};", std::f32::consts::LN_2.to_bits()),
        "mov.b64 %rd_scale2, {%f_scale, %f_scale};".into(),
        "mov.b64 %rd_scale_ln2, {%f_scale_ln, %f_scale_ln};".into(),
    ]);
    emit_softcap_constants(body, spec);
    if spec.surface.output_only {
        body.push("setp.le.u32 %p_kv_le1, %r_seq_kv, 1;".into());
        if let AttentionMask::SlidingWindow { window_size } = spec.walk_mask()
            && window_size >= 2
        {
            body.push(format!("add.u32 %r_sg_cut, %r_seq_kv, {};", window_size - 1));
        }
    }
}

/// Emits per-role setup for the 128t `dS/dQ` TMEM->SMEM drainer role (`WG2`).
pub(crate) fn emit_128_dsdq_role_setup(body: &mut Vec<String>) {
    body.extend([
        "and.b32 %r_sm_tid, %r_tid, 127;".into(),
        "and.b32 %r_wq, %r_warp, 3;".into(),
        "shl.b32 %r_tmem_row, %r_wq, 21;".into(),
        "and.b32 %r_row_swz, %r_sm_tid, 7;".into(),
        "shl.b32 %r_row_swz, %r_row_swz, 4;".into(),
    ]);
}

/// Emits per-role base pointer loads for the 32t stats stager role (`Warp 15`).
pub(crate) fn emit_128_stats_role_setup(body: &mut Vec<String>, spec: &AttentionCodegenSpec) {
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

/// Loads one query row's `LSE`, `D`, and optional `lse_tail` for `BackwardDq` compute warps.
pub(crate) fn emit_dq_query_row_stats_load(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    done_lbl: &str,
) {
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
    body.extend([
        "add.u64 %rd_ptr, %rd_lse_base, %rd_off;".into(),
        "ld.global.f32 %f_lse, [%rd_ptr];".into(),
    ]);
    emit_d_row_load(body, spec, "%f_drow");
    surface::emit_lse_tail_load(body, spec, "0");
    body.push(format!("{done_lbl}:"));
}

/// Checks whether ANY query row in the current tile has a non-zero sparse bit for the 64-key tile
/// starting at `kv_reg`, returning the warp-uniform predicate in `%p_bt`.
pub(crate) fn emit_dq_check_kv_tile_bits(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    kv_reg: &str,
) {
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
            "add.u64 %rd_bt_ptr, %rd_bt_ptr, %rd_sf_bits;".into(),
        ]);
        for w in 0..2u32 {
            body.extend([
                if w == 0 {
                    "mov.u32 %r_bt_t, %r_bt_w0;".into()
                } else {
                    "add.u32 %r_bt_t, %r_bt_w0, 1;".into()
                },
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

/// Emits the dynamic `LoopDomain` loop header (`LoopStart`) for runtime-bounded attention loops.
/// Separates accepted ordinal (`%rd_lp{depth}`) from candidate tile index (`%r_kidx`) and physical
/// origin (`%r_kv_base` / `%r_q`) when `dom.sparse_bits` is set.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_attention_loop_start(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    dom: LoopDomain,
    role_kind: RoleKind,
    loop_id: usize,
    depth: u32,
) {
    body.push(format!("mov.u64 %rd_lp{depth}, 0;"));
    if dom.sparse_bits {
        match role_kind {
            RoleKind::Producer => {
                body.extend([
                    "mov.u32 %r_kidx, 0;".into(),
                    format!("L_LP_{loop_id}:"),
                    "setp.ge.u32 %p_done, %r_kidx, %r_tiles;".into(),
                    format!("@%p_done bra L_LPE_{loop_id};"),
                    format!("mad.lo.u32 %r_kv_base, %r_kidx, {}, %r_q0;", dom.tile_step),
                ]);
                emit_dq_check_kv_tile_bits(body, spec, "%r_kv_base");
                body.push(format!("@!%p_bt bra L_LP_CONT_{loop_id};"));
            }
            _ => {
                body.push(format!("L_LP_{loop_id}:"));
            }
        }
        return;
    }
    body.extend([
        format!("L_LP_{loop_id}:"),
        format!("cvt.u32.u64 %r_kidx, %rd_lp{depth};"),
        "setp.ge.u32 %p_done, %r_kidx, %r_tiles;".into(),
        format!("@%p_done bra L_LPE_{loop_id};"),
    ]);
    if spec.walks_keys() {
        body.push(format!("mad.lo.u32 %r_kv_base, %r_kidx, {}, %r_q0;", dom.tile_step));
    } else {
        let walk_order = match dom.walk_order {
            LoopWalkOrder::Forward => TileWalkOrder::Forward,
            LoopWalkOrder::CyclicFull => TileWalkOrder::CyclicFull,
            LoopWalkOrder::ReverseCausal => TileWalkOrder::ReverseCausal,
        };
        emit_tile_origin_order(body, spec, "%r_kidx", ("%r_q", "%r_bid_bh", "%r_q_head"), None, walk_order);
    }
}

/// Emits the dynamic `LoopDomain` loop backedge (`LoopEnd`) and optional producer sparse sentinel.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_attention_loop_end(
    body: &mut Vec<String>,
    dom: LoopDomain,
    role_kind: RoleKind,
    loop_id: usize,
    depth: u32,
    sparse_prod_sentinel: Option<(u32, u32, u32, u32)>,
) {
    if dom.sparse_bits && role_kind == RoleKind::Producer {
        body.extend([
            format!("add.u64 %rd_lp{depth}, %rd_lp{depth}, 1;"),
            format!("L_LP_CONT_{loop_id}:"),
            "add.u32 %r_kidx, %r_kidx, 1;".into(),
            format!("bra L_LP_{loop_id};"),
            format!("L_LPE_{loop_id}:"),
        ]);
        if let Some((stages, k_full_off, k_empty_off, aux_off)) = sparse_prod_sentinel {
            let aux = AttentionAuxSmem::at(aux_off);
            let l_sent_go = format!("L_SENT_GO_{loop_id}");
            let l_sent_done = format!("L_SENT_DONE_{loop_id}");
            body.extend([
                format!("setp.lt.u64 %p_rskip, %rd_lp{depth}, {stages};"),
                format!("@%p_rskip bra {l_sent_go};"),
            ]);
            emit_ring_cursor(body, depth as u8, 0, stages, 0, 1);
            body.extend([
                format!("mad.lo.u32 %r_bar, %r_rslot, 8, {k_empty_off};"),
                "add.u32 %r_bar, %r_bar, %r_smem;".into(),
            ]);
            tc::emit_mbar_wait(body, &format!("L_SENT_W_{loop_id}"), "%p_wait", "%r_bar", "%r_rpar", Scope::Cta);
            body.push(format!("{l_sent_go}:"));
            emit_ring_cursor(body, depth as u8, 0, stages, 0, 0);
            body.extend([
                format!("@!%p_l0 bra {l_sent_done};"),
                "shl.b32 %r_step_a, %r_rslot, 2;".into(),
                "add.u32 %r_step_a, %r_step_a, %r_smem;".into(),
                format!("st.shared.u32 [%r_step_a + {}], 0xFFFFFFFF;", aux.stage_kv_off),
                format!("mad.lo.u32 %r_bar, %r_rslot, 8, {k_full_off};"),
                "add.u32 %r_bar, %r_bar, %r_smem;".into(),
                "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into(),
                format!("{l_sent_done}:"),
            ]);
        }
        return;
    }
    body.extend([
        format!("add.u64 %rd_lp{depth}, %rd_lp{depth}, 1;"),
        format!("bra L_LP_{loop_id};"),
        format!("L_LPE_{loop_id}:"),
    ]);
}

/// Emits producer-side `stage_kv[slot] = %r_kv_base` write right after `RingAcquire(r_k, prod)`
/// so downstream MMA and compute roles recover the exact active KV tile origin under `sparse_bits`.
pub(crate) fn emit_sparse_stage_kv_write(
    body: &mut Vec<String>,
    depth: u8,
    stages: u32,
    aux_off: u32,
) {
    let aux = AttentionAuxSmem::at(aux_off);
    emit_ring_cursor(body, depth, 0, stages, 0, 0);
    body.extend([
        "shl.b32 %r_step_a, %r_rslot, 2;".into(),
        "add.u32 %r_step_a, %r_step_a, %r_smem;".into(),
        format!("@%p_l0 st.shared.u32 [%r_step_a + {}], %r_kv_base;", aux.stage_kv_off),
        "bar.warp.sync 0xffffffff;".into(),
    ]);
}

/// Emits MMA-role sparse sentinel read (`stage_kv[slot] -> s_kv`, arrive `s_full`, and break to
/// `L_LPE_{loop_id}` with sentinel arrivals on `s_full` + `dp_full` when `0xFFFFFFFF`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_sparse_mma_kv_handoff(
    body: &mut Vec<String>,
    op_idx: usize,
    loop_id: usize,
    depth: u8,
    stages: u32,
    aux_off: u32,
    s_full_off: u32,
    dp_full_off: u32,
) {
    let aux = AttentionAuxSmem::at(aux_off);
    let l_go = format!("L_SP_MMA_GO_{op_idx}");
    emit_ring_cursor(body, depth, 0, stages, 0, 0);
    body.extend([
        "shl.b32 %r_step_a, %r_rslot, 2;".into(),
        "add.u32 %r_step_a, %r_step_a, %r_smem;".into(),
        format!("ld.shared.u32 %r_kv_base, [%r_step_a + {}];", aux.stage_kv_off),
        format!("@%p_mma st.shared.u32 [%r_smem + {}], %r_kv_base;", aux.s_kv_off),
        "bar.warp.sync 0xffffffff;".into(),
        format!("@%p_mma mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_smem + {s_full_off}];"),
        "setp.eq.u32 %p_done, %r_kv_base, 0xFFFFFFFF;".into(),
        format!("@!%p_done bra {l_go};"),
        format!("@%p_mma mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_smem + {s_full_off}];"),
        format!("@%p_mma mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_smem + {dp_full_off}];"),
        format!("bra L_LPE_{loop_id};"),
        format!("{l_go}:"),
    ]);
}

/// Emits compute-role sparse sentinel check (`s_kv == 0xFFFFFFFF -> bra L_LPE_{loop_id}`).
pub(crate) fn emit_sparse_compute_kv_check(body: &mut Vec<String>, loop_id: usize, aux_off: u32) {
    let aux = AttentionAuxSmem::at(aux_off);
    body.extend([
        format!("ld.shared.u32 %r_kv_base, [%r_smem + {}];", aux.s_kv_off),
        "setp.eq.u32 %p_done, %r_kv_base, 0xFFFFFFFF;".into(),
        format!("@%p_done bra L_LPE_{loop_id};"),
    ]);
}

/// Lowers ONE `ScheduleOp::AsyncCopy` carrying `TmaTransfer` for an externally-bound attention view
/// (`tmap_q`, `tmap_do`, `tmap_k`, `tmap_v`, `tmap_dq`), honoring BHSD, BSHD, and packed-head BSHD
/// TMA layouts with SMEM base & barrier addresses supplied directly by `lower_tiled_schedule`.
#[allow(clippy::too_many_arguments)]
pub(in crate::codegen::cute::schedule) fn emit_attention_tma_load(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    role_ctx: RoleCtx,
    op_idx: usize,
    param_name: &str,
    coord_role: AttentionViewCoordRole,
    vp: &TmaViewPlan,
    ring_base: u32,
    bps: u32,
    view_base_in_stage: u32,
    bar_base_off: u32,
    static_slot: u32,
    stages: u32,
    dyn_depth: Option<u8>,
) -> Result<(), ScheduleLowerError> {
    let single_warp = role_ctx.span.threads == 32;
    let (is_q, row_reg, bh_reg, head_reg) = match coord_role {
        AttentionViewCoordRole::QueryTile => (true, "%r_q", "%r_bid_bh", "%r_q_head"),
        AttentionViewCoordRole::KeyValueTile => (false, "%r_kv_base", "%r_bid_kv", "%r_kv_head"),
        _ => {
            return Err(ScheduleLowerError::UnsupportedFeature(format!(
                "op {op_idx}: unsupported attention TMA load coord_role {coord_role:?}"
            )));
        }
    };
    if let Some(depth) = dyn_depth {
        emit_ring_cursor(body, depth, static_slot, stages, 0, 0);
        body.push(format!(
            "mad.lo.u32 %r_tma_dst, %r_rslot, {bps}, {};",
            ring_base + view_base_in_stage
        ));
        body.push("add.u32 %r_tma_dst, %r_tma_dst, %r_smem;".into());
        body.push(format!("mad.lo.u32 %r_bar, %r_rslot, 8, {bar_base_off};"));
        body.push("add.u32 %r_bar, %r_bar, %r_smem;".into());
    } else {
        body.push(format!(
            "add.u32 %r_tma_dst, %r_smem, {};",
            ring_base + static_slot * bps + view_base_in_stage
        ));
        body.push(format!("add.u32 %r_bar, %r_smem, {};", bar_base_off + static_slot * 8));
    }
    let mma_dt = match vp.data_type {
        crate::codegen::tma::TmaDataType::BFloat16 => MmaDType::Bf16,
        crate::codegen::tma::TmaDataType::Float16 => MmaDType::F16,
        _ => {
            return Err(ScheduleLowerError::UnsupportedFeature(format!(
                "op {op_idx}: attention TMA load requires BF16/F16, got {:?}",
                vp.data_type
            )));
        }
    };
    let done = format!("L_ATMA_LD_{op_idx}");
    emit_elected_tma_issue(body, "%p_tma", &done, single_warp, |b| {
        emit_tma_desc(b, "%rd_tma_tmp", param_name);
        emit_bwd_tma_load(
            b,
            spec,
            is_q,
            mma_dt,
            vp.inner_elems,
            vp.outer_rows,
            "%r_tma_dst",
            "%rd_tma_tmp",
            (row_reg, bh_reg, head_reg),
            "%r_bar",
        );
    });
    Ok(())
}

/// Lowers ONE `ScheduleOp::AsyncCopy` carrying `TileOpAttachment::TmaTransfer` (`Smem -> Gmem`)
/// for an externally-bound attention `dQ` TMA `ReduceAdd` panel.
#[allow(clippy::too_many_arguments)]
pub(in crate::codegen::cute::schedule) fn emit_attention_tma_reduce_panel(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    role_ctx: RoleCtx,
    op_idx: usize,
    param_name: &str,
    row_offset: u32,
    vp: &TmaViewPlan,
    smem_src_off: u32,
    defer_wait: bool,
) -> Result<(), ScheduleLowerError> {
    let single_warp = role_ctx.span.threads == 32;
    let done = format!("L_ATMA_RDQ_{op_idx}");
    body.push(format!("add.u32 %r_tma_dst, %r_smem, {smem_src_off};"));
    let row_reg = if row_offset == 0 {
        "%r_q"
    } else {
        body.push(format!("add.u32 %r_q_tok, %r_q, {row_offset};"));
        "%r_q_tok"
    };
    emit_elected_tma_issue(body, "%p_tma", &done, single_warp, |b| {
        emit_tma_desc(b, "%rd_tma_tmp", param_name);
        emit_tma_tile_atoms_offset(
            b,
            MmaDType::Tf32,
            vp.swizzle,
            vp.inner_elems,
            (vp.outer_rows, vp.outer_rows, vp.outer_rows),
            "%r_tma_dst",
            "%rd_tma_tmp",
            None,
            &format!("P{op_idx}"),
            surface::tile_rows(spec, row_reg, "%r_bid_bh", "%r_q_head"),
            TmaCopy::ReduceAdd,
        );
        b.push("cp.async.bulk.commit_group;".into());
        if !defer_wait {
            b.push("cp.async.bulk.wait_group.read 0;".into());
        }
    });
    Ok(())
}

/// Lowers ONE `ScheduleOp::AsyncCopy` carrying `TileOpAttachment::AttentionCopy { kind, .. }`.
#[allow(clippy::too_many_arguments)]
pub(in crate::codegen::cute::schedule) fn emit_attention_copy(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    kind: AttentionCopyKind,
    op_idx: usize,
    role_ctx: RoleCtx,
    src_smem_off: Option<u32>,
    dst_smem_off: Option<u32>,
    dst_ring: Option<RingBinding>,
    panel1_smem_off: Option<u32>,
    tmem_slice: Option<&TmemSlice>,
    loop_depth_for_acc: Option<usize>,
) -> Result<(), ScheduleLowerError> {
    let head_cols = spec.head_cols();
    match kind {
        AttentionCopyKind::SmemB128ToTmem => {
            let src_off = src_smem_off.ok_or_else(|| {
                ScheduleLowerError::Emit("SmemB128ToTmem requires SMEM src offset".into())
            })?;
            let dst_col = tmem_slice
                .ok_or_else(|| ScheduleLowerError::Emit("SmemB128ToTmem requires TMEM dst slice".into()))?
                .start;
            let r_p32: Vec<String> = (0..32u32).map(|i| format!("%r_p{i}")).collect();
            let r_p32_ref: Vec<&str> = r_p32.iter().map(String::as_str).collect();
            body.extend([
                "mad.lo.u32 %r_do_addr, %r_local_q, 128, %r_smem;".into(),
                format!("add.u32 %r_do_addr, %r_do_addr, {src_off};"),
                "and.b32 %r_swz, %r_local_q, 7;".into(),
                "shl.b32 %r_swz, %r_swz, 4;".into(),
                format!("add.u32 %r_tmem_do_row, %r_tmem_row, %r_tmem;"),
                format!("add.u32 %r_tmem_do_row, %r_tmem_do_row, {dst_col};"),
            ]);
            for atom in 0..(head_cols / 64) {
                if atom > 0 {
                    cute::emit_tcgen05_wait_st(body);
                }
                tc::emit_b128_smem_v4_row_io(
                    body,
                    "%r_do_addr",
                    "%r_swz",
                    "%r_step_a",
                    "%r_p_off",
                    atom * 16_384,
                    "%r_p",
                    0,
                    "b32",
                    true,
                );
                body.push(format!("add.u32 %r_tmem_col, %r_tmem_do_row, {};", atom * 32));
                cute::emit_tcgen05_st(body, cute::Tcgen05LdShape::S32x32b, "%r_tmem_col", &r_p32_ref);
            }
            cute::emit_tcgen05_wait_st(body);
            Ok(())
        }
        AttentionCopyKind::TmemToSmemXor => {
            let src_col = tmem_slice
                .ok_or_else(|| ScheduleLowerError::Emit("TmemToSmemXor requires TMEM src slice".into()))?
                .start;
            let dst_off = dst_smem_off.ok_or_else(|| {
                ScheduleLowerError::Emit("TmemToSmemXor requires SMEM dst offset".into())
            })?;
            let pitch = 4 * head_cols;
            if let Some(d) = loop_depth_for_acc {
                body.push(format!("setp.ne.u64 %p_acc_dq, %rd_lp{d}, 0;"));
            } else {
                body.push("setp.eq.u32 %p_acc_dq, %r_tid, %r_tid;".into());
            }
            body.extend([
                "fence.proxy.async.shared::cta;".into(),
                "add.u32 %r_tmem_dq_row, %r_tmem_row, %r_tmem;".into(),
                format!("add.u32 %r_tmem_dq_row, %r_tmem_dq_row, {src_col};"),
                format!("add.u32 %r_go_stage, %r_smem, {dst_off};"),
                format!("mad.lo.u32 %r_go_row0, %r_local_q, {pitch}, %r_go_stage;"),
                "and.b32 %r_swz, %r_local_q, 7;".into(),
                "shl.b32 %r_swz, %r_swz, 4;".into(),
            ]);
            let _ = emit_tmem_double_buf_drain(
                body,
                "%r_tmem_dq_row",
                (0, head_cols, 32),
                [("%f_s", 0), ("%f_dp", 0)],
                Some("%p_acc_dq"),
                &format!("TDQ_EP_{op_idx}"),
                |b, col_base, step, (bank, off), _| {
                    for c in (0..step).step_by(4) {
                        let byte_off = 4 * (col_base + c);
                        b.extend([
                            format!("xor.b32 %r_go_t, %r_swz, {byte_off};"),
                            "add.u32 %r_go_t, %r_go_row0, %r_go_t;".into(),
                            format!("st.shared.v4.f32 [%r_go_t], {};", lanes_of_four(bank, off + c)),
                        ]);
                    }
                },
                |b, _| {
                    b.extend((0..4).map(|c| format!("mov.f32 %f_s{c}, 0f00000000;")));
                    for col in (0..head_cols).step_by(4) {
                        let byte_off = 4 * col;
                        b.extend([
                            format!("xor.b32 %r_go_t, %r_swz, {byte_off};"),
                            "add.u32 %r_go_t, %r_go_row0, %r_go_t;".into(),
                            "st.shared.v4.f32 [%r_go_t], {%f_s0, %f_s1, %f_s2, %f_s3};".into(),
                        ]);
                    }
                },
            );
            Ok(())
        }
        AttentionCopyKind::SmemXorToGmem => {
            let src_off = src_smem_off.ok_or_else(|| {
                ScheduleLowerError::Emit("SmemXorToGmem requires SMEM src offset".into())
            })?;
            body.push(format!("add.u32 %r_go_stage, %r_smem, {src_off};"));
            let bar_id = role_ctx.idx + 1;
            let bar_inst = format!("barrier.sync {bar_id}, {};", role_ctx.span.threads);
            emit_dq_base(body, spec);
            emit_staged_grads_bar(
                body,
                spec,
                Side::Query,
                ("%rd_dq_base", "%r_q", "%r_bid_bh", "%r_q_head"),
                spec.block_q,
                role_ctx.span.threads,
                &bar_inst,
                true,
            );
            Ok(())
        }
        AttentionCopyKind::GmemStatsToSmem { kind: st_kind } => {
            let base_reg = match st_kind {
                AttentionStatsKind::Lse => "%rd_lse_base",
                AttentionStatsKind::LseTail => "%rd_lse_tail",
                AttentionStatsKind::Delta => "%rd_drow_base",
            };
            let static_off = dst_ring.map_or(dst_smem_off.unwrap_or(0), |rb| rb.static_off);
            for chunk in 0..4u32 {
                body.push("add.u32 %r_q_tok, %r_q, %r_lane;".into());
                if chunk > 0 {
                    body.push(format!("add.u32 %r_q_tok, %r_q_tok, {};", chunk * 32));
                }
                body.extend([
                    "setp.lt.u32 %p_in_q, %r_q_tok, %r_seq_q;".into(),
                    format!("mov.f32 %f_st_v{chunk}, 0f00000000;"),
                    format!("@!%p_in_q bra L_ST_{op_idx}_SK_{chunk};"),
                ]);
                surface::emit_stats_row_offset(body, ("%r_bid_bh", "%r_q_tok"), "%rd_tmp");
                body.extend([
                    format!("add.u64 %rd_ptr, {base_reg}, %rd_off;"),
                    format!("ld.global.f32 %f_st_v{chunk}, [%rd_ptr];"),
                    format!("L_ST_{op_idx}_SK_{chunk}:"),
                ]);
            }
            for chunk in 0..4u32 {
                if st_kind == AttentionStatsKind::Lse {
                    emit_normalize_lse(body, &format!("%f_st_v{chunk}"), "%p_m2");
                }
                body.push(format!("neg.f32 %f_st_v{chunk}, %f_st_v{chunk};"));
            }
            body.push("shl.b32 %r_step_a, %r_lane, 2;".into());
            if let Some(rb) = dst_ring
                && rb.dyn_cycle.is_some()
            {
                emit_ring_stage_offset(body, rb, "%r_rstage");
                body.extend([
                    format!("add.u32 %r_st_addr, %r_rstage, {static_off};"),
                    "add.u32 %r_st_addr, %r_st_addr, %r_smem;".into(),
                ]);
            } else {
                body.push(format!("add.u32 %r_st_addr, %r_smem, {static_off};"));
            }
            body.push("add.u32 %r_st_addr, %r_st_addr, %r_step_a;".into());
            for chunk in 0..4u32 {
                body.push(format!("st.shared.f32 [%r_st_addr + {}], %f_st_v{chunk};", chunk * 128));
            }
            Ok(())
        }
        AttentionCopyKind::TmemGappedToSmemB128 => {
            let src_col = tmem_slice
                .ok_or_else(|| ScheduleLowerError::Emit("TmemGappedToSmemB128 requires TMEM src slice".into()))?
                .start;
            let dst_off = dst_smem_off.ok_or_else(|| {
                ScheduleLowerError::Emit("TmemGappedToSmemB128 requires SMEM dst offset".into())
            })?;
            let r_p32: Vec<String> = (0..32u32).map(|i| format!("%r_p{i}")).collect();
            let r_p32_ref: Vec<&str> = r_p32.iter().map(String::as_str).collect();
            body.extend([
                "add.u32 %r_tmem_dp_row, %r_tmem_row, %r_tmem;".into(),
                format!("add.u32 %r_tmem_dp_row, %r_tmem_dp_row, {src_col};"),
                "mad.lo.u32 %r_ds_addr, %r_sm_tid, 128, %r_smem;".into(),
                format!("add.u32 %r_ds_addr, %r_ds_addr, {dst_off};"),
            ]);
            cute::emit_tcgen05_ld(body, cute::Tcgen05LdShape::S32x32b, &r_p32_ref, "%r_tmem_dp_row");
            cute::emit_tcgen05_wait_ld(body);
            tc::emit_b128_smem_v4_row_io(body, "%r_ds_addr", "%r_row_swz", "%r_swz", "%r_p_off", 0, "%r_p", 0, "b32", false);
            body.push("add.u32 %r_tmem_col, %r_tmem_dp_row, 64;".into());
            cute::emit_tcgen05_ld(body, cute::Tcgen05LdShape::S32x32b, &r_p32_ref, "%r_tmem_col");
            cute::emit_tcgen05_wait_ld(body);
            tc::emit_b128_smem_v4_row_io(body, "%r_ds_addr", "%r_row_swz", "%r_swz", "%r_p_off", 16_384, "%r_p", 0, "b32", false);
            Ok(())
        }
        AttentionCopyKind::TmemToSmemB128Dq { .. } => {
            let src_col = tmem_slice
                .ok_or_else(|| ScheduleLowerError::Emit("TmemToSmemB128Dq requires TMEM src slice".into()))?
                .start;
            let p0_off = dst_smem_off.ok_or_else(|| {
                ScheduleLowerError::Emit("TmemToSmemB128Dq requires SMEM panel0 dst offset".into())
            })?;
            let p1_off = panel1_smem_off.ok_or_else(|| {
                ScheduleLowerError::Emit("TmemToSmemB128Dq requires SMEM panel1 dst offset".into())
            })?;
            let panel_stride = p1_off.saturating_sub(p0_off);
            let f_s64: Vec<String> = (0..64u32).map(|i| format!("%f_s{i}")).collect();
            let f_s64_ref: Vec<&str> = f_s64.iter().map(String::as_str).collect();
            body.extend([
                "fence.proxy.async.shared::cta;".into(),
                "add.u32 %r_tmem_dp_row, %r_tmem_row, %r_tmem;".into(),
                format!("add.u32 %r_tmem_dp_row, %r_tmem_dp_row, {src_col};"),
                "and.b32 %r_step_a, %r_sm_tid, 63;".into(),
                "shr.u32 %r_step_b, %r_sm_tid, 6;".into(),
                format!("mad.lo.u32 %r_dq_addr, %r_step_b, {panel_stride}, %r_smem;"),
                format!("add.u32 %r_dq_addr, %r_dq_addr, {p0_off};"),
                "mad.lo.u32 %r_dq_addr, %r_step_a, 128, %r_dq_addr;".into(),
            ]);
            cute::emit_tcgen05_ld(body, cute::Tcgen05LdShape::S32x32b, &f_s64_ref, "%r_tmem_dp_row");
            cute::emit_tcgen05_wait_ld(body);
            tc::emit_b128_smem_v4_row_io(body, "%r_dq_addr", "%r_row_swz", "%r_swz", "%r_p_off", 0, "%f_s", 0, "f32", false);
            tc::emit_b128_smem_v4_row_io(body, "%r_dq_addr", "%r_row_swz", "%r_swz", "%r_p_off", 8_192, "%f_s", 32, "f32", false);
            if head_cols == 128 {
                body.push("add.u32 %r_tmem_col, %r_tmem_dp_row, 64;".into());
                cute::emit_tcgen05_ld(body, cute::Tcgen05LdShape::S32x32b, &f_s64_ref, "%r_tmem_col");
                cute::emit_tcgen05_wait_ld(body);
                tc::emit_b128_smem_v4_row_io(body, "%r_dq_addr", "%r_row_swz", "%r_swz", "%r_p_off", 16_384, "%f_s", 0, "f32", false);
                tc::emit_b128_smem_v4_row_io(body, "%r_dq_addr", "%r_row_swz", "%r_swz", "%r_p_off", 24_576, "%f_s", 32, "f32", false);
            }
            Ok(())
        }
        AttentionCopyKind::TmemToGmemDkv { is_v } => {
            let src_col = tmem_slice
                .ok_or_else(|| ScheduleLowerError::Emit("TmemToGmemDkv requires TMEM src slice".into()))?
                .start;
            let skip_wg1 = format!("L_DKV_WG1_SKIP_{op_idx}");
            body.extend([
                format!("@%p_is_wg1 bra {skip_wg1};"),
                "setp.gt.u32 %p_acc_kv, %r_tiles, 0;".into(),
            ]);
            emit_gradient_bases(body, spec);
            let atomic_dkv = spec.bwd_gqa_splits() > 1;
            if atomic_dkv {
                body.push("and.pred %p_in_kv, %p_in_kv, %p_acc_kv;".into());
            }
            let store_op = if atomic_dkv { "red.global.add.v4.f32" } else { "st.global.v4.f32" };
            let ep_bufs = [("%f_s", 0), ("%f_s", 32)];
            let (row_reg, ptr_reg, base_reg, dim, tag) = if is_v {
                ("%r_tmem_dv_row", "%rd_dv_ptr", "%rd_dv_base", spec.value_dim, format!("B128_DV_{op_idx}"))
            } else {
                ("%r_tmem_dk_row", "%rd_dk_ptr", "%rd_dk_base", spec.head_dim, format!("B128_DK_{op_idx}"))
            };
            body.extend([
                format!("add.u32 {row_reg}, %r_tmem_row, %r_tmem;"),
                format!("add.u32 {row_reg}, {row_reg}, {src_col};"),
            ]);
            let _ = emit_blackwell_tmem_grad_out(
                body,
                spec,
                Side::Key,
                (row_reg, ptr_reg, base_reg),
                ("%r_kv_tok", "%r_seq_kv"),
                ("%r_bid_kv", "%r_kv_head"),
                dim,
                &tag,
                32,
                ep_bufs,
                Some("%p_acc_kv"),
                "%p_in_kv",
                store_op,
                false,
                None,
            );
            body.push(format!("{skip_wg1}:"));
            Ok(())
        }
        AttentionCopyKind::RegToSmemStMatrixTrans | AttentionCopyKind::RegToSmemB128Dq => {
            Err(ScheduleLowerError::UnsupportedFeature(format!(
                "op {op_idx}: Hopper {kind:?} fragment lowering arrives in Step 4"
            )))
        }
    }
}

/// Lowers ONE `ScheduleOp::Reduce` carrying `SoftmaxBwdDsOnly`, `SoftmaxBwdProbs`,
/// `SoftmaxBwdFromProbs`, or `SoftmaxBwdJoint` directly on verified TMEM + SMEM ring slices.
#[allow(clippy::too_many_arguments)]
pub(in crate::codegen::cute::schedule) fn emit_attention_reduce_bwd(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    kind: ReduceKind,
    op_idx: usize,
    s_slice: Option<&TmemSlice>,
    aux_slice: Option<&TmemSlice>,
    dst_slice: Option<&TmemSlice>,
    lse_ring: Option<(u32, Option<RingBinding>)>,
    lse_tail_ring: Option<(u32, Option<RingBinding>)>,
    d_ring: Option<(u32, Option<RingBinding>)>,
    aux_off: u32,
) -> Result<(), ScheduleLowerError> {
    let emit_stats_wg_addr = |body: &mut Vec<String>, dst_reg: &str, info: Option<(u32, Option<RingBinding>)>| {
        let (static_off, rb) = info.unwrap_or((0, None));
        if let Some(binding) = rb
            && binding.dyn_cycle.is_some()
        {
            emit_ring_stage_offset(body, binding, "%r_rstage");
            body.extend([
                format!("add.u32 {dst_reg}, %r_rstage, {};", binding.static_off),
                format!("add.u32 {dst_reg}, {dst_reg}, %r_smem;"),
            ]);
        } else {
            let eff = rb.map_or(static_off, |b| b.static_off);
            body.push(format!("add.u32 {dst_reg}, %r_smem, {eff};"));
        }
        body.extend([
            "selp.u32 %r_step_a, 256, 0, %p_is_wg1;".into(),
            format!("add.u32 {dst_reg}, {dst_reg}, %r_step_a;"),
        ]);
    };
    let ex2 = if spec.surface.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };
    let r_p32: Vec<String> = (0..32u32).map(|i| format!("%r_p{i}")).collect();
    let r_p32_ref: Vec<&str> = r_p32.iter().map(String::as_str).collect();
    match kind {
        ReduceKind::SoftmaxBwdDsOnly { .. } => {
            let s_col = s_slice
                .ok_or_else(|| ScheduleLowerError::Emit("SoftmaxBwdDsOnly requires TMEM src slice".into()))?
                .start;
            let dp_col = aux_slice
                .ok_or_else(|| ScheduleLowerError::Emit("SoftmaxBwdDsOnly requires TMEM dp_view slice".into()))?
                .start;
            let ds_col = dst_slice
                .ok_or_else(|| ScheduleLowerError::Emit("SoftmaxBwdDsOnly requires TMEM dst slice".into()))?
                .start;
            let aux = AttentionAuxSmem::at(aux_off);
            let skip_bits = spec.surface.spans.is_some_and(|s| s.bits);
            let fast_vis = bwd_uses_fast_vis(spec);
            let dq_unmasked = fast_vis && !skip_bits;

            body.extend([
                format!("add.u32 %r_tmem_s_row, %r_tmem_row, %r_tmem;"),
                format!("add.u32 %r_tmem_s_row, %r_tmem_s_row, {s_col};"),
                format!("add.u32 %r_tmem_dp_row, %r_tmem_row, %r_tmem;"),
                format!("add.u32 %r_tmem_dp_row, %r_tmem_dp_row, {dp_col};"),
            ]);
            surface::emit_span_bits(body, spec, "0", "%r_kv_base", None);
            emit_build_tile_vis_mask(
                body,
                spec,
                BwdSkipSmem::of(spec, aux.slots_off, 128),
                &format!("TDQ_{op_idx}"),
            );
            if dq_unmasked {
                emit_bwd_warp_all_vis(body);
            }
            for half in 0..2u32 {
                let col_base = half * 32;
                emit_tmem_ld_issue_at(body, "%r_tmem_s_row", col_base, 32, ("%f_s", 0));
                emit_tmem_ld_issue_at(body, "%r_tmem_dp_row", col_base, 32, ("%f_dp", 0));
                cute::emit_tcgen05_wait_ld(body);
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
                        body.push(format!("@%p_vm bra L_TDQ_NM_{op_idx}_{half}_{g8};"));
                    }
                    for i in 0..8u32 {
                        let col = c8 + i;
                        let s = format!("%f_s{}", r0 + i);
                        if !fast_vis {
                            body.push(format!("add.u32 %r_kv_tok, %r_kv_base, {col};"));
                        }
                        let stands = emit_bwd_col_vis(body, spec, col, &s);
                        body.push(format!("selp.f32 {s}, {s}, 0f00000000, {stands};"));
                    }
                    if dq_unmasked {
                        body.push(format!("L_TDQ_NM_{op_idx}_{half}_{g8}:"));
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
                            format!(
                                "cvt.rn.bf16x2.f32 %r_p{}, %f_s{c1}, %f_s{c0};",
                                half * 16 + g8 * 4 + p
                            ),
                        ]);
                    }
                }
            }
            if ds_col != s_col {
                body.extend([
                    "add.u32 %r_tmem_col, %r_tmem_row, %r_tmem;".into(),
                    format!("add.u32 %r_tmem_col, %r_tmem_col, {ds_col};"),
                ]);
                cute::emit_tcgen05_st(body, cute::Tcgen05LdShape::S32x32b, "%r_tmem_col", &r_p32_ref);
            } else {
                cute::emit_tcgen05_st(body, cute::Tcgen05LdShape::S32x32b, "%r_tmem_s_row", &r_p32_ref);
            }
            cute::emit_tcgen05_wait_st(body);
            Ok(())
        }
        ReduceKind::SoftmaxBwdProbs { keys_first: true, .. } => {
            let s_col = s_slice
                .ok_or_else(|| ScheduleLowerError::Emit("SoftmaxBwdProbs requires TMEM src slice".into()))?
                .start;
            let dst_col = dst_slice
                .ok_or_else(|| ScheduleLowerError::Emit("SoftmaxBwdProbs requires TMEM dst slice".into()))?
                .start;
            body.extend([
                "add.u32 %r_q_tok, %r_q, %r_wg_q_off;".into(),
                "add.u32 %r_tmem_s_row, %r_tmem_row, %r_tmem;".into(),
                format!("add.u32 %r_tmem_s_row, %r_tmem_s_row, {s_col};"),
                "add.u32 %r_tmem_s_row, %r_tmem_s_row, %r_wg_q_off;".into(),
            ]);
            emit_kf_64col_vis_mask(body, spec, "%r_q_tok", "%r_q_tok", false);
            emit_stats_wg_addr(body, "%r_lse_addr", lse_ring);
            if spec.keeps_tail() {
                emit_stats_wg_addr(body, "%r_lt_addr", lse_tail_ring);
            }
            emit_tmem_ld_issue_at(body, "%r_tmem_s_row", 0, 32, ("%f_p", 0));
            for half in 0..2u32 {
                let p_base = half * 32;
                let col_base = half * 32;
                cute::emit_tcgen05_wait_ld(body);
                if half == 0 {
                    emit_tmem_ld_issue_at(body, "%r_tmem_s_row", 32, 32, ("%f_p", 32));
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
                            format!("ld.shared.v2.b64 {{%rd_lt0, %rd_lt1}}, [%r_lt_addr + {}];", c8 * 4),
                            format!("ld.shared.v2.b64 {{%rd_lt2, %rd_lt3}}, [%r_lt_addr + {}];", (c8 + 4) * 4),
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
                    let skip_lbl = format!("L_128_PM_{op_idx}_{half}_{g8}");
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
            if dst_col != s_col {
                body.extend([
                    "add.u32 %r_tmem_col, %r_tmem_row, %r_tmem;".into(),
                    format!("add.u32 %r_tmem_col, %r_tmem_col, {dst_col};"),
                    "add.u32 %r_tmem_col, %r_tmem_col, %r_wg_q_off;".into(),
                ]);
                cute::emit_tcgen05_st(body, cute::Tcgen05LdShape::S32x32b, "%r_tmem_col", &r_p32_ref);
            } else {
                cute::emit_tcgen05_st(body, cute::Tcgen05LdShape::S32x32b, "%r_tmem_s_row", &r_p32_ref);
            }
            cute::emit_tcgen05_wait_st(body);
            Ok(())
        }
        ReduceKind::SoftmaxBwdFromProbs { keys_first: true, .. } => {
            let dp_col = s_slice
                .ok_or_else(|| ScheduleLowerError::Emit("SoftmaxBwdFromProbs requires TMEM dp slice".into()))?
                .start;
            let dst_col = dst_slice
                .ok_or_else(|| ScheduleLowerError::Emit("SoftmaxBwdFromProbs requires TMEM dst slice".into()))?
                .start;
            body.extend([
                "add.u32 %r_tmem_dp_row, %r_tmem_row, %r_tmem;".into(),
                format!("add.u32 %r_tmem_dp_row, %r_tmem_dp_row, {dp_col};"),
                "add.u32 %r_tmem_dp_row, %r_tmem_dp_row, %r_wg_q_off;".into(),
            ]);
            emit_stats_wg_addr(body, "%r_d_addr", d_ring);
            emit_tmem_ld_issue_at(body, "%r_tmem_dp_row", 0, 32, ("%f_s", 0));
            for half in 0..2u32 {
                let p_base = half * 32;
                let s_base = half * 32;
                let col_base = half * 32;
                cute::emit_tcgen05_wait_ld(body);
                if half == 0 {
                    emit_tmem_ld_issue_at(body, "%r_tmem_dp_row", 32, 32, ("%f_s", 32));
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
                        let skip_lbl = format!("L_128_SG_{op_idx}_{half}_{g8}");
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
            if dst_col != dp_col {
                body.extend([
                    "add.u32 %r_tmem_col, %r_tmem_row, %r_tmem;".into(),
                    format!("add.u32 %r_tmem_col, %r_tmem_col, {dst_col};"),
                    "add.u32 %r_tmem_col, %r_tmem_col, %r_wg_q_off;".into(),
                ]);
                cute::emit_tcgen05_st(body, cute::Tcgen05LdShape::S32x32b, "%r_tmem_col", &r_p32_ref);
            } else {
                cute::emit_tcgen05_st(body, cute::Tcgen05LdShape::S32x32b, "%r_tmem_dp_row", &r_p32_ref);
            }
            cute::emit_tcgen05_wait_st(body);
            Ok(())
        }
        ReduceKind::SoftmaxBwdJoint { keys_first: true, .. } => {
            let s_col = s_slice
                .ok_or_else(|| ScheduleLowerError::Emit("SoftmaxBwdJoint requires TMEM s slice".into()))?
                .start;
            let dp_col = aux_slice
                .ok_or_else(|| ScheduleLowerError::Emit("SoftmaxBwdJoint requires TMEM dp slice".into()))?
                .start;
            body.extend([
                "add.u32 %r_q_tok, %r_q, %r_wg_q_off;".into(),
                "add.u32 %r_tmem_s_row, %r_tmem_row, %r_tmem;".into(),
                format!("add.u32 %r_tmem_s_row, %r_tmem_s_row, {s_col};"),
                "add.u32 %r_tmem_s_row, %r_tmem_s_row, %r_wg_q_off;".into(),
                "add.u32 %r_tmem_dp_row, %r_tmem_row, %r_tmem;".into(),
                format!("add.u32 %r_tmem_dp_row, %r_tmem_dp_row, {dp_col};"),
                "add.u32 %r_tmem_dp_row, %r_tmem_dp_row, %r_wg_q_off;".into(),
            ]);
            emit_kf_64col_vis_mask(body, spec, "%r_q_tok", "%r_q_tok", false);
            emit_stats_wg_addr(body, "%r_lse_addr", lse_ring);
            if spec.keeps_tail() {
                emit_stats_wg_addr(body, "%r_lt_addr", lse_tail_ring);
            }
            emit_stats_wg_addr(body, "%r_d_addr", d_ring);
            for ch in 0..4u32 {
                let col_base = ch * 16;
                emit_tmem_ld_issue_at(body, "%r_tmem_s_row", col_base, 16, ("%f_s", 0));
                emit_tmem_ld_issue_at(body, "%r_tmem_dp_row", col_base, 16, ("%f_dp", 0));
                cute::emit_tcgen05_wait_ld(body);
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
                            format!("ld.shared.v4.f32 {{%f_lt0, %f_lt1, %f_lt2, %f_lt3}}, [%r_lt_addr + {}];", c8 * 4),
                            format!("ld.shared.v4.f32 {{%f_lt4, %f_lt5, %f_lt6, %f_lt7}}, [%r_lt_addr + {}];", (c8 + 4) * 4),
                        ]);
                    }
                    for i in 0..8u32 {
                        let c = r0 + i;
                        body.push(format!("mul.rn.f32 %f_s{c}, %f_s{c}, %f_scale;"));
                        attn::emit_softcap_z(body, spec, &format!("%f_s{c}"), "%f_sc_z");
                        attn::emit_softcap_from_z_f32(
                            body, "%f_sc_z", &format!("%f_s{c}"), "%f_cap", Some(&format!("%f_dcap{i}")), attn::exact_softcap(spec),
                        );
                        body.push(format!("add.f32 %f_p{i}, %f_s{c}, %f_l{i};"));
                        if spec.keeps_tail() {
                            body.push(format!("add.f32 %f_p{i}, %f_p{i}, %f_lt{i};"));
                        }
                        body.push(format!("{ex2} %f_p{i}, %f_p{i};"));
                        body.push(format!("add.f32 %f_dp{c}, %f_dp{c}, %f_d{i};"));
                    }
                    let skip_lbl = format!("L_128_SCNM_{op_idx}_{ch}_{half}");
                    body.push(format!("@%p_vm bra {skip_lbl};"));
                    emit_kf_mask_8col(body, spec, "%r_q_tok", r0, c8);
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
                        cute::emit_tcgen05_wait_st(body);
                    }
                    for p in 0..4u32 {
                        body.push(format!("cvt.rn.bf16x2.f32 %r_p{}, %f_p{}, %f_p{};", half * 4 + p, p * 2 + 1, p * 2));
                        body.push(format!("cvt.rn.bf16x2.f32 %r_p{}, %f_s{}, %f_s{};", 8 + half * 4 + p, r0 + p * 2 + 1, r0 + p * 2));
                    }
                }
                emit_tmem_st_at(body, "%r_tmem_s_row", ch * 8, 8, "%r_p");
                body.push(format!("add.u32 %r_tmem_col, %r_tmem_dp_row, {};", ch * 8));
                cute::emit_tcgen05_st(body, cute::Tcgen05LdShape::S32x32b, "%r_tmem_col", &r_p32_ref[8..16]);
            }
            cute::emit_tcgen05_wait_st(body);
            Ok(())
        }
        _ => Err(ScheduleLowerError::UnsupportedFeature(format!(
            "op {op_idx}: unexpected attention reduce kind {kind:?}"
        ))),
    }
}

/// Appends the attention-specific PTX register declarations required by the lowered ops in
/// `program` (deduplicated against `cute::schedule`'s base register set before IR audit).
pub(crate) fn append_attention_registers(
    reg_decls: &mut Vec<PtxRegDecl>,
    spec: &AttentionCodegenSpec,
    uses_dq_bwd: bool,
    uses_128_bwd: bool,
) {
    let dq_causal_remap = spec.direction == attn::AttentionDirection::BackwardDq
        && spec.walk_mask() == AttentionMask::Causal
        && spec.surface.spans.is_none();
    let (_, kf_causal_remap, _) = kf_loop_mode(spec);
    let causal_remap = if uses_128_bwd { kf_causal_remap } else { dq_causal_remap };
    let row_tags: &[&str] = if uses_128_bwd { &[] } else { &["0"] };
    reg_decls.extend(surface::surface_registers(spec, row_tags));
    reg_decls.extend(tma_atom_loop_registers());
    reg_decls.extend(surface::causal_grid_remap_registers(causal_remap));
    if uses_128_bwd {
        let mut preds = vec![
            "%p_l0", "%p_acc_kv", "%p_in_q", "%p_in_kv", "%p_is_wg1", "%p_vm", "%p_mask",
            "%p_m2", "%p_cyc",
        ];
        if spec.surface.output_only {
            preds.extend(["%p_kv_le1", "%p_any_sg"]);
        }
        let mut u32s = vec![
            "%r_warp", "%r_lane", "%r_sm_tid", "%r_wq", "%r_smem32", "%r_seq_q", "%r_seq_kv",
            "%r_bid_kv_blk", "%r_bid_kv", "%r_bid_bh", "%r_kv_base", "%r_kv_tok", "%r_q", "%r_q0",
            "%r_q_end", "%r_q_lim", "%r_q_tiles", "%r_q_tok", "%r_cyc_off", "%r_cyc_tmp",
            "%r_tiles", "%r_kidx", "%r_ds_addr", "%r_dq_addr", "%r_st_addr", "%r_lse_addr",
            "%r_lt_addr", "%r_d_addr", "%r_tmem_row", "%r_tmem_dk_row", "%r_tmem_dv_row",
            "%r_tmem_s_row", "%r_tmem_dp_row", "%r_tmem_col", "%r_step_a", "%r_step_b",
            "%r_row_swz", "%r_swz", "%r_p_off", "%r_vm_lo", "%r_vm_hi", "%r_vm_t", "%r_vm0",
            "%r_vm1", "%r_wg_q_off",
        ];
        if spec.surface.output_only
            && matches!(spec.walk_mask(), AttentionMask::SlidingWindow { window_size } if window_size >= 2)
        {
            u32s.push("%r_sg_cut");
        }
        reg_decls.extend([
            PtxRegDecl::named(PtxType::Pred, &preds),
            PtxRegDecl::bank(PtxType::B32, "%r_p", 32),
            PtxRegDecl::named(PtxType::U32, &u32s),
            PtxRegDecl::named(PtxType::B64, &["%rd_scale2", "%rd_scale_ln2"]),
            PtxRegDecl::bank(PtxType::B64, "%rd_l", 4),
            PtxRegDecl::bank(PtxType::B64, "%rd_v", 4),
            bwd_tma_u64_regs(&["%rd_tma_tmp", "%rd_dk_ptr", "%rd_dv_ptr", "%rd_vm"]),
            PtxRegDecl::bank(PtxType::F32, "%f_s", 64),
            PtxRegDecl::bank(PtxType::F32, "%f_p", if spec.softcap { 8 } else { 64 }),
            PtxRegDecl::bank(PtxType::F32, "%f_st_v", 4),
            PtxRegDecl::named(
                PtxType::F32,
                &[
                    "%f_scale", "%f_scale_ln", "%f_cap", "%f_sc_z", "%f_sc_e", "%f_sc_den", "%f_t",
                    "%f_tmp",
                ],
            ),
        ]);
        if spec.keeps_tail() {
            reg_decls.push(PtxRegDecl::bank(PtxType::B64, "%rd_lt", 4));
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
    }
    if uses_dq_bwd {
        reg_decls.extend(staged_grad_registers());
        reg_decls.extend([
            PtxRegDecl::named(
                PtxType::Pred,
                &[
                    "%p_l0", "%p_active_q", "%p_acc_dq", "%p_in_q", "%p_load_q", "%p_mask",
                    "%p_m2", "%p_vm", "%p_wrap", "%p_bt", "%p_bt_qok", "%p_bt_ld", "%p_kv_uni_doc",
                ],
            ),
            PtxRegDecl::bank(PtxType::B32, "%r_p", 32),
            PtxRegDecl::named(
                PtxType::U32,
                &[
                    "%r_warp", "%r_lane", "%r_wq", "%r_local_q", "%r_smem32", "%r_seq_q",
                    "%r_seq_kv", "%r_bid_kv", "%r_bid_bh", "%r_kv_base", "%r_kv_tok", "%r_q",
                    "%r_q0", "%r_q_end", "%r_q_lim", "%r_q_tiles", "%r_q_tok", "%r_tiles",
                    "%r_kidx", "%r_do_addr", "%r_tmem_row", "%r_tmem_dq_row", "%r_tmem_s_row",
                    "%r_tmem_dp_row", "%r_tmem_do_row", "%r_tmem_col", "%r_step_a", "%r_step_b",
                    "%r_p_off", "%r_swz", "%r_bt_any", "%r_bt_w0", "%r_bt_q", "%r_bt_t",
                    "%r_bt_v", "%r_bt_bal", "%r_kv", "%r_kv_end", "%r_q_last", "%r_q_row_base",
                    "%r_vm0", "%r_vm1", "%r_vm_lo", "%r_vm_hi", "%r_vm_t", "%r_win_hi",
                    "%r_kv_uni_doc",
                ],
            ),
            PtxRegDecl::named(
                PtxType::B64,
                &[
                    "%rd_dq_sc2", "%rd_dq_nlse2", "%rd_dq_nlt2", "%rd_dq_nd2", "%rd_dq_scln2",
                    "%rd_dq_t",
                ],
            ),
            PtxRegDecl::bank(PtxType::B64, "%rd_v", 4),
            PtxRegDecl::named(
                PtxType::U64,
                &[
                    "%rd_tma_tmp", "%rd_lse_base", "%rd_drow_base", "%rd_dq_base", "%rd_ptr",
                    "%rd_bt_ptr", "%rd_bt_tmp", "%rd_bt_wstride", "%rd_vm",
                ],
            ),
            PtxRegDecl::bank(PtxType::F32, "%f_s", 32),
            PtxRegDecl::bank(PtxType::F32, "%f_dp", 32),
            bwd_blackwell_f32_regs(),
        ]);
    }
}
