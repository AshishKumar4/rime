//! Single-operation attention lowering helpers invoked by `cute::schedule::lower_tiled_schedule`.

use rime_cute::CopyAtom;
use rime_schedule::ir::{BufferId, RoleKind, ScalarDType, Scope, TensorView};
use rime_schedule::tile_graph::{
    AttentionCopyKind, AttentionStatsKind, LoopDomain, LoopWalkOrder, ReduceKind,
};

use super::super::tma_ring::{
    RingBinding, RingCursorSpec, TmaViewPlan, emit_ring_cursor as emit_ring_cursor_spec,
    emit_ring_stage_offset,
};

fn emit_ring_cursor(
    body: &mut Vec<String>,
    loop_depth: u8,
    offset: u32,
    stages: u32,
    phase_xor: u32,
    sub_lap: u32,
) {
    emit_ring_cursor_spec(
        body,
        RingCursorSpec {
            loop_depth,
            offset,
            stages,
            phase_xor,
            sub_lap,
            outer_k_tiles: 0,
            tracked_cursor: None,
        },
    );
}
use super::super::{AttentionViewCoordRole, RoleCtx, ScheduleLowerError, TmemSlice};
use super as tc;
use crate::codegen::attention::bwd::*;
use crate::codegen::attention::surface::{self, Side};
use crate::codegen::attention::{self as attn, AttentionCodegenSpec, AttentionMask, lanes_of_four};
use crate::codegen::cute;
use crate::codegen::ir::{MmaDType, PtxRegDecl, PtxType, SwizzleMode};
use crate::codegen::tma::{
    TmaCopy, emit_elected_tma_issue, emit_tma_tile_atoms_copy, emit_tma_tile_atoms_offset,
    emit_tma_tile_atoms_rolled, tma_atom_loop_registers,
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

/// Auxiliary SMEM sub-layout inside `aux_smem_view` for 2-CTA ping-pong sparse-bits (`PK64`)
/// active-tile compaction (`act_full[stages]`, `act_empty[stages]`, `stage_kidx[stages]`, `q_bits`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Pk64SparseAux {
    pub(crate) act_full_off: u32,
    pub(crate) act_empty_off: u32,
    pub(crate) stage_kidx_off: u32,
    pub(crate) q_bits_off: u32,
    pub(crate) stages: u32,
    pub(crate) tile_tokens: u32,
}

impl Pk64SparseAux {
    pub(crate) fn at(base_off: u32, threads: u32, stages: u32, tile_tokens: u32) -> Self {
        let slots_end = base_off + crate::codegen::ir::align_up(16 + 8 * (threads / 32), 16);
        let act_full_off = slots_end;
        let act_empty_off = act_full_off + stages * 8;
        let stage_kidx_off = act_empty_off + stages * 8;
        let q_bits_off = crate::codegen::ir::align_up(stage_kidx_off + stages * 4, 8);
        Self { act_full_off, act_empty_off, stage_kidx_off, q_bits_off, stages, tile_tokens }
    }

    pub(crate) fn required_bytes(threads: u32, stages: u32, tile_tokens: u32) -> u32 {
        let s = Self::at(0, threads, stages, tile_tokens);
        crate::codegen::ir::align_up(s.q_bits_off + stages * tile_tokens * 8, 16)
    }
}

/// Emits the CTA-uniform attention prologue right after `BarrierInit` + `TmemAlloc` and BEFORE
/// `setmaxnreg` warpgroup dispatch: initializes `%r_smem32`, `%r_warp`, `%r_lane`, `%p_l0`,
/// tile coordinates (`%r_q`, `%r_q0`, `%r_bid_bh`, `%r_bid_kv`, `%r_q_head`, `%r_kv_head`),
/// surface setup, and `%r_tiles` (`emit_tile_count`).
pub(crate) fn emit_attention_prologue(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    (threads, aux_off, cta_group, mma_tid): (u32, u32, u8, u32),
    pk_sparse_stages: Option<u32>,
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
            if cta_group == 2 {
                emit_pair_heads(
                    body,
                    spec,
                    causal_remap,
                    mma_tid,
                    writes_dq(spec),
                    !writes_dq(spec),
                );
                if let Some(stages) = pk_sparse_stages {
                    let s_aux = Pk64SparseAux::at(aux_off, threads, stages, spec.tile_tokens());
                    body.extend([
                        "setp.eq.u32 %p_r0, %r_tid, 0;".into(),
                        "@!%p_r0 bra L_PK64_SP_INIT_DONE;".into(),
                        "not.pred %p_r1, %p_leader;".into(),
                    ]);
                    for st in 0..stages {
                        body.extend([
                            format!(
                                "mbarrier.init.shared::cta.b64 [%r_smem + {}], 1;",
                                s_aux.act_full_off + 8 * st
                            ),
                            format!(
                                "@%p_leader mbarrier.init.shared::cta.b64 [%r_smem + {}], 7;",
                                s_aux.act_empty_off + 8 * st
                            ),
                            format!(
                                "@%p_r1 mbarrier.init.shared::cta.b64 [%r_smem + {}], 6;",
                                s_aux.act_empty_off + 8 * st
                            ),
                        ]);
                    }
                    body.extend([
                        "L_PK64_SP_INIT_DONE:".into(),
                        "fence.proxy.async.shared::cta;".into(),
                        "bar.sync 0;".into(),
                    ]);
                    surface::emit_span_bound_pointers(body, spec);
                }
            } else {
                body.extend([
                    "ld.param.u32 %r_seq_q, [seq_q];".into(),
                    "ld.param.u32 %r_seq_kv, [seq_kv];".into(),
                ]);
                emit_bwd_kv_grid_and_heads(body, spec, causal_remap, spec.block_kv);
            }
            emit_tile_count(body, spec, threads, aux.slots_off);
        }
        attn::AttentionDirection::Forward => {}
    }
}

/// Emits per-role setup for Layout B 2-CTA (`Pair64Q` / `PK64`) compute WGs (`WG0` / `WG0+WG1`).
pub(crate) fn emit_pair_comp_role_setup(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    ds_dq_off: Option<u32>,
    pk_sparse_bits: bool,
) {
    emit_pair_64q_comp_setup(body, spec);
    body.push("shr.u32 %r_wg_idx, %r_warp, 2;".into());
    if let Some(off) = ds_dq_off {
        body.extend([
            "mad.lo.u32 %r_ds_dq_local, %r_rank, 8192, %r_smem;".into(),
            format!("add.u32 %r_ds_dq_local, %r_ds_dq_local, {off};"),
            "cvt.u64.u32 %rd_ds_dq_peer, %r_ds_dq_local;".into(),
            "mapa.shared::cluster.u64 %rd_ds_dq_peer, %rd_ds_dq_peer, %r_peer;".into(),
        ]);
    }
    body.extend([
        "mad.lo.u32 %r_kv_local_base, %r_rank, 64, %r_kv_base;".into(),
        "add.u32 %r_kv_tok, %r_kv_local_base, %r_local_row;".into(),
        "setp.lt.u32 %p_in_kv, %r_kv_tok, %r_seq_kv;".into(),
        "shl.b32 %r_tmem_row, %r_wq, 21;".into(),
    ]);
    if pk_sparse_bits {
        body.extend([
            "shr.u32 %r_kv_woff, %r_local_row, 5;".into(),
            "shl.b32 %r_kv_woff, %r_kv_woff, 2;".into(),
            "and.b32 %r_vm_t, %r_local_row, 31;".into(),
            "shl.b32 %r_kv_bit, 1, %r_vm_t;".into(),
        ]);
    }
}

/// Emits per-role setup for Layout B 2-CTA (`Pair64Q`) dedicated `dQ` TMEM drain WG (`WG1`).
pub(crate) fn emit_pair_dq_role_setup(body: &mut Vec<String>, spec: &AttentionCodegenSpec) {
    body.push("shl.b32 %r_tmem_row, %r_wq, 21;".into());
    emit_dq_base(body, spec);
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

/// Emits per-role base pointer loads for the 32t stats stager role.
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

/// Emits per-role constant & WGMMA fragment coordinate setup for Hopper FA3 consumer roles
/// (`D ∈ {64, 128, 256}`, 256 threads = WG0 + WG1).
pub(crate) fn emit_hopper_fa3_role_setup(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    span_start: u32,
    has_sub_wg: bool,
) {
    if span_start == 0 {
        body.push("shr.u32 %r_wg_idx, %r_tid, 7;".into());
    } else {
        body.extend([
            format!("sub.u32 %r_step_a, %r_tid, {span_start};"),
            "shr.u32 %r_wg_idx, %r_step_a, 7;".into(),
        ]);
    }
    body.extend([
        "and.b32 %r_h_wrow, %r_warp, 3;".into(),
        "shr.u32 %r_group, %r_lane, 2;".into(),
        "and.b32 %r_col_lane, %r_lane, 3;".into(),
        "mad.lo.u32 %r_local_k, %r_h_wrow, 16, %r_group;".into(),
        if !has_sub_wg && spec.block_kv == 128 {
            "mad.lo.u32 %r_kv_wg_base, %r_wg_idx, 64, %r_kv_base;".into()
        } else {
            "mov.u32 %r_kv_wg_base, %r_kv_base;".into()
        },
        "add.u32 %r_kv_tok0, %r_kv_wg_base, %r_local_k;".into(),
        "add.u32 %r_kv_tok1, %r_kv_tok0, 8;".into(),
        if !has_sub_wg && spec.block_q == 128 {
            "mad.lo.u32 %r_local_q, %r_wg_idx, 64, %r_local_k;".into()
        } else {
            "mov.u32 %r_local_q, %r_local_k;".into()
        },
        "ld.param.f32 %f_scale, [scale_log2e];".into(),
        format!("mul.f32 %f_scale_ln, %f_scale, {LN2_F32_HEX};"),
        // `stmatrix.m8n8.x4.trans` B128 lane offset `%r_stm_base` for `[block_q, 64_k]`.
        "shr.u32 %r_stm_q, %r_lane, 4;".into(),
        "shl.b32 %r_stm_q, %r_stm_q, 3;".into(),
        "and.b32 %r_step_a, %r_lane, 7;".into(),
        "or.b32 %r_stm_q, %r_stm_q, %r_step_a;".into(),
        "shr.u32 %r_stm_k, %r_lane, 3;".into(),
        "and.b32 %r_stm_k, %r_stm_k, 1;".into(),
        "shl.b32 %r_stm_k, %r_stm_k, 4;".into(),
        "shl.b32 %r_step_a, %r_h_wrow, 5;".into(),
        "or.b32 %r_stm_k, %r_stm_k, %r_step_a;".into(),
        "and.b32 %r_step_a, %r_stm_q, 7;".into(),
        "shl.b32 %r_step_a, %r_step_a, 4;".into(),
        "xor.b32 %r_stm_k, %r_stm_k, %r_step_a;".into(),
        "shl.b32 %r_stm_base, %r_stm_q, 7;".into(),
        "add.u32 %r_stm_base, %r_stm_base, %r_stm_k;".into(),
        "shl.b32 %r_q_col_off, %r_col_lane, 3;".into(),
    ]);
    if has_sub_wg {
        // Bank-conflict-free FP32 `p_f32_buf[64, 64]` XOR lane offset.
        body.extend([
            "shl.b32 %r_pf_rel, %r_local_k, 8;".into(),
            "and.b32 %r_step_a, %r_local_k, 7;".into(),
            "shl.b32 %r_step_a, %r_step_a, 5;".into(),
            "shl.b32 %r_step_b, %r_col_lane, 3;".into(),
            "or.b32 %r_step_a, %r_step_a, %r_step_b;".into(),
            "or.b32 %r_pf_rel, %r_pf_rel, %r_step_a;".into(),
        ]);
    }
    if spec.surface.output_only {
        body.push("setp.le.u32 %p_kv_le1, %r_seq_kv, 1;".into());
        if let AttentionMask::SlidingWindow { window_size } = spec.walk_mask()
            && window_size >= 2
        {
            body.push(format!("add.u32 %r_sg_cut, %r_seq_kv, {};", window_size - 1));
        }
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

fn pk64_sparse_batch(spec: &AttentionCodegenSpec) -> u32 {
    let tile_tokens = spec.tile_tokens();
    if spec.bwd_gqa_group() == 1 && tile_tokens < 32 && 32u32.is_multiple_of(tile_tokens) {
        32 / tile_tokens
    } else {
        1
    }
}

/// Emits Warp 8's 32-token coalesced sparse-bits scan header + `act_empty` wait before `RingAcquire`.
fn emit_pk64_sparse_scan_start(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    dom: LoopDomain,
    aux: Pk64SparseAux,
    loop_id: usize,
    depth: u32,
) {
    let tile_tokens = aux.tile_tokens;
    let batch = pk64_sparse_batch(spec);
    let q_iters = if batch > 1 { 1 } else { tile_tokens.div_ceil(32) };
    let walk_order = match dom.walk_order {
        LoopWalkOrder::Forward => TileWalkOrder::Forward,
        LoopWalkOrder::CyclicFull => TileWalkOrder::CyclicFull,
        LoopWalkOrder::ReverseCausal => TileWalkOrder::ReverseCausal,
    };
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
    body.extend([
        format!("mov.u64 %rd_lp{depth}, 0;"),
        "mov.u32 %r_kidx, 0;".into(),
        "shr.u32 %r_bt_w0, %r_kv_base, 5;".into(),
        format!("L_LP_{loop_id}:"),
        "setp.ge.u32 %p_done, %r_kidx, %r_tiles;".into(),
        format!("@%p_done bra L_LPE_{loop_id};"),
    ]);
    surface::emit_span_bound_pointers(body, spec);
    surface::emit_span_bit_pointers(body, spec);
    body.push(format!("L_PK64_FSCAN_{loop_id}:"));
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
            format!("@!%p_in_q bra L_PK64_SCSK_{loop_id}_0;"),
        ]);
        emit_scan_bits_lane(body, 0);
        body.extend([
            format!("L_PK64_SCSK_{loop_id}_0:"),
            "setp.ne.u32 %p_done, %r_bt_any, 0;".into(),
            "vote.sync.ballot.b32 %r_bt_any, %p_done, 0xffffffff;".into(),
            "setp.eq.u32 %p_done, %r_bt_any, 0;".into(),
            format!("@!%p_done bra L_PK64_HIT_{loop_id};"),
            format!("add.u32 %r_kidx, %r_kidx, {batch};"),
            "setp.lt.u32 %p_done, %r_kidx, %r_tiles;".into(),
            format!("@%p_done bra L_PK64_FSCAN_{loop_id};"),
            format!("bra L_LPE_{loop_id};"),
            format!("L_PK64_HIT_{loop_id}:"),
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
            format!("L_PK64_SUB_{loop_id}:"),
            format!("and.b32 %r_step_a, %r_bt_any, 0x{sub_mask:X};"),
            "setp.eq.u32 %p_done, %r_step_a, 0;".into(),
            format!("@%p_done bra L_PK64_SUB_SK_{loop_id};"),
        ]);
    } else {
        emit_tile_origin_order(body, spec, "%r_kidx", ("%r_q", "%r_bid_bh", "%r_q_head"), None, walk_order);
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
            body.push(format!("@!%p_in_q bra L_PK64_SCSK_{loop_id}_{qi};"));
            emit_scan_bits_lane(body, qi);
            body.push(format!("L_PK64_SCSK_{loop_id}_{qi}:"));
        }
        body.extend([
            "setp.ne.u32 %p_done, %r_bt_any, 0;".into(),
            "vote.sync.ballot.b32 %r_bt_any, %p_done, 0xffffffff;".into(),
            "setp.eq.u32 %p_done, %r_bt_any, 0;".into(),
            format!("@!%p_done bra L_PK64_HIT_{loop_id};"),
            "add.u32 %r_kidx, %r_kidx, 1;".into(),
            "setp.lt.u32 %p_done, %r_kidx, %r_tiles;".into(),
            format!("@%p_done bra L_PK64_FSCAN_{loop_id};"),
            format!("bra L_LPE_{loop_id};"),
            format!("L_PK64_HIT_{loop_id}:"),
        ]);
    }
    // Wait `act_empty[slot]` before overwriting `stage_kidx[slot]` / `q_bits[slot]` (first round free).
    if spec.most_tiles() > aux.stages {
        let l_ae_go = format!("L_PK64_AE_GO_{loop_id}");
        body.extend([
            format!("setp.lt.u64 %p_rskip, %rd_lp{depth}, {};", aux.stages),
            format!("@%p_rskip bra {l_ae_go};"),
        ]);
        emit_ring_cursor(body, depth as u8, 0, aux.stages, 0, 1);
        body.extend([
            format!("mad.lo.u32 %r_bar, %r_rslot, 8, {};", aux.act_empty_off),
            "add.u32 %r_bar, %r_bar, %r_smem;".into(),
        ]);
        tc::emit_mbar_wait(body, &format!("L_PK64_AE_W_{loop_id}"), "%p_wait", "%r_bar", "%r_rpar", Scope::Cta);
        body.push(format!("{l_ae_go}:"));
    }
}

/// Publishes `stage_kidx[slot]` + `q_bits[slot]` and signals `act_full[slot]` inside Warp 8's
/// `RingAcquire(r_qr, prod)` right after `hoisted_empty_waits` completes.
pub(crate) fn emit_pk64_sparse_publish(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    aux: Pk64SparseAux,
    op_idx: usize,
    depth: u8,
) {
    let tile_tokens = aux.tile_tokens;
    let q_bits_stage_bytes = tile_tokens * 8;
    let batch = pk64_sparse_batch(spec);
    let q_iters = if batch > 1 { 1 } else { tile_tokens.div_ceil(32) };
    let l_af_done = format!("L_PK64_AF_D_{op_idx}");
    emit_ring_cursor(body, depth, 0, aux.stages, 0, 0);
    body.extend([
        "shl.b32 %r_step_a, %r_rslot, 2;".into(),
        "add.u32 %r_step_a, %r_step_a, %r_smem;".into(),
        format!("@%p_l0 st.shared.u32 [%r_step_a + {}], %r_kidx;", aux.stage_kidx_off),
        format!("mad.lo.u32 %r_qb_addr, %r_rslot, {q_bits_stage_bytes}, %r_smem;"),
        format!("add.u32 %r_qb_addr, %r_qb_addr, {};", aux.q_bits_off),
    ]);
    if batch > 1 {
        body.extend([
            "sub.u32 %r_step_a, %r_lane, %r_bt_lo;".into(),
            format!("setp.lt.u32 %p_bt_ok, %r_step_a, {tile_tokens};"),
            "selp.u32 %r_step_a, %r_step_a, 0, %p_bt_ok;".into(),
            "shl.b32 %r_step_a, %r_step_a, 3;".into(),
            "add.u32 %r_qb_addr, %r_qb_addr, %r_step_a;".into(),
            "@%p_bt_ok st.shared.v2.u32 [%r_qb_addr], {%r_bt_s0_0, %r_bt_s0_1};".into(),
        ]);
    } else {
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
                    format!(
                        "@%p_bt_ok st.shared.v2.u32 [%r_qb_addr + {}], {{%r_bt_s{qi}_0, %r_bt_s{qi}_1}};",
                        off_q * 8
                    ),
                ]);
            } else {
                body.push(format!(
                    "st.shared.v2.u32 [%r_qb_addr + {}], {{%r_bt_s{qi}_0, %r_bt_s{qi}_1}};",
                    off_q * 8
                ));
            }
        }
    }
    body.extend([
        "bar.warp.sync 0xffffffff;".into(),
        format!("@!%p_l0 bra {l_af_done};"),
        format!("mad.lo.u32 %r_bar, %r_rslot, 8, {};", aux.act_full_off),
        "add.u32 %r_bar, %r_bar, %r_smem;".into(),
        "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into(),
        format!("{l_af_done}:"),
    ]);
}

/// Emits Warp 8's sparse-bits loop backedge + 2 `0xFFFFFFFF` sentinels (waking both ping-pong WGs).
fn emit_pk64_sparse_scan_end(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    aux: Pk64SparseAux,
    loop_id: usize,
    depth: u32,
) {
    let tile_tokens = aux.tile_tokens;
    let batch = pk64_sparse_batch(spec);
    if batch > 1 {
        body.extend([
            format!("add.u64 %rd_lp{depth}, %rd_lp{depth}, 1;"),
            format!("L_PK64_SUB_SK_{loop_id}:"),
            "add.u32 %r_kidx, %r_kidx, 1;".into(),
            format!("add.u32 %r_q, %r_q, {tile_tokens};"),
            format!("add.u32 %r_bt_lo, %r_bt_lo, {tile_tokens};"),
            format!("shr.u32 %r_bt_any, %r_bt_any, {tile_tokens};"),
            "setp.lt.u32 %p_done, %r_bt_lo, 32;".into(),
            format!("@%p_done bra L_PK64_SUB_{loop_id};"),
            format!("bra L_LP_{loop_id};"),
            format!("L_LPE_{loop_id}:"),
        ]);
    } else {
        body.extend([
            format!("add.u64 %rd_lp{depth}, %rd_lp{depth}, 1;"),
            "add.u32 %r_kidx, %r_kidx, 1;".into(),
            format!("bra L_LP_{loop_id};"),
            format!("L_LPE_{loop_id}:"),
        ]);
    }
    for s_idx in 0..2u32 {
        let l_sgo = format!("L_PK64_SENT_{loop_id}_{s_idx}");
        let l_sd = format!("L_PK64_SENTD_{loop_id}_{s_idx}");
        if spec.most_tiles().saturating_add(s_idx) >= aux.stages {
            body.extend([
                format!("setp.lt.u64 %p_rskip, %rd_lp{depth}, {};", aux.stages),
                format!("@%p_rskip bra {l_sgo};"),
            ]);
            emit_ring_cursor(body, depth as u8, 0, aux.stages, 0, 1);
            body.extend([
                format!("mad.lo.u32 %r_bar, %r_rslot, 8, {};", aux.act_empty_off),
                "add.u32 %r_bar, %r_bar, %r_smem;".into(),
            ]);
            tc::emit_mbar_wait(
                body,
                &format!("L_PK64_SAE_{loop_id}_{s_idx}"),
                "%p_wait",
                "%r_bar",
                "%r_rpar",
                Scope::Cta,
            );
            body.push(format!("{l_sgo}:"));
        }
        emit_ring_cursor(body, depth as u8, 0, aux.stages, 0, 0);
        body.extend([
            "shl.b32 %r_step_a, %r_rslot, 2;".into(),
            "add.u32 %r_step_a, %r_step_a, %r_smem;".into(),
            "mov.u32 %r_step_b, 0xFFFFFFFF;".into(),
            format!("@%p_l0 st.shared.u32 [%r_step_a + {}], %r_step_b;", aux.stage_kidx_off),
            "bar.warp.sync 0xffffffff;".into(),
            format!("@!%p_l0 bra {l_sd};"),
            format!("mad.lo.u32 %r_bar, %r_rslot, 8, {};", aux.act_full_off),
            "add.u32 %r_bar, %r_bar, %r_smem;".into(),
            "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into(),
            format!("{l_sd}:"),
        ]);
        if s_idx == 0 {
            body.push(format!("add.u64 %rd_lp{depth}, %rd_lp{depth}, 1;"));
        }
    }
}

/// Emits Warp 9 (CTA 0 elected lane) sparse-bits probe on `act_full[slot]`:
/// - `offset_one = false` (prologue `lp0 = 0`): breaks to `on_end_lbl` on `0xFFFFFFFF`, else arrives `act_empty[slot]`.
/// - `offset_one = true` (lookahead `lp0 + 1`): sets `%p_has_next = (stage_kidx != 0xFFFFFFFF)`, branches to `on_end_lbl` if false, else arrives `act_empty[slot]`.
pub(crate) fn emit_pk64_sparse_mma_probe(
    body: &mut Vec<String>,
    aux: Pk64SparseAux,
    depth: u8,
    offset_one: bool,
    on_end_lbl: &str,
    tag: &str,
) {
    emit_ring_cursor(body, depth, u32::from(offset_one), aux.stages, 0, 0);
    body.extend([
        format!("mad.lo.u32 %r_bar, %r_rslot, 8, {};", aux.act_full_off),
        "add.u32 %r_bar, %r_bar, %r_smem;".into(),
    ]);
    tc::emit_mbar_wait(body, &format!("L_PK64_MAF_{tag}"), "%p_wait", "%r_bar", "%r_rpar", Scope::Cta);
    body.extend([
        "shl.b32 %r_step_a, %r_rslot, 2;".into(),
        "add.u32 %r_step_a, %r_step_a, %r_smem;".into(),
        format!("ld.shared.u32 %r_step_b, [%r_step_a + {}];", aux.stage_kidx_off),
    ]);
    if offset_one {
        body.extend([
            "setp.ne.u32 %p_has_next, %r_step_b, 0xFFFFFFFF;".into(),
            format!("@!%p_has_next bra {on_end_lbl};"),
        ]);
    } else {
        body.extend([
            "setp.eq.u32 %p_done, %r_step_b, 0xFFFFFFFF;".into(),
            format!("@%p_done bra {on_end_lbl};"),
        ]);
    }
    body.extend([
        format!("mad.lo.u32 %r_bar, %r_rslot, 8, {};", aux.act_empty_off),
        "add.u32 %r_bar, %r_bar, %r_smem;".into(),
        "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into(),
    ]);
}

/// Emits the dynamic `LoopDomain` loop header (`LoopStart`) for runtime-bounded attention loops.
/// Separates accepted ordinal (`%rd_lp{depth}`) from candidate tile index (`%r_kidx`) and physical
/// origin (`%r_kv_base` / `%r_q`) when `dom.sparse_bits` is set, and supports 2-WG ping-pong
/// (`dom.ping_pong_wgs`) across dense and sparse-bits `PK64` schedules.
pub(crate) fn emit_attention_loop_start(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    dom: LoopDomain,
    (role_kind, role_threads, is_pk_sparse_scanner): (RoleKind, u32, bool),
    pk_sparse_aux: Option<Pk64SparseAux>,
    (loop_id, depth): (usize, u32),
) {
    let walk_order = match dom.walk_order {
        LoopWalkOrder::Forward => TileWalkOrder::Forward,
        LoopWalkOrder::CyclicFull => TileWalkOrder::CyclicFull,
        LoopWalkOrder::ReverseCausal => TileWalkOrder::ReverseCausal,
    };
    if dom.ping_pong_wgs && dom.sparse_bits {
        let aux = pk_sparse_aux.expect("ping_pong_wgs + sparse_bits requires Pk64SparseAux");
        if is_pk_sparse_scanner {
            emit_pk64_sparse_scan_start(body, spec, dom, aux, loop_id, depth);
            return;
        }
        if role_kind == RoleKind::Consumer && role_threads == 256 {
            let half_tokens = aux.tile_tokens / 2;
            let q_bits_stage_bytes = aux.tile_tokens * 8;
            let head_mask = if spec.packed_heads == 32 {
                0xFFFF_FFFFu32
            } else {
                (1u32 << spec.packed_heads) - 1
            };
            body.extend([
                format!("cvt.u64.u32 %rd_lp{depth}, %r_turn;"),
                format!("L_LP_{loop_id}:"),
            ]);
            emit_ring_cursor(body, depth as u8, 0, aux.stages, 0, 0);
            body.extend([
                format!("mad.lo.u32 %r_bar, %r_rslot, 8, {};", aux.act_full_off),
                "add.u32 %r_bar, %r_bar, %r_smem;".into(),
            ]);
            tc::emit_mbar_wait(body, &format!("L_PK64_CAF_{loop_id}"), "%p_wait", "%r_bar", "%r_rpar", Scope::Cta);
            body.extend([
                "shl.b32 %r_step_a, %r_rslot, 2;".into(),
                "add.u32 %r_step_a, %r_step_a, %r_smem;".into(),
                format!("ld.shared.u32 %r_kidx, [%r_step_a + {}];", aux.stage_kidx_off),
                "setp.eq.u32 %p_done, %r_kidx, 0xFFFFFFFF;".into(),
                format!("@%p_done bra L_LPE_{loop_id};"),
                format!("mad.lo.u32 %r_qb_addr, %r_rslot, {q_bits_stage_bytes}, %r_smem;"),
                format!("add.u32 %r_qb_addr, %r_qb_addr, {};", aux.q_bits_off),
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
                let l_sv = format!("L_PK64_SV_{loop_id}");
                body.extend([
                    "mov.u32 %r_vm_lo, 0;".into(),
                    format!("mov.u32 %r_vm_hi, 0x{head_mask:08X};"),
                    format!("{l_sv}:"),
                    ".pragma \"nounroll\";".into(),
                    "ld.shared.u32 %r_vm_t, [%r_qb_addr];".into(),
                    "and.b32 %r_vm_t, %r_vm_t, %r_kv_bit;".into(),
                    "setp.ne.u32 %p_mask, %r_vm_t, 0;".into(),
                    "@%p_mask or.b32 %r_vm0, %r_vm0, %r_vm_hi;".into(),
                    "add.u32 %r_qb_addr, %r_qb_addr, 8;".into(),
                    format!("shl.b32 %r_vm_hi, %r_vm_hi, {};", spec.packed_heads),
                    "add.u32 %r_vm_lo, %r_vm_lo, 1;".into(),
                    format!("setp.lt.u32 %p_mask, %r_vm_lo, {half_tokens};"),
                    format!("@%p_mask bra {l_sv};"),
                ]);
            }
            let l_ae_d = format!("L_PK64_CAE_{loop_id}");
            body.extend([
                "selp.u32 %r_vm0, %r_vm0, 0, %p_in_kv;".into(),
                "setp.eq.u32 %p_vm, %r_vm0, 0xFFFFFFFF;".into(),
                "vote.sync.ballot.b32 %r_vm_t, %p_vm, 0xffffffff;".into(),
                "setp.eq.u32 %p_vm, %r_vm_t, 0xFFFFFFFF;".into(),
                "bar.warp.sync 0xffffffff;".into(),
                format!("@!%p_l0 bra {l_ae_d};"),
                format!("mad.lo.u32 %r_bar, %r_rslot, 8, {};", aux.act_empty_off),
                "add.u32 %r_bar, %r_bar, %r_smem;".into(),
                "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into(),
                format!("{l_ae_d}:"),
            ]);
            return;
        }
        // Warp 10 (`Q_col/dO_col`) & Warp 11 (`stats`) sparse consumer loop header.
        let l_ae_d = format!("L_PK64_PAE_{loop_id}");
        body.extend([
            format!("mov.u64 %rd_lp{depth}, 0;"),
            format!("L_LP_{loop_id}:"),
        ]);
        emit_ring_cursor(body, depth as u8, 0, aux.stages, 0, 0);
        body.extend([
            format!("mad.lo.u32 %r_bar, %r_rslot, 8, {};", aux.act_full_off),
            "add.u32 %r_bar, %r_bar, %r_smem;".into(),
        ]);
        tc::emit_mbar_wait(body, &format!("L_PK64_PAF_{loop_id}"), "%p_wait", "%r_bar", "%r_rpar", Scope::Cta);
        body.extend([
            "shl.b32 %r_step_a, %r_rslot, 2;".into(),
            "add.u32 %r_step_a, %r_step_a, %r_smem;".into(),
            format!("ld.shared.u32 %r_kidx, [%r_step_a + {}];", aux.stage_kidx_off),
            "setp.eq.u32 %p_done, %r_kidx, 0xFFFFFFFF;".into(),
            format!("@%p_done bra L_LPE_{loop_id};"),
            "bar.warp.sync 0xffffffff;".into(),
            format!("@!%p_l0 bra {l_ae_d};"),
            format!("mad.lo.u32 %r_bar, %r_rslot, 8, {};", aux.act_empty_off),
            "add.u32 %r_bar, %r_bar, %r_smem;".into(),
            "mbarrier.arrive.release.cta.shared::cta.b64 _, [%r_bar];".into(),
            format!("{l_ae_d}:"),
        ]);
        emit_tile_origin_order(body, spec, "%r_kidx", ("%r_q", "%r_bid_bh", "%r_q_head"), None, walk_order);
        return;
    }
    if dom.ping_pong_wgs && role_kind == RoleKind::Consumer && role_threads == 256 {
        body.push(format!("cvt.u64.u32 %rd_lp{depth}, %r_turn;"));
    } else {
        body.push(format!("mov.u64 %rd_lp{depth}, 0;"));
    }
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
        emit_tile_origin_order(body, spec, "%r_kidx", ("%r_q", "%r_bid_bh", "%r_q_head"), None, walk_order);
    }
}

/// Emits the dynamic `LoopDomain` loop backedge (`LoopEnd`) and optional producer sparse sentinel.
pub(crate) fn emit_attention_loop_end(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    dom: LoopDomain,
    (role_kind, role_threads, is_pk_sparse_scanner): (RoleKind, u32, bool),
    pk_sparse_aux: Option<Pk64SparseAux>,
    (loop_id, depth): (usize, u32),
    sparse_prod_sentinel: Option<(u32, u32, u32, u32)>,
) {
    if dom.ping_pong_wgs && dom.sparse_bits && is_pk_sparse_scanner {
        let aux = pk_sparse_aux.expect("ping_pong_wgs + sparse_bits scanner requires Pk64SparseAux");
        emit_pk64_sparse_scan_end(body, spec, aux, loop_id, depth);
        return;
    }
    if dom.ping_pong_wgs && role_kind == RoleKind::Consumer && role_threads == 256 {
        body.extend([
            format!("add.u64 %rd_lp{depth}, %rd_lp{depth}, 2;"),
            format!("bra L_LP_{loop_id};"),
            format!("L_LPE_{loop_id}:"),
        ]);
        return;
    }
    if !dom.ping_pong_wgs && dom.sparse_bits && role_kind == RoleKind::Producer {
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
            if spec.most_tiles() >= stages {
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
            }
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
pub(crate) fn emit_sparse_mma_kv_handoff(
    body: &mut Vec<String>,
    (op_idx, loop_id, depth, stages): (usize, usize, u8, u32),
    aux_off: u32,
    (s_full_off, dp_full_off): (u32, u32),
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
pub(in crate::codegen::cute::schedule) fn emit_attention_tma_load(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    role_ctx: RoleCtx,
    op_idx: usize,
    (param_name, coord_role, vp): (&str, AttentionViewCoordRole, &TmaViewPlan),
    (ring_base, bps, view_base_in_stage, bar_base_off, static_slot, stages, dyn_depth): (
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        Option<u8>,
    ),
) -> Result<(), ScheduleLowerError> {
    let single_warp = role_ctx.span.threads == 32;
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
    match coord_role {
        AttentionViewCoordRole::QueryTile | AttentionViewCoordRole::KeyValueTile => {
            let (is_q, row_reg, bh_reg, head_reg) = match coord_role {
                AttentionViewCoordRole::QueryTile => (true, "%r_q", "%r_bid_bh", "%r_q_head"),
                AttentionViewCoordRole::KeyValueTile => (false, "%r_kv_base", "%r_bid_kv", "%r_kv_head"),
                _ => unreachable!(),
            };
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
        }
        AttentionViewCoordRole::PairKeyLocal => {
            emit_elected_tma_issue(body, "%p_tma", &done, single_warp, |b| {
                emit_tma_desc(b, "%rd_tma_tmp", param_name);
                b.push("mad.lo.u32 %r_kv_local_base, %r_rank, 64, %r_kv_base;".into());
                emit_tma_tile_atoms_copy(
                    b,
                    (mma_dt, SwizzleMode::B128),
                    (vp.inner_elems, 64),
                    ("%r_tma_dst", "%rd_tma_tmp"),
                    surface::tile_rows(spec, "%r_kv_local_base", "%r_bid_kv", "%r_kv_head"),
                    TmaCopy::PairedLoad("%r_bar"),
                );
            });
        }
        AttentionViewCoordRole::PairKeyDqCol => {
            let half_bytes = 64 * vp.inner_elems * 2;
            emit_elected_tma_issue(body, "%p_tma", &done, single_warp, |b| {
                emit_tma_desc(b, "%rd_tma_tmp", param_name);
                b.extend([
                    format!("mul.lo.u32 %r_k_col_base, %r_rank, {};", vp.inner_elems),
                    "add.u32 %r_kv_hi_base, %r_kv_base, 64;".into(),
                ]);
                emit_tma_tile_atoms_offset(
                    b,
                    mma_dt,
                    SwizzleMode::B128,
                    vp.inner_elems,
                    (64, 64, 64),
                    "%r_tma_dst",
                    "%rd_tma_tmp",
                    Some("%r_k_col_base"),
                    "%r_tma_col",
                    surface::tile_rows(spec, "%r_kv_base", "%r_bid_kv", "%r_kv_head"),
                    TmaCopy::PairedLoad("%r_bar"),
                );
                b.push(format!("add.u32 %r_tma_dst, %r_tma_dst, {half_bytes};"));
                emit_tma_tile_atoms_offset(
                    b,
                    mma_dt,
                    SwizzleMode::B128,
                    vp.inner_elems,
                    (64, 64, 64),
                    "%r_tma_dst",
                    "%rd_tma_tmp",
                    Some("%r_k_col_base"),
                    "%r_tma_col",
                    surface::tile_rows(spec, "%r_kv_hi_base", "%r_bid_kv", "%r_kv_head"),
                    TmaCopy::PairedLoad("%r_bar"),
                );
            });
        }
        AttentionViewCoordRole::PairQueryRow { row_offset } => {
            let half_tokens = spec.tile_tokens() / 2;
            emit_elected_tma_issue(body, "%p_tma", &done, single_warp, |b| {
                emit_tma_desc(b, "%rd_tma_tmp", param_name);
                if row_offset == 0 {
                    b.push(format!("mad.lo.u32 %r_load_q, %r_rank, {half_tokens}, %r_q;"));
                } else {
                    b.extend([
                        format!("add.u32 %r_load_q, %r_q, {row_offset};"),
                        format!("mad.lo.u32 %r_load_q, %r_rank, {half_tokens}, %r_load_q;"),
                    ]);
                }
                if spec.packed_heads > 1 {
                    emit_tma_tile_atoms_rolled(
                        b,
                        (mma_dt, SwizzleMode::B128),
                        (vp.inner_elems, 32, half_tokens, half_tokens),
                        ("%r_tma_dst", "%rd_tma_tmp"),
                        None,
                        crate::codegen::tma::TileRows::Tokens { head: "%r_q_head", row: "%r_load_q", batch: "%r_batch" },
                        TmaCopy::PairedLoad("%r_bar"),
                    );
                } else {
                    emit_tma_tile_atoms_rolled(
                        b,
                        (mma_dt, SwizzleMode::B128),
                        (vp.inner_elems, 32, 32, 32),
                        ("%r_tma_dst", "%rd_tma_tmp"),
                        None,
                        surface::tile_rows(spec, "%r_load_q", "%r_bid_bh", "%r_q_head"),
                        TmaCopy::PairedLoad("%r_bar"),
                    );
                }
            });
        }
        AttentionViewCoordRole::PairQueryCol { row_offset } => {
            let half_tokens = spec.tile_tokens() / 2;
            emit_elected_tma_issue(body, "%p_tma", &done, single_warp, |b| {
                emit_tma_desc(b, "%rd_tma_tmp", param_name);
                b.push(format!("mul.lo.u32 %r_k_col_base, %r_rank, {};", vp.inner_elems));
                let row_r = if row_offset == 0 {
                    "%r_q"
                } else {
                    b.push(format!("add.u32 %r_load_q, %r_q, {row_offset};"));
                    "%r_load_q"
                };
                if spec.packed_heads > 1 {
                    emit_tma_tile_atoms_rolled(
                        b,
                        (mma_dt, SwizzleMode::B128),
                        (vp.inner_elems, 64, half_tokens, half_tokens),
                        ("%r_tma_dst", "%rd_tma_tmp"),
                        Some(("%r_k_col_base", "%r_tma_col")),
                        crate::codegen::tma::TileRows::Tokens { head: "%r_q_head", row: row_r, batch: "%r_batch" },
                        TmaCopy::PairedLoad("%r_bar"),
                    );
                    b.extend([
                        format!("add.u32 %r_q_hi, {row_r}, {half_tokens};"),
                        "add.u32 %r_tma_row, %r_tma_dst, 4096;".into(),
                    ]);
                    emit_tma_tile_atoms_rolled(
                        b,
                        (mma_dt, SwizzleMode::B128),
                        (vp.inner_elems, 64, half_tokens, half_tokens),
                        ("%r_tma_row", "%rd_tma_tmp"),
                        Some(("%r_k_col_base", "%r_tma_col")),
                        crate::codegen::tma::TileRows::Tokens { head: "%r_q_head", row: "%r_q_hi", batch: "%r_batch" },
                        TmaCopy::PairedLoad("%r_bar"),
                    );
                } else {
                    emit_tma_tile_atoms_rolled(
                        b,
                        (mma_dt, SwizzleMode::B128),
                        (vp.inner_elems, 64, 64, 32),
                        ("%r_tma_dst", "%rd_tma_tmp"),
                        Some(("%r_k_col_base", "%r_tma_col")),
                        surface::tile_rows(spec, row_r, "%r_bid_bh", "%r_q_head"),
                        TmaCopy::PairedLoad("%r_bar"),
                    );
                }
            });
        }
        _ => {
            return Err(ScheduleLowerError::UnsupportedFeature(format!(
                "op {op_idx}: unsupported attention TMA load coord_role {coord_role:?}"
            )));
        }
    }
    Ok(())
}

/// Lowers ONE `ScheduleOp::AsyncCopy` carrying `TileOpAttachment::TmaTransfer` (`Smem -> Gmem`)
/// for an externally-bound attention `dQ` TMA `ReduceAdd` panel.
pub(in crate::codegen::cute::schedule) fn emit_attention_tma_reduce_panel(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    role_ctx: RoleCtx,
    op_idx: usize,
    (param_name, row_offset, col_offset, vp): (&str, u32, Option<u32>, &TmaViewPlan),
    (smem_src_off, defer_wait): (u32, bool),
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
        let col_reg = col_offset.map(|c| {
            b.push(format!("mov.u32 %r_dq_col_off, {c};"));
            "%r_dq_col_off"
        });
        emit_tma_tile_atoms_offset(
            b,
            MmaDType::Tf32,
            vp.swizzle,
            vp.inner_elems,
            (vp.outer_rows, vp.outer_rows, vp.outer_rows),
            "%r_tma_dst",
            "%rd_tma_tmp",
            col_reg,
            "%r_tma_col",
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
pub(in crate::codegen::cute::schedule) fn emit_attention_copy(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    (kind, op_idx, role_ctx, sub_wg): (AttentionCopyKind, usize, RoleCtx, Option<u8>),
    (src_v, dst_v, cta_group): (&TensorView, &TensorView, u8),
    (src_smem_off, dst_smem_off, dst_ring, panel1_smem_off): (
        Option<u32>,
        Option<u32>,
        Option<RingBinding>,
        Option<u32>,
    ),
    (tmem_slice, loop_depth_for_acc): (Option<&TmemSlice>, Option<usize>),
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
                "add.u32 %r_tmem_do_row, %r_tmem_row, %r_tmem;".into(),
                format!("add.u32 %r_tmem_do_row, %r_tmem_do_row, {dst_col};"),
            ]);
            for atom in 0..(head_cols / 64) {
                if atom > 0 {
                    cute::emit_tcgen05_wait_st(body);
                }
                tc::emit_b128_smem_v4_row_io(
                    body,
                    ("%r_do_addr", "%r_swz", "%r_step_a", "%r_p_off"),
                    atom * 16_384,
                    ("%r_p", 0),
                    ("b32", true),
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
        AttentionCopyKind::GmemStatsToSmem { kind: AttentionStatsKind::Paired64 { q_row_offset } } => {
            let static_off = dst_ring.map_or(dst_smem_off.unwrap_or(0), |rb| rb.static_off);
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
            let q_reg = if q_row_offset == 0 {
                "%r_q"
            } else {
                body.push(format!("add.u32 %r_q_half, %r_q, {q_row_offset};"));
                "%r_q_half"
            };
            emit_kf_stats_stage_store(body, spec, (q_reg, "%r_bid_bh"), &format!("P64ST_{op_idx}"));
            Ok(())
        }
        AttentionCopyKind::GmemStatsToSmem { kind: st_kind } => {
            let base_reg = match st_kind {
                AttentionStatsKind::Lse => "%rd_lse_base",
                AttentionStatsKind::LseTail => "%rd_lse_tail",
                AttentionStatsKind::Delta => "%rd_drow_base",
                AttentionStatsKind::Paired64 { .. } => unreachable!(),
            };
            let chunks = spec.block_q / 32;
            let static_off = dst_ring.map_or(dst_smem_off.unwrap_or(0), |rb| rb.static_off);
            for chunk in 0..chunks {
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
            for chunk in 0..chunks {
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
            for chunk in 0..chunks {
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
            tc::emit_b128_smem_v4_row_io(body, ("%r_ds_addr", "%r_row_swz", "%r_swz", "%r_p_off"), 0, ("%r_p", 0), ("b32", false));
            body.push("add.u32 %r_tmem_col, %r_tmem_dp_row, 64;".into());
            cute::emit_tcgen05_ld(body, cute::Tcgen05LdShape::S32x32b, &r_p32_ref, "%r_tmem_col");
            cute::emit_tcgen05_wait_ld(body);
            tc::emit_b128_smem_v4_row_io(body, ("%r_ds_addr", "%r_row_swz", "%r_swz", "%r_p_off"), 16_384, ("%r_p", 0), ("b32", false));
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
            tc::emit_b128_smem_v4_row_io(body, ("%r_dq_addr", "%r_row_swz", "%r_swz", "%r_p_off"), 0, ("%f_s", 0), ("f32", false));
            tc::emit_b128_smem_v4_row_io(body, ("%r_dq_addr", "%r_row_swz", "%r_swz", "%r_p_off"), 8_192, ("%f_s", 32), ("f32", false));
            if head_cols == 128 {
                body.push("add.u32 %r_tmem_col, %r_tmem_dp_row, 64;".into());
                cute::emit_tcgen05_ld(body, cute::Tcgen05LdShape::S32x32b, &f_s64_ref, "%r_tmem_col");
                cute::emit_tcgen05_wait_ld(body);
                tc::emit_b128_smem_v4_row_io(body, ("%r_dq_addr", "%r_row_swz", "%r_swz", "%r_p_off"), 16_384, ("%f_s", 0), ("f32", false));
                tc::emit_b128_smem_v4_row_io(body, ("%r_dq_addr", "%r_row_swz", "%r_swz", "%r_p_off"), 24_576, ("%f_s", 32), ("f32", false));
            }
            Ok(())
        }
        AttentionCopyKind::TmemToGmemDkv { is_v } if cta_group == 2 => {
            let src_col = tmem_slice
                .ok_or_else(|| ScheduleLowerError::Emit("TmemToGmemDkv requires TMEM src slice".into()))?
                .start;
            let atomic_dkv = spec.bwd_gqa_splits() > 1;
            if let Some(d) = loop_depth_for_acc {
                body.push(format!("setp.ne.u64 %p_acc_kv, %rd_lp{d}, 0;"));
            } else {
                body.push("setp.gt.u32 %p_acc_kv, %r_tiles, 0;".into());
            }
            emit_gradient_bases(body, spec);
            if atomic_dkv {
                body.push("and.pred %p_in_kv, %p_in_kv, %p_acc_kv;".into());
            }
            let store_op = if atomic_dkv { "red.global.add.v4.f32" } else { "st.global.v4.f32" };
            let (row_reg, ptr_reg, base_reg, dim, tag) = if is_v {
                ("%r_tmem_dv_row", "%rd_dv_ptr", "%rd_dv_base", spec.value_dim, format!("P2_DV_{op_idx}"))
            } else {
                ("%r_tmem_dk_row", "%rd_dk_ptr", "%rd_dk_base", spec.head_dim, format!("P2_DK_{op_idx}"))
            };
            body.extend([
                format!("add.u32 {row_reg}, %r_tmem_row, %r_tmem;"),
                format!("add.u32 {row_reg}, {row_reg}, {src_col};"),
            ]);
            let _ = emit_pair_tmem_grad_out(
                body,
                spec,
                Side::Key,
                (row_reg, ptr_reg, base_reg),
                (("%r_kv_tok", "%r_seq_kv"), ("%r_bid_kv", "%r_kv_head")),
                (dim, 32),
                (&tag, (Some("%p_acc_kv"), "%p_in_kv"), store_op),
            );
            if !is_v {
                if spec.surface.rope_pullback.is_some_and(|back| back.key) && !atomic_dkv {
                    body.extend([
                        "and.b32 %r_step_a, %r_tid, 63;".into(),
                        "sub.u32 %r_kv_local_base, %r_kv_tok, %r_step_a;".into(),
                    ]);
                }
                emit_key_rope_pullback_rows(body, spec, !atomic_dkv, 64, "%r_kv_local_base", None, &tag);
            }
            Ok(())
        }
        AttentionCopyKind::TmemPairToGmemDq => {
            let src_col = tmem_slice
                .ok_or_else(|| ScheduleLowerError::Emit("TmemPairToGmemDq requires TMEM src slice".into()))?
                .start;
            body.extend([
                "add.u32 %r_tmem_dq_row, %r_tmem_row, %r_tmem;".into(),
                format!("add.u32 %r_tmem_dq_row, %r_tmem_dq_row, {src_col};"),
                "mad.lo.u32 %r_q_tok, %r_rank, 64, %r_q;".into(),
                "add.u32 %r_q_tok, %r_q_tok, %r_local_row;".into(),
                "setp.lt.u32 %p_in_q, %r_q_tok, %r_seq_q;".into(),
            ]);
            let _ = emit_pair_tmem_grad_out(
                body,
                spec,
                Side::Query,
                ("%r_tmem_dq_row", "%rd_ptr", "%rd_dq_base"),
                (("%r_q_tok", "%r_seq_q"), ("%r_bid_bh", "%r_q_head")),
                (spec.head_dim, 16),
                (&format!("DQ_WS_{op_idx}"), (None, "%p_in_q"), "red.global.add.v4.f32"),
            );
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
        AttentionCopyKind::RegToSmemStMatrixTrans => {
            let block_q = spec.block_q;
            let src_bank = format!("%r_rv{}_", src_v.id);
            let static_off = dst_ring.map_or(dst_smem_off.unwrap_or(0), |rb| rb.static_off);
            if let Some(rb) = dst_ring
                && rb.dyn_cycle.is_some()
            {
                emit_ring_stage_offset(body, rb, "%r_rstage");
                body.extend([
                    format!("add.u32 %r_ds_addr, %r_rstage, {static_off};"),
                    "add.u32 %r_ds_addr, %r_ds_addr, %r_smem;".into(),
                ]);
            } else {
                body.push(format!("add.u32 %r_ds_addr, %r_smem, {static_off};"));
            }
            if role_ctx.span.threads == 256 && sub_wg.is_none() {
                body.push(format!("mad.lo.u32 %r_ds_addr, %r_wg_idx, {}, %r_ds_addr;", block_q * 128));
            }
            for qb in 0..(block_q / 16) {
                let d0 = qb * 4;
                let (s0, s1, s2, s3) = (
                    format!("{src_bank}{d0}"),
                    format!("{src_bank}{}", d0 + 1),
                    format!("{src_bank}{}", d0 + 2),
                    format!("{src_bank}{}", d0 + 3),
                );
                if qb == 0 {
                    body.push("add.u32 %r_p_off, %r_ds_addr, %r_stm_base;".into());
                } else {
                    body.extend([
                        format!("add.u32 %r_p_off, %r_stm_base, {};", qb * 2048),
                        "add.u32 %r_p_off, %r_ds_addr, %r_p_off;".into(),
                    ]);
                }
                cute::emit_stmatrix(
                    body,
                    CopyAtom::StMatrix { matrices: 4, transpose: true },
                    "%r_p_off",
                    &[&s0, &s1, &s2, &s3],
                );
            }
            Ok(())
        }
        AttentionCopyKind::RegToSmemB128Dq => {
            let dst_off = dst_smem_off.ok_or_else(|| {
                ScheduleLowerError::Emit("RegToSmemB128Dq requires SMEM dst offset".into())
            })?;
            let src_bank = format!("%f_rv{}_", src_v.id);
            let dst_rows = dst_v.shape[0] as u32;
            let dst_cols = dst_v.shape[1] as u32;
            body.extend([
                "fence.proxy.async.shared::cta;".into(),
                format!("add.u32 %r_dq_addr, %r_smem, {dst_off};"),
            ]);
            if sub_wg.is_some() {
                tc::emit_hopper_b128_dq_stage_slice(
                    body, (&src_bank, "%r_dq_addr"), (dst_rows, 0, dst_cols, 0), (false, false),
                );
            } else if dst_rows == 64 && dst_cols == 128 && role_ctx.span.threads == 256 {
                let l_wg2 = format!("L_HDQ_WG2_{op_idx}");
                let l_done = format!("L_HDQ_DONE_{op_idx}");
                body.extend([
                    "setp.eq.u32 %p_done, %r_wg_idx, 0;".into(),
                    format!("@!%p_done bra {l_wg2};"),
                ]);
                tc::emit_hopper_b128_dq_stage_slice(
                    body, (&src_bank, "%r_dq_addr"), (64, 0, 64, 0), (false, false),
                );
                body.extend([format!("bra {l_done};"), format!("{l_wg2}:")]);
                tc::emit_hopper_b128_dq_stage_slice(
                    body, (&src_bank, "%r_dq_addr"), (64, 64, 64, 0), (false, false),
                );
                body.push(format!("{l_done}:"));
            } else {
                tc::emit_hopper_b128_dq_stage_slice(
                    body, (&src_bank, "%r_dq_addr"), (dst_rows, 0, dst_cols, 0), (false, false),
                );
            }
            Ok(())
        }
        AttentionCopyKind::RegP32ToSmemXor => {
            let dst_off = dst_smem_off.ok_or_else(|| {
                ScheduleLowerError::Emit("RegP32ToSmemXor requires SMEM dst offset".into())
            })?;
            let src_bank = format!("%f_rv{}_", src_v.id);
            body.push(format!("add.u32 %r_dq_addr, %r_smem, {dst_off};"));
            for g in 0..8u32 {
                let r0 = g * 4;
                if g == 0 {
                    body.push("add.u32 %r_p_off, %r_dq_addr, %r_pf_rel;".into());
                } else {
                    body.extend([
                        format!("xor.b32 %r_step_a, %r_pf_rel, {};", g * 32),
                        "add.u32 %r_p_off, %r_dq_addr, %r_step_a;".into(),
                    ]);
                }
                body.extend([
                    format!("st.shared.v2.f32 [%r_p_off], {{{src_bank}{r0}, {src_bank}{}}};", r0 + 1),
                    format!("st.shared.v2.f32 [%r_p_off + 2048], {{{src_bank}{}, {src_bank}{}}};", r0 + 2, r0 + 3),
                ]);
            }
            Ok(())
        }
        AttentionCopyKind::SmemXorToRegP32 => {
            let src_off = src_smem_off.ok_or_else(|| {
                ScheduleLowerError::Emit("SmemXorToRegP32 requires SMEM src offset".into())
            })?;
            let dst_bank = format!("%f_rv{}_", dst_v.id);
            body.push(format!("add.u32 %r_dq_addr, %r_smem, {src_off};"));
            for g in 0..8u32 {
                let r0 = g * 4;
                if g == 0 {
                    body.push("add.u32 %r_p_off, %r_dq_addr, %r_pf_rel;".into());
                } else {
                    body.extend([
                        format!("xor.b32 %r_step_a, %r_pf_rel, {};", g * 32),
                        "add.u32 %r_p_off, %r_dq_addr, %r_step_a;".into(),
                    ]);
                }
                body.extend([
                    format!("ld.shared.v2.f32 {{{dst_bank}{r0}, {dst_bank}{}}}, [%r_p_off];", r0 + 1),
                    format!("ld.shared.v2.f32 {{{dst_bank}{}, {dst_bank}{}}}, [%r_p_off + 2048];", r0 + 2, r0 + 3),
                ]);
            }
            Ok(())
        }
        AttentionCopyKind::RegToGmemDkv { is_v } => {
            let src_bank = format!("%f_rv{}_", src_v.id);
            let atomic_dkv = spec.bwd_gqa_splits() > 1;
            let skip_zero = format!("L_HDKV_Z_{op_idx}");
            if atomic_dkv {
                body.extend([
                    "setp.eq.u32 %p_done, %r_tiles, 0;".into(),
                    format!("@%p_done bra {skip_zero};"),
                ]);
            }
            emit_gradient_bases(body, spec);
            let (base_reg, dim, tag) = if is_v {
                ("%rd_dv_base", spec.value_dim, format!("HFA3_DV_{op_idx}"))
            } else {
                ("%rd_dk_base", spec.head_dim, format!("HFA3_DK_{op_idx}"))
            };
            emit_two_row_matrix_write_regs(
                body,
                spec,
                Side::Key,
                (dim, 0, head_cols / 8),
                base_reg,
                ("%r_bid_kv", "%r_kv_head"),
                ("%r_seq_kv", "%r_kv_tok0"),
                |i| format!("{src_bank}{i}"),
                atomic_dkv,
                &tag,
            );
            if atomic_dkv {
                body.push(format!("{skip_zero}:"));
            }
            Ok(())
        }
    }
}

/// Emits whole-tile unmasked predicate `%p_whole` for a Hopper 64-key × `block_q`-query fragment.
fn emit_hopper_whole_tile_pred(body: &mut Vec<String>, spec: &AttentionCodegenSpec) {
    body.extend([
        "add.u32 %r_step_a, %r_kv_wg_base, 63;".into(),
        "setp.lt.u32 %p_whole, %r_step_a, %r_seq_kv;".into(),
        format!("add.u32 %r_step_b, %r_q, {};", spec.block_q - 1),
        "setp.lt.u32 %p_m2, %r_step_b, %r_seq_q;".into(),
        "and.pred %p_whole, %p_whole, %p_m2;".into(),
    ]);
    match spec.walk_mask() {
        AttentionMask::Full => {}
        AttentionMask::Causal => {
            body.extend([
                "setp.le.u32 %p_m2, %r_step_a, %r_q;".into(),
                "and.pred %p_whole, %p_whole, %p_m2;".into(),
            ]);
        }
        AttentionMask::SlidingWindow { window_size } => {
            body.extend([
                "setp.le.u32 %p_m2, %r_step_a, %r_q;".into(),
                "and.pred %p_whole, %p_whole, %p_m2;".into(),
                format!("add.u32 %r_step_a, %r_kv_wg_base, {window_size};"),
                "setp.lt.u32 %p_m2, %r_step_b, %r_step_a;".into(),
                "and.pred %p_whole, %p_whole, %p_m2;".into(),
            ]);
        }
    }
}

/// Lowers ONE `ScheduleOp::Reduce` carrying `SoftmaxBwdDsOnly`, `SoftmaxBwdProbs`,
/// `SoftmaxBwdFromProbs`, or `SoftmaxBwdJoint` directly on verified TMEM or Hopper Reg fragments.
pub(in crate::codegen::cute::schedule) fn emit_attention_reduce_bwd(
    body: &mut Vec<String>,
    spec: &AttentionCodegenSpec,
    (kind, op_idx, src_v, dst_v): (ReduceKind, usize, &TensorView, &TensorView),
    (p_view_info, keep_f32_p_in_src): (Option<(BufferId, ScalarDType)>, bool),
    (s_slice, aux_slice, dst_slice): (Option<&TmemSlice>, Option<&TmemSlice>, Option<&TmemSlice>),
    (lse_ring, lse_tail_ring, d_ring): (
        Option<(u32, Option<RingBinding>)>,
        Option<(u32, Option<RingBinding>)>,
        Option<(u32, Option<RingBinding>)>,
    ),
    (pair_smem_dsts, deferred_p_empty_wait, pk_sparse_bits, aux_off): (
        Option<(u32, u32, Option<u32>)>,
        Option<(u32, Scope, u8)>,
        bool,
        u32,
    ),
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
                "add.u32 %r_tmem_s_row, %r_tmem_row, %r_tmem;".into(),
                format!("add.u32 %r_tmem_s_row, %r_tmem_s_row, {s_col};"),
                "add.u32 %r_tmem_dp_row, %r_tmem_row, %r_tmem;".into(),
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
        ReduceKind::SoftmaxBwdProbs { keys_first: true, .. } if s_slice.is_none() => {
            let block_q = spec.block_q;
            let s_groups = block_q / 8;
            let s_regs = s_groups * 4;
            let s_bank = format!("%f_rv{}_", src_v.id);
            let p_bank = format!("%r_rv{}_", dst_v.id);
            let emit_hopper_stats_addr =
                |body: &mut Vec<String>, dst_reg: &str, info: Option<(u32, Option<RingBinding>)>| {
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
                    body.push(format!("add.u32 {dst_reg}, {dst_reg}, %r_q_col_off;"));
                };
            emit_hopper_stats_addr(body, "%r_lse_addr", lse_ring);
            if spec.keeps_tail() {
                emit_hopper_stats_addr(body, "%r_lt_addr", lse_tail_ring);
            }
            let emit_body = |body: &mut Vec<String>, masked: bool| {
                for g in 0..s_groups {
                    let r0 = g * 4;
                    let off = g * 32;
                    body.push(format!("ld.shared.v2.f32 {{%f_l0, %f_l1}}, [%r_lse_addr + {off}];"));
                    if spec.keeps_tail() {
                        body.push(format!("ld.shared.v2.f32 {{%f_lt0, %f_lt1}}, [%r_lt_addr + {off}];"));
                    }
                    for (i, lse_r, lt_r, k_reg, col_d) in [
                        (r0, "%f_l0", "%f_lt0", "%r_kv_tok0", 0u32),
                        (r0 + 1, "%f_l1", "%f_lt1", "%r_kv_tok0", 1),
                        (r0 + 2, "%f_l0", "%f_lt0", "%r_kv_tok1", 0),
                        (r0 + 3, "%f_l1", "%f_lt1", "%r_kv_tok1", 1),
                    ] {
                        body.push(format!("fma.rn.f32 {s_bank}{i}, {s_bank}{i}, %f_scale, {lse_r};"));
                        if spec.keeps_tail() {
                            body.push(format!("add.f32 {s_bank}{i}, {s_bank}{i}, {lt_r};"));
                        }
                        body.push(format!("{ex2} {s_bank}{i}, {s_bank}{i};"));
                        if masked {
                            body.extend([
                                "shl.b32 %r_step_a, %r_col_lane, 1;".into(),
                                format!("add.u32 %r_q_tok, %r_q, {};", g * 8 + col_d),
                                "add.u32 %r_q_tok, %r_q_tok, %r_step_a;".into(),
                                format!("setp.lt.u32 %p_mask, {k_reg}, %r_seq_kv;"),
                                "setp.lt.u32 %p_m2, %r_q_tok, %r_seq_q;".into(),
                                "and.pred %p_mask, %p_mask, %p_m2;".into(),
                            ]);
                            match spec.walk_mask() {
                                AttentionMask::Full => {}
                                AttentionMask::Causal => {
                                    body.extend([
                                        format!("setp.le.u32 %p_m2, {k_reg}, %r_q_tok;"),
                                        "and.pred %p_mask, %p_mask, %p_m2;".into(),
                                    ]);
                                }
                                AttentionMask::SlidingWindow { window_size } => {
                                    body.extend([
                                        format!("setp.le.u32 %p_m2, {k_reg}, %r_q_tok;"),
                                        "and.pred %p_mask, %p_mask, %p_m2;".into(),
                                        format!("sub.u32 %r_step_a, %r_q_tok, {k_reg};"),
                                        format!("setp.lt.u32 %p_m2, %r_step_a, {window_size};"),
                                        "and.pred %p_mask, %p_mask, %p_m2;".into(),
                                    ]);
                                }
                            }
                            body.push(format!("selp.f32 {s_bank}{i}, {s_bank}{i}, 0f00000000, %p_mask;"));
                        }
                    }
                }
            };
            let l_mask = format!("L_HP1_MASK_{op_idx}");
            let l_pack = format!("L_HP1_PACK_{op_idx}");
            emit_hopper_whole_tile_pred(body, spec);
            body.push(format!("@!%p_whole bra {l_mask};"));
            emit_body(body, false);
            body.extend([format!("bra {l_pack};"), format!("{l_mask}:")]);
            emit_body(body, true);
            body.push(format!("{l_pack}:"));
            for qb in 0..(block_q / 16) {
                let (r0, r1) = (qb * 8, qb * 8 + 4);
                let p0 = qb * 4;
                body.extend([
                    format!("cvt.rn.bf16x2.f32 {p_bank}{p0}, {s_bank}{}, {s_bank}{r0};", r0 + 1),
                    format!("cvt.rn.bf16x2.f32 {p_bank}{}, {s_bank}{}, {s_bank}{};", p0 + 1, r0 + 3, r0 + 2),
                    format!("cvt.rn.bf16x2.f32 {p_bank}{}, {s_bank}{}, {s_bank}{r1};", p0 + 2, r1 + 1),
                    format!("cvt.rn.bf16x2.f32 {p_bank}{}, {s_bank}{}, {s_bank}{};", p0 + 3, r1 + 3, r1 + 2),
                ]);
            }
            if keep_f32_p_in_src {
                for i in 0..s_regs {
                    body.push(format!("mul.f32 {s_bank}{i}, {s_bank}{i}, %f_scale_ln;"));
                }
            }
            Ok(())
        }
        ReduceKind::SoftmaxBwdFromProbs { keys_first: true, .. } if s_slice.is_none() => {
            let block_q = spec.block_q;
            let s_groups = block_q / 8;
            let dp_bank = format!("%f_rv{}_", src_v.id);
            let dst_bank = format!("%r_rv{}_", dst_v.id);
            let (p_vid, p_dt) = p_view_info.ok_or_else(|| {
                ScheduleLowerError::Emit("Hopper SoftmaxBwdFromProbs requires p_view".into())
            })?;
            let unpack_p = p_dt != ScalarDType::F32;
            let p_bank = if unpack_p {
                format!("%r_rv{p_vid}_")
            } else {
                format!("%f_rv{p_vid}_")
            };
            let (static_off, rb) = d_ring.unwrap_or((0, None));
            if let Some(binding) = rb
                && binding.dyn_cycle.is_some()
            {
                emit_ring_stage_offset(body, binding, "%r_rstage");
                body.extend([
                    format!("add.u32 %r_d_addr, %r_rstage, {};", binding.static_off),
                    "add.u32 %r_d_addr, %r_d_addr, %r_smem;".into(),
                ]);
            } else {
                let eff = rb.map_or(static_off, |b| b.static_off);
                body.push(format!("add.u32 %r_d_addr, %r_smem, {eff};"));
            }
            body.push("add.u32 %r_d_addr, %r_d_addr, %r_q_col_off;".into());
            if spec.surface.output_only && !unpack_p {
                emit_hopper_whole_tile_pred(body, spec);
            }
            for g in 0..s_groups {
                let r0 = g * 4;
                let off = g * 32;
                body.push(format!("ld.shared.v2.f32 {{%f_l0, %f_l1}}, [%r_d_addr + {off}];"));
                for (pair_idx, (i0, i1)) in [(r0, r0 + 1), (r0 + 2, r0 + 3)].into_iter().enumerate() {
                    if unpack_p {
                        let pr = 2 * g + pair_idx as u32;
                        body.extend([
                            format!("shl.b32 %r_step_a, {p_bank}{pr}, 16;"),
                            "mov.b32 %f_lt0, %r_step_a;".into(),
                            format!("and.b32 %r_step_b, {p_bank}{pr}, 0xffff0000;"),
                            "mov.b32 %f_lt1, %r_step_b;".into(),
                        ]);
                    }
                    for (i, d_r, p_reg, col_d) in [
                        (i0, "%f_l0", "%f_lt0", 0u32),
                        (i1, "%f_l1", "%f_lt1", 1u32),
                    ] {
                        body.push(format!("add.f32 {dp_bank}{i}, {dp_bank}{i}, {d_r};"));
                        if spec.surface.output_only {
                            let skip = format!("L_HP2_SG_{op_idx}_{g}_{i}");
                            body.push(format!("@%p_whole bra {skip};"));
                            match spec.walk_mask() {
                                AttentionMask::Full => body.push(format!("@%p_kv_le1 mov.f32 {dp_bank}{i}, 0f00000000;")),
                                AttentionMask::Causal => {
                                    body.extend([
                                        "shl.b32 %r_step_a, %r_col_lane, 1;".into(),
                                        format!("add.u32 %r_q_tok, %r_q, {};", g * 8 + col_d),
                                        "add.u32 %r_q_tok, %r_q_tok, %r_step_a;".into(),
                                        "setp.eq.u32 %p_m2, %r_q_tok, 0;".into(),
                                        "or.pred %p_m2, %p_m2, %p_kv_le1;".into(),
                                        format!("@%p_m2 mov.f32 {dp_bank}{i}, 0f00000000;"),
                                    ]);
                                }
                                AttentionMask::SlidingWindow { window_size: 1 } => {
                                    body.push(format!("mov.f32 {dp_bank}{i}, 0f00000000;"));
                                }
                                AttentionMask::SlidingWindow { .. } => {
                                    body.extend([
                                        "shl.b32 %r_step_a, %r_col_lane, 1;".into(),
                                        format!("add.u32 %r_q_tok, %r_q, {};", g * 8 + col_d),
                                        "add.u32 %r_q_tok, %r_q_tok, %r_step_a;".into(),
                                        "setp.eq.u32 %p_m2, %r_q_tok, 0;".into(),
                                        "or.pred %p_m2, %p_m2, %p_kv_le1;".into(),
                                        "setp.ge.u32 %p_mask, %r_q_tok, %r_sg_cut;".into(),
                                        "or.pred %p_m2, %p_m2, %p_mask;".into(),
                                        format!("@%p_m2 mov.f32 {dp_bank}{i}, 0f00000000;"),
                                    ]);
                                }
                            }
                            body.push(format!("{skip}:"));
                        }
                        if unpack_p {
                            body.extend([
                                format!("setp.eq.f32 %p_m2, {p_reg}, 0f00000000;"),
                                format!("mul.f32 {p_reg}, {p_reg}, %f_scale_ln;"),
                                format!("mul.f32 {dp_bank}{i}, {p_reg}, {dp_bank}{i};"),
                                format!("selp.f32 {dp_bank}{i}, 0f00000000, {dp_bank}{i}, %p_m2;"),
                            ]);
                        } else {
                            body.extend([
                                format!("setp.eq.f32 %p_m2, {p_bank}{i}, 0f00000000;"),
                                format!("mul.f32 {dp_bank}{i}, {p_bank}{i}, {dp_bank}{i};"),
                                format!("selp.f32 {dp_bank}{i}, 0f00000000, {dp_bank}{i}, %p_m2;"),
                            ]);
                        }
                    }
                }
            }
            for qb in 0..(block_q / 16) {
                let (r0, r1) = (qb * 8, qb * 8 + 4);
                let d0 = qb * 4;
                body.extend([
                    format!("cvt.rn.bf16x2.f32 {dst_bank}{d0}, {dp_bank}{}, {dp_bank}{r0};", r0 + 1),
                    format!("cvt.rn.bf16x2.f32 {dst_bank}{}, {dp_bank}{}, {dp_bank}{};", d0 + 1, r0 + 3, r0 + 2),
                    format!("cvt.rn.bf16x2.f32 {dst_bank}{}, {dp_bank}{}, {dp_bank}{r1};", d0 + 2, r1 + 1),
                    format!("cvt.rn.bf16x2.f32 {dst_bank}{}, {dp_bank}{}, {dp_bank}{};", d0 + 3, r1 + 3, r1 + 2),
                ]);
            }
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
        ReduceKind::SoftmaxBwdJoint {
            keys_first: true,
            p_tmem_slice: None,
            ds_tmem_slice: None,
            turn_mode,
            ..
        } => {
            let s_col = s_slice
                .ok_or_else(|| ScheduleLowerError::Emit("Pair SoftmaxBwdJoint requires TMEM s slice".into()))?
                .start;
            let dp_col = aux_slice
                .ok_or_else(|| ScheduleLowerError::Emit("Pair SoftmaxBwdJoint requires TMEM dp slice".into()))?
                .start;
            let (p_off, ds_off, ds_dq_off) = pair_smem_dsts.ok_or_else(|| {
                ScheduleLowerError::Emit("Pair SoftmaxBwdJoint requires SMEM p/ds offsets".into())
            })?;
            let (st_static, st_rb) = lse_ring.unwrap_or((0, None));
            if let Some(binding) = st_rb
                && binding.dyn_cycle.is_some()
            {
                emit_ring_stage_offset(body, binding, "%r_rstage");
                body.extend([
                    format!("add.u32 %r_st_addr, %r_rstage, {};", binding.static_off),
                    "add.u32 %r_st_addr, %r_st_addr, %r_smem;".into(),
                ]);
            } else {
                let eff = st_rb.map_or(st_static, |b| b.static_off);
                body.push(format!("add.u32 %r_st_addr, %r_smem, {eff};"));
            }
            body.extend([
                "shl.b32 %r_step_a, %r_half, 7;".into(),
                "add.u32 %r_st_addr, %r_st_addr, %r_step_a;".into(),
            ]);
            if turn_mode == 2 {
                body.extend([
                    "add.u32 %r_tmem_s_row, %r_tmem_row, %r_tmem;".into(),
                    "mad.lo.u32 %r_tmem_s_row, %r_turn, 64, %r_tmem_s_row;".into(),
                    format!("add.u32 %r_tmem_s_row, %r_tmem_s_row, {s_col};"),
                    format!("add.u32 %r_tmem_dp_row, %r_tmem_s_row, {};", dp_col - s_col),
                    "mad.lo.u32 %r_p_st_base, %r_turn, 16384, %r_smem;".into(),
                    format!("add.u32 %r_p_st_base, %r_p_st_base, {p_off};"),
                    format!("add.u32 %r_ds_st_base, %r_p_st_base, {};", ds_off - p_off),
                ]);
            } else {
                body.extend([
                    "add.u32 %r_tmem_s_row, %r_tmem_row, %r_tmem;".into(),
                    format!("add.u32 %r_tmem_s_row, %r_tmem_s_row, {s_col};"),
                    "add.u32 %r_tmem_dp_row, %r_tmem_row, %r_tmem;".into(),
                    format!("add.u32 %r_tmem_dp_row, %r_tmem_dp_row, {dp_col};"),
                    format!("add.u32 %r_p_st_base, %r_smem, {p_off};"),
                    format!("add.u32 %r_ds_st_base, %r_smem, {ds_off};"),
                ]);
            }
            let q_turn = if turn_mode == 1 {
                body.push("add.u32 %r_q_turn, %r_q, 64;".into());
                "%r_q_turn"
            } else {
                "%r_q"
            };
            if ds_dq_off.is_some() {
                body.extend([
                    format!("setp.eq.u32 %p_same_cta, %r_rank, {turn_mode};"),
                    "not.pred %p_peer_cta, %p_same_cta;".into(),
                ]);
            }
            if !(turn_mode == 2 && pk_sparse_bits) {
                body.push(format!("mad.lo.u32 %r_q_half, %r_half, 32, {q_turn};"));
                emit_kf_64col_vis_mask(body, spec, q_turn, "%r_q_half", true);
            }
            emit_pair_64q_comp_chunks(
                body,
                spec,
                ex2,
                &format!("P2J_{op_idx}"),
                |b| {
                    if let Some((pe_bar_off, pe_scope, pe_depth)) = deferred_p_empty_wait {
                        let l_free = format!("L_P2J_PEF_{op_idx}");
                        b.extend([
                            format!("setp.lt.u64 %p_rskip, %rd_lp{pe_depth}, 2;"),
                            format!("@%p_rskip bra {l_free};"),
                        ]);
                        emit_ring_cursor(b, pe_depth, 0, 2, 0, 1);
                        b.extend([
                            format!("mad.lo.u32 %r_bar, %r_rslot, 8, {pe_bar_off};"),
                            "add.u32 %r_bar, %r_bar, %r_smem;".into(),
                        ]);
                        tc::emit_mbar_wait(
                            b,
                            &format!("L_P2J_PEW_{op_idx}"),
                            "%p_wait",
                            "%r_bar",
                            "%r_rpar",
                            pe_scope,
                        );
                        b.extend([
                            "fence.proxy.async.shared::cta;".into(),
                            format!("{l_free}:"),
                        ]);
                    }
                },
                |b, swz_reg| {
                    b.extend([
                        format!("add.u32 %r_p_off, %r_p_st_base, {swz_reg};"),
                        "st.shared.v4.b32 [%r_p_off], {%r_p0, %r_p1, %r_p2, %r_p3};".into(),
                        format!("add.u32 %r_p_off, %r_ds_st_base, {swz_reg};"),
                        "st.shared.v4.b32 [%r_p_off], {%r_ds0, %r_ds1, %r_ds2, %r_ds3};".into(),
                    ]);
                    if ds_dq_off.is_some() {
                        b.extend([
                            format!("@%p_same_cta add.u32 %r_p_off, %r_ds_dq_local, {swz_reg};"),
                            "@%p_same_cta st.shared.v4.b32 [%r_p_off], {%r_ds0, %r_ds1, %r_ds2, %r_ds3};".into(),
                            format!("@%p_peer_cta cvt.u64.u32 %rd_p_peer, {swz_reg};"),
                            "@%p_peer_cta add.u64 %rd_p_peer, %rd_ds_dq_peer, %rd_p_peer;".into(),
                            "@%p_peer_cta st.shared::cluster.v4.b32 [%rd_p_peer], {%r_ds0, %r_ds1, %r_ds2, %r_ds3};".into(),
                        ]);
                    }
                },
            );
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
    uses_hopper_bwd: bool,
    uses_pair_bwd: bool,
    uses_pk_sparse: bool,
) {
    let dq_causal_remap = spec.direction == attn::AttentionDirection::BackwardDq
        && spec.walk_mask() == AttentionMask::Causal
        && spec.surface.spans.is_none();
    let (_, kf_causal_remap, _) = kf_loop_mode(spec);
    let causal_remap = if uses_128_bwd || uses_hopper_bwd || uses_pair_bwd {
        kf_causal_remap
    } else {
        dq_causal_remap
    };
    let row_tags: &[&str] = if uses_pair_bwd {
        &["0", "1"]
    } else if uses_128_bwd || uses_hopper_bwd {
        &[]
    } else {
        &["0"]
    };
    reg_decls.extend(surface::surface_registers(spec, row_tags));
    reg_decls.extend(tma_atom_loop_registers());
    reg_decls.extend(surface::causal_grid_remap_registers(causal_remap));
    if uses_pair_bwd {
        let mut preds = vec![
            "%p_l0", "%p_leader", "%p_mma", "%p_same_cta", "%p_peer_cta", "%p_acc_kv", "%p_in_q",
            "%p_in_kv", "%p_mask", "%p_m2", "%p_vm", "%p_cyc", "%p_zero_more",
        ];
        if spec.surface.output_only {
            preds.extend(["%p_kv_le1", "%p_any_sg"]);
        }
        if uses_pk_sparse {
            preds.extend(["%p_has_next", "%p_bt_ok"]);
        }
        let mut u32s = vec![
            "%r_warp", "%r_lane", "%r_wq", "%r_wg_idx", "%r_local_row", "%r_half", "%r_ctarank",
            "%r_rank", "%r_peer", "%r_turn", "%r_smem32", "%r_p_st_base", "%r_ds_st_base",
            "%r_ds_dq_local", "%r_st_addr", "%r_k_col_base", "%r_tma_col", "%r_tma_row",
            "%r_load_q", "%r_q_turn", "%r_tmem_row", "%r_tmem_dk_row", "%r_tmem_dv_row",
            "%r_tmem_s_row", "%r_tmem_dp_row", "%r_tmem_dq_row", "%r_tmem_col", "%r_bid_kv_blk",
            "%r_bid_kv", "%r_bid_bh", "%r_kv_base", "%r_kv_local_base", "%r_kv_hi_base",
            "%r_kv_tok", "%r_seq_q", "%r_seq_kv", "%r_q0", "%r_q_end", "%r_q_lim", "%r_q_tiles",
            "%r_cyc_off", "%r_cyc_tmp", "%r_tiles", "%r_kidx", "%r_q", "%r_q_half", "%r_q_tok",
            "%r_row_swz", "%r_step_a", "%r_step_b", "%r_p_off", "%r_swz", "%r_vm_lo", "%r_vm_hi",
            "%r_vm_t", "%r_vm0", "%r_vm1", "%r_zero_left",
        ];
        if spec.packed_heads > 1 {
            u32s.push("%r_q_hi");
        }
        if uses_pk_sparse {
            u32s.extend([
                "%r_bt_w0", "%r_bt_any", "%r_bt_s0_0", "%r_bt_s0_1", "%r_bt_s1_0", "%r_bt_s1_1",
                "%r_bt_lo", "%r_bt_hi", "%r_bt_bw", "%r_bt_rm", "%r_kv_bit", "%r_kv_woff",
                "%r_qb_addr",
            ]);
        }
        if spec.surface.output_only
            && matches!(spec.walk_mask(), AttentionMask::SlidingWindow { window_size } if window_size >= 2)
        {
            u32s.push("%r_sg_cut");
        }
        let mut extra_u64s: Vec<&str> = vec![
            "%rd_tma_tmp", "%rd_dk_ptr", "%rd_dv_ptr", "%rd_ds_dq_peer", "%rd_p_peer", "%rd_vm",
            "%rd_zero_dst",
        ];
        if uses_pk_sparse {
            extra_u64s.push("%rd_bt_ptr");
        }
        reg_decls.extend([
            PtxRegDecl::named(PtxType::Pred, &preds),
            PtxRegDecl::named(PtxType::B16, &["%rh_mcast"]),
            PtxRegDecl::bank(PtxType::B32, "%r_p", 4),
            PtxRegDecl::bank(PtxType::B32, "%r_ds", 4),
            PtxRegDecl::named(PtxType::U32, &u32s),
            bwd_tma_u64_regs(&extra_u64s),
        ]);
        reg_decls.extend(kf_compute_f32_regs(spec.softcap, spec.keeps_tail()));
    }
    if uses_hopper_bwd {
        let mut preds = vec![
            "%p_l0", "%p_in_q", "%p_in_row", "%p_whole", "%p_mask", "%p_m2", "%p_dq_odd", "%p_cyc",
        ];
        if spec.surface.output_only {
            preds.push("%p_kv_le1");
        }
        let mut u32s = vec![
            "%r_warp", "%r_lane", "%r_wg_idx", "%r_h_wrow", "%r_group", "%r_col_lane", "%r_smem32",
            "%r_seq_q", "%r_seq_kv", "%r_bid_kv_blk", "%r_bid_kv", "%r_bid_bh", "%r_kv_base",
            "%r_kv_wg_base", "%r_local_k", "%r_local_q", "%r_kv_tok0", "%r_kv_tok1", "%r_q",
            "%r_q0", "%r_q_end", "%r_q_lim", "%r_q_tiles", "%r_q_tok", "%r_cyc_off", "%r_cyc_tmp",
            "%r_tiles", "%r_kidx", "%r_ds_addr", "%r_dq_addr", "%r_st_addr", "%r_lse_addr",
            "%r_lt_addr", "%r_d_addr", "%r_dq_col_off", "%r_tma_col", "%r_pf_rel", "%r_stm_q",
            "%r_stm_k", "%r_stm_base", "%r_q_col_off", "%r_p_off", "%r_step_a", "%r_step_b",
            "%r_dq_line0", "%r_dq_l0", "%r_dq_y", "%r_dq_y1", "%r_dq_at", "%r_col_base",
            "%r_row_cur", "%r_col_cur",
        ];
        if spec.surface.output_only
            && matches!(spec.walk_mask(), AttentionMask::SlidingWindow { window_size } if window_size >= 2)
        {
            u32s.push("%r_sg_cut");
        }
        reg_decls.extend([
            PtxRegDecl::named(PtxType::Pred, &preds),
            PtxRegDecl::named(PtxType::U32, &u32s),
            bwd_tma_u64_regs(&["%rd_tma_tmp", "%rd_out"]),
            PtxRegDecl::bank(PtxType::F32, "%f_st_v", spec.block_q / 32),
            PtxRegDecl::named(
                PtxType::F32,
                &[
                    "%f_scale", "%f_scale_ln", "%f_l0", "%f_l1", "%f_lt0", "%f_lt1",
                    "%f_dq_s0", "%f_dq_s1", "%f_dq_add0", "%f_dq_add1", "%f_ds_scale",
                ],
            ),
        ]);
    }
    if uses_128_bwd && !uses_hopper_bwd && !uses_pair_bwd {
        let mut preds = vec![
            "%p_l0", "%p_acc_kv", "%p_in_q", "%p_in_kv", "%p_is_wg1", "%p_vm", "%p_mask",
            "%p_m2", "%p_cyc", "%p_zero_more",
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
            "%r_vm1", "%r_wg_q_off", "%r_zero_left",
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
            bwd_tma_u64_regs(&["%rd_tma_tmp", "%rd_dk_ptr", "%rd_dv_ptr", "%rd_vm", "%rd_zero_dst"]),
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
