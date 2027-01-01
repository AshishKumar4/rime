//! Masked softmax reconstruction and pullback over register and tensor-memory fragments.

use super::fragment::{
    Domain, IndexSlots, emit_64bit_range_mask, emit_ring_cursor,
    emit_ring_or_static_smem_addr, emit_rslot_bar_wait, emit_softcap_from_z_f32,
    emit_tmem_ld_issue_at, emit_tmem_row_at, emit_tmem_st_at, emit_tmem_st_p32, emit_warp_all_visible,
};
use super::tma_ring::RingBinding;
use super::{ScheduleLowerError, TmemSlice};
use crate::codegen::cute;
use rime_schedule::ir::{BufferId, ScalarDType, Scope, TensorView};
use rime_schedule::tile_graph::{FragmentTurn, ProbabilityInput, ProbabilityStore, ReduceKind, TileMask};

fn emit_softcap_z(body: &mut Vec<String>, spec: &Domain<'_>, sr: &str, z: &str) {
    let div = if spec.exact_softcap { "div.rn.f32" } else { "div.approx.f32" };
    body.push(format!("{div} {z}, {sr}, %f_cap;"));
}

pub(super) fn emit_f32x2_scale_ex2_8(
    body: &mut Vec<String>,
    bank: &str,
    r0: u32,
    scale2: Option<&str>,
    lse: [&str; 4],
    lt: Option<[&str; 4]>,
    ex2: &str,
) {
    for p in 0..4u32 {
        let c = r0 + p * 2;
        body.extend([
            format!("mov.b64 %rd_v{p}, {{{bank}{c}, {bank}{}}};", c + 1),
            match scale2 {
                Some(scale) => format!("fma.rn.f32x2 %rd_v{p}, %rd_v{p}, {scale}, {};", lse[p as usize]),
                None => format!("add.rn.f32x2 %rd_v{p}, %rd_v{p}, {};", lse[p as usize]),
            },
        ]);
    }
    if let Some(lt) = lt {
        for (p, r) in lt.into_iter().enumerate() {
            body.push(format!("add.rn.f32x2 %rd_v{p}, %rd_v{p}, {r};"));
        }
    }
    for p in 0..4u32 {
        let c = r0 + p * 2;
        body.push(format!("mov.b64 {{{bank}{c}, {bank}{}}}, %rd_v{p};", c + 1));
    }
    for i in 0..8u32 {
        body.push(format!("{ex2} {bank}{}, {bank}{};", r0 + i, r0 + i));
    }
}

fn emit_pack_bf16_quads(body: &mut Vec<String>, block_q: u32, src_bank: &str, dst_bank: &str) {
    for qb in 0..(block_q / 16) {
        let (r0, r1, p0) = (qb * 8, qb * 8 + 4, qb * 4);
        body.extend([
            format!("cvt.rn.bf16x2.f32 {dst_bank}{p0}, {src_bank}{}, {src_bank}{r0};", r0 + 1),
            format!("cvt.rn.bf16x2.f32 {dst_bank}{}, {src_bank}{}, {src_bank}{};", p0 + 1, r0 + 3, r0 + 2),
            format!("cvt.rn.bf16x2.f32 {dst_bank}{}, {src_bank}{}, {src_bank}{r1};", p0 + 2, r1 + 1),
            format!("cvt.rn.bf16x2.f32 {dst_bank}{}, {src_bank}{}, {src_bank}{};", p0 + 3, r1 + 3, r1 + 2),
        ]);
    }
}

fn emit_load_stats_v2_b64(body: &mut Vec<String>, pfx: &str, addr: &str, c8: u32) {
    body.extend([
        format!("ld.shared.v2.b64 {{{pfx}0, {pfx}1}}, [{addr} + {}];", c8 * 4),
        format!("ld.shared.v2.b64 {{{pfx}2, {pfx}3}}, [{addr} + {}];", (c8 + 4) * 4),
    ]);
}

fn emit_load_stats_v4_f32(body: &mut Vec<String>, pfx: &str, addr: &str, c8: u32) {
    body.extend([
        format!("ld.shared.v4.f32 {{{pfx}0, {pfx}1, {pfx}2, {pfx}3}}, [{addr} + {}];", c8 * 4),
        format!("ld.shared.v4.f32 {{{pfx}4, {pfx}5, {pfx}6, {pfx}7}}, [{addr} + {}];", (c8 + 4) * 4),
    ]);
}

/// Shared Layout B 64Q-turn 4×8-col `LDTM.x32` + `emit_column_8col_alu` + BF16 pack loop with caller hooks
/// for deferred SMEM-free wait (`on_before_first_store`) and per-chunk SMEM/cluster stores (`on_store`).
fn emit_paired_chunks(
    body: &mut Vec<String>,
    spec: &Domain<'_>,
    ex2: &str,
    tag: &str,
    mut on_before_first_store: impl FnMut(&mut Vec<String>),
    mut on_store: impl FnMut(&mut Vec<String>, &str),
) {
    emit_tmem_ld_issue_at(body, "%r_tmem_s_row", 0, 32, ("%f_s", 0));
    emit_tmem_ld_issue_at(body, "%r_tmem_dp_row", 0, 32, ("%f_dp", 0));
    emit_column_stats_preload(body, spec, 0);
    cute::emit_tcgen05_wait_ld(body);
    for ch in 0..2u32 {
        let col_base = ch * 16;
        if ch > 0 {
            emit_column_stats_preload(body, spec, col_base);
        }
        for half in 0..2u32 {
            let reg_off = col_base + half * 8;
            let col8 = col_base + half * 8;
            let skip_mask = format!("L_{tag}_NOMASK_{ch}_{half}");
            emit_column_8col_alu(body, spec, ex2, "%r_q_half", reg_off, col8, Some(&skip_mask));
            if half == 0 {
                emit_column_stats_preload(body, spec, col_base + 8);
            }
            for p in 0..4u32 {
                body.push(format!("cvt.rn.bf16x2.f32 %r_p{p}, %f_p{}, %f_p{};", p * 2 + 1, p * 2));
                body.push(format!("cvt.rn.bf16x2.f32 %r_ds{p}, %f_s{}, %f_s{};", reg_off + p * 2 + 1, reg_off + p * 2));
            }
            if ch == 0 && half == 0 {
                on_before_first_store(body);
            }
            let swz_reg = if col8 == 0 {
                "%r_row_swz"
            } else {
                body.push(format!("xor.b32 %r_swz, %r_row_swz, {};", col8 * 2));
                "%r_swz"
            };
            on_store(body, swz_reg);
        }
    }
}

fn emit_column_64col_vis_mask(body: &mut Vec<String>, spec: &Domain<'_>, q_reg: &str, sg_q_reg: &str, single_word: bool) {
    match spec.mask {
        TileMask::Full => body.extend([
            format!("mov.u32 %r_vm_lo, {q_reg};"),
            format!("add.u32 %r_vm_hi, {q_reg}, 64;"),
            "min.u32 %r_vm_hi, %r_vm_hi, %r_seq_q;".into(),
        ]),
        TileMask::LowerTriangle => body.extend([
            format!("max.u32 %r_vm_lo, {q_reg}, %r_kv_tok;"),
            format!("add.u32 %r_vm_hi, {q_reg}, 64;"),
            "min.u32 %r_vm_hi, %r_vm_hi, %r_seq_q;".into(),
        ]),
        TileMask::LowerBand { width: window_size } => body.extend([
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
        emit_warp_all_visible(body);
    }
    if spec.output_only {
        body.push("setp.le.u32 %p_kv_le1, %r_seq_kv, 1;".into());
        match spec.mask {
            TileMask::Full => body.extend([
                "mov.pred %p_any_sg, %p_kv_le1;".into(),
                "not.pred %p_m2, %p_any_sg;".into(),
                "and.pred %p_vm, %p_vm, %p_m2;".into(),
            ]),
            TileMask::LowerTriangle => body.extend([
                format!("setp.eq.u32 %p_any_sg, {sg_q_reg}, 0;"),
                "or.pred %p_any_sg, %p_any_sg, %p_kv_le1;".into(),
                "not.pred %p_m2, %p_any_sg;".into(),
                "and.pred %p_vm, %p_vm, %p_m2;".into(),
            ]),
            TileMask::LowerBand { width: 1 } => {
                body.push("setp.lt.u32 %p_vm, %r_tid, 0;".into());
            }
            TileMask::LowerBand { .. } => body.extend([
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

/// Preloads 8 columns of negated `LSE` (and negated `lse_tail` when `spec.residual`) as packed
/// `.b64` `f32x2` pairs outside `@!%p_vm` branching so SMEM loads overlap TMEM waits and BF16 packing.
fn emit_column_stats_preload(body: &mut Vec<String>, spec: &Domain<'_>, col8: u32) {
    if spec.softcap {
        return;
    }
    body.extend([
        format!("ld.shared.v2.b64 {{%rd_l0, %rd_l1}}, [%r_st_addr + {}];", col8 * 4),
        format!("ld.shared.v2.b64 {{%rd_l2, %rd_l3}}, [%r_st_addr + {}];", (col8 + 4) * 4),
    ]);
    if spec.residual {
        body.extend([
            format!("ld.shared.v2.b64 {{%rd_lt0, %rd_lt1}}, [%r_st_addr + {}];", 512 + col8 * 4),
            format!("ld.shared.v2.b64 {{%rd_lt2, %rd_lt3}}, [%r_st_addr + {}];", 512 + (col8 + 4) * 4),
        ]);
    }
}

/// Applies per-column visibility masking to `%f_p0..7` and (when `spec.output_only`)
/// single-key zeroing to `%f_dp{reg_off..reg_off+8}`.
fn emit_column_mask_8col(
    body: &mut Vec<String>,
    spec: &Domain<'_>,
    q_base_reg: &str,
    reg_off: u32,
    col8: u32,
) {
    for i in 0..8u32 {
        let col = col8 + i;
        let word = if col < 32 { "%r_vm0" } else { "%r_vm1" };
        body.extend([
            format!("and.b32 %r_vm_t, {word}, {};", 1u32 << (col & 31)),
            "setp.ne.u32 %p_mask, %r_vm_t, 0;".into(),
            format!("selp.f32 %f_p{i}, %f_p{i}, 0f00000000, %p_mask;"),
        ]);
        if spec.output_only {
            let c = reg_off + i;
            match spec.mask {
                TileMask::Full => body.push(format!("@%p_any_sg mov.f32 %f_dp{c}, 0f00000000;")),
                TileMask::LowerTriangle => {
                    let pred = if col == 0 { "%p_any_sg" } else { "%p_kv_le1" };
                    body.push(format!("@{pred} mov.f32 %f_dp{c}, 0f00000000;"));
                }
                TileMask::LowerBand { width: 1 } => {
                    body.push(format!("mov.f32 %f_dp{c}, 0f00000000;"));
                }
                TileMask::LowerBand { .. } => body.extend([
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
}

/// Evaluates 8 contiguous query columns (`col8..col8+8`) of keys-first `P` and `dS` from SMEM-staged
/// negated `LSE`/`D`/`lse_tail` at `[%r_st_addr]` (`Tcgen05KeysFirst` & `Tcgen05PairedKeys64`).
/// Non-softcap paths execute native Blackwell dual-FP32 (`fma.rn.f32x2`/`add.rn.f32x2`/`mul.rn.f32x2`)
/// using preloaded `%rd_l0..3` / `%rd_lt0..3` from [`emit_column_stats_preload`].
fn emit_column_8col_alu(
    body: &mut Vec<String>,
    spec: &Domain<'_>,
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
        if spec.residual {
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
            if spec.output_only {
                for p in 0..4u32 {
                    let c = reg_off + p * 2;
                    body.push(format!("mov.b64 {{%f_dp{c}, %f_dp{}}}, %rd_v{p};", c + 1));
                }
            }
            emit_column_mask_8col(body, spec, q_base_reg, reg_off, col8);
            if spec.output_only {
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
    if spec.residual {
        body.extend([
            format!("ld.shared.v4.f32 {{%f_lt0, %f_lt1, %f_lt2, %f_lt3}}, [%r_st_addr + {}];", 512 + col8 * 4),
            format!("ld.shared.v4.f32 {{%f_lt4, %f_lt5, %f_lt6, %f_lt7}}, [%r_st_addr + {}];", 512 + (col8 + 4) * 4),
        ]);
    }
    for i in 0..8u32 {
        let c = reg_off + i;
        body.push(format!("mul.rn.f32 %f_s{c}, %f_s{c}, %f_scale;"));
        emit_softcap_z(body, spec, &format!("%f_s{c}"), "%f_sc_z");
        emit_softcap_from_z_f32(
            body, "%f_sc_z", &format!("%f_s{c}"), "%f_cap", Some(&format!("%f_dcap{i}")), spec.exact_softcap,
        );
        body.push(format!("add.f32 %f_p{i}, %f_s{c}, %f_l{i};"));
        if spec.residual {
            body.push(format!("add.f32 %f_p{i}, %f_p{i}, %f_lt{i};"));
        }
        body.push(format!("{ex2} %f_p{i}, %f_p{i};"));
        body.push(format!("add.f32 %f_dp{c}, %f_dp{c}, %f_d{i};"));
    }
    if let Some(skip_lbl) = skip_mask_lbl {
        body.push(format!("@%p_vm bra {skip_lbl};"));
        emit_column_mask_8col(body, spec, q_base_reg, reg_off, col8);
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

fn emit_whole_tile_pred(body: &mut Vec<String>, spec: &Domain<'_>) {
    body.extend([
        "add.u32 %r_step_a, %r_kv_wg_base, 63;".into(),
        "setp.lt.u32 %p_whole, %r_step_a, %r_seq_kv;".into(),
        format!("add.u32 %r_step_b, %r_q, {};", spec.tile_rows - 1),
        "setp.lt.u32 %p_m2, %r_step_b, %r_seq_q;".into(),
        "and.pred %p_whole, %p_whole, %p_m2;".into(),
    ]);
    match spec.mask {
        TileMask::Full => {}
        TileMask::LowerTriangle => body.extend([
            "setp.le.u32 %p_m2, %r_step_a, %r_q;".into(),
            "and.pred %p_whole, %p_whole, %p_m2;".into(),
        ]),
        TileMask::LowerBand { width: window_size } => body.extend([
            "setp.le.u32 %p_m2, %r_step_a, %r_q;".into(),
            "and.pred %p_whole, %p_whole, %p_m2;".into(),
            format!("add.u32 %r_step_a, %r_kv_wg_base, {window_size};"),
            "setp.lt.u32 %p_m2, %r_step_b, %r_step_a;".into(),
            "and.pred %p_whole, %p_whole, %p_m2;".into(),
        ]),
    }
}

type StatAddress = Option<(u32, Option<RingBinding>)>;
type PairedStores = (u32, u32, Option<u32>);
type DeferredWait = (u32, Scope, u8);

pub(super) fn emit_softmax_gradient(
    body: &mut Vec<String>,
    spec: &Domain<'_>,
    (kind, op_idx, src_v, dst_v): (ReduceKind, usize, &TensorView, &TensorView),
    (p_view_info, keep_f32_p_in_src): (Option<(BufferId, ScalarDType)>, bool),
    (s_slice, aux_slice, dst_slice): (Option<&TmemSlice>, Option<&TmemSlice>, Option<&TmemSlice>),
    (lse_ring, lse_tail_ring, d_ring): (
        StatAddress,
        StatAddress,
        StatAddress,
    ),
    (pair_smem_dsts, deferred_p_empty_wait, sparse_bits, aux_off): (
        Option<PairedStores>, Option<DeferredWait>, bool, u32,
    ),
) -> Result<(), ScheduleLowerError> {
    let emit_stats_addr =
        |body: &mut Vec<String>, dst_reg: &str, info: StatAddress, add_off: Option<&str>| {
            let (static_off, rb) = info.unwrap_or((0, None));
            emit_ring_or_static_smem_addr(body, dst_reg, static_off, rb);
            if let Some(off_reg) = add_off {
                body.push(format!("add.u32 {dst_reg}, {dst_reg}, {off_reg};"));
            }
        };
    let emit_stats_wg_addr = |body: &mut Vec<String>, dst_reg: &str, info: StatAddress| {
        emit_stats_addr(body, dst_reg, info, None);
        body.extend(["selp.u32 %r_step_a, 256, 0, %p_is_wg1;".into(), format!("add.u32 {dst_reg}, {dst_reg}, %r_step_a;")]);
    };
    let ex2 = if spec.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };
    let r_p32: Vec<String> = (0..32u32).map(|i| format!("%r_p{i}")).collect();
    let r_p32_ref: Vec<&str> = r_p32.iter().map(String::as_str).collect();
    let req_sl = |sl: Option<&TmemSlice>, msg: &str| sl.map(|s| s.start).ok_or_else(|| ScheduleLowerError::Emit(msg.into()));
    match kind {
        ReduceKind::SoftmaxPullback { probability: ProbabilityInput::Recompute { save: None, .. }, .. } => {
            let (s_col, dp_col, ds_col) = (
                req_sl(s_slice, "pullback requires TMEM src slice")?,
                req_sl(aux_slice, "pullback requires TMEM dp_view slice")?,
                req_sl(dst_slice, "pullback requires TMEM dst slice")?,
            );
            let aux = IndexSlots::at(aux_off);
            let fast_vis = spec.fast_mask;
            let dq_unmasked = fast_vis && !spec.sparse_mask;
            emit_tmem_row_at(body, "%r_tmem_s_row", s_col, false);
            emit_tmem_row_at(body, "%r_tmem_dp_row", dp_col, false);
            spec.coordinates.row_mask(body, aux.slots_off, op_idx);
            if dq_unmasked {
                emit_warp_all_visible(body);
            }
            for half in 0..2u32 {
                let col_base = half * 32;
                emit_tmem_ld_issue_at(body, "%r_tmem_s_row", col_base, 32, ("%f_s", 0));
                emit_tmem_ld_issue_at(body, "%r_tmem_dp_row", col_base, 32, ("%f_dp", 0));
                cute::emit_tcgen05_wait_ld(body);
                for g8 in 0..4u32 {
                    let (r0, c8) = (g8 * 8, col_base + g8 * 8);
                    emit_f32x2_scale_ex2_8(body, "%f_s", r0, Some("%rd_dq_sc2"), ["%rd_dq_nlse2"; 4], spec.residual.then_some(["%rd_dq_nlt2"; 4]), ex2);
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
                        let (col, s) = (c8 + i, format!("%f_s{}", r0 + i));
                        if !fast_vis {
                            body.push(format!("add.u32 %r_kv_tok, %r_kv_base, {col};"));
                        }
                        let stands = spec.coordinates.column_predicate(body, col, &s);
                        body.push(format!("selp.f32 {s}, {s}, 0f00000000, {stands};"));
                    }
                    if dq_unmasked {
                        body.push(format!("L_TDQ_NM_{op_idx}_{half}_{g8}:"));
                    }
                    for p in 0..4u32 {
                        let (c0, c1) = (r0 + p * 2, r0 + p * 2 + 1);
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
            emit_tmem_st_p32(body, s_col, ds_col, "%r_tmem_s_row", false, &r_p32_ref);
        }
        ReduceKind::Normalize { .. } if s_slice.is_none() => {
            let (block_q, s_groups) = (spec.tile_rows, spec.tile_rows / 8);
            let (s_bank, p_bank) = (format!("%f_rv{}_", src_v.id), format!("%r_rv{}_", dst_v.id));
            emit_stats_addr(body, "%r_lse_addr", lse_ring, Some("%r_q_col_off"));
            if spec.residual {
                emit_stats_addr(body, "%r_lt_addr", lse_tail_ring, Some("%r_q_col_off"));
            }
            let emit_body = |body: &mut Vec<String>, masked: bool| {
                for g in 0..s_groups {
                    let (r0, off) = (g * 4, g * 32);
                    body.push(format!("ld.shared.v2.f32 {{%f_l0, %f_l1}}, [%r_lse_addr + {off}];"));
                    if spec.residual {
                        body.push(format!("ld.shared.v2.f32 {{%f_lt0, %f_lt1}}, [%r_lt_addr + {off}];"));
                    }
                    for (i, lse_r, lt_r, k_reg, col_d) in [
                        (r0, "%f_l0", "%f_lt0", "%r_kv_tok0", 0u32),
                        (r0 + 1, "%f_l1", "%f_lt1", "%r_kv_tok0", 1),
                        (r0 + 2, "%f_l0", "%f_lt0", "%r_kv_tok1", 0),
                        (r0 + 3, "%f_l1", "%f_lt1", "%r_kv_tok1", 1),
                    ] {
                        body.push(format!("fma.rn.f32 {s_bank}{i}, {s_bank}{i}, %f_scale, {lse_r};"));
                        if spec.residual {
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
                            match spec.mask {
                                TileMask::Full => {}
                                TileMask::LowerTriangle => body.extend([
                                    format!("setp.le.u32 %p_m2, {k_reg}, %r_q_tok;"),
                                    "and.pred %p_mask, %p_mask, %p_m2;".into(),
                                ]),
                                TileMask::LowerBand { width: window_size } => body.extend([
                                    format!("setp.le.u32 %p_m2, {k_reg}, %r_q_tok;"),
                                    "and.pred %p_mask, %p_mask, %p_m2;".into(),
                                    format!("sub.u32 %r_step_a, %r_q_tok, {k_reg};"),
                                    format!("setp.lt.u32 %p_m2, %r_step_a, {window_size};"),
                                    "and.pred %p_mask, %p_mask, %p_m2;".into(),
                                ]),
                            }
                            body.push(format!("selp.f32 {s_bank}{i}, {s_bank}{i}, 0f00000000, %p_mask;"));
                        }
                    }
                }
            };
            let (l_mask, l_pack) = (format!("L_HP1_MASK_{op_idx}"), format!("L_HP1_PACK_{op_idx}"));
            emit_whole_tile_pred(body, spec);
            body.push(format!("@!%p_whole bra {l_mask};"));
            emit_body(body, false);
            body.extend([format!("bra {l_pack};"), format!("{l_mask}:")]);
            emit_body(body, true);
            body.push(format!("{l_pack}:"));
            emit_pack_bf16_quads(body, block_q, &s_bank, &p_bank);
            if keep_f32_p_in_src {
                for i in 0..(s_groups * 4) {
                    body.push(format!("mul.f32 {s_bank}{i}, {s_bank}{i}, %f_scale_ln;"));
                }
            }
        }
        ReduceKind::SoftmaxPullback { probability: ProbabilityInput::Saved(_), .. } if s_slice.is_none() => {
            let (block_q, s_groups) = (spec.tile_rows, spec.tile_rows / 8);
            let (dp_bank, dst_bank) = (format!("%f_rv{}_", src_v.id), format!("%r_rv{}_", dst_v.id));
            let (p_vid, p_dt) = p_view_info.ok_or_else(|| ScheduleLowerError::Emit("register pullback requires p_view".into()))?;
            let unpack_p = p_dt != ScalarDType::F32;
            let p_bank = format!("%{}_rv{p_vid}_", if unpack_p { "r" } else { "f" });
            emit_stats_addr(body, "%r_d_addr", d_ring, Some("%r_q_col_off"));
            if spec.output_only && !unpack_p {
                emit_whole_tile_pred(body, spec);
            }
            for g in 0..s_groups {
                let r0 = g * 4;
                body.push(format!("ld.shared.v2.f32 {{%f_l0, %f_l1}}, [%r_d_addr + {}];", g * 32));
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
                    for (i, d_r, p_reg, col_d) in [(i0, "%f_l0", "%f_lt0", 0u32), (i1, "%f_l1", "%f_lt1", 1u32)] {
                        body.push(format!("add.f32 {dp_bank}{i}, {dp_bank}{i}, {d_r};"));
                        if spec.output_only {
                            let skip = format!("L_HP2_SG_{op_idx}_{g}_{i}");
                            body.push(format!("@%p_whole bra {skip};"));
                            match spec.mask {
                                TileMask::Full => body.push(format!("@%p_kv_le1 mov.f32 {dp_bank}{i}, 0f00000000;")),
                                TileMask::LowerBand { width: 1 } => body.push(format!("mov.f32 {dp_bank}{i}, 0f00000000;")),
                                TileMask::LowerTriangle | TileMask::LowerBand { .. } => {
                                    body.extend([
                                        "shl.b32 %r_step_a, %r_col_lane, 1;".into(),
                                        format!("add.u32 %r_q_tok, %r_q, {};", g * 8 + col_d),
                                        "add.u32 %r_q_tok, %r_q_tok, %r_step_a;".into(),
                                        "setp.eq.u32 %p_m2, %r_q_tok, 0;".into(),
                                        "or.pred %p_m2, %p_m2, %p_kv_le1;".into(),
                                    ]);
                                    if matches!(spec.mask, TileMask::LowerBand { .. }) {
                                        body.extend([
                                            "setp.ge.u32 %p_mask, %r_q_tok, %r_sg_cut;".into(),
                                            "or.pred %p_m2, %p_m2, %p_mask;".into(),
                                        ]);
                                    }
                                    body.push(format!("@%p_m2 mov.f32 {dp_bank}{i}, 0f00000000;"));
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
            emit_pack_bf16_quads(body, block_q, &dp_bank, &dst_bank);
        }
        ReduceKind::Normalize { .. } => {
            let (s_col, dst_col) = (
                req_sl(s_slice, "normalization requires TMEM src slice")?,
                req_sl(dst_slice, "normalization requires TMEM dst slice")?,
            );
            body.push("add.u32 %r_q_tok, %r_q, %r_wg_q_off;".into());
            emit_tmem_row_at(body, "%r_tmem_s_row", s_col, true);
            emit_column_64col_vis_mask(body, spec, "%r_q_tok", "%r_q_tok", false);
            emit_stats_wg_addr(body, "%r_lse_addr", lse_ring);
            if spec.residual {
                emit_stats_wg_addr(body, "%r_lt_addr", lse_tail_ring);
            }
            emit_tmem_ld_issue_at(body, "%r_tmem_s_row", 0, 32, ("%f_p", 0));
            for half in 0..2u32 {
                let col_base = half * 32;
                cute::emit_tcgen05_wait_ld(body);
                if half == 0 {
                    emit_tmem_ld_issue_at(body, "%r_tmem_s_row", 32, 32, ("%f_p", 32));
                }
                for g8 in 0..4u32 {
                    let c8 = col_base + g8 * 8;
                    emit_load_stats_v2_b64(body, "%rd_l", "%r_lse_addr", c8);
                    if spec.residual {
                        emit_load_stats_v2_b64(body, "%rd_lt", "%r_lt_addr", c8);
                    }
                    emit_f32x2_scale_ex2_8(body, "%f_p", c8, Some("%rd_scale2"), ["%rd_l0", "%rd_l1", "%rd_l2", "%rd_l3"], spec.residual.then_some(["%rd_lt0", "%rd_lt1", "%rd_lt2", "%rd_lt3"]), ex2);
                    let skip_lbl = format!("L_128_PM_{op_idx}_{half}_{g8}");
                    body.push(format!("@%p_vm bra {skip_lbl};"));
                    for i in 0..8u32 {
                        let col = c8 + i;
                        body.extend([
                            format!("and.b32 %r_vm_t, {}, {};", if col < 32 { "%r_vm0" } else { "%r_vm1" }, 1u32 << (col & 31)),
                            "setp.ne.u32 %p_mask, %r_vm_t, 0;".into(),
                            format!("selp.f32 %f_p{col}, %f_p{col}, 0f00000000, %p_mask;"),
                        ]);
                    }
                    body.push(format!("{skip_lbl}:"));
                    for p in 0..4u32 {
                        let c = c8 + p * 2;
                        body.push(format!("cvt.rn.bf16x2.f32 %r_p{}, %f_p{}, %f_p{c};", half * 16 + g8 * 4 + p, c + 1));
                    }
                }
            }
            emit_tmem_st_p32(body, s_col, dst_col, "%r_tmem_s_row", true, &r_p32_ref);
        }
        ReduceKind::SoftmaxPullback { probability: ProbabilityInput::Saved(_), .. } => {
            let (dp_col, dst_col) = (
                req_sl(s_slice, "pullback requires TMEM dp slice")?,
                req_sl(dst_slice, "pullback requires TMEM dst slice")?,
            );
            emit_tmem_row_at(body, "%r_tmem_dp_row", dp_col, true);
            emit_stats_wg_addr(body, "%r_d_addr", d_ring);
            emit_tmem_ld_issue_at(body, "%r_tmem_dp_row", 0, 32, ("%f_s", 0));
            for half in 0..2u32 {
                let col_base = half * 32;
                cute::emit_tcgen05_wait_ld(body);
                if half == 0 {
                    emit_tmem_ld_issue_at(body, "%r_tmem_dp_row", 32, 32, ("%f_s", 32));
                }
                for g8 in 0..4u32 {
                    let c8 = col_base + g8 * 8;
                    emit_load_stats_v2_b64(body, "%rd_l", "%r_d_addr", c8);
                    for p in 0..4u32 {
                        let c = c8 + p * 2;
                        body.extend([
                            format!("mov.b64 %rd_v{p}, {{%f_s{c}, %f_s{}}};", c + 1),
                            format!("add.rn.f32x2 %rd_v{p}, %rd_v{p}, %rd_l{p};"),
                        ]);
                    }
                    if spec.output_only {
                        let skip_lbl = format!("L_128_SG_{op_idx}_{half}_{g8}");
                        body.push(format!("@%p_vm bra {skip_lbl};"));
                        for p in 0..4u32 {
                            let c = c8 + p * 2;
                            body.push(format!("mov.b64 {{%f_s{c}, %f_s{}}}, %rd_v{p};", c + 1));
                        }
                        for i in 0..8u32 {
                            let col = c8 + i;
                            match spec.mask {
                                TileMask::Full => body.push(format!("@%p_any_sg mov.f32 %f_s{col}, 0f00000000;")),
                                TileMask::LowerTriangle => body.push(format!("@{} mov.f32 %f_s{col}, 0f00000000;", if col == 0 { "%p_any_sg" } else { "%p_kv_le1" })),
                                TileMask::LowerBand { width: 1 } => body.push(format!("mov.f32 %f_s{col}, 0f00000000;")),
                                TileMask::LowerBand { .. } => body.extend([
                                    format!("add.u32 %r_vm_t, %r_q_tok, {col};"),
                                    "setp.eq.u32 %p_m2, %r_vm_t, 0;".into(),
                                    "or.pred %p_m2, %p_m2, %p_kv_le1;".into(),
                                    "setp.ge.u32 %p_mask, %r_vm_t, %r_sg_cut;".into(),
                                    "or.pred %p_m2, %p_m2, %p_mask;".into(),
                                    format!("selp.f32 %f_s{col}, 0f00000000, %f_s{col}, %p_m2;"),
                                ]),
                            }
                        }
                        for p in 0..4u32 {
                            let c = c8 + p * 2;
                            body.push(format!("mov.b64 %rd_v{p}, {{%f_s{c}, %f_s{}}};", c + 1));
                        }
                        body.push(format!("{skip_lbl}:"));
                    }
                    for p in 0..4u32 {
                        let c0 = c8 + p * 2;
                        let c1 = c0 + 1;
                        body.extend([
                            format!("mov.b64 %rd_l{p}, {{%f_p{c0}, %f_p{c1}}};"),
                            format!("mul.rn.f32x2 %rd_l{p}, %rd_l{p}, %rd_scale_ln2;"),
                            format!("mul.rn.f32x2 %rd_v{p}, %rd_l{p}, %rd_v{p};"),
                            format!("mov.b64 {{%f_tmp, %f_t}}, %rd_l{p};"),
                            format!("mov.b64 {{%f_s{c0}, %f_s{c1}}}, %rd_v{p};"),
                            "setp.eq.f32 %p_m2, %f_tmp, 0f00000000;".into(),
                            format!("selp.f32 %f_s{c0}, 0f00000000, %f_s{c0}, %p_m2;"),
                            "setp.eq.f32 %p_m2, %f_t, 0f00000000;".into(),
                            format!("selp.f32 %f_s{c1}, 0f00000000, %f_s{c1}, %p_m2;"),
                            format!("cvt.rn.bf16x2.f32 %r_p{}, %f_s{c1}, %f_s{c0};", half * 16 + g8 * 4 + p),
                        ]);
                    }
                }
            }
            emit_tmem_st_p32(body, dp_col, dst_col, "%r_tmem_dp_row", true, &r_p32_ref);
        }
        ReduceKind::SoftmaxPullback {
            probability: ProbabilityInput::Recompute { save: Some(ProbabilityStore { tmem: None, turn, .. }), .. },
            dst_tmem_slice: None, ..
        } => {
            let (s_col, dp_col) = (
                req_sl(s_slice, "Pair pullback requires TMEM s slice")?,
                req_sl(aux_slice, "Pair pullback requires TMEM dp slice")?,
            );
            let (p_off, ds_off, ds_dq_off) = pair_smem_dsts.ok_or_else(|| ScheduleLowerError::Emit("Pair pullback requires SMEM p/ds offsets".into()))?;
            emit_stats_addr(body, "%r_st_addr", lse_ring, None);
            body.extend(["shl.b32 %r_step_a, %r_half, 7;".into(), "add.u32 %r_st_addr, %r_st_addr, %r_step_a;".into()]);
            if turn == FragmentTurn::Alternating {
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
                emit_tmem_row_at(body, "%r_tmem_s_row", s_col, false);
                emit_tmem_row_at(body, "%r_tmem_dp_row", dp_col, false);
                body.extend([format!("add.u32 %r_p_st_base, %r_smem, {p_off};"), format!("add.u32 %r_ds_st_base, %r_smem, {ds_off};")]);
            }
            let q_turn = if turn == FragmentTurn::Fixed(1) {
                body.push("add.u32 %r_q_turn, %r_q, 64;".into());
                "%r_q_turn"
            } else {
                "%r_q"
            };
            if let (Some(_), FragmentTurn::Fixed(turn_mode)) = (ds_dq_off, turn) {
                body.extend([format!("setp.eq.u32 %p_same_cta, %r_rank, {turn_mode};"), "not.pred %p_peer_cta, %p_same_cta;".into()]);
            }
            if !(turn == FragmentTurn::Alternating && sparse_bits) {
                body.push(format!("mad.lo.u32 %r_q_half, %r_half, 32, {q_turn};"));
                emit_column_64col_vis_mask(body, spec, q_turn, "%r_q_half", true);
            }
            emit_paired_chunks(
                body, spec, ex2, &format!("P2J_{op_idx}"),
                |b| {
                    if let Some((pe_bar_off, pe_scope, pe_depth)) = deferred_p_empty_wait {
                        let l_free = format!("L_P2J_PEF_{op_idx}");
                        b.extend([format!("setp.lt.u64 %p_rskip, %rd_lp{pe_depth}, 2;"), format!("@%p_rskip bra {l_free};")]);
                        emit_ring_cursor(b, pe_depth, 0, 2, 0, 1);
                        emit_rslot_bar_wait(b, pe_bar_off, &format!("L_P2J_PEW_{op_idx}"), pe_scope);
                        b.extend(["fence.proxy.async.shared::cta;".into(), format!("{l_free}:")]);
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
        }
        ReduceKind::SoftmaxPullback {
            probability: ProbabilityInput::Recompute { save: Some(ProbabilityStore { tmem: Some(_), .. }), .. },
            dst_tmem_slice: Some(_), ..
        } => {
            let (s_col, dp_col) = (
                req_sl(s_slice, "pullback requires TMEM s slice")?,
                req_sl(aux_slice, "pullback requires TMEM dp slice")?,
            );
            body.push("add.u32 %r_q_tok, %r_q, %r_wg_q_off;".into());
            emit_tmem_row_at(body, "%r_tmem_s_row", s_col, true);
            emit_tmem_row_at(body, "%r_tmem_dp_row", dp_col, true);
            emit_column_64col_vis_mask(body, spec, "%r_q_tok", "%r_q_tok", false);
            emit_stats_wg_addr(body, "%r_lse_addr", lse_ring);
            if spec.residual {
                emit_stats_wg_addr(body, "%r_lt_addr", lse_tail_ring);
            }
            emit_stats_wg_addr(body, "%r_d_addr", d_ring);
            for ch in 0..4u32 {
                let col_base = ch * 16;
                emit_tmem_ld_issue_at(body, "%r_tmem_s_row", col_base, 16, ("%f_s", 0));
                emit_tmem_ld_issue_at(body, "%r_tmem_dp_row", col_base, 16, ("%f_dp", 0));
                cute::emit_tcgen05_wait_ld(body);
                for half in 0..2u32 {
                    let (c8, r0) = (col_base + half * 8, half * 8);
                    emit_load_stats_v4_f32(body, "%f_l", "%r_lse_addr", c8);
                    emit_load_stats_v4_f32(body, "%f_d", "%r_d_addr", c8);
                    if spec.residual {
                        emit_load_stats_v4_f32(body, "%f_lt", "%r_lt_addr", c8);
                    }
                    for i in 0..8u32 {
                        let c = r0 + i;
                        body.push(format!("mul.rn.f32 %f_s{c}, %f_s{c}, %f_scale;"));
                        emit_softcap_z(body, spec, &format!("%f_s{c}"), "%f_sc_z");
                        emit_softcap_from_z_f32(body, "%f_sc_z", &format!("%f_s{c}"), "%f_cap", Some(&format!("%f_dcap{i}")), spec.exact_softcap);
                        body.push(format!("add.f32 %f_p{i}, %f_s{c}, %f_l{i};"));
                        if spec.residual {
                            body.push(format!("add.f32 %f_p{i}, %f_p{i}, %f_lt{i};"));
                        }
                        body.extend([format!("{ex2} %f_p{i}, %f_p{i};"), format!("add.f32 %f_dp{c}, %f_dp{c}, %f_d{i};")]);
                    }
                    let skip_lbl = format!("L_128_SCNM_{op_idx}_{ch}_{half}");
                    body.push(format!("@%p_vm bra {skip_lbl};"));
                    emit_column_mask_8col(body, spec, "%r_q_tok", r0, c8);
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
                        body.extend([
                            format!("cvt.rn.bf16x2.f32 %r_p{}, %f_p{}, %f_p{};", half * 4 + p, p * 2 + 1, p * 2),
                            format!("cvt.rn.bf16x2.f32 %r_p{}, %f_s{}, %f_s{};", 8 + half * 4 + p, r0 + p * 2 + 1, r0 + p * 2),
                        ]);
                    }
                }
                emit_tmem_st_at(body, "%r_tmem_s_row", ch * 8, 8, "%r_p");
                body.push(format!("add.u32 %r_tmem_col, %r_tmem_dp_row, {};", ch * 8));
                cute::emit_tcgen05_st(body, cute::Tcgen05LdShape::S32x32b, "%r_tmem_col", &r_p32_ref[8..16]);
            }
            cute::emit_tcgen05_wait_st(body);
        }
        _ => return Err(ScheduleLowerError::UnsupportedFeature(format!("op {op_idx}: unexpected fragment reduce kind {kind:?}"))),
    }
    Ok(())
}
