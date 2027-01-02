//! Masked softmax reconstruction and pullback over register and tensor-memory fragments.

use crate::codegen::inst::{PtxStmt as Line, PtxInst as Typed, ScalarOp as Alu, self as ins, register as reg, immediate as imm, EmitPtx as _};
use crate::codegen::ir::PtxType as PtxTy;
use super::fragment::{
    Projected, Site,
    emit_ring_or_static_smem_addr, emit_softcap_from_z_f32,
    emit_tmem_ld_issue_at, emit_tmem_row_at, emit_warp_all_visible,
};
use super::tma_ring::RingBinding;
use super::{ScheduleLowerError, TmemSlice};
use crate::codegen::cute;
use rime_schedule::ir::{BufferId, ScalarDType, TensorView};
use rime_schedule::tile_graph::{FragmentTurn, ProbabilityInput, ProbabilityStore, ReduceKind, TileMask};

fn emit_softcap_z(body: &mut Vec<String>, spec: &Projected<'_>, sr: &str, z: &str) {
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

pub(super) fn emit_pack_bf16_quads(body: &mut Vec<String>, block_q: u32, src_bank: &str, dst_bank: &str) {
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
    spec: &Projected<'_>,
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
                body.emit(Line::scalar(Alu::CvtBf16x2F32, &format!("%r_p{p}"), [reg(&format!("%f_p{}", p * 2 + 1)), reg(&format!("%f_p{}", p * 2))]));
                body.emit(Line::scalar(Alu::CvtBf16x2F32, &format!("%r_ds{p}"), [reg(&format!("%f_s{}", reg_off + p * 2 + 1)), reg(&format!("%f_s{}", reg_off + p * 2))]));
            }
            if ch == 0 && half == 0 {
                on_before_first_store(body);
            }
            let swz_reg = if col8 == 0 {
                "%r_row_swz"
            } else {
                body.emit(Line::scalar(Alu::XorB32, "%r_swz", [reg("%r_row_swz"), imm((col8 * 2) as u64)]));
                "%r_swz"
            };
            on_store(body, swz_reg);
        }
    }
}

fn emit_column_mask(body: &mut Vec<String>, spec: &Projected<'_>, base: &str, width: u32) {
    let low = if spec.mask == TileMask::Full { "mov" } else { "max" };
    let key = if spec.mask == TileMask::Full { "" } else { ", %r_kv_tok" };
    body.extend([
        format!("{low}.u32 %r_vm_lo, {base}{key};"),
        format!("add.u32 %r_vm_hi, {base}, {width};"),
        "min.u32 %r_vm_hi, %r_vm_hi, %r_seq_q;".into(),
    ]);
    if let TileMask::LowerBand { width } = spec.mask {
        body.push(format!("add.u32 %r_vm_t, %r_kv_tok, {width};"));
        body.emit(Line::scalar(Alu::MinU32, "%r_vm_hi", [reg("%r_vm_hi"), reg("%r_vm_t")]));
    }
    body.extend([
        "setp.lt.u32 %p_vm, %r_vm_lo, %r_vm_hi;".into(),
        "and.pred %p_vm, %p_vm, %p_in_kv;".into(),
        "sub.u32 %r_vm_t, %r_vm_hi, %r_vm_lo;".into(),
        format!("sub.u32 %r_vm_lo, %r_vm_lo, {base};"),
        format!("sub.u32 %r_vm_hi, {width}, %r_vm_t;"),
    ]);
    let (mask, ones) = if width == 32 { ("%r_vm0", "0xFFFFFFFF") } else { ("%rd_vm", "0xFFFFFFFFFFFFFFFF") };
    body.extend([
        format!("shr.u{width} {mask}, {ones}, %r_vm_hi;"),
        format!("shl.b{width} {mask}, {mask}, %r_vm_lo;"),
        format!("selp.b{width} {mask}, {mask}, 0, %p_vm;"),
    ]);
    if width == 32 {
        body.emit_all([
            Line::scalar(Alu::SetpEqU32, "%p_vm", [reg("%r_vm0"), ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF))]),
            Line::instruction(Typed::VoteBallot { dst: "%r_vm_t".into(), pred: "%p_vm".into(), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }),
            Line::scalar(Alu::SetpEqU32, "%p_vm", [reg("%r_vm_t"), ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF))]),
        ]);
    } else {
        body.emit(Line::instruction(Typed::Unpack { wide: true, dst: vec!["%r_vm0".into(), "%r_vm1".into()], src: "%rd_vm".into() }));
        emit_warp_all_visible(body);
    }
    if spec.output_only {
        body.emit(Line::scalar(Alu::SetpLeU32, "%p_kv_le1", [reg("%r_seq_kv"), imm(1)]));
        match spec.mask {
            TileMask::Full => body.emit_all([
                Line::scalar(Alu::MovPred, "%p_any_sg", [reg("%p_kv_le1")]),
                Line::scalar(Alu::NotPred, "%p_m2", [reg("%p_any_sg")]),
                Line::scalar(Alu::AndPred, "%p_vm", [reg("%p_vm"), reg("%p_m2")]),
            ]),
            TileMask::LowerTriangle => body.extend([
                format!("setp.eq.u32 %p_any_sg, {base}, 0;"),
                "or.pred %p_any_sg, %p_any_sg, %p_kv_le1;".into(),
                "not.pred %p_m2, %p_any_sg;".into(),
                "and.pred %p_vm, %p_vm, %p_m2;".into(),
            ]),
            TileMask::LowerBand { width: 1 } => {
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_vm", [reg("%r_tid"), imm(0)]));
            }
            TileMask::LowerBand { .. } => body.extend([
                format!("setp.eq.u32 %p_any_sg, {base}, 0;"),
                "or.pred %p_any_sg, %p_any_sg, %p_kv_le1;".into(),
                format!("add.u32 %r_vm_t, {base}, {};", width - 1),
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
fn emit_column_stats_preload(body: &mut Vec<String>, spec: &Projected<'_>, col8: u32) {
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

/// The softmax Jacobian vanishes on a singleton visible interval.
fn zero_singleton_gradient(body: &mut Vec<String>, mask: TileMask, base: &str, col: u32, grad: &str) {
    match mask {
        TileMask::Full => body.emit(Line::guarded("%p_any_sg", false, Typed::Scalar { op: Alu::MovF32, dst: grad.into(), srcs: vec![ins::Operand::Imm(ins::Imm::F32(0x00000000))] })),
        TileMask::LowerTriangle => {
            let pred = if col == 0 { "%p_any_sg" } else { "%p_kv_le1" };
            body.emit(Line::guarded(&pred, false, Typed::Scalar { op: Alu::MovF32, dst: grad.into(), srcs: vec![ins::Operand::Imm(ins::Imm::F32(0x00000000))] }));
        }
        TileMask::LowerBand { width: 1 } => body.emit(Line::scalar(Alu::MovF32, grad, [ins::Operand::Imm(ins::Imm::F32(0x00000000))])),
        TileMask::LowerBand { .. } => body.extend([
            format!("add.u32 %r_vm_t, {base}, {col};"),
            "setp.eq.u32 %p_m2, %r_vm_t, 0;".into(),
            "or.pred %p_m2, %p_m2, %p_kv_le1;".into(),
            "setp.ge.u32 %p_mask, %r_vm_t, %r_sg_cut;".into(),
            "or.pred %p_m2, %p_m2, %p_mask;".into(),
            format!("selp.f32 {grad}, 0f00000000, {grad}, %p_m2;"),
        ]),
    }
}

fn emit_masked_gradient_pair(body: &mut Vec<String>, p: u32, c0: u32) {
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

/// Apply visibility and singleton-gradient masking to an eight-column panel.
fn emit_column_mask_8col(
    body: &mut Vec<String>,
    spec: &Projected<'_>,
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
            zero_singleton_gradient(body, spec.mask, q_base_reg, col, &format!("%f_dp{}", reg_off + i));
        }
    }
}

/// Reconstruct eight probabilities and their gradients from interleaved row statistics.
/// When no scalar softcap derivative is needed, pack each pair into one f32x2 operation.
fn emit_column_8col_alu(
    body: &mut Vec<String>,
    spec: &Projected<'_>,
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
            body.emit(Line::scalar(Alu::FmaF32x2, &format!("%rd_v{p}"), [reg(&format!("%rd_v{p}")), reg("%rd_scale2"), reg(&format!("%rd_l{p}"))]));
        }
        // `%rd_l0..3` are dead; issue negated `D` loads early to hide SMEM latency behind `lse_tail` + `ex2`.
        body.extend([
            format!("ld.shared.v2.b64 {{%rd_l0, %rd_l1}}, [%r_st_addr + {}];", 256 + col8 * 4),
            format!("ld.shared.v2.b64 {{%rd_l2, %rd_l3}}, [%r_st_addr + {}];", 256 + (col8 + 4) * 4),
        ]);
        if spec.residual {
            for p in 0..4u32 {
                body.emit(Line::scalar(Alu::AddF32x2, &format!("%rd_v{p}"), [reg(&format!("%rd_v{p}")), reg(&format!("%rd_lt{p}"))]));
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
            body.emit(Line::scalar(Alu::AddF32x2, &format!("%rd_v{p}"), [reg(&format!("%rd_v{p}")), reg(&format!("%rd_l{p}"))]));
        }
        if let Some(skip_lbl) = skip_mask_lbl {
            body.emit(Line::guarded("%p_vm", false, Typed::Bra { target: skip_lbl.to_string() }));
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
            body.emit(Line::Label(skip_lbl.to_string()));
        }
        for p in 0..4u32 {
            body.push(format!("mov.b64 %rd_l{p}, {{%f_p{}, %f_p{}}};", p * 2, p * 2 + 1));
        }
        for p in 0..4u32 {
            body.emit(Line::scalar(Alu::MulRnF32x2, &format!("%rd_l{p}"), [reg(&format!("%rd_l{p}")), reg("%rd_scale_ln2")]));
        }
        for p in 0..4u32 {
            body.emit(Line::scalar(Alu::MulRnF32x2, &format!("%rd_v{p}"), [reg(&format!("%rd_l{p}")), reg(&format!("%rd_v{p}"))]));
        }
        for p in 0..4u32 {
            emit_masked_gradient_pair(body, p, reg_off + p * 2);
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
        body.emit(Line::scalar(Alu::MulRnF32, &format!("%f_s{c}"), [reg(&format!("%f_s{c}")), reg("%f_scale")]));
        emit_softcap_z(body, spec, &format!("%f_s{c}"), "%f_sc_z");
        emit_softcap_from_z_f32(
            body, "%f_sc_z", &format!("%f_s{c}"), "%f_cap", Some(&format!("%f_dcap{i}")), spec.exact_softcap,
        );
        body.emit(Line::scalar(Alu::AddF32, &format!("%f_p{i}"), [reg(&format!("%f_s{c}")), reg(&format!("%f_l{i}"))]));
        if spec.residual {
            body.emit(Line::scalar(Alu::AddF32, &format!("%f_p{i}"), [reg(&format!("%f_p{i}")), reg(&format!("%f_lt{i}"))]));
        }
        body.push(format!("{ex2} %f_p{i}, %f_p{i};"));
        body.emit(Line::scalar(Alu::AddF32, &format!("%f_dp{c}"), [reg(&format!("%f_dp{c}")), reg(&format!("%f_d{i}"))]));
    }
    if let Some(skip_lbl) = skip_mask_lbl {
        body.emit(Line::guarded("%p_vm", false, Typed::Bra { target: skip_lbl.to_string() }));
        emit_column_mask_8col(body, spec, q_base_reg, reg_off, col8);
        body.emit(Line::Label(skip_lbl.to_string()));
    }
    for i in 0..8u32 {
        let c = reg_off + i;
        body.emit_all([
            Line::scalar(Alu::MulF32, "%f_tmp", [reg(&format!("%f_p{i}")), reg(&format!("%f_dcap{i}"))]),
            Line::scalar(Alu::MulF32, "%f_tmp", [reg("%f_tmp"), reg("%f_scale_ln")]),
            Line::scalar(Alu::SetpEqF32, "%p_m2", [reg("%f_tmp"), ins::Operand::Imm(ins::Imm::F32(0x00000000))]),
            Line::scalar(Alu::MulF32, &format!("%f_s{c}"), [reg("%f_tmp"), reg(&format!("%f_dp{c}"))]),
            Line::scalar(Alu::SelpF32, &format!("%f_s{c}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000)), reg(&format!("%f_s{c}")), reg("%p_m2")]),
        ]);
    }
}

fn emit_whole_tile_pred(body: &mut Vec<String>, spec: &Projected<'_>) {
    body.emit_all([
        Line::scalar(Alu::AddU32, "%r_step_a", [reg("%r_kv_wg_base"), imm(63)]),
        Line::scalar(Alu::SetpLtU32, "%p_whole", [reg("%r_step_a"), reg("%r_seq_kv")]),
        Line::scalar(Alu::AddU32, "%r_step_b", [reg("%r_q"), imm((spec.tile_rows - 1) as u64)]),
        Line::scalar(Alu::SetpLtU32, "%p_m2", [reg("%r_step_b"), reg("%r_seq_q")]),
        Line::scalar(Alu::AndPred, "%p_whole", [reg("%p_whole"), reg("%p_m2")]),
    ]);
    match spec.mask {
        TileMask::Full => {}
        TileMask::LowerTriangle => body.emit_all([
            Line::scalar(Alu::SetpLeU32, "%p_m2", [reg("%r_step_a"), reg("%r_q")]),
            Line::scalar(Alu::AndPred, "%p_whole", [reg("%p_whole"), reg("%p_m2")]),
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

/// Two workgroups each pack 64 values into 32 words. The second
/// group's logical words need not immediately follow the first.
fn emit_packed_store(
    body: &mut Vec<String>, slice: &TmemSlice, (src, row): (u32, &str), start: u32, values: &[&str],
) {
    let lo = slice.physical_col(start);
    let hi = slice.physical_col(start + 32);
    let last = values.len() as u32 - 1;
    if slice.physical_col(start + last) != lo + last || slice.physical_col(start + 32 + last) != hi + last {
        let (a, b) = values.split_at(values.len() / 2);
        emit_packed_store(body, slice, (src, row), start, a);
        emit_packed_store(body, slice, (src, row), start + a.len() as u32, b);
        return;
    }
    let dst = if lo == src + start && hi == lo + 64 {
        if start == 0 {
            row
        } else {
            body.push(format!("add.u32 %r_tmem_col, {row}, {start};"));
            "%r_tmem_col"
        }
    } else {
        body.extend([
            format!("selp.u32 %r_tmem_col, {hi}, {lo}, %p_is_wg1;"),
            "add.u32 %r_tmem_col, %r_tmem_col, %r_tmem_row;".into(),
            "add.u32 %r_tmem_col, %r_tmem_col, %r_tmem;".into(),
        ]);
        "%r_tmem_col"
    };
    cute::emit_tcgen05_st(body, cute::Tcgen05LdShape::S32x32b, dst, values);
}

type StatAddress = Option<(u32, Option<RingBinding>)>;
type PairedStores = (u32, u32, Option<u32>);

pub(super) fn emit_softmax_gradient(
    body: &mut Vec<String>,
    spec: &Projected<'_>,
    (kind, op_idx, src_v, dst_v): (ReduceKind, usize, &TensorView, &TensorView),
    (p_view_info, reg_width): (Option<(BufferId, ScalarDType)>, Option<u32>),
    [s_slice, aux_slice, dst_slice, saved_slice]: [Option<&TmemSlice>; 4],
    (lse_ring, lse_tail_ring, d_ring): (
        StatAddress,
        StatAddress,
        StatAddress,
    ),
    (pair_smem_dsts, mut publish_waits, sparse_bits, _aux_off): (
        Option<PairedStores>, Vec<String>, bool, u32,
    ),
) -> Result<(), ScheduleLowerError> {
    let emit_stats_addr =
        |body: &mut Vec<String>, dst_reg: &str, info: StatAddress, add_off: Option<&str>| {
            let (static_off, rb) = info.unwrap_or((0, None));
            emit_ring_or_static_smem_addr(body, dst_reg, static_off, rb);
            if let Some(off_reg) = add_off {
                body.emit(Line::scalar(Alu::AddU32, dst_reg, [reg(dst_reg), reg(&off_reg)]));
            }
        };
    let emit_stats_wg_addr = |body: &mut Vec<String>, dst_reg: &str, info: StatAddress| {
        emit_stats_addr(body, dst_reg, info, None);
        body.emit_all([
            Line::scalar(Alu::SelpU32, "%r_step_a", [imm(256), imm(0), reg("%p_is_wg1")]),
            Line::scalar(Alu::AddU32, dst_reg, [reg(dst_reg), reg("%r_step_a")]),
        ]);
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
            let fast_vis = spec.fast_mask;
            let dq_unmasked = fast_vis && !spec.sparse_mask;
            emit_tmem_row_at(body, "%r_tmem_s_row", s_col, false);
            emit_tmem_row_at(body, "%r_tmem_dp_row", dp_col, false);
            spec.effects.apply(body, Site::RowMask(op_idx))?;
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
                        body.emit(Line::guarded("%p_vm", false, Typed::Bra { target: format!("L_TDQ_NM_{op_idx}_{half}_{g8}") }));
                    }
                    for i in 0..8u32 {
                        let col = c8 + i;
                        if !fast_vis {
                            body.push(format!("add.u32 %r_kv_tok, %r_kv_base, {col};"));
                        }
                        spec.effects.apply(body, Site::Column { op: op_idx, column: col })?;
                    }
                    if dq_unmasked {
                        body.emit(Line::Label(format!("L_TDQ_NM_{op_idx}_{half}_{g8}")));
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
            let row = if s_col == ds_col {
                "%r_tmem_s_row"
            } else {
                emit_tmem_row_at(body, "%r_tmem_col", ds_col, false);
                "%r_tmem_col"
            };
            cute::emit_tcgen05_st(body, cute::Tcgen05LdShape::S32x32b, row, &r_p32_ref);
            cute::emit_tcgen05_wait_st(body);
        }
        ReduceKind::Normalize { .. } if s_slice.is_none() => {
            let block_q = reg_width.ok_or_else(|| ScheduleLowerError::Emit("missing score register bank".into()))?;
            let s_groups = block_q / 8;
            let source = format!("%f_rv{}_", src_v.id);
            let s_bank = if dst_v.dtype == ScalarDType::F32 { format!("%f_rv{}_", dst_v.id) } else { source.clone() };
            emit_stats_addr(body, "%r_lse_addr", lse_ring, Some("%r_q_col_off"));
            if spec.residual {
                emit_stats_addr(body, "%r_lt_addr", lse_tail_ring, Some("%r_q_col_off"));
            }
            let emit_body = |body: &mut Vec<String>, masked: bool| {
                for g in 0..s_groups {
                    let (r0, off) = (g * 4, g * 32);
                    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_l0".into(), "%f_l1".into()], addr: ins::Addr { base: reg("%r_lse_addr"), offset: off as i64 } }));
                    if spec.residual {
                        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_lt0".into(), "%f_lt1".into()], addr: ins::Addr { base: reg("%r_lt_addr"), offset: off as i64 } }));
                    }
                    for (i, lse_r, lt_r, k_reg, col_d) in [
                        (r0, "%f_l0", "%f_lt0", "%r_kv_tok0", 0u32),
                        (r0 + 1, "%f_l1", "%f_lt1", "%r_kv_tok0", 1),
                        (r0 + 2, "%f_l0", "%f_lt0", "%r_kv_tok1", 0),
                        (r0 + 3, "%f_l1", "%f_lt1", "%r_kv_tok1", 1),
                    ] {
                        body.push(format!("fma.rn.f32 {s_bank}{i}, {source}{i}, %f_scale, {lse_r};"));
                        if spec.residual {
                            body.push(format!("add.f32 {s_bank}{i}, {s_bank}{i}, {lt_r};"));
                        }
                        body.push(format!("{ex2} {s_bank}{i}, {s_bank}{i};"));
                        if masked {
                            body.emit_all([
                                Line::scalar(Alu::ShrU32, "%r_step_a", [reg("%r_q_col_off"), imm(2)]),
                                Line::scalar(Alu::AddU32, "%r_q_tok", [reg("%r_q"), imm((g * 8 + col_d) as u64)]),
                                Line::scalar(Alu::AddU32, "%r_q_tok", [reg("%r_q_tok"), reg("%r_step_a")]),
                                Line::scalar(Alu::SetpLtU32, "%p_mask", [reg(&k_reg), reg("%r_seq_kv")]),
                                Line::scalar(Alu::SetpLtU32, "%p_m2", [reg("%r_q_tok"), reg("%r_seq_q")]),
                                Line::scalar(Alu::AndPred, "%p_mask", [reg("%p_mask"), reg("%p_m2")]),
                            ]);
                            match spec.mask {
                                TileMask::Full => {}
                                TileMask::LowerTriangle => body.emit_all([
                                    Line::scalar(Alu::SetpLeU32, "%p_m2", [reg(&k_reg), reg("%r_q_tok")]),
                                    Line::scalar(Alu::AndPred, "%p_mask", [reg("%p_mask"), reg("%p_m2")]),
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
            body.emit(Line::guarded("%p_whole", true, Typed::Bra { target: l_mask.to_string() }));
            emit_body(body, false);
            body.emit_all([
                Line::instruction(Typed::Bra { target: l_pack.to_string() }),
                Line::Label(l_mask.to_string()),
            ]);
            emit_body(body, true);
            body.emit(Line::Label(l_pack.to_string()));
            if dst_v.dtype == ScalarDType::Bf16 {
                emit_pack_bf16_quads(body, block_q, &s_bank, &format!("%r_rv{}_", dst_v.id));
            }
        }
        ReduceKind::SoftmaxPullback { probability: ProbabilityInput::Saved(_), .. } if s_slice.is_none() => {
            let block_q = reg_width.ok_or_else(|| ScheduleLowerError::Emit("missing score register bank".into()))?;
            let s_groups = block_q / 8;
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
                            body.emit(Line::guarded("%p_whole", false, Typed::Bra { target: skip.to_string() }));
                            match spec.mask {
                                TileMask::Full => body.push(format!("@%p_kv_le1 mov.f32 {dp_bank}{i}, 0f00000000;")),
                                TileMask::LowerBand { width: 1 } => body.push(format!("mov.f32 {dp_bank}{i}, 0f00000000;")),
                                TileMask::LowerTriangle | TileMask::LowerBand { .. } => {
                                    body.emit_all([
                                        Line::scalar(Alu::ShrU32, "%r_step_a", [reg("%r_q_col_off"), imm(2)]),
                                        Line::scalar(Alu::AddU32, "%r_q_tok", [reg("%r_q"), imm((g * 8 + col_d) as u64)]),
                                        Line::scalar(Alu::AddU32, "%r_q_tok", [reg("%r_q_tok"), reg("%r_step_a")]),
                                        Line::scalar(Alu::SetpEqU32, "%p_m2", [reg("%r_q_tok"), imm(0)]),
                                        Line::scalar(Alu::OrPred, "%p_m2", [reg("%p_m2"), reg("%p_kv_le1")]),
                                    ]);
                                    if matches!(spec.mask, TileMask::LowerBand { .. }) {
                                        body.emit_all([
                                            Line::scalar(Alu::SetpGeU32, "%p_mask", [reg("%r_q_tok"), reg("%r_sg_cut")]),
                                            Line::scalar(Alu::OrPred, "%p_m2", [reg("%p_m2"), reg("%p_mask")]),
                                        ]);
                                    }
                                    body.push(format!("@%p_m2 mov.f32 {dp_bank}{i}, 0f00000000;"));
                                }
                            }
                            body.emit(Line::Label(skip.to_string()));
                        }
                        let prob = if unpack_p { p_reg.to_owned() } else { format!("{p_bank}{i}") };
                        body.extend([
                            format!("setp.eq.f32 %p_m2, {prob}, 0f00000000;"),
                            format!("mul.f32 %f_dq_add0, {prob}, %f_scale_ln;"),
                            format!("mul.f32 {dp_bank}{i}, %f_dq_add0, {dp_bank}{i};"),
                            format!("selp.f32 {dp_bank}{i}, 0f00000000, {dp_bank}{i}, %p_m2;"),
                        ]);
                    }
                }
            }
            emit_pack_bf16_quads(body, block_q, &dp_bank, &dst_bank);
        }
        ReduceKind::Normalize { .. } => {
            let s_col = req_sl(s_slice, "normalization requires TMEM src slice")?;
            let dst = dst_slice.ok_or_else(|| ScheduleLowerError::Emit("missing normalization output".into()))?;
            body.emit(Line::scalar(Alu::AddU32, "%r_q_tok", [reg("%r_q"), reg("%r_wg_q_off")]));
            emit_tmem_row_at(body, "%r_tmem_s_row", s_col, true);
            emit_column_mask(body, spec, "%r_q_tok", 64);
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
                    body.emit(Line::guarded("%p_vm", false, Typed::Bra { target: skip_lbl.to_string() }));
                    for i in 0..8u32 {
                        let col = c8 + i;
                        body.extend([
                            format!("and.b32 %r_vm_t, {}, {};", if col < 32 { "%r_vm0" } else { "%r_vm1" }, 1u32 << (col & 31)),
                            "setp.ne.u32 %p_mask, %r_vm_t, 0;".into(),
                            format!("selp.f32 %f_p{col}, %f_p{col}, 0f00000000, %p_mask;"),
                        ]);
                    }
                    body.emit(Line::Label(skip_lbl.to_string()));
                    for p in 0..4u32 {
                        let c = c8 + p * 2;
                        body.emit(Line::scalar(Alu::CvtBf16x2F32, &format!("%r_p{}", half * 16 + g8 * 4 + p), [reg(&format!("%f_p{}", c + 1)), reg(&format!("%f_p{c}"))]));
                    }
                }
            }
            emit_packed_store(body, dst, (s_col, "%r_tmem_s_row"), 0, &r_p32_ref);
            cute::emit_tcgen05_wait_st(body);
        }
        ReduceKind::SoftmaxPullback { probability: ProbabilityInput::Saved(_), .. } => {
            let dp_col = req_sl(s_slice, "pullback requires TMEM dp slice")?;
            let dst = dst_slice.ok_or_else(|| ScheduleLowerError::Emit("missing pullback output".into()))?;
            emit_tmem_row_at(body, "%r_tmem_dp_row", dp_col, true);
            emit_stats_wg_addr(body, "%r_d_addr", d_ring);
            // One dP vector matches one eight-column statistics panel.
            // Issue its successor while evaluating the current pullback.
            emit_tmem_ld_issue_at(body, "%r_tmem_dp_row", 0, 8, ("%f_s", 0));
            for c8 in (0..64u32).step_by(8) {
                cute::emit_tcgen05_wait_ld(body);
                if c8 + 8 < 64 {
                    emit_tmem_ld_issue_at(body, "%r_tmem_dp_row", c8 + 8, 8, ("%f_s", c8 + 8));
                }
                emit_load_stats_v2_b64(body, "%rd_l", "%r_d_addr", c8);
                for p in 0..4u32 {
                    let c = c8 + p * 2;
                    body.extend([
                        format!("mov.b64 %rd_v{p}, {{%f_s{c}, %f_s{}}};", c + 1),
                        format!("add.rn.f32x2 %rd_v{p}, %rd_v{p}, %rd_l{p};"),
                    ]);
                }
                if spec.output_only {
                    let skip_lbl = format!("L_128_SG_{op_idx}_{c8}");
                    body.emit(Line::guarded("%p_vm", false, Typed::Bra { target: skip_lbl.to_string() }));
                    for p in 0..4u32 {
                        let c = c8 + p * 2;
                        body.push(format!("mov.b64 {{%f_s{c}, %f_s{}}}, %rd_v{p};", c + 1));
                    }
                    for i in 0..8u32 {
                        let col = c8 + i;
                        zero_singleton_gradient(body, spec.mask, "%r_q_tok", col, &format!("%f_s{col}"));
                    }
                    for p in 0..4u32 {
                        let c = c8 + p * 2;
                        body.push(format!("mov.b64 %rd_v{p}, {{%f_s{c}, %f_s{}}};", c + 1));
                    }
                    body.emit(Line::Label(skip_lbl.to_string()));
                }
                for p in 0..4u32 {
                    let c0 = c8 + p * 2;
                    let c1 = c0 + 1;
                    body.extend([
                        format!("mov.b64 %rd_l{p}, {{%f_p{c0}, %f_p{c1}}};"),
                        format!("mul.rn.f32x2 %rd_l{p}, %rd_l{p}, %rd_scale_ln2;"),
                        format!("mul.rn.f32x2 %rd_v{p}, %rd_l{p}, %rd_v{p};"),
                    ]);
                    emit_masked_gradient_pair(body, p, c0);
                    body.emit(Line::scalar(Alu::CvtBf16x2F32, &format!("%r_p{}", c8 / 2 + p), [reg(&format!("%f_s{c1}")), reg(&format!("%f_s{c0}"))]));
                }
            }
            emit_packed_store(body, dst, (dp_col, "%r_tmem_dp_row"), 0, &r_p32_ref);
            cute::emit_tcgen05_wait_st(body);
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
            body.emit_all([
                Line::scalar(Alu::ShlB32, "%r_step_a", [reg("%r_half"), imm(7)]),
                Line::scalar(Alu::AddU32, "%r_st_addr", [reg("%r_st_addr"), reg("%r_step_a")]),
            ]);
            if turn == FragmentTurn::Alternating {
                body.extend([
                    "add.u32 %r_tmem_s_row, %r_tmem_row, %r_tmem;".into(),
                    "mad.lo.u32 %r_tmem_s_row, %r_turn, 64, %r_tmem_s_row;".into(),
                    format!("add.u32 %r_tmem_dp_row, %r_tmem_s_row, {dp_col};"),
                    format!("add.u32 %r_tmem_s_row, %r_tmem_s_row, {s_col};"),
                    "mad.lo.u32 %r_p_st_base, %r_turn, 16384, %r_smem;".into(),
                    format!("add.u32 %r_ds_st_base, %r_p_st_base, {ds_off};"),
                    format!("add.u32 %r_p_st_base, %r_p_st_base, {p_off};"),
                ]);
            } else {
                emit_tmem_row_at(body, "%r_tmem_s_row", s_col, false);
                emit_tmem_row_at(body, "%r_tmem_dp_row", dp_col, false);
                body.extend([format!("add.u32 %r_p_st_base, %r_smem, {p_off};"), format!("add.u32 %r_ds_st_base, %r_smem, {ds_off};")]);
            }
            let q_turn = if turn == FragmentTurn::Fixed(1) {
                body.emit(Line::scalar(Alu::AddU32, "%r_q_turn", [reg("%r_q"), imm(64)]));
                "%r_q_turn"
            } else {
                "%r_q"
            };
            if let (Some(_), FragmentTurn::Fixed(turn_mode)) = (ds_dq_off, turn) {
                body.extend([format!("setp.eq.u32 %p_same_cta, %r_rank, {turn_mode};"), "not.pred %p_peer_cta, %p_same_cta;".into()]);
            }
            if !(turn == FragmentTurn::Alternating && sparse_bits) {
                body.push(format!("mad.lo.u32 %r_q_half, %r_half, 32, {q_turn};"));
                emit_column_mask(body, spec, "%r_q_half", 32);
            }
            emit_paired_chunks(
                body, spec, ex2, &format!("P2J_{op_idx}"),
                |b| b.append(&mut publish_waits),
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
            let (Some(saved), Some(gradient)) = (saved_slice, dst_slice) else {
                return Err(ScheduleLowerError::Emit("pullback requires both TMEM destinations".into()));
            };
            body.emit(Line::scalar(Alu::AddU32, "%r_q_tok", [reg("%r_q"), reg("%r_wg_q_off")]));
            emit_tmem_row_at(body, "%r_tmem_s_row", s_col, true);
            emit_tmem_row_at(body, "%r_tmem_dp_row", dp_col, true);
            emit_column_mask(body, spec, "%r_q_tok", 64);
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
                        body.emit(Line::scalar(Alu::MulRnF32, &format!("%f_s{c}"), [reg(&format!("%f_s{c}")), reg("%f_scale")]));
                        emit_softcap_z(body, spec, &format!("%f_s{c}"), "%f_sc_z");
                        emit_softcap_from_z_f32(body, "%f_sc_z", &format!("%f_s{c}"), "%f_cap", Some(&format!("%f_dcap{i}")), spec.exact_softcap);
                        body.emit(Line::scalar(Alu::AddF32, &format!("%f_p{i}"), [reg(&format!("%f_s{c}")), reg(&format!("%f_l{i}"))]));
                        if spec.residual {
                            body.emit(Line::scalar(Alu::AddF32, &format!("%f_p{i}"), [reg(&format!("%f_p{i}")), reg(&format!("%f_lt{i}"))]));
                        }
                        body.extend([format!("{ex2} %f_p{i}, %f_p{i};"), format!("add.f32 %f_dp{c}, %f_dp{c}, %f_d{i};")]);
                    }
                    let skip_lbl = format!("L_128_SCNM_{op_idx}_{ch}_{half}");
                    body.emit(Line::guarded("%p_vm", false, Typed::Bra { target: skip_lbl.to_string() }));
                    emit_column_mask_8col(body, spec, "%r_q_tok", r0, c8);
                    body.emit(Line::Label(skip_lbl.to_string()));
                    for i in 0..8u32 {
                        let c = r0 + i;
                        body.emit_all([
                            Line::scalar(Alu::MulF32, "%f_tmp", [reg(&format!("%f_p{i}")), reg(&format!("%f_dcap{i}"))]),
                            Line::scalar(Alu::MulF32, "%f_tmp", [reg("%f_tmp"), reg("%f_scale_ln")]),
                            Line::scalar(Alu::SetpEqF32, "%p_m2", [reg("%f_tmp"), ins::Operand::Imm(ins::Imm::F32(0x00000000))]),
                            Line::scalar(Alu::MulF32, &format!("%f_s{c}"), [reg("%f_tmp"), reg(&format!("%f_dp{c}"))]),
                            Line::scalar(Alu::SelpF32, &format!("%f_s{c}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000)), reg(&format!("%f_s{c}")), reg("%p_m2")]),
                        ]);
                    }
                    if ch > 0 && half == 0 {
                        cute::emit_tcgen05_wait_st(body);
                    }
                    for p in 0..4u32 {
                        body.emit_all([
                            Line::scalar(Alu::CvtBf16x2F32, &format!("%r_p{}", half * 4 + p), [reg(&format!("%f_p{}", p * 2 + 1)), reg(&format!("%f_p{}", p * 2))]),
                            Line::scalar(Alu::CvtBf16x2F32, &format!("%r_p{}", 8 + half * 4 + p), [reg(&format!("%f_s{}", r0 + p * 2 + 1)), reg(&format!("%f_s{}", r0 + p * 2))]),
                        ]);
                    }
                }
                for (slice, src, reg, values) in [
                    (saved, s_col, "%r_tmem_s_row", &r_p32_ref[..8]),
                    (gradient, dp_col, "%r_tmem_dp_row", &r_p32_ref[8..16]),
                ] {
                    emit_packed_store(body, slice, (src, reg), ch * 8, values);
                }
            }
            cute::emit_tcgen05_wait_st(body);
        }
        _ => return Err(ScheduleLowerError::UnsupportedFeature(format!("op {op_idx}: unexpected fragment reduce kind {kind:?}"))),
    }
    Ok(())
}
