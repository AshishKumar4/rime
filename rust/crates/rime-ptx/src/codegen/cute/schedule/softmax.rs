//! Masked softmax reconstruction and pullback over register and tensor-memory fragments.

use crate::codegen::inst::{PtxStmt as Line, PtxInst as Typed, ScalarOp as Alu, self as ins, register as vreg_op, immediate as imm, EmitPtx as _};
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

fn emit_softcap_z(body: &mut Vec<Line>, spec: &Projected<'_>, sr: &str, z: &str) {
    let div = if spec.exact_softcap { Alu::DivF32 } else { Alu::DivApproxF32 };
    body.emit(Line::scalar(div, z, [vreg_op(sr), vreg_op("%f_cap")]));
}

pub(super) fn emit_f32x2_scale_ex2_8(
    body: &mut impl crate::codegen::inst::EmitPtx,
    bank: &str,
    r0: u32,
    scale2: Option<&str>,
    lse: [&str; 4],
    lt: Option<[&str; 4]>,
    ex2: Alu,
) {
    for p in 0..4u32 {
        let c = r0 + p * 2;
        let pair = format!("%rd_v{p}");
        body.emit(Line::instruction(Typed::Pack {
            wide: true, dst: pair.as_str().into(), srcs: vec![format!("{bank}{c}").into(), format!("{bank}{}", c + 1).into()],
        }));
        let shift = vreg_op(lse[p as usize]);
        body.emit(match scale2 {
            Some(scale) => Line::scalar(Alu::FmaF32x2, &pair, [vreg_op(&pair), vreg_op(scale), shift]),
            None => Line::scalar(Alu::AddF32x2, &pair, [vreg_op(&pair), shift]),
        });
    }
    if let Some(lt) = lt {
        for (p, r) in lt.into_iter().enumerate() {
            body.emit(Line::scalar(Alu::AddF32x2, &format!("%rd_v{p}"), [vreg_op(&format!("%rd_v{p}")), vreg_op(r)]));
        }
    }
    for p in 0..4u32 {
        let c = r0 + p * 2;
        body.emit(Line::instruction(Typed::Unpack { wide: true, dst: vec![format!("{bank}{c}").into(), format!("{bank}{}", c + 1).into()], src: format!("%rd_v{p}").into() }));
    }
    for i in 0..8u32 {
        body.emit(Line::scalar(ex2, &format!("{bank}{}", r0 + i), [vreg_op(&format!("{bank}{}", r0 + i))]));
    }
}

pub(super) fn emit_pack_bf16_quads(body: &mut Vec<Line>, block_q: u32, src_bank: &str, dst_bank: &str) {
    for qb in 0..(block_q / 16) {
        let (r0, r1, p0) = (qb * 8, qb * 8 + 4, qb * 4);
        body.emit_all([
            Line::scalar(Alu::CvtBf16x2F32, &format!("{dst_bank}{p0}"), [vreg_op(&format!("{src_bank}{}", r0 + 1)), vreg_op(&format!("{src_bank}{r0}"))]),
            Line::scalar(Alu::CvtBf16x2F32, &format!("{dst_bank}{}", p0 + 1), [vreg_op(&format!("{src_bank}{}", r0 + 3)), vreg_op(&format!("{src_bank}{}", r0 + 2))]),
            Line::scalar(Alu::CvtBf16x2F32, &format!("{dst_bank}{}", p0 + 2), [vreg_op(&format!("{src_bank}{}", r1 + 1)), vreg_op(&format!("{src_bank}{r1}"))]),
            Line::scalar(Alu::CvtBf16x2F32, &format!("{dst_bank}{}", p0 + 3), [vreg_op(&format!("{src_bank}{}", r1 + 3)), vreg_op(&format!("{src_bank}{}", r1 + 2))]),
        ]);
    }
}

fn emit_load_stats_v2_b64(body: &mut Vec<Line>, pfx: &str, addr: &str, c8: u32) {
    body.emit_all([
        Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::B64, dst: vec![format!("{pfx}0").into(), format!("{pfx}1").into()], addr: ins::Addr { base: vreg_op(addr), offset: (c8 * 4) as i64 } }),
        Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::B64, dst: vec![format!("{pfx}2").into(), format!("{pfx}3").into()], addr: ins::Addr { base: vreg_op(addr), offset: ((c8 + 4) * 4) as i64 } }),
    ]);
}

fn emit_load_stats_v4_f32(body: &mut Vec<Line>, pfx: &str, addr: &str, c8: u32) {
    body.emit_all([
        Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec![format!("{pfx}0").into(), format!("{pfx}1").into(), format!("{pfx}2").into(), format!("{pfx}3").into()], addr: ins::Addr { base: vreg_op(addr), offset: (c8 * 4) as i64 } }),
        Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec![format!("{pfx}4").into(), format!("{pfx}5").into(), format!("{pfx}6").into(), format!("{pfx}7").into()], addr: ins::Addr { base: vreg_op(addr), offset: ((c8 + 4) * 4) as i64 } }),
    ]);
}

/// Shared Layout B 64Q-turn 4×8-col `LDTM.x32` + `emit_column_8col_alu` + BF16 pack loop with caller hooks
/// for deferred SMEM-free wait (`on_before_first_store`) and per-chunk SMEM/cluster stores (`on_store`).
fn emit_paired_chunks(
    body: &mut Vec<Line>,
    spec: &Projected<'_>,
    ex2: Alu,
    tag: &str,
    mut on_before_first_store: impl FnMut(&mut Vec<Line>),
    mut on_store: impl FnMut(&mut Vec<Line>, &str),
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
                body.emit(Line::scalar(Alu::CvtBf16x2F32, &format!("%r_p{p}"), [vreg_op(&format!("%f_p{}", p * 2 + 1)), vreg_op(&format!("%f_p{}", p * 2))]));
                body.emit(Line::scalar(Alu::CvtBf16x2F32, &format!("%r_ds{p}"), [vreg_op(&format!("%f_s{}", reg_off + p * 2 + 1)), vreg_op(&format!("%f_s{}", reg_off + p * 2))]));
            }
            if ch == 0 && half == 0 {
                on_before_first_store(body);
            }
            let swz_reg = if col8 == 0 {
                "%r_row_swz"
            } else {
                body.emit(Line::scalar(Alu::XorB32, "%r_swz", [vreg_op("%r_row_swz"), imm((col8 * 2) as u64)]));
                "%r_swz"
            };
            on_store(body, swz_reg);
        }
    }
}

fn emit_column_mask(body: &mut Vec<Line>, spec: &Projected<'_>, base: &str, width: u32) {
    body.emit(if spec.mask == TileMask::Full {
        Line::scalar(Alu::MovU32, "%r_vm_lo", [vreg_op(base)])
    } else {
        Line::scalar(Alu::MaxU32, "%r_vm_lo", [vreg_op(base), vreg_op("%r_kv_tok")])
    });
    body.emit_all([
        Line::scalar(Alu::AddU32, "%r_vm_hi", [vreg_op(base), imm(width.into())]),
        Line::scalar(Alu::MinU32, "%r_vm_hi", [vreg_op("%r_vm_hi"), vreg_op("%r_seq_q")]),
    ]);
    if let TileMask::LowerBand { width } = spec.mask {
        body.emit(Line::scalar(Alu::AddU32, "%r_vm_t", [vreg_op("%r_kv_tok"), imm(width as u64)]));
        body.emit(Line::scalar(Alu::MinU32, "%r_vm_hi", [vreg_op("%r_vm_hi"), vreg_op("%r_vm_t")]));
    }
    body.emit_all([
        Line::scalar(Alu::SetpLtU32, "%p_vm", [vreg_op("%r_vm_lo"), vreg_op("%r_vm_hi")]),
        Line::scalar(Alu::AndPred, "%p_vm", [vreg_op("%p_vm"), vreg_op("%p_in_kv")]),
        Line::scalar(Alu::SubU32, "%r_vm_t", [vreg_op("%r_vm_hi"), vreg_op("%r_vm_lo")]),
        Line::scalar(Alu::SubU32, "%r_vm_lo", [vreg_op("%r_vm_lo"), vreg_op(base)]),
        Line::scalar(Alu::SubU32, "%r_vm_hi", [imm(width as u64), vreg_op("%r_vm_t")]),
    ]);
    let (mask, ones, shr, shl, select) = if width == 32 {
        ("%r_vm0", u64::from(u32::MAX), Alu::ShrU32, Alu::ShlB32, Alu::SelpB32)
    } else {
        ("%rd_vm", u64::MAX, Alu::ShrU64, Alu::ShlB64, Alu::SelpB64)
    };
    body.emit_all([
        Line::scalar(shr, mask, [ins::Operand::Imm(ins::Imm::Hex(ones)), vreg_op("%r_vm_hi")]),
        Line::scalar(shl, mask, [vreg_op(mask), vreg_op("%r_vm_lo")]),
        Line::scalar(select, mask, [vreg_op(mask), imm(0), vreg_op("%p_vm")]),
    ]);
    if width == 32 {
        body.emit_all([
            Line::scalar(Alu::SetpEqU32, "%p_vm", [vreg_op("%r_vm0"), ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF))]),
            Line::instruction(Typed::VoteBallot { dst: "%r_vm_t".into(), pred: "%p_vm".into(), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }),
            Line::scalar(Alu::SetpEqU32, "%p_vm", [vreg_op("%r_vm_t"), ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF))]),
        ]);
    } else {
        body.emit(Line::instruction(Typed::Unpack { wide: true, dst: vec!["%r_vm0".into(), "%r_vm1".into()], src: "%rd_vm".into() }));
        emit_warp_all_visible(body);
    }
    if spec.output_only {
        body.emit(Line::scalar(Alu::SetpLeU32, "%p_kv_le1", [vreg_op("%r_seq_kv"), imm(1)]));
        match spec.mask {
            TileMask::Full => body.emit_all([
                Line::scalar(Alu::MovPred, "%p_any_sg", [vreg_op("%p_kv_le1")]),
                Line::scalar(Alu::NotPred, "%p_m2", [vreg_op("%p_any_sg")]),
                Line::scalar(Alu::AndPred, "%p_vm", [vreg_op("%p_vm"), vreg_op("%p_m2")]),
            ]),
            TileMask::LowerTriangle => body.emit_all([
                Line::scalar(Alu::SetpEqU32, "%p_any_sg", [vreg_op(base), imm(0)]),
                Line::scalar(Alu::OrPred, "%p_any_sg", [vreg_op("%p_any_sg"), vreg_op("%p_kv_le1")]),
                Line::scalar(Alu::NotPred, "%p_m2", [vreg_op("%p_any_sg")]),
                Line::scalar(Alu::AndPred, "%p_vm", [vreg_op("%p_vm"), vreg_op("%p_m2")]),
            ]),
            TileMask::LowerBand { width: 1 } => {
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_vm", [vreg_op("%r_tid"), imm(0)]));
            }
            TileMask::LowerBand { .. } => body.emit_all([
                Line::scalar(Alu::SetpEqU32, "%p_any_sg", [vreg_op(base), imm(0)]),
                Line::scalar(Alu::OrPred, "%p_any_sg", [vreg_op("%p_any_sg"), vreg_op("%p_kv_le1")]),
                Line::scalar(Alu::AddU32, "%r_vm_t", [vreg_op(base), imm((width - 1) as u64)]),
                Line::scalar(Alu::SetpGeU32, "%p_m2", [vreg_op("%r_vm_t"), vreg_op("%r_sg_cut")]),
                Line::scalar(Alu::OrPred, "%p_any_sg", [vreg_op("%p_any_sg"), vreg_op("%p_m2")]),
                Line::scalar(Alu::NotPred, "%p_m2", [vreg_op("%p_any_sg")]),
                Line::scalar(Alu::AndPred, "%p_vm", [vreg_op("%p_vm"), vreg_op("%p_m2")]),
            ]),
        }
    }
}

/// Preloads 8 columns of negated `LSE` (and negated `lse_tail` when `spec.residual`) as packed
/// `.b64` `f32x2` pairs outside `@!%p_vm` branching so SMEM loads overlap TMEM waits and BF16 packing.
fn emit_column_stats_preload(body: &mut Vec<Line>, spec: &Projected<'_>, col8: u32) {
    if spec.softcap {
        return;
    }
    body.emit_all([
        Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::B64, dst: vec!["%rd_l0".into(), "%rd_l1".into()], addr: ins::Addr { base: vreg_op("%r_st_addr"), offset: (col8 * 4) as i64 } }),
        Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::B64, dst: vec!["%rd_l2".into(), "%rd_l3".into()], addr: ins::Addr { base: vreg_op("%r_st_addr"), offset: ((col8 + 4) * 4) as i64 } }),
    ]);
    if spec.residual {
        body.emit_all([
            Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::B64, dst: vec!["%rd_lt0".into(), "%rd_lt1".into()], addr: ins::Addr { base: vreg_op("%r_st_addr"), offset: (512 + col8 * 4) as i64 } }),
            Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::B64, dst: vec!["%rd_lt2".into(), "%rd_lt3".into()], addr: ins::Addr { base: vreg_op("%r_st_addr"), offset: (512 + (col8 + 4) * 4) as i64 } }),
        ]);
    }
}

/// The softmax Jacobian vanishes on a singleton visible interval.
fn zero_singleton_gradient(body: &mut Vec<Line>, mask: TileMask, base: &str, col: u32, grad: &str) {
    match mask {
        TileMask::Full => body.emit(Line::guarded("%p_any_sg", false, Typed::Scalar { op: Alu::MovF32, dst: grad.into(), srcs: vec![ins::Operand::Imm(ins::Imm::F32(0x00000000))] })),
        TileMask::LowerTriangle => {
            let pred = if col == 0 { "%p_any_sg" } else { "%p_kv_le1" };
            body.emit(Line::guarded(pred, false, Typed::Scalar { op: Alu::MovF32, dst: grad.into(), srcs: vec![ins::Operand::Imm(ins::Imm::F32(0x00000000))] }));
        }
        TileMask::LowerBand { width: 1 } => body.emit(Line::scalar(Alu::MovF32, grad, [ins::Operand::Imm(ins::Imm::F32(0x00000000))])),
        TileMask::LowerBand { .. } => body.emit_all([
            Line::scalar(Alu::AddU32, "%r_vm_t", [vreg_op(base), imm(col as u64)]),
            Line::scalar(Alu::SetpEqU32, "%p_m2", [vreg_op("%r_vm_t"), imm(0)]),
            Line::scalar(Alu::OrPred, "%p_m2", [vreg_op("%p_m2"), vreg_op("%p_kv_le1")]),
            Line::scalar(Alu::SetpGeU32, "%p_mask", [vreg_op("%r_vm_t"), vreg_op("%r_sg_cut")]),
            Line::scalar(Alu::OrPred, "%p_m2", [vreg_op("%p_m2"), vreg_op("%p_mask")]),
            Line::scalar(Alu::SelpF32, grad, [ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op(grad), vreg_op("%p_m2")]),
        ]),
    }
}

fn emit_masked_gradient_pair(body: &mut Vec<Line>, p: u32, c0: u32) {
    let c1 = c0 + 1;
    body.emit_all([
        Line::instruction(Typed::Unpack { wide: true, dst: vec!["%f_tmp".into(), "%f_t".into()], src: format!("%rd_l{p}").into() }),
        Line::instruction(Typed::Unpack { wide: true, dst: vec![format!("%f_s{c0}").into(), format!("%f_s{c1}").into()], src: format!("%rd_v{p}").into() }),
        Line::scalar(Alu::SetpEqF32, "%p_m2", [vreg_op("%f_tmp"), ins::Operand::Imm(ins::Imm::F32(0x00000000))]),
        Line::scalar(Alu::SelpF32, &format!("%f_s{c0}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op(&format!("%f_s{c0}")), vreg_op("%p_m2")]),
        Line::scalar(Alu::SetpEqF32, "%p_m2", [vreg_op("%f_t"), ins::Operand::Imm(ins::Imm::F32(0x00000000))]),
        Line::scalar(Alu::SelpF32, &format!("%f_s{c1}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op(&format!("%f_s{c1}")), vreg_op("%p_m2")]),
    ]);
}

fn mask_probability(body: &mut impl crate::codegen::inst::EmitPtx, col: u32, lane: u32) {
    let word = if col < 32 { "%r_vm0" } else { "%r_vm1" };
    let value = format!("%f_p{lane}");
    body.emit_all([
        Line::scalar(Alu::AndB32, "%r_vm_t", [vreg_op(word), imm(1 << (col & 31))]),
        Line::scalar(Alu::SetpNeU32, "%p_mask", [vreg_op("%r_vm_t"), imm(0)]),
        Line::scalar(Alu::SelpF32, &value, [vreg_op(&value), ins::Operand::Imm(ins::Imm::F32(0)), vreg_op("%p_mask")]),
    ]);
}

/// Apply visibility and singleton-gradient masking to an eight-column panel.
fn emit_column_mask_8col(
    body: &mut Vec<Line>,
    spec: &Projected<'_>,
    q_base_reg: &str,
    reg_off: u32,
    col8: u32,
) {
    for i in 0..8u32 {
        let col = col8 + i;
        mask_probability(body, col, i);
        if spec.output_only {
            zero_singleton_gradient(body, spec.mask, q_base_reg, col, &format!("%f_dp{}", reg_off + i));
        }
    }
}

/// Reconstruct eight probabilities and their gradients from interleaved row statistics.
/// When no scalar softcap derivative is needed, pack each pair into one f32x2 operation.
fn emit_column_8col_alu(
    body: &mut Vec<Line>,
    spec: &Projected<'_>,
    ex2: Alu,
    q_base_reg: &str,
    reg_off: u32,
    col8: u32,
    skip_mask_lbl: Option<&str>,
) {
    if !spec.softcap {
        for p in 0..4u32 {
            let c = reg_off + p * 2;
            body.emit(Line::instruction(Typed::Pack { wide: true, dst: format!("%rd_v{p}").into(), srcs: vec![format!("%f_s{c}").into(), format!("%f_s{}", c + 1).into()] }));
        }
        for p in 0..4u32 {
            body.emit(Line::scalar(Alu::FmaF32x2, &format!("%rd_v{p}"), [vreg_op(&format!("%rd_v{p}")), vreg_op("%rd_scale2"), vreg_op(&format!("%rd_l{p}"))]));
        }
        // `%rd_l0..3` are dead; issue negated `D` loads early to hide SMEM latency behind `lse_tail` + `ex2`.
        body.emit_all([
            Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::B64, dst: vec!["%rd_l0".into(), "%rd_l1".into()], addr: ins::Addr { base: vreg_op("%r_st_addr"), offset: (256 + col8 * 4) as i64 } }),
            Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::B64, dst: vec!["%rd_l2".into(), "%rd_l3".into()], addr: ins::Addr { base: vreg_op("%r_st_addr"), offset: (256 + (col8 + 4) * 4) as i64 } }),
        ]);
        if spec.residual {
            for p in 0..4u32 {
                body.emit(Line::scalar(Alu::AddF32x2, &format!("%rd_v{p}"), [vreg_op(&format!("%rd_v{p}")), vreg_op(&format!("%rd_lt{p}"))]));
            }
        }
        for p in 0..4u32 {
            body.emit(Line::instruction(Typed::Unpack { wide: true, dst: vec![format!("%f_p{}", p * 2).into(), format!("%f_p{}", p * 2 + 1).into()], src: format!("%rd_v{p}").into() }));
        }
        for i in 0..8u32 {
            body.emit(Line::scalar(ex2, &format!("%f_p{i}"), [vreg_op(&format!("%f_p{i}"))]));
        }
        for p in 0..4u32 {
            let c = reg_off + p * 2;
            body.emit(Line::instruction(Typed::Pack { wide: true, dst: format!("%rd_v{p}").into(), srcs: vec![format!("%f_dp{c}").into(), format!("%f_dp{}", c + 1).into()] }));
        }
        for p in 0..4u32 {
            body.emit(Line::scalar(Alu::AddF32x2, &format!("%rd_v{p}"), [vreg_op(&format!("%rd_v{p}")), vreg_op(&format!("%rd_l{p}"))]));
        }
        if let Some(skip_lbl) = skip_mask_lbl {
            body.emit(Line::guarded("%p_vm", false, Typed::Bra { target: skip_lbl.to_string() }));
            if spec.output_only {
                for p in 0..4u32 {
                    let c = reg_off + p * 2;
                    body.emit(Line::instruction(Typed::Unpack { wide: true, dst: vec![format!("%f_dp{c}").into(), format!("%f_dp{}", c + 1).into()], src: format!("%rd_v{p}").into() }));
                }
            }
            emit_column_mask_8col(body, spec, q_base_reg, reg_off, col8);
            if spec.output_only {
                for p in 0..4u32 {
                    let c = reg_off + p * 2;
                    body.emit(Line::instruction(Typed::Pack { wide: true, dst: format!("%rd_v{p}").into(), srcs: vec![format!("%f_dp{c}").into(), format!("%f_dp{}", c + 1).into()] }));
                }
            }
            body.emit(Line::Label(skip_lbl.to_string()));
        }
        for p in 0..4u32 {
            body.emit(Line::instruction(Typed::Pack { wide: true, dst: format!("%rd_l{p}").into(), srcs: vec![format!("%f_p{}", p * 2).into(), format!("%f_p{}", p * 2 + 1).into()] }));
        }
        for p in 0..4u32 {
            body.emit(Line::scalar(Alu::MulRnF32x2, &format!("%rd_l{p}"), [vreg_op(&format!("%rd_l{p}")), vreg_op("%rd_scale_ln2")]));
        }
        for p in 0..4u32 {
            body.emit(Line::scalar(Alu::MulRnF32x2, &format!("%rd_v{p}"), [vreg_op(&format!("%rd_l{p}")), vreg_op(&format!("%rd_v{p}"))]));
        }
        for p in 0..4u32 {
            emit_masked_gradient_pair(body, p, reg_off + p * 2);
        }
        return;
    }
    body.emit_all([
        Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_l0".into(), "%f_l1".into(), "%f_l2".into(), "%f_l3".into()], addr: ins::Addr { base: vreg_op("%r_st_addr"), offset: (col8 * 4) as i64 } }),
        Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_l4".into(), "%f_l5".into(), "%f_l6".into(), "%f_l7".into()], addr: ins::Addr { base: vreg_op("%r_st_addr"), offset: ((col8 + 4) * 4) as i64 } }),
        Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_d0".into(), "%f_d1".into(), "%f_d2".into(), "%f_d3".into()], addr: ins::Addr { base: vreg_op("%r_st_addr"), offset: (256 + col8 * 4) as i64 } }),
        Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_d4".into(), "%f_d5".into(), "%f_d6".into(), "%f_d7".into()], addr: ins::Addr { base: vreg_op("%r_st_addr"), offset: (256 + (col8 + 4) * 4) as i64 } }),
    ]);
    if spec.residual {
        body.emit_all([
            Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_lt0".into(), "%f_lt1".into(), "%f_lt2".into(), "%f_lt3".into()], addr: ins::Addr { base: vreg_op("%r_st_addr"), offset: (512 + col8 * 4) as i64 } }),
            Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_lt4".into(), "%f_lt5".into(), "%f_lt6".into(), "%f_lt7".into()], addr: ins::Addr { base: vreg_op("%r_st_addr"), offset: (512 + (col8 + 4) * 4) as i64 } }),
        ]);
    }
    for i in 0..8u32 {
        let c = reg_off + i;
        body.emit(Line::scalar(Alu::MulRnF32, &format!("%f_s{c}"), [vreg_op(&format!("%f_s{c}")), vreg_op("%f_scale")]));
        emit_softcap_z(body, spec, &format!("%f_s{c}"), "%f_sc_z");
        emit_softcap_from_z_f32(
            body, "%f_sc_z", &format!("%f_s{c}"), "%f_cap", Some(&format!("%f_dcap{i}")), spec.exact_softcap,
        );
        body.emit(Line::scalar(Alu::AddF32, &format!("%f_p{i}"), [vreg_op(&format!("%f_s{c}")), vreg_op(&format!("%f_l{i}"))]));
        if spec.residual {
            body.emit(Line::scalar(Alu::AddF32, &format!("%f_p{i}"), [vreg_op(&format!("%f_p{i}")), vreg_op(&format!("%f_lt{i}"))]));
        }
        body.emit(Line::scalar(ex2, &format!("%f_p{i}"), [vreg_op(&format!("%f_p{i}"))]));
        body.emit(Line::scalar(Alu::AddF32, &format!("%f_dp{c}"), [vreg_op(&format!("%f_dp{c}")), vreg_op(&format!("%f_d{i}"))]));
    }
    if let Some(skip_lbl) = skip_mask_lbl {
        body.emit(Line::guarded("%p_vm", false, Typed::Bra { target: skip_lbl.to_string() }));
        emit_column_mask_8col(body, spec, q_base_reg, reg_off, col8);
        body.emit(Line::Label(skip_lbl.to_string()));
    }
    for i in 0..8u32 {
        let c = reg_off + i;
        body.emit_all([
            Line::scalar(Alu::MulF32, "%f_tmp", [vreg_op(&format!("%f_p{i}")), vreg_op(&format!("%f_dcap{i}"))]),
            Line::scalar(Alu::MulF32, "%f_tmp", [vreg_op("%f_tmp"), vreg_op("%f_scale_ln")]),
            Line::scalar(Alu::SetpEqF32, "%p_m2", [vreg_op("%f_tmp"), ins::Operand::Imm(ins::Imm::F32(0x00000000))]),
            Line::scalar(Alu::MulF32, &format!("%f_s{c}"), [vreg_op("%f_tmp"), vreg_op(&format!("%f_dp{c}"))]),
            Line::scalar(Alu::SelpF32, &format!("%f_s{c}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op(&format!("%f_s{c}")), vreg_op("%p_m2")]),
        ]);
    }
}

fn emit_whole_tile_pred(body: &mut Vec<Line>, spec: &Projected<'_>) {
    body.emit_all([
        Line::scalar(Alu::AddU32, "%r_step_a", [vreg_op("%r_kv_wg_base"), imm(63)]),
        Line::scalar(Alu::SetpLtU32, "%p_whole", [vreg_op("%r_step_a"), vreg_op("%r_seq_kv")]),
        Line::scalar(Alu::AddU32, "%r_step_b", [vreg_op("%r_q"), imm((spec.tile_rows - 1) as u64)]),
        Line::scalar(Alu::SetpLtU32, "%p_m2", [vreg_op("%r_step_b"), vreg_op("%r_seq_q")]),
        Line::scalar(Alu::AndPred, "%p_whole", [vreg_op("%p_whole"), vreg_op("%p_m2")]),
    ]);
    match spec.mask {
        TileMask::Full => {}
        TileMask::LowerTriangle => body.emit_all([
            Line::scalar(Alu::SetpLeU32, "%p_m2", [vreg_op("%r_step_a"), vreg_op("%r_q")]),
            Line::scalar(Alu::AndPred, "%p_whole", [vreg_op("%p_whole"), vreg_op("%p_m2")]),
        ]),
        TileMask::LowerBand { width: window_size } => body.emit_all([
            Line::scalar(Alu::SetpLeU32, "%p_m2", [vreg_op("%r_step_a"), vreg_op("%r_q")]),
            Line::scalar(Alu::AndPred, "%p_whole", [vreg_op("%p_whole"), vreg_op("%p_m2")]),
            Line::scalar(Alu::AddU32, "%r_step_a", [vreg_op("%r_kv_wg_base"), imm(window_size as u64)]),
            Line::scalar(Alu::SetpLtU32, "%p_m2", [vreg_op("%r_step_b"), vreg_op("%r_step_a")]),
            Line::scalar(Alu::AndPred, "%p_whole", [vreg_op("%p_whole"), vreg_op("%p_m2")]),
        ]),
    }
}

/// Two workgroups each pack 64 values into 32 words. The second
/// group's logical words need not immediately follow the first.
fn emit_packed_store(
    body: &mut Vec<Line>, slice: &TmemSlice, (src, row): (u32, &str), start: u32, values: &[&str],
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
            body.emit(Line::scalar(Alu::AddU32, "%r_tmem_col", [vreg_op(row), imm(start as u64)]));
            "%r_tmem_col"
        }
    } else {
        body.emit_all([
            Line::scalar(Alu::SelpU32, "%r_tmem_col", [imm(hi as u64), imm(lo as u64), vreg_op("%p_is_wg1")]),
            Line::scalar(Alu::AddU32, "%r_tmem_col", [vreg_op("%r_tmem_col"), vreg_op("%r_tmem_row")]),
            Line::scalar(Alu::AddU32, "%r_tmem_col", [vreg_op("%r_tmem_col"), vreg_op("%r_tmem")]),
        ]);
        "%r_tmem_col"
    };
    cute::emit_tcgen05_st(body, cute::Tcgen05LdShape::S32x32b, dst, values);
}

type StatAddress = Option<(u32, Option<RingBinding>)>;
type PairedStores = (u32, u32, Option<u32>);

pub(super) fn emit_softmax_gradient(
    body: &mut Vec<Line>,
    spec: &Projected<'_>,
    (kind, op_idx, src_v, dst_v): (ReduceKind, usize, &TensorView, &TensorView),
    (p_view_info, reg_width): (Option<(BufferId, ScalarDType)>, Option<u32>),
    [s_slice, aux_slice, dst_slice, saved_slice]: [Option<&TmemSlice>; 4],
    (lse_ring, lse_tail_ring, d_ring): (
        StatAddress,
        StatAddress,
        StatAddress,
    ),
    (pair_smem_dsts, mut publish_waits, sparse_bits): (
        Option<PairedStores>, Vec<Line>, bool,
    ),
) -> Result<(), ScheduleLowerError> {
    let emit_stats_addr =
        |body: &mut Vec<Line>, dst_reg: &str, info: StatAddress, add_off: Option<&str>| {
            let (static_off, rb) = info.ok_or_else(|| ScheduleLowerError::Emit(format!("missing statistics for {dst_reg}")))?;
            emit_ring_or_static_smem_addr(body, dst_reg, static_off, rb);
            if let Some(off_reg) = add_off {
                body.emit(Line::scalar(Alu::AddU32, dst_reg, [vreg_op(dst_reg), vreg_op(off_reg)]));
            }
            Ok::<_, ScheduleLowerError>(())
        };
    let emit_stats_wg_addr = |body: &mut Vec<Line>, dst_reg: &str, info: StatAddress| {
        emit_stats_addr(body, dst_reg, info, None)?;
        body.emit_all([
            Line::scalar(Alu::SelpU32, "%r_step_a", [imm(256), imm(0), vreg_op("%p_is_wg1")]),
            Line::scalar(Alu::AddU32, dst_reg, [vreg_op(dst_reg), vreg_op("%r_step_a")]),
        ]);
        Ok::<_, ScheduleLowerError>(())
    };
    let ex2 = Alu::ex2(spec.accurate);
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
                        body.emit_all([
                            Line::instruction(Typed::Pack { wide: true, dst: format!("%rd_v{p}").into(), srcs: vec![format!("%f_dp{c}").into(), format!("%f_dp{}", c + 1).into()] }),
                            Line::scalar(Alu::AddF32x2, &format!("%rd_v{p}"), [vreg_op(&format!("%rd_v{p}")), vreg_op("%rd_dq_nd2")]),
                        ]);
                    }
                    if dq_unmasked {
                        body.emit(Line::guarded("%p_vm", false, Typed::Bra { target: format!("L_TDQ_NM_{op_idx}_{half}_{g8}") }));
                    }
                    for i in 0..8u32 {
                        let col = c8 + i;
                        if !fast_vis {
                            body.emit(Line::scalar(Alu::AddU32, "%r_kv_tok", [vreg_op("%r_kv_base"), imm(col as u64)]));
                        }
                        spec.effects.apply(body, Site::Column { op: op_idx, column: col })?;
                    }
                    if dq_unmasked {
                        body.emit(Line::Label(format!("L_TDQ_NM_{op_idx}_{half}_{g8}")));
                    }
                    for p in 0..4u32 {
                        let (c0, c1) = (r0 + p * 2, r0 + p * 2 + 1);
                        body.emit_all([
                            Line::instruction(Typed::Pack { wide: true, dst: "%rd_dq_t".into(), srcs: vec![format!("%f_s{c0}").into(), format!("%f_s{c1}").into()] }),
                            Line::scalar(Alu::MulRnF32x2, &format!("%rd_v{p}"), [vreg_op("%rd_dq_t"), vreg_op(&format!("%rd_v{p}"))]),
                            Line::scalar(Alu::MulRnF32x2, &format!("%rd_v{p}"), [vreg_op(&format!("%rd_v{p}")), vreg_op("%rd_dq_scln2")]),
                            Line::scalar(Alu::SetpEqF32, "%p_m2", [vreg_op(&format!("%f_s{c0}")), ins::Operand::Imm(ins::Imm::F32(0x00000000))]),
                            Line::scalar(Alu::SetpEqF32, "%p_mask", [vreg_op(&format!("%f_s{c1}")), ins::Operand::Imm(ins::Imm::F32(0x00000000))]),
                            Line::instruction(Typed::Unpack { wide: true, dst: vec![format!("%f_s{c0}").into(), format!("%f_s{c1}").into()], src: format!("%rd_v{p}").into() }),
                            Line::scalar(Alu::SelpF32, &format!("%f_s{c0}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op(&format!("%f_s{c0}")), vreg_op("%p_m2")]),
                            Line::scalar(Alu::SelpF32, &format!("%f_s{c1}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op(&format!("%f_s{c1}")), vreg_op("%p_mask")]),
                            Line::scalar(Alu::CvtBf16x2F32, &format!("%r_p{}", half * 16 + g8 * 4 + p), [vreg_op(&format!("%f_s{c1}")), vreg_op(&format!("%f_s{c0}"))]),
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
            emit_stats_addr(body, "%r_lse_addr", lse_ring, Some("%r_q_col_off"))?;
            if spec.residual {
                emit_stats_addr(body, "%r_lt_addr", lse_tail_ring, Some("%r_q_col_off"))?;
            }
            let emit_body = |body: &mut Vec<Line>, masked: bool| {
                for g in 0..s_groups {
                    let (r0, off) = (g * 4, g * 32);
                    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_l0".into(), "%f_l1".into()], addr: ins::Addr { base: vreg_op("%r_lse_addr"), offset: off as i64 } }));
                    if spec.residual {
                        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_lt0".into(), "%f_lt1".into()], addr: ins::Addr { base: vreg_op("%r_lt_addr"), offset: off as i64 } }));
                    }
                    for (i, lse_r, lt_r, k_reg, col_d) in [
                        (r0, "%f_l0", "%f_lt0", "%r_kv_tok0", 0u32),
                        (r0 + 1, "%f_l1", "%f_lt1", "%r_kv_tok0", 1),
                        (r0 + 2, "%f_l0", "%f_lt0", "%r_kv_tok1", 0),
                        (r0 + 3, "%f_l1", "%f_lt1", "%r_kv_tok1", 1),
                    ] {
                        body.emit(Line::scalar(Alu::FmaF32, &format!("{s_bank}{i}"), [vreg_op(&format!("{source}{i}")), vreg_op("%f_scale"), vreg_op(lse_r)]));
                        if spec.residual {
                            body.emit(Line::scalar(Alu::AddF32, &format!("{s_bank}{i}"), [vreg_op(&format!("{s_bank}{i}")), vreg_op(lt_r)]));
                        }
                        body.emit(Line::scalar(ex2, &format!("{s_bank}{i}"), [vreg_op(&format!("{s_bank}{i}"))]));
                        if masked {
                            body.emit_all([
                                Line::scalar(Alu::ShrU32, "%r_step_a", [vreg_op("%r_q_col_off"), imm(2)]),
                                Line::scalar(Alu::AddU32, "%r_q_tok", [vreg_op("%r_q"), imm((g * 8 + col_d) as u64)]),
                                Line::scalar(Alu::AddU32, "%r_q_tok", [vreg_op("%r_q_tok"), vreg_op("%r_step_a")]),
                                Line::scalar(Alu::SetpLtU32, "%p_mask", [vreg_op(k_reg), vreg_op("%r_seq_kv")]),
                                Line::scalar(Alu::SetpLtU32, "%p_m2", [vreg_op("%r_q_tok"), vreg_op("%r_seq_q")]),
                                Line::scalar(Alu::AndPred, "%p_mask", [vreg_op("%p_mask"), vreg_op("%p_m2")]),
                            ]);
                            match spec.mask {
                                TileMask::Full => {}
                                TileMask::LowerTriangle => body.emit_all([
                                    Line::scalar(Alu::SetpLeU32, "%p_m2", [vreg_op(k_reg), vreg_op("%r_q_tok")]),
                                    Line::scalar(Alu::AndPred, "%p_mask", [vreg_op("%p_mask"), vreg_op("%p_m2")]),
                                ]),
                                TileMask::LowerBand { width: window_size } => body.emit_all([
                                    Line::scalar(Alu::SetpLeU32, "%p_m2", [vreg_op(k_reg), vreg_op("%r_q_tok")]),
                                    Line::scalar(Alu::AndPred, "%p_mask", [vreg_op("%p_mask"), vreg_op("%p_m2")]),
                                    Line::scalar(Alu::SubU32, "%r_step_a", [vreg_op("%r_q_tok"), vreg_op(k_reg)]),
                                    Line::scalar(Alu::SetpLtU32, "%p_m2", [vreg_op("%r_step_a"), imm(window_size as u64)]),
                                    Line::scalar(Alu::AndPred, "%p_mask", [vreg_op("%p_mask"), vreg_op("%p_m2")]),
                                ]),
                            }
                            body.emit(Line::scalar(Alu::SelpF32, &format!("{s_bank}{i}"), [vreg_op(&format!("{s_bank}{i}")), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_mask")]));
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
            emit_stats_addr(body, "%r_d_addr", d_ring, Some("%r_q_col_off"))?;
            if spec.output_only && !unpack_p {
                emit_whole_tile_pred(body, spec);
            }
            for g in 0..s_groups {
                let r0 = g * 4;
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_l0".into(), "%f_l1".into()], addr: ins::Addr { base: vreg_op("%r_d_addr"), offset: (g * 32) as i64 } }));
                for (pair_idx, (i0, i1)) in [(r0, r0 + 1), (r0 + 2, r0 + 3)].into_iter().enumerate() {
                    if unpack_p {
                        let pr = 2 * g + pair_idx as u32;
                        body.emit_all([
                            Line::scalar(Alu::ShlB32, "%r_step_a", [vreg_op(&format!("{p_bank}{pr}")), imm(16)]),
                            Line::scalar(Alu::MovB32, "%f_lt0", [vreg_op("%r_step_a")]),
                            Line::scalar(Alu::AndB32, "%r_step_b", [vreg_op(&format!("{p_bank}{pr}")), ins::Operand::Imm(ins::Imm::Hex(0xffff0000))]),
                            Line::scalar(Alu::MovB32, "%f_lt1", [vreg_op("%r_step_b")]),
                        ]);
                    }
                    for (i, d_r, p_reg, col_d) in [(i0, "%f_l0", "%f_lt0", 0u32), (i1, "%f_l1", "%f_lt1", 1u32)] {
                        body.emit(Line::scalar(Alu::AddF32, &format!("{dp_bank}{i}"), [vreg_op(&format!("{dp_bank}{i}")), vreg_op(d_r)]));
                        if spec.output_only {
                            let skip = format!("L_HP2_SG_{op_idx}_{g}_{i}");
                            body.emit(Line::guarded("%p_whole", false, Typed::Bra { target: skip.to_string() }));
                            match spec.mask {
                                TileMask::Full => body.emit(Line::guarded("%p_kv_le1", false, Typed::Scalar { op: Alu::MovF32, dst: format!("{dp_bank}{i}").into(), srcs: vec![ins::Operand::Imm(ins::Imm::F32(0x00000000))] })),
                                TileMask::LowerBand { width: 1 } => body.emit(Line::scalar(Alu::MovF32, &format!("{dp_bank}{i}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))])),
                                TileMask::LowerTriangle | TileMask::LowerBand { .. } => {
                                    body.emit_all([
                                        Line::scalar(Alu::ShrU32, "%r_step_a", [vreg_op("%r_q_col_off"), imm(2)]),
                                        Line::scalar(Alu::AddU32, "%r_q_tok", [vreg_op("%r_q"), imm((g * 8 + col_d) as u64)]),
                                        Line::scalar(Alu::AddU32, "%r_q_tok", [vreg_op("%r_q_tok"), vreg_op("%r_step_a")]),
                                        Line::scalar(Alu::SetpEqU32, "%p_m2", [vreg_op("%r_q_tok"), imm(0)]),
                                        Line::scalar(Alu::OrPred, "%p_m2", [vreg_op("%p_m2"), vreg_op("%p_kv_le1")]),
                                    ]);
                                    if matches!(spec.mask, TileMask::LowerBand { .. }) {
                                        body.emit_all([
                                            Line::scalar(Alu::SetpGeU32, "%p_mask", [vreg_op("%r_q_tok"), vreg_op("%r_sg_cut")]),
                                            Line::scalar(Alu::OrPred, "%p_m2", [vreg_op("%p_m2"), vreg_op("%p_mask")]),
                                        ]);
                                    }
                                    body.emit(Line::guarded("%p_m2", false, Typed::Scalar { op: Alu::MovF32, dst: format!("{dp_bank}{i}").into(), srcs: vec![ins::Operand::Imm(ins::Imm::F32(0x00000000))] }));
                                }
                            }
                            body.emit(Line::Label(skip.to_string()));
                        }
                        let prob = if unpack_p { p_reg.to_owned() } else { format!("{p_bank}{i}") };
                        body.emit_all([
                            Line::scalar(Alu::SetpEqF32, "%p_m2", [vreg_op(&prob), ins::Operand::Imm(ins::Imm::F32(0x00000000))]),
                            Line::scalar(Alu::MulF32, "%f_dq_add0", [vreg_op(&prob), vreg_op("%f_scale_ln")]),
                            Line::scalar(Alu::MulF32, &format!("{dp_bank}{i}"), [vreg_op("%f_dq_add0"), vreg_op(&format!("{dp_bank}{i}"))]),
                            Line::scalar(Alu::SelpF32, &format!("{dp_bank}{i}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op(&format!("{dp_bank}{i}")), vreg_op("%p_m2")]),
                        ]);
                    }
                }
            }
            emit_pack_bf16_quads(body, block_q, &dp_bank, &dst_bank);
        }
        ReduceKind::Normalize { .. } => {
            let s_col = req_sl(s_slice, "normalization requires TMEM src slice")?;
            let dst = dst_slice.ok_or_else(|| ScheduleLowerError::Emit("missing normalization output".into()))?;
            body.emit(Line::scalar(Alu::AddU32, "%r_q_tok", [vreg_op("%r_q"), vreg_op("%r_wg_q_off")]));
            emit_tmem_row_at(body, "%r_tmem_s_row", s_col, true);
            emit_column_mask(body, spec, "%r_q_tok", 64);
            emit_stats_wg_addr(body, "%r_lse_addr", lse_ring)?;
            if spec.residual {
                emit_stats_wg_addr(body, "%r_lt_addr", lse_tail_ring)?;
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
                        mask_probability(body, col, col);
                    }
                    body.emit(Line::Label(skip_lbl.to_string()));
                    for p in 0..4u32 {
                        let c = c8 + p * 2;
                        body.emit(Line::scalar(Alu::CvtBf16x2F32, &format!("%r_p{}", half * 16 + g8 * 4 + p), [vreg_op(&format!("%f_p{}", c + 1)), vreg_op(&format!("%f_p{c}"))]));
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
            emit_stats_wg_addr(body, "%r_d_addr", d_ring)?;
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
                    body.emit_all([
                        Line::instruction(Typed::Pack { wide: true, dst: format!("%rd_v{p}").into(), srcs: vec![format!("%f_s{c}").into(), format!("%f_s{}", c + 1).into()] }),
                        Line::scalar(Alu::AddF32x2, &format!("%rd_v{p}"), [vreg_op(&format!("%rd_v{p}")), vreg_op(&format!("%rd_l{p}"))]),
                    ]);
                }
                if spec.output_only {
                    let skip_lbl = format!("L_128_SG_{op_idx}_{c8}");
                    body.emit(Line::guarded("%p_vm", false, Typed::Bra { target: skip_lbl.to_string() }));
                    for p in 0..4u32 {
                        let c = c8 + p * 2;
                        body.emit(Line::instruction(Typed::Unpack { wide: true, dst: vec![format!("%f_s{c}").into(), format!("%f_s{}", c + 1).into()], src: format!("%rd_v{p}").into() }));
                    }
                    for i in 0..8u32 {
                        let col = c8 + i;
                        zero_singleton_gradient(body, spec.mask, "%r_q_tok", col, &format!("%f_s{col}"));
                    }
                    for p in 0..4u32 {
                        let c = c8 + p * 2;
                        body.emit(Line::instruction(Typed::Pack { wide: true, dst: format!("%rd_v{p}").into(), srcs: vec![format!("%f_s{c}").into(), format!("%f_s{}", c + 1).into()] }));
                    }
                    body.emit(Line::Label(skip_lbl.to_string()));
                }
                for p in 0..4u32 {
                    let c0 = c8 + p * 2;
                    let c1 = c0 + 1;
                    body.emit_all([
                        Line::instruction(Typed::Pack { wide: true, dst: format!("%rd_l{p}").into(), srcs: vec![format!("%f_p{c0}").into(), format!("%f_p{c1}").into()] }),
                        Line::scalar(Alu::MulRnF32x2, &format!("%rd_l{p}"), [vreg_op(&format!("%rd_l{p}")), vreg_op("%rd_scale_ln2")]),
                        Line::scalar(Alu::MulRnF32x2, &format!("%rd_v{p}"), [vreg_op(&format!("%rd_l{p}")), vreg_op(&format!("%rd_v{p}"))]),
                    ]);
                    emit_masked_gradient_pair(body, p, c0);
                    body.emit(Line::scalar(Alu::CvtBf16x2F32, &format!("%r_p{}", c8 / 2 + p), [vreg_op(&format!("%f_s{c1}")), vreg_op(&format!("%f_s{c0}"))]));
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
            emit_stats_addr(body, "%r_st_addr", lse_ring, None)?;
            body.emit_all([
                Line::scalar(Alu::ShlB32, "%r_step_a", [vreg_op("%r_half"), imm(7)]),
                Line::scalar(Alu::AddU32, "%r_st_addr", [vreg_op("%r_st_addr"), vreg_op("%r_step_a")]),
            ]);
            if turn == FragmentTurn::Alternating {
                body.emit_all([
                    Line::scalar(Alu::AddU32, "%r_tmem_s_row", [vreg_op("%r_tmem_row"), vreg_op("%r_tmem")]),
                    Line::scalar(Alu::MadLoU32, "%r_tmem_s_row", [vreg_op("%r_turn"), imm(64), vreg_op("%r_tmem_s_row")]),
                    Line::scalar(Alu::AddU32, "%r_tmem_dp_row", [vreg_op("%r_tmem_s_row"), imm(dp_col as u64)]),
                    Line::scalar(Alu::AddU32, "%r_tmem_s_row", [vreg_op("%r_tmem_s_row"), imm(s_col as u64)]),
                    Line::scalar(Alu::MadLoU32, "%r_p_st_base", [vreg_op("%r_turn"), imm(16384), vreg_op("%r_smem")]),
                    Line::scalar(Alu::AddU32, "%r_ds_st_base", [vreg_op("%r_p_st_base"), imm(ds_off as u64)]),
                    Line::scalar(Alu::AddU32, "%r_p_st_base", [vreg_op("%r_p_st_base"), imm(p_off as u64)]),
                ]);
            } else {
                emit_tmem_row_at(body, "%r_tmem_s_row", s_col, false);
                emit_tmem_row_at(body, "%r_tmem_dp_row", dp_col, false);
                body.emit_all([
                    Line::scalar(Alu::AddU32, "%r_p_st_base", [vreg_op("%r_smem"), imm(p_off as u64)]),
                    Line::scalar(Alu::AddU32, "%r_ds_st_base", [vreg_op("%r_smem"), imm(ds_off as u64)]),
                ]);
            }
            let q_turn = if turn == FragmentTurn::Fixed(1) {
                body.emit(Line::scalar(Alu::AddU32, "%r_q_turn", [vreg_op("%r_q"), imm(64)]));
                "%r_q_turn"
            } else {
                "%r_q"
            };
            if let (Some(_), FragmentTurn::Fixed(turn_mode)) = (ds_dq_off, turn) {
                body.emit_all([
                    Line::scalar(Alu::SetpEqU32, "%p_same_cta", [vreg_op("%r_rank"), imm(turn_mode as u64)]),
                    Line::scalar(Alu::NotPred, "%p_peer_cta", [vreg_op("%p_same_cta")]),
                ]);
            }
            if !(turn == FragmentTurn::Alternating && sparse_bits) {
                body.emit(Line::scalar(Alu::MadLoU32, "%r_q_half", [vreg_op("%r_half"), imm(32), vreg_op(q_turn)]));
                emit_column_mask(body, spec, "%r_q_half", 32);
            }
            emit_paired_chunks(
                body, spec, ex2, &format!("P2J_{op_idx}"),
                |b| b.append(&mut publish_waits),
                |b, swz_reg| {
                    b.emit_all([
                        Line::scalar(Alu::AddU32, "%r_p_off", [vreg_op("%r_p_st_base"), vreg_op(swz_reg)]),
                        Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B32, src: vec![vreg_op("%r_p0"), vreg_op("%r_p1"), vreg_op("%r_p2"), vreg_op("%r_p3")], addr: ins::Addr::from("%r_p_off") }),
                        Line::scalar(Alu::AddU32, "%r_p_off", [vreg_op("%r_ds_st_base"), vreg_op(swz_reg)]),
                        Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B32, src: vec![vreg_op("%r_ds0"), vreg_op("%r_ds1"), vreg_op("%r_ds2"), vreg_op("%r_ds3")], addr: ins::Addr::from("%r_p_off") }),
                    ]);
                    if ds_dq_off.is_some() {
                        let store = |space, addr: &str| Typed::Store {
                            space, ty: PtxTy::B32, addr: addr.into(),
                            src: ["%r_ds0", "%r_ds1", "%r_ds2", "%r_ds3"].map(vreg_op).to_vec(),
                        };
                        b.emit_all([
                            Line::guarded("%p_same_cta", false, Typed::Scalar {
                                op: Alu::AddU32, dst: "%r_p_off".into(), srcs: vec![vreg_op("%r_ds_dq_local"), vreg_op(swz_reg)],
                            }),
                            Line::guarded("%p_same_cta", false, store(ins::Space::Shared, "%r_p_off")),
                            Line::guarded("%p_peer_cta", false, Typed::Scalar {
                                op: Alu::CvtU64U32, dst: "%rd_p_peer".into(), srcs: vec![vreg_op(swz_reg)],
                            }),
                            Line::guarded("%p_peer_cta", false, Typed::Scalar {
                                op: Alu::AddU64, dst: "%rd_p_peer".into(), srcs: vec![vreg_op("%rd_ds_dq_peer"), vreg_op("%rd_p_peer")],
                            }),
                            Line::guarded("%p_peer_cta", false, store(ins::Space::SharedCluster, "%rd_p_peer")),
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
            body.emit(Line::scalar(Alu::AddU32, "%r_q_tok", [vreg_op("%r_q"), vreg_op("%r_wg_q_off")]));
            emit_tmem_row_at(body, "%r_tmem_s_row", s_col, true);
            emit_tmem_row_at(body, "%r_tmem_dp_row", dp_col, true);
            emit_column_mask(body, spec, "%r_q_tok", 64);
            emit_stats_wg_addr(body, "%r_lse_addr", lse_ring)?;
            if spec.residual {
                emit_stats_wg_addr(body, "%r_lt_addr", lse_tail_ring)?;
            }
            emit_stats_wg_addr(body, "%r_d_addr", d_ring)?;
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
                        body.emit(Line::scalar(Alu::MulRnF32, &format!("%f_s{c}"), [vreg_op(&format!("%f_s{c}")), vreg_op("%f_scale")]));
                        emit_softcap_z(body, spec, &format!("%f_s{c}"), "%f_sc_z");
                        emit_softcap_from_z_f32(body, "%f_sc_z", &format!("%f_s{c}"), "%f_cap", Some(&format!("%f_dcap{i}")), spec.exact_softcap);
                        body.emit(Line::scalar(Alu::AddF32, &format!("%f_p{i}"), [vreg_op(&format!("%f_s{c}")), vreg_op(&format!("%f_l{i}"))]));
                        if spec.residual {
                            body.emit(Line::scalar(Alu::AddF32, &format!("%f_p{i}"), [vreg_op(&format!("%f_p{i}")), vreg_op(&format!("%f_lt{i}"))]));
                        }
                        body.emit_all([
                            Line::scalar(ex2, &format!("%f_p{i}"), [vreg_op(&format!("%f_p{i}"))]),
                            Line::scalar(Alu::AddF32, &format!("%f_dp{c}"), [vreg_op(&format!("%f_dp{c}")), vreg_op(&format!("%f_d{i}"))]),
                        ]);
                    }
                    let skip_lbl = format!("L_128_SCNM_{op_idx}_{ch}_{half}");
                    body.emit(Line::guarded("%p_vm", false, Typed::Bra { target: skip_lbl.to_string() }));
                    emit_column_mask_8col(body, spec, "%r_q_tok", r0, c8);
                    body.emit(Line::Label(skip_lbl.to_string()));
                    for i in 0..8u32 {
                        let c = r0 + i;
                        body.emit_all([
                            Line::scalar(Alu::MulF32, "%f_tmp", [vreg_op(&format!("%f_p{i}")), vreg_op(&format!("%f_dcap{i}"))]),
                            Line::scalar(Alu::MulF32, "%f_tmp", [vreg_op("%f_tmp"), vreg_op("%f_scale_ln")]),
                            Line::scalar(Alu::SetpEqF32, "%p_m2", [vreg_op("%f_tmp"), ins::Operand::Imm(ins::Imm::F32(0x00000000))]),
                            Line::scalar(Alu::MulF32, &format!("%f_s{c}"), [vreg_op("%f_tmp"), vreg_op(&format!("%f_dp{c}"))]),
                            Line::scalar(Alu::SelpF32, &format!("%f_s{c}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op(&format!("%f_s{c}")), vreg_op("%p_m2")]),
                        ]);
                    }
                    if ch > 0 && half == 0 {
                        cute::emit_tcgen05_wait_st(body);
                    }
                    for p in 0..4u32 {
                        body.emit_all([
                            Line::scalar(Alu::CvtBf16x2F32, &format!("%r_p{}", half * 4 + p), [vreg_op(&format!("%f_p{}", p * 2 + 1)), vreg_op(&format!("%f_p{}", p * 2))]),
                            Line::scalar(Alu::CvtBf16x2F32, &format!("%r_p{}", 8 + half * 4 + p), [vreg_op(&format!("%f_s{}", r0 + p * 2 + 1)), vreg_op(&format!("%f_s{}", r0 + p * 2))]),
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
