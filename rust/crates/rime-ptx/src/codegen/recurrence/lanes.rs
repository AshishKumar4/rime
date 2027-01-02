//! The lanes of a channel-parallel recurrence kernel (`conv1d`, `walk`): each thread `vec` adjacent channels,
//! moved a token at a time in one transfer, their fp32 values in named registers; and the plan of a kernel that
//! issues no product.

use crate::codegen::inst::{PtxStmt as Line, PtxInst as Typed, ScalarOp as Alu, self as ins, register as vreg_op, immediate as imm, EmitPtx as _};
use crate::codegen::ir::PtxType as PtxTy;
use rime_facts::TargetSm;

use crate::codegen::abi::FormalKernelAbi;
use crate::codegen::ir::{MmaDType, PtxParam, PtxRegDecl, PtxType};
use crate::codegen::legalize::{IsaRequest, NvidiaTargetFacts};
use crate::codegen::recurrence::plan::RecurrencePlanError;
use crate::codegen::recurrence::{PlannedRecurrenceKernel, legalize_recurrence_request};
use crate::codegen::reduction::ReductionIoDType;

/// A shuffle of `src` to the lane `offset` across into `dst`, through the transfers' words.
pub(super) fn emit_exchange(body: &mut Vec<String>, src: &str, dst: &str, offset: u32) {
    body.emit(Line::scalar(Alu::MovB32, "%b_shfl_in", [vreg_op(src)]));
    body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Bfly, dst: "%b_shfl_out".into(), src: "%b_shfl_in".into(), lane: imm(offset as u64), limit: imm(31), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
    body.emit(Line::scalar(Alu::MovB32, dst, [vreg_op("%b_shfl_out")]));
}

/// Sum `value` over each aligned power-of-two group of `lanes` in a warp, leaving the sum on every lane.
pub(super) fn emit_lane_sum(body: &mut Vec<String>, value: &str, tmp: &str, lanes: u32) {
    emit_strided_lane_sum(body, value, tmp, lanes, 1);
}

/// Sum lanes with equal column number in each group of `rows * columns` lanes.
pub(super) fn emit_strided_lane_sum(body: &mut Vec<String>, value: &str, tmp: &str, rows: u32, columns: u32) {
    let mut offset = rows / 2;
    while offset > 0 {
        emit_exchange(body, value, tmp, offset * columns);
        body.emit(Line::scalar(Alu::AddF32, value, [vreg_op(value), vreg_op(tmp)]));
        offset /= 2;
    }
}

/// Inclusive upward Hillis-Steele warp prefix scan of `reg` over aligned sub-warps of `2 * max_delta`
/// lanes (`lane_reg` holds the lane index within the sub-warp, `0..2*max_delta`).
pub(super) fn emit_warp_scan_up_f32(
    body: &mut Vec<String>,
    reg: &str,
    tmp: &str,
    lane_reg: &str,
    max_delta: u32,
) {
    let mut delta = 1u32;
    while delta <= max_delta {
        body.emit(Line::scalar(Alu::MovB32, "%b_shfl_in", [vreg_op(reg)]));
        body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Up, dst: "%b_shfl_out".into(), src: "%b_shfl_in".into(), lane: imm(delta as u64), limit: imm(0), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
        body.emit(Line::scalar(Alu::MovB32, tmp, [vreg_op("%b_shfl_out")]));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_in", [vreg_op(lane_reg), imm(delta as u64)]));
        body.emit(Line::guarded("%p_in", false, Typed::Scalar { op: Alu::AddF32, dst: reg.into(), srcs: vec![vreg_op(reg), vreg_op(tmp)] }));
        delta *= 2;
    }
}

/// Exclusive shift up by 1 within an aligned sub-warp (`lane_reg == 0` gets `0.0`).
pub(super) fn emit_warp_shift_up1_f32(body: &mut Vec<String>, src: &str, dst: &str, lane_reg: &str) {
    body.emit(Line::scalar(Alu::MovB32, "%b_shfl_in", [vreg_op(src)]));
    body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Up, dst: "%b_shfl_out".into(), src: "%b_shfl_in".into(), lane: imm(1), limit: imm(0), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
    body.emit(Line::scalar(Alu::MovB32, dst, [vreg_op("%b_shfl_out")]));
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_in", [vreg_op(lane_reg), imm(0)]));
    body.emit(Line::guarded("%p_in", false, Typed::Scalar { op: Alu::MovF32, dst: dst.into(), srcs: vec![ins::Operand::Imm(ins::Imm::F32(0x00000000))] }));
}

/// Sums 4 warps' `[4, 64]` FP32 partials stored at `scratch` into `dst` shifted by +1 token
/// (`dst = sum_w scratch[w, tid - 1]` for `1 <= tid < 64`, `0.0` at `tid == 0` and `tid >= 64`).
/// Leaves `%p_rowok = (tid < 64)` set for callers that write all 64 slots immediately after.
pub(super) fn emit_sum_4warps_shifted_64(body: &mut Vec<String>, scratch: &str, dst: &str) {
    body.emit(Line::scalar(Alu::MovF32, dst, [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_in", [vreg_op("%r_tid"), imm(1)]));
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_rowok", [vreg_op("%r_tid"), imm(64)]));
    body.emit(Line::scalar(Alu::AndPred, "%p_in", [vreg_op("%p_in"), vreg_op("%p_rowok")]));
    body.emit(Line::scalar(Alu::SubU32, "%r_idx", [vreg_op("%r_tid"), imm(1)]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_idx"), imm(2)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op(scratch), vreg_op("%r_soff")]));
    for w in 0..4u32 {
        let off = w * 256;
        let src = if off == 0 { "[%r_saddr]".to_string() } else { format!("[%r_saddr + {off}]") };
        body.push(format!("@%p_in ld.shared.f32 %f_tmp, {src};"));
        body.emit(Line::guarded("%p_in", false, Typed::Scalar { op: Alu::AddF32, dst: dst.into(), srcs: vec![vreg_op(dst), vreg_op("%f_tmp")] }));
    }
}

/// `1 / ln(2)` (`std::f32::consts::LOG2_E`) as a PTX single-precision hex literal (`0x3FB8AA3B`).
pub(super) const LOG2_E_F32_HEX: &str = "0f3FB8AA3B";

/// Inclusive downward Hillis-Steele warp prefix scan of `reg` over aligned sub-warps of
/// `subwarp_size` lanes (`lane_reg` holds `0..subwarp_size`).
pub(super) fn emit_warp_scan_down_f32(
    body: &mut Vec<String>,
    reg: &str,
    tmp: &str,
    lane_reg: &str,
    subwarp_size: u32,
) {
    let mut delta = 1u32;
    while delta < subwarp_size {
        body.emit(Line::scalar(Alu::MovB32, "%b_shfl_in", [vreg_op(reg)]));
        body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Down, dst: "%b_shfl_out".into(), src: "%b_shfl_in".into(), lane: imm(delta as u64), limit: imm(31), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
        body.emit(Line::scalar(Alu::MovB32, tmp, [vreg_op("%b_shfl_out")]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op(lane_reg), imm((subwarp_size - delta) as u64)]));
        body.emit(Line::guarded("%p_in", false, Typed::Scalar { op: Alu::AddF32, dst: reg.into(), srcs: vec![vreg_op(reg), vreg_op(tmp)] }));
        delta *= 2;
    }
}

/// Exclusive shift down by 1 within an aligned `subwarp_size`-lane sub-warp (`lane_reg == subwarp_size - 1` gets `0.0`).
pub(super) fn emit_warp_shift_down1_f32(
    body: &mut Vec<String>,
    src: &str,
    dst: &str,
    lane_reg: &str,
    subwarp_size: u32,
) {
    body.emit(Line::scalar(Alu::MovB32, "%b_shfl_in", [vreg_op(src)]));
    body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Down, dst: "%b_shfl_out".into(), src: "%b_shfl_in".into(), lane: imm(1), limit: imm(31), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
    body.emit(Line::scalar(Alu::MovB32, dst, [vreg_op("%b_shfl_out")]));
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_in", [vreg_op(lane_reg), imm((subwarp_size - 1) as u64)]));
    body.emit(Line::guarded("%p_in", false, Typed::Scalar { op: Alu::MovF32, dst: dst.into(), srcs: vec![ins::Operand::Imm(ins::Imm::F32(0x00000000))] }));
}

/// Zero-subtraction pair span sums `span(col, q_row) = sum_{u in (col, q_row]} s[u]` for one
/// 8-column MMA group `g` (`col0 = dc_reg`, `col1 = dc_reg + 1`, walked `g = 7..=0` across 4
/// `clane`s): reads base-2 steps `s[0..64]` at `g_addr`, writes `span(col0, q_row)` to `out0`,
/// `span(col1, q_row)` to `out1`, and accumulates the group's masked sum into `run_reg`.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_span_group_4_f32(
    body: &mut Vec<String>,
    g_addr: &str,
    q_row: &str,
    dc_reg: &str,
    run_reg: &str,
    out0: &str,
    out1: &str,
    scratch_pair: &str,
    update_run: bool,
) {
    body.emit(Line::scalar(Alu::MadLoU32, "%r_saddr", [vreg_op(dc_reg), imm(4), vreg_op(g_addr)]));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec![out0.into(), out1.into()], addr: ins::Addr::from("%r_saddr") }));
    body.emit(Line::scalar(Alu::SetpLeU32, "%p_in", [vreg_op(dc_reg), vreg_op(q_row)]));
    body.emit(Line::guarded("%p_in", true, Typed::Scalar { op: Alu::MovF32, dst: out0.into(), srcs: vec![ins::Operand::Imm(ins::Imm::F32(0x00000000))] }));
    body.emit(Line::scalar(Alu::AddU32, "%r_idx", [vreg_op(dc_reg), imm(1)]));
    body.emit(Line::scalar(Alu::SetpLeU32, "%p_in", [vreg_op("%r_idx"), vreg_op(q_row)]));
    body.emit(Line::guarded("%p_in", true, Typed::Scalar { op: Alu::MovF32, dst: out1.into(), srcs: vec![ins::Operand::Imm(ins::Imm::F32(0x00000000))] }));
    body.emit(Line::scalar(Alu::AddF32, scratch_pair, [vreg_op(out0), vreg_op(out1)]));
    emit_warp_scan_down_f32(body, scratch_pair, "%f_tmp", "%r_clane", 4);
    emit_warp_shift_down1_f32(body, scratch_pair, out0, "%r_clane", 4);
    body.emit(Line::scalar(Alu::AddF32, out0, [vreg_op(run_reg), vreg_op(out0)]));
    body.emit(Line::scalar(Alu::AddF32, "%f_tmp", [vreg_op(out0), vreg_op(out1)]));
    body.emit(Line::scalar(Alu::MovF32, out1, [vreg_op(out0)]));
    body.emit(Line::scalar(Alu::MovF32, out0, [vreg_op("%f_tmp")]));
    if update_run {
        body.emit(Line::scalar(Alu::AndB32, "%r_idx", [vreg_op("%r_lane"), ins::Operand::Imm(ins::Imm::Hex(0xfffffffc))]));
        body.emit(Line::scalar(Alu::MovB32, "%b_shfl_in", [vreg_op(scratch_pair)]));
        body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Idx, dst: "%b_shfl_out".into(), src: "%b_shfl_in".into(), lane: vreg_op("%r_idx"), limit: imm(31), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
        body.emit(Line::scalar(Alu::MovB32, "%f_tmp", [vreg_op("%b_shfl_out")]));
        body.emit(Line::scalar(Alu::AddF32, run_reg, [vreg_op(run_reg), vreg_op("%f_tmp")]));
    }
}

/// Zero-subtraction pair span sums `span(lc + k, q_row) = sum_{u in (lc + k, q_row]} s[u]` for
/// `k in 0..4` across a 16-lane row sub-warp (`%r_lane & 15`, 16 quads = 64 columns), reading
/// base-2 steps `s[0..64]` from `g_addr`.
pub(super) fn emit_span_quad_16_f32(
    body: &mut Vec<String>,
    g_addr: &str,
    q_row: &str,
    lc_reg: &str,
    out: [&str; 4],
    scratch: &str,
) {
    body.emit(Line::scalar(Alu::MadLoU32, "%r_saddr", [vreg_op(lc_reg), imm(4), vreg_op(g_addr)]));
    body.push(format!("ld.shared.v4.f32 {{{}}}, [%r_saddr];", out.join(", ")));
    for (i, reg) in out.iter().enumerate() {
        if i == 0 {
            body.emit(Line::scalar(Alu::SetpLeU32, "%p_in", [vreg_op(lc_reg), vreg_op(q_row)]));
        } else {
            body.emit(Line::scalar(Alu::AddU32, "%r_idx", [vreg_op(lc_reg), imm(i as u64)]));
            body.emit(Line::scalar(Alu::SetpLeU32, "%p_in", [vreg_op("%r_idx"), vreg_op(q_row)]));
        }
        body.emit(Line::guarded("%p_in", true, Typed::Scalar { op: Alu::MovF32, dst: (*reg).into(), srcs: vec![ins::Operand::Imm(ins::Imm::F32(0x00000000))] }));
    }
    body.emit(Line::scalar(Alu::AddF32, scratch, [vreg_op(&out[0]), vreg_op(&out[1])]));
    body.emit(Line::scalar(Alu::AddF32, "%f_tmp", [vreg_op(&out[2]), vreg_op(&out[3])]));
    body.emit(Line::scalar(Alu::AddF32, scratch, [vreg_op(scratch), vreg_op("%f_tmp")]));
    body.emit(Line::scalar(Alu::AndB32, "%r_soff", [vreg_op("%r_lane"), imm(15)]));
    emit_warp_scan_down_f32(body, scratch, "%f_tmp", "%r_soff", 16);
    emit_warp_shift_down1_f32(body, scratch, scratch, "%r_soff", 16);
    body.emit(Line::scalar(Alu::AddF32, "%f_tmp", [vreg_op(scratch), vreg_op(&out[3])]));
    body.emit(Line::scalar(Alu::MovF32, &out[3], [vreg_op(scratch)]));
    body.emit(Line::scalar(Alu::AddF32, scratch, [vreg_op("%f_tmp"), vreg_op(&out[2])]));
    body.emit(Line::scalar(Alu::MovF32, &out[2], [vreg_op("%f_tmp")]));
    body.emit(Line::scalar(Alu::AddF32, "%f_tmp", [vreg_op(scratch), vreg_op(&out[1])]));
    body.emit(Line::scalar(Alu::MovF32, &out[1], [vreg_op(scratch)]));
    body.emit(Line::scalar(Alu::MovF32, &out[0], [vreg_op("%f_tmp")]));
}

/// Reads element `row_reg` (`0..64`, per-lane or uniform) from warp-distributed 64-element
/// `(lo_reg, hi_reg)` registers into `dst_reg`.
pub(super) fn emit_warp_lookup_64_f32(
    body: &mut Vec<String>,
    row_reg: &str,
    lo_reg: &str,
    hi_reg: &str,
    dst_reg: &str,
) {
    body.emit(Line::scalar(Alu::AndB32, "%r_idx", [vreg_op(row_reg), imm(31)]));
    body.emit(Line::scalar(Alu::MovB32, "%b_shfl_in", [vreg_op(lo_reg)]));
    body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Idx, dst: "%b_shfl_out".into(), src: "%b_shfl_in".into(), lane: vreg_op("%r_idx"), limit: imm(31), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
    body.emit(Line::scalar(Alu::MovB32, dst_reg, [vreg_op("%b_shfl_out")]));
    body.emit(Line::scalar(Alu::MovB32, "%b_shfl_in", [vreg_op(hi_reg)]));
    body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Idx, dst: "%b_shfl_out".into(), src: "%b_shfl_in".into(), lane: vreg_op("%r_idx"), limit: imm(31), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
    body.emit(Line::scalar(Alu::MovB32, "%f_tmp", [vreg_op("%b_shfl_out")]));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_in", [vreg_op(row_reg), imm(32)]));
    body.emit(Line::guarded("%p_in", false, Typed::Scalar { op: Alu::MovF32, dst: dst_reg.into(), srcs: vec![vreg_op("%f_tmp")] }));
}

/// Direction of a 64-element zero-subtraction scan within warp 0 (`emit_warp_scan_64_f32`).
#[derive(Clone, Copy)]
pub(super) enum ScanDir {
    ForwardIncl,
    ForwardExcl,
    ReverseIncl,
    ReverseExcl,
}

/// Loads 64 FP32 step exponents at `g_addr + g_off` into `(lo_reg, hi_reg)` across warp 0
/// (`%r_lane = 0..31` owns rows `lane` and `lane + 32`), optionally zeroing mid-chunk document-start
/// steps in registers and SMEM in place with ZERO CTA barriers.
pub(super) fn emit_warp_load_steps_64_f32(
    body: &mut Vec<String>,
    (g_addr, g_off): (&str, u32),
    zero_resets: bool,
    lo_reg: &str,
    hi_reg: &str,
) {
    body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_lane"), imm(2)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op(g_addr), vreg_op("%r_soff")]));
    if g_off > 0 {
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_saddr"), imm(g_off as u64)]));
    }
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec![lo_reg.into()], addr: ins::Addr::from("%r_saddr") }));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec![hi_reg.into()], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: 128 } }));
    if zero_resets {
        body.emit(Line::scalar(Alu::ShrU64, "%rd_sd0", [vreg_op("%rd_cstarts"), vreg_op("%r_lane")]));
        body.emit(Line::scalar(Alu::AndB64, "%rd_sd0", [vreg_op("%rd_sd0"), imm(1)]));
        body.emit(Line::scalar(Alu::SetpNeU64, "%p_doc", [vreg_op("%rd_sd0"), imm(0)]));
        body.emit(Line::guarded("%p_doc", false, Typed::Scalar { op: Alu::MovF32, dst: lo_reg.into(), srcs: vec![ins::Operand::Imm(ins::Imm::F32(0x00000000))] }));
        body.emit(Line::guarded("%p_doc", false, Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op(lo_reg)], addr: ins::Addr::from("%r_saddr") }));
        body.emit(Line::scalar(Alu::ShrU64, "%rd_sd0", [vreg_op("%rd_cstarts"), imm(32)]));
        body.emit(Line::scalar(Alu::ShrU64, "%rd_sd0", [vreg_op("%rd_sd0"), vreg_op("%r_lane")]));
        body.emit(Line::scalar(Alu::AndB64, "%rd_sd0", [vreg_op("%rd_sd0"), imm(1)]));
        body.emit(Line::scalar(Alu::SetpNeU64, "%p_doc", [vreg_op("%rd_sd0"), imm(0)]));
        body.emit(Line::guarded("%p_doc", false, Typed::Scalar { op: Alu::MovF32, dst: hi_reg.into(), srcs: vec![ins::Operand::Imm(ins::Imm::F32(0x00000000))] }));
        body.emit(Line::guarded("%p_doc", false, Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op(hi_reg)], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: 128 } }));
    }
}

/// Single-warp (`warp == 0`, threads `0..31`) zero-subtraction 64-element FP32 scan over
/// `(lo_reg = [0..31], hi_reg = [32..63])` with ZERO CTA barriers.
pub(super) fn emit_warp_scan_64_f32(
    body: &mut Vec<String>,
    dir: ScanDir,
    lo_reg: &str,
    hi_reg: &str,
    carry_reg: &str,
) {
    match dir {
        ScanDir::ForwardIncl | ScanDir::ForwardExcl => {
            emit_warp_scan_up_f32(body, lo_reg, "%f_tmp", "%r_lane", 16);
            emit_warp_scan_up_f32(body, hi_reg, "%f_tmp", "%r_lane", 16);
            body.emit(Line::scalar(Alu::MovB32, "%b_shfl_in", [vreg_op(lo_reg)]));
            body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Idx, dst: "%b_shfl_out".into(), src: "%b_shfl_in".into(), lane: imm(31), limit: imm(31), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
            body.emit(Line::scalar(Alu::MovB32, carry_reg, [vreg_op("%b_shfl_out")]));
            if matches!(dir, ScanDir::ForwardExcl) {
                emit_warp_shift_up1_f32(body, lo_reg, lo_reg, "%r_lane");
                emit_warp_shift_up1_f32(body, hi_reg, hi_reg, "%r_lane");
            }
            body.emit(Line::scalar(Alu::AddF32, hi_reg, [vreg_op(hi_reg), vreg_op(carry_reg)]));
        }
        ScanDir::ReverseIncl | ScanDir::ReverseExcl => {
            debug_assert_ne!(
                carry_reg, "%f_tmp",
                "carry_reg must be distinct from %f_tmp so reverse lower-half scan cannot clobber the cross-half carry"
            );
            emit_warp_scan_down_f32(body, hi_reg, "%f_tmp", "%r_lane", 32);
            body.emit(Line::scalar(Alu::MovB32, "%b_shfl_in", [vreg_op(hi_reg)]));
            body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Idx, dst: "%b_shfl_out".into(), src: "%b_shfl_in".into(), lane: imm(0), limit: imm(31), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
            body.emit(Line::scalar(Alu::MovB32, carry_reg, [vreg_op("%b_shfl_out")]));
            if matches!(dir, ScanDir::ReverseExcl) {
                emit_warp_shift_down1_f32(body, hi_reg, hi_reg, "%r_lane", 32);
            }
            emit_warp_scan_down_f32(body, lo_reg, "%f_tmp", "%r_lane", 32);
            if matches!(dir, ScanDir::ReverseExcl) {
                emit_warp_shift_down1_f32(body, lo_reg, lo_reg, "%r_lane", 32);
            }
            body.emit(Line::scalar(Alu::AddF32, lo_reg, [vreg_op(lo_reg), vreg_op(carry_reg)]));
        }
    }
}

/// A normalized head's inverse length, into `dst`. The accurate form rounds the root and division separately.
pub(super) fn emit_inverse_norm(body: &mut Vec<String>, dst: &str, total: &str, eps_bits: u32, accurate: bool) {
    body.emit(Line::scalar(Alu::AddF32, dst, [vreg_op(total), ins::Operand::Imm(ins::Imm::F32(eps_bits))]));
    if accurate {
        body.emit(Line::scalar(Alu::SqrtF32, dst, [vreg_op(dst)]));
        body.emit(Line::scalar(Alu::DivF32, dst, [ins::Operand::Imm(ins::Imm::F32(0x3f800000)), vreg_op(dst)]));
    } else if f32::from_bits(eps_bits) >= f32::MIN_POSITIVE {
        // A normal positive epsilon bounds the sum of squares away from the subnormal range.
        body.emit(Line::scalar(Alu::RsqrtFtzF32, dst, [vreg_op(dst)]));
    } else {
        body.emit(Line::scalar(Alu::RsqrtF32, dst, [vreg_op(dst)]));
    }
}

/// The words a load's 16-bit elements land in before they widen (`emit_lanes_load`): two elements a word.
pub(super) const TRANSFER: [&str; 4] = ["%b_v0", "%b_v1", "%b_v2", "%b_v3"];

/// Loads `dsts.len()` (1, 2, 4 or 8) adjacent `dtype` elements at `%rd_ptr` into fp32 `dsts` where `pred` holds,
/// zero where it does not, in one transfer (or two 16-byte transfers for 8 fp32 elements).
pub(super) fn emit_lanes_load(body: &mut Vec<String>, dsts: &[String], dtype: ReductionIoDType, pred: &str) {
    emit_lanes_fetch(body, &TRANSFER, dsts, dtype, pred);
    emit_lanes_widen(body, &TRANSFER, dsts, dtype);
}

/// Issues a 16-bit packed transfer of `count` elements (1, 2, 4, or 8) at `[%rd_ptr]` directly
/// into `words` (two elements per `.b32` word, zeroed where `pred` does not hold).
pub(super) fn emit_packed_lanes_fetch(body: &mut Vec<String>, words: &[&str], count: usize, pred: &str) {
    let held = &words[..count.div_ceil(2)];
    for word in held {
        body.emit(Line::scalar(Alu::MovB32, word, [imm(0)]));
    }
    match held {
        [word] if count == 1 => {
            body.emit(Line::guarded(pred, false, Typed::Load { space: ins::Space::Global, ty: PtxTy::B16, dst: vec!["%h0".into()], addr: ins::Addr::from("%rd_ptr") }));
            body.emit(Line::guarded(pred, false, Typed::Pack { wide: false, dst: word.to_string().into(), srcs: vec!["%h0".into(), "%h0".into()] }));
        }
        [word] => body.emit(Line::guarded(pred, false, Typed::Load { space: ins::Space::Global, ty: PtxTy::B32, dst: vec![word.to_string().into()], addr: ins::Addr::from("%rd_ptr") })),
        _ => body.push(format!("@{pred} ld.global.v{}.b32 {{{}}}, [%rd_ptr];", held.len(), held.join(", "))),
    }
}

/// Issues `emit_lanes_load`'s transfer without waiting on it: fp32 elements straight into `dsts`, 16-bit ones into
/// `words` (two a word, zero where `pred` does not hold), which `emit_lanes_widen` turns into `dsts` where they are
/// first read. Work issued between the two hides the transfer's latency; the words stay untouched until then.
pub(super) fn emit_lanes_fetch(
    body: &mut Vec<String>,
    words: &[&str],
    dsts: &[String],
    dtype: ReductionIoDType,
    pred: &str,
) {
    if dtype == ReductionIoDType::F32 {
        for dst in dsts {
            body.emit(Line::scalar(Alu::MovF32, dst, [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        }
        match dsts.len() {
            1 => body.emit(Line::guarded(pred, false, Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec![ins::Reg::from(&dsts[0].to_string()[..])], addr: ins::Addr::from("%rd_ptr") })),
            2 => body.emit(Line::guarded(pred, false, Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec![ins::Reg::from(&dsts[0].to_string()[..]), ins::Reg::from(&dsts[1].to_string()[..])], addr: ins::Addr::from("%rd_ptr") })),
            4 => body.emit(Line::guarded(pred, false, Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec![ins::Reg::from(&dsts[0].to_string()[..]), ins::Reg::from(&dsts[1].to_string()[..]), ins::Reg::from(&dsts[2].to_string()[..]), ins::Reg::from(&dsts[3].to_string()[..])], addr: ins::Addr::from("%rd_ptr") })),
            _ => {
                body.emit(Line::guarded(pred, false, Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec![ins::Reg::from(&dsts[0].to_string()[..]), ins::Reg::from(&dsts[1].to_string()[..]), ins::Reg::from(&dsts[2].to_string()[..]), ins::Reg::from(&dsts[3].to_string()[..])], addr: ins::Addr::from("%rd_ptr") }));
                body.emit(Line::guarded(pred, false, Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec![ins::Reg::from(&dsts[4].to_string()[..]), ins::Reg::from(&dsts[5].to_string()[..]), ins::Reg::from(&dsts[6].to_string()[..]), ins::Reg::from(&dsts[7].to_string()[..])], addr: ins::Addr { base: vreg_op("%rd_ptr"), offset: 16 } }));
            }
        }
        return;
    }
    emit_packed_lanes_fetch(body, words, dsts.len(), pred);
}

/// `dsts`, the fp32 values of the elements `emit_lanes_fetch` moved into `words`: a 16-bit word's two widened, an
/// fp32 transfer's already in place.
pub(super) fn emit_lanes_widen(body: &mut Vec<String>, words: &[&str], dsts: &[String], dtype: ReductionIoDType) {
    if dtype == ReductionIoDType::F32 {
        return;
    }
    for (word, pair) in words.iter().zip(dsts.chunks(2)) {
        emit_widened(body, word, &pair[0], pair.get(1), dtype);
    }
}

/// The fp32 values of a word of two 16-bit `dtype` elements, the low into `low` and the high into `high`
/// where given.
pub(super) fn emit_widened(body: &mut Vec<String>, word: &str, low: &str, high: Option<&String>, dtype: ReductionIoDType) {
    if dtype == ReductionIoDType::Bf16 {
        body.emit(Line::scalar(Alu::ShlB32, "%b_t", [vreg_op(word), imm(16)]));
        body.emit(Line::scalar(Alu::MovB32, low, [vreg_op("%b_t")]));
        if let Some(high) = high {
            body.emit(Line::scalar(Alu::AndB32, "%b_t", [vreg_op(word), ins::Operand::Imm(ins::Imm::Hex(0xffff0000))]));
            body.emit(Line::scalar(Alu::MovB32, high, [vreg_op("%b_t")]));
        }
    } else {
        body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%h0".into(), "%h1".into()], src: word.into() }));
        body.emit(Line::scalar(Alu::CvtF32F16, low, [vreg_op("%h0")]));
        if let Some(high) = high {
            body.emit(Line::scalar(Alu::CvtF32F16, high, [vreg_op("%h1")]));
        }
    }
}

/// Stores fp32 `srcs` (1, 2, 4 or 8) as adjacent `dtype` elements at `%rd_ptr` where `pred` holds, in one
/// transfer (or two 16-byte transfers for 8 fp32 elements), each rounded once to nearest.
pub(super) fn emit_lanes_store(body: &mut Vec<String>, srcs: &[String], dtype: ReductionIoDType, pred: &str) {
    let (narrow, pair) = match dtype {
        ReductionIoDType::F32 => {
            match srcs.len() {
                1 => body.emit(Line::guarded(pred, false, Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op(&srcs[0])], addr: ins::Addr::from("%rd_ptr") })),
                2 => body.emit(Line::guarded(pred, false, Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op(&srcs[0]), vreg_op(&srcs[1])], addr: ins::Addr::from("%rd_ptr") })),
                4 => body.emit(Line::guarded(pred, false, Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op(&srcs[0]), vreg_op(&srcs[1]), vreg_op(&srcs[2]), vreg_op(&srcs[3])], addr: ins::Addr::from("%rd_ptr") })),
                _ => {
                    body.emit(Line::guarded(pred, false, Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op(&srcs[0]), vreg_op(&srcs[1]), vreg_op(&srcs[2]), vreg_op(&srcs[3])], addr: ins::Addr::from("%rd_ptr") }));
                    body.emit(Line::guarded(pred, false, Typed::Store { space: ins::Space::Global, ty: PtxTy::F32, src: vec![vreg_op(&srcs[4]), vreg_op(&srcs[5]), vreg_op(&srcs[6]), vreg_op(&srcs[7])], addr: ins::Addr { base: vreg_op("%rd_ptr"), offset: 16 } }));
                }
            }
            return;
        }
        ReductionIoDType::Bf16 => ("bf16", "bf16x2"),
        ReductionIoDType::F16 => ("f16", "f16x2"),
    };
    match srcs.len() {
        1 => {
            body.push(format!("cvt.rn.{narrow}.f32 %h0, {};", srcs[0]));
            body.emit(Line::guarded(pred, false, Typed::Store { space: ins::Space::Global, ty: PtxTy::B16, src: vec![vreg_op("%h0")], addr: ins::Addr::from("%rd_ptr") }));
        }
        2 => {
            body.push(format!("cvt.rn.{pair}.f32 %b_v0, {}, {};", srcs[1], srcs[0]));
            body.emit(Line::guarded(pred, false, Typed::Store { space: ins::Space::Global, ty: PtxTy::B32, src: vec![vreg_op("%b_v0")], addr: ins::Addr::from("%rd_ptr") }));
        }
        4 => {
            body.push(format!("cvt.rn.{pair}.f32 %b_v0, {}, {};", srcs[1], srcs[0]));
            body.push(format!("cvt.rn.{pair}.f32 %b_v1, {}, {};", srcs[3], srcs[2]));
            body.emit(Line::guarded(pred, false, Typed::Store { space: ins::Space::Global, ty: PtxTy::B32, src: vec![vreg_op("%b_v0"), vreg_op("%b_v1")], addr: ins::Addr::from("%rd_ptr") }));
        }
        _ => {
            body.push(format!("cvt.rn.{pair}.f32 %b_v0, {}, {};", srcs[1], srcs[0]));
            body.push(format!("cvt.rn.{pair}.f32 %b_v1, {}, {};", srcs[3], srcs[2]));
            body.push(format!("cvt.rn.{pair}.f32 %b_v2, {}, {};", srcs[5], srcs[4]));
            body.push(format!("cvt.rn.{pair}.f32 %b_v3, {}, {};", srcs[7], srcs[6]));
            body.emit(Line::guarded(pred, false, Typed::Store { space: ins::Space::Global, ty: PtxTy::B32, src: vec![vreg_op("%b_v0"), vreg_op("%b_v1"), vreg_op("%b_v2"), vreg_op("%b_v3")], addr: ins::Addr::from("%rd_ptr") }));
        }
    }
}

/// `%rd_el`: element index `(%rd_row + tk) * stride + channel` for the first token of a turn.
pub(super) fn emit_turn_base_el(body: &mut Vec<String>, tk: &str, stride: u32, channel: &str) {
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_el", [vreg_op(tk)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_el", [vreg_op("%rd_el"), vreg_op("%rd_row")]));
    body.emit(Line::scalar(Alu::MadLoU64, "%rd_el", [vreg_op("%rd_el"), imm(stride as u64), vreg_op(channel)]));
}

/// `%rd_ptr`: byte address `base + %rd_el * eb`.
pub(super) fn emit_el_ptr(body: &mut Vec<String>, base: &str, eb: u32) {
    body.emit(Line::scalar(Alu::MadLoU64, "%rd_ptr", [vreg_op("%rd_el"), imm(eb as u64), vreg_op(base)]));
}

/// `%rd_ptr`: a `[B, T, stride]` tensor's element at the program's row (`%rd_row`, `b T`), token `t` (a u32
/// register) and `channel` (a u64 register), of `eb` bytes.
pub(super) fn emit_token_ptr(body: &mut Vec<String>, base: &str, t: &str, stride: u32, channel: &str, eb: u32) {
    emit_turn_base_el(body, t, stride, channel);
    emit_el_ptr(body, base, eb);
}

/// `%rd_ptr`: a `[B, T]` S32 mask's element at the program's row and token `t` (a u32 register).
pub(super) fn emit_mask_ptr(body: &mut Vec<String>, base: &str, t: &str) {
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_el", [vreg_op(t)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_el", [vreg_op("%rd_el"), vreg_op("%rd_row")]));
    body.emit(Line::scalar(Alu::MadLoU64, "%rd_ptr", [vreg_op("%rd_el"), imm(4), vreg_op(base)]));
}

/// A walk's per-channel register names, `{prefix}{v}_{index}` each of `vec` channels and `count` indices.
pub(super) fn lane_names(prefix: &str, vec: u32, count: u32) -> Vec<Vec<String>> {
    (0..vec).map(|v| (0..count).map(|i| format!("{prefix}{v}_{i}")).collect()).collect()
}

/// The `index`th name of each channel's (`lane_names`), a transfer's registers.
pub(super) fn at(names: &[Vec<String>], index: usize) -> Vec<String> {
    names.iter().map(|lane| lane[index].clone()).collect()
}

/// A lane kernel's register declarations: its own beside the transfers' 16-bit and word temporaries.
pub(super) fn lane_registers(pred: Vec<String>, u32_: Vec<String>, u64_: Vec<String>, f32_: Vec<String>) -> Vec<PtxRegDecl> {
    vec![
        PtxRegDecl::Named { ty: PtxType::Pred, names: pred },
        PtxRegDecl::named(PtxType::B16, &["%h0", "%h1"]),
        PtxRegDecl::named(PtxType::U16, &["%uh0"]),
        PtxRegDecl::named(PtxType::B32, &["%b_v0", "%b_v1", "%b_v2", "%b_v3", "%b_t", "%b_shfl_in", "%b_shfl_out"]),
        PtxRegDecl::Named { ty: PtxType::U32, names: u32_ },
        PtxRegDecl::Named { ty: PtxType::U64, names: u64_ },
        PtxRegDecl::Named { ty: PtxType::F32, names: f32_ },
    ]
}

/// The thread's fp32 lanes `regs` stored to (`store`) or loaded from the scratch at `ptr`, in one transfer and
/// unguarded: a lane past the piece's last channel (zero) as much as a live one, so the program's stores cover
/// its rows whole.
pub(super) fn emit_scratch_lanes(body: &mut Vec<String>, store: bool, ptr: &str, regs: &[String]) {
    let (width, list) = match regs.len() {
        1 => (String::new(), regs[0].clone()),
        n => (format!(".v{n}"), format!("{{{}}}", regs.join(", "))),
    };
    if store {
        body.push(format!("st.global{width}.f32 [{ptr}], {list};"));
    } else {
        body.push(format!("ld.global{width}.f32 {list}, [{ptr}];"));
    }
}

/// A lane kernel's launch facts: its products' dtype, its threads, its shared memory and whether it waits on the
/// launch before (PDL).
#[derive(Debug, Clone, Copy)]
pub(super) struct LaneLaunch {
    pub(super) dtype: MmaDType,
    pub(super) threads: u32,
    pub(super) smem_bytes: u32,
    pub(super) uses_pdl: bool,
}

/// Legalizes a lane kernel of `launch`: its plan, no PTX emitted (`finalize_planned_recurrence_kernel` certifies
/// its body). It issues no product: its ISA request is the smallest tile's.
pub(super) fn plan_lane_kernel(
    target_sm: TargetSm,
    facts: NvidiaTargetFacts,
    launch: LaneLaunch,
    kernel_name: String,
    params: Vec<PtxParam>,
    formal_abi: FormalKernelAbi,
) -> Result<PlannedRecurrenceKernel, RecurrencePlanError> {
    let legalize_req = IsaRequest {
        target_sm,
        mma_dtype: launch.dtype,
        tile_m: 16,
        tile_n: 8,
        tile_k: 16,
        stages: 1,
        smem_bytes: launch.smem_bytes,
        tmem_columns: 0,
        threads_per_block: launch.threads,
        cluster_ctas: 1,
        allow_nonportable_cluster: false,
        uses_tma: false,
        uses_mma: false,
        uses_cta_group_2: false,
        uses_clc: false,
        uses_pdl: launch.uses_pdl,
    };
    let isa_plan = legalize_recurrence_request(legalize_req, facts)?;
    Ok(PlannedRecurrenceKernel {
        target_sm,
        isa_plan,
        launch_plan: None,
        tmem_columns: 0,
        threads_per_block: launch.threads,
        formal_abi,
        kernel_name,
        params,
    })
}
