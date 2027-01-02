//! Block forward substitution shared by the standalone triangular solve and the fused WY kernel.

use crate::codegen::inst::{PtxStmt as Line, PtxInst as Typed, ScalarOp as Alu, self as ins, register as vreg_op, immediate as imm, EmitPtx as _};
use crate::codegen::ir::PtxType as PtxTy;
use super::chunk_bwd::THREADS;
use crate::codegen::ir::{PtxRegDecl, PtxType};

/// A column of a diagonal block lives in registers, as in FLA's 16-row subchunk solve.
const SOLVE_BLOCK: u32 = 16;

pub(super) fn registers(chunk: u32) -> [PtxRegDecl; 6] {
    // A lane owns a diagonal column or its share of the largest
    // off-diagonal square, whichever needs more registers.
    let side = chunk / 2;
    [
        PtxRegDecl::named(PtxType::Pred, &["%p_inv_live", "%p_inv_test"]),
        PtxRegDecl::named(PtxType::U32, &[
            "%r_inv_first", "%r_inv_k", "%r_inv_idx", "%r_inv_off", "%r_inv_ptr", "%r_inv_col",
            "%r_inv_left", "%r_inv_right", "%r_inv_dst",
        ]),
        PtxRegDecl::named(PtxType::F32, &["%f_inv_a", "%f_inv_sum"]),
        PtxRegDecl::bank(PtxType::F32, "%f_tcol", SOLVE_BLOCK.max(side * side / THREADS)),
        PtxRegDecl::bank(PtxType::F32, "%f_inv_r", 4),
        PtxRegDecl::bank(PtxType::F32, "%f_inv_l", 4),
    ]
}

/// Invert `I + A` in place over the strictly lower fp32 matrix at `a_addr`. Each caller assigns a
/// warpgroup to a chunk of 64 or 128 rows. On Hopper's split pipeline `tid` and `bar` are local to
/// the consumers. Publish the complete lower triangle, including the unit diagonal.
///
/// Invert the diagonal blocks in parallel, then merge adjacent pairs. If the two halves
/// already hold their inverses L and R, the lower left block B becomes -R (B L).
/// Each level replaces half as many blocks, twice as wide, using the full warpgroup.
pub(super) fn emit(body: &mut Vec<Line>, c: u32, a_addr: &str, tid: &str, bar: &Typed) {
    let b = SOLVE_BLOCK;
    let held: [String; SOLVE_BLOCK as usize] = std::array::from_fn(|r| format!("%f_tcol{r}"));
    body.emit(Line::instruction(bar.clone()));
    let row = c * 4;
    // The diagonal blocks: thread `tid < c` the column `tid` of its block (`%r_inv_first` the block's first row, `%r_inv_k` the
    // column within it).
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_inv_live", [vreg_op(tid), imm(c as u64)]));
    body.emit(Line::guarded("%p_inv_live", true, Typed::Bra { target: "L_INV_DIAG_W".into() }));
    body.emit(Line::scalar(Alu::AndB32, "%r_inv_first", [vreg_op(tid), ins::Operand::Imm(ins::Imm::Hex((!(b - 1)).into()))]));
    body.emit(Line::scalar(Alu::AndB32, "%r_inv_k", [vreg_op(tid), imm((b - 1) as u64)]));
    body.emit(Line::scalar(Alu::MulLoU32, "%r_inv_idx", [vreg_op("%r_inv_first"), imm(((c + 1) * 4) as u64)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_inv_ptr", [vreg_op(a_addr), vreg_op("%r_inv_idx")]));
    for (k, value) in held.iter().enumerate() {
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_inv_test", [vreg_op("%r_inv_k"), imm(k as u64)]));
        body.emit(Line::scalar(Alu::SelpF32, value, [ins::Operand::Imm(ins::Imm::F32(0x3F800000)), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_inv_test")]));
    }
    let accumulate = |body: &mut Vec<Line>, index: usize, coefficient: &str| {
        let value = vreg_op(&held[index]);
        body.emit(if index == 0 {
            Line::scalar(Alu::MulF32, "%f_inv_sum", [vreg_op(coefficient), value])
        } else {
            Line::scalar(Alu::FmaF32, "%f_inv_sum", [vreg_op(coefficient), value, vreg_op("%f_inv_sum")])
        });
    };
    for r in 1..b {
        let mut k = 0u32;
        while k + 4 <= r {
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_inv_l0".into(), "%f_inv_l1".into(), "%f_inv_l2".into(), "%f_inv_l3".into()], addr: ins::Addr { base: vreg_op("%r_inv_ptr"), offset: (r * row + k * 4) as i64 } }));
            for lane in 0..4u32 {
                let idx = (k + lane) as usize;
                accumulate(body, idx, &format!("%f_inv_l{lane}"));
            }
            k += 4;
        }
        while k < r {
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_inv_a".into()], addr: ins::Addr { base: vreg_op("%r_inv_ptr"), offset: (r * row + k * 4) as i64 } }));
            accumulate(body, k as usize, "%f_inv_a");
            k += 1;
        }
        body.emit(Line::scalar(Alu::NegF32, "%f_inv_sum", [vreg_op("%f_inv_sum")]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_inv_test", [vreg_op("%r_inv_k"), imm(r as u64)]));
        body.emit(Line::scalar(Alu::SelpF32, &held[r as usize], [vreg_op("%f_inv_sum"), vreg_op(&held[r as usize]), vreg_op("%p_inv_test")]));
    }
    body.emit(Line::Label("L_INV_DIAG_W".into()));
    // Written once every thread of the block has read the rows it replaces.
    body.emit(Line::instruction(bar.clone()));
    body.emit(Line::guarded("%p_inv_live", true, Typed::Bra { target: "L_INV_DIAG_S".into() }));
    body.emit(Line::scalar(Alu::MadLoU32, "%r_inv_idx", [vreg_op("%r_inv_first"), imm(c as u64), vreg_op(tid)]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_inv_off", [vreg_op("%r_inv_idx"), imm(2)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_inv_col", [vreg_op(a_addr), vreg_op("%r_inv_off")]));
    for (r, value) in held.iter().enumerate() {
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op(value)], addr: ins::Addr { base: vreg_op("%r_inv_col"), offset: (r as u32 * row) as i64 } }));
    }
    body.emit(Line::Label("L_INV_DIAG_S".into()));
    body.emit(Line::instruction(bar.clone()));
    let mut side = b;
    while side < c {
        merge_pairs(body, c, side, a_addr, tid, bar);
        side *= 2;
    }
}

/// Every level covers c / 2 columns across all its pairs. Split a
/// column into as many row strips as there are workers per column.
/// Consecutive lanes read consecutive right-hand columns and share
/// their left-hand rows. Each product fits the entire result in
/// registers until the last read of the block it replaces.
fn merge_pairs(body: &mut Vec<Line>, c: u32, side: u32, base: &str, tid: &str, bar: &Typed) {
    let owners = THREADS / (c / 2);
    let rows = side / owners;
    let pitch = c * 4;
    let pair_lanes = side * owners;

    // Local coordinates within a pair of diagonal blocks. The destination
    // is a vertical strip of B starting at (side + strip * rows, column).
    body.emit(Line::scalar(Alu::ShrU32, "%r_inv_first", [vreg_op(tid), imm(pair_lanes.trailing_zeros() as u64)]));
    body.emit(Line::scalar(Alu::MadLoU32, "%r_inv_ptr", [vreg_op("%r_inv_first"), imm((2 * side * (c + 1) * 4) as u64), vreg_op(base)]));
    body.emit(Line::scalar(Alu::AndB32, "%r_inv_col", [vreg_op(tid), imm((side - 1) as u64)]));
    body.emit(Line::scalar(Alu::MadLoU32, "%r_inv_col", [vreg_op("%r_inv_col"), imm(4), vreg_op("%r_inv_ptr")]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_inv_idx", [vreg_op(tid), imm(side.trailing_zeros() as u64)]));
    body.emit(Line::scalar(Alu::AndB32, "%r_inv_idx", [vreg_op("%r_inv_idx"), imm((owners - 1) as u64)]));
    body.emit(Line::scalar(Alu::MadLoU32, "%r_inv_off", [vreg_op("%r_inv_idx"), imm((rows * pitch) as u64), imm((side * pitch) as u64)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_inv_ptr", [vreg_op("%r_inv_ptr"), vreg_op("%r_inv_off")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_inv_dst", [vreg_op("%r_inv_col"), vreg_op("%r_inv_off")]));
    debug_assert!(rows >= 4 && rows.is_multiple_of(4));
    for negate in [false, true] {
        let (step, left, right) = if negate { ("RBL", side * 4, side * pitch) } else { ("BL", 0, 0) };
        let label = format!("L_INV_{side}_{step}");
        body.emit(Line::scalar(Alu::AddU32, "%r_inv_left", [vreg_op("%r_inv_ptr"), imm(left as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_inv_right", [vreg_op("%r_inv_col"), imm(right as u64)]));
        for r in 0..rows {
            body.emit(Line::scalar(Alu::MovF32, &format!("%f_tcol{r}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        }
        body.emit(Line::scalar(Alu::MovU32, "%r_inv_k", [imm(0)]));
        if negate {
            // `R` is lower triangular: strip `s` only reads `k < (s + 1) * rows` (multiple of 4;
            // divergence-free at `side == 32`, and halves warp 0's iterations at `side == 16`).
            body.emit(Line::scalar(Alu::AddU32, "%r_inv_first", [vreg_op("%r_inv_idx"), imm(1)]));
            body.emit(Line::scalar(Alu::MulLoU32, "%r_inv_first", [vreg_op("%r_inv_first"), imm(rows as u64)]));
        }
        body.emit(Line::Label(label.to_string()));
        // Four adjacent reduction terms from each row share one aligned
        // load. The upper triangle of each diagonal inverse is zero.
        for k in 0..4 {
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec![format!("%f_inv_r{k}").into()], addr: ins::Addr { base: vreg_op("%r_inv_right"), offset: (k * pitch) as i64 } }));
        }
        for r in 0..rows {
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_inv_l0".into(), "%f_inv_l1".into(), "%f_inv_l2".into(), "%f_inv_l3".into()], addr: ins::Addr { base: vreg_op("%r_inv_left"), offset: (r * pitch) as i64 } }));
            for k in 0..4 {
                body.emit(Line::scalar(Alu::FmaF32, &format!("%f_tcol{r}"), [vreg_op(&format!("%f_inv_l{k}")), vreg_op(&format!("%f_inv_r{k}")), vreg_op(&format!("%f_tcol{r}"))]));
            }
        }
        let limit = if negate { vreg_op("%r_inv_first") } else { imm(side.into()) };
        for (dst, stride) in [("%r_inv_left", 16), ("%r_inv_right", 4 * pitch), ("%r_inv_k", 4)] {
            body.emit(Line::scalar(Alu::AddU32, dst, [vreg_op(dst), imm(stride.into())]));
        }
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_inv_test", [vreg_op("%r_inv_k"), limit]));
        body.emit(Line::guarded("%p_inv_test", false, Typed::Bra { target: label }));
        body.emit(Line::instruction(bar.clone()));
        for r in 0..rows {
            if negate {
                body.emit(Line::scalar(Alu::NegF32, &format!("%f_tcol{r}"), [vreg_op(&format!("%f_tcol{r}"))]));
            }
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op(&format!("%f_tcol{r}"))], addr: ins::Addr { base: vreg_op("%r_inv_dst"), offset: (r * pitch) as i64 } }));
        }
        body.emit(Line::instruction(bar.clone()));
    }
}
