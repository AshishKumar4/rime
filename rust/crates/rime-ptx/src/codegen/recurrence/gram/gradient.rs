//! Backward relative-exponent contractions (`dQ`/`dK` and `dG`) for keywise decay.

use crate::codegen::inst::{PtxStmt as Line, PtxInst as Typed, ScalarOp as Alu, self as ins, register as vreg_op, immediate as imm, EmitPtx as _};
use crate::codegen::ir::PtxType as PtxTy;
use crate::codegen::cute::{
    CopyAtom, MmaAtom, MmaOperandType, MmaSyncScale, SwizzleMode, WgmmaA, emit_ldmatrix,
    emit_mma_sync_atom, emit_smem_desc_base, emit_wgmma_atom, emit_wgmma_commit, emit_wgmma_fence,
    emit_wgmma_wait, smem_desc_template,
};
use crate::codegen::ir::MmaDType;
use crate::codegen::legalize::ProductPath;

use super::super::chunk_bwd::{
    ChunkReadout, ChunkRecurrenceBwdSpec, emit_f32_swizzle_off, emit_pack_quad,
    emit_query_exponent, emit_readout_mask, emit_tile_addr, emit_unpack_16_to_f32,
};
use super::super::heads::{
    CHUNK, documents_within, emit_document_end_row, emit_document_first_row, emit_row_address,
    token_stride,
};
use super::super::lanes::emit_exchange;
use super::{multiply_fragments, pack_instruction};

/// Shared-memory offsets enabling tensor-core (`wgmma.m64n16k16` on Hopper, `ldmatrix.x4` +
/// `mma.sync.m16n8k16` on Blackwell/Ampere/Ada) off-diagonal contractions for a full 64-key BF16
/// stripe (`zero` scalar `dS`/`Q`/`K` SMEM loads and `zero` `C7511`).
#[derive(Clone, Copy)]
pub(in crate::codegen::recurrence) struct OffDiagTc {
    pub family: ProductPath,
    /// `[64, 64]` BF16 swizzled score/adjoint matrix (`%r_s16_addr` in Solve, spare in Readout).
    pub ds16_off: u32,
    /// `4 × [16, 64]` BF16 swizzled staging buffer for scaled `K`/`Q` sub-chunks.
    pub scratch_off: u32,
    /// Row stride in BF16 elements of `scratch_off` (`64` when contiguous 8 KiB / B128 atom-0,
    /// or `dk_pad` when reusing consumed columns `0..64` of a row-major `[64, dk_pad]` tile).
    pub scratch_pitch: u32,
    /// `[48, 64]` FP32 row-major buffer for `dK_off` in Solve (unused in Readout, which uses `%r_dk_addr`).
    pub col_off: u32,
}

impl OffDiagTc {
    pub(in crate::codegen::recurrence) const fn acc_regs(self) -> u32 {
        match self.family {
            ProductPath::Wgmma => 32,
            _ => 8,
        }
    }
}

/// The readout's two partials add into fp32 dQ and dK. The solve multiplies the reads'
/// partial by the current row's scale before adding it, then returns both sides and dG.
#[derive(Clone, Copy)]
pub(in crate::codegen::recurrence) enum Gradient {
    Readout { width: u32 },
    Solve { offset: u32, stripe: u32, pitch: u32 },
}

// No tensor product is live during these sums. Borrow its accumulator registers in groups
// of four so each visit to a pair shares the same mask, score and row addresses.
type Quad = [&'static str; 4];
const G: Quad = ["%f_c0", "%f_c1", "%f_c2", "%f_c3"];
const GQ: Quad = ["%f_c4", "%f_c5", "%f_c6", "%f_c7"];
const OTHER: Quad = ["%f_c8", "%f_c9", "%f_c10", "%f_c11"];
const KEY: Quad = ["%f_c12", "%f_c13", "%f_c14", "%f_c15"];
const ROW: Quad = ["%f_c16", "%f_c17", "%f_c18", "%f_c19"];
const COLUMN: Quad = ["%f_c20", "%f_c21", "%f_c22", "%f_c23"];
const PART: Quad = ["%f_c24", "%f_c25", "%f_c26", "%f_c27"];

const SCALE: Quad = ["%f_pair0", "%f_pair1", "%f_pair2", "%f_pair3"];
const ACC: Quad = ["%f_pair4", "%f_pair5", "%f_pair6", "%f_pair7"];
const OWN_LEFT: Quad = ["%f_pair8", "%f_pair9", "%f_pair10", "%f_pair11"];
const OWN_RIGHT: Quad = ["%f_pair12", "%f_pair13", "%f_pair14", "%f_pair15"];

/// Broadcasts a 4-float quad from warp lane `lane_reg` into `dst` via `shfl.sync.idx.b32`.
fn shfl_quad(body: &mut Vec<Line>, src: Quad, dst: Quad, lane_reg: &str) {
    for (s, d) in src.into_iter().zip(dst) {
        body.emit(Line::scalar(Alu::MovB32, "%b_shfl_in", [vreg_op(s)]));
        body.emit(Line::instruction(Typed::Shfl { mode: ins::ShflMode::Idx, dst: "%b_shfl_out".into(), src: "%b_shfl_in".into(), lane: vreg_op(lane_reg), limit: imm(31), mask: ins::Operand::Imm(ins::Imm::Hex(0xffffffff)) }));
        body.emit(Line::scalar(Alu::MovB32, d, [vreg_op("%b_shfl_out")]));
    }
}

/// Factors a `2*size × 2*size` diagonal block's off-diagonal `size × size` quadrant (`size` = 8 or 4)
/// across the 16 lanes owning the 16 tokens for the same 4 keys: each lane computes its 4 `ex2`
/// factors ONCE, broadcasts its scaled token via `shfl.sync.idx.b32`, and accumulates all `size`
/// partners in full FP32 with zero SMEM `g`/`Q`/`K` loads.
#[allow(clippy::too_many_arguments)]
fn emit_cross_pull(
    body: &mut Vec<Line>,
    block: &GradientTile<'_>,
    size: u32,
    same_side: bool,
    own_right: Quad,
    pow: Alu,
) {
    if matches!(block.readout, ChunkReadout::Apart { ranks } if ranks >= 2 * size) {
        return;
    }
    let docs = documents_within(block.spec);
    let before = block.before;
    if size == 8 {
        body.emit(Line::scalar(Alu::AddU32, "%r_anchor", [vreg_op("%r_tile_y"), imm(7)]));
        body.emit(Line::scalar(Alu::AndB32, "%r_dc", [vreg_op("%r_lane"), imm(2)]));
        body.emit(Line::scalar(Alu::OrB32, "%r_dc", [vreg_op("%r_dc"), imm(28)]));
        body.emit(Line::scalar(Alu::SetpNeU32, "%p_pair0", [vreg_op("%r_bit"), imm(0)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_dend", [vreg_op("%r_tile_y"), imm(8)]));
        body.emit(Line::scalar(Alu::SelpU32, "%r_dend", [vreg_op("%r_tile_y"), vreg_op("%r_dend"), vreg_op("%p_pair0")]));
        body.emit(Line::scalar(Alu::AndB32, "%r_quad_x", [vreg_op("%r_lane"), imm(3)]));
        body.emit(Line::scalar(Alu::XorB32, "%r_quad_x", [vreg_op("%r_quad_x"), imm(1)]));
    } else {
        body.emit(Line::scalar(Alu::MadLoU32, "%r_j", [vreg_op("%r_bit"), imm(8), vreg_op("%r_tile_y")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_anchor", [vreg_op("%r_j"), imm(3)]));
        body.emit(Line::scalar(Alu::AndB32, "%r_dc", [vreg_op("%r_lane"), imm(3)]));
        body.emit(Line::scalar(Alu::OrB32, "%r_dc", [vreg_op("%r_dc"), imm(12)]));
        body.emit(Line::scalar(Alu::AndB32, "%r_lc", [vreg_op("%r_quad_y"), imm(4)]));
        body.emit(Line::scalar(Alu::SetpNeU32, "%p_pair0", [vreg_op("%r_lc"), imm(0)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_dend", [vreg_op("%r_j"), imm(4)]));
        body.emit(Line::scalar(Alu::SelpU32, "%r_dend", [vreg_op("%r_j"), vreg_op("%r_dend"), vreg_op("%p_pair0")]));
        body.emit(Line::scalar(Alu::AndB32, "%r_quad_x", [vreg_op("%r_lane"), imm(3)]));
        body.emit(Line::scalar(Alu::OrB32, "%r_lc", [vreg_op("%r_quad_x"), imm(16)]));
        body.emit(Line::scalar(Alu::SelpU32, "%r_quad_x", [vreg_op("%r_quad_x"), vreg_op("%r_lc"), vreg_op("%p_pair0")]));
    }
    shfl_quad(body, G, OTHER, "%r_dc");
    if docs {
        emit_document_first_row(body, "%r_dfirst", "%r_lr");
        body.emit(Line::scalar(Alu::SetpLeU32, "%p_pair1", [vreg_op("%r_dfirst"), vreg_op("%r_anchor")]));
        emit_document_first_row(body, "%r_dfirst", "%r_anchor");
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_pair2", [vreg_op("%r_lr"), vreg_op("%r_dfirst")]));
        body.emit(Line::scalar(Alu::AndPred, "%p_pair1", [vreg_op("%p_pair1"), vreg_op("%p_pair0")]));
        body.emit(Line::scalar(Alu::NotPred, "%p_in", [vreg_op("%p_pair0")]));
        body.emit(Line::scalar(Alu::AndPred, "%p_pair2", [vreg_op("%p_pair2"), vreg_op("%p_in")]));
        body.emit(Line::scalar(Alu::OrPred, "%p_pair1", [vreg_op("%p_pair1"), vreg_op("%p_pair2")]));
    }
    for d in 0..4 {
        let own_g = if before {
            body.emit(Line::scalar(Alu::SelpF32, "%f_dg", [vreg_op(GQ[d]), vreg_op(G[d]), vreg_op("%p_pair0")]));
            "%f_dg"
        } else {
            G[d]
        };
        body.emit(Line::scalar(Alu::SubF32, "%f_dg", [vreg_op(own_g), vreg_op(OTHER[d])]));
        body.emit(Line::guarded("%p_pair0", true, Typed::Scalar { op: Alu::NegF32, dst: "%f_dg".into(), srcs: vec![vreg_op("%f_dg")] }));
        if docs {
            body.emit(Line::scalar(Alu::SelpF32, "%f_dg", [vreg_op("%f_dg"), ins::Operand::Imm(ins::Imm::F32(0xFF800000)), vreg_op("%p_pair1")]));
        }
        body.emit(Line::scalar(pow, SCALE[d], [vreg_op("%f_dg")]));
        let tok = if same_side {
            OWN_LEFT[d]
        } else {
            body.emit(Line::scalar(Alu::SelpF32, "%f_tmp", [vreg_op(OWN_LEFT[d]), vreg_op(own_right[d]), vreg_op("%p_pair0")]));
            "%f_tmp"
        };
        if docs {
            body.emit(Line::scalar(Alu::SelpF32, "%f_tmp", [vreg_op(tok), ins::Operand::Imm(ins::Imm::F32(0)), vreg_op("%p_pair1")]));
            body.emit(Line::scalar(Alu::MulF32, KEY[d], [vreg_op("%f_tmp"), vreg_op(SCALE[d])]));
        } else {
            body.emit(Line::scalar(Alu::MulF32, KEY[d], [vreg_op(tok), vreg_op(SCALE[d])]));
        }
        body.emit(Line::scalar(Alu::MovF32, ACC[d], [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    }
    for k in 0..size {
        body.emit(Line::scalar(Alu::AddU32, "%r_j", [vreg_op("%r_dend"), imm(k as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_dc", [vreg_op("%r_quad_x"), imm((4 * k) as u64)]));
        shfl_quad(body, KEY, PART, "%r_dc");
        body.emit(Line::scalar(Alu::SelpU32, "%r_anchor", [vreg_op("%r_lr"), vreg_op("%r_j"), vreg_op("%p_pair0")]));
        body.emit(Line::scalar(Alu::SelpU32, "%r_lc", [vreg_op("%r_j"), vreg_op("%r_lr"), vreg_op("%p_pair0")]));
        block.score(body, "%r_anchor", "%r_lc", "%f_tmp", false);
        for d in 0..4 {
            body.emit(Line::scalar(Alu::FmaF32, ACC[d], [vreg_op("%f_tmp"), vreg_op(PART[d]), vreg_op(ACC[d])]));
        }
    }
    for d in 0..4 {
        body.emit(Line::guarded("%p_pair0", false, Typed::Scalar { op: Alu::FmaF32, dst: ins::Reg::from(&ROW[d].to_string()[..]), srcs: vec![vreg_op(ACC[d]), vreg_op(SCALE[d]), vreg_op(ROW[d])] }));
        body.emit(Line::guarded("%p_pair0", true, Typed::Scalar { op: Alu::FmaF32, dst: ins::Reg::from(&COLUMN[d].to_string()[..]), srcs: vec![vreg_op(ACC[d]), vreg_op(SCALE[d]), vreg_op(COLUMN[d])] }));
    }
}

/// Four contiguous token elements at the shared address, widened to fp32.
pub(in crate::codegen::recurrence) fn load_quad(body: &mut Vec<Line>, values: Quad, dtype: MmaDType) {
    if dtype == MmaDType::Tf32 {
        body.emit(Line::instruction(Typed::read(ins::Space::Shared, PtxTy::F32, "%r_saddr", &values)));
        return;
    }
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::B32, dst: vec!["%r_pk0".into(), "%r_pk1".into()], addr: ins::Addr::from("%r_saddr") }));
    for (pair, &[low, high]) in values.as_chunks::<2>().0.iter().enumerate() {
        body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%h0".into(), "%h1".into()], src: format!("%r_pk{pair}").into() }));
        emit_unpack_16_to_f32(body, low, dtype);
        body.emit(Line::scalar(Alu::MovB16, "%h0", [vreg_op("%h1")]));
        emit_unpack_16_to_f32(body, high, dtype);
    }
}

fn exponents(body: &mut Vec<Line>, row: &str, width: u32, dest: Quad, readout: ChunkReadout) {
    emit_query_exponent(body, readout, vreg_op(row), Some(("%r_d", width, false)), &dest, "%r_saddr");
}

/// A warp owns 16 tokens by eight keys. For the reads' gradient it
/// contracts all earlier blocks, for the writes' all later ones. The
/// exponent at the boundary factors out of the whole contraction.
struct GradientTile<'a> {
    tag: &'a str,
    gradient: Gradient,
    spec: ChunkRecurrenceBwdSpec,
    core: bool,
    width: u32,
    pitch: u32,
    before: bool,
    readout: ChunkReadout,
}

impl GradientTile<'_> {
    fn solve_address(&self, body: &mut Vec<Line>, i: &str, j: &str) {
        body.emit(Line::scalar(Alu::ShlB32, "%r_lcb", [vreg_op(j), imm(1)]));
        emit_tile_addr(body, self.core, "%r_s16_addr", i, "%r_lcb", CHUNK, CHUNK * 2);
    }

    /// The solve already masked and rounded dS when it stored the Gram.
    /// Keep the packed word for consecutive columns. For its transpose
    /// the two halves come from adjacent rows of the physical tile.
    fn solve_pair(&self, body: &mut Vec<Line>, column: bool, slot: u32) {
        if column {
            for element in 0..2 {
                body.emit(Line::scalar(Alu::AddU32, "%r_lc", [vreg_op("%r_quad_x"), imm(element as u64)]));
                self.solve_address(body, "%r_lc", "%r_lr");
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::B16, dst: vec![format!("%h{element}").into()], addr: ins::Addr::from("%r_saddr") }));
            }
            body.emit(Line::instruction(Typed::Pack { wide: false, dst: format!("%b_piece{slot}").into(), srcs: vec!["%h0".into(), "%h1".into()] }));
        } else {
            self.solve_address(body, "%r_lr", "%r_quad_x");
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::B32, dst: vec![format!("%b_piece{slot}").into()], addr: ins::Addr::from("%r_saddr") }));
        }
    }

    fn score(&self, body: &mut Vec<Line>, i: &str, j: &str, dst: &str, pair: bool) {
        match self.gradient {
            Gradient::Readout { .. } => {
                emit_f32_swizzle_off(body, "%r_saddr", "%r_ds_addr", i, j, CHUNK);
                if pair {
                    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec![dst.into(), "%f_left1".into()], addr: ins::Addr::from("%r_saddr") }));
                } else {
                    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec![dst.into()], addr: ins::Addr::from("%r_saddr") }));
                }
            }
            Gradient::Solve { .. } => {
                self.solve_address(body, i, j);
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::B16, dst: vec!["%h0".into()], addr: ins::Addr::from("%r_saddr") }));
                emit_unpack_16_to_f32(body, dst, self.spec.req.dtype);
            }
        }
    }

    fn product(&self, body: &mut Vec<Line>, column: bool, side: &str) {
        let req = self.spec.req;
        let pack = pack_instruction(req.dtype);
        let pow = Alu::ex2(req.accurate);
        let docs = documents_within(self.spec);
        let tag = format!("{}_{}", self.tag, if column { "LATER" } else { "EARLIER" });
        for i in 0..4 {
            body.emit(Line::scalar(Alu::MovF32, &format!("%f_pair{i}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        }
        if column {
            body.emit(Line::scalar(Alu::AddU32, "%r_j", [vreg_op("%r_tile_y"), imm(16)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_anchor", [vreg_op("%r_tile_y"), imm(15)]));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_in", [vreg_op("%r_j"), imm(CHUNK as u64)]));
        } else {
            body.emit(Line::scalar(Alu::MovU32, "%r_j", [imm(0)]));
            body.emit(Line::scalar(Alu::SubU32, "%r_anchor", [vreg_op("%r_tile_y"), imm(1)]));
            body.emit(Line::scalar(Alu::SetpEqU32, "%p_in", [vreg_op("%r_tile_y"), imm(0)]));
        }
        body.emit(Line::guarded("%p_in", false, Typed::Bra { target: format!("L_{tag}_ZERO") }));
        body.emit(Line::scalar(Alu::AddU32, "%r_dc", [vreg_op("%r_tile_x"), vreg_op("%r_quad_y")]));
        let log = |body: &mut Vec<Line>, row, dst| {
            emit_query_exponent(body, ChunkReadout::After, vreg_op(row), Some(("%r_dc", self.width, false)), &[dst], "%r_saddr");
        };
        log(body, "%r_anchor", "%f_rg0");
        if docs && !column {
            emit_document_first_row(body, "%r_dfirst1", "%r_anchor");
        }
        body.emit(Line::Label(format!("L_{tag}")));
        if matches!(self.readout, ChunkReadout::Apart { .. }) {
            let (i, j) = if column { ("%r_j", "%r_tile_y") } else { ("%r_tile_y", "%r_j") };
            emit_readout_mask(body, self.readout, "%p_in", j, i);
            body.emit(Line::guarded("%p_in", true, Typed::Bra { target: format!("L_{tag}_ADVANCE") }));
        }
        // A is dS (or its transpose). A raw readout score is a sum of
        // value products: keep its exponent range through the contraction
        // and use TF32's ten fraction bits where the tokens are f16.
        let wide_score = matches!(self.gradient, Gradient::Readout { .. }) && req.dtype == MmaDType::F16;
        let ty = if wide_score { MmaDType::Tf32 } else { req.dtype };
        let elements = if wide_score { 1 } else { 2 };
        let fill = |body: &mut Vec<Line>, slot, value| {
            if wide_score {
                let word = format!("%b_piece{slot}");
                body.emit(Line::scalar(Alu::MovB32, &word, [vreg_op(&format!("{value}0"))]));
                crate::codegen::cute::mma::emit_tf32_nearest(body, &[&word]);
            } else {
                body.emit(Line::scalar(pack, &format!("%b_piece{slot}"), [vreg_op(&format!("{value}1")), vreg_op(&format!("{value}0"))]));
            }
        };
        for step in 0..2 / elements {
            for half in 0..2 {
                let offset = (2 * step + half) * 4 * elements;
                body.emit(Line::scalar(Alu::AddU32, "%r_quad_x", [vreg_op("%r_j"), imm(offset as u64)]));
                if wide_score {
                    body.emit(Line::scalar(Alu::ShrU32, "%r_idx", [vreg_op("%r_part"), imm(1)]));
                    body.emit(Line::scalar(Alu::AddU32, "%r_quad_x", [vreg_op("%r_quad_x"), vreg_op("%r_idx")]));
                } else {
                    body.emit(Line::scalar(Alu::AddU32, "%r_quad_x", [vreg_op("%r_quad_x"), vreg_op("%r_part")]));
                }
                for element in 0..elements {
                    body.emit(Line::scalar(Alu::AddU32, "%r_lr", [vreg_op("%r_quad_x"), imm(element as u64)]));
                    body.emit(Line::scalar(Alu::ShlB32, "%r_lcb", [vreg_op("%r_dc"), imm(1)]));
                    emit_tile_addr(body, self.core, side, "%r_lr", "%r_lcb", CHUNK, self.pitch * 2);
                    body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::B16, dst: vec!["%h0".into()], addr: ins::Addr::from("%r_saddr") }));
                    emit_unpack_16_to_f32(body, &format!("%f_right{element}"), req.dtype);
                    if docs {
                        if column {
                            emit_document_first_row(body, "%r_dfirst", "%r_lr");
                            body.emit(Line::scalar(Alu::SetpLeU32, "%p_doc", [vreg_op("%r_dfirst"), vreg_op("%r_anchor")]));
                        } else {
                            body.emit(Line::scalar(Alu::SetpGeU32, "%p_doc", [vreg_op("%r_lr"), vreg_op("%r_dfirst1")]));
                        }
                    }
                    if column && self.before {
                        body.emit(Line::scalar(Alu::SubU32, "%r_lr", [vreg_op("%r_lr"), imm(1)]));
                    }
                    log(body, "%r_lr", "%f_lg0");
                    let (hi, lo) = if column { ("%f_lg0", "%f_rg0") } else { ("%f_rg0", "%f_lg0") };
                    body.emit(Line::scalar(Alu::SubF32, "%f_dg", [vreg_op(hi), vreg_op(lo)]));
                    if docs {
                        body.emit(Line::scalar(Alu::SelpF32, "%f_dg", [vreg_op("%f_dg"), ins::Operand::Imm(ins::Imm::F32(0xFF800000)), vreg_op("%p_doc")]));
                    }
                    body.emit(Line::scalar(pow, "%f_dg", [vreg_op("%f_dg")]));
                    body.emit(Line::scalar(Alu::MulF32, &format!("%f_right{element}"), [vreg_op(&format!("%f_right{element}")), vreg_op("%f_dg")]));
                }
                fill(body, half + 4, "%f_right");
                for line in 0..2 {
                    let (i, j) = if column { ("%r_lc", "%r_lr") } else { ("%r_lr", "%r_lc") };
                    body.emit(Line::scalar(Alu::AddU32, "%r_lr", [vreg_op("%r_tile_y"), vreg_op("%r_quad_y")]));
                    if line != 0 {
                        body.emit(Line::scalar(Alu::AddU32, "%r_lr", [vreg_op("%r_lr"), imm(8)]));
                    }
                    let slot = 2 * half + line;
                    if matches!(self.gradient, Gradient::Solve { .. }) {
                        self.solve_pair(body, column, slot);
                        continue;
                    }
                    if docs && !column {
                        emit_document_first_row(body, "%r_dfirst", i);
                    }
                    for element in 0..elements {
                        body.emit(Line::scalar(Alu::AddU32, "%r_lc", [vreg_op("%r_quad_x"), imm(element as u64)]));
                        let dst = format!("%f_left{element}");
                        if column || element == 0 {
                            self.score(body, i, j, &dst, !column && elements == 2);
                        }
                        if docs {
                            if column {
                                emit_document_first_row(body, "%r_dfirst", i);
                            }
                            body.emit(Line::scalar(Alu::SetpGeU32, "%p_doc", [vreg_op(j), vreg_op("%r_dfirst")]));
                            body.emit(Line::scalar(Alu::SelpF32, &dst, [vreg_op(&dst), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_doc")]));
                        }
                    }
                    fill(body, slot, "%f_left");
                }
            }
            multiply_fragments(body, ty);
        }
        if matches!(self.readout, ChunkReadout::Apart { .. }) {
            body.emit(Line::Label(format!("L_{tag}_ADVANCE")));
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_j", [vreg_op("%r_j"), imm(16)]));
        let end = if column { imm(CHUNK.into()) } else { vreg_op("%r_tile_y") };
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_j"), end]));
        body.emit(Line::guarded("%p_in", false, Typed::Bra { target: format!("L_{tag}") }));
        body.emit(Line::Label(format!("L_{tag}_ZERO")));

        // The two lanes that own adjacent pairs exchange their other row.
        let sums = if column { COLUMN } else { ROW };
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_in", [vreg_op("%r_bit"), imm(0)]));
        for i in 0..2 {
            body.emit(Line::scalar(Alu::SelpF32, "%f_send", [vreg_op(&format!("%f_pair{}", i + 2)), vreg_op(&format!("%f_pair{i}")), vreg_op("%p_in")]));
            emit_exchange(body, "%f_send", "%f_tmp", 1);
            body.emit(Line::scalar(Alu::SelpF32, sums[i], [vreg_op(&format!("%f_pair{i}")), vreg_op("%f_tmp"), vreg_op("%p_in")]));
            body.emit(Line::scalar(Alu::SelpF32, sums[i + 2], [vreg_op("%f_tmp"), vreg_op(&format!("%f_pair{}", i + 2)), vreg_op("%p_in")]));
        }
        self.coordinates(body);
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_in", [vreg_op("%r_tile_y"), imm((if column { CHUNK - 16 } else { 0 }) as u64)]));
        body.emit(Line::guarded("%p_in", false, Typed::Bra { target: format!("L_{tag}_DONE") }));
        if docs {
            if column {
                emit_document_first_row(body, "%r_dfirst", "%r_anchor");
                body.emit(Line::scalar(Alu::SetpGeU32, "%p_doc", [vreg_op("%r_lr"), vreg_op("%r_dfirst")]));
            } else {
                emit_document_first_row(body, "%r_dfirst", "%r_lr");
                body.emit(Line::scalar(Alu::SetpLeU32, "%p_doc", [vreg_op("%r_dfirst"), vreg_op("%r_anchor")]));
            }
        }
        exponents(body, "%r_anchor", self.width, OTHER, ChunkReadout::After);
        let (hi, lo) = if column { (OTHER, G) } else { (if self.before { GQ } else { G }, OTHER) };
        for ((sum, a), b) in sums.into_iter().zip(hi).zip(lo) {
            body.emit(Line::scalar(Alu::SubF32, "%f_dg", [vreg_op(a), vreg_op(b)]));
            if docs {
                body.emit(Line::scalar(Alu::SelpF32, "%f_dg", [vreg_op("%f_dg"), ins::Operand::Imm(ins::Imm::F32(0xFF800000)), vreg_op("%p_doc")]));
            }
            body.emit(Line::scalar(pow, "%f_dg", [vreg_op("%f_dg")]));
            body.emit(Line::scalar(Alu::MulF32, sum, [vreg_op(sum), vreg_op("%f_dg")]));
        }
        body.emit(Line::Label(format!("L_{tag}_DONE")));
    }

    fn coordinates(&self, body: &mut Vec<Line>) {
        body.emit(Line::scalar(Alu::MadLoU32, "%r_lr", [vreg_op("%r_bit"), imm(8), vreg_op("%r_quad_y")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_lr", [vreg_op("%r_lr"), vreg_op("%r_tile_y")]));
        body.emit(Line::scalar(Alu::AndB32, "%r_d", [vreg_op("%r_part"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_d", [vreg_op("%r_d"), vreg_op("%r_tile_x")]));
    }
}
/// Tensor-core BF16 off-diagonal `16×16` sub-chunk contractions via `codegen::cute`: stages
/// `K[0..16s]` and `Q[16s..16s+16]` once per sub-chunk `s ∈ {1,2,3}` with vectorized loads into
/// `ho.scratch_off`, contracts via pipelined `wgmma.m64n16k16` (`%f_g16_0..31`) on Hopper or
/// `ldmatrix.x4` + `mma.sync.m16n8k16` (`%f_g16_0..7`) on Blackwell/Ampere/Ada, and drains
/// scaled partials directly into `dQ`/`dK` (or `F1`/`col_off`).
#[allow(clippy::too_many_arguments)]
fn emit_tc_offdiag(
    body: &mut Vec<Line>,
    spec: ChunkRecurrenceBwdSpec,
    core: bool,
    gradient: Gradient,
    ho: OffDiagTc,
    tag: &str,
    (offset, width, pitch): (u32, u32, u32),
    (left, right): (&str, &str),
    before: bool,
) {
    let req = spec.req;
    let docs = documents_within(spec);
    let pow = Alu::ex2(req.accurate);
    let is_solve = matches!(gradient, Gradient::Solve { .. });
    let is_hopper = ho.family == ProductPath::Wgmma;

    // 1. Prepare `ds16` (Readout packs FP32 `dS` -> BF16 swizzled once) or scale `F1 *= 2^g` + zero `col_off` (Solve).
    if !is_solve {
        body.emit(Line::scalar(Alu::AddU32, "%r_da", [vreg_op("%r_smem_base"), imm((ho.ds16_off) as u64)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_i", [vreg_op("%r_tid")]));
        body.emit(Line::Label(format!("L_{tag}_PDS")));
        body.emit(Line::scalar(Alu::ShrU32, "%r_lr", [vreg_op("%r_i"), imm(4)]));
        body.emit(Line::scalar(Alu::AndB32, "%r_lc", [vreg_op("%r_i"), imm(15)]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_lc", [vreg_op("%r_lc"), imm(2)]));
        emit_f32_swizzle_off(body, "%r_saddr", "%r_ds_addr", "%r_lr", "%r_lc", CHUNK);
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_c0".into(), "%f_c1".into(), "%f_c2".into(), "%f_c3".into()], addr: ins::Addr::from("%r_saddr") }));
        if docs {
            emit_document_first_row(body, "%r_dfirst", "%r_lr");
            for q in 0..4u32 {
                body.emit(Line::scalar(Alu::AddU32, "%r_dc", [vreg_op("%r_lc"), imm(q as u64)]));
                body.emit(Line::scalar(Alu::SetpGeU32, "%p_doc", [vreg_op("%r_dc"), vreg_op("%r_dfirst")]));
                body.emit(Line::scalar(Alu::SelpF32, &format!("%f_c{q}"), [vreg_op(&format!("%f_c{q}")), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_doc")]));
            }
        }
        emit_pack_quad(body, G, MmaDType::Bf16);
        body.emit(Line::scalar(Alu::ShlB32, "%r_lcb", [vreg_op("%r_lc"), imm(1)]));
        emit_tile_addr(body, core, "%r_da", "%r_lr", "%r_lcb", CHUNK, CHUNK * 2);
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B32, src: vec![vreg_op("%r_pk0"), vreg_op("%r_pk1")], addr: ins::Addr::from("%r_saddr") }));
        body.emit(Line::scalar(Alu::AddU32, "%r_i", [vreg_op("%r_i"), imm(128)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_i"), imm((CHUNK * CHUNK / 4) as u64)]));
        body.emit(Line::guarded("%p_in", false, Typed::Bra { target: format!("L_{tag}_PDS") }));
    } else {
        body.emit(Line::scalar(Alu::MovU32, "%r_i", [vreg_op("%r_tid")]));
        body.emit(Line::Label(format!("L_{tag}_SF1")));
        body.emit(Line::scalar(Alu::ShrU32, "%r_lr", [vreg_op("%r_i"), imm(4)]));
        body.emit(Line::scalar(Alu::AndB32, "%r_lc", [vreg_op("%r_i"), imm(15)]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_lc", [vreg_op("%r_lc"), imm(2)]));
        if offset == 0 {
            body.emit(Line::scalar(Alu::MovU32, "%r_dc", [vreg_op("%r_lc")]));
        } else {
            body.emit(Line::scalar(Alu::AddU32, "%r_dc", [vreg_op("%r_lc"), imm(offset as u64)]));
        }
        emit_query_exponent(body, ChunkReadout::After, vreg_op("%r_lr"), Some(("%r_dc", width, false)), &G, "%r_saddr");
        body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_i"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_f1_addr"), vreg_op("%r_soff")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_c4".into(), "%f_c5".into(), "%f_c6".into(), "%f_c7".into()], addr: ins::Addr::from("%r_saddr") }));
        for q in 0..4u32 {
            body.emit(Line::scalar(pow, "%f_dg", [vreg_op(&format!("%f_c{q}"))]));
            body.emit(Line::scalar(Alu::MulF32, &format!("%f_c{}", 4 + q), [vreg_op(&format!("%f_c{}", 4 + q)), vreg_op("%f_dg")]));
        }
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_c4"), vreg_op("%f_c5"), vreg_op("%f_c6"), vreg_op("%f_c7")], addr: ins::Addr::from("%r_saddr") }));
        body.emit(Line::scalar(Alu::AddU32, "%r_i", [vreg_op("%r_i"), imm(128)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_i"), imm((CHUNK * CHUNK / 4) as u64)]));
        body.emit(Line::guarded("%p_in", false, Typed::Bra { target: format!("L_{tag}_SF1") }));
        body.emit(Line::scalar(Alu::AddU32, "%r_da", [vreg_op("%r_smem_base"), imm((ho.col_off) as u64)]));
        body.emit(Line::scalar(Alu::MovF32, "%f_tmp", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_tid"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_da"), vreg_op("%r_soff")]));
        for q in 0..6u32 {
            let off = q * 2048;
            body.emit(Line::instruction(Typed::write(ins::Space::Shared, PtxTy::F32, ("%r_saddr", off), &["%f_tmp"; 4])));
        }
    }
    if is_hopper {
        body.emit(Line::instruction(Typed::ProxyFence { cluster: false }));
    }
    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));

    let wgmma_atom = MmaAtom::wgmma(MmaOperandType::Bf16, 16, 16);
    let tmpl_a = smem_desc_template(SwizzleMode::B128, 16, true, false);
    let tmpl_b_km = smem_desc_template(SwizzleMode::B128, CHUNK, false, false);
    let tmpl_b_mn = smem_desc_template(SwizzleMode::B128, CHUNK, true, false);

    // 2. For each sub-chunk `s ∈ {1, 2, 3}` (`row_s = 16 * s`, `anchor = 16 * s - 1`):
    //    stage `K[0..16s]` + `Q[row_s..row_s+16]` into `ho.scratch_off`, contract all `2*s`
    //    `64×16×16` tiles via `wgmma` (Hopper) or `ldmatrix.x4` + `mma.sync` (Blackwell/Ampere/Ada),
    //    and drain scaled `dQ`/`dK`.
    for s in 1..=3u32 {
        let row_s = s * 16;
        let anchor = row_s - 1;
        body.emit(Line::scalar(Alu::MovU32, "%r_anchor", [imm(anchor as u64)]));
        if docs {
            emit_document_first_row(body, "%r_dfirst1", "%r_anchor");
        }
        body.emit(Line::scalar(Alu::AndB32, "%r_quad_x", [vreg_op("%r_tid"), imm(15)]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_quad_x", [vreg_op("%r_quad_x"), imm(2)]));
        body.emit(Line::scalar(Alu::ShrU32, "%r_quad_y", [vreg_op("%r_tid"), imm(4)]));
        if offset == 0 {
            body.emit(Line::scalar(Alu::MovU32, "%r_dc", [vreg_op("%r_quad_x")]));
        } else {
            body.emit(Line::scalar(Alu::AddU32, "%r_dc", [vreg_op("%r_quad_x"), imm(offset as u64)]));
        }
        emit_query_exponent(body, ChunkReadout::After, vreg_op("%r_anchor"), Some(("%r_dc", width, false)), &G, "%r_saddr");

        let stage_16x64 = |body: &mut Vec<Line>, side_addr: &str, src_row_base: u32, slot: u32, is_key: bool| {
            let (base_off, phys_rows, scratch_bytes) = if ho.scratch_pitch == CHUNK {
                (ho.scratch_off + slot * 2048, 16, 128)
            } else {
                (ho.scratch_off, CHUNK, ho.scratch_pitch * 2)
            };
            body.emit(Line::scalar(Alu::AddU32, "%r_da", [vreg_op("%r_smem_base"), imm(base_off as u64)]));
            let g_ro = if !is_key && before { ChunkReadout::Before } else { ChunkReadout::After };
            for half in 0..2u32 {
                body.emit(Line::scalar(Alu::AddU32, "%r_dr", [vreg_op("%r_quad_y"), imm((half * 8) as u64)]));
                if src_row_base == 0 {
                    body.emit(Line::scalar(Alu::MovU32, "%r_lr", [vreg_op("%r_dr")]));
                } else {
                    body.emit(Line::scalar(Alu::AddU32, "%r_lr", [vreg_op("%r_dr"), imm(src_row_base as u64)]));
                }
                body.emit(Line::scalar(Alu::ShlB32, "%r_lcb", [vreg_op("%r_dc"), imm(1)]));
                emit_tile_addr(body, core, side_addr, "%r_lr", "%r_lcb", CHUNK, pitch * 2);
                load_quad(body, OTHER, MmaDType::Bf16);
                emit_query_exponent(body, g_ro, vreg_op("%r_lr"), Some(("%r_dc", width, false)), &KEY, "%r_saddr");
                if docs {
                    if is_key {
                        body.emit(Line::scalar(Alu::SetpGeU32, "%p_doc", [vreg_op("%r_lr"), vreg_op("%r_dfirst1")]));
                    } else {
                        emit_document_first_row(body, "%r_dfirst", "%r_lr");
                        body.emit(Line::scalar(Alu::SetpLeU32, "%p_doc", [vreg_op("%r_dfirst"), vreg_op("%r_anchor")]));
                    }
                }
                for q in 0..4usize {
                    let (hi, lo) = if is_key { (G[q], KEY[q]) } else { (KEY[q], G[q]) };
                    body.emit(Line::scalar(Alu::SubF32, "%f_dg", [vreg_op(hi), vreg_op(lo)]));
                    if docs {
                        body.emit(Line::scalar(Alu::SelpF32, "%f_dg", [vreg_op("%f_dg"), ins::Operand::Imm(ins::Imm::F32(0xFF800000)), vreg_op("%p_doc")]));
                    }
                    body.emit(Line::scalar(pow, "%f_dg", [vreg_op("%f_dg")]));
                    body.emit(Line::scalar(Alu::MulF32, OTHER[q], [vreg_op(OTHER[q]), vreg_op("%f_dg")]));
                    if docs {
                        body.emit(Line::scalar(Alu::SelpF32, OTHER[q], [vreg_op(OTHER[q]), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_doc")]));
                    }
                }
                emit_pack_quad(body, OTHER, MmaDType::Bf16);
                body.emit(Line::scalar(Alu::ShlB32, "%r_lcb", [vreg_op("%r_quad_x"), imm(1)]));
                if ho.scratch_pitch > CHUNK && slot > 0 {
                    body.emit(Line::scalar(Alu::AddU32, "%r_dr", [vreg_op("%r_dr"), imm((slot * 16) as u64)]));
                }
                emit_tile_addr(body, core, "%r_da", "%r_dr", "%r_lcb", phys_rows, scratch_bytes);
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B32, src: vec![vreg_op("%r_pk0"), vreg_op("%r_pk1")], addr: ins::Addr::from("%r_saddr") }));
            }
        };

        for j in 0..s {
            stage_16x64(body, right, j * 16, j, true);
        }
        stage_16x64(body, left, row_s, s, false);
        if is_hopper {
            body.emit(Line::instruction(Typed::ProxyFence { cluster: false }));
        }
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));

        // Drain scaled `dQ` (`%f_g16_0..7`) and `dK` using the two key dims owned by this lane
        // (`%r_row0`, `%r_row1`): both Hopper `wgmma.m64n16k16` and 4-warp `mma.sync.m16n8k16` share
        // the exact same per-lane accumulator ownership.
        let load_anchor_g = |body: &mut Vec<Line>| {
            for (d_reg, dst_g) in [("%r_row0", "%f_lg0"), ("%r_row1", "%f_lg1")] {
                let col_g = if offset == 0 {
                    d_reg
                } else {
                    body.emit(Line::scalar(Alu::AddU32, "%r_dc", [vreg_op(d_reg), imm(offset as u64)]));
                    "%r_dc"
                };
                emit_query_exponent(body, ChunkReadout::After, vreg_op("%r_anchor"), Some((col_g, width, false)), &[dst_g], "%r_saddr");
            }
        };
        let drain_16 = |body: &mut Vec<Line>, acc_base: u32, t_base: u32, is_dk: bool| {
            let g_ro = if !is_dk && before { ChunkReadout::Before } else { ChunkReadout::After };
            for g_idx in 0..2u32 {
                for tc in 0..2u32 {
                    let t_off = t_base + g_idx * 8 + tc;
                    if t_off == 0 {
                        body.emit(Line::scalar(Alu::MovU32, "%r_lr", [vreg_op("%r_c2")]));
                    } else {
                        body.emit(Line::scalar(Alu::AddU32, "%r_lr", [vreg_op("%r_c2"), imm(t_off as u64)]));
                    }
                    if docs {
                        if is_dk {
                            body.emit(Line::scalar(Alu::SetpGeU32, "%p_doc", [vreg_op("%r_lr"), vreg_op("%r_dfirst1")]));
                        } else {
                            emit_document_first_row(body, "%r_dfirst", "%r_lr");
                            body.emit(Line::scalar(Alu::SetpLeU32, "%p_doc", [vreg_op("%r_dfirst"), vreg_op("%r_anchor")]));
                        }
                    }
                    for (di, d_reg, g_anc) in [(0u32, "%r_row0", "%f_lg0"), (1u32, "%r_row1", "%f_lg1")] {
                        let acc = format!("%f_g16_{}", acc_base + g_idx * 4 + di * 2 + tc);
                        let col_g = if offset == 0 {
                            d_reg
                        } else {
                            body.emit(Line::scalar(Alu::AddU32, "%r_dc", [vreg_op(d_reg), imm(offset as u64)]));
                            "%r_dc"
                        };
                        emit_query_exponent(body, g_ro, vreg_op("%r_lr"), Some((col_g, width, false)), &["%f_tmp"], "%r_saddr");
                        let (hi, lo) = if is_dk { (g_anc, "%f_tmp") } else { ("%f_tmp", g_anc) };
                        body.emit(Line::scalar(Alu::SubF32, "%f_dg", [vreg_op(hi), vreg_op(lo)]));
                        if docs {
                            body.emit(Line::scalar(Alu::SelpF32, "%f_dg", [vreg_op("%f_dg"), ins::Operand::Imm(ins::Imm::F32(0xFF800000)), vreg_op("%p_doc")]));
                        }
                        body.emit(Line::scalar(pow, "%f_dg", [vreg_op("%f_dg")]));
                        body.emit(Line::scalar(Alu::MulF32, "%f_dg", [vreg_op(&acc), vreg_op("%f_dg")]));
                        if docs {
                            body.emit(Line::scalar(Alu::SelpF32, "%f_dg", [vreg_op("%f_dg"), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op("%p_doc")]));
                        }
                        if !is_solve {
                            let dst_base = if is_dk { "%r_dk_addr" } else { "%r_dq_addr" };
                            emit_f32_swizzle_off(body, "%r_saddr", dst_base, "%r_lr", d_reg, CHUNK);
                        } else {
                            body.emit(Line::scalar(Alu::MadLoU32, "%r_idx", [vreg_op("%r_lr"), imm(CHUNK as u64), vreg_op(d_reg)]));
                            if is_dk {
                                body.emit(Line::scalar(Alu::AddU32, "%r_da", [vreg_op("%r_smem_base"), imm((ho.col_off) as u64)]));
                                body.emit(Line::scalar(Alu::MadLoU32, "%r_saddr", [vreg_op("%r_idx"), imm(4), vreg_op("%r_da")]));
                            } else {
                                body.emit(Line::scalar(Alu::MadLoU32, "%r_saddr", [vreg_op("%r_idx"), imm(4), vreg_op("%r_f1_addr")]));
                            }
                        }
                        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_tmp".into()], addr: ins::Addr::from("%r_saddr") }));
                        body.emit(Line::scalar(Alu::AddF32, "%f_tmp", [vreg_op("%f_tmp"), vreg_op("%f_dg")]));
                        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_tmp")], addr: ins::Addr::from("%r_saddr") }));
                    }
                }
            }
        };

        if is_hopper {
            emit_wgmma_fence(body);
            for j in 0..s {
                emit_smem_desc_base(body, "%rd_da", "%r_da", "%r_smem_base", None, ho.scratch_off + j * 2048, tmpl_a);
                emit_smem_desc_base(body, "%rd_db", "%r_db", "%r_smem_base", None, ho.ds16_off + row_s * 128 + j * 32, tmpl_b_km);
                emit_wgmma_atom(body, wgmma_atom, MmaDType::Bf16, WgmmaA::SmemDesc("%rd_da"), "%rd_db", "%f_g16_", 0, j > 0, true, false);
            }
            emit_smem_desc_base(body, "%rd_da", "%r_da", "%r_smem_base", None, ho.scratch_off + s * 2048, tmpl_a);
            for j in 0..s {
                emit_smem_desc_base(body, "%rd_db", "%r_db", "%r_smem_base", None, ho.ds16_off + row_s * 128 + j * 32, tmpl_b_mn);
                emit_wgmma_atom(body, wgmma_atom, MmaDType::Bf16, WgmmaA::SmemDesc("%rd_da"), "%rd_db", "%f_g16_", 8 + j * 8, false, true, true);
            }
            emit_wgmma_commit(body);
            emit_wgmma_wait(body, 0);
            body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
            load_anchor_g(body);
            drain_16(body, 0, row_s, false);
            for j in 0..s {
                drain_16(body, 8 + j * 8, j * 16, true);
            }
        } else {
            let d_lo = ["%f_g16_0", "%f_g16_1", "%f_g16_2", "%f_g16_3"];
            let d_hi = ["%f_g16_4", "%f_g16_5", "%f_g16_6", "%f_g16_7"];
            let a_buf = [
                ["%r_a0", "%r_a1", "%r_a2", "%r_a3"],
                ["%r_a4", "%r_a5", "%r_a6", "%r_a7"],
            ];
            let b_buf = [
                ["%r_b0", "%r_b1", "%r_b2", "%r_b3"],
                ["%r_b4", "%r_b5", "%r_b6", "%r_b7"],
            ];
            let load_a_slot = |body: &mut Vec<Line>, slot: u32, dst: &[&str; 4]| {
                let (base_off, phys_rows, scratch_bytes) = if ho.scratch_pitch == CHUNK {
                    (ho.scratch_off + slot * 2048, 16, 128)
                } else {
                    (ho.scratch_off, CHUNK, ho.scratch_pitch * 2)
                };
                body.emit(Line::scalar(Alu::AddU32, "%r_da", [vreg_op("%r_smem_base"), imm(base_off as u64)]));
                body.emit(Line::scalar(Alu::ShlB32, "%r_ac", [vreg_op("%r_warp"), imm(5)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_ac", [vreg_op("%r_ac"), vreg_op("%r_lm_atcol")]));
                let row_reg = if ho.scratch_pitch > CHUNK && slot > 0 {
                    body.emit(Line::scalar(Alu::AddU32, "%r_br", [vreg_op("%r_lm_atrow"), imm((slot * 16) as u64)]));
                    "%r_br"
                } else {
                    "%r_lm_atrow"
                };
                emit_tile_addr(body, core, "%r_da", row_reg, "%r_ac", phys_rows, scratch_bytes);
                emit_ldmatrix(body, CopyAtom::LdMatrix { matrices: 4, transpose: true }, dst, "%r_saddr");
            };
            let load_b_ds = |body: &mut Vec<Line>, j: u32, transpose: bool, dst: &[&str; 4]| {
                body.emit(Line::scalar(Alu::AddU32, "%r_da", [vreg_op("%r_smem_base"), imm((ho.ds16_off) as u64)]));
                let (row_base, col_base) = if transpose {
                    ("%r_lm_arow", "%r_lm_acol")
                } else {
                    ("%r_lm_atrow", "%r_lm_bcol")
                };
                body.emit(Line::scalar(Alu::AddU32, "%r_br", [vreg_op(row_base), imm(row_s as u64)]));
                if j == 0 {
                    body.emit(Line::scalar(Alu::MovU32, "%r_ac", [vreg_op(col_base)]));
                } else {
                    body.emit(Line::scalar(Alu::AddU32, "%r_ac", [vreg_op(col_base), imm((j * 32) as u64)]));
                }
                emit_tile_addr(body, core, "%r_da", "%r_br", "%r_ac", CHUNK, CHUNK * 2);
                emit_ldmatrix(body, CopyAtom::LdMatrix { matrices: 4, transpose }, dst, "%r_saddr");
            };
            // Double-buffer `ldmatrix.x4` (`%r_a0..7`, `%r_b0..7`) across both `dQ` and `dK`
            // sub-chunks, overlapping initial loads with `load_anchor_g` and `dK` loads with `drain_16`.
            load_a_slot(body, 0, &a_buf[0]);
            load_b_ds(body, 0, false, &b_buf[0]);
            load_anchor_g(body);
            for r in d_lo.iter().chain(&d_hi) {
                body.emit(Line::scalar(Alu::MovF32, r, [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
            }
            for j in 0..s {
                let cur = (j & 1) as usize;
                let nxt = cur ^ 1;
                if j + 1 < s {
                    load_a_slot(body, j + 1, &a_buf[nxt]);
                    load_b_ds(body, j + 1, false, &b_buf[nxt]);
                } else {
                    load_a_slot(body, s, &a_buf[nxt]);
                    load_b_ds(body, 0, true, &b_buf[nxt]);
                }
                emit_mma_sync_atom(body, MmaDType::Bf16, &d_lo, &a_buf[cur], &[b_buf[cur][0], b_buf[cur][1]], &d_lo, MmaSyncScale::None);
                emit_mma_sync_atom(body, MmaDType::Bf16, &d_hi, &a_buf[cur], &[b_buf[cur][2], b_buf[cur][3]], &d_hi, MmaSyncScale::None);
            }
            drain_16(body, 0, row_s, false);
            let a_s = &a_buf[(s & 1) as usize];
            for j in 0..s {
                let b_cur = ((s + j) & 1) as usize;
                let b_nxt = b_cur ^ 1;
                for r in d_lo.iter().chain(&d_hi) {
                    body.emit(Line::scalar(Alu::MovF32, r, [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
                }
                if j + 1 < s {
                    load_b_ds(body, j + 1, true, &b_buf[b_nxt]);
                }
                emit_mma_sync_atom(body, MmaDType::Bf16, &d_lo, a_s, &[b_buf[b_cur][0], b_buf[b_cur][1]], &d_lo, MmaSyncScale::None);
                emit_mma_sync_atom(body, MmaDType::Bf16, &d_hi, a_s, &[b_buf[b_cur][2], b_buf[b_cur][3]], &d_hi, MmaSyncScale::None);
                drain_16(body, 0, j * 16, true);
            }
            body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        }
    }
    body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
}

/// Both sides of a relative product, in token order within each document. The reads'
/// side sums earlier writes, and the keys' side sums later reads. For the solve the
/// diagonal is empty but both operands use their own token's exponent.
pub(in crate::codegen::recurrence) fn pull(
    body: &mut Vec<Line>,
    spec: ChunkRecurrenceBwdSpec,
    core: bool,
    threads: u32,
    gradient: Gradient,
    offdiag_tc: Option<OffDiagTc>,
) {
    let req = spec.req;
    let (tag, stripe, width, pitch, offset, left, right, readout) = match gradient {
        Gradient::Readout { width } => (
            "QK".to_owned(), width, width, width, 0, "%r_sa_addr", "%r_sb_addr", spec.readout,
        ),
        Gradient::Solve { offset, stripe, pitch } => (
            format!("KM{offset}"), stripe, req.key_dim, pitch, offset,
            if spec.reads { "%r_r_addr" } else { "%r_k_addr" }, "%r_k_addr", ChunkReadout::Before,
        ),
    };
    let before = matches!(gradient, Gradient::Readout { .. }) && readout == ChunkReadout::Before;
    let pow = Alu::ex2(req.accurate);
    let use_tc_offdiag = offdiag_tc.filter(|ho| {
        threads == 128
            && req.dtype == MmaDType::Bf16
            && stripe == CHUNK
            && offset + stripe <= width
            && !matches!(readout, ChunkReadout::Apart { .. })
            && (ho.family != ProductPath::Wgmma || core)
    });
    if let Some(ho) = use_tc_offdiag {
        emit_tc_offdiag(
            body, spec, core, gradient, ho, &tag, (offset, width, pitch), (left, right), before,
        );
    }
    let tile = |body: &mut Vec<Line>, base: &str, row: &str, dest: Quad| {
        body.emit(Line::scalar(Alu::ShlB32, "%r_lcb", [vreg_op("%r_d"), imm(1)]));
        emit_tile_addr(body, core, base, row, "%r_lcb", CHUNK, pitch * 2);
        load_quad(body, dest, req.dtype);
    };
    let block = GradientTile { tag: &tag, gradient, spec, core, width, pitch, before, readout };
    body.emit(Line::scalar(Alu::ShrU32, "%r_tile", [vreg_op("%r_tid"), imm(5)]));
    body.emit(Line::scalar(Alu::AndB32, "%r_bit", [vreg_op("%r_tid"), imm(1)]));
    body.emit(Line::scalar(Alu::AndB32, "%r_part", [vreg_op("%r_tid"), imm(3)]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_part", [vreg_op("%r_part"), imm(1)]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_quad_y", [vreg_op("%r_tid"), imm(2)]));
    body.emit(Line::scalar(Alu::AndB32, "%r_quad_y", [vreg_op("%r_quad_y"), imm(7)]));
    body.emit(Line::Label(format!("L_{tag}_TILE")));
    body.emit(Line::scalar(Alu::RemU32, "%r_tile_y", [vreg_op("%r_tile"), imm((CHUNK / 16) as u64)]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_tile_y", [vreg_op("%r_tile_y"), imm(4)]));
    body.emit(Line::scalar(Alu::DivU32, "%r_tile_x", [vreg_op("%r_tile"), imm((CHUNK / 16) as u64)]));
    body.emit(Line::scalar(Alu::MadLoU32, "%r_tile_x", [vreg_op("%r_tile_x"), imm(8), imm(offset as u64)]));
    if offset + stripe > width {
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_in", [vreg_op("%r_tile_x"), imm(width as u64)]));
        body.emit(Line::guarded("%p_in", false, Typed::Bra { target: format!("L_{tag}_NEXT") }));
    }
    block.coordinates(body);
    exponents(body, "%r_lr", width, G, ChunkReadout::After);
    if before {
        exponents(body, "%r_lr", width, GQ, ChunkReadout::Before);
    }
    if use_tc_offdiag.is_some() {
        for r in ROW.into_iter().chain(COLUMN) {
            body.emit(Line::scalar(Alu::MovF32, r, [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        }
    } else {
        block.product(body, false, right);
        block.product(body, true, left);
    }
    body.emit(Line::scalar(Alu::SubU32, "%r_lc", [vreg_op("%r_d"), imm(offset as u64)]));
    body.emit(Line::scalar(Alu::MadLoU32, "%r_i", [vreg_op("%r_lr"), imm(stripe as u64), vreg_op("%r_lc")]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_i", [vreg_op("%r_i"), imm(2)]));
    // Load each lane's own token once per 16×8 tile, then evaluate the 16×16 diagonal block
    // hierarchically across the 16 warp lanes owning the same 4 keys:
    //   1. Self diagonal `j == lr` (Readout::After, zero `ex2`),
    //   2. Cross-8×8 quadrant (`anchor = tile_y + 7`, 4 `ex2`/lane, zero SMEM `g`/`Q`/`K` loads),
    //   3. Cross-4×4 quadrants (`anchor = half + 3`, 4 `ex2`/lane, zero SMEM `g`/`Q`/`K` loads),
    //   4. Remaining 4×4 diagonal triangles via warp shuffles (zero SMEM `g`/`Q`/`K` loads).
    let same_side = left == right;
    tile(body, left, "%r_lr", OWN_LEFT);
    let own_right = if same_side {
        OWN_LEFT
    } else {
        tile(body, right, "%r_lr", OWN_RIGHT);
        OWN_RIGHT
    };
    if readout == ChunkReadout::After {
        block.score(body, "%r_lr", "%r_lr", "%f_tmp", false);
        for d in 0..4 {
            body.emit(Line::scalar(Alu::MulRnF32, "%f_dg", [vreg_op("%f_tmp"), vreg_op(OWN_LEFT[d])]));
            body.emit(Line::scalar(Alu::AddF32, COLUMN[d], [vreg_op(COLUMN[d]), vreg_op("%f_dg")]));
            if same_side {
                body.emit(Line::scalar(Alu::AddF32, ROW[d], [vreg_op(ROW[d]), vreg_op("%f_dg")]));
            } else {
                body.emit(Line::scalar(Alu::MulRnF32, "%f_dg", [vreg_op("%f_tmp"), vreg_op(own_right[d])]));
                body.emit(Line::scalar(Alu::AddF32, ROW[d], [vreg_op(ROW[d]), vreg_op("%f_dg")]));
            }
        }
    }
    emit_cross_pull(body, &block, 8, same_side, own_right, pow);
    emit_cross_pull(body, &block, 4, same_side, own_right, pow);
    if !matches!(readout, ChunkReadout::Apart { ranks } if ranks >= 4) {
        let docs = documents_within(spec);
        body.emit(Line::scalar(Alu::AndB32, "%r_dend", [vreg_op("%r_lr"), ins::Operand::Imm(ins::Imm::Hex(0xfffffffc))]));
        body.emit(Line::scalar(Alu::AndB32, "%r_quad_x", [vreg_op("%r_lane"), imm(19)]));
        if docs {
            emit_document_first_row(body, "%r_dfirst", "%r_lr");
            emit_document_end_row(body, "%r_dfirst1", "%r_lr");
        }
        for k in 0..4u32 {
            body.emit(Line::scalar(Alu::AddU32, "%r_j", [vreg_op("%r_dend"), imm(k as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_dc", [vreg_op("%r_quad_x"), imm((4 * k) as u64)]));
            shfl_quad(body, G, OTHER, "%r_dc");
            if before {
                shfl_quad(body, GQ, KEY, "%r_dc");
            }
            shfl_quad(body, OWN_LEFT, PART, "%r_dc");
            if !same_side {
                shfl_quad(body, own_right, SCALE, "%r_dc");
            }
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_pair0", [vreg_op("%r_j"), vreg_op("%r_lr")]));
            body.emit(Line::scalar(Alu::SetpGtU32, "%p_pair1", [vreg_op("%r_j"), vreg_op("%r_lr")]));
            body.emit(Line::scalar(Alu::MaxU32, "%r_anchor", [vreg_op("%r_lr"), vreg_op("%r_j")]));
            body.emit(Line::scalar(Alu::MinU32, "%r_lc", [vreg_op("%r_lr"), vreg_op("%r_j")]));
            if matches!(readout, ChunkReadout::Apart { .. }) {
                emit_readout_mask(body, readout, "%p_in", "%r_lc", "%r_anchor");
                body.emit(Line::scalar(Alu::AndPred, "%p_pair0", [vreg_op("%p_pair0"), vreg_op("%p_in")]));
                body.emit(Line::scalar(Alu::AndPred, "%p_pair1", [vreg_op("%p_pair1"), vreg_op("%p_in")]));
            }
            if docs {
                body.emit(Line::scalar(Alu::SetpGeU32, "%p_doc", [vreg_op("%r_j"), vreg_op("%r_dfirst")]));
                body.emit(Line::scalar(Alu::AndPred, "%p_pair0", [vreg_op("%p_pair0"), vreg_op("%p_doc")]));
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_doc", [vreg_op("%r_j"), vreg_op("%r_dfirst1")]));
                body.emit(Line::scalar(Alu::AndPred, "%p_pair1", [vreg_op("%p_pair1"), vreg_op("%p_doc")]));
            }
            body.emit(Line::scalar(Alu::OrPred, "%p_in", [vreg_op("%p_pair0"), vreg_op("%p_pair1")]));
            block.score(body, "%r_anchor", "%r_lc", "%f_tmp", false);
            for d in 0..4 {
                let tok = if same_side {
                    PART[d]
                } else {
                    body.emit(Line::scalar(Alu::SelpF32, "%f_send", [vreg_op(SCALE[d]), vreg_op(PART[d]), vreg_op("%p_pair0")]));
                    "%f_send"
                };
                if before {
                    body.emit(Line::scalar(Alu::SelpF32, "%f_keep", [vreg_op(GQ[d]), vreg_op(KEY[d]), vreg_op("%p_pair0")]));
                    body.emit(Line::scalar(Alu::SelpF32, "%f_dg", [vreg_op(OTHER[d]), vreg_op(G[d]), vreg_op("%p_pair0")]));
                    body.emit(Line::scalar(Alu::SubF32, "%f_dg", [vreg_op("%f_keep"), vreg_op("%f_dg")]));
                } else {
                    body.emit(Line::scalar(Alu::SubF32, "%f_dg", [vreg_op(G[d]), vreg_op(OTHER[d])]));
                    body.emit(Line::guarded("%p_pair0", true, Typed::Scalar { op: Alu::NegF32, dst: "%f_dg".into(), srcs: vec![vreg_op("%f_dg")] }));
                }
                if docs || matches!(readout, ChunkReadout::Apart { .. }) {
                    body.emit(Line::scalar(Alu::SelpF32, "%f_dg", [vreg_op("%f_dg"), ins::Operand::Imm(ins::Imm::F32(0xFF800000)), vreg_op("%p_in")]));
                }
                body.emit(Line::scalar(pow, "%f_dg", [vreg_op("%f_dg")]));
                body.emit(Line::scalar(Alu::MulF32, "%f_keep", [vreg_op("%f_tmp"), vreg_op(tok)]));
                body.emit(Line::guarded("%p_pair0", false, Typed::Scalar { op: Alu::FmaF32, dst: ins::Reg::from(&ROW[d].to_string()[..]), srcs: vec![vreg_op("%f_keep"), vreg_op("%f_dg"), vreg_op(ROW[d])] }));
                body.emit(Line::guarded("%p_pair1", false, Typed::Scalar { op: Alu::FmaF32, dst: ins::Reg::from(&COLUMN[d].to_string()[..]), srcs: vec![vreg_op("%f_keep"), vreg_op("%f_dg"), vreg_op(COLUMN[d])] }));
            }
        }
    }
    match gradient {
        Gradient::Readout { .. } => {
            for (base, sums) in [("%r_dq_addr", ROW), ("%r_dk_addr", COLUMN)] {
                emit_f32_swizzle_off(body, "%r_saddr", base, "%r_lr", "%r_d", stripe);
                body.emit(Line::instruction(Typed::read(ins::Space::Shared, PtxTy::F32, "%r_saddr", &PART)));
                for (part, sum) in PART.into_iter().zip(sums) {
                    body.emit(Line::scalar(Alu::AddF32, part, [vreg_op(part), vreg_op(sum)]));
                }
                body.emit(Line::instruction(Typed::write(ins::Space::Shared, PtxTy::F32, "%r_saddr", &PART)));
            }
        }
        Gradient::Solve { .. } => {
            body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_i"), imm(4)]));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_in", [vreg_op("%r_lr"), vreg_op("%r_valid")]));
            body.emit(Line::guarded("%p_in", false, Typed::Bra { target: format!("L_{tag}_NEXT") }));
            body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_f1_addr"), vreg_op("%r_soff")]));
            body.emit(Line::instruction(Typed::read(ins::Space::Shared, PtxTy::F32, "%r_saddr", &PART)));
            if let Some(ho) = use_tc_offdiag {
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_lr"), imm(48)]));
                body.emit(Line::guarded("%p_in", true, Typed::Bra { target: format!("L_{tag}_NOCOL") }));
                body.emit(Line::scalar(Alu::AddU32, "%r_da", [vreg_op("%r_smem_base"), imm((ho.col_off) as u64)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op("%r_da"), vreg_op("%r_soff")]));
                body.emit(Line::instruction(Typed::read(ins::Space::Shared, PtxTy::F32, "%r_saddr", &OTHER)));
                for d in 0..4 {
                    body.emit(Line::scalar(Alu::AddF32, COLUMN[d], [vreg_op(COLUMN[d]), vreg_op(OTHER[d])]));
                }
                body.emit(Line::Label(format!("L_{tag}_NOCOL")));
            }
            let ln2 = std::f32::consts::LN_2.to_bits();
            for d in 0..ROW.len() {
                let (r, k, g, value, row, col) = (OWN_LEFT[d], own_right[d], G[d], PART[d], ROW[d], COLUMN[d]);
                if use_tc_offdiag.is_none() {
                    body.emit(Line::scalar(pow, "%f_dg", [vreg_op(g)]));
                    body.emit(Line::scalar(Alu::MulF32, value, [vreg_op(value), vreg_op("%f_dg")]));
                }
                body.emit(Line::scalar(Alu::AddF32, row, [vreg_op(value), vreg_op(row)]));
                body.emit(Line::scalar(Alu::MulF32, "%f_tmp", [vreg_op(k), vreg_op(col)]));
                body.emit(Line::scalar(Alu::NegF32, "%f_tmp", [vreg_op("%f_tmp")]));
                body.emit(Line::scalar(Alu::FmaF32, g, [vreg_op(r), vreg_op(row), vreg_op("%f_tmp")]));
                body.emit(Line::scalar(Alu::MulF32, g, [vreg_op(g), ins::Operand::Imm(ins::Imm::F32(ln2))]));
                if !spec.reads {
                    body.emit(Line::scalar(Alu::AddF32, col, [vreg_op(row), vreg_op(col)]));
                }
            }
            let stride = token_stride(req.num_heads, width);
            let address = |body: &mut Vec<Line>, dst, bytes: u32| {
                emit_row_address(body, dst, "%r_lr", stride * u64::from(bytes), "%r_d", bytes);
            };
            address(body, "%rd_gdst", 4);
            body.emit(Line::instruction(Typed::write(ins::Space::Global, PtxTy::F32, "%rd_ptr", &G)));
            if spec.reads {
                emit_pack_quad(body, ROW, req.dtype);
                address(body, "%rd_rdst", 2);
                body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::B32, src: vec![vreg_op("%r_pk0"), vreg_op("%r_pk1")], addr: ins::Addr::from("%rd_ptr") }));
            }
            emit_pack_quad(body, COLUMN, req.dtype);
            address(body, "%rd_dst", 2);
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::B32, src: vec![vreg_op("%r_pk0"), vreg_op("%r_pk1")], addr: ins::Addr::from("%rd_ptr") }));
            body.emit(Line::Label(format!("L_{tag}_NEXT")));
        }
    }
    body.emit(Line::scalar(Alu::AddU32, "%r_tile", [vreg_op("%r_tile"), imm((threads / 32) as u64)]));
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_tile"), imm(((CHUNK / 16) * (stripe / 8)) as u64)]));
    body.emit(Line::guarded("%p_in", false, Typed::Bra { target: format!("L_{tag}_TILE") }));
}
