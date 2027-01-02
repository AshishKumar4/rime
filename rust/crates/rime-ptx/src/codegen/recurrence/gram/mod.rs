//! Relative-exponent products for keywise decay. Across a 16-token boundary
//! a warp factors the gate and multiplies two fragments. Within a block it
//! computes the masked differences directly, eight lanes to each quadrant.

use crate::codegen::inst::{PtxStmt as Line, PtxInst as Typed, ScalarOp as Alu, self as ins, register as vreg_op, immediate as imm, EmitPtx as _};
use crate::codegen::ir::PtxType as PtxTy;
use crate::codegen::ir::{MmaDType, PtxRegDecl, PtxType};

use super::chunk_bwd::{
    ChunkReadout, ChunkRecurrenceBwdSpec, emit_query_exponent, emit_readout_mask,
    emit_tile_addr, emit_unpack_16_to_f32,
};
use super::heads::{CHUNK, documents_within, emit_document_first_row};
use super::lanes::emit_exchange;

const TILE: u32 = 8;
const SIDE: u32 = TILE / 2;
const LANES: u32 = 32 / 4;
const PAIRS: u32 = SIDE * SIDE;
const STORES: u32 = PAIRS / LANES;

#[derive(Clone, Copy)]
pub(super) enum Product {
    /// The strict lower part of beta R K^T in the unit triangular solve.
    Solve,
    /// The same Gram contracted with the inverse's cotangent, leaving dS and beta's terms.
    Pullback { beta: u32 },
    /// The causal product Q K^T, used by the output and the state adjoint.
    Readout,
}

pub(super) fn registers(offdiag_acc_regs: u32) -> Vec<PtxRegDecl> {
    let mut decls = vec![
        PtxRegDecl::named(PtxType::U32, &[
            "%r_tile", "%r_tile_y", "%r_tile_x", "%r_quad_y", "%r_quad_x", "%r_part", "%r_bit", "%r_anchor",
        ]),
        PtxRegDecl::named(PtxType::B32, &["%b_shfl_out", "%b_shfl_in"]),
        PtxRegDecl::bank(PtxType::B32, "%b_piece", 6),
        PtxRegDecl::named(PtxType::Pred, &["%p_tf_nan"]),
        PtxRegDecl::bank(PtxType::Pred, "%p_pair", PAIRS),
        PtxRegDecl::bank(PtxType::F32, "%f_pair", PAIRS),
        PtxRegDecl::bank(PtxType::F32, "%f_left", SIDE),
        PtxRegDecl::bank(PtxType::F32, "%f_right", SIDE),
        PtxRegDecl::bank(PtxType::F32, "%f_lg", SIDE),
        PtxRegDecl::bank(PtxType::F32, "%f_rg", SIDE),
        PtxRegDecl::named(PtxType::F32, &["%f_keep", "%f_send"]),
    ];
    if offdiag_acc_regs > 0 {
        decls.push(PtxRegDecl::bank(PtxType::F32, "%f_g16_", offdiag_acc_regs));
    }
    decls
}

/// At each butterfly keep the half of the remaining entries selected by this lane's bit.
/// The partner sends its share of exactly those entries. Only the two adjacent columns
/// this lane writes remain after the last exchange.
fn reduce(body: &mut Vec<Line>) {
    let mut stride = LANES / 2;
    while stride > 0 {
        body.emit(Line::scalar(Alu::AndB32, "%r_bit", [vreg_op("%r_part"), imm(stride as u64)]));
        body.emit(Line::scalar(Alu::SetpNeU32, "%p_in", [vreg_op("%r_bit"), imm(0)]));
        let half = stride * STORES;
        for i in 0..half {
            let j = i + half;
            body.emit(Line::scalar(Alu::SelpF32, "%f_keep", [vreg_op(&format!("%f_pair{j}")), vreg_op(&format!("%f_pair{i}")), vreg_op("%p_in")]));
            body.emit(Line::scalar(Alu::SelpF32, "%f_send", [vreg_op(&format!("%f_pair{i}")), vreg_op(&format!("%f_pair{j}")), vreg_op("%p_in")]));
            emit_exchange(body, "%f_send", "%f_tmp", stride);
            body.emit(Line::scalar(Alu::AddF32, &format!("%f_pair{i}"), [vreg_op("%f_keep"), vreg_op("%f_tmp")]));
        }
        stride /= 2;
    }
}

/// Each tile reads contiguous groups of eight keys. The four rows never cross a core matrix,
/// so one address per side suffices for all four loads.
#[allow(clippy::too_many_arguments)]
fn load_side(
    body: &mut Vec<Line>, spec: ChunkRecurrenceBwdSpec, core: bool, tma_g: bool, pitch: u32,
    (tile, origin, values, logs): (&str, &str, &str, &str), exponent: ChunkReadout, load_logs: bool,
) {
    let req = spec.req;
    emit_tile_addr(body, core, tile, origin, "%r_dcb", CHUNK, pitch);
    let (shift, bits) = crate::codegen::tma::row_bank_bits(pitch);
    let atom = super::chunk_bwd::tile_atom_bytes(pitch);
    let tma_mask = super::chunk_bwd::tile_swizzle(pitch).tma_xor_mask();
    for i in 0..SIDE {
        let offset = i * if core { atom } else { pitch };
        // The first row (`origin`) is a multiple of SIDE=4, so its low 2 bits are zero: adding `i`
        // never carries into bit 2, and both the TMA swizzle XOR and the bank XOR change by a constant.
        let change = if core {
            ((i * atom) >> 3) & tma_mask
        } else {
            (i << shift) & bits
        };
        let addr = if change == 0 {
            "%r_saddr"
        } else {
            body.emit(Line::scalar(Alu::XorB32, "%r_soff", [vreg_op("%r_saddr"), imm(change as u64)]));
            "%r_soff"
        };
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::B16, dst: vec!["%h0".into()], addr: ins::Addr { base: vreg_op(addr), offset: (offset) as i64 } }));
        emit_unpack_16_to_f32(body, &format!("{values}{i}"), req.dtype);
    }
    if load_logs {
        for i in 0..SIDE {
            body.emit(Line::scalar(Alu::AddU32, "%r_lr", [vreg_op(origin), imm(i as u64)]));
            emit_query_exponent(body, exponent, vreg_op("%r_lr"), Some(("%r_d", req.key_dim, tma_g)),
                                &[&format!("{logs}{i}")], "%r_saddr");
        }
    }
}

/// Column j must belong to row i's own document. Only such pairs can take a decay
/// difference: beyond a reset the other document's exponent is unrelated to this one.
fn mask(body: &mut Vec<Line>, spec: ChunkRecurrenceBwdSpec, readout: ChunkReadout, pred: &str) {
    emit_readout_mask(body, readout, pred, "%r_lc", "%r_lr");
    if documents_within(spec) {
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_doc", [vreg_op("%r_lc"), vreg_op("%r_dfirst")]));
        body.emit(Line::scalar(Alu::AndPred, pred, [vreg_op(pred), vreg_op("%p_doc")]));
    }
}

fn multiply_fragments_into(body: &mut Vec<Line>, ty: MmaDType, first: u32) {
    let r0 = format!("%f_pair{first}");
    let r1 = format!("%f_pair{}", first + 1);
    let r2 = format!("%f_pair{}", first + 2);
    let r3 = format!("%f_pair{}", first + 3);
    let acc = [r0.as_str(), r1.as_str(), r2.as_str(), r3.as_str()];
    crate::codegen::cute::emit_mma_sync_atom(
        body,
        ty,
        &acc,
        &["%b_piece0", "%b_piece1", "%b_piece2", "%b_piece3"],
        &["%b_piece4", "%b_piece5"],
        &acc,
        crate::codegen::cute::MmaSyncScale::None,
    );
}

fn multiply_fragments(body: &mut Vec<Line>, ty: MmaDType) {
    multiply_fragments_into(body, ty, 0);
}

pub(super) fn pack_instruction(dtype: MmaDType) -> Alu {
    if dtype == MmaDType::F16 { Alu::CvtF16x2F32 } else { Alu::CvtBf16x2F32 }
}

/// Zeroes all 120 strictly-upper 4×4 blocks (`(col >> 2) > (row >> 2)`) of the 64×64 Gram tile in
/// one coalesced pass across all threads, disjoint from the four lower-triangular block levels.
fn zero_upper_blocks(body: &mut Vec<Line>, core: bool, threads: u32, product: Product) {
    body.emit(Line::scalar(Alu::MovB32, "%r_pk0", [imm(0)]));
    body.emit(Line::scalar(Alu::MovF32, "%f_left0", [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    body.emit(Line::scalar(Alu::MovU32, "%r_i", [vreg_op("%r_tid")]));
    body.emit(Line::Label("L_ZUP".into()));
    body.emit(Line::scalar(Alu::ShrU32, "%r_lr", [vreg_op("%r_i"), imm(5)]));
    body.emit(Line::scalar(Alu::AndB32, "%r_lc", [vreg_op("%r_i"), imm(31)]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_lc", [vreg_op("%r_lc"), imm(1)]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_tile_y", [vreg_op("%r_lr"), imm(2)]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_tile_x", [vreg_op("%r_lc"), imm(2)]));
    body.emit(Line::scalar(Alu::SetpLeU32, "%p_in", [vreg_op("%r_tile_x"), vreg_op("%r_tile_y")]));
    body.emit(Line::guarded("%p_in", false, Typed::Bra { target: "L_ZUP_NEXT".into() }));
    let zero_wide = |body: &mut Vec<Line>, base: &str| {
        body.emit(Line::scalar(Alu::MadLoU32, "%r_idx", [vreg_op("%r_lr"), imm(CHUNK as u64), vreg_op("%r_lc")]));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_saddr", [vreg_op("%r_idx"), imm(4), vreg_op(base)]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_left0"), vreg_op("%f_left0")], addr: ins::Addr::from("%r_saddr") }));
    };
    let zero_narrow = |body: &mut Vec<Line>, base: &str| {
        body.emit(Line::scalar(Alu::ShlB32, "%r_lcb", [vreg_op("%r_lc"), imm(1)]));
        emit_tile_addr(body, core, base, "%r_lr", "%r_lcb", CHUNK, CHUNK * 2);
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B32, src: vec![vreg_op("%r_pk0")], addr: ins::Addr::from("%r_saddr") }));
    };
    match product {
        Product::Readout => zero_narrow(body, "%r_s_addr"),
        Product::Solve => zero_wide(body, "%r_a_addr"),
        Product::Pullback { .. } => {
            zero_wide(body, "%r_f1_addr");
            zero_narrow(body, "%r_s16_addr");
        }
    }
    body.emit(Line::Label("L_ZUP_NEXT".into()));
    body.emit(Line::scalar(Alu::AddU32, "%r_i", [vreg_op("%r_i"), imm(threads as u64)]));
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_i"), imm((CHUNK * CHUNK / 2) as u64)]));
    body.emit(Line::guarded("%p_in", false, Typed::Bra { target: "L_ZUP".into() }));
}

/// Tensor-core factored Gram blocks: the 6 lower 16×16 blocks plus the 4 lower-left 8×8 `(1,0)`
/// blocks balanced evenly across all 4 warps (32 `mma.sync` per warp on 128 threads). Both block
/// sizes factor `exp2(g_i - g_j) = exp2(g_i - anchor) * exp2(anchor - g_j)` at `anchor = tile_y - 1`.
fn off_diagonal(
    body: &mut Vec<Line>, spec: ChunkRecurrenceBwdSpec, pitch: u32, (core, tma_g): (bool, bool), threads: u32,
    product: Product, (rows, readout, exponent): (&str, ChunkReadout, ChunkReadout),
) {
    let req = spec.req;
    let pack = pack_instruction(req.dtype);
    let pow = Alu::ex2(req.accurate);
    let docs = documents_within(spec);
    let logs = |body: &mut Vec<Line>, row: &str, pair: &str| {
        emit_query_exponent(body, ChunkReadout::After, vreg_op(row), Some(("%r_dc", req.key_dim, tma_g)),
                            &[&format!("{pair}0"), &format!("{pair}1")], "%r_saddr");
    };
    let load_and_scale = |body: &mut Vec<Line>, tile: &str, key: bool, doc_pred: &str, slot: u32| {
        emit_tile_addr(body, core, tile, "%r_lr", "%r_dcb", CHUNK, pitch);
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::B32, dst: vec!["%r_pk0".into()], addr: ins::Addr::from("%r_saddr") }));
        body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%h0".into(), "%h1".into()], src: "%r_pk0".into() }));
        emit_unpack_16_to_f32(body, "%f_left0", req.dtype);
        body.emit(Line::scalar(Alu::MovB16, "%h0", [vreg_op("%h1")]));
        emit_unpack_16_to_f32(body, "%f_left1", req.dtype);
        if !key && exponent == ChunkReadout::Before {
            body.emit(Line::scalar(Alu::SubU32, "%r_lr", [vreg_op("%r_lr"), imm(1)]));
        }
        logs(body, "%r_lr", "%f_lg");
        let (high, low) = if key { ("%f_rg", "%f_lg") } else { ("%f_lg", "%f_rg") };
        for k in 0..2 {
            body.emit(Line::scalar(Alu::SubF32, "%f_dg", [vreg_op(&format!("{high}{k}")), vreg_op(&format!("{low}{k}"))]));
            if docs {
                body.emit(Line::scalar(Alu::SelpF32, "%f_dg", [vreg_op("%f_dg"), ins::Operand::Imm(ins::Imm::F32(0xFF800000)), vreg_op(doc_pred)]));
                body.emit(Line::scalar(Alu::SelpF32, &format!("%f_left{k}"), [vreg_op(&format!("%f_left{k}")), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op(doc_pred)]));
            }
            body.emit(Line::scalar(pow, "%f_dg", [vreg_op("%f_dg")]));
            body.emit(Line::scalar(Alu::MulF32, &format!("%f_left{k}"), [vreg_op(&format!("%f_left{k}")), vreg_op("%f_dg")]));
        }
        body.emit(Line::scalar(pack, &format!("%b_piece{slot}"), [vreg_op("%f_left1"), vreg_op("%f_left0")]));
    };

    body.emit(Line::scalar(Alu::AndB32, "%r_part", [vreg_op("%r_tid"), imm(3)]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_part", [vreg_op("%r_part"), imm(1)]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_bit", [vreg_op("%r_tid"), imm(2)]));
    body.emit(Line::scalar(Alu::AndB32, "%r_bit", [vreg_op("%r_bit"), imm(7)]));

    // Level 1: 6 strictly-lower 16×16 blocks.
    // On 128 threads (4 warps), pair blocks sharing the same Q row & anchor so Q/g/ex2 execute
    // once across all 4 K panels: Warp 0 -> (3,0)+(3,1), Warp 1 -> (2,0)+(2,1), Warp 2 -> (3,2),
    // Warp 3 -> (1,0) (33% fewer Q loads & ex2s, zero loop overhead, exact 4-warp balance).
    let emit_outer_body = |body: &mut Vec<Line>, max_panels: u32, pred_base: u32, wide_pred: Option<&str>| {
        body.emit(Line::scalar(Alu::SubU32, "%r_anchor", [vreg_op("%r_tile_y"), imm(1)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_quad_y", [vreg_op("%r_tile_y"), vreg_op("%r_bit")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_quad_x", [vreg_op("%r_tile_x"), vreg_op("%r_bit")]));
        if docs {
            for r in 0..2 {
                body.emit(Line::scalar(Alu::AddU32, "%r_lr", [vreg_op("%r_quad_y"), imm((r * 8) as u64)]));
                emit_document_first_row(body, "%r_dfirst", "%r_lr");
                body.emit(Line::scalar(Alu::SetpLeU32, &format!("%p_pair{r}"), [vreg_op("%r_dfirst"), vreg_op("%r_anchor")]));
            }
            emit_document_first_row(body, "%r_dfirst", "%r_anchor");
            for p in 0..max_panels {
                body.emit(Line::scalar(Alu::AddU32, "%r_idx", [vreg_op("%r_quad_x"), imm((p * 8) as u64)]));
                body.emit(Line::scalar(Alu::SetpGeU32, &format!("%p_pair{}", 2 + p), [vreg_op("%r_idx"), vreg_op("%r_dfirst")]));
            }
        }
        body.emit(Line::scalar(Alu::MovU32, "%r_d", [vreg_op("%r_part")]));
        if req.key_dim > 16 {
            body.emit(Line::Label("L_OUTER_DIM".into()));
        }
        // Load anchor + scaled Q ONCE across all `max_panels` 8-column K panels of the row.
        for half in 0..2 {
            body.emit(Line::scalar(Alu::AddU32, "%r_dc", [vreg_op("%r_d"), imm((half * 8) as u64)]));
            body.emit(Line::scalar(Alu::ShlB32, "%r_dcb", [vreg_op("%r_dc"), imm(1)]));
            logs(body, "%r_anchor", "%f_rg");
            body.emit(Line::scalar(Alu::MovF32, &format!("%f_right{}", half * 2), [vreg_op("%f_rg0")]));
            body.emit(Line::scalar(Alu::MovF32, &format!("%f_right{}", half * 2 + 1), [vreg_op("%f_rg1")]));
            for part in 0..2 {
                body.emit(Line::scalar(Alu::AddU32, "%r_lr", [vreg_op("%r_quad_y"), imm((part * 8) as u64)]));
                load_and_scale(body, rows, false, &format!("%p_pair{part}"), 2 * half + part);
            }
            body.emit(Line::scalar(Alu::MovU32, "%r_lr", [vreg_op("%r_quad_x")]));
            load_and_scale(body, "%r_k_addr", true, "%p_pair2", 4 + half);
        }
        multiply_fragments_into(body, req.dtype, 0);
        for panel in 1..max_panels {
            body.emit(Line::guarded(&format!("%p_pair{}", pred_base + panel), true, Typed::Bra { target: format!("L_OUTER_PANEL{panel}_SKIP") }));
            for half in 0..2 {
                body.emit(Line::scalar(Alu::AddU32, "%r_dc", [vreg_op("%r_d"), imm((half * 8) as u64)]));
                body.emit(Line::scalar(Alu::ShlB32, "%r_dcb", [vreg_op("%r_dc"), imm(1)]));
                body.emit(Line::scalar(Alu::MovF32, "%f_rg0", [vreg_op(&format!("%f_right{}", half * 2))]));
                body.emit(Line::scalar(Alu::MovF32, "%f_rg1", [vreg_op(&format!("%f_right{}", half * 2 + 1))]));
                body.emit(Line::scalar(Alu::AddU32, "%r_lr", [vreg_op("%r_quad_x"), imm((panel * 8) as u64)]));
                load_and_scale(body, "%r_k_addr", true, &format!("%p_pair{}", 2 + panel), 4 + half);
            }
            multiply_fragments_into(body, req.dtype, panel * 4);
            body.emit(Line::Label(format!("L_OUTER_PANEL{panel}_SKIP")));
        }
        if req.key_dim > 16 {
            body.emit(Line::scalar(Alu::AddU32, "%r_d", [vreg_op("%r_d"), imm(16)]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_d"), imm((req.key_dim) as u64)]));
            body.emit(Line::guarded("%p_in", false, Typed::Bra { target: "L_OUTER_DIM".into() }));
        }
        body.emit(Line::Label("L_OUTER_WRITE".into()));
        body.emit(Line::scalar(Alu::AddU32, "%r_quad_y", [vreg_op("%r_tile_y"), vreg_op("%r_bit")]));
        for panel in 0..max_panels {
            if panel == 2 && let Some(wp) = wide_pred {
                body.emit(Line::guarded(wp, true, Typed::Bra { target: "L_OUTER_DONE".into() }));
            }
            body.emit(Line::scalar(Alu::AddU32, "%r_quad_x", [vreg_op("%r_tile_x"), imm((panel * 8) as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_quad_x", [vreg_op("%r_quad_x"), vreg_op("%r_part")]));
            for line in 0..2 {
                body.emit(Line::scalar(Alu::AddU32, "%r_lr", [vreg_op("%r_quad_y"), imm((line * 8) as u64)]));
                store_pair(body, spec, core, product, readout, "%r_quad_x", panel * 4 + line * 2);
            }
        }
    };

    if threads == 128 {
        body.emit(Line::scalar(Alu::ShrU32, "%r_tile", [vreg_op("%r_tid"), imm(5)]));
        // Warp 0: (48, 0), Warp 1: (32, 0), Warp 2: (48, 32), Warp 3: (16, 0).
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_pair10", [vreg_op("%r_tile"), imm(2)]));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_in", [vreg_op("%r_tile"), imm(0)]));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_pair0", [vreg_op("%r_tile"), imm(2)]));
        body.emit(Line::scalar(Alu::OrPred, "%p_in", [vreg_op("%p_in"), vreg_op("%p_pair0")]));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_pair1", [vreg_op("%r_tile"), imm(1)]));
        body.emit(Line::scalar(Alu::SelpU32, "%r_tile_y", [imm(32), imm(16), vreg_op("%p_pair1")]));
        body.emit(Line::scalar(Alu::SelpU32, "%r_tile_y", [imm(48), vreg_op("%r_tile_y"), vreg_op("%p_in")]));
        body.emit(Line::scalar(Alu::SelpU32, "%r_tile_x", [imm(32), imm(0), vreg_op("%p_pair0")]));
        for i in 0..16 {
            body.emit(Line::scalar(Alu::MovF32, &format!("%f_pair{i}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        }
        for p in 0..4u32 {
            body.emit(Line::scalar(Alu::AddU32, "%r_idx", [vreg_op("%r_tile_x"), imm((p * 8) as u64)]));
            emit_readout_mask(body, readout, &format!("%p_pair{}", 6 + p), "%r_idx", "%r_tile_y");
            if p >= 2 {
                body.emit(Line::scalar(Alu::AndPred, &format!("%p_pair{}", 6 + p), [vreg_op(&format!("%p_pair{}", 6 + p)), vreg_op("%p_pair10")]));
            }
        }
        body.emit(Line::scalar(Alu::OrPred, "%p_in", [vreg_op("%p_pair6"), vreg_op("%p_pair7")]));
        body.emit(Line::scalar(Alu::OrPred, "%p_pair11", [vreg_op("%p_pair8"), vreg_op("%p_pair9")]));
        body.emit(Line::scalar(Alu::OrPred, "%p_in", [vreg_op("%p_in"), vreg_op("%p_pair11")]));
        body.emit(Line::guarded("%p_in", true, Typed::Bra { target: "L_OUTER_WRITE".into() }));
        emit_outer_body(body, 4, 6, Some("%p_pair10"));
        body.emit(Line::Label("L_OUTER_DONE".into()));
    } else {
        body.emit(Line::scalar(Alu::ShrU32, "%r_tile", [vreg_op("%r_tid"), imm(5)]));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_in", [vreg_op("%r_tile"), imm(6)]));
        body.emit(Line::guarded("%p_in", false, Typed::Bra { target: "L_OUTER_DONE".into() }));
        body.emit(Line::Label("L_OUTER_TILE".into()));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_in", [vreg_op("%r_tile"), imm(0)]));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_pair0", [vreg_op("%r_tile"), imm(3)]));
        body.emit(Line::scalar(Alu::SelpU32, "%r_tile_y", [imm(3), imm(2), vreg_op("%p_pair0")]));
        body.emit(Line::scalar(Alu::SelpU32, "%r_tile_y", [imm(1), vreg_op("%r_tile_y"), vreg_op("%p_in")]));
        body.emit(Line::scalar(Alu::SubU32, "%r_idx", [vreg_op("%r_tile"), imm(3)]));
        body.emit(Line::scalar(Alu::SubU32, "%r_tile_x", [vreg_op("%r_tile"), imm(1)]));
        body.emit(Line::scalar(Alu::SelpU32, "%r_tile_x", [vreg_op("%r_idx"), vreg_op("%r_tile_x"), vreg_op("%p_pair0")]));
        body.emit(Line::scalar(Alu::SelpU32, "%r_tile_x", [imm(0), vreg_op("%r_tile_x"), vreg_op("%p_in")]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_tile_y", [vreg_op("%r_tile_y"), imm(4)]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_tile_x", [vreg_op("%r_tile_x"), imm(4)]));
        for i in 0..8 {
            body.emit(Line::scalar(Alu::MovF32, &format!("%f_pair{i}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
        }
        emit_readout_mask(body, readout, "%p_pair4", "%r_tile_x", "%r_tile_y");
        body.emit(Line::scalar(Alu::AddU32, "%r_idx", [vreg_op("%r_tile_x"), imm(8)]));
        emit_readout_mask(body, readout, "%p_pair5", "%r_idx", "%r_tile_y");
        body.emit(Line::scalar(Alu::OrPred, "%p_in", [vreg_op("%p_pair4"), vreg_op("%p_pair5")]));
        body.emit(Line::guarded("%p_in", true, Typed::Bra { target: "L_OUTER_WRITE".into() }));
        emit_outer_body(body, 2, 4, None);
        body.emit(Line::scalar(Alu::AddU32, "%r_tile", [vreg_op("%r_tile"), imm((threads / 32) as u64)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_tile"), imm(6)]));
        body.emit(Line::guarded("%p_in", false, Typed::Bra { target: "L_OUTER_TILE".into() }));
        body.emit(Line::Label("L_OUTER_DONE".into()));
    }

    // Level 2: 4 lower-left 8×8 `(1,0)` blocks inside the four diagonal 16×16 blocks.
    // On 128 threads (4 warps), Warps 2 and 3 take 2 each so every warp executes 32 `mma.sync`s.
    let step8 = if threads == 128 {
        body.emit(Line::scalar(Alu::ShrU32, "%r_tile", [vreg_op("%r_tid"), imm(5)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_tile"), imm(2)]));
        body.emit(Line::guarded("%p_in", false, Typed::Bra { target: "L_OFF8_DONE".into() }));
        body.emit(Line::scalar(Alu::SubU32, "%r_tile", [vreg_op("%r_tile"), imm(2)]));
        2u32
    } else {
        body.emit(Line::scalar(Alu::ShrU32, "%r_tile", [vreg_op("%r_tid"), imm(5)]));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_in", [vreg_op("%r_tile"), imm(4)]));
        body.emit(Line::guarded("%p_in", false, Typed::Bra { target: "L_OFF8_DONE".into() }));
        threads / 32
    };
    body.emit(Line::Label("L_OFF8_TILE".into()));
    body.emit(Line::scalar(Alu::ShlB32, "%r_tile_x", [vreg_op("%r_tile"), imm(4)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_tile_y", [vreg_op("%r_tile_x"), imm(8)]));
    for i in 0..4 {
        body.emit(Line::scalar(Alu::MovF32, &format!("%f_pair{i}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    }
    emit_readout_mask(body, readout, "%p_pair4", "%r_tile_x", "%r_tile_y");
    body.emit(Line::guarded("%p_pair4", true, Typed::Bra { target: "L_OFF8_WRITE".into() }));
    body.emit(Line::scalar(Alu::SubU32, "%r_anchor", [vreg_op("%r_tile_y"), imm(1)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_quad_y", [vreg_op("%r_tile_y"), vreg_op("%r_bit")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_quad_x", [vreg_op("%r_tile_x"), vreg_op("%r_bit")]));
    if docs {
        emit_document_first_row(body, "%r_dfirst", "%r_quad_y");
        body.emit(Line::scalar(Alu::SetpLeU32, "%p_pair0", [vreg_op("%r_dfirst"), vreg_op("%r_anchor")]));
        emit_document_first_row(body, "%r_dfirst", "%r_anchor");
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_pair2", [vreg_op("%r_quad_x"), vreg_op("%r_dfirst")]));
    }
    body.emit(Line::scalar(Alu::MovU32, "%r_d", [vreg_op("%r_part")]));
    if req.key_dim > 16 {
        body.emit(Line::Label("L_OFF8_DIM".into()));
    }
    for half in 0..2 {
        body.emit(Line::scalar(Alu::AddU32, "%r_dc", [vreg_op("%r_d"), imm((half * 8) as u64)]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_dcb", [vreg_op("%r_dc"), imm(1)]));
        logs(body, "%r_anchor", "%f_rg");
        body.emit(Line::scalar(Alu::MovU32, "%r_lr", [vreg_op("%r_quad_y")]));
        load_and_scale(body, rows, false, "%p_pair0", 2 * half);
        body.emit(Line::scalar(Alu::MovB32, &format!("%b_piece{}", 2 * half + 1), [imm(0)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_lr", [vreg_op("%r_quad_x")]));
        load_and_scale(body, "%r_k_addr", true, "%p_pair2", 4 + half);
    }
    multiply_fragments_into(body, req.dtype, 0);
    if req.key_dim > 16 {
        body.emit(Line::scalar(Alu::AddU32, "%r_d", [vreg_op("%r_d"), imm(16)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_d"), imm((req.key_dim) as u64)]));
        body.emit(Line::guarded("%p_in", false, Typed::Bra { target: "L_OFF8_DIM".into() }));
    }
    body.emit(Line::Label("L_OFF8_WRITE".into()));
    body.emit(Line::scalar(Alu::AddU32, "%r_lr", [vreg_op("%r_tile_y"), vreg_op("%r_bit")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_quad_x", [vreg_op("%r_tile_x"), vreg_op("%r_part")]));
    store_pair(body, spec, core, product, readout, "%r_quad_x", 0);
    body.emit(Line::scalar(Alu::AddU32, "%r_tile", [vreg_op("%r_tile"), imm(step8 as u64)]));
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_tile"), imm(4)]));
    body.emit(Line::guarded("%p_in", false, Typed::Bra { target: "L_OFF8_TILE".into() }));
    body.emit(Line::Label("L_OFF8_DONE".into()));
}

/// Computes the row and 2-column coordinate for lane `part` (`0..7`) of a 4×4 block at
/// `(quad_y, quad_x)` and stores its reduced pair via `store_pair`.
fn store_4x4_pair(
    body: &mut Vec<Line>, spec: ChunkRecurrenceBwdSpec, core: bool, product: Product, mask_kind: ChunkReadout,
) {
    body.emit(Line::scalar(Alu::ShrU32, "%r_lr", [vreg_op("%r_part"), imm(1)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_lr", [vreg_op("%r_lr"), vreg_op("%r_quad_y")]));
    body.emit(Line::scalar(Alu::AndB32, "%r_bit", [vreg_op("%r_part"), imm(1)]));
    body.emit(Line::scalar(Alu::MadLoU32, "%r_bit", [vreg_op("%r_bit"), imm(STORES as u64), vreg_op("%r_quad_x")]));
    store_pair(body, spec, core, product, mask_kind, "%r_bit", 0);
}

/// Level 3: 8 lower-left 4×4 `(1,0)` blocks (`[q+4..q+8) × [q..q+4)`), 16 lanes each (1 wave on
/// 128 threads), factored at `anchor = q + 3` so only 8 `ex2` execute per 16-key step.
#[allow(clippy::too_many_arguments)]
fn factored_4x4_blocks(
    body: &mut Vec<Line>, spec: ChunkRecurrenceBwdSpec, dk_pad: u32, (core, tma_g): (bool, bool), threads: u32,
    product: Product, (rows, mask_kind, exponent): (&str, ChunkReadout, ChunkReadout),
) {
    let req = spec.req;
    let pow = Alu::ex2(req.accurate);
    let docs = documents_within(spec);
    body.emit(Line::scalar(Alu::ShrU32, "%r_tile", [vreg_op("%r_tid"), imm(4)]));
    body.emit(Line::scalar(Alu::AndB32, "%r_part", [vreg_op("%r_tid"), imm(15)]));
    if threads < 128 {
        body.emit(Line::Label("L_FACT4_TILE".into()));
    }
    body.emit(Line::scalar(Alu::ShlB32, "%r_quad_x", [vreg_op("%r_tile"), imm(3)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_quad_y", [vreg_op("%r_quad_x"), imm(4)]));
    body.emit(Line::scalar(Alu::SubU32, "%r_anchor", [vreg_op("%r_quad_y"), imm(1)]));
    for p in 0..PAIRS {
        body.emit(Line::scalar(Alu::MovF32, &format!("%f_pair{p}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    }
    emit_readout_mask(body, mask_kind, "%p_in", "%r_quad_x", "%r_quad_y");
    body.emit(Line::guarded("%p_in", true, Typed::Bra { target: "L_FACT4_WRITE".into() }));
    if docs {
        for i in 0..SIDE {
            body.emit(Line::scalar(Alu::AddU32, "%r_lr", [vreg_op("%r_quad_y"), imm(i as u64)]));
            emit_document_first_row(body, "%r_dfirst", "%r_lr");
            body.emit(Line::scalar(Alu::SetpLeU32, &format!("%p_pair{i}"), [vreg_op("%r_dfirst"), vreg_op("%r_anchor")]));
        }
        emit_document_first_row(body, "%r_dfirst", "%r_anchor");
        for j in 0..SIDE {
            body.emit(Line::scalar(Alu::AddU32, "%r_lc", [vreg_op("%r_quad_x"), imm(j as u64)]));
            body.emit(Line::scalar(Alu::SetpGeU32, &format!("%p_pair{}", SIDE + j), [vreg_op("%r_lc"), vreg_op("%r_dfirst")]));
        }
    }
    body.emit(Line::scalar(Alu::MovU32, "%r_d", [vreg_op("%r_part")]));
    if req.key_dim > 16 {
        body.emit(Line::Label("L_FACT4_DIM".into()));
    }
    body.emit(Line::scalar(Alu::ShlB32, "%r_dcb", [vreg_op("%r_d"), imm(1)]));
    emit_query_exponent(
        body, ChunkReadout::After, vreg_op("%r_anchor"), Some(("%r_d", req.key_dim, tma_g)), &["%f_keep"], "%r_saddr",
    );
    load_side(body, spec, core, tma_g, dk_pad * 2, (rows, "%r_quad_y", "%f_left", "%f_lg"), exponent, true);
    load_side(body, spec, core, tma_g, dk_pad * 2, ("%r_k_addr", "%r_quad_x", "%f_right", "%f_rg"), ChunkReadout::After, true);
    for i in 0..SIDE {
        body.emit(Line::scalar(Alu::SubF32, "%f_dg", [vreg_op(&format!("%f_lg{i}")), vreg_op("%f_keep")]));
        if docs {
            body.emit(Line::scalar(Alu::SelpF32, "%f_dg", [vreg_op("%f_dg"), ins::Operand::Imm(ins::Imm::F32(0xFF800000)), vreg_op(&format!("%p_pair{i}"))]));
            body.emit(Line::scalar(Alu::SelpF32, &format!("%f_left{i}"), [vreg_op(&format!("%f_left{i}")), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op(&format!("%p_pair{i}"))]));
        }
        body.emit(Line::scalar(pow, "%f_dg", [vreg_op("%f_dg")]));
        body.emit(Line::scalar(Alu::MulF32, &format!("%f_left{i}"), [vreg_op(&format!("%f_left{i}")), vreg_op("%f_dg")]));
    }
    for j in 0..SIDE {
        body.emit(Line::scalar(Alu::SubF32, "%f_dg", [vreg_op("%f_keep"), vreg_op(&format!("%f_rg{j}"))]));
        if docs {
            let pred = SIDE + j;
            body.emit(Line::scalar(Alu::SelpF32, "%f_dg", [vreg_op("%f_dg"), ins::Operand::Imm(ins::Imm::F32(0xFF800000)), vreg_op(&format!("%p_pair{pred}"))]));
            body.emit(Line::scalar(Alu::SelpF32, &format!("%f_right{j}"), [vreg_op(&format!("%f_right{j}")), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op(&format!("%p_pair{pred}"))]));
        }
        body.emit(Line::scalar(pow, "%f_dg", [vreg_op("%f_dg")]));
        body.emit(Line::scalar(Alu::MulF32, &format!("%f_right{j}"), [vreg_op(&format!("%f_right{j}")), vreg_op("%f_dg")]));
    }
    for i in 0..SIDE {
        for j in 0..SIDE {
            let p = i * SIDE + j;
            body.emit(Line::scalar(Alu::FmaF32, &format!("%f_pair{p}"), [vreg_op(&format!("%f_left{i}")), vreg_op(&format!("%f_right{j}")), vreg_op(&format!("%f_pair{p}"))]));
        }
    }
    if req.key_dim > 16 {
        body.emit(Line::scalar(Alu::AddU32, "%r_d", [vreg_op("%r_d"), imm(16)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_d"), imm((req.key_dim) as u64)]));
        body.emit(Line::guarded("%p_in", false, Typed::Bra { target: "L_FACT4_DIM".into() }));
    }
    for p in 0..PAIRS {
        emit_exchange(body, &format!("%f_pair{p}"), "%f_tmp", 8);
        body.emit(Line::scalar(Alu::AddF32, &format!("%f_pair{p}"), [vreg_op(&format!("%f_pair{p}")), vreg_op("%f_tmp")]));
    }
    reduce(body);
    body.emit(Line::Label("L_FACT4_WRITE".into()));
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_part"), imm(8)]));
    body.emit(Line::guarded("%p_in", true, Typed::Bra { target: "L_FACT4_NEXT".into() }));
    store_4x4_pair(body, spec, core, product, mask_kind);
    body.emit(Line::Label("L_FACT4_NEXT".into()));
    if threads < 128 {
        body.emit(Line::scalar(Alu::AddU32, "%r_tile", [vreg_op("%r_tile"), imm((threads / 16) as u64)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_tile"), imm(8)]));
        body.emit(Line::guarded("%p_in", false, Typed::Bra { target: "L_FACT4_TILE".into() }));
    }
}

const fn diag4_pair_active(readout: ChunkReadout, i: u32, j: u32) -> bool {
    match readout {
        ChunkReadout::After => j <= i,
        ChunkReadout::Before | ChunkReadout::Apart { ranks: 1 } => j < i,
        ChunkReadout::Apart { ranks } => j / ranks < i / ranks,
    }
}

pub(super) fn emit(
    body: &mut Vec<Line>, spec: ChunkRecurrenceBwdSpec, dk_pad: u32, core: bool, tma_g: bool, threads: u32, product: Product,
) {
    let req = spec.req;
    let (rows, mask_kind, exponent) = match product {
        Product::Readout => ("%r_q_addr", spec.readout, spec.readout),
        Product::Solve | Product::Pullback { .. } => (
            if spec.reads { "%r_r_addr" } else { "%r_k_addr" }, ChunkReadout::Before, ChunkReadout::After,
        ),
    };
    zero_upper_blocks(body, core, threads, product);
    off_diagonal(body, spec, dk_pad * 2, (core, tma_g), threads, product, (rows, mask_kind, exponent));
    factored_4x4_blocks(body, spec, dk_pad, (core, tma_g), threads, product, (rows, mask_kind, exponent));

    // Level 4: 16 diagonal 4×4 triangles, 8 lanes each (1 wave on 128 threads). Only active
    // lower-triangular pairs execute; `i == j` skips `ex2` completely (`g_i - g_i == 0`).
    let pow = Alu::ex2(req.accurate);
    let docs = documents_within(spec);
    body.emit(Line::scalar(Alu::ShrU32, "%r_tile", [vreg_op("%r_tid"), imm(3)]));
    body.emit(Line::scalar(Alu::AndB32, "%r_part", [vreg_op("%r_tid"), imm((LANES - 1) as u64)]));
    if threads < 128 {
        body.emit(Line::Label("L_GRAM_TILE".into()));
    }
    body.emit(Line::scalar(Alu::ShlB32, "%r_quad_y", [vreg_op("%r_tile"), imm(2)]));
    body.emit(Line::scalar(Alu::MovU32, "%r_quad_x", [vreg_op("%r_quad_y")]));
    for p in 0..PAIRS {
        body.emit(Line::scalar(Alu::MovF32, &format!("%f_pair{p}"), [ins::Operand::Imm(ins::Imm::F32(0x00000000))]));
    }
    let any_active = (0..SIDE).any(|i| (0..SIDE).any(|j| diag4_pair_active(mask_kind, i, j)));
    if any_active {
        if docs {
            for i in 1..SIDE {
                if (0..i).any(|j| diag4_pair_active(mask_kind, i, j)) {
                    body.emit(Line::scalar(Alu::AddU32, "%r_lr", [vreg_op("%r_quad_y"), imm(i as u64)]));
                    emit_document_first_row(body, "%r_dfirst", "%r_lr");
                    for j in 0..i {
                        if diag4_pair_active(mask_kind, i, j) {
                            body.emit(Line::scalar(Alu::AddU32, "%r_lc", [vreg_op("%r_quad_x"), imm(j as u64)]));
                            body.emit(Line::scalar(Alu::SetpGeU32, &format!("%p_pair{}", i * SIDE + j), [vreg_op("%r_lc"), vreg_op("%r_dfirst")]));
                        }
                    }
                }
            }
        }
        let same_logs = exponent == ChunkReadout::After;
        let same_vals = same_logs && rows == "%r_k_addr";
        body.emit(Line::scalar(Alu::MovU32, "%r_d", [vreg_op("%r_part")]));
        body.emit(Line::Label("L_GRAM_DIM".into()));
        body.emit(Line::scalar(Alu::ShlB32, "%r_dcb", [vreg_op("%r_d"), imm(1)]));
        load_side(body, spec, core, tma_g, dk_pad * 2, (rows, "%r_quad_y", "%f_left", "%f_lg"), exponent, true);
        if !same_vals {
            load_side(
                body, spec, core, tma_g, dk_pad * 2, ("%r_k_addr", "%r_quad_x", "%f_right", "%f_rg"),
                ChunkReadout::After, !same_logs,
            );
        }
        for i in 0..SIDE {
            for j in 0..SIDE {
                if !diag4_pair_active(mask_kind, i, j) {
                    continue;
                }
                let p = i * SIDE + j;
                let right_j = if same_vals { format!("%f_left{j}") } else { format!("%f_right{j}") };
                if i == j {
                    body.emit(Line::scalar(Alu::FmaF32, &format!("%f_pair{p}"), [vreg_op(&format!("%f_left{i}")), vreg_op(&right_j), vreg_op(&format!("%f_pair{p}"))]));
                    continue;
                }
                let rg_j = if same_logs { format!("%f_lg{j}") } else { format!("%f_rg{j}") };
                body.emit(Line::scalar(Alu::SubF32, "%f_dg", [vreg_op(&format!("%f_lg{i}")), vreg_op(&rg_j)]));
                if docs {
                    body.emit(Line::scalar(Alu::SelpF32, "%f_dg", [vreg_op("%f_dg"), ins::Operand::Imm(ins::Imm::F32(0xFF800000)), vreg_op(&format!("%p_pair{p}"))]));
                }
                body.emit(Line::scalar(pow, "%f_dg", [vreg_op("%f_dg")]));
                if docs {
                    body.emit(Line::scalar(Alu::SelpF32, "%f_tmp", [vreg_op(&format!("%f_left{i}")), ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op(&format!("%p_pair{p}"))]));
                    body.emit(Line::scalar(Alu::MulF32, "%f_tmp", [vreg_op("%f_tmp"), vreg_op(&right_j)]));
                } else {
                    body.emit(Line::scalar(Alu::MulF32, "%f_tmp", [vreg_op(&format!("%f_left{i}")), vreg_op(&right_j)]));
                }
                body.emit(Line::scalar(Alu::FmaF32, &format!("%f_pair{p}"), [vreg_op("%f_tmp"), vreg_op("%f_dg"), vreg_op(&format!("%f_pair{p}"))]));
            }
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_d", [vreg_op("%r_d"), imm(LANES as u64)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_d"), imm((req.key_dim) as u64)]));
        body.emit(Line::guarded("%p_in", false, Typed::Bra { target: "L_GRAM_DIM".into() }));
        reduce(body);
    }
    store_4x4_pair(body, spec, core, product, mask_kind);
    if threads < 128 {
        body.emit(Line::scalar(Alu::AddU32, "%r_tile", [vreg_op("%r_tile"), imm((threads / 8) as u64)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_tile"), imm((CHUNK / 4) as u64)]));
        body.emit(Line::guarded("%p_in", false, Typed::Bra { target: "L_GRAM_TILE".into() }));
    }
}

fn store_pair(
    body: &mut Vec<Line>, spec: ChunkRecurrenceBwdSpec, core: bool, product: Product,
    mask_kind: ChunkReadout, col: &str, first: u32,
) {
    // Each lane owns two consecutive columns. Read the row's write
    // gate once and keep both values in the same matrix word.
    let scores = ["%f_left0", "%f_left1"];
    let weighted = ["%f_right0", "%f_right1"];
    let pack = pack_instruction(spec.req.dtype);
    let wide = |body: &mut Vec<Line>, base: &str| {
        body.emit(Line::scalar(Alu::MadLoU32, "%r_i", [vreg_op("%r_lr"), imm(CHUNK as u64), vreg_op(col)]));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_saddr", [vreg_op("%r_i"), imm(4), vreg_op(base)]));
    };
    let narrow = |body: &mut Vec<Line>, base, lo: &str, hi: &str| {
        body.emit(Line::scalar(pack, "%r_pk0", [vreg_op(hi), vreg_op(lo)]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_lcb", [vreg_op(col), imm(1)]));
        emit_tile_addr(body, core, base, "%r_lr", "%r_lcb", CHUNK, CHUNK * 2);
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B32, src: vec![vreg_op("%r_pk0")], addr: ins::Addr::from("%r_saddr") }));
    };
    let lo = format!("%f_pair{first}");
    let hi = format!("%f_pair{}", first + 1);
    match product {
        Product::Readout => narrow(body, "%r_s_addr", &lo, &hi),
        Product::Solve => {
            body.emit(Line::scalar(Alu::MadLoU32, "%r_saddr", [vreg_op("%r_lr"), imm(4), vreg_op("%r_b_addr")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_old".into()], addr: ins::Addr::from("%r_saddr") }));
            body.emit(Line::scalar(Alu::MulF32, "%f_left0", [vreg_op(&lo), vreg_op("%f_old")]));
            body.emit(Line::scalar(Alu::MulF32, "%f_left1", [vreg_op(&hi), vreg_op("%f_old")]));
            wide(body, "%r_a_addr");
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_left0"), vreg_op("%f_left1")], addr: ins::Addr::from("%r_saddr") }));
        }
        Product::Pullback { beta } => {
            if documents_within(spec) {
                emit_document_first_row(body, "%r_dfirst", "%r_lr");
            }
            body.emit(Line::scalar(Alu::MadLoU32, "%r_saddr", [vreg_op("%r_lr"), imm(4), vreg_op("%r_vec_addr")]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_old".into()], addr: ins::Addr { base: vreg_op("%r_saddr"), offset: (beta) as i64 } }));
            wide(body, "%r_f1_addr");
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::F32, dst: vec!["%f_left0".into(), "%f_left1".into()], addr: ins::Addr::from("%r_saddr") }));
            for (p, (score, delta)) in scores.into_iter().zip(weighted).enumerate() {
                body.emit(Line::scalar(Alu::AddU32, "%r_lc", [vreg_op(col), imm(p as u64)]));
                mask(body, spec, mask_kind, "%p_in");
                body.emit(Line::scalar(Alu::NegF32, score, [vreg_op(score)]));
                body.emit(Line::guarded("%p_in", true, Typed::Scalar { op: Alu::MovF32, dst: score.to_string().into(), srcs: vec![ins::Operand::Imm(ins::Imm::F32(0x00000000))] }));
                body.emit(Line::scalar(Alu::MulF32, delta, [vreg_op(score), vreg_op("%f_old")]));
                body.emit(Line::scalar(Alu::MulF32, score, [vreg_op(score), vreg_op(&format!("%f_pair{}", first + p as u32))]));
            }
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![vreg_op("%f_left0"), vreg_op("%f_left1")], addr: ins::Addr::from("%r_saddr") }));
            narrow(body, "%r_s16_addr", weighted[0], weighted[1]);
        }
    }
}

mod gradient;

pub(super) use gradient::{Gradient, OffDiagTc, load_quad, pull};

