//! Relative-exponent products for keywise decay. Across a 16-token boundary
//! a warp factors the gate and multiplies two fragments. Within a block it
//! computes the masked differences directly, eight lanes to each quadrant.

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
fn reduce(body: &mut Vec<String>) {
    let mut stride = LANES / 2;
    while stride > 0 {
        body.push(format!("and.b32 %r_bit, %r_part, {stride};"));
        body.push("setp.ne.u32 %p_in, %r_bit, 0;".into());
        let half = stride * STORES;
        for i in 0..half {
            let j = i + half;
            body.push(format!("selp.f32 %f_keep, %f_pair{j}, %f_pair{i}, %p_in;"));
            body.push(format!("selp.f32 %f_send, %f_pair{i}, %f_pair{j}, %p_in;"));
            emit_exchange(body, "%f_send", "%f_tmp", stride);
            body.push(format!("add.f32 %f_pair{i}, %f_keep, %f_tmp;"));
        }
        stride /= 2;
    }
}

/// Each tile reads contiguous groups of eight keys. The four rows never cross a core matrix,
/// so one address per side suffices for all four loads.
#[allow(clippy::too_many_arguments)]
fn load_side(
    body: &mut Vec<String>, spec: ChunkRecurrenceBwdSpec, core: bool, tma_g: bool, pitch: u32,
    (tile, origin, values, logs): (&str, &str, &str, &str), exponent: ChunkReadout, load_logs: bool,
) {
    let req = spec.req;
    emit_tile_addr(body, core, tile, origin, "%r_dcb", CHUNK, pitch);
    let (shift, bits) = super::chunk_bwd::bank_bits(pitch);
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
            body.push(format!("xor.b32 %r_soff, %r_saddr, {change};"));
            "%r_soff"
        };
        body.push(format!("ld.shared.b16 %h0, [{addr} + {offset}];"));
        emit_unpack_16_to_f32(body, &format!("{values}{i}"), req.dtype);
    }
    if load_logs {
        for i in 0..SIDE {
            body.push(format!("add.u32 %r_lr, {origin}, {i};"));
            emit_query_exponent(body, exponent, "%r_lr", Some(("%r_d", req.key_dim, tma_g)),
                                &[&format!("{logs}{i}")], "%r_saddr");
        }
    }
}

/// Column j must belong to row i's own document. Only such pairs can take a decay
/// difference: beyond a reset the other document's exponent is unrelated to this one.
fn mask(body: &mut Vec<String>, spec: ChunkRecurrenceBwdSpec, readout: ChunkReadout, pred: &str) {
    emit_readout_mask(body, readout, pred, "%r_lc", "%r_lr");
    if documents_within(spec) {
        body.push("setp.ge.u32 %p_doc, %r_lc, %r_dfirst;".into());
        body.push(format!("and.pred {pred}, {pred}, %p_doc;"));
    }
}

fn multiply_fragments_into(body: &mut Vec<String>, ty: MmaDType, first: u32) {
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

fn multiply_fragments(body: &mut Vec<String>, ty: MmaDType) {
    multiply_fragments_into(body, ty, 0);
}

pub(super) fn pack_instruction(dtype: MmaDType) -> &'static str {
    if dtype == MmaDType::F16 { "cvt.rn.f16x2.f32" } else { "cvt.rn.bf16x2.f32" }
}

/// Zeroes all 120 strictly-upper 4×4 blocks (`(col >> 2) > (row >> 2)`) of the 64×64 Gram tile in
/// one coalesced pass across all threads, disjoint from the four lower-triangular block levels.
fn zero_upper_blocks(body: &mut Vec<String>, core: bool, threads: u32, product: Product) {
    body.push("mov.b32 %r_pk0, 0;".into());
    body.push("mov.f32 %f_left0, 0f00000000;".into());
    body.push("mov.u32 %r_i, %r_tid;".into());
    body.push("L_ZUP:".into());
    body.push("shr.u32 %r_lr, %r_i, 5;".into());
    body.push("and.b32 %r_lc, %r_i, 31;".into());
    body.push("shl.b32 %r_lc, %r_lc, 1;".into());
    body.push("shr.u32 %r_tile_y, %r_lr, 2;".into());
    body.push("shr.u32 %r_tile_x, %r_lc, 2;".into());
    body.push("setp.le.u32 %p_in, %r_tile_x, %r_tile_y;".into());
    body.push("@%p_in bra L_ZUP_NEXT;".into());
    let zero_wide = |body: &mut Vec<String>, base: &str| {
        body.push(format!("mad.lo.u32 %r_idx, %r_lr, {CHUNK}, %r_lc;"));
        body.push(format!("mad.lo.u32 %r_saddr, %r_idx, 4, {base};"));
        body.push("st.shared.v2.f32 [%r_saddr], {%f_left0, %f_left0};".into());
    };
    let zero_narrow = |body: &mut Vec<String>, base: &str| {
        body.push("shl.b32 %r_lcb, %r_lc, 1;".into());
        emit_tile_addr(body, core, base, "%r_lr", "%r_lcb", CHUNK, CHUNK * 2);
        body.push("st.shared.b32 [%r_saddr], %r_pk0;".into());
    };
    match product {
        Product::Readout => zero_narrow(body, "%r_s_addr"),
        Product::Solve => zero_wide(body, "%r_a_addr"),
        Product::Pullback { .. } => {
            zero_wide(body, "%r_f1_addr");
            zero_narrow(body, "%r_s16_addr");
        }
    }
    body.push("L_ZUP_NEXT:".into());
    body.push(format!("add.u32 %r_i, %r_i, {threads};"));
    body.push(format!("setp.lt.u32 %p_in, %r_i, {};", CHUNK * CHUNK / 2));
    body.push("@%p_in bra L_ZUP;".into());
}

/// Tensor-core factored Gram blocks: the 6 lower 16×16 blocks plus the 4 lower-left 8×8 `(1,0)`
/// blocks balanced evenly across all 4 warps (32 `mma.sync` per warp on 128 threads). Both block
/// sizes factor `exp2(g_i - g_j) = exp2(g_i - anchor) * exp2(anchor - g_j)` at `anchor = tile_y - 1`.
fn off_diagonal(
    body: &mut Vec<String>, spec: ChunkRecurrenceBwdSpec, pitch: u32, (core, tma_g): (bool, bool), threads: u32,
    product: Product, (rows, readout, exponent): (&str, ChunkReadout, ChunkReadout),
) {
    let req = spec.req;
    let pack = pack_instruction(req.dtype);
    let pow = if req.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };
    let docs = documents_within(spec);
    let logs = |body: &mut Vec<String>, row: &str, pair: &str| {
        emit_query_exponent(body, ChunkReadout::After, row, Some(("%r_dc", req.key_dim, tma_g)),
                            &[&format!("{pair}0"), &format!("{pair}1")], "%r_saddr");
    };
    let load_and_scale = |body: &mut Vec<String>, tile: &str, key: bool, doc_pred: &str, slot: u32| {
        emit_tile_addr(body, core, tile, "%r_lr", "%r_dcb", CHUNK, pitch);
        body.push("ld.shared.b32 %r_pk0, [%r_saddr];".into());
        body.push("mov.b32 {%h0, %h1}, %r_pk0;".into());
        emit_unpack_16_to_f32(body, "%f_left0", req.dtype);
        body.push("mov.b16 %h0, %h1;".into());
        emit_unpack_16_to_f32(body, "%f_left1", req.dtype);
        if !key && exponent == ChunkReadout::Before {
            body.push("sub.u32 %r_lr, %r_lr, 1;".into());
        }
        logs(body, "%r_lr", "%f_lg");
        let (high, low) = if key { ("%f_rg", "%f_lg") } else { ("%f_lg", "%f_rg") };
        for k in 0..2 {
            body.push(format!("sub.f32 %f_dg, {high}{k}, {low}{k};"));
            if docs {
                body.push(format!("selp.f32 %f_dg, %f_dg, 0fFF800000, {doc_pred};"));
                body.push(format!("selp.f32 %f_left{k}, %f_left{k}, 0f00000000, {doc_pred};"));
            }
            body.push(format!("{pow} %f_dg, %f_dg;"));
            body.push(format!("mul.f32 %f_left{k}, %f_left{k}, %f_dg;"));
        }
        body.push(format!("{pack} %b_piece{slot}, %f_left1, %f_left0;"));
    };

    body.push("and.b32 %r_part, %r_tid, 3;".into());
    body.push("shl.b32 %r_part, %r_part, 1;".into());
    body.push("shr.u32 %r_bit, %r_tid, 2;".into());
    body.push("and.b32 %r_bit, %r_bit, 7;".into());

    // Level 1: 6 strictly-lower 16×16 blocks.
    // On 128 threads (4 warps), pair blocks sharing the same Q row & anchor so Q/g/ex2 execute
    // once across all 4 K panels: Warp 0 -> (3,0)+(3,1), Warp 1 -> (2,0)+(2,1), Warp 2 -> (3,2),
    // Warp 3 -> (1,0) (33% fewer Q loads & ex2s, zero loop overhead, exact 4-warp balance).
    let emit_outer_body = |body: &mut Vec<String>, max_panels: u32, pred_base: u32, wide_pred: Option<&str>| {
        body.push("sub.u32 %r_anchor, %r_tile_y, 1;".into());
        body.push("add.u32 %r_quad_y, %r_tile_y, %r_bit;".into());
        body.push("add.u32 %r_quad_x, %r_tile_x, %r_bit;".into());
        if docs {
            for r in 0..2 {
                body.push(format!("add.u32 %r_lr, %r_quad_y, {};", r * 8));
                emit_document_first_row(body, "%r_dfirst", "%r_lr");
                body.push(format!("setp.le.u32 %p_pair{r}, %r_dfirst, %r_anchor;"));
            }
            emit_document_first_row(body, "%r_dfirst", "%r_anchor");
            for p in 0..max_panels {
                body.push(format!("add.u32 %r_idx, %r_quad_x, {};", p * 8));
                body.push(format!("setp.ge.u32 %p_pair{}, %r_idx, %r_dfirst;", 2 + p));
            }
        }
        body.push("mov.u32 %r_d, %r_part;".into());
        if req.key_dim > 16 {
            body.push("L_OUTER_DIM:".into());
        }
        // Load anchor + scaled Q ONCE across all `max_panels` 8-column K panels of the row.
        for half in 0..2 {
            body.push(format!("add.u32 %r_dc, %r_d, {};", half * 8));
            body.push("shl.b32 %r_dcb, %r_dc, 1;".into());
            logs(body, "%r_anchor", "%f_rg");
            body.push(format!("mov.f32 %f_right{}, %f_rg0;", half * 2));
            body.push(format!("mov.f32 %f_right{}, %f_rg1;", half * 2 + 1));
            for part in 0..2 {
                body.push(format!("add.u32 %r_lr, %r_quad_y, {};", part * 8));
                load_and_scale(body, rows, false, &format!("%p_pair{part}"), 2 * half + part);
            }
            body.push("mov.u32 %r_lr, %r_quad_x;".into());
            load_and_scale(body, "%r_k_addr", true, "%p_pair2", 4 + half);
        }
        multiply_fragments_into(body, req.dtype, 0);
        for panel in 1..max_panels {
            body.push(format!("@!%p_pair{} bra L_OUTER_PANEL{panel}_SKIP;", pred_base + panel));
            for half in 0..2 {
                body.push(format!("add.u32 %r_dc, %r_d, {};", half * 8));
                body.push("shl.b32 %r_dcb, %r_dc, 1;".into());
                body.push(format!("mov.f32 %f_rg0, %f_right{};", half * 2));
                body.push(format!("mov.f32 %f_rg1, %f_right{};", half * 2 + 1));
                body.push(format!("add.u32 %r_lr, %r_quad_x, {};", panel * 8));
                load_and_scale(body, "%r_k_addr", true, &format!("%p_pair{}", 2 + panel), 4 + half);
            }
            multiply_fragments_into(body, req.dtype, panel * 4);
            body.push(format!("L_OUTER_PANEL{panel}_SKIP:"));
        }
        if req.key_dim > 16 {
            body.push("add.u32 %r_d, %r_d, 16;".into());
            body.push(format!("setp.lt.u32 %p_in, %r_d, {};", req.key_dim));
            body.push("@%p_in bra L_OUTER_DIM;".into());
        }
        body.push("L_OUTER_WRITE:".into());
        body.push("add.u32 %r_quad_y, %r_tile_y, %r_bit;".into());
        for panel in 0..max_panels {
            if panel == 2 && let Some(wp) = wide_pred {
                body.push(format!("@!{wp} bra L_OUTER_DONE;"));
            }
            body.push(format!("add.u32 %r_quad_x, %r_tile_x, {};", panel * 8));
            body.push("add.u32 %r_quad_x, %r_quad_x, %r_part;".into());
            for line in 0..2 {
                body.push(format!("add.u32 %r_lr, %r_quad_y, {};", line * 8));
                store_pair(body, spec, core, product, readout, "%r_quad_x", panel * 4 + line * 2);
            }
        }
    };

    if threads == 128 {
        body.push("shr.u32 %r_tile, %r_tid, 5;".into());
        // Warp 0: (48, 0), Warp 1: (32, 0), Warp 2: (48, 32), Warp 3: (16, 0).
        body.push("setp.lt.u32 %p_pair10, %r_tile, 2;".into());
        body.push("setp.eq.u32 %p_in, %r_tile, 0;".into());
        body.push("setp.eq.u32 %p_pair0, %r_tile, 2;".into());
        body.push("or.pred %p_in, %p_in, %p_pair0;".into());
        body.push("setp.eq.u32 %p_pair1, %r_tile, 1;".into());
        body.push("selp.u32 %r_tile_y, 32, 16, %p_pair1;".into());
        body.push("selp.u32 %r_tile_y, 48, %r_tile_y, %p_in;".into());
        body.push("selp.u32 %r_tile_x, 32, 0, %p_pair0;".into());
        for i in 0..16 {
            body.push(format!("mov.f32 %f_pair{i}, 0f00000000;"));
        }
        for p in 0..4u32 {
            body.push(format!("add.u32 %r_idx, %r_tile_x, {};", p * 8));
            emit_readout_mask(body, readout, &format!("%p_pair{}", 6 + p), "%r_idx", "%r_tile_y");
            if p >= 2 {
                body.push(format!("and.pred %p_pair{}, %p_pair{}, %p_pair10;", 6 + p, 6 + p));
            }
        }
        body.push("or.pred %p_in, %p_pair6, %p_pair7;".into());
        body.push("or.pred %p_pair11, %p_pair8, %p_pair9;".into());
        body.push("or.pred %p_in, %p_in, %p_pair11;".into());
        body.push("@!%p_in bra L_OUTER_WRITE;".into());
        emit_outer_body(body, 4, 6, Some("%p_pair10"));
        body.push("L_OUTER_DONE:".into());
    } else {
        body.push("shr.u32 %r_tile, %r_tid, 5;".into());
        body.push("setp.ge.u32 %p_in, %r_tile, 6;".into());
        body.push("@%p_in bra L_OUTER_DONE;".into());
        body.push("L_OUTER_TILE:".into());
        body.push("setp.eq.u32 %p_in, %r_tile, 0;".into());
        body.push("setp.ge.u32 %p_pair0, %r_tile, 3;".into());
        body.push("selp.u32 %r_tile_y, 3, 2, %p_pair0;".into());
        body.push("selp.u32 %r_tile_y, 1, %r_tile_y, %p_in;".into());
        body.push("sub.u32 %r_idx, %r_tile, 3;".into());
        body.push("sub.u32 %r_tile_x, %r_tile, 1;".into());
        body.push("selp.u32 %r_tile_x, %r_idx, %r_tile_x, %p_pair0;".into());
        body.push("selp.u32 %r_tile_x, 0, %r_tile_x, %p_in;".into());
        body.push("shl.b32 %r_tile_y, %r_tile_y, 4;".into());
        body.push("shl.b32 %r_tile_x, %r_tile_x, 4;".into());
        for i in 0..8 {
            body.push(format!("mov.f32 %f_pair{i}, 0f00000000;"));
        }
        emit_readout_mask(body, readout, "%p_pair4", "%r_tile_x", "%r_tile_y");
        body.push("add.u32 %r_idx, %r_tile_x, 8;".into());
        emit_readout_mask(body, readout, "%p_pair5", "%r_idx", "%r_tile_y");
        body.push("or.pred %p_in, %p_pair4, %p_pair5;".into());
        body.push("@!%p_in bra L_OUTER_WRITE;".into());
        emit_outer_body(body, 2, 4, None);
        body.push(format!("add.u32 %r_tile, %r_tile, {};", threads / 32));
        body.push("setp.lt.u32 %p_in, %r_tile, 6;".into());
        body.push("@%p_in bra L_OUTER_TILE;".into());
        body.push("L_OUTER_DONE:".into());
    }

    // Level 2: 4 lower-left 8×8 `(1,0)` blocks inside the four diagonal 16×16 blocks.
    // On 128 threads (4 warps), Warps 2 and 3 take 2 each so every warp executes 32 `mma.sync`s.
    let step8 = if threads == 128 {
        body.push("shr.u32 %r_tile, %r_tid, 5;".into());
        body.push("setp.lt.u32 %p_in, %r_tile, 2;".into());
        body.push("@%p_in bra L_OFF8_DONE;".into());
        body.push("sub.u32 %r_tile, %r_tile, 2;".into());
        2u32
    } else {
        body.push("shr.u32 %r_tile, %r_tid, 5;".into());
        body.push("setp.ge.u32 %p_in, %r_tile, 4;".into());
        body.push("@%p_in bra L_OFF8_DONE;".into());
        threads / 32
    };
    body.push("L_OFF8_TILE:".into());
    body.push("shl.b32 %r_tile_x, %r_tile, 4;".into());
    body.push("add.u32 %r_tile_y, %r_tile_x, 8;".into());
    for i in 0..4 {
        body.push(format!("mov.f32 %f_pair{i}, 0f00000000;"));
    }
    emit_readout_mask(body, readout, "%p_pair4", "%r_tile_x", "%r_tile_y");
    body.push("@!%p_pair4 bra L_OFF8_WRITE;".into());
    body.push("sub.u32 %r_anchor, %r_tile_y, 1;".into());
    body.push("add.u32 %r_quad_y, %r_tile_y, %r_bit;".into());
    body.push("add.u32 %r_quad_x, %r_tile_x, %r_bit;".into());
    if docs {
        emit_document_first_row(body, "%r_dfirst", "%r_quad_y");
        body.push("setp.le.u32 %p_pair0, %r_dfirst, %r_anchor;".into());
        emit_document_first_row(body, "%r_dfirst", "%r_anchor");
        body.push("setp.ge.u32 %p_pair2, %r_quad_x, %r_dfirst;".into());
    }
    body.push("mov.u32 %r_d, %r_part;".into());
    if req.key_dim > 16 {
        body.push("L_OFF8_DIM:".into());
    }
    for half in 0..2 {
        body.push(format!("add.u32 %r_dc, %r_d, {};", half * 8));
        body.push("shl.b32 %r_dcb, %r_dc, 1;".into());
        logs(body, "%r_anchor", "%f_rg");
        body.push("mov.u32 %r_lr, %r_quad_y;".into());
        load_and_scale(body, rows, false, "%p_pair0", 2 * half);
        body.push(format!("mov.b32 %b_piece{}, 0;", 2 * half + 1));
        body.push("mov.u32 %r_lr, %r_quad_x;".into());
        load_and_scale(body, "%r_k_addr", true, "%p_pair2", 4 + half);
    }
    multiply_fragments_into(body, req.dtype, 0);
    if req.key_dim > 16 {
        body.push("add.u32 %r_d, %r_d, 16;".into());
        body.push(format!("setp.lt.u32 %p_in, %r_d, {};", req.key_dim));
        body.push("@%p_in bra L_OFF8_DIM;".into());
    }
    body.push("L_OFF8_WRITE:".into());
    body.push("add.u32 %r_lr, %r_tile_y, %r_bit;".into());
    body.push("add.u32 %r_quad_x, %r_tile_x, %r_part;".into());
    store_pair(body, spec, core, product, readout, "%r_quad_x", 0);
    body.push(format!("add.u32 %r_tile, %r_tile, {step8};"));
    body.push("setp.lt.u32 %p_in, %r_tile, 4;".into());
    body.push("@%p_in bra L_OFF8_TILE;".into());
    body.push("L_OFF8_DONE:".into());
}

/// Computes the row and 2-column coordinate for lane `part` (`0..7`) of a 4×4 block at
/// `(quad_y, quad_x)` and stores its reduced pair via `store_pair`.
fn store_4x4_pair(
    body: &mut Vec<String>, spec: ChunkRecurrenceBwdSpec, core: bool, product: Product, mask_kind: ChunkReadout,
) {
    body.push("shr.u32 %r_lr, %r_part, 1;".into());
    body.push("add.u32 %r_lr, %r_lr, %r_quad_y;".into());
    body.push("and.b32 %r_bit, %r_part, 1;".into());
    body.push(format!("mad.lo.u32 %r_bit, %r_bit, {STORES}, %r_quad_x;"));
    store_pair(body, spec, core, product, mask_kind, "%r_bit", 0);
}

/// Level 3: 8 lower-left 4×4 `(1,0)` blocks (`[q+4..q+8) × [q..q+4)`), 16 lanes each (1 wave on
/// 128 threads), factored at `anchor = q + 3` so only 8 `ex2` execute per 16-key step.
#[allow(clippy::too_many_arguments)]
fn factored_4x4_blocks(
    body: &mut Vec<String>, spec: ChunkRecurrenceBwdSpec, dk_pad: u32, (core, tma_g): (bool, bool), threads: u32,
    product: Product, (rows, mask_kind, exponent): (&str, ChunkReadout, ChunkReadout),
) {
    let req = spec.req;
    let pow = if req.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };
    let docs = documents_within(spec);
    body.push("shr.u32 %r_tile, %r_tid, 4;".into());
    body.push("and.b32 %r_part, %r_tid, 15;".into());
    if threads < 128 {
        body.push("L_FACT4_TILE:".into());
    }
    body.push("shl.b32 %r_quad_x, %r_tile, 3;".into());
    body.push("add.u32 %r_quad_y, %r_quad_x, 4;".into());
    body.push("sub.u32 %r_anchor, %r_quad_y, 1;".into());
    for p in 0..PAIRS {
        body.push(format!("mov.f32 %f_pair{p}, 0f00000000;"));
    }
    emit_readout_mask(body, mask_kind, "%p_in", "%r_quad_x", "%r_quad_y");
    body.push("@!%p_in bra L_FACT4_WRITE;".into());
    if docs {
        for i in 0..SIDE {
            body.push(format!("add.u32 %r_lr, %r_quad_y, {i};"));
            emit_document_first_row(body, "%r_dfirst", "%r_lr");
            body.push(format!("setp.le.u32 %p_pair{i}, %r_dfirst, %r_anchor;"));
        }
        emit_document_first_row(body, "%r_dfirst", "%r_anchor");
        for j in 0..SIDE {
            body.push(format!("add.u32 %r_lc, %r_quad_x, {j};"));
            body.push(format!("setp.ge.u32 %p_pair{}, %r_lc, %r_dfirst;", SIDE + j));
        }
    }
    body.push("mov.u32 %r_d, %r_part;".into());
    if req.key_dim > 16 {
        body.push("L_FACT4_DIM:".into());
    }
    body.push("shl.b32 %r_dcb, %r_d, 1;".into());
    emit_query_exponent(
        body, ChunkReadout::After, "%r_anchor", Some(("%r_d", req.key_dim, tma_g)), &["%f_keep"], "%r_saddr",
    );
    load_side(body, spec, core, tma_g, dk_pad * 2, (rows, "%r_quad_y", "%f_left", "%f_lg"), exponent, true);
    load_side(body, spec, core, tma_g, dk_pad * 2, ("%r_k_addr", "%r_quad_x", "%f_right", "%f_rg"), ChunkReadout::After, true);
    for i in 0..SIDE {
        body.push(format!("sub.f32 %f_dg, %f_lg{i}, %f_keep;"));
        if docs {
            body.push(format!("selp.f32 %f_dg, %f_dg, 0fFF800000, %p_pair{i};"));
            body.push(format!("selp.f32 %f_left{i}, %f_left{i}, 0f00000000, %p_pair{i};"));
        }
        body.push(format!("{pow} %f_dg, %f_dg;"));
        body.push(format!("mul.f32 %f_left{i}, %f_left{i}, %f_dg;"));
    }
    for j in 0..SIDE {
        body.push(format!("sub.f32 %f_dg, %f_keep, %f_rg{j};"));
        if docs {
            let pred = SIDE + j;
            body.push(format!("selp.f32 %f_dg, %f_dg, 0fFF800000, %p_pair{pred};"));
            body.push(format!("selp.f32 %f_right{j}, %f_right{j}, 0f00000000, %p_pair{pred};"));
        }
        body.push(format!("{pow} %f_dg, %f_dg;"));
        body.push(format!("mul.f32 %f_right{j}, %f_right{j}, %f_dg;"));
    }
    for i in 0..SIDE {
        for j in 0..SIDE {
            let p = i * SIDE + j;
            body.push(format!("fma.rn.f32 %f_pair{p}, %f_left{i}, %f_right{j}, %f_pair{p};"));
        }
    }
    if req.key_dim > 16 {
        body.push("add.u32 %r_d, %r_d, 16;".into());
        body.push(format!("setp.lt.u32 %p_in, %r_d, {};", req.key_dim));
        body.push("@%p_in bra L_FACT4_DIM;".into());
    }
    for p in 0..PAIRS {
        emit_exchange(body, &format!("%f_pair{p}"), "%f_tmp", 8);
        body.push(format!("add.f32 %f_pair{p}, %f_pair{p}, %f_tmp;"));
    }
    reduce(body);
    body.push("L_FACT4_WRITE:".into());
    body.push("setp.lt.u32 %p_in, %r_part, 8;".into());
    body.push("@!%p_in bra L_FACT4_NEXT;".into());
    store_4x4_pair(body, spec, core, product, mask_kind);
    body.push("L_FACT4_NEXT:".into());
    if threads < 128 {
        body.push(format!("add.u32 %r_tile, %r_tile, {};", threads / 16));
        body.push("setp.lt.u32 %p_in, %r_tile, 8;".into());
        body.push("@%p_in bra L_FACT4_TILE;".into());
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
    body: &mut Vec<String>, spec: ChunkRecurrenceBwdSpec, dk_pad: u32, core: bool, tma_g: bool, threads: u32, product: Product,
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
    let pow = if req.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };
    let docs = documents_within(spec);
    body.push("shr.u32 %r_tile, %r_tid, 3;".into());
    body.push(format!("and.b32 %r_part, %r_tid, {};", LANES - 1));
    if threads < 128 {
        body.push("L_GRAM_TILE:".into());
    }
    body.push("shl.b32 %r_quad_y, %r_tile, 2;".into());
    body.push("mov.u32 %r_quad_x, %r_quad_y;".into());
    for p in 0..PAIRS {
        body.push(format!("mov.f32 %f_pair{p}, 0f00000000;"));
    }
    let any_active = (0..SIDE).any(|i| (0..SIDE).any(|j| diag4_pair_active(mask_kind, i, j)));
    if any_active {
        if docs {
            for i in 1..SIDE {
                if (0..i).any(|j| diag4_pair_active(mask_kind, i, j)) {
                    body.push(format!("add.u32 %r_lr, %r_quad_y, {i};"));
                    emit_document_first_row(body, "%r_dfirst", "%r_lr");
                    for j in 0..i {
                        if diag4_pair_active(mask_kind, i, j) {
                            body.push(format!("add.u32 %r_lc, %r_quad_x, {j};"));
                            body.push(format!("setp.ge.u32 %p_pair{}, %r_lc, %r_dfirst;", i * SIDE + j));
                        }
                    }
                }
            }
        }
        let same_logs = exponent == ChunkReadout::After;
        let same_vals = same_logs && rows == "%r_k_addr";
        body.push("mov.u32 %r_d, %r_part;".into());
        body.push("L_GRAM_DIM:".into());
        body.push("shl.b32 %r_dcb, %r_d, 1;".into());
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
                    body.push(format!("fma.rn.f32 %f_pair{p}, %f_left{i}, {right_j}, %f_pair{p};"));
                    continue;
                }
                let rg_j = if same_logs { format!("%f_lg{j}") } else { format!("%f_rg{j}") };
                body.push(format!("sub.f32 %f_dg, %f_lg{i}, {rg_j};"));
                if docs {
                    body.push(format!("selp.f32 %f_dg, %f_dg, 0fFF800000, %p_pair{p};"));
                }
                body.push(format!("{pow} %f_dg, %f_dg;"));
                if docs {
                    body.push(format!("selp.f32 %f_tmp, %f_left{i}, 0f00000000, %p_pair{p};"));
                    body.push(format!("mul.f32 %f_tmp, %f_tmp, {right_j};"));
                } else {
                    body.push(format!("mul.f32 %f_tmp, %f_left{i}, {right_j};"));
                }
                body.push(format!("fma.rn.f32 %f_pair{p}, %f_tmp, %f_dg, %f_pair{p};"));
            }
        }
        body.push(format!("add.u32 %r_d, %r_d, {LANES};"));
        body.push(format!("setp.lt.u32 %p_in, %r_d, {};", req.key_dim));
        body.push("@%p_in bra L_GRAM_DIM;".into());
        reduce(body);
    }
    store_4x4_pair(body, spec, core, product, mask_kind);
    if threads < 128 {
        body.push(format!("add.u32 %r_tile, %r_tile, {};", threads / 8));
        body.push(format!("setp.lt.u32 %p_in, %r_tile, {};", CHUNK / 4));
        body.push("@%p_in bra L_GRAM_TILE;".into());
    }
}

fn store_pair(
    body: &mut Vec<String>, spec: ChunkRecurrenceBwdSpec, core: bool, product: Product,
    mask_kind: ChunkReadout, col: &str, first: u32,
) {
    // Each lane owns two consecutive columns. Read the row's write
    // gate once and keep both values in the same matrix word.
    let scores = ["%f_left0", "%f_left1"];
    let weighted = ["%f_right0", "%f_right1"];
    let pack = pack_instruction(spec.req.dtype);
    let wide = |body: &mut Vec<String>, base: &str| {
        body.push(format!("mad.lo.u32 %r_i, %r_lr, {CHUNK}, {col};"));
        body.push(format!("mad.lo.u32 %r_saddr, %r_i, 4, {base};"));
    };
    let narrow = |body: &mut Vec<String>, base, lo: &str, hi: &str| {
        body.push(format!("{pack} %r_pk0, {hi}, {lo};"));
        body.push(format!("shl.b32 %r_lcb, {col}, 1;"));
        emit_tile_addr(body, core, base, "%r_lr", "%r_lcb", CHUNK, CHUNK * 2);
        body.push("st.shared.b32 [%r_saddr], %r_pk0;".into());
    };
    let lo = format!("%f_pair{first}");
    let hi = format!("%f_pair{}", first + 1);
    match product {
        Product::Readout => narrow(body, "%r_s_addr", &lo, &hi),
        Product::Solve => {
            body.push("mad.lo.u32 %r_saddr, %r_lr, 4, %r_b_addr;".into());
            body.push("ld.shared.f32 %f_old, [%r_saddr];".into());
            body.push(format!("mul.f32 %f_left0, {lo}, %f_old;"));
            body.push(format!("mul.f32 %f_left1, {hi}, %f_old;"));
            wide(body, "%r_a_addr");
            body.push("st.shared.v2.f32 [%r_saddr], {%f_left0, %f_left1};".into());
        }
        Product::Pullback { beta } => {
            if documents_within(spec) {
                emit_document_first_row(body, "%r_dfirst", "%r_lr");
            }
            body.push("mad.lo.u32 %r_saddr, %r_lr, 4, %r_vec_addr;".into());
            body.push(format!("ld.shared.f32 %f_old, [%r_saddr + {beta}];"));
            wide(body, "%r_f1_addr");
            body.push("ld.shared.v2.f32 {%f_left0, %f_left1}, [%r_saddr];".into());
            for (p, (score, delta)) in scores.into_iter().zip(weighted).enumerate() {
                body.push(format!("add.u32 %r_lc, {col}, {p};"));
                mask(body, spec, mask_kind, "%p_in");
                body.push(format!("neg.f32 {score}, {score};"));
                body.push(format!("@!%p_in mov.f32 {score}, 0f00000000;"));
                body.push(format!("mul.f32 {delta}, {score}, %f_old;"));
                body.push(format!("mul.f32 {score}, {score}, %f_pair{};", first + p as u32));
            }
            body.push("st.shared.v2.f32 [%r_saddr], {%f_left0, %f_left1};".into());
            narrow(body, "%r_s16_addr", weighted[0], weighted[1]);
        }
    }
}

mod gradient;

pub(super) use gradient::{Gradient, OffDiagTc, load_quad, pull};

