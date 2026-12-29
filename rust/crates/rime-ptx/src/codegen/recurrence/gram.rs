//! Relative-exponent products for keywise decay. Across a 16-token boundary
//! a warp factors the gate and multiplies two fragments. Within a block it
//! computes the masked differences directly, eight lanes to each quadrant.

use crate::codegen::ir::{MmaDType, PtxRegDecl, PtxType};

use super::chunk_bwd::{
    ChunkReadout, ChunkRecurrenceBwdSpec, emit_pack_quad, emit_query_exponent, emit_readout_mask,
    emit_tile_addr, emit_unpack_16_to_f32,
};
use super::heads::{CHUNK, documents_within, emit_document_first_row, emit_key_range, emit_row_address, token_stride};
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

pub(super) fn registers() -> [PtxRegDecl; 11] {
    [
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
    ]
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
    let dtype = ty.ptx_elem();
    let k = if ty == MmaDType::Tf32 { 8 } else { 16 };
    let acc = format!("{{%f_pair{}, %f_pair{}, %f_pair{}, %f_pair{}}}", first, first + 1, first + 2, first + 3);
    body.push(format!("mma.sync.aligned.m16n8k{k}.row.col.f32.{dtype}.{dtype}.f32 {acc}, {{%b_piece0, %b_piece1, %b_piece2, %b_piece3}}, {{%b_piece4, %b_piece5}}, {acc};"));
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

    // Level 1: 6 strictly-lower 16×16 blocks (Warps 0,1 take 2 each; Warps 2,3 take 1 each).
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
        body.push("setp.ge.u32 %p_pair2, %r_quad_x, %r_dfirst;".into());
        body.push("add.u32 %r_idx, %r_quad_x, 8;".into());
        body.push("setp.ge.u32 %p_pair3, %r_idx, %r_dfirst;".into());
    }
    body.push("mov.u32 %r_d, %r_part;".into());
    if req.key_dim > 16 {
        body.push("L_OUTER_DIM:".into());
    }
    // Load anchor + scaled Q once across both 8-column key panels of the 16x16 block.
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
    body.push("@!%p_pair5 bra L_OUTER_PANEL1_SKIP;".into());
    for half in 0..2 {
        body.push(format!("add.u32 %r_dc, %r_d, {};", half * 8));
        body.push("shl.b32 %r_dcb, %r_dc, 1;".into());
        body.push(format!("mov.f32 %f_rg0, %f_right{};", half * 2));
        body.push(format!("mov.f32 %f_rg1, %f_right{};", half * 2 + 1));
        body.push("add.u32 %r_lr, %r_quad_x, 8;".into());
        load_and_scale(body, "%r_k_addr", true, "%p_pair3", 4 + half);
    }
    multiply_fragments_into(body, req.dtype, 4);
    body.push("L_OUTER_PANEL1_SKIP:".into());
    if req.key_dim > 16 {
        body.push("add.u32 %r_d, %r_d, 16;".into());
        body.push(format!("setp.lt.u32 %p_in, %r_d, {};", req.key_dim));
        body.push("@%p_in bra L_OUTER_DIM;".into());
    }
    body.push("L_OUTER_WRITE:".into());
    body.push("add.u32 %r_quad_y, %r_tile_y, %r_bit;".into());
    for panel in 0..2 {
        body.push(format!("add.u32 %r_quad_x, %r_tile_x, {};", panel * 8));
        body.push("add.u32 %r_quad_x, %r_quad_x, %r_part;".into());
        for line in 0..2 {
            body.push(format!("add.u32 %r_lr, %r_quad_y, {};", line * 8));
            store_pair(body, spec, core, product, readout, "%r_quad_x", panel * 4 + line * 2);
        }
    }
    body.push(format!("add.u32 %r_tile, %r_tile, {};", threads / 32));
    body.push("setp.lt.u32 %p_in, %r_tile, 6;".into());
    body.push("@%p_in bra L_OUTER_TILE;".into());
    body.push("L_OUTER_DONE:".into());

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

/// The readout's two partials add into fp32 dQ and dK. The solve multiplies the reads'
/// partial by the current row's scale before adding it, then returns both sides and dG.
#[derive(Clone, Copy)]
pub(super) enum Gradient {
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

/// Four contiguous token elements at the shared address, widened to fp32.
pub(super) fn load_quad(body: &mut Vec<String>, values: Quad, dtype: MmaDType) {
    if dtype == MmaDType::Tf32 {
        body.push(format!("ld.shared.v4.f32 {{{}}}, [%r_saddr];", values.join(", ")));
        return;
    }
    body.push("ld.shared.v2.b32 {%r_pk0, %r_pk1}, [%r_saddr];".into());
    for (pair, &[low, high]) in values.as_chunks::<2>().0.iter().enumerate() {
        body.push(format!("mov.b32 {{%h0, %h1}}, %r_pk{pair};"));
        emit_unpack_16_to_f32(body, low, dtype);
        body.push("mov.b16 %h0, %h1;".into());
        emit_unpack_16_to_f32(body, high, dtype);
    }
}

fn exponents(body: &mut Vec<String>, row: &str, width: u32, tma_g: bool, dest: Quad, readout: ChunkReadout) {
    emit_query_exponent(body, readout, row, Some(("%r_d", width, tma_g)), &dest, "%r_saddr");
}

/// A warp owns 16 tokens by eight keys. For the reads' gradient it
/// contracts all earlier blocks, for the writes' all later ones. The
/// exponent at the boundary factors out of the whole contraction.
struct GradientTile<'a> {
    tag: &'a str,
    gradient: Gradient,
    spec: ChunkRecurrenceBwdSpec,
    core: bool,
    tma_g: bool,
    width: u32,
    pitch: u32,
    before: bool,
    readout: ChunkReadout,
}

impl GradientTile<'_> {
    fn solve_address(&self, body: &mut Vec<String>, i: &str, j: &str) {
        body.push(format!("shl.b32 %r_lcb, {j}, 1;"));
        emit_tile_addr(body, self.core, "%r_s16_addr", i, "%r_lcb", CHUNK, CHUNK * 2);
    }

    /// The solve already masked and rounded dS when it stored the Gram.
    /// Keep the packed word for consecutive columns. For its transpose
    /// the two halves come from adjacent rows of the physical tile.
    fn solve_pair(&self, body: &mut Vec<String>, column: bool, slot: u32) {
        if column {
            for element in 0..2 {
                body.push(format!("add.u32 %r_lc, %r_quad_x, {element};"));
                self.solve_address(body, "%r_lc", "%r_lr");
                body.push(format!("ld.shared.b16 %h{element}, [%r_saddr];"));
            }
            body.push(format!("mov.b32 %b_piece{slot}, {{%h0, %h1}};"));
        } else {
            self.solve_address(body, "%r_lr", "%r_quad_x");
            body.push(format!("ld.shared.b32 %b_piece{slot}, [%r_saddr];"));
        }
    }

    fn score(&self, body: &mut Vec<String>, i: &str, j: &str, dst: &str, pair: bool) {
        match self.gradient {
            Gradient::Readout { .. } => {
                super::chunk_bwd::emit_f32_swizzle_off(body, "%r_saddr", "%r_ds_addr", i, j, CHUNK);
                if pair {
                    body.push(format!("ld.shared.v2.f32 {{{dst}, %f_left1}}, [%r_saddr];"));
                } else {
                    body.push(format!("ld.shared.f32 {dst}, [%r_saddr];"));
                }
            }
            Gradient::Solve { .. } => {
                self.solve_address(body, i, j);
                body.push("ld.shared.b16 %h0, [%r_saddr];".into());
                emit_unpack_16_to_f32(body, dst, self.spec.req.dtype);
            }
        }
    }

    fn product(&self, body: &mut Vec<String>, column: bool, side: &str) {
        let req = self.spec.req;
        let pack = pack_instruction(req.dtype);
        let pow = if req.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };
        let docs = documents_within(self.spec);
        let tag = format!("{}_{}", self.tag, if column { "LATER" } else { "EARLIER" });
        for i in 0..4 {
            body.push(format!("mov.f32 %f_pair{i}, 0f00000000;"));
        }
        if column {
            body.push("add.u32 %r_j, %r_tile_y, 16;".into());
            body.push("add.u32 %r_anchor, %r_tile_y, 15;".into());
            body.push(format!("setp.ge.u32 %p_in, %r_j, {CHUNK};"));
        } else {
            body.push("mov.u32 %r_j, 0;".into());
            body.push("sub.u32 %r_anchor, %r_tile_y, 1;".into());
            body.push("setp.eq.u32 %p_in, %r_tile_y, 0;".into());
        }
        body.push(format!("@%p_in bra L_{tag}_ZERO;"));
        body.push("add.u32 %r_dc, %r_tile_x, %r_quad_y;".into());
        let tma_g = self.tma_g;
        let log = |body: &mut Vec<String>, row, dst| {
            emit_query_exponent(body, ChunkReadout::After, row, Some(("%r_dc", self.width, tma_g)), &[dst], "%r_saddr");
        };
        log(body, "%r_anchor", "%f_rg0");
        if docs && !column {
            emit_document_first_row(body, "%r_dfirst1", "%r_anchor");
        }
        body.push(format!("L_{tag}:"));
        if matches!(self.readout, ChunkReadout::Apart { .. }) {
            let (i, j) = if column { ("%r_j", "%r_tile_y") } else { ("%r_tile_y", "%r_j") };
            emit_readout_mask(body, self.readout, "%p_in", j, i);
            body.push(format!("@!%p_in bra L_{tag}_ADVANCE;"));
        }
        // A is dS (or its transpose). A raw readout score is a sum of
        // value products: keep its exponent range through the contraction
        // and use TF32's ten fraction bits where the tokens are f16.
        let wide_score = matches!(self.gradient, Gradient::Readout { .. }) && req.dtype == MmaDType::F16;
        let ty = if wide_score { MmaDType::Tf32 } else { req.dtype };
        let elements = if wide_score { 1 } else { 2 };
        let fill = |body: &mut Vec<String>, slot, value| {
            if wide_score {
                let word = format!("%b_piece{slot}");
                body.push(format!("mov.b32 {word}, {value}0;"));
                crate::codegen::attention::emit_tf32_nearest(body, &[&word]);
            } else {
                body.push(format!("{pack} %b_piece{slot}, {value}1, {value}0;"));
            }
        };
        for step in 0..2 / elements {
            for half in 0..2 {
                let offset = (2 * step + half) * 4 * elements;
                body.push(format!("add.u32 %r_quad_x, %r_j, {offset};"));
                if wide_score {
                    body.push("shr.u32 %r_idx, %r_part, 1;".into());
                    body.push("add.u32 %r_quad_x, %r_quad_x, %r_idx;".into());
                } else {
                    body.push("add.u32 %r_quad_x, %r_quad_x, %r_part;".into());
                }
                for element in 0..elements {
                    body.push(format!("add.u32 %r_lr, %r_quad_x, {element};"));
                    body.push("shl.b32 %r_lcb, %r_dc, 1;".into());
                    emit_tile_addr(body, self.core, side, "%r_lr", "%r_lcb", CHUNK, self.pitch * 2);
                    body.push("ld.shared.b16 %h0, [%r_saddr];".into());
                    emit_unpack_16_to_f32(body, &format!("%f_right{element}"), req.dtype);
                    if docs {
                        if column {
                            emit_document_first_row(body, "%r_dfirst", "%r_lr");
                            body.push("setp.le.u32 %p_doc, %r_dfirst, %r_anchor;".into());
                        } else {
                            body.push("setp.ge.u32 %p_doc, %r_lr, %r_dfirst1;".into());
                        }
                    }
                    if column && self.before {
                        body.push("sub.u32 %r_lr, %r_lr, 1;".into());
                    }
                    log(body, "%r_lr", "%f_lg0");
                    let (hi, lo) = if column { ("%f_lg0", "%f_rg0") } else { ("%f_rg0", "%f_lg0") };
                    body.push(format!("sub.f32 %f_dg, {hi}, {lo};"));
                    if docs {
                        body.push("selp.f32 %f_dg, %f_dg, 0fFF800000, %p_doc;".into());
                    }
                    body.push(format!("{pow} %f_dg, %f_dg;"));
                    body.push(format!("mul.f32 %f_right{element}, %f_right{element}, %f_dg;"));
                }
                fill(body, half + 4, "%f_right");
                for line in 0..2 {
                    let (i, j) = if column { ("%r_lc", "%r_lr") } else { ("%r_lr", "%r_lc") };
                    body.push("add.u32 %r_lr, %r_tile_y, %r_quad_y;".into());
                    if line != 0 {
                        body.push("add.u32 %r_lr, %r_lr, 8;".into());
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
                        body.push(format!("add.u32 %r_lc, %r_quad_x, {element};"));
                        let dst = format!("%f_left{element}");
                        if column || element == 0 {
                            self.score(body, i, j, &dst, !column && elements == 2);
                        }
                        if docs {
                            if column {
                                emit_document_first_row(body, "%r_dfirst", i);
                            }
                            body.push(format!("setp.ge.u32 %p_doc, {j}, %r_dfirst;"));
                            body.push(format!("selp.f32 {dst}, {dst}, 0f00000000, %p_doc;"));
                        }
                    }
                    fill(body, slot, "%f_left");
                }
            }
            multiply_fragments(body, ty);
        }
        if matches!(self.readout, ChunkReadout::Apart { .. }) {
            body.push(format!("L_{tag}_ADVANCE:"));
        }
        body.push("add.u32 %r_j, %r_j, 16;".into());
        let end = if column { CHUNK.to_string() } else { "%r_tile_y".into() };
        body.push(format!("setp.lt.u32 %p_in, %r_j, {end};"));
        body.push(format!("@%p_in bra L_{tag};"));
        body.push(format!("L_{tag}_ZERO:"));

        // The two lanes that own adjacent pairs exchange their other row.
        let sums = if column { COLUMN } else { ROW };
        body.push("setp.eq.u32 %p_in, %r_bit, 0;".into());
        for i in 0..2 {
            body.push(format!("selp.f32 %f_send, %f_pair{}, %f_pair{i}, %p_in;", i + 2));
            emit_exchange(body, "%f_send", "%f_tmp", 1);
            body.push(format!("selp.f32 {}, %f_pair{i}, %f_tmp, %p_in;", sums[i]));
            body.push(format!("selp.f32 {}, %f_tmp, %f_pair{}, %p_in;", sums[i + 2], i + 2));
        }
        self.coordinates(body);
        body.push(format!("setp.eq.u32 %p_in, %r_tile_y, {};", if column { CHUNK - 16 } else { 0 }));
        body.push(format!("@%p_in bra L_{tag}_DONE;"));
        if docs {
            if column {
                emit_document_first_row(body, "%r_dfirst", "%r_anchor");
                body.push("setp.ge.u32 %p_doc, %r_lr, %r_dfirst;".into());
            } else {
                emit_document_first_row(body, "%r_dfirst", "%r_lr");
                body.push("setp.le.u32 %p_doc, %r_dfirst, %r_anchor;".into());
            }
        }
        exponents(body, "%r_anchor", self.width, tma_g, OTHER, ChunkReadout::After);
        let (hi, lo) = if column { (OTHER, G) } else { (if self.before { GQ } else { G }, OTHER) };
        for ((sum, a), b) in sums.into_iter().zip(hi).zip(lo) {
            body.push(format!("sub.f32 %f_dg, {a}, {b};"));
            if docs {
                body.push("selp.f32 %f_dg, %f_dg, 0fFF800000, %p_doc;".into());
            }
            body.push(format!("{pow} %f_dg, %f_dg;"));
            body.push(format!("mul.f32 {sum}, {sum}, %f_dg;"));
        }
        body.push(format!("L_{tag}_DONE:"));
    }

    fn coordinates(&self, body: &mut Vec<String>) {
        body.push("mad.lo.u32 %r_lr, %r_bit, 8, %r_quad_y;".into());
        body.push("add.u32 %r_lr, %r_lr, %r_tile_y;".into());
        body.push("and.b32 %r_d, %r_part, 4;".into());
        body.push("add.u32 %r_d, %r_d, %r_tile_x;".into());
    }
}
/// Both sides of a relative product, in token order within each document. The reads'
/// side sums earlier writes, and the keys' side sums later reads. For the solve the
/// diagonal is empty but both operands use their own token's exponent.
pub(super) fn pull(
    body: &mut Vec<String>, spec: ChunkRecurrenceBwdSpec, core: bool, tma_g: bool, threads: u32, gradient: Gradient,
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
    let pow = if req.accurate { "ex2.approx.f32" } else { "ex2.approx.ftz.f32" };
    let tile = |body: &mut Vec<String>, base: &str, row: &str, dest: Quad| {
        body.push("shl.b32 %r_lcb, %r_d, 1;".into());
        emit_tile_addr(body, core, base, row, "%r_lcb", CHUNK, pitch * 2);
        load_quad(body, dest, req.dtype);
    };
    let block = GradientTile { tag: &tag, gradient, spec, core, tma_g, width, pitch, before, readout };
    body.push("shr.u32 %r_tile, %r_tid, 5;".into());
    body.push("and.b32 %r_bit, %r_tid, 1;".into());
    body.push("and.b32 %r_part, %r_tid, 3;".into());
    body.push("shl.b32 %r_part, %r_part, 1;".into());
    body.push("shr.u32 %r_quad_y, %r_tid, 2;".into());
    body.push("and.b32 %r_quad_y, %r_quad_y, 7;".into());
    body.push(format!("L_{tag}_TILE:"));
    body.push(format!("rem.u32 %r_tile_y, %r_tile, {};", CHUNK / 16));
    body.push("shl.b32 %r_tile_y, %r_tile_y, 4;".into());
    body.push(format!("div.u32 %r_tile_x, %r_tile, {};", CHUNK / 16));
    body.push(format!("mad.lo.u32 %r_tile_x, %r_tile_x, 8, {offset};"));
    if offset + stripe > width {
        body.push(format!("setp.ge.u32 %p_in, %r_tile_x, {width};"));
        body.push(format!("@%p_in bra L_{tag}_NEXT;"));
    }
    block.coordinates(body);
    exponents(body, "%r_lr", width, tma_g, G, ChunkReadout::After);
    if before {
        exponents(body, "%r_lr", width, tma_g, GQ, ChunkReadout::Before);
    }
    block.product(body, false, right);
    block.product(body, true, left);
    body.push(format!("sub.u32 %r_lc, %r_d, {offset};"));
    body.push(format!("mad.lo.u32 %r_i, %r_lr, {stripe}, %r_lc;"));
    body.push("shr.u32 %r_i, %r_i, 2;".into());
    // Scan the diagonal block once. All lanes traverse their document
    // in token order. Earlier partners contribute to the row gradient,
    // later ones to the column gradient, with the same triangular score.
    // An inclusive read also consumes its own token on both sides. It
    // is the first column term, and the loop takes it last for the row.
    if readout == ChunkReadout::After {
        block.score(body, "%r_lr", "%r_lr", "%f_tmp", false);
        tile(body, left, "%r_lr", KEY);
        for (sum, k) in COLUMN.into_iter().zip(KEY) {
            // Round the score product before the sum, as in the
            // off-diagonal update where the FMA applies the decay.
            body.push(format!("mul.rn.f32 {k}, %f_tmp, {k};"));
            body.push(format!("add.f32 {sum}, {sum}, {k};"));
        }
    }
    let end = emit_key_range(body, documents_within(spec), "%r_lr");
    body.push("max.u32 %r_j, %r_j, %r_tile_y;".into());
    body.push("add.u32 %r_idx, %r_tile_y, 16;".into());
    body.push(format!("min.u32 %r_dend, %r_idx, {end};"));
    body.push(format!("L_{tag}_PAIR:"));
    body.push("setp.le.u32 %p_pair0, %r_j, %r_lr;".into());
    body.push("max.u32 %r_anchor, %r_lr, %r_j;".into());
    body.push("min.u32 %r_quad_x, %r_lr, %r_j;".into());
    if readout != ChunkReadout::After {
        emit_readout_mask(body, readout, "%p_in", "%r_quad_x", "%r_anchor");
        body.push(format!("@!%p_in bra L_{tag}_ADVANCE;"));
    }
    block.score(body, "%r_anchor", "%r_quad_x", "%f_tmp", false);
    if before {
        // A later query reads through the preceding write. The strict
        // triangle above implies its index is positive.
        body.push("mov.u32 %r_dc, %r_j;".into());
        body.push("@!%p_pair0 sub.u32 %r_dc, %r_j, 1;".into());
    }
    exponents(body, if before { "%r_dc" } else { "%r_j" }, width, tma_g, OTHER, ChunkReadout::After);
    let source = if left == right {
        left
    } else {
        body.push(format!("selp.u32 %r_dc, {right}, {left}, %p_pair0;"));
        "%r_dc"
    };
    tile(body, source, "%r_j", KEY);
    for d in 0..KEY.len() {
        let (k, other, row, col) = (KEY[d], OTHER[d], ROW[d], COLUMN[d]);
        let own = if before {
            body.push(format!("selp.f32 %f_dg, {}, {}, %p_pair0;", GQ[d], G[d]));
            "%f_dg"
        } else {
            G[d]
        };
        body.push(format!("sub.f32 %f_dg, {own}, {other};"));
        body.push("@!%p_pair0 neg.f32 %f_dg, %f_dg;".into());
        body.push(format!("{pow} %f_dg, %f_dg;"));
        body.push(format!("mul.f32 {k}, %f_tmp, {k};"));
        body.push(format!("@%p_pair0 fma.rn.f32 {row}, {k}, %f_dg, {row};"));
        body.push(format!("@!%p_pair0 fma.rn.f32 {col}, {k}, %f_dg, {col};"));
    }
    if readout != ChunkReadout::After {
        body.push(format!("L_{tag}_ADVANCE:"));
    }
    body.push("add.u32 %r_j, %r_j, 1;".into());
    body.push("setp.lt.u32 %p_ddone, %r_j, %r_dend;".into());
    body.push(format!("@%p_ddone bra L_{tag}_PAIR;"));
    match gradient {
        Gradient::Readout { .. } => {
            for (base, sums) in [("%r_dq_addr", ROW), ("%r_dk_addr", COLUMN)] {
                super::chunk_bwd::emit_f32_swizzle_off(body, "%r_saddr", base, "%r_lr", "%r_d", stripe);
                body.push(format!("ld.shared.v4.f32 {{{}}}, [%r_saddr];", PART.join(", ")));
                for (part, sum) in PART.into_iter().zip(sums) {
                    body.push(format!("add.f32 {part}, {part}, {sum};"));
                }
                body.push(format!("st.shared.v4.f32 [%r_saddr], {{{}}};", PART.join(", ")));
            }
        }
        Gradient::Solve { .. } => {
            body.push("shl.b32 %r_soff, %r_i, 4;".into());
            body.push("setp.ge.u32 %p_in, %r_lr, %r_valid;".into());
            body.push(format!("@%p_in bra L_{tag}_NEXT;"));
            body.push("add.u32 %r_saddr, %r_f1_addr, %r_soff;".into());
            body.push(format!("ld.shared.v4.f32 {{{}}}, [%r_saddr];", PART.join(", ")));
            tile(body, left, "%r_lr", OTHER);
            tile(body, right, "%r_lr", KEY);
            let ln2 = std::f32::consts::LN_2.to_bits();
            for d in 0..ROW.len() {
                let (r, k, g, value, row, col) = (OTHER[d], KEY[d], G[d], PART[d], ROW[d], COLUMN[d]);
                body.push(format!("{pow} %f_dg, {g};"));
                body.push(format!("mul.f32 {value}, {value}, %f_dg;"));
                body.push(format!("add.f32 {row}, {value}, {row};"));
                body.push(format!("mul.f32 {k}, {k}, {col};"));
                body.push(format!("neg.f32 {k}, {k};"));
                body.push(format!("fma.rn.f32 {g}, {r}, {row}, {k};"));
                body.push(format!("mul.f32 {g}, {g}, 0f{ln2:08x};"));
                if !spec.reads {
                    body.push(format!("add.f32 {col}, {row}, {col};"));
                }
            }
            let stride = token_stride(req.num_heads, width);
            let address = |body: &mut Vec<String>, dst, bytes: u32| {
                emit_row_address(body, dst, "%r_lr", stride * u64::from(bytes), "%r_d", bytes);
            };
            address(body, "%rd_gdst", 4);
            body.push(format!("st.global.v4.f32 [%rd_ptr], {{{}}};", G.join(", ")));
            if spec.reads {
                emit_pack_quad(body, ROW, req.dtype);
                address(body, "%rd_rdst", 2);
                body.push("st.global.v2.b32 [%rd_ptr], {%r_pk0, %r_pk1};".into());
            }
            emit_pack_quad(body, COLUMN, req.dtype);
            address(body, "%rd_dst", 2);
            body.push("st.global.v2.b32 [%rd_ptr], {%r_pk0, %r_pk1};".into());
            body.push(format!("L_{tag}_NEXT:"));
        }
    }
    body.push(format!("add.u32 %r_tile, %r_tile, {};", threads / 32));
    body.push(format!("setp.lt.u32 %p_in, %r_tile, {};", (CHUNK / 16) * (stripe / 8)));
    body.push(format!("@%p_in bra L_{tag}_TILE;"));
}
