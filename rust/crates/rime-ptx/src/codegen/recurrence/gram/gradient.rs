//! Backward relative-exponent contractions (`dQ`/`dK` and `dG`) for keywise decay.

use crate::codegen::ir::MmaDType;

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
fn shfl_quad(body: &mut Vec<String>, src: Quad, dst: Quad, lane_reg: &str) {
    for (s, d) in src.into_iter().zip(dst) {
        body.push(format!("mov.b32 %b_shfl_in, {s};"));
        body.push(format!("shfl.sync.idx.b32 %b_shfl_out, %b_shfl_in, {lane_reg}, 31, 0xffffffff;"));
        body.push(format!("mov.b32 {d}, %b_shfl_out;"));
    }
}

/// Factors a `2*size × 2*size` diagonal block's off-diagonal `size × size` quadrant (`size` = 8 or 4)
/// across the 16 lanes owning the 16 tokens for the same 4 keys: each lane computes its 4 `ex2`
/// factors ONCE, broadcasts its scaled token via `shfl.sync.idx.b32`, and accumulates all `size`
/// partners in full FP32 with zero SMEM `g`/`Q`/`K` loads.
#[allow(clippy::too_many_arguments)]
fn emit_cross_pull(
    body: &mut Vec<String>,
    block: &GradientTile<'_>,
    size: u32,
    same_side: bool,
    own_right: Quad,
    pow: &str,
) {
    if matches!(block.readout, ChunkReadout::Apart { ranks } if ranks >= 2 * size) {
        return;
    }
    let docs = documents_within(block.spec);
    let before = block.before;
    if size == 8 {
        body.push("add.u32 %r_anchor, %r_tile_y, 7;".into());
        body.push("and.b32 %r_dc, %r_lane, 2;".into());
        body.push("or.b32 %r_dc, %r_dc, 28;".into());
        body.push("setp.ne.u32 %p_pair0, %r_bit, 0;".into());
        body.push("add.u32 %r_dend, %r_tile_y, 8;".into());
        body.push("selp.u32 %r_dend, %r_tile_y, %r_dend, %p_pair0;".into());
        body.push("and.b32 %r_quad_x, %r_lane, 3;".into());
        body.push("xor.b32 %r_quad_x, %r_quad_x, 1;".into());
    } else {
        body.push("mad.lo.u32 %r_j, %r_bit, 8, %r_tile_y;".into());
        body.push("add.u32 %r_anchor, %r_j, 3;".into());
        body.push("and.b32 %r_dc, %r_lane, 3;".into());
        body.push("or.b32 %r_dc, %r_dc, 12;".into());
        body.push("and.b32 %r_lc, %r_quad_y, 4;".into());
        body.push("setp.ne.u32 %p_pair0, %r_lc, 0;".into());
        body.push("add.u32 %r_dend, %r_j, 4;".into());
        body.push("selp.u32 %r_dend, %r_j, %r_dend, %p_pair0;".into());
        body.push("and.b32 %r_quad_x, %r_lane, 3;".into());
        body.push("or.b32 %r_lc, %r_quad_x, 16;".into());
        body.push("selp.u32 %r_quad_x, %r_quad_x, %r_lc, %p_pair0;".into());
    }
    shfl_quad(body, G, OTHER, "%r_dc");
    if docs {
        emit_document_first_row(body, "%r_dfirst", "%r_lr");
        body.push("setp.le.u32 %p_pair1, %r_dfirst, %r_anchor;".into());
        emit_document_first_row(body, "%r_dfirst", "%r_anchor");
        body.push("setp.ge.u32 %p_pair2, %r_lr, %r_dfirst;".into());
        body.push("and.pred %p_pair1, %p_pair1, %p_pair0;".into());
        body.push("not.pred %p_in, %p_pair0;".into());
        body.push("and.pred %p_pair2, %p_pair2, %p_in;".into());
        body.push("or.pred %p_pair1, %p_pair1, %p_pair2;".into());
    }
    for d in 0..4 {
        let own_g = if before {
            body.push(format!("selp.f32 %f_dg, {}, {}, %p_pair0;", GQ[d], G[d]));
            "%f_dg"
        } else {
            G[d]
        };
        body.push(format!("sub.f32 %f_dg, {own_g}, {};", OTHER[d]));
        body.push("@!%p_pair0 neg.f32 %f_dg, %f_dg;".into());
        if docs {
            body.push("selp.f32 %f_dg, %f_dg, 0fFF800000, %p_pair1;".into());
        }
        body.push(format!("{pow} {}, %f_dg;", SCALE[d]));
        let tok = if same_side {
            OWN_LEFT[d]
        } else {
            body.push(format!("selp.f32 %f_tmp, {}, {}, %p_pair0;", OWN_LEFT[d], own_right[d]));
            "%f_tmp"
        };
        if docs {
            body.push(format!("selp.f32 %f_tmp, {tok}, 0f00000000, %p_pair1;"));
            body.push(format!("mul.f32 {}, %f_tmp, {};", KEY[d], SCALE[d]));
        } else {
            body.push(format!("mul.f32 {}, {tok}, {};", KEY[d], SCALE[d]));
        }
        body.push(format!("mov.f32 {}, 0f00000000;", ACC[d]));
    }
    for k in 0..size {
        body.push(format!("add.u32 %r_j, %r_dend, {k};"));
        body.push(format!("add.u32 %r_dc, %r_quad_x, {};", 4 * k));
        shfl_quad(body, KEY, PART, "%r_dc");
        body.push("selp.u32 %r_anchor, %r_lr, %r_j, %p_pair0;".into());
        body.push("selp.u32 %r_lc, %r_j, %r_lr, %p_pair0;".into());
        block.score(body, "%r_anchor", "%r_lc", "%f_tmp", false);
        for d in 0..4 {
            body.push(format!("fma.rn.f32 {}, %f_tmp, {}, {};", ACC[d], PART[d], ACC[d]));
        }
    }
    for d in 0..4 {
        body.push(format!("@%p_pair0 fma.rn.f32 {}, {}, {}, {};", ROW[d], ACC[d], SCALE[d], ROW[d]));
        body.push(format!("@!%p_pair0 fma.rn.f32 {}, {}, {}, {};", COLUMN[d], ACC[d], SCALE[d], COLUMN[d]));
    }
}

/// Four contiguous token elements at the shared address, widened to fp32.
pub(in crate::codegen::recurrence) fn load_quad(body: &mut Vec<String>, values: Quad, dtype: MmaDType) {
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
                emit_f32_swizzle_off(body, "%r_saddr", "%r_ds_addr", i, j, CHUNK);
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
pub(in crate::codegen::recurrence) fn pull(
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
            body.push(format!("mul.rn.f32 %f_dg, %f_tmp, {};", OWN_LEFT[d]));
            body.push(format!("add.f32 {}, {}, %f_dg;", COLUMN[d], COLUMN[d]));
            if same_side {
                body.push(format!("add.f32 {}, {}, %f_dg;", ROW[d], ROW[d]));
            } else {
                body.push(format!("mul.rn.f32 %f_dg, %f_tmp, {};", own_right[d]));
                body.push(format!("add.f32 {}, {}, %f_dg;", ROW[d], ROW[d]));
            }
        }
    }
    emit_cross_pull(body, &block, 8, same_side, own_right, pow);
    emit_cross_pull(body, &block, 4, same_side, own_right, pow);
    if !matches!(readout, ChunkReadout::Apart { ranks } if ranks >= 4) {
        let docs = documents_within(spec);
        body.push("and.b32 %r_dend, %r_lr, 0xfffffffc;".into());
        body.push("and.b32 %r_quad_x, %r_lane, 19;".into());
        if docs {
            emit_document_first_row(body, "%r_dfirst", "%r_lr");
            emit_document_end_row(body, "%r_dfirst1", "%r_lr");
        }
        for k in 0..4u32 {
            body.push(format!("add.u32 %r_j, %r_dend, {k};"));
            body.push(format!("add.u32 %r_dc, %r_quad_x, {};", 4 * k));
            shfl_quad(body, G, OTHER, "%r_dc");
            if before {
                shfl_quad(body, GQ, KEY, "%r_dc");
            }
            shfl_quad(body, OWN_LEFT, PART, "%r_dc");
            if !same_side {
                shfl_quad(body, own_right, SCALE, "%r_dc");
            }
            body.push("setp.lt.u32 %p_pair0, %r_j, %r_lr;".into());
            body.push("setp.gt.u32 %p_pair1, %r_j, %r_lr;".into());
            body.push("max.u32 %r_anchor, %r_lr, %r_j;".into());
            body.push("min.u32 %r_lc, %r_lr, %r_j;".into());
            if matches!(readout, ChunkReadout::Apart { .. }) {
                emit_readout_mask(body, readout, "%p_in", "%r_lc", "%r_anchor");
                body.push("and.pred %p_pair0, %p_pair0, %p_in;".into());
                body.push("and.pred %p_pair1, %p_pair1, %p_in;".into());
            }
            if docs {
                body.push("setp.ge.u32 %p_doc, %r_j, %r_dfirst;".into());
                body.push("and.pred %p_pair0, %p_pair0, %p_doc;".into());
                body.push("setp.lt.u32 %p_doc, %r_j, %r_dfirst1;".into());
                body.push("and.pred %p_pair1, %p_pair1, %p_doc;".into());
            }
            body.push("or.pred %p_in, %p_pair0, %p_pair1;".into());
            block.score(body, "%r_anchor", "%r_lc", "%f_tmp", false);
            for d in 0..4 {
                let tok = if same_side {
                    PART[d]
                } else {
                    body.push(format!("selp.f32 %f_send, {}, {}, %p_pair0;", SCALE[d], PART[d]));
                    "%f_send"
                };
                if before {
                    body.push(format!("selp.f32 %f_keep, {}, {}, %p_pair0;", GQ[d], KEY[d]));
                    body.push(format!("selp.f32 %f_dg, {}, {}, %p_pair0;", OTHER[d], G[d]));
                    body.push("sub.f32 %f_dg, %f_keep, %f_dg;".into());
                } else {
                    body.push(format!("sub.f32 %f_dg, {}, {};", G[d], OTHER[d]));
                    body.push("@!%p_pair0 neg.f32 %f_dg, %f_dg;".into());
                }
                if docs || matches!(readout, ChunkReadout::Apart { .. }) {
                    body.push("selp.f32 %f_dg, %f_dg, 0fFF800000, %p_in;".into());
                }
                body.push(format!("{pow} %f_dg, %f_dg;"));
                body.push(format!("mul.f32 %f_keep, %f_tmp, {tok};"));
                body.push(format!("@%p_pair0 fma.rn.f32 {}, %f_keep, %f_dg, {};", ROW[d], ROW[d]));
                body.push(format!("@%p_pair1 fma.rn.f32 {}, %f_keep, %f_dg, {};", COLUMN[d], COLUMN[d]));
            }
        }
    }
    match gradient {
        Gradient::Readout { .. } => {
            for (base, sums) in [("%r_dq_addr", ROW), ("%r_dk_addr", COLUMN)] {
                emit_f32_swizzle_off(body, "%r_saddr", base, "%r_lr", "%r_d", stripe);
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
