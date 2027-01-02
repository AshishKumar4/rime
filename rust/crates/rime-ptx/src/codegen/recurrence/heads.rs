//! The chunked recurrence's token operands as a layer holds them, `[B, T, H, D]`: their ABI specs (a key head's
//! keys and queries, a value head's values, gates, states and chunk states), a CTA's batch row, value head and
//! key head (grouped queries read in place), a token row's address in 64 bits, and a row's chunks: its tokens in
//! turn, or a packed row's table of them, each marking the documents that start at its rows.

use crate::codegen::inst::{PtxStmt as Line, PtxInst as Typed, ScalarOp as Alu, self as ins, register as vreg_op, immediate as imm, EmitPtx as _};
use crate::codegen::ir::PtxType as PtxTy;
use crate::codegen::abi::{DimConstraint, FormalBufferSpec, GridDimRule, dtype_bit};
use crate::codegen::ir::{PtxParam, PtxParamKind, PtxType};
use crate::codegen::recurrence::DecayKind;
use crate::codegen::recurrence::chunk_bwd::{ChunkRecurrenceBwdSpec, ChunkSlots};
use crate::codegen::rows::primitives::io_to_buffer_dtype;
use crate::codegen::tma::BufferDType;

/// The scalar reference for the forward and adjoint slot tests. Each
/// head, chunk and pair has its own angle. Leave a suffix unrotated.
#[cfg(test)]
pub(super) struct SlotFrames {
    pub pairs: usize,
    pub data: Vec<f32>,
}

#[cfg(test)]
impl SlotFrames {
    pub fn new(count: usize, keys: usize) -> Self {
        let pairs = keys / 4;
        let data = (0..count * pairs).flat_map(|i| {
            let angle = 0.7 * (i + 1) as f32;
            [angle.cos(), angle.sin()]
        }).collect();
        Self { pairs, data }
    }

    pub fn apply(&self, head: usize, row: &mut [f64], width: usize, transpose: bool) {
        let frame = &self.data[head * self.pairs * 2..][..self.pairs * 2];
        for (pair, &[cos, sin]) in row.chunks_exact_mut(2 * width).zip(frame.as_chunks::<2>().0) {
            let c = f64::from(cos);
            let s = f64::from(if transpose { -sin } else { sin });
            let (x, y) = pair.split_at_mut(width);
            for (x, y) in x.iter_mut().zip(y) {
                (*x, *y) = (c * *x - s * *y, s * *x + c * *y);
            }
        }
    }
}

/// The tokens of a chunk: the trained geometry's, a sequence's last chunk a tail of the rest.
pub const CHUNK: u32 = 64;

/// A launch's pointer parameter.
pub(super) fn pointer(name: &str) -> PtxParam {
    PtxParam { name: name.into(), kind: PtxParamKind::Scalar(PtxType::U64) }
}

/// A launch's u32 scalar parameter (its batch, `p_batch`, or tokens, `p_seq`).
pub(super) fn scalar(name: &str) -> PtxParam {
    PtxParam { name: name.into(), kind: PtxParamKind::Scalar(PtxType::U32) }
}

/// The batch (`B`, the first operand's first dim) and tokens (`T`, its second) every chunk launch reads.
pub(super) const EQ_B: DimConstraint = DimConstraint::EqArgDim { arg: 0, dim: 0 };
pub(super) const EQ_T: DimConstraint = DimConstraint::EqArgDim { arg: 0, dim: 1 };

/// A sequence's chunks, `NC = ceil(T / C)`.
pub(super) const EQ_NC: DimConstraint = DimConstraint::CeilDivArgDim { arg: 0, dim: 1, div: CHUNK as u16 };

/// A launch's chunks a row as its operands state them: `ceil(T / C)` of its tokens in turn, or its table's
/// (`ChunkRecurrenceBwdSpec::requested_chunks`).
pub(super) const fn chunk_dim(spec: ChunkRecurrenceBwdSpec) -> DimConstraint {
    match spec.requested_chunks {
        0 => EQ_NC,
        chunks => DimConstraint::Fixed(chunks as u64),
    }
}

/// The grid's axis over a row's chunks (`chunk_dim`'s), a CTA a chunk.
pub(super) const fn chunk_grid(spec: ChunkRecurrenceBwdSpec) -> GridDimRule {
    match spec.requested_chunks {
        0 => GridDimRule::CeilDivArgDim { arg: 0, dim: 1, div: CHUNK, mul: 1 },
        chunks => GridDimRule::Fixed(chunks),
    }
}

/// The words of a chunk's entry in a packed row's table: its first token, its tokens (none past the row's last
/// chunk), and the documents starting at its rows, a 64-bit mask over its last two words (bit `r` row `r`, the
/// lower word's bits first). Row zero's bit says the chunk starts a document, its entering state zero, else it
/// continues the one before it; a later row's says a document starts there, its state entering as zero and every
/// row before it within the chunk another document's, so a chunk holds any of a row's documents whole or in part
/// and a row of any documents takes `ceil(T / C)` chunks.
pub const TABLE_WORDS: u32 = 4;

/// The words of a chunk's entry in a forked call's forks table (`ChunkSlots`): the table slot its document enters at
/// its first chunk (one-based over the given memories, then the held; zero, a zero memory; -1 at every other chunk)
/// and the held slot its document leaves its final in at its last chunk (one-based; zero at every other chunk, and
/// for a document storing none); where its documents add entry writes (`ChunkSlots::entries`), the document whose
/// entry its first chunk adds (zero-based; -1 at every other chunk).
pub(super) const fn fork_words(slots: ChunkSlots) -> u32 {
    if slots.entries > 0 { 3 } else { 2 }
}

/// A packed row's chunk table where `spec` reads one (`requested_chunks`), `S32 [B, NC, 4]` (`TABLE_WORDS`), the
/// launch's last operand (`p_chunks`) after the parameters and operands it has without one; then a forked call's
/// forks table (`ChunkSlots`), `S32 [B, NC, 2 or 3]` (`fork_words`, `p_forks`).
pub(super) fn push_chunk_table(
    spec: ChunkRecurrenceBwdSpec,
    params: &mut Vec<PtxParam>,
    args: &mut Vec<FormalBufferSpec>,
) {
    if spec.requested_chunks == 0 {
        return;
    }
    let (any, fixed) = (DimConstraint::AnyPos, |extent: u32| DimConstraint::Fixed(extent.into()));
    let table = |words| FormalBufferSpec {
        dtype_mask: dtype_bit(BufferDType::S32),
        rank: Some(3),
        dims: [EQ_B, fixed(spec.requested_chunks), fixed(words), any, any],
        same_dtype_as_arg: None,
    };
    params.push(pointer("p_chunks"));
    args.push(table(TABLE_WORDS));
    if spec.slots.forked() {
        params.push(pointer("p_forks"));
        args.push(table(fork_words(spec.slots)));
        if spec.slots.turns > 0 {
            params.push(pointer("p_turns"));
            args.push(slot_states(spec.req.num_heads, spec.slots.turns, 2, spec.requested_chunks));
        }
    }
}

/// A kernel name's mark of a packed row's table of `requested_chunks` chunks and a forked call's table of memories
/// (`ChunkSlots`), none without them.
pub(super) fn table_tag(spec: ChunkRecurrenceBwdSpec) -> String {
    let ChunkSlots { given, held, entries, independent, .. } = spec.slots;
    let mut mode = String::from(if independent { "_ind" } else { "" });
    if spec.slots.turns > 0 {
        mode.push_str(&format!("_rot{}", spec.slots.turns));
    }
    match (spec.requested_chunks, spec.slots.forked(), entries) {
        (0, _, _) => String::new(),
        (chunks, false, _) => format!("_t{chunks}"),
        (chunks, true, 0) => format!("_t{chunks}_f{given}x{held}{mode}"),
        (chunks, true, entries) => format!("_t{chunks}_f{given}x{held}e{entries}{mode}"),
    }
}

/// In the entered slot, each even key row x and its odd neighbour y
/// become (c x - s y, c y + s x). The adjoint uses the opposite signs.
/// Only a slot load gets this change of basis. The document's entry
/// write and its adjoint are already in the current document's frame.
pub(super) fn emit_slot_turn(
    body: &mut Vec<Line>, pairs: u32, values: &[&str], transpose: bool,
    neighbour: impl FnOnce(&mut Vec<Line>, &[&str]),
) {
    let peers = &["%f_peer0", "%f_peer1", "%f_peer2", "%f_peer3"][..values.len()];
    body.emit(Line::scalar(Alu::ShrU32, "%r_pair", [vreg_op("%r_lr"), imm(1)]));
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_turn", [vreg_op("%r_pair"), imm(pairs as u64)]));
    body.emit(Line::scalar(Alu::AndPred, "%p_turn", [vreg_op("%p_turn"), vreg_op("%p_in")]));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_tmp", [vreg_op("%r_pair"), imm(8)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_tmp", [vreg_op("%rd_frame"), vreg_op("%rd_tmp")]));
    body.emit(Line::guarded("%p_turn", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::F32, dst: vec!["%f_cos".into(), "%f_sin".into()], addr: ins::Addr::from("%rd_tmp") }));
    body.emit(Line::scalar(Alu::AndB32, "%r_pair", [vreg_op("%r_lr"), imm(1)]));
    body.emit(Line::scalar(Alu::SetpEqU32, "%p_flip", [vreg_op("%r_pair"), imm((u32::from(transpose)) as u64)]));
    body.emit(Line::scalar(Alu::AndPred, "%p_flip", [vreg_op("%p_flip"), vreg_op("%p_turn")]));
    body.emit(Line::guarded("%p_flip", false, Typed::Scalar { op: Alu::NegF32, dst: "%f_sin".into(), srcs: vec![vreg_op("%f_sin")] }));
    neighbour(body, peers);
    for (value, peer) in values.iter().zip(peers) {
        body.emit(Line::guarded("%p_turn", false, Typed::Scalar { op: Alu::MulF32, dst: value.to_string().into(), srcs: vec![vreg_op("%f_cos"), vreg_op(value)] }));
        body.emit(Line::guarded("%p_turn", false, Typed::Scalar { op: Alu::FmaF32, dst: ins::Reg::from(&value[..]), srcs: vec![vreg_op("%f_sin"), vreg_op(&peer), vreg_op(&value)] }));
    }
}

/// A forked call's memories, `F32 [B, slots, Hv, Dk, Dv]`: its given ones (`ChunkSlots::given`), or those its
/// documents leave (`ChunkSlots::held`), and their gradients.
pub(super) fn slot_states(heads: u32, key_dim: u32, value_dim: u32, slots: u32) -> FormalBufferSpec {
    let fixed = |extent: u32| DimConstraint::Fixed(extent.into());
    FormalBufferSpec {
        dtype_mask: dtype_bit(BufferDType::F32),
        rank: Some(5),
        dims: [EQ_B, fixed(slots), fixed(heads), fixed(key_dim), fixed(value_dim)],
        same_dtype_as_arg: None,
    }
}

/// Chunk `chunk`'s forks entry of row `%r_b` (`fork_words`, a forked call's, at `%rd_forks`): `%r_fload`, the table
/// slot its document enters (-1 but at its first chunk), and `%r_fstore`, the held slot it leaves its final in (zero
/// but at its last chunk), each the caller's data held to the table (`[-1, given + held]`, `[0, held]`), so no entry
/// reads or writes past it; `%p_enter` whether the chunk enters a slot; where its documents add entry writes,
/// `%r_fentry` the document whose entry the chunk adds (held to `[0, entries)`) and `%p_entry` whether it adds one,
/// at a chunk entering a slot alone.
pub(super) fn emit_fork_entry(body: &mut Vec<Line>, spec: ChunkRecurrenceBwdSpec, chunk: &str) {
    let entry = u64::from(fork_words(spec.slots)) * 4;
    let ChunkSlots { given, held, entries, independent, .. } = spec.slots;
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ft", [vreg_op("%r_b")]));
    body.emit(Line::scalar(Alu::MulLoU64, "%rd_ft", [vreg_op("%rd_ft"), imm(u64::from(spec.requested_chunks) * entry)]));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_tmp", [vreg_op(&chunk), imm(entry as u64)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ft", [vreg_op("%rd_ft"), vreg_op("%rd_tmp")]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ft", [vreg_op("%rd_ft"), vreg_op("%rd_forks")]));
    if spec.slots.turns > 0 {
        emit_block_address(body, "%rd_frame", ("%r_NC", chunk), (spec.req.num_heads, spec.slots.turns, 2), "%rd_turns");
    }
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::S32, dst: vec!["%r_fload".into()], addr: ins::Addr::from("%rd_ft") }));
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::S32, dst: vec!["%r_fstore".into()], addr: ins::Addr { base: vreg_op("%rd_ft"), offset: 4 } }));
    body.emit(Line::scalar(Alu::MaxS32, "%r_fload", [vreg_op("%r_fload"), ins::Operand::Imm(ins::Imm::Neg(-1))]));
    let readable = u64::from(given) + if independent { 0 } else { u64::from(held) };
    body.emit(Line::scalar(Alu::MinS32, "%r_fload", [vreg_op("%r_fload"), imm(readable as u64)]));
    body.emit(Line::scalar(Alu::MaxS32, "%r_fstore", [vreg_op("%r_fstore"), imm(0)]));
    body.emit(Line::scalar(Alu::MinS32, "%r_fstore", [vreg_op("%r_fstore"), imm(held as u64)]));
    body.emit(Line::scalar(Alu::SetpGeS32, "%p_enter", [vreg_op("%r_fload"), imm(0)]));
    if entries > 0 {
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::S32, dst: vec!["%r_fentry".into()], addr: ins::Addr { base: vreg_op("%rd_ft"), offset: 8 } }));
        body.emit(Line::scalar(Alu::MinS32, "%r_fentry", [vreg_op("%r_fentry"), imm((entries - 1) as u64)]));
        body.emit(Line::scalar(Alu::SetpGeS32, "%p_entry", [vreg_op("%r_fentry"), imm(0)]));
        body.emit(Line::scalar(Alu::AndPred, "%p_entry", [vreg_op("%p_entry"), vreg_op("%p_enter")]));
        body.emit(Line::scalar(Alu::MaxS32, "%r_fentry", [vreg_op("%r_fentry"), imm(0)]));
    }
}

/// `%rd_entry`, the address of the CTA's block of document `%r_fentry`'s entry write (`ChunkSlots::entries`) at row
/// `%r_b` and value head `%r_h` in the entries at `%rd_entries` (`[B, D, Hv, Dk, Dv]`, each `heads` value heads of
/// `key_dim` by `value_dim`), its values from `voff_bytes` on; the entry writes' gradients alike.
pub(super) fn emit_entry_block(
    body: &mut Vec<Line>,
    spec: ChunkRecurrenceBwdSpec,
    state: (u32, u32, u32),
    voff_bytes: &str,
) {
    let rows = spec.slots.entries.to_string();
    emit_block_address(body, "%rd_entry", (&rows, "%r_fentry"), state, voff_bytes);
    body.emit(Line::scalar(Alu::AddU64, "%rd_entry", [vreg_op("%rd_entry"), vreg_op("%rd_entries")]));
}

/// `%rd_ptr`, element `(%r_lr, %r_lc)` of the entry block at `%rd_entry` (`emit_entry_block`), its rows `value_dim`
/// floats apart, and `%p_entered` where the chunk adds an entry and the element's row is one of the keys'.
pub(super) fn emit_entry_element(body: &mut Vec<Line>, (key_dim, value_dim): (u32, u32)) {
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_entered", [vreg_op("%r_lr"), imm(key_dim as u64)]));
    body.emit(Line::scalar(Alu::AndPred, "%p_entered", [vreg_op("%p_entered"), vreg_op("%p_entry")]));
    emit_block_element(body, "%rd_entry", value_dim, 4);
}

/// `dst`, the byte offset of the CTA's block of `slot` (a register) of a `[B, rows, Hv, Dk, Dv]` table of states
/// (`rows` a register or an immediate) at row `%r_b` and value head `%r_h`, its values from `voff_bytes` on: `((b
/// rows + slot) Hv + h) Dk Dv` floats, in 64 bits. A table's slots' and its documents' entry writes' alike.
fn emit_block_address(
    body: &mut Vec<Line>,
    dst: &str,
    (rows, slot): (&str, &str),
    (heads, key_dim, value_dim): (u32, u32, u32),
    voff_bytes: &str,
) {
    body.emit(Line::scalar(Alu::MulWideU32, dst, [vreg_op("%r_b"), vreg_op(rows)]));
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op(&slot)]));
    body.emit(Line::scalar(Alu::AddU64, dst, [vreg_op(dst), vreg_op("%rd_tmp")]));
    body.emit(Line::scalar(Alu::MulLoU64, &dst, [vreg_op(&dst), imm(heads as u64)]));
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_h")]));
    body.emit(Line::scalar(Alu::AddU64, dst, [vreg_op(dst), vreg_op("%rd_tmp")]));
    body.emit(Line::scalar(Alu::MulLoU64, &dst, [vreg_op(&dst), imm(u64::from(key_dim) * u64::from(value_dim) * 4)]));
    body.emit(Line::scalar(Alu::AddU64, dst, [vreg_op(dst), vreg_op(voff_bytes)]));
}

/// Byte offset `(row * value_dim + col) * bytes` in 64-bit arithmetic into `dst`, using `tmp` as
/// scratch so large `value_dim` strides never overflow `u32`.
pub(super) fn emit_block_offset(
    body: &mut Vec<Line>,
    dst: &str,
    tmp: &str,
    row: &str,
    value_dim: u32,
    col: &str,
    bytes: u32,
) {
    if let Ok(row_bytes) = u32::try_from(u64::from(value_dim) * u64::from(bytes)) {
        body.emit(Line::scalar(Alu::MulWideU32, dst, [vreg_op(row), imm(row_bytes as u64)]));
        body.emit(Line::scalar(Alu::MulWideU32, tmp, [vreg_op(col), imm(bytes as u64)]));
        body.emit(Line::scalar(Alu::AddU64, dst, [vreg_op(dst), vreg_op(tmp)]));
    } else {
        body.emit(Line::scalar(Alu::MulWideU32, dst, [vreg_op(row), imm(value_dim as u64)]));
        body.emit(Line::scalar(Alu::CvtU64U32, tmp, [vreg_op(col)]));
        body.emit(Line::scalar(Alu::AddU64, dst, [vreg_op(dst), vreg_op(tmp)]));
        if bytes > 1 {
            if bytes.is_power_of_two() {
                body.emit(Line::scalar(Alu::ShlB64, dst, [vreg_op(dst), imm(bytes.trailing_zeros() as u64)]));
            } else {
                body.emit(Line::scalar(Alu::MulLoU64, dst, [vreg_op(dst), imm(bytes as u64)]));
            }
        }
    }
}

/// The address of (%r_lr, %r_lc) in a state block or a chunk's tape, using 64-bit
/// offset arithmetic so large `value_dim` strides cannot overflow `u32`.
pub(super) fn emit_block_element(body: &mut Vec<Line>, block: &str, value_dim: u32, bytes: u32) {
    emit_block_offset(body, "%rd_off", "%rd_ptr", "%r_lr", value_dim, "%r_lc", bytes);
    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(block), vreg_op("%rd_off")]));
}

/// Byte stride of one `[key_dim, value_dim]` state or tape slab in 64-bit arithmetic.
pub(super) const fn state_head_bytes(key_dim: u32, value_dim: u32, elem_bytes: u32) -> u64 {
    (key_dim as u64) * (value_dim as u64) * (elem_bytes as u64)
}

/// Multiplies a `u32` index (`idx_reg`) by a 64-bit byte stride (`count * bytes`) into `dst`.
pub(super) fn emit_wide_index_bytes(body: &mut Vec<Line>, dst: &str, idx_reg: &str, stride_bytes: u64) {
    if let Ok(s32) = u32::try_from(stride_bytes) {
        body.emit(Line::scalar(Alu::MulWideU32, &dst, [vreg_op(&idx_reg), imm(s32 as u64)]));
    } else {
        body.emit(Line::scalar(Alu::CvtU64U32, dst, [vreg_op(idx_reg)]));
        body.emit(Line::scalar(Alu::MulLoU64, dst, [vreg_op(dst), imm(stride_bytes)]));
    }
}

/// Every element `(%r_lr, %r_lc)` of a `[rows, cols]` tile by the CTA's `threads` in turn (`%r_i` its index),
/// `each` emitting its work.
pub(super) fn emit_each_element(
    body: &mut Vec<Line>,
    rows: u32,
    cols: u32,
    threads: u32,
    tag: &str,
    each: impl FnOnce(&mut Vec<Line>),
) {
    body.emit(Line::scalar(Alu::MovU32, "%r_i", [vreg_op("%r_tid")]));
    body.emit(Line::Label(format!("L_EL_{tag}")));
    body.emit(Line::scalar(Alu::SetpGeU32, "%p_done", [vreg_op("%r_i"), imm((rows * cols) as u64)]));
    body.emit(Line::guarded("%p_done", false, Typed::Bra { target: format!("L_ELE_{tag}") }));
    body.emit(Line::scalar(Alu::DivU32, "%r_lr", [vreg_op("%r_i"), imm(cols as u64)]));
    body.emit(Line::scalar(Alu::RemU32, "%r_lc", [vreg_op("%r_i"), imm(cols as u64)]));
    each(body);
    body.emit(Line::scalar(Alu::AddU32, "%r_i", [vreg_op("%r_i"), imm(threads as u64)]));
    body.emit(Line::instruction(Typed::Bra { target: format!("L_EL_{tag}") }));
    body.emit(Line::Label(format!("L_ELE_{tag}")));
}

/// Visit four columns per thread. The state and key tiles have whole 16-column rows.
/// `%r_i` indexes quads and `%r_lc` names the first column of each quad.
pub(super) fn emit_each_quad(
    body: &mut Vec<Line>,
    rows: u32,
    cols: u32,
    threads: u32,
    tag: &str,
    each: impl FnOnce(&mut Vec<Line>),
) {
    emit_each_element(body, rows, cols / 4, threads, tag, |body| {
        body.emit(Line::scalar(Alu::ShlB32, "%r_lc", [vreg_op("%r_lc"), imm(2)]));
        each(body);
    });
}

/// `%rd_ptr`, element `(%r_lr, %r_lc)` of the slot block at `%rd_slot` (`emit_slot_block`), its rows `value_dim`
/// floats apart.
pub(super) fn emit_slot_element(body: &mut Vec<Line>, value_dim: u32) {
    emit_block_element(body, "%rd_slot", value_dim, 4);
}

/// `%rd_slot`, the address of the CTA's block of table slot `slot` (a register, one-based, past zero; `ChunkSlots`)
/// at row `%r_b` and value head `%r_h`, its values from `voff_bytes` on: in the given memories at `given` (`[B, S',
/// Hv, Dk, Dv]`), or past them in the held at `held` (`[B, H, Hv, Dk, Dv]`), each `heads` value heads of `key_dim`
/// by `value_dim`.
pub(super) fn emit_slot_block(
    body: &mut Vec<Line>,
    spec: ChunkRecurrenceBwdSpec,
    state: (u32, u32, u32),
    slot: &str,
    (given, held): (&str, &str),
    voff_bytes: &str,
) {
    let ChunkSlots { given: count, held: stored, .. } = spec.slots;
    body.emit(Line::scalar(Alu::SubU32, "%r_fslot", [vreg_op(slot), imm(1)]));
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_given", [vreg_op("%r_fslot"), imm(count as u64)]));
    body.emit(Line::guarded("%p_given", true, Typed::Scalar { op: Alu::SubU32, dst: "%r_fslot".into(), srcs: vec![vreg_op("%r_fslot"), imm(count as u64)] }));
    body.emit(Line::scalar(Alu::SelpU32, "%r_frows", [imm(count as u64), imm(stored as u64), vreg_op("%p_given")]));
    emit_block_address(body, "%rd_slot", ("%r_frows", "%r_fslot"), state, voff_bytes);
    body.emit(Line::scalar(Alu::SelpB64, "%rd_tmp", [vreg_op(&given), vreg_op(&held), vreg_op("%p_given")]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_slot", [vreg_op("%rd_slot"), vreg_op("%rd_tmp")]));
}

/// A correction's reads of its own where `spec` reads them (`ChunkRecurrenceBwdSpec::reads`), `[B, T, Hk, Dk]` in
/// the keys' dtype and heads: the WY launch's and its backward's operand after the decays (`p_r`).
pub(super) fn push_reads(spec: ChunkRecurrenceBwdSpec, params: &mut Vec<PtxParam>, args: &mut Vec<FormalBufferSpec>) {
    if !spec.reads {
        return;
    }
    params.push(pointer("p_r"));
    args.push(token_operand(args[0].dtype_mask, spec.key_heads(), spec.req.key_dim));
}

/// The registers a launch's chunk spans hold (`emit_chunk_span`, `emit_chunk_starts`): the table's pointer and a
/// chunk's entry, its first token, the tokens the row holds from it, the documents starting past its first row, two
/// words a row's document's masks are formed in, two rows' documents' first rows and one's end
/// (`emit_document_first_row`, `emit_document_end_row`), and the predicate its caller reads a row's document into;
/// and a forked call's
/// (`emit_fork_entry`, `emit_slot_block`): its forks table's pointer and a chunk's entry, the slots it enters and
/// leaves (`%r_fload`, `%r_fstore`, read once a chunk), a held slot's table slot, a slot's place and block, the held
/// memories' pointer and a slot's element, whether a chunk leaves a held slot, and the document whose entry write a
/// chunk adds, the entries' pointer and its block, and whether a chunk and an element take one
/// (`emit_entry_block`).
pub(super) const SPAN_U32: [&str; 12] = [
    "%r_cfirst", "%r_croom", "%r_dfirst", "%r_dfirst1", "%r_dend", "%r_fload", "%r_fstore", "%r_fheld", "%r_fslot",
    "%r_frows", "%r_fentry", "%r_pair",
];
pub(super) const SPAN_U64: [&str; 13] = [
    "%rd_chunks", "%rd_ct", "%rd_cstarts", "%rd_sd0", "%rd_sd1", "%rd_forks", "%rd_ft", "%rd_slot", "%rd_held",
    "%rd_entries", "%rd_entry", "%rd_turns", "%rd_frame",
];
pub(super) const SPAN_PRED: [&str; 9] =
    ["%p_reset", "%p_doc", "%p_enter", "%p_given", "%p_left", "%p_entry", "%p_entered", "%p_turn", "%p_flip"];
pub(super) const SPAN_F32: [&str; 7] =
    ["%f_slot", "%f_cos", "%f_sin", "%f_peer0", "%f_peer1", "%f_peer2", "%f_peer3"];

/// `%r_NC`, a launch's chunks a row (`chunk_dim`'s): `ceil(T / C)` of `%r_T`'s tokens in chunks of `c`, or its
/// table's, whose pointer it loads into `%rd_chunks` (and a forked call's forks table's into `%rd_forks`).
pub(super) fn emit_chunk_count(body: &mut Vec<Line>, spec: ChunkRecurrenceBwdSpec, c: u32) {
    match spec.requested_chunks {
        0 => {
            // `ceil(T / C)` as `1 + (T - 1) / C`, which no sequence of a u32's tokens wraps.
            body.emit(Line::scalar(Alu::SubU32, "%r_NC", [vreg_op("%r_T"), imm(1)]));
            body.emit(Line::scalar(Alu::DivU32, "%r_NC", [vreg_op("%r_NC"), imm(c as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_NC", [vreg_op("%r_NC"), imm(1)]));
        }
        chunks => {
            body.emit(Line::scalar(Alu::MovU32, "%r_NC", [imm(chunks as u64)]));
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_chunks".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_chunks".into()), offset: 0 } }));
            body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_chunks", [vreg_op("%rd_chunks")]));
            if spec.slots.forked() {
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec!["%rd_forks".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_forks".into()), offset: 0 } }));
                body.emit(Line::scalar(Alu::CvtaGlobalU64, "%rd_forks", [vreg_op("%rd_forks")]));
                if spec.slots.turns > 0 {
                    super::chunk_bwd::emit_load_global_ptr(body, "%rd_turns", "p_turns");
                }
            }
        }
    }
}

/// `%rd_ct`, the address of chunk `chunk`'s entry of row `%r_b` in the table at `%rd_chunks`, in 64 bits.
fn emit_table_entry(body: &mut Vec<Line>, spec: ChunkRecurrenceBwdSpec, chunk: &str) {
    let entry = u64::from(TABLE_WORDS) * 4;
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ct", [vreg_op("%r_b")]));
    body.emit(Line::scalar(Alu::MulLoU64, "%rd_ct", [vreg_op("%rd_ct"), imm(u64::from(spec.requested_chunks) * entry)]));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_tmp", [vreg_op(&chunk), imm(entry as u64)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ct", [vreg_op("%rd_ct"), vreg_op("%rd_tmp")]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ct", [vreg_op("%rd_ct"), vreg_op("%rd_chunks")]));
}

/// Chunk `chunk`'s span of row `%r_b`: its tokens in `valid` (a tail's fewer than `c`, none past a table's last
/// chunk) and its first token's row of the batch's in the 64-bit `row` (`b T + t0`), from `%r_T` or the table at
/// `%rd_chunks` (`emit_chunk_count`). A table's entry is the caller's data, read where it is used: its first token
/// held within `[0, T]` and its tokens within `[0, min(c, T - first)]`, and a span of none addresses the row's
/// first token, so no entry reads or writes past its row (a padding entry `[T, 0, 0]` included).
pub(super) fn emit_chunk_span(
    body: &mut Vec<Line>,
    spec: ChunkRecurrenceBwdSpec,
    c: u32,
    chunk: &str,
    valid: &str,
    row: &str,
) {
    if spec.requested_chunks == 0 {
        body.emit(Line::scalar(Alu::MulLoU32, valid, [vreg_op(chunk), imm(c as u64)]));
        body.emit(Line::scalar(Alu::SubU32, valid, [vreg_op("%r_T"), vreg_op(valid)]));
        body.emit(Line::scalar(Alu::MinU32, valid, [vreg_op(valid), imm(c as u64)]));
        body.emit(Line::scalar(Alu::MulWideU32, row, [vreg_op("%r_b"), vreg_op("%r_T")]));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_tmp", [vreg_op(chunk), imm(c as u64)]));
    } else {
        emit_table_entry(body, spec, chunk);
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::S32, dst: vec!["%r_cfirst".into()], addr: ins::Addr::from("%rd_ct") }));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::S32, dst: vec![valid.into()], addr: ins::Addr { base: vreg_op("%rd_ct"), offset: 4 } }));
        body.emit(Line::scalar(Alu::MaxS32, "%r_cfirst", [vreg_op("%r_cfirst"), imm(0)]));
        body.emit(Line::scalar(Alu::MinU32, "%r_cfirst", [vreg_op("%r_cfirst"), vreg_op("%r_T")]));
        body.emit(Line::scalar(Alu::MaxS32, valid, [vreg_op(valid), imm(0)]));
        body.emit(Line::scalar(Alu::SubU32, "%r_croom", [vreg_op("%r_T"), vreg_op("%r_cfirst")]));
        body.emit(Line::scalar(Alu::MinU32, "%r_croom", [vreg_op("%r_croom"), imm(c as u64)]));
        body.emit(Line::scalar(Alu::MinU32, valid, [vreg_op(valid), vreg_op("%r_croom")]));
        // `first` times whether the span holds a token: none's at the row's first.
        body.emit(Line::scalar(Alu::MinU32, "%r_croom", [vreg_op(valid), imm(1)]));
        body.emit(Line::scalar(Alu::MulLoU32, "%r_cfirst", [vreg_op("%r_cfirst"), vreg_op("%r_croom")]));
        body.emit(Line::scalar(Alu::MulWideU32, row, [vreg_op("%r_b"), vreg_op("%r_T")]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_tmp", [vreg_op("%r_cfirst")]));
    }
    body.emit(Line::scalar(Alu::AddU64, row, [vreg_op(row), vreg_op("%rd_tmp")]));
}

/// `%p_reset`, whether chunk `chunk` of row `%r_b` starts a document, whose state enters as zero, and
/// `%rd_cstarts`, the documents starting at its later rows (its entry's mask past row zero's bit, `TABLE_WORDS`);
/// nothing without a table, whose launches read neither (`documents_within`).
pub(super) fn emit_chunk_starts(body: &mut Vec<Line>, spec: ChunkRecurrenceBwdSpec, chunk: &str) {
    if !documents_within(spec) {
        return;
    }
    emit_table_entry(body, spec, chunk);
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U64, dst: vec!["%rd_cstarts".into()], addr: ins::Addr { base: vreg_op("%rd_ct"), offset: 8 } }));
    body.emit(Line::scalar(Alu::AndB64, "%rd_tmp", [vreg_op("%rd_cstarts"), imm(1)]));
    body.emit(Line::scalar(Alu::SetpNeU64, "%p_reset", [vreg_op("%rd_tmp"), imm(0)]));
    body.emit(Line::scalar(Alu::AndB64, "%rd_cstarts", [vreg_op("%rd_cstarts"), ins::Operand::Imm(ins::Imm::Hex(0xfffffffffffffffe))]));
}

/// Whether `spec`'s chunks may hold documents starting past their first rows (`emit_chunk_starts`): a packed row's
/// table's. Without one every chunk is one document throughout, and no launch forms a row's document.
pub(super) const fn documents_within(spec: ChunkRecurrenceBwdSpec) -> bool {
    spec.requested_chunks > 0
}

/// Zeroes per-step decay entries at mid-chunk document-start rows (`r > 0`, where bit `r` of
/// `%rd_cstarts` is set; bit 0 is always masked off so forked slot loads at row 0 keep `a_0`).
pub(super) fn emit_zero_mid_chunk_resets(body: &mut Vec<Line>, g_addr: &str) {
    body.emit(Line::scalar(Alu::SetpLtU32, "%p_in", [vreg_op("%r_tid"), imm(64)]));
    body.emit(Line::scalar(Alu::ShrU64, "%rd_sd0", [vreg_op("%rd_cstarts"), vreg_op("%r_tid")]));
    body.emit(Line::scalar(Alu::AndB64, "%rd_sd0", [vreg_op("%rd_sd0"), imm(1)]));
    body.emit(Line::scalar(Alu::SetpNeU64, "%p_doc", [vreg_op("%rd_sd0"), imm(0)]));
    body.emit(Line::scalar(Alu::AndPred, "%p_in", [vreg_op("%p_in"), vreg_op("%p_doc")]));
    body.emit(Line::scalar(Alu::ShlB32, "%r_soff", [vreg_op("%r_tid"), imm(2)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_saddr", [vreg_op(g_addr), vreg_op("%r_soff")]));
    body.emit(Line::guarded("%p_in", false, Typed::Store { space: ins::Space::Shared, ty: PtxTy::F32, src: vec![ins::Operand::Imm(ins::Imm::F32(0x00000000))], addr: ins::Addr::from("%r_saddr") }));
}

/// `%rd_sd0`, the documents starting at rows `1..=row` of the chunk (`row` a register or an immediate; the shift
/// of row 63's past the word's top bit zero, so its mask every row's).
fn emit_starts_through(body: &mut Vec<Line>, row: &str) {
    body.emit(Line::scalar(Alu::MovB64, "%rd_sd0", [imm(2)]));
    body.emit(Line::scalar(Alu::ShlB64, "%rd_sd0", [vreg_op("%rd_sd0"), vreg_op(row)]));
    body.emit(Line::scalar(Alu::SubU64, "%rd_sd0", [vreg_op("%rd_sd0"), imm(1)]));
    body.emit(Line::scalar(Alu::AndB64, "%rd_sd0", [vreg_op("%rd_sd0"), vreg_op("%rd_cstarts")]));
}

/// `pred`, whether row `row` lies in the chunk's first document, the one its entering state is: none starts at a
/// row of `(0, row]`.
pub(super) fn emit_first_document(body: &mut Vec<Line>, pred: &str, row: &str) {
    emit_starts_through(body, row);
    body.emit(Line::scalar(Alu::SetpEqU64, pred, [vreg_op("%rd_sd0"), imm(0)]));
}

/// `pred`, whether row `row` lies in the chunk's last document, the one its leaving state is: none starts past it.
pub(super) fn emit_last_document(body: &mut Vec<Line>, pred: &str, row: &str) {
    body.emit(Line::scalar(Alu::ShrU64, "%rd_sd0", [vreg_op("%rd_cstarts"), vreg_op(row)]));
    body.emit(Line::scalar(Alu::ShrU64, "%rd_sd0", [vreg_op("%rd_sd0"), imm(1)]));
    body.emit(Line::scalar(Alu::SetpEqU64, pred, [vreg_op("%rd_sd0"), imm(0)]));
}

/// `pred`, whether the chunk is one document throughout, its entering state reaching its leaving one: none starts
/// past its first row.
pub(super) fn emit_one_document_throughout(body: &mut Vec<Line>, pred: &str) {
    body.emit(Line::scalar(Alu::SetpEqU64, pred, [vreg_op("%rd_cstarts"), imm(0)]));
}

/// `dst`, the first row of row `row`'s document within the chunk: the last start at a row of `(0, row]`, else zero
/// (row zero's bit, which `%rd_cstarts` never holds, set so one is found): `63 - clz`, the top bit's row, as `63
/// xor clz` of a count at most 63. A row `j <= row` lies in its document where `j >= dst`.
pub(super) fn emit_document_first_row(body: &mut Vec<Line>, dst: &str, row: &str) {
    emit_starts_through(body, row);
    body.emit(Line::scalar(Alu::OrB64, "%rd_sd0", [vreg_op("%rd_sd0"), imm(1)]));
    body.emit(Line::scalar(Alu::ClzB64, dst, [vreg_op("%rd_sd0")]));
    body.emit(Line::scalar(Alu::XorB32, dst, [vreg_op(dst), imm(63)]));
}

/// `dst`, the row past the last of row `row`'s document within the chunk: the first start past it, else `CHUNK`.
/// A row `j >= row` lies in its document where `j < dst`.
pub(super) fn emit_document_end_row(body: &mut Vec<Line>, dst: &str, row: &str) {
    emit_starts_through(body, row);
    body.emit(Line::scalar(Alu::XorB64, "%rd_sd0", [vreg_op("%rd_sd0"), vreg_op("%rd_cstarts")]));
    // The starts left's trailing zeros, the bits below their lowest, `popc((x & -x) - 1)`: none's all 64 (`CHUNK`).
    body.emit(Line::scalar(Alu::NegS64, "%rd_sd1", [vreg_op("%rd_sd0")]));
    body.emit(Line::scalar(Alu::AndB64, "%rd_sd1", [vreg_op("%rd_sd1"), vreg_op("%rd_sd0")]));
    body.emit(Line::scalar(Alu::SubU64, "%rd_sd1", [vreg_op("%rd_sd1"), imm(1)]));
    body.emit(Line::scalar(Alu::PopcB64, dst, [vreg_op("%rd_sd1")]));
}

/// A parallel launch's chunk `%r_cidx` (`emit_chunk_span`): its tokens in `%r_valid`, its last in `%r_last`, its
/// first's row in `%rd_row` and the documents starting past its first row in `%rd_cstarts` (`emit_chunk_starts`);
/// a CTA of a table's chunk past the row's last, of no tokens, exits (before any barrier or tensor memory its
/// launch holds).
pub(super) fn emit_launch_chunk(body: &mut Vec<Line>, spec: ChunkRecurrenceBwdSpec, c: u32, row: &str) {
    emit_chunk_span(body, spec, c, "%r_cidx", "%r_valid", row);
    emit_chunk_starts(body, spec, "%r_cidx");
    if spec.requested_chunks > 0 {
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_oob", [vreg_op("%r_valid"), imm(0)]));
        body.emit(Line::guarded("%p_oob", false, Typed::Bra { target: "L_EXIT".into() }));
    }
    body.emit(Line::scalar(Alu::SubU32, "%r_last", [vreg_op("%r_valid"), imm(1)]));
}

/// A walk's chunk to load (`emit_chunk_span` into `%r_valid_ld` and `row`) and its last token, `%r_last_ld`: a
/// chunk of no tokens (a table's past the row's last) its first row's, so no copy reads past the row, and its walk
/// step skips it.
pub(super) fn emit_load_chunk(body: &mut Vec<Line>, spec: ChunkRecurrenceBwdSpec, c: u32, chunk: &str, row: &str) {
    emit_chunk_span(body, spec, c, chunk, "%r_valid_ld", row);
    body.emit(Line::scalar(Alu::MaxU32, "%r_last_ld", [vreg_op("%r_valid_ld"), imm(1)]));
    body.emit(Line::scalar(Alu::SubU32, "%r_last_ld", [vreg_op("%r_last_ld"), imm(1)]));
}

/// A launch's first operand, its keys or queries `[B, T, Hk, Dk]` in the tokens' dtype (`io`): the dims and dtype
/// the others follow.
pub(super) fn leading_operand(io: u16, key_heads: u32, key_dim: u32) -> FormalBufferSpec {
    let (any, fixed) = (DimConstraint::AnyPos, |extent: u32| DimConstraint::Fixed(extent.into()));
    let dims = [any, any, fixed(key_heads), fixed(key_dim), any];
    FormalBufferSpec { dtype_mask: io, rank: Some(4), dims, same_dtype_as_arg: None }
}

/// An operand or result `[B, T, heads, width]` in the first operand's dtype: its keys' heads (`Hk`) or values'.
pub(super) fn token_operand(io: u16, heads: u32, width: u32) -> FormalBufferSpec {
    let fixed = |extent: u32| DimConstraint::Fixed(extent.into());
    let dims = [EQ_B, EQ_T, fixed(heads), fixed(width), DimConstraint::AnyPos];
    FormalBufferSpec { dtype_mask: io, rank: Some(4), dims, same_dtype_as_arg: Some(0) }
}

/// A result `[B, T, heads, width]` in the tokens' dtype, or `F32` whatever theirs when `wide` is set
/// (`ChunkRecurrenceBwdSpec::wide`).
pub(super) fn token_output(io: u16, heads: u32, width: u32, wide: bool) -> FormalBufferSpec {
    let narrow = token_operand(io, heads, width);
    if wide {
        FormalBufferSpec { dtype_mask: dtype_bit(BufferDType::F32), same_dtype_as_arg: None, ..narrow }
    } else {
        narrow
    }
}

/// A value head's fp32 scalar a token, `F32 [B, T, Hv]`: write gates, a head's cumulative exponents and their
/// gradients.
pub(super) fn token_vector(heads: u32) -> FormalBufferSpec {
    let any = DimConstraint::AnyPos;
    let dims = [EQ_B, EQ_T, DimConstraint::Fixed(heads.into()), any, any];
    FormalBufferSpec { dtype_mask: dtype_bit(BufferDType::F32), rank: Some(3), dims, same_dtype_as_arg: None }
}

/// The cumulative base-2 log decays `decay` reads, a value head's: `F32 [B, T, Hv]`, a key dimension's `F32 [B, T,
/// Hv, Dk]`.
pub(super) fn decay_operand(decay: DecayKind, heads: u32, key_dim: u32) -> Option<FormalBufferSpec> {
    match decay {
        DecayKind::None => None,
        DecayKind::PerHead => Some(token_vector(heads)),
        DecayKind::PerKeyDim => Some(FormalBufferSpec {
            dtype_mask: dtype_bit(BufferDType::F32),
            same_dtype_as_arg: None,
            ..token_operand(0, heads, key_dim)
        }),
    }
}

/// A value head's weight of each key dimension, `F32 [Hv, Dk]` (the output's own write's,
/// `ChunkRecurrenceBwdSpec::own`).
pub(super) fn head_keys(heads: u32, key_dim: u32) -> FormalBufferSpec {
    let fixed = |extent: u32| DimConstraint::Fixed(extent.into());
    FormalBufferSpec {
        dtype_mask: dtype_bit(BufferDType::F32),
        rank: Some(2),
        dims: [fixed(heads), fixed(key_dim), DimConstraint::AnyPos, DimConstraint::AnyPos, DimConstraint::AnyPos],
        same_dtype_as_arg: None,
    }
}

/// A value head's state, `F32 [B, Hv, Dk, Dv]`.
pub(super) fn head_state(heads: u32, key_dim: u32, value_dim: u32) -> FormalBufferSpec {
    let fixed = |extent: u32| DimConstraint::Fixed(extent.into());
    FormalBufferSpec {
        dtype_mask: dtype_bit(BufferDType::F32),
        rank: Some(4),
        dims: [EQ_B, fixed(heads), fixed(key_dim), fixed(value_dim), DimConstraint::AnyPos],
        same_dtype_as_arg: None,
    }
}

/// Chunk states or their adjoints `[B, Hv, NC, Dk, Dv]`, a tape of the tokens' dtype where the launch stores or
/// reads one (`ChunkRecurrenceBwdSpec::token_tape`), else of fp32.
pub(super) fn chunk_states(spec: ChunkRecurrenceBwdSpec, value_dim: u32) -> FormalBufferSpec {
    let fixed = |extent: u32| DimConstraint::Fixed(extent.into());
    FormalBufferSpec {
        dtype_mask: dtype_bit(io_to_buffer_dtype(spec.tape_dtype())),
        rank: Some(5),
        dims: [EQ_B, fixed(spec.req.num_heads), chunk_dim(spec), fixed(spec.req.key_dim), fixed(value_dim)],
        same_dtype_as_arg: None,
    }
}

/// The grid's axis over the batch's value heads, `B Hv` CTAs.
pub(super) const fn value_head_rows(heads: u32) -> GridDimRule {
    GridDimRule::CeilDivArgDim { arg: 0, dim: 0, div: 1, mul: heads }
}


/// A launch's batch (`p_batch`, `%r_B`) and its rows of value heads, `%r_BH = B Hv`.
pub(super) fn emit_batch_rows(body: &mut Vec<Line>, heads: u32) {
    body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec!["%r_B".into()], addr: ins::Addr { base: ins::Operand::Symbol("p_batch".into()), offset: 0 } }));
    body.emit(Line::scalar(Alu::MulLoU32, "%r_BH", [vreg_op("%r_B"), imm(heads as u64)]));
}

/// A launch's CTA among the batch's value heads, once bound (`%r_bh` below `%r_BH`): its batch row `%r_b`, value head
/// `%r_h` and the key head it reads, `%r_hk` (a key head `Hv / Hk` value heads'); and each of `columns`, a `[B, T,
/// H, D]` operand's pointer, the head it reads (`%r_h` or `%r_hk`) and a head's bytes a token (64-bit), advanced to its head.
pub(super) fn emit_heads(body: &mut Vec<Line>, spec: ChunkRecurrenceBwdSpec, columns: &[(&str, &str, u64)]) {
    let heads = spec.req.num_heads;
    body.emit(Line::scalar(Alu::DivU32, "%r_b", [vreg_op("%r_bh"), imm(heads as u64)]));
    body.emit(Line::scalar(Alu::RemU32, "%r_h", [vreg_op("%r_bh"), imm(heads as u64)]));
    body.emit(Line::scalar(Alu::DivU32, "%r_hk", [vreg_op("%r_h"), imm((heads / spec.key_heads()) as u64)]));
    for &(pointer, head, bytes) in columns {
        emit_wide_index_bytes(body, "%rd_tmp", head, bytes);
        body.emit(Line::scalar(Alu::AddU64, &pointer, [vreg_op(&pointer), vreg_op("%rd_tmp")]));
    }
}

/// The elements between a head's consecutive tokens' rows of a `[B, T, heads, width]` operand: every head's row.
pub(super) const fn token_stride(heads: u32, width: u32) -> u64 {
    heads as u64 * width as u64
}

/// `%rd_ptr`, the address of the column in register `col` (an element of `element` bytes) of row `row` of `base`'s
/// rows `row_bytes` apart: the row's place in 64 bits, rows of many heads' tokens lying further apart than a u32
/// reaches (`[B, T, H, D]`).
pub(super) fn emit_row_address(
    body: &mut Vec<Line>,
    base: &str,
    row: &str,
    row_bytes: u64,
    col: &str,
    element: u32,
) {
    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_off", [vreg_op(row)]));
    body.emit(Line::scalar(Alu::MulLoU64, "%rd_off", [vreg_op("%rd_off"), imm(row_bytes)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op(base), vreg_op("%rd_off")]));
    body.emit(Line::scalar(Alu::MulWideU32, "%rd_off", [vreg_op(col), imm(element as u64)]));
    body.emit(Line::scalar(Alu::AddU64, "%rd_ptr", [vreg_op("%rd_ptr"), vreg_op("%rd_off")]));
}
