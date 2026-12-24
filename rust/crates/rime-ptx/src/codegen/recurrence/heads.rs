//! The chunked recurrence's token operands as a layer holds them, `[B, T, H, D]`: their ABI specs (a key head's
//! keys and queries, a value head's values, gates, states and chunk states), a CTA's batch row, value head and
//! key head (grouped queries read in place), and a token row's address in 64 bits.

use crate::codegen::abi::{DimConstraint, FormalBufferSpec, GridDimRule, dtype_bit};
use crate::codegen::ir::{PtxParam, PtxParamKind, PtxType};
use crate::codegen::recurrence::DecayKind;
use crate::codegen::recurrence::chunk_bwd::ChunkRecurrenceBwdSpec;
use crate::codegen::tma::BufferDType;

/// The tokens of a chunk: the trained geometry's, a sequence's last chunk a tail of the rest.
pub(super) const CHUNK: u32 = 64;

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

/// A launch's first operand, its keys or queries `[B, T, Hk, Dk]` in the tokens' dtype (`io`): the dims and dtype
/// the others follow.
pub(super) fn leading_operand(io: u16, key_heads: u32, key_dim: u32) -> FormalBufferSpec {
    let (any, fixed) = (DimConstraint::AnyPos, DimConstraint::Fixed);
    let dims = [any, any, fixed(key_heads), fixed(key_dim), any];
    FormalBufferSpec { dtype_mask: io, rank: Some(4), dims, same_dtype_as_arg: None }
}

/// An operand or result `[B, T, heads, width]` in the first operand's dtype: its keys' heads (`Hk`) or values'.
pub(super) fn token_operand(io: u16, heads: u32, width: u32) -> FormalBufferSpec {
    let fixed = DimConstraint::Fixed;
    let dims = [EQ_B, EQ_T, fixed(heads), fixed(width), DimConstraint::AnyPos];
    FormalBufferSpec { dtype_mask: io, rank: Some(4), dims, same_dtype_as_arg: Some(0) }
}

/// A value head's fp32 scalar a token, `F32 [B, T, Hv]`: write gates, a head's cumulative exponents and their
/// gradients.
pub(super) fn token_vector(heads: u32) -> FormalBufferSpec {
    let any = DimConstraint::AnyPos;
    let dims = [EQ_B, EQ_T, DimConstraint::Fixed(heads), any, any];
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

/// A value head's state, `F32 [B, Hv, Dk, Dv]`.
pub(super) fn head_state(heads: u32, key_dim: u32, value_dim: u32) -> FormalBufferSpec {
    let fixed = DimConstraint::Fixed;
    FormalBufferSpec {
        dtype_mask: dtype_bit(BufferDType::F32),
        rank: Some(4),
        dims: [EQ_B, fixed(heads), fixed(key_dim), fixed(value_dim), DimConstraint::AnyPos],
        same_dtype_as_arg: None,
    }
}

/// Each chunk's entering state, `F32 [B, Hv, NC, Dk, Dv]`, a value head's chunks in turn.
pub(super) fn chunk_states(heads: u32, key_dim: u32, value_dim: u32) -> FormalBufferSpec {
    let fixed = DimConstraint::Fixed;
    FormalBufferSpec {
        dtype_mask: dtype_bit(BufferDType::F32),
        rank: Some(5),
        dims: [EQ_B, fixed(heads), EQ_NC, fixed(key_dim), fixed(value_dim)],
        same_dtype_as_arg: None,
    }
}

/// The grid's axis over the batch's value heads, `B Hv` CTAs.
pub(super) const fn value_head_rows(heads: u32) -> GridDimRule {
    GridDimRule::CeilDivArgDim { arg: 0, dim: 0, div: 1, mul: heads }
}


/// A launch's batch (`p_batch`, `%r_B`) and its rows of value heads, `%r_BH = B Hv`.
pub(super) fn emit_batch_rows(body: &mut Vec<String>, heads: u32) {
    body.push("ld.param.u32 %r_B, [p_batch];".into());
    body.push(format!("mul.lo.u32 %r_BH, %r_B, {heads};"));
}

/// A launch's CTA among the batch's value heads, once bound (`%r_bh` below `%r_BH`): its batch row `%r_b`, value head
/// `%r_h` and the key head it reads, `%r_hk` (a key head `Hv / Hk` value heads'); and each of `columns`, a `[B, T,
/// H, D]` operand's pointer, the head it reads (`%r_h` or `%r_hk`) and a head's bytes a token, advanced to its head.
pub(super) fn emit_heads(body: &mut Vec<String>, spec: ChunkRecurrenceBwdSpec, columns: &[(&str, &str, u32)]) {
    let heads = spec.req.num_heads;
    body.push(format!("div.u32 %r_b, %r_bh, {heads};"));
    body.push(format!("rem.u32 %r_h, %r_bh, {heads};"));
    body.push(format!("div.u32 %r_hk, %r_h, {};", heads / spec.key_heads()));
    for (pointer, head, bytes) in columns {
        body.push(format!("mul.wide.u32 %rd_tmp, {head}, {bytes};"));
        body.push(format!("add.u64 {pointer}, {pointer}, %rd_tmp;"));
    }
}

/// The elements between a head's consecutive tokens' rows of a `[B, T, heads, width]` operand: every head's row.
pub(super) const fn token_stride(heads: u32, width: u32) -> u64 {
    heads as u64 * width as u64
}

/// A column of a row (`emit_row_address`): a register's, or one the emitter knows.
#[derive(Debug, Clone, Copy)]
pub(super) enum Column<'a> {
    Of(&'a str),
    At(u32),
}

/// `%rd_ptr`, the address of `col` (`Column`, an element of `element` bytes) of row `row` of `base`'s rows
/// `row_bytes` apart: the row's place in 64 bits, rows of many heads' tokens lying further apart than a u32 reaches
/// (`[B, T, H, D]`).
pub(super) fn emit_row_address(
    body: &mut Vec<String>,
    base: &str,
    row: &str,
    row_bytes: u64,
    col: Column<'_>,
    element: u32,
) {
    body.push(format!("cvt.u64.u32 %rd_off, {row};"));
    body.push(format!("mul.lo.u64 %rd_off, %rd_off, {row_bytes};"));
    body.push(format!("add.u64 %rd_ptr, {base}, %rd_off;"));
    match col {
        Column::Of(register) => {
            body.push(format!("mul.wide.u32 %rd_off, {register}, {element};"));
            body.push("add.u64 %rd_ptr, %rd_ptr, %rd_off;".into());
        }
        Column::At(0) => {}
        Column::At(at) => body.push(format!("add.u64 %rd_ptr, %rd_ptr, {};", u64::from(at) * u64::from(element))),
    }
}
