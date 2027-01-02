//! CuTe [`ComposedLayout`] shared-memory addressing and Hopper/Blackwell SMEM matrix descriptor
//! lowering, sharing `rime-cute`'s verified algebra (`ComposedLayout`, `Swizzle`, `SwizzleMode`,
//! `encode_smem_matrix_desc`, `encode_tcgen05_smem_desc`, `encode_tcgen05_smem_desc_abs`).

use crate::codegen::inst::{EmitPtx, PtxStmt as Line, ScalarOp as Alu, register as vreg_op, immediate as imm};
pub use rime_cute::{
    ComposedLayout, FlatLayout, IntTuple, Layout, SmemMatrixDesc, SmemStorage, Swizzle,
    SwizzleMode, decode_smem_matrix_desc, encode_smem_matrix_desc, encode_tcgen05_smem_desc,
    encode_tcgen05_smem_desc_abs, swizzle_lbo_sbo, swizzle_mn_major_lbo_sbo,
};

pub use crate::codegen::ir::{
    emit_smem_desc_base, emit_smem_desc_step as emit_smem_desc_monotonic_step,
    emit_smem_desc_steps as emit_smem_desc_u32_step,
};
use crate::codegen::tma::{emit_swizzle, row_bank_swizzle};

/// Builds a `rime_cute::ComposedLayout` for a shared-memory matrix tile:
/// - `atoms = true`: 3-mode TMA atom layout `(atom_bytes, num_atoms, pitch) : (1, pitch * atom_bytes, atom_bytes)`
///   composed with `swizzle.swizzle()` (`Swizzle<B, 4, 3>`);
/// - `atoms = false`: 2-mode row-major layout `(row_bytes, pitch) : (1, row_bytes)` composed with
///   `tma::row_bank_swizzle(row_bytes)` (`Swizzle<B, 4, S>`).
pub fn tile_layout(
    row_bytes: u32,
    swizzle: SwizzleMode,
    atom_bytes: u32,
    pitch: u32,
    atoms: bool,
) -> ComposedLayout {
    let rows = u64::from(pitch.max(1));
    if atoms {
        let atom = u64::from(atom_bytes.max(16));
        let count = (u64::from(row_bytes) / atom).max(1);
        tile_modes(swizzle.swizzle(), [atom, count, rows], [1, rows * atom, atom])
    } else {
        row_modes(row_bank_swizzle(row_bytes), row_bytes, pitch)
    }
}

// Both trees are flat, of the same rank by construction. The extents
// are physical u32 row widths and pitches, whose product fits u64.
fn tile_modes<const N: usize>(swizzle: Swizzle, shape: [u64; N], stride: [u64; N]) -> ComposedLayout {
    let layout = Layout { shape: IntTuple::leaves(&shape), stride: IntTuple::leaves(&stride) };
    ComposedLayout::new(swizzle, 0, layout)
}

fn row_modes(swizzle: Swizzle, bytes: u32, rows: u32) -> ComposedLayout {
    let cols = u64::from(bytes.max(1));
    tile_modes(swizzle, [cols, u64::from(rows.max(1))], [1, cols])
}

pub fn row_layout(row_bytes: u32, rows: u32) -> ComposedLayout {
    row_modes(Swizzle::NONE, row_bytes, rows)
}

fn dimensions(composed: &ComposedLayout) -> Vec<u64> {
    let mut extents = Vec::with_capacity(composed.layout.rank());
    composed.layout.shape.flatten(&mut extents);
    extents
}

pub fn composed_row_bytes(composed: &ComposedLayout) -> u32 {
    let shape = dimensions(composed);
    (if shape.len() == 3 { shape[0] * shape[1] } else { shape[0] }) as u32
}

pub fn composed_atom_bytes(composed: &ComposedLayout) -> u32 {
    dimensions(composed)[0] as u32
}

pub fn composed_pitch(composed: &ComposedLayout) -> u32 {
    let shape = dimensions(composed);
    shape[shape.len() - 1] as u32
}

/// Emits `dst = base + composed.crd2idx(row * row_bytes + col_bytes)` bit-for-bit without mutating
/// `row` or `col_bytes` (`swizzle(offset + layout(idx))`, matching `rime-cute/src/swizzle.rs`).
/// `dst`, `tmp_a`, and `tmp_b` may be overwritten (`tmp_a`/`tmp_b` must be distinct from `dst`,
/// `base`, `row`, and `col_bytes` when `num_atoms > 1`).
pub fn emit_composed_addr(
    body: &mut impl EmitPtx,
    composed: &ComposedLayout,
    (dst, base): (&str, &str),
    (row, col_bytes, tmp_a, tmp_b): (crate::codegen::inst::Operand, &str, &str, &str),
) {
    let shape = dimensions(composed);
    if shape.len() == 3 {
        let atom_bytes = shape[0] as u32;
        let num_atoms = shape[1] as u32;
        let mut stride = Vec::with_capacity(shape.len());
        composed.layout.stride.flatten(&mut stride);
        let atom_stride = stride[1] as u32;
        if num_atoms <= 1 {
            body.emit(Line::scalar(Alu::MadLoU32, dst, [row, imm(atom_bytes.into()), vreg_op(col_bytes)]));
        } else {
            if atom_bytes.is_power_of_two() {
                let shift = atom_bytes.trailing_zeros();
                body.emit(Line::scalar(Alu::ShrU32, tmp_a, [vreg_op(col_bytes), imm(shift.into())]));
                body.emit(Line::scalar(Alu::AndB32, tmp_b, [vreg_op(col_bytes), imm((atom_bytes - 1).into())]));
            } else {
                body.emit(Line::scalar(Alu::DivU32, tmp_a, [vreg_op(col_bytes), imm(atom_bytes.into())]));
                body.emit(Line::scalar(Alu::RemU32, tmp_b, [vreg_op(col_bytes), imm(atom_bytes.into())]));
            }
            body.emit(Line::scalar(Alu::MadLoU32, dst, [row, imm(atom_bytes.into()), vreg_op(tmp_b)]));
            let swz = composed.swizzle;
            let swz_hi = u32::from(swz.base()) + u32::from(swz.shift()) + u32::from(swz.bits());
            let stride_preserves_swz = swz.bits() == 0
                || 1u64.checked_shl(swz_hi).is_some_and(|p| u64::from(atom_stride).is_multiple_of(p));
            if composed.offset == 0 && stride_preserves_swz {
                // `P | atom_stride` => `swizzle(a * atom_stride + x) == a * atom_stride + swizzle(x)`
                // identically; swizzling before adding `atom_stride` keeps `tmp_a` out of the swizzle
                // chain and avoids register spills under tight `setmaxnreg` budgets (e.g. `sm_90a` `B32`).
                emit_swizzle(body, dst, tmp_b, swz);
                body.emit(Line::scalar(Alu::MadLoU32, dst, [vreg_op(tmp_a), imm(atom_stride.into()), vreg_op(dst)]));
                body.emit(Line::scalar(Alu::AddU32, dst, [vreg_op(dst), vreg_op(base)]));
                return;
            }
            body.emit(Line::scalar(Alu::MadLoU32, dst, [vreg_op(tmp_a), imm(atom_stride.into()), vreg_op(dst)]));
        }
    } else {
        let row_bytes = shape[0] as u32;
        body.emit(Line::scalar(Alu::MadLoU32, dst, [row, imm(row_bytes.into()), vreg_op(col_bytes)]));
    }
    if composed.offset != 0 {
        body.emit(Line::scalar(Alu::AddU32, dst, [vreg_op(dst), imm(composed.offset)]));
    }
    emit_swizzle(body, dst, tmp_a, composed.swizzle);
    body.emit(Line::scalar(Alu::AddU32, dst, [vreg_op(dst), vreg_op(base)]));
}

/// Applies the 16-byte row-bank XOR permutation derived from `rime-cute`'s row swizzle in place on
/// a 128-byte-aligned shared address `dst` (keeps `base` dead before swizzle on tight-register GPUs).
pub fn emit_row_swizzle(
    body: &mut impl EmitPtx,
    dst: &str,
    row: crate::codegen::inst::Operand,
    tmp: &str,
    row_bytes: u32,
) {
    crate::codegen::tma::emit_row_bank_swizzle(body, dst, row, tmp, row_bytes);
}

/// Derives the constant 64-bit shared-memory matrix descriptor template (`start = 0`) for
/// Hopper `wgmma` (`tcgen05 = false`, bit 46 = 0) or Blackwell `tcgen05.mma` (`tcgen05 = true`,
/// bit 46 = 1), supporting both K-major (`mn_major = false`) and MN-major (`mn_major = true`).
pub const fn smem_desc_template(
    swizzle: SwizzleMode,
    phys_rows: u32,
    mn_major: bool,
    tcgen05: bool,
) -> u64 {
    let (lbo, sbo) = if mn_major {
        swizzle_mn_major_lbo_sbo(swizzle, phys_rows)
    } else {
        swizzle_lbo_sbo(swizzle)
    };
    if tcgen05 {
        encode_tcgen05_smem_desc(0, lbo, sbo, 0, swizzle)
    } else {
        encode_smem_matrix_desc(0, lbo, sbo, 0, swizzle)
    }
}

/// Derives the constant 64-bit shared-memory matrix descriptor template directly from a
/// [`ComposedLayout`] created by [`tile_layout`].
pub fn smem_desc_template_for_layout(
    composed: &ComposedLayout,
    mn_major: bool,
    tcgen05: bool,
) -> u64 {
    let swizzle = match composed.swizzle {
        Swizzle::B128 => SwizzleMode::B128,
        Swizzle::B64 => SwizzleMode::B64,
        Swizzle::B32 => SwizzleMode::B32,
        _ => SwizzleMode::None,
    };
    smem_desc_template(swizzle, composed_pitch(composed), mn_major, tcgen05)
}

/// Derives the constant 64-bit Blackwell Ultra (`sm_103a`) K=96 absolute-LBO shared-memory matrix
/// descriptor template (`bit 46 = 1`, `bit 52 = 1`, LBO holding `second_buf_bytes`).
pub const fn smem_desc_template_abs(
    second_buf_bytes: u32,
    swizzle: SwizzleMode,
    phys_rows: u32,
    mn_major: bool,
) -> u64 {
    let (_, sbo) = if mn_major {
        swizzle_mn_major_lbo_sbo(swizzle, phys_rows)
    } else {
        swizzle_lbo_sbo(swizzle)
    };
    encode_tcgen05_smem_desc_abs(0, second_buf_bytes, sbo, swizzle)
}
