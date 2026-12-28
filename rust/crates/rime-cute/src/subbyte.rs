//! Sub-byte (`NVFP4` / `MXFP4` 4-bit, ternary 2-bit) and block-scaled (`MXFP8` 1×32 E8M0,
//! `NVFP4` 1×16 UE4M3, Blackwell 128×4 TMEM/MMA tiled scale factor) layouts built on [`Layout`].
//!
//! All bit-addressing and byte-stride calculations use checked integer arithmetic so Charon/Aeneas
//! extracts them cleanly into Lean 4.

use crate::layout::{FlatLayout, IntTuple, Layout, LayoutError, Mode};

/// Element width in bits, covering sub-byte quantized formats up through 64-bit scalars.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ElementBits {
    /// 2-bit packed ternary / int2 (4 elements per byte).
    Bits2,
    /// 4-bit packed `NVFP4` (`e2m1`) / `MXFP4` (2 elements per byte).
    Bits4,
    /// 8-bit `FP8` (`e4m3`/`e5m2`), `MXFP8`, `UE8M0`, `UE4M3`, `u8`/`s8`.
    Bits8,
    /// 16-bit `BF16` / `F16` / `u16`.
    Bits16,
    /// 32-bit `F32` / `TF32` / `s32` / `u32`.
    Bits32,
    /// 64-bit `F64` / `s64` / `u64`.
    Bits64,
}

impl ElementBits {
    #[inline]
    pub const fn bits(self) -> u32 {
        match self {
            Self::Bits2 => 2,
            Self::Bits4 => 4,
            Self::Bits8 => 8,
            Self::Bits16 => 16,
            Self::Bits32 => 32,
            Self::Bits64 => 64,
        }
    }

    /// Number of elements packed into one byte (`4` for 2-bit, `2` for 4-bit, `1` for >= 8-bit).
    #[inline]
    pub const fn elems_per_byte(self) -> u32 {
        match self {
            Self::Bits2 => 4,
            Self::Bits4 => 2,
            Self::Bits8 | Self::Bits16 | Self::Bits32 | Self::Bits64 => 1,
        }
    }

    /// Whole bytes per element for byte-addressed types (`None` for sub-byte 2-bit/4-bit formats).
    #[inline]
    pub const fn whole_bytes(self) -> Option<u32> {
        match self {
            Self::Bits2 | Self::Bits4 => None,
            Self::Bits8 => Some(1),
            Self::Bits16 => Some(2),
            Self::Bits32 => Some(4),
            Self::Bits64 => Some(8),
        }
    }
}

/// Checked byte width of a packed contiguous row of `elements` elements of width `elem`.
/// Fails if `elements * elem.bits()` is not a whole number of bytes or overflows `u64`.
#[inline]
pub const fn packed_row_bytes_checked(elem: ElementBits, elements: u64) -> Option<u64> {
    let Some(total_bits) = elements.checked_mul(elem.bits() as u64) else {
        return None;
    };
    if !total_bits.is_multiple_of(8) {
        return None;
    }
    Some(total_bits / 8)
}

/// Standard block-scaled tensor format pairing packed element storage with block scale factors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BlockScaleKind {
    /// OCP MXFP8: 8-bit E4M3/E5M2 codes with 1×32 `UE8M0` scale factors.
    MxFp8,
    /// NVIDIA NVFP4: 4-bit packed E2M1 codes with 1×16 `UE4M3` scale factors.
    NvFp4,
    /// OCP MXFP4: 4-bit packed E2M1 codes with 1×32 `UE8M0` scale factors.
    MxFp4,
    /// 2-bit packed ternary codes with configurable group size (e.g., 1×32 or 1×128).
    Ternary { group_size: u32 },
}

impl BlockScaleKind {
    #[inline]
    pub const fn elem_bits(self) -> ElementBits {
        match self {
            Self::MxFp8 => ElementBits::Bits8,
            Self::NvFp4 | Self::MxFp4 => ElementBits::Bits4,
            Self::Ternary { .. } => ElementBits::Bits2,
        }
    }

    #[inline]
    pub const fn scale_group_size(self) -> u32 {
        match self {
            Self::MxFp8 | Self::MxFp4 => 32,
            Self::NvFp4 => 16,
            Self::Ternary { group_size } => group_size,
        }
    }
}

/// Bit-addressed layout pairing a logical element [`Layout`] with its [`ElementBits`] width.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PackedLayout {
    pub elem: ElementBits,
    pub layout: Layout,
}

impl PackedLayout {
    pub const fn new(elem: ElementBits, layout: Layout) -> Self {
        Self { elem, layout }
    }

    /// Maps logical flat index `idx` to `(byte_offset, bit_shift_within_byte)`.
    pub fn byte_and_bit_offset(&self, idx: u64) -> Result<(u64, u8), LayoutError> {
        let elem_off = self.layout.crd2idx(idx)?;
        let bit_off = elem_off
            .checked_mul(u64::from(self.elem.bits()))
            .ok_or(LayoutError::Overflow)?;
        Ok((bit_off / 8, (bit_off % 8) as u8))
    }

    /// Total storage footprint in bytes (rounding up to whole bytes).
    pub fn storage_bytes(&self) -> Result<u64, LayoutError> {
        let cosize = self.layout.cosize()?;
        let bits = cosize
            .checked_mul(u64::from(self.elem.bits()))
            .ok_or(LayoutError::Overflow)?;
        Ok(bits.div_ceil(8))
    }
}

/// Fixed `128×4` Blackwell `tcgen05.mma` / `mma.sync` block-scale factor tile descriptor:
/// `((32, 4, M/128), (4, K_sf/4))` with stride `((16, 4, 512 * (K_sf/4)), (1, 512))`.
/// Shared single source of truth for the flat layout, hierarchical layout, and allocation-free
/// scalar offset lookup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BlackwellScaleTile128x4 {
    lane_extent: u64,
    rep_extent: u64,
    k_in_extent: u64,
    lane_stride: u64,
    rep_stride: u64,
    k_in_stride: u64,
    k_tile_stride: u64,
}

const BLACKWELL_SCALE_TILE_128X4: BlackwellScaleTile128x4 = BlackwellScaleTile128x4 {
    lane_extent: 32,
    rep_extent: 4,
    k_in_extent: 4,
    lane_stride: 16,
    rep_stride: 4,
    k_in_stride: 1,
    k_tile_stride: 512,
};

#[inline]
const fn blackwell_scale_factor_modes_128x4(
    m_tiles: u64,
    k_sf_tiles: u64,
) -> Result<[Mode; 5], LayoutError> {
    if m_tiles == 0 || k_sf_tiles == 0 {
        return Err(LayoutError::ZeroExtent);
    }
    let t = BLACKWELL_SCALE_TILE_128X4;
    let Some(m_tile_stride) = k_sf_tiles.checked_mul(t.k_tile_stride) else {
        return Err(LayoutError::Overflow);
    };
    Ok([
        Mode { shape: t.lane_extent, stride: t.lane_stride },
        Mode { shape: t.rep_extent, stride: t.rep_stride },
        Mode { shape: m_tiles, stride: m_tile_stride },
        Mode { shape: t.k_in_extent, stride: t.k_in_stride },
        Mode { shape: k_sf_tiles, stride: t.k_tile_stride },
    ])
}

/// Blackwell `128×4` `tcgen05.mma` / `mma.sync` block-scale factor tiled layout (CuTe
/// `((32, 4, M/128), (4, K_sf/4))` with stride `((16, 4, 512 * (K_sf/4)), (1, 512))`):
/// maps logical `(row, k_block)` in `[0, m) × [0, k_sf)` to its byte offset inside the
/// 512-byte swizzled scale tile buffer without heap allocation.
#[inline]
pub const fn block_scale_tiled_offset_128x4(
    row: u64,
    k_block: u64,
    k_sf_tiles: u64,
) -> Option<u64> {
    let t = BLACKWELL_SCALE_TILE_128X4;
    let m_tile_rows = t.lane_extent * t.rep_extent;
    let m_tile = row / m_tile_rows;
    let m_in_tile = row % m_tile_rows;
    let lane = m_in_tile % t.lane_extent;
    let rep = m_in_tile / t.lane_extent; // 0..4
    let k_tile = k_block / t.k_in_extent;
    let k_in_tile = k_block % t.k_in_extent;
    let Some(tile_idx) = m_tile.checked_mul(k_sf_tiles) else {
        return None;
    };
    let Some(tile_idx) = tile_idx.checked_add(k_tile) else {
        return None;
    };
    let Some(tile_base) = tile_idx.checked_mul(t.k_tile_stride) else {
        return None;
    };
    let Some(in_tile) = lane.checked_mul(t.lane_stride) else {
        return None;
    };
    let Some(in_tile) = in_tile.checked_add(rep * t.rep_stride + k_in_tile * t.k_in_stride) else {
        return None;
    };
    tile_base.checked_add(in_tile)
}

/// Constructs the hierarchical CuTe [`Layout`] for Blackwell `128×4` tiled block scale factors
/// covering `m_tiles * 128` rows and `k_sf_tiles * 4` scale columns.
pub fn blackwell_scale_factor_layout_128x4(
    m_tiles: u64,
    k_sf_tiles: u64,
) -> Result<Layout, LayoutError> {
    let modes = blackwell_scale_factor_modes_128x4(m_tiles, k_sf_tiles)?;
    let shape = IntTuple::pair(
        IntTuple::leaves(&[modes[0].shape, modes[1].shape, modes[2].shape]),
        IntTuple::leaves(&[modes[3].shape, modes[4].shape]),
    );
    let stride = IntTuple::pair(
        IntTuple::leaves(&[modes[0].stride, modes[1].stride, modes[2].stride]),
        IntTuple::leaves(&[modes[3].stride, modes[4].stride]),
    );
    Layout::new(shape, stride)
}

/// Flat colexicographical view of [`blackwell_scale_factor_layout_128x4`] for Aeneas proofs.
pub fn blackwell_scale_factor_flat_128x4(
    m_tiles: u64,
    k_sf_tiles: u64,
) -> Result<FlatLayout, LayoutError> {
    let modes = blackwell_scale_factor_modes_128x4(m_tiles, k_sf_tiles)?;
    let mut out = Vec::new();
    out.push(modes[0]);
    out.push(modes[1]);
    out.push(modes[2]);
    out.push(modes[3]);
    out.push(modes[4]);
    FlatLayout::new(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_nvfp4_and_ternary_byte_bit_offsets() {
        let nvfp4 = PackedLayout::new(ElementBits::Bits4, Layout::row_major(&[4, 16]).unwrap());
        assert_eq!(nvfp4.storage_bytes().unwrap(), 32);
        assert_eq!(nvfp4.byte_and_bit_offset(0).unwrap(), (0, 0));
        // Mode 0 is row (stride 16 elems = 8 bytes); idx=1 is (row=1, col=0) -> byte 8, bit 0.
        assert_eq!(nvfp4.byte_and_bit_offset(1).unwrap(), (8, 0));
        // idx=4 is (row=0, col=1) -> byte 0, bit 4.
        assert_eq!(nvfp4.byte_and_bit_offset(4).unwrap(), (0, 4));

        assert_eq!(packed_row_bytes_checked(ElementBits::Bits4, 32), Some(16));
        assert_eq!(packed_row_bytes_checked(ElementBits::Bits4, 3), None);
        assert_eq!(packed_row_bytes_checked(ElementBits::Bits2, 16), Some(4));
        assert_eq!(packed_row_bytes_checked(ElementBits::Bits2, 5), None);
    }

    #[test]
    fn blackwell_128x4_scale_factor_layout_is_bijective_and_matches_formula() {
        let m_tiles = 2u64;
        let k_sf_tiles = 3u64;
        let layout = blackwell_scale_factor_layout_128x4(m_tiles, k_sf_tiles).unwrap();
        let flat = blackwell_scale_factor_flat_128x4(m_tiles, k_sf_tiles).unwrap();
        assert!(flat.is_bijective().unwrap());
        assert_eq!(flat.size().unwrap(), m_tiles * 128 * k_sf_tiles * 4);
        for row in 0..(m_tiles * 128) {
            for kb in 0..(k_sf_tiles * 4) {
                let got = layout.eval_modes(&[row, kb]).unwrap();
                let exp = block_scale_tiled_offset_128x4(row, kb, k_sf_tiles).unwrap();
                assert_eq!(got, exp, "row={row}, kb={kb}");
            }
        }
    }
}
