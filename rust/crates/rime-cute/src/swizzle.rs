//! Single source of truth for CuTe `Swizzle<B, M, S>`, Hopper/Blackwell `SwizzleMode`,
//! CUDA `CUtensorMapSwizzle` (`TmaSwizzle`), and WGMMA/`tcgen05` shared-memory matrix descriptors.
//!
//! Replaces all 4 duplicate swizzle enums across `rime-schedule` and `rime-ptx` and aligns bit-for-bit
//! with `nvgpu-lean`'s `NV.Async.Swizzle` and `NV.Async.Wgmma.Desc` / `NV.Async.Tcgen05.sdesc`.

use crate::layout::{Layout, LayoutError};

/// General CuTe swizzle functor `Swizzle<bits, base, shift>`:
///
/// `apply(offset) = offset ^ (((offset >> (base + shift)) & ((1 << bits) - 1)) << base)`.
///
/// When `shift >= bits`, the source bitfield `[base + shift, base + shift + bits)` is disjoint
/// from the XOR destination bitfield `[base, base + bits)`, making `apply` an exact involution
/// (`apply(apply(x)) == x`) and therefore a bijection on every aligned address range.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Swizzle {
    bits: u8,
    base: u8,
    shift: u8,
}

impl Swizzle {
    pub const NONE: Self = Self {
        bits: 0,
        base: 4,
        shift: 3,
    };
    /// 32-byte TMA / WGMMA / tcgen05 swizzle (`Swizzle<1, 4, 3>`).
    pub const B32: Self = Self {
        bits: 1,
        base: 4,
        shift: 3,
    };
    /// 64-byte TMA / WGMMA / tcgen05 swizzle (`Swizzle<2, 4, 3>`).
    pub const B64: Self = Self {
        bits: 2,
        base: 4,
        shift: 3,
    };
    /// 128-byte TMA / WGMMA / tcgen05 swizzle (`Swizzle<3, 4, 3>`).
    pub const B128: Self = Self {
        bits: 3,
        base: 4,
        shift: 3,
    };
    /// Blackwell 128B swizzle with 32B atom (`Swizzle<2, 5, 2>`).
    pub const B128_ATOM32B: Self = Self {
        bits: 2,
        base: 5,
        shift: 2,
    };
    /// Blackwell 128B swizzle with 64B atom (`Swizzle<1, 6, 1>`).
    pub const B128_ATOM64B: Self = Self {
        bits: 1,
        base: 6,
        shift: 1,
    };

    #[inline]
    pub const fn new(bits: u8, base: u8, shift: u8) -> Option<Self> {
        let sum = (base as u16) + (shift as u16) + (bits as u16);
        // Two disjoint bit ranges must fit in the address. This also
        // bounds the mask width and every nonempty shift below 64.
        if base < 64 && shift >= bits && sum <= 64 {
            Some(Self { bits, base, shift })
        } else {
            None
        }
    }

    /// Number of XORed swizzle bits (`0` for [`Swizzle::NONE`]).
    #[inline]
    pub const fn bits(self) -> u8 {
        self.bits
    }

    /// Log2 atom width in bytes (`base` in `Swizzle<bits, base, shift>`).
    #[inline]
    pub const fn base(self) -> u8 {
        self.base
    }

    /// Bit shift distance between destination and source fields (`shift` in `Swizzle<bits, base, shift>`).
    #[inline]
    pub const fn shift(self) -> u8 {
        self.shift
    }

    /// Atom width in bytes (`1 << base`).
    #[inline]
    pub const fn atom_bytes(self) -> u64 {
        1u64 << self.base
    }

    /// Swizzle span width in bytes (`0` when `bits == 0`, else `1 << (base + bits)`).
    #[inline]
    pub const fn span_bytes(self) -> u64 {
        if self.bits == 0 {
            0
        } else {
            1u64 << (self.base + self.bits)
        }
    }

    /// Applies the swizzle permutation to a 32-bit byte offset (total across the full `u64`
    /// swizzle parameter domain without shift overflow).
    #[inline]
    pub const fn apply(self, offset: u32) -> u32 {
        self.apply_u64(offset as u64) as u32
    }

    /// Applies the swizzle permutation to a 64-bit byte offset.
    #[inline]
    pub const fn apply_u64(self, offset: u64) -> u64 {
        if self.bits == 0 {
            return offset;
        }
        let mask = (1u64 << self.bits) - 1;
        let hi = (offset >> (self.base + self.shift)) & mask;
        offset ^ (hi << self.base)
    }
}

/// Composed CuTe layout `swizzle ∘ layout` mapping coordinates to swizzled byte offsets.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ComposedLayout {
    pub swizzle: Swizzle,
    pub offset: u64,
    pub layout: Layout,
}

impl ComposedLayout {
    pub const fn new(swizzle: Swizzle, offset: u64, layout: Layout) -> Self {
        Self {
            swizzle,
            offset,
            layout,
        }
    }

    /// Evaluates `swizzle(offset + layout(idx))`.
    pub fn crd2idx(&self, idx: u64) -> Result<u64, LayoutError> {
        let lin = self.layout.crd2idx(idx)?;
        let shifted = self.offset.checked_add(lin).ok_or(LayoutError::Overflow)?;
        Ok(self.swizzle.apply_u64(shifted))
    }
}

/// Canonical 4-way shared-memory swizzle mode for Hopper WGMMA and Blackwell `tcgen05` descriptors
/// (single source of truth replacing `rime-schedule::ir::SwizzleMode`, `rime-ptx::ir::SwizzleMode`,
/// and `rime-ptx::semantics::Swizzle`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SwizzleMode {
    None,
    B32,
    B64,
    B128,
}

impl SwizzleMode {
    /// Canonical lowercase name accepted by `parse_swizzle` and `parse_tma_swizzle_name`.
    #[inline]
    pub const fn tag(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::B32 => "b32",
            Self::B64 => "b64",
            Self::B128 => "b128",
        }
    }

    /// Swizzle span in bytes (`0` for `None`, else `32`, `64`, `128`).
    #[inline]
    pub const fn bytes(self) -> u32 {
        match self {
            Self::None => 0,
            Self::B32 => 32,
            Self::B64 => 64,
            Self::B128 => 128,
        }
    }

    /// Alias for [`Self::bytes`] matching `nvgpu-lean`'s `NV.Async.Swizzle.span`.
    #[inline]
    pub const fn span(self) -> u32 {
        self.bytes()
    }

    /// Byte-offset XOR mask for NVIDIA TMA `Swizzle<B, 4, 3>` (`off ^ ((off >> 3) & mask)`).
    #[inline]
    pub const fn tma_xor_mask(self) -> u32 {
        match self {
            Self::None => 0,
            Self::B32 => 0x10,
            Self::B64 => 0x30,
            Self::B128 => 0x70,
        }
    }

    /// Exact algebraic CuTe `Swizzle<B, 4, 3>` functor.
    #[inline]
    pub const fn swizzle(self) -> Swizzle {
        match self {
            Self::None => Swizzle::NONE,
            Self::B32 => Swizzle::B32,
            Self::B64 => Swizzle::B64,
            Self::B128 => Swizzle::B128,
        }
    }

    /// Applies the swizzle to byte offset `at` (identical to `NV.Async.Swizzle.apply`).
    #[inline]
    pub const fn apply(self, at: u32) -> u32 {
        self.swizzle().apply(at)
    }

    /// WGMMA / `tcgen05.mma` shared-memory matrix descriptor swizzle encoding (bits 62..63):
    /// `None = 0`, `B128 = 1`, `B64 = 2`, `B32 = 3`.
    #[inline]
    pub const fn desc_code(self) -> u64 {
        match self {
            Self::None => 0,
            Self::B128 => 1,
            Self::B64 => 2,
            Self::B32 => 3,
        }
    }

    /// Inverse of [`Self::desc_code`].
    #[inline]
    pub const fn from_desc_code(code: u64) -> Self {
        match code & 0x3 {
            0 => Self::None,
            1 => Self::B128,
            2 => Self::B64,
            _ => Self::B32,
        }
    }

    /// Converts to the corresponding CUDA `CUtensorMapSwizzle` value.
    #[inline]
    pub const fn to_tma(self) -> TmaSwizzle {
        match self {
            Self::None => TmaSwizzle::None,
            Self::B32 => TmaSwizzle::B32,
            Self::B64 => TmaSwizzle::B64,
            Self::B128 => TmaSwizzle::B128,
        }
    }
}

/// CUDA driver `CUtensorMapSwizzle` numeric discriminants (Hopper + Blackwell).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TmaSwizzle {
    None = 0,
    B32 = 1,
    B64 = 2,
    B128 = 3,
    B128Atom32B = 4,
    B128Atom32BFlip8B = 5,
    B128Atom64B = 6,
}

impl TmaSwizzle {
    /// Maximum legal inner-dimension box byte width when `interleave == None`.
    #[inline]
    pub const fn max_inner_box_bytes(self) -> Option<u64> {
        match self {
            Self::None => None,
            Self::B32 => Some(32),
            Self::B64 => Some(64),
            Self::B128 | Self::B128Atom32B | Self::B128Atom32BFlip8B | Self::B128Atom64B => {
                Some(128)
            }
        }
    }

    #[inline]
    pub const fn requires_blackwell(self) -> bool {
        matches!(
            self,
            Self::B128Atom32B | Self::B128Atom32BFlip8B | Self::B128Atom64B
        )
    }

    #[inline]
    pub const fn from_code(code: u32) -> Option<Self> {
        match code {
            0 => Some(Self::None),
            1 => Some(Self::B32),
            2 => Some(Self::B64),
            3 => Some(Self::B128),
            4 => Some(Self::B128Atom32B),
            5 => Some(Self::B128Atom32BFlip8B),
            6 => Some(Self::B128Atom64B),
            _ => None,
        }
    }

    /// Maps the 4 standard swizzle modes to [`SwizzleMode`]; returns `None` for Blackwell-only
    /// custom atom-width swizzles.
    #[inline]
    pub const fn as_swizzle_mode(self) -> Option<SwizzleMode> {
        match self {
            Self::None => Some(SwizzleMode::None),
            Self::B32 => Some(SwizzleMode::B32),
            Self::B64 => Some(SwizzleMode::B64),
            Self::B128 => Some(SwizzleMode::B128),
            Self::B128Atom32B | Self::B128Atom32BFlip8B | Self::B128Atom64B => None,
        }
    }

    /// Exact CuTe [`Swizzle`] for non-flip modes (`None` for `B128Atom32BFlip8B`).
    #[inline]
    pub const fn swizzle(self) -> Option<Swizzle> {
        match self {
            Self::None => Some(Swizzle::NONE),
            Self::B32 => Some(Swizzle::B32),
            Self::B64 => Some(Swizzle::B64),
            Self::B128 => Some(Swizzle::B128),
            Self::B128Atom32B => Some(Swizzle::B128_ATOM32B),
            Self::B128Atom64B => Some(Swizzle::B128_ATOM64B),
            Self::B128Atom32BFlip8B => None,
        }
    }
}

/// Shared-memory byte address where a TMA box starting at `to` puts byte `byte` of `row`
/// (each row `row_bytes` wide, padded to at least `swizzle.bytes()`).
#[inline]
pub const fn box_address(
    swizzle: SwizzleMode,
    to: u32,
    row: u32,
    row_bytes: u32,
    byte: u32,
) -> u32 {
    let span = swizzle.bytes();
    let apart = if row_bytes > span { row_bytes } else { span };
    swizzle.apply(to + row * apart + byte)
}

/// Fields `wgmma` and `tcgen05.mma` read from a 64-bit shared-memory matrix descriptor
/// (matching `nvgpu-lean` `NV.Async.Wgmma.Desc.decode` and `NV.Async.Tcgen05.sdesc`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SmemMatrixDesc {
    pub start: u32,
    pub lbo: u32,
    pub sbo: u32,
    /// Which 128-byte line of the swizzle pattern the matrix starts at (bits 49..52).
    pub base_offset: u8,
    pub swizzle: SwizzleMode,
}

/// Decodes a 64-bit Hopper `wgmma` or Blackwell `tcgen05` shared-memory matrix descriptor.
#[inline]
pub const fn decode_smem_matrix_desc(desc: u64) -> SmemMatrixDesc {
    let code = desc / (1 << 62);
    let swizzle = SwizzleMode::from_desc_code(code);
    SmemMatrixDesc {
        start: (desc % (1 << 14) * 16) as u32,
        lbo: (desc / (1 << 16) % (1 << 14) * 16) as u32,
        sbo: (desc / (1 << 32) % (1 << 14) * 16) as u32,
        base_offset: (desc / (1 << 49) % 8) as u8,
        swizzle,
    }
}

/// Derives canonical `(leading_dim_bytes, stride_dim_bytes)` for K-major WGMMA / tcgen05
/// shared-memory descriptors per PTX ISA §9.7.14.5.11 (core matrix = 8 rows × 16 bytes).
pub const fn swizzle_lbo_sbo(swizzle: SwizzleMode) -> (u32, u32) {
    match swizzle {
        SwizzleMode::None => (128, 128),
        SwizzleMode::B32 => (16, 256),
        SwizzleMode::B64 => (16, 512),
        SwizzleMode::B128 => (16, 1024),
    }
}

/// Derives canonical `(leading_dim_bytes, stride_dim_bytes)` for MN-major WGMMA / tcgen05
/// shared-memory descriptors (e.g. row-major `V[K, N]` loaded as TMA swizzle atoms along `N`,
/// per PTX ISA §9.7.14.5.11 Table 132): the leading offset is the step to the next atom along `N` and the stride the step
/// to the next 8 rows of `K`. Without a swizzle they trade places, as in the examples of §9.7.17.5.1.2.1.3.
pub const fn swizzle_mn_major_lbo_sbo(swizzle: SwizzleMode, k_rows: u32) -> (u32, u32) {
    let atom_bytes = match swizzle {
        SwizzleMode::None => return (8 * 16, k_rows.saturating_mul(16)),
        SwizzleMode::B32 => 32,
        SwizzleMode::B64 => 64,
        SwizzleMode::B128 => 128,
    };
    (k_rows.saturating_mul(atom_bytes), 8 * atom_bytes)
}

/// Derives canonical `(leading_dim_bytes, stride_dim_bytes)` for Blackwell `tcgen05` MN-major
/// 128-byte swizzling with 32-byte atomicity (`B128_ATOM32B`, PTX ISA §9.7.18.10.1 Table 67):
/// each atom spans 128 bytes along M/N by 4 lines of K (`SBO = 4 * 128 = 512`, `LBO = k_rows * 128`).
pub const fn swizzle_mn_major_b128_atom32b_lbo_sbo(k_rows: u32) -> (u32, u32) {
    (k_rows.saturating_mul(128), 4 * 128)
}

/// Encodes a 64-bit Hopper `wgmma` shared-memory matrix descriptor (`bit 46 = 0`).
#[inline]
pub const fn encode_smem_matrix_desc(
    start_addr_bytes: u32,
    leading_dim_bytes: u32,
    stride_dim_bytes: u32,
    base_offset: u8,
    swizzle: SwizzleMode,
) -> u64 {
    let start_enc = ((start_addr_bytes >> 4) as u64) & 0x3FFF;
    let lbo_enc = ((leading_dim_bytes >> 4) as u64) & 0x3FFF;
    let sbo_enc = ((stride_dim_bytes >> 4) as u64) & 0x3FFF;
    let base_enc = (base_offset as u64) & 0x7;
    let swiz_enc = swizzle.desc_code() & 0x3;
    start_enc | (lbo_enc << 16) | (sbo_enc << 32) | (base_enc << 49) | (swiz_enc << 62)
}

/// Encodes a 64-bit Blackwell `tcgen05` shared-memory matrix descriptor (`bit 46 = 1`).
#[inline]
pub const fn encode_tcgen05_smem_desc(
    start_addr_bytes: u32,
    leading_dim_bytes: u32,
    stride_dim_bytes: u32,
    base_offset: u8,
    swizzle: SwizzleMode,
) -> u64 {
    encode_smem_matrix_desc(
        start_addr_bytes,
        leading_dim_bytes,
        stride_dim_bytes,
        base_offset,
        swizzle,
    ) | (1u64 << 46)
}

/// Encodes a 64-bit Blackwell `tcgen05` shared-memory matrix descriptor with 128-byte swizzling
/// and 32-byte atomicity (`bits 61..63 = 0b001`, required by PTX ISA §9.7.18.10.1 for MN-major TF32).
#[inline]
pub const fn encode_tcgen05_smem_desc_b128_atom32b(
    start_addr_bytes: u32,
    leading_dim_bytes: u32,
    stride_dim_bytes: u32,
    base_offset: u8,
) -> u64 {
    encode_tcgen05_smem_desc(
        start_addr_bytes,
        leading_dim_bytes,
        stride_dim_bytes,
        base_offset,
        SwizzleMode::None,
    ) | (1u64 << 61)
}

/// Blackwell K96 uses bit 52 to interpret the leading field as
/// the address of its second buffer, in the same sixteen-byte units.
pub const fn encode_tcgen05_smem_desc_abs(
    start_addr_bytes: u32,
    second_buf_bytes: u32,
    stride_dim_bytes: u32,
    swizzle: SwizzleMode,
) -> u64 {
    encode_tcgen05_smem_desc(start_addr_bytes, second_buf_bytes, stride_dim_bytes, 0, swizzle)
        | (1u64 << 52)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swizzle_is_involution_and_matches_nvgpu_formula() {
        for mode in [
            SwizzleMode::None,
            SwizzleMode::B32,
            SwizzleMode::B64,
            SwizzleMode::B128,
        ] {
            let numbers = match mode {
                SwizzleMode::None => 1u32,
                SwizzleMode::B32 => 2,
                SwizzleMode::B64 => 4,
                SwizzleMode::B128 => 8,
            };
            for addr in (0u32..4096).step_by(4) {
                let sw = mode.apply(addr);
                let nv = addr ^ ((addr / 128 % numbers) * 16);
                assert_eq!(sw, nv, "{mode:?} @ {addr}");
                assert_eq!(mode.apply(sw), addr, "involution {mode:?} @ {addr}");
            }
        }
        for s in [Swizzle::B128_ATOM32B, Swizzle::B128_ATOM64B] {
            for addr in (0u32..4096).step_by(16) {
                assert_eq!(s.apply(s.apply(addr)), addr);
            }
        }
        // High-bit u64 swizzle parameters (base >= 32, base + shift >= 32) never overflow shifts.
        let wide = Swizzle::new(2, 32, 4).expect("valid u64-domain swizzle");
        assert_eq!(wide.atom_bytes(), 1u64 << 32);
        assert_eq!(wide.span_bytes(), 1u64 << 34);
        let addr = (3u64 << 36) | (1u64 << 32) | 0x1234;
        assert_eq!(wide.apply_u64(wide.apply_u64(addr)), addr);
        assert_eq!(wide.apply(0x1234), 0x1234);
        let halves = Swizzle::new(32, 0, 32).unwrap();
        assert_eq!(halves.apply_u64(addr), addr ^ (addr >> 32));
        assert_eq!(Swizzle::new(1, 63, 1), None);
        assert_eq!(Swizzle::new(2, 62, 1), None);
    }

    #[test]
    fn smem_matrix_desc_roundtrips_wgmma_and_tcgen05() {
        for mode in [
            SwizzleMode::None,
            SwizzleMode::B32,
            SwizzleMode::B64,
            SwizzleMode::B128,
        ] {
            let d_hopper = encode_smem_matrix_desc(0x2000, 128, 1024, 3, mode);
            assert_eq!((d_hopper >> 46) & 1, 0);
            let dec_h = decode_smem_matrix_desc(d_hopper);
            assert_eq!(
                dec_h,
                SmemMatrixDesc {
                    start: 0x2000,
                    lbo: 128,
                    sbo: 1024,
                    base_offset: 3,
                    swizzle: mode,
                }
            );
            let d_bw = encode_tcgen05_smem_desc(0x2000, 128, 1024, 3, mode);
            assert_eq!((d_bw >> 46) & 1, 1);
            assert_eq!(decode_smem_matrix_desc(d_bw), dec_h);
        }
        let (lbo, sbo) = swizzle_mn_major_b128_atom32b_lbo_sbo(4);
        assert_eq!((lbo, sbo), (512, 512));
        let d_a32 = encode_tcgen05_smem_desc_b128_atom32b(0x1000, lbo, sbo, 0);
        assert_eq!((d_a32 >> 46) & 1, 1);
        assert_eq!((d_a32 >> 61) & 0x7, 0b001);
        assert_eq!((d_a32 & 0x3FFF) << 4, 0x1000);
        assert_eq!(((d_a32 >> 16) & 0x3FFF) << 4, 512);
        assert_eq!(((d_a32 >> 32) & 0x3FFF) << 4, 512);
    }
}
