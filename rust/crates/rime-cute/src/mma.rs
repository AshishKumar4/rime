//! CuTe-inspired `MmaAtom`, `TiledMma`, and SMEM/TMEM-derived [`DerivedTile`] covering Ampere/Ada
//! `mma.sync`, Hopper `wgmma`, and Blackwell `tcgen05.mma` (+ TMEM accumulator geometry).

use crate::layout::{Layout, LayoutError};
use crate::subbyte::ElementBits;

/// Logical operand precision carried by an [`MmaAtom`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MmaOperandType {
    Bf16,
    F16,
    Tf32,
    Fp8,
    NvFp4,
    MxFp4,
}

impl MmaOperandType {
    #[inline]
    pub const fn elem_bits(self) -> ElementBits {
        match self {
            Self::Bf16 | Self::F16 => ElementBits::Bits16,
            Self::Tf32 => ElementBits::Bits32,
            Self::Fp8 => ElementBits::Bits8,
            Self::NvFp4 | Self::MxFp4 => ElementBits::Bits4,
        }
    }

    #[inline]
    pub const fn is_block_scaled_fp4(self) -> bool {
        matches!(self, Self::NvFp4 | Self::MxFp4)
    }
}

/// Concrete hardware MMA instruction shape and execution protocol.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MmaAtomKind {
    /// Warp-synchronous `mma.sync.aligned.m{m}n{n}k{k}` (32 threads).
    MmaSync,
    /// Hopper warpgroup-asynchronous `wgmma.mma_async.sync.aligned.m64n{n}k{k}` (128 threads).
    Wgmma,
    /// Blackwell `tcgen05.mma.cta_group::{cta_group}.kind::{...}` (1 or 2 CTAs sharing TMEM).
    Tcgen05 { cta_group: u8, block_scaled: bool },
}

/// Single hardware MMA instruction atom `(M, N, K)` and its architectural resource footprint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MmaAtom {
    pub kind: MmaAtomKind,
    pub operand_type: MmaOperandType,
    pub m: u32,
    pub n: u32,
    pub k: u32,
}

impl MmaAtom {
    /// A warp consumes 256 input bits along K per row of the
    /// m16n8 family, from k8 TF32 to k64 packed FP4.
    pub const fn mma_sync(operand_type: MmaOperandType) -> Self {
        Self {
            kind: MmaAtomKind::MmaSync,
            operand_type,
            m: 16,
            n: 8,
            k: 256 / operand_type.elem_bits().bits(),
        }
    }

    /// Hopper `wgmma.mma_async.sync.aligned.m64n{n}k{k}` (`n in {8,16,...,256}`, `k=16` for 16b, `32` for 8b).
    pub const fn wgmma(operand_type: MmaOperandType, n: u32, k: u32) -> Self {
        Self {
            kind: MmaAtomKind::Wgmma,
            operand_type,
            m: 64,
            n,
            k,
        }
    }

    /// Blackwell `tcgen05.mma.cta_group::{cta_group}` (`m` in `{64,128}` for 1-CTA, `{128,256}` for 2-CTA).
    pub const fn tcgen05(
        operand_type: MmaOperandType,
        cta_group: u8,
        m: u32,
        n: u32,
        k: u32,
        block_scaled: bool,
    ) -> Self {
        Self {
            kind: MmaAtomKind::Tcgen05 {
                cta_group,
                block_scaled,
            },
            operand_type,
            m,
            n,
            k,
        }
    }

    /// Threads participating in one MMA atom (`32` for `mma.sync`, `128` for `wgmma`, `1` elected
    /// issue thread backed by a 128-thread TMEM datapath for `tcgen05`).
    #[inline]
    pub const fn threads(self) -> u32 {
        match self.kind {
            MmaAtomKind::MmaSync => 32,
            MmaAtomKind::Wgmma => 128,
            MmaAtomKind::Tcgen05 { .. } => 128,
        }
    }

    /// Number of CTAs cooperating in one atom issue (`2` for `tcgen05.cta_group::2`, else `1`).
    #[inline]
    pub const fn cta_group(self) -> u32 {
        match self.kind {
            MmaAtomKind::Tcgen05 { cta_group, .. } => cta_group as u32,
            _ => 1,
        }
    }

    /// Per-CTA footprint of one D tile. A two-CTA M128
    /// instruction places the second N half in lanes 64..128.
    pub const fn tmem_accum_columns(self) -> u32 {
        match self.kind {
            MmaAtomKind::Tcgen05 { cta_group: 2, .. } if self.m == 128 => self.n / 2,
            MmaAtomKind::Tcgen05 { .. } => self.n,
            MmaAtomKind::MmaSync | MmaAtomKind::Wgmma => 0,
        }
    }
}

/// CuTe `TiledMma`: tiles an [`MmaAtom`] across `(atom_m, atom_n, atom_k)` warps/warpgroups and
/// `(val_m, val_n, val_k)` register/instruction repetitions to derive tile geometry and resources.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TiledMma {
    pub atom: MmaAtom,
    /// Atom replication across warps/warpgroups `(m_atoms, n_atoms, k_atoms)`.
    pub atom_grid: [u32; 3],
    /// Value/instruction repetition per warp/warpgroup `(m_reps, n_reps, k_reps)`.
    pub val_reps: [u32; 3],
}

impl TiledMma {
    pub const fn new(atom: MmaAtom, atom_grid: [u32; 3], val_reps: [u32; 3]) -> Option<Self> {
        if atom.m == 0
            || atom.n == 0
            || atom.k == 0
            || atom_grid[0] == 0
            || atom_grid[1] == 0
            || atom_grid[2] == 0
            || val_reps[0] == 0
            || val_reps[1] == 0
            || val_reps[2] == 0
        {
            return None;
        }
        Some(Self {
            atom,
            atom_grid,
            val_reps,
        })
    }

    /// Total CTA tile dimensions `(tile_m, tile_n, tile_k)`.
    pub const fn tile_mnk(self) -> Option<[u32; 3]> {
        let Some(tm) = self.atom.m.checked_mul(self.atom_grid[0]) else {
            return None;
        };
        let Some(tm) = tm.checked_mul(self.val_reps[0]) else {
            return None;
        };
        let Some(tn) = self.atom.n.checked_mul(self.atom_grid[1]) else {
            return None;
        };
        let Some(tn) = tn.checked_mul(self.val_reps[1]) else {
            return None;
        };
        let Some(tk) = self.atom.k.checked_mul(self.atom_grid[2]) else {
            return None;
        };
        let Some(tk) = tk.checked_mul(self.val_reps[2]) else {
            return None;
        };
        Some([tm, tn, tk])
    }

    /// Total consumer threads executing this `TiledMma`.
    pub const fn consumer_threads(self) -> Option<u32> {
        let Some(g) = self.atom_grid[0].checked_mul(self.atom_grid[1]) else {
            return None;
        };
        let Some(g) = g.checked_mul(self.atom_grid[2]) else {
            return None;
        };
        g.checked_mul(self.atom.threads())
    }

    /// Per-CTA TMEM columns for simultaneous FP32 accumulators.
    /// M64 destinations can pair at lane bases 0 and 16. All other
    /// destinations occupy the full lane set. Parallel K groups
    /// hold distinct partial sums, serial K steps update the same D.
    pub const fn tmem_columns(self, accum_buffers: u32) -> Option<u32> {
        let columns = self.atom.tmem_accum_columns();
        if columns == 0 {
            return Some(0);
        }
        let Some(rows) = self.atom_grid[0].checked_mul(self.val_reps[0]) else {
            return None;
        };
        let bands = if self.atom.m == 64 { rows.div_ceil(2) } else { rows };
        let Some(columns) = columns.checked_mul(bands) else {
            return None;
        };
        let Some(columns) = columns.checked_mul(self.atom_grid[1]) else {
            return None;
        };
        let Some(columns) = columns.checked_mul(self.val_reps[1]) else {
            return None;
        };
        let Some(columns) = columns.checked_mul(self.atom_grid[2]) else {
            return None;
        };
        columns.checked_mul(accum_buffers)
    }

    /// Canonical row-major `(tile_m, tile_n)` accumulator output [`Layout`].
    pub fn accum_layout(self) -> Result<Layout, LayoutError> {
        let [tm, tn, _] = self.tile_mnk().ok_or(LayoutError::Overflow)?;
        Layout::row_major(&[u64::from(tm), u64::from(tn)])
    }
}

/// Derived-limit tile geometry fitting target SMEM & pipeline depth budgets
/// (single source of truth replacing `rime-schedule::plan::DerivedTile`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DerivedTile {
    pub tile_m: u32,
    pub tile_n: u32,
    pub tile_k: u32,
    pub stages: u32,
    pub smem_bytes: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiled_mma_derives_hopper_wgmma_and_blackwell_tcgen05_geometry() {
        // Hopper 2-warpgroup persistent 128x256x64 BF16 GEMM: 2 M-warpgroups × m64n256k16 × 4 K-steps.
        let hopper = TiledMma::new(
            MmaAtom::wgmma(MmaOperandType::Bf16, 256, 16),
            [2, 1, 1],
            [1, 1, 4],
        )
        .unwrap();
        assert_eq!(hopper.tile_mnk(), Some([128, 256, 64]));
        assert_eq!(hopper.consumer_threads(), Some(256));
        assert_eq!(hopper.tmem_columns(2), Some(0));

        // Blackwell 2-CTA 256x256x64 BF16 tcgen05 GEMM (double-buffered TMEM accumulators -> 512 cols).
        let blackwell = TiledMma::new(
            MmaAtom::tcgen05(MmaOperandType::Bf16, 2, 256, 256, 16, false),
            [1, 1, 1],
            [1, 1, 4],
        )
        .unwrap();
        assert_eq!(blackwell.tile_mnk(), Some([256, 256, 64]));
        assert_eq!(blackwell.atom.cta_group(), 2);
        assert_eq!(blackwell.tmem_columns(2), Some(512));
        assert_eq!(blackwell.accum_layout().unwrap().size().unwrap(), 256 * 256);

        // Four FP32 panels: two row replicas, each with two partial
        // sums. Repeating the instruction eight times does not add D.
        for (m, group, bands) in [(128, 1, 2), (64, 1, 1), (128, 2, 1), (256, 2, 2)] {
            let atom = MmaAtom::tcgen05(MmaOperandType::Bf16, group, m, 64, 16, false);
            let tile = TiledMma::new(atom, [1, 1, 2], [2, 1, 8]).unwrap();
            assert_eq!(tile.tmem_columns(1), Some(2 * bands * 64));
        }
    }
}
