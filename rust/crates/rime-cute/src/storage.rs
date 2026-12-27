//! Shared-memory storage for tiled kernels. A cursor describes the
//! extent of a live set. Copy it at a lifetime boundary, lay out the
//! next phase at the same base and keep the larger extent.

use crate::LayoutError;

/// Byte offsets and pitches in shared memory are 32-bit. Every tile
/// occupies a whole number of alignment units, including the last one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SmemStorage {
    end: u32,
    alignment: u32,
}

impl SmemStorage {
    /// Start an empty region whose tiles are aligned to `alignment` bytes.
    pub const fn new(alignment: u32) -> Result<Self, LayoutError> {
        if alignment == 0 {
            return Err(LayoutError::ZeroExtent);
        }
        Ok(Self { end: 0, alignment })
    }

    /// The aligned extent, also the offset of the next tile.
    pub const fn bytes(self) -> u32 {
        self.end
    }

    const fn extend_to(&mut self, end: u32) -> Result<u32, LayoutError> {
        let rest = end % self.alignment;
        let padding = if rest == 0 { 0 } else { self.alignment - rest };
        let Some(next) = end.checked_add(padding) else {
            return Err(LayoutError::Overflow);
        };
        let start = self.end;
        self.end = next;
        Ok(start)
    }

    /// Append a dense matrix and return its byte offset. An absent
    /// operand has zero rows or columns and takes no space. A failed
    /// reservation leaves every prior placement intact.
    pub const fn tile(&mut self, rows: u32, columns: u32, element_bytes: u32) -> Result<u32, LayoutError> {
        let Some(elements) = rows.checked_mul(columns) else {
            return Err(LayoutError::Overflow);
        };
        let Some(bytes) = elements.checked_mul(element_bytes) else {
            return Err(LayoutError::Overflow);
        };
        let Some(end) = self.end.checked_add(bytes) else {
            return Err(LayoutError::Overflow);
        };
        self.extend_to(end)
    }

    /// Close two disjoint lifetimes sharing the same base. The next
    /// reservation follows both regions, at this cursor's alignment.
    pub const fn overlay(&mut self, other: Self) -> Result<(), LayoutError> {
        if other.end <= self.end {
            return Ok(());
        }
        match self.extend_to(other.end) {
            Ok(_) => Ok(()),
            Err(error) => Err(error),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retired_tiles_can_be_reused_across_different_alignments() -> Result<(), LayoutError> {
        let mut operands = SmemStorage::new(128)?;
        let mut outputs = SmemStorage::new(16)?;
        operands.tile(3, 64, 2)?;
        outputs.tile(7, 16, 4)?;
        operands.overlay(outputs)?;
        assert_eq!(operands.tile(1, 8, 2)?, 512);
        operands.overlay(outputs)?;
        assert_eq!(operands.bytes(), 640);
        Ok(())
    }

    #[test]
    fn an_unrepresentable_extent_does_not_advance_the_cursor() -> Result<(), LayoutError> {
        let mut storage = SmemStorage::new(16)?;
        storage.tile(1, 4, 4)?;
        for (rows, cols) in [(1 << 16, 1 << 16), (1, 1 << 31), (1, u32::MAX / 2), (1, u32::MAX / 2 - 8)] {
            assert_eq!(storage.tile(rows, cols, 2), Err(LayoutError::Overflow));
        }
        assert_eq!(storage.tile(4, 4, 4)?, 16);
        Ok(())
    }
}
