//! The tiled layout of block scales that Blackwell's tensor cores read (`tcgen05.cp`'s 32x128b scale tiles), owned
//! here once: kernels that write scales (rows' quantizers, a product's quantizing epilogue) and kernels that read them
//! (a block-scaled product) place each by [`place`], printed by [`emit_place`], and a framework lays its own scales out
//! by [`shape`] and the tile's sides ([`ROWS`], [`BLOCKS`], [`LINES`]).
//!
//! A tile holds the scales of 128 rows by 4 blocks of each, 512 bytes: 32 lines of 16 bytes, line `r % 32` holding
//! rows `r % 32 + 32 q` (q = 0..4) at bytes `4 q + b % 4`. Tiles lie row-major, `ceil(blocks / 4)` of them to a band
//! of 128 rows.

use crate::codegen::inst::{EmitPtx, PtxStmt as Line, ScalarOp as Alu, register as reg, immediate as imm};
use rime_schedule::tile_graph::ScaleLayout;

/// Rows a tile holds.
pub const ROWS: u32 = ScaleLayout::ROWS;
/// Blocks of each row a tile holds.
pub const BLOCKS: u32 = ScaleLayout::BLOCKS;
/// Lines a tile's rows fold onto, `ROWS / LINES` rows to a line.
pub const LINES: u32 = ScaleLayout::LINES;
/// Bytes a line holds: a scale byte for each block of each of its rows.
pub const LINE_BYTES: u32 = ScaleLayout::LINE_BYTES;
/// Permutation from `[row_tiles, rows / lines, lines, block_tiles, blocks]` to `[row_tiles, block_tiles, lines, rows / lines, blocks]`.
pub const TILE_PERMUTATION: [u32; 5] = [0, 3, 2, 1, 4];

/// The tiled shape of `rows` rows of `blocks` scales each: tiles down, tiles across, lines, bytes a line.
pub const fn shape(rows: u64, blocks: u64) -> [u64; 4] {
    ScaleLayout::tiled_shape(rows, blocks)
}

/// The byte at which row `row`'s scale of block `block` lies, of rows of `blocks` blocks.
pub const fn place(row: u64, block: u64, blocks: u64) -> u64 {
    let tile = row / ROWS as u64 * blocks.div_ceil(BLOCKS as u64) + block / BLOCKS as u64;
    let line = tile * LINES as u64 + row % LINES as u64;
    line * LINE_BYTES as u64 + row / LINES as u64 % (ROWS / LINES) as u64 * BLOCKS as u64 + block % BLOCKS as u64
}

/// Emits [`place`] of the `u32` registers `row`, `block` and `blocks` into the `u64` register `dst`, through the `u32`
/// registers `t` and `p` and the `u64` register `wide`, none of them the inputs.
pub fn emit_place(
    body: &mut impl EmitPtx,
    dst: &str,
    (row, block, blocks): (&str, &str, &str),
    [t, p]: [&str; 2],
    wide: &str,
) {
    body.emit(Line::scalar(Alu::AddU32, t, [reg(blocks), imm((BLOCKS - 1).into())]));
    body.emit(Line::scalar(Alu::ShrU32, t, [reg(t), imm((BLOCKS.trailing_zeros()).into())]));
    body.emit(Line::scalar(Alu::ShrU32, p, [reg(row), imm((ROWS.trailing_zeros()).into())]));
    body.emit(Line::scalar(Alu::MulLoU32, t, [reg(p), reg(t)]));
    body.emit(Line::scalar(Alu::ShrU32, p, [reg(block), imm((BLOCKS.trailing_zeros()).into())]));
    body.emit(Line::scalar(Alu::AddU32, t, [reg(t), reg(p)]));
    body.emit(Line::scalar(Alu::ShlB32, t, [reg(t), imm((LINES.trailing_zeros()).into())]));
    body.emit(Line::scalar(Alu::AndB32, p, [reg(row), imm((LINES - 1).into())]));
    body.emit(Line::scalar(Alu::AddU32, t, [reg(t), reg(p)]));
    body.emit(Line::scalar(Alu::MulWideU32, wide, [reg(t), imm((LINE_BYTES).into())]));
    body.emit(Line::scalar(Alu::ShrU32, p, [reg(row), imm((LINES.trailing_zeros()).into())]));
    body.emit(Line::scalar(Alu::AndB32, p, [reg(p), imm((ROWS / LINES - 1).into())]));
    body.emit(Line::scalar(Alu::ShlB32, p, [reg(p), imm((BLOCKS.trailing_zeros()).into())]));
    body.emit(Line::scalar(Alu::AndB32, t, [reg(block), imm((BLOCKS - 1).into())]));
    body.emit(Line::scalar(Alu::AddU32, p, [reg(p), reg(t)]));
    body.emit(Line::scalar(Alu::CvtU64U32, dst, [reg(p)]));
    body.emit(Line::scalar(Alu::AddU64, dst, [reg(wide), reg(dst)]));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::machine::launch::{ParamVal, run_ptx_grid};

    /// The scales of rows and blocks past a whole tile's lie each at its own byte of the tiled shape, every byte of
    /// which some scale or padding takes.
    #[test]
    fn every_scale_takes_its_own_byte_of_the_tiles() {
        for (rows, blocks) in [(128u64, 4u64), (300, 7), (1, 1), (257, 12)] {
            let [down, across, lines, bytes] = shape(rows, blocks);
            let total = down * across * lines * bytes;
            let mut taken = vec![false; total as usize];
            for row in 0..down * u64::from(ROWS) {
                for block in 0..across * u64::from(BLOCKS) {
                    let at = place(row, block, blocks) as usize;
                    assert!(at < taken.len() && !taken[at], "{rows}x{blocks}: ({row}, {block}) at {at}");
                    taken[at] = true;
                }
            }
            assert!(taken.iter().all(|t| *t), "{rows}x{blocks}");
        }
    }

    /// What a kernel prints by `emit_place` is `place`: each thread of 260 rows of 7 blocks (two bands of tiles, the
    /// last of a part of its blocks) stores the byte it found for its row and block.
    #[test]
    fn a_printed_place_is_the_place() {
        let (rows, blocks, threads) = (260u32, 7u32, 8u32);
        let mut body = Vec::<String>::new();
        emit_place(&mut body, "%rd2", ("%r1", "%r2", "%r3"), ["%r4", "%r5"], "%rd3");
        let ptx = format!(
            ".visible .entry place(.param .u64 out, .param .u32 blocks)\n{{\n\
             ld.param.u64 %rd1, [out];\nld.param.u32 %r3, [blocks];\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %tid.x;\n\
             {}\nshl.b32 %r6, %r1, {};\nadd.u32 %r6, %r6, %r2;\nmul.wide.u32 %rd4, %r6, 8;\n\
             add.u64 %rd4, %rd1, %rd4;\nst.global.u64 [%rd4], %rd2;\nret;\n}}\n",
            body.join("\n"),
            threads.trailing_zeros(),
        );
        let out = vec![0u8; (rows * threads * 8) as usize];
        let params = [("out", ParamVal::Buf(0)), ("blocks", ParamVal::U32(blocks))];
        let run = run_ptx_grid(&ptx, [rows, 1], threads, 0, &params, vec![out]);
        for row in 0..rows {
            for block in 0..threads {
                let at = ((row * threads + block) * 8) as usize;
                let got = u64::from_le_bytes(run.buffers[0][at..at + 8].try_into().unwrap());
                assert_eq!(got, place(row.into(), block.into(), blocks.into()), "({row}, {block})");
            }
        }
    }
}
