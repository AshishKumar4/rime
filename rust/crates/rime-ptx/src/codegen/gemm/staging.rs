//! Operands TMA cannot load (`#![forbid(unsafe_code)]`).
//!
//! TMA needs rows that start a multiple of 16 bytes apart. Tensor cores do not: they multiply what lies in shared
//! memory. So an operand with other rows is staged in two steps, and lies in the end where TMA would have put it:
//!
//! 1. [`StagedRows::emit_fetch`], in the warp that also issues TMA loads. Every row lies within whole 16-byte pieces
//!    of global memory. `cp.async` copies those to a raw slot beside the stage, zeros where the row or the
//!    operand ends, and a note says at which byte of its first piece each row starts. Where the operand itself starts
//!    within a piece, that piece is loaded byte by byte, as others may write what lies before.
//! 2. [`StagedRows::emit_settle`] or [`StagedRows::emit_transpose`], in two warps that would be idle, once the raw
//!    slot is there: moves each row to its place.
//!
//! No thread waits for global memory, and as many raw slots as there are stages are on their way. A slot is free again
//! once its rows have moved on, which is before the tensor cores have read them.
//! What multiplies the stage does not see a difference, so it is the same code for either way of loading.

use crate::codegen::inst::{PtxStmt as Line, PtxInst as Typed, ScalarOp as Alu, self as ins, register as vreg_op, immediate as imm, EmitPtx as _};
use crate::codegen::ir::PtxType as PtxTy;
use crate::codegen::cute::{self, CopyAtom};
use crate::codegen::gemm::epilogue::{TileRowSource, emit_resolve_tile_row};
use crate::codegen::gemm::hooked::{Element, Hooked, Hooks, Packing, Plane, Read, Role, Stored, element_type};
use crate::codegen::hooks::emit::{Run, defect, emit_load, emit_load_in, emit_load_s8_in};
use crate::codegen::hooks::{Binary, Coordinate, Node, Program, Value};
use crate::codegen::gemm::plan::{GemmLaunchPlan, RawOperand, raw_operand_bytes};
use crate::codegen::gemm::ring::RawSlots;
use crate::codegen::ir::{MmaDType, PtxRegDecl, PtxType, SwizzleMode, swizzle_lbo_sbo};
use crate::codegen::legalize::ProductPath;
use crate::codegen::tma::{emit_tma_swizzle, tma_atom_bytes};

/// Lanes of the warp that fetches rows.
pub(crate) const FETCH_LANES: u32 = 32;
/// Default threads that move rows to their place (Blackwell warps 6..7).
pub(crate) const SETTLE_THREADS: u32 = 64;
/// Hopper producer warpgroup settling threads (warps 1..3 beside warp 0 fetch).
pub(crate) const HOPPER_SETTLE_THREADS: u32 = 96;

/// Settling thread count for `family`: Hopper uses warps 1..3 (`96`), Blackwell uses warps 6..7 (`64`).
pub(crate) const fn settle_threads_for(family: ProductPath) -> u32 {
    match family {
        ProductPath::Wgmma => HOPPER_SETTLE_THREADS,
        _ => SETTLE_THREADS,
    }
}
/// Arrivals that say a raw slot's rows have come: one for each lane's copies, and one for its notes, which
/// `cp.async.mbarrier.arrive` does not order (PTX ISA 8.9.1.1).
const FETCH_ARRIVALS: u32 = 2 * FETCH_LANES;

/// Bytes a raw slot keeps for a row of `row_bytes`, which may start anywhere in its first piece.
const fn raw_row_bytes(row_bytes: u32) -> u32 {
    row_bytes.next_multiple_of(16) + 16
}

/// Bytes of a stage's rows that lie together: the width of TMA's box, and 16 where there is no swizzle.
pub(crate) const fn stage_atom_bytes(dtype: MmaDType, swizzle: SwizzleMode, inner: u32) -> u32 {
    match swizzle {
        SwizzleMode::None => 16,
        _ => tma_atom_bytes(dtype, swizzle, inner),
    }
}

/// The descriptor's leading and stride distances for a stage of `rows` rows. Without a swizzle the next 16 bytes
/// of a row are a whole column of rows away.
pub(crate) const fn stage_lbo_sbo(swizzle: SwizzleMode, rows: u32) -> (u32, u32) {
    match swizzle {
        SwizzleMode::None => (16 * rows, 128),
        _ => swizzle_lbo_sbo(swizzle),
    }
}

/// Rows of one operand in global memory, given by registers.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GlobalRows<'a> {
    /// 64-bit address of row 0.
    pub(crate) base: &'a str,
    /// Bytes from one row to the next.
    pub(crate) stride: &'a str,
    /// The byte of each row where the tile starts.
    pub(crate) first: &'a str,
    /// Which row each row of the tile is.
    pub(crate) rows: TileRowSource<'a>,
}

/// The rows of one operand as they lie in global memory, and where they go in a stage.
#[derive(Debug, Clone, Copy)]
pub(crate) struct StagedRows<'a> {
    pub(crate) from: GlobalRows<'a>,
    pub(crate) rows: u32,
    /// Bytes of a row as it lies in global memory, which its raw slot keeps.
    pub(crate) row_bytes: u32,
    /// Bytes of a row as it lies in the stage, of the product's type.
    pub(crate) placed_bytes: u32,
    /// Offset of the operand in the stage.
    pub(crate) at: u32,
    /// Offset of its raw slot in the stage.
    pub(crate) raw: u32,
    /// Keeps the labels of a kernel's operands apart.
    pub(crate) tag: &'a str,
    /// Its element program, where threads read it through one, and along which coordinate its rows go.
    pub(crate) read: Option<StagedRead<'a>>,
    pub(crate) along: Along,
}

/// An operand staged through its element program (`gemm::hooked::Read`): the type its rows lie as, the
/// program, the register with the rows its sides span (A's, or W's N), its group's where grouped, and along
/// which of the operand's coordinates a staged row's elements go.
#[derive(Debug, Clone, Copy)]
pub(crate) struct StagedRead<'a> {
    pub(crate) stored: Stored,
    pub(crate) hooked: Hooked<'a>,
    pub(crate) rows: &'a str,
    pub(crate) group: Option<&'a str>,
    /// Whether the program computes as the request's `accurate` asks (`hooks::emit::Site::accurate`).
    pub(crate) accurate: bool,
    /// When `true` on `TileRowSource::Gathered`, side operands span routed slots `[0, M_out)` and
    /// index by routed slot `base_row + tile_row` rather than source row `gather[slot]`.
    pub(crate) routed_rows: bool,
}

impl<'a> StagedRead<'a> {
    pub(crate) const fn with_routed_rows(mut self, routed_rows: bool) -> Self {
        self.routed_rows = routed_rows;
        self
    }
}

/// Along which coordinate a staged row's elements go: K, the row being one of the operand's own; or a B's N
/// (its `up` half's where gated), the row being one of K.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Along {
    K,
    N { up: bool },
}

/// The registers a stage's elements take their place in the operand from: the step (of `tile_k` along K),
/// the tile's first column of B, and how far on a gated B's other half is.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Coords<'a> {
    pub(crate) step: &'a str,
    pub(crate) b_col: &'a str,
    pub(crate) half: &'a str,
}

/// How rows lie in a stage.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Place {
    pub(crate) rows: u32,
    pub(crate) atom_bytes: u32,
    pub(crate) swizzle: SwizzleMode,
}

/// The registers staging uses, for a kernel to add to its own.
fn with_staging_registers(mut kernels: Vec<PtxRegDecl>) -> Vec<PtxRegDecl> {
    kernels.extend([
        PtxRegDecl::named(PtxType::Pred, &["%p_sg_end", "%p_sg_in", "%p_sg_ok", "%p_sg_nan"]),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_sg_row", "%r_sg_src", "%r_sg_tmp", "%r_sg_left", "%r_sg_start", "%r_sg_slot", "%r_sg_n",
                "%r_sg_bits", "%r_sg_place", "%r_sg_col", "%r_sg_kstride", "%r_sg_mstride", "%r_sg_nstride",
                "%r_sg_kfirst", "%r_sg_mfirst", "%r_sg_krow", "%r_sg_nfirst", "%r_sg_nfirst_u", "%r_sg_tid",
                "%r_sg_par", "%r_sg_bar", "%r_raw_bars", "%r_moved_bars",
            ],
        ),
        // The rows a lane fetches of a tile, 256 at most.
        PtxRegDecl::bank(PtxType::U32, "%r_sg_no", 256 / FETCH_LANES),
        PtxRegDecl::bank(PtxType::B32, "%r_sg_w", 5),
        PtxRegDecl::bank(PtxType::B32, "%r_sg_o", 4),
        // A fetched row's address, its offset, and its buffer's row 0 (`StagedRows::row_base`).
        PtxRegDecl::named(PtxType::U64, &["%rd_sg_at", "%rd_sg_off", "%rd_sg_row"]),
        // The operands of a kernel that runs one tile: a product's two, or one A and three B.
        PtxRegDecl::bank(PtxType::U64, "%rd_sg_base", 4),
    ]);
    kernels
}

/// The registers staging through element programs uses beside staging's own: a row's place in the operand
/// and whether it holds one, an element's coordinate along its row and whether it lies within the operand,
/// the strides and first bytes of the operand being fetched, the raw words a placed column is made from, the
/// elements of one column widened to FP32, and halves for the conversions.
fn with_read_registers(mut kernels: Vec<PtxRegDecl>, words: u32) -> Vec<PtxRegDecl> {
    kernels.extend([
        PtxRegDecl::named(PtxType::Pred, &["%p_sg_rin", "%p_sg_kin"]),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_sg_rrow", "%r_sg_k0", "%r_sg_kc", "%r_sg_klast", "%r_sg_rlast", "%r_sg_rstride",
                "%r_sg_rfirst", "%r_sg_p", "%r_sg_pcol",
            ],
        ),
        PtxRegDecl::bank(PtxType::B32, "%r_sg_rw", words + 1),
        PtxRegDecl::bank(PtxType::B32, "%r_sg_ro", words),
        PtxRegDecl::bank(PtxType::F32, "%f_sg_e", 16),
        // A packed operand's codes, a stream each (`hooked::Packing`), and where each lies in its row's words.
        PtxRegDecl::bank(PtxType::U32, "%r_sg_code", 2),
        PtxRegDecl::named(PtxType::U32, &["%r_sg_g0", "%r_sg_kw", "%r_sg_gw", "%r_sg_in", "%r_sg_wi", "%r_sg_sh"]),
        // One packed input word per plane of a lane-wise fragment.
        PtxRegDecl::bank(PtxType::B32, "%r_sg_pw", 2),
        PtxRegDecl::named(PtxType::B32, &["%r_sg_pa", "%r_sg_pb", "%r_sg_ps", "%r_sg_pk", "%r_sg_pz"]),
        PtxRegDecl::named(PtxType::B8, &["%b8_sg0", "%b8_sg1", "%b8_sg2", "%b8_sg3"]),
        PtxRegDecl::bank(PtxType::B16, "%rs_sg_h", 2),
        PtxRegDecl::named(PtxType::B32, &["%b_sg_pair"]),
        // A fragment's lane (`g`, and `t` times its elements a register), and each of its rows' place in the copy,
        // in the operand, and whether the operand has it (`emit_read_fragment`).
        PtxRegDecl::named(PtxType::U32, &["%r_fr_g", "%r_fr_t", "%r_fr_first"]),
        // Each stream's bit of the thread's first code past its quad's (`emit_read_fragment`).
        PtxRegDecl::bank(PtxType::U32, "%r_fr_tsh", 2),
        PtxRegDecl::bank(PtxType::U32, "%r_fr_raw", 2),
        PtxRegDecl::bank(PtxType::U32, "%r_fr_row", 2),
        PtxRegDecl::bank(PtxType::U32, "%r_fr_in", 2),
    ]);
    kernels
}

/// Bytes of one element of `dtype`, which an operand read through a program is of (`hooked::Read::fits`).
fn element_bytes(dtype: MmaDType) -> u32 {
    dtype.checked_tile_bytes(1).unwrap_or(1)
}

/// Unpacked element type staged for a prologue hook (`Stored::Elements` or `Stored::SignedI8`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StoredElem {
    Mma(MmaDType),
    SignedI8,
}

impl StoredElem {
    fn bytes(self) -> u32 {
        match self {
            Self::Mma(dt) => element_bytes(dt),
            Self::SignedI8 => 1,
        }
    }
}

/// Raw words of `stored` elements one placed column of 16 bytes of `placed` ones is made from: none of a packed
/// operand's, whose codes are read where each lies.
fn read_words(stored: Stored, placed: MmaDType) -> u32 {
    match stored {
        Stored::Elements(stored) => 16 / element_bytes(placed) * element_bytes(stored) / 4,
        Stored::SignedI8 => 16 / element_bytes(placed) / 4,
        Stored::Packed(_) => 0,
    }
}

/// The address `offset` bytes from that in `register`.
pub(crate) fn at(register: &str, offset: u32) -> String {
    if offset == 0 { format!("[{register}]") } else { format!("[{register} + {offset}]") }
}

impl StagedRows<'_> {
    fn emit_atom_base(&self, body: &mut impl ins::EmitPtx, stage: &str, place: Place, atom: u32) {
        body.emit(Line::scalar(Alu::MadLoU32, "%r_sg_place", [
            vreg_op("%r_sg_row"), imm(place.atom_bytes.into()), vreg_op(stage),
        ]));
        let offset = self.at + atom * place.rows * place.atom_bytes;
        if offset > 0 {
            body.emit(Line::scalar(Alu::AddU32, "%r_sg_place", [vreg_op("%r_sg_place"), imm(offset.into())]));
        }
        emit_tma_swizzle(body, "%r_sg_place", "%r_sg_tmp", place.swizzle);
    }

    /// The 64-bit register holding the address of row 0 of the buffer a fetched row lies in (`emit_which_row`
    /// sets it): the operand's, or a gated pair's values' own buffer where the row is a value's there
    /// (`TileRowSource::SwigluHalves::up`).
    fn row_base(&self) -> &str {
        match self.from.rows {
            TileRowSource::SwigluHalves { up: Some(_), .. } => "%rd_sg_row",
            _ => self.from.base,
        }
    }

    /// Offset in the stage of the notes: for each row, the byte of its first piece where it starts.
    const fn notes(&self) -> u32 {
        self.raw + self.rows * raw_row_bytes(self.row_bytes)
    }

    /// Starts loading the numbers of the rows a gathered operand is of, all before the first is needed.
    fn emit_row_numbers(&self, body: &mut Vec<String>, lane: &str) {
        let TileRowSource::Gathered { base_row, row_lim, gather_ptr, .. } = self.from.rows else { return };
        for i in 0..self.rows.div_ceil(FETCH_LANES) {
            body.emit(Line::scalar(Alu::AddU32, "%r_sg_tmp", [vreg_op(base_row), vreg_op(lane)]));
            if i > 0 {
                body.emit(Line::scalar(Alu::AddU32, "%r_sg_tmp", [vreg_op("%r_sg_tmp"), imm((i * FETCH_LANES) as u64)]));
            }
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_sg_in", [vreg_op("%r_sg_tmp"), vreg_op(row_lim)]));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_sg_off", [vreg_op("%r_sg_tmp"), imm(4)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_sg_at", [vreg_op(gather_ptr), vreg_op("%rd_sg_off")]));
            body.emit(Line::scalar(Alu::MovU32, &format!("%r_sg_no{i}"), [ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF))]));
            body.emit(Line::guarded("%p_sg_in", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec![format!("%r_sg_no{i}").into()], addr: ins::Addr::from("%rd_sg_at") }));
        }
    }

    /// Puts the operand's row that row `%r_sg_row` of the tile is, the lane's `i`th, in `%r_sg_src`, and whether
    /// there is one in `%p_sg_in`.
    fn emit_which_row(&self, body: &mut Vec<String>, i: u32) {
        match self.from.rows {
            TileRowSource::Direct { base_row, row_lim } => {
                body.emit(Line::scalar(Alu::AddU32, "%r_sg_src", [vreg_op(base_row), vreg_op("%r_sg_row")]));
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_sg_in", [vreg_op("%r_sg_src"), vreg_op(row_lim)]));
            }
            TileRowSource::Gathered { m_src, .. } => {
                // No row, and a negative number, are above every count.
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_sg_in", [vreg_op(&format!("%r_sg_no{i}")), vreg_op(m_src)]));
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_sg_ok", [vreg_op(&format!("%r_sg_no{i}")), ins::Operand::Imm(ins::Imm::Hex(0x80000000))]));
                body.emit(Line::scalar(Alu::AndPred, "%p_sg_in", [vreg_op("%p_sg_in"), vreg_op("%p_sg_ok")]));
                body.emit(Line::scalar(Alu::MovU32, "%r_sg_src", [vreg_op(&format!("%r_sg_no{i}"))]));
            }
            TileRowSource::GatheredCached { smem_base, smem_off } => {
                body.emit(Line::scalar(Alu::ShlB32, "%r_sg_tmp", [vreg_op("%r_sg_row"), imm(2)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_sg_tmp", [vreg_op("%r_sg_tmp"), vreg_op(smem_base)]));
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_sg_src".into()], addr: ins::Addr { base: vreg_op("%r_sg_tmp"), offset: smem_off as i64 } }));
                body.emit(Line::scalar(Alu::SetpNeU32, "%p_sg_in", [vreg_op("%r_sg_src"), ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF))]));
            }
            TileRowSource::SwigluHalves { base_out_col, ldo, up, warp_n } => {
                // Each `warp_n` rows are `warp_n / 2` gates, then the values they multiply: `ldo` rows on, or
                // the gates' own rows of the values' buffer (`up`), which the row is read from (`row_base`).
                let half = warp_n / 2;
                body.emit(Line::scalar(Alu::DivU32, "%r_sg_tmp", [vreg_op("%r_sg_row"), imm(warp_n as u64)]));
                body.emit(Line::scalar(Alu::RemU32, "%r_sg_src", [vreg_op("%r_sg_row"), imm(warp_n as u64)]));
                body.emit(Line::scalar(Alu::SetpGeU32, "%p_sg_ok", [vreg_op("%r_sg_src"), imm(half as u64)]));
                body.emit(Line::scalar(Alu::SubU32, "%r_sg_left", [vreg_op("%r_sg_src"), imm(half as u64)]));
                body.emit(Line::scalar(Alu::SelpU32, "%r_sg_src", [vreg_op("%r_sg_left"), vreg_op("%r_sg_src"), vreg_op("%p_sg_ok")]));
                body.emit(Line::scalar(Alu::MadLoU32, "%r_sg_src", [vreg_op("%r_sg_tmp"), imm(half as u64), vreg_op("%r_sg_src")]));
                body.emit(Line::scalar(Alu::AddU32, "%r_sg_src", [vreg_op("%r_sg_src"), vreg_op(&base_out_col)]));
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_sg_in", [vreg_op("%r_sg_src"), vreg_op(&ldo)]));
                match up {
                    Some(up) => body.push(format!("selp.b64 %rd_sg_row, {up}, {}, %p_sg_ok;", self.from.base)),
                    None => {
                        body.emit(Line::scalar(Alu::AddU32, "%r_sg_left", [vreg_op("%r_sg_src"), vreg_op(&ldo)]));
                        body.emit(Line::scalar(Alu::SelpU32, "%r_sg_src", [vreg_op("%r_sg_left"), vreg_op("%r_sg_src"), vreg_op("%p_sg_ok")]));
                    }
                }
            }
        }
        body.emit(Line::scalar(Alu::SelpU32, "%r_sg_src", [vreg_op("%r_sg_src"), imm(0), vreg_op("%p_sg_in")]));
    }

    /// Computes aligned global pointer `%rd_sg_at`, lead offset `%r_sg_start`, valid byte count
    /// `%r_sg_left`, and raw stage slot address `%r_sg_slot` for `%r_sg_src` / `%r_sg_row`.
    fn emit_aligned_row_window(&self, body: &mut Vec<String>, stride: &str, stage: &str, raw_stride: u32) {
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_sg_ok", [vreg_op(self.from.first), vreg_op(stride)]));
        body.emit(Line::scalar(Alu::AndPred, "%p_sg_in", [vreg_op("%p_sg_in"), vreg_op("%p_sg_ok")]));
        body.emit(Line::scalar(Alu::SubU32, "%r_sg_left", [vreg_op(stride), vreg_op(self.from.first)]));
        body.emit(Line::scalar(Alu::MinU32, "%r_sg_left", [vreg_op("%r_sg_left"), imm(self.row_bytes as u64)]));
        body.emit(Line::scalar(Alu::MulWideU32, "%rd_sg_off", [vreg_op("%r_sg_src"), vreg_op(stride)]));
        body.push(format!("add.u64 %rd_sg_at, {}, %rd_sg_off;", self.row_base()));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_sg_off", [vreg_op(self.from.first)]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_sg_at", [vreg_op("%rd_sg_at"), vreg_op("%rd_sg_off")]));
        body.emit(Line::scalar(Alu::CvtU32U64, "%r_sg_start", [vreg_op("%rd_sg_at")]));
        body.emit(Line::scalar(Alu::AndB32, "%r_sg_start", [vreg_op("%r_sg_start"), imm(15)]));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_sg_off", [vreg_op("%r_sg_start")]));
        body.emit(Line::scalar(Alu::SubU64, "%rd_sg_at", [vreg_op("%rd_sg_at"), vreg_op("%rd_sg_off")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_sg_left", [vreg_op("%r_sg_left"), vreg_op("%r_sg_start")]));
        body.emit(Line::scalar(Alu::SelpU32, "%r_sg_left", [vreg_op("%r_sg_left"), imm(0), vreg_op("%p_sg_in")]));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_sg_slot", [vreg_op("%r_sg_row"), imm(raw_stride as u64), vreg_op(stage)]));
    }

    /// Starts copying the rows to the raw slot of the stage at `stage`, `lane` of the fetching warp each its share.
    pub(crate) fn emit_fetch(&self, body: &mut Vec<String>, stage: &str, lane: &str) {
        let (tag, stride) = (self.tag, self.from.stride);
        // Unified coalesced path for `Along::K` direct rows (both 16B-aligned and unaligned):
        // `lanes_per_row` consecutive lanes copy contiguous 16B chunks across the same row (4x fewer
        // L2/HBM cache lines than 32-way strided rows) and cover the full `raw_row_bytes` incl. tail.
        if self.along == Along::K
            && self.row_bytes >= 32
            && let TileRowSource::Direct { base_row, row_lim } = self.from.rows
        {
            let raw_stride = raw_row_bytes(self.row_bytes);
            let total_chunks = raw_stride / 16;
            let lanes_per_row = if total_chunks >= 4 { 4u32 } else { 2u32 };
            let rows_per_step = FETCH_LANES / lanes_per_row;
            let lpr_shift = lanes_per_row.trailing_zeros();
            let c_steps = total_chunks.div_ceil(lanes_per_row);
            body.emit(Line::scalar(Alu::AndB32, "%r_sg_col", [vreg_op(lane), imm((lanes_per_row - 1) as u64)]));
            body.emit(Line::scalar(Alu::ShrU32, "%r_sg_row", [vreg_op(lane), imm(lpr_shift as u64)]));
            for r_step in 0..self.rows.div_ceil(rows_per_step) {
                if r_step > 0 {
                    body.emit(Line::scalar(Alu::AddU32, "%r_sg_row", [vreg_op("%r_sg_row"), imm(rows_per_step as u64)]));
                }
                if (r_step + 1) * rows_per_step > self.rows {
                    body.emit(Line::scalar(Alu::SetpGeU32, "%p_sg_end", [vreg_op("%r_sg_row"), imm(self.rows as u64)]));
                    body.emit(Line::guarded("%p_sg_end", false, Typed::Bra { target: format!("L_FETCHED_{tag}") }));
                }
                body.emit(Line::scalar(Alu::AddU32, "%r_sg_src", [vreg_op(base_row), vreg_op("%r_sg_row")]));
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_sg_in", [vreg_op("%r_sg_src"), vreg_op(row_lim)]));
                body.emit(Line::scalar(Alu::SelpU32, "%r_sg_src", [vreg_op("%r_sg_src"), imm(0), vreg_op("%p_sg_in")]));
                self.emit_aligned_row_window(body, stride, stage, raw_stride);
                for c_step in 0..c_steps {
                    let c_base = c_step * lanes_per_row;
                    let may_oob = c_base + lanes_per_row > total_chunks;
                    if c_step == 0 {
                        body.emit(Line::scalar(Alu::ShlB32, "%r_sg_tmp", [vreg_op("%r_sg_col"), imm(4)]));
                    } else {
                        body.emit(Line::scalar(Alu::AddU32, "%r_sg_tmp", [vreg_op("%r_sg_col"), imm(c_base as u64)]));
                        if may_oob {
                            body.emit(Line::scalar(Alu::SetpGeU32, "%p_sg_ok", [vreg_op("%r_sg_tmp"), imm(total_chunks as u64)]));
                            body.emit(Line::guarded("%p_sg_ok", false, Typed::Bra { target: format!("L_FC_{tag}_{r_step}_{c_step}") }));
                        }
                        body.emit(Line::scalar(Alu::ShlB32, "%r_sg_tmp", [vreg_op("%r_sg_tmp"), imm(4)]));
                    }
                    body.emit(Line::scalar(Alu::MaxU32, "%r_sg_n", [vreg_op("%r_sg_left"), vreg_op("%r_sg_tmp")]));
                    body.emit(Line::scalar(Alu::SubU32, "%r_sg_n", [vreg_op("%r_sg_n"), vreg_op("%r_sg_tmp")]));
                    body.emit(Line::scalar(Alu::MinU32, "%r_sg_n", [vreg_op("%r_sg_n"), imm(16)]));
                    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_sg_off", [vreg_op("%r_sg_tmp")]));
                    body.emit(Line::scalar(Alu::AddU64, "%rd_sg_off", [vreg_op("%rd_sg_at"), vreg_op("%rd_sg_off")]));
                    body.emit(Line::scalar(Alu::AddU32, "%r_sg_place", [vreg_op("%r_sg_slot"), vreg_op("%r_sg_tmp")]));
                    let copy = format!(
                        "cp.async.cg.shared.global {}, [%rd_sg_off], 16, %r_sg_n;",
                        at("%r_sg_place", self.raw)
                    );
                    if c_step == 0 {
                        // Only lane 0 (`chunk == 0`) can underflow `row_base` when the allocation is unaligned.
                        body.push(format!("setp.lt.u64 %p_sg_ok, %rd_sg_off, {};", self.row_base()));
                        body.push(format!("@!%p_sg_ok {copy}"));
                        body.emit(Line::guarded("%p_sg_ok", true, Typed::Bra { target: format!("L_PIECE_{tag}_{r_step}") }));
                        for word in 0..4 {
                            body.push(format!("st.shared.u32 {}, 0;", at("%r_sg_slot", self.raw + 4 * word)));
                        }
                        body.emit(Line::scalar(Alu::MovU32, "%r_sg_tmp", [vreg_op("%r_sg_start")]));
                        body.emit(Line::Label(format!("L_BYTE_{tag}_{r_step}")));
                        body.emit(Line::scalar(Alu::SetpGeU32, "%p_sg_ok", [vreg_op("%r_sg_tmp"), vreg_op("%r_sg_n")]));
                        body.emit(Line::guarded("%p_sg_ok", false, Typed::Bra { target: format!("L_PIECE_{tag}_{r_step}") }));
                        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_sg_off", [vreg_op("%r_sg_tmp")]));
                        body.emit(Line::scalar(Alu::AddU64, "%rd_sg_off", [vreg_op("%rd_sg_at"), vreg_op("%rd_sg_off")]));
                        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U8, dst: vec!["%r_sg_bits".into()], addr: ins::Addr::from("%rd_sg_off") }));
                        body.emit(Line::scalar(Alu::AddU32, "%r_sg_place", [vreg_op("%r_sg_slot"), vreg_op("%r_sg_tmp")]));
                        body.push(format!("st.shared.u8 {}, %r_sg_bits;", at("%r_sg_place", self.raw)));
                        body.emit(Line::scalar(Alu::AddU32, "%r_sg_tmp", [vreg_op("%r_sg_tmp"), imm(1)]));
                        body.emit(Line::instruction(Typed::Bra { target: format!("L_BYTE_{tag}_{r_step}") }));
                        body.emit(Line::Label(format!("L_PIECE_{tag}_{r_step}")));
                    } else {
                        body.push(copy);
                        if may_oob {
                            body.emit(Line::Label(format!("L_FC_{tag}_{r_step}_{c_step}")));
                        }
                    }
                }
                body.emit(Line::scalar(Alu::SetpEqU32, "%p_sg_ok", [vreg_op("%r_sg_col"), imm(0)]));
                body.emit(Line::scalar(Alu::MadLoU32, "%r_sg_tmp", [vreg_op("%r_sg_row"), imm(4), vreg_op(stage)]));
                body.push(format!("@%p_sg_ok st.shared.u32 {}, %r_sg_start;", at("%r_sg_tmp", self.notes())));
            }
            if !self.rows.is_multiple_of(rows_per_step) {
                body.emit(Line::Label(format!("L_FETCHED_{tag}")));
            }
            return;
        }
        self.emit_row_numbers(body, lane);
        body.emit(Line::scalar(Alu::MovU32, "%r_sg_row", [vreg_op(lane)]));
        for i in 0..self.rows.div_ceil(FETCH_LANES) {
            if i > 0 {
                body.emit(Line::scalar(Alu::AddU32, "%r_sg_row", [vreg_op("%r_sg_row"), imm(FETCH_LANES as u64)]));
            }
            if (i + 1) * FETCH_LANES > self.rows {
                body.emit(Line::scalar(Alu::SetpGeU32, "%p_sg_end", [vreg_op("%r_sg_row"), imm(self.rows as u64)]));
                body.emit(Line::guarded("%p_sg_end", false, Typed::Bra { target: format!("L_FETCHED_{tag}") }));
            }
            self.emit_which_row(body, i);
            self.emit_aligned_row_window(body, stride, stage, raw_row_bytes(self.row_bytes));
            for piece in (0..raw_row_bytes(self.row_bytes)).step_by(16) {
                if piece == 0 {
                    body.emit(Line::scalar(Alu::MinU32, "%r_sg_n", [vreg_op("%r_sg_left"), imm(16)]));
                } else {
                    body.emit(Line::scalar(Alu::MaxU32, "%r_sg_n", [vreg_op("%r_sg_left"), imm(piece as u64)]));
                    body.emit(Line::scalar(Alu::SubU32, "%r_sg_n", [vreg_op("%r_sg_n"), imm(piece as u64)]));
                    body.emit(Line::scalar(Alu::MinU32, "%r_sg_n", [vreg_op("%r_sg_n"), imm(16)]));
                }
                let copy = format!(
                    "cp.async.cg.shared.global {}, {}, 16, %r_sg_n;",
                    at("%r_sg_slot", self.raw + piece),
                    at("%rd_sg_at", piece)
                );
                if piece == 0 {
                    self.emit_first_piece(body, i, &copy);
                } else {
                    body.push(copy);
                }
            }
            body.emit(Line::scalar(Alu::MadLoU32, "%r_sg_tmp", [vreg_op("%r_sg_row"), imm(4), vreg_op(stage)]));
            body.push(format!("st.shared.u32 {}, %r_sg_start;", at("%r_sg_tmp", self.notes())));
        }
        if !self.rows.is_multiple_of(FETCH_LANES) {
            body.emit(Line::Label(format!("L_FETCHED_{tag}")));
        }
    }

    /// Fetches the piece a row starts in, by `copy` unless the operand itself starts within it: what lies before is not
    /// the operand's to read, so its bytes are loaded one at a time. The piece is at `%rd_sg_at`, the row starts at its
    /// byte `%r_sg_start`, and what there is of it ends at `%r_sg_n`.
    fn emit_first_piece(&self, body: &mut Vec<String>, i: u32, copy: &str) {
        let tag = self.tag;
        body.push(format!("setp.lt.u64 %p_sg_ok, %rd_sg_at, {};", self.row_base()));
        body.push(format!("@!%p_sg_ok {copy}"));
        body.emit(Line::guarded("%p_sg_ok", true, Typed::Bra { target: format!("L_PIECE_{tag}_{i}") }));
        for word in 0..4 {
            body.push(format!("st.shared.u32 {}, 0;", at("%r_sg_slot", self.raw + 4 * word)));
        }
        body.emit(Line::scalar(Alu::MovU32, "%r_sg_tmp", [vreg_op("%r_sg_start")]));
        body.emit(Line::Label(format!("L_BYTE_{tag}_{i}")));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_sg_ok", [vreg_op("%r_sg_tmp"), vreg_op("%r_sg_n")]));
        body.emit(Line::guarded("%p_sg_ok", false, Typed::Bra { target: format!("L_PIECE_{tag}_{i}") }));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_sg_off", [vreg_op("%r_sg_tmp")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_sg_off", [vreg_op("%rd_sg_at"), vreg_op("%rd_sg_off")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U8, dst: vec!["%r_sg_bits".into()], addr: ins::Addr::from("%rd_sg_off") }));
        body.emit(Line::scalar(Alu::AddU32, "%r_sg_place", [vreg_op("%r_sg_slot"), vreg_op("%r_sg_tmp")]));
        body.push(format!("st.shared.u8 {}, %r_sg_bits;", at("%r_sg_place", self.raw)));
        body.emit(Line::scalar(Alu::AddU32, "%r_sg_tmp", [vreg_op("%r_sg_tmp"), imm(1)]));
        body.emit(Line::instruction(Typed::Bra { target: format!("L_BYTE_{tag}_{i}") }));
        body.emit(Line::Label(format!("L_PIECE_{tag}_{i}")));
    }

    /// Starts a loop over the rows with `%r_sg_slot` at the word where row `%r_sg_row` starts, that word in
    /// `%r_sg_w0`, and in `%r_sg_bits` the bits of it that come before.
    fn emit_each_row(&self, body: &mut Vec<String>, stage: &str, thread: &str) {
        let tag = self.tag;
        body.emit(Line::scalar(Alu::MovU32, "%r_sg_row", [vreg_op(thread)]));
        body.emit(Line::Label(format!("L_SETTLE_{tag}")));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_sg_end", [vreg_op("%r_sg_row"), imm(self.rows as u64)]));
        body.emit(Line::guarded("%p_sg_end", false, Typed::Bra { target: format!("L_SETTLED_{tag}") }));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_sg_tmp", [vreg_op("%r_sg_row"), imm(4), vreg_op(stage)]));
        body.push(format!("ld.shared.u32 %r_sg_start, {};", at("%r_sg_tmp", self.notes())));
        body.push(format!(
            "mad.lo.u32 %r_sg_slot, %r_sg_row, {}, {stage};",
            raw_row_bytes(self.row_bytes)
        ));
        body.emit(Line::scalar(Alu::AndB32, "%r_sg_tmp", [vreg_op("%r_sg_start"), imm(12)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_sg_slot", [vreg_op("%r_sg_slot"), vreg_op("%r_sg_tmp")]));
        body.emit(Line::scalar(Alu::AndB32, "%r_sg_bits", [vreg_op("%r_sg_start"), imm(3)]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_sg_bits", [vreg_op("%r_sg_bits"), imm(3)]));
        body.push(format!("ld.shared.b32 %r_sg_w0, {};", at("%r_sg_slot", self.raw)));
    }

    fn emit_row_done(&self, body: &mut Vec<String>, settle_threads: u32) {
        let tag = self.tag;
        body.emit(Line::scalar(Alu::AddU32, "%r_sg_row", [vreg_op("%r_sg_row"), imm(settle_threads as u64)]));
        body.emit(Line::instruction(Typed::Bra { target: format!("L_SETTLE_{tag}") }));
        body.emit(Line::Label(format!("L_SETTLED_{tag}")));
    }

    /// Computes TMA-swizzled destination address `%r_sg_place` for `(%r_sg_row, %r_sg_pcol)`,
    /// where each row holds `pieces_per_row` pieces of `piece_bytes` (a power of two dividing
    /// `place.atom_bytes`) and each TMA atom holds `atom_pieces = place.atom_bytes / piece_bytes`.
    fn emit_swizzled_piece_addr(
        &self,
        body: &mut Vec<String>,
        stage: &str,
        place: Place,
        pieces_per_row: u32,
        atom_pieces: u32,
        piece_bytes: u32,
    ) {
        let shift = piece_bytes.trailing_zeros();
        body.emit(Line::scalar(Alu::MadLoU32, "%r_sg_place", [vreg_op("%r_sg_row"), imm((place.atom_bytes) as u64), vreg_op(&stage)]));
        if self.at > 0 {
            body.emit(Line::scalar(Alu::AddU32, "%r_sg_place", [vreg_op("%r_sg_place"), imm(self.at as u64)]));
        }
        if pieces_per_row == atom_pieces {
            body.emit(Line::scalar(Alu::ShlB32, "%r_sg_col", [vreg_op("%r_sg_pcol"), imm(shift as u64)]));
        } else {
            if atom_pieces.is_power_of_two() {
                body.emit(Line::scalar(Alu::ShrU32, "%r_sg_tmp", [vreg_op("%r_sg_pcol"), imm(atom_pieces.trailing_zeros() as u64)]));
                body.emit(Line::scalar(Alu::AndB32, "%r_sg_col", [vreg_op("%r_sg_pcol"), imm((atom_pieces - 1) as u64)]));
            } else {
                body.emit(Line::scalar(Alu::DivU32, "%r_sg_tmp", [vreg_op("%r_sg_pcol"), imm(atom_pieces as u64)]));
                body.emit(Line::scalar(Alu::RemU32, "%r_sg_col", [vreg_op("%r_sg_pcol"), imm(atom_pieces as u64)]));
            }
            body.emit(Line::scalar(Alu::MadLoU32, "%r_sg_place", [vreg_op("%r_sg_tmp"), imm((place.rows * place.atom_bytes) as u64), vreg_op("%r_sg_place")]));
            body.emit(Line::scalar(Alu::ShlB32, "%r_sg_col", [vreg_op("%r_sg_col"), imm(shift as u64)]));
        }
        emit_tma_swizzle(body, "%r_sg_place", "%r_sg_tmp", place.swizzle);
        body.emit(Line::scalar(Alu::XorB32, "%r_sg_place", [vreg_op("%r_sg_place"), vreg_op("%r_sg_col")]));
    }

    /// Moves the rows that have arrived in the raw slot to their place, `thread` of `settle_threads` each its
    /// share.
    pub(crate) fn emit_settle(
        &self,
        body: &mut Vec<String>,
        stage: &str,
        thread: &str,
        place: Place,
        round_tf32: bool,
        settle_threads: u32,
    ) {
        self.emit_each_row(body, stage, thread);
        for atom in 0..self.row_bytes / place.atom_bytes {
            self.emit_atom_base(body, stage, place, atom);
            for column in (0..place.atom_bytes).step_by(16) {
                for w in 1..5 {
                    let from = self.raw + atom * place.atom_bytes + column + 4 * w;
                    body.push(format!("ld.shared.b32 %r_sg_w{w}, {};", at("%r_sg_slot", from)));
                }
                for w in 0..4 {
                    body.emit(Line::scalar(Alu::ShfRB32, &format!("%r_sg_o{w}"), [vreg_op(&format!("%r_sg_w{w}")), vreg_op(&format!("%r_sg_w{}", w + 1)), vreg_op("%r_sg_bits")]));
                }
                if round_tf32 {
                    for w in 0..4 {
                        body.emit(Line::scalar(Alu::SetpNanF32, "%p_sg_nan", [vreg_op(&format!("%r_sg_o{w}")), vreg_op(&format!("%r_sg_o{w}"))]));
                        body.emit(Line::guarded("%p_sg_nan", true, Typed::Scalar { op: Alu::AddU32, dst: format!("%r_sg_o{w}").into(), srcs: vec![vreg_op(&format!("%r_sg_o{w}")), imm(4096)] }));
                        body.emit(Line::guarded("%p_sg_nan", true, Typed::Scalar { op: Alu::AndB32, dst: format!("%r_sg_o{w}").into(), srcs: vec![vreg_op(&format!("%r_sg_o{w}")), ins::Operand::Imm(ins::Imm::Hex(0xFFFFE000))] }));
                    }
                }
                // The address has zeros where the column goes, but for what the swizzle put there.
                let to = if column == 0 {
                    "%r_sg_place"
                } else {
                    body.emit(Line::scalar(Alu::XorB32, "%r_sg_col", [vreg_op("%r_sg_place"), imm(column as u64)]));
                    "%r_sg_col"
                };
                body.push(format!(
                    "st.shared.v4.b32 [{to}], {{%r_sg_o0, %r_sg_o1, %r_sg_o2, %r_sg_o3}};"
                ));
                body.emit(Line::scalar(Alu::MovB32, "%r_sg_w0", [vreg_op("%r_sg_w4")]));
            }
        }
        self.emit_row_done(body, settle_threads);
    }

    /// As [`emit_settle`](Self::emit_settle), for rows read through their program (`read`): each placed column of
    /// 16 bytes of `placed` elements is made from the raw words of its `read.stored` ones, each widened to FP32,
    /// run through the program at its place in the operand and narrowed to `placed`. An element past K, or of a
    /// row or column the operand does not have, is zero, whatever the program makes of it; its coordinates are
    /// clamped within the operand, so the program's sides are read where they lie. `k` holds K.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_settle_read(
        &self,
        body: &mut Vec<String>,
        stage: &str,
        thread: &str,
        place: Place,
        read: StagedRead<'_>,
        placed: MmaDType,
        coords: Coords<'_>,
        k: &str,
        hw_e2m1: bool,
        settle_threads: u32,
    ) {
        let stored = match read.stored {
            Stored::Elements(stored) => StoredElem::Mma(stored),
            Stored::SignedI8 => StoredElem::SignedI8,
            Stored::Packed(packing) => {
                return self.emit_settle_packed(
                    body, stage, thread, place, read, packing, placed, coords, k, hw_e2m1, settle_threads,
                );
            }
        };
        let (stored_bytes, placed_bytes) = (stored.bytes(), element_bytes(placed));
        let elements = 16 / placed_bytes;
        let words = read_words(read.stored, placed);
        body.emit(Line::scalar(Alu::SubU32, "%r_sg_klast", [vreg_op(k), imm(1)]));
        body.emit(Line::scalar(Alu::SubU32, "%r_sg_rlast", [vreg_op(read.rows), imm(1)]));
        // Each element's coordinate along its row starts at the tile's first: K's at the step, N's at the column.
        match self.along {
            Along::K => body.emit(Line::scalar(Alu::MulLoU32, "%r_sg_k0", [vreg_op(coords.step), imm((self.placed_bytes / placed_bytes) as u64)])),
            Along::N { up: false } => body.emit(Line::scalar(Alu::MovU32, "%r_sg_k0", [vreg_op(coords.b_col)])),
            Along::N { up: true } => body.emit(Line::scalar(Alu::AddU32, "%r_sg_k0", [vreg_op(coords.b_col), vreg_op(coords.half)])),
        }
        // Along K: distribute 16-byte pieces across warp lanes so consecutive lanes cover one row's
        // contiguous columns (`pieces_per_row` lanes/row) and vector-load contiguous 2D/1D sides once per piece.
        if self.along == Along::K {
            let tag = self.tag;
            let pieces_per_row = self.placed_bytes / 16;
            let atom_pieces = place.atom_bytes / 16;
            let piece_raw_bytes = elements * stored_bytes;
            let total_pieces = self.rows * pieces_per_row;
            let held = read.hooked.held(Run { along: Coordinate::Col, length: elements as u16 });
            let vec_sides = read.hooked.col_vector_sides(elements);
            let element_row = Element {
                row: "%r_sg_rrow",
                col: "%r_sg_kc",
                stored: "%r_sg_rrow",
                group: read.group,
                rows: read.rows,
                cols: k,
            };
            body.emit(Line::scalar(Alu::MovU32, "%r_sg_p", [vreg_op(thread)]));
            body.emit(Line::Label(format!("L_SETTLE_{tag}")));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_sg_end", [vreg_op("%r_sg_p"), imm(total_pieces as u64)]));
            body.emit(Line::guarded("%p_sg_end", false, Typed::Bra { target: format!("L_SETTLED_{tag}") }));
            if pieces_per_row.is_power_of_two() {
                body.emit(Line::scalar(Alu::ShrU32, "%r_sg_row", [vreg_op("%r_sg_p"), imm(pieces_per_row.trailing_zeros() as u64)]));
                body.emit(Line::scalar(Alu::AndB32, "%r_sg_pcol", [vreg_op("%r_sg_p"), imm((pieces_per_row - 1) as u64)]));
            } else {
                body.emit(Line::scalar(Alu::DivU32, "%r_sg_row", [vreg_op("%r_sg_p"), imm(pieces_per_row as u64)]));
                body.emit(Line::scalar(Alu::RemU32, "%r_sg_pcol", [vreg_op("%r_sg_p"), imm(pieces_per_row as u64)]));
            }
            body.emit(Line::scalar(Alu::MadLoU32, "%r_sg_tmp", [vreg_op("%r_sg_row"), imm(4), vreg_op(stage)]));
            body.push(format!("ld.shared.u32 %r_sg_start, {};", at("%r_sg_tmp", self.notes())));
            body.push(format!(
                "mad.lo.u32 %r_sg_slot, %r_sg_row, {}, {stage};",
                raw_row_bytes(self.row_bytes)
            ));
            body.emit(Line::scalar(Alu::AndB32, "%r_sg_tmp", [vreg_op("%r_sg_start"), imm(12)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_sg_slot", [vreg_op("%r_sg_slot"), vreg_op("%r_sg_tmp")]));
            body.emit(Line::scalar(Alu::MadLoU32, "%r_sg_slot", [vreg_op("%r_sg_pcol"), imm(piece_raw_bytes as u64), vreg_op("%r_sg_slot")]));
            body.emit(Line::scalar(Alu::AndB32, "%r_sg_bits", [vreg_op("%r_sg_start"), imm(3)]));
            body.emit(Line::scalar(Alu::ShlB32, "%r_sg_bits", [vreg_op("%r_sg_bits"), imm(3)]));
            if (words == 4 || words == 8) && piece_raw_bytes.is_multiple_of(16) && self.raw.is_multiple_of(16) {
                // Fast 16B-aligned SMEM vector loads (avoids scalar loads, shifts, and bank conflicts).
                body.emit(Line::scalar(Alu::AndB32, "%r_sg_tmp", [vreg_op("%r_sg_start"), imm(15)]));
                body.emit(Line::scalar(Alu::SetpEqU32, "%p_sg_ok", [vreg_op("%r_sg_tmp"), imm(0)]));
                body.emit(Line::guarded("%p_sg_ok", true, Typed::Bra { target: format!("L_RAWU_{tag}") }));
                for chunk in 0..(words / 4) {
                    let b = chunk * 4;
                    body.push(format!(
                        "ld.shared.v4.b32 {{%r_sg_ro{b}, %r_sg_ro{}, %r_sg_ro{}, %r_sg_ro{}}}, {};",
                        b + 1,
                        b + 2,
                        b + 3,
                        at("%r_sg_slot", self.raw + 16 * chunk)
                    ));
                }
                body.emit(Line::instruction(Typed::Bra { target: format!("L_RAWD_{tag}") }));
                body.emit(Line::Label(format!("L_RAWU_{tag}")));
                for w in 0..=words {
                    body.push(format!("ld.shared.b32 %r_sg_rw{w}, {};", at("%r_sg_slot", self.raw + 4 * w)));
                }
                for w in 0..words {
                    body.emit(Line::scalar(Alu::ShfRB32, &format!("%r_sg_ro{w}"), [vreg_op(&format!("%r_sg_rw{w}")), vreg_op(&format!("%r_sg_rw{}", w + 1)), vreg_op("%r_sg_bits")]));
                }
                body.emit(Line::Label(format!("L_RAWD_{tag}")));
            } else {
                for w in 0..=words {
                    body.push(format!("ld.shared.b32 %r_sg_rw{w}, {};", at("%r_sg_slot", self.raw + 4 * w)));
                }
                for w in 0..words {
                    body.emit(Line::scalar(Alu::ShfRB32, &format!("%r_sg_ro{w}"), [vreg_op(&format!("%r_sg_rw{w}")), vreg_op(&format!("%r_sg_rw{}", w + 1)), vreg_op("%r_sg_bits")]));
                }
            }
            self.emit_row_place(body, coords.step, k);
            // Skip global side loads, rsqrt/hook ALU, and widening on out-of-bounds padded rows.
            body.emit(Line::guarded("%p_sg_rin", false, Typed::Bra { target: format!("L_RDO_{tag}") }));
            for j in 0..4u32 {
                body.emit(Line::scalar(Alu::MovB32, &format!("%r_sg_o{j}"), [imm(0)]));
            }
            body.emit(Line::instruction(Typed::Bra { target: format!("L_RST_{tag}") }));
            body.emit(Line::Label(format!("L_RDO_{tag}")));
            body.emit(Line::scalar(Alu::MadLoU32, "%r_sg_kw", [vreg_op("%r_sg_pcol"), imm(elements as u64), vreg_op("%r_sg_k0")]));
            body.emit(Line::scalar(Alu::MinU32, "%r_sg_kc", [vreg_op("%r_sg_kw"), vreg_op("%r_sg_klast")]));
            read.hooked.hold(body, &["%f_sg_e0"], element_row, read.accurate, &held);
            let per_word = elements / 4;
            for j in 0..4u32 {
                for slot in 0..per_word {
                    let e = j * per_word + slot;
                    if e == 0 {
                        body.emit(Line::scalar(Alu::MovU32, "%r_sg_kc", [vreg_op("%r_sg_kw")]));
                    } else {
                        body.emit(Line::scalar(Alu::AddU32, "%r_sg_kc", [vreg_op("%r_sg_kw"), imm(e as u64)]));
                    }
                    read.hooked.load_col_vector_sides(body, element_row, &vec_sides, e, tag);
                    body.emit(Line::scalar(Alu::SetpLtU32, "%p_sg_kin", [vreg_op("%r_sg_kc"), vreg_op(k)]));
                    body.emit(Line::scalar(Alu::AndPred, "%p_sg_kin", [vreg_op("%p_sg_kin"), vreg_op("%p_sg_rin")]));
                    body.emit(Line::scalar(Alu::MinU32, "%r_sg_kc", [vreg_op("%r_sg_kc"), vreg_op("%r_sg_klast")]));
                    let lane = format!("%f_sg_e{slot}");
                    emit_widen(body, stored, e * stored_bytes, &lane);
                    let made = read.hooked.element_held_preloaded(
                        body,
                        &[lane.as_str()],
                        element_row,
                        read.accurate,
                        &held,
                        &vec_sides,
                        e,
                        None,
                    );
                    body.push(format!("selp.f32 {lane}, {made}, 0f00000000, %p_sg_kin;"));
                }
                emit_narrow_word(body, placed, 0, &format!("%r_sg_o{j}"));
            }
            body.emit(Line::Label(format!("L_RST_{tag}")));
            self.emit_swizzled_piece_addr(body, stage, place, pieces_per_row, atom_pieces, 16);
            body.emit(Line::instruction(Typed::Store { space: ins::Space::Shared, ty: PtxTy::B32, src: vec![vreg_op("%r_sg_o0"), vreg_op("%r_sg_o1"), vreg_op("%r_sg_o2"), vreg_op("%r_sg_o3")], addr: ins::Addr::from("%r_sg_place") }));
            body.emit(Line::scalar(Alu::AddU32, "%r_sg_p", [vreg_op("%r_sg_p"), imm(settle_threads as u64)]));
            body.emit(Line::instruction(Typed::Bra { target: format!("L_SETTLE_{tag}") }));
            body.emit(Line::Label(format!("L_SETTLED_{tag}")));
            return;
        }
        self.emit_each_row(body, stage, thread);
        body.emit(Line::scalar(Alu::MovB32, "%r_sg_rw0", [vreg_op("%r_sg_w0")]));
        self.emit_row_place(body, coords.step, k);
        let element_row = match self.along {
            Along::K => Element {
                row: "%r_sg_rrow",
                col: "%r_sg_kc",
                stored: "%r_sg_rrow",
                group: read.group,
                rows: read.rows,
                cols: k,
            },
            Along::N { .. } => Element {
                row: "%r_sg_kc",
                col: "%r_sg_rrow",
                stored: "%r_sg_kc",
                group: read.group,
                rows: read.rows,
                cols: k,
            },
        };
        let last = match self.along {
            Along::K => "%r_sg_klast",
            Along::N { .. } => "%r_sg_rlast",
        };
        // Along K a column starts at a multiple of its elements, so the nodes it holds run once a column
        // (`Hooked::held`); along N a column starts where the B tile's half does.
        let held = (self.along == Along::K).then(|| read.hooked.held(Run { along: Coordinate::Col, length: elements as u16 }));
        for atom in 0..self.placed_bytes / place.atom_bytes {
            self.emit_atom_base(body, stage, place, atom);
            for column in (0..place.atom_bytes).step_by(16) {
                let first = (atom * place.atom_bytes + column) / placed_bytes;
                for w in 1..=words {
                    let from = self.raw + first * stored_bytes + 4 * w;
                    body.push(format!("ld.shared.b32 %r_sg_rw{w}, {};", at("%r_sg_slot", from)));
                }
                for w in 0..words {
                    body.emit(Line::scalar(Alu::ShfRB32, &format!("%r_sg_ro{w}"), [vreg_op(&format!("%r_sg_rw{w}")), vreg_op(&format!("%r_sg_rw{}", w + 1)), vreg_op("%r_sg_bits")]));
                }
                if let Some(held) = &held {
                    body.emit(Line::scalar(Alu::AddU32, "%r_sg_kc", [vreg_op("%r_sg_k0"), imm(first as u64)]));
                    body.push(format!("min.u32 %r_sg_kc, %r_sg_kc, {last};"));
                    read.hooked.hold(body, &["%f_sg_e0"], element_row, read.accurate, held);
                }
                for e in 0..elements {
                    body.emit(Line::scalar(Alu::AddU32, "%r_sg_kc", [vreg_op("%r_sg_k0"), imm((first + e) as u64)]));
                    let limit = if self.along == Along::K { k } else { read.rows };
                    body.push(format!("setp.lt.u32 %p_sg_kin, %r_sg_kc, {limit};"));
                    body.emit(Line::scalar(Alu::AndPred, "%p_sg_kin", [vreg_op("%p_sg_kin"), vreg_op("%p_sg_rin")]));
                    body.push(format!("min.u32 %r_sg_kc, %r_sg_kc, {last};"));
                    let lane = format!("%f_sg_e{e}");
                    emit_widen(body, stored, e * stored_bytes, &lane);
                    let made = match &held {
                        Some(held) => read.hooked.element_held(body, &[lane.as_str()], element_row, read.accurate, held),
                        None => read.hooked.element(body, &[lane.as_str()], element_row, read.accurate),
                    };
                    body.push(format!("selp.f32 {lane}, {made}, 0f00000000, %p_sg_kin;"));
                }
                emit_narrow(body, placed, elements);
                let to = if column == 0 {
                    "%r_sg_place"
                } else {
                    body.emit(Line::scalar(Alu::XorB32, "%r_sg_col", [vreg_op("%r_sg_place"), imm(column as u64)]));
                    "%r_sg_col"
                };
                body.push(format!("st.shared.v4.b32 [{to}], {{%r_sg_o0, %r_sg_o1, %r_sg_o2, %r_sg_o3}};"));
                body.emit(Line::scalar(Alu::MovB32, "%r_sg_rw0", [vreg_op(&format!("%r_sg_rw{words}"))]));
            }
        }
        self.emit_row_done(body, settle_threads);
    }

    /// Decodes one 16-byte fixed packed piece (`col_codes`) into `%r_sg_o0..3`, using either the
    /// fused `emit_scaled_e2m1_codes` path or general per-element hook evaluation from `base_k_reg`.
    #[allow(clippy::too_many_arguments)]
    fn emit_fixed_packed_piece(
        body: &mut Vec<String>,
        col_codes: &[Vec<(String, u32)>],
        read: StagedRead<'_>,
        packing: Packing,
        placed: MmaDType,
        elements: u32,
        scaled: Option<ScaledE2m1>,
        lanes: &[&str],
        element_row: Element<'_>,
        held: &[bool],
        base_k_reg: &str,
        base_k_off: u32,
    ) {
        if let Some(scaled) = scaled {
            let codes: Vec<(String, u32)> = col_codes.iter().flat_map(|streams| streams.iter().take(1).cloned()).collect();
            let outs: Vec<String> = (0..elements / 2).map(|j| format!("%r_sg_o{j}")).collect();
            emit_scaled_e2m1_codes(body, &codes, scaled, &outs);
        } else {
            for (e, streams) in (0..elements).zip(col_codes) {
                body.emit(Line::scalar(Alu::AddU32, "%r_sg_kc", [vreg_op(base_k_reg), imm((base_k_off + e) as u64)]));
                body.emit(Line::scalar(Alu::MinU32, "%r_sg_kc", [vreg_op("%r_sg_kc"), vreg_op("%r_sg_klast")]));
                for ((lane, plane), (word, shift)) in lanes.iter().zip(packing.planes()).zip(streams) {
                    body.emit(Line::scalar(Alu::ShrU32, lane, [vreg_op(word), imm(*shift as u64)]));
                    if plane.bits < 32 {
                        body.emit(Line::scalar(Alu::AndB32, lane, [vreg_op(lane), imm(((1_u32 << plane.bits) - 1) as u64)]));
                    }
                }
                let made = read.hooked.element_held(body, lanes, element_row, read.accurate, held);
                body.push(format!("selp.f32 %f_sg_e{e}, {made}, 0f00000000, %p_sg_kin;"));
            }
            emit_narrow(body, placed, elements);
        }
    }

    /// `emit_settle_read` for an operand whose codes lie packed (`hooked::Packing`), along K alone: each element's
    /// code in each stream read where it lies in its row's words (the raw slot holding the words of the groups a
    /// step's depths lie in, from the first one's on), each a lane of the program, whose nodes a column holds
    /// (`Hooked::held`: a block scale's read) run once a column. Where a step holds whole groups and a group whole
    /// columns, each code lies at a word and bit its column fixes (`fixed_code`), each word loaded once, and a
    /// column lies wholly within K or past it, K a whole number of groups (`Hooks::admitted`); there a program
    /// that makes each element an E2M1 code times a value the column holds makes two an instruction
    /// (`emit_scaled_e2m1`).
    #[allow(clippy::too_many_arguments)]
    fn emit_settle_packed(
        &self,
        body: &mut Vec<String>,
        stage: &str,
        thread: &str,
        place: Place,
        read: StagedRead<'_>,
        packing: Packing,
        placed: MmaDType,
        coords: Coords<'_>,
        k: &str,
        hw_e2m1: bool,
        settle_threads: u32,
    ) {
        if self.along != Along::K {
            defect(body, "a packed GEMM operand staged along N, its words each a run of K");
            return;
        }
        let placed_bytes = element_bytes(placed);
        let elements = 16 / placed_bytes;
        let depths = self.placed_bytes / placed_bytes;
        let group = packing.group;
        let (packed_plan, held) = settle_packed_plan(
            read.hooked.program,
            packing,
            placed,
            depths,
            hw_e2m1,
        );
        let fixed = packed_plan.fixed;
        let reuse_group = packed_plan.reuse_group;
        let scaled = packed_plan.scaled;
        body.emit(Line::scalar(Alu::SubU32, "%r_sg_klast", [vreg_op(k), imm(1)]));
        body.emit(Line::scalar(Alu::SubU32, "%r_sg_rlast", [vreg_op(read.rows), imm(1)]));
        body.emit(Line::scalar(Alu::MulLoU32, "%r_sg_k0", [vreg_op(coords.step), imm(depths as u64)]));
        if !fixed {
            // The group the raw slot's words start at.
            body.push(format!("div.u32 %r_sg_g0, %r_sg_k0, {group};"));
        }
        if let Some(scaled) = scaled {
            emit_e2m1_constants(body, scaled);
        }
        let element_row = Element {
            row: "%r_sg_rrow",
            col: "%r_sg_kc",
            stored: "%r_sg_rrow",
            group: read.group,
            rows: read.rows,
            cols: k,
        };
        let lanes: Vec<String> = (0..packing.planes().count()).map(|p| format!("%r_sg_code{p}")).collect();
        let lanes: Vec<&str> = lanes.iter().map(String::as_str).collect();
        let group_bytes = group * placed_bytes;
        // Distribute `(row, group)` work items across all `settle_threads` whenever a group fits
        // cleanly inside one TMA swizzle atom: eliminates idle settle lanes on 64/128-row tiles,
        // skips out-of-bounds padded rows before scale loads, and bounds live code words to one group.
        if settle_packed_distributes_groups(packed_plan, group, placed_bytes, place.atom_bytes) {
            let tag = self.tag;
            let groups_per_row = depths / group;
            let pieces_per_group = group / elements;
            let atom_groups = place.atom_bytes / group_bytes;
            let group_raw_bytes = packing.words * 4;
            let total_items = self.rows * groups_per_row;
            body.emit(Line::scalar(Alu::MovU32, "%r_sg_p", [vreg_op(thread)]));
            body.emit(Line::Label(format!("L_SETTLE_{tag}")));
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_sg_end", [vreg_op("%r_sg_p"), imm(total_items as u64)]));
            body.emit(Line::guarded("%p_sg_end", false, Typed::Bra { target: format!("L_SETTLED_{tag}") }));
            if groups_per_row.is_power_of_two() {
                body.emit(Line::scalar(Alu::ShrU32, "%r_sg_row", [vreg_op("%r_sg_p"), imm(groups_per_row.trailing_zeros() as u64)]));
                body.emit(Line::scalar(Alu::AndB32, "%r_sg_pcol", [vreg_op("%r_sg_p"), imm((groups_per_row - 1) as u64)]));
            } else {
                body.emit(Line::scalar(Alu::DivU32, "%r_sg_row", [vreg_op("%r_sg_p"), imm(groups_per_row as u64)]));
                body.emit(Line::scalar(Alu::RemU32, "%r_sg_pcol", [vreg_op("%r_sg_p"), imm(groups_per_row as u64)]));
            }
            body.emit(Line::scalar(Alu::MadLoU32, "%r_sg_tmp", [vreg_op("%r_sg_row"), imm(4), vreg_op(stage)]));
            body.push(format!("ld.shared.u32 %r_sg_start, {};", at("%r_sg_tmp", self.notes())));
            body.push(format!(
                "mad.lo.u32 %r_sg_slot, %r_sg_row, {}, {stage};",
                raw_row_bytes(self.row_bytes)
            ));
            body.emit(Line::scalar(Alu::AndB32, "%r_sg_tmp", [vreg_op("%r_sg_start"), imm(12)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_sg_slot", [vreg_op("%r_sg_slot"), vreg_op("%r_sg_tmp")]));
            body.emit(Line::scalar(Alu::MadLoU32, "%r_sg_slot", [vreg_op("%r_sg_pcol"), imm(group_raw_bytes as u64), vreg_op("%r_sg_slot")]));
            self.emit_row_place(body, coords.step, k);
            self.emit_swizzled_piece_addr(body, stage, place, groups_per_row, atom_groups, group_bytes);
            body.emit(Line::guarded("%p_sg_rin", false, Typed::Bra { target: format!("L_RDO_{tag}") }));
            for j in 0..4u32 {
                body.emit(Line::scalar(Alu::MovB32, &format!("%r_sg_o{j}"), [imm(0)]));
            }
            for pc in 0..pieces_per_group {
                let to = if pc == 0 {
                    "%r_sg_place"
                } else {
                    body.emit(Line::scalar(Alu::XorB32, "%r_sg_col", [vreg_op("%r_sg_place"), imm((pc * 16) as u64)]));
                    "%r_sg_col"
                };
                body.push(format!("st.shared.v4.b32 [{to}], {{%r_sg_o0, %r_sg_o1, %r_sg_o2, %r_sg_o3}};"));
            }
            body.emit(Line::instruction(Typed::Bra { target: format!("L_NEXT_{tag}") }));
            body.emit(Line::Label(format!("L_RDO_{tag}")));
            body.push(format!("mad.lo.u32 %r_sg_kw, %r_sg_pcol, {group}, %r_sg_k0;"));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_sg_kin", [vreg_op("%r_sg_kw"), vreg_op(k)]));
            body.emit(Line::scalar(Alu::AndPred, "%p_sg_kin", [vreg_op("%p_sg_kin"), vreg_op("%p_sg_rin")]));
            body.emit(Line::scalar(Alu::MinU32, "%r_sg_kc", [vreg_op("%r_sg_kw"), vreg_op("%r_sg_klast")]));
            read.hooked.hold(body, &lanes, element_row, read.accurate, &held);
            if let Some(scaled) = scaled {
                emit_scaled_e2m1_scale(body, &read.hooked.register(scaled.scale), scaled);
            }
            let mut words = std::collections::BTreeSet::new();
            for pc in 0..pieces_per_group {
                let col_codes = Self::emit_fixed_words(body, packing, self.raw, pc * elements, elements, &mut words);
                Self::emit_fixed_packed_piece(
                    body, &col_codes, read, packing, placed, elements, scaled, &lanes, element_row,
                    &held, "%r_sg_kw", pc * elements,
                );
                let to = if pc == 0 {
                    "%r_sg_place"
                } else {
                    body.emit(Line::scalar(Alu::XorB32, "%r_sg_col", [vreg_op("%r_sg_place"), imm((pc * 16) as u64)]));
                    "%r_sg_col"
                };
                body.push(format!("st.shared.v4.b32 [{to}], {{%r_sg_o0, %r_sg_o1, %r_sg_o2, %r_sg_o3}};"));
            }
            body.emit(Line::Label(format!("L_NEXT_{tag}")));
            body.emit(Line::scalar(Alu::AddU32, "%r_sg_p", [vreg_op("%r_sg_p"), imm(settle_threads as u64)]));
            body.emit(Line::instruction(Typed::Bra { target: format!("L_SETTLE_{tag}") }));
            body.emit(Line::Label(format!("L_SETTLED_{tag}")));
            return;
        }
        self.emit_each_row(body, stage, thread);
        self.emit_row_place(body, coords.step, k);
        let mut words = std::collections::BTreeSet::new();
        for atom in 0..self.placed_bytes / place.atom_bytes {
            self.emit_atom_base(body, stage, place, atom);
            for column in (0..place.atom_bytes).step_by(16) {
                let first = (atom * place.atom_bytes + column) / placed_bytes;
                let at_group_start = !reuse_group || first.is_multiple_of(group);
                if at_group_start {
                    body.emit(Line::scalar(Alu::AddU32, "%r_sg_kc", [vreg_op("%r_sg_k0"), imm(first as u64)]));
                    if fixed {
                        body.emit(Line::scalar(Alu::SetpLtU32, "%p_sg_kin", [vreg_op("%r_sg_kc"), vreg_op(k)]));
                        body.emit(Line::scalar(Alu::AndPred, "%p_sg_kin", [vreg_op("%p_sg_kin"), vreg_op("%p_sg_rin")]));
                    }
                    body.emit(Line::scalar(Alu::MinU32, "%r_sg_kc", [vreg_op("%r_sg_kc"), vreg_op("%r_sg_klast")]));
                    read.hooked.hold(body, &lanes, element_row, read.accurate, &held);
                    if let Some(scaled) = scaled {
                        emit_scaled_e2m1_scale(
                            body,
                            &read.hooked.register(scaled.scale),
                            scaled,
                        );
                    }
                }
                if fixed {
                    let col_codes = Self::emit_fixed_words(body, packing, self.raw, first, elements, &mut words);
                    Self::emit_fixed_packed_piece(
                        body, &col_codes, read, packing, placed, elements, scaled, &lanes,
                        element_row, &held, "%r_sg_k0", first,
                    );
                } else {
                    for e in 0..elements {
                        body.emit(Line::scalar(Alu::AddU32, "%r_sg_kc", [vreg_op("%r_sg_k0"), imm((first + e) as u64)]));
                        body.emit(Line::scalar(Alu::SetpLtU32, "%p_sg_kin", [vreg_op("%r_sg_kc"), vreg_op(k)]));
                        // Its codes where the slot holds them: past K, the step's first depth's, which the slot has
                        // (the element is zero whatever they are); its sides at its depth clamped within K.
                        body.emit(Line::scalar(Alu::SelpU32, "%r_sg_kw", [vreg_op("%r_sg_kc"), vreg_op("%r_sg_k0"), vreg_op("%p_sg_kin")]));
                        body.emit(Line::scalar(Alu::AndPred, "%p_sg_kin", [vreg_op("%p_sg_kin"), vreg_op("%p_sg_rin")]));
                        body.emit(Line::scalar(Alu::MinU32, "%r_sg_kc", [vreg_op("%r_sg_kc"), vreg_op("%r_sg_klast")]));
                        // The element's group's first word in the slot, and its depth within the group.
                        body.push(format!("div.u32 %r_sg_gw, %r_sg_kw, {group};"));
                        body.emit(Line::scalar(Alu::SubU32, "%r_sg_gw", [vreg_op("%r_sg_gw"), vreg_op("%r_sg_g0")]));
                        body.emit(Line::scalar(Alu::MulLoU32, "%r_sg_gw", [vreg_op("%r_sg_gw"), imm((packing.words) as u64)]));
                        body.push(format!("rem.u32 %r_sg_in, %r_sg_kw, {group};"));
                        for (lane, plane) in lanes.iter().zip(packing.planes()) {
                            emit_plane_code(body, plane, lane, |body| {
                                body.emit(Line::scalar(Alu::MadLoU32, "%r_sg_wi", [vreg_op("%r_sg_wi"), imm(4), vreg_op("%r_sg_slot")]));
                                body.push(format!("ld.shared.b32 {lane}, {};", at("%r_sg_wi", self.raw)));
                            });
                        }
                        let made = read.hooked.element_held(body, &lanes, element_row, read.accurate, &held);
                        body.push(format!("selp.f32 %f_sg_e{e}, {made}, 0f00000000, %p_sg_kin;"));
                    }
                    emit_narrow(body, placed, elements);
                }
                let to = if column == 0 {
                    "%r_sg_place"
                } else {
                    body.emit(Line::scalar(Alu::XorB32, "%r_sg_col", [vreg_op("%r_sg_place"), imm(column as u64)]));
                    "%r_sg_col"
                };
                body.push(format!("st.shared.v4.b32 [{to}], {{%r_sg_o0, %r_sg_o1, %r_sg_o2, %r_sg_o3}};"));
            }
        }
        self.emit_row_done(body, settle_threads);
    }

    /// Give each referenced word one virtual register. Its first use
    /// issues the load and the allocator can recycle the register at
    /// its last use. No column can evict a word it is about to consume.
    fn emit_fixed_words(
        body: &mut impl ins::EmitPtx, packing: Packing, raw: u32,
        first: u32, elements: u32, loaded: &mut std::collections::BTreeSet<u32>,
    ) -> Vec<Vec<(String, u32)>> {
        (first..first + elements).map(|depth| {
            packing.planes().map(|plane| {
                let (word, shift) = fixed_code(packing, plane, depth);
                let name = format!("%r_sg_word{word}");
                if loaded.insert(word) {
                    body.emit(Line::instruction(Typed::Load {
                        space: ins::Space::Shared, ty: PtxTy::B32, dst: vec![name.clone().into()],
                        addr: ("%r_sg_slot", raw + 4 * word).into(),
                    }));
                }
                (name, shift)
            }).collect()
        }).collect()
    }

    /// The place of row `%r_sg_row` in the operand, clamped within it, in `%r_sg_rrow`, and whether the operand
    /// has it in `%p_sg_rin`: one of its own rows (`Along::K`), as it was fetched; or of K at step `step`.
    fn emit_row_place(&self, body: &mut Vec<String>, step: &str, k: &str) {
        match (self.along, self.from.rows) {
            (Along::N { .. }, _) => {
                body.emit(Line::scalar(Alu::MadLoU32, "%r_sg_rrow", [vreg_op(step), imm(self.rows as u64), vreg_op("%r_sg_row")]));
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_sg_rin", [vreg_op("%r_sg_rrow"), vreg_op(k)]));
                body.emit(Line::scalar(Alu::MinU32, "%r_sg_rrow", [vreg_op("%r_sg_rrow"), vreg_op("%r_sg_klast")]));
            }
            (Along::K, TileRowSource::Gathered { base_row, row_lim, gather_ptr, m_src }) => {
                // The row a gathered row is of, as the fetching lane read it: none past the tile's own.
                body.emit(Line::scalar(Alu::AddU32, "%r_sg_tmp", [vreg_op(base_row), vreg_op("%r_sg_row")]));
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_sg_rin", [vreg_op("%r_sg_tmp"), vreg_op(row_lim)]));
                body.emit(Line::scalar(Alu::MulWideU32, "%rd_sg_off", [vreg_op("%r_sg_tmp"), imm(4)]));
                body.emit(Line::scalar(Alu::AddU64, "%rd_sg_off", [vreg_op(gather_ptr), vreg_op("%rd_sg_off")]));
                body.emit(Line::scalar(Alu::MovU32, "%r_sg_rrow", [ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF))]));
                body.emit(Line::guarded("%p_sg_rin", false, Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec!["%r_sg_rrow".into()], addr: ins::Addr::from("%rd_sg_off") }));
                body.emit(Line::scalar(Alu::SetpLtU32, "%p_sg_rin", [vreg_op("%r_sg_rrow"), vreg_op(m_src)]));
                if self.read.is_some_and(|r| r.routed_rows) {
                    body.emit(Line::scalar(Alu::MovU32, "%r_sg_rrow", [vreg_op("%r_sg_tmp")]));
                }
                body.emit(Line::scalar(Alu::MinU32, "%r_sg_rrow", [vreg_op("%r_sg_rrow"), vreg_op("%r_sg_rlast")]));
            }
            (Along::K, TileRowSource::GatheredCached { smem_base, smem_off }) => {
                debug_assert!(
                    !self.read.is_some_and(|r| r.routed_rows),
                    "GatheredCached does not carry routed slot indices"
                );
                body.emit(Line::scalar(Alu::ShlB32, "%r_sg_tmp", [vreg_op("%r_sg_row"), imm(2)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_sg_tmp", [vreg_op("%r_sg_tmp"), vreg_op(smem_base)]));
                body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U32, dst: vec!["%r_sg_rrow".into()], addr: ins::Addr { base: vreg_op("%r_sg_tmp"), offset: smem_off as i64 } }));
                body.emit(Line::scalar(Alu::SetpNeU32, "%p_sg_rin", [vreg_op("%r_sg_rrow"), ins::Operand::Imm(ins::Imm::Hex(0xFFFFFFFF))]));
                body.emit(Line::scalar(Alu::MinU32, "%r_sg_rrow", [vreg_op("%r_sg_rrow"), vreg_op("%r_sg_rlast")]));
            }
            (Along::K, _) => {
                self.emit_which_row(body, 0);
                body.emit(Line::scalar(Alu::MovU32, "%r_sg_rrow", [vreg_op("%r_sg_src")]));
                body.emit(Line::scalar(Alu::MovPred, "%p_sg_rin", [vreg_op("%p_sg_in")]));
            }
        }
    }

    /// As [`emit_settle`](Self::emit_settle), for an operand whose columns the tensor cores read as rows: element
    /// `(row, column)` goes to row `column` of `place`.
    pub(crate) fn emit_transpose(
        &self,
        body: &mut Vec<String>,
        stage: &str,
        thread: &str,
        place: Place,
        elem_bytes: u32,
        settle_threads: u32,
    ) {
        let tag = self.tag;
        self.emit_each_row(body, stage, thread);
        // Where element 0 goes, before the swizzle.
        body.emit(Line::scalar(Alu::MulLoU32, "%r_sg_tmp", [vreg_op("%r_sg_row"), imm(elem_bytes as u64)]));
        body.emit(Line::scalar(Alu::DivU32, "%r_sg_n", [vreg_op("%r_sg_tmp"), imm((place.atom_bytes) as u64)]));
        body.emit(Line::scalar(Alu::RemU32, "%r_sg_tmp", [vreg_op("%r_sg_tmp"), imm((place.atom_bytes) as u64)]));
        body.emit(Line::scalar(Alu::MadLoU32, "%r_sg_col", [vreg_op("%r_sg_n"), imm((place.rows * place.atom_bytes) as u64), vreg_op("%r_sg_tmp")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_sg_col", [vreg_op("%r_sg_col"), vreg_op(stage)]));
        if self.at > 0 {
            body.emit(Line::scalar(Alu::AddU32, "%r_sg_col", [vreg_op("%r_sg_col"), imm(self.at as u64)]));
        }
        body.emit(Line::scalar(Alu::MovU32, "%r_sg_left", [imm(0)]));
        body.emit(Line::Label(format!("L_WORD_{tag}")));
        body.push(format!("ld.shared.b32 %r_sg_w1, {};", at("%r_sg_slot", self.raw + 4)));
        body.emit(Line::scalar(Alu::ShfRB32, "%r_sg_o0", [vreg_op("%r_sg_w0"), vreg_op("%r_sg_w1"), vreg_op("%r_sg_bits")]));
        body.emit(Line::scalar(Alu::MovB32, "%r_sg_w0", [vreg_op("%r_sg_w1")]));
        if elem_bytes == 4 {
            body.emit(Line::scalar(Alu::SetpNanF32, "%p_sg_nan", [vreg_op("%r_sg_o0"), vreg_op("%r_sg_o0")]));
            body.emit(Line::guarded("%p_sg_nan", true, Typed::Scalar { op: Alu::AddU32, dst: "%r_sg_o0".into(), srcs: vec![vreg_op("%r_sg_o0"), imm(4096)] }));
            body.emit(Line::guarded("%p_sg_nan", true, Typed::Scalar { op: Alu::AndB32, dst: "%r_sg_o0".into(), srcs: vec![vreg_op("%r_sg_o0"), ins::Operand::Imm(ins::Imm::Hex(0xFFFFE000))] }));
        }
        for element in 0..4 / elem_bytes {
            body.emit(Line::scalar(Alu::MovU32, "%r_sg_place", [vreg_op("%r_sg_col")]));
            emit_tma_swizzle(body, "%r_sg_place", "%r_sg_tmp", place.swizzle);
            if element > 0 {
                body.emit(Line::scalar(Alu::ShrU32, "%r_sg_o0", [vreg_op("%r_sg_o0"), imm((8 * elem_bytes) as u64)]));
            }
            body.push(format!("st.shared.u{} [%r_sg_place], %r_sg_o0;", 8 * elem_bytes));
            body.emit(Line::scalar(Alu::AddU32, "%r_sg_col", [vreg_op("%r_sg_col"), imm((place.atom_bytes) as u64)]));
        }
        body.emit(Line::scalar(Alu::AddU32, "%r_sg_slot", [vreg_op("%r_sg_slot"), imm(4)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_sg_left", [vreg_op("%r_sg_left"), imm(4)]));
        body.emit(Line::scalar(Alu::SetpLtU32, "%p_sg_ok", [vreg_op("%r_sg_left"), imm(self.row_bytes as u64)]));
        body.emit(Line::guarded("%p_sg_ok", false, Typed::Bra { target: format!("L_WORD_{tag}") }));
        self.emit_row_done(body, settle_threads);
    }
}

/// A GEMM's operands read through programs (`hooked::Hooks`), as staging reads them: A's sides spanning the rows
/// in `rows.0`, B's those in `rows.1`, each by its group where grouped (`groups`): A's the call's group, whose
/// rows it holds, B's the bank's matrix the group multiplies (`grouped::bank_group`), whose words and sides it
/// reads where they lie; computing as `accurate` asks.
pub(crate) fn staged_reads<'a>(
    hooks: Hooks<'a>,
    rows: (&'a str, &'a str),
    groups: Option<(&'a str, &'a str)>,
    accurate: bool,
) -> (Option<StagedRead<'a>>, Option<StagedRead<'a>>) {
    let staged = |read: Option<Read<'a>>, role: Role, rows: &'a str, group: Option<&'a str>| {
        read.map(|read| StagedRead {
            stored: read.stored,
            hooked: Hooked::of(read.program, role),
            rows,
            group,
            accurate,
            routed_rows: false,
        })
    };
    (
        staged(hooks.a, Role::A, rows.0, groups.map(|(call, _)| call)),
        staged(hooks.b, Role::B, rows.1, groups.map(|(_, bank)| bank)),
    )
}

/// The registers an `mma.sync` kernel reading an operand through its program uses (`emit_read_fragment`):
/// staging's own and those it reads through programs with.
pub(crate) fn with_tile_read_registers(kernels: Vec<PtxRegDecl>) -> Vec<PtxRegDecl> {
    with_read_registers(with_staging_registers(kernels), 1)
}

/// The lanes `lanes` of an operand's program read at depth `depth` of row `row` of `rows_k`'s K (`.u32`
/// registers; `base` the operand's address, `.u64`): its element widened to FP32 (`lanes[0]`), or each stream's
/// code of its packed words (`Packing`), one lane each.
pub(crate) fn emit_read_lanes(
    body: &mut Vec<String>,
    stored: Stored,
    base: &str,
    (row, k): (&str, &str),
    depth: &str,
    lanes: &[&str],
) {
    match stored {
        Stored::Elements(stored) => {
            let bytes = element_bytes(stored);
            body.push(format!("mul.wide.u32 %rd_sg_off, {row}, {k};"));
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_sg_at", [vreg_op(depth)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_sg_off", [vreg_op("%rd_sg_off"), vreg_op("%rd_sg_at")]));
            body.emit(Line::scalar(Alu::MulLoU64, "%rd_sg_off", [vreg_op("%rd_sg_off"), imm(bytes as u64)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_sg_at", [vreg_op(base), vreg_op("%rd_sg_off")]));
            match element_type(stored) {
                Some(dtype) => emit_load(body, dtype, "%rd_sg_at", lanes[0]),
                None => defect(body, "a GEMM operand read through a program lies as packed elements"),
            }
        }
        Stored::SignedI8 => {
            body.push(format!("mul.wide.u32 %rd_sg_off, {row}, {k};"));
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_sg_at", [vreg_op(depth)]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_sg_off", [vreg_op("%rd_sg_off"), vreg_op("%rd_sg_at")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_sg_at", [vreg_op(base), vreg_op("%rd_sg_off")]));
            emit_load_s8_in(body, ins::Space::Global, "%rd_sg_at", lanes[0]);
        }
        Stored::Packed(packing) => {
            // Its row's words, `K / group * words` of them; each stream's word and code at the depth.
            // Whole groups first: K is a whole number of them (`Stored::depth_rule`).
            body.push(format!("div.u32 %r_sg_gw, {k}, {};", packing.group));
            body.emit(Line::scalar(Alu::MulLoU32, "%r_sg_gw", [vreg_op("%r_sg_gw"), imm((packing.words) as u64)]));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_sg_off", [vreg_op(&row), vreg_op("%r_sg_gw")]));
            body.emit(Line::scalar(Alu::DivU32, "%r_sg_gw", [vreg_op(depth), imm((packing.group) as u64)]));
            body.emit(Line::scalar(Alu::MulLoU32, "%r_sg_gw", [vreg_op("%r_sg_gw"), imm((packing.words) as u64)]));
            body.emit(Line::scalar(Alu::RemU32, "%r_sg_in", [vreg_op(depth), imm((packing.group) as u64)]));
            for (lane, plane) in lanes.iter().zip(packing.planes()) {
                emit_plane_code(body, plane, lane, |body| {
                    body.emit(Line::scalar(Alu::CvtU64U32, "%rd_sg_at", [vreg_op("%r_sg_wi")]));
                    body.emit(Line::scalar(Alu::AddU64, "%rd_sg_at", [vreg_op("%rd_sg_off"), vreg_op("%rd_sg_at")]));
                    body.emit(Line::scalar(Alu::ShlB64, "%rd_sg_at", [vreg_op("%rd_sg_at"), imm(2)]));
                    body.emit(Line::scalar(Alu::AddU64, "%rd_sg_at", [vreg_op(base), vreg_op("%rd_sg_at")]));
                    body.emit(Line::instruction(Typed::Load { space: ins::Space::Global, ty: PtxTy::U32, dst: vec![lane.to_string().into()], addr: ins::Addr::from("%rd_sg_at") }));
                });
            }
        }
    }
}

/// `lane`, the code of `plane` (`hooked::Plane`) at depth `%r_sg_in` of its group, whose first word is `%r_sg_gw`:
/// its word's index in `%r_sg_wi` (`offset + (in / block) * words + in % words`), which `load` loads into `lane`,
/// then the code `(in % block) / words` of it.
fn emit_plane_code(body: &mut Vec<String>, plane: Plane, lane: &str, load: impl FnOnce(&mut Vec<String>)) {
    let (block, words) = (plane.block(), u32::from(plane.words));
    body.emit(Line::scalar(Alu::DivU32, "%r_sg_wi", [vreg_op("%r_sg_in"), imm(block as u64)]));
    body.emit(Line::scalar(Alu::MadLoU32, "%r_sg_wi", [vreg_op("%r_sg_wi"), imm(words as u64), vreg_op("%r_sg_gw")]));
    body.emit(Line::scalar(Alu::RemU32, "%r_sg_sh", [vreg_op("%r_sg_in"), imm(words as u64)]));
    body.emit(Line::scalar(Alu::AddU32, "%r_sg_wi", [vreg_op("%r_sg_wi"), vreg_op("%r_sg_sh")]));
    body.emit(Line::scalar(Alu::AddU32, "%r_sg_wi", [vreg_op("%r_sg_wi"), imm(plane.offset as u64)]));
    load(body);
    body.emit(Line::scalar(Alu::RemU32, "%r_sg_sh", [vreg_op("%r_sg_in"), imm(block as u64)]));
    body.emit(Line::scalar(Alu::DivU32, "%r_sg_sh", [vreg_op("%r_sg_sh"), imm(words as u64)]));
    body.emit(Line::scalar(Alu::MulLoU32, "%r_sg_sh", [vreg_op("%r_sg_sh"), imm((plane.bits) as u64)]));
    body.emit(Line::scalar(Alu::ShrU32, lane, [vreg_op(lane), vreg_op("%r_sg_sh")]));
    if plane.bits < 32 {
        body.emit(Line::scalar(Alu::AndB32, lane, [vreg_op(lane), imm(((1_u32 << plane.bits) - 1) as u64)]));
    }
}

/// The word of a packed row's step, counted from its first group's first word, and the bit at which `plane`'s
/// code of the step's depth `depth` lies, the step starting at a group: `emit_plane_code`'s place, fixed.
fn fixed_code(packing: Packing, plane: Plane, depth: u32) -> (u32, u32) {
    let (block, words) = (plane.block(), u32::from(plane.words));
    let within = depth % packing.group;
    let word = depth / packing.group * packing.words + u32::from(plane.offset) + within / block * words + within % words;
    (word, within % block / words * u32::from(plane.bits))
}

/// A read program that makes each element an E2M1 code times `scale` (`scaled_e2m1`), whether `hw`
/// (`cvt.rn.f16x2.e2m1x2` + `2^112` lift) is selected for BOTH scale lift and nibble unpack (contiguous
/// single-word 4-bit stream on a target with HW E2M1), and whether `scale` has enough headroom (`raised`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct ScaledE2m1 {
    pub(crate) scale: Value,
    pub(crate) raised: bool,
    pub(crate) hw: bool,
}

/// Shared lowering decision for [`StagedRows::emit_settle_packed`] (used by both the PTX emitter
/// and `cost.rs` staging pricing).
#[derive(Debug, Clone, Copy)]
pub(crate) struct SettlePackedPlan {
    pub(crate) fixed: bool,
    pub(crate) reuse_group: bool,
    pub(crate) scaled: Option<ScaledE2m1>,
}

/// Derives `emit_settle_packed`'s fixed-word, group-scale reuse, and `scaled_e2m1` decisions along
/// with the per-piece held mask.
pub(crate) fn settle_packed_plan(
    program: &Program,
    packing: Packing,
    placed: MmaDType,
    depths: u32,
    hw_e2m1: bool,
) -> (SettlePackedPlan, Vec<bool>) {
    let elements = 16 / element_bytes(placed);
    let group = packing.group;
    let fixed = depths.is_multiple_of(group) && group.is_multiple_of(elements);
    let hooked = Hooked::of(program, Role::A);
    let held = hooked.held(Run { along: Coordinate::Col, length: elements as u16 });
    let reuse_group = fixed
        && group > elements
        && hooked.held(Run { along: Coordinate::Col, length: group as u16 }) == held;
    let scaled = if fixed && placed == MmaDType::Bf16 {
        scaled_e2m1(program, packing, &held, hw_e2m1)
    } else {
        None
    };
    (SettlePackedPlan { fixed, reuse_group, scaled }, held)
}

/// Whether [`StagedRows::emit_settle_packed`] distributes `(row, group)` work items across all
/// settling threads instead of assigning whole rows (shared with `cost.rs`).
pub(crate) const fn settle_packed_distributes_groups(
    plan: SettlePackedPlan,
    group: u32,
    placed_bytes: u32,
    atom_bytes: u32,
) -> bool {
    let group_bytes = group.saturating_mul(placed_bytes);
    plan.fixed
        && plan.reuse_group
        && group_bytes > 0
        && group_bytes.is_power_of_two()
        && group_bytes <= atom_bytes
        && atom_bytes.is_multiple_of(group_bytes)
}

/// Work-item count scheduled across `settle_threads` by [`StagedRows::emit_settle_packed`]
/// (shared with `cost.rs` SIMD lane predication).
pub(crate) const fn settle_packed_items(
    rows: u32,
    depths: u32,
    group: u32,
    placed_bytes: u32,
    atom_bytes: u32,
    plan: SettlePackedPlan,
) -> u32 {
    let items = if settle_packed_distributes_groups(plan, group, placed_bytes, atom_bytes) && group > 0 {
        rows.saturating_mul(depths / group)
    } else {
        rows
    };
    if items == 0 { 1 } else { items }
}

/// Whether `program`, read over `packing`'s one stream of 4-bit codes, makes each element its code's E2M1 value
/// (`Program::is_e2m1`) times a value its column holds (`held`) that BF16 holds exactly with every product
/// (`Program::bf16_headroom`): an element so is that product rounded once to BF16, which BF16 pairs make two an
/// instruction exactly.
fn scaled_e2m1(program: &Program, packing: Packing, held: &[bool], supports_hw_e2m1: bool) -> Option<ScaledE2m1> {
    let [Some(Plane { bits: 4, words, .. }), None] = packing.planes else { return None };
    let [output] = program.outputs() else { return None };
    let Node::Binary(Binary::Mul, a, b) = program.nodes()[output.value.index()] else { return None };
    let scale = match (program.is_e2m1(a, 0), program.is_e2m1(b, 0)) {
        (true, false) => b,
        (false, true) => a,
        _ => return None,
    };
    // Hardware `cvt.rn.f16x2.e2m1x2` unpacks 8 consecutive nibbles from one 32-bit word (`words == 1`);
    // interleaved word layouts (`words > 1`) select software unpack + `2^126` lift together so both agree.
    let hw = supports_hw_e2m1 && words == 1;
    let min_headroom = if hw { 112 } else { 126 };
    let headroom = program.bf16_headroom(scale).filter(|_| held[scale.index()] && program.lanes() == 1)?;
    Some(ScaledE2m1 { scale, raised: headroom >= min_headroom, hw })
}

/// The BF16 pair `emit_scaled_e2m1` lifts by once a kernel where the scale cannot absorb `2^112`
/// (`scaled.hw`) or `2^126` directly (`%r_sg_pz` is selected per group with `%r_sg_ps`).
fn emit_e2m1_constants(body: &mut Vec<String>, scaled: ScaledE2m1) {
    if !scaled.raised {
        let k_const = if scaled.hw { 0x77807780 } else { 0x7E807E80 };
        body.emit(Line::scalar(Alu::MovB32, "%r_sg_pk", [ins::Operand::Imm(ins::Imm::Hex(k_const))]));
    }
}

/// Preloads `%r_sg_ps` (packed BF16x2 scale, zeroed when `!%p_sg_kin`) and `%r_sg_pz` (`-0.0` when
/// `%p_sg_kin` to preserve signed zero, `+0.0` otherwise so `fma.rn.bf16x2(finite, +0.0, +0.0) == +0.0`
/// bit-exactly with zero per-pair `selp.b32`).
fn emit_scaled_e2m1_scale(body: &mut Vec<String>, scale: &str, scaled: ScaledE2m1) {
    if scaled.raised {
        let lift = if scaled.hw { 0x77800000 } else { 0x7E800000 };
        body.emit(Line::scalar(Alu::MulF32, "%f_sg_e0", [vreg_op(scale), ins::Operand::Imm(ins::Imm::F32(lift))]));
        body.emit(Line::scalar(Alu::CvtBf16x2F32, "%r_sg_ps", [vreg_op("%f_sg_e0"), vreg_op("%f_sg_e0")]));
    } else {
        body.emit(Line::scalar(Alu::CvtBf16x2F32, "%r_sg_ps", [vreg_op(scale), vreg_op(scale)]));
    }
    body.emit(Line::scalar(Alu::SelpB32, "%r_sg_ps", [vreg_op("%r_sg_ps"), imm(0), vreg_op("%p_sg_kin")]));
    body.emit(Line::scalar(Alu::SelpB32, "%r_sg_pz", [ins::Operand::Imm(ins::Imm::Hex(0x80008000)), imm(0), vreg_op("%p_sg_kin")]));
}

fn emit_scaled_e2m1_fma(body: &mut Vec<String>, dst: &str, src: &str, scaled: ScaledE2m1) {
    if scaled.raised {
        body.emit(Line::scalar(Alu::FmaBf16x2, dst, [vreg_op(src), vreg_op("%r_sg_ps"), vreg_op("%r_sg_pz")]));
    } else {
        body.emit(Line::scalar(Alu::FmaBf16x2, src, [vreg_op(src), vreg_op("%r_sg_pk"), vreg_op("%r_sg_pz")]));
        body.emit(Line::scalar(Alu::FmaBf16x2, dst, [vreg_op(src), vreg_op("%r_sg_ps"), vreg_op("%r_sg_pz")]));
    }
}

/// BF16 words `outs`, each two elements' E2M1 codes (`codes`, each element's word register and bit) times
/// `%r_sg_ps` (`emit_scaled_e2m1_scale`). On Blackwell contiguous streams (`scaled.hw`), uses
/// `cvt.rn.f16x2.e2m1x2` + exact `2^112` BF16x2 FMA; on Hopper/Ampere contiguous 8-nibble streams,
/// decodes 16-bit-strided pairs `(n0,n4),(n1,n5)` and `(n2,n6),(n3,n7)` in parallel and de-interleaves
/// with four `prmt.b32` (`0x5410`/`0x7632`), cutting 47 serial ops/word to 27 parallel ops/word.
fn emit_scaled_e2m1_codes(
    body: &mut Vec<String>,
    codes: &[(String, u32)],
    scaled: ScaledE2m1,
    outs: &[String],
) {
    let contiguous_8 = codes.len() == 8
        && outs.len() == 4
        && codes.iter().enumerate().all(|(i, (w, b))| *w == codes[0].0 && *b == (i as u32) * 4)
        && !outs.iter().any(|o| o == &codes[0].0);
    if scaled.hw {
        debug_assert!(contiguous_8);
        body.push(format!("mov.b32 {{%b8_sg0, %b8_sg1, %b8_sg2, %b8_sg3}}, {};", codes[0].0));
        for (j, out) in outs.iter().enumerate() {
            body.emit(Line::scalar(Alu::CvtF16x2E2m1x2, "%r_sg_pa", [vreg_op(&format!("%b8_sg{j}"))]));
            body.emit(Line::scalar(Alu::AndB32, "%r_sg_pb", [vreg_op("%r_sg_pa"), ins::Operand::Imm(ins::Imm::Hex(0x80008000))]));
            body.emit(Line::scalar(Alu::AndB32, "%r_sg_pa", [vreg_op("%r_sg_pa"), ins::Operand::Imm(ins::Imm::Hex(0x7FFF7FFF))]));
            body.emit(Line::scalar(Alu::ShrU32, "%r_sg_pa", [vreg_op("%r_sg_pa"), imm(3)]));
            body.emit(Line::scalar(Alu::OrB32, "%r_sg_pa", [vreg_op("%r_sg_pa"), vreg_op("%r_sg_pb")]));
            emit_scaled_e2m1_fma(body, out, "%r_sg_pa", scaled);
        }
        return;
    }
    if contiguous_8 {
        let w = &codes[0].0;
        let [o0, o1, o2, o3] = [&outs[0], &outs[1], &outs[2], &outs[3]];
        // Wave A: decode `(n0, n4)` -> `o1` and `(n1, n5)` -> `o3` concurrently, then permute into `o0, o2`.
        body.push(format!("shl.b32 {o0}, {w}, 12;"));
        body.push(format!("shl.b32 {o1}, {w}, 6;"));
        body.push(format!("shl.b32 %r_sg_pa, {w}, 8;"));
        body.push(format!("shl.b32 %r_sg_pb, {w}, 2;"));
        body.emit(Line::scalar(Alu::AndB32, &o0, [vreg_op(&o0), vreg_op("0x80008000")]));
        body.emit(Line::scalar(Alu::AndB32, &o1, [vreg_op(&o1), vreg_op("0x01C001C0")]));
        body.emit(Line::scalar(Alu::AndB32, "%r_sg_pa", [vreg_op("%r_sg_pa"), ins::Operand::Imm(ins::Imm::Hex(0x80008000))]));
        body.emit(Line::scalar(Alu::AndB32, "%r_sg_pb", [vreg_op("%r_sg_pb"), ins::Operand::Imm(ins::Imm::Hex(0x01C001C0))]));
        body.emit(Line::scalar(Alu::OrB32, &o1, [vreg_op(&o0), vreg_op(&o1)]));
        body.emit(Line::scalar(Alu::OrB32, "%r_sg_pa", [vreg_op("%r_sg_pa"), vreg_op("%r_sg_pb")]));
        emit_scaled_e2m1_fma(body, o1, o1, scaled);
        emit_scaled_e2m1_fma(body, o3, "%r_sg_pa", scaled);
        body.emit(Line::scalar(Alu::PrmtB32, &o0, [vreg_op(&o1), vreg_op(&o3), vreg_op("0x5410")]));
        body.emit(Line::scalar(Alu::PrmtB32, &o2, [vreg_op(&o1), vreg_op(&o3), vreg_op("0x7632")]));
        // Wave B: decode `(n2, n6)` -> `%r_sg_pa` and `(n3, n7)` -> `%r_sg_pb` concurrently, then permute into `o1, o3`.
        body.push(format!("shl.b32 %r_sg_pa, {w}, 4;"));
        body.push(format!("shr.u32 {o1}, {w}, 2;"));
        body.push(format!("and.b32 %r_sg_pb, {w}, 0x80008000;"));
        body.push(format!("shr.u32 {o3}, {w}, 6;"));
        body.emit(Line::scalar(Alu::AndB32, "%r_sg_pa", [vreg_op("%r_sg_pa"), ins::Operand::Imm(ins::Imm::Hex(0x80008000))]));
        body.emit(Line::scalar(Alu::AndB32, &o1, [vreg_op(&o1), vreg_op("0x01C001C0")]));
        body.emit(Line::scalar(Alu::AndB32, &o3, [vreg_op(&o3), vreg_op("0x01C001C0")]));
        body.emit(Line::scalar(Alu::OrB32, "%r_sg_pa", [vreg_op("%r_sg_pa"), vreg_op(&o1)]));
        body.emit(Line::scalar(Alu::OrB32, "%r_sg_pb", [vreg_op("%r_sg_pb"), vreg_op(&o3)]));
        emit_scaled_e2m1_fma(body, "%r_sg_pa", "%r_sg_pa", scaled);
        emit_scaled_e2m1_fma(body, "%r_sg_pb", "%r_sg_pb", scaled);
        body.emit(Line::scalar(Alu::PrmtB32, o1, [vreg_op("%r_sg_pa"), vreg_op("%r_sg_pb"), ins::Operand::Imm(ins::Imm::Hex(0x5410))]));
        body.emit(Line::scalar(Alu::PrmtB32, o3, [vreg_op("%r_sg_pa"), vreg_op("%r_sg_pb"), ins::Operand::Imm(ins::Imm::Hex(0x7632))]));
        return;
    }
    for ([(low, low_bit), (high, high_bit)], out) in codes.as_chunks::<2>().0.iter().zip(outs) {
        if low == high && *high_bit == *low_bit + 4 {
            let src = if *low_bit == 0 {
                low.as_str()
            } else {
                body.emit(Line::scalar(Alu::ShrU32, "%r_sg_pb", [vreg_op(&low), imm((*low_bit).into())]));
                "%r_sg_pb"
            };
            body.emit(Line::scalar(Alu::AndB32, "%r_sg_pa", [vreg_op(src), imm(15)]));
            body.emit(Line::scalar(Alu::ShlB32, "%r_sg_pb", [vreg_op(src), imm(12)]));
            body.emit(Line::scalar(Alu::AndB32, "%r_sg_pb", [vreg_op("%r_sg_pb"), ins::Operand::Imm(ins::Imm::Hex(0x000F0000))]));
            body.emit(Line::scalar(Alu::OrB32, "%r_sg_pa", [vreg_op("%r_sg_pa"), vreg_op("%r_sg_pb")]));
        } else {
            body.emit(Line::scalar(Alu::ShrU32, "%r_sg_pa", [vreg_op(&low), imm((*low_bit).into())]));
            body.emit(Line::scalar(Alu::AndB32, "%r_sg_pa", [vreg_op("%r_sg_pa"), imm(15)]));
            body.emit(Line::scalar(Alu::ShrU32, "%r_sg_pb", [vreg_op(&high), imm((*high_bit).into())]));
            body.emit(Line::scalar(Alu::AndB32, "%r_sg_pb", [vreg_op("%r_sg_pb"), imm(15)]));
            body.emit(Line::scalar(Alu::ShlB32, "%r_sg_pb", [vreg_op("%r_sg_pb"), imm(16)]));
            body.emit(Line::scalar(Alu::OrB32, "%r_sg_pa", [vreg_op("%r_sg_pa"), vreg_op("%r_sg_pb")]));
        }
        body.emit(Line::scalar(Alu::ShlB32, "%r_sg_pb", [vreg_op("%r_sg_pa"), imm(12)]));
        body.emit(Line::scalar(Alu::AndB32, "%r_sg_pb", [vreg_op("%r_sg_pb"), ins::Operand::Imm(ins::Imm::Hex(0x80008000))]));
        body.emit(Line::scalar(Alu::ShlB32, "%r_sg_pa", [vreg_op("%r_sg_pa"), imm(6)]));
        body.emit(Line::scalar(Alu::AndB32, "%r_sg_pa", [vreg_op("%r_sg_pa"), ins::Operand::Imm(ins::Imm::Hex(0x01C001C0))]));
        body.emit(Line::scalar(Alu::OrB32, "%r_sg_pa", [vreg_op("%r_sg_pa"), vreg_op("%r_sg_pb")]));
        emit_scaled_e2m1_fma(body, out, "%r_sg_pa", scaled);
    }
}

/// Where a tile of an operand read through its program lies once copied (`emit_issue_read_tile`), which the
/// products' fragments are made from (`emit_read_fragment`): in a stage at `raw` bytes past the stage's base,
/// each of its rows `row_bytes` long from the step's first depth (its first group's first word where packed).
#[derive(Debug, Clone, Copy)]
pub(crate) struct ReadTile {
    pub raw: u32,
    pub row_bytes: u32,
    /// The depths a step's tile holds.
    pub depths: u32,
}

impl ReadTile {
    /// Where `read`'s tile of `tile_k` depths lies: its copy as stored, each row `row_bytes` long from the step's first
    /// depth (its first group's first word where packed), at `region` bytes into its stage (`plan::gemm_stages`).
    pub(crate) fn of(read: Stored, tile_k: u32, region: u32) -> Self {
        Self { raw: region, row_bytes: read.raw().row_bytes(tile_k).unwrap_or(0), depths: tile_k }
    }
}

/// The copy of a tile of an operand read through its program into its raw rows (`ReadTile`) by `cp.async`, as the
/// stage's other operand is copied: `rows` rows from `base`, each `row_src`'s, of `k` depths; the step's first depth
/// in `k0` (`.u32` registers). A packed operand's rows are its words, the step's from its first group's on.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_issue_read_tile(
    body: &mut Vec<String>,
    stored: Stored,
    tile: ReadTile,
    rows: u32,
    threads: u32,
    sbase: &str,
    base: &str,
    (k, k0): (&str, &str),
    row_src: TileRowSource<'_>,
    tag: &str,
) {
    // The row's bytes as it lies (`%r_sg_rstride`) and the step's first byte within it (`%r_sg_rfirst`), and the
    // widest piece every row and step is made of where the 16-byte pieces do not fit: an element, or a word.
    let unit = match stored {
        Stored::Elements(dtype) => {
            let bytes = element_bytes(dtype);
            body.push(format!("mul.lo.u32 %r_sg_rstride, {k}, {bytes};"));
            body.emit(Line::scalar(Alu::MulLoU32, "%r_sg_rfirst", [vreg_op(k0), imm(bytes as u64)]));
            bytes
        }
        Stored::SignedI8 => {
            body.push(format!("mov.u32 %r_sg_rstride, {k};"));
            body.emit(Line::scalar(Alu::MovU32, "%r_sg_rfirst", [vreg_op(k0)]));
            1
        }
        Stored::Packed(packing) => {
            packing.emit_bytes_of(body, k, "%r_sg_rstride");
            packing.emit_bytes_of(body, k0, "%r_sg_rfirst");
            4
        }
    };
    emit_copy_rows(body, rows, (tile.row_bytes, unit), threads, (sbase, tile.raw), base, row_src, tag);
}

/// The copy of `rows` rows of `row_bytes` bytes each (a step's: the row's `%r_sg_rfirst` byte on, rows
/// `%r_sg_rstride` bytes apart) from `base` to `raw` bytes past `sbase`: by 16-byte `cp.async` where every piece
/// starts at a multiple of 16 bytes (rows a whole number of pieces long, and the operand, its stride and the step's
/// first byte on such a multiple), else `unit` bytes at a time (an element, or a packed row's word); each piece zero
/// past its row's bytes or where the operand has no such row (`row_src`), so a piece never spans two rows.
#[allow(clippy::too_many_arguments)]
fn emit_copy_rows(
    body: &mut Vec<String>,
    rows: u32,
    (row_bytes, unit): (u32, u32),
    threads: u32,
    (sbase, raw): (&str, u32),
    base: &str,
    row_src: TileRowSource<'_>,
    tag: &str,
) {
    let pieces = |body: &mut Vec<String>, piece: u32| {
        let total = rows * row_bytes;
        let per = threads * piece;
        for v in 0..total.div_ceil(per) {
            body.emit(Line::scalar(Alu::MadLoU32, "%r_off", [vreg_op("%r_tid"), imm(piece as u64), imm((v * per) as u64)]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_v", [vreg_op("%r_off"), imm(total as u64)]));
            body.emit(Line::guarded("%p_v", true, Typed::Bra { target: format!("L_RC{piece}_{tag}_{v}") }));
            body.emit(Line::scalar(Alu::DivU32, "%r_lr", [vreg_op("%r_off"), imm(row_bytes as u64)]));
            body.emit(Line::scalar(Alu::RemU32, "%r_lc", [vreg_op("%r_off"), imm(row_bytes as u64)]));
            body.emit(Line::scalar(Alu::AddU32, "%r_dst", [vreg_op(sbase), vreg_op("%r_off")]));
            if raw > 0 {
                body.push(format!("add.u32 %r_dst, %r_dst, {raw};"));
            }
            body.emit(Line::scalar(Alu::AddU32, "%r_lc", [vreg_op("%r_lc"), vreg_op("%r_sg_rfirst")]));
            body.emit(Line::scalar(Alu::SetpLtU32, "%p_k_in", [vreg_op("%r_lc"), vreg_op("%r_sg_rstride")]));
            // The row's buffer: the operand's, or a gated pair's values' own (`%rd_ep_ptr`, read before it is written).
            let row_base = emit_resolve_tile_row(body, row_src, "%r_lr", Some(base)).unwrap_or_default();
            body.emit(Line::scalar(Alu::SubU32, "%r_remk", [vreg_op("%r_sg_rstride"), vreg_op("%r_lc")]));
            body.emit(Line::scalar(Alu::MinU32, "%r_remk", [vreg_op("%r_remk"), imm(piece as u64)]));
            body.emit(Line::scalar(Alu::SelpU32, "%r_remk", [vreg_op("%r_remk"), imm(0), vreg_op("%p_r_in")]));
            body.emit(Line::scalar(Alu::MulWideU32, "%rd_ep_off", [vreg_op("%r_lr"), vreg_op("%r_sg_rstride")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ep_off", [vreg_op(&row_base), vreg_op("%rd_ep_off")]));
            body.emit(Line::scalar(Alu::CvtU64U32, "%rd_ep_ptr", [vreg_op("%r_lc")]));
            body.emit(Line::scalar(Alu::AddU64, "%rd_ep_ptr", [vreg_op("%rd_ep_off"), vreg_op("%rd_ep_ptr")]));
            if piece == 16 {
                cute::emit_cp_async(body, CopyAtom::CpAsync { bytes: 16, cache_global: true }, "%r_dst", "%rd_ep_ptr", Some("%r_remk"));
            } else {
                let (ty, held) = match piece {
                    1 => ("u8", "%r_sg_tmp"),
                    2 => ("u16", "%uh0"),
                    _ => ("u32", "%r_sg_tmp"),
                };
                body.emit(Line::scalar(Alu::SetpNeU32, "%p_v", [vreg_op("%r_remk"), imm(0)]));
                body.push(format!("mov.{} {held}, 0;", if piece == 2 { "u16" } else { "u32" }));
                body.push(format!("@%p_v ld.global.{ty} {held}, [%rd_ep_ptr];"));
                body.push(format!("st.shared.{ty} [%r_dst], {held};"));
            }
            body.emit(Line::Label(format!("L_RC{piece}_{tag}_{v}")));
        }
    };
    if row_bytes.is_multiple_of(16) {
        body.emit(Line::scalar(Alu::CvtU32U64, "%r_remk", [vreg_op(base)]));
        if let TileRowSource::SwigluHalves { up: Some(up), .. } = row_src {
            // The values' own buffer on a 16-byte multiple too.
            body.emit(Line::scalar(Alu::CvtU32U64, "%r_lr", [vreg_op(&up)]));
            body.emit(Line::scalar(Alu::OrB32, "%r_remk", [vreg_op("%r_remk"), vreg_op("%r_lr")]));
        }
        body.emit(Line::scalar(Alu::OrB32, "%r_remk", [vreg_op("%r_remk"), vreg_op("%r_sg_rstride")]));
        body.emit(Line::scalar(Alu::OrB32, "%r_remk", [vreg_op("%r_remk"), vreg_op("%r_sg_rfirst")]));
        body.emit(Line::scalar(Alu::AndB32, "%r_remk", [vreg_op("%r_remk"), imm(15)]));
        body.emit(Line::scalar(Alu::SetpNeU32, "%p_v", [vreg_op("%r_remk"), imm(0)]));
        body.emit(Line::guarded("%p_v", false, Typed::Bra { target: format!("L_RCU_{tag}") }));
        pieces(body, 16);
        body.emit(Line::instruction(Typed::Bra { target: format!("L_RCD_{tag}") }));
        body.emit(Line::Label(format!("L_RCU_{tag}")));
        pieces(body, unit);
        body.emit(Line::Label(format!("L_RCD_{tag}")));
    } else {
        pieces(body, unit);
    }
}

/// Which operand of `mma.sync` a fragment is of (`emit_read_fragment`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Fragment {
    /// A's `m16 x k`: four registers, rows `g` and `g + 8`.
    A,
    /// B's `k x n8`: two registers, row (its N) `g`.
    B,
}

/// A thread's `mma.sync` fragment (`regs`: A's four registers, B's two) of an operand read through its program, made
/// straight from the stage's copy of its tile as stored (`emit_issue_read_tile`, at `sbase`): no placed tile is stored
/// and read again. Lane `g * 4 + t`'s register `r` holds `4 / bytes` elements of the product's `placed` type at its
/// fragment row (A's `g + 8 (r & 1)`, B's `g`, past `rows`, the fragment's first tile row) and at depths
/// `k_step + h * 4 (4 / bytes) + t (4 / bytes) + i` of the stage's tile (`h` A's `r >> 1`, B's `r`), as the PTX
/// `mma.sync` fragments lay them; each element's lanes read where its copy lies (its element widened, or its codes of
/// its words), the program run at its row (as `row_src` resolves it) and depth, zero past K or where the operand has no
/// such row. K and the step's first depth are in `k` and `k0`.
/// Whether `emit_read_fragment` takes its fixed-word, column-held register path at depth step
/// `k_step` for an operand stored as `stored` inside a `tile_k`-deep stage.
pub(crate) fn fragment_read_step_fixed(
    stored: Stored,
    placed: MmaDType,
    tile_k: u32,
    k_step: u32,
) -> bool {
    let per_reg = 4 / element_bytes(placed);
    let half = 4 * per_reg;
    match stored {
        Stored::Packed(packing) => {
            let fits = |offset: u32| {
                packing
                    .planes()
                    .all(|plane| plane.words == 1 && offset % plane.block() + 4 * per_reg <= plane.block())
            };
            tile_k.is_multiple_of(packing.group)
                && packing.group.is_multiple_of(per_reg)
                && fits(k_step)
                && fits(k_step + half)
        }
        Stored::Elements(_) | Stored::SignedI8 => false,
    }
}

/// Whether every `mma.sync` K-subtile of a `tile_k`-deep stage takes the fixed-word path in
/// [`emit_read_fragment`].
pub(crate) fn fragment_read_is_fixed(stored: Stored, placed: MmaDType, tile_k: u32) -> bool {
    let mk = placed.mma_sync_k();
    tile_k >= mk
        && (0..tile_k / mk).all(|ks| fragment_read_step_fixed(stored, placed, tile_k, ks * mk))
}

/// Returns `Some(scaled)` when [`emit_read_fragment`] lowers `program` through its fused
/// `emit_scaled_e2m1_codes` pair path (`placed == Bf16`, fixed-word packed E2M1 stream).
pub(crate) fn fragment_read_scaled_e2m1(
    stored: Stored,
    placed: MmaDType,
    tile_k: u32,
    program: &Program,
    held: &[bool],
) -> Option<ScaledE2m1> {
    match stored {
        Stored::Packed(packing)
            if placed == MmaDType::Bf16 && fragment_read_is_fixed(stored, placed, tile_k) =>
        {
            scaled_e2m1(program, packing, held, false)
        }
        _ => None,
    }
}

/// Whether a fixed-step fragment row of `halves_per_row` half-steps shares one held-node
/// evaluation (`read.hooked.hold` + `emit_scaled_e2m1_scale`) across all halves belonging to
/// the same packing group (shared by [`emit_read_fragment`] and `cost.rs`).
pub(crate) fn fragment_read_group_hoist(
    stored: Stored,
    placed: MmaDType,
    fixed: bool,
    halves_per_row: u32,
    hooked: &Hooked<'_>,
    held: &[bool],
) -> bool {
    let half = 4 * (4 / element_bytes(placed));
    let span = halves_per_row * half;
    match stored {
        Stored::Packed(packing) if fixed && halves_per_row > 1 => {
            packing.group >= span
                && packing.group.is_multiple_of(span)
                && hooked.held(Run { along: Coordinate::Col, length: packing.group as u16 }) == held
        }
        _ => false,
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_read_fragment(
    body: &mut Vec<String>,
    read: StagedRead<'_>,
    tile: ReadTile,
    placed: MmaDType,
    operand: Fragment,
    (sbase, rows): (&str, &str),
    k_step: u32,
    (k, k0): (&str, &str),
    row_src: TileRowSource<'_>,
    regs: &[&str],
) {
    let per_reg = 4 / element_bytes(placed);
    let half = 4 * per_reg;
    let lanes: Vec<String> = match read.stored {
        Stored::Elements(_) | Stored::SignedI8 => vec!["%f_sg_e15".into()],
        Stored::Packed(packing) => (0..packing.planes().count()).map(|p| format!("%r_sg_code{p}")).collect(),
    };
    let lanes: Vec<&str> = lanes.iter().map(String::as_str).collect();
    // Where a step holds whole groups, a group whole registers, and each stream's word a quad of threads' depths of
    // a register's half-step (`words` one, its block past them), every register's codes lie at a word its step
    // fixes, read once, and at the thread's bit past the quad's first (`%r_fr_tsh*`); a register lies wholly within
    // K or past it, K a whole number of groups (`Hooks::admitted`). There a program making each element an E2M1
    // code times a value the register holds makes the register's pair in one instruction (`emit_scaled_e2m1`).
    let fixed = fragment_read_step_fixed(read.stored, placed, tile.depths, k_step);
    let held = read.hooked.held(Run { along: Coordinate::Col, length: per_reg as u16 });
    let scaled = match read.stored {
        Stored::Packed(packing) if fixed && placed == MmaDType::Bf16 => {
            scaled_e2m1(read.hooked.program, packing, &held, false)
        }
        _ => None,
    };
    body.push(format!("sub.u32 %r_sg_klast, {k}, 1;"));
    if let Stored::Packed(packing) = read.stored {
        body.push(format!("div.u32 %r_sg_g0, {k0}, {};", packing.group));
    }
    if let Some(scaled) = scaled {
        emit_e2m1_constants(body, scaled);
    }
    body.emit(Line::scalar(Alu::AndB32, "%r_fr_g", [vreg_op("%r_tid"), imm(31)]));
    body.emit(Line::scalar(Alu::AndB32, "%r_fr_t", [vreg_op("%r_fr_g"), imm(3)]));
    body.emit(Line::scalar(Alu::MulLoU32, "%r_fr_t", [vreg_op("%r_fr_t"), imm(per_reg.into())]));
    body.emit(Line::scalar(Alu::ShrU32, "%r_fr_g", [vreg_op("%r_fr_g"), imm(2)]));
    if let (true, Stored::Packed(packing)) = (fixed, read.stored) {
        for (p, plane) in packing.planes().enumerate() {
            body.emit(Line::scalar(Alu::MulLoU32, &format!("%r_fr_tsh{p}"), [vreg_op("%r_fr_t"), imm((plane.bits) as u64)]));
        }
    }
    // Each fragment row once: where its copy lies, its place in the operand, and whether it has one.
    let fragment_rows: u32 = match operand {
        Fragment::A => 2,
        Fragment::B => 1,
    };
    for j in 0..fragment_rows {
        body.emit(Line::scalar(Alu::AddU32, "%r_lr", [vreg_op(rows), vreg_op("%r_fr_g")]));
        if j > 0 {
            body.emit(Line::scalar(Alu::AddU32, "%r_lr", [vreg_op("%r_lr"), imm((8 * j) as u64)]));
        }
        body.emit(Line::scalar(Alu::MadLoU32, &format!("%r_fr_raw{j}"), [vreg_op("%r_lr"), imm(tile.row_bytes as u64), vreg_op(sbase)]));
        if tile.raw > 0 {
            body.emit(Line::scalar(Alu::AddU32, &format!("%r_fr_raw{j}"), [vreg_op(&format!("%r_fr_raw{j}")), imm((tile.raw) as u64)]));
        }
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_k_in", [vreg_op("%r_lr"), vreg_op("%r_lr")]));
        crate::codegen::gemm::epilogue::emit_resolve_tile_row_for_read(body, row_src, "%r_lr", read.routed_rows);
        body.emit(Line::scalar(Alu::MovU32, &format!("%r_fr_row{j}"), [vreg_op("%r_lr")]));
        body.emit(Line::scalar(Alu::SelpU32, &format!("%r_fr_in{j}"), [imm(1), imm(0), vreg_op("%p_r_in")]));
    }
    let halves_per_row = (regs.len() as u32) / fragment_rows;
    let group_hoist =
        fragment_read_group_hoist(read.stored, placed, fixed, halves_per_row, &read.hooked, &held);
    for j in 0..fragment_rows {
        body.emit(Line::scalar(Alu::MovU32, "%r_lr", [vreg_op(&format!("%r_fr_row{j}"))]));
        body.emit(Line::scalar(Alu::SetpNeU32, "%p_r_in", [vreg_op(&format!("%r_fr_in{j}")), imm(0)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_sg_rrow", [vreg_op(&format!("%r_fr_raw{j}"))]));
        let element = Element { row: "%r_lr", col: "%r_sg_kc", stored: "%r_lr", group: read.group, rows: read.rows, cols: k };
        let mut held_group: Option<u32> = None;
        for h in 0..halves_per_row {
            let r = match operand {
                Fragment::A => (h << 1) | j,
                Fragment::B => h,
            };
            let reg = regs[r as usize];
            if let (true, Stored::Packed(packing)) = (fixed, read.stored) {
                let offset = k_step + h * half;
                let grp = offset / packing.group;
                let reuse = group_hoist && held_group == Some(grp);
                if !reuse {
                    // The register's first depth clamped within K, where the nodes it holds read their sides, and whether
                    // the register (and its group, since `K % packing.group == 0`) lies within K and the operand has its row.
                    body.emit(Line::scalar(Alu::AddU32, "%r_sg_k0", [vreg_op("%r_fr_t"), imm(offset as u64)]));
                    body.emit(Line::scalar(Alu::AddU32, "%r_sg_kc", [vreg_op("%r_sg_k0"), vreg_op(k0)]));
                    body.push(format!("setp.lt.u32 %p_sg_kin, %r_sg_kc, {k};"));
                    body.emit(Line::scalar(Alu::AndPred, "%p_sg_kin", [vreg_op("%p_sg_kin"), vreg_op("%p_r_in")]));
                    body.emit(Line::scalar(Alu::MinU32, "%r_sg_kc", [vreg_op("%r_sg_kc"), vreg_op("%r_sg_klast")]));
                    read.hooked.hold(body, &lanes, element, read.accurate, &held);
                    if let Some(scaled) = scaled {
                        emit_scaled_e2m1_scale(body, &read.hooked.register(scaled.scale), scaled);
                    }
                    held_group = Some(grp);
                } else if scaled.is_none() {
                    body.emit(Line::scalar(Alu::AddU32, "%r_sg_k0", [vreg_op("%r_fr_t"), imm(offset as u64)]));
                }
                let mut codes: Vec<Vec<(String, u32)>> = vec![Vec::new(); per_reg as usize];
                for (p, plane) in packing.planes().enumerate() {
                    let (block, within) = (plane.block(), offset % packing.group);
                    let word = offset / packing.group * packing.words + u32::from(plane.offset) + within / block;
                    body.push(format!("ld.shared.b32 %r_sg_pw{p}, {};", at("%r_sg_rrow", 4 * word)));
                    body.emit(Line::scalar(Alu::ShrU32, &format!("%r_sg_pw{p}"), [vreg_op(&format!("%r_sg_pw{p}")), vreg_op(&format!("%r_fr_tsh{p}"))]));
                    for (i, streams) in (0..per_reg).zip(&mut codes) {
                        streams.push((format!("%r_sg_pw{p}"), (offset % block + i) * u32::from(plane.bits)));
                    }
                }
                if let Some(scaled) = scaled {
                    let codes: Vec<(String, u32)> = codes.into_iter().flat_map(|streams| streams.into_iter().take(1)).collect();
                    emit_scaled_e2m1_codes(body, &codes, scaled, &[(*reg).to_string()]);
                    continue;
                }
                for (i, streams) in (0..per_reg).zip(&codes) {
                    body.emit(Line::scalar(Alu::AddU32, "%r_sg_kc", [vreg_op("%r_sg_k0"), imm(i as u64)]));
                    body.emit(Line::scalar(Alu::AddU32, "%r_sg_kc", [vreg_op("%r_sg_kc"), vreg_op(k0)]));
                    body.emit(Line::scalar(Alu::MinU32, "%r_sg_kc", [vreg_op("%r_sg_kc"), vreg_op("%r_sg_klast")]));
                    for ((lane, plane), (word, shift)) in lanes.iter().zip(packing.planes()).zip(streams) {
                        body.emit(Line::scalar(Alu::ShrU32, &lane, [vreg_op(&word), imm((*shift).into())]));
                        if plane.bits < 32 {
                            body.emit(Line::scalar(Alu::AndB32, lane, [vreg_op(lane), imm(((1_u32 << plane.bits) - 1) as u64)]));
                        }
                    }
                    let made = read.hooked.element_held(body, &lanes, element, read.accurate, &held);
                    body.push(format!("selp.f32 %f_sg_e{i}, {made}, 0f00000000, %p_sg_kin;"));
                }
                emit_narrow_word(body, placed, 0, reg);
                continue;
            }
            for i in 0..per_reg {
                body.emit(Line::scalar(Alu::AddU32, "%r_sg_k0", [vreg_op("%r_fr_t"), imm((k_step + h * half + i) as u64)]));
                body.emit(Line::scalar(Alu::AddU32, "%r_sg_kc", [vreg_op("%r_sg_k0"), vreg_op(k0)]));
                body.push(format!("setp.lt.u32 %p_sg_kin, %r_sg_kc, {k};"));
                body.emit(Line::scalar(Alu::AndPred, "%p_sg_kin", [vreg_op("%p_sg_kin"), vreg_op("%p_r_in")]));
                body.emit(Line::scalar(Alu::MinU32, "%r_sg_kc", [vreg_op("%r_sg_kc"), vreg_op("%r_sg_klast")]));
                match read.stored {
                    Stored::Elements(stored) => {
                        let bytes = element_bytes(stored);
                        body.emit(Line::scalar(Alu::MadLoU32, "%r_sg_wi", [vreg_op("%r_sg_k0"), imm(bytes as u64), vreg_op("%r_sg_rrow")]));
                        match element_type(stored) {
                            Some(dtype) => emit_load_in(body, ins::Space::Shared, dtype, "%r_sg_wi", lanes[0]),
                            None => defect(body, "a GEMM operand read through a program lies as packed elements"),
                        }
                    }
                    Stored::SignedI8 => {
                        body.emit(Line::scalar(Alu::AddU32, "%r_sg_wi", [vreg_op("%r_sg_k0"), vreg_op("%r_sg_rrow")]));
                        emit_load_s8_in(body, ins::Space::Shared, "%r_sg_wi", lanes[0]);
                    }
                    Stored::Packed(packing) => {
                        // Past K, the step's first group's codes, which the rows hold (zero whatever they make).
                        body.emit(Line::scalar(Alu::MulLoU32, "%r_sg_kw", [vreg_op("%r_sg_g0"), imm((packing.group) as u64)]));
                        body.emit(Line::scalar(Alu::SelpU32, "%r_sg_kw", [vreg_op("%r_sg_kc"), vreg_op("%r_sg_kw"), vreg_op("%p_sg_kin")]));
                        body.emit(Line::scalar(Alu::DivU32, "%r_sg_gw", [vreg_op("%r_sg_kw"), imm((packing.group) as u64)]));
                        body.emit(Line::scalar(Alu::SubU32, "%r_sg_gw", [vreg_op("%r_sg_gw"), vreg_op("%r_sg_g0")]));
                        body.emit(Line::scalar(Alu::MulLoU32, "%r_sg_gw", [vreg_op("%r_sg_gw"), imm((packing.words) as u64)]));
                        body.emit(Line::scalar(Alu::RemU32, "%r_sg_in", [vreg_op("%r_sg_kw"), imm((packing.group) as u64)]));
                        for (lane, plane) in lanes.iter().zip(packing.planes()) {
                            emit_plane_code(body, plane, lane, |body| {
                                body.emit(Line::scalar(Alu::MadLoU32, "%r_sg_wi", [vreg_op("%r_sg_wi"), imm(4), vreg_op("%r_sg_rrow")]));
                                body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::B32, dst: vec![lane.to_string().into()], addr: ins::Addr::from("%r_sg_wi") }));
                            });
                        }
                    }
                }
                let made = read.hooked.element(body, &lanes, element, read.accurate);
                body.push(format!("selp.f32 %f_sg_e{i}, {made}, 0f00000000, %p_sg_kin;"));
            }
            emit_narrow_word(body, placed, 0, reg);
        }
    }
}

/// The element of `stored` at byte `offset` of the raw words `%r_sg_ro*`, widened to FP32 in `dst`.
fn emit_widen(body: &mut Vec<String>, stored: StoredElem, offset: u32, dst: &str) {
    let word = format!("%r_sg_ro{}", offset / 4);
    let shift = 8 * (offset % 4);
    let stored = match stored {
        StoredElem::SignedI8 => {
            let left = 24 - shift;
            if left == 0 {
                body.emit(Line::scalar(Alu::ShrS32, "%r_sg_pa", [vreg_op(&word), imm(24)]));
            } else {
                body.emit(Line::scalar(Alu::ShlB32, "%r_sg_pa", [vreg_op(&word), imm(left as u64)]));
                body.emit(Line::scalar(Alu::ShrS32, "%r_sg_pa", [vreg_op("%r_sg_pa"), imm(24)]));
            }
            body.emit(Line::scalar(Alu::CvtF32S32, dst, [vreg_op("%r_sg_pa")]));
            return;
        }
        StoredElem::Mma(dt) => dt,
    };
    match stored {
        MmaDType::Tf32 => body.emit(Line::scalar(Alu::MovB32, dst, [vreg_op(&word)])),
        MmaDType::Bf16 => {
            if shift == 0 {
                body.emit(Line::scalar(Alu::ShlB32, "%r_sg_tmp", [vreg_op(&word), imm(16)]));
            } else {
                body.emit(Line::scalar(Alu::AndB32, "%r_sg_tmp", [vreg_op(&word), ins::Operand::Imm(ins::Imm::Hex(0xFFFF0000))]));
            }
            body.emit(Line::scalar(Alu::MovB32, dst, [vreg_op("%r_sg_tmp")]));
        }
        MmaDType::F16 => {
            body.emit(Line::scalar(Alu::ShrU32, "%r_sg_tmp", [vreg_op(&word), imm(shift as u64)]));
            body.emit(Line::scalar(Alu::CvtU16U32, "%rs_sg_h0", [vreg_op("%r_sg_tmp")]));
            body.emit(Line::scalar(Alu::CvtF32F16, dst, [vreg_op("%rs_sg_h0")]));
        }
        MmaDType::F8E4M3 => {
            // The byte as the low half of a pair, widened to F16 and then to F32.
            body.emit(Line::scalar(Alu::ShrU32, "%r_sg_tmp", [vreg_op(&word), imm(shift as u64)]));
            body.emit(Line::scalar(Alu::AndB32, "%r_sg_tmp", [vreg_op("%r_sg_tmp"), imm(255)]));
            body.emit(Line::scalar(Alu::CvtU16U32, "%rs_sg_h0", [vreg_op("%r_sg_tmp")]));
            body.emit(Line::scalar(Alu::CvtF16x2E4m3x2, "%b_sg_pair", [vreg_op("%rs_sg_h0")]));
            body.emit(Line::instruction(Typed::Unpack { wide: false, dst: vec!["%rs_sg_h0".into(), "%rs_sg_h1".into()], src: "%b_sg_pair".into() }));
            body.emit(Line::scalar(Alu::CvtF32F16, dst, [vreg_op("%rs_sg_h0")]));
        }
        MmaDType::F8E5M2 => {
            // An E5M2 code is an F16's upper byte.
            body.emit(Line::scalar(Alu::ShrU32, "%r_sg_tmp", [vreg_op(&word), imm(shift as u64)]));
            body.emit(Line::scalar(Alu::AndB32, "%r_sg_tmp", [vreg_op("%r_sg_tmp"), imm(255)]));
            body.emit(Line::scalar(Alu::ShlB32, "%r_sg_tmp", [vreg_op("%r_sg_tmp"), imm(8)]));
            body.emit(Line::scalar(Alu::CvtU16U32, "%rs_sg_h0", [vreg_op("%r_sg_tmp")]));
            body.emit(Line::scalar(Alu::CvtF32F16, dst, [vreg_op("%rs_sg_h0")]));
        }
        MmaDType::NvFp4 | MmaDType::MxFp4 => {
            defect(body, "a GEMM operand read through a program lies as packed FP4 elements");
        }
    }
}

/// The `elements` FP32 elements `%f_sg_e*` narrowed to `placed`, as the four words `%r_sg_o*` of a column.
fn emit_narrow(body: &mut Vec<String>, placed: MmaDType, elements: u32) {
    let per_word = elements / 4;
    for j in 0..4 {
        emit_narrow_word(body, placed, j * per_word, &format!("%r_sg_o{j}"));
    }
}

/// The FP32 elements `%f_sg_e*` from `first` on that one word of `placed` holds, narrowed into `out`.
fn emit_narrow_word(body: &mut Vec<String>, placed: MmaDType, first: u32, out: &str) {
    let e = |i: u32| format!("%f_sg_e{}", first + i);
    match placed {
        // Round FP32 to nearest TF32 (RNA) before tensor cores truncate the low 13 bits.
        MmaDType::Tf32 => {
            let src = e(0);
            body.emit(Line::scalar(Alu::MovB32, out, [vreg_op(&src)]));
            body.emit(Line::scalar(Alu::SetpNanF32, "%p_sg_nan", [vreg_op(&src), vreg_op(&src)]));
            body.emit(Line::guarded("%p_sg_nan", true, Typed::Scalar { op: Alu::AddU32, dst: out.into(), srcs: vec![vreg_op(out), imm(4096)] }));
            body.emit(Line::guarded("%p_sg_nan", true, Typed::Scalar { op: Alu::AndB32, dst: out.into(), srcs: vec![vreg_op(out), ins::Operand::Imm(ins::Imm::Hex(0xFFFFE000))] }));
        }
        MmaDType::Bf16 | MmaDType::F16 => {
            let pair = if placed == MmaDType::Bf16 { "bf16x2" } else { "f16x2" };
            body.push(format!("cvt.rn.{pair}.f32 {out}, {}, {};", e(1), e(0)));
        }
        MmaDType::F8E4M3 => {
            body.push(format!("cvt.rn.satfinite.e4m3x2.f32 %rs_sg_h0, {}, {};", e(1), e(0)));
            body.push(format!("cvt.rn.satfinite.e4m3x2.f32 %rs_sg_h1, {}, {};", e(3), e(2)));
            body.emit(Line::instruction(Typed::Pack { wide: false, dst: out.into(), srcs: vec!["%rs_sg_h0".into(), "%rs_sg_h1".into()] }));
        }
        MmaDType::F8E5M2 => {
            crate::codegen::hooks::emit::emit_e5m2_nonsat_word(
                body,
                [&e(0), &e(1), &e(2), &e(3)],
                out,
            );
        }
        MmaDType::NvFp4 | MmaDType::MxFp4 => {
            defect(body, "a GEMM operand read through a program multiplies packed FP4 elements");
        }
    }
}

/// How a fetched operand gets to its place.
#[derive(Debug, Clone, Copy)]
enum Settle {
    Rows(Place),
    /// Its columns become the rows of the place.
    Transposed(Place),
}

/// The operands of a kernel that TMA cannot load.
#[derive(Debug, Clone)]
pub(crate) struct Staging<'a> {
    dtype: MmaDType,
    tile_k: u32,
    /// Registers with K and optional N where B lies N-minor.
    k: &'a str,
    n: Option<&'a str>,
    stages: u32,
    /// Whether TMA loads the other operand. It may only once the products have read the stage, and the rows of a step
    /// are fetched right after that. If all operands are fetched, that only takes a raw slot whose rows have moved on.
    beside_tma: bool,
    /// Where in a stage the next raw slot goes.
    raw: u32,
    /// Whether the target supports Blackwell hardware `cvt.rn.f16x2.e2m1x2` for packed NVFP4 settle.
    hw_e2m1: bool,
    /// Number of threads running `emit_moves` (`64` on Blackwell warps 6..7, `96` on Hopper warps 1..3).
    settle_threads: u32,
    operands: Vec<(StagedRows<'a>, Settle)>,
}

impl<'a> Staging<'a> {
    /// Nothing staged yet, in a ring of `stages` whose raw slots go from byte `raw` of each on.
    pub(crate) fn new(
        dtype: MmaDType,
        tile_k: u32,
        k: &'a str,
        n: Option<&'a str>,
        stages: u32,
        beside_tma: bool,
        raw: u32,
    ) -> Self {
        Self {
            dtype,
            tile_k,
            k,
            n,
            stages,
            beside_tma,
            raw,
            hw_e2m1: false,
            settle_threads: SETTLE_THREADS,
            operands: Vec::new(),
        }
    }

    /// Configures how many producer threads run settle (`HOPPER_SETTLE_THREADS` on Hopper warps 1..3).
    pub(crate) fn with_settle_threads(mut self, settle_threads: u32) -> Self {
        self.settle_threads = settle_threads;
        self
    }

    /// Sets whether packed NVFP4 settle uses hardware `cvt.rn.f16x2.e2m1x2` + `2^112` FMA
    /// (derived from `NvidiaTargetFacts::supports_fp4`).
    pub(crate) fn with_hw_e2m1(mut self, enabled: bool) -> Self {
        self.hw_e2m1 = enabled;
        self
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.operands.is_empty()
    }

    /// The operands of a kernel that runs one tile of `plan`, all K-minor: for each the register with its first row in
    /// the tile, that with how many it has, how many a tile has of it, and where they go in a stage. The `i`th's
    /// address is in `%rd_sg_base{i}` ([`emit_operand`](Self::emit_operand)). Nothing is staged where TMA loads them.
    pub(crate) fn of_tile(
        dtype: MmaDType,
        plan: GemmLaunchPlan,
        raw: u32,
        operands: &[(&'a str, &'a str, u32, u32)],
    ) -> Self {
        const BASES: [(&str, &str); 4] =
            [("%rd_sg_base0", "S0"), ("%rd_sg_base1", "S1"), ("%rd_sg_base2", "S2"), ("%rd_sg_base3", "S3")];
        let mut staging = Self::new(dtype, plan.tile_k, "%r_K", None, plan.stages, false, raw);
        if !plan.uses_tma {
            for (&(base_row, row_lim, rows, at), (base, tag)) in operands.iter().zip(BASES) {
                let source = TileRowSource::Direct { base_row, row_lim };
                staging.add_k_minor(base, source, rows, at, plan.swizzle, tag, None);
            }
        }
        staging
    }

    /// Loads parameter `tmap_{name}` to `%rd_tmap_{name}`, or where the operand is staged, as the `i`th, its address
    /// `p_{name}` to `%rd_sg_base{i}`.
    pub(crate) fn emit_operand(&self, body: &mut Vec<String>, i: usize, name: &str) {
        if self.is_empty() {
            body.emit(Line::scalar(Alu::MovU64, &format!("%rd_tmap_{name}"), [ins::Operand::Symbol(format!("tmap_{name}"))]));
            body.emit(Line::scalar(Alu::CvtaParamU64, &format!("%rd_tmap_{name}"), [vreg_op(&format!("%rd_tmap_{name}"))]));
        } else {
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec![format!("%rd_sg_base{i}").into()], addr: ins::Addr { base: ins::Operand::Symbol(format!("p_{name}")), offset: 0 } }));
            body.emit(Line::scalar(Alu::CvtaGlobalU64, &format!("%rd_sg_base{i}"), [vreg_op(&format!("%rd_sg_base{i}"))]));
        }
    }

    /// Arrivals that complete the barrier of a stage: one for all of its TMA loads, if any, and one for each thread
    /// that puts rows in their place.
    pub(crate) fn loaded_arrivals(&self, tma: bool) -> u32 {
        u32::from(tma) + if self.is_empty() { 0 } else { self.settle_threads }
    }

    /// Puts the address of the raw slots' barriers, `offset` bytes from `smem`, in `%r_raw_bars`, and those that say
    /// their rows have moved on, where the fetching warp waits for them, in `%r_moved_bars`.
    pub(crate) fn emit_bars(&self, body: &mut Vec<String>, smem: &str, offset: u32) {
        if !self.is_empty() {
            body.emit(Line::scalar(Alu::AddU32, "%r_raw_bars", [vreg_op(smem), imm(offset as u64)]));
        }
        if self.waits_for_slots() {
            body.emit(Line::scalar(Alu::AddU32, "%r_moved_bars", [vreg_op("%r_raw_bars"), imm((8 * self.stages) as u64)]));
        }
    }

    /// The raw slots' barriers as a staged ring's walks name them.
    pub(crate) fn raw_slots(&self) -> RawSlots<'static> {
        RawSlots { rows: "%r_raw_bars", moved: self.waits_for_slots().then_some("%r_moved_bars") }
    }

    /// The start of a single-tile Blackwell ring: past its stages in shared memory lie a barrier each that its operands
    /// came and that they were read, where its tensor memory begins, and the barrier of its last product, then the raw
    /// slots'. Warp 0 allocates the tensor memory and thread 0 initializes the barriers.
    pub(crate) fn emit_ring_start(&self, body: &mut Vec<String>, plan: GemmLaunchPlan) {
        let stages = plan.stages;
        let tma_bars = plan.stage_stride_bytes * stages;
        let mma_bars = tma_bars + stages * 8;
        let tmem_addr_off = mma_bars + stages * 8;
        body.emit(Line::scalar(Alu::MovU64, "%rd_smem", [ins::Operand::Symbol("smem_pool".into())]));
        body.emit(Line::scalar(Alu::CvtU32U64, "%r_smem", [vreg_op("%rd_smem")]));
        body.emit(Line::scalar(Alu::AddU32, "%r_tma_bars", [vreg_op("%r_smem"), imm(tma_bars as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_mma_bars", [vreg_op("%r_smem"), imm(mma_bars as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_taddr", [vreg_op("%r_smem"), imm(tmem_addr_off as u64)]));
        body.emit(Line::scalar(Alu::AddU32, "%r_done", [vreg_op("%r_smem"), imm((tmem_addr_off + 8) as u64)]));
        self.emit_bars(body, "%r_smem", tmem_addr_off + 16);
        let loaded = self.loaded_arrivals(plan.uses_tma);
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_w0", [vreg_op("%r_warp"), imm(0)]));
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_t0", [vreg_op("%r_tid"), imm(0)]));
        cute::emit_tmem_alloc(body, 1, "%p_w0", "L_ALLOC_DONE", "%r_taddr", plan.tmem_columns);
        body.emit(Line::guarded("%p_t0", true, Typed::Bra { target: "L_MBAR_DONE".into() }));
        for s in 0..stages {
            let off = s * 8;
            body.push(format!("mbarrier.init.shared::cta.b64 [%r_tma_bars + {off}], {loaded};"));
            body.emit(Line::instruction(Typed::MbarInit { addr: ins::Addr { base: vreg_op("%r_mma_bars"), offset: off as i64 }, arrivals: imm(1) }));
            self.emit_bar_init(body, s);
        }
        body.emit(Line::instruction(Typed::MbarInit { addr: ins::Addr::from("%r_done"), arrivals: imm(1) }));
        body.emit(Line::Label("L_MBAR_DONE".into()));
        body.emit(Line::instruction(Typed::ProxyFence { cluster: false }));
    }

    /// Initializes the barriers of raw slot `stage`: that its rows have come, and that they have moved on.
    pub(crate) fn begin_producer(&self, body: &mut Vec<String>, slots: u32, loaded: u32, readers: u32) {
        for slot in 0..slots {
            for (base, arrivals) in [("%r_full_bars", loaded), ("%r_empty_bars", readers)] {
                body.emit(Line::instruction(Typed::MbarInit {
                    addr: (base, slot * 8).into(), arrivals: imm(arrivals.into()),
                }));
            }
            self.emit_bar_init(body, slot);
        }
        body.emit(Line::Label("L_MBAR_DONE".into()));
        super::epilogue::emit_slot_release(body, true);
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_prod", [vreg_op("%r_wg"), imm(0)]));
        body.emit(Line::guarded("%p_prod", true, Typed::Bra { target: "L_CONSUMER".into() }));
    }

    pub(crate) fn emit_bar_init(&self, body: &mut Vec<String>, stage: u32) {
        if !self.is_empty() {
            body.emit(Line::instruction(Typed::MbarInit { addr: ins::Addr { base: vreg_op("%r_raw_bars"), offset: (8 * stage) as i64 }, arrivals: imm(FETCH_ARRIVALS as u64) }));
        }
        if self.waits_for_slots() {
            body.emit(Line::instruction(Typed::MbarInit { addr: ins::Addr { base: vreg_op("%r_raw_bars"), offset: (8 * (self.stages + stage)) as i64 }, arrivals: imm(self.settle_threads as u64) }));
        }
    }

    /// Bytes of the barriers [`emit_bars`](Self::emit_bars) lays from its offset on: each raw slot's that its rows
    /// have come, and that they have moved on where the fetching warp waits for that.
    pub(crate) fn bar_bytes(&self) -> u32 {
        8 * self.stages * (u32::from(!self.is_empty()) + u32::from(self.waits_for_slots()))
    }

    /// Whether the fetching warp waits for a raw slot to be free, and not for the products to have read the stage.
    pub(crate) fn waits_for_slots(&self) -> bool {
        !self.is_empty() && !self.beside_tma
    }

    /// Puts the barrier that says that the rows of the stage `%r_boff / 8` have moved on in `%r_sg_bar`.
    pub(crate) fn emit_slot_bar(&self, body: &mut Vec<String>) {
        body.emit(Line::scalar(Alu::AddU32, "%r_sg_bar", [vreg_op("%r_moved_bars"), vreg_op("%r_boff")]));
    }

    /// The kernel's registers, and those of staging if anything is staged.
    pub(crate) fn with_registers(&self, kernels: Vec<PtxRegDecl>) -> Vec<PtxRegDecl> {
        if self.is_empty() {
            return kernels;
        }
        // A bank of one word at least, where every operand read is packed.
        let words = self
            .operands
            .iter()
            .filter_map(|(rows, _)| rows.read)
            .map(|read| read_words(read.stored, self.dtype).max(1))
            .max();
        let mut kernels = kernels;
        if let Some(count) = self.operands.iter()
            .filter(|(rows, _)| rows.read.is_some_and(|r| matches!(r.stored, Stored::Packed(_))))
            .map(|(rows, _)| rows.row_bytes.div_ceil(4)).max()
        {
            kernels.push(PtxRegDecl::bank(PtxType::B32, "%r_sg_word", count));
        }
        match words {
            Some(words) => with_read_registers(with_staging_registers(kernels), words),
            None => with_staging_registers(kernels),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn add(
        &mut self,
        from: GlobalRows<'a>,
        rows: u32,
        inner: u32,
        at: u32,
        settle: Settle,
        tag: &'a str,
        (read, along): (Option<StagedRead<'a>>, Along),
    ) {
        // Rows read through a program lie in their raw slot as their own type (`plan::GemmReads`).
        let from = match read {
            Some(_) => GlobalRows { stride: "%r_sg_rstride", first: "%r_sg_rfirst", ..from },
            None => from,
        };
        let raw = read.map_or(RawOperand::Elements(self.dtype), |read| read.stored.raw());
        let row_bytes = raw.row_bytes(inner).unwrap_or(0);
        let placed_bytes = self.dtype.checked_tile_bytes(inner).unwrap_or(0);
        let staged = StagedRows { from, rows, row_bytes, placed_bytes, at, raw: self.raw, tag, read, along };
        self.operands.push((staged, settle));
        self.raw += raw_operand_bytes(raw, rows, inner).unwrap_or(0);
    }

    /// Adds an operand that lies K-minor, `rows` of it from address `base`, to go to byte `at` of a stage, read
    /// through its program where `read` gives one.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_k_minor(
        &mut self,
        base: &'a str,
        source: TileRowSource<'a>,
        rows: u32,
        at: u32,
        swizzle: SwizzleMode,
        tag: &'a str,
        read: Option<StagedRead<'a>>,
    ) {
        let from = GlobalRows { base, stride: "%r_sg_kstride", first: "%r_sg_kfirst", rows: source };
        let atom_bytes = stage_atom_bytes(self.dtype, swizzle, self.tile_k);
        let settle = Settle::Rows(Place { rows, atom_bytes, swizzle });
        self.add(from, rows, self.tile_k, at, settle, tag, (read, Along::K));
    }

    #[allow(clippy::too_many_arguments)]
    fn add_mn_minor_part(
        &mut self,
        base: &'a str,
        stride: &'a str,
        first: &'a str,
        total_columns: u32,
        width: u32,
        at: u32,
        mn_minor: Option<SwizzleMode>,
        k_minor: SwizzleMode,
        tag: &'a str,
        read_along: (Option<StagedRead<'a>>, Along),
    ) {
        let rows = TileRowSource::Direct { base_row: "%r_sg_krow", row_lim: self.k };
        let from = GlobalRows { base, stride, first, rows };
        let settle = if let Some(swizzle) = mn_minor {
            let atom_bytes = stage_atom_bytes(self.dtype, swizzle, width);
            Settle::Rows(Place { rows: self.tile_k, atom_bytes, swizzle })
        } else {
            let atom_bytes = stage_atom_bytes(self.dtype, k_minor, self.tile_k);
            Settle::Transposed(Place { rows: total_columns, atom_bytes, swizzle: k_minor })
        };
        self.add(from, self.tile_k, width, at, settle, tag, read_along);
    }

    /// Adds a B that lies N-minor, `columns` of it, in halves where `gated`. It goes to byte `at` of a stage with
    /// swizzle `n_minor`, or K-minor with `k_minor` where the tensor cores cannot read it as it is.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_n_minor(
        &mut self,
        (base, up): (&'a str, Option<&'a str>),
        columns: u32,
        gated: bool,
        at: u32,
        n_minor: Option<SwizzleMode>,
        k_minor: SwizzleMode,
        read: Option<StagedRead<'a>>,
    ) {
        let halves: &[(&'a str, &'a str)] = if gated {
            &[("%r_sg_nfirst", "NB"), ("%r_sg_nfirst_u", "NBU")]
        } else {
            &[("%r_sg_nfirst", "NB")]
        };
        let width = columns / halves.len() as u32;
        for (i, &(first, tag)) in halves.iter().enumerate() {
            // A gated pair's values from their own buffer (`up`) at the gates' own columns, else `half` on in B.
            let (base, first) = match up.filter(|_| i == 1) {
                Some(up) => (up, "%r_sg_nfirst"),
                None => (base, first),
            };
            let part_at = if n_minor.is_some() {
                let box_bytes = self.tile_k * self.dtype.checked_tile_bytes(width).unwrap_or(0);
                at + i as u32 * box_bytes
            } else {
                let atom_bytes = stage_atom_bytes(self.dtype, k_minor, self.tile_k);
                at + i as u32 * width * atom_bytes
            };
            self.add_mn_minor_part(
                base,
                "%r_sg_nstride",
                first,
                columns,
                width,
                part_at,
                n_minor,
                k_minor,
                tag,
                (read, Along::N { up: i == 1 }),
            );
        }
    }

    /// Works out what does not change between steps. K, M (where staged M-minor), and N (where
    /// staged N-minor) must be in their registers.
    pub(crate) fn emit_setup(&self, body: &mut Vec<String>) {
        if self.is_empty() {
            return;
        }
        let mut stride = |register: &str, elements: &str| {
            if self.dtype.is_block_scaled_fp4() {
                body.emit(Line::scalar(Alu::ShrU32, register, [vreg_op(elements), imm(1)]));
            } else {
                body.emit(Line::scalar(Alu::MulLoU32, &register, [vreg_op(elements), imm((self.elem_bytes()) as u64)]));
            }
        };
        stride("%r_sg_kstride", self.k);
        if let Some(n) = self.n {
            stride("%r_sg_nstride", n);
        }
    }

    fn elem_bytes(&self) -> u32 {
        self.dtype.checked_tile_bytes(2).unwrap_or(2) / 2
    }

    /// In the fetching warp: starts copying what step `step` needs to the stage at `stage`, whose number times 8 is in
    /// `%r_boff`, and arrives on the raw slot's barrier as the copies land, then once for the notes (`emit_copies`).
    pub(crate) fn emit_fetch(
        &self,
        body: &mut Vec<String>,
        step: &str,
        columns: (&str, &str),
        stage: &str,
        lane: &str,
    ) {
        self.emit_copies(body, step, columns, stage, lane);
        body.emit(Line::scalar(Alu::AddU32, "%r_sg_bar", [vreg_op("%r_raw_bars"), vreg_op("%r_boff")]));
        body.push("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%r_sg_bar];".into());
        body.emit(Line::instruction(Typed::MbarArrive { scope: ins::Scope::Cta, relaxed: false, addr: ins::Addr::from("%r_sg_bar"), expect_tx: None }));
    }

    /// In the fetching warp: starts copying what step `step` needs to the raw slot of the stage at `stage`, and writes
    /// its notes, synchronizing with nothing. `b_col` is the tile's first column of an N-minor B, and `half` how far on
    /// its other half is.
    pub(crate) fn emit_copies(
        &self,
        body: &mut Vec<String>,
        step: &str,
        (b_col, half): (&str, &str),
        stage: &str,
        lane: &str,
    ) {
        let row_bytes = self.dtype.checked_tile_bytes(self.tile_k).unwrap_or(0);
        body.emit(Line::scalar(Alu::MulLoU32, "%r_sg_kfirst", [vreg_op(step), imm(row_bytes as u64)]));
        if self.n.is_some() {
            body.emit(Line::scalar(Alu::MulLoU32, "%r_sg_krow", [vreg_op(step), imm(self.tile_k as u64)]));
            body.emit(Line::scalar(Alu::MulLoU32, "%r_sg_nfirst", [vreg_op(&b_col), imm((self.elem_bytes()) as u64)]));
            body.emit(Line::scalar(Alu::MadLoU32, "%r_sg_nfirst_u", [vreg_op(half), imm((self.elem_bytes()) as u64), vreg_op("%r_sg_nfirst")]));
        }
        for (rows, _) in &self.operands {
            if let Some(StagedRead { stored: Stored::Packed(packing), .. }) = rows.read {
                // A packed operand's rows: each `group` depths `words` words, a step's from its first group's on.
                packing.emit_bytes_of(body, self.k, "%r_sg_rstride");
                body.emit(Line::scalar(Alu::MulLoU32, "%r_sg_rfirst", [vreg_op(step), imm(self.tile_k as u64)]));
                packing.emit_bytes_of(body, "%r_sg_rfirst", "%r_sg_rfirst");
            } else if let Some(StagedRead { stored, .. }) = rows.read {
                // Strides and first bytes of rows lying as their own type, for this operand alone.
                let bytes = match stored {
                    Stored::Elements(dt) => element_bytes(dt),
                    Stored::SignedI8 => 1,
                    Stored::Packed(_) => unreachable!(),
                };
                match rows.along {
                    Along::K => {
                        body.emit(Line::scalar(Alu::MulLoU32, "%r_sg_rstride", [vreg_op(self.k), imm(bytes as u64)]));
                        body.emit(Line::scalar(Alu::MulLoU32, "%r_sg_rfirst", [vreg_op(step), imm((self.tile_k * bytes) as u64)]));
                    }
                    Along::N { up } => {
                        body.push(format!("mul.lo.u32 %r_sg_rstride, {}, {bytes};", self.n.unwrap_or(self.k)));
                        if up {
                            body.emit(Line::scalar(Alu::AddU32, "%r_sg_rfirst", [vreg_op(&b_col), vreg_op(half)]));
                            body.emit(Line::scalar(Alu::MulLoU32, "%r_sg_rfirst", [vreg_op("%r_sg_rfirst"), imm(bytes as u64)]));
                        } else {
                            body.emit(Line::scalar(Alu::MulLoU32, "%r_sg_rfirst", [vreg_op(&b_col), imm(bytes as u64)]));
                        }
                    }
                }
            }
            rows.emit_fetch(body, stage, lane);
        }
    }

    /// In [`SETTLE_THREADS`]: waits until the rows for a stage have come and the products have read it. The stage's number
    /// times 8 is in `%r_boff`, `parity` is that of the ring's laps from 0 on, and `read` has the address of the first
    /// barrier that says a stage has been read, by all of `scope`.
    pub(crate) fn emit_await(&self, body: &mut Vec<String>, parity: &str, read: &str, cluster: bool) {
        let spin = |body: &mut Vec<String>, label: &str, parity: &str, cluster| {
            crate::codegen::cute::schedule::builder::emit_mbar_wait(
                body, label, "%p_sg_ok", "%r_sg_bar", vreg_op(parity), cluster,
            );
        };
        body.emit(Line::scalar(Alu::AddU32, "%r_sg_bar", [vreg_op("%r_raw_bars"), vreg_op("%r_boff")]));
        spin(body, "L_ROWS_COME", parity, false);
        // Rows beside those TMA loads come only once the stage has been read.
        if self.waits_for_slots() {
            body.emit(Line::scalar(Alu::AddU32, "%r_sg_bar", [vreg_op(read), vreg_op("%r_boff")]));
            body.emit(Line::scalar(Alu::XorB32, "%r_sg_tmp", [vreg_op(parity), imm(1)]));
            spin(body, "L_STAGE_READ", "%r_sg_tmp", cluster);
        }
        // The tensor cores have read this stage; what follows writes it.
        body.emit(Line::instruction(Typed::ProxyFence { cluster: false }));
    }

    /// In [`SETTLE_THREADS`], once the rows for the stage at `stage` have come and the products have read the stage: moves
    /// the rows to their place, through their programs where read through one (at `coords`), shows them to the tensor
    /// cores, and gives the raw slot back. The stage's number times 8 is in `%r_boff`. The caller then arrives at the
    /// stage's barrier, each thread.
    pub(crate) fn emit_settle(&self, body: &mut Vec<String>, stage: &str, thread: &str, coords: Option<Coords<'_>>) {
        self.emit_moves(body, stage, thread, coords);
        body.emit(Line::instruction(Typed::ProxyFence { cluster: false }));
        if self.waits_for_slots() {
            self.emit_slot_bar(body);
            body.emit(Line::instruction(Typed::MbarArrive { scope: ins::Scope::Cta, relaxed: false, addr: ins::Addr::from("%r_sg_bar"), expect_tx: None }));
        }
    }

    /// In [`SETTLE_THREADS`]: moves the rows in the raw slot of the stage at `stage` to their place, through their
    /// programs where read through one (at `coords`), synchronizing with nothing.
    pub(crate) fn emit_moves(&self, body: &mut Vec<String>, stage: &str, thread: &str, coords: Option<Coords<'_>>) {
        for (rows, settle) in &self.operands {
            match (*settle, rows.read, coords) {
                (Settle::Rows(place), None, _) => {
                    rows.emit_settle(body, stage, thread, place, self.dtype == MmaDType::Tf32, self.settle_threads);
                }
                (Settle::Rows(place), Some(read), Some(coords)) => {
                    rows.emit_settle_read(
                        body, stage, thread, place, read, self.dtype, coords, self.k, self.hw_e2m1,
                        self.settle_threads,
                    );
                }
                // A kernel staging an operand read through a program names where its elements lie.
                (Settle::Rows(_), Some(_), None) => {
                    defect(body, "a GEMM operand read through a program, staged where no coordinates are given");
                }
                (Settle::Transposed(place), None, _) => {
                    rows.emit_transpose(body, stage, thread, place, self.elem_bytes(), self.settle_threads);
                }
                // A B the tensor cores read only as K-minor, which lies N-minor and is read through a program.
                (Settle::Transposed(_), Some(_), _) => defect(
                    body,
                    "a GEMM operand read through a program and transposed into its stage, which threads do not yet run",
                ),
            }
        }
    }
}

/// Shared test builder for canonical NVFP4 (`g<group_cols>`) E2M1 read hook programs across
/// `staging`, `cost`, and `gemm` witnesses.
#[cfg(test)]
pub(crate) fn test_nvfp4_read_program(
    group_cols: u16,
    grouped: bool,
    const_scale: Option<f32>,
    scale_mul: Option<f32>,
) -> Program {
    use crate::codegen::hooks::{Axis, Bits, Builder, Compare, Convert, Dtype, Index, Kind};
    let mut b = Builder::with_lanes(&[Kind::U32]).unwrap();
    let c = b.lane(0).unwrap();
    let seven = b.integer(7).unwrap();
    let mag = b.bits(Bits::And, c, seven).unwrap();
    let one = b.integer(1).unwrap();
    let exp = b.bits(Bits::Shr, mag, one).unwrap();
    let bias = b.integer(126).unwrap();
    let e_biased = b.bits(Bits::Add, exp, bias).unwrap();
    let sh23 = b.integer(23).unwrap();
    let hi = b.bits(Bits::Shl, e_biased, sh23).unwrap();
    let mant = b.bits(Bits::And, mag, one).unwrap();
    let sh22 = b.integer(22).unwrap();
    let lo = b.bits(Bits::Shl, mant, sh22).unwrap();
    let norm = b.bits(Bits::Or, hi, lo).unwrap();
    let zero = b.integer(0).unwrap();
    let half_bits = b.integer(0x3F00_0000).unwrap();
    let is_zero = b.compare(Compare::Eq, mag, zero).unwrap();
    let is_sub = b.compare(Compare::Le, mag, one).unwrap();
    let sub = b.select(is_zero, zero, half_bits).unwrap();
    let uns = b.select(is_sub, sub, norm).unwrap();
    let eight = b.integer(8).unwrap();
    let sbit = b.bits(Bits::And, c, eight).unwrap();
    let sh28 = b.integer(28).unwrap();
    let sgn = b.bits(Bits::Shl, sbit, sh28).unwrap();
    let bits = b.bits(Bits::Or, uns, sgn).unwrap();
    let val = b.convert(Convert::FromBits, bits).unwrap();
    let scale = match const_scale {
        Some(v) => b.constant(v).unwrap(),
        None => {
            let s = b
                .declare(
                    Dtype::F8E4M3,
                    Index { group: grouped, row: Axis::EACH, col: Axis::Block(group_cols) },
                )
                .unwrap();
            let raw = b.read(s).unwrap();
            match scale_mul {
                Some(by) => {
                    let k = b.constant(by).unwrap();
                    b.binary(Binary::Mul, raw, k).unwrap()
                }
                None => raw,
            }
        }
    };
    let out = b.binary(Binary::Mul, val, scale).unwrap();
    b.output(out, Dtype::Bf16).unwrap();
    b.finish().unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::ir::{KernelDirectives, PtxKernel, PtxModule, PtxParam, PtxParamKind};
    use crate::codegen::gemm::{
        GemmEpilogue, GemmEpilogueScales, GemmGatherMode, GemmKernelKind, GemmOutputDType, GemmPlanRequest,
        GemmReads, GemmScaleMode, GroupedGemmSpec, Stage4GemmSpec, derive_gemm_plan_for_layout, emit_grouped_gmm_ptx,
        emit_stage4_gemm_ptx,
    };
    use crate::codegen::legalize::{ProductPath, NvidiaTargetFacts};
    use crate::codegen::machine::launch::{
        ParamVal, bf16_bytes, bf16_to_f32, f32_to_bf16, read_f32s, run_ptx_grid, s32_bytes,
    };
    use rime_facts::TargetSm;

    /// Where TMA puts byte `column` of row `row` of an operand at byte `at` of a stage.
    fn tma_place(place: Place, at: u32, row: u32, column: u32) -> usize {
        let atom = place.atom_bytes;
        let flat = at + column / atom * place.rows * atom + row * atom + column % atom;
        (flat ^ ((flat >> 3) & place.swizzle.tma_xor_mask())) as usize
    }

    /// Bytes of a piece of 16 that lie before the operands here.
    const BEFORE: usize = 6;

    /// The byte of the stage that operands start at.
    const AT: u32 = 1024;

    /// Fetches and settles step `step` of what `staging` has, from `operand`, on 128 threads, and returns the first
    /// `bytes` of the stage, of which those before [`AT`] say nothing. The tile starts at row 32 of A, column 8 of B; `half` is where a gated B's other half is.
    fn stage(staging: &Staging<'_>, step: u32, half: u32, bytes: u32, operand: &[u8], rows: &[i32]) -> Vec<u8> {
        stage_at(staging, (step, half), bytes, operand, rows, (K, BEFORE))
    }

    /// `stage` of an operand `k` deep, `before` bytes into its buffer.
    fn stage_at(
        staging: &Staging<'_>,
        (step, half): (u32, u32),
        bytes: u32,
        operand: &[u8],
        rows: &[i32],
        (k, before): (u32, usize),
    ) -> Vec<u8> {
        let mut body: Vec<String> = Vec::new();
        for (register, name) in [("%rd_op", "p_op"), ("%rd_rows", "p_rows"), ("%rd_out", "p_out")] {
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U64, dst: vec![register.to_string().into()], addr: ins::Addr { base: ins::Operand::Symbol(name.to_string()), offset: 0 } }));
            body.emit(Line::scalar(Alu::CvtaGlobalU64, &register, [vreg_op(&register)]));
        }
        for (register, name) in [("%r_M", "p_m"), ("%r_N", "p_n"), ("%r_K", "p_k")] {
            body.emit(Line::instruction(Typed::Load { space: ins::Space::Param, ty: PtxTy::U32, dst: vec![register.to_string().into()], addr: ins::Addr { base: ins::Operand::Symbol(name.to_string()), offset: 0 } }));
        }
        body.emit(Line::scalar(Alu::MovU32, "%r_step", [imm(step as u64)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_half", [imm(half as u64)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_first", [imm(32)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_col", [imm(8)]));
        body.emit(Line::scalar(Alu::MovU32, "%r_tid", [ins::Operand::Special(ins::SpecialReg::Tid(ins::Axis::X))]));
        body.emit(Line::scalar(Alu::MovU32, "%r_boff", [imm(0)]));
        body.emit(Line::scalar(Alu::MovU64, "%rd_smem", [ins::Operand::Symbol("smem_pool".into())]));
        body.emit(Line::scalar(Alu::CvtU32U64, "%r_smem", [vreg_op("%rd_smem")]));
        staging.emit_setup(&mut body);
        staging.emit_bars(&mut body, "%r_smem", staging.raw);
        body.emit(Line::scalar(Alu::SetpEqU32, "%p_on", [vreg_op("%r_tid"), imm(0)]));
        body.emit(Line::guarded("%p_on", true, Typed::Bra { target: "L_INIT".into() }));
        staging.emit_bar_init(&mut body, 0);
        body.emit(Line::Label("L_INIT".into()));
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        let settle_base = 128 - staging.settle_threads;
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_on", [vreg_op("%r_tid"), imm(settle_base as u64)]));
        body.emit(Line::guarded("%p_on", false, Typed::Bra { target: "L_MOVE".into() }));
        if settle_base > FETCH_LANES {
            body.emit(Line::scalar(Alu::SetpGeU32, "%p_on", [vreg_op("%r_tid"), imm(FETCH_LANES as u64)]));
            body.emit(Line::guarded("%p_on", false, Typed::Bra { target: "L_DONE".into() }));
        }
        staging.emit_fetch(&mut body, "%r_step", ("%r_col", "%r_half"), "%r_smem", "%r_tid");
        body.emit(Line::instruction(Typed::Bra { target: "L_DONE".into() }));
        body.emit(Line::Label("L_MOVE".into()));
        body.emit(Line::instruction(Typed::MbarTryWait { scope: ins::Scope::Cta, pred: "%p_on".into(), addr: ins::Addr::from("%r_raw_bars"), parity: imm(0) }));
        body.emit(Line::guarded("%p_on", true, Typed::Bra { target: "L_MOVE".into() }));
        body.emit(Line::scalar(Alu::SubU32, "%r_sg_tid", [vreg_op("%r_tid"), imm(settle_base as u64)]));
        staging.emit_settle(&mut body, "%r_smem", "%r_sg_tid", Some(Coords { step: "%r_step", b_col: "%r_col", half: "%r_half" }));
        body.emit(Line::Label("L_DONE".into()));
        body.emit(Line::instruction(Typed::BarSync { id: 0, threads: None, aligned: true }));
        body.emit(Line::scalar(Alu::AddU32, "%r_at", [vreg_op("%r_tid"), imm(AT as u64)]));
        body.emit(Line::Label("L_COPY".into()));
        body.emit(Line::scalar(Alu::SetpGeU32, "%p_on", [vreg_op("%r_at"), imm(bytes as u64)]));
        body.emit(Line::guarded("%p_on", false, Typed::Bra { target: "L_END".into() }));
        body.emit(Line::scalar(Alu::AddU32, "%r_from", [vreg_op("%r_smem"), vreg_op("%r_at")]));
        body.emit(Line::instruction(Typed::Load { space: ins::Space::Shared, ty: PtxTy::U8, dst: vec!["%r_byte".into()], addr: ins::Addr::from("%r_from") }));
        body.emit(Line::scalar(Alu::CvtU64U32, "%rd_to", [vreg_op("%r_at")]));
        body.emit(Line::scalar(Alu::AddU64, "%rd_to", [vreg_op("%rd_out"), vreg_op("%rd_to")]));
        body.emit(Line::instruction(Typed::Store { space: ins::Space::Global, ty: PtxTy::U8, src: vec![vreg_op("%r_byte")], addr: ins::Addr::from("%rd_to") }));
        body.emit(Line::scalar(Alu::AddU32, "%r_at", [vreg_op("%r_at"), imm(128)]));
        body.emit(Line::instruction(Typed::Bra { target: "L_COPY".into() }));
        body.emit(Line::Label("L_END".into()));
        body.emit(Line::instruction(Typed::Ret));
        let pointer = |name: &str| PtxParam { name: name.into(), kind: PtxParamKind::Scalar(PtxType::U64) };
        let count = |name: &str| PtxParam { name: name.into(), kind: PtxParamKind::Scalar(PtxType::U32) };
        let registers = vec![
            PtxRegDecl::named(PtxType::Pred, &["%p_on"]),
            PtxRegDecl::named(
                PtxType::U32,
                &[
                    "%r_M", "%r_N", "%r_K", "%r_boff", "%r_step", "%r_half", "%r_first", "%r_col", "%r_tid", "%r_smem",
                    "%r_at", "%r_from", "%r_byte",
                ],
            ),
            PtxRegDecl::named(PtxType::U64, &["%rd_op", "%rd_rows", "%rd_out", "%rd_smem", "%rd_to"]),
        ];
        let kernel = PtxKernel {
            name: "stage_rows".into(),
            params: vec![
                pointer("p_op"), pointer("p_rows"), pointer("p_out"), count("p_m"), count("p_n"), count("p_k"),
            ],
            directives: KernelDirectives { reqntid: Some([128, 1, 1]), ..KernelDirectives::default() },
            extern_shared_sym: Some("smem_pool".into()),
            reg_decls: staging.with_registers(registers),
            body: body.into(),
        };
        // The registers an operand's program writes (`hooks::emit::declared`).
        let kernel = crate::codegen::hooks::emit::declared(kernel).unwrap();
        let module = PtxModule { ptx_version: (8, 6), target_sm: TargetSm::Sm90a, kernels: vec![kernel], mma_throughput: false };
        let gathered: Vec<u8> = rows.iter().flat_map(|row| row.to_le_bytes()).collect();
        let result = run_ptx_grid(
            &module.emit_text().unwrap(),
            [1, 1],
            128,
            staging.raw + 64,
            &[
                ("p_op", ParamVal::BufFrom(0, before)),
                ("p_rows", ParamVal::Buf(1)),
                ("p_out", ParamVal::Buf(2)),
                ("p_m", ParamVal::U32(M)),
                ("p_n", ParamVal::U32(N)),
                ("p_k", ParamVal::U32(k)),
            ],
            vec![[vec![0xAA; before].as_slice(), operand].concat(), gathered, vec![0xAA; bytes as usize]],
        );
        result.buffers[2].clone()
    }

    /// Extents no element type has whole pieces of 16 bytes in, but for 4 bits.
    const M: u32 = 90;
    const N: u32 = 74;
    const K: u32 = 82;

    /// `bytes` bytes, none of them 0, as 0 is what lies outside of an operand.
    fn operand(bytes: u32) -> Vec<u8> {
        (0..bytes).map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8 | 1).collect()
    }

    /// Rows that TMA cannot load end up where it would have put them, with zeros past the operand's ends.
    #[test]
    fn rows_lie_as_tma_puts_them() {
        let gathered: Vec<i32> = (0..M as i32).map(|i| [i * 7 % 90, -1, 90, 89 - i][(i % 4) as usize]).collect();
        let direct = TileRowSource::Direct { base_row: "%r_first", row_lim: "%r_M" };
        let gather = TileRowSource::Gathered {
            base_row: "%r_first",
            row_lim: "%r_M",
            gather_ptr: "%rd_rows",
            m_src: "%r_M",
        };
        // The gate is rows 0..45 and the values 45..90.
        let halves = TileRowSource::SwigluHalves { base_out_col: "%r_first", ldo: "45", up: None, warp_n: 32 };
        let row_of = |source: usize, row: u32| -> Option<u32> {
            let row = match source {
                0 => (32 + row < M).then_some(32 + row),
                1 => (32 + row < M).then(|| u32::try_from(gathered[32 + row as usize]).ok()).flatten(),
                _ => {
                    let out = 32 + row / 32 * 16 + row % 16;
                    (out < 45).then_some(out + if row % 32 < 16 { 0 } else { 45 })
                }
            };
            row.filter(|&row| row < M)
        };
        for (dtype, tile_k, swizzle) in [
            (MmaDType::Bf16, 64, SwizzleMode::B128),
            (MmaDType::Bf16, 64, SwizzleMode::B64),
            (MmaDType::Bf16, 16, SwizzleMode::B32),
            (MmaDType::Bf16, 64, SwizzleMode::None),
            (MmaDType::F8E4M3, 64, SwizzleMode::B64),
            (MmaDType::Tf32, 64, SwizzleMode::B128),
            (MmaDType::NvFp4, 64, SwizzleMode::B32),
        ] {
            let stride = dtype.checked_tile_bytes(K).unwrap();
            let row_bytes = dtype.checked_tile_bytes(tile_k).unwrap();
            let bytes = operand(M * stride);
            let expected: Vec<u8> = if dtype == MmaDType::Tf32 {
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .flat_map(|c| {
                        let w = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                        let r = if f32::from_bits(w).is_nan() { w } else { w.wrapping_add(4096) & 0xFFFF_E000 };
                        r.to_le_bytes()
                    })
                    .collect()
            } else {
                bytes.clone()
            };
            for (i, source) in [direct, gather, halves].into_iter().enumerate() {
                for (rows, step) in [(64, 0), (64, K / tile_k), (128, 0), (48, 0)] {
                    let at = AT;
                    let size = at + rows * row_bytes;
                    let mut staging = Staging::new(dtype, tile_k, "%r_K", None, 1, false, size);
                    staging.add_k_minor("%rd_op", source, rows, at, swizzle, "A", None);
                    let got = stage(&staging, step, 0, size, &bytes, &gathered);
                    let atom_bytes = stage_atom_bytes(dtype, swizzle, tile_k);
                    let place = Place { rows, atom_bytes, swizzle };
                    for row in 0..rows {
                        for column in 0..row_bytes {
                            let from = step * row_bytes + column;
                            let want = row_of(i, row)
                                .filter(|_| from < stride)
                                .map_or(0, |row| expected[(row * stride + from) as usize]);
                            assert_eq!(
                                got[tma_place(place, at, row, column)],
                                want,
                                "{dtype:?} {swizzle:?} source {i} rows {rows} step {step}: ({row}, {column})"
                            );
                        }
                    }
                }
            }
        }
    }

    /// Rows read through a program lie where TMA would have put the program's results, of the product's type, made
    /// from the operand's own type at each element's place, with zeros past K and for rows the operand does not have.
    #[test]
    fn rows_read_through_a_program_lie_as_its_results() {
        use crate::codegen::hooks::{Binary, Builder, Coordinate, Dtype};
        use crate::codegen::machine::launch::{f16_to_f32, f32_to_f16};

        // x * 2 + row / 4 + k / 8, of the product's type.
        let program = |placed: Dtype| {
            let mut b = Builder::new(1);
            let x = b.lane(0).unwrap();
            let two = b.constant(2.0).unwrap();
            let doubled = b.binary(Binary::Mul, x, two).unwrap();
            let row = b.coordinate(Coordinate::Row).unwrap();
            let quarter = b.constant(0.25).unwrap();
            let by_row = b.binary(Binary::Mul, row, quarter).unwrap();
            let col = b.coordinate(Coordinate::Col).unwrap();
            let eighth = b.constant(0.125).unwrap();
            let by_col = b.binary(Binary::Mul, col, eighth).unwrap();
            let sum = b.binary(Binary::Add, doubled, by_row).unwrap();
            let sum = b.binary(Binary::Add, sum, by_col).unwrap();
            b.output(sum, placed).unwrap();
            b.finish().unwrap()
        };
        let value = |i: u32| ((i * 7 % 13) as f32 - 6.0) * 0.5;
        let gathered: Vec<i32> = (0..M as i32).map(|i| [i * 7 % 90, -1, 90, 89 - i][(i % 4) as usize]).collect();
        let direct = TileRowSource::Direct { base_row: "%r_first", row_lim: "%r_M" };
        let gather = TileRowSource::Gathered { base_row: "%r_first", row_lim: "%r_M", gather_ptr: "%rd_rows", m_src: "%r_M" };
        let row_of = |source: usize, row: u32| -> Option<u32> {
            let row = if source == 0 {
                (32 + row < M).then_some(32 + row)
            } else {
                (32 + row < M).then(|| u32::try_from(gathered[32 + row as usize]).ok()).flatten()
            };
            row.filter(|&row| row < M)
        };
        for (stored, placed, tile_k, swizzle) in [
            (MmaDType::Tf32, MmaDType::Bf16, 64, SwizzleMode::B128),
            (MmaDType::Bf16, MmaDType::Bf16, 64, SwizzleMode::B64),
            (MmaDType::F16, MmaDType::Bf16, 32, SwizzleMode::None),
            (MmaDType::Tf32, MmaDType::F16, 64, SwizzleMode::B128),
        ] {
            let made = program(if placed == MmaDType::Bf16 { Dtype::Bf16 } else { Dtype::F16 });
            let bytes: Vec<u8> = (0..M * K)
                .flat_map(|i| match stored {
                    MmaDType::Tf32 => value(i).to_le_bytes().to_vec(),
                    MmaDType::Bf16 => f32_to_bf16(value(i)).to_le_bytes().to_vec(),
                    _ => f32_to_f16(value(i)).to_le_bytes().to_vec(),
                })
                .collect();
            let decode = |low: u8, high: u8| {
                let half = u16::from_le_bytes([low, high]);
                if placed == MmaDType::Bf16 { bf16_to_f32(half) } else { f16_to_f32(half) }
            };
            let round = |x: f32| if placed == MmaDType::Bf16 { bf16_to_f32(f32_to_bf16(x)) } else { f16_to_f32(f32_to_f16(x)) };
            for (i, source) in [direct, gather].into_iter().enumerate() {
                for (rows, step) in [(64, 0), (64, K / tile_k), (48, 1)] {
                    let row_bytes = placed.checked_tile_bytes(tile_k).unwrap();
                    let at = 1024;
                    let size = at + rows * row_bytes;
                    let mut staging = Staging::new(placed, tile_k, "%r_K", None, 1, false, size);
                    let read = StagedRead {
                        stored: Stored::Elements(stored),
                        hooked: Hooked::of(&made, Role::A),
                        rows: "%r_M",
                        group: None,
                        accurate: false,
                        routed_rows: false,
                    };
                    staging.add_k_minor("%rd_op", source, rows, at, swizzle, "A", Some(read));
                    let got = stage(&staging, step, 0, size, &bytes, &gathered);
                    let atom_bytes = stage_atom_bytes(placed, swizzle, tile_k);
                    let place = Place { rows, atom_bytes, swizzle };
                    for row in 0..rows {
                        for element in 0..tile_k {
                            let k = step * tile_k + element;
                            let want = row_of(i, row).filter(|_| k < K).map_or(0.0, |row| {
                                round(value(row * K + k) * 2.0 + row as f32 * 0.25 + k as f32 * 0.125)
                            });
                            let low = got[tma_place(place, at, row, 2 * element)];
                            let high = got[tma_place(place, at, row, 2 * element + 1)];
                            assert_eq!(
                                decode(low, high),
                                want,
                                "{stored:?} as {placed:?} {swizzle:?} source {i} rows {rows} step {step}: ({row}, {k})"
                            );
                        }
                    }
                }
            }
        }
    }

    /// Packed rows read through a program lie as its results from each depth's codes: BitNet's ternary weights, 2-bit
    /// codes sixteen a word, word `w` of a 256-deep group holding depth `16c + w` in its code `c`; and a lossless window's
    /// bytes and nibbles, two streams of a 128-deep group's 48 words (its bytes' two blocks, then its nibbles' one).
    /// Each operand is packed here from its codes by those definitions, and its rows' places are as `rows_lie_as_tma_puts_them`
    /// checks them, so the codes are what this checks.
    #[test]
    fn packed_rows_read_through_a_program_lie_as_its_codes() {
        use crate::codegen::gemm::hooked::{Packing, Plane};
        use crate::codegen::hooks::{Binary, Builder, Convert, Coordinate, Dtype, Kind};

        const DEPTH: u32 = 768;
        let ternary = Packing { group: 256, words: 16, planes: [Some(Plane { bits: 2, words: 16, offset: 0 }), None] };
        let window = Packing {
            group: 128,
            words: 48,
            planes: [Some(Plane { bits: 8, words: 16, offset: 0 }), Some(Plane { bits: 4, words: 16, offset: 32 })],
        };
        // Dew's NvFp4: eight codes a word in their depths' order, a 16-deep block two words.
        let nvfp4 = Packing { group: 16, words: 2, planes: [Some(Plane { bits: 4, words: 1, offset: 0 }), None] };
        // Bytes in groups of 96 depths, which steps of 64 start within: a step spans two groups.
        let bytes96 = Packing { group: 96, words: 24, planes: [Some(Plane { bits: 8, words: 1, offset: 0 }), None] };
        // Each stream's code at (row, depth), and the words that hold them.
        let code = |stream: u32, row: u32, depth: u32| -> u32 {
            let mixed = (row * DEPTH + depth).wrapping_mul(2_654_435_761) ^ (stream * 0x9E37);
            mixed >> 11
        };
        let packed = |packing: Packing| -> Vec<u8> {
            let row_words = DEPTH / packing.group * packing.words;
            let mut words = vec![0_u32; (M * row_words) as usize];
            for row in 0..M {
                for depth in 0..DEPTH {
                    let (group, within) = (depth / packing.group, depth % packing.group);
                    for (stream, plane) in packing.planes().enumerate() {
                        let (block, per) = (plane.block(), u32::from(plane.words));
                        // Block `within / block`'s word `within % per` holds the depth as its code `(within % block) / per`.
                        let word = group * packing.words + u32::from(plane.offset) + within / block * per + within % per;
                        let slot = (within % block) / per;
                        let mask = (1_u32 << plane.bits) - 1;
                        words[(row * row_words + word) as usize] |=
                            (code(stream as u32, row, depth) & mask) << (slot * u32::from(plane.bits));
                    }
                }
            }
            words.iter().flat_map(|word| word.to_le_bytes()).collect()
        };
        // first + second / 4 + row / 4 + k / 8 of the codes, of bf16.
        let program = |streams: usize| {
            let mut b = Builder::with_lanes(&vec![Kind::U32; streams]).unwrap();
            let first = b.lane(0).unwrap();
            let mut sum = b.convert(Convert::ToF32, first).unwrap();
            if streams == 2 {
                let second = b.lane(1).unwrap();
                let second = b.convert(Convert::ToF32, second).unwrap();
                let quarter = b.constant(0.25).unwrap();
                let second = b.binary(Binary::Mul, second, quarter).unwrap();
                sum = b.binary(Binary::Add, sum, second).unwrap();
            }
            let row = b.coordinate(Coordinate::Row).unwrap();
            let quarter = b.constant(0.25).unwrap();
            let by_row = b.binary(Binary::Mul, row, quarter).unwrap();
            let col = b.coordinate(Coordinate::Col).unwrap();
            let eighth = b.constant(0.125).unwrap();
            let by_col = b.binary(Binary::Mul, col, eighth).unwrap();
            let sum = b.binary(Binary::Add, sum, by_row).unwrap();
            let sum = b.binary(Binary::Add, sum, by_col).unwrap();
            b.output(sum, Dtype::Bf16).unwrap();
            b.finish().unwrap()
        };
        let direct = TileRowSource::Direct { base_row: "%r_first", row_lim: "%r_M" };
        let round = |x: f32| bf16_to_f32(f32_to_bf16(x));
        for (packing, tile_k, swizzle) in [
            (ternary, 64, SwizzleMode::B128),
            (ternary, 256, SwizzleMode::B128),
            (window, 64, SwizzleMode::B64),
            (window, 128, SwizzleMode::B128),
            (nvfp4, 64, SwizzleMode::B128),
            (nvfp4, 32, SwizzleMode::B64),
            (bytes96, 64, SwizzleMode::B128),
        ] {
            let streams = packing.planes().count();
            let made = program(streams);
            let bytes = packed(packing);
            for (rows, step) in [(64, 0), (64, DEPTH / tile_k - 1), (48, DEPTH / tile_k)] {
                let row_bytes = MmaDType::Bf16.checked_tile_bytes(tile_k).unwrap();
                let at = 1024;
                let size = at + rows * row_bytes;
                let mut staging = Staging::new(MmaDType::Bf16, tile_k, "%r_K", None, 1, false, size);
                let read = StagedRead {
                    stored: Stored::Packed(packing),
                    hooked: Hooked::of(&made, Role::B),
                    rows: "%r_M",
                    group: None,
                    accurate: false,
                    routed_rows: false,
                };
                staging.add_k_minor("%rd_op", direct, rows, at, swizzle, "B", Some(read));
                if packing == window && tile_k == 128 && rows == 64 && step == 0 {
                    let mut ops: Vec<Line> = Vec::new();
                    let mut loaded = std::collections::BTreeSet::new();
                    for start in (0..tile_k).step_by(8) {
                        let codes = StagedRows::emit_fixed_words(&mut ops, packing, 0, start, 8, &mut loaded);
                        for (i, row) in codes.iter().enumerate() {
                            assert_eq!(row.len(), streams);
                            for ((_, shift), plane) in row.iter().zip(packing.planes()) {
                                let (word, bit) = fixed_code(packing, plane, start + i as u32);
                                assert!(loaded.contains(&word));
                                assert_eq!(*shift, bit);
                            }
                        }
                    }
                    assert_eq!(ops.len(), 48);
                    assert_eq!(loaded, (0..48).collect());
                }
                let got = stage_at(&staging, (step, 0), size, &bytes, &[0; M as usize], (DEPTH, 16));
                let atom_bytes = stage_atom_bytes(MmaDType::Bf16, swizzle, tile_k);
                let place = Place { rows, atom_bytes, swizzle };
                for row in 0..rows {
                    for element in 0..tile_k {
                        let k = step * tile_k + element;
                        let source = (32 + row < M).then_some(32 + row);
                        let want = source.filter(|_| k < DEPTH).map_or(0.0, |source| {
                            let masked = |stream: u32, bits: u8| (code(stream, source, k) & ((1 << bits) - 1)) as f32;
                            let mut value = masked(0, packing.planes[0].map_or(0, |plane| plane.bits));
                            if let Some(plane) = packing.planes[1] {
                                value += masked(1, plane.bits) * 0.25;
                            }
                            round(value + source as f32 * 0.25 + k as f32 * 0.125)
                        });
                        let low = got[tma_place(place, at, row, 2 * element)];
                        let high = got[tma_place(place, at, row, 2 * element + 1)];
                        assert_eq!(
                            bf16_to_f32(u16::from_le_bytes([low, high])),
                            want,
                            "{packing:?} tile {tile_k} rows {rows} step {step}: ({row}, {k})"
                        );
                    }
                }
            }
        }

        // Interleaved NVFP4 (`g16 w2 p4.2.0`) on `hw_e2m1 = true` must select software unpack + `2^126`
        // scale lift together (yielding exact `code * scale`, not `2^-14 * code * scale`).
        let interleaved = Packing { group: 16, words: 2, planes: [Some(Plane { bits: 4, words: 2, offset: 0 }), None] };
        let e2m1_lut: [f32; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        for scale_val in [1.0f32, 256.0f32] {
            let prog = test_nvfp4_read_program(16, false, Some(scale_val), None);
            let bytes = packed(interleaved);
            let tile_k = 64u32;
            let rows = 64u32;
            let at = 1024u32;
            let size = at + rows * tile_k * 2;
            let mut staging = Staging::new(MmaDType::Bf16, tile_k, "%r_K", None, 1, false, size).with_hw_e2m1(true);
            let read = StagedRead {
                stored: Stored::Packed(interleaved),
                hooked: Hooked::of(&prog, Role::B),
                rows: "%r_M",
                group: None,
                accurate: false,
                routed_rows: false,
            };
            let held = read.hooked.held(Run { along: Coordinate::Col, length: 8 });
            let scaled = scaled_e2m1(&prog, interleaved, &held, true).expect("interleaved scaled e2m1");
            assert!(!scaled.hw, "interleaved words=2 must disable hw e2m1 lift and unpack together");
            staging.add_k_minor("%rd_op", direct, rows, at, SwizzleMode::B128, "B", Some(read));
            let got = stage_at(&staging, (0, 0), size, &bytes, &[0; M as usize], (DEPTH, 16));
            let atom_bytes = stage_atom_bytes(MmaDType::Bf16, SwizzleMode::B128, tile_k);
            let place = Place { rows, atom_bytes, swizzle: SwizzleMode::B128 };
            for row in [0u32, 7, 31] {
                for element in 0..tile_k {
                    let source = 32 + row;
                    let nib = (code(0, source, element) & 15) as usize;
                    let want = round(e2m1_lut[nib] * scale_val);
                    let low = got[tma_place(place, at, row, 2 * element)];
                    let high = got[tma_place(place, at, row, 2 * element + 1)];
                    assert_eq!(
                        bf16_to_f32(u16::from_le_bytes([low, high])),
                        want,
                        "interleaved nvfp4 hw_e2m1=true scale={scale_val} ({row},{element})"
                    );
                }
            }
            // Also verify contiguous `g16 w2 p4.1.0` Hopper 96-thread `(row, group)` distributed
            // settle with `prmt.b32` interleaved E2M1 decode and bit-exact `+0.0` (`0x0000`) on
            // out-of-bounds padded rows (`row >= M - 32`).
            let contiguous = Packing { group: 16, words: 2, planes: [Some(Plane { bits: 4, words: 1, offset: 0 }), None] };
            let cbytes = packed(contiguous);
            let mut h_staging = Staging::new(MmaDType::Bf16, tile_k, "%r_K", None, 1, false, size)
                .with_settle_threads(HOPPER_SETTLE_THREADS);
            let h_read = StagedRead { stored: Stored::Packed(contiguous), ..read };
            h_staging.add_k_minor("%rd_op", direct, rows, at, SwizzleMode::B128, "B", Some(h_read));
            let mut probe_body = Vec::new();
            h_staging.emit_moves(&mut probe_body, "%r_smem", "%r_sg_tid", Some(Coords { step: "%r_step", b_col: "%r_col", half: "%r_half" }));
            let stmts = crate::codegen::inst::parse_ptx_body(&probe_body).expect("valid settle PTX");
            assert!(
                stmts.iter().any(|s| matches!(
                    s,
                    crate::codegen::inst::PtxStmt::Op {
                        inst: crate::codegen::inst::PtxInst::Scalar { op: crate::codegen::inst::ScalarOp::PrmtB32, .. },
                        ..
                    }
                )),
                "contiguous SW NVFP4 settle must emit prmt.b32"
            );
            let hgot = stage_at(&h_staging, (0, 0), size, &cbytes, &[0; M as usize], (DEPTH, 16));
            for row in [0u32, 7, 31, 40, 63] {
                for element in 0..tile_k {
                    let source = 32 + row;
                    let low = hgot[tma_place(place, at, row, 2 * element)];
                    let high = hgot[tma_place(place, at, row, 2 * element + 1)];
                    let bits = u16::from_le_bytes([low, high]);
                    if source >= M {
                        assert_eq!(bits, 0u16, "OOB padded row must be bit-exact +0.0 ({row},{element})");
                    } else {
                        let nib = (code(0, source, element) & 15) as usize;
                        let want = round(e2m1_lut[nib] * scale_val);
                        assert_eq!(bf16_to_f32(bits), want, "hopper 96-thr prmt nvfp4 scale={scale_val} ({row},{element})");
                    }
                }
            }
        }
        // Verify `semantics::prmt` byte selection and sign-extension (selector bit 3).
        assert_eq!(crate::codegen::semantics::prmt(0x3322_1100, 0x7766_5544, 0x5410), 0x5544_1100);
        assert_eq!(crate::codegen::semantics::prmt(0x3322_1100, 0x7766_5544, 0x7632), 0x7766_3322);
        assert_eq!(crate::codegen::semantics::prmt(0x807F_FF01, 0x0000_0000, 0xBA98), 0xFF00_FF00);
    }

    /// An N-minor B lies as TMA puts its box, or K-minor where the tensor cores cannot read it so; both halves of a
    /// gated one too.
    #[test]
    fn n_minor_columns_lie_as_the_tensor_cores_read_them() {
        for (dtype, tile_k, n_minor) in [
            (MmaDType::Bf16, 64, Some(SwizzleMode::B64)),
            (MmaDType::Bf16, 32, Some(SwizzleMode::None)),
            (MmaDType::Bf16, 64, None),
            (MmaDType::F8E4M3, 64, None),
            (MmaDType::Tf32, 32, None),
        ] {
            let elem = dtype.checked_tile_bytes(1).unwrap();
            let k_minor = SwizzleMode::B64;
            let bytes = operand(K * N * elem);
            let expected: Vec<u8> = if dtype == MmaDType::Tf32 {
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .flat_map(|c| {
                        let w = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                        let r = if f32::from_bits(w).is_nan() { w } else { w.wrapping_add(4096) & 0xFFFF_E000 };
                        r.to_le_bytes()
                    })
                    .collect()
            } else {
                bytes.clone()
            };
            for (columns, gated, step) in [(64, false, 0), (64, false, K / tile_k), (64, true, 0), (64, true, 1)] {
                let halves = if gated { 2 } else { 1 };
                let (width, half) = (columns / halves, N / 2);
                let at = AT;
                let size = at + columns * tile_k * elem;
                let mut staging = Staging::new(dtype, tile_k, "%r_K", Some("%r_N"), 1, false, size);
                staging.add_n_minor(("%rd_op", None), columns, gated, at, n_minor, k_minor, None);
                let got = stage(&staging, step, half, size, &bytes, &[0]);
                for column in 0..columns {
                    for k in 0..tile_k {
                        let from_k = step * tile_k + k;
                        let from_n = 8 + column % width + column / width * half;
                        let inside = from_k < K && from_n < N;
                        for byte in 0..elem {
                            let want = if inside {
                                expected[((from_k * N + from_n) * elem + byte) as usize]
                            } else {
                                0
                            };
                            let to = if let Some(swizzle) = n_minor {
                                let atom_bytes = stage_atom_bytes(dtype, swizzle, width);
                                let place = Place { rows: tile_k, atom_bytes, swizzle };
                                let first = at + column / width * tile_k * width * elem;
                                tma_place(place, first, k, column % width * elem + byte)
                            } else {
                                let atom_bytes = stage_atom_bytes(dtype, k_minor, tile_k);
                                let place = Place { rows: columns, atom_bytes, swizzle: k_minor };
                                tma_place(place, at, column, k * elem + byte)
                            };
                            assert_eq!(
                                got[to], want,
                                "{dtype:?} {n_minor:?} gated {gated} step {step}: ({column}, {k})"
                            );
                        }
                    }
                }
            }
        }
    }

    /// Dense and grouped products are those in f64, also of rows TMA cannot load, and of operands that start at any
    /// address where threads load them.
    #[test]
    fn products_do_not_depend_on_where_rows_start() {
        let value = |i: usize, of: usize| bf16_to_f32(f32_to_bf16(((i * 7 + 3) % of) as f32 * 0.125 - 0.75));
        let n_out = 26usize;
        for (target_sm, family) in [
            (TargetSm::Sm80, ProductPath::MmaSync(false)),
            (TargetSm::Sm90a, ProductPath::Wgmma),
            (TargetSm::Sm100a, ProductPath::Tcgen05),
            (TargetSm::Sm120a, ProductPath::MmaSync(true)),
        ] {
            let facts = NvidiaTargetFacts::for_sm(target_sm).unwrap();
            let tensor_cores = matches!(target_sm, TargetSm::Sm90a | TargetSm::Sm100a);
            let cases = [
                (false, false, 64usize),
                (false, false, 65),
                (true, false, 64),
                (true, false, 65),
                (false, true, 65),
                (true, true, 65),
            ];
            for (b_kn, gated, k) in cases.into_iter().take(if tensor_cores { cases.len() } else { 1 }) {
                for (kind, persistent, m) in [
                    (GemmKernelKind::Dense, false, 50usize),
                    (GemmKernelKind::Dense, true, 70),
                    (GemmKernelKind::GroupedGmm, true, 70),
                ] {
                    let what = format!("{target_sm} {kind:?} m {m} k {k} b_kn {b_kn} gated {gated}");
                    let grouped = kind == GemmKernelKind::GroupedGmm;
                    let groups = if grouped { 2 } else { 1 };
                    let gathered = grouped && !(b_kn && k == 64);
                    let n = if gated { 2 * n_out } else { n_out };
                    let req = GemmPlanRequest {
                        kind,
                        dtype: MmaDType::Bf16,
                        output_dtype: GemmOutputDType::F32,
                        epilogue: if gated { GemmEpilogue::SwigluPacked } else { GemmEpilogue::Plain },
                        scale_mode: GemmScaleMode::None,
                        gather_mode: if gathered { GemmGatherMode::GatheredRows } else { GemmGatherMode::None },
                        m: m as u32,
                        n: n as u32,
                        k: k as u32,
                        groups,
                        accumulate: false,
                        tiled_scales: false,
                        persistent,
                        uses_pdl: false,
                        uses_clc: false,
                        accurate: false,
                        requested_tile_m: 0,
                        requested_tile_n: 0,
                        requested_tile_k: 0,
                        requested_stages: 0,
                        requested_splits: 0,
                    };
                    let epilogue_scales = GemmEpilogueScales::default();
                    let (plan, kernel) = if grouped {
                        let (plan, _) = derive_gemm_plan_for_layout(req, facts, (b_kn, 1), GemmReads::NONE).unwrap();
                        let kernel = emit_grouped_gmm_ptx(GroupedGemmSpec {
                            target_sm,
                            req,
                            b_kn,
                            b_parts: 1,
                            epilogue_scales,
                            input_tiled_scales: false,
                            round_pre_act: false,
                        })
                        .unwrap();
                        (plan, kernel)
                    } else {
                        let spec = Stage4GemmSpec {
                            target_sm,
                            req,
                            b_kn,
                            b_parts: 1,
                            epilogue_scales,
                            input_tiled_scales: false,
                            round_pre_act: false,
                        };
                        let plan = crate::codegen::gemm::plan_stage4_gemm_with_facts(spec, facts)
                            .unwrap()
                            .launch_plan
                            .unwrap();
                        let kernel = emit_stage4_gemm_ptx(spec).unwrap();
                        (plan, kernel)
                    };
                    assert_eq!(plan.exec_family(), family, "{what}");
                    if tensor_cores {
                        let by_tma = (plan.uses_tma, plan.b_uses_tma);
                        assert_eq!(by_tma, (k == 64, k == 64 && !b_kn), "{what}");
                    }
                    let a_rows = if gathered { 40 } else { m };
                    let gather: Vec<i32> = (0..m).map(|row| (row * 11 % 40) as i32).collect();
                    let offsets = [0, 29, m];
                    let a: Vec<f32> = (0..a_rows * k).map(|i| value(i, 13)).collect();
                    let b: Vec<f32> = (0..groups as usize * n * k).map(|i| value(i, 11)).collect();
                    // An operand that threads load starts two bytes into its buffer, after a NaN.
                    let mut starts = [0usize; 2];
                    let mut maps = kernel.formal_abi.tma_expectations.iter();
                    let params: Vec<(&str, ParamVal)> = kernel.module.kernels[0]
                        .params
                        .iter()
                        .map(|param| {
                            let arg = match param.name.as_str() {
                                "tmap_a" | "tmap_b" => {
                                    let map = maps.next().unwrap();
                                    let buf = usize::from(param.name == "tmap_b");
                                    ParamVal::Tma2d {
                                        buf,
                                        rows: [a_rows, n][buf] as u32,
                                        cols: k as u32,
                                        box_rows: map.box_dim[1],
                                        box_cols: map.box_dim[0],
                                        elem_bytes: 2,
                                    }
                                }
                                "tmap_w" => {
                                    let map = maps.next().unwrap();
                                    ParamVal::Tma3d {
                                        buf: 1,
                                        batches: groups,
                                        rows: n as u32,
                                        cols: k as u32,
                                        box_rows: map.box_dim[1],
                                        box_cols: map.box_dim[0],
                                        elem_bytes: 2,
                                    }
                                }
                                "p_a" | "p_b" | "p_w" => {
                                    let buf = usize::from(param.name != "p_a");
                                    starts[buf] = 2;
                                    ParamVal::BufFrom(buf, 2)
                                }
                                "p_out" => ParamVal::Buf(2),
                                "p_offsets" => ParamVal::Buf(3),
                                "p_gather" => ParamVal::Buf(4),
                                "p_m" | "p_m_out" => ParamVal::U32(m as u32),
                                "p_m_src" => ParamVal::U32(a_rows as u32),
                                "p_n" => ParamVal::U32(n as u32),
                                "p_k" => ParamVal::U32(k as u32),
                                "p_groups" => ParamVal::U32(groups),
                                other => panic!("{what} asks for {other}"),
                            };
                            (param.name.as_str(), arg)
                        })
                        .collect();
                    // TMA needs 16 bytes; threads look at the address.
                    let needs = starts.map(|first| if first == 0 { 16 } else { 2 });
                    assert_eq!(kernel.formal_abi.starts.args[..2], needs, "{what}");
                    let grid = if persistent {
                        [plan.active_ctas, 1]
                    } else {
                        [(n as u32).div_ceil(plan.tile_n), (m as u32).div_ceil(plan.tile_m)]
                    };
                    let result = run_ptx_grid(
                        &kernel.ptx_text,
                        grid,
                        kernel.threads_per_block,
                        kernel.smem_bytes,
                        &params,
                        vec![
                            [&[0xFF; 2][..starts[0]], &bf16_bytes(&a)].concat(),
                            [&[0xFF; 2][..starts[1]], &bf16_bytes(&b)].concat(),
                            vec![0; m * n_out * 4],
                            s32_bytes(&offsets.map(|row| row as i32)),
                            s32_bytes(&gather),
                        ],
                    );
                    let out = read_f32s(&result.buffers[2]);
                    for row in 0..m {
                        let from = if gathered { gather[row] as usize } else { row };
                        let group = usize::from(grouped && row >= offsets[1]);
                        let product = |column: usize| -> f64 {
                            (0..k)
                                .map(|i| {
                                    let at = if b_kn { i * n + column } else { column * k + i };
                                    f64::from(a[from * k + i]) * f64::from(b[group * n * k + at])
                                })
                                .sum()
                        };
                        for column in 0..n_out {
                            let first = product(column);
                            let (want, within) = if gated {
                                (first / (1.0 + (-first).exp()) * product(n_out + column), 0.03)
                            } else {
                                (first, 1e-3)
                            };
                            let got = f64::from(out[row * n_out + column]);
                            assert!(
                                (got - want).abs() <= within * want.abs().max(1.0),
                                "{what}: ({row}, {column}) is {got} and should be {want}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn grouped_gmm_signed_i8_kn_banked_column_scales_exact() {
        use crate::codegen::gemm::epilogue::GemmEpilogueScales;
        use crate::codegen::gemm::grouped::{GroupedCall, GroupedGemmSpec, emit_grouped_gmm_ptx_called};
        use crate::codegen::gemm::hooked::{Hooks, Read, Stored};
        use crate::codegen::gemm::plan::{
            GemmEpilogue, GemmGatherMode, GemmKernelKind, GemmOutputDType, GemmPlanRequest, GemmScaleMode,
        };
        use crate::codegen::hooks::{Builder, Dtype};
        use crate::codegen::machine::launch::{ParamVal, bf16_bytes, f32_bytes, read_f32s, run_ptx_grid, s32_bytes};

        // Identity s8 -> bf16 prologue_b (no sides); exact FP32 per-column scaling runs in the
        // epilogue via `has_b_column_scales = true` indexed at `first + g`.
        let mut pb = Builder::new(1);
        let lane = pb.lane(0).unwrap();
        pb.output(lane, Dtype::Bf16).unwrap();
        let id_prog = pb.finish().unwrap();

        let (groups, bank_groups, first_off) = (2usize, 5usize, 2usize);
        let (m, n, k) = (8usize, 64usize, 64usize);
        let offsets = [0i32, 3, m as i32];
        let a: Vec<f32> = (0..m * k).map(|i| (((i * 5 + 1) % 9) as f32 - 4.0) * 0.25).collect();
        // Signed i8 weights laid out [bank_groups, K, N] (`b_kn = true`) spanning negative and positive codes.
        let w_s8: Vec<i8> = (0..bank_groups * k * n)
            .map(|i| (((i * 37 + 13) % 251) as i32 - 125) as i8)
            .collect();
        let w_bytes: Vec<u8> = w_s8.iter().map(|&v| v as u8).collect();
        let col_scales: Vec<f32> = (0..bank_groups * n)
            .map(|i| (((i * 7 + 3) % 11) as f32 + 1.0) * 0.0625)
            .collect();

        for target_sm in [TargetSm::Sm103a, TargetSm::Sm90a] {
            let mut facts = NvidiaTargetFacts::for_sm(target_sm).unwrap();
            facts.multiprocessors = 2;
            let req = GemmPlanRequest {
                kind: GemmKernelKind::GroupedGmm,
                dtype: MmaDType::Bf16,
                output_dtype: GemmOutputDType::F32,
                epilogue: GemmEpilogue::Plain,
                scale_mode: GemmScaleMode::None,
                gather_mode: GemmGatherMode::None,
                m: m as u32,
                n: n as u32,
                k: k as u32,
                groups: groups as u32,
                accumulate: false,
                tiled_scales: false,
                persistent: true,
                uses_pdl: false,
                uses_clc: false,
                accurate: false,
                requested_tile_m: 0,
                requested_tile_n: 0,
                requested_tile_k: 0,
                requested_stages: 0,
                requested_splits: 0,
            };
            let spec = GroupedGemmSpec {
                target_sm,
                req,
                round_pre_act: false,
                b_kn: true,
                b_parts: 1,
                epilogue_scales: GemmEpilogueScales {
                    has_b_column_scales: true,
                    ..GemmEpilogueScales::default()
                },
                input_tiled_scales: false,
            };
            let call = GroupedCall {
                hooks: Hooks {
                    b: Some(Read { stored: Stored::SignedI8, program: &id_prog }),
                    ..Hooks::default()
                },
                first: true,
                ..GroupedCall::default()
            };
            let kern = emit_grouped_gmm_ptx_called(spec, facts, call)
                .unwrap_or_else(|e| panic!("emit s8 kn banked grouped_gmm on {target_sm}: {e:?}"));
            let plan = kern.formal_abi.grid_rules[0];
            let crate::codegen::abi::GridDimRule::Fixed(active_ctas) = plan else {
                panic!("expected fixed persistent grid");
            };
            let a_tma = kern.formal_abi.tma_expectations.iter().find(|e| e.param_index == 0);
            let a_param = if let Some(exp) = a_tma {
                ParamVal::Swizzled(
                    Box::new(ParamVal::Tma2d {
                        buf: 0,
                        rows: m as u32,
                        cols: k as u32,
                        box_rows: exp.box_dim[1],
                        box_cols: exp.box_dim[0],
                        elem_bytes: 2,
                    }),
                    exp.swizzle,
                )
            } else {
                ParamVal::Buf(0)
            };
            let mut params = vec![
                (if a_tma.is_some() { "tmap_a" } else { "p_a" }, a_param),
                ("p_w", ParamVal::Buf(1)),
                ("p_offsets", ParamVal::Buf(2)),
                ("p_b_col_scales", ParamVal::Buf(3)),
                ("p_first", ParamVal::Buf(4)),
                ("p_out", ParamVal::Buf(5)),
                ("p_groups", ParamVal::U32(groups as u32)),
                ("p_n", ParamVal::U32(n as u32)),
                ("p_k", ParamVal::U32(k as u32)),
                ("p_m_src", ParamVal::U32(m as u32)),
                ("p_m_out", ParamVal::U32(m as u32)),
                ("p_bank", ParamVal::U32(bank_groups as u32)),
            ];
            params.retain(|(name, _)| kern.module.kernels[0].params.iter().any(|p| p.name == *name));
            let run = run_ptx_grid(
                &kern.ptx_text,
                [active_ctas, 1],
                kern.threads_per_block,
                kern.smem_bytes,
                &params,
                vec![
                    bf16_bytes(&a),
                    w_bytes.clone(),
                    s32_bytes(&offsets),
                    f32_bytes(&col_scales),
                    s32_bytes(&[first_off as i32]),
                    vec![0u8; m * n * 4],
                ],
            );
            let got = read_f32s(&run.buffers[5]);
            for row in 0..m {
                let g = usize::from(row >= offsets[1] as usize);
                let bg = first_off + g;
                for col in 0..n {
                    let dot: f64 = (0..k)
                        .map(|kk| f64::from(a[row * k + kk]) * f64::from(w_s8[(bg * k + kk) * n + col]))
                        .sum();
                    let want = dot * f64::from(col_scales[bg * n + col]);
                    let val = f64::from(got[row * n + col]);
                    assert!(
                        (val - want).abs() <= 1e-2 * want.abs().max(1.0),
                        "{target_sm} s8 kn banked mismatch at ({row},{col}): got={val} want={want}"
                    );
                }
            }
        }
    }
}
