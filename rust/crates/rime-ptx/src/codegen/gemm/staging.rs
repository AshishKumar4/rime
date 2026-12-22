//! Operands TMA cannot load (`#![forbid(unsafe_code)]`).
//!
//! TMA needs rows that start a multiple of 16 bytes apart. Tensor cores do not: they multiply what lies in shared
//! memory. So an operand with other rows is staged in two steps, and lies in the end where TMA would have put it:
//!
//! 1. [`StagedRows::emit_fetch`], in the warp that also issues TMA loads. Every row lies within whole 16-byte pieces
//!    of global memory. `cp.async` copies those to a raw slot beside the stage, zeros where the row or the
//!    operand ends, and a note says at which byte of its first piece each row starts.
//! 2. [`StagedRows::emit_settle`] or [`StagedRows::emit_transpose`], in two warps that would be idle, once the raw
//!    slot is there: moves each row to its place.
//!
//! No thread waits for global memory, and as many raw slots as there are stages are on their way.
//! What multiplies the stage does not see a difference, so it is the same code for either way of loading.

use crate::codegen::gemm::epilogue::TileRowSource;
use crate::codegen::gemm::plan::{GemmLaunchPlan, raw_operand_bytes};
use crate::codegen::ir::{MmaDType, PtxRegDecl, PtxType, SwizzleMode, swizzle_lbo_sbo};
use crate::codegen::tma::tma_atom_bytes;

/// Lanes of the warp that fetches rows.
pub(crate) const FETCH_LANES: u32 = 32;
/// Threads that move rows to their place.
pub(crate) const SETTLE_THREADS: u32 = 64;
/// Arrivals that complete the barrier of a raw slot: one for each lane's copies, and one for its notes, which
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
    pub(crate) row_bytes: u32,
    /// Offset of the operand in the stage.
    pub(crate) at: u32,
    /// Offset of its raw slot in the stage.
    pub(crate) raw: u32,
    /// Keeps the labels of a kernel's operands apart.
    pub(crate) tag: &'a str,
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
        PtxRegDecl::named(PtxType::Pred, &["%p_sg_end", "%p_sg_in", "%p_sg_ok"]),
        PtxRegDecl::named(
            PtxType::U32,
            &[
                "%r_sg_row", "%r_sg_src", "%r_sg_tmp", "%r_sg_left", "%r_sg_start", "%r_sg_slot", "%r_sg_n",
                "%r_sg_bits", "%r_sg_place", "%r_sg_col", "%r_sg_kstride", "%r_sg_nstride", "%r_sg_kfirst",
                "%r_sg_krow", "%r_sg_nfirst", "%r_sg_nfirst_u", "%r_sg_tid", "%r_sg_par",
                "%r_sg_bar", "%r_raw_bars",
            ],
        ),
        // The rows a lane fetches of a tile, 256 at most.
        PtxRegDecl::bank(PtxType::U32, "%r_sg_no", 256 / FETCH_LANES),
        PtxRegDecl::bank(PtxType::B32, "%r_sg_w", 5),
        PtxRegDecl::bank(PtxType::B32, "%r_sg_o", 4),
        PtxRegDecl::named(PtxType::U64, &["%rd_sg_at", "%rd_sg_off"]),
        // The operands of a kernel that runs one tile: a product's two, or one A and three B.
        PtxRegDecl::bank(PtxType::U64, "%rd_sg_base", 4),
    ]);
    kernels
}

fn at(register: &str, offset: u32) -> String {
    if offset == 0 { format!("[{register}]") } else { format!("[{register} + {offset}]") }
}

impl StagedRows<'_> {
    /// Offset in the stage of the notes: for each row, the byte of its first piece where it starts.
    const fn notes(&self) -> u32 {
        self.raw + self.rows * raw_row_bytes(self.row_bytes)
    }

    /// Starts loading the numbers of the rows a gathered operand is of, all before the first is needed.
    fn emit_row_numbers(&self, body: &mut Vec<String>, lane: &str) {
        let TileRowSource::Gathered { base_row, row_lim, gather_ptr, .. } = self.from.rows else { return };
        for i in 0..self.rows.div_ceil(FETCH_LANES) {
            body.push(format!("add.u32 %r_sg_tmp, {base_row}, {lane};"));
            if i > 0 {
                body.push(format!("add.u32 %r_sg_tmp, %r_sg_tmp, {};", i * FETCH_LANES));
            }
            body.push(format!("setp.lt.u32 %p_sg_in, %r_sg_tmp, {row_lim};"));
            body.push("mul.wide.u32 %rd_sg_off, %r_sg_tmp, 4;".into());
            body.push(format!("add.u64 %rd_sg_at, {gather_ptr}, %rd_sg_off;"));
            body.push(format!("mov.u32 %r_sg_no{i}, 0xFFFFFFFF;"));
            body.push(format!("@%p_sg_in ld.global.u32 %r_sg_no{i}, [%rd_sg_at];"));
        }
    }

    /// Puts the operand's row that row `%r_sg_row` of the tile is, the lane's `i`th, in `%r_sg_src`, and whether
    /// there is one in `%p_sg_in`.
    fn emit_which_row(&self, body: &mut Vec<String>, i: u32) {
        match self.from.rows {
            TileRowSource::Direct { base_row, row_lim } => {
                body.push(format!("add.u32 %r_sg_src, {base_row}, %r_sg_row;"));
                body.push(format!("setp.lt.u32 %p_sg_in, %r_sg_src, {row_lim};"));
            }
            TileRowSource::Gathered { m_src, .. } => {
                // No row, and a negative number, are above every count.
                body.push(format!("setp.lt.u32 %p_sg_in, %r_sg_no{i}, {m_src};"));
                body.push(format!("setp.lt.u32 %p_sg_ok, %r_sg_no{i}, 0x80000000;"));
                body.push("and.pred %p_sg_in, %p_sg_in, %p_sg_ok;".into());
                body.push(format!("mov.u32 %r_sg_src, %r_sg_no{i};"));
            }
            TileRowSource::SwigluHalves { base_out_col, ldo, warp_n } => {
                // Each `warp_n` rows are `warp_n / 2` gates, then the values they multiply, `ldo` rows on.
                let half = warp_n / 2;
                body.push(format!("div.u32 %r_sg_tmp, %r_sg_row, {warp_n};"));
                body.push(format!("rem.u32 %r_sg_src, %r_sg_row, {warp_n};"));
                body.push(format!("setp.ge.u32 %p_sg_ok, %r_sg_src, {half};"));
                body.push(format!("sub.u32 %r_sg_left, %r_sg_src, {half};"));
                body.push("selp.u32 %r_sg_src, %r_sg_left, %r_sg_src, %p_sg_ok;".into());
                body.push(format!("mad.lo.u32 %r_sg_src, %r_sg_tmp, {half}, %r_sg_src;"));
                body.push(format!("add.u32 %r_sg_src, %r_sg_src, {base_out_col};"));
                body.push(format!("setp.lt.u32 %p_sg_in, %r_sg_src, {ldo};"));
                body.push(format!("add.u32 %r_sg_left, %r_sg_src, {ldo};"));
                body.push("selp.u32 %r_sg_src, %r_sg_left, %r_sg_src, %p_sg_ok;".into());
            }
        }
        body.push("selp.u32 %r_sg_src, %r_sg_src, 0, %p_sg_in;".into());
    }

    /// Starts copying the rows to the raw slot of the stage at `stage`, `lane` of the fetching warp each its share.
    pub(crate) fn emit_fetch(&self, body: &mut Vec<String>, stage: &str, lane: &str) {
        let (tag, stride) = (self.tag, self.from.stride);
        self.emit_row_numbers(body, lane);
        body.push(format!("mov.u32 %r_sg_row, {lane};"));
        for i in 0..self.rows.div_ceil(FETCH_LANES) {
            if i > 0 {
                body.push(format!("add.u32 %r_sg_row, %r_sg_row, {FETCH_LANES};"));
            }
            if (i + 1) * FETCH_LANES > self.rows {
                body.push(format!("setp.ge.u32 %p_sg_end, %r_sg_row, {};", self.rows));
                body.push(format!("@%p_sg_end bra L_FETCHED_{tag};"));
            }
            self.emit_which_row(body, i);
            // Bytes of the row from where the tile starts: none past its end, or of a row there is not.
            body.push(format!("setp.lt.u32 %p_sg_ok, {}, {stride};", self.from.first));
            body.push("and.pred %p_sg_in, %p_sg_in, %p_sg_ok;".into());
            body.push(format!("sub.u32 %r_sg_left, {stride}, {};", self.from.first));
            body.push(format!("min.u32 %r_sg_left, %r_sg_left, {};", self.row_bytes));
            body.push(format!("mul.wide.u32 %rd_sg_off, %r_sg_src, {stride};"));
            body.push(format!("add.u64 %rd_sg_at, {}, %rd_sg_off;", self.from.base));
            body.push(format!("cvt.u64.u32 %rd_sg_off, {};", self.from.first));
            body.push("add.u64 %rd_sg_at, %rd_sg_at, %rd_sg_off;".into());
            body.push("cvt.u32.u64 %r_sg_start, %rd_sg_at;".into());
            body.push("and.b32 %r_sg_start, %r_sg_start, 15;".into());
            body.push("cvt.u64.u32 %rd_sg_off, %r_sg_start;".into());
            body.push("sub.u64 %rd_sg_at, %rd_sg_at, %rd_sg_off;".into());
            body.push("add.u32 %r_sg_left, %r_sg_left, %r_sg_start;".into());
            body.push("selp.u32 %r_sg_left, %r_sg_left, 0, %p_sg_in;".into());
            body.push(format!(
                "mad.lo.u32 %r_sg_slot, %r_sg_row, {}, {stage};",
                raw_row_bytes(self.row_bytes)
            ));
            for piece in (0..raw_row_bytes(self.row_bytes)).step_by(16) {
                if piece == 0 {
                    body.push("min.u32 %r_sg_n, %r_sg_left, 16;".into());
                } else {
                    body.push(format!("max.u32 %r_sg_n, %r_sg_left, {piece};"));
                    body.push(format!("sub.u32 %r_sg_n, %r_sg_n, {piece};"));
                    body.push("min.u32 %r_sg_n, %r_sg_n, 16;".into());
                }
                body.push(format!(
                    "cp.async.cg.shared.global {}, {}, 16, %r_sg_n;",
                    at("%r_sg_slot", self.raw + piece),
                    at("%rd_sg_at", piece)
                ));
            }
            body.push(format!("mad.lo.u32 %r_sg_tmp, %r_sg_row, 4, {stage};"));
            body.push(format!("st.shared.u32 {}, %r_sg_start;", at("%r_sg_tmp", self.notes())));
        }
        if !self.rows.is_multiple_of(FETCH_LANES) {
            body.push(format!("L_FETCHED_{tag}:"));
        }
    }

    /// Starts a loop over the rows with `%r_sg_slot` at the word where row `%r_sg_row` starts, that word in
    /// `%r_sg_w0`, and in `%r_sg_bits` the bits of it that come before.
    fn emit_each_row(&self, body: &mut Vec<String>, stage: &str, thread: &str) {
        let tag = self.tag;
        body.push(format!("mov.u32 %r_sg_row, {thread};"));
        body.push(format!("L_SETTLE_{tag}:"));
        body.push(format!("setp.ge.u32 %p_sg_end, %r_sg_row, {};", self.rows));
        body.push(format!("@%p_sg_end bra L_SETTLED_{tag};"));
        body.push(format!("mad.lo.u32 %r_sg_tmp, %r_sg_row, 4, {stage};"));
        body.push(format!("ld.shared.u32 %r_sg_start, {};", at("%r_sg_tmp", self.notes())));
        body.push(format!(
            "mad.lo.u32 %r_sg_slot, %r_sg_row, {}, {stage};",
            raw_row_bytes(self.row_bytes)
        ));
        body.push("and.b32 %r_sg_tmp, %r_sg_start, 12;".into());
        body.push("add.u32 %r_sg_slot, %r_sg_slot, %r_sg_tmp;".into());
        body.push("and.b32 %r_sg_bits, %r_sg_start, 3;".into());
        body.push("shl.b32 %r_sg_bits, %r_sg_bits, 3;".into());
        body.push(format!("ld.shared.b32 %r_sg_w0, {};", at("%r_sg_slot", self.raw)));
    }

    fn emit_row_done(&self, body: &mut Vec<String>) {
        let tag = self.tag;
        body.push(format!("add.u32 %r_sg_row, %r_sg_row, {SETTLE_THREADS};"));
        body.push(format!("bra L_SETTLE_{tag};"));
        body.push(format!("L_SETTLED_{tag}:"));
    }

    /// Swizzles the address in `%r_sg_place` as TMA does, by its own bits.
    fn emit_swizzle(body: &mut Vec<String>, swizzle: SwizzleMode) {
        let mask = swizzle.tma_xor_mask();
        if mask != 0 {
            body.push("shr.u32 %r_sg_tmp, %r_sg_place, 3;".into());
            body.push(format!("and.b32 %r_sg_tmp, %r_sg_tmp, {mask};"));
            body.push("xor.b32 %r_sg_place, %r_sg_place, %r_sg_tmp;".into());
        }
    }

    /// Moves the rows that have arrived in the raw slot to their place, `thread` of [`SETTLE_THREADS`] each its
    /// share.
    pub(crate) fn emit_settle(&self, body: &mut Vec<String>, stage: &str, thread: &str, place: Place) {
        self.emit_each_row(body, stage, thread);
        for atom in 0..self.row_bytes / place.atom_bytes {
            body.push(format!("mad.lo.u32 %r_sg_place, %r_sg_row, {}, {stage};", place.atom_bytes));
            let offset = self.at + atom * place.rows * place.atom_bytes;
            if offset > 0 {
                body.push(format!("add.u32 %r_sg_place, %r_sg_place, {offset};"));
            }
            Self::emit_swizzle(body, place.swizzle);
            for column in (0..place.atom_bytes).step_by(16) {
                for w in 1..5 {
                    let from = self.raw + atom * place.atom_bytes + column + 4 * w;
                    body.push(format!("ld.shared.b32 %r_sg_w{w}, {};", at("%r_sg_slot", from)));
                }
                for w in 0..4 {
                    body.push(format!(
                        "shf.r.clamp.b32 %r_sg_o{w}, %r_sg_w{w}, %r_sg_w{}, %r_sg_bits;",
                        w + 1
                    ));
                }
                // The address has zeros where the column goes, but for what the swizzle put there.
                let to = if column == 0 {
                    "%r_sg_place"
                } else {
                    body.push(format!("xor.b32 %r_sg_col, %r_sg_place, {column};"));
                    "%r_sg_col"
                };
                body.push(format!(
                    "st.shared.v4.b32 [{to}], {{%r_sg_o0, %r_sg_o1, %r_sg_o2, %r_sg_o3}};"
                ));
                body.push("mov.b32 %r_sg_w0, %r_sg_w4;".into());
            }
        }
        self.emit_row_done(body);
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
    ) {
        let tag = self.tag;
        self.emit_each_row(body, stage, thread);
        // Where element 0 goes, before the swizzle.
        body.push(format!("mul.lo.u32 %r_sg_tmp, %r_sg_row, {elem_bytes};"));
        body.push(format!("div.u32 %r_sg_n, %r_sg_tmp, {};", place.atom_bytes));
        body.push(format!("rem.u32 %r_sg_tmp, %r_sg_tmp, {};", place.atom_bytes));
        body.push(format!(
            "mad.lo.u32 %r_sg_col, %r_sg_n, {}, %r_sg_tmp;",
            place.rows * place.atom_bytes
        ));
        body.push(format!("add.u32 %r_sg_col, %r_sg_col, {stage};"));
        if self.at > 0 {
            body.push(format!("add.u32 %r_sg_col, %r_sg_col, {};", self.at));
        }
        body.push("mov.u32 %r_sg_left, 0;".into());
        body.push(format!("L_WORD_{tag}:"));
        body.push(format!("ld.shared.b32 %r_sg_w1, {};", at("%r_sg_slot", self.raw + 4)));
        body.push("shf.r.clamp.b32 %r_sg_o0, %r_sg_w0, %r_sg_w1, %r_sg_bits;".into());
        body.push("mov.b32 %r_sg_w0, %r_sg_w1;".into());
        for element in 0..4 / elem_bytes {
            body.push("mov.u32 %r_sg_place, %r_sg_col;".into());
            Self::emit_swizzle(body, place.swizzle);
            if element > 0 {
                body.push(format!("shr.u32 %r_sg_o0, %r_sg_o0, {};", 8 * elem_bytes));
            }
            body.push(format!("st.shared.u{} [%r_sg_place], %r_sg_o0;", 8 * elem_bytes));
            body.push(format!("add.u32 %r_sg_col, %r_sg_col, {};", place.atom_bytes));
        }
        body.push("add.u32 %r_sg_slot, %r_sg_slot, 4;".into());
        body.push("add.u32 %r_sg_left, %r_sg_left, 4;".into());
        body.push(format!("setp.lt.u32 %p_sg_ok, %r_sg_left, {};", self.row_bytes));
        body.push(format!("@%p_sg_ok bra L_WORD_{tag};"));
        self.emit_row_done(body);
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
    /// Registers with K, and with N where B may lie N-minor.
    k: &'a str,
    n: Option<&'a str>,
    /// Where in a stage the next raw slot goes.
    raw: u32,
    operands: Vec<(StagedRows<'a>, Settle)>,
}

impl<'a> Staging<'a> {
    /// Nothing staged yet; raw slots go from byte `raw` of a stage on.
    pub(crate) fn new(dtype: MmaDType, tile_k: u32, k: &'a str, n: Option<&'a str>, raw: u32) -> Self {
        Self { dtype, tile_k, k, n, raw, operands: Vec::new() }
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
        let mut staging = Self::new(dtype, plan.tile_k, "%r_K", None, raw);
        if !plan.uses_tma {
            for (&(base_row, row_lim, rows, at), (base, tag)) in operands.iter().zip(BASES) {
                let source = TileRowSource::Direct { base_row, row_lim };
                staging.add_k_minor(base, source, rows, at, plan.swizzle, tag);
            }
        }
        staging
    }

    /// Loads parameter `tmap_{name}` to `%rd_tmap_{name}`, or where the operand is staged, as the `i`th, its address
    /// `p_{name}` to `%rd_sg_base{i}`.
    pub(crate) fn emit_operand(&self, body: &mut Vec<String>, i: usize, name: &str) {
        if self.is_empty() {
            body.push(format!("mov.u64 %rd_tmap_{name}, tmap_{name};"));
            body.push(format!("cvta.param.u64 %rd_tmap_{name}, %rd_tmap_{name};"));
        } else {
            body.push(format!("ld.param.u64 %rd_sg_base{i}, [p_{name}];"));
            body.push(format!("cvta.to.global.u64 %rd_sg_base{i}, %rd_sg_base{i};"));
        }
    }

    /// Moves the address of each operand on to batch `batch`, `rows` being how many it has in each.
    pub(crate) fn emit_batch(&self, body: &mut Vec<String>, batch: &str, rows: &[&str]) {
        if self.is_empty() {
            return;
        }
        for (i, rows) in rows.iter().enumerate() {
            body.push(format!("mul.wide.u32 %rd_sg_off, {rows}, %r_sg_kstride;"));
            body.push(format!("cvt.u64.u32 %rd_sg_at, {batch};"));
            body.push("mul.lo.u64 %rd_sg_off, %rd_sg_off, %rd_sg_at;".into());
            body.push(format!("add.u64 %rd_sg_base{i}, %rd_sg_base{i}, %rd_sg_off;"));
        }
    }

    /// Arrivals that complete the barrier of a stage: one for all of its TMA loads, if any, and one for each thread
    /// that puts rows in their place.
    pub(crate) fn loaded_arrivals(&self, tma: bool) -> u32 {
        u32::from(tma) + if self.is_empty() { 0 } else { SETTLE_THREADS }
    }

    /// Puts the address of the raw slots' barriers, `offset` bytes from `smem`, in `%r_raw_bars`.
    pub(crate) fn emit_bars(&self, body: &mut Vec<String>, smem: &str, offset: u32) {
        if !self.is_empty() {
            body.push(format!("add.u32 %r_raw_bars, {smem}, {offset};"));
        }
    }

    /// Initializes the barrier of raw slot `stage`.
    pub(crate) fn emit_bar_init(&self, body: &mut Vec<String>, stage: u32) {
        if !self.is_empty() {
            body.push(format!(
                "mbarrier.init.shared::cta.b64 [%r_raw_bars + {}], {FETCH_ARRIVALS};",
                8 * stage
            ));
        }
    }

    /// The kernel's registers, and those of staging if anything is staged.
    pub(crate) fn with_registers(&self, kernels: Vec<PtxRegDecl>) -> Vec<PtxRegDecl> {
        if self.is_empty() { kernels } else { with_staging_registers(kernels) }
    }

    fn add(&mut self, from: GlobalRows<'a>, rows: u32, inner: u32, at: u32, settle: Settle, tag: &'a str) {
        let row_bytes = self.dtype.checked_tile_bytes(inner).unwrap_or(0);
        self.operands.push((StagedRows { from, rows, row_bytes, at, raw: self.raw, tag }, settle));
        self.raw += raw_operand_bytes(self.dtype, rows, inner).unwrap_or(0);
    }

    /// Adds an operand that lies K-minor, `rows` of it from address `base`, to go to byte `at` of a stage.
    pub(crate) fn add_k_minor(
        &mut self,
        base: &'a str,
        source: TileRowSource<'a>,
        rows: u32,
        at: u32,
        swizzle: SwizzleMode,
        tag: &'a str,
    ) {
        let from = GlobalRows { base, stride: "%r_sg_kstride", first: "%r_sg_kfirst", rows: source };
        let atom_bytes = stage_atom_bytes(self.dtype, swizzle, self.tile_k);
        self.add(from, rows, self.tile_k, at, Settle::Rows(Place { rows, atom_bytes, swizzle }), tag);
    }

    /// Adds a B that lies N-minor, `columns` of it, in halves where `gated`. It goes to byte `at` of a stage with
    /// swizzle `n_minor`, or K-minor with `k_minor` where the tensor cores cannot read it as it is.
    pub(crate) fn add_n_minor(
        &mut self,
        base: &'a str,
        columns: u32,
        gated: bool,
        at: u32,
        n_minor: Option<SwizzleMode>,
        k_minor: SwizzleMode,
    ) {
        let halves: &[(&'a str, &'a str)] = if gated {
            &[("%r_sg_nfirst", "NB"), ("%r_sg_nfirst_u", "NBU")]
        } else {
            &[("%r_sg_nfirst", "NB")]
        };
        let width = columns / halves.len() as u32;
        for (i, &(first, tag)) in halves.iter().enumerate() {
            let rows = TileRowSource::Direct { base_row: "%r_sg_krow", row_lim: self.k };
            let from = GlobalRows { base, stride: "%r_sg_nstride", first, rows };
            let (at, settle) = if let Some(swizzle) = n_minor {
                let atom_bytes = stage_atom_bytes(self.dtype, swizzle, width);
                let box_bytes = self.tile_k * self.dtype.checked_tile_bytes(width).unwrap_or(0);
                let place = Place { rows: self.tile_k, atom_bytes, swizzle };
                (at + i as u32 * box_bytes, Settle::Rows(place))
            } else {
                let atom_bytes = stage_atom_bytes(self.dtype, k_minor, self.tile_k);
                let place = Place { rows: columns, atom_bytes, swizzle: k_minor };
                (at + i as u32 * width * atom_bytes, Settle::Transposed(place))
            };
            self.add(from, self.tile_k, width, at, settle, tag);
        }
    }

    /// Works out what does not change between steps. K and N must be in their registers.
    pub(crate) fn emit_setup(&self, body: &mut Vec<String>) {
        if self.is_empty() {
            return;
        }
        let mut stride = |register: &str, elements: &str| {
            if self.dtype.is_block_scaled_fp4() {
                body.push(format!("shr.u32 {register}, {elements}, 1;"));
            } else {
                body.push(format!("mul.lo.u32 {register}, {elements}, {};", self.elem_bytes()));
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

    /// In the fetching warp: starts copying what step `step` needs to the stage at `stage`, with `bar` the barrier of
    /// its raw slots. `b_col` is the tile's first column of an N-minor B, and `half` how far on its other half is.
    pub(crate) fn emit_fetch(
        &self,
        body: &mut Vec<String>,
        step: &str,
        (b_col, half): (&str, &str),
        stage: &str,
        lane: &str,
        bar: &str,
    ) {
        let row_bytes = self.dtype.checked_tile_bytes(self.tile_k).unwrap_or(0);
        body.push(format!("mul.lo.u32 %r_sg_kfirst, {step}, {row_bytes};"));
        if self.n.is_some() {
            body.push(format!("mul.lo.u32 %r_sg_krow, {step}, {};", self.tile_k));
            body.push(format!("mul.lo.u32 %r_sg_nfirst, {b_col}, {};", self.elem_bytes()));
            body.push(format!("mad.lo.u32 %r_sg_nfirst_u, {half}, {}, %r_sg_nfirst;", self.elem_bytes()));
        }
        for (rows, _) in &self.operands {
            rows.emit_fetch(body, stage, lane);
        }
        body.push(format!("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [{bar}];"));
        body.push(format!("mbarrier.arrive.release.cta.shared::cta.b64 _, [{bar}];"));
    }

    /// In [`SETTLE_THREADS`], once the raw slots of the stage at `stage` are there: moves the rows to their place and
    /// shows them to the tensor cores. The caller then arrives at the stage's barrier, each thread.
    pub(crate) fn emit_settle(&self, body: &mut Vec<String>, stage: &str, thread: &str) {
        for (rows, settle) in &self.operands {
            match *settle {
                Settle::Rows(place) => rows.emit_settle(body, stage, thread, place),
                Settle::Transposed(place) => {
                    rows.emit_transpose(body, stage, thread, place, self.elem_bytes());
                }
            }
        }
        body.push("fence.proxy.async.shared::cta;".into());
    }
}
