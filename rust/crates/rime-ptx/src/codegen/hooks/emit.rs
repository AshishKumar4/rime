//! The one seam every family's emitter calls where it holds an element's values: a program's PTX over the
//! family's registers (`emit`), in registers of the program's own which its kernel has declared where it is
//! certified (`declared`), each output an FP32 register the family stores as its output's type.

use super::{
    Axis, Binary, Bits, Compare, Convert, Coordinate, Dtype, Kind, Logic, Node, Program, Unary, Value, operands,
};
use crate::codegen::inst::{
    self as ins, EmitPtx, PtxStmt, PtxInst as Typed, Operand, Reg, ScalarOp as Alu, Space,
    register as vreg_op, immediate as imm,
};
use crate::codegen::ir::{PtxKernel, PtxRegDecl, PtxType};

/// What a family holds at the element it runs a program at.
#[derive(Debug, Clone, Copy)]
pub struct Site<'a> {
    /// Each lane's FP32 register (`Program::lanes` of them).
    pub lanes: &'a [&'a str],
    /// The element's row and column, and its group where a side is laid by group or the program reads it:
    /// `.u32` registers or immediates.
    pub row: &'a str,
    pub col: &'a str,
    pub group: Option<&'a str>,
    /// The rows and columns the sides span (`.u32` registers or immediates).
    pub rows: &'a str,
    pub cols: &'a str,
    /// Each side's base address, a `.u64` register, in the program's order.
    pub sides: &'a [&'a str],
    /// The accurate forms: IEEE division, reciprocal and square root, guarded exponentials, in place of the
    /// hardware's approximate ones.
    pub accurate: bool,
}

/// Why a site cannot run a program.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SiteError {
    #[error("a site holding fewer lanes than the program reads")]
    Lanes,
    #[error("a site holding fewer side addresses than the program declares")]
    Sides,
    #[error("a program reading the group at a site that states none")]
    Group,
}

const VALUE: &str = "%hkf";
const PREDICATE: &str = "%hkp";
const SCRATCH: &str = "%hkt";
const SCRATCH_PREDICATE: &str = "%hkq";
const INDEX: &str = "%hkr";
const ADDRESS: &str = "%hkd";
const HALF: &str = "%hkh";
/// A family's side addresses and further outputs' addresses where it names them in the programs' namespace
/// (`gemm::hooked`).
const SIDE_ADDRESS: &str = "%hks";
const OUTPUT_ADDRESS: &str = "%hko";
/// An operand program's sides' addresses, A's and B's, beside the epilogue's (`gemm::hooked::Role`).
const A_SIDE_ADDRESS: &str = "%hka";
const B_SIDE_ADDRESS: &str = "%hkb";
/// Further outputs a family keeps across a row of elements to store them as it stores its own
/// (`gemm::hooked::Kept`).
pub const KEPT: &str = "%hkc";
/// A pair of halves as one word, the type `cvt` packs FP8 pairs to and from.
const PAIR: &str = "%hkw";
/// A program's unsigned values (`Kind::U32`).
const INTEGER: &str = "%hki";
/// A family's running sums of an epilogue's summed outputs over a row's run of columns
/// (`gemm::hooked::Summing`).
pub const SUM: &str = "%hku";
/// Contiguous F32 values in a side's column window.
const VECTOR_SIDE: &str = "%hkv";
/// Contiguous vector-loaded packed 16-bit side pairs (`bf16x2`/`f16x2` in `.b32`, half the registers).
const VECTOR_PAIR: &str = "%hkvp";

/// Each register bank a program writes, by its prefix (all of them `%hk`, the programs' own) and its type.
const BANKS: [(&str, PtxType); 17] = [
    (VALUE, PtxType::F32),
    (PREDICATE, PtxType::Pred),
    (SCRATCH, PtxType::F32),
    (SCRATCH_PREDICATE, PtxType::Pred),
    (INDEX, PtxType::U32),
    (ADDRESS, PtxType::U64),
    (HALF, PtxType::B16),
    (SIDE_ADDRESS, PtxType::U64),
    (OUTPUT_ADDRESS, PtxType::U64),
    (A_SIDE_ADDRESS, PtxType::U64),
    (B_SIDE_ADDRESS, PtxType::U64),
    (KEPT, PtxType::F32),
    (PAIR, PtxType::B32),
    (INTEGER, PtxType::U32),
    (SUM, PtxType::F32),
    (VECTOR_SIDE, PtxType::F32),
    (VECTOR_PAIR, PtxType::B32),
];

/// `kernel` with the program registers its body writes and reads declared, each bank as many as its body
/// names: the one place every family's kernel has them (`certify::certify_kernel`), however many programs
/// it runs (a prologue's and an epilogue's alike reuse them, each run before the next).
pub fn declared(mut kernel: PtxKernel) -> Result<PtxKernel, String> {
    let mut counts = [0_u32; BANKS.len()];
    let mut note = |reg: &Reg| {
        let name = reg.as_str();
        let Some(named) = name.strip_prefix("%hk") else { return };
        let letters = named.find(|c: char| !c.is_ascii_alphabetic()).unwrap_or(named.len());
        let (prefix, index) = name.split_at(3 + letters);
        if let (Some(bank), Ok(index)) =
            (BANKS.iter().position(|(each, _)| *each == prefix), index.parse::<u32>())
        {
            counts[bank] = counts[bank].max(index + 1);
        }
    };
    for stmt in kernel.body.stmts()? {
        if let PtxStmt::Op { guard, inst } = stmt {
            if let Some(guard) = guard {
                note(&guard.pred);
            }
            inst.map_regs(&mut |_, reg| note(reg));
        }
    }
    for ((prefix, ty), count) in BANKS.into_iter().zip(counts) {
        if count > 0 {
            if let Some(PtxRegDecl::Bank { count: existing, .. }) =
                kernel.reg_decls.iter_mut().find(|d| {
                    matches!(d, PtxRegDecl::Bank { ty: ety, prefix: ep, .. } if *ety == ty && ep == prefix)
                })
            {
                *existing = (*existing).max(count);
            } else {
                kernel.reg_decls.push(PtxRegDecl::bank(ty, prefix, count));
            }
        }
    }
    Ok(kernel)
}

fn value(program: &Program, at: Value) -> String {
    match program.kind(at) {
        Kind::F32 => format!("{VALUE}{}", at.index()),
        Kind::Pred => format!("{PREDICATE}{}", at.index()),
        Kind::U32 => format!("{INTEGER}{}", at.index()),
    }
}

fn f32_bits(value: f32) -> Operand {
    Operand::Imm(ins::Imm::F32(value.to_bits()))
}

/// Site coordinates in the public interface may be decimal constants or register names.
fn coordinate_arg(term: &str) -> Operand {
    match term.parse::<u32>() {
        Ok(value) => imm(value.into()),
        Err(_) => vreg_op(term),
    }
}

/// A program that cannot be built or run where a family's kernel needs it, as a statement no PTX parses:
/// the defect travels with the kernel to its certification (`inst::PtxBody`), which reports it.
pub fn defect(body: &mut Vec<String>, what: &str) {
    body.push(format!("hook.defect \"{what}\";"));
}

/// The program at `site`: each node in its order, into its own register; each output's FP32 register.
pub fn emit(
    body: &mut impl EmitPtx,
    program: &Program,
    site: &Site<'_>,
) -> Result<Vec<String>, SiteError> {
    emit_where(body, program, site, |_| true)
}

/// A run of elements a family makes one after another, at one place along the other coordinate and in one
/// group: `length` consecutive places along `along` (`Coordinate::Row` or `Coordinate::Col`), the first of them
/// a multiple of `length`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Run {
    pub along: Coordinate,
    pub length: u16,
}

/// Whether each of `program`'s nodes takes one value at every element of `run`, treating any lane
/// whose index bit is set in `invariant_lane_mask` as constant across `run` (e.g. per-row
/// reduction statistics `[sum0, sum1, cols, inv_cols]` during a column walk).
pub fn held_over_with_invariant_lanes(
    program: &Program,
    run: Run,
    invariant_lane_mask: u64,
) -> Vec<bool> {
    let mut held: Vec<bool> = Vec::with_capacity(program.nodes().len());
    for node in program.nodes() {
        let own = match *node {
            Node::Lane(lane) => u32::from(lane) < 64 && ((invariant_lane_mask >> lane) & 1) != 0,
            Node::Side(side) | Node::Entry(side, _) => {
                let index = program.sides()[usize::from(side)].index;
                let along = if run.along == Coordinate::Col { index.col } else { index.row };
                match along {
                    Axis::Broadcast | Axis::Slot { .. } | Axis::Slots(_) => true,
                    Axis::Block(span) | Axis::Member { span, .. } => run.length > 0 && span.is_multiple_of(run.length),
                    Axis::Periodic(period) => period == 1,
                    Axis::Part { .. } | Axis::Parts(_) => false,
                }
            }
            Node::Coordinate(coordinate) | Node::Index(coordinate) => coordinate != run.along,
            _ => true,
        };
        let operands_held = operands(node).iter().all(|operand| held[operand.index()]);
        held.push(own && operands_held);
    }
    held
}

/// Whether each of `program`'s nodes takes one value at every element of `run`: none reading a lane, which
/// each element holds its own of, the coordinate along the run, or a side at a place that moves along it. A
/// side broadcast along the run's coordinate or read at one slot of it keeps its place, and one laid in blocks
/// along it keeps it where a block is a whole number of runs long, the run starting at a multiple of its length.
/// A family runs the held nodes once at the run's first element and the rest at each (`emit_where`).
pub fn held_over(program: &Program, run: Run) -> Vec<bool> {
    held_over_with_invariant_lanes(program, run, 0)
}

/// The register `value`'s node writes (`emit`), which a family reads a held value from (`held_over`).
pub fn register(program: &Program, value: Value) -> String {
    self::value(program, value)
}

/// Register interval for one contiguous side entry. Streaming users
/// keep a single load live. CTA-invariant users retain the whole run.
#[derive(Clone, Copy, Debug)]
pub struct ColumnWindow {
    pub(crate) entry: (u8, u16),
    pub(crate) dtype: Dtype,
    pub(crate) base: u32,
    resident: u32,
}

impl ColumnWindow {
    pub(crate) fn eligible(dtype: Dtype, length: u32) -> bool {
        matches!(dtype, Dtype::F32 | Dtype::Bf16 | Dtype::F16)
            && length != 0 && (length == 2 || length.is_multiple_of(16 / dtype.bytes())
                || (length == 4 && dtype.bytes() == 2))
    }

    pub(crate) fn chunk(self) -> u32 {
        self.resident.min(16 / self.dtype.bytes())
    }

    pub(crate) fn words(self) -> u32 {
        self.resident * self.dtype.bytes() / 4
    }

    /// Index relative to the most recent refill of this operand.
    fn slot(self, element: u32) -> u32 {
        self.base + (element % self.resident) * self.dtype.bytes() / 4
    }

    pub(crate) fn load_aligned(self, body: &mut impl EmitPtx, ptr: &str, byte_off: u32) {
        let (prefix, ty) = if self.dtype == Dtype::F32 {
            (VECTOR_SIDE, PtxType::F32)
        } else {
            (VECTOR_PAIR, PtxType::B32)
        };
        let n = self.chunk() * self.dtype.bytes() / 4;
        for e in (0..self.resident).step_by(self.chunk() as usize) {
            let base = self.slot(e);
            body.emit(PtxStmt::instruction(Typed::Load {
                space: Space::Global, ty,
                dst: (base..base + n).map(|r| format!("{prefix}{r}").into()).collect(),
                addr: (ptr, byte_off + e * self.dtype.bytes()).into(),
            }));
        }
    }
}

/// Packed halves and F32 values occupy separate register files.
#[derive(Clone, Copy, Default)]
pub(crate) struct ColumnSlots {
    floats: u32,
    pairs: u32,
}

impl ColumnSlots {
    pub(crate) fn reserve(&mut self, entry: (u8, u16), dtype: Dtype, resident: u32) -> ColumnWindow {
        let next = if dtype == Dtype::F32 { &mut self.floats } else { &mut self.pairs };
        let window = ColumnWindow { entry, dtype, base: *next, resident };
        *next += window.words();
        window
    }
}

/// Full-width unparted columns used by GEMM and row hooks.
pub fn col_vector_sides(program: &Program, length: u32) -> Vec<ColumnWindow> {
    column_windows(program, length, false)
}

/// Includes column parts and narrow, naturally aligned row vectors.
pub fn col_vector_entries(program: &Program, length: u32) -> Vec<ColumnWindow> {
    column_windows(program, length, true)
}

fn column_windows(program: &Program, length: u32, allow_parts: bool) -> Vec<ColumnWindow> {
    let mut slots = ColumnSlots::default();
    let mut out = Vec::new();
    for (idx, laid) in program.sides().iter().enumerate() {
        let side = idx as u8;
        if !ColumnWindow::eligible(laid.dtype, length)
            || matches!(laid.index.row, Axis::Slots(_) | Axis::Parts(_))
            || (!allow_parts && (laid.index.col != Axis::Block(1)
                || !length.is_multiple_of(16 / laid.dtype.bytes())))
        {
            continue;
        }
        let chunk = length.min(16 / laid.dtype.bytes());
        match laid.index.col {
            Axis::Block(1) | Axis::Part { .. } => {
                if program.nodes().contains(&Node::Side(side)) {
                    out.push(slots.reserve((side, 0), laid.dtype, chunk));
                }
            }
            Axis::Parts(count) => {
                for at in 0..count {
                    if program.nodes().contains(&Node::Entry(side, at)) {
                        out.push(slots.reserve((side, at), laid.dtype, chunk));
                    }
                }
            }
            _ => {}
        }
    }
    out
}

/// Load one streaming window, clamping individual addresses on a ragged tail.
fn emit_load_col_entry_vec<B: EmitPtx>(
    body: &mut B, program: &Program, site: &Site<'_>, window: ColumnWindow, tag: &str,
) {
    let entry = window.entry;
    let (side, part) = entry;
    let length = window.chunk();
    let base_slot = window.base;
    let align_mask = length * window.dtype.bytes() - 1;
    let ltag = format!("{tag}_{side}_{part}");
    // Fast-path eligibility: `col < cols && (cols - col) >= length && (addr & align_mask) == 0`.
    body.emit(PtxStmt::scalar(Alu::SetpLtU32, &format!("{SCRATCH_PREDICATE}1"), [coordinate_arg(site.col), coordinate_arg(site.cols)]));
    body.emit(PtxStmt::scalar(Alu::SubU32, &format!("{INDEX}4"), [coordinate_arg(site.cols), coordinate_arg(site.col)]));
    body.emit(PtxStmt::scalar(Alu::SetpGeU32, &format!("{SCRATCH_PREDICATE}2"), [vreg_op(&format!("{INDEX}4")), imm(length as u64)]));
    body.emit(PtxStmt::scalar(Alu::AndPred, &format!("{SCRATCH_PREDICATE}1"), [vreg_op(&format!("{SCRATCH_PREDICATE}1")), vreg_op(&format!("{SCRATCH_PREDICATE}2"))]));
    emit_side_addr(body, program, site, entry);
    body.emit(PtxStmt::scalar(Alu::CvtU32U64, &format!("{INDEX}4"), [vreg_op(&format!("{ADDRESS}0"))]));
    body.emit(PtxStmt::scalar(Alu::AndB32, &format!("{INDEX}4"), [vreg_op(&format!("{INDEX}4")), imm(align_mask as u64)]));
    body.emit(PtxStmt::scalar(Alu::SetpEqU32, &format!("{SCRATCH_PREDICATE}2"), [vreg_op(&format!("{INDEX}4")), imm(0)]));
    body.emit(PtxStmt::scalar(Alu::AndPred, &format!("{SCRATCH_PREDICATE}1"), [vreg_op(&format!("{SCRATCH_PREDICATE}1")), vreg_op(&format!("{SCRATCH_PREDICATE}2"))]));
    body.emit(PtxStmt::guarded(&format!("{SCRATCH_PREDICATE}1"), true, Typed::Bra { target: format!("L_HKV_SC_{ltag}") }));
    window.load_aligned(body, &format!("{ADDRESS}0"), 0);
    body.emit(PtxStmt::instruction(Typed::Bra { target: format!("L_HKV_END_{ltag}") }));
    body.emit(PtxStmt::Label(format!("L_HKV_SC_{ltag}")));
    body.emit(PtxStmt::scalar(Alu::SubU32, &format!("{INDEX}5"), [coordinate_arg(site.cols), imm(1)]));
    let scalar_site = Site { col: &format!("{INDEX}4"), ..*site };
    let emit_clamped_col = |body: &mut B, e: u32| {
        if e == 0 {
            body.emit(PtxStmt::scalar(Alu::MinU32, &format!("{INDEX}4"), [coordinate_arg(site.col), vreg_op(&format!("{INDEX}5"))]));
        } else {
            body.emit(PtxStmt::scalar(Alu::AddU32, &format!("{INDEX}4"), [coordinate_arg(site.col), imm(e as u64)]));
            body.emit(PtxStmt::scalar(Alu::SetpLtU32, &format!("{SCRATCH_PREDICATE}1"), [vreg_op(&format!("{INDEX}4")), coordinate_arg(site.col)]));
            body.emit(PtxStmt::scalar(Alu::SelpU32, &format!("{INDEX}4"), [vreg_op(&format!("{INDEX}5")), vreg_op(&format!("{INDEX}4")), vreg_op(&format!("{SCRATCH_PREDICATE}1"))]));
            body.emit(PtxStmt::scalar(Alu::MinU32, &format!("{INDEX}4"), [vreg_op(&format!("{INDEX}4")), vreg_op(&format!("{INDEX}5"))]));
        }
    };
    match window.dtype {
        Dtype::F32 => {
            for e in 0..length {
                emit_clamped_col(body, e);
                emit_side(body, program, &scalar_site, entry, &format!("{VECTOR_SIDE}{}", base_slot + e));
            }
        }
        Dtype::Bf16 | Dtype::F16 => {
            for p in 0..length / 2 {
                emit_clamped_col(body, p * 2);
                emit_side_addr(body, program, &scalar_site, entry);
                body.emit(PtxStmt::instruction(Typed::Load { space: ins::Space::Global, ty: PtxType::B16, dst: vec![format!("{HALF}0").into()], addr: ins::Addr::from(format!("{ADDRESS}0").as_str()) }));
                emit_clamped_col(body, p * 2 + 1);
                emit_side_addr(body, program, &scalar_site, entry);
                body.emit(PtxStmt::instruction(Typed::Load { space: ins::Space::Global, ty: PtxType::B16, dst: vec![format!("{HALF}1").into()], addr: ins::Addr::from(format!("{ADDRESS}0").as_str()) }));
                body.emit(PtxStmt::instruction(Typed::Pack { wide: false, dst: format!("{VECTOR_PAIR}{}", base_slot + p).into(), srcs: vec![format!("{HALF}0").into(), format!("{HALF}1").into()] }));
            }
        }
        _ => unreachable!(),
    }
    body.emit(PtxStmt::Label(format!("L_HKV_END_{ltag}")));
}

/// Each side owns one vector register window. Advance the window when
/// its own scalar width exhausts the current 16 bytes.
pub(crate) fn load_column_windows(
    body: &mut impl EmitPtx, program: &Program, site: &Site<'_>, sides: &[ColumnWindow],
    element: u32, aligned: bool, tag: &str,
) {
    for &window in sides {
        if element.is_multiple_of(window.chunk()) {
            if aligned {
                emit_side_addr(body, program, site, window.entry);
                window.load_aligned(body, &format!("{ADDRESS}0"), 0);
            } else {
                emit_load_col_entry_vec(body, program, site, window, &format!("{tag}_{element}"));
            }
        }
    }
}

/// [`emit`] of the nodes `wanted` names alone, each into its own register, every output's register returned:
/// a family runs those a run holds (`held_over`) once and the rest at each of its elements, each reading the
/// held ones' registers as they were written.
pub fn emit_where(
    body: &mut impl EmitPtx,
    program: &Program,
    site: &Site<'_>,
    wanted: impl Fn(usize) -> bool,
) -> Result<Vec<String>, SiteError> {
    emit_where_preloaded(body, program, site, wanted, &[], 0)
}

/// Read each preloaded side or part from its own resident register interval.
pub fn emit_where_preloaded<B: EmitPtx>(
    body: &mut B,
    program: &Program,
    site: &Site<'_>,
    wanted: impl Fn(usize) -> bool,
    preloaded: &[ColumnWindow],
    elem_idx: u32,
) -> Result<Vec<String>, SiteError> {
    if site.lanes.len() < usize::from(program.lanes()) {
        return Err(SiteError::Lanes);
    }
    if site.sides.len() < program.sides().len() {
        return Err(SiteError::Sides);
    }
    if program.reads_group() && site.group.is_none() {
        return Err(SiteError::Group);
    }
    let emit_preloaded_or_side = |body: &mut B, entry: (u8, u16), dst: &str| {
        if let Some(window) = preloaded.iter().find(|w| w.entry == entry) {
            let word = window.slot(elem_idx);
            match window.dtype {
                Dtype::F32 => body.emit(PtxStmt::scalar(Alu::MovF32, dst, [vreg_op(&format!("{VECTOR_SIDE}{word}"))])),
                Dtype::Bf16 => {
                    if elem_idx.is_multiple_of(2) {
                        body.emit(PtxStmt::scalar(Alu::ShlB32, &format!("{INDEX}3"), [vreg_op(&format!("{VECTOR_PAIR}{word}")), imm(16)]));
                    } else {
                        body.emit(PtxStmt::scalar(Alu::AndB32, &format!("{INDEX}3"), [vreg_op(&format!("{VECTOR_PAIR}{word}")), ins::Operand::Imm(ins::Imm::Hex(0xffff0000))]));
                    }
                    body.emit(PtxStmt::scalar(Alu::MovB32, dst, [vreg_op(&format!("{INDEX}3"))]));
                }
                Dtype::F16 => {
                    body.emit(PtxStmt::instruction(Typed::Unpack { wide: false, dst: vec![format!("{HALF}0").into(), format!("{HALF}1").into()], src: format!("{VECTOR_PAIR}{word}").into() }));
                    let h = if elem_idx.is_multiple_of(2) { format!("{HALF}0") } else { format!("{HALF}1") };
                    body.emit(PtxStmt::scalar(Alu::CvtF32F16, dst, [vreg_op(&h)]));
                }
                _ => unreachable!(),
            }
        } else {
            emit_side(body, program, site, entry, dst);
        }
    };
    for (at, node) in program.nodes().iter().enumerate() {
        if !wanted(at) {
            continue;
        }
        let dst = value(program, Value(at as u16));
        let of = |operand: Value| value(program, operand);
        let binary = |op, a, b| PtxStmt::scalar(op, &dst, [of(a), of(b)].map(|name| Operand::Reg(name.into())));
        match *node {
            Node::Lane(lane) => {
                let op = match program.lane_kind(lane) {
                    Kind::U32 => Alu::MovB32,
                    Kind::F32 | Kind::Pred => Alu::MovF32,
                };
                body.emit(PtxStmt::scalar(op, &dst, [vreg_op(site.lanes[usize::from(lane)])]));
            }
            Node::Side(side) => emit_preloaded_or_side(body, (side, 0), &dst),
            Node::Entry(side, at) => emit_preloaded_or_side(body, (side, at), &dst),
            Node::Coordinate(axis) | Node::Index(axis) => {
                let source = coordinate_arg(match axis {
                    Coordinate::Row => site.row,
                    Coordinate::Col => site.col,
                    Coordinate::Group => site.group.ok_or(SiteError::Group)?,
                });
                if matches!(node, Node::Index(_)) {
                    body.emit(PtxStmt::scalar(Alu::MovU32, &dst, [source]));
                } else {
                    let ix = format!("{INDEX}0");
                    body.emit(PtxStmt::scalar(Alu::MovU32, &ix, [source]));
                    body.emit(PtxStmt::scalar(Alu::CvtF32U32, &dst, [vreg_op(&ix)]));
                }
            }
            Node::Constant(bits) => body.emit(PtxStmt::scalar(Alu::MovF32, &dst, [Operand::Imm(ins::Imm::F32(bits))])),
            Node::Integer(bits) => body.emit(PtxStmt::scalar(Alu::MovU32, &dst, [Operand::Imm(ins::Imm::Hex(bits.into()))])),
            Node::Convert(op, a) => {
                let op = match op {
                    Convert::ToF32 => Alu::CvtF32U32,
                    Convert::ToU32 => Alu::CvtU32F32,
                    Convert::FromBits | Convert::ToBits => Alu::MovB32,
                };
                body.emit(PtxStmt::scalar(op, &dst, [Operand::Reg(of(a).into())]));
            }
            Node::Unary(op, a) => emit_unary(body, op, &of(a), &dst, site.accurate),
            Node::Bits(op, a, b) => body.emit(binary(match op {
                Bits::And => Alu::AndB32,
                Bits::Or => Alu::OrB32,
                Bits::Xor => Alu::XorB32,
                Bits::Shl => Alu::ShlB32,
                Bits::Shr => Alu::ShrU32,
                Bits::Add => Alu::AddU32,
                Bits::Sub => Alu::SubU32,
                Bits::Mul => Alu::MulLoU32,
            }, a, b)),
            Node::Binary(op, a, b) => body.emit(binary(match op {
                Binary::Add if site.accurate => Alu::AddRnF32,
                Binary::Add => Alu::AddF32,
                Binary::Sub if site.accurate => Alu::SubRnF32,
                Binary::Sub => Alu::SubF32,
                Binary::Mul if site.accurate => Alu::MulRnF32,
                Binary::Mul => Alu::MulF32,
                Binary::Div if site.accurate => Alu::DivF32,
                Binary::Div => Alu::DivApproxF32,
                Binary::Max => Alu::MaxNanF32,
                Binary::Min => Alu::MinNanF32,
            }, a, b)),
            Node::Compare(op, a, b) => {
                let (unsigned, float) = match op {
                    Compare::Lt => (Alu::SetpLtU32, Alu::SetpLtF32),
                    Compare::Le => (Alu::SetpLeU32, Alu::SetpLeF32),
                    Compare::Gt => (Alu::SetpGtU32, Alu::SetpGtF32),
                    Compare::Ge => (Alu::SetpGeU32, Alu::SetpGeF32),
                    Compare::Eq => (Alu::SetpEqU32, Alu::SetpEqF32),
                    Compare::Ne => (Alu::SetpNeU32, Alu::SetpNeuF32),
                };
                body.emit(binary(if program.kind(a) == Kind::U32 { unsigned } else { float }, a, b));
            }
            Node::Logic(Logic::And, a, b) => body.emit(binary(Alu::AndPred, a, b)),
            Node::Logic(Logic::Or, a, b) => body.emit(binary(Alu::OrPred, a, b)),
            Node::Not(a) => body.emit(PtxStmt::scalar(Alu::NotPred, &dst, [Operand::Reg(of(a).into())])),
            Node::Select(p, a, b) => {
                let op = if program.kind(a) == Kind::U32 { Alu::SelpB32 } else { Alu::SelpF32 };
                body.emit(PtxStmt::scalar(op, &dst, [of(a), of(b), of(p)].map(|name| Operand::Reg(name.into()))));
            }
            Node::Round(dtype, a) => emit_round(body, dtype, &of(a), &dst),
        }
    }
    Ok(program
        .outputs()
        .iter()
        .map(|output| value(program, output.value))
        .collect())
}

/// A run's place: the runs of `span` over `extent` and the element's, `ceil(extent / span)` and `coordinate / span`
/// (`{INDEX}1`, `{INDEX}2`).
fn emit_run(body: &mut impl EmitPtx, coordinate: &str, extent: &str, span: u16) {
    body.emit(PtxStmt::scalar(Alu::MovU32, &format!("{INDEX}1"), [coordinate_arg(extent)]));
    if span == 1 {
        body.emit(PtxStmt::scalar(Alu::MovU32, &format!("{INDEX}2"), [coordinate_arg(coordinate)]));
        return;
    }
    body.emit(PtxStmt::scalar(Alu::RemU32, &format!("{INDEX}2"), [vreg_op(&format!("{INDEX}1")), imm(span as u64)]));
    body.emit(PtxStmt::scalar(Alu::DivU32, &format!("{INDEX}1"), [vreg_op(&format!("{INDEX}1")), imm(span as u64)]));
    body.emit(PtxStmt::scalar(Alu::SetpNeU32, &format!("{SCRATCH_PREDICATE}0"), [vreg_op(&format!("{INDEX}2")), imm(0)]));
    body.emit(PtxStmt::scalar(Alu::SelpU32, &format!("{INDEX}2"), [imm(1), imm(0), vreg_op(&format!("{SCRATCH_PREDICATE}0"))]));
    body.emit(PtxStmt::scalar(Alu::AddU32, &format!("{INDEX}1"), [vreg_op(&format!("{INDEX}1")), vreg_op(&format!("{INDEX}2"))]));
    body.emit(PtxStmt::scalar(Alu::DivU32, &format!("{INDEX}2"), [coordinate_arg(coordinate), imm(span as u64)]));
}

/// Computes the 64-bit global byte address of `side`'s element at `site` into `%hkd0`.
pub(crate) fn emit_side_addr<B: EmitPtx>(body: &mut B, program: &Program, site: &Site<'_>, (side, entry): (u8, u16)) {
    let laid = program.sides()[usize::from(side)];
    // Its place, laid row-major, in 64 bits: a side spans any extent. Each dimension's extent and the element's
    // place along it are `{INDEX}1` and `{INDEX}2`.
    let at = format!("{ADDRESS}0");
    let group = site.group.filter(|_| laid.index.group).map_or(imm(0), coordinate_arg);
    body.emit(PtxStmt::scalar(Alu::MovU32, &format!("{INDEX}0"), [group]));
    body.emit(PtxStmt::scalar(Alu::CvtU64U32, &at, [vreg_op(&format!("{INDEX}0"))]));
    let inner = |body: &mut B| {
        body.emit(PtxStmt::scalar(Alu::CvtU64U32, &format!("{ADDRESS}1"), [vreg_op(&format!("{INDEX}1"))]));
        body.emit(PtxStmt::scalar(Alu::CvtU64U32, &format!("{ADDRESS}2"), [vreg_op(&format!("{INDEX}2"))]));
        body.emit(PtxStmt::scalar(Alu::MadLoU64, &at, [vreg_op(&at), vreg_op(&format!("{ADDRESS}1")), vreg_op(&format!("{ADDRESS}2"))]));
    };
    for (axis, coordinate, extent) in [
        (laid.index.row.at_entry(entry), site.row, site.rows),
        (laid.index.col.at_entry(entry), site.col, site.cols),
    ] {
        match axis {
            // A whole axis is read at its entry (`at_entry`), never itself.
            Axis::Broadcast | Axis::Slots(_) | Axis::Parts(_) => continue,
            Axis::Block(span) | Axis::Member { span, .. } => {
                emit_run(body, coordinate, extent, span);
                inner(body);
                if let Axis::Member { at: member, count, .. } = axis {
                    body.emit(PtxStmt::scalar(Alu::MovU32, &format!("{INDEX}1"), [imm(count as u64)]));
                    body.emit(PtxStmt::scalar(Alu::MovU32, &format!("{INDEX}2"), [imm(member as u64)]));
                    inner(body);
                }
            }
            // Its period, and the element's place in it: `coordinate % period`.
            Axis::Periodic(period) => {
                body.emit(PtxStmt::scalar(Alu::MovU32, &format!("{INDEX}1"), [imm(period as u64)]));
                if period.is_power_of_two() {
                    body.emit(PtxStmt::scalar(Alu::AndB32, &format!("{INDEX}2"), [coordinate_arg(coordinate), imm((period - 1) as u64)]));
                } else {
                    body.emit(PtxStmt::scalar(Alu::RemU32, &format!("{INDEX}2"), [coordinate_arg(coordinate), imm(period as u64)]));
                }
                inner(body);
            }
            // Fixed slot `at` of `count`, independent of the coordinate.
            Axis::Slot { at: slot, count } => {
                body.emit(PtxStmt::scalar(Alu::MovU32, &format!("{INDEX}1"), [imm(count as u64)]));
                body.emit(PtxStmt::scalar(Alu::MovU32, &format!("{INDEX}2"), [imm(slot as u64)]));
                inner(body);
            }
            // Contiguous part `at` of `count` along this axis: `at * extent + coordinate` in 64 bits.
            Axis::Part { at: part, count } => {
                body.emit(PtxStmt::scalar(Alu::MovU32, &format!("{INDEX}1"), [coordinate_arg(extent)]));
                body.emit(PtxStmt::scalar(Alu::MovU32, &format!("{INDEX}2"), [coordinate_arg(coordinate)]));
                body.emit(PtxStmt::scalar(Alu::CvtU64U32, &format!("{ADDRESS}1"), [vreg_op(&format!("{INDEX}1"))]));
                body.emit(PtxStmt::scalar(Alu::CvtU64U32, &format!("{ADDRESS}2"), [vreg_op(&format!("{INDEX}2"))]));
                body.emit(PtxStmt::scalar(Alu::MulLoU64, &format!("{ADDRESS}3"), [vreg_op(&format!("{ADDRESS}1")), imm(part as u64)]));
                body.emit(PtxStmt::scalar(Alu::AddU64, &format!("{ADDRESS}2"), [vreg_op(&format!("{ADDRESS}2")), vreg_op(&format!("{ADDRESS}3"))]));
                body.emit(PtxStmt::scalar(Alu::MulLoU64, &format!("{ADDRESS}1"), [vreg_op(&format!("{ADDRESS}1")), imm(count as u64)]));
                body.emit(PtxStmt::scalar(Alu::MadLoU64, &at, [vreg_op(&at), vreg_op(&format!("{ADDRESS}1")), vreg_op(&format!("{ADDRESS}2"))]));
            }
        }
    }
    body.emit(PtxStmt::scalar(Alu::MulLoU64, &at, [vreg_op(&at), imm(laid.dtype.bytes().into())]));
    body.emit(PtxStmt::scalar(Alu::AddU64, &at, [vreg_op(&at), vreg_op(site.sides[usize::from(side)])]));
}

/// `dst`, the side operand's value of the element: its place over the axes it spans, outermost first
/// (`[group, row / span, col / span]`, a member's run then its place in the run; a whole axis's at the read's
/// `entry`, `Axis::at_entry`), then its load as its type.
fn emit_side(body: &mut impl EmitPtx, program: &Program, site: &Site<'_>, (side, entry): (u8, u16), dst: &str) {
    let laid = program.sides()[usize::from(side)];
    emit_side_addr(body, program, site, (side, entry));
    emit_load(body, laid.dtype, &format!("{ADDRESS}0"), dst);
}

/// `dst`, the value of `dtype` at the global address in `address`, as a program reads it: an FP32 value widened
/// from its type, a mask's predicate, or an unsigned value zero-extended (`Dtype::kind`).
pub(crate) fn emit_load(body: &mut impl EmitPtx, dtype: Dtype, address: &str, dst: &str) {
    emit_load_in(body, Space::Global, dtype, address, dst);
}

/// [`emit_load`] from state space `space` (`global`, or `shared` where a kernel staged the value).
pub(crate) fn emit_load_in(body: &mut impl EmitPtx, space: Space, dtype: Dtype, address: &str, dst: &str) {
    let half = format!("{HALF}0");
    let byte = format!("{INDEX}3");
    let (ty, target) = match dtype {
        Dtype::F32 => (PtxType::F32, dst),
        Dtype::Bf16 | Dtype::F16 => (PtxType::B16, half.as_str()),
        Dtype::F8E4M3 | Dtype::F8E5M2 | Dtype::F8E8M0 | Dtype::Pred => (PtxType::U8, byte.as_str()),
        Dtype::U8 => (PtxType::U8, dst),
        Dtype::U32 => (PtxType::U32, dst),
    };
    body.emit(PtxStmt::instruction(Typed::Load { space, ty, dst: vec![target.into()], addr: address.into() }));
    match dtype {
        Dtype::F32 | Dtype::U8 | Dtype::U32 => {}
        Dtype::Bf16 => body.emit(PtxStmt::scalar(Alu::CvtF32Bf16, dst, [vreg_op(&half)])),
        Dtype::F16 => body.emit(PtxStmt::scalar(Alu::CvtF32F16, dst, [vreg_op(&half)])),
        Dtype::F8E4M3 => emit_e4m3_byte(body, &byte, dst),
        Dtype::F8E5M2 => emit_e5m2_byte(body, &byte, dst),
        Dtype::F8E8M0 => emit_e8m0_byte(body, &byte, dst),
        Dtype::Pred => body.emit(PtxStmt::scalar(Alu::SetpNeU32, dst, [vreg_op(&byte), imm(0)])),
    }
}

/// Loads one signed 8-bit integer from `space` (`global` or `shared`) at `address` and widens
/// it to FP32 in `dst` via sign-extending shifts (`%hkr3` `.u32` and `%hkw0` `.b32`).
pub(crate) fn emit_load_s8_in(body: &mut impl EmitPtx, space: Space, address: &str, dst: &str) {
    emit_load_in(body, space, Dtype::U8, address, &format!("{INDEX}3"));
    body.emit(PtxStmt::scalar(Alu::ShlB32, &format!("{PAIR}0"), [vreg_op(&format!("{INDEX}3")), imm(24)]));
    body.emit(PtxStmt::scalar(Alu::ShrS32, &format!("{PAIR}0"), [vreg_op(&format!("{PAIR}0")), imm(24)]));
    body.emit(PtxStmt::scalar(Alu::CvtF32S32, dst, [vreg_op(&format!("{PAIR}0"))]));
}

/// `%hkd0`, the 64-bit global byte address of `(row, col)` in a `[_, cols]` buffer of `dtype` at `base`.
pub(crate) fn emit_stored_address(
    body: &mut impl EmitPtx,
    dtype: Dtype,
    base: &str,
    row: &str,
    col: &str,
    cols: &str,
) {
    body.emit(PtxStmt::scalar(Alu::MovU32, &format!("{INDEX}0"), [coordinate_arg(cols)]));
    body.emit(PtxStmt::scalar(Alu::MulWideU32, &format!("{ADDRESS}0"), [coordinate_arg(row), vreg_op(&format!("{INDEX}0"))]));
    body.emit(PtxStmt::scalar(Alu::CvtU64U32, &format!("{ADDRESS}1"), [coordinate_arg(col)]));
    body.emit(PtxStmt::scalar(Alu::AddU64, &format!("{ADDRESS}0"), [vreg_op(&format!("{ADDRESS}0")), vreg_op(&format!("{ADDRESS}1"))]));
    body.emit(PtxStmt::scalar(Alu::MulLoU64, &format!("{ADDRESS}0"), [vreg_op(&format!("{ADDRESS}0")), imm(dtype.bytes().into())]));
    body.emit(PtxStmt::scalar(Alu::AddU64, &format!("{ADDRESS}0"), [vreg_op(&format!("{ADDRESS}0")), vreg_op(base)]));
}

/// Stores `value` (an FP32 register, or a predicate register for `Dtype::Pred`) as `dtype` to `address`.
pub(crate) trait HookBody: EmitPtx {
    fn invalid_output(&mut self, reason: &str);
}

impl HookBody for ins::PtxBody {
    fn invalid_output(&mut self, reason: &str) {
        self.record_defect(reason.to_owned());
    }
}

impl HookBody for Vec<String> {
    fn invalid_output(&mut self, reason: &str) {
        defect(self, reason);
    }
}

pub(crate) fn emit_store(body: &mut impl HookBody, value: &str, dtype: Dtype, address: &str) {
    match dtype {
        Dtype::F32 => body.emit(PtxStmt::instruction(Typed::Store { space: ins::Space::Global, ty: PtxType::F32, src: vec![vreg_op(value)], addr: address.into() })),
        Dtype::Pred => {
            body.emit(PtxStmt::scalar(Alu::SelpU32, &format!("{INDEX}3"), [imm(1), imm(0), vreg_op(value)]));
            body.emit(PtxStmt::instruction(Typed::Store { space: ins::Space::Global, ty: PtxType::U8, src: vec![vreg_op(&format!("{INDEX}3"))], addr: address.into() }));
        }
        Dtype::Bf16 => {
            body.emit(PtxStmt::scalar(Alu::CvtBf16F32, &format!("{HALF}0"), [vreg_op(value)]));
            body.emit(PtxStmt::instruction(Typed::Store { space: ins::Space::Global, ty: PtxType::B16, src: vec![vreg_op(&format!("{HALF}0"))], addr: address.into() }));
        }
        Dtype::F16 => {
            body.emit(PtxStmt::scalar(Alu::CvtF16F32, &format!("{HALF}0"), [vreg_op(value)]));
            body.emit(PtxStmt::instruction(Typed::Store { space: ins::Space::Global, ty: PtxType::B16, src: vec![vreg_op(&format!("{HALF}0"))], addr: address.into() }));
        }
        Dtype::F8E4M3 => {
            body.emit(PtxStmt::scalar(Alu::CvtE4m3x2F32, &format!("{HALF}0"), [vreg_op(value), vreg_op(value)]));
            body.emit(PtxStmt::instruction(Typed::Pack { wide: false, dst: format!("{PAIR}0").into(), srcs: vec![format!("{HALF}0").into(), format!("{HALF}0").into()] }));
            body.emit(PtxStmt::scalar(Alu::AndB32, &format!("{INDEX}3"), [vreg_op(&format!("{PAIR}0")), imm(255)]));
            body.emit(PtxStmt::instruction(Typed::Store { space: ins::Space::Global, ty: PtxType::U8, src: vec![vreg_op(&format!("{INDEX}3"))], addr: address.into() }));
        }
        Dtype::F8E5M2 => {
            emit_e5m2_nonsat_byte(body, value, &format!("{INDEX}3"));
            body.emit(PtxStmt::instruction(Typed::Store { space: ins::Space::Global, ty: PtxType::U8, src: vec![vreg_op(&format!("{INDEX}3"))], addr: address.into() }));
        }
        Dtype::F8E8M0 | Dtype::U8 | Dtype::U32 => {
            body.invalid_output("an unsigned or e8m0 hook output cannot be stored");
        }
    }
}

/// `dst`, the E4M3 code in the low byte of `byte` (a `.u32`), by its fields on every target: its exponent rebiased
/// into FP32's, a subnormal's mantissa times 2^-9, its sign, and NaN for `0x7f`, as `cvt.rn.f16x2.e4m3x2` gives it.
fn emit_e4m3_byte(body: &mut impl EmitPtx, byte: &str, dst: &str) {
    let [sign, exponent, mantissa, bits, small] = [4, 5, 6, 7, 8].map(|i| format!("{INDEX}{i}"));
    body.emit(PtxStmt::scalar(Alu::AndB32, &sign, [vreg_op(byte), imm(128)]));
    body.emit(PtxStmt::scalar(Alu::ShlB32, &sign, [vreg_op(&sign), imm(24)]));
    body.emit(PtxStmt::scalar(Alu::ShrU32, &exponent, [vreg_op(byte), imm(3)]));
    body.emit(PtxStmt::scalar(Alu::AndB32, &exponent, [vreg_op(&exponent), imm(15)]));
    body.emit(PtxStmt::scalar(Alu::AndB32, &mantissa, [vreg_op(byte), imm(7)]));
    body.emit(PtxStmt::scalar(Alu::AddU32, &bits, [vreg_op(&exponent), imm(120)]));
    body.emit(PtxStmt::scalar(Alu::ShlB32, &bits, [vreg_op(&bits), imm(23)]));
    body.emit(PtxStmt::scalar(Alu::ShlB32, &small, [vreg_op(&mantissa), imm(20)]));
    body.emit(PtxStmt::scalar(Alu::OrB32, &bits, [vreg_op(&bits), vreg_op(&small)]));
    body.emit(PtxStmt::scalar(Alu::CvtF32U32, &format!("{SCRATCH}4"), [vreg_op(&mantissa)]));
    body.emit(PtxStmt::scalar(Alu::MulF32, &format!("{SCRATCH}4"), [vreg_op(&format!("{SCRATCH}4")), ins::Operand::Imm(ins::Imm::F32(0x3B000000))]));
    body.emit(PtxStmt::scalar(Alu::MovB32, &small, [vreg_op(&format!("{SCRATCH}4"))]));
    body.emit(PtxStmt::scalar(Alu::SetpEqU32, &format!("{SCRATCH_PREDICATE}1"), [vreg_op(&exponent), imm(0)]));
    body.emit(PtxStmt::scalar(Alu::SelpU32, &bits, [vreg_op(&small), vreg_op(&bits), vreg_op(&format!("{SCRATCH_PREDICATE}1"))]));
    body.emit(PtxStmt::scalar(Alu::OrB32, &bits, [vreg_op(&bits), vreg_op(&sign)]));
    body.emit(PtxStmt::scalar(Alu::AndB32, &small, [vreg_op(byte), imm(127)]));
    body.emit(PtxStmt::scalar(Alu::SetpEqU32, &format!("{SCRATCH_PREDICATE}1"), [vreg_op(&small), imm(127)]));
    body.emit(PtxStmt::scalar(Alu::SelpU32, &bits, [ins::Operand::Imm(ins::Imm::Hex(0x7FC00000)), vreg_op(&bits), vreg_op(&format!("{SCRATCH_PREDICATE}1"))]));
    body.emit(PtxStmt::scalar(Alu::MovB32, dst, [vreg_op(&bits)]));
}

fn emit_e5m2_byte(body: &mut impl EmitPtx, byte: &str, dst: &str) {
    body.emit(PtxStmt::scalar(Alu::ShlB32, &format!("{INDEX}2"), [vreg_op(byte), imm(8)]));
    body.emit(PtxStmt::scalar(Alu::CvtU16U32, &format!("{HALF}0"), [vreg_op(&format!("{INDEX}2"))]));
    body.emit(PtxStmt::scalar(Alu::CvtF32F16, dst, [vreg_op(&format!("{HALF}0"))]));
}

/// Decodes one OCP UE8M0 scale byte in `byte` (`0..=255`) to exact FP32 in `dst`:
/// `0x00 -> 2^-127` (`0x00400000`), `1..=254 -> 2^(e-127)`, `0xFF -> quiet NaN` (`0x7FC00000`).
fn emit_e8m0_byte(body: &mut impl EmitPtx, byte: &str, dst: &str) {
    let bits = format!("{INDEX}4");
    body.emit(PtxStmt::scalar(Alu::SetpEqU32, &format!("{SCRATCH_PREDICATE}1"), [vreg_op(byte), imm(0)]));
    body.emit(PtxStmt::scalar(Alu::ShlB32, &bits, [vreg_op(byte), imm(23)]));
    body.emit(PtxStmt::scalar(Alu::SelpU32, &bits, [ins::Operand::Imm(ins::Imm::Hex(0x00400000)), vreg_op(&bits), vreg_op(&format!("{SCRATCH_PREDICATE}1"))]));
    body.emit(PtxStmt::scalar(Alu::SetpEqU32, &format!("{SCRATCH_PREDICATE}1"), [vreg_op(byte), imm(255)]));
    body.emit(PtxStmt::scalar(Alu::SelpU32, &bits, [ins::Operand::Imm(ins::Imm::Hex(0x7FC00000)), vreg_op(&bits), vreg_op(&format!("{SCRATCH_PREDICATE}1"))]));
    body.emit(PtxStmt::scalar(Alu::MovB32, dst, [vreg_op(&bits)]));
}

/// Encodes FP32 `val_f32` into the low 8 bits of `dst_u32` (`.u32`) as non-saturating IEEE/OCP
/// `E5M2`: finite `|x| < 61440.0` rounds identically under `cvt.rn.satfinite.e5m2x2.f32`;
/// `|x| >= 61440.0` (including the exact odd-LSB tie `61440.0` and `±Inf`) becomes signed infinity
/// (`0x7c` / `0xfc`); `NaN` stays `NaN`. Uses only `%hk*` scratch registers (`declared`).
pub fn emit_e5m2_nonsat_byte(body: &mut impl EmitPtx, val_f32: &str, dst_u32: &str) {
    body.emit(PtxStmt::scalar(Alu::CvtE5m2x2F32, &format!("{HALF}0"), [ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op(val_f32)]));
    body.emit(PtxStmt::instruction(Typed::Pack { wide: false, dst: format!("{PAIR}0").into(), srcs: vec![format!("{HALF}0").into(), format!("{HALF}0").into()] }));
    body.emit(PtxStmt::scalar(Alu::AndB32, dst_u32, [vreg_op(&format!("{PAIR}0")), imm(255)]));
    body.emit(PtxStmt::scalar(Alu::AbsF32, &format!("{SCRATCH}0"), [vreg_op(val_f32)]));
    body.emit(PtxStmt::scalar(Alu::SetpGeF32, &format!("{SCRATCH_PREDICATE}0"), [vreg_op(&format!("{SCRATCH}0")), ins::Operand::Imm(ins::Imm::F32(0x47700000))]));
    body.emit(PtxStmt::scalar(Alu::MovB32, &format!("{INDEX}4"), [vreg_op(val_f32)]));
    body.emit(PtxStmt::scalar(Alu::ShrU32, &format!("{INDEX}4"), [vreg_op(&format!("{INDEX}4")), imm(24)]));
    body.emit(PtxStmt::scalar(Alu::AndB32, &format!("{INDEX}4"), [vreg_op(&format!("{INDEX}4")), imm(128)]));
    body.emit(PtxStmt::scalar(Alu::OrB32, &format!("{INDEX}4"), [vreg_op(&format!("{INDEX}4")), imm(124)]));
    body.emit(PtxStmt::scalar(Alu::SelpU32, dst_u32, [vreg_op(&format!("{INDEX}4")), vreg_op(dst_u32), vreg_op(&format!("{SCRATCH_PREDICATE}0"))]));
}

/// Packs four FP32 elements into one 32-bit word of non-saturating `E5M2` bytes in `out_u32`.
pub(crate) fn emit_e5m2_nonsat_word(body: &mut impl EmitPtx, vals: [&str; 4], out_u32: &str) {
    for (i, val) in vals.into_iter().enumerate() {
        emit_e5m2_nonsat_byte(body, val, &format!("{INDEX}3"));
        if i == 0 {
            body.emit(PtxStmt::scalar(Alu::MovB32, out_u32, [vreg_op(&format!("{INDEX}3"))]));
        } else {
            body.emit(PtxStmt::scalar(Alu::ShlB32, &format!("{INDEX}3"), [vreg_op(&format!("{INDEX}3")), imm((i * 8) as u64)]));
            body.emit(PtxStmt::scalar(Alu::OrB32, out_u32, [vreg_op(out_u32), vreg_op(&format!("{INDEX}3"))]));
        }
    }
}

/// `dst`, `a` rounded to nearest even in `dtype` (`E5M2` overflows to signed infinity for
/// `|x| >= 61440.0`; `E4M3` uses `cvt.rn.satfinite` with callers guarding non-saturating overflow),
/// read back.
pub(crate) fn emit_round(body: &mut impl EmitPtx, dtype: Dtype, a: &str, dst: &str) {
    match dtype {
        // A mask's, e8m0, or unsigned type, which no rounding takes (`Builder::round`).
        Dtype::F32 | Dtype::F8E8M0 | Dtype::Pred | Dtype::U8 | Dtype::U32 => {
            body.emit(PtxStmt::scalar(Alu::MovF32, dst, [vreg_op(a)]));
        }
        Dtype::Bf16 => {
            body.emit(PtxStmt::scalar(Alu::CvtBf16F32, &format!("{HALF}0"), [vreg_op(a)]));
            body.emit(PtxStmt::scalar(Alu::CvtF32Bf16, dst, [vreg_op(&format!("{HALF}0"))]));
        }
        Dtype::F16 => {
            body.emit(PtxStmt::scalar(Alu::CvtF16F32, &format!("{HALF}0"), [vreg_op(a)]));
            body.emit(PtxStmt::scalar(Alu::CvtF32F16, dst, [vreg_op(&format!("{HALF}0"))]));
        }
        Dtype::F8E4M3 => {
            // Both codes of the pair `a`'s, the low one read.
            body.emit(PtxStmt::scalar(Alu::CvtE4m3x2F32, &format!("{HALF}0"), [vreg_op(a), vreg_op(a)]));
            body.emit(PtxStmt::instruction(Typed::Pack { wide: false, dst: format!("{PAIR}0").into(), srcs: vec![format!("{HALF}0").into(), format!("{HALF}0").into()] }));
            body.emit(PtxStmt::scalar(Alu::AndB32, &format!("{INDEX}3"), [vreg_op(&format!("{PAIR}0")), imm(255)]));
            emit_e4m3_byte(body, &format!("{INDEX}3"), dst);
        }
        Dtype::F8E5M2 => {
            emit_e5m2_nonsat_byte(body, a, &format!("{INDEX}3"));
            emit_e5m2_byte(body, &format!("{INDEX}3"), dst);
        }
    }
}

const LOG2_E: f32 = std::f32::consts::LOG2_E;
const LN_2: f32 = std::f32::consts::LN_2;
const GELU_CUBIC: f32 = 0.044_715;
const SQRT_2_OVER_PI: f32 = 0.797_884_6;

/// `dst`, `op` of `a`: the hardware's approximate forms by default; `accurate`, the IEEE division, reciprocal
/// and square root, and exponentials guarded at their range's ends.
fn emit_unary(body: &mut impl EmitPtx, op: Unary, a: &str, dst: &str, accurate: bool) {
    let (t0, t1) = (format!("{SCRATCH}0"), format!("{SCRATCH}1"));
    let exp2 = if accurate {
        Alu::Ex2F32
    } else {
        Alu::Ex2FtzF32
    };
    let log2 = if accurate {
        Alu::Lg2F32
    } else {
        Alu::Lg2FtzF32
    };
    match op {
        Unary::Neg => body.emit(PtxStmt::scalar(Alu::NegF32, dst, [vreg_op(a)])),
        Unary::Abs => body.emit(PtxStmt::scalar(Alu::AbsF32, dst, [vreg_op(a)])),
        Unary::Exp => {
            body.emit(PtxStmt::scalar(Alu::MulF32, &t0, [vreg_op(a), f32_bits(LOG2_E)]));
            body.emit(PtxStmt::scalar(exp2, &dst, [vreg_op(&t0)]));
        }
        Unary::Exp2 => body.emit(PtxStmt::scalar(exp2, &dst, [vreg_op(a)])),
        Unary::Log => {
            body.emit(PtxStmt::scalar(log2, &t0, [vreg_op(a)]));
            body.emit(PtxStmt::scalar(Alu::MulF32, dst, [vreg_op(&t0), f32_bits(LN_2)]));
        }
        Unary::Log2 => body.emit(PtxStmt::scalar(log2, &dst, [vreg_op(a)])),
        Unary::Sqrt => body.emit(PtxStmt::scalar(Alu::SqrtF32, dst, [vreg_op(a)])),
        Unary::Rsqrt if accurate => {
            body.emit(PtxStmt::scalar(Alu::SqrtF32, &t0, [vreg_op(a)]));
            body.emit(PtxStmt::scalar(Alu::DivF32, dst, [ins::Operand::Imm(ins::Imm::F32(0x3F800000)), vreg_op(&t0)]));
        }
        Unary::Rsqrt => body.emit(PtxStmt::scalar(Alu::RsqrtFtzF32, dst, [vreg_op(a)])),
        Unary::Recip if accurate => body.emit(PtxStmt::scalar(Alu::DivF32, dst, [ins::Operand::Imm(ins::Imm::F32(0x3F800000)), vreg_op(a)])),
        Unary::Recip => body.emit(PtxStmt::scalar(Alu::RcpFtzF32, dst, [vreg_op(a)])),
        Unary::Tanh if accurate => {
            // 1 - 2 / (exp(2x) + 1), exact at its ends: exp(2x) overflowing gives 1, underflowing -1.
            body.emit(PtxStmt::scalar(Alu::MulF32, &t0, [vreg_op(a), f32_bits(2.0 * LOG2_E)]));
            body.emit(PtxStmt::scalar(exp2, &t0, [vreg_op(&t0)]));
            body.emit(PtxStmt::scalar(Alu::AddF32, &t0, [vreg_op(&t0), ins::Operand::Imm(ins::Imm::F32(0x3F800000))]));
            body.emit(PtxStmt::scalar(Alu::DivF32, &t0, [ins::Operand::Imm(ins::Imm::F32(0x40000000)), vreg_op(&t0)]));
            body.emit(PtxStmt::scalar(Alu::SubF32, dst, [ins::Operand::Imm(ins::Imm::F32(0x3F800000)), vreg_op(&t0)]));
        }
        Unary::Tanh => body.emit(PtxStmt::scalar(Alu::TanhF32, dst, [vreg_op(a)])),
        Unary::Sigmoid => emit_sigmoid(body, a, dst, accurate),
        Unary::Silu => {
            // Zero at -inf (matching `rows/primitives.rs::emit_gate_act_f32`): no NaN at -inf.
            emit_sigmoid(body, a, &t1, accurate);
            body.emit(PtxStmt::scalar(Alu::MulF32, dst, [vreg_op(a), vreg_op(&t1)]));
            body.emit(PtxStmt::scalar(Alu::SelpF32, dst, [ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op(dst), vreg_op(&format!("{SCRATCH_PREDICATE}0"))]));
        }
        Unary::GeluTanh => {
            // x * sigmoid(2u), u = sqrt(2 / pi) * (x + 0.044715 x^3): the tanh form, exactly.
            body.emit(PtxStmt::scalar(Alu::MulF32, &t0, [vreg_op(a), vreg_op(a)]));
            body.emit(PtxStmt::scalar(Alu::MulF32, &t0, [vreg_op(&t0), vreg_op(a)]));
            body.emit(PtxStmt::scalar(Alu::FmaF32, &t0, [vreg_op(&t0), f32_bits(GELU_CUBIC), vreg_op(a)]));
            body.emit(PtxStmt::scalar(Alu::MulF32, &t0, [vreg_op(&t0), f32_bits(2.0 * SQRT_2_OVER_PI)]));
            emit_sigmoid(body, &t0, &t1, accurate);
            body.emit(PtxStmt::scalar(Alu::MulF32, dst, [vreg_op(a), vreg_op(&t1)]));
        }
        Unary::Erf => emit_erf(body, a, dst, accurate),
        Unary::Floor => body.emit(PtxStmt::scalar(Alu::FloorF32, dst, [vreg_op(a)])),
        Unary::Ceil => body.emit(PtxStmt::scalar(Alu::CeilF32, dst, [vreg_op(a)])),
        Unary::RoundEven => body.emit(PtxStmt::scalar(Alu::RoundF32, dst, [vreg_op(a)])),
        Unary::Trunc => body.emit(PtxStmt::scalar(Alu::TruncF32, dst, [vreg_op(a)])),
    }
}

/// `dst`, `1 / (1 + exp(-a))`, zero at `-inf` (matching `rows/primitives.rs::emit_gate_act_f32`):
/// avoids `0 * -inf = NaN` in `Unary::Silu` without truncating finite accurate values at `<= -88`.
fn emit_sigmoid(body: &mut impl EmitPtx, a: &str, dst: &str, accurate: bool) {
    let (t0, q0) = (format!("{SCRATCH}0"), format!("{SCRATCH_PREDICATE}0"));
    let exp2 = if accurate {
        Alu::Ex2F32
    } else {
        Alu::Ex2FtzF32
    };
    body.emit(PtxStmt::scalar(Alu::SetpEqF32, &q0, [vreg_op(a), ins::Operand::Imm(ins::Imm::F32(0xFF800000))]));
    body.emit(PtxStmt::scalar(Alu::NegF32, &t0, [vreg_op(a)]));
    body.emit(PtxStmt::scalar(Alu::MulF32, &t0, [vreg_op(&t0), f32_bits(LOG2_E)]));
    body.emit(PtxStmt::scalar(exp2, &t0, [vreg_op(&t0)]));
    body.emit(PtxStmt::scalar(Alu::AddF32, &t0, [vreg_op(&t0), ins::Operand::Imm(ins::Imm::F32(0x3F800000))]));
    if accurate {
        body.emit(PtxStmt::scalar(Alu::DivF32, dst, [ins::Operand::Imm(ins::Imm::F32(0x3F800000)), vreg_op(&t0)]));
    } else {
        body.emit(PtxStmt::scalar(Alu::RcpFtzF32, dst, [vreg_op(&t0)]));
    }
    body.emit(PtxStmt::scalar(Alu::SelpF32, dst, [ins::Operand::Imm(ins::Imm::F32(0x00000000)), vreg_op(dst), vreg_op(&q0)]));
}

/// `dst`, `erf(a)`: `a` clamped to [-4, 4] and `a * P(a^2) / Q(a^2)`, the rational form of Eigen's and XLA's
/// float `erf` (its error a few ulps).
fn emit_erf(body: &mut impl EmitPtx, a: &str, dst: &str, accurate: bool) {
    const ALPHA: [f32; 7] = [
        -2.726_142_3e-10,
        2.770_681_4e-08,
        -2.101_024_e-06,
        -5.692_506_4e-05,
        -7.349_906_3e-04,
        -2.954_6e-03,
        -1.609_603_3e-02,
    ];
    const BETA: [f32; 5] = [
        -1.456_607_2e-05,
        -2.133_740_6e-04,
        -1.682_827e-03,
        -7.373_329_2e-03,
        -1.426_474e-02,
    ];
    let (x, x2, p, q) = (
        format!("{SCRATCH}0"),
        format!("{SCRATCH}1"),
        format!("{SCRATCH}2"),
        format!("{SCRATCH}3"),
    );
    body.emit(PtxStmt::scalar(Alu::MinNanF32, &x, [vreg_op(a), ins::Operand::Imm(ins::Imm::F32(0x40800000))]));
    body.emit(PtxStmt::scalar(Alu::MaxNanF32, &x, [vreg_op(&x), ins::Operand::Imm(ins::Imm::F32(0xC0800000))]));
    body.emit(PtxStmt::scalar(Alu::MulF32, &x2, [vreg_op(&x), vreg_op(&x)]));
    body.emit(PtxStmt::scalar(Alu::MovF32, &p, [f32_bits(ALPHA[0])]));
    for alpha in &ALPHA[1..] {
        body.emit(PtxStmt::scalar(Alu::FmaF32, &p, [vreg_op(&p), vreg_op(&x2), f32_bits(*alpha)]));
    }
    body.emit(PtxStmt::scalar(Alu::MulF32, &p, [vreg_op(&p), vreg_op(&x)]));
    body.emit(PtxStmt::scalar(Alu::MovF32, &q, [f32_bits(BETA[0])]));
    for beta in &BETA[1..] {
        body.emit(PtxStmt::scalar(Alu::FmaF32, &q, [vreg_op(&q), vreg_op(&x2), f32_bits(*beta)]));
    }
    if accurate {
        body.emit(PtxStmt::scalar(Alu::DivF32, dst, [vreg_op(&p), vreg_op(&q)]));
    } else {
        body.emit(PtxStmt::scalar(Alu::DivApproxF32, dst, [vreg_op(&p), vreg_op(&q)]));
    }
}

#[cfg(test)]
mod tests {
    use rime_facts::TargetSm;

    use super::*;
    use crate::codegen::hooks::{Builder, Index};
    use crate::codegen::ir::{KernelDirectives, PtxModule, PtxParam, PtxParamKind};
    use crate::codegen::machine::launch::{
        ParamVal, bf16_bytes, f32_bytes, read_f32s, run_ptx_grid,
    };

    /// `program` run at each element of a `[rows, cols]` grid, one thread an element: its lane the
    /// element's of `lane`, its sides the buffers `sides`, its first output stored as FP32.
    fn run(
        program: &Program,
        rows: u32,
        cols: u32,
        lane: &[f32],
        sides: Vec<Vec<u8>>,
        accurate: bool,
    ) -> Vec<f32> {
        let side_regs: Vec<String> = (0..sides.len())
            .map(|side| format!("%rd_s{side}"))
            .collect();
        let mut body = vec![
            "mov.u32 %r_e, %tid.x;".to_string(),
            format!("div.u32 %r_row, %r_e, {cols};"),
            format!("rem.u32 %r_col, %r_e, {cols};"),
            "ld.param.u64 %rd_l, [p_lane];".into(),
            "cvta.to.global.u64 %rd_l, %rd_l;".into(),
            "ld.param.u64 %rd_o, [p_out];".into(),
            "cvta.to.global.u64 %rd_o, %rd_o;".into(),
            "mul.wide.u32 %rd_e, %r_e, 4;".into(),
            "add.u64 %rd_l, %rd_l, %rd_e;".into(),
            "add.u64 %rd_o, %rd_o, %rd_e;".into(),
            "ld.global.f32 %f_lane, [%rd_l];".into(),
        ];
        for (side, reg) in side_regs.iter().enumerate() {
            body.push(format!("ld.param.u64 {reg}, [p_s{side}];"));
            body.push(format!("cvta.to.global.u64 {reg}, {reg};"));
        }
        let regs: Vec<&str> = side_regs.iter().map(String::as_str).collect();
        let (rows_text, cols_text) = (rows.to_string(), cols.to_string());
        let site = Site {
            lanes: &["%f_lane"],
            row: "%r_row",
            col: "%r_col",
            group: None,
            rows: &rows_text,
            cols: &cols_text,
            sides: &regs,
            accurate,
        };
        let outputs = emit(&mut body, program, &site).unwrap();
        body.push(format!("st.global.f32 [%rd_o], {};", outputs[0]));
        body.push("ret;".into());
        let mut params = vec![
            PtxParam {
                name: "p_lane".into(),
                kind: PtxParamKind::Scalar(PtxType::U64),
            },
            PtxParam {
                name: "p_out".into(),
                kind: PtxParamKind::Scalar(PtxType::U64),
            },
        ];
        params.extend((0..sides.len()).map(|side| PtxParam {
            name: format!("p_s{side}"),
            kind: PtxParamKind::Scalar(PtxType::U64),
        }));
        let mut u64s = vec!["%rd_l", "%rd_o", "%rd_e"];
        u64s.extend(regs.iter().copied());
        let kernel = declared(PtxKernel {
            name: "hook_witness".into(),
            params,
            directives: KernelDirectives::default(),
            extern_shared_sym: None,
            reg_decls: vec![
                PtxRegDecl::named(PtxType::U32, &["%r_e", "%r_row", "%r_col"]),
                PtxRegDecl::named(PtxType::U64, &u64s),
                PtxRegDecl::named(PtxType::F32, &["%f_lane"]),
            ],
            body: body.into(),
        })
        .unwrap();
        let text = PtxModule {
            ptx_version: (8, 0),
            target_sm: TargetSm::Sm90a,
            kernels: vec![kernel],
            mma_throughput: false,
        }
        .emit_text()
        .unwrap();
        let count = (rows * cols) as usize;
        let mut buffers = vec![f32_bytes(lane), vec![0_u8; 4 * count]];
        buffers.extend(sides);
        let mut bound = vec![("p_lane", ParamVal::Buf(0)), ("p_out", ParamVal::Buf(1))];
        let names: Vec<String> = (0..regs.len()).map(|side| format!("p_s{side}")).collect();
        bound.extend(
            names
                .iter()
                .enumerate()
                .map(|(side, name)| (name.as_str(), ParamVal::Buf(side + 2))),
        );
        read_f32s(&run_ptx_grid(&text, [1, 1], rows * cols, 0, &bound, buffers).buffers[1])
    }

    #[test]
    fn a_program_runs_its_sides_where_their_index_lays_them_and_its_branches_by_its_predicates() {
        // out = select(mask[row], silu(acc + bias[col]) * w[col % 2], 0)
        let mut b = Builder::new(1);
        let acc = b.lane(0).unwrap();
        let bias = b.side(Dtype::F32, Index::COL).unwrap();
        let weight = b
            .side(
                Dtype::Bf16,
                Index {
                    group: false,
                    row: Axis::Broadcast,
                    col: Axis::Periodic(2),
                },
            )
            .unwrap();
        let mask = b.side(Dtype::Pred, Index::ROW).unwrap();
        let sum = b.binary(Binary::Add, acc, bias).unwrap();
        let act = b.unary(Unary::Silu, sum).unwrap();
        let scaled = b.binary(Binary::Mul, act, weight).unwrap();
        let zero = b.constant(0.0).unwrap();
        let kept = b.select(mask, scaled, zero).unwrap();
        b.output(kept, Dtype::F32).unwrap();
        let program = b.finish().unwrap();
        let (rows, cols) = (3_u32, 4_u32);
        let lane: Vec<f32> = (0..rows * cols).map(|at| at as f32 * 0.25 - 1.0).collect();
        let bias_values = [0.5_f32, -0.5, 1.0, -1.0];
        let weights = [2.0_f32, -3.0];
        let mask_bytes = vec![1_u8, 0, 7];
        let got = run(
            &program,
            rows,
            cols,
            &lane,
            vec![
                f32_bytes(&bias_values),
                bf16_bytes(&weights),
                mask_bytes.clone(),
            ],
            true,
        );
        for row in 0..rows as usize {
            for col in 0..cols as usize {
                let x = lane[row * cols as usize + col] + bias_values[col];
                let want = if mask_bytes[row] != 0 {
                    x / (1.0 + (-x).exp()) * weights[col % 2]
                } else {
                    0.0
                };
                let have = got[row * cols as usize + col];
                assert!(
                    (have - want).abs() <= 1e-5 * want.abs().max(1.0),
                    "({row}, {col}): {have} != {want}"
                );
            }
        }
    }

    #[test]
    fn a_blocked_side_reads_its_run_and_a_max_keeps_a_nan() {
        // out = max(acc, scale[row, col / 2]): a NaN lane stays NaN.
        let mut b = Builder::new(1);
        let acc = b.lane(0).unwrap();
        let scale = b
            .side(
                Dtype::F32,
                Index {
                    group: false,
                    row: Axis::EACH,
                    col: Axis::Block(2),
                },
            )
            .unwrap();
        let most = b.binary(Binary::Max, acc, scale).unwrap();
        b.output(most, Dtype::F32).unwrap();
        let program = b.finish().unwrap();
        let (rows, cols) = (2_u32, 3_u32);
        let mut lane = vec![0.0_f32; 6];
        lane[4] = f32::NAN;
        // `[2, ceil(3 / 2)]`: row 0's runs 10, 20; row 1's 30, 40.
        let got = run(
            &program,
            rows,
            cols,
            &lane,
            vec![f32_bytes(&[10.0, 20.0, 30.0, 40.0])],
            false,
        );
        assert_eq!(&got[..4], &[10.0, 10.0, 20.0, 30.0]);
        assert!(got[4].is_nan());
        assert_eq!(got[5], 40.0);
    }

    #[test]
    fn an_unsigned_program_decodes_packed_codes_bit_for_bit() {
        // A BitNet b1.58 2-bit code as Dew decodes it (`formats.ternary_code_value`): nz = (c ^ c >> 1) & 1,
        // neg = (c >> 1) & nz, its bits (neg << 31) | nz * 0x3f800000.
        let mut b = Builder::with_lanes(&[Kind::U32]).unwrap();
        let code = b.lane(0).unwrap();
        let one = b.integer(1).unwrap();
        let high = b.bits(Bits::Shr, code, one).unwrap();
        let mixed = b.bits(Bits::Xor, code, high).unwrap();
        let nz = b.bits(Bits::And, mixed, one).unwrap();
        let neg = b.bits(Bits::And, high, nz).unwrap();
        let thirty_one = b.integer(31).unwrap();
        let sign = b.bits(Bits::Shl, neg, thirty_one).unwrap();
        let unit = b.integer(0x3F80_0000).unwrap();
        let magnitude = b.bits(Bits::Mul, nz, unit).unwrap();
        let bits = b.bits(Bits::Or, sign, magnitude).unwrap();
        let value = b.convert(Convert::FromBits, bits).unwrap();
        b.output(value, Dtype::F32).unwrap();
        let ternary = b.finish().unwrap();
        assert_eq!(Program::parse(&ternary.canonical()).unwrap(), ternary);
        let codes: Vec<f32> = (0..4_u32).map(f32::from_bits).collect();
        let bits_of = |values: &[f32]| values.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
        let got = run(&ternary, 1, 4, &codes, Vec::new(), false);
        assert_eq!(bits_of(&got), bits_of(&[0.0, 1.0, -1.0, 0.0]));

        // An E2M1 code by its fields, as the GEMV decodes one: the magnitude's exponent and mantissa, zero and
        // one half where the magnitude is 0 or 1, its sign bit 3's; the selects and comparisons unsigned.
        let mut b = Builder::with_lanes(&[Kind::U32]).unwrap();
        let code = b.lane(0).unwrap();
        let [one, seven, eight, twenty_two, twenty_three, twenty_eight, bias, zero] =
            [1, 7, 8, 22, 23, 28, 126, 0].map(|value| b.integer(value).unwrap());
        let magnitude = b.bits(Bits::And, code, seven).unwrap();
        let sign = b.bits(Bits::And, code, eight).unwrap();
        let sign = b.bits(Bits::Shl, sign, twenty_eight).unwrap();
        let exponent = b.bits(Bits::Shr, magnitude, one).unwrap();
        let exponent = b.bits(Bits::Add, exponent, bias).unwrap();
        let exponent = b.bits(Bits::Shl, exponent, twenty_three).unwrap();
        let mantissa = b.bits(Bits::And, magnitude, one).unwrap();
        let mantissa = b.bits(Bits::Shl, mantissa, twenty_two).unwrap();
        let normal = b.bits(Bits::Or, exponent, mantissa).unwrap();
        let is_zero = b.compare(Compare::Eq, magnitude, zero).unwrap();
        let half = b.integer(0x3F00_0000).unwrap();
        let small = b.select(is_zero, zero, half).unwrap();
        let below = b.compare(Compare::Le, magnitude, one).unwrap();
        let unsigned = b.select(below, small, normal).unwrap();
        let bits = b.bits(Bits::Or, unsigned, sign).unwrap();
        let value = b.convert(Convert::FromBits, bits).unwrap();
        b.output(value, Dtype::F32).unwrap();
        let e2m1 = b.finish().unwrap();
        assert_eq!(Program::parse(&e2m1.canonical()).unwrap(), e2m1);
        assert!(e2m1.canonical().starts_with("h1 l1 u0;"));
        let codes: Vec<f32> = (0..16_u32).map(f32::from_bits).collect();
        let got = run(&e2m1, 1, 16, &codes, Vec::new(), false);
        let table = [0.0_f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        let want: Vec<f32> = (0..16).map(|code| if code < 8 { table[code] } else { -table[code - 8] }).collect();
        assert_eq!(bits_of(&got), bits_of(&want));

        // A Bf16Window weight as Dew decodes it (`formats.window_bits`), its byte and 4-bit offset one lane
        // (`byte | offset << 8`), its group's base and escape words three members of the group's 4-word meta
        // record (`Axis::Member`), one buffer: a coded weight, signed zeros, and each of four escapes.
        use crate::codegen::abi::DimConstraint;
        use crate::codegen::hooks::Extent;
        let mut b = Builder::with_lanes(&[Kind::U32]).unwrap();
        let code = b.lane(0).unwrap();
        let member = |at| Index { group: false, row: Axis::Broadcast, col: Axis::Member { span: 4, at, count: 4 } };
        let [base, low, high] = [0, 1, 2].map(|at| b.side(Dtype::U32, member(at)).unwrap());
        let [one, two, four, seven, eight, sixteen, byte_mask, mantissa_mask, sign_mask, zero] =
            [1, 2, 4, 7, 8, 16, 0xFF, 0x7F, 0x80, 0].map(|value| b.integer(value).unwrap());
        let byte = b.bits(Bits::And, code, byte_mask).unwrap();
        let offset = b.bits(Bits::Shr, code, eight).unwrap();
        let mantissa = b.bits(Bits::And, byte, mantissa_mask).unwrap();
        let signed = b.bits(Bits::And, byte, sign_mask).unwrap();
        let signed = b.bits(Bits::Shl, signed, eight).unwrap();
        let exponent = b.bits(Bits::Add, base, offset).unwrap();
        let exponent = b.bits(Bits::Sub, exponent, one).unwrap();
        let exponent = b.bits(Bits::Shl, exponent, seven).unwrap();
        let coded = b.bits(Bits::Or, signed, exponent).unwrap();
        let coded = b.bits(Bits::Or, coded, mantissa).unwrap();
        let first_pair = b.compare(Compare::Le, mantissa, two).unwrap();
        let word = b.select(first_pair, low, high).unwrap();
        let half = b.bits(Bits::Sub, mantissa, one).unwrap();
        let half = b.bits(Bits::And, half, one).unwrap();
        let half = b.bits(Bits::Shl, half, four).unwrap();
        let escaped = b.bits(Bits::Shr, word, half).unwrap();
        let has_escape = b.compare(Compare::Gt, mantissa, zero).unwrap();
        let unwindowed = b.select(has_escape, escaped, signed).unwrap();
        let windowed = b.compare(Compare::Gt, offset, zero).unwrap();
        let held = b.select(windowed, coded, unwindowed).unwrap();
        let bits = b.bits(Bits::Shl, held, sixteen).unwrap();
        let value = b.convert(Convert::FromBits, bits).unwrap();
        b.output(value, Dtype::F32).unwrap();
        let window = b.finish().unwrap();
        assert_eq!(Program::parse(&window.canonical()).unwrap(), window);
        let specs = crate::codegen::hooks::side_specs(&window, Extent::of(0, 0), Extent::of(0, 1), DimConstraint::AnyPos).unwrap();
        assert_eq!(specs[2].rank, Some(2));
        assert_eq!(specs[2].dims[..2], [DimConstraint::CeilDivArgDim { arg: 0, dim: 1, div: 4 }, DimConstraint::Fixed(4)]);
        // Two groups of four: base 120 then 1; escapes 0x11, 0x22, 0x33, 0x44, then 0x80, 0x8001, 0x7F, 0xFF.
        let meta: Vec<u8> = [120_u32, 0x0022_0011, 0x0044_0033, 0, 1, 0x8001_0080, 0x00FF_007F, 0]
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect();
        let lanes: Vec<f32> = [0x785_u32, 0x00, 0x80, 0x02, 0x01, 0x03, 0x04, 0xF7F].map(f32::from_bits).to_vec();
        let got = run(&window, 1, 8, &lanes, vec![meta.clone(), meta.clone(), meta], false);
        let want = [0xBF05_u32, 0, 0x8000, 0x22, 0x80, 0x7F, 0xFF, 0x07FF].map(|held| f32::from_bits(held << 16));
        assert_eq!(bits_of(&got), bits_of(&want));

        // FP32 to unsigned and back: toward zero, clamped, NaN to zero; the column as an unsigned value.
        let mut b = Builder::new(1);
        let x = b.lane(0).unwrap();
        let truncated = b.convert(Convert::ToU32, x).unwrap();
        let col = b.index(Coordinate::Col).unwrap();
        let sum = b.bits(Bits::Add, truncated, col).unwrap();
        let value = b.convert(Convert::ToF32, sum).unwrap();
        b.output(value, Dtype::F32).unwrap();
        let program = b.finish().unwrap();
        let got = run(&program, 1, 4, &[5.0e9, 3.7, -1.5, f32::NAN], Vec::new(), false);
        assert_eq!(got, [4_294_967_296.0, 4.0, 2.0, 3.0]);

        // Native F8E8M0 side decode: 0x00 -> 2^-127, 0x7F -> 1.0, 0x81 -> 4.0, 0xFE -> 2^127, 0xFF -> NaN.
        let mut b = Builder::new(1);
        let code = b.lane(0).unwrap();
        let scale = b.side(Dtype::F8E8M0, Index::COL).unwrap();
        let prod = b.binary(Binary::Mul, code, scale).unwrap();
        b.output(prod, Dtype::F32).unwrap();
        let e8_prog = b.finish().unwrap();
        let got = run(
            &e8_prog,
            1,
            5,
            &[1.0, 1.5, -2.0, 1.0, 1.0],
            vec![vec![0x00, 0x7F, 0x81, 0xFE, 0xFF]],
            false,
        );
        assert_eq!(got[0].to_bits(), 0x0040_0000);
        assert_eq!(got[1], 1.5);
        assert_eq!(got[2], -8.0);
        assert_eq!(got[3].to_bits(), 0x7F00_0000);
        assert!(got[4].is_nan());

        // Accurate `Unary::Silu` preserves finite tail at -88.0 (matching `emit_gate_act_f32`)
        // while still mapping -inf to 0.0 without NaN.
        let mut b = Builder::new(1);
        let x = b.lane(0).unwrap();
        let s = b.unary(Unary::Silu, x).unwrap();
        b.output(s, Dtype::F32).unwrap();
        let silu_prog = b.finish().unwrap();
        let got = run(&silu_prog, 1, 2, &[-88.0, f32::NEG_INFINITY], Vec::new(), true);
        let want_88 = (-88.0_f64 / (1.0 + 88.0_f64.exp())) as f32;
        assert!(got[0] < 0.0 && (got[0] - want_88).abs() <= 1e-2 * want_88.abs(), "silu(-88)={:e} want={:e}", got[0], want_88);
        assert_eq!(got[1], 0.0);

        // Accurate binary mul/add/sub emit explicit `.rn.f32` (forbidding ptxas FFMA contraction),
        // preserving exact separate-op rounding on cancellation inputs while default mode keeps
        // contractible `mul.f32`/`add.f32`/`sub.f32`.
        let mut b = Builder::new(1);
        let x = b.lane(0).unwrap();
        let s_mul = b.side(Dtype::F32, Index::COL).unwrap();
        let s_off = b.side(Dtype::F32, Index::COL).unwrap();
        let p = b.binary(Binary::Mul, x, s_mul).unwrap();
        let added = b.binary(Binary::Add, p, s_off).unwrap();
        let diff = b.binary(Binary::Sub, added, s_off).unwrap();
        b.output(diff, Dtype::F32).unwrap();
        let nc_prog = b.finish().unwrap();

        let xv = f32::from_bits(0x3F80_0001); // 1 + 2^-23
        let mv = f32::from_bits(0x3F80_0001);
        let ov = -(xv * mv);
        let to_bytes = |v: f32| v.to_le_bytes().to_vec();
        let got_acc = run(&nc_prog, 1, 1, &[xv], vec![to_bytes(mv), to_bytes(ov)], true);
        assert_eq!(got_acc[0].to_bits(), ((xv * mv) + ov - ov).to_bits());

        let mut acc_body = Vec::new();
        let mut fast_body = Vec::new();
        let mk_site = |accurate| Site {
            lanes: &["%f0"],
            row: "%r0",
            col: "%r1",
            group: None,
            rows: "1",
            cols: "1",
            sides: &["%rd0", "%rd1"],
            accurate,
        };
        emit(&mut acc_body, &nc_prog, &mk_site(true)).unwrap();
        emit(&mut fast_body, &nc_prog, &mk_site(false)).unwrap();
        let parse_ops = |lines: &[PtxStmt]| -> Vec<Alu> {
            lines.iter().filter_map(|stmt| match stmt {
                PtxStmt::Op { inst: Typed::Scalar { op, .. }, .. } => Some(*op),
                _ => None,
            }).collect()
        };
        let acc_ops = parse_ops(&acc_body);
        assert!(acc_ops.contains(&crate::codegen::inst::ScalarOp::MulRnF32));
        assert!(acc_ops.contains(&crate::codegen::inst::ScalarOp::AddRnF32));
        assert!(acc_ops.contains(&crate::codegen::inst::ScalarOp::SubRnF32));
        assert!(!acc_ops.contains(&crate::codegen::inst::ScalarOp::MulF32));
        let fast_ops = parse_ops(&fast_body);
        assert!(fast_ops.contains(&crate::codegen::inst::ScalarOp::MulF32));
        assert!(fast_ops.contains(&crate::codegen::inst::ScalarOp::AddF32));
        assert!(fast_ops.contains(&crate::codegen::inst::ScalarOp::SubF32));
    }
}
