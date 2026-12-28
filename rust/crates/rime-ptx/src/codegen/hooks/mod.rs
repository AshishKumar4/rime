//! Rime's one prologue/epilogue IR (`#![forbid(unsafe_code)]`): an entrywise program a kernel family runs
//! at each element it reads or writes, its values the family's own (an accumulator, a paired one, the operand
//! element a prologue transforms), side operands read at the element's place, its coordinates and constants,
//! through arithmetic, comparisons, selections and roundings, to outputs each of its own storage type.
//!
//! Every family's emitter calls the one seam (`emit::emit`) where it holds an element's values, and every
//! producer of a program builds it through the one `Builder`: Dew's traced hooks and Stage 5's absorbed HLO
//! neighbours alike. A program is canonical as built: values hash-consed, nothing no output reads, sides in
//! their declared order, so its text (`Program::canonical`) is its identity on the wire and in a kernel's
//! digest.

pub mod emit;

use std::collections::HashMap;
use std::fmt::Write as _;

use crate::codegen::abi::{DimConstraint, FormalBufferSpec, dtype_bit};
use crate::codegen::tma::BufferDType;

/// A value of a program: the place of the node that makes it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Value(u16);

impl Value {
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// The storage type of a side operand or an output. A floating type's value computes in FP32, a `Pred` side's
/// (a mask's byte) is a predicate (nonzero where it holds), and an unsigned integer side's (a packed format's
/// words or meta) a 32-bit unsigned value, zero-extended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Dtype {
    F32,
    Bf16,
    F16,
    F8E4M3,
    F8E5M2,
    F8E8M0,
    Pred,
    U8,
    U32,
}

impl Dtype {
    pub const ALL: [Self; 9] = [
        Self::F32,
        Self::Bf16,
        Self::F16,
        Self::F8E4M3,
        Self::F8E5M2,
        Self::F8E8M0,
        Self::Pred,
        Self::U8,
        Self::U32,
    ];

    pub const fn tag(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Bf16 => "bf16",
            Self::F16 => "f16",
            Self::F8E4M3 => "f8e4m3",
            Self::F8E5M2 => "f8e5m2",
            Self::F8E8M0 => "f8e8m0",
            Self::Pred => "pred",
            Self::U8 => "u8",
            Self::U32 => "u32",
        }
    }

    pub const fn bytes(self) -> u32 {
        match self {
            Self::F32 | Self::U32 => 4,
            Self::Bf16 | Self::F16 => 2,
            Self::F8E4M3 | Self::F8E5M2 | Self::F8E8M0 | Self::Pred | Self::U8 => 1,
        }
    }

    /// What a value read as this type is: a predicate for a mask, an unsigned value for an integer type, else
    /// an FP32 value.
    pub const fn kind(self) -> Kind {
        match self {
            Self::Pred => Kind::Pred,
            Self::U8 | Self::U32 => Kind::U32,
            _ => Kind::F32,
        }
    }

    pub const fn buffer(self) -> BufferDType {
        match self {
            Self::F32 => BufferDType::F32,
            Self::Bf16 => BufferDType::Bf16,
            Self::F16 => BufferDType::F16,
            Self::F8E4M3 => BufferDType::F8E4M3Fn,
            Self::F8E5M2 => BufferDType::F8E5M2,
            Self::F8E8M0 => BufferDType::F8E8M0Fnu,
            Self::Pred | Self::U8 => BufferDType::U8,
            Self::U32 => BufferDType::U32,
        }
    }

    /// The type its canonical tag names (`tag`).
    pub fn parse(tag: &str) -> Result<Self, HookError> {
        Self::ALL
            .into_iter()
            .find(|dtype| dtype.tag() == tag)
            .ok_or(HookError::Unreadable)
    }
}

/// How a side operand spans one of the element's coordinates: one value for every coordinate, one for each
/// run of `span` of them (`Block(1)`, one for each: `coordinate / span`), one for each place in a period
/// that repeats along them (`Periodic(period)`: `coordinate % period`, a weight tiled across streams), the
/// `at`-th of the `count` values each run of `span` of them holds (`Member`: `[coordinate / span, at]`, two
/// dimensions, a run's record of several words, as a packed operand's group's base and escapes), a fixed slot
/// `at` of `count` independent of the coordinate (`Slot { at, count }`: extent `Fixed(count)`), or contiguous
/// part `at` of `count` along the axis (`Part { at, count }`: `at * extent + coordinate`); or every slot or part of
/// `count` (`Slots(count)`, `Parts(count)`: a side held whole, its entries one buffer), which an entry's read names
/// (`Node::Entry`), its place `Slot` or `Part`'s at that entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Axis {
    Broadcast,
    Block(u16),
    Periodic(u16),
    Member { span: u16, at: u16, count: u16 },
    Slot { at: u16, count: u16 },
    Part { at: u16, count: u16 },
    Slots(u16),
    Parts(u16),
}

impl Axis {
    pub const EACH: Self = Self::Block(1);

    fn tag(self) -> String {
        match self {
            Self::Broadcast => "-".into(),
            Self::Block(1) => "*".into(),
            Self::Block(span) => format!("/{span}"),
            Self::Periodic(period) => format!("%{period}"),
            Self::Member { span, at, count } => format!("@{span}.{at}.{count}"),
            Self::Slot { at, count } => format!("#{at}/{count}"),
            Self::Part { at, count } => format!("+{at}/{count}"),
            Self::Slots(count) => format!("#*/{count}"),
            Self::Parts(count) => format!("+*/{count}"),
        }
    }

    /// The entries it holds where it is a side's whole axis (`Slots`, `Parts`), which an entry's read names.
    pub const fn entries(self) -> Option<u16> {
        match self {
            Self::Slots(count) | Self::Parts(count) => Some(count),
            _ => None,
        }
    }

    /// Its place at entry `at` of a whole axis (`Slots`, `Parts`: the slot or part `at` names); itself elsewhere.
    pub const fn at_entry(self, at: u16) -> Self {
        match self {
            Self::Slots(count) => Self::Slot { at, count },
            Self::Parts(count) => Self::Part { at, count },
            axis => axis,
        }
    }

    /// Whether it names coordinates at all, as its canonical text does (`parse`): runs and periods of some, a
    /// run's member among its values, and slots/parts with `count > 1` and `at < count`.
    pub const fn valid(self) -> bool {
        match self {
            Self::Broadcast => true,
            Self::Block(span) => span > 0,
            // A period of one is every coordinate's place 0: a broadcast, which names itself so.
            Self::Periodic(period) => period > 1,
            Self::Member { span, at, count } => span > 0 && at < count,
            Self::Slot { at, count } | Self::Part { at, count } => count > 1 && at < count,
            Self::Slots(count) | Self::Parts(count) => count > 1,
        }
    }

    /// The dimensions it spans in a side's buffer: none broadcast, a member's two.
    const fn rank(self) -> usize {
        match self {
            Self::Broadcast => 0,
            Self::Block(_)
            | Self::Periodic(_)
            | Self::Slot { .. }
            | Self::Part { .. }
            | Self::Slots(_)
            | Self::Parts(_) => 1,
            Self::Member { .. } => 2,
        }
    }

    /// The span its canonical tag names: `-` broadcast, `*` each, `/span` a block's, `%period` a period's,
    /// `@span.at.count` a run's member, `#at/count` a fixed slot's, `+at/count` a contiguous part's, `#*/count` and
    /// `+*/count` every slot's and every part's.
    pub fn parse(tag: &str) -> Result<Self, HookError> {
        let number = |text: &str| text.parse::<u16>().ok().filter(|count| *count > 1);
        let member = |text: &str| {
            let fields: Vec<u16> = text.split('.').map(|field| field.parse::<u16>().ok()).collect::<Option<_>>()?;
            let [span, at, count] = fields[..] else { return None };
            Some(Self::Member { span, at, count }).filter(|axis| axis.valid())
        };
        let pair = |text: &str| {
            let (at, count) = text.split_once('/')?;
            let (at, count) = (at.parse::<u16>().ok()?, count.parse::<u16>().ok()?);
            (count > 1 && at < count).then_some((at, count))
        };
        match tag {
            "-" => Ok(Self::Broadcast),
            "*" => Ok(Self::EACH),
            _ => {
                if let Some(span) = tag.strip_prefix('/').and_then(number) {
                    Ok(Self::Block(span))
                } else if let Some(period) = tag.strip_prefix('%').and_then(number) {
                    Ok(Self::Periodic(period))
                } else if let Some(m) = tag.strip_prefix('@').and_then(member) {
                    Ok(m)
                } else if let Some(count) = tag.strip_prefix("#*/").and_then(number) {
                    Ok(Self::Slots(count))
                } else if let Some(count) = tag.strip_prefix("+*/").and_then(number) {
                    Ok(Self::Parts(count))
                } else if let Some((at, count)) = tag.strip_prefix('#').and_then(pair) {
                    Ok(Self::Slot { at, count })
                } else if let Some((at, count)) = tag.strip_prefix('+').and_then(pair) {
                    Ok(Self::Part { at, count })
                } else {
                    Err(HookError::Unreadable)
                }
            }
        }
    }
}

/// Where a side operand's value of an element lies: `[groups?, rows', cols']` over the axes it spans, a
/// leading group where it holds one value set a group (a grouped product's per-expert bias).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Index {
    pub group: bool,
    pub row: Axis,
    pub col: Axis,
}

impl Index {
    pub const SCALAR: Self = Self {
        group: false,
        row: Axis::Broadcast,
        col: Axis::Broadcast,
    };
    pub const ROW: Self = Self {
        group: false,
        row: Axis::EACH,
        col: Axis::Broadcast,
    };
    pub const COL: Self = Self {
        group: false,
        row: Axis::Broadcast,
        col: Axis::EACH,
    };
    pub const ELEMENT: Self = Self {
        group: false,
        row: Axis::EACH,
        col: Axis::EACH,
    };

    /// Its dimensions, outermost first: the group's, the rows', the columns' (each where it spans it).
    pub fn rank(self) -> usize {
        usize::from(self.group) + self.row.rank() + self.col.rank()
    }

    /// The entries of a side it lays held whole (its one axis `Slots` or `Parts`), None where it lays one read at
    /// the element; two whole axes name no entry.
    pub const fn entries(self) -> Result<Option<u16>, HookError> {
        match (self.row.entries(), self.col.entries()) {
            (None, None) => Ok(None),
            (Some(count), None) | (None, Some(count)) => Ok(Some(count)),
            (Some(_), Some(_)) => Err(HookError::NoSuchEntry),
        }
    }
}

/// One of a family's extents as its own buffers state it: dimension `dim` of argument `arg`, over `div`
/// (a gated pair's output columns half its matrix's).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Extent {
    pub arg: u8,
    pub dim: u8,
    pub div: u16,
}

impl Extent {
    pub const fn of(arg: u8, dim: u8) -> Self {
        Self { arg, dim, div: 1 }
    }

    /// The extent itself as a formal dimension.
    pub const fn whole(self) -> DimConstraint {
        let (arg, dim) = (self.arg, self.dim);
        match self.div {
            1 => DimConstraint::EqArgDim { arg, dim },
            div => DimConstraint::DivArgDim { arg, dim, div },
        }
    }

    /// Its runs of `span`, each one value (`ceil(extent / span)`): none where the ABI states no such divisor
    /// (`div * span` past 16 bits).
    pub fn runs(self, span: u16) -> Option<DimConstraint> {
        let (arg, dim) = (self.arg, self.dim);
        match span {
            1 => Some(self.whole()),
            span => Some(DimConstraint::CeilDivArgDim { arg, dim, div: self.div.checked_mul(span)? }),
        }
    }

    /// `count` contiguous parts of this extent (`count * (arg_dim / div)`), reduced by `gcd(count, div)`.
    pub const fn parts(self, count: u16) -> Option<DimConstraint> {
        if count == 0 || self.div == 0 {
            return None;
        }
        let (mut a, mut b) = (count, self.div);
        while b != 0 {
            let r = a % b;
            a = b;
            b = r;
        }
        let (mul, div) = (count / a, self.div / a);
        let (arg, dim) = (self.arg, self.dim);
        Some(match (mul, div) {
            (1, 1) => DimConstraint::EqArgDim { arg, dim },
            (1, d) => DimConstraint::DivArgDim { arg, dim, div: d },
            (m, d) => DimConstraint::MulDivArgDim { arg, dim, mul: m, div: d },
        })
    }
}

/// A side operand: its storage type and where its value of an element lies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Side {
    pub dtype: Dtype,
    pub index: Index,
}

/// A coordinate of the element a family evaluates, as a value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Coordinate {
    Row,
    Col,
    Group,
}

/// An operation of one value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Unary {
    Neg,
    Abs,
    Exp,
    Exp2,
    Log,
    Log2,
    Sqrt,
    Rsqrt,
    Recip,
    Tanh,
    Sigmoid,
    /// `x * sigmoid(x)`.
    Silu,
    /// The tanh form of GELU.
    GeluTanh,
    Erf,
    Floor,
    Ceil,
    /// To the nearest integer, ties to even.
    RoundEven,
    Trunc,
}

/// An operation of two values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Binary {
    Add,
    Sub,
    Mul,
    Div,
    /// The larger, NaN where either is.
    Max,
    /// The smaller, NaN where either is.
    Min,
}

/// An operation of two unsigned 32-bit values: bitwise, shifts (a shift of 32 or more makes zero), and
/// arithmetic modulo 2^32.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Bits {
    And,
    Or,
    Xor,
    Shl,
    Shr,
    Add,
    Sub,
    Mul,
}

/// A conversion between an FP32 and an unsigned value: by value (`ToF32`, rounding to nearest even;
/// `ToU32`, toward zero, clamped to the unsigned range, NaN to zero) or by bits (`FromBits`, `ToBits`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Convert {
    ToF32,
    ToU32,
    FromBits,
    ToBits,
}

/// A comparison of two values, a predicate; `Ne` holds where either is NaN, the others do not. Unsigned values
/// compare as unsigned.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Compare {
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
}

/// A combination of two predicates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Logic {
    And,
    Or,
}

/// One node of a program.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Node {
    /// The family's value at this place: an accumulator, a paired accumulator, the operand element a
    /// prologue transforms (`Program::lanes` of them).
    Lane(u8),
    /// The side operand's value of this element.
    Side(u8),
    /// Entry `at` of the side operand held whole (its `Slots` or `Parts` axis) at this element: the one buffer of
    /// a side's entries read by each of them, never a side an entry.
    Entry(u8, u16),
    Coordinate(Coordinate),
    /// The coordinate as an unsigned value.
    Index(Coordinate),
    /// An FP32 constant (`f32::to_bits`).
    Constant(u32),
    /// An unsigned constant.
    Integer(u32),
    Bits(Bits, Value, Value),
    Convert(Convert, Value),
    Unary(Unary, Value),
    Binary(Binary, Value, Value),
    Compare(Compare, Value, Value),
    Logic(Logic, Value, Value),
    Not(Value),
    /// The second where the predicate holds, else the third.
    Select(Value, Value, Value),
    /// The value rounded to nearest even in `Dtype` (saturating at an FP8 type's largest), read back.
    Round(Dtype, Value),
}

/// What a node makes: an FP32 value, a predicate, or an unsigned 32-bit value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Kind {
    F32,
    Pred,
    U32,
}

/// An output: a value stored as `dtype` at each element; or, `summed` over each run of that many columns of a
/// row, its sum stored in FP32 at `[col / summed, row]` (a row statistic's partials, the runs' sum the caller's):
/// a run lies whole among one row's elements a family's kernel holds, so each run sums in one order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Output {
    pub value: Value,
    pub dtype: Dtype,
    pub summed: Option<u16>,
}

/// Why a program cannot be built or read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum HookError {
    #[error("a lane past the program's lanes")]
    NoSuchLane,
    #[error("a value no node of the program makes")]
    NoSuchValue,
    #[error("a side operand the program has not declared")]
    NoSuchSide,
    #[error("an operation reads a value of a kind it does not take")]
    KindMismatch,
    #[error("a side operand no output reads")]
    UnreadSide,
    #[error("an entry of a side held whole past its entries, or of a side not held whole, or such a side read whole")]
    NoSuchEntry,
    #[error("a program with no output")]
    NoOutput,
    #[error("a program past 65535 nodes or 255 sides")]
    TooLarge,
    #[error("a program's text that does not read as one")]
    Unreadable,
}

/// What every finite value of a program's value is (`Program::bf16_headroom`): a whole number below
/// `2^digits` times a power of two of at least `2^least`, below `2^bound` in magnitude.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Grid {
    digits: u32,
    least: i32,
    bound: i32,
}

impl Grid {
    /// A nonzero finite FP32 constant's.
    fn of(constant: f32) -> Option<Self> {
        if !constant.is_finite() || constant == 0.0 {
            return None;
        }
        let bits = constant.to_bits();
        let (exponent, fraction) = ((bits >> 23) & 0xFF, bits & 0x7F_FFFF);
        let (whole, least) = if exponent == 0 { (fraction, -149) } else { (fraction | 0x80_0000, exponent as i32 - 150) };
        let zeros = whole.trailing_zeros();
        let digits = u32::BITS - (whole >> zeros).leading_zeros();
        let least = least + zeros as i32;
        Some(Self { digits, least, bound: least + digits as i32 })
    }
}

/// An entrywise program, canonical as its `Builder` made it.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Program {
    lanes: Vec<Kind>,
    sides: Vec<Side>,
    nodes: Vec<Node>,
    kinds: Vec<Kind>,
    outputs: Vec<Output>,
}

impl Program {
    pub fn lanes(&self) -> u8 {
        self.lanes.len() as u8
    }

    /// What the family hands the program as `lane`: an FP32 value, or an unsigned one (a packed operand's
    /// code).
    pub fn lane_kind(&self, lane: u8) -> Kind {
        self.lanes.get(usize::from(lane)).copied().unwrap_or(Kind::F32)
    }

    pub fn sides(&self) -> &[Side] {
        &self.sides
    }

    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }

    pub fn outputs(&self) -> &[Output] {
        &self.outputs
    }

    /// Returns a compact program retaining only the outputs selected by `keep`, with dead nodes
    /// and unread sides eliminated, together with the original indices of the retained sides.
    pub fn prune_outputs(&self, keep: &[bool]) -> Result<(Self, Vec<usize>), HookError> {
        if keep.len() != self.outputs.len() {
            return Err(HookError::Unreadable);
        }
        let kept_outputs: Vec<Output> = self
            .outputs
            .iter()
            .zip(keep.iter().copied())
            .filter_map(|(&out, live)| live.then_some(out))
            .collect();
        if kept_outputs.is_empty() {
            return Err(HookError::NoOutput);
        }
        if kept_outputs[0].summed.is_some() {
            return Err(HookError::Unreadable);
        }
        let mut read = vec![false; self.nodes.len()];
        for out in &kept_outputs {
            read[out.value.index()] = true;
        }
        for at in (0..self.nodes.len()).rev() {
            if read[at] {
                for op in operands(&self.nodes[at]) {
                    read[op.index()] = true;
                }
            }
        }
        let mut side_used = vec![false; self.sides.len()];
        for (at, node) in self.nodes.iter().enumerate() {
            if !read[at] {
                continue;
            }
            if let Node::Side(s) | Node::Entry(s, _) = *node {
                side_used[usize::from(s)] = true;
            }
        }
        let mut side_remap = vec![0u8; self.sides.len()];
        let mut sides = Vec::new();
        let mut kept_sides = Vec::new();
        for (old, &used) in side_used.iter().enumerate() {
            if used {
                side_remap[old] = u8::try_from(sides.len()).map_err(|_| HookError::TooLarge)?;
                sides.push(self.sides[old]);
                kept_sides.push(old);
            }
        }
        let mut val_remap = vec![Value(0); self.nodes.len()];
        let mut nodes = Vec::new();
        let mut kinds = Vec::new();
        for (at, node) in self.nodes.iter().enumerate() {
            if !read[at] {
                continue;
            }
            let r = |v: Value| val_remap[v.index()];
            let mapped = match *node {
                Node::Side(s) => Node::Side(side_remap[usize::from(s)]),
                Node::Entry(s, e) => Node::Entry(side_remap[usize::from(s)], e),
                Node::Unary(op, a) => Node::Unary(op, r(a)),
                Node::Binary(op, a, b) => Node::Binary(op, r(a), r(b)),
                Node::Bits(op, a, b) => Node::Bits(op, r(a), r(b)),
                Node::Convert(op, a) => Node::Convert(op, r(a)),
                Node::Compare(op, a, b) => Node::Compare(op, r(a), r(b)),
                Node::Logic(op, a, b) => Node::Logic(op, r(a), r(b)),
                Node::Not(a) => Node::Not(r(a)),
                Node::Select(p, a, b) => Node::Select(r(p), r(a), r(b)),
                Node::Round(dt, a) => Node::Round(dt, r(a)),
                other => other,
            };
            val_remap[at] = Value(u16::try_from(nodes.len()).map_err(|_| HookError::TooLarge)?);
            nodes.push(mapped);
            kinds.push(self.kinds[at]);
        }
        let outputs = kept_outputs
            .into_iter()
            .map(|out| Output { value: val_remap[out.value.index()], ..out })
            .collect();
        Ok((Self { lanes: self.lanes.clone(), sides, nodes, kinds, outputs }, kept_sides))
    }

    /// Whether an output past the first is summed over runs of a row's columns (`Output::summed`), which only a
    /// family that holds each run among one row's elements stores.
    pub fn sums_rows(&self) -> bool {
        self.outputs.iter().any(|output| output.summed.is_some())
    }

    /// Whether it reads its element's group: a side laid by group, or the group's coordinate, as FP32 or unsigned.
    pub fn reads_group(&self) -> bool {
        self.sides.iter().any(|side| side.index.group)
            || self.nodes.iter().any(|node| matches!(node, Node::Coordinate(Coordinate::Group) | Node::Index(Coordinate::Group)))
    }

    /// Whether it rounds a value to an FP8 type or stores one as such, which takes a target's FP8 conversions.
    pub fn makes_fp8(&self) -> bool {
        let fp8 = |dtype: Dtype| matches!(dtype, Dtype::F8E4M3 | Dtype::F8E5M2);
        self.nodes.iter().any(|node| matches!(node, Node::Round(dtype, _) if fp8(*dtype)))
            || self.outputs.iter().any(|output| fp8(output.dtype))
    }

    /// What `value`'s node makes.
    pub fn kind(&self, value: Value) -> Kind {
        self.kinds[value.index()]
    }

    /// Whether the program reads `lane` only through one rounding to `dtype` (a stored output of that
    /// rounding stands in for the lane: a kept accumulator's narrowed copy).
    pub fn reads_lane_rounded_alone(&self, lane: u8, dtype: Dtype) -> bool {
        let Some(at) = self.nodes.iter().position(|node| *node == Node::Lane(lane)) else {
            return true;
        };
        let read = Value(at as u16);
        self.nodes.iter().all(|node| match *node {
            Node::Round(rounded, value) if value == read => rounded == dtype,
            _ => !operands(node).contains(&read),
        }) && self.outputs.iter().all(|output| output.value != read)
    }

    /// Whether the program has no side operands and emits a single unsummed output equal to
    /// `Lane(0)` stored as `dtype`, allowing only lossless round-trips (same-dtype rounds or
    /// 16-bit float widening to `F32` before narrowing back to `dtype`).
    pub fn is_lane_identity(&self, dtype: Dtype) -> bool {
        if !self.sides.is_empty() {
            return false;
        }
        let [out] = self.outputs.as_slice() else {
            return false;
        };
        if out.summed.is_some() || out.dtype != dtype {
            return false;
        }
        let mut cur = out.value;
        loop {
            match self.nodes[cur.index()] {
                Node::Lane(0) => return true,
                Node::Round(dt, inner)
                    if dt == dtype || (dt == Dtype::F32 && matches!(dtype, Dtype::Bf16 | Dtype::F16)) =>
                {
                    cur = inner;
                }
                _ => return false,
            }
        }
    }

    /// The bits `value` takes where lane `lane` holds the unsigned `code`, bit for bit as the family's PTX makes
    /// them: none where its node reads anything else (a side, a coordinate, another lane) or makes what the host
    /// does not reproduce exactly (an approximate function, a division, a rounding to a narrower type, a NaN). A
    /// packed operand's codes are few, so these name every value a function of the code alone takes
    /// (`is_e2m1`).
    pub fn at_code(&self, value: Value, lane: u8, code: u32) -> Option<u32> {
        let mut made: Vec<Option<u32>> = Vec::with_capacity(value.index() + 1);
        for node in &self.nodes[..=value.index()] {
            let of = |operand: Value| made[operand.index()];
            let float = |operand: Value| of(operand).map(f32::from_bits);
            let unsigned = |operand: Value| self.kind(operand) == Kind::U32;
            let bits = match *node {
                Node::Lane(at) if at == lane => Some(code),
                Node::Integer(bits) | Node::Constant(bits) => Some(bits),
                Node::Bits(op, a, b) => of(a).zip(of(b)).map(|(a, b)| match op {
                    Bits::And => a & b,
                    Bits::Or => a | b,
                    Bits::Xor => a ^ b,
                    Bits::Shl => a.checked_shl(b).unwrap_or(0),
                    Bits::Shr => a.checked_shr(b).unwrap_or(0),
                    Bits::Add => a.wrapping_add(b),
                    Bits::Sub => a.wrapping_sub(b),
                    Bits::Mul => a.wrapping_mul(b),
                }),
                Node::Convert(op, a) => of(a).map(|a| match op {
                    Convert::FromBits | Convert::ToBits => a,
                    Convert::ToF32 => (a as f32).to_bits(),
                    Convert::ToU32 => f32::from_bits(a) as u32,
                }),
                Node::Unary(Unary::Neg, a) => of(a).map(|a| a ^ 0x8000_0000),
                Node::Unary(Unary::Abs, a) => of(a).map(|a| a & 0x7FFF_FFFF),
                Node::Binary(op @ (Binary::Add | Binary::Sub | Binary::Mul), a, b) => float(a)
                    .zip(float(b))
                    .map(|(a, b)| match op {
                        Binary::Add => a + b,
                        Binary::Sub => a - b,
                        _ => a * b,
                    })
                    .filter(|made| !made.is_nan())
                    .map(f32::to_bits),
                Node::Compare(op, a, b) if unsigned(a) => of(a).zip(of(b)).map(|(a, b)| {
                    u32::from(match op {
                        Compare::Lt => a < b,
                        Compare::Le => a <= b,
                        Compare::Gt => a > b,
                        Compare::Ge => a >= b,
                        Compare::Eq => a == b,
                        Compare::Ne => a != b,
                    })
                }),
                Node::Compare(op, a, b) => float(a).zip(float(b)).map(|(a, b)| {
                    u32::from(match op {
                        Compare::Lt => a < b,
                        Compare::Le => a <= b,
                        Compare::Gt => a > b,
                        Compare::Ge => a >= b,
                        Compare::Eq => a == b,
                        Compare::Ne => a.is_nan() || b.is_nan() || a != b,
                    })
                }),
                Node::Logic(op, a, b) => of(a).zip(of(b)).map(|(a, b)| match op {
                    Logic::And => a & b,
                    Logic::Or => a | b,
                }),
                Node::Not(a) => of(a).map(|a| 1 - a),
                Node::Select(p, a, b) => of(p).and_then(|p| if p != 0 { of(a) } else { of(b) }),
                _ => None,
            };
            made.push(bits);
        }
        made[value.index()]
    }

    /// Whether `value` is the FP32 value of lane `lane`'s 4-bit code read as OCP's E2M1 (FP4: a sign, two bits
    /// of exponent and one of mantissa), bit for bit at each of the 16 codes, -0 at code 8.
    pub fn is_e2m1(&self, value: Value, lane: u8) -> bool {
        const E2M1: [f32; 16] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];
        self.kind(value) == Kind::F32
            && (0_u32..16).all(|code| self.at_code(value, lane, code) == Some(E2M1[code as usize].to_bits()))
    }

    /// The largest power of two every value `value` takes can be raised by and stay a finite BF16 number,
    /// exactly, as its node makes it: a side of a type each of whose values BF16 holds (E4M3, E5M2, BF16), an FP32
    /// constant, or a product of such, whose significant digits and exponents add. None where a value may not
    /// be a BF16 number, or where how it is made states nothing of its digits.
    pub fn bf16_headroom(&self, value: Value) -> Option<i32> {
        let grid = self.grid(value)?;
        (grid.digits <= 8 && grid.least >= -133 && grid.bound <= 128).then_some(128 - grid.bound)
    }

    /// The digits and exponents of every finite value `value` takes, by how its node makes it (`bf16_headroom`).
    fn grid(&self, value: Value) -> Option<Grid> {
        match self.nodes[value.index()] {
            Node::Side(side) | Node::Entry(side, _) => match self.sides[usize::from(side)].dtype {
                Dtype::F8E4M3 => Some(Grid { digits: 4, least: -9, bound: 9 }),
                Dtype::F8E5M2 => Some(Grid { digits: 3, least: -16, bound: 16 }),
                Dtype::Bf16 => Some(Grid { digits: 8, least: -133, bound: 128 }),
                _ => None,
            },
            Node::Constant(bits) => Grid::of(f32::from_bits(bits)),
            Node::Binary(Binary::Mul, a, b) => {
                let (a, b) = (self.grid(a)?, self.grid(b)?);
                Some(Grid { digits: a.digits + b.digits, least: a.least + b.least, bound: a.bound + b.bound })
            }
            _ => None,
        }
    }

    /// The canonical text: its identity on the wire and in a kernel's digest, read back by `parse`.
    pub fn canonical(&self) -> String {
        let mut text = format!("h1 l{}", self.lanes.len());
        // Its unsigned lanes, where it reads any.
        let unsigned: Vec<String> = (0..self.lanes.len())
            .filter(|&lane| self.lanes[lane] == Kind::U32)
            .map(|lane| lane.to_string())
            .collect();
        if !unsigned.is_empty() {
            let _ = write!(text, " u{}", unsigned.join(","));
        }
        for side in &self.sides {
            let index = side.index;
            let _ = write!(
                text,
                ";s {} {}{} {}",
                side.dtype.tag(),
                if index.group { "g" } else { "" },
                index.row.tag(),
                index.col.tag()
            );
        }
        for node in &self.nodes {
            text.push(';');
            text.push_str(&node_text(node));
        }
        for output in &self.outputs {
            let _ = write!(text, ";o {} {}", output.value.0, output.dtype.tag());
            if let Some(span) = output.summed {
                let _ = write!(text, " sum{span}");
            }
        }
        text
    }

    /// The program `canonical` wrote, built again through a `Builder`, which checks it as it builds.
    pub fn parse(text: &str) -> Result<Self, HookError> {
        let mut items = text.split(';');
        let head = items.next().and_then(|head| head.strip_prefix("h1 l")).ok_or(HookError::Unreadable)?;
        let (count, unsigned) = match head.split_once(" u") {
            Some((count, unsigned)) => (count, Some(unsigned)),
            None => (head, None),
        };
        let mut lanes = vec![Kind::F32; usize::from(count.parse::<u8>().map_err(|_| HookError::Unreadable)?)];
        for lane in unsigned.into_iter().flat_map(|unsigned| unsigned.split(',')) {
            let lane: usize = lane.parse().map_err(|_| HookError::Unreadable)?;
            *lanes.get_mut(lane).ok_or(HookError::NoSuchLane)? = Kind::U32;
        }
        let mut builder = Builder::with_lanes(&lanes)?;
        let mut made: Vec<Value> = Vec::new();
        for item in items {
            let fields: Vec<&str> = item.split(' ').collect();
            let node = match fields.as_slice() {
                ["s", dtype, row, col] => {
                    let (group, row) = match row.strip_prefix('g') {
                        Some(row) => (true, row),
                        None => (false, *row),
                    };
                    let index = Index {
                        group,
                        row: Axis::parse(row)?,
                        col: Axis::parse(col)?,
                    };
                    builder.declare(Dtype::parse(dtype)?, index)?;
                    continue;
                }
                ["o", at, dtype] => {
                    builder.output(made_at(&made, at)?, Dtype::parse(dtype)?)?;
                    continue;
                }
                ["o", at, "f32", summed] => {
                    let span = summed.strip_prefix("sum").and_then(|span| span.parse().ok()).ok_or(HookError::Unreadable)?;
                    builder.output_summed(made_at(&made, at)?, span)?;
                    continue;
                }
                ["lane", lane] => builder.lane(lane.parse().map_err(|_| HookError::Unreadable)?)?,
                ["side", side] => builder.read(side.parse().map_err(|_| HookError::Unreadable)?)?,
                ["entry", side, at] => builder.entry(
                    side.parse().map_err(|_| HookError::Unreadable)?,
                    at.parse().map_err(|_| HookError::Unreadable)?,
                )?,
                ["coord", "row"] => builder.coordinate(Coordinate::Row)?,
                ["coord", "col"] => builder.coordinate(Coordinate::Col)?,
                ["coord", "group"] => builder.coordinate(Coordinate::Group)?,
                ["at", "row"] => builder.index(Coordinate::Row)?,
                ["at", "col"] => builder.index(Coordinate::Col)?,
                ["at", "group"] => builder.index(Coordinate::Group)?,
                ["const", bits] => builder.constant_bits(
                    u32::from_str_radix(bits, 16).map_err(|_| HookError::Unreadable)?,
                )?,
                ["int", bits] => builder.integer(u32::from_str_radix(bits, 16).map_err(|_| HookError::Unreadable)?)?,
                ["not", a] => builder.not(made_at(&made, a)?)?,
                ["select", p, a, b] => {
                    builder.select(made_at(&made, p)?, made_at(&made, a)?, made_at(&made, b)?)?
                }
                ["round", dtype, a] => builder.round(Dtype::parse(dtype)?, made_at(&made, a)?)?,
                [op, a] => {
                    let a = made_at(&made, a)?;
                    if let Some(op) = Unary::named(op) {
                        builder.unary(op, a)?
                    } else if let Some(op) = Convert::named(op) {
                        builder.convert(op, a)?
                    } else {
                        return Err(HookError::Unreadable);
                    }
                }
                [op, a, b] => {
                    let (a, b) = (made_at(&made, a)?, made_at(&made, b)?);
                    if let Some(op) = Binary::named(op) {
                        builder.binary(op, a, b)?
                    } else if let Some(op) = Bits::named(op) {
                        builder.bits(op, a, b)?
                    } else if let Some(op) = Compare::named(op) {
                        builder.compare(op, a, b)?
                    } else if let Some(op) = Logic::named(op) {
                        builder.logic(op, a, b)?
                    } else {
                        return Err(HookError::Unreadable);
                    }
                }
                _ => return Err(HookError::Unreadable),
            };
            made.push(node);
        }
        builder.finish()
    }

    /// Each side operand's formal buffer, its dimensions the family's extents': the rows' and the columns'
    /// where its own buffers state them (`Extent`), a group's as it states its groups' count; none where a run
    /// of a side is one no ABI divisor states (`Extent::runs`).
    pub fn side_specs(
        &self,
        rows: Extent,
        cols: Extent,
        groups: DimConstraint,
    ) -> Option<Vec<FormalBufferSpec>> {
        self.sides
            .iter()
            .map(|side| {
                let index = side.index;
                let mut spanned = Vec::with_capacity(3);
                if index.group {
                    spanned.push(groups);
                }
                for (axis, extent) in [(index.row, rows), (index.col, cols)] {
                    match axis {
                        Axis::Broadcast => {}
                        Axis::Block(span) => spanned.push(extent.runs(span)?),
                        Axis::Periodic(period) => {
                            spanned.push(DimConstraint::Fixed(u64::from(period)))
                        }
                        Axis::Member { span, count, .. } => {
                            spanned.push(extent.runs(span)?);
                            spanned.push(DimConstraint::Fixed(u64::from(count)));
                        }
                        Axis::Slot { count, .. } | Axis::Slots(count) => {
                            spanned.push(DimConstraint::Fixed(u64::from(count)))
                        }
                        Axis::Part { count, .. } | Axis::Parts(count) => spanned.push(extent.parts(count)?),
                    }
                }
                if spanned.is_empty() {
                    spanned.push(DimConstraint::Fixed(1));
                }
                let mut dims = [DimConstraint::AnyPos; 5];
                dims[..spanned.len()].copy_from_slice(&spanned);
                Some(FormalBufferSpec {
                    dtype_mask: dtype_bit(side.dtype.buffer()),
                    rank: Some(spanned.len() as u8),
                    dims,
                    same_dtype_as_arg: None,
                })
            })
            .collect()
    }
}

impl Coordinate {
    /// Canonical text tag (`"row"`, `"col"`, `"group"`).
    pub const fn tag(self) -> &'static str {
        match self {
            Self::Row => "row",
            Self::Col => "col",
            Self::Group => "group",
        }
    }
}

impl Unary {
    /// The operation its canonical text names `tag`.
    pub fn named(tag: &str) -> Option<Self> {
        UNARY.iter().find(|(_, name)| *name == tag).map(|(op, _)| *op)
    }

    /// Canonical text tag of this unary operation.
    pub fn tag(self) -> &'static str {
        tag_of(&UNARY, self)
    }
}

impl Bits {
    /// The operation its canonical text names `tag`.
    pub fn named(tag: &str) -> Option<Self> {
        BITS.iter().find(|(_, name)| *name == tag).map(|(op, _)| *op)
    }

    /// Canonical text tag of this bitwise/integer operation.
    pub fn tag(self) -> &'static str {
        tag_of(&BITS, self)
    }
}

impl Convert {
    /// The conversion its canonical text names `tag`.
    pub fn named(tag: &str) -> Option<Self> {
        CONVERT.iter().find(|(_, name)| *name == tag).map(|(op, _)| *op)
    }

    /// Canonical text tag of this conversion.
    pub fn tag(self) -> &'static str {
        tag_of(&CONVERT, self)
    }
}

impl Binary {
    pub fn named(tag: &str) -> Option<Self> {
        BINARY.iter().find(|(_, name)| *name == tag).map(|(op, _)| *op)
    }

    /// Canonical text tag of this binary operation.
    pub fn tag(self) -> &'static str {
        tag_of(&BINARY, self)
    }
}

impl Compare {
    pub fn named(tag: &str) -> Option<Self> {
        COMPARE.iter().find(|(_, name)| *name == tag).map(|(op, _)| *op)
    }

    /// Canonical text tag of this comparison.
    pub fn tag(self) -> &'static str {
        tag_of(&COMPARE, self)
    }
}

impl Logic {
    pub fn named(tag: &str) -> Option<Self> {
        LOGIC.iter().find(|(_, name)| *name == tag).map(|(op, _)| *op)
    }

    /// Canonical text tag of this logical operation.
    pub fn tag(self) -> &'static str {
        tag_of(&LOGIC, self)
    }
}

const UNARY: [(Unary, &str); 18] = [
    (Unary::Neg, "neg"),
    (Unary::Abs, "abs"),
    (Unary::Exp, "exp"),
    (Unary::Exp2, "exp2"),
    (Unary::Log, "log"),
    (Unary::Log2, "log2"),
    (Unary::Sqrt, "sqrt"),
    (Unary::Rsqrt, "rsqrt"),
    (Unary::Recip, "recip"),
    (Unary::Tanh, "tanh"),
    (Unary::Sigmoid, "sigmoid"),
    (Unary::Silu, "silu"),
    (Unary::GeluTanh, "gelu_tanh"),
    (Unary::Erf, "erf"),
    (Unary::Floor, "floor"),
    (Unary::Ceil, "ceil"),
    (Unary::RoundEven, "round_even"),
    (Unary::Trunc, "trunc"),
];

const BINARY: [(Binary, &str); 6] = [
    (Binary::Add, "add"),
    (Binary::Sub, "sub"),
    (Binary::Mul, "mul"),
    (Binary::Div, "div"),
    (Binary::Max, "max"),
    (Binary::Min, "min"),
];

const COMPARE: [(Compare, &str); 6] = [
    (Compare::Lt, "lt"),
    (Compare::Le, "le"),
    (Compare::Gt, "gt"),
    (Compare::Ge, "ge"),
    (Compare::Eq, "eq"),
    (Compare::Ne, "ne"),
];

const LOGIC: [(Logic, &str); 2] = [(Logic::And, "and"), (Logic::Or, "or")];

const BITS: [(Bits, &str); 8] = [
    (Bits::And, "band"),
    (Bits::Or, "bor"),
    (Bits::Xor, "bxor"),
    (Bits::Shl, "shl"),
    (Bits::Shr, "shr"),
    (Bits::Add, "iadd"),
    (Bits::Sub, "isub"),
    (Bits::Mul, "imul"),
];

const CONVERT: [(Convert, &str); 4] = [
    (Convert::ToF32, "to_f32"),
    (Convert::ToU32, "to_u32"),
    (Convert::FromBits, "from_bits"),
    (Convert::ToBits, "to_bits"),
];

fn tag_of<T: PartialEq + Copy>(table: &[(T, &'static str)], op: T) -> &'static str {
    table
        .iter()
        .find(|(each, _)| *each == op)
        .map_or("?", |(_, tag)| tag)
}

fn node_text(node: &Node) -> String {
    match *node {
        Node::Lane(lane) => format!("lane {lane}"),
        Node::Side(side) => format!("side {side}"),
        Node::Entry(side, at) => format!("entry {side} {at}"),
        Node::Coordinate(Coordinate::Row) => "coord row".into(),
        Node::Coordinate(Coordinate::Col) => "coord col".into(),
        Node::Coordinate(Coordinate::Group) => "coord group".into(),
        Node::Index(Coordinate::Row) => "at row".into(),
        Node::Index(Coordinate::Col) => "at col".into(),
        Node::Index(Coordinate::Group) => "at group".into(),
        Node::Constant(bits) => format!("const {bits:08x}"),
        Node::Integer(bits) => format!("int {bits:08x}"),
        Node::Bits(op, a, b) => format!("{} {} {}", tag_of(&BITS, op), a.0, b.0),
        Node::Convert(op, a) => format!("{} {}", tag_of(&CONVERT, op), a.0),
        Node::Unary(op, a) => format!("{} {}", tag_of(&UNARY, op), a.0),
        Node::Binary(op, a, b) => format!("{} {} {}", tag_of(&BINARY, op), a.0, b.0),
        Node::Compare(op, a, b) => format!("{} {} {}", tag_of(&COMPARE, op), a.0, b.0),
        Node::Logic(op, a, b) => format!("{} {} {}", tag_of(&LOGIC, op), a.0, b.0),
        Node::Not(a) => format!("not {}", a.0),
        Node::Select(p, a, b) => format!("select {} {} {}", p.0, a.0, b.0),
        Node::Round(dtype, a) => format!("round {} {}", dtype.tag(), a.0),
    }
}

/// The value `text` names among those made so far, as `Program::parse` reads them.
fn made_at(made: &[Value], text: &str) -> Result<Value, HookError> {
    let at: usize = text.parse().map_err(|_| HookError::Unreadable)?;
    made.get(at).copied().ok_or(HookError::NoSuchValue)
}

/// The values `node` reads, in order.
pub fn operands(node: &Node) -> Vec<Value> {
    match *node {
        Node::Lane(_)
        | Node::Side(_)
        | Node::Entry(..)
        | Node::Coordinate(_)
        | Node::Index(_)
        | Node::Constant(_)
        | Node::Integer(_) => Vec::new(),
        Node::Unary(_, a) | Node::Not(a) | Node::Round(_, a) | Node::Convert(_, a) => vec![a],
        Node::Binary(_, a, b)
        | Node::Bits(_, a, b)
        | Node::Compare(_, a, b)
        | Node::Logic(_, a, b) => vec![a, b],
        Node::Select(p, a, b) => vec![p, a, b],
    }
}

/// The one way a program is made: each value checked as it is added and hash-consed (one node for one
/// computation), `finish` keeping what an output reads.
#[derive(Debug, Clone)]
pub struct Builder {
    lanes: Vec<Kind>,
    sides: Vec<Side>,
    nodes: Vec<Node>,
    kinds: Vec<Kind>,
    made: HashMap<Node, Value>,
    outputs: Vec<Output>,
}

impl Builder {
    /// A program of `lanes` FP32 values its family hands it at each element.
    pub fn new(lanes: u8) -> Self {
        Self {
            lanes: vec![Kind::F32; usize::from(lanes)],
            sides: Vec::new(),
            nodes: Vec::new(),
            kinds: Vec::new(),
            made: HashMap::new(),
            outputs: Vec::new(),
        }
    }

    /// A program of the values its family hands it at each element, each of its kind: FP32, or unsigned (a
    /// packed operand's code).
    pub fn with_lanes(lanes: &[Kind]) -> Result<Self, HookError> {
        if lanes.len() > usize::from(u8::MAX) || lanes.contains(&Kind::Pred) {
            return Err(HookError::KindMismatch);
        }
        Ok(Self { lanes: lanes.to_vec(), ..Self::new(0) })
    }

    fn add(&mut self, node: Node, kind: Kind) -> Result<Value, HookError> {
        if let Some(value) = self.made.get(&node) {
            return Ok(*value);
        }
        let value = Value(u16::try_from(self.nodes.len()).map_err(|_| HookError::TooLarge)?);
        self.nodes.push(node);
        self.kinds.push(kind);
        self.made.insert(node, value);
        Ok(value)
    }

    fn kind(&self, value: Value) -> Result<Kind, HookError> {
        self.kinds.get(value.index()).copied().ok_or(HookError::NoSuchValue)
    }

    fn checked(&self, value: Value, kind: Kind) -> Result<Value, HookError> {
        if self.kind(value)? == kind {
            Ok(value)
        } else {
            Err(HookError::KindMismatch)
        }
    }

    /// The family's value `lane` (an accumulator, a paired one, the operand element a prologue reads).
    pub fn lane(&mut self, lane: u8) -> Result<Value, HookError> {
        let kind = *self.lanes.get(usize::from(lane)).ok_or(HookError::NoSuchLane)?;
        self.add(Node::Lane(lane), kind)
    }

    /// The next side operand, of `dtype` and laid as `index`, read at the element: sides are the family's
    /// buffers in the order they are declared.
    pub fn side(&mut self, dtype: Dtype, index: Index) -> Result<Value, HookError> {
        if index.entries()?.is_some() {
            return Err(HookError::NoSuchEntry);
        }
        let side = self.declare(dtype, index)?;
        self.read(side)
    }

    /// The next side operand declared, not yet read (`read`): its place among the family's buffers.
    pub fn declare(&mut self, dtype: Dtype, index: Index) -> Result<u8, HookError> {
        if !(index.row.valid() && index.col.valid()) {
            return Err(HookError::Unreadable);
        }
        index.entries()?;
        let side = u8::try_from(self.sides.len()).map_err(|_| HookError::TooLarge)?;
        self.sides.push(Side { dtype, index });
        Ok(side)
    }

    /// The declared side operand `side`'s value of the element; a side held whole is read entry by entry
    /// (`entry`).
    pub fn read(&mut self, side: u8) -> Result<Value, HookError> {
        let laid = self.sides.get(usize::from(side)).ok_or(HookError::NoSuchSide)?;
        if laid.index.entries()?.is_some() {
            return Err(HookError::NoSuchEntry);
        }
        let kind = laid.dtype.kind();
        self.add(Node::Side(side), kind)
    }

    /// Entry `at` of the declared side operand `side` held whole (one axis `Slots` or `Parts` of more entries than
    /// `at`) at the element.
    pub fn entry(&mut self, side: u8, at: u16) -> Result<Value, HookError> {
        let laid = self.sides.get(usize::from(side)).ok_or(HookError::NoSuchSide)?;
        let entries = laid.index.entries()?.ok_or(HookError::NoSuchEntry)?;
        if at >= entries {
            return Err(HookError::NoSuchEntry);
        }
        let kind = laid.dtype.kind();
        self.add(Node::Entry(side, at), kind)
    }

    pub fn coordinate(&mut self, coordinate: Coordinate) -> Result<Value, HookError> {
        self.add(Node::Coordinate(coordinate), Kind::F32)
    }

    /// The coordinate as an unsigned value.
    pub fn index(&mut self, coordinate: Coordinate) -> Result<Value, HookError> {
        self.add(Node::Index(coordinate), Kind::U32)
    }

    pub fn constant(&mut self, value: f32) -> Result<Value, HookError> {
        self.constant_bits(value.to_bits())
    }

    pub fn constant_bits(&mut self, bits: u32) -> Result<Value, HookError> {
        self.add(Node::Constant(bits), Kind::F32)
    }

    /// An unsigned constant.
    pub fn integer(&mut self, value: u32) -> Result<Value, HookError> {
        self.add(Node::Integer(value), Kind::U32)
    }

    pub fn unary(&mut self, op: Unary, a: Value) -> Result<Value, HookError> {
        let a = self.checked(a, Kind::F32)?;
        self.add(Node::Unary(op, a), Kind::F32)
    }

    pub fn binary(&mut self, op: Binary, a: Value, b: Value) -> Result<Value, HookError> {
        let (a, b) = (self.checked(a, Kind::F32)?, self.checked(b, Kind::F32)?);
        self.add(Node::Binary(op, a, b), Kind::F32)
    }

    /// `op` of two unsigned values.
    pub fn bits(&mut self, op: Bits, a: Value, b: Value) -> Result<Value, HookError> {
        let (a, b) = (self.checked(a, Kind::U32)?, self.checked(b, Kind::U32)?);
        self.add(Node::Bits(op, a, b), Kind::U32)
    }

    /// `a` converted as `op` says: an unsigned value's to FP32 (`ToF32`, `FromBits`), an FP32 one's to
    /// unsigned (`ToU32`, `ToBits`).
    pub fn convert(&mut self, op: Convert, a: Value) -> Result<Value, HookError> {
        let (from, to) = match op {
            Convert::ToF32 | Convert::FromBits => (Kind::U32, Kind::F32),
            Convert::ToU32 | Convert::ToBits => (Kind::F32, Kind::U32),
        };
        let a = self.checked(a, from)?;
        self.add(Node::Convert(op, a), to)
    }

    /// `op` of two values of one kind, FP32 or unsigned.
    pub fn compare(&mut self, op: Compare, a: Value, b: Value) -> Result<Value, HookError> {
        let kind = self.kind(a)?;
        if kind == Kind::Pred {
            return Err(HookError::KindMismatch);
        }
        let (a, b) = (self.checked(a, kind)?, self.checked(b, kind)?);
        self.add(Node::Compare(op, a, b), Kind::Pred)
    }

    pub fn logic(&mut self, op: Logic, a: Value, b: Value) -> Result<Value, HookError> {
        let (a, b) = (self.checked(a, Kind::Pred)?, self.checked(b, Kind::Pred)?);
        self.add(Node::Logic(op, a, b), Kind::Pred)
    }

    pub fn not(&mut self, a: Value) -> Result<Value, HookError> {
        let a = self.checked(a, Kind::Pred)?;
        self.add(Node::Not(a), Kind::Pred)
    }

    /// `a` where `predicate` holds, else `b`, both of one kind, FP32 or unsigned.
    pub fn select(&mut self, predicate: Value, a: Value, b: Value) -> Result<Value, HookError> {
        let predicate = self.checked(predicate, Kind::Pred)?;
        let kind = self.kind(a)?;
        if kind == Kind::Pred {
            return Err(HookError::KindMismatch);
        }
        let (a, b) = (self.checked(a, kind)?, self.checked(b, kind)?);
        self.add(Node::Select(predicate, a, b), kind)
    }

    pub fn round(&mut self, dtype: Dtype, a: Value) -> Result<Value, HookError> {
        let a = self.checked(a, Kind::F32)?;
        if dtype == Dtype::F8E8M0 {
            return Err(HookError::KindMismatch);
        }
        match dtype.kind() {
            _ if dtype == Dtype::F32 => Ok(a),
            Kind::F32 => self.add(Node::Round(dtype, a), Kind::F32),
            Kind::Pred | Kind::U32 => Err(HookError::KindMismatch),
        }
    }

    /// `value` stored as `dtype`, the next of the family's outputs.
    pub fn output(&mut self, value: Value, dtype: Dtype) -> Result<(), HookError> {
        let value = self.checked(value, Kind::F32)?;
        if dtype == Dtype::F8E8M0 || dtype.kind() != Kind::F32 {
            return Err(HookError::KindMismatch);
        }
        self.outputs.push(Output { value, dtype, summed: None });
        Ok(())
    }

    /// `value` summed over each run of `span` columns of a row, the next of the family's outputs (`Output`'s
    /// `summed`), in FP32. Never the first: that one is the element a family stores.
    pub fn output_summed(&mut self, value: Value, span: u16) -> Result<(), HookError> {
        let value = self.checked(value, Kind::F32)?;
        if span == 0 || self.outputs.is_empty() {
            return Err(HookError::Unreadable);
        }
        self.outputs.push(Output { value, dtype: Dtype::F32, summed: Some(span) });
        Ok(())
    }

    /// The program: its nodes those an output reads, in the order they were made; every side read.
    pub fn finish(self) -> Result<Program, HookError> {
        if self.outputs.is_empty() {
            return Err(HookError::NoOutput);
        }
        let mut read = vec![false; self.nodes.len()];
        for output in &self.outputs {
            read[output.value.index()] = true;
        }
        for at in (0..self.nodes.len()).rev() {
            if read[at] {
                for operand in operands(&self.nodes[at]) {
                    read[operand.index()] = true;
                }
            }
        }
        let mut renamed = vec![Value(0); self.nodes.len()];
        let mut nodes = Vec::new();
        let mut kinds = Vec::new();
        for (at, node) in self.nodes.iter().enumerate() {
            if !read[at] {
                continue;
            }
            let rename = |value: Value| renamed[value.index()];
            let kept = match *node {
                Node::Unary(op, a) => Node::Unary(op, rename(a)),
                Node::Binary(op, a, b) => Node::Binary(op, rename(a), rename(b)),
                Node::Bits(op, a, b) => Node::Bits(op, rename(a), rename(b)),
                Node::Convert(op, a) => Node::Convert(op, rename(a)),
                Node::Compare(op, a, b) => Node::Compare(op, rename(a), rename(b)),
                Node::Logic(op, a, b) => Node::Logic(op, rename(a), rename(b)),
                Node::Not(a) => Node::Not(rename(a)),
                Node::Select(p, a, b) => Node::Select(rename(p), rename(a), rename(b)),
                Node::Round(dtype, a) => Node::Round(dtype, rename(a)),
                leaf => leaf,
            };
            renamed[at] = Value(nodes.len() as u16);
            nodes.push(kept);
            kinds.push(self.kinds[at]);
        }
        for side in 0..self.sides.len() {
            let side = side as u8;
            if !nodes.iter().any(|node| matches!(*node, Node::Side(read) | Node::Entry(read, _) if read == side)) {
                return Err(HookError::UnreadSide);
            }
        }
        let outputs = self
            .outputs
            .iter()
            .map(|output| Output {
                value: renamed[output.value.index()],
                dtype: output.dtype,
                summed: output.summed,
            })
            .collect();
        Ok(Program {
            lanes: self.lanes,
            sides: self.sides,
            nodes,
            kinds,
            outputs,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_side_held_whole_is_read_by_its_entries_alone() {
        // One buffer of a side's entries (`Slots`, `Parts`), each entry a read of it: past its entries, of a side
        // not held whole, or the side read whole, none.
        let mut b = Builder::new(1);
        let acc = b.lane(0).unwrap();
        let slots = b.declare(Dtype::F32, Index { group: false, row: Axis::EACH, col: Axis::Slots(4) }).unwrap();
        let plain = b.declare(Dtype::F32, Index::COL).unwrap();
        assert_eq!(b.read(slots), Err(HookError::NoSuchEntry));
        assert_eq!(b.entry(slots, 4), Err(HookError::NoSuchEntry));
        assert_eq!(b.entry(plain, 0), Err(HookError::NoSuchEntry));
        // `side` of a whole axis, and a side whole along both axes, declare nothing: the program finishes.
        let whole = Index { group: false, row: Axis::EACH, col: Axis::Parts(2) };
        assert_eq!(b.side(Dtype::F32, whole), Err(HookError::NoSuchEntry));
        let both = Index { group: false, row: Axis::Slots(2), col: Axis::Parts(2) };
        assert_eq!(b.declare(Dtype::F32, both), Err(HookError::NoSuchEntry));
        let (first, last) = (b.entry(slots, 0).unwrap(), b.entry(slots, 3).unwrap());
        let bias = b.read(plain).unwrap();
        let sum = b.binary(Binary::Add, first, last).unwrap();
        let sum = b.binary(Binary::Add, sum, bias).unwrap();
        let out = b.binary(Binary::Add, acc, sum).unwrap();
        b.output(out, Dtype::F32).unwrap();
        let program = b.finish().unwrap();
        assert_eq!(Program::parse(&program.canonical()).unwrap(), program);
        assert_eq!(Axis::parse("#*/4"), Ok(Axis::Slots(4)));
        assert_eq!(Axis::parse("+*/4"), Ok(Axis::Parts(4)));
        assert_eq!(Axis::parse("#*/1"), Err(HookError::Unreadable));
        // Its buffer `[rows, 4]` and a `Parts(4)` side's `4 * cols`.
        let rows = Extent::of(0, 0);
        let cols = Extent::of(1, 0);
        let specs = program.side_specs(rows, cols, DimConstraint::AnyPos).unwrap();
        assert_eq!(specs[0].dims[..2], [DimConstraint::EqArgDim { arg: 0, dim: 0 }, DimConstraint::Fixed(4)]);
        // A side held whole that no entry reads is one no output reads.
        let mut b = Builder::new(1);
        let acc = b.lane(0).unwrap();
        b.declare(Dtype::F32, Index { group: false, row: Axis::Broadcast, col: Axis::Parts(2) }).unwrap();
        b.output(acc, Dtype::F32).unwrap();
        assert_eq!(b.finish().map(|_| ()), Err(HookError::UnreadSide));
    }

    fn biased_silu() -> Program {
        let mut b = Builder::new(1);
        let acc = b.lane(0).unwrap();
        let bias = b.side(Dtype::F32, Index::COL).unwrap();
        let sum = b.binary(Binary::Add, acc, bias).unwrap();
        let rounded = b.round(Dtype::Bf16, sum).unwrap();
        let act = b.unary(Unary::Silu, rounded).unwrap();
        b.output(act, Dtype::Bf16).unwrap();
        b.output(sum, Dtype::F32).unwrap();
        b.finish().unwrap()
    }

    #[test]
    fn a_program_reads_back_from_its_canonical_text_as_itself() {
        let program = biased_silu();
        assert_eq!(Program::parse(&program.canonical()).unwrap(), program);
    }

    #[test]
    fn one_computation_is_one_node_and_an_unread_one_none() {
        let mut b = Builder::new(1);
        let acc = b.lane(0).unwrap();
        let two = b.constant(2.0).unwrap();
        let first = b.binary(Binary::Mul, acc, two).unwrap();
        let again = b.binary(Binary::Mul, acc, two).unwrap();
        b.unary(Unary::Exp, acc).unwrap();
        assert_eq!(first, again);
        b.output(first, Dtype::F32).unwrap();
        assert_eq!(b.finish().unwrap().nodes().len(), 3);
    }

    #[test]
    fn a_side_no_output_reads_and_a_predicate_stored_are_refused() {
        let mut b = Builder::new(1);
        let acc = b.lane(0).unwrap();
        b.side(Dtype::F32, Index::ROW).unwrap();
        b.output(acc, Dtype::F32).unwrap();
        assert_eq!(b.finish(), Err(HookError::UnreadSide));
        let mut b = Builder::new(1);
        let acc = b.lane(0).unwrap();
        let positive = b.compare(Compare::Gt, acc, acc).unwrap();
        assert_eq!(b.output(positive, Dtype::F32), Err(HookError::KindMismatch));
        assert_eq!(b.lane(1), Err(HookError::NoSuchLane));
        // A side spanning runs of no coordinates is refused as its text would be.
        let empty = Index { group: false, row: Axis::Block(0), col: Axis::Broadcast };
        assert_eq!(b.side(Dtype::F32, empty), Err(HookError::Unreadable));
        assert_eq!(b.side(Dtype::F32, Index { col: Axis::Periodic(0), ..Index::ROW }), Err(HookError::Unreadable));
        assert_eq!(b.side(Dtype::F32, Index { col: Axis::Periodic(1), ..Index::ROW }), Err(HookError::Unreadable));
        // A program reading its group as an unsigned value reads its group.
        let mut b = Builder::new(1);
        let acc = b.lane(0).unwrap();
        let group = b.index(Coordinate::Group).unwrap();
        let group = b.convert(Convert::ToF32, group).unwrap();
        let sum = b.binary(Binary::Add, acc, group).unwrap();
        b.output(sum, Dtype::F32).unwrap();
        assert!(b.finish().unwrap().reads_group());
    }

    #[test]
    fn a_lane_read_through_one_rounding_alone_stands_for_its_stored_rounding() {
        let program = biased_silu();
        assert!(!program.reads_lane_rounded_alone(0, Dtype::Bf16));
        let mut b = Builder::new(1);
        let acc = b.lane(0).unwrap();
        let rounded = b.round(Dtype::Bf16, acc).unwrap();
        let act = b.unary(Unary::Sigmoid, rounded).unwrap();
        b.output(act, Dtype::Bf16).unwrap();
        assert!(b.finish().unwrap().reads_lane_rounded_alone(0, Dtype::Bf16));
    }

    #[test]
    fn a_blocked_side_spans_its_extent_in_runs() {
        let mut b = Builder::new(1);
        let operand = b.lane(0).unwrap();
        let inv_rms = b
            .side(
                Dtype::F32,
                Index {
                    group: false,
                    row: Axis::EACH,
                    col: Axis::Block(2048),
                },
            )
            .unwrap();
        let weight = b.side(Dtype::Bf16, Index::COL).unwrap();
        let scaled = b.binary(Binary::Mul, operand, inv_rms).unwrap();
        let normed = b.binary(Binary::Mul, scaled, weight).unwrap();
        b.output(normed, Dtype::Bf16).unwrap();
        let program = b.finish().unwrap();
        let specs = program.side_specs(Extent::of(0, 0), Extent::of(0, 1), DimConstraint::AnyPos).unwrap();
        assert_eq!(specs[0].rank, Some(2));
        assert_eq!(
            specs[0].dims[1],
            DimConstraint::CeilDivArgDim {
                arg: 0,
                dim: 1,
                div: 2048
            }
        );
        assert_eq!(specs[1].dims[0], DimConstraint::EqArgDim { arg: 0, dim: 1 });
        assert_eq!(Program::parse(&program.canonical()).unwrap(), program);
    }

    #[test]
    fn a_periodic_side_spans_its_period_and_a_mask_reads_as_a_predicate() {
        let mut b = Builder::new(1);
        let streams = b.lane(0).unwrap();
        let weight = b
            .side(
                Dtype::Bf16,
                Index {
                    group: false,
                    row: Axis::Broadcast,
                    col: Axis::Periodic(2048),
                },
            )
            .unwrap();
        let mask = b.side(Dtype::Pred, Index::ROW).unwrap();
        let zero = b.constant(0.0).unwrap();
        assert_eq!(
            b.binary(Binary::Mul, mask, weight),
            Err(HookError::KindMismatch)
        );
        let scaled = b.binary(Binary::Mul, streams, weight).unwrap();
        let kept = b.select(mask, scaled, zero).unwrap();
        b.output(kept, Dtype::Bf16).unwrap();
        let program = b.finish().unwrap();
        let specs = program.side_specs(Extent::of(0, 0), Extent::of(0, 1), DimConstraint::AnyPos).unwrap();
        assert_eq!(
            (specs[0].rank, specs[0].dims[0]),
            (Some(1), DimConstraint::Fixed(2048))
        );
        assert_eq!(specs[1].dtype_mask, dtype_bit(BufferDType::U8));
        assert_eq!(Program::parse(&program.canonical()).unwrap(), program);
    }

    #[test]
    fn slot_and_part_axes_round_trip_and_derive_side_specs() {
        assert!(Axis::Slot { at: 0, count: 4 }.valid());
        assert!(Axis::Part { at: 3, count: 4 }.valid());
        assert!(!Axis::Slot { at: 4, count: 4 }.valid());
        assert!(!Axis::Slot { at: 0, count: 1 }.valid());
        assert!(!Axis::Part { at: 2, count: 2 }.valid());
        assert!(!Axis::Part { at: 0, count: 1 }.valid());
        assert_eq!(Axis::parse("#2/4"), Ok(Axis::Slot { at: 2, count: 4 }));
        assert_eq!(Axis::parse("+3/4"), Ok(Axis::Part { at: 3, count: 4 }));
        assert!(Axis::parse("#4/4").is_err());
        assert!(Axis::parse("+0/1").is_err());

        let mut b = Builder::new(0);
        let rate = b
            .side(
                Dtype::F32,
                Index {
                    group: false,
                    row: Axis::EACH,
                    col: Axis::Slot { at: 1, count: 4 },
                },
            )
            .unwrap();
        let stream = b
            .side(
                Dtype::Bf16,
                Index {
                    group: false,
                    row: Axis::EACH,
                    col: Axis::Part { at: 1, count: 4 },
                },
            )
            .unwrap();
        let prod = b.binary(Binary::Mul, rate, stream).unwrap();
        b.output(prod, Dtype::F32).unwrap();
        let program = b.finish().unwrap();
        assert_eq!(Program::parse(&program.canonical()).unwrap(), program);

        let specs = program
            .side_specs(Extent::of(0, 0), Extent::of(1, 1), DimConstraint::AnyPos)
            .unwrap();
        assert_eq!(specs.len(), 2);
        assert_eq!(specs[0].rank, Some(2));
        assert_eq!(specs[0].dims[0], DimConstraint::EqArgDim { arg: 0, dim: 0 });
        assert_eq!(specs[0].dims[1], DimConstraint::Fixed(4));
        assert_eq!(specs[1].rank, Some(2));
        assert_eq!(specs[1].dims[0], DimConstraint::EqArgDim { arg: 0, dim: 0 });
        assert_eq!(
            specs[1].dims[1],
            DimConstraint::MulDivArgDim {
                arg: 1,
                dim: 1,
                mul: 4,
                div: 1
            }
        );

        let specs_div = program
            .side_specs(
                Extent::of(0, 0),
                Extent { arg: 0, dim: 1, div: 4 },
                DimConstraint::AnyPos,
            )
            .unwrap();
        assert_eq!(specs_div[1].dims[1], DimConstraint::EqArgDim { arg: 0, dim: 1 });

        let mut e8 = Builder::new(1);
        let code = e8.lane(0).unwrap();
        let scale = e8
            .side(Dtype::F8E8M0, Index { group: false, row: Axis::EACH, col: Axis::Block(32) })
            .unwrap();
        assert_eq!(e8.round(Dtype::F8E8M0, code), Err(HookError::KindMismatch));
        assert_eq!(e8.output(code, Dtype::F8E8M0), Err(HookError::KindMismatch));
        let prod = e8.binary(Binary::Mul, code, scale).unwrap();
        e8.output(prod, Dtype::Bf16).unwrap();
        let e8_prog = e8.finish().unwrap();
        assert_eq!(Program::parse(&e8_prog.canonical()).unwrap(), e8_prog);
        let e8_specs = e8_prog
            .side_specs(Extent::of(0, 0), Extent::of(0, 1), DimConstraint::AnyPos)
            .unwrap();
        assert_eq!(e8_specs[0].dtype_mask, dtype_bit(BufferDType::F8E8M0Fnu));
    }

    #[test]
    fn is_e2m1_recognizes_negated_subnormal_and_packing_round_trips() {
        use crate::codegen::gemm::{Packing, Plane};

        let mut b = Builder::with_lanes(&[Kind::U32]).unwrap();
        let code = b.lane(0).unwrap();
        let one = b.integer(1).unwrap();
        let three = b.integer(3).unwrap();
        let c126 = b.integer(126).unwrap();
        let c22 = b.integer(22).unwrap();
        let c23 = b.integer(23).unwrap();
        let c31 = b.integer(31).unwrap();
        let zero = b.integer(0).unwrap();
        let half = b.constant(0.5).unwrap();
        let code_shr1 = b.bits(Bits::Shr, code, one).unwrap();
        let exp = b.bits(Bits::And, code_shr1, three).unwrap();
        let man = b.bits(Bits::And, code, one).unwrap();
        let code_shr3 = b.bits(Bits::Shr, code, three).unwrap();
        let sign = b.bits(Bits::Shl, code_shr3, c31).unwrap();
        let exp_bias = b.bits(Bits::Add, exp, c126).unwrap();
        let raised = b.bits(Bits::Shl, exp_bias, c23).unwrap();
        let sign_exp = b.bits(Bits::Or, sign, raised).unwrap();
        let man_shl = b.bits(Bits::Shl, man, c22).unwrap();
        let normal_bits = b.bits(Bits::Or, sign_exp, man_shl).unwrap();
        let normal = b.convert(Convert::FromBits, normal_bits).unwrap();
        let man_f32 = b.convert(Convert::ToF32, man).unwrap();
        let sub_pos = b.binary(Binary::Mul, man_f32, half).unwrap();
        let sub_neg = b.unary(Unary::Neg, sub_pos).unwrap();
        let is_neg = b.compare(Compare::Ne, sign, zero).unwrap();
        let sub = b.select(is_neg, sub_neg, sub_pos).unwrap();
        let is_sub = b.compare(Compare::Eq, exp, zero).unwrap();
        let val = b.select(is_sub, sub, normal).unwrap();
        b.output(val, Dtype::Bf16).unwrap();
        let prog = b.finish().unwrap();
        assert!(prog.is_e2m1(val, 0));

        let nvfp4 = Packing::from_planes(16, 2, &[Plane { bits: 4, words: 1, offset: 0 }]).unwrap();
        assert_eq!(nvfp4.format(), "g16 w2 p4.1.0");
        assert_eq!(Packing::parse(&nvfp4.format()), Some(nvfp4));
        assert!(Packing::from_planes(16, 2, &[Plane { bits: 4, words: 1, offset: 0 }, Plane { bits: 4, words: 1, offset: 1 }]).is_none());
    }
}
