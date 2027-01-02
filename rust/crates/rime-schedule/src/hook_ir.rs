//! Device-agnostic canonical entrywise hook IR (`#![forbid(unsafe_code)]`) shared by
//! `rime-schedule`, `rime-ptx` (NVIDIA PTX), and `rime-mosaic-tpu` (OpenXLA Mosaic TPU MLIR).
//!
//! A [`Program`] evaluates an entrywise expression at each element of a kernel's tile: its values
//! are the family's own lanes (accumulators / operand elements), side operands indexed over
//! `(group?, row, col)`, coordinates, and constants, through typed arithmetic, comparisons,
//! selections, bit ops, and roundings to typed outputs. Programs are canonical as built
//! (hash-consed, dead-code pruned, sides in declared order), so [`Program::canonical`] is the
//! stable wire/cache identity across backends.

use std::collections::HashMap;
use std::fmt::Write as _;

/// A value of a program: the place of the node that makes it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Value(pub u16);

impl Value {
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// The storage type of a side operand or an output. Floating types compute in FP32, `Pred` is a
/// boolean byte (nonzero where true), and unsigned integer types hold zero-extended 32-bit values.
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

    pub const fn kind(self) -> Kind {
        match self {
            Self::Pred => Kind::Pred,
            Self::U8 | Self::U32 => Kind::U32,
            _ => Kind::F32,
        }
    }

    pub fn parse(tag: &str) -> Result<Self, HookError> {
        Self::ALL
            .into_iter()
            .find(|dtype| dtype.tag() == tag)
            .ok_or(HookError::Unreadable)
    }
}

/// How a side operand spans one of the element's coordinates.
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

    pub fn tag(self) -> String {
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

    pub const fn entries(self) -> Option<u16> {
        match self {
            Self::Slots(count) | Self::Parts(count) => Some(count),
            _ => None,
        }
    }

    pub const fn at_entry(self, at: u16) -> Self {
        match self {
            Self::Slots(count) => Self::Slot { at, count },
            Self::Parts(count) => Self::Part { at, count },
            axis => axis,
        }
    }

    pub const fn valid(self) -> bool {
        match self {
            Self::Broadcast => true,
            Self::Block(span) => span > 0,
            Self::Periodic(period) => period > 1,
            Self::Member { span, at, count } => span > 0 && at < count,
            Self::Slot { at, count } | Self::Part { at, count } => count > 1 && at < count,
            Self::Slots(count) | Self::Parts(count) => count > 1,
        }
    }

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

/// Where a side operand's value of an element lies: `[groups?, rows', cols']`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Index {
    pub group: bool,
    pub row: Axis,
    pub col: Axis,
}

impl Index {
    pub const SCALAR: Self = Self { group: false, row: Axis::Broadcast, col: Axis::Broadcast };
    pub const ROW: Self = Self { group: false, row: Axis::EACH, col: Axis::Broadcast };
    pub const COL: Self = Self { group: false, row: Axis::Broadcast, col: Axis::EACH };
    pub const ELEMENT: Self = Self { group: false, row: Axis::EACH, col: Axis::EACH };

    pub fn rank(self) -> usize {
        usize::from(self.group) + self.row.rank() + self.col.rank()
    }

    pub const fn entries(self) -> Result<Option<u16>, HookError> {
        match (self.row.entries(), self.col.entries()) {
            (None, None) => Ok(None),
            (Some(count), None) | (None, Some(count)) => Ok(Some(count)),
            (Some(_), Some(_)) => Err(HookError::NoSuchEntry),
        }
    }

    /// Expected global buffer shape for a side with this index over `(groups, rows, cols)`.
    pub fn expected_shape(self, groups: u64, rows: u64, cols: u64) -> Vec<u64> {
        let mut dims = Vec::with_capacity(4);
        if self.group {
            dims.push(groups);
        }
        for (axis, extent) in [(self.row, rows), (self.col, cols)] {
            match axis {
                Axis::Broadcast => {}
                Axis::Block(span) => dims.push(extent.div_ceil(u64::from(span))),
                Axis::Periodic(period) => dims.push(u64::from(period)),
                Axis::Member { span, count, .. } => {
                    dims.push(extent.div_ceil(u64::from(span)));
                    dims.push(u64::from(count));
                }
                Axis::Slot { count, .. } | Axis::Slots(count) => dims.push(u64::from(count)),
                Axis::Part { count, .. } | Axis::Parts(count) => {
                    dims.push(extent.saturating_mul(u64::from(count)));
                }
            }
        }
        if dims.is_empty() {
            dims.push(1);
        }
        dims
    }
}

/// A side operand: its storage type and where its value of an element lies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Side {
    pub dtype: Dtype,
    pub index: Index,
}

/// A coordinate of the element a family evaluates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Coordinate {
    Row,
    Col,
    Group,
}

impl Coordinate {
    pub const fn tag(self) -> &'static str {
        match self {
            Self::Row => "row",
            Self::Col => "col",
            Self::Group => "group",
        }
    }
}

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
    Silu,
    GeluTanh,
    Erf,
    Floor,
    Ceil,
    RoundEven,
    Trunc,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Binary {
    Add,
    Sub,
    Mul,
    Div,
    Max,
    Min,
}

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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Convert {
    ToF32,
    ToU32,
    FromBits,
    ToBits,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Compare {
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Logic {
    And,
    Or,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Node {
    Lane(u8),
    Side(u8),
    Entry(u8, u16),
    Coordinate(Coordinate),
    Index(Coordinate),
    Constant(u32),
    Integer(u32),
    Bits(Bits, Value, Value),
    Convert(Convert, Value),
    Unary(Unary, Value),
    Binary(Binary, Value, Value),
    Compare(Compare, Value, Value),
    Logic(Logic, Value, Value),
    Not(Value),
    Select(Value, Value, Value),
    Round(Dtype, Value),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Kind {
    F32,
    Pred,
    U32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Output {
    pub value: Value,
    pub dtype: Dtype,
    pub summed: Option<u16>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HookError {
    NoSuchLane,
    NoSuchValue,
    NoSuchSide,
    KindMismatch,
    UnreadSide,
    NoSuchEntry,
    NoOutput,
    TooLarge,
    Unreadable,
}

impl std::fmt::Display for HookError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let msg = match self {
            Self::NoSuchLane => "a lane past the program's lanes",
            Self::NoSuchValue => "a value no node of the program makes",
            Self::NoSuchSide => "a side operand the program has not declared",
            Self::KindMismatch => "an operation reads a value of a kind it does not take",
            Self::UnreadSide => "a side operand no output reads",
            Self::NoSuchEntry => "an entry of a side held whole past its entries, or of a side not held whole, or such a side read whole",
            Self::NoOutput => "a program with no output",
            Self::TooLarge => "a program past 65535 nodes or 255 sides",
            Self::Unreadable => "a program's text that does not read as one",
        };
        f.write_str(msg)
    }
}

impl std::error::Error for HookError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Grid {
    digits: u32,
    least: i32,
    bound: i32,
}

impl Grid {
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

/// Canonical entrywise hook program shared across NVIDIA PTX and Google Cloud TPU Mosaic MLIR.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Program {
    lanes: Vec<Kind>,
    sides: Vec<Side>,
    nodes: Vec<Node>,
    kinds: Vec<Kind>,
    outputs: Vec<Output>,
}

impl Program {
    /// The entire element program is a single residual tile. Inspect
    /// def-use edges so commutative order and value numbering are immaterial.
    pub fn residual_side(&self) -> Option<Dtype> {
        let [output] = self.outputs() else { return None };
        let [side] = self.sides() else { return None };
        if self.lanes() != 1 || output.summed.is_some() || side.index != Index::ELEMENT {
            return None;
        }
        let Node::Binary(Binary::Add, lhs, rhs) = self.nodes()[output.value.index()] else { return None };
        matches!((self.nodes()[lhs.index()], self.nodes()[rhs.index()]),
            (Node::Lane(0), Node::Side(0)) | (Node::Side(0), Node::Lane(0))).then_some(side.dtype)
    }

    pub fn lanes(&self) -> u8 {
        self.lanes.len() as u8
    }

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

    pub fn sums_rows(&self) -> bool {
        self.outputs.iter().any(|output| output.summed.is_some())
    }

    pub fn reads_group(&self) -> bool {
        self.sides.iter().any(|side| side.index.group)
            || self.nodes.iter().any(|node| matches!(node, Node::Coordinate(Coordinate::Group) | Node::Index(Coordinate::Group)))
    }

    pub fn makes_fp8(&self) -> bool {
        let fp8 = |dtype: Dtype| matches!(dtype, Dtype::F8E4M3 | Dtype::F8E5M2);
        self.nodes.iter().any(|node| matches!(node, Node::Round(dtype, _) if fp8(*dtype)))
            || self.outputs.iter().any(|output| fp8(output.dtype))
    }

    pub fn kind(&self, value: Value) -> Kind {
        self.kinds[value.index()]
    }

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

    pub fn is_e2m1(&self, value: Value, lane: u8) -> bool {
        const E2M1: [f32; 16] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];
        self.kind(value) == Kind::F32
            && (0_u32..16).all(|code| self.at_code(value, lane, code) == Some(E2M1[code as usize].to_bits()))
    }

    pub fn bf16_headroom(&self, value: Value) -> Option<i32> {
        let grid = self.grid(value)?;
        (grid.digits <= 8 && grid.least >= -133 && grid.bound <= 128).then_some(128 - grid.bound)
    }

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

    pub fn canonical(&self) -> String {
        let mut text = format!("h1 l{}", self.lanes.len());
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
}

impl Unary {
    pub fn named(tag: &str) -> Option<Self> {
        UNARY.iter().find(|(_, name)| *name == tag).map(|(op, _)| *op)
    }

    pub fn tag(self) -> &'static str {
        tag_of(&UNARY, self)
    }
}

impl Bits {
    pub fn named(tag: &str) -> Option<Self> {
        BITS.iter().find(|(_, name)| *name == tag).map(|(op, _)| *op)
    }

    pub fn tag(self) -> &'static str {
        tag_of(&BITS, self)
    }
}

impl Convert {
    pub fn named(tag: &str) -> Option<Self> {
        CONVERT.iter().find(|(_, name)| *name == tag).map(|(op, _)| *op)
    }

    pub fn tag(self) -> &'static str {
        tag_of(&CONVERT, self)
    }
}

impl Binary {
    pub fn named(tag: &str) -> Option<Self> {
        BINARY.iter().find(|(_, name)| *name == tag).map(|(op, _)| *op)
    }

    pub fn tag(self) -> &'static str {
        tag_of(&BINARY, self)
    }
}

impl Compare {
    pub fn named(tag: &str) -> Option<Self> {
        COMPARE.iter().find(|(_, name)| *name == tag).map(|(op, _)| *op)
    }

    pub fn tag(self) -> &'static str {
        tag_of(&COMPARE, self)
    }
}

impl Logic {
    pub fn named(tag: &str) -> Option<Self> {
        LOGIC.iter().find(|(_, name)| *name == tag).map(|(op, _)| *op)
    }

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

fn made_at(made: &[Value], text: &str) -> Result<Value, HookError> {
    let at: usize = text.parse().map_err(|_| HookError::Unreadable)?;
    made.get(at).copied().ok_or(HookError::NoSuchValue)
}

/// The values `node` reads.
pub fn operands(node: &Node) -> Vec<Value> {
    match *node {
        Node::Lane(_)
        | Node::Side(_)
        | Node::Entry(_, _)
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

/// Canonical hash-consing builder for [`Program`].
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

    pub fn lane(&mut self, lane: u8) -> Result<Value, HookError> {
        let kind = *self.lanes.get(usize::from(lane)).ok_or(HookError::NoSuchLane)?;
        self.add(Node::Lane(lane), kind)
    }

    pub fn side(&mut self, dtype: Dtype, index: Index) -> Result<Value, HookError> {
        if index.entries()?.is_some() {
            return Err(HookError::NoSuchEntry);
        }
        let side = self.declare(dtype, index)?;
        self.read(side)
    }

    pub fn declare(&mut self, dtype: Dtype, index: Index) -> Result<u8, HookError> {
        if !(index.row.valid() && index.col.valid()) {
            return Err(HookError::Unreadable);
        }
        index.entries()?;
        let side = u8::try_from(self.sides.len()).map_err(|_| HookError::TooLarge)?;
        self.sides.push(Side { dtype, index });
        Ok(side)
    }

    pub fn read(&mut self, side: u8) -> Result<Value, HookError> {
        let laid = self.sides.get(usize::from(side)).ok_or(HookError::NoSuchSide)?;
        if laid.index.entries()?.is_some() {
            return Err(HookError::NoSuchEntry);
        }
        let kind = laid.dtype.kind();
        self.add(Node::Side(side), kind)
    }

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

    pub fn index(&mut self, coordinate: Coordinate) -> Result<Value, HookError> {
        self.add(Node::Index(coordinate), Kind::U32)
    }

    pub fn constant(&mut self, value: f32) -> Result<Value, HookError> {
        self.constant_bits(value.to_bits())
    }

    pub fn constant_bits(&mut self, bits: u32) -> Result<Value, HookError> {
        self.add(Node::Constant(bits), Kind::F32)
    }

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

    pub fn bits(&mut self, op: Bits, a: Value, b: Value) -> Result<Value, HookError> {
        let (a, b) = (self.checked(a, Kind::U32)?, self.checked(b, Kind::U32)?);
        self.add(Node::Bits(op, a, b), Kind::U32)
    }

    pub fn convert(&mut self, op: Convert, a: Value) -> Result<Value, HookError> {
        let (from, to) = match op {
            Convert::ToF32 | Convert::FromBits => (Kind::U32, Kind::F32),
            Convert::ToU32 | Convert::ToBits => (Kind::F32, Kind::U32),
        };
        let a = self.checked(a, from)?;
        self.add(Node::Convert(op, a), to)
    }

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

    pub fn select(&mut self, predicate: Value, a: Value, b: Value) -> Result<Value, HookError> {
        let predicate = self.checked(predicate, Kind::Pred)?;
        let kind = self.kind(a)?;
        if kind == Kind::Pred {
            return Err(HookError::KindMismatch);
        }
        let (a, b) = (self.checked(a, kind)?, self.checked(b, kind)?);
        self.add(Node::Select(predicate, a, b), kind)
    }

    /// Replays all nodes of `sub` into `self`, mapping `Node::Lane(l)` -> `lane_vals[l]` and
    /// `Node::Side(s)` / `Node::Entry(s, e)` through `side_map[s]` (either a single scalar side
    /// `None` or a fixed part entry `Some(entry)` when lifting an elementwise sub-program onto a
    /// packed `Axis::Parts` buffer). Returns `sub`'s output values (rounded to each output dtype).
    pub fn inline_program(
        &mut self,
        sub: &Program,
        lane_vals: &[Value],
        side_map: &[(u8, Option<u16>)],
    ) -> Result<Vec<Value>, HookError> {
        if lane_vals.len() != usize::from(sub.lanes()) || side_map.len() != sub.sides().len() {
            return Err(HookError::KindMismatch);
        }
        let mut remapped = Vec::with_capacity(sub.nodes().len());
        for node in sub.nodes() {
            let v = match *node {
                Node::Lane(l) => lane_vals[usize::from(l)],
                Node::Side(s) => match side_map[usize::from(s)] {
                    (dst, None) => self.read(dst)?,
                    (dst, Some(entry)) => self.entry(dst, entry)?,
                },
                Node::Entry(s, e) => {
                    let (dst, fixed) = side_map[usize::from(s)];
                    if fixed.is_some() {
                        return Err(HookError::NoSuchEntry);
                    }
                    self.entry(dst, e)?
                }
                Node::Coordinate(c) => self.coordinate(c)?,
                Node::Index(c) => self.index(c)?,
                Node::Constant(bits) => self.constant_bits(bits)?,
                Node::Integer(val) => self.integer(val)?,
                Node::Unary(op, a) => self.unary(op, remapped[a.index()])?,
                Node::Binary(op, a, b) => self.binary(op, remapped[a.index()], remapped[b.index()])?,
                Node::Bits(op, a, b) => self.bits(op, remapped[a.index()], remapped[b.index()])?,
                Node::Convert(op, a) => self.convert(op, remapped[a.index()])?,
                Node::Compare(op, a, b) => self.compare(op, remapped[a.index()], remapped[b.index()])?,
                Node::Logic(op, a, b) => self.logic(op, remapped[a.index()], remapped[b.index()])?,
                Node::Not(a) => self.not(remapped[a.index()])?,
                Node::Select(p, a, b) => {
                    self.select(remapped[p.index()], remapped[a.index()], remapped[b.index()])?
                }
                Node::Round(dt, a) => self.round(dt, remapped[a.index()])?,
            };
            remapped.push(v);
        }
        let mut outs = Vec::with_capacity(sub.outputs().len());
        for out in sub.outputs() {
            if out.summed.is_some() {
                return Err(HookError::KindMismatch);
            }
            let v = remapped[out.value.index()];
            let rounded = if out.dtype.kind() == Kind::F32 && out.dtype != Dtype::F32 {
                self.round(out.dtype, v)?
            } else {
                v
            };
            outs.push(rounded);
        }
        Ok(outs)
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

    pub fn output(&mut self, value: Value, dtype: Dtype) -> Result<(), HookError> {
        let value = self.checked(value, Kind::F32)?;
        if dtype == Dtype::F8E8M0 || dtype.kind() != Kind::F32 {
            return Err(HookError::KindMismatch);
        }
        self.outputs.push(Output { value, dtype, summed: None });
        Ok(())
    }

    pub fn output_summed(&mut self, value: Value, span: u16) -> Result<(), HookError> {
        let value = self.checked(value, Kind::F32)?;
        if span == 0 || self.outputs.is_empty() {
            return Err(HookError::Unreadable);
        }
        self.outputs.push(Output { value, dtype: Dtype::F32, summed: Some(span) });
        Ok(())
    }

    pub fn finish(self) -> Result<Program, HookError> {
        self.finish_with_bindings(None)
    }

    /// Project this pass onto its reachable inputs. Indices in `bindings` refer
    /// to the enclosing kernel ABI and retain declaration order. The kernel
    /// itself may still need an omitted argument in a different pass.
    pub fn finish_projected(self, bindings: &mut Vec<usize>) -> Result<Program, HookError> {
        if bindings.len() != self.sides.len() {
            return Err(HookError::NoSuchSide);
        }
        self.finish_with_bindings(Some(bindings))
    }

    fn finish_with_bindings(mut self, bindings: Option<&mut Vec<usize>>) -> Result<Program, HookError> {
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
        let mut live = vec![false; self.sides.len()];
        for node in &nodes {
            if let Node::Side(id) | Node::Entry(id, _) = *node {
                live[usize::from(id)] = true;
            }
        }
        if live.contains(&false) {
            let Some(bindings) = bindings else { return Err(HookError::UnreadSide) };
            let mut indices = vec![0; live.len()];
            let mut next = 0;
            for (old, used) in live.into_iter().enumerate() {
                if used {
                    indices[old] = next as u8;
                    self.sides[next] = self.sides[old];
                    bindings[next] = bindings[old];
                    next += 1;
                }
            }
            bindings.truncate(next);
            self.sides.truncate(next);
            for node in &mut nodes {
                if let Node::Side(id) | Node::Entry(id, _) = node {
                    *id = indices[usize::from(*id)];
                }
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
    fn projection_retains_live_entry_indices_and_kernel_bindings() {
        let mut builder = Builder::new(0);
        let _unused = builder.side(Dtype::F32, Index::ROW).unwrap();
        let x = builder.side(Dtype::F32, Index::ELEMENT).unwrap();
        let table = builder.declare(Dtype::Bf16, Index { col: Axis::Parts(3), ..Index::ELEMENT }).unwrap();
        let part = builder.entry(table, 2).unwrap();
        let y = builder.binary(Binary::Mul, x, part).unwrap();
        builder.output(y, Dtype::F32).unwrap();
        assert_eq!(builder.clone().finish(), Err(HookError::UnreadSide));
        let mut bindings = vec![7, 3, 11];
        let projected = builder.finish_projected(&mut bindings).unwrap();
        assert_eq!(bindings, [3, 11]);
        assert_eq!(projected.sides().len(), 2);
        assert!(projected.nodes().contains(&Node::Side(0)));
        assert!(projected.nodes().contains(&Node::Entry(1, 2)));
        assert_eq!(Program::parse(&projected.canonical()).unwrap(), projected);
    }
}
