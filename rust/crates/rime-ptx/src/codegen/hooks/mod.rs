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

/// The storage type of a side operand or an output; every value computes in FP32, but a `Pred` side's, a
/// mask's byte read as a predicate (nonzero where it holds).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Dtype {
    F32,
    Bf16,
    F16,
    F8E4M3,
    F8E5M2,
    Pred,
}

impl Dtype {
    pub const ALL: [Self; 6] = [
        Self::F32,
        Self::Bf16,
        Self::F16,
        Self::F8E4M3,
        Self::F8E5M2,
        Self::Pred,
    ];

    pub const fn tag(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Bf16 => "bf16",
            Self::F16 => "f16",
            Self::F8E4M3 => "f8e4m3",
            Self::F8E5M2 => "f8e5m2",
            Self::Pred => "pred",
        }
    }

    pub const fn bytes(self) -> u32 {
        match self {
            Self::F32 => 4,
            Self::Bf16 | Self::F16 => 2,
            Self::F8E4M3 | Self::F8E5M2 | Self::Pred => 1,
        }
    }

    /// What a value read as this type is: a predicate for a mask, else an FP32 value.
    pub const fn kind(self) -> Kind {
        match self {
            Self::Pred => Kind::Pred,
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
            Self::Pred => BufferDType::U8,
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
/// that repeats along them (`Periodic(period)`: `coordinate % period`, a weight tiled across streams),
/// a fixed slot `at` of `count` independent of the coordinate (`Slot { at, count }`: extent `Fixed(count)`),
/// or contiguous part `at` of `count` along the axis (`Part { at, count }`: `at * extent + coordinate`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Axis {
    Broadcast,
    Block(u16),
    Periodic(u16),
    Slot { at: u16, count: u16 },
    Part { at: u16, count: u16 },
}

impl Axis {
    pub const EACH: Self = Self::Block(1);

    /// Whether it names coordinates at all, as its canonical text does (`parse`): runs and periods of some,
    /// and slots/parts with `count > 1` and `at < count`.
    pub const fn valid(self) -> bool {
        match self {
            Self::Broadcast => true,
            Self::Block(span) | Self::Periodic(span) => span > 0,
            Self::Slot { at, count } | Self::Part { at, count } => count > 1 && at < count,
        }
    }

    fn tag(self) -> String {
        match self {
            Self::Broadcast => "-".into(),
            Self::Block(1) => "*".into(),
            Self::Block(span) => format!("/{span}"),
            Self::Periodic(period) => format!("%{period}"),
            Self::Slot { at, count } => format!("#{at}/{count}"),
            Self::Part { at, count } => format!("+{at}/{count}"),
        }
    }

    /// The span its canonical tag names: `-` broadcast, `*` each, `/span` a block's, `%period` a period's,
    /// `#at/count` a fixed slot's, `+at/count` a contiguous part's.
    pub fn parse(tag: &str) -> Result<Self, HookError> {
        let number = |text: &str| text.parse::<u16>().ok().filter(|count| *count > 1);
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
        usize::from(self.group)
            + usize::from(self.row != Axis::Broadcast)
            + usize::from(self.col != Axis::Broadcast)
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

/// A comparison of two values, a predicate; `Ne` holds where either is NaN, the others do not.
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
    Coordinate(Coordinate),
    /// An FP32 constant (`f32::to_bits`).
    Constant(u32),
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

/// What a node makes: an FP32 value or a predicate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Kind {
    F32,
    Pred,
}

/// An output: a value stored as `dtype`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Output {
    pub value: Value,
    pub dtype: Dtype,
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
    #[error("an FP32 operation reads a predicate, or a predicate's an FP32 value")]
    KindMismatch,
    #[error("a side operand no output reads")]
    UnreadSide,
    #[error("a program with no output")]
    NoOutput,
    #[error("a program past 65535 nodes or 255 sides")]
    TooLarge,
    #[error("a program's text that does not read as one")]
    Unreadable,
}

/// An entrywise program, canonical as its `Builder` made it.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Program {
    lanes: u8,
    sides: Vec<Side>,
    nodes: Vec<Node>,
    outputs: Vec<Output>,
}

impl Program {
    pub fn lanes(&self) -> u8 {
        self.lanes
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

    /// Whether it reads its element's group: a side laid by group, or the group's coordinate.
    pub fn reads_group(&self) -> bool {
        self.sides.iter().any(|side| side.index.group) || self.nodes.contains(&Node::Coordinate(Coordinate::Group))
    }

    /// Whether it rounds a value to an FP8 type or stores one as such, which takes a target's FP8 conversions.
    pub fn makes_fp8(&self) -> bool {
        let fp8 = |dtype: Dtype| matches!(dtype, Dtype::F8E4M3 | Dtype::F8E5M2);
        self.nodes.iter().any(|node| matches!(node, Node::Round(dtype, _) if fp8(*dtype)))
            || self.outputs.iter().any(|output| fp8(output.dtype))
    }

    /// What `value`'s node makes.
    pub fn kind(&self, value: Value) -> Kind {
        kind_of(&self.nodes[value.index()], &self.sides)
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

    /// The canonical text: its identity on the wire and in a kernel's digest, read back by `parse`.
    pub fn canonical(&self) -> String {
        let mut text = format!("h1 l{}", self.lanes);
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
        }
        text
    }

    /// The program `canonical` wrote, built again through a `Builder`, which checks it as it builds.
    pub fn parse(text: &str) -> Result<Self, HookError> {
        let mut items = text.split(';');
        let lanes = items
            .next()
            .and_then(|head| head.strip_prefix("h1 l"))
            .and_then(|lanes| lanes.parse::<u8>().ok())
            .ok_or(HookError::Unreadable)?;
        let mut builder = Builder::new(lanes);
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
                ["lane", lane] => builder.lane(lane.parse().map_err(|_| HookError::Unreadable)?)?,
                ["side", side] => builder.read(side.parse().map_err(|_| HookError::Unreadable)?)?,
                ["coord", "row"] => builder.coordinate(Coordinate::Row)?,
                ["coord", "col"] => builder.coordinate(Coordinate::Col)?,
                ["coord", "group"] => builder.coordinate(Coordinate::Group)?,
                ["const", bits] => builder.constant_bits(
                    u32::from_str_radix(bits, 16).map_err(|_| HookError::Unreadable)?,
                )?,
                ["not", a] => builder.not(made_at(&made, a)?)?,
                ["select", p, a, b] => {
                    builder.select(made_at(&made, p)?, made_at(&made, a)?, made_at(&made, b)?)?
                }
                ["round", dtype, a] => builder.round(Dtype::parse(dtype)?, made_at(&made, a)?)?,
                [op, a] => {
                    let op = Unary::named(op).ok_or(HookError::Unreadable)?;
                    builder.unary(op, made_at(&made, a)?)?
                }
                [op, a, b] => {
                    let (a, b) = (made_at(&made, a)?, made_at(&made, b)?);
                    if let Some(op) = Binary::named(op) {
                        builder.binary(op, a, b)?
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
                            spanned.push(DimConstraint::Fixed(u32::from(period)))
                        }
                        Axis::Slot { count, .. } => {
                            spanned.push(DimConstraint::Fixed(u32::from(count)))
                        }
                        Axis::Part { count, .. } => spanned.push(extent.parts(count)?),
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

impl Unary {
    /// The operation its canonical text names `tag`.
    pub fn named(tag: &str) -> Option<Self> {
        UNARY.iter().find(|(_, name)| *name == tag).map(|(op, _)| *op)
    }
}

impl Binary {
    pub fn named(tag: &str) -> Option<Self> {
        BINARY.iter().find(|(_, name)| *name == tag).map(|(op, _)| *op)
    }
}

impl Compare {
    pub fn named(tag: &str) -> Option<Self> {
        COMPARE.iter().find(|(_, name)| *name == tag).map(|(op, _)| *op)
    }
}

impl Logic {
    pub fn named(tag: &str) -> Option<Self> {
        LOGIC.iter().find(|(_, name)| *name == tag).map(|(op, _)| *op)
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
        Node::Coordinate(Coordinate::Row) => "coord row".into(),
        Node::Coordinate(Coordinate::Col) => "coord col".into(),
        Node::Coordinate(Coordinate::Group) => "coord group".into(),
        Node::Constant(bits) => format!("const {bits:08x}"),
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

fn kind_of(node: &Node, sides: &[Side]) -> Kind {
    match node {
        Node::Compare(..) | Node::Logic(..) | Node::Not(_) => Kind::Pred,
        Node::Side(side) => sides[usize::from(*side)].dtype.kind(),
        _ => Kind::F32,
    }
}

/// The values `node` reads, in order.
pub fn operands(node: &Node) -> Vec<Value> {
    match *node {
        Node::Lane(_) | Node::Side(_) | Node::Coordinate(_) | Node::Constant(_) => Vec::new(),
        Node::Unary(_, a) | Node::Not(a) | Node::Round(_, a) => vec![a],
        Node::Binary(_, a, b) | Node::Compare(_, a, b) | Node::Logic(_, a, b) => vec![a, b],
        Node::Select(p, a, b) => vec![p, a, b],
    }
}

/// The one way a program is made: each value checked as it is added and hash-consed (one node for one
/// computation), `finish` keeping what an output reads.
#[derive(Debug, Clone)]
pub struct Builder {
    lanes: u8,
    sides: Vec<Side>,
    nodes: Vec<Node>,
    made: HashMap<Node, Value>,
    outputs: Vec<Output>,
}

impl Builder {
    /// A program of `lanes` values its family hands it at each element.
    pub fn new(lanes: u8) -> Self {
        Self {
            lanes,
            sides: Vec::new(),
            nodes: Vec::new(),
            made: HashMap::new(),
            outputs: Vec::new(),
        }
    }

    fn add(&mut self, node: Node) -> Result<Value, HookError> {
        if let Some(value) = self.made.get(&node) {
            return Ok(*value);
        }
        let value = Value(u16::try_from(self.nodes.len()).map_err(|_| HookError::TooLarge)?);
        self.nodes.push(node);
        self.made.insert(node, value);
        Ok(value)
    }

    fn checked(&self, value: Value, kind: Kind) -> Result<Value, HookError> {
        let node = self
            .nodes
            .get(value.index())
            .ok_or(HookError::NoSuchValue)?;
        if kind_of(node, &self.sides) == kind {
            Ok(value)
        } else {
            Err(HookError::KindMismatch)
        }
    }

    /// The family's value `lane` (an accumulator, a paired one, the operand element a prologue reads).
    pub fn lane(&mut self, lane: u8) -> Result<Value, HookError> {
        if lane >= self.lanes {
            return Err(HookError::NoSuchLane);
        }
        self.add(Node::Lane(lane))
    }

    /// The next side operand, of `dtype` and laid as `index`, read at the element: sides are the family's
    /// buffers in the order they are declared.
    pub fn side(&mut self, dtype: Dtype, index: Index) -> Result<Value, HookError> {
        let side = self.declare(dtype, index)?;
        self.read(side)
    }

    /// The next side operand declared, not yet read (`read`): its place among the family's buffers.
    pub fn declare(&mut self, dtype: Dtype, index: Index) -> Result<u8, HookError> {
        if !(index.row.valid() && index.col.valid()) {
            return Err(HookError::Unreadable);
        }
        let side = u8::try_from(self.sides.len()).map_err(|_| HookError::TooLarge)?;
        self.sides.push(Side { dtype, index });
        Ok(side)
    }

    /// The declared side operand `side`'s value of the element.
    pub fn read(&mut self, side: u8) -> Result<Value, HookError> {
        if usize::from(side) >= self.sides.len() {
            return Err(HookError::NoSuchSide);
        }
        self.add(Node::Side(side))
    }

    pub fn coordinate(&mut self, coordinate: Coordinate) -> Result<Value, HookError> {
        self.add(Node::Coordinate(coordinate))
    }

    pub fn constant(&mut self, value: f32) -> Result<Value, HookError> {
        self.constant_bits(value.to_bits())
    }

    pub fn constant_bits(&mut self, bits: u32) -> Result<Value, HookError> {
        self.add(Node::Constant(bits))
    }

    pub fn unary(&mut self, op: Unary, a: Value) -> Result<Value, HookError> {
        let a = self.checked(a, Kind::F32)?;
        self.add(Node::Unary(op, a))
    }

    pub fn binary(&mut self, op: Binary, a: Value, b: Value) -> Result<Value, HookError> {
        let (a, b) = (self.checked(a, Kind::F32)?, self.checked(b, Kind::F32)?);
        self.add(Node::Binary(op, a, b))
    }

    pub fn compare(&mut self, op: Compare, a: Value, b: Value) -> Result<Value, HookError> {
        let (a, b) = (self.checked(a, Kind::F32)?, self.checked(b, Kind::F32)?);
        self.add(Node::Compare(op, a, b))
    }

    pub fn logic(&mut self, op: Logic, a: Value, b: Value) -> Result<Value, HookError> {
        let (a, b) = (self.checked(a, Kind::Pred)?, self.checked(b, Kind::Pred)?);
        self.add(Node::Logic(op, a, b))
    }

    pub fn not(&mut self, a: Value) -> Result<Value, HookError> {
        let a = self.checked(a, Kind::Pred)?;
        self.add(Node::Not(a))
    }

    pub fn select(&mut self, predicate: Value, a: Value, b: Value) -> Result<Value, HookError> {
        let predicate = self.checked(predicate, Kind::Pred)?;
        let (a, b) = (self.checked(a, Kind::F32)?, self.checked(b, Kind::F32)?);
        self.add(Node::Select(predicate, a, b))
    }

    pub fn round(&mut self, dtype: Dtype, a: Value) -> Result<Value, HookError> {
        let a = self.checked(a, Kind::F32)?;
        match dtype {
            Dtype::F32 => Ok(a),
            Dtype::Pred => Err(HookError::KindMismatch),
            _ => self.add(Node::Round(dtype, a)),
        }
    }

    /// `value` stored as `dtype`, the next of the family's outputs.
    pub fn output(&mut self, value: Value, dtype: Dtype) -> Result<(), HookError> {
        let value = self.checked(value, Kind::F32)?;
        if dtype == Dtype::Pred {
            return Err(HookError::KindMismatch);
        }
        self.outputs.push(Output { value, dtype });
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
        for (at, node) in self.nodes.iter().enumerate() {
            if !read[at] {
                continue;
            }
            let rename = |value: Value| renamed[value.index()];
            let kept = match *node {
                Node::Unary(op, a) => Node::Unary(op, rename(a)),
                Node::Binary(op, a, b) => Node::Binary(op, rename(a), rename(b)),
                Node::Compare(op, a, b) => Node::Compare(op, rename(a), rename(b)),
                Node::Logic(op, a, b) => Node::Logic(op, rename(a), rename(b)),
                Node::Not(a) => Node::Not(rename(a)),
                Node::Select(p, a, b) => Node::Select(rename(p), rename(a), rename(b)),
                Node::Round(dtype, a) => Node::Round(dtype, rename(a)),
                leaf => leaf,
            };
            renamed[at] = Value(nodes.len() as u16);
            nodes.push(kept);
        }
        for side in 0..self.sides.len() {
            if !nodes.contains(&Node::Side(side as u8)) {
                return Err(HookError::UnreadSide);
            }
        }
        let outputs = self
            .outputs
            .iter()
            .map(|output| Output {
                value: renamed[output.value.index()],
                dtype: output.dtype,
            })
            .collect();
        Ok(Program {
            lanes: self.lanes,
            sides: self.sides,
            nodes,
            outputs,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
    }
}
