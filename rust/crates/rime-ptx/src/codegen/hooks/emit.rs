//! The one seam every family's emitter calls where it holds an element's values: a program's PTX over the
//! family's registers (`emit`), in registers of the program's own (`registers`), each output an FP32 register
//! the family stores as its output's type.

use super::{Axis, Binary, Compare, Coordinate, Dtype, Kind, Logic, Node, Program, Unary, Value};
use crate::codegen::ir::{PtxRegDecl, PtxType};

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

/// The registers `emit` writes, which the family declares beside its own: one FP32 and one predicate a node,
/// and the program's scratch.
pub fn registers(program: &Program) -> Vec<PtxRegDecl> {
    let nodes = program.nodes().len() as u32;
    vec![
        PtxRegDecl::bank(PtxType::F32, VALUE, nodes),
        PtxRegDecl::bank(PtxType::Pred, PREDICATE, nodes),
        PtxRegDecl::bank(PtxType::F32, SCRATCH, 4),
        PtxRegDecl::bank(PtxType::Pred, SCRATCH_PREDICATE, 2),
        PtxRegDecl::bank(PtxType::U32, INDEX, 4),
        PtxRegDecl::bank(PtxType::U64, ADDRESS, 1),
        PtxRegDecl::bank(PtxType::B16, HALF, 2),
    ]
}

fn value(program: &Program, at: Value) -> String {
    match program.kind(at) {
        Kind::F32 => format!("{VALUE}{}", at.index()),
        Kind::Pred => format!("{PREDICATE}{}", at.index()),
    }
}

fn f32_bits(value: f32) -> String {
    format!("0f{:08X}", value.to_bits())
}

/// The program at `site`: each node in its order, into its own register; each output's FP32 register.
pub fn emit(
    body: &mut Vec<String>,
    program: &Program,
    site: &Site<'_>,
) -> Result<Vec<String>, SiteError> {
    if site.lanes.len() < usize::from(program.lanes()) {
        return Err(SiteError::Lanes);
    }
    if site.sides.len() < program.sides().len() {
        return Err(SiteError::Sides);
    }
    let groups = program.sides().iter().any(|side| side.index.group)
        || program
            .nodes()
            .contains(&Node::Coordinate(Coordinate::Group));
    if groups && site.group.is_none() {
        return Err(SiteError::Group);
    }
    for (at, node) in program.nodes().iter().enumerate() {
        let dst = value(program, Value(at as u16));
        let of = |operand: Value| value(program, operand);
        match *node {
            Node::Lane(lane) => {
                body.push(format!("mov.f32 {dst}, {};", site.lanes[usize::from(lane)]))
            }
            Node::Side(side) => emit_side(body, program, site, side, &dst),
            Node::Coordinate(coordinate) => {
                let source = match coordinate {
                    Coordinate::Row => site.row,
                    Coordinate::Col => site.col,
                    Coordinate::Group => site.group.unwrap_or("0"),
                };
                body.push(format!("mov.u32 {INDEX}0, {source};"));
                body.push(format!("cvt.rn.f32.u32 {dst}, {INDEX}0;"));
            }
            Node::Constant(bits) => body.push(format!("mov.f32 {dst}, 0f{bits:08X};")),
            Node::Unary(op, a) => emit_unary(body, op, &of(a), &dst, site.accurate),
            Node::Binary(op, a, b) => {
                let (a, b) = (of(a), of(b));
                body.push(match op {
                    Binary::Add => format!("add.f32 {dst}, {a}, {b};"),
                    Binary::Sub => format!("sub.f32 {dst}, {a}, {b};"),
                    Binary::Mul => format!("mul.f32 {dst}, {a}, {b};"),
                    Binary::Div if site.accurate => format!("div.rn.f32 {dst}, {a}, {b};"),
                    Binary::Div => format!("div.full.f32 {dst}, {a}, {b};"),
                    Binary::Max => format!("max.NaN.f32 {dst}, {a}, {b};"),
                    Binary::Min => format!("min.NaN.f32 {dst}, {a}, {b};"),
                });
            }
            Node::Compare(op, a, b) => {
                let test = match op {
                    Compare::Lt => "lt",
                    Compare::Le => "le",
                    Compare::Gt => "gt",
                    Compare::Ge => "ge",
                    Compare::Eq => "eq",
                    Compare::Ne => "neu",
                };
                body.push(format!("setp.{test}.f32 {dst}, {}, {};", of(a), of(b)));
            }
            Node::Logic(op, a, b) => {
                let op = match op {
                    Logic::And => "and",
                    Logic::Or => "or",
                };
                body.push(format!("{op}.pred {dst}, {}, {};", of(a), of(b)));
            }
            Node::Not(a) => body.push(format!("not.pred {dst}, {};", of(a))),
            Node::Select(p, a, b) => {
                body.push(format!("selp.f32 {dst}, {}, {}, {};", of(a), of(b), of(p)))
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

/// `dst`, the side operand's value of the element: its place over the axes it spans, outermost first
/// (`[group, row / span, col / span]`), each a run of `span` coordinates, then its load as its type.
fn emit_side(body: &mut Vec<String>, program: &Program, site: &Site<'_>, side: u8, dst: &str) {
    let laid = program.sides()[usize::from(side)];
    let at = format!("{INDEX}0");
    body.push(format!("mov.u32 {at}, 0;"));
    if laid.index.group {
        body.push(format!("mov.u32 {at}, {};", site.group.unwrap_or("0")));
    }
    for (axis, coordinate, extent) in [
        (laid.index.row, site.row, site.rows),
        (laid.index.col, site.col, site.cols),
    ] {
        match axis {
            Axis::Broadcast => continue,
            // Its runs over the extent, and the element's run: `ceil(extent / span)` and `coordinate / span`.
            Axis::Block(1) => {
                body.push(format!("mov.u32 {INDEX}1, {extent};"));
                body.push(format!("mov.u32 {INDEX}2, {coordinate};"));
            }
            Axis::Block(span) => {
                body.push(format!("add.u32 {INDEX}1, {extent}, {};", span - 1));
                body.push(format!("div.u32 {INDEX}1, {INDEX}1, {span};"));
                body.push(format!("div.u32 {INDEX}2, {coordinate}, {span};"));
            }
            // Its period, and the element's place in it: `coordinate % period`.
            Axis::Periodic(period) => {
                body.push(format!("mov.u32 {INDEX}1, {period};"));
                if period.is_power_of_two() {
                    body.push(format!("and.b32 {INDEX}2, {coordinate}, {};", period - 1));
                } else {
                    body.push(format!("rem.u32 {INDEX}2, {coordinate}, {period};"));
                }
            }
        }
        body.push(format!("mad.lo.u32 {at}, {at}, {INDEX}1, {INDEX}2;"));
    }
    body.push(format!(
        "mul.wide.u32 {ADDRESS}0, {at}, {};",
        laid.dtype.bytes()
    ));
    body.push(format!(
        "add.u64 {ADDRESS}0, {ADDRESS}0, {};",
        site.sides[usize::from(side)]
    ));
    match laid.dtype {
        Dtype::F32 => body.push(format!("ld.global.f32 {dst}, [{ADDRESS}0];")),
        Dtype::Bf16 => {
            body.push(format!("ld.global.b16 {HALF}0, [{ADDRESS}0];"));
            body.push(format!("cvt.f32.bf16 {dst}, {HALF}0;"));
        }
        Dtype::F16 => {
            body.push(format!("ld.global.b16 {HALF}0, [{ADDRESS}0];"));
            body.push(format!("cvt.f32.f16 {dst}, {HALF}0;"));
        }
        Dtype::F8E4M3 => {
            body.push(format!("ld.global.u8 {INDEX}3, [{ADDRESS}0];"));
            emit_e4m3_byte(body, &format!("{INDEX}3"), dst);
        }
        Dtype::F8E5M2 => {
            // An E5M2 code is a half's upper byte.
            body.push(format!("ld.global.u8 {INDEX}3, [{ADDRESS}0];"));
            emit_e5m2_byte(body, &format!("{INDEX}3"), dst);
        }
        Dtype::Pred => {
            body.push(format!("ld.global.u8 {INDEX}3, [{ADDRESS}0];"));
            body.push(format!("setp.ne.u32 {dst}, {INDEX}3, 0;"));
        }
    }
}

fn emit_e4m3_byte(body: &mut Vec<String>, byte: &str, dst: &str) {
    body.push(format!("cvt.u16.u32 {HALF}0, {byte};"));
    body.push(format!("cvt.rn.f16x2.e4m3x2 {INDEX}2, {HALF}0;"));
    body.push(format!("mov.b32 {{{HALF}0, {HALF}1}}, {INDEX}2;"));
    body.push(format!("cvt.f32.f16 {dst}, {HALF}0;"));
}

fn emit_e5m2_byte(body: &mut Vec<String>, byte: &str, dst: &str) {
    body.push(format!("shl.b32 {INDEX}2, {byte}, 8;"));
    body.push(format!("cvt.u16.u32 {HALF}0, {INDEX}2;"));
    body.push(format!("cvt.f32.f16 {dst}, {HALF}0;"));
}

/// `dst`, `a` rounded to nearest even in `dtype` (an FP8 type's largest where it is past it), read back.
fn emit_round(body: &mut Vec<String>, dtype: Dtype, a: &str, dst: &str) {
    match dtype {
        // A mask's type no rounding takes (`Builder::round`).
        Dtype::F32 | Dtype::Pred => body.push(format!("mov.f32 {dst}, {a};")),
        Dtype::Bf16 => {
            body.push(format!("cvt.rn.bf16.f32 {HALF}0, {a};"));
            body.push(format!("cvt.f32.bf16 {dst}, {HALF}0;"));
        }
        Dtype::F16 => {
            body.push(format!("cvt.rn.f16.f32 {HALF}0, {a};"));
            body.push(format!("cvt.f32.f16 {dst}, {HALF}0;"));
        }
        Dtype::F8E4M3 => {
            // The pair's low code is `a`'s (`cvt`'s second operand).
            body.push(format!(
                "cvt.rn.satfinite.e4m3x2.f32 {HALF}0, 0f00000000, {a};"
            ));
            body.push(format!("cvt.u32.u16 {INDEX}3, {HALF}0;"));
            body.push(format!("and.b32 {INDEX}3, {INDEX}3, 255;"));
            emit_e4m3_byte(body, &format!("{INDEX}3"), dst);
        }
        Dtype::F8E5M2 => {
            body.push(format!(
                "cvt.rn.satfinite.e5m2x2.f32 {HALF}0, 0f00000000, {a};"
            ));
            body.push(format!("cvt.u32.u16 {INDEX}3, {HALF}0;"));
            body.push(format!("and.b32 {INDEX}3, {INDEX}3, 255;"));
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
fn emit_unary(body: &mut Vec<String>, op: Unary, a: &str, dst: &str, accurate: bool) {
    let (t0, t1) = (format!("{SCRATCH}0"), format!("{SCRATCH}1"));
    let exp2 = if accurate {
        "ex2.approx.f32"
    } else {
        "ex2.approx.ftz.f32"
    };
    let log2 = if accurate {
        "lg2.approx.f32"
    } else {
        "lg2.approx.ftz.f32"
    };
    match op {
        Unary::Neg => body.push(format!("neg.f32 {dst}, {a};")),
        Unary::Abs => body.push(format!("abs.f32 {dst}, {a};")),
        Unary::Exp => {
            body.push(format!("mul.f32 {t0}, {a}, {};", f32_bits(LOG2_E)));
            body.push(format!("{exp2} {dst}, {t0};"));
        }
        Unary::Exp2 => body.push(format!("{exp2} {dst}, {a};")),
        Unary::Log => {
            body.push(format!("{log2} {t0}, {a};"));
            body.push(format!("mul.f32 {dst}, {t0}, {};", f32_bits(LN_2)));
        }
        Unary::Log2 => body.push(format!("{log2} {dst}, {a};")),
        Unary::Sqrt => body.push(format!("sqrt.rn.f32 {dst}, {a};")),
        Unary::Rsqrt if accurate => {
            body.push(format!("sqrt.rn.f32 {t0}, {a};"));
            body.push(format!("div.rn.f32 {dst}, 0f3F800000, {t0};"));
        }
        Unary::Rsqrt => body.push(format!("rsqrt.approx.f32 {dst}, {a};")),
        Unary::Recip if accurate => body.push(format!("div.rn.f32 {dst}, 0f3F800000, {a};")),
        Unary::Recip => body.push(format!("rcp.approx.f32 {dst}, {a};")),
        Unary::Tanh if accurate => {
            // 1 - 2 / (exp(2x) + 1), exact at its ends: exp(2x) overflowing gives 1, underflowing -1.
            body.push(format!("mul.f32 {t0}, {a}, {};", f32_bits(2.0 * LOG2_E)));
            body.push(format!("{exp2} {t0}, {t0};"));
            body.push(format!("add.f32 {t0}, {t0}, 0f3F800000;"));
            body.push(format!("div.rn.f32 {t0}, 0f40000000, {t0};"));
            body.push(format!("sub.f32 {dst}, 0f3F800000, {t0};"));
        }
        Unary::Tanh => body.push(format!("tanh.approx.f32 {dst}, {a};")),
        Unary::Sigmoid => emit_sigmoid(body, a, dst, accurate),
        Unary::Silu => {
            emit_sigmoid(body, a, &t1, accurate);
            body.push(format!("mul.f32 {dst}, {a}, {t1};"));
        }
        Unary::GeluTanh => {
            // x * sigmoid(2u), u = sqrt(2 / pi) * (x + 0.044715 x^3): the tanh form, exactly.
            body.push(format!("mul.f32 {t0}, {a}, {a};"));
            body.push(format!("mul.f32 {t0}, {t0}, {a};"));
            body.push(format!(
                "fma.rn.f32 {t0}, {t0}, {}, {a};",
                f32_bits(GELU_CUBIC)
            ));
            body.push(format!(
                "mul.f32 {t0}, {t0}, {};",
                f32_bits(2.0 * SQRT_2_OVER_PI)
            ));
            emit_sigmoid(body, &t0, &t1, accurate);
            body.push(format!("mul.f32 {dst}, {a}, {t1};"));
        }
        Unary::Erf => emit_erf(body, a, dst, accurate),
        Unary::Floor => body.push(format!("cvt.rmi.f32.f32 {dst}, {a};")),
        Unary::Ceil => body.push(format!("cvt.rpi.f32.f32 {dst}, {a};")),
        Unary::RoundEven => body.push(format!("cvt.rni.f32.f32 {dst}, {a};")),
        Unary::Trunc => body.push(format!("cvt.rzi.f32.f32 {dst}, {a};")),
    }
}

/// `dst`, `1 / (1 + exp(-a))`, zero at or below -88 (no NaN at -inf): the reciprocal approximate by default.
fn emit_sigmoid(body: &mut Vec<String>, a: &str, dst: &str, accurate: bool) {
    let (t0, q0) = (format!("{SCRATCH}0"), format!("{SCRATCH_PREDICATE}0"));
    let exp2 = if accurate {
        "ex2.approx.f32"
    } else {
        "ex2.approx.ftz.f32"
    };
    body.push(format!("setp.le.f32 {q0}, {a}, 0fC2B00000;"));
    body.push(format!("mul.f32 {t0}, {a}, {};", f32_bits(-LOG2_E)));
    body.push(format!("{exp2} {t0}, {t0};"));
    body.push(format!("add.f32 {t0}, {t0}, 0f3F800000;"));
    if accurate {
        body.push(format!("div.rn.f32 {dst}, 0f3F800000, {t0};"));
    } else {
        body.push(format!("rcp.approx.ftz.f32 {dst}, {t0};"));
    }
    body.push(format!("selp.f32 {dst}, 0f00000000, {dst}, {q0};"));
}

/// `dst`, `erf(a)`: `a` clamped to [-4, 4] and `a * P(a^2) / Q(a^2)`, the rational form of Eigen's and XLA's
/// float `erf` (its error a few ulps).
fn emit_erf(body: &mut Vec<String>, a: &str, dst: &str, accurate: bool) {
    const ALPHA: [f32; 7] = [
        -2.726_142_3e-10,
        2.770_681_4e-08,
        -2.101_024_e-06,
        -5.692_506_4e-05,
        -7.349_906_3e-04,
        -2.954_599_8e-03,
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
    body.push(format!("min.NaN.f32 {x}, {a}, 0f40800000;"));
    body.push(format!("max.NaN.f32 {x}, {x}, 0fC0800000;"));
    body.push(format!("mul.f32 {x2}, {x}, {x};"));
    body.push(format!("mov.f32 {p}, {};", f32_bits(ALPHA[0])));
    for alpha in &ALPHA[1..] {
        body.push(format!("fma.rn.f32 {p}, {p}, {x2}, {};", f32_bits(*alpha)));
    }
    body.push(format!("mul.f32 {p}, {p}, {x};"));
    body.push(format!("mov.f32 {q}, {};", f32_bits(BETA[0])));
    for beta in &BETA[1..] {
        body.push(format!("fma.rn.f32 {q}, {q}, {x2}, {};", f32_bits(*beta)));
    }
    if accurate {
        body.push(format!("div.rn.f32 {dst}, {p}, {q};"));
    } else {
        body.push(format!("div.full.f32 {dst}, {p}, {q};"));
    }
}
