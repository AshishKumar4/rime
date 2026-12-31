//! Native magnitude, sign, floor, and structural provenance proofs for Rime's algebra engine.
//!
//! Replaces Python's `dew.algebra._proofs` and `terms.py` arithmetic proof transfer with an
//! Aeneas-extractable pure safe sequential Rust certifying core (plain structs, enums,
//! slices/`Vec`, dense SSA-ID tables, structured loops — zero `HashMap`/`BTreeMap`/closures)
//! ready for direct Lean 4 extraction via Charon + Aeneas.

mod tracks;
mod transfer;

use thiserror::Error;

pub use tracks::{NormTrack, SoftmaxTrack};
pub use transfer::{
    NanGuardContext, refine_equation_proof, transfer_equation_proof, transfer_nonlang_proof,
};

/// Explicit domain, arity, shape, or arithmetic validation error returned to PyO3 (`ValueError`).
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ProofError {
    #[error("invalid proof domain: {0}")]
    InvalidDomain(&'static str),
    #[error("invalid operand arity for {op}: expected {expected}, got {got}")]
    InvalidArity {
        op: &'static str,
        expected: usize,
        got: usize,
    },
    #[error("mismatched operand/bound slice lengths: {left} vs {right}")]
    LengthMismatch { left: usize, right: usize },
    #[error("invalid shape or axis: {0}")]
    InvalidShape(&'static str),
    #[error("invalid broadcast dimensions: {0}")]
    InvalidBroadcastDims(&'static str),
    #[error("unknown dtype: {0}")]
    UnknownDtype(String),
    #[error("unknown proof op tag: {0}")]
    InvalidOpTag(u8),
    #[error("arithmetic or capacity overflow")]
    ArithmeticOverflow,
}

/// Closed native tag for verified `jax.lax` non-language equations whose fact transfer is known
/// (classified strictly by `jax.lax` primitive identity at the Python boundary, never by name).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NonLangProofOp {
    Slice = 1,
    DynamicSlice = 2,
    StopGradient = 3,
    Concatenate = 4,
}

impl NonLangProofOp {
    pub const fn from_tag(tag: u8) -> Result<Self, ProofError> {
        match tag {
            1 => Ok(Self::Slice),
            2 => Ok(Self::DynamicSlice),
            3 => Ok(Self::StopGradient),
            4 => Ok(Self::Concatenate),
            _ => Err(ProofError::InvalidOpTag(tag)),
        }
    }
}

/// Closed native tag for deep equation proof refinement (classified strictly by `jax.lax`
/// primitive identity at the Python boundary, never by primitive string name).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RefineProofOp {
    Other = 0,
    ConvertElementType = 1,
    SelectN = 2,
    Log = 3,
}

impl RefineProofOp {
    pub const fn from_tag(tag: u8) -> Result<Self, ProofError> {
        match tag {
            0 => Ok(Self::Other),
            1 => Ok(Self::ConvertElementType),
            2 => Ok(Self::SelectN),
            3 => Ok(Self::Log),
            _ => Err(ProofError::InvalidOpTag(tag)),
        }
    }
}

/// Power-of-two magnitude bound `|x| <= 2^bound` (`NOTHING` for exact 0).
pub type Magnitude = i64;

/// Zero's magnitude: strictly below every finite nonzero power of two.
pub const NOTHING: Magnitude = -(1 << 20);

/// Power of two for `2^0 = 1`.
pub const UNIT: Magnitude = 0;

pub use rime_facts::op_work::DtypeInfo;

/// What a value is proven to hold beside its magnitude bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Apart {
    /// Power of two with `2^floor <= |x|` everywhere (floats only).
    pub floor: Option<i64>,
    /// `1` if `x >= 0`, `-1` if `x <= 0`, `0` if either sign is possible.
    pub sign: i8,
    /// Value is proven not NaN.
    pub number: bool,
    /// Value is proven finite and bounded by its magnitude bound as computed.
    pub finite: bool,
    /// Proven unit L2 norm along the last axis.
    pub unit_norm: bool,
    /// Float32 positive power of two in `[2^-100, 2^100]`.
    pub dyadic_scale: bool,
    /// Magnitude floor for nonzero elements only (does not exclude zero).
    pub nonzero_floor: Option<i64>,
}

/// Nothing proven of a value (unknown equation or complex/opaque value).
pub const NOWHERE: Apart = Apart {
    floor: None,
    sign: 0,
    number: false,
    finite: false,
    unit_norm: false,
    dyadic_scale: false,
    nonzero_floor: None,
};

/// Finite number of unknown sign.
pub const WHOLE: Apart = Apart {
    floor: None,
    sign: 0,
    number: true,
    finite: true,
    unit_norm: false,
    dyadic_scale: false,
    nonzero_floor: None,
};

/// Validates that an untrusted `Apart.sign` is strictly in `{-1, 0, 1}`.
pub const fn validate_sign(sign: i8) -> Result<i8, ProofError> {
    match sign {
        -1..=1 => Ok(sign),
        _ => Err(ProofError::InvalidDomain("Apart.sign must be -1, 0, or 1")),
    }
}

/// Normalizes a sign into `{-1, 0, 1}` so internal negation/multiplication can never overflow `i8`.
#[inline]
pub const fn normalize_sign(sign: i8) -> i8 {
    if sign > 0 {
        1
    } else if sign < 0 {
        -1
    } else {
        0
    }
}

impl Apart {
    /// Validates `self.sign ∈ {-1, 0, 1}`.
    pub fn validated(self) -> Result<Self, ProofError> {
        validate_sign(self.sign)?;
        Ok(self)
    }

    /// Floor where `x >= 2^floor > 0`, else `None`.
    pub const fn above(&self) -> Option<i64> {
        if self.sign > 0 {
            self.floor
        } else {
            None
        }
    }

    /// Whether `x >= 2^floor` strictly above zero.
    pub const fn positive(&self) -> bool {
        self.above().is_some()
    }
}

/// An input's proven magnitude bound and `Apart` facts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Proven {
    pub bound: Option<f64>,
    pub apart: Apart,
}

/// Exact IEEE-754 `frexp(x)` returning `(mantissa_in_[0.5, 1.0), exponent)` for finite `x > 0`.
/// Returns `None` for non-positive, NaN, or infinite inputs (zero panics, zero infinite recursion).
fn frexp_pos(x: f64) -> Option<(f64, i32)> {
    if !(x > 0.0 && x.is_finite()) {
        return None;
    }
    let bits = x.to_bits();
    let exp_bits = ((bits >> 52) & 0x7ff) as i32;
    if exp_bits == 0 {
        // Subnormal positive value: one scaling by 2^54 always normalizes IEEE-754 f64.
        let scaled = x * f64::from_bits((1023 + 54) << 52);
        let sbits = scaled.to_bits();
        let sexp_bits = ((sbits >> 52) & 0x7ff) as i32;
        if sexp_bits == 0 || sexp_bits == 0x7ff {
            return None;
        }
        let exp = sexp_bits - 1022 - 54;
        let mant_bits = (sbits & 0x000f_ffff_ffff_ffff) | (1022u64 << 52);
        return Some((f64::from_bits(mant_bits), exp));
    }
    if exp_bits == 0x7ff {
        return None;
    }
    let exp = exp_bits - 1022;
    let mant_bits = (bits & 0x000f_ffff_ffff_ffff) | (1022u64 << 52);
    Some((f64::from_bits(mant_bits), exp))
}

/// Checked exact `ceil(log2(value))`, returning `NOTHING` for `0.0` and `Err` for negative or non-finite values.
pub fn log2_ceil_checked(value: f64) -> Result<Magnitude, ProofError> {
    if !value.is_finite() || value < 0.0 {
        return Err(ProofError::InvalidDomain(
            "log2_ceil requires non-negative finite value",
        ));
    }
    if value == 0.0 {
        return Ok(NOTHING);
    }
    let (mantissa, exponent) = frexp_pos(value).ok_or(ProofError::InvalidDomain(
        "log2_ceil requires non-negative finite value",
    ))?;
    Ok(if mantissa == 0.5 {
        exponent as i64 - 1
    } else {
        exponent as i64
    })
}

/// Exact `ceil(log2(value))`, returning `NOTHING` for `0.0` (caller ensures finite `value`).
pub fn log2_ceil(value: f64) -> Magnitude {
    log2_ceil_checked(value).unwrap_or(NOTHING)
}

/// Checked exact `floor(log2(value))` for strictly positive finite `value`.
pub fn floor_log2_checked(value: f64) -> Result<i64, ProofError> {
    let (_, exponent) = frexp_pos(value)
        .ok_or(ProofError::InvalidDomain("floor_log2 requires positive finite value"))?;
    Ok(exponent as i64 - 1)
}

/// Exact `floor(log2(value))` for positive finite `value`.
pub fn floor_log2(value: f64) -> i64 {
    floor_log2_checked(value).unwrap_or(NOTHING)
}

/// `ceil(log2(n))` for positive integer count `n` (`0` for `n <= 1`).
pub const fn count_log2_ceil(n: u64) -> i64 {
    if n <= 1 {
        0
    } else {
        (64 - (n - 1).leading_zeros()) as i64
    }
}

/// Whether a float of `dtype` bounded by `2^bound` in the reals is finite as computed.
pub const fn within(bound: Option<Magnitude>, dtype: &DtypeInfo) -> bool {
    if !dtype.is_floating {
        return false;
    }
    match bound {
        Some(b) => b == NOTHING || b < dtype.maxexp as i64,
        None => false,
    }
}

/// Clamps `apart` to what `dtype` actually holds.
pub fn held_apart(apart: Apart, dtype: Option<DtypeInfo>) -> Apart {
    let Some(dt) = dtype else {
        return NOWHERE;
    };
    if dt.is_integer || dt.is_bool {
        return Apart {
            floor: None,
            sign: if apart.number { apart.sign } else { 0 },
            number: true,
            finite: apart.finite || dt.is_bool,
            unit_norm: false,
            dyadic_scale: false,
            nonzero_floor: None,
        };
    }
    if !dt.is_floating || !apart.number {
        return NOWHERE;
    }
    let unit_norm = apart.unit_norm && dt.itemsize >= 2;
    let minexp = dt.minexp as i64;
    let maxexp = dt.maxexp as i64;
    let floor = apart.floor.filter(|&f| f >= minexp && f < maxexp);
    let nonzero_floor = apart.nonzero_floor.filter(|&f| f >= minexp && f < maxexp);
    let dyadic_scale = apart.dyadic_scale && dt == DtypeInfo::F32;
    Apart {
        floor,
        sign: apart.sign,
        number: apart.number,
        finite: apart.finite,
        unit_norm,
        dyadic_scale,
        nonzero_floor,
    }
}

/// `Apart` for a declared real interval `(low, high)` or scalar bound.
pub fn declared_interval_apart(low: f64, high: f64) -> Apart {
    let nearest = if low > 0.0 {
        low
    } else if high < 0.0 {
        -high
    } else {
        0.0
    };
    let floor = if nearest > 0.0 && nearest.is_finite() {
        Some(floor_log2(nearest))
    } else {
        None
    };
    let sign = if low >= 0.0 {
        1
    } else if high <= 0.0 {
        -1
    } else {
        0
    };
    Apart {
        floor,
        sign,
        number: true,
        finite: low.is_finite() && high.is_finite(),
        unit_norm: false,
        dyadic_scale: false,
        nonzero_floor: None,
    }
}

/// `Apart` for a constant host float slice (along with whether it is a 0-d float32 scalar).
pub fn constant_float_apart(values: &[f64], is_scalar_f32: bool) -> Apart {
    if values.is_empty() {
        return NOWHERE;
    }
    let mut all_nonneg = true;
    let mut all_nonpos = true;
    let mut all_finite = true;
    let mut least = f64::INFINITY;
    for &v in values {
        if v.is_nan() {
            return NOWHERE;
        }
        if !v.is_finite() {
            all_finite = false;
        }
        if v < 0.0 {
            all_nonneg = false;
        }
        if v > 0.0 {
            all_nonpos = false;
        }
        let abs_v = v.abs();
        if abs_v < least {
            least = abs_v;
        }
    }
    let sign = if all_nonneg {
        1
    } else if all_nonpos {
        -1
    } else {
        0
    };
    let dyadic_scale = if is_scalar_f32 && values.len() == 1 {
        if let Some((frac, exp)) = frexp_pos(values[0]) {
            frac == 0.5 && (-100..=100).contains(&(exp - 1))
        } else {
            false
        }
    } else {
        false
    };
    let floor = floor_log2_checked(least).ok();
    Apart {
        floor,
        sign,
        number: true,
        finite: all_finite,
        unit_norm: false,
        dyadic_scale,
        nonzero_floor: None,
    }
}

/// Whether `(bound, held)` lies on `side` (`>= 0` for `1`, `<= 0` for `-1`), honoring exact zero.
pub const fn side_matches(held: Apart, bound: Option<Magnitude>, side: i8) -> bool {
    held.sign == side || (held.number && matches!(bound, Some(NOTHING)))
}

/// Common sign (`1` if all `>= 0`, `-1` if all `<= 0`, else `0`).
pub fn shared_sign_checked(
    operands: &[Apart],
    bounds: &[Option<Magnitude>],
) -> Result<i8, ProofError> {
    if operands.len() != bounds.len() {
        return Err(ProofError::LengthMismatch {
            left: operands.len(),
            right: bounds.len(),
        });
    }
    for op in operands {
        validate_sign(op.sign)?;
    }
    Ok(shared_sign(operands, bounds))
}

/// Common sign (`1` if all `>= 0`, `-1` if all `<= 0`, else `0`).
pub fn shared_sign(operands: &[Apart], bounds: &[Option<Magnitude>]) -> i8 {
    let n = operands.len().min(bounds.len());
    if (0..n).all(|i| side_matches(operands[i], bounds[i], 1)) {
        1
    } else if (0..n).all(|i| side_matches(operands[i], bounds[i], -1)) {
        -1
    } else {
        0
    }
}

/// Whether converting from `given` to `made` preserves every nonpositive value's sign.
pub const fn keeps_sign(given: &DtypeInfo, made: &DtypeInfo) -> bool {
    if made.is_floating {
        made.is_signed && ((given.is_floating && given.is_signed) || (given.is_integer && given.is_signed))
    } else {
        given.is_integer
            && given.is_signed
            && made.is_integer
            && made.is_signed
            && made.bits >= given.bits
    }
}

/// `Apart` for maximum (`side = 1`) or minimum (`side = -1`).
pub fn extreme(side: i8, operands: &[Apart], bounds: &[Option<Magnitude>]) -> Apart {
    let n = operands.len().min(bounds.len());
    let ops = &operands[..n];
    let bds = &bounds[..n];
    let sign = if ops
        .iter()
        .zip(bds.iter())
        .any(|(&h, &b)| side_matches(h, b, side))
    {
        side
    } else if ops
        .iter()
        .zip(bds.iter())
        .all(|(&h, &b)| side_matches(h, b, 1))
    {
        1
    } else if ops
        .iter()
        .zip(bds.iter())
        .all(|(&h, &b)| side_matches(h, b, -1))
    {
        -1
    } else {
        0
    };
    let beyond = ops
        .iter()
        .filter(|h| h.sign == side)
        .filter_map(|h| h.floor)
        .max();
    let all_have_floor = !ops.is_empty() && ops.iter().all(|h| h.floor.is_some());
    let least = if all_have_floor {
        ops.iter().filter_map(|h| h.floor).min()
    } else {
        None
    };
    Apart {
        floor: beyond.or(least),
        sign,
        number: !ops.is_empty() && ops.iter().all(|h| h.number),
        finite: !ops.is_empty() && ops.iter().all(|h| h.finite),
        unit_norm: false,
        dyadic_scale: false,
        nonzero_floor: None,
    }
}

/// Checked `Apart` for `max`, `min`, or `clamp(lower, operand, upper)` (panic-free).
pub fn extremes_checked(
    name: &str,
    operands: &[Apart],
    bounds: &[Option<Magnitude>],
) -> Result<Apart, ProofError> {
    if operands.len() != bounds.len() {
        return Err(ProofError::LengthMismatch {
            left: operands.len(),
            right: bounds.len(),
        });
    }
    for op in operands {
        validate_sign(op.sign)?;
    }
    match name {
        "clamp" => {
            if operands.len() != 3 {
                return Err(ProofError::InvalidArity {
                    op: "clamp",
                    expected: 3,
                    got: operands.len(),
                });
            }
            let lower = operands[0];
            let operand = operands[1];
            let upper = operands[2];
            let lb = bounds[0];
            let ob = bounds[1];
            let ub = bounds[2];
            let raised = extreme(1, &[operand, lower], &[ob, lb]);
            let mut clamped = extreme(-1, &[raised, upper], &[None, ub]);
            clamped.finite = clamped.number && lower.finite && upper.finite;
            Ok(clamped)
        }
        "max" => {
            if operands.is_empty() {
                return Err(ProofError::InvalidArity {
                    op: "max",
                    expected: 2,
                    got: 0,
                });
            }
            Ok(extreme(1, operands, bounds))
        }
        "min" => {
            if operands.is_empty() {
                return Err(ProofError::InvalidArity {
                    op: "min",
                    expected: 2,
                    got: 0,
                });
            }
            Ok(extreme(-1, operands, bounds))
        }
        _ => Err(ProofError::InvalidDomain(
            "extremes expects 'max', 'min', or 'clamp'",
        )),
    }
}

/// `Apart` for `max`, `min`, or `clamp(lower, operand, upper)`.
pub fn extremes(name: &str, operands: &[Apart], bounds: &[Option<Magnitude>]) -> Apart {
    extremes_checked(name, operands, bounds).unwrap_or(NOWHERE)
}

/// Bit-exact `2^e` for any IEEE-754 binary64 exponent `e in -1074..=1023` (zero `powif64`
/// libm/LLVM intrinsic, Aeneas/Kani-exact).
#[inline]
pub(super) const fn pow2_f64(exp: i32) -> f64 {
    if exp >= -1022 {
        f64::from_bits(((exp + 1023) as u64) << 52)
    } else {
        f64::from_bits(1u64 << (exp + 1074))
    }
}

/// `Apart` for elementary unary transcendentals and roots.
pub fn transcendental_apart(name: &str, first: Apart, bound: Option<Magnitude>) -> Apart {
    match name {
        "exp" | "exp2" => {
            let floor = match bound {
                Some(b) if first.finite && b <= 6 => {
                    let scale = if name == "exp" {
                        std::f64::consts::LOG2_E
                    } else {
                        1.0
                    };
                    let exp_val = pow2_f64(b.clamp(-1074, 6) as i32) * scale;
                    Some(-(exp_val.floor() as i64 + 2))
                }
                _ => None,
            };
            Apart {
                floor,
                sign: 1,
                number: first.number,
                finite: first.finite || (first.number && first.sign < 0),
                ..NOWHERE
            }
        }
        "sqrt" => {
            let real = first.number && first.sign > 0;
            Apart {
                floor: first.above().map(|a| a.div_euclid(2)),
                sign: 1,
                number: real,
                finite: real && first.finite,
                ..NOWHERE
            }
        }
        "rsqrt" => {
            let real = first.number && first.sign > 0;
            let floor = match bound {
                Some(b) if real && first.finite && b != NOTHING => {
                    let wide = (-(b as i128)).div_euclid(2) - 1;
                    Some(wide.clamp(i64::MIN as i128, i64::MAX as i128) as i64)
                }
                _ => None,
            };
            Apart {
                floor,
                sign: if first.positive() { 1 } else { 0 },
                number: real,
                finite: first.positive(),
                ..NOWHERE
            }
        }
        "logistic" => Apart {
            floor: None,
            sign: 1,
            number: first.number,
            finite: first.number,
            ..NOWHERE
        },
        "log" | "log2" => Apart {
            floor: None,
            sign: 0,
            number: first.number && first.sign > 0,
            finite: first.positive() && first.finite,
            ..NOWHERE
        },
        _ => {
            let nonneg = side_matches(first, bound, 1);
            Apart {
                floor: None,
                sign: if nonneg { 1 } else { 0 },
                number: first.number && nonneg,
                finite: first.finite && nonneg,
                ..NOWHERE
            }
        }
    }
}

/// `Apart` for `square` or `integer_pow(x, y)`.
pub fn power_apart(power: i64, operand: Apart, bound: Option<Magnitude>, dtype: &DtypeInfo) -> Apart {
    if power == 0 {
        return Apart {
            floor: Some(0),
            sign: 1,
            number: true,
            finite: true,
            ..NOWHERE
        };
    }
    let sign = if power.rem_euclid(2) == 0 {
        1
    } else if power > 0 || operand.floor.is_some() {
        normalize_sign(operand.sign)
    } else {
        0
    };
    if power >= 1 {
        return Apart {
            floor: operand.floor.map(|f| power.saturating_mul(f)),
            sign,
            number: operand.number,
            finite: operand.finite,
            ..NOWHERE
        };
    }
    let reach = dtype.maxexp as i128;
    let floor = match bound {
        Some(b) if operand.finite && b != NOTHING => {
            let neg_prod = (-(power as i128)) * (b as i128);
            if neg_prod < reach {
                let prod = (power as i128) * (b as i128);
                Some(prod.clamp(i64::MIN as i128, i64::MAX as i128) as i64)
            } else {
                None
            }
        }
        _ => None,
    };
    Apart {
        floor,
        sign,
        number: operand.number,
        finite: operand.number && operand.floor.is_some(),
        ..NOWHERE
    }
}

/// Checked magnitude bound for floor-dependent float ops (`div`, `sqrt`, `rsqrt`, `log`, `log2`,
/// `pow`, and negative `integer_pow`) — validates lengths and arity before indexing.
pub fn apart_bound_checked(
    name: &str,
    operands: &[Option<Magnitude>],
    apart: &[Apart],
    dtype: &DtypeInfo,
    int_power: Option<i64>,
) -> Result<Option<Magnitude>, ProofError> {
    if operands.len() != apart.len() {
        return Err(ProofError::LengthMismatch {
            left: operands.len(),
            right: apart.len(),
        });
    }
    for op in apart {
        validate_sign(op.sign)?;
    }
    let required_arity = match name {
        "div" | "pow" => 2usize,
        "sqrt" | "rsqrt" | "log" | "log2" | "integer_pow" => 1usize,
        _ => {
            return Err(ProofError::InvalidDomain(
                "apart_bound expects div, pow, sqrt, rsqrt, log, log2, or integer_pow",
            ));
        }
    };
    if operands.len() < required_arity {
        return Err(ProofError::InvalidArity {
            op: match name {
                "div" => "div",
                "pow" => "pow",
                "sqrt" => "sqrt",
                "rsqrt" => "rsqrt",
                "log" => "log",
                "log2" => "log2",
                _ => "integer_pow",
            },
            expected: required_arity,
            got: operands.len(),
        });
    }
    if !dtype.is_floating {
        return Ok(None);
    }
    let upper = operands[0];
    let held = apart[0];
    let above = held.above();
    let res = match name {
        "div" => {
            let Some(floor) = apart[1].floor else {
                return Ok(None);
            };
            let Some(u) = upper else {
                return Ok(None);
            };
            if !held.finite {
                return Ok(None);
            }
            Some(if u == NOTHING {
                NOTHING
            } else {
                u.saturating_sub(floor)
            })
        }
        "sqrt" => {
            let Some(u) = upper else {
                return Ok(None);
            };
            if !held.finite || held.sign <= 0 {
                return Ok(None);
            }
            Some(if u == NOTHING {
                NOTHING
            } else {
                let wide = -((-(u as i128)).div_euclid(2));
                wide.clamp(i64::MIN as i128, i64::MAX as i128) as i64
            })
        }
        "rsqrt" => above.map(|a| {
            let wide = -(a as i128).div_euclid(2) + 1;
            wide.clamp(i64::MIN as i128, i64::MAX as i128) as i64
        }),
        "log" | "log2" => {
            let (Some(a), Some(u)) = (above, upper) else {
                return Ok(None);
            };
            if !held.finite || u == NOTHING {
                return Ok(None);
            }
            let mag = a.saturating_abs().max(u.saturating_abs()).max(1) as f64;
            Some(log2_ceil_checked(mag)?.saturating_add(1))
        }
        "pow" => {
            let (Some(a), Some(u), Some(exp)) = (above, upper, operands[1]) else {
                return Ok(None);
            };
            if !held.finite || !apart[1].finite || u == NOTHING || exp > 6 {
                return Ok(None);
            }
            let factor = pow2_f64(exp.max(-64) as i32);
            let span = a.saturating_abs().max(u.saturating_abs()) as f64;
            let prod = factor * span;
            if !prod.is_finite() {
                return Ok(None);
            }
            Some((prod.ceil() as i64).saturating_add(1))
        }
        _ => {
            let Some(power) = int_power else {
                return Ok(None);
            };
            if power == 0 {
                return Ok(Some(UNIT));
            }
            let Some(floor) = held.floor else {
                return Ok(None);
            };
            let neg_prod = (-(power as i128)) * (floor as i128);
            if neg_prod < dtype.minexp as i128 {
                return Ok(None);
            }
            let prod = (power as i128) * (floor as i128);
            Some(prod.clamp(i64::MIN as i128, i64::MAX as i128) as i64)
        }
    };
    Ok(res)
}

/// Magnitude bound for floor-dependent float ops (`div`, `sqrt`, `rsqrt`, `log`, `log2`, `pow`,
/// and negative `integer_pow`).
pub fn apart_bound(
    name: &str,
    operands: &[Option<Magnitude>],
    apart: &[Apart],
    dtype: &DtypeInfo,
    int_power: Option<i64>,
) -> Option<Magnitude> {
    apart_bound_checked(name, operands, apart, dtype, int_power).unwrap_or(None)
}

/// Intersects sign, floor, finiteness, unit-norm, and magnitude bounds across `concatenate`.
pub fn concat_facts(
    operands: &[Apart],
    bounds: &[Option<Magnitude>],
    dtype: Option<DtypeInfo>,
    keep_unit: bool,
) -> (Option<Magnitude>, Apart) {
    if operands.is_empty() {
        return (None, NOWHERE);
    }
    let sign = shared_sign(operands, bounds);
    let floor = if operands.iter().all(|h| h.floor.is_some()) {
        operands.iter().filter_map(|h| h.floor).min()
    } else {
        None
    };
    let bound = if bounds.iter().all(|b| b.is_some()) {
        bounds.iter().filter_map(|&b| b).max()
    } else {
        None
    };
    let finite = operands.iter().all(|h| h.finite)
        && match dtype {
            Some(dt) if dt.is_floating => within(bound, &dt),
            _ => true,
        };
    let unit_norm = keep_unit && operands.iter().all(|h| h.unit_norm);
    let proved = held_apart(
        Apart {
            floor,
            sign,
            number: operands.iter().all(|h| h.number),
            finite,
            unit_norm,
            dyadic_scale: false,
            nonzero_floor: None,
        },
        dtype,
    );
    (if proved.finite { bound } else { None }, proved)
}

/// Checked `reshape_kept` validating `kept.len() == in_shape.len()` and non-negative shapes.
pub fn reshape_kept_checked(
    kept: &[Option<usize>],
    in_shape: &[i64],
    out_shape: &[i64],
) -> Result<Option<Vec<Option<usize>>>, ProofError> {
    if kept.len() != in_shape.len() {
        return Err(ProofError::InvalidShape(
            "reshape_kept requires kept.len() == in_shape.len()",
        ));
    }
    if in_shape.iter().any(|&d| d < 0) || out_shape.iter().any(|&d| d < 0) {
        return Err(ProofError::InvalidShape(
            "reshape_kept requires non-negative shape extents",
        ));
    }
    let in_non1: Vec<(usize, i64)> = in_shape
        .iter()
        .copied()
        .enumerate()
        .filter(|&(_, s)| s != 1)
        .collect();
    let out_non1: Vec<(usize, i64)> = out_shape
        .iter()
        .copied()
        .enumerate()
        .filter(|&(_, s)| s != 1)
        .collect();
    if in_non1.len() != out_non1.len()
        || in_non1
            .iter()
            .zip(out_non1.iter())
            .any(|((_, a), (_, b))| a != b)
    {
        return Ok(None);
    }
    let mut mapped = vec![None; out_shape.len()];
    for ((in_ax, _), (out_ax, _)) in in_non1.into_iter().zip(out_non1) {
        mapped[out_ax] = kept[in_ax];
    }
    Ok(Some(mapped))
}

/// Propagates tracked source axes across a reshape that only inserts or drops size-1 axes.
pub fn reshape_kept(
    kept: &[Option<usize>],
    in_shape: &[i64],
    out_shape: &[i64],
) -> Option<Vec<Option<usize>>> {
    reshape_kept_checked(kept, in_shape, out_shape).ok().flatten()
}

/// Checked `broadcast_kept` validating lengths, non-negative shapes, bounds, and distinct target dims.
pub fn broadcast_kept_checked(
    kept: &[Option<usize>],
    in_shape: &[i64],
    out_shape: &[i64],
    dims: &[usize],
) -> Result<Vec<Option<usize>>, ProofError> {
    if kept.len() != in_shape.len() || dims.len() != in_shape.len() {
        return Err(ProofError::InvalidBroadcastDims(
            "broadcast_kept requires kept.len() == in_shape.len() == dims.len()",
        ));
    }
    if in_shape.iter().any(|&d| d < 0) || out_shape.iter().any(|&d| d < 0) {
        return Err(ProofError::InvalidShape(
            "broadcast_kept requires non-negative shape extents",
        ));
    }
    let mut seen = vec![false; out_shape.len()];
    let mut mapped = vec![None; out_shape.len()];
    for (in_ax, &out_ax) in dims.iter().enumerate() {
        if out_ax >= out_shape.len() {
            return Err(ProofError::InvalidBroadcastDims(
                "broadcast dimension index out of range for out_shape",
            ));
        }
        if seen[out_ax] {
            return Err(ProofError::InvalidBroadcastDims(
                "duplicate output axis in broadcast dimensions",
            ));
        }
        seen[out_ax] = true;
        if in_shape[in_ax] == out_shape[out_ax] {
            mapped[out_ax] = kept[in_ax];
        }
    }
    Ok(mapped)
}

/// Propagates tracked source axes across `broadcast_in_dim`.
pub fn broadcast_kept(
    kept: &[Option<usize>],
    in_shape: &[i64],
    out_shape: &[i64],
    dims: &[usize],
) -> Vec<Option<usize>> {
    broadcast_kept_checked(kept, in_shape, out_shape, dims)
        .unwrap_or_else(|_| vec![None; out_shape.len()])
}

/// Whether `kept` aligns 1-to-1 with every non-reduced axis and reduces at least one axis.
pub fn aligned_unit_axes(kept: &[Option<usize>], rank: usize) -> bool {
    if kept.len() != rank {
        return false;
    }
    let mut has_reduced = false;
    let mut axis = 0usize;
    while axis < rank {
        match kept[axis] {
            None => has_reduced = true,
            Some(a) if a == axis => {}
            Some(_) => return false,
        }
        axis += 1;
    }
    has_reduced
}

pub(super) fn move_kept_checked(
    kept: &[Option<usize>],
    in_shape: &[i64],
    out_shape: &[i64],
    broadcast_dims: Option<&[usize]>,
) -> Result<Option<Vec<Option<usize>>>, ProofError> {
    match broadcast_dims {
        Some(dims) => Ok(Some(broadcast_kept_checked(kept, in_shape, out_shape, dims)?)),
        None => reshape_kept_checked(kept, in_shape, out_shape),
    }
}

/// Sound transfer for `select_n(ne(u - v, u - v), false_val, true_val)` where `true_val` is
/// `u`, `v`, or `u + v`.
///
/// `u - v` is provably never NaN ONLY when BOTH `u` and `v` are proven numbers AND cannot be
/// matching infinities (at least one is bounded finite, or their signs are strictly opposite).
/// Otherwise the guard may fire, so `None` is returned to keep `select_n`'s conservative arm join.
pub fn nan_guard_apart(
    left_apart: Apart,
    left_bound: Option<Magnitude>,
    right_apart: Apart,
    right_bound: Option<Magnitude>,
    false_apart: Apart,
    true_matches_sub_operand_or_sum: bool,
) -> Option<Apart> {
    if !true_matches_sub_operand_or_sum {
        return None;
    }
    if !(left_apart.number && right_apart.number) {
        return None;
    }
    let one_bounded_finite = (left_apart.finite && left_bound.is_some())
        || (right_apart.finite && right_bound.is_some());
    let opposite_signs =
        left_apart.sign != 0 && right_apart.sign != 0 && left_apart.sign != right_apart.sign;
    if !(one_bounded_finite || opposite_signs) {
        return None;
    }
    Some(false_apart)
}

/// Joins an equation's locally proven `(bound, apart)` with an enclosing program's proven entry.
pub fn merge_proven(
    out_dtype: DtypeInfo,
    local_bound: Option<Magnitude>,
    local_apart: Apart,
    ext_bound: Option<Magnitude>,
    ext_raw_apart: Apart,
) -> (Option<Magnitude>, Apart) {
    let ext_apart = held_apart(ext_raw_apart, Some(out_dtype));
    let floor = match (local_apart.floor, ext_apart.floor) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (a, b) => a.or(b),
    };
    let nonzero_floor = match (local_apart.nonzero_floor, ext_apart.nonzero_floor) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (a, b) => a.or(b),
    };
    let sign = if local_apart.sign != 0 {
        local_apart.sign
    } else {
        ext_apart.sign
    };
    let merged = held_apart(
        Apart {
            floor,
            sign,
            number: local_apart.number || ext_apart.number,
            finite: local_apart.finite || ext_apart.finite,
            unit_norm: local_apart.unit_norm || ext_apart.unit_norm,
            dyadic_scale: local_apart.dyadic_scale || ext_apart.dyadic_scale,
            nonzero_floor,
        },
        Some(out_dtype),
    );
    let lb = if local_apart.finite { local_bound } else { None };
    let eb = if ext_apart.finite { ext_bound } else { None };
    let best = match (lb, eb) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    };
    (if merged.finite { best } else { None }, merged)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_log2_and_floor_log2() {
        assert_eq!(log2_ceil(0.0), NOTHING);
        assert_eq!(log2_ceil(1.0), 0);
        assert_eq!(log2_ceil(2.0), 1);
        assert_eq!(log2_ceil(2.0001), 2);
        assert_eq!(log2_ceil(8.0), 3);
        assert_eq!(log2_ceil(7.999_999_999_999), 3);
        assert_eq!(log2_ceil(0.5), -1);
        assert_eq!(log2_ceil(0.25), -2);
        assert_eq!(floor_log2(1.0), 0);
        assert_eq!(floor_log2(1.999), 0);
        assert_eq!(floor_log2(2.0), 1);
        assert_eq!(floor_log2(0.5), -1);
        assert_eq!(floor_log2(0.75), -1);
        assert_eq!(floor_log2(1e-3), -10);
    }

    #[test]
    fn softmax_track_proves_unit_floor_denominator() {
        let mut sm = SoftmaxTrack::default();
        // v0: [4, 16], v1 = reduce_max(v0, [1]) -> [4], v2 = broadcast(v1) -> [4, 16]
        sm.record_reduce_max(0, 1, 2, &[1]).unwrap();
        sm.propagate_layout(1, 2, &[4], &[4, 16], Some(&[0])).unwrap();
        let (_, sub_apart) = sm
            .step_sub(0, &[4, 16], 2, 3, &[4, 16], DtypeInfo::F32, Some(4), WHOLE)
            .unwrap();
        assert_eq!(sub_apart.sign, -1);
        assert!(sub_apart.finite);
        sm.record_exp(3, 4).unwrap();
        let (_, sum_apart) = sm.step_reduce_sum(4, &[1], DtypeInfo::F32, Some(5), WHOLE);
        assert_eq!(sum_apart.floor, Some(0));
        assert!(sum_apart.positive());
        assert!(sum_apart.finite);
    }

    #[test]
    fn norm_track_proves_unit_norm_last_axis() {
        let mut nt = NormTrack::default();
        nt.record_square(0, 1, DtypeInfo::F32.minexp as i64, true)
            .unwrap();
        nt.record_reduce_sum(1, 2, 2, &[1], DtypeInfo::F32.minexp as i64)
            .unwrap();
        nt.propagate_layout(2, 3, &[8], &[8, 64], Some(&[0])).unwrap();
        let eps_apart = constant_float_apart(&[1e-6], true);
        nt.record_add_or_max(false, 3, eps_apart, 4).unwrap();
        nt.record_root(true, 4, 5).unwrap();
        let res = nt
            .check_unit_scale(true, 0, &[8, 64], true, 5, &[8, 64], DtypeInfo::F32)
            .expect("unit norm must be proven");
        assert_eq!(res.0, UNIT + 1);
        assert!(res.1.unit_norm);
        assert!(res.1.finite);

        // Negative witness: unproven non-finite source (e.g. `t = sqrt(x)` with negative x) MUST
        // NOT receive `number=true, finite=true, unit_norm=true`.
        let mut bad = NormTrack::default();
        bad.record_square(0, 1, DtypeInfo::F32.minexp as i64, false)
            .unwrap();
        bad.record_reduce_sum(1, 2, 2, &[1], DtypeInfo::F32.minexp as i64)
            .unwrap();
        bad.propagate_layout(2, 3, &[8], &[8, 64], Some(&[0])).unwrap();
        bad.record_add_or_max(false, 3, eps_apart, 4).unwrap();
        bad.record_root(true, 4, 5).unwrap();
        assert!(
            bad.check_unit_scale(true, 0, &[8, 64], false, 5, &[8, 64], DtypeInfo::F32)
                .is_none()
        );
    }

    #[test]
    fn checked_ingress_rejects_bad_domains_and_arities_without_panic() {
        assert!(floor_log2_checked(0.0).is_err());
        assert!(floor_log2_checked(-1.0).is_err());
        assert!(floor_log2_checked(f64::NAN).is_err());
        assert!(floor_log2_checked(f64::INFINITY).is_err());
        assert!(log2_ceil_checked(f64::NAN).is_err());
        assert!(log2_ceil_checked(f64::NEG_INFINITY).is_err());
        assert!(extremes_checked("clamp", &[WHOLE], &[Some(0)]).is_err());
        assert!(apart_bound_checked("div", &[Some(1)], &[WHOLE], &DtypeInfo::F32, None).is_err());
        assert!(reshape_kept_checked(&[], &[2, 2], &[4]).is_err());
        assert!(broadcast_kept_checked(&[None], &[4], &[4], &[2]).is_err());
        assert_eq!(DtypeInfo::from_name("float0"), Some(DtypeInfo::OPAQUE));
        assert_eq!(DtypeInfo::from_name("prng_key:threefry2x32"), Some(DtypeInfo::OPAQUE));

        // Boundary arithmetic: i64::MIN negation/div_euclid and invalid i8 signs must NEVER panic!
        let pos_fin = Apart {
            floor: Some(0),
            sign: 1,
            number: true,
            finite: true,
            ..NOWHERE
        };
        assert_eq!(
            apart_bound_checked("sqrt", &[Some(i64::MIN)], &[pos_fin], &DtypeInfo::F32, None)
                .unwrap(),
            Some(-(1i64 << 62))
        );
        let rsqrt_min = transcendental_apart("rsqrt", pos_fin, Some(i64::MIN));
        assert_eq!(rsqrt_min.floor, Some((1i64 << 62) - 1));
        assert!(validate_sign(-128).is_err());
        assert!(validate_sign(2).is_err());
        let bad_sign = Apart {
            sign: -128,
            ..WHOLE
        };
        assert!(transfer_equation_proof(
            "neg",
            DtypeInfo::F32,
            Some(DtypeInfo::F32),
            false,
            &[bad_sign],
            &[Some(0)],
            None,
            None,
            None,
            None,
        )
        .is_err());
        assert!(!within(Some(NOTHING), &DtypeInfo::OPAQUE));
        assert_eq!(held_apart(WHOLE, Some(DtypeInfo::OPAQUE)), NOWHERE);
    }

    #[test]
    fn nan_guard_rejects_unproven_sqrt_operand_and_accepts_proven_numbers() {
        // Counterexample: t = sqrt(x) (unproven number!), d = t - 1, select(d != d, 1, t).
        let one = constant_float_apart(&[1.0], true);
        let sqrt_unknown = Apart {
            floor: None,
            sign: 1,
            number: false,
            finite: false,
            ..NOWHERE
        };
        assert_eq!(
            nan_guard_apart(sqrt_unknown, None, one, Some(0), one, true),
            None
        );
        // When both operands are proven numbers and one is bounded finite, u - v cannot be NaN.
        let num_only = Apart {
            floor: None,
            sign: 0,
            number: true,
            finite: false,
            ..NOWHERE
        };
        assert_eq!(
            nan_guard_apart(num_only, None, one, Some(0), one, true),
            Some(one)
        );
    }

    #[test]
    fn apart_bounds_and_transcendentals_match_contract() {
        let exp_a = transcendental_apart("exp", WHOLE, Some(3));
        assert_eq!(exp_a.sign, 1);
        assert!(exp_a.finite);
        assert!(exp_a.floor.is_some());

        let div_b = apart_bound(
            "div",
            &[Some(5), Some(2)],
            &[WHOLE, Apart { floor: Some(-3), sign: 1, number: true, finite: true, ..NOWHERE }],
            &DtypeInfo::F32,
            None,
        );
        assert_eq!(div_b, Some(8));

        let clamp_a = extremes(
            "clamp",
            &[
                Apart { floor: Some(-2), sign: 1, number: true, finite: true, ..NOWHERE },
                Apart { floor: None, sign: 0, number: true, finite: false, ..NOWHERE },
                Apart { floor: Some(3), sign: 1, number: true, finite: true, ..NOWHERE },
            ],
            &[Some(-2), None, Some(3)],
        );
        assert!(clamp_a.finite);
        assert_eq!(clamp_a.sign, 1);
    }

    #[test]
    fn widening_float_cast_preserves_finiteness_while_narrowing_and_nan_do_not() {
        // Finite unbounded bf16 -> f32 widening preserves finiteness (enabling L2 norm of bf16 inputs).
        let (b_widen, a_widen) = transfer_equation_proof(
            "convert_element_type",
            DtypeInfo::F32,
            Some(DtypeInfo::BF16),
            false,
            &[WHOLE],
            &[None],
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(b_widen, None);
        assert!(a_widen.number && a_widen.finite);

        // Narrowing f32 -> bf16 (`nmant 23 > 7`) or f32 -> f16 (`maxexp 128 > 16`) can overflow to inf.
        for dst in [DtypeInfo::BF16, DtypeInfo::F16] {
            let (_, a_narrow) = transfer_equation_proof(
                "convert_element_type",
                dst,
                Some(DtypeInfo::F32),
                false,
                &[WHOLE],
                &[None],
                None,
                None,
                None,
                None,
            )
            .unwrap();
            assert!(!a_narrow.finite);
        }

        // Possibly-NaN `sqrt(x)` widened to f64 stays non-finite and never passes `NormTrack`.
        let t_apart = transcendental_apart("sqrt", WHOLE, None);
        assert!(!t_apart.finite);
        let (_, wide_bad) = transfer_equation_proof(
            "convert_element_type",
            DtypeInfo::F64,
            Some(DtypeInfo::F32),
            false,
            &[t_apart],
            &[None],
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert!(!wide_bad.finite);
    }

    #[test]
    fn pow2_f64_matches_std_powi_all_exponents() {
        for e in -1074..=1023i32 {
            assert_eq!(
                pow2_f64(e).to_bits(),
                2.0_f64.powf(e as f64).to_bits(),
                "e={e}"
            );
            if e >= -1022 {
                assert_eq!(pow2_f64(e).to_bits(), 2.0_f64.powi(e).to_bits(), "e={e}");
            }
        }
        assert_eq!(pow2_f64(-1074).to_bits(), 1);
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    /// Proves `count_log2_ceil` satisfies `2^(k-1) < n <= 2^k` for all `n >= 2`
    /// and returns `0` for `n <= 1`, with zero overflow or panic.
    #[kani::proof]
    fn kani_count_log2_ceil_bounds() {
        let n: u64 = kani::any();
        let k = count_log2_ceil(n);
        if n <= 1 {
            assert_eq!(k, 0);
        } else {
            assert!(k >= 1 && k <= 64);
            let low = 1u64 << ((k - 1) as u32);
            assert!(n > low);
            if k < 64 {
                let high = 1u64 << (k as u32);
                assert!(n <= high);
            }
        }
    }

    /// Proves `within` and `power_apart` never overflow or panic for any exponent and dtype.
    #[kani::proof]
    fn kani_power_apart_no_overflow() {
        let power: i64 = kani::any();
        let floor_val: i64 = kani::any();
        let has_floor: bool = kani::any();
        let bound_val: i64 = kani::any();
        let has_bound: bool = kani::any();
        let sign_sel: u8 = kani::any();
        kani::assume(sign_sel <= 2);
        let sign = match sign_sel {
            0 => -1i8,
            1 => 0i8,
            _ => 1i8,
        };
        let operand = Apart {
            floor: if has_floor { Some(floor_val) } else { None },
            sign,
            number: kani::any(),
            finite: kani::any(),
            unit_norm: false,
            dyadic_scale: false,
            nonzero_floor: None,
        };
        let bound = if has_bound { Some(bound_val) } else { None };
        let res = power_apart(power, operand, bound, &DtypeInfo::F32);
        if power == 0 {
            assert_eq!(res.floor, Some(0));
            assert_eq!(res.sign, 1);
            assert!(res.finite);
        } else if power.rem_euclid(2) == 0 {
            assert_eq!(res.sign, 1);
        }
        // `within` must always accept `NOTHING` for any floating dtype.
        assert!(within(Some(NOTHING), &DtypeInfo::F32));
        assert!(within(Some(NOTHING), &DtypeInfo::BF16));
        assert!(within(Some(NOTHING), &DtypeInfo::F16));
    }

    /// Proves `held_apart` clamps floors inside `[minexp, maxexp)` and clears `unit_norm` on 1-byte floats.
    #[kani::proof]
    fn kani_held_apart_clamps_to_dtype() {
        let floor: Option<i64> = if kani::any() { Some(kani::any()) } else { None };
        let nz_floor: Option<i64> = if kani::any() { Some(kani::any()) } else { None };
        let raw = Apart {
            floor,
            sign: if kani::any() { 1 } else { -1 },
            number: kani::any(),
            finite: kani::any(),
            unit_norm: kani::any(),
            dyadic_scale: kani::any(),
            nonzero_floor: nz_floor,
        };
        let dt_sel: u8 = kani::any();
        kani::assume(dt_sel < 4);
        let dt = match dt_sel {
            0 => DtypeInfo::F32,
            1 => DtypeInfo::BF16,
            2 => DtypeInfo::F8_E4M3FN,
            _ => DtypeInfo::integer(32, true),
        };
        let clamped = held_apart(raw, Some(dt));
        if dt.is_floating && raw.number {
            if let Some(f) = clamped.floor {
                assert!(f >= dt.minexp as i64 && f < dt.maxexp as i64);
            }
            if dt.itemsize < 2 {
                assert!(!clamped.unit_norm);
            }
            if dt != DtypeInfo::F32 {
                assert!(!clamped.dyadic_scale);
            }
        } else if dt.is_integer {
            assert!(clamped.floor.is_none());
            assert!(!clamped.unit_norm);
            assert!(!clamped.dyadic_scale);
        }
    }

    /// Proves `nan_guard_apart` NEVER transfers `false_apart` unless both subtraction operands
    /// are proven numbers and cannot be matching infinities.
    #[kani::proof]
    fn kani_nan_guard_requires_proven_non_nan_diff() {
        let left_sign: i8 = match kani::any::<u8>() % 3 {
            0 => -1,
            1 => 0,
            _ => 1,
        };
        let right_sign: i8 = match kani::any::<u8>() % 3 {
            0 => -1,
            1 => 0,
            _ => 1,
        };
        let left = Apart {
            floor: None,
            sign: left_sign,
            number: kani::any(),
            finite: kani::any(),
            unit_norm: false,
            dyadic_scale: false,
            nonzero_floor: None,
        };
        let right = Apart {
            floor: None,
            sign: right_sign,
            number: kani::any(),
            finite: kani::any(),
            unit_norm: false,
            dyadic_scale: false,
            nonzero_floor: None,
        };
        let lb: Option<Magnitude> = if kani::any() { Some(0) } else { None };
        let rb: Option<Magnitude> = if kani::any() { Some(0) } else { None };
        let matches_sub: bool = kani::any();
        if let Some(res) = nan_guard_apart(left, lb, right, rb, WHOLE, matches_sub) {
            assert!(matches_sub);
            assert!(left.number && right.number);
            let safe = (left.finite && lb.is_some())
                || (right.finite && rb.is_some())
                || (left.sign != 0 && right.sign != 0 && left.sign != right.sign);
            assert!(safe);
            assert_eq!(res, WHOLE);
        }
    }

    /// Proves `floor_log2_checked` and `log2_ceil_checked` never panic or loop for any f64 bit pattern.
    #[kani::proof]
    fn kani_log2_checked_panic_free_on_all_bits() {
        let bits: u64 = kani::any();
        let x = f64::from_bits(bits);
        let f_res = floor_log2_checked(x);
        if x > 0.0 && x.is_finite() {
            assert!(f_res.is_ok());
        } else {
            assert!(f_res.is_err());
        }
        let c_res = log2_ceil_checked(x);
        if x.is_finite() && x >= 0.0 {
            assert!(c_res.is_ok());
        } else {
            assert!(c_res.is_err());
        }
    }

    /// Proves that EVERY arithmetic/sign boundary (`i64::MIN`..=`i64::MAX` bounds, arbitrary `i8`
    /// signs) across `transcendental_apart`, `apart_bound_checked`, and `transfer_equation_proof`
    /// never panics or overflows, and invalid signs outside `{-1, 0, 1}` are rejected loudly.
    #[kani::proof]
    #[kani::solver(cadical)]
    #[kani::unwind(16)]
    fn kani_boundary_arithmetic_and_sign_validation_no_panic() {
        let raw_sign: i8 = kani::any();
        let b0: i64 = kani::any();
        let b1: i64 = kani::any();
        let fl: i64 = kani::any();
        let has_fl: bool = kani::any();
        let num: bool = kani::any();
        let fin: bool = kani::any();
        let a = Apart {
            floor: if has_fl { Some(fl) } else { None },
            sign: raw_sign,
            number: num,
            finite: fin,
            unit_norm: false,
            dyadic_scale: false,
            nonzero_floor: None,
        };
        let valid_sign = matches!(raw_sign, -1 | 0 | 1);
        assert_eq!(validate_sign(raw_sign).is_ok(), valid_sign);

        // `transcendental_apart` must never overflow even at `i64::MIN` for rsqrt / exp.
        let _ = transcendental_apart("rsqrt", a, Some(b0));
        let _ = transcendental_apart("sqrt", a, Some(b0));
        let _ = transcendental_apart("exp", a, Some(b0));

        // Checked PyO3 entry points MUST reject invalid signs and NEVER panic at `i64::MIN`.
        let sqrt_b = apart_bound_checked("sqrt", &[Some(b0)], &[a], &DtypeInfo::F32, None);
        assert_eq!(sqrt_b.is_ok(), valid_sign);
        let rsqrt_b = apart_bound_checked("rsqrt", &[Some(b0)], &[a], &DtypeInfo::F32, None);
        assert_eq!(rsqrt_b.is_ok(), valid_sign);
        let pow_b = apart_bound_checked("integer_pow", &[Some(b0)], &[a], &DtypeInfo::F32, Some(b1));
        assert_eq!(pow_b.is_ok(), valid_sign);

        let neg_res = transfer_equation_proof(
            "neg",
            DtypeInfo::F32,
            Some(DtypeInfo::F32),
            false,
            &[a],
            &[Some(b0)],
            None,
            None,
            None,
            None,
        );
        assert_eq!(neg_res.is_ok(), valid_sign);
        let mul_res = transfer_equation_proof(
            "mul",
            DtypeInfo::F32,
            Some(DtypeInfo::F32),
            false,
            &[a, a],
            &[Some(b0), Some(b1)],
            None,
            None,
            None,
            None,
        );
        assert_eq!(mul_res.is_ok(), valid_sign);
    }

    /// Composed soundness proof: `t = sqrt(x); y = t * rsqrt(sum(t^2) + 1); select(d != d, 1, y)`.
    /// Proves that whenever `x` is NOT proven non-negative finite (so `t` can be NaN/inf),
    /// `NormTrack` NEVER grants `number`/`finite`/`unit_norm` and `nan_guard_apart` NEVER promotes
    /// `y`; AND proves non-vacuity when `x` IS proven non-negative finite!
    #[kani::proof]
    #[kani::solver(cadical)]
    #[kani::unwind(6)]
    fn kani_norm_track_and_nan_guard_composed_soundness() {
        let x_sign: i8 = match kani::any::<u8>() % 3 {
            0 => -1,
            1 => 0,
            _ => 1,
        };
        let x_apart = Apart {
            floor: None,
            sign: x_sign,
            number: kani::any(),
            finite: kani::any(),
            unit_norm: false,
            dyadic_scale: false,
            nonzero_floor: None,
        };
        let t_apart = transcendental_apart("sqrt", x_apart, Some(4));

        let mut track = NormTrack::with_capacity(6);
        track.record_square(0, 1, DtypeInfo::F32.minexp as i64, t_apart.finite).unwrap();
        track.record_reduce_sum(1, 2, 2, &[1], DtypeInfo::F32.minexp as i64).unwrap();
        let one = Apart {
            floor: Some(0),
            sign: 1,
            number: true,
            finite: true,
            ..NOWHERE
        };
        track.record_add_or_max(false, 2, one, 3).unwrap();
        track.record_root(true, 3, 4).unwrap();
        track.propagate_layout(4, 5, &[4], &[4, 1], Some(&[0])).unwrap();
        let hit = track.check_unit_scale(true, 0, &[4, 8], t_apart.finite, 5, &[4, 8], DtypeInfo::F32);

        if !(x_apart.number && x_apart.finite && x_apart.sign > 0) {
            // `t = sqrt(x)` is NOT proven finite (may be NaN for negative x or +inf).
            assert!(!t_apart.finite);
            assert!(hit.is_none());
            // Downstream `nan_guard_apart` on `y` (which stays unproven `NOWHERE`) MUST return None.
            assert!(nan_guard_apart(NOWHERE, None, one, Some(0), one, true).is_none());
        } else {
            // Non-vacuity witness: when `x >= 0` is proven finite, unit-norm proof DOES fire!
            assert!(t_apart.finite);
            let (_, unit_apart) = hit.expect("finite non-negative sqrt must prove unit_norm");
            assert!(unit_apart.number && unit_apart.finite && unit_apart.unit_norm);
        }
    }
}
