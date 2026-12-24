//! Element types, and the numbers they hold.

use std::fmt;

/// The type of a tensor's elements.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Element {
    Pred,
    S2,
    S4,
    S8,
    S16,
    S32,
    S64,
    U2,
    U4,
    U8,
    U16,
    U32,
    U64,
    F4E2M1FN,
    F8E3M4,
    F8E4M3,
    F8E4M3FN,
    F8E4M3B11FNUZ,
    F8E4M3FNUZ,
    F8E5M2,
    F8E5M2FNUZ,
    F8E8M0FNU,
    Bf16,
    F16,
    F32,
    F64,
    C64,
    C128,
}

use Element::{
    Bf16, C64, C128, F4E2M1FN, F8E3M4, F8E4M3, F8E4M3B11FNUZ, F8E4M3FN, F8E4M3FNUZ, F8E5M2, F8E5M2FNUZ, F8E8M0FNU,
    F16, F32, F64, Pred, S2, S4, S8, S16, S32, S64, U2, U4, U8, U16, U32, U64,
};

/// Each element type, its MLIR name, and its number in the PJRT C API.
const ELEMENTS: [(Element, &str, i32); 28] = [
    (Pred, "i1", 1),
    (S8, "i8", 2),
    (S16, "i16", 3),
    (S32, "i32", 4),
    (S64, "i64", 5),
    (U8, "ui8", 6),
    (U16, "ui16", 7),
    (U32, "ui32", 8),
    (U64, "ui64", 9),
    (F16, "f16", 10),
    (F32, "f32", 11),
    (F64, "f64", 12),
    (Bf16, "bf16", 13),
    (C64, "complex<f32>", 14),
    (C128, "complex<f64>", 15),
    (F8E5M2, "f8E5M2", 16),
    (F8E4M3FN, "f8E4M3FN", 17),
    (F8E4M3B11FNUZ, "f8E4M3B11FNUZ", 18),
    (F8E5M2FNUZ, "f8E5M2FNUZ", 19),
    (F8E4M3FNUZ, "f8E4M3FNUZ", 20),
    (S4, "i4", 21),
    (U4, "ui4", 22),
    (S2, "i2", 24),
    (U2, "ui2", 25),
    (F8E4M3, "f8E4M3", 26),
    (F8E3M4, "f8E3M4", 27),
    (F8E8M0FNU, "f8E8M0FNU", 28),
    (F4E2M1FN, "f4E2M1FN", 29),
];

/// What the numbers of a type are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Class {
    Pred,
    Signed,
    Unsigned,
    Float,
    Complex,
}

impl Element {
    fn row(self) -> (Self, &'static str, i32) {
        let found = ELEMENTS.into_iter().find(|(element, _, _)| *element == self);
        found.unwrap_or((self, "", 0))
    }

    pub(crate) fn from_name(name: &str) -> Option<Self> {
        ELEMENTS.into_iter().find(|(_, known, _)| *known == name).map(|(element, _, _)| element)
    }

    /// Its MLIR name.
    pub fn name(self) -> &'static str {
        self.row().1
    }

    /// Its number in the PJRT C API.
    pub fn code(self) -> i32 {
        self.row().2
    }

    pub fn from_code(code: i32) -> Option<Self> {
        ELEMENTS.into_iter().find(|(_, _, known)| *known == code).map(|(element, _, _)| element)
    }

    /// Bytes one element takes in memory: a whole one for those that need less.
    pub const fn bytes(self) -> usize {
        match self {
            S16 | U16 | F16 | Bf16 => 2,
            S32 | U32 | F32 => 4,
            S64 | U64 | F64 | C64 => 8,
            C128 => 16,
            _ => 1,
        }
    }

    pub(crate) const fn class(self) -> Class {
        match self {
            Pred => Class::Pred,
            S2 | S4 | S8 | S16 | S32 | S64 => Class::Signed,
            U2 | U4 | U8 | U16 | U32 | U64 => Class::Unsigned,
            C64 | C128 => Class::Complex,
            _ => Class::Float,
        }
    }

    /// Bits that a value of it takes.
    pub(crate) const fn width(self) -> u32 {
        match self {
            Pred => 1,
            S2 | U2 => 2,
            S4 | U4 | F4E2M1FN => 4,
            _ => 8 * self.bytes() as u32,
        }
    }

    pub(crate) const fn is_integer(self) -> bool {
        matches!(self.class(), Class::Signed | Class::Unsigned)
    }

    /// Whether it is an integer with a sign.
    pub const fn is_signed(self) -> bool {
        matches!(self.class(), Class::Signed)
    }

    /// The largest integer of its type.
    pub(crate) const fn most(self) -> Option<i128> {
        match self.class() {
            Class::Signed => Some((1 << (self.width() - 1)) - 1),
            Class::Unsigned => Some((1 << self.width()) - 1),
            _ => None,
        }
    }

    /// The type of a complex number's two parts.
    pub(crate) const fn part(self) -> Self {
        match self {
            C64 => F32,
            C128 => F64,
            other => other,
        }
    }

    /// How a float narrower than 64 bits is made up; `None` for those this crate only moves.
    const fn layout(self) -> Option<Layout> {
        let infinite = match self {
            F32 | Bf16 | F16 | F8E5M2 => true,
            F8E4M3FN => false,
            _ => return None,
        };
        match self.fields() {
            Some((exponent, mantissa)) => Some(Layout { exponent, mantissa, infinite }),
            None => None,
        }
    }

    /// How many bits the exponent and the mantissa of a float have.
    pub(crate) const fn fields(self) -> Option<(u32, u32)> {
        Some(match self {
            F4E2M1FN => (2, 1),
            F8E3M4 => (3, 4),
            F8E4M3 | F8E4M3FN | F8E4M3B11FNUZ | F8E4M3FNUZ => (4, 3),
            F8E5M2 | F8E5M2FNUZ => (5, 2),
            F8E8M0FNU => (8, 0),
            Bf16 => (8, 7),
            F16 => (5, 10),
            F32 => (8, 23),
            F64 => (11, 52),
            _ => return None,
        })
    }

    /// Whether every value of `of` is also one of this type. Floats whose exponents are as wide but that have no
    /// negative zero have another bias, and so other values.
    pub(crate) fn holds(self, of: Self) -> bool {
        let unbiased = |element: Self| matches!(element, F8E4M3FNUZ | F8E5M2FNUZ | F8E4M3B11FNUZ);
        match (self.class(), of.class(), self.fields(), of.fields()) {
            (Class::Float, Class::Float, Some((exponent, mantissa)), Some((its_exponent, its_mantissa))) => {
                mantissa >= its_mantissa
                    && (exponent > its_exponent || exponent == its_exponent && !unbiased(self) && !unbiased(of))
            }
            (Class::Signed, Class::Signed, ..) | (Class::Unsigned, Class::Unsigned, ..) => self.width() >= of.width(),
            (Class::Signed, Class::Unsigned, ..) => self.width() > of.width(),
            _ => self == of,
        }
    }

    /// Whether this crate calculates with the float, and it has infinities.
    pub(crate) const fn has_infinities(self) -> bool {
        matches!(self, F64) || matches!(self.layout(), Some(Layout { infinite: true, .. }))
    }

    /// Whether this crate can calculate with it.
    pub(crate) const fn is_number(self) -> bool {
        !matches!(self.class(), Class::Float) || matches!(self, F64) || self.layout().is_some()
    }
}

impl fmt::Display for Element {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// A float's fields. Without infinities, only all ones is no number.
#[derive(Clone, Copy)]
struct Layout {
    exponent: u32,
    mantissa: u32,
    infinite: bool,
}

impl Layout {
    const fn bias(self) -> i32 {
        (1 << (self.exponent - 1)) - 1
    }

    const fn sign(self) -> u64 {
        1 << (self.exponent + self.mantissa)
    }

    /// `val`, rounded to nearest and to even between two. What is too large becomes infinite, or no number
    /// where there are no infinities.
    fn encode(self, val: f64) -> u64 {
        let sign = if val.is_sign_negative() { self.sign() } else { 0 };
        let ones = self.sign() - 1;
        let infinity = ones >> self.mantissa << self.mantissa;
        let not_a_number = if self.infinite { infinity | 1 << (self.mantissa - 1) } else { ones };
        let too_large = if self.infinite { infinity } else { ones };
        if val.is_nan() {
            return sign | not_a_number;
        }
        if val.is_infinite() {
            return sign | too_large;
        }
        let bits = val.abs().to_bits();
        if bits == 0 {
            return sign;
        }
        // Halving below the smallest exponent drops bits of the significand instead.
        let exponent = (bits >> 52) as i32 - 1023 + self.bias();
        let significand = if bits >> 52 == 0 { bits } else { bits & ((1 << 52) - 1) | 1 << 52 };
        let drop = 52 - self.mantissa as i32 + (1 - exponent).max(0);
        if drop > 54 {
            return sign;
        }
        let kept = significand >> drop;
        let rest = significand & ((1 << drop) - 1);
        let half = 1u64 << (drop - 1);
        let up = rest > half || rest == half && kept & 1 == 1;
        // The significand's leading bit adds one to the exponent below it, and so does a carry out of it.
        let magnitude = ((exponent.max(1) - 1) as u64) * (1 << self.mantissa) + kept + u64::from(up);
        let largest = if self.infinite { infinity - 1 } else { ones - 1 };
        sign | if magnitude > largest { too_large } else { magnitude }
    }

    fn decode(self, bits: u64) -> f64 {
        let magnitude = bits & (self.sign() - 1);
        let (exponent, mantissa) = (magnitude >> self.mantissa, magnitude & ((1 << self.mantissa) - 1));
        let top = exponent == (1 << self.exponent) - 1;
        let val = if top && self.infinite {
            if mantissa == 0 { f64::INFINITY } else { f64::NAN }
        } else if top && mantissa == (1 << self.mantissa) - 1 {
            f64::NAN
        } else {
            // Two to this power is itself a number, if a small one.
            let power = exponent.max(1) as i32 - self.bias() - self.mantissa as i32;
            let scale = f64::from_bits(((power + 1023) as u64) << 52);
            let leading = if exponent == 0 { 0 } else { 1 << self.mantissa };
            (leading | mantissa) as f64 * scale
        };
        if bits & self.sign() != 0 { -val } else { val }
    }
}

/// The value of one element. Integers and truth values are held in 64 bits, sign and all.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Number {
    Int(i64),
    Float(f64),
    Complex(f64, f64),
}

impl Number {
    /// The element that starts at `bytes`.
    pub(crate) fn read(element: Element, bytes: &[u8]) -> Self {
        let mut word = [0; 8];
        let size = element.bytes().min(8);
        word[..size].copy_from_slice(&bytes[..size]);
        let bits = u64::from_le_bytes(word);
        let unused = 64 - element.width().min(64);
        match element.class() {
            Class::Pred => Self::Int((bits != 0).into()),
            Class::Unsigned => Self::Int((bits << unused >> unused) as i64),
            Class::Signed => Self::Int((bits as i64) << unused >> unused),
            Class::Float => Self::Float(match element.layout() {
                Some(layout) => layout.decode(bits),
                None => f64::from_bits(bits),
            }),
            Class::Complex => {
                let part = element.part();
                let one = |bytes| match Self::read(part, bytes) {
                    Self::Float(val) => val,
                    Self::Int(_) | Self::Complex(..) => f64::NAN,
                };
                Self::Complex(one(bytes), one(&bytes[part.bytes()..]))
            }
        }
    }

    /// Stores the value, which wraps or rounds to fit, as the element that starts at `bytes`.
    pub(crate) fn write(self, element: Element, bytes: &mut [u8]) {
        let size = element.bytes();
        let bits = match (element.class(), self) {
            (Class::Complex, val) => {
                let (re, im) = val.complex();
                let part = element.part();
                Self::Float(re).write(part, bytes);
                Self::Float(im).write(part, &mut bytes[part.bytes()..]);
                return;
            }
            (Class::Float, val) => {
                let val = val.float();
                element.layout().map_or(val.to_bits(), |layout| layout.encode(val))
            }
            (Class::Pred, val) => u64::from(val.int() != 0),
            (_, val) => {
                let unused = 64 - element.width();
                (val.int() as u64) << unused >> unused
            }
        };
        bytes[..size].copy_from_slice(&bits.to_le_bytes()[..size]);
    }

    pub(crate) const fn int(self) -> i64 {
        match self {
            Self::Int(val) => val,
            Self::Float(val) | Self::Complex(val, _) => val as i64,
        }
    }

    /// The integer it is as an `element`, however large.
    pub(crate) const fn integer(self, element: Element) -> i128 {
        match element.class() {
            Class::Unsigned => self.int() as u64 as i128,
            _ => self.int() as i128,
        }
    }

    pub(crate) const fn float(self) -> f64 {
        match self {
            Self::Int(val) => val as f64,
            Self::Float(val) | Self::Complex(val, _) => val,
        }
    }

    pub(crate) const fn complex(self) -> (f64, f64) {
        match self {
            Self::Complex(re, im) => (re, im),
            other => (other.float(), 0.0),
        }
    }

    /// The value as `to` holds it, when it was of type `from`: a float turns into an integer by dropping its
    /// fraction, and into the nearest there is where it is too large for one.
    pub(crate) fn convert(self, from: Element, to: Element) -> Self {
        match (from.class(), to.class()) {
            (Class::Complex, Class::Complex) => self,
            (_, Class::Complex) => Self::Complex(self.convert(from, to.part()).float(), 0.0),
            (Class::Float | Class::Complex, Class::Float) => Self::Float(self.float()),
            (_, Class::Float) => {
                let val = self.int();
                let val = if from.class() == Class::Unsigned { i128::from(val as u64) } else { i128::from(val) };
                let near = val as f64;
                Self::Float(if to == F64 { near } else { standing_in(near, (val - near as i128) as f64) })
            }
            (Class::Float | Class::Complex, Class::Pred) => Self::Int((self.float() != 0.0).into()),
            (_, Class::Pred) => Self::Int((self.int() != 0).into()),
            (Class::Float | Class::Complex, Class::Signed) => {
                let most = i64::MAX >> (64 - to.width());
                Self::Int((self.float() as i64).clamp(-most - 1, most))
            }
            (Class::Float | Class::Complex, Class::Unsigned) => {
                let most = u64::MAX >> (64 - to.width());
                Self::Int((self.float() as u64).min(most) as i64)
            }
            (_, Class::Signed | Class::Unsigned) => Self::Int(self.int()),
        }
    }
}

/// A stand-in for a value of which `near` is the nearest in 64 bits, and `rest` what is missing from it: it rounds to
/// any narrower type as the value itself does, because its last bit is set where something is missing.
fn standing_in(near: f64, rest: f64) -> f64 {
    let bits = near.to_bits();
    if rest == 0.0 || !near.is_finite() || bits & 1 == 1 {
        return near;
    }
    f64::from_bits(if (rest > 0.0) == (near > 0.0) { bits + 1 } else { bits - 1 })
}

/// `a * b + c`, all of float type `element`, to be rounded to it once.
pub(crate) fn fused(element: Element, [a, b, c]: [Number; 3]) -> Number {
    let (a, b, c) = (a.float(), b.float(), c.float());
    if element == F64 {
        return Number::Float(a.mul_add(b, c));
    }
    // The product of two narrower numbers fits, and what the sum rounds away is itself a number.
    let product = a * b;
    let sum = product + c;
    let back = sum - product;
    let rest = (product - (sum - back)) + (c - back);
    Number::Float(standing_in(sum, rest))
}

/// The bits of the float type `name` nearest to `decimal`; `None` where that is no number, or no type this crate
/// can round to.
pub(crate) fn from_decimal(decimal: &str, name: &str) -> Option<u64> {
    let element = Element::from_name(name)?;
    match element {
        F64 => decimal.parse::<f64>().ok().map(f64::to_bits),
        // Not by way of 64 bits, which would round twice.
        F32 => decimal.parse::<f32>().ok().map(|val| val.to_bits().into()),
        _ => Some(element.layout()?.encode(decimal.parse().ok()?)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_narrow_float_comes_back() {
        for element in [Bf16, F16, F8E5M2, F8E4M3FN] {
            let size = element.bytes();
            for bits in 0..1u32 << (8 * size) {
                let bytes = bits.to_le_bytes();
                let val = Number::read(element, &bytes[..size]);
                let mut back = [0; 4];
                val.write(element, &mut back[..size]);
                if val.float().is_nan() {
                    assert!(Number::read(element, &back[..size]).float().is_nan(), "{element} {bits:#x}");
                } else {
                    assert_eq!(back, bytes, "{element} {bits:#x} is {val:?}");
                }
            }
        }
    }

    /// `f32` is a type the machine rounds to, so its answers can be checked; the others are rounded the same way.
    #[test]
    fn rounding_agrees_with_the_machine() {
        let Some(layout) = F32.layout() else {
            panic!("f32 has a layout");
        };
        let mut seed = 1u64;
        for _ in 0..1_000_000 {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            // Exponents near those `f32` has, and significands that are often a tie.
            let exponent = 1023 - 160 + (seed >> 40) % 320;
            let significand = seed & ((1 << 52) - 1) & (u64::MAX << (seed >> 58));
            let val = f64::from_bits(seed >> 63 << 63 | exponent << 52 | significand);
            assert_eq!(layout.encode(val), u64::from((val as f32).to_bits()), "{val:e}");
            assert_eq!(layout.decode(layout.encode(val)), f64::from(val as f32));
        }
    }

    /// Sums that just miss a tie, and integers that need more than 64-bit floats have, are where rounding twice shows.
    #[test]
    fn nothing_is_rounded_twice() {
        let mut seed = 3u64;
        let mut random = || {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            seed >> 16
        };
        for _ in 0..1_000_000 {
            let mut float = |spread: u64| {
                let exponent = 127 - spread as u32 / 2 + (random() % spread) as u32;
                f32::from_bits((random() as u32 & 1) << 31 | exponent << 23 | random() as u32 & 0x7f_ffff & (u32::MAX << (random() % 24)))
            };
            let (a, b, c) = (float(40), float(40), float(160));
            let mut bytes = [0; 4];
            fused(F32, [a, b, c].map(|val| Number::Float(val.into()))).write(F32, &mut bytes);
            assert_eq!(f32::from_le_bytes(bytes), a.mul_add(b, c), "{a:e} * {b:e} + {c:e}");

            let val = (random() << 16 | random() & 0xffff) as i64 & (i64::MIN | i64::MAX << (random() % 60));
            Number::Int(val).convert(S64, F32).write(F32, &mut bytes);
            assert_eq!(f32::from_le_bytes(bytes), val as f32, "{val}");
            Number::Int(val).convert(U64, F32).write(F32, &mut bytes);
            assert_eq!(f32::from_le_bytes(bytes), val as u64 as f32, "{val}");
        }
    }

    #[test]
    fn conversions_saturate_and_wrap() {
        let convert = |val: Number, from, to: Element| {
            let mut bytes = [0; 8];
            val.convert(from, to).write(to, &mut bytes);
            Number::read(to, &bytes)
        };
        assert_eq!(convert(Number::Float(300.7), F32, S8), Number::Int(127));
        assert_eq!(convert(Number::Float(-3.9), F32, S32), Number::Int(-3));
        assert_eq!(convert(Number::Float(f64::NAN), F32, S32), Number::Int(0));
        assert_eq!(convert(Number::Float(-1.0), F32, U32), Number::Int(0));
        assert_eq!(convert(Number::Int(-1), U64, F32), Number::Float(18_446_744_073_709_551_616.0));
        assert_eq!(convert(Number::Int(257), S32, U8), Number::Int(1));
        // Just above halfway between two floats of 32 bits, which one of 64 bits does not hold.
        let mut bytes = [0; 8];
        Number::Int((1 << 60) + (1 << 36) + 1).convert(U64, C64).write(C64, &mut bytes);
        let above = f32::from_bits(((1u64 << 60) as f32).to_bits() + 1);
        assert_eq!(Number::read(C64, &bytes), Number::Complex(above.into(), 0.0));
        assert_eq!(Number::Int(-1).convert(U64, C128), Number::Complex(18_446_744_073_709_551_616.0, 0.0));
        assert_eq!(convert(Number::Int(7), S32, S4), Number::Int(7));
        assert_eq!(convert(Number::Int(8), S32, S4), Number::Int(-8));
        assert_eq!(convert(Number::Float(0.5), F32, Pred), Number::Int(1));
    }
}
