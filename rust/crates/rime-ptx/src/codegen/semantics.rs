//! What instructions make of their operands: a small function for each, which the audit runs, and of which `rust/lean`
//! proves that it is what nvgpu-lean's semantics of PTX says.
//!
//! All go from integers to integers, so that nothing here depends on the machine that runs it. A float is its bits. What
//! the architecture leaves open, as which NaN there is where there is no number, is as nvgpu-lean found it on devices.

// --- floats -------------------------------------------------------------------------------------

/// What the largest exponent of a type of floats is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Top {
    /// Infinity, and what is no number.
    Ieee,
    /// Numbers, but for the last of them, which is none.
    OneNan,
    Numbers,
}

/// A type of floats: a sign, then so many bits of the exponent, then so many of the fraction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Format {
    pub exponent: u32,
    pub fraction: u32,
    pub top: Top,
}

pub const F64: Format = Format { exponent: 11, fraction: 52, top: Top::Ieee };
pub const F32: Format = Format { exponent: 8, fraction: 23, top: Top::Ieee };
pub const F16: Format = Format { exponent: 5, fraction: 10, top: Top::Ieee };
pub const BF16: Format = Format { exponent: 8, fraction: 7, top: Top::Ieee };
pub const E4M3: Format = Format { exponent: 4, fraction: 3, top: Top::OneNan };
pub const E5M2: Format = Format { exponent: 5, fraction: 2, top: Top::Ieee };
pub const E2M1: Format = Format { exponent: 2, fraction: 1, top: Top::Numbers };

/// Which of the two numbers next to it an exact one becomes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rounding {
    /// The nearer, and of two that are as near, the one that ends in zero.
    Nearest,
    Zero,
    Down,
    Up,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Number,
    Infinity,
    Nan,
}

/// What a float is: for a number, `digits * 2^exponent`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Value {
    pub kind: Kind,
    pub negative: bool,
    pub digits: u64,
    pub exponent: i32,
}

/// A number before it is rounded: `digits * 2^exponent`, with not more than 127 digits, and where there is `more`,
/// something beyond the last of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Exact {
    pub negative: bool,
    pub digits: u128,
    pub exponent: i32,
    pub more: bool,
}

impl Format {
    pub const fn width(self) -> u32 {
        1 + self.exponent + self.fraction
    }

    /// The largest exponent, as it is written.
    const fn most(self) -> u64 {
        (1 << self.exponent) - 1
    }

    const fn bias(self) -> i32 {
        (1 << (self.exponent - 1)) - 1
    }

    /// The exponent of the last digit of the smallest numbers.
    const fn least(self) -> i32 {
        1 - self.bias() - self.fraction as i32
    }

    pub const fn pack(self, negative: bool, exponent: u64, fraction: u64) -> u64 {
        let sign = if negative { 1 << (self.width() - 1) } else { 0 };
        sign + exponent * (1 << self.fraction) + fraction
    }

    pub const fn zero(self, negative: bool) -> u64 {
        self.pack(negative, 0, 0)
    }

    pub const fn infinity(self, negative: bool) -> u64 {
        self.pack(negative, self.most(), 0)
    }

    /// What NVIDIA writes for no number: every bit but the sign. Of a type that has none, that is the largest number.
    pub const fn nan(self) -> u64 {
        self.pack(false, self.most(), (1 << self.fraction) - 1)
    }

    /// The exponent and the fraction of the largest number.
    const fn last(self) -> (u64, u64) {
        let all = (1 << self.fraction) - 1;
        match self.top {
            Top::Ieee => (self.most() - 1, all),
            Top::OneNan => (self.most(), all - 1),
            Top::Numbers => (self.most(), all),
        }
    }

    pub const fn largest(self, negative: bool) -> u64 {
        let (exponent, fraction) = self.last();
        self.pack(negative, exponent, fraction)
    }

    const fn is_negative(self, bits: u64) -> bool {
        (bits / (1 << (self.width() - 1))) % 2 == 1
    }

    /// `bits` without the sign.
    const fn magnitude(self, bits: u64) -> u64 {
        bits % (1 << (self.width() - 1))
    }

    pub const fn decode(self, bits: u64) -> Value {
        let negative = self.is_negative(bits);
        let exponent = self.magnitude(bits) / (1 << self.fraction);
        let fraction = bits % (1 << self.fraction);
        let is_top = exponent == self.most();
        let kind = match self.top {
            Top::Ieee if is_top && fraction == 0 => Kind::Infinity,
            Top::Ieee if is_top => Kind::Nan,
            Top::OneNan if is_top && fraction == (1 << self.fraction) - 1 => Kind::Nan,
            _ => Kind::Number,
        };
        if exponent == 0 {
            return Value { kind, negative, digits: fraction, exponent: self.least() };
        }
        Value { kind, negative, digits: (1 << self.fraction) + fraction, exponent: self.least() + exponent as i32 - 1 }
    }

    pub const fn is_nan(self, bits: u64) -> bool {
        matches!(self.decode(bits).kind, Kind::Nan)
    }

    /// What an operation gives that has `bits`, which is no number, for the first of its operands that is none: 64-bit
    /// floats keep what is written in it.
    const fn nan_of(self, bits: u64) -> u64 {
        if self.width() == 64 { bits | 1 << 51 } else { self.nan() }
    }

    /// What an operation gives that has no result although its operands are numbers, or infinite.
    const fn invalid(self) -> u64 {
        if self.width() == 64 { 0xfff8_0000_0000_0000 } else { self.nan() }
    }

    /// What is beyond the largest number, once it is rounded.
    const fn beyond(self, rounding: Rounding, saturates: bool, negative: bool) -> u64 {
        let away = match rounding {
            Rounding::Nearest => true,
            Rounding::Zero => false,
            Rounding::Down => negative,
            Rounding::Up => !negative,
        };
        match self.top {
            Top::Ieee if away && !saturates => self.infinity(negative),
            Top::OneNan if away && !saturates => self.pack(negative, self.most(), (1 << self.fraction) - 1),
            _ => self.largest(negative),
        }
    }

    /// `exact` as a float: the one place where anything is rounded. What is beyond the largest number is that where it
    /// `saturates`.
    pub const fn round(self, rounding: Rounding, saturates: bool, exact: Exact) -> u64 {
        let Exact { negative, digits, exponent, more } = exact;
        if digits == 0 {
            return self.zero(negative);
        }
        // The exponent of the last digit that there is room for.
        let first = length(digits) as i32 - 1;
        let wanted = exponent + first - self.fraction as i32;
        let mut last = if wanted < self.least() { self.least() } else { wanted };
        let mut kept = if last <= exponent {
            (digits << (exponent - last)) as u64
        } else {
            kept(rounding, negative, digits, (last - exponent) as u32, more)
        };
        if kept == 2 << self.fraction {
            kept = 1 << self.fraction;
            last += 1;
        }
        let has_first = kept >= 1 << self.fraction;
        let own = if has_first { (last - self.least()) as u64 + 1 } else { 0 };
        let fraction = kept % (1 << self.fraction);
        let (most, end) = self.last();
        if own > most || own == most && fraction > end {
            return self.beyond(rounding, saturates, negative);
        }
        self.pack(negative, own, fraction)
    }
}

/// `digits` without the last `cut`, which is not zero, rounded by what these are and by whether there is `more`.
const fn kept(rounding: Rounding, negative: bool, digits: u128, cut: u32, more: bool) -> u64 {
    // There are 127 digits at most, so half of what so many stand for is more than they are.
    let (whole, rest, half) = if cut > 127 {
        (0, digits, u128::MAX)
    } else {
        ((digits / (1 << cut)) as u64, digits % (1 << cut), 1 << (cut - 1))
    };
    let is_between = rest != 0 || more;
    let up = match rounding {
        Rounding::Nearest => rest > half || rest == half && (more || whole % 2 == 1),
        Rounding::Zero => false,
        Rounding::Down => negative && is_between,
        Rounding::Up => !negative && is_between,
    };
    whole + up as u64
}

/// How many binary digits a number has: none if it is zero.
const fn length(val: u128) -> u32 {
    let (mut left, mut found, mut by) = (val, 0, 64);
    // What is left has at most twice as many as `by`.
    while by > 0 {
        if left >= 1 << by {
            left /= 1 << by;
            found += by;
        }
        by /= 2;
    }
    found + left as u32
}

/// The largest number whose square is not more than `val`.
const fn root(val: u128) -> u128 {
    let (mut root, mut place) = (0, 1 << 63);
    // Its square is not more than `val`, and that of it and two of `place` is.
    while place > 0 {
        if (root + place) * (root + place) <= val {
            root += place;
        }
        place /= 2;
    }
    root
}

const fn exact(value: Value) -> Exact {
    Exact { negative: value.negative, digits: value.digits as u128, exponent: value.exponent, more: false }
}

/// The same number, which is not zero, of 126 digits.
const fn filled(a: Exact) -> Exact {
    let by = 126 - length(a.digits);
    Exact { digits: a.digits << by, exponent: a.exponent - by as i32, ..a }
}

/// The sum of two numbers that have no `more`, of not more than 106 digits. What is lost of the smaller one is only so
/// where the larger is far larger, and so is the sum.
const fn sum(rounding: Rounding, a: Exact, b: Exact) -> Exact {
    if a.digits == 0 && b.digits == 0 {
        let negative = if a.negative == b.negative { a.negative } else { matches!(rounding, Rounding::Down) };
        return Exact { negative, ..a };
    }
    if a.digits == 0 {
        return b;
    }
    if b.digits == 0 {
        return a;
    }
    let (a, b) = (filled(a), filled(b));
    let is_first = a.exponent > b.exponent || a.exponent == b.exponent && a.digits >= b.digits;
    let (large, small) = if is_first { (a, b) } else { (b, a) };
    let by = (large.exponent - small.exponent) as u32;
    let (part, more) = if by > 125 { (0, true) } else { (small.digits / (1 << by), small.digits % (1 << by) != 0) };
    if large.negative == small.negative {
        return Exact { digits: large.digits + part, more, ..large };
    }
    let digits = large.digits - part - more as u128;
    let negative = if digits == 0 { matches!(rounding, Rounding::Down) } else { large.negative };
    Exact { negative, digits, more, ..large }
}

const fn product(a: Value, b: Value) -> Exact {
    Exact {
        negative: a.negative != b.negative,
        digits: a.digits as u128 * b.digits as u128,
        exponent: a.exponent + b.exponent,
        more: false,
    }
}

/// `bits` with the other sign.
const fn turned(of: Format, bits: u64) -> u64 {
    of.pack(!of.is_negative(bits), 0, of.magnitude(bits))
}

pub const fn add(of: Format, rounding: Rounding, a: u64, b: u64) -> u64 {
    let (x, y) = (of.decode(a), of.decode(b));
    match (x.kind, y.kind) {
        (Kind::Nan, _) => of.nan_of(a),
        (_, Kind::Nan) => of.nan_of(b),
        (Kind::Infinity, Kind::Infinity) if x.negative != y.negative => of.invalid(),
        (Kind::Infinity, _) => of.infinity(x.negative),
        (_, Kind::Infinity) => of.infinity(y.negative),
        (Kind::Number, Kind::Number) => of.round(rounding, false, sum(rounding, exact(x), exact(y))),
    }
}

pub const fn sub(of: Format, rounding: Rounding, a: u64, b: u64) -> u64 {
    add(of, rounding, a, if of.is_nan(b) { b } else { turned(of, b) })
}

pub const fn mul(of: Format, rounding: Rounding, a: u64, b: u64) -> u64 {
    let (x, y) = (of.decode(a), of.decode(b));
    let negative = x.negative != y.negative;
    match (x.kind, y.kind) {
        (Kind::Nan, _) => of.nan_of(a),
        (_, Kind::Nan) => of.nan_of(b),
        (Kind::Infinity, Kind::Number) if y.digits == 0 => of.invalid(),
        (Kind::Number, Kind::Infinity) if x.digits == 0 => of.invalid(),
        (Kind::Infinity, _) | (_, Kind::Infinity) => of.infinity(negative),
        (Kind::Number, Kind::Number) => of.round(rounding, false, product(x, y)),
    }
}

/// `a * b + c`, rounded once.
pub const fn fma(of: Format, rounding: Rounding, a: u64, b: u64, c: u64) -> u64 {
    let (x, y, z) = (of.decode(a), of.decode(b), of.decode(c));
    let negative = x.negative != y.negative;
    match (x.kind, y.kind, z.kind) {
        (Kind::Nan, _, _) => of.nan_of(a),
        (_, Kind::Nan, _) => of.nan_of(b),
        (_, _, Kind::Nan) => of.nan_of(c),
        (Kind::Infinity, Kind::Number, _) if y.digits == 0 => of.invalid(),
        (Kind::Number, Kind::Infinity, _) if x.digits == 0 => of.invalid(),
        (Kind::Infinity, _, Kind::Infinity) | (_, Kind::Infinity, Kind::Infinity) if negative != z.negative => of.invalid(),
        (Kind::Infinity, _, _) | (_, Kind::Infinity, _) => of.infinity(negative),
        (Kind::Number, Kind::Number, Kind::Infinity) => of.infinity(z.negative),
        (Kind::Number, Kind::Number, Kind::Number) => of.round(rounding, false, sum(rounding, product(x, y), exact(z))),
    }
}

pub const fn div(of: Format, rounding: Rounding, a: u64, b: u64) -> u64 {
    let (x, y) = (of.decode(a), of.decode(b));
    let negative = x.negative != y.negative;
    match (x.kind, y.kind) {
        (Kind::Nan, _) => of.nan_of(a),
        (_, Kind::Nan) => of.nan_of(b),
        (Kind::Infinity, Kind::Infinity) => of.invalid(),
        (Kind::Infinity, Kind::Number) => of.infinity(negative),
        (Kind::Number, Kind::Infinity) => of.zero(negative),
        (Kind::Number, Kind::Number) if y.digits == 0 && x.digits == 0 => of.invalid(),
        (Kind::Number, Kind::Number) if y.digits == 0 => of.infinity(negative),
        (Kind::Number, Kind::Number) if x.digits == 0 => of.zero(negative),
        (Kind::Number, Kind::Number) => {
            // So many digits that the quotient has two more than are kept.
            let by = of.fraction + 4 + length(y.digits as u128) - length(x.digits as u128);
            let (all, over) = ((x.digits as u128) << by, y.digits as u128);
            let exponent = x.exponent - y.exponent - by as i32;
            of.round(rounding, false, Exact { negative, digits: all / over, exponent, more: all % over != 0 })
        }
    }
}

pub const fn sqrt(of: Format, rounding: Rounding, a: u64) -> u64 {
    let x = of.decode(a);
    match x.kind {
        Kind::Nan => of.nan_of(a),
        Kind::Infinity if x.negative => of.invalid(),
        Kind::Infinity => of.infinity(false),
        Kind::Number if x.digits == 0 => of.zero(x.negative),
        Kind::Number if x.negative => of.invalid(),
        Kind::Number => {
            // Two digits more than are kept, of an even power.
            let least = 2 * (of.fraction + 3) + 1 - length(x.digits as u128);
            let by = least + (x.exponent - least as i32).rem_euclid(2) as u32;
            let all = (x.digits as u128) << by;
            let digits = root(all);
            let exponent = (x.exponent - by as i32) / 2;
            of.round(rounding, false, Exact { negative: false, digits, exponent, more: digits * digits != all })
        }
    }
}

/// A number by which floats are in order. Zeros are one number, unless they are `apart`.
const fn place(of: Format, bits: u64, apart: bool) -> i64 {
    let size = of.magnitude(bits) as i64;
    if of.is_negative(bits) { -size - apart as i64 } else { size }
}

/// The larger or the smaller. Of a number and none it is the number, unless what is none `spreads`.
pub const fn min_max(of: Format, larger: bool, spreads: bool, a: u64, b: u64) -> u64 {
    let (no_a, no_b) = (of.is_nan(a), of.is_nan(b));
    if spreads && (no_a || no_b) {
        return of.nan();
    }
    if no_a && no_b {
        return of.nan_of(a);
    }
    if no_a {
        return b;
    }
    if no_b || (place(of, a, true) < place(of, b, true)) != larger { a } else { b }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Comparison {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl Comparison {
    /// What holds of `b` and `a` where this does of `a` and `b`.
    pub const fn flip(self) -> Self {
        match self {
            Self::Lt => Self::Gt,
            Self::Le => Self::Ge,
            Self::Gt => Self::Lt,
            Self::Ge => Self::Le,
            Self::Eq | Self::Ne => self,
        }
    }

    /// What holds where this does not.
    pub const fn negate(self) -> Self {
        match self {
            Self::Lt => Self::Ge,
            Self::Le => Self::Gt,
            Self::Gt => Self::Le,
            Self::Ge => Self::Lt,
            Self::Eq => Self::Ne,
            Self::Ne => Self::Eq,
        }
    }
}

pub const fn holds(by: Comparison, a: i128, b: i128) -> bool {
    match by {
        Comparison::Eq => a == b,
        Comparison::Ne => a != b,
        Comparison::Lt => a < b,
        Comparison::Le => a <= b,
        Comparison::Gt => a > b,
        Comparison::Ge => a >= b,
    }
}

/// Whether two floats compare so. Where one is no number, that is `otherwise`.
pub const fn compare(of: Format, by: Comparison, otherwise: bool, a: u64, b: u64) -> bool {
    if of.is_nan(a) || of.is_nan(b) {
        return otherwise;
    }
    holds(by, place(of, a, false) as i128, place(of, b, false) as i128)
}

pub const fn abs(of: Format, a: u64) -> u64 {
    if of.is_nan(a) { if of.width() == 64 { a } else { of.nan() } } else { of.magnitude(a) }
}

pub const fn neg(of: Format, a: u64) -> u64 {
    if of.is_nan(a) && of.width() != 64 { of.nan() } else { turned(of, a) }
}

/// A float of one type as one of another. Between those of 32 and of 64 bits, what is no number keeps what is written in
/// it. Of any other type it is the one that NVIDIA writes.
pub const fn convert(from: Format, to: Format, rounding: Rounding, saturates: bool, a: u64) -> u64 {
    let x = from.decode(a);
    match x.kind {
        Kind::Number => to.round(rounding, saturates, exact(x)),
        Kind::Infinity => to.beyond(Rounding::Nearest, saturates, x.negative),
        Kind::Nan if from.width() == 32 && to.width() == 64 => {
            to.pack(x.negative, to.most(), (a % (1 << 23) * (1 << 29)) | (1 << 51))
        }
        Kind::Nan if from.width() == 64 && to.width() == 32 => {
            to.pack(x.negative, to.most(), (a % (1 << 52) / (1 << 29)) | (1 << 22))
        }
        Kind::Nan => to.nan(),
    }
}

/// `a`, or the zero of its sign if it is a number too small to be normal.
pub const fn flushed(of: Format, a: u64) -> u64 {
    if of.magnitude(a) < 1 << of.fraction { of.zero(of.is_negative(a)) } else { a }
}

/// A whole number that is next to `a`, as a float of the same type.
pub const fn whole(of: Format, rounding: Rounding, a: u64) -> u64 {
    let x = of.decode(a);
    match x.kind {
        Kind::Nan => of.nan_of(a),
        Kind::Number if x.exponent < 0 => {
            let digits = kept(rounding, x.negative, x.digits as u128, -x.exponent as u32, false) as u128;
            of.round(Rounding::Zero, false, Exact { negative: x.negative, digits, exponent: 0, more: false })
        }
        Kind::Infinity | Kind::Number => a,
    }
}

/// The integer of `width` bits next to `a`, or the last there is where `a` is beyond.
pub const fn float_to_int(from: Format, rounding: Rounding, signed: bool, width: u32, a: u64) -> u64 {
    let x = from.decode(a);
    let most = if signed { (1 << (width - 1)) - 1 } else { (1u128 << width) - 1 };
    let least = if signed { 1u128 << (width - 1) } else { 0 };
    let end = if x.negative { least } else { most };
    let size = match x.kind {
        Kind::Nan => return if from.width() == 64 || width == 64 { 1 << (width - 1) } else { 0 },
        Kind::Infinity => end,
        // More digits than any integer here has.
        Kind::Number if x.exponent > 64 && x.digits != 0 => end,
        Kind::Number if x.exponent >= 0 => (x.digits as u128) << x.exponent,
        Kind::Number => kept(rounding, x.negative, x.digits as u128, -x.exponent as u32, false) as u128,
    };
    let size = if size > end { end } else { size };
    let val = if x.negative { (1u128 << width) - size } else { size };
    (val % (1 << width)) as u64
}

pub const fn int_to_float(to: Format, rounding: Rounding, signed: bool, width: u32, a: u64) -> u64 {
    let val = number(signed, width, a);
    to.round(rounding, false, Exact { negative: val < 0, digits: val.unsigned_abs(), exponent: 0, more: false })
}

// --- integers -----------------------------------------------------------------------------------

/// What the last `width` bits of `a` stand for.
const fn number(signed: bool, width: u32, a: u64) -> i128 {
    let val = a as i128 % (1 << width);
    if signed && val >= 1 << (width - 1) { val - (1 << width) } else { val }
}

/// The last `width` bits of an integer.
const fn wrapped(width: u32, val: i128) -> u64 {
    val.rem_euclid(1 << width) as u64
}

pub const fn int_add(width: u32, a: u64, b: u64) -> u64 {
    wrapped(width, number(false, width, a) + number(false, width, b))
}

pub const fn int_sub(width: u32, a: u64, b: u64) -> u64 {
    wrapped(width, number(false, width, a) - number(false, width, b))
}

pub const fn int_neg(width: u32, a: u64) -> u64 {
    wrapped(width, -number(false, width, a))
}

pub const fn int_abs(width: u32, a: u64) -> u64 {
    let val = number(true, width, a);
    wrapped(width, if val < 0 { -val } else { val })
}

/// The last `width` bits of a product.
pub const fn mul_lo(width: u32, a: u64, b: u64) -> u64 {
    let all = a as u128 % (1 << width) * (b as u128 % (1 << width));
    (all % (1 << width)) as u64
}

/// The `width` bits of a product before those.
pub const fn mul_hi(width: u32, a: u64, b: u64) -> u64 {
    let all = a as u128 % (1 << width) * (b as u128 % (1 << width));
    (all / (1 << width)) as u64
}

/// All 64 bits of the product of two integers of 32.
pub const fn mul_wide(a: u64, b: u64) -> u64 {
    a % (1 << 32) * (b % (1 << 32))
}

pub const fn mad_lo(width: u32, a: u64, b: u64, c: u64) -> u64 {
    int_add(width, mul_lo(width, a, b), c)
}

/// Towards zero. PTX does not say what it is by zero: every bit, as devices have it.
pub const fn int_div(signed: bool, width: u32, a: u64, b: u64) -> u64 {
    let by = number(signed, width, b);
    if by == 0 { wrapped(width, -1) } else { wrapped(width, number(signed, width, a) / by) }
}

/// What that leaves, with the sign of `a`: all of it by zero.
pub const fn int_rem(signed: bool, width: u32, a: u64, b: u64) -> u64 {
    let (val, by) = (number(signed, width, a), number(signed, width, b));
    wrapped(width, if by == 0 { val } else { val % by })
}

pub const fn int_min_max(signed: bool, larger: bool, width: u32, a: u64, b: u64) -> u64 {
    let (x, y) = (number(signed, width, a), number(signed, width, b));
    wrapped(width, if (x < y) != larger { x } else { y })
}

pub const fn int_compare(by: Comparison, signed: bool, width: u32, a: u64, b: u64) -> bool {
    holds(by, number(signed, width, a), number(signed, width, b))
}

/// By 32 bits of `by`. More than there are leave none.
pub const fn shl(width: u32, a: u64, by: u64) -> u64 {
    let by = by % (1 << 32);
    if by >= width as u64 { 0 } else { ((a as u128) * (1 << by) % (1 << width)) as u64 }
}

/// The same the other way, where the bits that come in are the sign's if there is one.
pub const fn shr(signed: bool, width: u32, a: u64, by: u64) -> u64 {
    let by = by % (1 << 32);
    let by = if by > width as u64 { width as u64 } else { by };
    wrapped(width, number(signed, width, a).div_euclid(1 << by))
}

/// The last `width` bits of `a`, as moves and conversions between integers keep them.
pub const fn low(width: u32, a: u64) -> u64 {
    (a as u128 % (1 << width)) as u64
}

/// The integer of `width` bits in `a`, below zero or not, as one of 64.
pub const fn extended(width: u32, a: u64) -> u64 {
    wrapped(64, number(true, width, a))
}

/// `width` bits of `high`, and as many of `low` after them.
pub const fn joined(width: u32, high: u64, low: u64) -> u64 {
    high % (1 << width) * (1 << width) + low % (1 << width)
}

pub const fn not(width: u32, a: u64) -> u64 {
    low(width, u64::MAX) - low(width, a)
}

pub const fn select(first: bool, a: u64, b: u64) -> u64 {
    if first { a } else { b }
}

/// 32 bits of `high` and `low` side by side, `by` places before the last, or as many as there are of `high`.
pub const fn funnel(low: u64, high: u64, by: u64) -> u64 {
    let all = joined(32, high, low);
    let by = by % (1 << 32);
    all / (1 << if by > 32 { 32 } else { by }) % (1 << 32)
}

const fn prmt_byte(all: u64, sel: u64) -> u64 {
    let idx = sel % 8;
    let byte = (all / (1u64 << (8 * idx))) % 256;
    if sel >= 8 {
        if byte >= 128 { 255 } else { 0 }
    } else {
        byte
    }
}

/// Generic byte permute (`prmt.b32 d, a, b, c`): each output byte selects one of the eight bytes
/// of `[a, b]` (or its sign-bit fill when selector bit 3 is set).
pub const fn prmt(a: u64, b: u64, c: u64) -> u64 {
    let all = joined(32, b, a);
    let b0 = prmt_byte(all, c % 16);
    let b1 = prmt_byte(all, (c / 16) % 16);
    let b2 = prmt_byte(all, (c / 256) % 16);
    let b3 = prmt_byte(all, (c / 4096) % 16);
    b0 + b1 * 256 + b2 * 65536 + b3 * 16_777_216
}

pub const fn clz(width: u32, a: u64) -> u64 {
    (width - length(low(width, a) as u128)) as u64
}

pub const fn popc(width: u32, a: u64) -> u64 {
    let (mut left, mut ones) = (low(width, a), 0);
    while left > 0 {
        ones += left % 2;
        left /= 2;
    }
    ones
}

// --- addresses ----------------------------------------------------------------------------------

/// How a tensor map or a matrix descriptor scatters 16 bytes within a line of so many (owned once by `rime-cute`).
pub use rime_cute::{SwizzleMode as Swizzle, box_address};

/// Where an operand of `wgmma` or `tcgen05` is in shared memory, by its descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Matrix {
    pub start: u32,
    /// How many bytes its atoms are apart, one way and the other: along K and then every 8 rows, unless it is swizzled
    /// or lies with its rows next to each other.
    pub leading: u32,
    pub stride: u32,
    /// The line of 128 bytes of the swizzle that it starts at.
    pub first_line: u32,
    pub swizzle: Swizzle,
    /// When `true` (PTX 8.8+ `sm_103a` absolute LBO mode, descriptor bit 52 = 1), `leading` holds
    /// the absolute SMEM base of the second 128-byte SW128 panel crossed when `start % span + k * bytes >= span`.
    pub abs_lbo: bool,
    /// When `true` (`tcgen05` descriptor bits 61..63 == 1), uses 128-byte swizzling with 32-byte
    /// atomicity (`Swizzle::B128_ATOM32B`, 4-line K atoms; PTX ISA §9.7.18.10.1 Table 67).
    pub atom32b: bool,
}

/// Where element `k` of row `row` of A, or of a column of B, is. An element has so many `bytes`, and those next to each
/// other are of one row, or of one `k` if the operand is not `by_row`.
pub const fn operand_address(of: Matrix, bytes: u32, by_row: bool, row: u32, k: u32) -> u32 {
    let Matrix { start, leading, stride, first_line, swizzle, abs_lbo, atom32b } = of;
    let (span, in_chunk) = (swizzle.span(), 16 / bytes);
    let before = 128 * ((8 - first_line % 8) % 8);
    if !by_row && atom32b {
        let in_line = 128 / bytes;
        let at = row % in_line * bytes + row / in_line * leading + k % 4 * 128 + k / 4 * stride;
        return rime_cute::Swizzle::B128_ATOM32B.apply(start + at + before) - before;
    }
    if abs_lbo && by_row && span > 0 {
        let start_in_panel = start % span;
        let panel0 = start - start_in_panel;
        let col_byte = start_in_panel + k * bytes;
        let (base, in_panel) = if col_byte < span {
            (panel0, col_byte)
        } else {
            (leading, col_byte - span)
        };
        let at = row % 8 * span + row / 8 * stride + in_panel;
        return swizzle.apply(base + at + before) - before;
    }
    let at = if by_row && span == 0 {
        row % 8 * 16 + row / 8 * stride + k % in_chunk * bytes + k / in_chunk * leading
    } else if by_row {
        row % 8 * span + row / 8 * stride + k * bytes
    } else if span == 0 {
        row % in_chunk * bytes + row / in_chunk * stride + k % 8 * 16 + k / 8 * leading
    } else {
        let in_line = span / bytes;
        row % in_line * bytes + row / in_line * leading + k % 8 * span + k / 8 * stride
    };
    // The swizzle counts lines from so many before where it starts.
    swizzle.apply(start + at + before) - before
}

/// The row and the column of the product that value `nth` of `lane` is, in warp `warp` of the four that share `wgmma`.
/// `mma.sync` has it as the first of them does.
pub const fn accumulator_place(warp: u32, lane: u32, nth: u32) -> (u32, u32) {
    (16 * warp + lane / 4 + 8 * (nth / 2 % 2), 2 * (lane % 4) + nth % 2 + 8 * (nth / 4))
}

/// The row of A and the four bytes of its 32 that register `nth` of `lane` has, in warp `warp` of four. Of `mma.sync`, B
/// has a column where A has a row, whose halves are in registers 0 and 2.
pub const fn fragment_place(warp: u32, lane: u32, nth: u32) -> (u32, u32) {
    (16 * warp + lane / 4 + 8 * (nth % 2), lane % 4 + 4 * (nth / 2))
}

/// The lane of tensor memory with row `row` of a product of so many `rows`, which starts at lane `first`: 64 rows are 16
/// in each warp's.
pub const fn product_lane(rows: u32, first: u32, row: u32) -> u32 {
    if rows == 64 { first + 32 * (row / 16) + row % 16 } else { first + row }
}

/// The lane and the column of the word with the scales of `row` of A.
pub const fn row_scale(first: u32, row: u32) -> (u32, u32) {
    (tmem_lane(first) + row, tmem_column(first) + row / 32)
}

/// The same of column `column` of B, for the products of `row`.
pub const fn column_scale(first: u32, row: u32, column: u32) -> (u32, u32) {
    (tmem_lane(first) + 32 * (row / 32) + column % 32, tmem_column(first) + column / 32)
}

/// The lane and the column that an address in tensor memory names.
pub const fn tmem_lane(at: u32) -> u32 {
    at / (1 << 16)
}

pub const fn tmem_column(at: u32) -> u32 {
    at % (1 << 16)
}

/// The first row of a warp's tensor-memory transfer. Rows below 32
/// are relative to the issuer's quarter, the others are absolute.
pub const fn transfer_first(warp: u32, row: u32) -> u32 {
    if row < 32 { 32 * (warp % 4) + row } else { row }
}

/// Register position in a 16x256b or 32x32b transfer, relative to its
/// starting row and column (NV.Async.Tcgen05.Shape.pos).
pub const fn transfer_offset(half: bool, lane: u32, nth: u32) -> (u32, u32) {
    if half {
        (lane / 4 + 8 * ((nth % 4) / 2), 8 * (nth / 4) + 2 * (lane % 4) + nth % 2)
    } else {
        (lane, nth)
    }
}

// --- barriers -----------------------------------------------------------------------------------

/// The most arrivals and the most bytes that an mbarrier counts (PTX ISA, table 43).
pub const BARRIER_MOST: u32 = (1 << 20) - 1;

/// What an mbarrier counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Barrier {
    /// How many phases have ended. The barrier itself has only whether that is an odd number.
    pub phases: u32,
    /// The arrivals that each phase waits for.
    pub count: u32,
    /// Those that the current one still waits for.
    pub left: u32,
    /// The bytes that were announced and did not come yet, or came before that.
    pub bytes: i64,
}

/// What no phase can count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Overrun {
    Arrivals,
    Bytes,
}

/// The barrier after `bytes` (positive for expect-tx, negative for complete-tx) and `arrivals`
/// arrive-on counts: tx range is checked before arrival overflow, and phase completion triggers on
/// arrive-on or complete-tx, never on standalone expect-tx (`arrivals == 0 && bytes > 0`).
pub const fn arrive(of: Barrier, arrivals: u32, bytes: i64) -> Result<Barrier, Overrun> {
    let next_bytes = of.bytes + bytes;
    if next_bytes > BARRIER_MOST as i64 || next_bytes < -(BARRIER_MOST as i64) {
        return Err(Overrun::Bytes);
    }
    if arrivals > of.left {
        return Err(Overrun::Arrivals);
    }
    let left = of.left - arrivals;
    if left == 0 && next_bytes == 0 {
        if arrivals == 0 && bytes > 0 {
            return Ok(Barrier { left, bytes: next_bytes, ..of });
        }
        return Ok(Barrier { phases: of.phases + 1, left: of.count, bytes: next_bytes, ..of });
    }
    Ok(Barrier { left, bytes: next_bytes, ..of })
}

/// Whether a wait for `parity` is through: the last phase that ended had it.
pub const fn has_ended(phases: u32, parity: u32) -> bool {
    phases % 2 != parity
}

// --- lanes --------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shuffle {
    Up,
    Down,
    Butterfly,
    Index,
}

/// The lane that `shfl` gives `lane` the value of, by 5 bits of `by`, and whether that is one of its segment. If not, it
/// is its own. `limit` has the last lane of a segment in its last 5 bits, and the bits that number segments in the 5
/// from the ninth on.
pub const fn shuffle_source(shuffle: Shuffle, lane: u32, by: u32, limit: u32) -> (u32, bool) {
    let (by, end, segment) = (by % 32, limit % 32, limit / 256 % 32);
    let least = lane & segment;
    let most = least | end & (31 - segment);
    match shuffle {
        Shuffle::Up if lane >= by && lane - by >= most => (lane - by, true),
        Shuffle::Down if lane + by <= most => (lane + by, true),
        Shuffle::Butterfly if (lane ^ by) <= most => (lane ^ by, true),
        Shuffle::Index if (least | by & (31 - segment)) <= most => (least | by & (31 - segment), true),
        _ => (lane, false),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Bits in no order, with exponents that are near to each other as often as not.
    struct Bits(u64);

    impl Bits {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let val = (self.0 ^ self.0 >> 30).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            let val = (val ^ val >> 27).wrapping_mul(0x94d0_49bb_1331_11eb);
            val ^ val >> 31
        }

        fn float(&mut self, of: Format) -> u64 {
            let (own, all) = (self.next(), 1u128 << of.width());
            let special = [of.zero(false), of.zero(true), of.infinity(false), of.infinity(true), of.nan(), of.largest(true), 1];
            match own % 16 {
                0 => special[(own >> 8) as usize % special.len()],
                // Of all sizes, or near to 1, with many digits or few.
                1..=5 => (u128::from(self.next()) % all) as u64,
                kind => {
                    let exponent = (of.bias() as u64 + (own >> 8) % 60).saturating_sub(30).min(of.most() - 1);
                    let fraction = self.next() % (1 << of.fraction);
                    let kept = if kind < 9 { fraction >> (of.fraction / 2) << (of.fraction / 2) } else { fraction };
                    of.pack(own >> 60 & 1 == 1, exponent, kept)
                }
            }
        }
    }

    const DIRECTIONS: [Rounding; 3] = [Rounding::Zero, Rounding::Down, Rounding::Up];

    /// An operation by its name, as it is here and as the host has it.
    type Operation<'o> = (&'o str, &'o dyn Fn(Rounding, [u64; 3]) -> u64, &'o dyn Fn([u64; 3]) -> u64);

    /// Checks `of` on the operation `own`, which is `host` where it is rounded to the nearest, and else one of the two
    /// numbers next to what is exact: the one that the direction says.
    fn check(of: Format, (name, own, host): Operation<'_>) {
        let mut bits = Bits(7);
        for _ in 0..200_000 {
            let args = [0; 3].map(|_| bits.float(of));
            let (nearest, want) = (own(Rounding::Nearest, args), host(args));
            if of.is_nan(want) {
                assert!(of.is_nan(nearest), "{name} of {args:x?} is {nearest:x}, not {want:x}");
                continue;
            }
            assert_eq!(nearest, want, "{name} of {args:x?}");
            let [zero, down, up] = DIRECTIONS.map(|rounding| own(rounding, args));
            let (least, most) = (place(of, down, true), place(of, up, true));
            // Zeros have signs that go by the direction, and are next to each other.
            assert!(most - least <= 2 && (least..=most).contains(&place(of, nearest, true)), "{name} of {args:x?}");
            let towards_zero = match (of.magnitude(nearest), of.is_negative(nearest)) {
                (0, _) => nearest,
                (_, true) => up,
                (_, false) => down,
            };
            assert_eq!(zero, towards_zero, "{name} of {args:x?}");
        }
    }

    #[test]
    fn floats_are_computed_as_the_host_does() {
        let single = |bits: u64| f32::from_bits(bits as u32);
        let of = |val: f32| u64::from(val.to_bits());
        let ops: [Operation<'_>; 6] = [
            ("add", &|by, [a, b, _]| add(F32, by, a, b), &|[a, b, _]| of(single(a) + single(b))),
            ("sub", &|by, [a, b, _]| sub(F32, by, a, b), &|[a, b, _]| of(single(a) - single(b))),
            ("mul", &|by, [a, b, _]| mul(F32, by, a, b), &|[a, b, _]| of(single(a) * single(b))),
            ("fma", &|by, [a, b, c]| fma(F32, by, a, b, c), &|[a, b, c]| of(single(a).mul_add(single(b), single(c)))),
            ("div", &|by, [a, b, _]| div(F32, by, a, b), &|[a, b, _]| of(single(a) / single(b))),
            ("sqrt", &|by, [a, _, _]| sqrt(F32, by, a), &|[a, _, _]| of(single(a).sqrt())),
        ];
        ops.into_iter().for_each(|op| check(F32, op));
        let double = f64::from_bits;
        let of = f64::to_bits;
        let ops: [Operation<'_>; 6] = [
            ("add", &|by, [a, b, _]| add(F64, by, a, b), &|[a, b, _]| of(double(a) + double(b))),
            ("sub", &|by, [a, b, _]| sub(F64, by, a, b), &|[a, b, _]| of(double(a) - double(b))),
            ("mul", &|by, [a, b, _]| mul(F64, by, a, b), &|[a, b, _]| of(double(a) * double(b))),
            ("fma", &|by, [a, b, c]| fma(F64, by, a, b, c), &|[a, b, c]| of(double(a).mul_add(double(b), double(c)))),
            ("div", &|by, [a, b, _]| div(F64, by, a, b), &|[a, b, _]| of(double(a) / double(b))),
            ("sqrt", &|by, [a, _, _]| sqrt(F64, by, a), &|[a, _, _]| of(double(a).sqrt())),
        ];
        ops.into_iter().for_each(|op| check(F64, op));
    }

    #[test]
    fn floats_compare_and_become_whole_as_the_host_has_them() {
        let mut bits = Bits(8);
        for _ in 0..200_000 {
            let [a, b] = [0; 2].map(|_| bits.float(F64));
            let (x, y) = (f64::from_bits(a), f64::from_bits(b));
            let by = [Comparison::Eq, Comparison::Ne, Comparison::Lt, Comparison::Le, Comparison::Gt, Comparison::Ge];
            let is_any = !x.is_nan() && !y.is_nan();
            let want = [x == y, x != y && is_any, x < y, x <= y, x > y, x >= y];
            assert_eq!(by.map(|by| compare(F64, by, false, a, b)), want, "{x:e} {y:e}");
            assert_eq!(by.map(|by| compare(F64, by, true, a, b)), want.map(|holds| holds || !is_any), "{x:e} {y:e}");
            if is_any && x != y {
                assert_eq!(min_max(F64, true, false, a, b), x.max(y).to_bits(), "{x:e} {y:e}");
                assert_eq!(min_max(F64, false, true, a, b), x.min(y).to_bits(), "{x:e} {y:e}");
            }
            if !x.is_nan() {
                let own = [Rounding::Nearest, Rounding::Zero, Rounding::Down, Rounding::Up].map(|by| whole(F64, by, a));
                assert_eq!(own, [x.round_ties_even(), x.trunc(), x.floor(), x.ceil()].map(f64::to_bits), "{x:e}");
                let own = [(true, 32), (false, 32), (true, 64), (false, 64)];
                let own = own.map(|(signed, width)| float_to_int(F64, Rounding::Zero, signed, width, a));
                assert_eq!(own, [u64::from(x as i32 as u32), u64::from(x as u32), x as i64 as u64, x as u64], "{x:e}");
            }
            let (from_signed, from_unsigned) = (a as i64, a);
            assert_eq!(int_to_float(F64, Rounding::Nearest, true, 64, a), (from_signed as f64).to_bits());
            assert_eq!(int_to_float(F32, Rounding::Nearest, false, 64, a), u64::from((from_unsigned as f32).to_bits()));
            assert_eq!(int_to_float(F32, Rounding::Nearest, true, 32, a), u64::from((a as i32 as f32).to_bits()));
        }
        let zeros = [F64.zero(false), F64.zero(true)];
        assert_eq!([true, false].map(|larger| min_max(F64, larger, false, zeros[1], zeros[0])), zeros);
        assert_eq!(min_max(F32, true, false, F32.nan(), 5), 5);
        assert_eq!(min_max(F32, true, true, 5, F32.nan()), F32.nan());
        // What is no number is no integer either: zero, but for 64 bits.
        let none = |width| float_to_int(F32, Rounding::Zero, true, width, F32.nan());
        assert_eq!([none(32), none(64), float_to_int(F64, Rounding::Zero, true, 32, F64.nan())], [0, 1 << 63, 1 << 31]);
    }

    /// Every number of a narrow type stays what it is in a wider one and back, and every other becomes the nearest there is.
    #[test]
    fn floats_become_the_nearest_of_a_narrower_type() {
        let val = |of: Format, bits: u64| f64::from_bits(convert(of, F64, Rounding::Nearest, false, bits));
        for of in [F32, F16, BF16, E4M3, E5M2, E2M1] {
            let mut bits = Bits(9);
            let count = 1u64 << of.width().min(16);
            let any = |bits: &mut Bits, nth: u64| if of.width() > 16 { bits.float(of) } else { nth };
            for nth in 0..count {
                let own = any(&mut bits, nth);
                let there = convert(of, F64, Rounding::Nearest, false, own);
                let back = convert(F64, of, Rounding::Nearest, false, there);
                let want = match of.is_nan(own) {
                    // It keeps what is written in it, but for the bit that would have said that it is not to be used.
                    true if of.width() == 32 => own | 1 << 22,
                    true => of.nan(),
                    false => own,
                };
                assert_eq!(back, want, "{of:?} {own:x}");
            }
        }
        for of in [E4M3, E5M2, E2M1] {
            let all: Vec<(f64, u64)> = (0..1 << (of.width() - 1)).map(|bits| (val(of, bits), bits)).collect();
            let numbers: Vec<(f64, u64)> = all.into_iter().filter(|(val, _)| val.is_finite()).collect();
            let (last, end) = numbers[numbers.len() - 1];
            // One more, if the type went on, is what decides where the last number ends.
            let next = last + (last - numbers[numbers.len() - 2].0);
            let mut bits = Bits(10);
            for _ in 0..50_000 {
                let from = bits.float(F32);
                let x = val(F32, from);
                let (rounded, saturated) =
                    (convert(F32, of, Rounding::Nearest, false, from), convert(F32, of, Rounding::Nearest, true, from));
                if x.is_nan() {
                    assert_eq!([rounded, saturated], [of.nan(); 2]);
                    continue;
                }
                let size = x.abs();
                let near = |(a, i): &&(f64, u64), (b, j): &&(f64, u64)| {
                    (a - size).abs().total_cmp(&(b - size).abs()).then((i % 2).cmp(&(j % 2)))
                };
                let (_, nearest) = numbers.iter().min_by(near).expect("numbers");
                let sign = if x.is_sign_negative() { of.zero(true) } else { 0 };
                let is_past = size > (last + next) / 2.0 || size == (last + next) / 2.0 && end % 2 == 1;
                assert_eq!(saturated, sign + if is_past { end } else { *nearest }, "{of:?} {x:e}");
                let beyond = match of.top {
                    Top::Ieee => of.infinity(false),
                    Top::OneNan => of.nan(),
                    Top::Numbers => end,
                };
                assert_eq!(rounded, sign + if is_past { beyond } else { *nearest }, "{of:?} {x:e}");
            }
        }
    }

    #[test]
    fn integers_are_computed_as_the_host_does() {
        let mut bits = Bits(11);
        for nth in 0..200_000u64 {
            let few = |val: u64| if nth.is_multiple_of(3) { val % 5 } else { val };
            let [a, b, c] = [0; 3].map(|_| few(bits.next()));
            let (x, y, z) = (a as u32, b as u32, c as u32);
            let (p, q) = (x as i32, y as i32);
            let (i, j) = (a as i64, b as i64);
            let own = [int_add(32, a, b), int_sub(32, a, b), mul_lo(32, a, b), mul_hi(32, a, b), mad_lo(32, a, b, c)];
            let high = ((u64::from(x) * u64::from(y)) >> 32) as u32;
            let want = [x.wrapping_add(y), x.wrapping_sub(y), x.wrapping_mul(y), high, x.wrapping_mul(y).wrapping_add(z)];
            assert_eq!(own, want.map(u64::from), "{x} {y} {z}");
            let own = [int_add(64, a, b), int_sub(64, a, b), mul_lo(64, a, b), mul_hi(64, a, b), mad_lo(64, a, b, c)];
            let high = ((u128::from(a) * u128::from(b)) >> 64) as u64;
            assert_eq!(own, [a.wrapping_add(b), a.wrapping_sub(b), a.wrapping_mul(b), high, a.wrapping_mul(b).wrapping_add(c)]);
            assert_eq!(mul_wide(a, b), u64::from(x) * u64::from(y));
            assert_eq!([int_neg(32, a), int_abs(32, a)], [p.wrapping_neg(), p.wrapping_abs()].map(|val| u64::from(val as u32)));
            assert_eq!([int_neg(64, a), int_abs(64, a)], [i.wrapping_neg(), i.wrapping_abs()].map(|val| val as u64));
            let by_zero = |val: Option<u32>, other: u32| u64::from(val.unwrap_or(other));
            let own = [int_div(false, 32, a, b), int_rem(false, 32, a, b)];
            assert_eq!(own, [by_zero(x.checked_div(y), u32::MAX), by_zero(x.checked_rem(y), x)], "{x} {y}");
            let own = [int_div(true, 32, a, b), int_rem(true, 32, a, b)];
            let want = if q == 0 { [-1, p] } else { [p.wrapping_div(q), p.wrapping_rem(q)] };
            assert_eq!(own, want.map(|val| u64::from(val as u32)), "{p} {q}");
            let own = [int_div(true, 64, a, b), int_rem(true, 64, a, b)];
            let want = if j == 0 { [-1, i] } else { [i.wrapping_div(j), i.wrapping_rem(j)] };
            assert_eq!(own, want.map(|val| val as u64), "{i} {j}");
            let own = [int_min_max(true, true, 32, a, b), int_min_max(false, false, 32, a, b), int_min_max(true, false, 64, a, b)];
            assert_eq!(own, [u64::from(p.max(q) as u32), u64::from(x.min(y)), i.min(j) as u64]);
            let less = [int_compare(Comparison::Lt, true, 32, a, b), int_compare(Comparison::Ge, false, 64, a, b)];
            assert_eq!(less, [p < q, a >= b]);
            assert_eq!([low(32, a), low(64, a), not(32, a), not(64, a)], [x.into(), a, (!x).into(), !a]);
            assert_eq!(extended(32, a), i64::from(p) as u64);
            assert_eq!(joined(16, a, b), u64::from(x << 16 | y & 0xffff));
            let pair = u64::from(y) << 32 | u64::from(x);
            assert_eq!(funnel(a, b, c % 40), u64::from((pair >> (c % 40).min(32)) as u32));
            assert_eq!([clz(32, a), clz(64, a), popc(32, a), popc(64, a)], [
                x.leading_zeros(), a.leading_zeros(), x.count_ones(), a.count_ones(),
            ].map(u64::from));
            let by = b % 70;
            let own = [shl(32, a, by), shr(false, 32, a, by), shr(true, 32, a, by)];
            let want = [x.checked_shl(by as u32), x.checked_shr(by as u32)].map(|val| u64::from(val.unwrap_or(0)));
            assert_eq!(own, [want[0], want[1], u64::from((p >> by.min(31)) as u32)], "{x} {by}");
            let own = [shl(64, a, by), shr(false, 64, a, by), shr(true, 64, a, by)];
            let want = [a.checked_shl(by as u32), a.checked_shr(by as u32)].map(Option::unwrap_or_default);
            assert_eq!(own, [want[0], want[1], (i >> by.min(63)) as u64], "{a} {by}");
        }
    }

    #[test]
    fn a_phase_ends_once_all_arrived_and_all_bytes_came() {
        let start = Barrier { phases: 0, count: 2, left: 2, bytes: 0 };
        // In whichever order they are told of, and none of them ends it twice.
        for order in [[(1, 64), (1, 0), (0, -64)], [(0, -64), (1, 0), (1, 64)], [(1, 0), (0, -64), (1, 64)]] {
            let steps = order.iter().scan(start, |of, (arrivals, bytes)| {
                *of = arrive(*of, *arrivals, *bytes).expect("no more than it counts");
                Some(of.phases)
            });
            assert_eq!(steps.collect::<Vec<_>>(), [0, 0, 1], "{order:?}");
        }
        let next = arrive(start, 2, 0).expect("both at once");
        assert_eq!(next, Barrier { phases: 1, ..start });
        assert_eq!([0, 1].map(|parity| has_ended(next.phases, parity)), [true, false]);
        assert_eq!([0, 1].map(|parity| has_ended(start.phases, parity)), [false, true]);
        assert_eq!(arrive(start, 3, 0), Err(Overrun::Arrivals));
        let most = i64::from(BARRIER_MOST);
        assert_eq!(arrive(start, 0, most).map(|of| of.bytes), Ok(most));
        assert_eq!([most + 1, -most - 1].map(|bytes| arrive(start, 0, bytes)), [Err(Overrun::Bytes); 2]);
        // `arrive.expect_tx` checks tx range before arrival overflow, and reports over-arrival when tx fits.
        assert_eq!(arrive(Barrier { left: 0, bytes: most, ..start }, 1, 1), Err(Overrun::Bytes));
        assert_eq!(arrive(Barrier { left: 0, ..start }, 1, 1), Err(Overrun::Arrivals));
        // Standalone `expect_tx` (`arrivals == 0 && bytes > 0`) never completes a phase.
        assert_eq!(
            arrive(Barrier { left: 0, bytes: -64, ..start }, 0, 64),
            Ok(Barrier { phases: 0, left: 0, bytes: 0, ..start })
        );
    }

    #[test]
    fn swizzles_and_shuffles_go_where_the_architecture_says() {
        // The second line of 128 bytes has its first two pieces of 16 the other way around, and so on.
        for (swizzle, span) in [(Swizzle::B32, 32), (Swizzle::B64, 64), (Swizzle::B128, 128)] {
            let own: Vec<u32> = (0..1024).step_by(16).map(|at| swizzle.apply(at)).collect();
            assert_eq!((swizzle.span(), own[8]), (span, 128 + 16));
            let mut all = own.clone();
            all.sort_unstable();
            assert_eq!(all, (0..1024).step_by(16).collect::<Vec<u32>>());
            assert!((0..1024).step_by(16).zip(&own).all(|(at, own)| at / span == own / span), "{swizzle:?}");
        }
        assert_eq!(Swizzle::None.apply(1000), 1000);
        // Rows of 48 bytes are as far apart as the pattern is wide.
        assert_eq!(box_address(Swizzle::B64, 1024, 3, 48, 20), Swizzle::B64.apply(1024 + 3 * 64 + 20));
        assert_eq!(box_address(Swizzle::None, 1024, 3, 48, 20), 1024 + 3 * 48 + 20);
        assert_eq!((tmem_lane(5 << 16 | 7), tmem_column(5 << 16 | 7)), (5, 7));
        // A box of 64 rows as wide as its pattern is an operand, by its rows and by its columns.
        for (swizzle, span) in [(Swizzle::B32, 32), (Swizzle::B64, 64), (Swizzle::B128, 128)] {
            let of = Matrix { start: 2048, leading: 64 * span, stride: 8 * span, first_line: 0, swizzle, abs_lbo: false, atom32b: false };
            for (row, k) in (0..64).flat_map(|row| (0..span / 2).map(move |k| (row, k))) {
                let own = box_address(swizzle, 2048, row, span, 2 * k);
                assert_eq!([operand_address(of, 2, true, row, k), operand_address(of, 2, false, k, row)], [own; 2]);
                // One that starts at the pattern's third line is the same one from there.
                let later = Matrix { start: 1024 + 256, first_line: 2, ..of };
                assert_eq!(operand_address(later, 2, true, row, k) + 1024 - 256, own);
            }
            // The next atom is after all 64 rows.
            assert_eq!(operand_address(of, 2, false, span / 2, 3), box_address(swizzle, 2048 + 64 * span, 3, span, 0));
        }
        // `B128_ATOM32B` MN-major TF32 (4-line K atoms, 32B swizzle chunks, SBO = 512, LBO = tile_k * 128).
        {
            let of = Matrix { start: 2048, leading: 32 * 128, stride: 4 * 128, first_line: 0, swizzle: Swizzle::B128, abs_lbo: false, atom32b: true };
            for (mn, k) in (0..64u32).flat_map(|mn| (0..8u32).map(move |k| (mn, k))) {
                let atom = mn / 32;
                let unswz = 2048 + atom * 32 * 128 + k * 128 + (mn % 32) * 4;
                assert_eq!(operand_address(of, 4, false, mn, k), rime_cute::Swizzle::B128_ATOM32B.apply(unswz));
            }
        }
        // Without a pattern, each 16 bytes of 8 rows lie together: elements of 2 bytes, every one at its own place.
        let of = Matrix { start: 512, leading: 128, stride: 256, first_line: 0, swizzle: Swizzle::None, abs_lbo: false, atom32b: false };
        for by_row in [true, false] {
            let mut all: Vec<u32> = (0..256).map(|nth| operand_address(of, 2, by_row, nth / 16, nth % 16)).collect();
            assert_eq!(all[1], if by_row { 514 } else { 512 + 16 });
            all.sort_unstable();
            assert_eq!(all, (512..1024).step_by(2).collect::<Vec<u32>>());
        }
        // All that the lanes of four warps hold of a product with 32 columns, and of A, is all there is.
        let lanes = || (0..4).flat_map(|warp| (0..32).map(move |lane| (warp, lane)));
        let mut own: Vec<(u32, u32)> =
            lanes().flat_map(|(warp, lane)| (0..16).map(move |nth| accumulator_place(warp, lane, nth))).collect();
        own.sort_unstable();
        assert_eq!(own, (0..64).flat_map(|row| (0..32).map(move |column| (row, column))).collect::<Vec<_>>());
        let mut own: Vec<(u32, u32)> =
            lanes().flat_map(|(warp, lane)| (0..4).map(move |nth| fragment_place(warp, lane, nth))).collect();
        own.sort_unstable();
        assert_eq!(own, (0..64).flat_map(|row| (0..8).map(move |word| (row, word))).collect::<Vec<_>>());

        // Lanes 0 to 31 as one segment, and in fours.
        let from = |shuffle, lane, by, limit| shuffle_source(shuffle, lane, by, limit);
        assert_eq!(from(Shuffle::Index, 9, 3, 31), (3, true));
        assert_eq!(from(Shuffle::Down, 30, 3, 31), (30, false));
        assert_eq!(from(Shuffle::Down, 9, 3, 31), (12, true));
        assert_eq!(from(Shuffle::Up, 2, 3, 0), (2, false));
        assert_eq!(from(Shuffle::Up, 9, 3, 0), (6, true));
        assert_eq!(from(Shuffle::Butterfly, 9, 1, 31), (8, true));
        assert_eq!(from(Shuffle::Index, 9, 3, 28 << 8 | 3), (11, true));
        assert_eq!(from(Shuffle::Down, 11, 1, 28 << 8 | 3), (11, false));
    }
}
