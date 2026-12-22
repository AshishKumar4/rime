//! Numbers in registers, and what is computed of them.
//!
//! Integers of 32 bits or fewer are in 32-bit registers, extended by their sign or by zeros. Floats of 16 bits are
//! computed in 32 and rounded after each operation, as StableHLO has it. That is the nearest number of 16 bits, since
//! 32-bit sums, products, quotients and roots have more than twice as many digits. What comes from more digits than 32
//! bits have is rounded once too, by way of [`Writer::odd`].
//!
//! What the target has no exact instruction for comes from its approximations where they are as good as the numbers'
//! own rounding, and otherwise from 64-bit arithmetic, which is slower but as good for every argument.

use super::{Binary, Compare, Ty, Unary};
use crate::codegen::ir::{PtxRegDecl, PtxType};

/// The registers a value can be in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Bank {
    Pred,
    B16,
    B32,
    B64,
}

impl Bank {
    const ALL: [Self; 4] = [Self::Pred, Self::B16, Self::B32, Self::B64];

    pub(super) const fn of(ty: Ty) -> Self {
        match ty {
            Ty::Pred => Self::Pred,
            Ty::S64 | Ty::U64 | Ty::F64 => Self::B64,
            _ => Self::B32,
        }
    }

    const fn prefix(self) -> &'static str {
        match self {
            Self::Pred => "%p",
            Self::B16 => "%h",
            Self::B32 => "%v",
            Self::B64 => "%w",
        }
    }

    const fn ty(self) -> PtxType {
        match self {
            Self::Pred => PtxType::Pred,
            Self::B16 => PtxType::B16,
            Self::B32 => PtxType::B32,
            Self::B64 => PtxType::B64,
        }
    }
}

/// Statements, and the registers and labels they use.
#[derive(Default)]
pub(super) struct Writer {
    pub(super) text: Vec<String>,
    used: [u32; Bank::ALL.len()],
    labels: u32,
}

fn f32_bits(val: f32) -> String {
    format!("0f{:08x}", val.to_bits())
}

fn f64_bits(val: f64) -> String {
    format!("0d{:016x}", val.to_bits())
}

/// The bits of the 32-bit float that a 16-bit one with these bits is.
fn widened(bits: u16) -> u32 {
    let (sign, rest) = (u32::from(bits & 0x8000) << 16, u32::from(bits & 0x7fff));
    let magnitude = match rest >> 10 {
        // 2^-24 for each.
        0 => (rest as f32 * f32::from_bits(0x3380_0000)).to_bits(),
        31 => 0x7f80_0000 | (rest & 0x3ff) << 13,
        _ => (rest << 13) + ((127 - 15) << 23),
    };
    sign | magnitude
}

impl Writer {
    pub(super) fn reg(&mut self, bank: Bank) -> String {
        let count = &mut self.used[bank as usize];
        *count += 1;
        format!("{}{}", bank.prefix(), *count - 1)
    }

    pub(super) fn label(&mut self) -> String {
        self.labels += 1;
        format!("L{}", self.labels - 1)
    }

    pub(super) fn registers(&self) -> Vec<PtxRegDecl> {
        let used = Bank::ALL.into_iter().zip(self.used).filter(|(_, count)| *count > 0);
        used.map(|(bank, count)| PtxRegDecl::bank(bank.ty(), bank.prefix(), count)).collect()
    }

    pub(super) fn put(&mut self, statement: String) {
        self.text.push(statement);
    }

    /// `op` of `args`, in a new register of `bank`.
    pub(super) fn op(&mut self, bank: Bank, op: &str, args: &[&str]) -> String {
        let to = self.reg(bank);
        self.put(format!("{op} {to}, {};", args.join(", ")));
        to
    }

    fn v(&mut self, op: &str, args: &[&str]) -> String {
        self.op(Bank::B32, op, args)
    }

    fn w(&mut self, op: &str, args: &[&str]) -> String {
        self.op(Bank::B64, op, args)
    }

    fn p(&mut self, op: &str, args: &[&str]) -> String {
        self.op(Bank::Pred, op, args)
    }

    /// The number whose bits, as an element of type `ty`, are `bits`.
    pub(super) fn constant(&mut self, ty: Ty, bits: u64) -> String {
        let low = bits as u32;
        let held = match ty {
            Ty::Pred => {
                let one = self.v("mov.b32", &[&(low & 1).to_string()]);
                return self.p("setp.ne.u32", &[&one, "0"]);
            }
            Ty::S64 | Ty::U64 | Ty::F64 => return self.w("mov.b64", &[&format!("{bits:#x}")]),
            Ty::S8 => i32::from(low as i8) as u32,
            Ty::S16 => i32::from(low as i16) as u32,
            Ty::U8 => low & 0xff,
            Ty::U16 => low & 0xffff,
            Ty::Bf16 => low << 16,
            Ty::F16 => widened(low as u16),
            Ty::S32 | Ty::U32 | Ty::F32 => low,
        };
        self.v("mov.b32", &[&format!("{held:#x}")])
    }

    /// What `ty` has room for of a 32-bit integer.
    fn wrapped(&mut self, ty: Ty, val: String) -> String {
        match ty {
            Ty::U8 => self.v("and.b32", &[&val, "0xff"]),
            Ty::U16 => self.v("and.b32", &[&val, "0xffff"]),
            Ty::S8 | Ty::S16 => {
                let by = (32 - 8 * ty.bytes()).to_string();
                let high = self.v("shl.b32", &[&val, &by]);
                self.v("shr.s32", &[&high, &by])
            }
            _ => val,
        }
    }

    /// The nearest number that `ty` has to a 32-bit float.
    fn rounded(&mut self, ty: Ty, val: String) -> String {
        let (Ty::Bf16 | Ty::F16) = ty else {
            return val;
        };
        let half = self.narrow(ty, &val);
        self.widen(ty, &half)
    }

    /// `low`, a 32-bit float with what it had no digits for cut off, and an odd last digit where anything was. It
    /// rounds to the 16-bit float that the number itself does: only what is exactly between two of them is even.
    fn odd(&mut self, low: &str, cut: &str) -> String {
        let odd = self.v("or.b32", &[low, "1"]);
        self.v("selp.b32", &[&odd, low, cut])
    }

    /// The bits of a 16-bit float.
    pub(super) fn narrow(&mut self, ty: Ty, val: &str) -> String {
        self.op(Bank::B16, if ty == Ty::Bf16 { "cvt.rn.bf16.f32" } else { "cvt.rn.f16.f32" }, &[val])
    }

    /// The 32-bit float that the bits of a 16-bit one are.
    pub(super) fn widen(&mut self, ty: Ty, half: &str) -> String {
        self.v(if ty == Ty::Bf16 { "cvt.f32.bf16" } else { "cvt.f32.f16" }, &[half])
    }

    /// `yes` where `pred` is true, else `no`, both of type `ty`.
    pub(super) fn select(&mut self, ty: Ty, pred: &str, yes: &str, no: &str) -> String {
        match Bank::of(ty) {
            Bank::Pred => {
                let not = self.p("not.pred", &[pred]);
                let (yes, no) = (self.p("and.pred", &[pred, yes]), self.p("and.pred", &[&not, no]));
                self.p("or.pred", &[&yes, &no])
            }
            Bank::B64 => self.w("selp.b64", &[yes, no, pred]),
            Bank::B32 | Bank::B16 => self.v("selp.b32", &[yes, no, pred]),
        }
    }

    pub(super) fn unary(&mut self, op: Unary, ty: Ty, a: &str) -> String {
        if ty == Ty::F64 {
            return self.unary_f64(op, a);
        }
        if ty.is_float() {
            let val = self.unary_f32(op, ty, a);
            let exact = matches!(op, Unary::Abs | Unary::Negate | Unary::Sign | Unary::IsFinite);
            return if exact { val } else { self.rounded(ty, val) };
        }
        let wide = Bank::of(ty) == Bank::B64;
        let zero = if wide { self.w("mov.b64", &["0"]) } else { String::from("0") };
        match (op, wide) {
            (Unary::Not, _) if ty == Ty::Pred => self.p("not.pred", &[a]),
            (Unary::Not, true) => self.w("not.b64", &[a]),
            (Unary::Not, false) => {
                let not = self.v("not.b32", &[a]);
                self.wrapped(ty, not)
            }
            (Unary::Negate, true) => self.w("neg.s64", &[a]),
            (Unary::Negate, false) => {
                let minus = self.v("neg.s32", &[a]);
                self.wrapped(ty, minus)
            }
            (Unary::Popcnt, true) => {
                let ones = self.v("popc.b64", &[a]);
                self.w("cvt.u64.u32", &[&ones])
            }
            (Unary::LeadingZeros, true) => {
                let zeros = self.v("clz.b64", &[a]);
                self.w("cvt.u64.u32", &[&zeros])
            }
            (Unary::Popcnt | Unary::LeadingZeros, false) => {
                // A negative number is held with more bits than its type has.
                let bits = 8 * ty.bytes();
                let own = if bits < 32 { self.v("and.b32", &[a, &format!("{:#x}", (1u32 << bits) - 1)]) } else { a.into() };
                if op == Unary::Popcnt {
                    return self.v("popc.b32", &[&own]);
                }
                let zeros = self.v("clz.b32", &[&own]);
                self.v("sub.u32", &[&zeros, &(32 - bits).to_string()])
            }
            (Unary::Sign, wide) => {
                let (bank, kind) = if wide { (Bank::B64, "64") } else { (Bank::B32, "32") };
                let some = self.p(&format!("setp.ne.u{kind}"), &[a, &zero]);
                let sign = self.op(bank, &format!("selp.b{kind}"), &["1", "0", &some]);
                if !ty.is_signed() {
                    return sign;
                }
                let less = self.p(&format!("setp.lt.s{kind}"), &[a, &zero]);
                self.op(bank, &format!("selp.b{kind}"), &["-1", &sign, &less])
            }
            // Of an unsigned one it is itself.
            _ if !ty.is_signed() => a.into(),
            (_, true) => self.w("abs.s64", &[a]),
            (_, false) => {
                let size = self.v("abs.s32", &[a]);
                self.wrapped(ty, size)
            }
        }
    }

    fn unary_f32(&mut self, op: Unary, ty: Ty, a: &str) -> String {
        match op {
            Unary::Abs => self.v("abs.f32", &[a]),
            Unary::Negate => self.v("neg.f32", &[a]),
            Unary::Ceil => self.v("cvt.rpi.f32.f32", &[a]),
            Unary::Floor => self.v("cvt.rmi.f32.f32", &[a]),
            Unary::RoundEven => self.v("cvt.rni.f32.f32", &[a]),
            Unary::RoundAwayFromZero => {
                let whole = self.v("cvt.rzi.f32.f32", &[a]);
                let part = self.v("sub.f32", &[a, &whole]);
                let part = self.v("abs.f32", &[&part]);
                let half = self.p("setp.ge.f32", &[&part, &f32_bits(0.5)]);
                let one = self.signed_one(a);
                let next = self.v("add.f32", &[&whole, &one]);
                self.v("selp.b32", &[&next, &whole, &half])
            }
            Unary::Sign => {
                let one = self.signed_one(a);
                let less_or_more = self.v("abs.f32", &[a]);
                // Zeros keep their sign, and what is no number stays none.
                let some = self.p("setp.gt.f32", &[&less_or_more, &f32_bits(0.0)]);
                self.v("selp.b32", &[&one, a, &some])
            }
            Unary::IsFinite => {
                let size = self.v("abs.f32", &[a]);
                self.p("setp.lt.f32", &[&size, &f32_bits(f32::INFINITY)])
            }
            Unary::Sqrt => self.v("sqrt.rn.f32", &[a]),
            Unary::Rsqrt => self.v("rsqrt.approx.f32", &[a]),
            Unary::Exp => self.exp(a),
            Unary::Logistic => {
                let minus = self.v("neg.f32", &[a]);
                let exp = self.exp(&minus);
                let sum = self.v("add.f32", &[&exp, &f32_bits(1.0)]);
                self.v("rcp.approx.f32", &[&sum])
            }
            Unary::Tanh if ty == Ty::Bf16 => self.v("tanh.approx.f32", &[a]),
            Unary::Tanh => self.tanh(a),
            Unary::Log => self.log(a),
            _ => {
                let wide = self.w("cvt.f64.f32", &[a]);
                let val = match op {
                    Unary::Sine => self.sine(&wide, 0),
                    Unary::Cosine => self.sine(&wide, 1),
                    Unary::Tan => {
                        let (sine, cosine) = (self.sine(&wide, 0), self.sine(&wide, 1));
                        self.w("div.rn.f64", &[&sine, &cosine])
                    }
                    Unary::Cbrt => {
                        let size = self.w("abs.f64", &[&wide]);
                        let third = self.log_f64(&size);
                        let third = self.w("mul.f64", &[&third, &f64_bits(1.0 / 3.0)]);
                        let root = self.exp_f64(&third);
                        let minus = self.w("neg.f64", &[&root]);
                        let less = self.p("setp.lt.f64", &[&wide, &f64_bits(0.0)]);
                        self.w("selp.b64", &[&minus, &root, &less])
                    }
                    Unary::LogPlusOne => {
                        let sum = self.w("add.f64", &[&wide, &f64_bits(1.0)]);
                        let log = self.log_f64(&sum);
                        self.unless_tiny(&wide, &log)
                    }
                    _ => {
                        let exp = self.exp_f64(&wide);
                        let less = self.w("sub.f64", &[&exp, &f64_bits(1.0)]);
                        self.unless_tiny(&wide, &less)
                    }
                };
                self.v("cvt.rn.f32.f64", &[&val])
            }
        }
    }

    /// `val`, but `of` where that is so small that the sum with 1 loses it.
    fn unless_tiny(&mut self, of: &str, val: &str) -> String {
        let size = self.w("abs.f64", &[of]);
        let tiny = self.p("setp.lt.f64", &[&size, &f64_bits(1e-9)]);
        self.w("selp.b64", &[of, val, &tiny])
    }

    /// 1 with the sign of `a`.
    fn signed_one(&mut self, a: &str) -> String {
        let sign = self.v("and.b32", &[a, "0x80000000"]);
        self.v("or.b32", &[&sign, "0x3f800000"])
    }

    /// `2^x`'s approximation is within 2 units in the last place, but `x log2(e)` would lose what a large `x` has
    /// after its point. So `x` is `n ln(2)` and a rest of less than 1, whose power is right, and `2^n` is exact.
    fn exp(&mut self, a: &str) -> String {
        const PER_BIT: f32 = std::f32::consts::LOG2_E;
        // Past these it is infinite, or zero, and `n` stays one that two powers of 2 make up.
        let a = self.v("max.NaN.f32", &[a, &f32_bits(-110.0)]);
        let a = self.v("min.NaN.f32", &[&a, &f32_bits(100.0)]);
        let count = self.v("mul.f32", &[&a, &f32_bits(PER_BIT)]);
        let count = self.v("cvt.rni.f32.f32", &[&count]);
        // ln(2) in two parts, the first with few enough digits that its product with `n` is exact.
        let rest = self.v("fma.rn.f32", &[&count, &f32_bits(-0.693_145_75), &a]);
        let rest = self.v("fma.rn.f32", &[&count, &f32_bits(-1.428_606_8e-6), &rest]);
        let rest = self.v("mul.f32", &[&rest, &f32_bits(PER_BIT)]);
        let power = self.v("ex2.approx.f32", &[&rest]);
        let half = self.v("mul.f32", &[&count, &f32_bits(0.5)]);
        let half = self.v("cvt.rmi.f32.f32", &[&half]);
        let other = self.v("sub.f32", &[&count, &half]);
        let (half, other) = (self.v("ex2.approx.f32", &[&half]), self.v("ex2.approx.f32", &[&other]));
        let power = self.v("mul.f32", &[&power, &half]);
        self.v("mul.f32", &[&power, &other])
    }

    /// `a[0] x^n + a[1] x^(n-1) + ...`.
    fn polynomial(&mut self, wide: bool, x: &str, factors: &[f64]) -> String {
        let bits = |val: f64| if wide { f64_bits(val) } else { f32_bits(val as f32) };
        let (bank, mov, fma) =
            if wide { (Bank::B64, "mov.b64", "fma.rn.f64") } else { (Bank::B32, "mov.b32", "fma.rn.f32") };
        let first = self.op(bank, mov, &[&bits(factors[0])]);
        factors[1..].iter().fold(first, |sum, factor| self.op(bank, fma, &[&sum, x, &bits(*factor)]))
    }

    /// By its power series near 0, where `1 - 2 / (e^2x + 1)` would cancel.
    fn tanh(&mut self, a: &str) -> String {
        let size = self.v("abs.f32", &[a]);
        let twice = self.v("add.f32", &[&size, &size]);
        let exp = self.exp(&twice);
        let sum = self.v("add.f32", &[&exp, &f32_bits(1.0)]);
        let part = self.v("rcp.approx.f32", &[&sum]);
        let far = self.v("fma.rn.f32", &[&part, &f32_bits(-2.0), &f32_bits(1.0)]);
        let sign = self.v("and.b32", &[a, "0x80000000"]);
        let far = self.v("or.b32", &[&far, &sign]);
        let square = self.v("mul.f32", &[a, a]);
        const SERIES: [f64; 5] =
            [-5.704_988_7e-3, 2.063_908_9e-2, -5.373_971_6e-2, 1.333_144_2e-1, -3.333_328_2e-1];
        let series = self.polynomial(false, &square, &SERIES);
        let series = self.v("mul.f32", &[&series, &square]);
        let near = self.v("fma.rn.f32", &[&series, a, a]);
        let is_near = self.p("setp.lt.f32", &[&size, &f32_bits(0.625)]);
        let val = self.v("selp.b32", &[&near, &far, &is_near]);
        // Whatever the sign bit was, no number stays none.
        let none = self.p("setp.nan.f32", &[a, a]);
        self.v("selp.b32", &[a, &val, &none])
    }

    /// With `x = 2^n m` and `m` near 1, `n ln(2) + ln(m)`, and `ln(m) = 2 atanh((m - 1) / (m + 1))`, whose series is
    /// short there. Every step is exact or relative to the result, so it is right next to 1 too.
    fn log(&mut self, a: &str) -> String {
        let small = self.p("setp.lt.f32", &[a, &f32_bits(f32::MIN_POSITIVE)]);
        let larger = self.v("mul.f32", &[a, &f32_bits(8_388_608.0)]);
        let normal = self.v("selp.b32", &[&larger, a, &small]);
        let less = self.v("selp.b32", &[&f32_bits(-23.0), &f32_bits(0.0), &small]);
        // `m` is from the root of a half to that of 2.
        let above = self.v("sub.u32", &[&normal, "0x3f3504f3"]);
        let count = self.v("shr.s32", &[&above, "23"]);
        let scale = self.v("shl.b32", &[&count, "23"]);
        let part = self.v("sub.u32", &[&normal, &scale]);
        let count = self.v("cvt.rn.f32.s32", &[&count]);
        let count = self.v("add.f32", &[&count, &less]);
        let over = self.v("sub.f32", &[&part, &f32_bits(1.0)]);
        let under = self.v("add.f32", &[&part, &f32_bits(1.0)]);
        let ratio = self.v("div.full.f32", &[&over, &under]);
        let square = self.v("mul.f32", &[&ratio, &ratio]);
        let series = self.polynomial(false, &square, &[2.0 / 9.0, 2.0 / 7.0, 2.0 / 5.0, 2.0 / 3.0]);
        let series = self.v("mul.f32", &[&series, &square]);
        // `2 ratio` is `over - ratio * over`, whose first part is exact.
        let bent = self.v("sub.f32", &[&over, &series]);
        let bent = self.v("mul.f32", &[&ratio, &bent]);
        let tail = self.v("mul.f32", &[&count, &f32_bits(1.428_606_8e-6)]);
        let tail = self.v("sub.f32", &[&tail, &bent]);
        let sum = self.v("add.f32", &[&over, &tail]);
        let val = self.v("fma.rn.f32", &[&count, &f32_bits(0.693_145_75), &sum]);
        self.log_edges(false, a, &val)
    }

    /// `val`, but what a logarithm is of 0, of infinity, and of less than nothing.
    fn log_edges(&mut self, wide: bool, a: &str, val: &str) -> String {
        let (bank, kind) = if wide { (Bank::B64, "64") } else { (Bank::B32, "32") };
        let bits = |val: f64| if wide { f64_bits(val) } else { f32_bits(val as f32) };
        let (lt, eq, sel) = (format!("setp.lt.f{kind}"), format!("setp.eq.f{kind}"), format!("selp.b{kind}"));
        let finite = self.p(&lt, &[a, &bits(f64::INFINITY)]);
        let val = self.op(bank, &sel, &[val, a, &finite]);
        let zero = self.p(&eq, &[a, &bits(0.0)]);
        let val = self.op(bank, &sel, &[&bits(f64::NEG_INFINITY), &val, &zero]);
        let less = self.p(&lt, &[a, &bits(0.0)]);
        self.op(bank, &sel, &[&bits(f64::NAN), &val, &less])
    }

    /// The logarithm of a 64-bit number that a 32-bit one is, or a sum or root of such, to more digits than those have.
    fn log_f64(&mut self, a: &str) -> String {
        let above = self.w("sub.u64", &[a, "0x3fe6a09e667f3bcd"]);
        let count = self.w("shr.s64", &[&above, "52"]);
        let scale = self.w("shl.b64", &[&count, "52"]);
        let part = self.w("sub.u64", &[a, &scale]);
        let count = self.w("cvt.rn.f64.s64", &[&count]);
        let over = self.w("sub.f64", &[&part, &f64_bits(1.0)]);
        let under = self.w("add.f64", &[&part, &f64_bits(1.0)]);
        let ratio = self.w("div.rn.f64", &[&over, &under]);
        let square = self.w("mul.f64", &[&ratio, &ratio]);
        let series: Vec<f64> = (0..9).rev().map(|nth| 2.0 / f64::from(2 * nth + 1)).collect();
        let series = self.polynomial(true, &square, &series);
        let val = self.w("mul.f64", &[&series, &ratio]);
        let val = self.w("fma.rn.f64", &[&count, &f64_bits(std::f64::consts::LN_2), &val]);
        self.log_edges(true, a, &val)
    }

    /// The exponential, to more digits than 32-bit numbers have. Where it is no 32-bit number it is still no less, or
    /// no more, than every one of those.
    fn exp_f64(&mut self, a: &str) -> String {
        // There is no 64-bit maximum that keeps what is no number, so that is put back in the end.
        let low = self.p("setp.lt.f64", &[a, &f64_bits(-700.0)]);
        let of = self.w("selp.b64", &[&f64_bits(-700.0), a, &low]);
        let high = self.p("setp.gt.f64", &[&of, &f64_bits(700.0)]);
        let of = self.w("selp.b64", &[&f64_bits(700.0), &of, &high]);
        let count = self.w("mul.f64", &[&of, &f64_bits(std::f64::consts::LOG2_E)]);
        let count = self.w("cvt.rni.f64.f64", &[&count]);
        let rest = self.w("fma.rn.f64", &[&count, &f64_bits(-std::f64::consts::LN_2), &of]);
        let mut factor = 1.0;
        let mut series: Vec<f64> = (1..=11).map(|nth| {
            factor /= f64::from(nth);
            factor
        }).collect();
        series.reverse();
        series.push(1.0);
        let power = self.polynomial(true, &rest, &series);
        let count = self.w("cvt.rzi.s64.f64", &[&count]);
        let scale = self.w("shl.b64", &[&count, "52"]);
        let val = self.w("add.u64", &[&power, &scale]);
        let none = self.p("setp.neu.f64", &[a, a]);
        self.w("selp.b64", &[a, &val, &none])
    }

    /// The sine of a 64-bit number `turn` quarters of a turn further on.
    fn sine(&mut self, a: &str, turn: u32) -> String {
        let quarters = self.w("mul.f64", &[a, &f64_bits(std::f64::consts::FRAC_2_PI)]);
        let quarters = self.w("cvt.rni.f64.f64", &[&quarters]);
        // Half of pi in two parts, for arguments of many turns.
        let rest = self.w("fma.rn.f64", &[&quarters, &f64_bits(-std::f64::consts::FRAC_PI_2), a]);
        let rest = self.w("fma.rn.f64", &[&quarters, &f64_bits(-6.123_233_995_736_766e-17), &rest]);
        let which = self.w("cvt.rzi.s64.f64", &[&quarters]);
        let which = self.v("cvt.u32.u64", &[&which]);
        let which = self.v("add.u32", &[&which, &turn.to_string()]);
        let square = self.w("mul.f64", &[&rest, &rest]);
        // The series of the sine over its argument, and of the cosine: alternating, over factorials.
        let series = |first: u32| -> Vec<f64> {
            let term = |nth: u32| {
                let factorial: f64 = (1..=2 * nth + first).map(f64::from).product();
                if nth.is_multiple_of(2) { 1.0 / factorial } else { -1.0 / factorial }
            };
            (0..8).rev().map(term).collect()
        };
        let sine = self.polynomial(true, &square, &series(1));
        let sine = self.w("mul.f64", &[&sine, &rest]);
        let cosine = self.polynomial(true, &square, &series(0));
        let odd = self.v("and.b32", &[&which, "1"]);
        let odd = self.p("setp.ne.u32", &[&odd, "0"]);
        let val = self.w("selp.b64", &[&cosine, &sine, &odd]);
        let back = self.v("and.b32", &[&which, "2"]);
        let back = self.p("setp.ne.u32", &[&back, "0"]);
        let minus = self.w("neg.f64", &[&val]);
        self.w("selp.b64", &[&minus, &val, &back])
    }

    fn unary_f64(&mut self, op: Unary, a: &str) -> String {
        match op {
            Unary::Abs => self.w("abs.f64", &[a]),
            Unary::Negate => self.w("neg.f64", &[a]),
            Unary::Ceil => self.w("cvt.rpi.f64.f64", &[a]),
            Unary::Floor => self.w("cvt.rmi.f64.f64", &[a]),
            Unary::RoundEven => self.w("cvt.rni.f64.f64", &[a]),
            Unary::Sqrt => self.w("sqrt.rn.f64", &[a]),
            Unary::Rsqrt => {
                let root = self.w("sqrt.rn.f64", &[a]);
                self.w("div.rn.f64", &[&f64_bits(1.0), &root])
            }
            Unary::IsFinite => {
                let size = self.w("abs.f64", &[a]);
                self.p("setp.lt.f64", &[&size, &f64_bits(f64::INFINITY)])
            }
            _ => {
                let less = self.p("setp.lt.f64", &[a, &f64_bits(0.0)]);
                let one = self.w("selp.b64", &[&f64_bits(-1.0), &f64_bits(1.0), &less]);
                if op == Unary::Sign {
                    let some = self.p("setp.gt.f64", &[a, &f64_bits(0.0)]);
                    let some = self.p("or.pred", &[&some, &less]);
                    return self.w("selp.b64", &[&one, a, &some]);
                }
                let whole = self.w("cvt.rzi.f64.f64", &[a]);
                let part = self.w("sub.f64", &[a, &whole]);
                let part = self.w("abs.f64", &[&part]);
                let half = self.p("setp.ge.f64", &[&part, &f64_bits(0.5)]);
                let next = self.w("add.f64", &[&whole, &one]);
                self.w("selp.b64", &[&next, &whole, &half])
            }
        }
    }

    pub(super) fn binary(&mut self, op: Binary, ty: Ty, a: &str, b: &str) -> String {
        match ty {
            Ty::Pred => {
                let op = match op {
                    Binary::Add | Binary::Or | Binary::Maximum => "or.pred",
                    Binary::Multiply | Binary::And | Binary::Minimum => "and.pred",
                    _ => "xor.pred",
                };
                self.p(op, &[a, b])
            }
            Ty::F64 => match op {
                Binary::Add => self.w("add.f64", &[a, b]),
                Binary::Subtract => self.w("sub.f64", &[a, b]),
                Binary::Multiply => self.w("mul.f64", &[a, b]),
                Binary::Divide => self.w("div.rn.f64", &[a, b]),
                // The target's own keep whichever is a number.
                _ => {
                    let first = self.p(if op == Binary::Maximum { "setp.gt.f64" } else { "setp.lt.f64" }, &[a, b]);
                    let none = self.p("setp.neu.f64", &[a, a]);
                    let first = self.p("or.pred", &[&first, &none]);
                    let val = self.w("selp.b64", &[a, b, &first]);
                    // Zeros are alike but for their sign, by which 0 is more than -0.
                    let same = self.p("setp.eq.f64", &[a, b]);
                    let signs = self.w(if op == Binary::Maximum { "and.b64" } else { "or.b64" }, &[a, b]);
                    self.w("selp.b64", &[&signs, &val, &same])
                }
            },
            ty if ty.is_float() => {
                let val = match op {
                    Binary::Add => self.v("add.f32", &[a, b]),
                    Binary::Subtract => self.v("sub.f32", &[a, b]),
                    Binary::Multiply => self.v("mul.f32", &[a, b]),
                    Binary::Divide => self.v("div.full.f32", &[a, b]),
                    Binary::Maximum => return self.v("max.NaN.f32", &[a, b]),
                    Binary::Minimum => return self.v("min.NaN.f32", &[a, b]),
                    Binary::Power => self.power(a, b),
                    _ => self.atan2(a, b),
                };
                self.rounded(ty, val)
            }
            _ => self.integers(op, ty, a, b),
        }
    }

    fn integers(&mut self, op: Binary, ty: Ty, a: &str, b: &str) -> String {
        let wide = Bank::of(ty) == Bank::B64;
        let (bank, bits) = if wide { (Bank::B64, "64") } else { (Bank::B32, "32") };
        let sign = if ty.is_signed() { 's' } else { 'u' };
        let by = |name: &str| format!("{name}.{sign}{bits}");
        let raw = |name: &str| format!("{name}.b{bits}");
        let val = match op {
            Binary::Add => self.op(bank, &format!("add.u{bits}"), &[a, b]),
            Binary::Subtract => self.op(bank, &format!("sub.u{bits}"), &[a, b]),
            Binary::Multiply => self.op(bank, &format!("mul.lo.u{bits}"), &[a, b]),
            Binary::Maximum => return self.op(bank, &by("max"), &[a, b]),
            Binary::Minimum => return self.op(bank, &by("min"), &[a, b]),
            Binary::And => return self.op(bank, &raw("and"), &[a, b]),
            Binary::Or => return self.op(bank, &raw("or"), &[a, b]),
            Binary::Xor => return self.op(bank, &raw("xor"), &[a, b]),
            Binary::Divide | Binary::Remainder => {
                // What the target makes of zero is its own. Here a quotient by it is all ones, and all there was is left.
                let val = self.op(bank, &by(if op == Binary::Divide { "div" } else { "rem" }), &[a, b]);
                let none = self.p(&format!("setp.eq.u{bits}"), &[b, "0"]);
                let instead = if op == Binary::Divide { "-1" } else { a };
                self.op(bank, &raw("selp"), &[instead, &val, &none])
            }
            // Shifts by more than there are bits leave nothing, or only the sign, which is what the target does. Amounts
            // are 32 bits there, and one below zero is more than any.
            _ => {
                let by = if wide {
                    let most = self.w("min.u64", &[b, "64"]);
                    self.v("cvt.u32.u64", &[&most])
                } else {
                    b.into()
                };
                match op {
                    Binary::ShiftLeft => self.op(bank, &raw("shl"), &[a, &by]),
                    Binary::ShiftRightLogical => {
                        let own = match ty {
                            Ty::S8 => self.v("and.b32", &[a, "0xff"]),
                            Ty::S16 => self.v("and.b32", &[a, "0xffff"]),
                            _ => a.into(),
                        };
                        self.op(bank, &format!("shr.u{bits}"), &[&own, &by])
                    }
                    _ => {
                        // Of an unsigned number the highest bit is taken for a sign too.
                        let own = match ty {
                            Ty::U8 => self.wrapped(Ty::S8, a.into()),
                            Ty::U16 => self.wrapped(Ty::S16, a.into()),
                            _ => a.into(),
                        };
                        self.op(bank, &format!("shr.s{bits}"), &[&own, &by])
                    }
                }
            }
        };
        self.wrapped(ty, val)
    }

    /// By 64-bit logarithms, whose products with an exponent keep all digits a 32-bit number has.
    fn power(&mut self, a: &str, b: &str) -> String {
        let (a, b) = (self.w("cvt.f64.f32", &[a]), self.w("cvt.f64.f32", &[b]));
        let size = self.w("abs.f64", &[&a]);
        let log = self.log_f64(&size);
        let log = self.w("mul.f64", &[&log, &b]);
        let val = self.exp_f64(&log);
        // Of a negative number only whole powers are numbers, and those that are odd are negative.
        let whole = self.w("cvt.rni.f64.f64", &[&b]);
        let part = self.p("setp.neu.f64", &[&whole, &b]);
        let half = self.w("mul.f64", &[&b, &f64_bits(0.5)]);
        let even = self.w("cvt.rni.f64.f64", &[&half]);
        let odd = self.p("setp.neu.f64", &[&even, &half]);
        let not_part = self.p("not.pred", &[&part]);
        let odd = self.p("and.pred", &[&odd, &not_part]);
        let sign = self.w("and.b64", &[&a, "0x8000000000000000"]);
        let signed = self.w("or.b64", &[&val, &sign]);
        let val = self.w("selp.b64", &[&signed, &val, &odd]);
        let less = self.p("setp.lt.f64", &[&a, &f64_bits(0.0)]);
        let bounded = self.p("setp.lt.f64", &[&size, &f64_bits(f64::INFINITY)]);
        let less = self.p("and.pred", &[&less, &bounded]);
        let none = self.p("and.pred", &[&less, &part]);
        let val = self.w("selp.b64", &[&f64_bits(f64::NAN), &val, &none]);
        // Anything to the power 0 is 1, and so is 1 to any power, and -1 to an infinite one.
        let one = self.p("setp.eq.f64", &[&b, &f64_bits(0.0)]);
        let own = self.p("setp.eq.f64", &[&a, &f64_bits(1.0)]);
        let one = self.p("or.pred", &[&one, &own]);
        let unit = self.p("setp.eq.f64", &[&size, &f64_bits(1.0)]);
        let far = self.w("abs.f64", &[&b]);
        let far = self.p("setp.eq.f64", &[&far, &f64_bits(f64::INFINITY)]);
        let far = self.p("and.pred", &[&unit, &far]);
        let one = self.p("or.pred", &[&one, &far]);
        let val = self.w("selp.b64", &[&f64_bits(1.0), &val, &one]);
        self.v("cvt.rn.f32.f64", &[&val])
    }

    /// The angle of the point `(b, a)`.
    fn atan2(&mut self, a: &str, b: &str) -> String {
        use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};
        let (y, x) = (self.w("cvt.f64.f32", &[a]), self.w("cvt.f64.f32", &[b]));
        let (high, wide) = (self.w("abs.f64", &[&y]), self.w("abs.f64", &[&x]));
        let steep = self.p("setp.gt.f64", &[&high, &wide]);
        let (less, more) =
            (self.w("selp.b64", &[&wide, &high, &steep]), self.w("selp.b64", &[&high, &wide, &steep]));
        // The slope is from 0 to 1: 0 of nothing by nothing, and 1 of infinities alike.
        let slope = self.w("div.rn.f64", &[&less, &more]);
        let nothing = self.p("setp.eq.f64", &[&more, &f64_bits(0.0)]);
        let slope = self.w("selp.b64", &[&f64_bits(0.0), &slope, &nothing]);
        let endless = self.p("setp.eq.f64", &[&less, &f64_bits(f64::INFINITY)]);
        let slope = self.w("selp.b64", &[&f64_bits(1.0), &slope, &endless]);
        // Past an eighth of a half turn, the angle from a quarter of one is less.
        let past = self.p("setp.gt.f64", &[&slope, &f64_bits(0.414_213_562_373_095)]);
        let (over, under) =
            (self.w("sub.f64", &[&slope, &f64_bits(1.0)]), self.w("add.f64", &[&slope, &f64_bits(1.0)]));
        let turned = self.w("div.rn.f64", &[&over, &under]);
        let of = self.w("selp.b64", &[&turned, &slope, &past]);
        let from = self.w("selp.b64", &[&f64_bits(FRAC_PI_4), &f64_bits(0.0), &past]);
        let square = self.w("mul.f64", &[&of, &of]);
        let term = |nth: u32| {
            let size = 1.0 / f64::from(2 * nth + 1);
            if nth.is_multiple_of(2) { size } else { -size }
        };
        let series: Vec<f64> = (0..13).rev().map(term).collect();
        let angle = self.polynomial(true, &square, &series);
        let angle = self.w("fma.rn.f64", &[&angle, &of, &from]);
        let other = self.w("sub.f64", &[&f64_bits(FRAC_PI_2), &angle]);
        let angle = self.w("selp.b64", &[&other, &angle, &steep]);
        // By the sign bit, since -0 is on the other side too.
        let behind = self.p("setp.lt.s64", &[&x, "0"]);
        let other = self.w("sub.f64", &[&f64_bits(PI), &angle]);
        let angle = self.w("selp.b64", &[&other, &angle, &behind]);
        let sign = self.w("and.b64", &[&y, "0x8000000000000000"]);
        let angle = self.w("or.b64", &[&angle, &sign]);
        let sum = self.w("add.f64", &[&x, &y]);
        let none = self.p("setp.neu.f64", &[&high, &high]);
        let other = self.p("setp.neu.f64", &[&wide, &wide]);
        let none = self.p("or.pred", &[&none, &other]);
        let angle = self.w("selp.b64", &[&sum, &angle, &none]);
        self.v("cvt.rn.f32.f64", &[&angle])
    }

    pub(super) fn fma(&mut self, ty: Ty, a: &str, b: &str, c: &str) -> String {
        match ty {
            Ty::F64 => return self.w("fma.rn.f64", &[a, b, c]),
            Ty::F32 => return self.v("fma.rn.f32", &[a, b, c]),
            _ => {}
        }
        // The product has all its digits in 64 bits. The sum may not, and is made odd where it does not.
        let [a, b, c] = [a, b, c].map(|val| self.w("cvt.f64.f32", &[val]));
        let product = self.w("mul.f64", &[&a, &b]);
        let sum = self.w("add.f64", &[&product, &c]);
        let of_c = self.w("sub.f64", &[&sum, &product]);
        let of_product = self.w("sub.f64", &[&sum, &of_c]);
        let (rest, more) = (self.w("sub.f64", &[&product, &of_product]), self.w("sub.f64", &[&c, &of_c]));
        let lost = self.w("add.f64", &[&rest, &more]);
        let size = self.w("abs.f64", &[&lost]);
        let some = self.p("setp.gt.f64", &[&size, &f64_bits(0.0)]);
        let last = self.w("and.b64", &[&sum, "1"]);
        let even = self.p("setp.eq.u64", &[&last, "0"]);
        let signs = self.w("xor.b64", &[&lost, &sum]);
        let against = self.p("setp.lt.s64", &[&signs, "0"]);
        let (less, more) = (self.w("sub.u64", &[&sum, "1"]), self.w("add.u64", &[&sum, "1"]));
        let next = self.w("selp.b64", &[&less, &more, &against]);
        let moves = self.p("and.pred", &[&some, &even]);
        let val = self.w("selp.b64", &[&next, &sum, &moves]);
        self.convert(Ty::F64, ty, &val)
    }

    pub(super) fn compare(&mut self, op: Compare, ty: Ty, a: &str, b: &str) -> String {
        let name = match op {
            Compare::Eq => "eq",
            Compare::Ne => "ne",
            Compare::Ge => "ge",
            Compare::Gt => "gt",
            Compare::Le => "le",
            Compare::Lt => "lt",
        };
        let kind = match ty {
            Ty::Pred => {
                let [a, b] = [a, b].map(|pred| self.v("selp.b32", &["1", "0", pred]));
                return self.p(&format!("setp.{name}.u32"), &[&a, &b]);
            }
            Ty::F64 => "f64",
            ty if ty.is_float() => "f32",
            Ty::S64 if !matches!(op, Compare::Eq | Compare::Ne) => "s64",
            Ty::S64 | Ty::U64 => "u64",
            ty if ty.is_signed() && !matches!(op, Compare::Eq | Compare::Ne) => "s32",
            _ => "u32",
        };
        // What is no number is unlike everything, itself included.
        let name = if ty.is_float() && op == Compare::Ne { "neu" } else { name };
        self.p(&format!("setp.{name}.{kind}"), &[a, b])
    }

    pub(super) fn convert(&mut self, from: Ty, to: Ty, a: &str) -> String {
        if from == to {
            return a.into();
        }
        let (wide, far) = (Bank::of(from) == Bank::B64, Bank::of(to) == Bank::B64);
        match (from, to) {
            (Ty::Pred, _) if to.is_float() || !far => {
                let one = match to {
                    Ty::F64 => return self.w("selp.b64", &[&f64_bits(1.0), &f64_bits(0.0), a]),
                    to if to.is_float() => f32_bits(1.0),
                    _ => String::from("1"),
                };
                self.v("selp.b32", &[&one, "0", a])
            }
            (Ty::Pred, _) => self.w("selp.b64", &["1", "0", a]),
            (_, Ty::Pred) => {
                let zero = self.constant(from, 0);
                self.compare(Compare::Ne, from, a, &zero)
            }
            (Ty::F64, Ty::F32) => self.v("cvt.rn.f32.f64", &[a]),
            (Ty::F64, _) if to.is_float() => {
                let low = self.v("cvt.rz.f32.f64", &[a]);
                let back = self.w("cvt.f64.f32", &[&low]);
                let cut = self.p("setp.neu.f64", &[&back, a]);
                let val = self.odd(&low, &cut);
                self.rounded(to, val)
            }
            (_, Ty::F64) if from.is_float() => self.w("cvt.f64.f32", &[a]),
            _ if from.is_float() && to.is_float() => self.rounded(to, a.into()),
            _ if to.is_float() => {
                let kind = format!("{}{}", if from.is_signed() { 's' } else { 'u' }, if wide { 64 } else { 32 });
                if to == Ty::F64 {
                    return self.w(&format!("cvt.rn.f64.{kind}"), &[a]);
                }
                // Those of 16 bits or fewer have no more digits than a 32-bit float.
                if to == Ty::F32 || from.bytes() < 4 {
                    let val = self.v(&format!("cvt.rn.f32.{kind}"), &[a]);
                    return self.rounded(to, val);
                }
                let low = self.v(&format!("cvt.rz.f32.{kind}"), &[a]);
                let (bank, bits) = if wide { (Bank::B64, 64) } else { (Bank::B32, 32) };
                let back = self.op(bank, &format!("cvt.rzi.{kind}.f32"), &[&low]);
                let cut = self.p(&format!("setp.ne.u{bits}"), &[&back, a]);
                let val = self.odd(&low, &cut);
                self.rounded(to, val)
            }
            _ if from.is_float() => {
                let kind = if from == Ty::F64 { "f64" } else { "f32" };
                let sign = if to.is_signed() { 's' } else { 'u' };
                let bank = if far { Bank::B64 } else { Bank::B32 };
                let bits = if far { 64 } else { 32 };
                let val = self.op(bank, &format!("cvt.rzi.{sign}{bits}.{kind}"), &[a]);
                // What is no number comes to 0, which the target has for some types only.
                let none = self.p(&format!("setp.neu.{kind}"), &[a, a]);
                let val = self.op(bank, &format!("selp.b{bits}"), &["0", &val, &none]);
                // The nearest there is, as the target has it for 32 and 64 bits.
                let (low, high): (i64, i64) = match to {
                    Ty::S8 => (i8::MIN.into(), i8::MAX.into()),
                    Ty::S16 => (i16::MIN.into(), i16::MAX.into()),
                    Ty::U8 => (0, u8::MAX.into()),
                    Ty::U16 => (0, u16::MAX.into()),
                    _ => return val,
                };
                let val = self.v(&format!("max.{sign}32"), &[&val, &low.to_string()]);
                self.v(&format!("min.{sign}32"), &[&val, &high.to_string()])
            }
            _ if far && !wide => self.w(if from.is_signed() { "cvt.s64.s32" } else { "cvt.u64.u32" }, &[a]),
            _ if far => a.into(),
            _ => {
                let low = if wide { self.v("cvt.u32.u64", &[a]) } else { a.into() };
                self.wrapped(to, low)
            }
        }
    }

    /// `a` as another type of as many bytes, neither of them a float of 16 bits.
    pub(super) fn bitcast(&mut self, from: Ty, to: Ty, a: &str) -> String {
        match (from, to) {
            _ if from == to || from.bytes() >= 4 => a.into(),
            (Ty::Pred, _) => self.v("selp.b32", &["1", "0", a]),
            (_, Ty::Pred) => self.p("setp.ne.u32", &[a, "0"]),
            _ => self.wrapped(to, a.into()),
        }
    }

    /// The integer of type `to` whose 16 bits are `half`.
    pub(super) fn unsigned(&mut self, to: Ty, half: &str) -> String {
        let bits = self.v("cvt.u32.u16", &[half]);
        self.wrapped(to, bits)
    }
}

#[cfg(test)]
mod tests {
    use super::widened;

    #[test]
    fn halves_widen_to_what_they_are() {
        let float = |bits| f32::from_bits(widened(bits));
        assert_eq!([0x3c00, 0xc000, 0x7bff, 0x0400].map(float), [1.0, -2.0, 65504.0, 2f32.powi(-14)]);
        assert_eq!([0x0001, 0x03ff, 0x8000].map(float), [2f32.powi(-24), 1023.0 * 2f32.powi(-24), 0.0]);
        assert_eq!([0x7c00, 0xfc00].map(float), [f32::INFINITY, f32::NEG_INFINITY]);
        assert!(float(0x7e00).is_nan());
    }
}
