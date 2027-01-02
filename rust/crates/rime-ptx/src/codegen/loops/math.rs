//! Numbers in registers, and what is computed of them.
//!
//! Integers of 32 bits or fewer are in 32-bit registers, extended by their sign or by zeros. Floats of 16 bits are
//! computed in 32 and rounded after each operation, as StableHLO has it. That is the nearest number of 16 bits, since
//! 32-bit sums, products, quotients and roots have more than twice as many digits. What comes from more digits than 32
//! bits have is rounded once too, by way of [`Writer::odd`].
//!
//! What the target has no exact instruction for comes from its approximations where they are as good as the numbers'
//! own rounding, and otherwise from 64-bit arithmetic, which is slower but as good for every argument. The sine, cosine
//! and tangent of 32-bit floats are within the units in the last place that CUDA's own are, by 32-bit arithmetic but
//! for arguments so large that only 64 bits find how many quarters of a turn they are. Functions of 64-bit floats are
//! within a few units in the last place.

use super::{Binary, Compare, Ty, Unary};
use crate::codegen::inst::{Guard, PtxInst, PtxStmt, parse_ptx_body};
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

/// PTX instruction names and bank shared across F32 (`!wide`) and F64 (`wide`) math helpers.
struct FloatOps {
    bank: Bank,
    wide: bool,
    abs: &'static str,
    add: &'static str,
    sub: &'static str,
    mul: &'static str,
    neg: &'static str,
    fma: &'static str,
    div: &'static str,
    rni: &'static str,
    mov: &'static str,
    eq: &'static str,
    neu: &'static str,
    lt: &'static str,
    gt: &'static str,
    ge: &'static str,
    lt_s: &'static str,
    sel: &'static str,
    and: &'static str,
    or: &'static str,
    xor: &'static str,
    sign_mask: &'static str,
}

impl FloatOps {
    const F32: Self = Self {
        bank: Bank::B32,
        wide: false,
        abs: "abs.f32",
        add: "add.f32",
        sub: "sub.f32",
        mul: "mul.f32",
        neg: "neg.f32",
        fma: "fma.rn.f32",
        div: "div.rn.f32",
        rni: "cvt.rni.f32.f32",
        mov: "mov.b32",
        eq: "setp.eq.f32",
        neu: "setp.neu.f32",
        lt: "setp.lt.f32",
        gt: "setp.gt.f32",
        ge: "setp.ge.f32",
        lt_s: "setp.lt.s32",
        sel: "selp.b32",
        and: "and.b32",
        or: "or.b32",
        xor: "xor.b32",
        sign_mask: "0x80000000",
    };

    const F64: Self = Self {
        bank: Bank::B64,
        wide: true,
        abs: "abs.f64",
        add: "add.f64",
        sub: "sub.f64",
        mul: "mul.f64",
        neg: "neg.f64",
        fma: "fma.rn.f64",
        div: "div.rn.f64",
        rni: "cvt.rni.f64.f64",
        mov: "mov.b64",
        eq: "setp.eq.f64",
        neu: "setp.neu.f64",
        lt: "setp.lt.f64",
        gt: "setp.gt.f64",
        ge: "setp.ge.f64",
        lt_s: "setp.lt.s64",
        sel: "selp.b64",
        and: "and.b64",
        or: "or.b64",
        xor: "xor.b64",
        sign_mask: "0x8000000000000000",
    };

    const fn of(wide: bool) -> &'static Self {
        if wide { &Self::F64 } else { &Self::F32 }
    }

    fn bits(&self, val: f64) -> String {
        if self.wide { f64_bits(val) } else { f32_bits(val as f32) }
    }
}

/// Statements, and the registers and labels they use.
#[derive(Default)]
pub(super) struct Writer {
    statements: Vec<PtxStmt>,
    pending: Vec<String>,
    defect: Option<String>,
    used: [u32; Bank::ALL.len()],
    labels: u32,
    fp4_pairs: bool,
    bytes: u32,
}

fn f32_bits(val: f32) -> String {
    format!("0f{:08x}", val.to_bits())
}

fn f64_bits(val: f64) -> String {
    format!("0d{:016x}", val.to_bits())
}

/// What `ln(2)`, and what half of pi, have more than the 64-bit floats nearest to them.
const LN_2_REST: f64 = 2.319_046_813_846_299_6e-17;
const FRAC_PI_2_REST: f64 = 6.123_233_995_736_766e-17;

/// The binary digits of `2 / pi`, after as many zeros as a word has.
const TWO_OVER_PI: [u64; 20] = [
    0,
    0xa2f9_836e_4e44_1529,
    0xfc27_57d1_f534_ddc0,
    0xdb62_9599_3c43_9041,
    0xfe51_63ab_debb_c561,
    0xb724_6e3a_424d_d2e0,
    0x0649_2eea_09d1_921c,
    0xfe1d_eb1c_b129_a73e,
    0xe882_35f5_2ebb_4484,
    0xe99c_7026_b45f_7e41,
    0x3991_d639_8353_39f4,
    0x9c84_5f8b_bdf9_283b,
    0x1ff8_97ff_de05_980f,
    0xef2f_118b_5a0a_6d1f,
    0x6d36_7ecf_27cb_09b7,
    0x4f46_3f66_9e5f_ea2d,
    0x7527_bac7_ebe5_f17b,
    0x3d07_39f7_8a52_92ea,
    0x6bfb_5fb1_1f8d_5d08,
    0x5603_3046_fc7b_6bab,
];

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
    pub(super) fn new(target: super::TargetSm) -> Self {
        let fp4_pairs = matches!(target.compute_capability(), Some((major, _)) if major >= 10);
        Self { fp4_pairs, ..Self::default() }
    }

    /// Byte registers exist only at a packed conversion. Elsewhere a code is in the low four bits of a word.
    fn byte(&mut self) -> String {
        let name = format!("%q{}", self.bytes);
        self.bytes += 1;
        name
    }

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
        let bytes = (self.bytes != 0).then(|| PtxRegDecl::bank(PtxType::B8, "%q", self.bytes));
        used.map(|(bank, count)| PtxRegDecl::bank(bank.ty(), bank.prefix(), count)).chain(bytes).collect()
    }

    pub(super) fn put(&mut self, statement: String) {
        self.pending.push(statement);
    }

    fn flush(&mut self) {
        if !self.pending.is_empty() {
            match parse_ptx_body(&self.pending) {
                Ok(ops) => self.statements.extend(ops),
                Err(why) => { self.defect.get_or_insert(why); }
            }
            self.pending.clear();
        }
    }

    pub(super) fn finish(mut self) -> Result<Vec<PtxStmt>, String> {
        self.flush();
        self.defect.map_or(Ok(self.statements), Err)
    }

    pub(super) fn position(&mut self) -> usize {
        self.flush();
        self.statements.len()
    }

    pub(super) fn mark_label(&mut self, name: &str) {
        self.flush();
        self.statements.push(PtxStmt::Label(name.to_owned()));
    }

    pub(super) fn instruction(&mut self, inst: PtxInst) {
        self.flush();
        self.statements.push(PtxStmt::Op { guard: None, inst });
    }

    pub(super) fn guarded(&mut self, pred: &str, inst: PtxInst) {
        self.flush();
        let guard = Some(Guard { pred: pred.into(), negated: false });
        self.statements.push(PtxStmt::Op { guard, inst });
    }

    pub(super) fn branch(&mut self, target: &str, predicate: Option<(&str, bool)>) {
        let at = self.position();
        self.branch_at(at, target, predicate);
    }

    pub(super) fn branch_at(&mut self, at: usize, target: &str, predicate: Option<(&str, bool)>) {
        let guard = predicate.map(|(name, negated)| Guard { pred: name.into(), negated });
        let inst = PtxInst::Bra { target: target.to_owned() };
        self.statements.insert(at, PtxStmt::Op { guard, inst });
    }

    pub(super) fn move_before(&mut self, start: usize, first: usize) {
        self.flush();
        self.statements[first..].rotate_left(start - first);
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
            Ty::E2m1 => low & 15,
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
            Ty::E2m1 => self.v("and.b32", &[&val, "15"]),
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

    /// E2M1 to F32. Below one the only magnitudes are zero and a half. Every other code needs only
    /// a change of bias and a shift of its one fraction bit. The sign is independent, even on zero.
    fn decode_fp4(&mut self, code: &str) -> String {
        if self.fp4_pairs {
            let bytes = [(); 4].map(|()| self.byte());
            self.put(format!("mov.b32 {{{}}}, {code};", bytes.join(", ")));
            let pair = self.v("cvt.rn.f16x2.e2m1x2", &[&bytes[0]]);
            let [lo, hi] = [(); 2].map(|()| self.reg(Bank::B16));
            self.put(format!("mov.b32 {{{lo}, {hi}}}, {pair};"));
            return self.widen(Ty::F16, &lo);
        }
        let mag = self.v("and.b32", &[code, "7"]);
        let small = self.p("setp.lt.u32", &[&mag, "2"]);
        let sub = self.v("mul.lo.u32", &[&mag, "0x3f000000"]);
        let biased = self.v("add.u32", &[&mag, "252"]);
        let normal = self.v("shl.b32", &[&biased, "22"]);
        let bits = self.v("selp.b32", &[&sub, &normal, &small]);
        let sign = self.v("and.b32", &[code, "8"]);
        let sign = self.v("shl.b32", &[&sign, "28"]);
        self.v("or.b32", &[&bits, &sign])
    }

    /// Round once to nearest even and saturate. Adding 2^22 puts the low bit of F32 at one half,
    /// exactly the spacing below one. Above it, round the magnitude at bit 22 before changing bias.
    fn encode_fp4(&mut self, x: &str) -> String {
        if self.fp4_pairs {
            let pair = self.byte();
            self.put(format!("cvt.rn.satfinite.e2m1x2.f32 {pair}, {x}, {x};"));
            let word = self.v("mov.b32", &[&format!("{{{pair}, {pair}, {pair}, {pair}}}")]);
            return self.wrapped(Ty::E2m1, word);
        }
        let abs = self.v("abs.f32", &[x]);
        let mag = self.v("min.f32", &[&abs, &f32_bits(6.)]);
        let small = self.p("setp.lt.f32", &[&mag, &f32_bits(1.)]);
        let sub = self.v("add.f32", &[&mag, &f32_bits(4194304.)]);
        let sub = self.v("and.b32", &[&sub, "3"]);
        let high = self.v("shr.u32", &[&mag, "22"]);
        let odd = self.v("and.b32", &[&high, "1"]);
        let rounded = self.v("add.u32", &[&mag, "0x1fffff"]);
        let rounded = self.v("add.u32", &[&rounded, &odd]);
        let normal = self.v("shr.u32", &[&rounded, "22"]);
        let normal = self.v("sub.u32", &[&normal, "252"]);
        let code = self.v("selp.b32", &[&sub, &normal, &small]);
        let sign = self.v("shr.u32", &[x, "28"]);
        let sign = self.v("and.b32", &[&sign, "8"]);
        let nan = self.p("setp.neu.f32", &[x, x]);
        let sign = self.v("selp.b32", &["0", &sign, &nan]);
        self.v("or.b32", &[&code, &sign])
    }

    /// The nearest number that `ty` has to a 32-bit float.
    fn rounded(&mut self, ty: Ty, val: String) -> String {
        if ty == Ty::E2m1 {
            return self.encode_fp4(&val);
        }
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

    /// Packs two 32-bit floats `(lo, hi)` into one 32-bit word of two rounded 16-bit floats
    /// (`d[15:0] = lo`, `d[31:16] = hi`).
    pub(super) fn narrow_pair(&mut self, ty: Ty, lo: &str, hi: &str) -> String {
        self.v(if ty == Ty::Bf16 { "cvt.rn.bf16x2.f32" } else { "cvt.rn.f16x2.f32" }, &[hi, lo])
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
        if ty == Ty::E2m1 {
            return match op {
                Unary::Abs => self.v("and.b32", &[a, "7"]),
                Unary::Negate => self.v("xor.b32", &[a, "8"]),
                Unary::IsFinite => self.constant(Ty::Pred, 1),
                _ => {
                    let x = self.decode_fp4(a);
                    let y = self.unary_f32(op, Ty::F32, &x);
                    self.encode_fp4(&y)
                }
            };
        }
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
        let half = matches!(ty, Ty::Bf16 | Ty::F16);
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
            Unary::Sqrt => self.v(if half { "sqrt.approx.f32" } else { "sqrt.rn.f32" }, &[a]),
            Unary::Rsqrt => self.v("rsqrt.approx.f32", &[a]),
            Unary::Exp => self.exp_for(ty, a),
            Unary::Exp2 if half => self.v("ex2.approx.f32", &[a]),
            Unary::Exp2 => self.exp2(a),
            Unary::Logistic => {
                // Compute `e = exp(-|a|) <= 1` so `exp` never overflows on negative inputs
                // (preserving subnormal outputs like `sigmoid(-90) ≈ 8.194e-40` in F32 and BF16).
                let abs = self.v("abs.f32", &[a]);
                let minus = self.v("neg.f32", &[&abs]);
                let exp = self.exp_for(ty, &minus);
                let sum = self.v("add.f32", &[&exp, &f32_bits(1.0)]);
                let rcp = self.v("rcp.approx.f32", &[&sum]);
                let neg_val = self.v("mul.f32", &[&exp, &rcp]);
                let is_neg = self.p("setp.lt.f32", &[a, &f32_bits(0.0)]);
                self.v("selp.b32", &[&neg_val, &rcp, &is_neg])
            }
            Unary::Tanh => self.v("tanh.approx.f32", &[a]),
            Unary::Log if half => {
                let lg2 = self.v("lg2.approx.f32", &[a]);
                self.v("mul.f32", &[&lg2, &f32_bits(std::f32::consts::LN_2)])
            }
            Unary::Log => self.log(false, a, false),
            Unary::Log2 if half => self.v("lg2.approx.f32", &[a]),
            Unary::Log2 => self.log(false, a, true),
            Unary::LogPlusOne => self.log_plus_one_f32(a),
            Unary::ExpMinusOne => self.exp_less_one_f32(a),
            Unary::Sine | Unary::Cosine | Unary::Tan => self.waves_f32(op, ty, a),
            Unary::Cbrt => self.cbrt_f32(a),
            _ => unreachable!("handled above"),
        }
    }

    /// Pure-F32 cube root (`<= 1 ULP` across normals, subnormals, and edges; zero FP64 instructions).
    fn cbrt_f32(&mut self, a: &str) -> String {
        let whole = self.v("abs.f32", &[a]);
        // Scale subnormals and tiny normals (`< 2^-80`) by `2^48` (result scaled by `2^-16`) so
        // `y^2`, `sq_lo`, and the FMA residual `y^3 - size` remain strictly normal.
        let small = self.p("setp.lt.f32", &[&whole, &f32_bits(2f32.powi(-80))]);
        let larger = self.v("mul.f32", &[&whole, &f32_bits(2f32.powi(48))]);
        let size = self.v("selp.b32", &[&larger, &whole, &small]);
        let scale = self.v("selp.b32", &[&f32_bits(2f32.powi(-16)), &f32_bits(1.0), &small]);

        let lg = self.v("lg2.approx.f32", &[&size]);
        let third = self.v("mul.f32", &[&lg, &f32_bits(1.0 / 3.0)]);
        let y = self.v("ex2.approx.f32", &[&third]);

        // One Newton step with FMA TwoProd residual `y^3 - size` (~42 bits accurate -> <= 1 ULP).
        let sq_hi = self.v("mul.f32", &[&y, &y]);
        let neg_sq_hi = self.v("neg.f32", &[&sq_hi]);
        let sq_lo = self.v("fma.rn.f32", &[&y, &y, &neg_sq_hi]);
        let neg_size = self.v("neg.f32", &[&size]);
        let r1 = self.v("fma.rn.f32", &[&sq_hi, &y, &neg_size]);
        let residual = self.v("fma.rn.f32", &[&sq_lo, &y, &r1]);
        let slope = self.v("mul.f32", &[&sq_hi, &f32_bits(3.0)]);
        let step = self.v("div.approx.f32", &[&residual, &slope]);
        let root = self.v("sub.f32", &[&y, &step]);
        let root = self.v("mul.f32", &[&root, &scale]);

        let pos = self.p("setp.gt.f32", &[&whole, &f32_bits(0.0)]);
        let bounded = self.p("setp.lt.f32", &[&whole, &f32_bits(f32::INFINITY)]);
        let finite_pos = self.p("and.pred", &[&pos, &bounded]);
        let val = self.v("selp.b32", &[&root, &whole, &finite_pos]);
        self.with_sign_in(&FloatOps::F32, &val, a)
    }

    /// Cody-Waite range reduction `a = count * ln(2) + r` (`|r| <= ln(2)/2`) + degree-7 Horner
    /// evaluation of `e^r - 1`, optionally adding a low-order residual `extra` into `r`.
    fn exp_f32_reduced_em1(
        &mut self,
        a: &str,
        bounds: (f32, f32),
        extra: Option<&str>,
    ) -> (String, String) {
        const LN2_HI: f32 = 0.693_145_75;
        const LN2_LO: f32 = (std::f64::consts::LN_2 - LN2_HI as f64) as f32;
        const SERIES: [f64; 6] = [
            1.0 / 5040.0,
            1.0 / 720.0,
            1.0 / 120.0,
            1.0 / 24.0,
            1.0 / 6.0,
            0.5,
        ];
        let of = self.v("max.NaN.f32", &[a, &f32_bits(bounds.0)]);
        let of = self.v("min.NaN.f32", &[&of, &f32_bits(bounds.1)]);
        let count = self.v("mul.f32", &[&of, &f32_bits(std::f32::consts::LOG2_E)]);
        let count = self.v("cvt.rni.f32.f32", &[&count]);
        let r = self.v("fma.rn.f32", &[&count, &f32_bits(-LN2_HI), &of]);
        let r = self.v("fma.rn.f32", &[&count, &f32_bits(-LN2_LO), &r]);
        let r = match extra {
            Some(lo) => self.v("add.f32", &[&r, lo]),
            None => r,
        };
        let poly = self.polynomial(false, &r, &SERIES);
        let r2 = self.v("mul.f32", &[&r, &r]);
        let em1_r = self.v("fma.rn.f32", &[&poly, &r2, &r]);
        (count, em1_r)
    }

    /// Pure-F32 `e^a - 1` (verified `<= 1 ULP` across sampled domain and edge tests) with zero FP64 ops.
    /// Reduces `a = n ln(2) + r` (`|r| <= ln(2)/2`), evaluates a degree-7 Horner series for
    /// `expm1(r)`, and reconstructs `2^n * expm1(r) + (2^n - 1)` using exact IEEE bit powers.
    fn exp_less_one_f32(&mut self, a: &str) -> String {
        // Clamp finite inputs to [-18, 89] while propagating NaN: below -18, e^a < 0.26 ULP(1);
        // above 88.723, e^a overflows to +inf cleanly via the split power-of-two scaling below.
        let (count, em1_r) = self.exp_f32_reduced_em1(a, (-18.0, 89.0), None);

        let n = self.v("cvt.rzi.s32.f32", &[&count]);
        // Path 1 (`-26 <= n <= 24`): `2^n` and `2^n - 1` are exact in F32 (clamp `n <= 126` so
        // unused lanes never shift into NaN exponent bits).
        let n_mid = self.v("min.s32", &[&n, "126"]);
        let exp_bits = self.v("add.u32", &[&n_mid, "127"]);
        let scale = self.v("shl.b32", &[&exp_bits, "23"]);
        let scale_m1 = self.v("sub.f32", &[&scale, &f32_bits(1.0)]);
        let mid = self.v("fma.rn.f32", &[&scale, &em1_r, &scale_m1]);

        // Path 2 (`25 <= n <= 128`): split `2^n = 2^half * 2^other` so `n = 128` never overflows
        // before multiplying by `e^r < 1`, then subtract 1.0 (exact at `n = 25`).
        let e_r = self.v("add.f32", &[&em1_r, &f32_bits(1.0)]);
        let big = self.scale_pow2_split(&e_r, &n);
        let big = self.v("sub.f32", &[&big, &f32_bits(1.0)]);

        let is_big = self.p("setp.ge.s32", &[&n, "25"]);
        let val = self.v("selp.b32", &[&big, &mid, &is_big]);
        let is_zero_n = self.p("setp.eq.s32", &[&n, "0"]);
        let val = self.v("selp.b32", &[&em1_r, &val, &is_zero_n]);
        // Preserve ±0.0 sign and subnormal precision for `|a| < 2^-24`.
        let size = self.v("abs.f32", &[a]);
        let tiny = self.p("setp.lt.f32", &[&size, &f32_bits(5.960_464_5e-8)]);
        let val = self.v("selp.b32", &[a, &val, &tiny]);
        let neg_large = self.p("setp.le.f32", &[a, &f32_bits(-18.0)]);
        self.v("selp.b32", &[&f32_bits(-1.0), &val, &neg_large])
    }

    /// Pure-F32 `ln(1 + a)` (verified `<= 1 ULP` across sampled domain and edge tests) with zero FP64 ops.
    /// Shares one `div.rn.f32` and odd `2*atanh(t)` series between the direct near-zero region
    /// `1 + a in [sqrt(0.5), sqrt(2)]` and the FastTwoSum-compensated range-reduced region outside it.
    fn log_plus_one_f32(&mut self, a: &str) -> String {
        const LN2_HI: f32 = 0.693_145_75;
        const LN2_LO: f32 = 1.428_606_8e-6;
        const SERIES: [f64; 4] = [2.0 / 9.0, 2.0 / 7.0, 2.0 / 5.0, 2.0 / 3.0];

        let u = self.v("add.f32", &[a, &f32_bits(1.0)]);
        // Exact FastTwoSum rounding error `c = (1 + a) - u` for `u` outside `[sqrt(0.5), sqrt(2)]`.
        let big_a = self.p("setp.ge.f32", &[a, &f32_bits(1.0)]);
        let u_minus_a = self.v("sub.f32", &[&u, a]);
        let c_big = self.v("sub.f32", &[&f32_bits(1.0), &u_minus_a]);
        let u_minus_1 = self.v("sub.f32", &[&u, &f32_bits(1.0)]);
        let c_small = self.v("sub.f32", &[a, &u_minus_1]);
        let c = self.v("selp.b32", &[&c_big, &c_small, &big_a]);
        let inv_u = self.v("rcp.approx.f32", &[&u]);
        let c_corr_far = self.v("mul.f32", &[&c, &inv_u]);

        let [count_far, part] = self.parts(false, &u);
        let over_far = self.v("sub.f32", &[&part, &f32_bits(1.0)]);
        let under_far = self.v("add.f32", &[&part, &f32_bits(1.0)]);
        let under_near = self.v("add.f32", &[a, &f32_bits(2.0)]);

        // Direct `2*atanh(a / (2 + a))` when `1 + a in [sqrt(0.5), sqrt(2)]`, avoiding `1 + a` cancellation.
        let ge_lo = self.p("setp.ge.f32", &[a, &f32_bits(-0.292_893_23)]);
        let le_hi = self.p("setp.le.f32", &[a, &f32_bits(0.414_213_57)]);
        let is_near = self.p("and.pred", &[&ge_lo, &le_hi]);

        let over = self.v("selp.b32", &[a, &over_far, &is_near]);
        let under = self.v("selp.b32", &[&under_near, &under_far, &is_near]);
        let count = self.v("selp.b32", &[&f32_bits(0.0), &count_far, &is_near]);
        let c_corr = self.v("selp.b32", &[&f32_bits(0.0), &c_corr_far, &is_near]);

        let ratio = self.v("div.rn.f32", &[&over, &under]);
        let sq = self.v("mul.f32", &[&ratio, &ratio]);
        let poly = self.polynomial(false, &sq, &SERIES);
        let series = self.v("mul.f32", &[&poly, &sq]);
        // `2 * ratio + series * ratio = over - ratio * (over - series)`.
        let bent = self.v("sub.f32", &[&over, &series]);
        let bent = self.v("mul.f32", &[&ratio, &bent]);
        let tail = self.v("fma.rn.f32", &[&count, &f32_bits(LN2_LO), &c_corr]);
        let tail = self.v("sub.f32", &[&tail, &bent]);
        // Combine `count * LN2_HI + over` first so opposite-sign cancellation at `count = 1` does
        // not double the rounding error of `tail`.
        let hi = self.v("fma.rn.f32", &[&count, &f32_bits(LN2_HI), &over]);
        let val = self.v("add.f32", &[&hi, &tail]);

        // Preserve ±0.0 sign and subnormal precision for `|a| < 2^-24`.
        let size = self.v("abs.f32", &[a]);
        let tiny = self.p("setp.lt.f32", &[&size, &f32_bits(5.960_464_5e-8)]);
        let val = self.v("selp.b32", &[a, &val, &tiny]);
        self.log_edges(false, &u, &val)
    }

    /// `val`, but `of` where that is so small that a series that starts with it has nothing more to say.
    fn unless_tiny(&mut self, of: &str, val: &str) -> String {
        let size = self.w("abs.f64", &[of]);
        let tiny = self.p("setp.lt.f64", &[&size, &f64_bits(1e-9)]);
        self.w("selp.b64", &[of, val, &tiny])
    }

    /// The 64-bit float `size`, which is not less than zero, with the sign of `of`.
    fn with_sign(&mut self, size: &str, of: &str) -> String {
        self.with_sign_in(&FloatOps::F64, size, of)
    }

    /// `size` (`>= 0`) with the sign bit of `of`, at `f`'s width (F32 or F64).
    fn with_sign_in(&mut self, f: &FloatOps, size: &str, of: &str) -> String {
        let sign = self.op(f.bank, f.and, &[of, f.sign_mask]);
        self.op(f.bank, f.or, &[size, &sign])
    }

    /// 1 with the sign of `a`.
    fn signed_one(&mut self, a: &str) -> String {
        let sign = self.v("and.b32", &[a, "0x80000000"]);
        self.v("or.b32", &[&sign, "0x3f800000"])
    }

    /// `e^a` for `ty`: direct `ex2.approx.f32(a * log2(e))` for 16-bit floats (whose ULP is
    /// `>= 2^-10`, hundreds of times coarser than F32 `mul` + `ex2` error), and Cody-Waite
    /// reduction for F32.
    fn exp_for(&mut self, ty: Ty, a: &str) -> String {
        if matches!(ty, Ty::Bf16 | Ty::F16) {
            let scaled = self.v("mul.f32", &[a, &f32_bits(std::f32::consts::LOG2_E)]);
            return self.v("ex2.approx.f32", &[&scaled]);
        }
        self.exp(a)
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
        self.power_of_two(&rest, &count)
    }

    /// `2^a`: of `a` a whole `n` and a rest of less than 1, which the subtraction leaves exact, whose power's
    /// approximation is within 2 units in the last place, and `2^n`, exact.
    fn exp2(&mut self, a: &str) -> String {
        // Past these it is infinite, or zero, and `n` stays one that two powers of 2 make up.
        let a = self.v("max.NaN.f32", &[a, &f32_bits(-160.0)]);
        let a = self.v("min.NaN.f32", &[&a, &f32_bits(144.0)]);
        let count = self.v("cvt.rni.f32.f32", &[&a]);
        let rest = self.v("sub.f32", &[&a, &count]);
        self.power_of_two(&rest, &count)
    }

    /// Multiplies `base` by `2^n` (`-160 <= n <= 144`) via two exact normal IEEE-754 F32 bit-shift
    /// powers (`2^half * 2^other`), avoiding single-step exponent overflow/subnormal loss and SFU
    /// `ex2.approx.f32` instructions.
    fn scale_pow2_split(&mut self, base: &str, n: &str) -> String {
        let half = self.v("shr.s32", &[n, "1"]);
        let other = self.v("sub.u32", &[n, &half]);
        let h_bits = self.v("add.u32", &[&half, "127"]);
        let o_bits = self.v("add.u32", &[&other, "127"]);
        let s1 = self.v("shl.b32", &[&h_bits, "23"]);
        let s2 = self.v("shl.b32", &[&o_bits, "23"]);
        let scaled = self.v("mul.f32", &[base, &s1]);
        self.v("mul.f32", &[&scaled, &s2])
    }

    /// `2^(rest + count)`, of a whole `count` (`-160 <= count <= 144`): one `ex2.approx.f32` on
    /// `rest` scaled by exact bit-shifted `2^half * 2^other` (NaN propagates through `power`).
    fn power_of_two(&mut self, rest: &str, count: &str) -> String {
        let power = self.v("ex2.approx.f32", &[rest]);
        let n = self.v("cvt.rzi.s32.f32", &[count]);
        self.scale_pow2_split(&power, &n)
    }

    /// `a[0] x^n + a[1] x^(n-1) + ...`.
    fn polynomial(&mut self, wide: bool, x: &str, factors: &[f64]) -> String {
        let bits = |val: f64| if wide { f64_bits(val) } else { f32_bits(val as f32) };
        let (bank, mov, fma) =
            if wide { (Bank::B64, "mov.b64", "fma.rn.f64") } else { (Bank::B32, "mov.b32", "fma.rn.f32") };
        let first = self.op(bank, mov, &[&bits(factors[0])]);
        factors[1..].iter().fold(first, |sum, factor| self.op(bank, fma, &[&sum, x, &bits(*factor)]))
    }

    /// `n` and `m` with `x = 2^n m`, where `m` is from the root of a half to that of 2.
    fn parts(&mut self, wide: bool, a: &str) -> [String; 2] {
        // The least normal number, what makes smaller ones normal, the bits of the root of a half, and how many digits
        // are after the first.
        let (least, larger, by, root, digits) = if wide {
            (f64_bits(f64::MIN_POSITIVE), f64_bits(2f64.powi(54)), -54.0, "0x3fe6a09e667f3bcd", "52")
        } else {
            (f32_bits(f32::MIN_POSITIVE), f32_bits(8_388_608.0), -23.0, "0x3f3504f3", "23")
        };
        let bits = |val: f64| if wide { f64_bits(val) } else { f32_bits(val as f32) };
        let (bank, kind) = if wide { (Bank::B64, "64") } else { (Bank::B32, "32") };
        let small = self.p(&format!("setp.lt.f{kind}"), &[a, &least]);
        let larger = self.op(bank, &format!("mul.f{kind}"), &[a, &larger]);
        let normal = self.op(bank, &format!("selp.b{kind}"), &[&larger, a, &small]);
        let less = self.op(bank, &format!("selp.b{kind}"), &[&bits(by), &bits(0.0), &small]);
        let above = self.op(bank, &format!("sub.u{kind}"), &[&normal, root]);
        let count = self.op(bank, &format!("shr.s{kind}"), &[&above, digits]);
        let scale = self.op(bank, &format!("shl.b{kind}"), &[&count, digits]);
        let part = self.op(bank, &format!("sub.u{kind}"), &[&normal, &scale]);
        let count = self.op(bank, &format!("cvt.rn.f{kind}.s{kind}"), &[&count]);
        [self.op(bank, &format!("add.f{kind}"), &[&count, &less]), part]
    }

    /// With `x = 2^n m`, computes `ln(x)` (`!base2`) or `log2(x)` (`base2`, exact `0 ULP` on
    /// powers of two), using `ln(m) = 2 atanh((m - 1) / (m + 1))`.
    fn log(&mut self, wide: bool, a: &str, base2: bool) -> String {
        // ln(2) in two parts, the first with few enough digits that its product with `n` is exact.
        let (terms, high, low) =
            if wide { (10, 0.693_147_180_369_123_8, 1.908_214_929_270_587_7e-10) } else { (4, 0.693_145_75, 1.428_606_8e-6) };
        let bits = |val: f64| if wide { f64_bits(val) } else { f32_bits(val as f32) };
        let (bank, kind) = if wide { (Bank::B64, "f64") } else { (Bank::B32, "f32") };
        let [add, sub, mul, fma] = ["add", "sub", "mul", "fma.rn"].map(|op| format!("{op}.{kind}"));
        let [count, part] = self.parts(wide, a);
        let over = self.op(bank, &sub, &[&part, &bits(1.0)]);
        let under = self.op(bank, &add, &[&part, &bits(1.0)]);
        let ratio = self.op(bank, if wide { "div.rn.f64" } else { "div.full.f32" }, &[&over, &under]);
        let square = self.op(bank, &mul, &[&ratio, &ratio]);
        let series: Vec<f64> = (1..=terms).rev().map(|nth| 2.0 / f64::from(2 * nth + 1)).collect();
        let series = self.polynomial(wide, &square, &series);
        let series = self.op(bank, &mul, &[&series, &square]);
        // `2 ratio` is `over - ratio * over`, whose first part is exact.
        let bent = self.op(bank, &sub, &[&over, &series]);
        let bent = self.op(bank, &mul, &[&ratio, &bent]);
        let val = if base2 {
            let (l2e_hi, l2e_lo) = if wide {
                (std::f64::consts::LOG2_E, 2.035_527_374_093_103_2e-17)
            } else {
                let hi = std::f64::consts::LOG2_E as f32;
                (f64::from(hi), std::f64::consts::LOG2_E - f64::from(hi))
            };
            let neg_bent = self.op(bank, &format!("neg.{kind}"), &[&bent]);
            let bent_term = self.op(bank, &mul, &[&neg_bent, &bits(l2e_hi)]);
            let lo = self.op(bank, &fma, &[&over, &bits(l2e_lo), &bent_term]);
            let frac = self.op(bank, &fma, &[&over, &bits(l2e_hi), &lo]);
            self.op(bank, &add, &[&count, &frac])
        } else {
            let tail = self.op(bank, &mul, &[&count, &bits(low)]);
            let tail = self.op(bank, &sub, &[&tail, &bent]);
            let sum = self.op(bank, &add, &[&over, &tail]);
            self.op(bank, &fma, &[&count, &bits(high), &sum])
        };
        self.log_edges(wide, a, &val)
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

    /// Pure-F32 `e^(power + left)` accurate to `<= 1 ULP` across normals, subnormals, and overflow
    /// using degree-7 Horner evaluation on `r in [-ln(2)/2, ln(2)/2]` and exact IEEE bit-power scaling.
    fn exp_f32_hi_lo(&mut self, power: &str, left: &str) -> String {
        let (count, em1) = self.exp_f32_reduced_em1(power, (-110.0, 100.0), Some(left));
        let e_r = self.v("add.f32", &[&em1, &f32_bits(1.0)]);
        let n = self.v("cvt.rzi.s32.f32", &[&count]);
        self.scale_pow2_split(&e_r, &n)
    }

    /// The logarithm of `a` (`> 0`, finite) as a hi+lo double-float pair (`wide`: F64, `!wide`: F32).
    fn log_in_two(&mut self, wide: bool, a: &str) -> [String; 2] {
        const LN2_F32_HI: f32 = 0.693_145_75;
        const LN2_F32_LO: f32 = (std::f64::consts::LN_2 - LN2_F32_HI as f64) as f32;
        let f = FloatOps::of(wide);
        let [count, part] = self.parts(wide, a);
        let over = self.op(f.bank, f.sub, &[&part, &f.bits(1.0)]);
        let under = self.op(f.bank, f.add, &[&part, &f.bits(1.0)]);
        // What the sum was rounded by: it is of 2 and `over`.
        let lost = self.op(f.bank, f.sub, &[&under, &f.bits(2.0)]);
        let lost = self.op(f.bank, f.sub, &[&over, &lost]);
        // The ratio of both.
        let ratio = self.op(f.bank, f.div, &[&over, &under]);
        let minus = self.op(f.bank, f.neg, &[&ratio]);
        let left = self.op(f.bank, f.fma, &[&minus, &under, &over]);
        let left = self.op(f.bank, f.fma, &[&minus, &lost, &left]);
        let ratio = [ratio, self.op(f.bank, f.div, &[&left, &under])];
        let square = self.product_in_two(wide, &ratio, &ratio);
        // The series over the third power, whose first term needs its digits.
        let max_term = if wide { 11 } else { 5 };
        let terms: Vec<f64> = (2..=max_term).rev().map(|nth| 2.0 / f64::from(2 * nth + 1)).collect();
        let more = self.polynomial(wide, &square[0], &terms);
        let more = self.op(f.bank, f.mul, &[&more, &square[0]]);
        let none = self.op(f.bank, f.mov, &[&f.bits(0.0)]);
        let first = if wide {
            [f64_bits(2.0 / 3.0), f64_bits(3.700_743_415_417_188e-17)]
        } else {
            let hi = (2.0 / 3.0) as f32;
            let lo = (2.0 / 3.0 - f64::from(hi)) as f32;
            [f32_bits(hi), f32_bits(lo)]
        };
        let series = self.sum_in_two(wide, &first, &[more, none]);
        let series = self.product_in_two(wide, &series, &square);
        let series = self.product_in_two(wide, &series, &ratio);
        let twice = ratio.map(|part| self.op(f.bank, f.add, &[&part, &part]));
        let log = self.sum_in_two(wide, &twice, &series);
        let (ln2_hi, ln2_lo) = if wide {
            (f64_bits(0.693_147_180_369_123_8), f64_bits(1.908_214_929_270_587_7e-10))
        } else {
            (f32_bits(LN2_F32_HI), f32_bits(LN2_F32_LO))
        };
        let whole = self.op(f.bank, f.mul, &[&count, &ln2_hi]);
        let rest = self.op(f.bank, f.mul, &[&count, &ln2_lo]);
        // It is zero, or more than what it is added to.
        let none = self.p(f.eq, &[&count, &f.bits(0.0)]);
        let sum = self.sum_in_two(wide, &[whole, rest], &log);
        let [high, low] = [(&log[0], &sum[0]), (&log[1], &sum[1])].map(|(own, sum)| self.op(f.bank, f.sel, &[own, sum, &none]));
        // The first is to be all that one float can have of it.
        let nearest = self.op(f.bank, f.add, &[&high, &low]);
        let has = self.op(f.bank, f.sub, &[&nearest, &high]);
        [nearest, self.op(f.bank, f.sub, &[&low, &has])]
    }

    /// The product of two numbers that are each the sum of two.
    fn product_in_two(&mut self, wide: bool, a: &[String; 2], b: &[String; 2]) -> [String; 2] {
        let f = FloatOps::of(wide);
        let high = self.op(f.bank, f.mul, &[&a[0], &b[0]]);
        let minus = self.op(f.bank, f.neg, &[&high]);
        let low = self.op(f.bank, f.fma, &[&a[0], &b[0], &minus]);
        let low = self.op(f.bank, f.fma, &[&a[0], &b[1], &low]);
        [high, self.op(f.bank, f.fma, &[&a[1], &b[0], &low])]
    }

    /// The sum of two numbers that are each the sum of two, the first of them the larger.
    fn sum_in_two(&mut self, wide: bool, a: &[String; 2], b: &[String; 2]) -> [String; 2] {
        let f = FloatOps::of(wide);
        let high = self.op(f.bank, f.add, &[&a[0], &b[0]]);
        let lost = self.op(f.bank, f.sub, &[&high, &a[0]]);
        let lost = self.op(f.bank, f.sub, &[&b[0], &lost]);
        let low = self.op(f.bank, f.add, &[&a[1], &b[1]]);
        [high, self.op(f.bank, f.add, &[&lost, &low])]
    }

    /// The exponential of a 64-bit float.
    fn exp_f64(&mut self, a: &str) -> String {
        // Past these it is zero or infinite. There is no 64-bit maximum that keeps what is no number.
        let low = self.p("setp.lt.f64", &[a, &f64_bits(-800.0)]);
        let of = self.w("selp.b64", &[&f64_bits(-800.0), a, &low]);
        let high = self.p("setp.gt.f64", &[&of, &f64_bits(800.0)]);
        let of = self.w("selp.b64", &[&f64_bits(800.0), &of, &high]);
        let count = self.w("mul.f64", &[&of, &f64_bits(std::f64::consts::LOG2_E)]);
        let count = self.w("cvt.rni.f64.f64", &[&count]);
        let rest = self.w("fma.rn.f64", &[&count, &f64_bits(-std::f64::consts::LN_2), &of]);
        let rest = self.w("fma.rn.f64", &[&count, &f64_bits(-LN_2_REST), &rest]);
        self.exp_scaled_f64(&rest, &count)
    }

    /// `2^a`: of `a` a whole `n` and a rest of less than 1, which the subtraction leaves exact, `e^(rest ln 2)` times
    /// `2^n`, exact.
    fn exp2_f64(&mut self, a: &str) -> String {
        // Past these it is zero or infinite. There is no 64-bit maximum that keeps what is no number.
        let low = self.p("setp.lt.f64", &[a, &f64_bits(-1160.0)]);
        let of = self.w("selp.b64", &[&f64_bits(-1160.0), a, &low]);
        let high = self.p("setp.gt.f64", &[&of, &f64_bits(1160.0)]);
        let of = self.w("selp.b64", &[&f64_bits(1160.0), &of, &high]);
        let count = self.w("cvt.rni.f64.f64", &[&of]);
        let rest = self.w("sub.f64", &[&of, &count]);
        let rest = self.w("mul.f64", &[&rest, &f64_bits(std::f64::consts::LN_2)]);
        self.exp_scaled_f64(&rest, &count)
    }

    /// `e^rest 2^count`, of a `rest` of no more than half of `ln 2` and a whole `count`.
    fn exp_scaled_f64(&mut self, rest: &str, count: &str) -> String {
        let mut factor = 1.0;
        let mut series: Vec<f64> = (1..=13).map(|nth| {
            factor /= f64::from(nth);
            factor
        }).collect();
        series.reverse();
        series.push(1.0);
        let power = self.polynomial(true, rest, &series);
        // By two powers of 2, since one may be no number where the product is.
        let count = self.w("cvt.rzi.s64.f64", &[count]);
        let half = self.w("shr.s64", &[&count, "1"]);
        let other = self.w("sub.u64", &[&count, &half]);
        [half, other].iter().fold(power, |power, count| {
            let bits = self.w("add.u64", &[count, "1023"]);
            let scale = self.w("shl.b64", &[&bits, "52"]);
            self.w("mul.f64", &[&power, &scale])
        })
    }

    /// `e^a - 1`. With `u` what the power rounds to, that is `(u - 1) a / ln(u)`: what `u` is off by is in both, and so in
    /// neither (Kahan).
    fn exp_less_one(&mut self, a: &str) -> String {
        let power = self.exp_f64(a);
        let less = self.w("sub.f64", &[&power, &f64_bits(1.0)]);
        let log = self.log(true, &power, false);
        let by = self.w("div.rn.f64", &[a, &log]);
        let val = self.w("mul.f64", &[&less, &by]);
        let size = self.w("abs.f64", &[a]);
        let far = self.p("setp.gt.f64", &[&size, &f64_bits(40.0)]);
        let val = self.w("selp.b64", &[&less, &val, &far]);
        let tiny = self.p("setp.eq.f64", &[&power, &f64_bits(1.0)]);
        self.w("selp.b64", &[a, &val, &tiny])
    }

    /// `ln(1 + a)`, as `ln(u) a / (u - 1)` with `u` what the sum rounds to, for the same reason.
    fn log_plus_one(&mut self, a: &str) -> String {
        let sum = self.w("add.f64", &[a, &f64_bits(1.0)]);
        let log = self.log(true, &sum, false);
        let less = self.w("sub.f64", &[&sum, &f64_bits(1.0)]);
        let by = self.w("div.rn.f64", &[a, &less]);
        let val = self.w("mul.f64", &[&log, &by]);
        let far = self.p("setp.gt.f64", &[&sum, &f64_bits(1e18)]);
        let val = self.w("selp.b64", &[&log, &val, &far]);
        let tiny = self.p("setp.eq.f64", &[&sum, &f64_bits(1.0)]);
        self.w("selp.b64", &[a, &val, &tiny])
    }

    /// What a 64-bit float has beyond a number of quarters of a turn, between half of one less and half of one more, and
    /// the last bits of that number.
    fn quarters(&mut self, a: &str) -> [String; 2] {
        let count = self.w("mul.f64", &[a, &f64_bits(std::f64::consts::FRAC_2_PI)]);
        let count = self.w("cvt.rni.f64.f64", &[&count]);
        // Half of pi in three parts. The first product and what it is taken from have the same digits.
        let parts = [std::f64::consts::FRAC_PI_2, FRAC_PI_2_REST, -1.497_384_904_859_169_8e-33];
        let rest = parts.iter().fold(a.to_owned(), |rest, part| {
            self.w("fma.rn.f64", &[&count, &f64_bits(-part), &rest])
        });
        let which = self.w("cvt.rzi.s64.f64", &[&count]);
        let which = self.v("cvt.u32.u64", &[&which]);
        // After very many turns those digits are not enough.
        let size = self.w("abs.f64", &[a]);
        let far = self.p("setp.ge.f64", &[&size, &f64_bits(1_048_576.0)]);
        let bounded = self.p("setp.lt.f64", &[&size, &f64_bits(f64::INFINITY)]);
        let far = self.p("and.pred", &[&far, &bounded]);
        let done = self.label();
        self.branch(done.as_ref(), Some((far.as_ref(), true)));
        let [far_rest, far_which] = self.signed_far_quarters(a, &size);
        self.put(format!("mov.b64 {rest}, {far_rest};"));
        self.put(format!("mov.b32 {which}, {far_which};"));
        self.mark_label(done.as_ref());
        [rest, which]
    }

    /// [`far_quarters`](Self::far_quarters) of `a`, whose size is `size`, with its sign.
    fn signed_far_quarters(&mut self, a: &str, size: &str) -> [String; 2] {
        let [own, number] = self.far_quarters(size);
        let minus = self.w("neg.f64", &[&own]);
        let other = self.v("neg.s32", &[&number]);
        let less = self.p("setp.lt.f64", &[a, &f64_bits(0.0)]);
        [self.w("selp.b64", &[&minus, &own, &less]), self.v("selp.b32", &[&other, &number, &less])]
    }

    /// The same for one that is not less than 2^20, by the digits of `2 / pi` that say what is left of so many turns
    /// (Payne and Hanek).
    fn far_quarters(&mut self, a: &str) -> [String; 2] {
        // It is `whole * 2^(exponent - 1075)`, and digits that make multiples of 4 of that say nothing.
        let exponent = self.w("shr.u64", &[a, "52"]);
        let exponent = self.v("cvt.u32.u64", &[&exponent]);
        let whole = self.w("and.b64", &[a, "0xfffffffffffff"]);
        let whole = self.w("or.b64", &[&whole, "0x10000000000000"]);
        let first = self.v("sub.u32", &[&exponent, "1013"]);
        let word = self.v("shr.u32", &[&first, "6"]);
        let off = self.v("and.b32", &[&first, "63"]);
        let back = self.v("sub.u32", &["64", &off]);
        let mut words = [0, 1, 2, 3].map(|nth| self.w("mov.b64", &[&format!("{:#x}", TWO_OVER_PI[nth])]));
        for from in 1..=TWO_OVER_PI.len() - words.len() {
            let is = self.p("setp.eq.u32", &[&word, &from.to_string()]);
            for (nth, word) in words.iter_mut().enumerate() {
                *word = self.w("selp.b64", &[&format!("{:#x}", TWO_OVER_PI[from + nth]), word, &is]);
            }
        }
        let [high, middle, low] = [0, 1, 2].map(|nth| {
            let own = self.w("shl.b64", &[&words[nth], &off]);
            let next = self.w("shr.u64", &[&words[nth + 1], &back]);
            self.w("or.b64", &[&own, &next])
        });
        // The last 192 bits of the product. The first two of them are how many quarters there are.
        let last = self.w("mul.lo.u64", &[&whole, &low]);
        let carried = self.w("mul.hi.u64", &[&whole, &low]);
        let own = self.w("mul.lo.u64", &[&whole, &middle]);
        let next = self.w("add.u64", &[&carried, &own]);
        let more = self.p("setp.lt.u64", &[&next, &own]);
        let more = self.w("selp.b64", &["1", "0", &more]);
        let carried = self.w("mul.hi.u64", &[&whole, &middle]);
        let top = self.w("mad.lo.u64", &[&whole, &high, &carried]);
        let top = self.w("add.u64", &[&top, &more]);
        let number = self.w("shr.u64", &[&top, "62"]);
        let [high, low] = [(&top, &next), (&next, &last)].map(|(own, next)| {
            let own = self.w("shl.b64", &[own, "2"]);
            let next = self.w("shr.u64", &[next, "62"]);
            self.w("or.b64", &[&own, &next])
        });
        // From a half on, it is less than the next.
        let past = self.p("setp.lt.s64", &[&high, "0"]);
        let up = self.w("shr.u64", &[&high, "63"]);
        let number = self.w("add.u64", &[&number, &up]);
        let number = self.v("cvt.u32.u64", &[&number]);
        let (other_high, other_low) = (self.w("not.b64", &[&high]), self.w("neg.s64", &[&low]));
        let carries = self.p("setp.eq.u64", &[&low, "0"]);
        let more = self.w("selp.b64", &["1", "0", &carries]);
        let other_high = self.w("add.u64", &[&other_high, &more]);
        let high = self.w("selp.b64", &[&other_high, &high, &past]);
        let low = self.w("selp.b64", &[&other_low, &low, &past]);
        // As the sum of two floats, times half of pi as one.
        let first = self.w("shr.u64", &[&high, "32"]);
        let second = self.w("and.b64", &[&high, "0xffffffff"]);
        let [first, second, third] = [(first, -32), (second, -64), (low, -128)].map(|(word, by)| {
            let val = self.w("cvt.rn.f64.u64", &[&word]);
            self.w("mul.f64", &[&val, &f64_bits(2f64.powi(by))])
        });
        let part = self.sum_in_two(true, &[first, f64_bits(0.0)], &[second, third]);
        let quarter = [f64_bits(std::f64::consts::FRAC_PI_2), f64_bits(FRAC_PI_2_REST)];
        let [high, low] = self.product_in_two(true, &part, &quarter);
        let size = self.w("add.f64", &[&high, &low]);
        let minus = self.w("neg.f64", &[&size]);
        [self.w("selp.b64", &[&minus, &size, &past]), number]
    }

    /// Simultaneous `(sin(a), cos(a))` sharing range reduction and quarter polynomials,
    /// bit-identical to separate `Unary::Sine` and `Unary::Cosine`.
    pub(super) fn sincos(&mut self, ty: Ty, a: &str) -> [String; 2] {
        match ty {
            Ty::E2m1 => {
                let x = self.decode_fp4(a);
                let [s, c] = self.waves_f32_sincos(Ty::F32, &x);
                [self.encode_fp4(&s), self.encode_fp4(&c)]
            }
            Ty::F64 => self.waves_f64_sincos(a),
            _ => {
                let [s, c] = self.waves_f32_sincos(ty, a);
                [self.rounded(ty, s), self.rounded(ty, c)]
            }
        }
    }

    /// The sine, the cosine or the tangent of a 64-bit float.
    fn waves(&mut self, op: Unary, a: &str) -> String {
        let quarters = self.quarters(a);
        let val = self.of_quarters(op, &quarters, true);
        if op == Unary::Cosine {
            return val;
        }
        // Both are what they are of, where that is small, and sums have lost which zero that was.
        self.unless_tiny(a, &val)
    }

    fn waves_f64_sincos(&mut self, a: &str) -> [String; 2] {
        let quarters = self.quarters(a);
        let [sin, cos] = self.of_quarters_sincos(&quarters, true);
        [self.unless_tiny(a, &sin), cos]
    }

    /// Cody-Waite 3-part range reduction of 32-bit float `a`, returning `(|a|, [rest, which])`.
    fn waves_f32_reduce(&mut self, a: &str) -> (String, [String; 2]) {
        use std::f64::consts::FRAC_PI_2;
        let size = self.v("abs.f32", &[a]);
        let count = self.v("mul.f32", &[a, &f32_bits(std::f32::consts::FRAC_2_PI)]);
        let count = self.v("cvt.rni.f32.f32", &[&count]);
        let first = FRAC_PI_2 as f32;
        let second = (FRAC_PI_2 - f64::from(first)) as f32;
        let third = (FRAC_PI_2 - f64::from(first) - f64::from(second) + FRAC_PI_2_REST) as f32;
        let rest = [first, second, third].iter().fold(a.to_owned(), |rest, part| {
            self.v("fma.rn.f32", &[&count, &f32_bits(-part), &rest])
        });
        let which = self.v("cvt.rzi.s32.f32", &[&count]);
        (size, [rest, which])
    }

    /// Emits the rare `|a| > 105615` Payne-Hanek FP64 fallback for finite 32-bit floats
    /// (unreachable for `Ty::F16`, whose max is `65504 < 105615`), invoking `on_far` with the
    /// wide reduced `[rest, which]` quarters.
    fn waves_f32_far(
        &mut self,
        ty: Ty,
        a: &str,
        size: &str,
        on_far: impl FnOnce(&mut Self, &[String; 2]),
    ) {
        const NEAR: f32 = 105_615.0;
        if ty == Ty::F16 {
            return;
        }
        // What is infinite is no number of quarters, as above.
        let far = self.p("setp.gt.f32", &[size, &f32_bits(NEAR)]);
        let bounded = self.p("setp.lt.f32", &[size, &f32_bits(f32::INFINITY)]);
        let far = self.p("and.pred", &[&far, &bounded]);
        let done = self.label();
        self.branch(done.as_ref(), Some((far.as_ref(), true)));
        let wide = self.w("cvt.f64.f32", &[a]);
        let wide_size = self.w("abs.f64", &[&wide]);
        let quarters = self.signed_far_quarters(&wide, &wide_size);
        on_far(self, &quarters);
        self.mark_label(done.as_ref());
    }

    /// The sine, cosine or tangent of the 32-bit float `a`. Up to 105615, a whole number of quarters of a turn and three
    /// parts of pi over 2 leave what it has beyond them as near as 32 bits hold it (Cody and Waite): the first part has
    /// so few digits that the first product's difference is exact. Past that, the digits of 2 / pi find the quarters,
    /// in 64 bits, for the threads with such arguments only (unreachable for `Ty::F16`, whose max is `65504 < 105615`).
    fn waves_f32(&mut self, op: Unary, ty: Ty, a: &str) -> String {
        let (size, quarters) = self.waves_f32_reduce(a);
        let val = self.of_quarters(op, &quarters, false);
        self.waves_f32_far(ty, a, &size, |this, wide_quarters| {
            let wide = this.of_quarters(op, wide_quarters, true);
            this.put(format!("cvt.rn.f32.f64 {val}, {wide};"));
        });
        if op == Unary::Cosine {
            return val;
        }
        // Below 2^-12, the sine and the tangent round to what they are of, which keeps which zero that was.
        let tiny = self.p("setp.lt.f32", &[&size, &f32_bits(2f32.powi(-12))]);
        self.v("selp.b32", &[a, &val, &tiny])
    }

    fn waves_f32_sincos(&mut self, ty: Ty, a: &str) -> [String; 2] {
        let (size, quarters) = self.waves_f32_reduce(a);
        let [sin_val, cos_val] = self.of_quarters_sincos(&quarters, false);
        self.waves_f32_far(ty, a, &size, |this, wide_quarters| {
            let [wide_sin, wide_cos] = this.of_quarters_sincos(wide_quarters, true);
            this.put(format!("cvt.rn.f32.f64 {sin_val}, {wide_sin};"));
            this.put(format!("cvt.rn.f32.f64 {cos_val}, {wide_cos};"));
        });
        let tiny = self.p("setp.lt.f32", &[&size, &f32_bits(2f32.powi(-12))]);
        let sin_val = self.v("selp.b32", &[a, &sin_val, &tiny]);
        [sin_val, cos_val]
    }

    /// Evaluates requested sine and/or cosine of `rest` and `which` quarters of a turn, of 64 bits where `wide`
    /// and of 32 bits otherwise: by their series, alternating, over factorials.
    fn of_quarters_pair(
        &mut self,
        [rest, which]: &[String; 2],
        wide: bool,
        need_sin: bool,
        need_cos: bool,
    ) -> (Option<String>, Option<String>) {
        let (bank, kind) = if wide { (Bank::B64, "f64") } else { (Bank::B32, "f32") };
        let bits = |val: f64| if wide { f64_bits(val) } else { f32_bits(val as f32) };
        let terms = if wide { 9 } else { 6 };
        let square = self.op(bank, &format!("mul.{kind}"), &[rest, rest]);
        // The series of the sine over its argument, and of the cosine, without their first terms.
        let series = |first: u32| -> Vec<f64> {
            let term = |nth: u32| {
                let factorial: f64 = (1..=2 * nth + first).map(f64::from).product();
                if nth.is_multiple_of(2) { 1.0 / factorial } else { -1.0 / factorial }
            };
            (1..terms).rev().map(term).collect()
        };
        let sine = self.polynomial(wide, &square, &series(1));
        let sine = self.op(bank, &format!("mul.{kind}"), &[&sine, &square]);
        let sine = self.op(bank, &format!("fma.rn.{kind}"), &[&sine, rest, rest]);
        let cosine = self.polynomial(wide, &square, &series(0));
        let cosine = self.op(bank, &format!("fma.rn.{kind}"), &[&cosine, &square, &bits(1.0)]);
        let selp = if wide { "selp.b64" } else { "selp.b32" };
        // Each quarter further on, the sine becomes the cosine, and that the sine the other way.
        let mut turned = |turn: u32| {
            let which = self.v("add.u32", &[which, &turn.to_string()]);
            let odd = self.v("and.b32", &[&which, "1"]);
            let odd = self.p("setp.ne.u32", &[&odd, "0"]);
            let val = self.op(bank, selp, &[&cosine, &sine, &odd]);
            let back = self.v("and.b32", &[&which, "2"]);
            let back = self.p("setp.ne.u32", &[&back, "0"]);
            let minus = self.op(bank, &format!("neg.{kind}"), &[&val]);
            self.op(bank, selp, &[&minus, &val, &back])
        };
        let sin = need_sin.then(|| turned(0));
        let cos = need_cos.then(|| turned(1));
        (sin, cos)
    }

    fn of_quarters_sincos(&mut self, quarters: &[String; 2], wide: bool) -> [String; 2] {
        let (sin, cos) = self.of_quarters_pair(quarters, wide, true, true);
        [sin.expect("sin requested"), cos.expect("cos requested")]
    }

    fn of_quarters(&mut self, op: Unary, quarters: &[String; 2], wide: bool) -> String {
        let (sin, cos) = self.of_quarters_pair(quarters, wide, op != Unary::Cosine, op != Unary::Sine);
        match op {
            Unary::Cosine => cos.expect("cos requested"),
            Unary::Sine => sin.expect("sin requested"),
            _ => {
                let (bank, kind) = if wide { (Bank::B64, "f64") } else { (Bank::B32, "f32") };
                self.op(bank, &format!("div.rn.{kind}"), &[&sin.expect("sin"), &cos.expect("cos")])
            }
        }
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
            Unary::Exp => self.exp_f64(a),
            Unary::Exp2 => self.exp2_f64(a),
            Unary::ExpMinusOne => self.exp_less_one(a),
            Unary::Log => self.log(true, a, false),
            Unary::Log2 => self.log(true, a, true),
            Unary::LogPlusOne => self.log_plus_one(a),
            Unary::Sine | Unary::Cosine | Unary::Tan => self.waves(op, a),
            Unary::Logistic => {
                // Compute `e = exp(-|a|) <= 1` so `exp` never overflows on negative inputs
                // (preserving subnormal outputs like `sigmoid(-715.0)` in F64).
                let abs = self.w("abs.f64", &[a]);
                let minus = self.w("neg.f64", &[&abs]);
                let exp = self.exp_f64(&minus);
                let sum = self.w("add.f64", &[&exp, &f64_bits(1.0)]);
                let rcp = self.w("div.rn.f64", &[&f64_bits(1.0), &sum]);
                let neg_val = self.w("mul.f64", &[&exp, &rcp]);
                let is_neg = self.p("setp.lt.f64", &[a, &f64_bits(0.0)]);
                self.w("selp.b64", &[&neg_val, &rcp, &is_neg])
            }
            Unary::Tanh => {
                // `t / (t + 2)` with `t = e^2a - 1`, which cancels nowhere.
                let size = self.w("abs.f64", &[a]);
                let twice = self.w("add.f64", &[&size, &size]);
                let less = self.exp_less_one(&twice);
                let more = self.w("add.f64", &[&less, &f64_bits(2.0)]);
                let val = self.w("div.rn.f64", &[&less, &more]);
                let far = self.p("setp.gt.f64", &[&size, &f64_bits(20.0)]);
                let val = self.w("selp.b64", &[&f64_bits(1.0), &val, &far]);
                self.with_sign(&val, a)
            }
            Unary::Cbrt => {
                // The third power of what is near the root of a number that small has no digits.
                let whole = self.w("abs.f64", &[a]);
                let small = self.p("setp.lt.f64", &[&whole, &f64_bits(2f64.powi(-900))]);
                let larger = self.w("mul.f64", &[&whole, &f64_bits(2f64.powi(300))]);
                let size = self.w("selp.b64", &[&larger, &whole, &small]);
                let by = self.w("selp.b64", &[&f64_bits(2f64.powi(-100)), &f64_bits(1.0), &small]);
                let third = self.log(true, &size, false);
                let third = self.w("mul.f64", &[&third, &f64_bits(1.0 / 3.0)]);
                let near = self.exp_f64(&third);
                // One of Newton's steps from there, by what the third power is off by to all its digits.
                let one = [near.clone(), f64_bits(0.0)];
                let square = self.product_in_two(true, &one, &one);
                let minus = self.w("neg.f64", &[&near]);
                let off = self.w("fma.rn.f64", &[&minus, &square[0], &size]);
                let off = self.w("fma.rn.f64", &[&minus, &square[1], &off]);
                let slope = self.w("mul.f64", &[&square[0], &f64_bits(3.0)]);
                let step = self.w("div.rn.f64", &[&off, &slope]);
                let root = self.w("add.f64", &[&near, &step]);
                let root = self.w("mul.f64", &[&root, &by]);
                // Zeros, infinities and what is no number are their own roots.
                let some = self.p("setp.gt.f64", &[&size, &f64_bits(0.0)]);
                let bounded = self.p("setp.lt.f64", &[&size, &f64_bits(f64::INFINITY)]);
                let some = self.p("and.pred", &[&some, &bounded]);
                let root = self.w("selp.b64", &[&root, &size, &some]);
                self.with_sign(&root, a)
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

    /// Specializes `Binary` operations when the RHS is a compile-time `Node::Const(rhs_ty, bits)`:
    /// - Exact normal power-of-two float `Divide` -> `mul.f32`/`mul.f64` by exact reciprocal (0 ULP),
    /// - Common float `Power` exponents (`0, 1, 2, -1, 0.5, -0.5`, plus `3` on 16-bit floats) ->
    ///   native multiply/divide/sqrt with exact IEEE corner-case fixups (zero FP64 on F32/BF16/F16),
    /// - Integer `Divide`/`Remainder` by constant -> shift/mask (unsigned pow2), 4-op branchless
    ///   signed pow2, `0`/`1`/`-1` identities, or direct `div`/`rem` without a dead `== 0` guard.
    pub(super) fn binary_const(
        &mut self,
        op: Binary,
        ty: Ty,
        round: bool,
        a: &str,
        (rhs_ty, bits): (Ty, u64),
    ) -> Option<String> {
        if ty == Ty::E2m1 || ty == Ty::Pred {
            return None;
        }
        if ty.is_float() {
            let c = match rhs_ty {
                Ty::F64 => f64::from_bits(bits),
                Ty::F32 => f64::from(f32::from_bits(bits as u32)),
                Ty::Bf16 => f64::from(f32::from_bits((bits as u32) << 16)),
                Ty::F16 => f64::from(f32::from_bits(widened(bits as u16))),
                _ => return None,
            };
            return match op {
                Binary::Divide => {
                    if ty == Ty::F64 {
                        let inv = 1.0 / c;
                        let exact_pow2 = c.is_normal()
                            && inv.is_normal()
                            && (c.to_bits() & ((1u64 << 52) - 1)) == 0;
                        exact_pow2.then(|| self.w("mul.f64", &[a, &f64_bits(inv)]))
                    } else {
                        let c32 = c as f32;
                        let inv32 = 1.0f32 / c32;
                        let exact_pow2 = c32.is_normal()
                            && inv32.is_normal()
                            && (c32.to_bits() & 0x007f_ffff) == 0;
                        exact_pow2.then(|| {
                            let val = self.v("mul.f32", &[a, &f32_bits(inv32)]);
                            if round { self.rounded(ty, val) } else { val }
                        })
                    }
                }
                Binary::Power => self.float_power_const(ty, round, a, c),
                _ => None,
            };
        }
        if !matches!(op, Binary::Divide | Binary::Remainder) || rhs_ty != ty {
            return None;
        }
        let c: i128 = match ty {
            Ty::S8 => i128::from(bits as u8 as i8),
            Ty::S16 => i128::from(bits as u16 as i16),
            Ty::S32 => i128::from(bits as u32 as i32),
            Ty::S64 => i128::from(bits as i64),
            Ty::U8 => i128::from(bits as u8),
            Ty::U16 => i128::from(bits as u16),
            Ty::U32 => i128::from(bits as u32),
            Ty::U64 => i128::from(bits),
            _ => return None,
        };
        Some(self.int_div_rem_const(op, ty, a, c))
    }

    fn float_power_const(&mut self, ty: Ty, round: bool, a: &str, c: f64) -> Option<String> {
        let is_f64 = ty == Ty::F64;
        if c == 0.0 {
            return Some(if is_f64 {
                self.w("mov.b64", &[&f64_bits(1.0)])
            } else {
                self.v("mov.b32", &[&f32_bits(1.0)])
            });
        }
        if c == 1.0 {
            return Some(a.to_owned());
        }
        if c == 2.0 {
            return Some(if is_f64 {
                self.w("mul.f64", &[a, a])
            } else {
                let sq = self.v("mul.f32", &[a, a]);
                if round { self.rounded(ty, sq) } else { sq }
            });
        }
        if c == 3.0 && matches!(ty, Ty::Bf16 | Ty::F16) {
            let sq = self.v("mul.f32", &[a, a]);
            let cube = self.v("mul.f32", &[&sq, a]);
            return Some(if round { self.rounded(ty, cube) } else { cube });
        }
        if c == -1.0 {
            return Some(if is_f64 {
                self.w("div.rn.f64", &[&f64_bits(1.0), a])
            } else {
                // PTX §9.7.3.8: `div.approx.f32` flushes finite numerators to zero when `|b| > 2^126`,
                // which breaks BF16's exponent range (`<= 2^127`), so only F16 (`<= 65504`) uses it.
                let div_op = if ty == Ty::F16 { "div.approx.f32" } else { "div.full.f32" };
                let inv = self.v(div_op, &[&f32_bits(1.0), a]);
                if round { self.rounded(ty, inv) } else { inv }
            });
        }
        if c == 0.5 || c == -0.5 {
            let neg_half = c < 0.0;
            if is_f64 {
                let root = self.w("sqrt.rn.f64", &[a]);
                let val = if neg_half { self.w("div.rn.f64", &[&f64_bits(1.0), &root]) } else { root };
                let zero = self.p("setp.eq.f64", &[a, &f64_bits(0.0)]);
                let at_zero = f64_bits(if neg_half { f64::INFINITY } else { 0.0 });
                let val = self.w("selp.b64", &[&at_zero, &val, &zero]);
                let neg_inf = self.p("setp.eq.f64", &[a, &f64_bits(f64::NEG_INFINITY)]);
                let at_ninf = f64_bits(if neg_half { 0.0 } else { f64::INFINITY });
                return Some(self.w("selp.b64", &[&at_ninf, &val, &neg_inf]));
            }
            let val = if neg_half {
                if ty == Ty::F16 {
                    self.v("rsqrt.approx.f32", &[a])
                } else {
                    let root = self.v("sqrt.rn.f32", &[a]);
                    self.v("div.full.f32", &[&f32_bits(1.0), &root])
                }
            } else {
                let sqrt_op = if matches!(ty, Ty::Bf16 | Ty::F16) { "sqrt.approx.f32" } else { "sqrt.rn.f32" };
                self.v(sqrt_op, &[a])
            };
            let zero = self.p("setp.eq.f32", &[a, &f32_bits(0.0)]);
            let at_zero = f32_bits(if neg_half { f32::INFINITY } else { 0.0 });
            let val = self.v("selp.b32", &[&at_zero, &val, &zero]);
            let neg_inf = self.p("setp.eq.f32", &[a, &f32_bits(f32::NEG_INFINITY)]);
            let at_ninf = f32_bits(if neg_half { 0.0 } else { f32::INFINITY });
            let val = self.v("selp.b32", &[&at_ninf, &val, &neg_inf]);
            return Some(if round { self.rounded(ty, val) } else { val });
        }
        None
    }

    fn int_div_rem_const(&mut self, op: Binary, ty: Ty, a: &str, c: i128) -> String {
        let is_div = op == Binary::Divide;
        if c == 0 {
            return if is_div { self.constant(ty, u64::MAX) } else { a.to_owned() };
        }
        if c == 1 {
            return if is_div { a.to_owned() } else { self.constant(ty, 0) };
        }
        if ty.is_signed() && c == -1 {
            return if is_div { self.unary(Unary::Negate, ty, a) } else { self.constant(ty, 0) };
        }
        let wide = Bank::of(ty) == Bank::B64;
        let (bank, bits, reg_bits) = if wide { (Bank::B64, "64", 64u32) } else { (Bank::B32, "32", 32u32) };
        if !ty.is_signed() {
            let u = c as u64;
            if u.is_power_of_two() {
                let k = u.trailing_zeros();
                return if is_div {
                    self.op(bank, &format!("shr.u{bits}"), &[a, &k.to_string()])
                } else {
                    self.op(bank, &format!("and.b{bits}"), &[a, &format!("{:#x}", u - 1)])
                };
            }
            let imm = format!("{u:#x}");
            return self.op(bank, &format!("{}.u{bits}", if is_div { "div" } else { "rem" }), &[a, &imm]);
        }
        if c > 1 && (c as u64).is_power_of_two() {
            let k = (c as u64).trailing_zeros();
            let sign = self.op(bank, &format!("shr.s{bits}"), &[a, &(reg_bits - 1).to_string()]);
            let bias = self.op(bank, &format!("shr.u{bits}"), &[&sign, &(reg_bits - k).to_string()]);
            let adj = self.op(bank, &format!("add.u{bits}"), &[a, &bias]);
            let q = self.op(bank, &format!("shr.s{bits}"), &[&adj, &k.to_string()]);
            return if is_div {
                q
            } else {
                let scaled = self.op(bank, &format!("shl.b{bits}"), &[&q, &k.to_string()]);
                self.op(bank, &format!("sub.u{bits}"), &[a, &scaled])
            };
        }
        let imm = if wide { format!("{:#x}", c as i64 as u64) } else { format!("{:#x}", c as i32 as u32) };
        self.op(bank, &format!("{}.s{bits}", if is_div { "div" } else { "rem" }), &[a, &imm])
    }

    pub(super) fn binary(&mut self, op: Binary, ty: Ty, a: &str, b: &str) -> String {
        self.binary_in(op, ty, true, a, b)
    }

    pub(super) fn binary_in(&mut self, op: Binary, ty: Ty, round: bool, a: &str, b: &str) -> String {
        match ty {
            Ty::E2m1 => {
                let [a, b] = [a, b].map(|x| self.decode_fp4(x));
                let y = self.binary(op, Ty::F32, &a, &b);
                self.encode_fp4(&y)
            }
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
                Binary::Remainder => self.remainder(a, b),
                Binary::Power => self.power(true, a, b),
                Binary::Atan2 => self.atan2(true, a, b),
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
                    Binary::Divide => self.v(
                        if ty == Ty::F16 { "div.approx.f32" } else { "div.full.f32" },
                        &[a, b],
                    ),
                    Binary::Maximum => return self.v("max.NaN.f32", &[a, b]),
                    Binary::Minimum => return self.v("min.NaN.f32", &[a, b]),
                    Binary::Remainder => self.remainder_f32(a, b),
                    Binary::Power => self.power(false, a, b),
                    _ => self.atan2(false, a, b),
                };
                if round { self.rounded(ty, val) } else { val }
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
            Binary::Power => self.integer_power(ty, a, b),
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

    /// The product of `b` numbers `a`: that of its powers by the powers of 2 that `b` is the sum of.
    fn integer_power(&mut self, ty: Ty, a: &str, b: &str) -> String {
        let wide = Bank::of(ty) == Bank::B64;
        let (bank, bits) = if wide { (Bank::B64, "64") } else { (Bank::B32, "32") };
        let [val, own, left] = ["1", a, b].map(|from| self.op(bank, &format!("mov.b{bits}"), &[from]));
        let (again, done) = (self.label(), self.label());
        let none = self.p(&format!("setp.eq.u{bits}"), &[b, "0"]);
        self.branch(done.as_ref(), Some((none.as_ref(), false)));
        self.mark_label(again.as_ref());
        let last = self.op(bank, &format!("and.b{bits}"), &[&left, "1"]);
        let odd = self.p(&format!("setp.ne.u{bits}"), &[&last, "0"]);
        let more = self.op(bank, &format!("mul.lo.u{bits}"), &[&val, &own]);
        self.put(format!("selp.b{bits} {val}, {more}, {val}, {odd};"));
        self.put(format!("mul.lo.u{bits} {own}, {own}, {own};"));
        self.put(format!("shr.u{bits} {left}, {left}, 1;"));
        let more = self.p(&format!("setp.ne.u{bits}"), &[&left, "0"]);
        self.branch(again.as_ref(), Some((more.as_ref(), false)));
        self.mark_label(done.as_ref());
        if !ty.is_signed() {
            return val;
        }
        // Of a power below zero only 1 and -1 have a whole one, which goes by the last bit as others do.
        let size = self.op(bank, &format!("abs.s{bits}"), &[a]);
        let is_one = self.p(&format!("setp.eq.u{bits}"), &[&size, "1"]);
        let above = self.p(&format!("setp.ge.s{bits}"), &[b, "0"]);
        let some = self.p("or.pred", &[&is_one, &above]);
        self.op(bank, &format!("selp.b{bits}"), &[&val, "0", &some])
    }

    /// What is left of `a`, a 64-bit float, after it was divided by `b` a whole number of times, to every digit, for a
    /// quotient of less than 2^2000.
    fn remainder(&mut self, a: &str, b: &str) -> String {
        let val = self.w("mov.b64", &[a]);
        let by = self.w("abs.f64", &[b]);
        let (again, done) = (self.label(), self.label());
        let size = self.w("abs.f64", &[a]);
        let less = self.p("setp.lt.f64", &[&size, &by]);
        self.branch(done.as_ref(), Some((less.as_ref(), false)));
        self.mark_label(again.as_ref());
        // The quotient with no more digits than leave an exact product. What that leaves has as few as `a` and `b`, and
        // each time it is 2^27 times smaller.
        let size = self.w("abs.f64", &[&val]);
        let more = self.w("mul.f64", &[&by, &f64_bits(2f64.powi(1000))]);
        let far = self.p("setp.ge.f64", &[&size, &more]);
        let of = self.w("selp.b64", &[&more, &by, &far]);
        let count = self.w("div.rn.f64", &[&val, &of]);
        let count = self.w("and.b64", &[&count, "0xfffffffffe000000"]);
        let count = self.w("cvt.rzi.f64.f64", &[&count]);
        let minus = self.w("neg.f64", &[&count]);
        self.put(format!("fma.rn.f64 {val}, {minus}, {of}, {val};"));
        let size = self.w("abs.f64", &[&val]);
        let more = self.p("setp.ge.f64", &[&size, &by]);
        self.branch(again.as_ref(), Some((more.as_ref(), false)));
        self.mark_label(done.as_ref());
        let val = self.remainder_sign_fixup(true, a, &by, &val);
        let none = self.p("setp.neu.f64", &[b, b]);
        self.w("selp.b64", &[b, &val, &none])
    }

    /// Restores the sign of `a` after a quotient rounding pushed `val` across zero.
    fn remainder_sign_fixup(&mut self, wide: bool, a: &str, by: &str, val: &str) -> String {
        let f = FloatOps::of(wide);
        let one = self.with_sign_in(f, by, a);
        let whole = self.op(f.bank, f.add, &[val, &one]);
        let signs = self.op(f.bank, f.xor, &[val, a]);
        let other = self.p(f.lt_s, &[&signs, "0"]);
        let some = self.p(f.neu, &[val, &f.bits(0.0)]);
        let other = self.p("and.pred", &[&other, &some]);
        let val = self.op(f.bank, f.sel, &[&whole, val, &other]);
        let size = self.op(f.bank, f.abs, &[&val]);
        self.with_sign_in(f, &size, a)
    }

    /// Pure-F32 exact IEEE `a % b` (`0 ULP`, zero FP64 instructions).
    fn remainder_f32(&mut self, a: &str, b: &str) -> String {
        let val = self.v("mov.b32", &[a]);
        let by = self.v("abs.f32", &[b]);
        let (again, done) = (self.label(), self.label());
        let size0 = self.v("abs.f32", &[a]);
        let finite_a = self.p("setp.lt.f32", &[&size0, &f32_bits(f32::INFINITY)]);
        let pos_b = self.p("setp.gt.f32", &[&by, &f32_bits(0.0)]);
        let ge = self.p("setp.ge.f32", &[&size0, &by]);
        let run = self.p("and.pred", &[&finite_a, &pos_b]);
        let run = self.p("and.pred", &[&run, &ge]);
        self.branch(done.as_ref(), Some((run.as_ref(), true)));

        let sub_b = self.p("setp.lt.f32", &[&by, &f32_bits(f32::MIN_POSITIVE)]);
        let by_scaled = self.v("mul.f32", &[&by, &f32_bits(2f32.powi(24))]);
        let by_norm = self.v("selp.b32", &[&by_scaled, &by, &sub_b]);
        let e_by = self.v("shr.u32", &[&by_norm, "23"]);

        self.mark_label(again.as_ref());
        let size = self.v("abs.f32", &[&val]);
        let e_val = self.v("shr.u32", &[&size, "23"]);
        let gap = self.v("sub.u32", &[&e_val, &e_by]);
        let normal_val = self.p("setp.gt.u32", &[&e_val, "0"]);
        let above = self.p("setp.gt.u32", &[&e_val, &e_by]);
        let big_gap = self.p("setp.ge.u32", &[&gap, "20"]);
        let use_scaled = self.p("and.pred", &[&normal_val, &above]);
        let use_scaled = self.p("and.pred", &[&use_scaled, &big_gap]);
        let shift_raw = self.v("sub.u32", &[&gap, "16"]);
        let shift = self.v("selp.b32", &[&shift_raw, "0", &use_scaled]);
        let s1 = self.v("shr.u32", &[&shift, "1"]);
        let s2 = self.v("sub.u32", &[&shift, &s1]);
        let f1 = self.v("add.u32", &[&s1, "127"]);
        let f1 = self.v("shl.b32", &[&f1, "23"]);
        let f2 = self.v("add.u32", &[&s2, "127"]);
        let f2 = self.v("shl.b32", &[&f2, "23"]);
        let of_big = self.v("mul.f32", &[&by_norm, &f1]);
        let of_big = self.v("mul.f32", &[&of_big, &f2]);
        let of = self.v("selp.b32", &[&of_big, &by, &use_scaled]);

        let count = self.v("div.rn.f32", &[&val, &of]);
        let count = self.v("and.b32", &[&count, "0xfffff000"]);
        let count = self.v("cvt.rzi.f32.f32", &[&count]);
        let minus = self.v("neg.f32", &[&count]);
        self.put(format!("fma.rn.f32 {val}, {minus}, {of}, {val};"));
        let size = self.v("abs.f32", &[&val]);
        let more = self.p("setp.ge.f32", &[&size, &by]);
        self.branch(again.as_ref(), Some((more.as_ref(), false)));
        self.mark_label(done.as_ref());

        let val = self.remainder_sign_fixup(false, a, &by, &val);
        let invalid_op = self.p("setp.ge.f32", &[&size0, &f32_bits(f32::INFINITY)]);
        let zero_b = self.p("setp.eq.f32", &[&by, &f32_bits(0.0)]);
        let nan_b = self.p("setp.neu.f32", &[b, b]);
        let bad = self.p("or.pred", &[&invalid_op, &zero_b]);
        let bad = self.p("or.pred", &[&bad, &nan_b]);
        self.v("selp.b32", &[&f32_bits(f32::NAN), &val, &bad])
    }

    /// `a` to the power `b` (`wide`: F64, `!wide`: pure-F32 with zero FP64 instructions), using
    /// double-precision hi+lo `log_in_two` so `b * ln(|a|)` keeps full precision into `exp`.
    fn power(&mut self, wide: bool, a: &str, b: &str) -> String {
        let f = FloatOps::of(wide);
        let far_bound = if wide { 800.0 } else { 110.0 };

        let size = self.op(f.bank, f.abs, &[a]);
        let [log, rest] = self.log_in_two(wide, &size);
        // The logarithm of zero and of infinity has one digit.
        let edge = self.log_edges(wide, &size, &log);
        let same = self.p(f.eq, &[&edge, &log]);
        let rest = self.op(f.bank, f.sel, &[&rest, &f.bits(0.0), &same]);
        let power = self.op(f.bank, f.mul, &[&edge, b]);
        let minus = self.op(f.bank, f.neg, &[&power]);
        let left = self.op(f.bank, f.fma, &[&edge, b, &minus]);
        let left = self.op(f.bank, f.fma, &[&rest, b, &left]);
        // Past these the exponential is zero or infinite.
        let far = self.op(f.bank, f.abs, &[&power]);
        let far = self.p(f.ge, &[&far, &f.bits(far_bound)]);
        let left = self.op(f.bank, f.sel, &[&f.bits(0.0), &left, &far]);
        let val = if wide {
            let val = self.exp_f64(&power);
            let bounded = self.p(f.lt, &[&val, &f64_bits(f64::INFINITY)]);
            let near = self.w("fma.rn.f64", &[&val, &left, &val]);
            self.w("selp.b64", &[&near, &val, &bounded])
        } else {
            self.exp_f32_hi_lo(&power, &left)
        };
        // Of a negative number only whole powers are numbers, and those that are odd are negative.
        let whole = self.op(f.bank, f.rni, &[b]);
        let part = self.p(f.neu, &[&whole, b]);
        let half = self.op(f.bank, f.mul, &[b, &f.bits(0.5)]);
        let even = self.op(f.bank, f.rni, &[&half]);
        let odd = self.p(f.neu, &[&even, &half]);
        let not_part = self.p("not.pred", &[&part]);
        let odd = self.p("and.pred", &[&odd, &not_part]);
        let signed = self.with_sign_in(f, &val, a);
        let val = self.op(f.bank, f.sel, &[&signed, &val, &odd]);
        let less = self.p(f.lt, &[a, &f.bits(0.0)]);
        let bounded = self.p(f.lt, &[&size, &f.bits(f64::INFINITY)]);
        let less = self.p("and.pred", &[&less, &bounded]);
        let none = self.p("and.pred", &[&less, &part]);
        let val = self.op(f.bank, f.sel, &[&f.bits(f64::NAN), &val, &none]);
        // Anything to the power 0 is 1, and so is 1 to any power, and -1 to an infinite one.
        let one = self.p(f.eq, &[b, &f.bits(0.0)]);
        let own = self.p(f.eq, &[a, &f.bits(1.0)]);
        let one = self.p("or.pred", &[&one, &own]);
        let unit = self.p(f.eq, &[&size, &f.bits(1.0)]);
        let far = self.op(f.bank, f.abs, &[b]);
        let far = self.p(f.eq, &[&far, &f.bits(f64::INFINITY)]);
        let far = self.p("and.pred", &[&unit, &far]);
        let one = self.p("or.pred", &[&one, &far]);
        self.op(f.bank, f.sel, &[&f.bits(1.0), &val, &one])
    }

    /// The angle of the point `(x, y)` (`wide`: F64, `!wide`: pure-F32 `<= 1 ULP` with zero FP64 ops).
    fn atan2(&mut self, wide: bool, y: &str, x: &str) -> String {
        use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};
        let f = FloatOps::of(wide);

        let (high, wide_x) = (self.op(f.bank, f.abs, &[y]), self.op(f.bank, f.abs, &[x]));
        let steep = self.p(f.gt, &[&high, &wide_x]);
        let (less, more) =
            (self.op(f.bank, f.sel, &[&wide_x, &high, &steep]), self.op(f.bank, f.sel, &[&high, &wide_x, &steep]));
        // The slope is from 0 to 1: 0 of nothing by nothing, and 1 of infinities alike.
        let slope = self.op(f.bank, f.div, &[&less, &more]);
        let nothing = self.p(f.eq, &[&more, &f.bits(0.0)]);
        let slope = self.op(f.bank, f.sel, &[&f.bits(0.0), &slope, &nothing]);
        let endless = self.p(f.eq, &[&less, &f.bits(f64::INFINITY)]);
        let slope = self.op(f.bank, f.sel, &[&f.bits(1.0), &slope, &endless]);
        // Past an eighth of a half turn, the angle from a quarter of one is less.
        let past = self.p(f.gt, &[&slope, &f.bits(0.414_213_562_373_095)]);
        let (over, under) = (self.op(f.bank, f.sub, &[&slope, &f.bits(1.0)]), self.op(f.bank, f.add, &[&slope, &f.bits(1.0)]));
        let turned = self.op(f.bank, f.div, &[&over, &under]);
        let of = self.op(f.bank, f.sel, &[&turned, &slope, &past]);
        let square = self.op(f.bank, f.mul, &[&of, &of]);
        let term = |nth: u32| {
            let size = 1.0 / f64::from(2 * nth + 1);
            if nth.is_multiple_of(2) { size } else { -size }
        };
        let angle = if wide {
            let series: Vec<f64> = (0..21).rev().map(term).collect();
            let from = self.op(f.bank, f.sel, &[&f.bits(FRAC_PI_4), &f.bits(0.0), &past]);
            let poly = self.polynomial(true, &square, &series);
            self.op(f.bank, f.fma, &[&poly, &of, &from])
        } else {
            const FRAC_PI_4_HI: f32 = FRAC_PI_4 as f32;
            const FRAC_PI_4_LO: f32 = (FRAC_PI_4 - FRAC_PI_4_HI as f64) as f32;
            let series: Vec<f64> = (1..=8).rev().map(term).collect();
            let poly = self.polynomial(false, &square, &series);
            let cube = self.v("mul.f32", &[&square, &of]);
            let tail = self.v("mul.f32", &[&poly, &cube]);
            let direct = self.v("add.f32", &[&of, &tail]);
            let fold_tail = self.v("add.f32", &[&tail, &f32_bits(FRAC_PI_4_LO)]);
            let fold_mid = self.v("add.f32", &[&of, &fold_tail]);
            let folded = self.v("add.f32", &[&f32_bits(FRAC_PI_4_HI), &fold_mid]);
            self.v("selp.b32", &[&folded, &direct, &past])
        };
        let other = if wide {
            self.w("sub.f64", &[&f64_bits(FRAC_PI_2), &angle])
        } else {
            const FRAC_PI_2_HI: f32 = FRAC_PI_2 as f32;
            const FRAC_PI_2_LO: f32 = (FRAC_PI_2 - FRAC_PI_2_HI as f64) as f32;
            let adj = self.v("sub.f32", &[&angle, &f32_bits(FRAC_PI_2_LO)]);
            self.v("sub.f32", &[&f32_bits(FRAC_PI_2_HI), &adj])
        };
        let angle = self.op(f.bank, f.sel, &[&other, &angle, &steep]);
        // By the sign bit, since -0 is on the other side too.
        let behind = self.p(f.lt_s, &[x, "0"]);
        let other = if wide {
            self.w("sub.f64", &[&f64_bits(PI), &angle])
        } else {
            const PI_HI: f32 = PI as f32;
            const PI_LO: f32 = (PI - PI_HI as f64) as f32;
            let adj = self.v("sub.f32", &[&angle, &f32_bits(PI_LO)]);
            self.v("sub.f32", &[&f32_bits(PI_HI), &adj])
        };
        let angle = self.op(f.bank, f.sel, &[&other, &angle, &behind]);
        let angle = self.with_sign_in(f, &angle, y);
        let sum = self.op(f.bank, f.add, &[x, y]);
        let none = self.p(f.neu, &[&high, &high]);
        let other = self.p(f.neu, &[&wide_x, &wide_x]);
        let none = self.p("or.pred", &[&none, &other]);
        self.op(f.bank, f.sel, &[&sum, &angle, &none])
    }

    pub(super) fn fma(&mut self, ty: Ty, a: &str, b: &str, c: &str) -> String {
        match ty {
            Ty::E2m1 => {
                let [a, b, c] = [a, b, c].map(|x| self.decode_fp4(x));
                let y = self.v("fma.rn.f32", &[&a, &b, &c]);
                return self.encode_fp4(&y);
            }
            Ty::F64 => return self.w("fma.rn.f64", &[a, b, c]),
            Ty::F32 => return self.v("fma.rn.f32", &[a, b, c]),
            // Widened BF16 registers store `(bf16 << 16) | 0x0000`, so the low lane computes
            // `+0.0 * +0.0 + +0.0 = 0x0000` while the high lane executes exact 1-cycle BF16 FMA.
            Ty::Bf16 => return self.v("fma.rn.bf16x2", &[a, b, c]),
            _ => {}
        }
        // For F16, every finite product `a * b` fits exactly in F32 (22 <= 24 bits, exponent in
        // [-48, +30]), so F32 TwoSum + round-to-odd + `cvt.rn.f16.f32` is bit-exact IEEE F16 FMA
        // with zero FP64 instructions.
        let product = self.v("mul.f32", &[a, b]);
        let sum = self.v("add.f32", &[&product, c]);
        let of_c = self.v("sub.f32", &[&sum, &product]);
        let of_product = self.v("sub.f32", &[&sum, &of_c]);
        let (rest, more) = (self.v("sub.f32", &[&product, &of_product]), self.v("sub.f32", &[c, &of_c]));
        let lost = self.v("add.f32", &[&rest, &more]);
        let size = self.v("abs.f32", &[&lost]);
        let some = self.p("setp.gt.f32", &[&size, &f32_bits(0.0)]);
        let last = self.v("and.b32", &[&sum, "1"]);
        let even = self.p("setp.eq.u32", &[&last, "0"]);
        let signs = self.v("xor.b32", &[&lost, &sum]);
        let against = self.p("setp.lt.s32", &[&signs, "0"]);
        let (less, more) = (self.v("sub.u32", &[&sum, "1"]), self.v("add.u32", &[&sum, "1"]));
        let next = self.v("selp.b32", &[&less, &more, &against]);
        let moves = self.p("and.pred", &[&some, &even]);
        let val = self.v("selp.b32", &[&next, &sum, &moves]);
        self.rounded(ty, val)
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
            Ty::E2m1 => {
                let [a, b] = [a, b].map(|x| self.decode_fp4(x));
                return self.compare(op, Ty::F32, &a, &b);
            }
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
            (Ty::E2m1, _) => {
                let x = self.decode_fp4(a);
                match to {
                    Ty::F16 | Ty::Bf16 | Ty::F32 => x,
                    _ => self.convert(Ty::F32, to, &x),
                }
            }
            (Ty::Pred, Ty::E2m1) => self.v("selp.b32", &["2", "0", a]),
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
