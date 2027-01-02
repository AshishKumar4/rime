//! Lowering of CHLO special, inverse-trig, hyperbolic, and top-k operations into core StableHLO
//! primitives so both Host and CUDA (fused `Loops`) share one exact implementation.

use crate::number::{Class, Element, Number};
use crate::program::{Binary, Body, Compare, Literal, Node, Op, Shape, Unary, Value};

use super::Maker;

impl Maker<'_> {
    fn float_splat(&mut self, element: Element, dims: &[u64], val: f64) -> Value {
        let mut bytes = vec![0u8; element.bytes()];
        Number::Float(val).write(element, &mut bytes);
        let lit = if dims.contains(&0) {
            Literal { bytes: Vec::new(), splat: false }
        } else {
            Literal { bytes, splat: true }
        };
        self.op(Op::Constant(lit), &[], element, dims)
    }

    fn fma(&mut self, a: Value, b: Value, c: Value) -> Value {
        self.like(Op::Fma, &[a, b, c])
    }

    fn horner(&mut self, x: Value, coeffs: &[f64]) -> Value {
        let Shape { element: w, dims } = self.shape(x);
        let mut acc = self.float_splat(w, &dims, coeffs[0]);
        for &c in &coeffs[1..] {
            let cv = self.float_splat(w, &dims, c);
            acc = self.fma(acc, x, cv);
        }
        acc
    }

    /// Eigen/XLA single-precision rational `erf(x)` (matching `rime-ptx` `hooks/emit.rs`).
    fn erf_f32(&mut self, x: Value) -> Value {
        const ALPHA: [f64; 7] = [
            -2.726_142_3e-10,
            2.770_681_4e-08,
            -2.101_024e-06,
            -5.692_506_4e-05,
            -7.349_906_3e-04,
            -2.954_6e-03,
            -1.609_603_3e-02,
        ];
        const BETA: [f64; 5] = [
            -1.456_607_2e-05,
            -2.133_740_6e-04,
            -1.682_827e-03,
            -7.373_329_2e-03,
            -1.426_474e-02,
        ];
        let Shape { element: w, dims } = self.shape(x);
        let lo = self.float_splat(w, &dims, -4.0);
        let hi = self.float_splat(w, &dims, 4.0);
        let neg_one = self.float_splat(w, &dims, -1.0);
        let one = self.float_splat(w, &dims, 1.0);
        let xc = self.op(Op::Clamp, &[lo, x, hi], w, &dims);
        let x2 = self.binary(Binary::Multiply, xc, xc);
        let p = self.horner(x2, &ALPHA);
        let num = self.binary(Binary::Multiply, p, xc);
        let den = self.horner(x2, &BETA);
        let raw = self.binary(Binary::Divide, num, den);
        self.op(Op::Clamp, &[neg_one, raw, one], w, &dims)
    }

    /// Cephes rational `erf(|x|)` on `[0, 1]` for `F64`.
    fn erf_f64_small(&mut self, ax: Value) -> Value {
        const T: [f64; 5] = [
            9.604_973_739_870_516e0,
            9.002_601_972_038_427e1,
            2.232_005_345_946_843e3,
            7.003_325_141_128_051e3,
            5.559_230_130_103_949e4,
        ];
        const U: [f64; 6] = [
            1.0,
            3.356_171_416_475_031e1,
            5.213_579_497_801_527e2,
            4.594_323_829_709_801e3,
            2.262_900_006_138_909_4e4,
            4.926_739_426_086_359e4,
        ];
        let ax2 = self.binary(Binary::Multiply, ax, ax);
        let t = self.horner(ax2, &T);
        let num = self.binary(Binary::Multiply, ax, t);
        let den = self.horner(ax2, &U);
        self.binary(Binary::Divide, num, den)
    }

    /// Cephes rational `erfc(|x|)` for `|x| >= 1.0` (`P/Q` on `[1, 8)`, `R/S` on `[8, inf)` for `F64`;
    /// `P/Q` on `[1, 10.5]` for `F32`, with `exp(-ax^2)` underflowing cleanly past the cutoff).
    fn erfc_pos_large(&mut self, ax: Value) -> Value {
        const P: [f64; 9] = [
            2.461_969_814_735_305e-10,
            5.641_895_648_310_688e-1,
            7.463_210_564_422_699e0,
            4.863_719_709_856_814e1,
            1.965_208_329_560_771e2,
            5.264_451_949_954_774e2,
            9.345_285_271_719_576e2,
            1.027_551_886_895_157_1e3,
            5.575_353_353_693_993e2,
        ];
        const Q: [f64; 9] = [
            1.0,
            1.322_819_511_547_45e1,
            8.670_721_408_859_897e1,
            3.549_377_788_878_199e2,
            9.757_085_017_432_055e2,
            1.823_909_166_879_097_4e3,
            2.246_337_608_187_109_8e3,
            1.656_663_091_941_613_5e3,
            5.575_353_408_177_277e2,
        ];
        const R: [f64; 6] = [
            5.641_895_835_477_551e-1,
            1.275_366_707_599_781e0,
            5.019_050_422_511_805e0,
            6.160_210_979_930_536e0,
            7.409_742_699_504_489e0,
            2.978_866_653_721_002_4e0,
        ];
        const S: [f64; 7] = [
            1.0,
            2.260_528_632_201_172_8e0,
            9.396_035_249_380_014e0,
            1.204_895_398_080_966_6e1,
            1.708_144_507_475_659e1,
            9.608_968_090_632_859e0,
            3.369_076_451_000_815e0,
        ];
        let Shape { element: w, dims } = self.shape(ax);
        let ax2 = self.binary(Binary::Multiply, ax, ax);
        let neg_ax2 = self.unary(Unary::Negate, ax2);
        let exp_neg_ax2 = self.unary(Unary::Exp, neg_ax2);
        let one = self.float_splat(w, &dims, 1.0);
        if w == Element::F32 {
            let cap = self.float_splat(w, &dims, 10.5);
            let safe_ax = self.op(Op::Clamp, &[one, ax, cap], w, &dims);
            let num = self.horner(safe_ax, &P);
            let den = self.horner(safe_ax, &Q);
            let ratio = self.binary(Binary::Divide, num, den);
            return self.binary(Binary::Multiply, exp_neg_ax2, ratio);
        }
        let eight = self.float_splat(w, &dims, 8.0);
        let cap = self.float_splat(w, &dims, 27.5);
        let mid_ax = self.op(Op::Clamp, &[one, ax, eight], w, &dims);
        let hi_ax = self.op(Op::Clamp, &[eight, ax, cap], w, &dims);
        let p_mid = self.horner(mid_ax, &P);
        let q_mid = self.horner(mid_ax, &Q);
        let r_mid = self.binary(Binary::Divide, p_mid, q_mid);
        let p_hi = self.horner(hi_ax, &R);
        let q_hi = self.horner(hi_ax, &S);
        let r_hi = self.binary(Binary::Divide, p_hi, q_hi);
        let is_mid = self.compare(Compare::Lt, ax, eight);
        let ratio = self.select(is_mid, r_mid, r_hi);
        self.binary(Binary::Multiply, exp_neg_ax2, ratio)
    }

    /// Computes `(erf(|x|), erfc(|x|))` for `F64` via Cephes rational approximants (1 division per branch).
    fn erf_erfc_f64_pos(&mut self, ax: Value) -> (Value, Value) {
        let Shape { element: w, dims } = self.shape(ax);
        let one = self.float_splat(w, &dims, 1.0);
        let is_small = self.compare(Compare::Lt, ax, one);
        let small_ax = self.select(is_small, ax, one);
        let erf_s = self.erf_f64_small(small_ax);
        let erfc_s = self.binary(Binary::Subtract, one, erf_s);
        let erfc_l = self.erfc_pos_large(ax);
        let erf_l = self.binary(Binary::Subtract, one, erfc_l);
        (self.select(is_small, erf_s, erf_l), self.select(is_small, erfc_s, erfc_l))
    }

    /// Computes `w = -log(1 - y^2) = -(log1p(-y) + log1p(y))` without catastrophic cancellation near `y = 1`.
    fn neg_log_one_minus_sq(&mut self, safe_ay: Value) -> Value {
        let neg_ay = self.unary(Unary::Negate, safe_ay);
        let l1 = self.unary(Unary::LogPlusOne, neg_ay);
        let l2 = self.unary(Unary::LogPlusOne, safe_ay);
        let sum_l = self.binary(Binary::Add, l1, l2);
        self.unary(Unary::Negate, sum_l)
    }

    /// Giles (2010) / StableHLO piecewise Horner polynomial for `F32` `erf_inv(|y|)` on `0 <= |y| < 1` (0 divisions).
    fn giles_erf_inv_f32_pos(&mut self, safe_ay: Value) -> Value {
        const CENTRAL: [f64; 9] = [
            2.810_226_36e-08,
            3.432_739_39e-07,
            -3.523_387_7e-06,
            -4.391_506_54e-06,
            2.185_808_7e-04,
            -1.253_725_03e-03,
            -4.177_681_64e-03,
            2.466_407_27e-01,
            1.501_409_41,
        ];
        const TAIL: [f64; 9] = [
            -2.002_142_57e-04,
            1.009_505_58e-04,
            1.349_343_22e-03,
            -3.673_428_44e-03,
            5.739_507_73e-03,
            -7.622_461_3e-03,
            9.438_870_47e-03,
            1.001_674_06,
            2.832_976_82,
        ];
        let Shape { element: w, dims } = self.shape(safe_ay);
        let w_val = self.neg_log_one_minus_sq(safe_ay);

        let five = self.float_splat(w, &dims, 5.0);
        let two_half = self.float_splat(w, &dims, 2.5);
        let three = self.float_splat(w, &dims, 3.0);
        let is_central = self.compare(Compare::Lt, w_val, five);
        let wc = self.binary(Binary::Subtract, w_val, two_half);
        let wt_in = self.binary(Binary::Maximum, w_val, five);
        let wt_root = self.unary(Unary::Sqrt, wt_in);
        let wt = self.binary(Binary::Subtract, wt_root, three);
        let p_c = self.horner(wc, &CENTRAL);
        let p_t = self.horner(wt, &TAIL);
        let poly = self.select(is_central, p_c, p_t);
        self.binary(Binary::Multiply, poly, safe_ay)
    }

    /// Giles (2010) / StableHLO 3-interval Horner polynomial for `F64` `erf_inv(|y|)` across the
    /// full `0 <= |y| < 1` domain including `f64::next_down(1.0)` (0 divisions, 22 FMAs).
    fn giles_erf_inv_f64_pos(&mut self, safe_ay: Value) -> Value {
        const W_LT_625: [f64; 23] = [
            -3.644_412_064_017_82e-21,
            -1.685_059_138_182_017e-19,
            1.285_848_071_525_64e-18,
            1.115_787_767_802_518e-17,
            -1.333_171_662_854_621e-16,
            2.097_276_787_596_856e-17,
            6.637_638_134_358_324e-15,
            -4.054_566_272_975_207e-14,
            -8.151_934_197_605_472e-14,
            2.633_509_315_308_232e-12,
            -1.297_513_325_345_353e-11,
            -5.415_412_054_294_628e-11,
            1.051_212_273_321_532e-09,
            -4.112_633_980_346_984e-09,
            -2.907_036_995_788_201e-08,
            4.234_787_782_793_24e-07,
            -1.365_469_200_083_468e-06,
            -1.388_252_336_278_647e-05,
            1.867_342_080_340_571e-04,
            -7.407_025_341_662_67e-04,
            -6.033_670_871_430_149e-03,
            2.401_581_824_255_896e-01,
            1.653_654_562_683_103,
        ];
        const W_LT_16: [f64; 19] = [
            2.213_737_692_177_579e-09,
            9.075_656_193_888_539e-08,
            -2.751_740_629_706_455e-07,
            1.823_962_921_438_923e-08,
            1.502_740_396_890_983e-06,
            -4.013_867_526_981_546e-06,
            2.923_444_908_995_545e-06,
            1.247_530_448_167_178e-05,
            -4.731_822_900_905_573e-05,
            6.828_485_145_957_318e-05,
            2.403_111_038_709_789e-05,
            -3.550_375_203_628_475e-04,
            9.532_893_797_373_805e-04,
            -1.688_275_556_023_505e-03,
            2.491_442_096_107_851e-03,
            -3.751_208_507_569_241e-03,
            5.370_914_553_590_064e-03,
            1.005_258_967_694_159,
            3.083_885_610_492_221,
        ];
        const W_GE_16: [f64; 17] = [
            -2.710_992_061_643_857e-11,
            -2.555_641_816_996_525e-10,
            1.507_657_269_350_055e-09,
            -3.789_465_440_126_737e-09,
            7.615_701_208_078_34e-9,
            -1.496_002_662_714_924e-08,
            2.914_795_345_090_108e-08,
            -6.771_199_775_845_234e-08,
            2.290_048_222_802_665e-07,
            -9.929_827_294_231_7e-07,
            4.526_062_597_223_154e-06,
            -1.968_177_810_553_167e-05,
            7.599_527_703_001_776e-05,
            -2.150_301_193_004_448e-04,
            -1.387_193_183_362_312e-04,
            1.010_300_464_864_534,
            4.849_906_401_408_584,
        ];
        let Shape { element: w, dims } = self.shape(safe_ay);
        let w_val = self.neg_log_one_minus_sq(safe_ay);

        let c625 = self.float_splat(w, &dims, 6.25);
        let c16 = self.float_splat(w, &dims, 16.0);
        let lt625 = self.compare(Compare::Lt, w_val, c625);
        let lt16 = self.compare(Compare::Lt, w_val, c16);

        let c3125 = self.float_splat(w, &dims, 3.125);
        let c325 = self.float_splat(w, &dims, 3.25);
        let c5 = self.float_splat(w, &dims, 5.0);
        let w_cent = self.binary(Binary::Subtract, w_val, c3125);
        let w_tail_in = self.binary(Binary::Maximum, w_val, c625);
        let sqrt_w = self.unary(Unary::Sqrt, w_tail_in);
        let shift = self.select(lt16, c325, c5);
        let w_tail = self.binary(Binary::Subtract, sqrt_w, shift);
        let t = self.select(lt625, w_cent, w_tail);

        let coeff_at = |m: &mut Self, i: usize| -> Value {
            let mut c = m.float_splat(w, &dims, W_LT_625[i]);
            if i < W_LT_16.len() {
                let c1 = m.float_splat(w, &dims, W_LT_16[i]);
                c = m.select(lt625, c, c1);
            }
            if i < W_GE_16.len() {
                let c2 = m.float_splat(w, &dims, W_GE_16[i]);
                c = m.select(lt16, c, c2);
            }
            c
        };
        let mut p = coeff_at(self, 0);
        for i in 1..W_GE_16.len() {
            let ci = coeff_at(self, i);
            p = self.fma(p, t, ci);
        }
        for i in W_GE_16.len()..W_LT_16.len() {
            let ci = coeff_at(self, i);
            let next = self.fma(p, t, ci);
            p = self.select(lt16, next, p);
        }
        for i in W_LT_16.len()..W_LT_625.len() {
            let ci = coeff_at(self, i);
            let next = self.fma(p, t, ci);
            p = self.select(lt625, next, p);
        }
        self.binary(Binary::Multiply, p, safe_ay)
    }

    /// Lowers a unary CHLO float/complex op (`erf`, `erfc`, `erf_inv`, `asin`, `acos`, `atan`,
    /// `sinh`, `cosh`, `asinh`, `acosh`, `atanh`, `conj`) into core StableHLO ops.
    pub(crate) fn chlo_unary(&mut self, short: &str, x: Value, result: Value) -> bool {
        let Shape { element: orig_el, dims } = self.shape(x);
        if short == "conj" {
            if orig_el.class() == Class::Complex {
                let re = self.op(Op::Unary(Unary::Real), &[x], orig_el.part(), &dims);
                let im = self.op(Op::Unary(Unary::Imag), &[x], orig_el.part(), &dims);
                let neg_im = self.unary(Unary::Negate, im);
                let out = self.op(Op::Binary(Binary::Complex), &[re, neg_im], orig_el, &dims);
                self.becomes(out, result);
                return true;
            }
            if orig_el.is_number() {
                self.becomes(x, result);
                return true;
            }
            return false;
        }
        if orig_el.class() != Class::Float || !orig_el.is_number() {
            return false;
        }
        let w = if orig_el == Element::F64 { Element::F64 } else { Element::F32 };
        let xw = self.convert(x, w);
        let zero = self.float_splat(w, &dims, 0.0);
        let one = self.float_splat(w, &dims, 1.0);
        let two = self.float_splat(w, &dims, 2.0);
        let half = self.float_splat(w, &dims, 0.5);
        let quarter = self.float_splat(w, &dims, 0.25);
        let ln2 = self.float_splat(w, &dims, std::f64::consts::LN_2);

        let out_w = match short {
            "atan" => self.binary(Binary::Atan2, xw, one),
            "asin" => {
                // `2 * atan2(x, 1 + sqrt((1 - x)*(1 + x)))` avoids cancellation near `|x| = 1`.
                let omx = self.binary(Binary::Subtract, one, xw);
                let opx = self.binary(Binary::Add, one, xw);
                let prod = self.binary(Binary::Multiply, omx, opx);
                let root = self.unary(Unary::Sqrt, prod);
                let denom = self.binary(Binary::Add, one, root);
                let a = self.binary(Binary::Atan2, xw, denom);
                self.binary(Binary::Multiply, two, a)
            }
            "acos" => {
                let omx = self.binary(Binary::Subtract, one, xw);
                let opx = self.binary(Binary::Add, one, xw);
                let prod = self.binary(Binary::Multiply, omx, opx);
                let root = self.unary(Unary::Sqrt, prod);
                self.binary(Binary::Atan2, root, xw)
            }
            "cosh" => {
                let ax = self.unary(Unary::Abs, xw);
                let shifted = self.binary(Binary::Subtract, ax, ln2);
                let half_e = self.unary(Unary::Exp, shifted);
                let inv = self.binary(Binary::Divide, quarter, half_e);
                self.binary(Binary::Add, half_e, inv)
            }
            "sinh" => {
                let ax = self.unary(Unary::Abs, xw);
                let small = self.compare(Compare::Lt, ax, one);
                let neg_x = self.unary(Unary::Negate, xw);
                let em1_p = self.unary(Unary::ExpMinusOne, xw);
                let em1_n = self.unary(Unary::ExpMinusOne, neg_x);
                let diff_small = self.binary(Binary::Subtract, em1_p, em1_n);
                let s_small = self.binary(Binary::Multiply, half, diff_small);

                let shifted = self.binary(Binary::Subtract, ax, ln2);
                let half_e = self.unary(Unary::Exp, shifted);
                let inv = self.binary(Binary::Divide, quarter, half_e);
                let mag = self.binary(Binary::Subtract, half_e, inv);
                let neg_mag = self.unary(Unary::Negate, mag);
                let is_neg = self.compare(Compare::Lt, xw, zero);
                let s_large = self.select(is_neg, neg_mag, mag);
                self.select(small, s_small, s_large)
            }
            "asinh" => {
                let ax = self.unary(Unary::Abs, xw);
                let big_thresh = self.float_splat(w, &dims, if w == Element::F64 { 1e150 } else { 1e10 });
                let is_big = self.compare(Compare::Ge, ax, big_thresh);
                let log_ax = self.unary(Unary::Log, ax);
                let large = self.binary(Binary::Add, log_ax, ln2);

                let safe_ax = self.select(is_big, one, ax);
                let ax2 = self.binary(Binary::Multiply, safe_ax, safe_ax);
                let op_ax2 = self.binary(Binary::Add, one, ax2);
                let root = self.unary(Unary::Sqrt, op_ax2);
                let denom = self.binary(Binary::Add, one, root);
                let term = self.binary(Binary::Divide, ax2, denom);
                let arg = self.binary(Binary::Add, safe_ax, term);
                let small = self.unary(Unary::LogPlusOne, arg);

                let mag = self.select(is_big, large, small);
                let neg_mag = self.unary(Unary::Negate, mag);
                let is_neg = self.compare(Compare::Lt, xw, zero);
                let is_zero = self.compare(Compare::Eq, xw, zero);
                let signed = self.select(is_neg, neg_mag, mag);
                self.select(is_zero, xw, signed)
            }
            "acosh" => {
                let big_thresh = self.float_splat(w, &dims, if w == Element::F64 { 1e150 } else { 1e10 });
                let is_lt_one = self.compare(Compare::Lt, xw, one);
                let is_big = self.compare(Compare::Ge, xw, big_thresh);
                let nan = self.float_splat(w, &dims, f64::NAN);

                let log_x = self.unary(Unary::Log, xw);
                let large = self.binary(Binary::Add, log_x, ln2);

                let safe_big = self.select(is_big, one, xw);
                let safe_x = self.select(is_lt_one, one, safe_big);
                let xm1 = self.binary(Binary::Subtract, safe_x, one);
                let xp1 = self.binary(Binary::Add, safe_x, one);
                let prod = self.binary(Binary::Multiply, xm1, xp1);
                let root = self.unary(Unary::Sqrt, prod);
                let arg = self.binary(Binary::Add, xm1, root);
                let small = self.unary(Unary::LogPlusOne, arg);

                let valid = self.select(is_big, large, small);
                self.select(is_lt_one, nan, valid)
            }
            "atanh" => {
                let neg_x = self.unary(Unary::Negate, xw);
                let lp = self.unary(Unary::LogPlusOne, xw);
                let ln = self.unary(Unary::LogPlusOne, neg_x);
                let diff = self.binary(Binary::Subtract, lp, ln);
                self.binary(Binary::Multiply, half, diff)
            }
            "erf" => {
                if w == Element::F32 {
                    self.erf_f32(xw)
                } else {
                    let ax = self.unary(Unary::Abs, xw);
                    let (erf_pos, _) = self.erf_erfc_f64_pos(ax);
                    let neg_erf = self.unary(Unary::Negate, erf_pos);
                    let is_neg = self.compare(Compare::Lt, xw, zero);
                    let is_zero = self.compare(Compare::Eq, xw, zero);
                    let signed = self.select(is_neg, neg_erf, erf_pos);
                    self.select(is_zero, xw, signed)
                }
            }
            "erfc" => {
                let ax = self.unary(Unary::Abs, xw);
                let erfc_pos = if w == Element::F32 {
                    let is_small = self.compare(Compare::Lt, ax, one);
                    let erf_s = self.erf_f32(ax);
                    let erfc_s = self.binary(Binary::Subtract, one, erf_s);
                    let erfc_l = self.erfc_pos_large(ax);
                    self.select(is_small, erfc_s, erfc_l)
                } else {
                    self.erf_erfc_f64_pos(ax).1
                };
                let is_neg = self.compare(Compare::Lt, xw, zero);
                let refl = self.binary(Binary::Subtract, two, erfc_pos);
                self.select(is_neg, refl, erfc_pos)
            }
            "erf_inv" => {
                let ay = self.unary(Unary::Abs, xw);
                let is_nan = self.compare(Compare::Ne, xw, xw);
                let is_gt_one = self.compare(Compare::Gt, ay, one);
                let invalid = self.binary(Binary::Or, is_nan, is_gt_one);
                let is_one = self.compare(Compare::Eq, ay, one);
                let is_in_range = self.compare(Compare::Lt, ay, one);
                let safe_ay = self.select(is_in_range, ay, half);

                let cur = if w == Element::F64 {
                    self.giles_erf_inv_f64_pos(safe_ay)
                } else {
                    self.giles_erf_inv_f32_pos(safe_ay)
                };

                let nan = self.float_splat(w, &dims, f64::NAN);
                let inf = self.float_splat(w, &dims, f64::INFINITY);
                let one_or_cur = self.select(is_one, inf, cur);
                let mag = self.select(invalid, nan, one_or_cur);
                let neg_mag = self.unary(Unary::Negate, mag);
                let is_neg = self.compare(Compare::Lt, xw, zero);
                let is_zero = self.compare(Compare::Eq, xw, zero);
                let signed = self.select(is_neg, neg_mag, mag);
                self.select(is_zero, xw, signed)
            }
            _ => return false,
        };
        let out = self.convert(out_w, orig_el);
        self.becomes(out, result);
        true
    }

    /// Lowers `chlo.next_after(x, y)` for IEEE 754 float types (`F16`/`BF16`/`F32`/`F64`).
    pub(crate) fn chlo_next_after(&mut self, x: Value, y: Value, result: Value) -> bool {
        let Shape { element: el, dims } = self.shape(x);
        if el.class() != Class::Float || !el.is_number() {
            return false;
        }
        let u_ty = match el.width() {
            16 => Element::U16,
            32 => Element::U32,
            64 => Element::U64,
            _ => return false,
        };
        let sign_bit = (1u64 << (el.width() - 1)) as i64;
        let abs_mask = ((1u64 << (el.width() - 1)) - 1) as i64;

        let xb = self.bits(x, u_ty);
        let sign_c = self.all(u_ty, &dims, sign_bit);
        let abs_c = self.all(u_ty, &dims, abs_mask);
        let zero_u = self.all(u_ty, &dims, 0);
        let one_u = self.all(u_ty, &dims, 1);
        let neg_min_sub = self.all(u_ty, &dims, sign_bit | 1);
        let zero_f = self.float_splat(el, &dims, 0.0);

        let mag = self.binary(Binary::And, xb, abs_c);
        let x_is_zero = self.compare(Compare::Eq, mag, zero_u);
        let sign_masked = self.binary(Binary::And, xb, sign_c);
        let x_is_neg = self.compare(Compare::Ne, sign_masked, zero_u);
        let x_lt_y = self.compare(Compare::Lt, x, y);
        let y_lt_zero = self.compare(Compare::Lt, y, zero_f);

        let inc = self.binary(Binary::Add, xb, one_u);
        let dec = self.binary(Binary::Subtract, xb, one_u);
        let step_up = self.compare(Compare::Ne, x_lt_y, x_is_neg);
        let nonzero_next = self.select(step_up, inc, dec);
        let zero_next = self.select(y_lt_zero, neg_min_sub, one_u);
        let next_bits = self.select(x_is_zero, zero_next, nonzero_next);
        let next_f = self.bits(next_bits, el);

        let x_eq_y = self.compare(Compare::Eq, x, y);
        let x_nan = self.compare(Compare::Ne, x, x);
        let y_nan = self.compare(Compare::Ne, y, y);
        let any_nan = self.binary(Binary::Or, x_nan, y_nan);
        let nan_prop = self.binary(Binary::Add, x, y);
        let non_nan = self.select(x_eq_y, y, next_f);
        let res = self.select(any_nan, nan_prop, non_nan);
        self.becomes(res, result);
        true
    }

    /// Lowers `chlo.top_k(operand, k, largest) -> (values, indices)` via `Iota` + `Sort` along
    /// the last axis (with deterministic tie-breaking on smaller index) + `Slice(0..k)`.
    pub(crate) fn chlo_top_k(
        &mut self,
        operand: Value,
        k: u64,
        largest: bool,
        results: [Value; 2],
    ) {
        let Shape { element: el, dims } = self.shape(operand);
        let last = dims.len() - 1;
        let idx = self.iota(Element::S32, &dims, last);

        // Comparator body `(a_val, b_val, a_idx, b_idx) -> Pred`:
        // `(a_val > b_val) || (a_val == b_val && a_idx < b_idx)` when `largest`, else `<`.
        let mut cmp_maker = Maker { values: self.values, bodies: self.bodies, nodes: Vec::new() };
        let a_val = cmp_maker.value(el, &[]);
        let b_val = cmp_maker.value(el, &[]);
        let a_idx = cmp_maker.value(Element::S32, &[]);
        let b_idx = cmp_maker.value(Element::S32, &[]);
        let dir = if largest { Compare::Gt } else { Compare::Lt };
        let (strict, eq) = if el.class() == Class::Float {
            (
                cmp_maker.op(Op::Order(dir), &[a_val, b_val], Element::Pred, &[]),
                cmp_maker.op(Op::Order(Compare::Eq), &[a_val, b_val], Element::Pred, &[]),
            )
        } else {
            (
                cmp_maker.compare(dir, a_val, b_val),
                cmp_maker.compare(Compare::Eq, a_val, b_val),
            )
        };
        let idx_lt = cmp_maker.compare(Compare::Lt, a_idx, b_idx);
        let tie = cmp_maker.binary(Binary::And, eq, idx_lt);
        let before = cmp_maker.binary(Binary::Or, strict, tie);
        let cmp_nodes = cmp_maker.nodes;
        let body = self.bodies.len();
        self.bodies.push(Body { args: vec![a_val, b_val, a_idx, b_idx], nodes: cmp_nodes, results: vec![before] });

        if k == dims[last] {
            self.nodes.push(Node {
                op: Op::Sort { dim: last, body },
                operands: vec![operand, idx],
                results: vec![results[0], results[1]],
                captures: Vec::new(),
            });
            return;
        }
        let sorted_val = self.value(el, &dims);
        let sorted_idx = self.value(Element::S32, &dims);
        self.nodes.push(Node {
            op: Op::Sort { dim: last, body },
            operands: vec![operand, idx],
            results: vec![sorted_val, sorted_idx],
            captures: Vec::new(),
        });
        let start = vec![0; dims.len()];
        let stride = vec![1; dims.len()];
        self.nodes.push(Node {
            op: Op::Slice { start: start.clone(), stride: stride.clone() },
            operands: vec![sorted_val],
            results: vec![results[0]],
            captures: Vec::new(),
        });
        self.nodes.push(Node {
            op: Op::Slice { start, stride },
            operands: vec![sorted_idx],
            results: vec![results[1]],
            captures: Vec::new(),
        });
    }
}
