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

    /// Computes `(erf(|x|), erfc(|x|))` for non-negative `ax` in working float type `w` (`F32` or `F64`)
    /// using Kummer's positive-term series on `[0, split)` and Laplace's positive continued fraction
    /// on `[split, inf)` (zero catastrophic cancellation and full machine precision on both `F32`/`F64`).
    fn erf_erfc_pos(&mut self, ax: Value) -> (Value, Value) {
        let Shape { element: w, dims } = self.shape(ax);
        let is_f64 = w == Element::F64;
        let (split, kummer_n, cf_m) = if is_f64 { (2.0, 36usize, 40usize) } else { (1.25, 22usize, 24usize) };
        let one = self.float_splat(w, &dims, 1.0);
        let two = self.float_splat(w, &dims, 2.0);
        let inv_sqrt_pi = self.float_splat(w, &dims, std::f64::consts::FRAC_2_SQRT_PI * 0.5);
        let two_over_sqrt_pi = self.float_splat(w, &dims, std::f64::consts::FRAC_2_SQRT_PI);

        let ax2 = self.binary(Binary::Multiply, ax, ax);
        let neg_ax2 = self.unary(Unary::Negate, ax2);
        let exp_neg_ax2 = self.unary(Unary::Exp, neg_ax2);

        // Kummer's series: `erf(ax) = (2/sqrt(pi)) * ax * exp(-ax^2) * S(2*ax^2)`
        // where `S(z) = 1 + (z/3)*(1 + (z/5)*(...))`.
        let z = self.binary(Binary::Multiply, two, ax2);
        let mut s = one;
        for k in (1..=kummer_n).rev() {
            let inv_denom = self.float_splat(w, &dims, 1.0 / (2 * k + 1) as f64);
            let scale = self.binary(Binary::Multiply, z, inv_denom);
            s = self.fma(s, scale, one);
        }
        let erf_small = self.binary(Binary::Multiply, two_over_sqrt_pi, ax);
        let erf_small = self.binary(Binary::Multiply, erf_small, exp_neg_ax2);
        let erf_small = self.binary(Binary::Multiply, erf_small, s);
        let erfc_small = self.binary(Binary::Subtract, one, erf_small);

        // Laplace's continued fraction for `ax >= split`:
        // `erfc(ax) = exp(-ax^2) / (sqrt(pi) * cf)`, `cf = ax + (1/2)/(ax + (2/2)/(ax + ...))`.
        let split_c = self.float_splat(w, &dims, split);
        let is_large = self.compare(Compare::Ge, ax, split_c);
        let safe_ax = self.select(is_large, ax, split_c);
        let mut cf = safe_ax;
        for k in (1..=cf_m).rev() {
            let num = self.float_splat(w, &dims, 0.5 * k as f64);
            let ratio = self.binary(Binary::Divide, num, cf);
            cf = self.binary(Binary::Add, safe_ax, ratio);
        }
        let erfc_large = self.binary(Binary::Multiply, exp_neg_ax2, inv_sqrt_pi);
        let erfc_large = self.binary(Binary::Divide, erfc_large, cf);
        let erf_large = self.binary(Binary::Subtract, one, erfc_large);

        let erf_pos = self.select(is_large, erf_large, erf_small);
        let erfc_pos = self.select(is_large, erfc_large, erfc_small);
        (erf_pos, erfc_pos)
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
                let ax = self.unary(Unary::Abs, xw);
                let (erf_pos, _) = self.erf_erfc_pos(ax);
                let neg_erf = self.unary(Unary::Negate, erf_pos);
                let is_neg = self.compare(Compare::Lt, xw, zero);
                let is_zero = self.compare(Compare::Eq, xw, zero);
                let signed = self.select(is_neg, neg_erf, erf_pos);
                self.select(is_zero, xw, signed)
            }
            "erfc" => {
                let ax = self.unary(Unary::Abs, xw);
                let (_, erfc_pos) = self.erf_erfc_pos(ax);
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

                // Winitzki analytical initial guess: `a = 8*(pi - 3) / (3*pi*(4 - pi))`.
                const PI: f64 = std::f64::consts::PI;
                let a_val = 8.0 * (PI - 3.0) / (3.0 * PI * (4.0 - PI));
                let inv_a = self.float_splat(w, &dims, 1.0 / a_val);
                let two_over_pi_a = self.float_splat(w, &dims, 2.0 / (PI * a_val));
                let neg_ay = self.unary(Unary::Negate, safe_ay);
                let s1 = self.unary(Unary::LogPlusOne, neg_ay);
                let s2 = self.unary(Unary::LogPlusOne, safe_ay);
                let s = self.binary(Binary::Add, s1, s2);
                let half_s = self.binary(Binary::Multiply, half, s);
                let t = self.binary(Binary::Add, two_over_pi_a, half_s);
                let t2 = self.binary(Binary::Multiply, t, t);
                let s_over_a = self.binary(Binary::Multiply, s, inv_a);
                let rad1 = self.binary(Binary::Subtract, t2, s_over_a);
                let rad1 = self.binary(Binary::Maximum, rad1, zero);
                let root1 = self.unary(Unary::Sqrt, rad1);
                let rad2 = self.binary(Binary::Subtract, root1, t);
                let rad2 = self.binary(Binary::Maximum, rad2, zero);
                let mut cur = self.unary(Unary::Sqrt, rad2);

                // Two cubic-convergence Halley iterations reach `< 1 ULP` across `(-1, 1)` in both F32 & F64.
                let tail_thresh = self.float_splat(w, &dims, 0.75);
                let is_tail = self.compare(Compare::Gt, safe_ay, tail_thresh);
                let one_minus_ay = self.binary(Binary::Subtract, one, safe_ay);
                let two_over_sqrt_pi = self.float_splat(w, &dims, std::f64::consts::FRAC_2_SQRT_PI);
                for _ in 0..2 {
                    let (erf_cur, erfc_cur) = self.erf_erfc_pos(cur);
                    let diff_mid = self.binary(Binary::Subtract, erf_cur, safe_ay);
                    let diff_tail = self.binary(Binary::Subtract, one_minus_ay, erfc_cur);
                    let diff = self.select(is_tail, diff_tail, diff_mid);
                    let cur2 = self.binary(Binary::Multiply, cur, cur);
                    let neg_cur2 = self.unary(Unary::Negate, cur2);
                    let exp_neg = self.unary(Unary::Exp, neg_cur2);
                    let deriv = self.binary(Binary::Multiply, two_over_sqrt_pi, exp_neg);
                    let u = self.binary(Binary::Divide, diff, deriv);
                    let denom = self.fma(cur, u, one);
                    let step = self.binary(Binary::Divide, u, denom);
                    cur = self.binary(Binary::Subtract, cur, step);
                }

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

        let sorted_val = self.value(el, &dims);
        let sorted_idx = self.value(Element::S32, &dims);
        self.nodes.push(Node {
            op: Op::Sort { dim: last, body },
            operands: vec![operand, idx],
            results: vec![sorted_val, sorted_idx],
            captures: Vec::new(),
        });
        let top_val = self.slice(sorted_val, last, (0, k));
        let top_idx = self.slice(sorted_idx, last, (0, k));
        self.becomes(top_val, results[0]);
        self.becomes(top_idx, results[1]);
    }
}
