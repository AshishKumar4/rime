//! Exact `f64` summation: a Kulisch superaccumulator.
//!
//! Every finite `f64` is an integer multiple of `2^-1074` (the least subnormal) below `2^1024` in
//! magnitude: `±significand · 2^(shift - 1074)` with a 53-bit significand and `shift ≤ 2045`. The
//! exact sum of any of them is therefore an integer count of `2^-1074`, which [`ExactSum`] keeps in
//! [`SUM_LIMBS`] two's-complement 64-bit limbs and rounds once, to nearest with ties to even, when
//! it [finishes](ExactSum::finish).

/// The limbs of an [`ExactSum`]. A summand is below `2^2098` counts of `2^-1074`, so 34 limbs
/// (2176 bits, `±2^2175`) hold the exact sum of any `2^77` summands without wrapping: more than the
/// `u64` count of them an [`ExactSum`] keeps.
pub const SUM_LIMBS: usize = 34;

/// The bits of `+inf`.
const INFINITY_BITS: u64 = 0x7ff0_0000_0000_0000;

/// The bits of the quiet NaN a NaN sum finishes as.
pub const QUIET_NAN_BITS: u64 = 0x7ff8_0000_0000_0000;

/// An order-independent exact `f64` accumulator. The finite summands' exact sum is an integer
/// count of `2^-1074` in two's complement; [`finish`](Self::finish) rounds it once to nearest, ties
/// to even, overflowing to an infinity, an exact zero finishing as `+0.0`. A non-finite summand adds
/// in IEEE arithmetic beside it (`non_finite`, `0.0` until one arrives), and once there is one it is
/// the result: `+inf` and `-inf` make NaN, and NaN stays, finishing as the quiet NaN
/// [`QUIET_NAN_BITS`] whatever bits the platform's arithmetic gave it. The order of the summands
/// never changes the result, and for non-negative summands a subset never sums to more.
/// Allocation-free.
#[derive(Debug, Clone, Copy)]
pub struct ExactSum {
    limbs: [u64; SUM_LIMBS],
    non_finite: f64,
    /// How many finite summands the limbs hold (merged sums' too), saturating at `u64::MAX`: below
    /// it, the limbs' two's complement is their exact sum.
    terms: u64,
}

impl Default for ExactSum {
    fn default() -> Self {
        Self {
            limbs: [0; SUM_LIMBS],
            non_finite: 0.0,
            terms: 0,
        }
    }
}

impl ExactSum {
    pub fn new() -> Self {
        Self::default()
    }

    /// Back to the empty sum.
    pub fn reset(&mut self) {
        self.limbs = [0; SUM_LIMBS];
        self.non_finite = 0.0;
        self.terms = 0;
    }

    /// Adds `x`: a finite one's exact count of `2^-1074` into the limbs, any other into
    /// `non_finite`.
    pub fn add(&mut self, x: f64) {
        self.add_scaled(x, 0);
    }

    /// Adds `x · 2^t` exactly: a finite `x`'s count shifted `t` bits up into the limbs while it stays
    /// below `2^2098` (`|x · 2^t| < 2^1024`, where an `f64` product would overflow), else an infinity
    /// of `x`'s sign into `non_finite`; any other `x` into `non_finite`.
    pub fn add_scaled(&mut self, x: f64, t: usize) {
        if !x.is_finite() {
            self.non_finite += x;
            return;
        }
        self.terms = self.terms.saturating_add(1);
        let bits = x.to_bits();
        // A zero of either sign adds nothing (pricing adds every field of a sparse `Work`).
        if bits.is_multiple_of(1 << 63) {
            return;
        }
        let biased = (bits >> 52) % 0x800;
        let fraction = bits % (1 << 52);
        // `x = ±significand · 2^(shift - 1074)`; a subnormal's significand is its fraction.
        let (significand, unscaled) = if biased == 0 {
            (fraction, 0)
        } else {
            (fraction + (1 << 52), (biased - 1) as usize)
        };
        // The scaled count's top bit is `shift + width - 1`: it fits below bit 2098 exactly where
        // `t` leaves the significand's `width` bits room above `unscaled` (a subnormal's are fewer
        // than 53, so it scales further).
        let width = (64 - significand.leading_zeros()) as usize;
        if t > 2098 - unscaled - width {
            self.non_finite += if bits >> 63 == 0 {
                f64::INFINITY
            } else {
                f64::NEG_INFINITY
            };
            return;
        }
        let shift = unscaled + t;
        let limb = shift / 64;
        let offset = shift % 64;
        let low = significand << offset;
        let high = if offset == 0 {
            0
        } else {
            significand >> (64 - offset)
        };
        if bits >> 63 == 0 {
            self.add_at(limb, low, high);
        } else {
            self.subtract_at(limb, low, high);
        }
    }

    /// Adds `n · x · 2^scale` exactly: `x · 2^(scale + t)` for each bit `t` set in `n`.
    pub fn add_times(&mut self, n: u64, x: f64, scale: usize) {
        let mut t = 0;
        while t < 64 {
            if (n >> t) % 2 == 1 {
                self.add_scaled(x, scale + t);
            }
            t += 1;
        }
    }

    /// Adds `other`'s sum: its limbs, as two's complement, and its non-finite summands.
    pub fn merge(&mut self, other: &ExactSum) {
        let mut carry = 0u64;
        let mut i = 0;
        while i < SUM_LIMBS {
            let a = self.limbs[i];
            let sum = a.wrapping_add(other.limbs[i]);
            let total = sum.wrapping_add(carry);
            self.limbs[i] = total;
            carry = u64::from(sum < a) + u64::from(total < sum);
            i += 1;
        }
        self.non_finite += other.non_finite;
        self.terms = self.terms.saturating_add(other.terms);
    }

    /// Whether every summand so far was finite and the limbs hold their exact sum (fewer than
    /// `u64::MAX` of them).
    pub fn is_finite(&self) -> bool {
        self.non_finite == 0.0 && self.terms < u64::MAX
    }

    /// Whether the limbs' exact sum is at least `other`'s (both finite): the sign of their difference.
    pub fn at_least(&self, other: &ExactSum) -> bool {
        let mut borrow = 0u64;
        let mut top = 0u64;
        let mut i = 0;
        while i < SUM_LIMBS {
            let a = self.limbs[i];
            let diff = a.wrapping_sub(other.limbs[i]);
            let total = diff.wrapping_sub(borrow);
            borrow = u64::from(a < other.limbs[i]) + u64::from(diff < borrow);
            top = total;
            i += 1;
        }
        top >> 63 == 0
    }

    /// Whether the limbs' exact sum is zero.
    pub fn is_zero(&self) -> bool {
        let mut i = 0;
        while i < SUM_LIMBS && self.limbs[i] == 0 {
            i += 1;
        }
        i == SUM_LIMBS
    }

    /// Whether the limbs' exact sum is below zero (two's complement's top bit).
    pub fn is_negative(&self) -> bool {
        self.limbs[SUM_LIMBS - 1] >> 63 == 1
    }

    /// Adds `low + high · 2^64` at limb `limb` (`limb + 1 < SUM_LIMBS`), carrying up; a carry out
    /// of the top limb wraps, as two's complement does.
    fn add_at(&mut self, limb: usize, low: u64, high: u64) {
        let a = self.limbs[limb];
        let sum = a.wrapping_add(low);
        self.limbs[limb] = sum;
        let b = self.limbs[limb + 1];
        let next = b.wrapping_add(high);
        let carried = next.wrapping_add(u64::from(sum < a));
        self.limbs[limb + 1] = carried;
        // At most one of the two additions into limb `limb + 1` wraps (`high < 2^53`).
        let mut carry = u64::from(next < b) + u64::from(carried < next);
        let mut i = limb + 2;
        while carry != 0 && i < SUM_LIMBS {
            let v = self.limbs[i].wrapping_add(1);
            self.limbs[i] = v;
            carry = u64::from(v == 0);
            i += 1;
        }
    }

    /// Subtracts `low + high · 2^64` at limb `limb` (`limb + 1 < SUM_LIMBS`), borrowing up; a borrow
    /// out of the top limb wraps, as two's complement does.
    fn subtract_at(&mut self, limb: usize, low: u64, high: u64) {
        let a = self.limbs[limb];
        self.limbs[limb] = a.wrapping_sub(low);
        let borrowed = u64::from(a < low);
        let b = self.limbs[limb + 1];
        let next = b.wrapping_sub(high);
        self.limbs[limb + 1] = next.wrapping_sub(borrowed);
        // At most one of the two subtractions from limb `limb + 1` wraps (`high < 2^53`).
        let mut borrow = u64::from(b < high) + u64::from(next < borrowed);
        let mut i = limb + 2;
        while borrow != 0 && i < SUM_LIMBS {
            let v = self.limbs[i];
            self.limbs[i] = v.wrapping_sub(1);
            borrow = u64::from(v == 0);
            i += 1;
        }
    }

    /// The exact sum rounded once to nearest, ties to even: `±inf` from `2^1024` on (where a tie
    /// rounds to the even infinity), an exact zero as `+0.0`; `non_finite` once a summand was not
    /// finite, a NaN as the quiet NaN [`QUIET_NAN_BITS`].
    pub fn finish(&self) -> f64 {
        if !self.non_finite.is_finite() {
            if self.non_finite.is_nan() {
                return f64::from_bits(QUIET_NAN_BITS);
            }
            return self.non_finite;
        }
        let negative = self.limbs[SUM_LIMBS - 1] >> 63;
        let mut magnitude = self.limbs;
        if negative == 1 {
            negate(&mut magnitude);
        }
        let mut top = SUM_LIMBS;
        while top > 0 && magnitude[top - 1] == 0 {
            top -= 1;
        }
        if top == 0 {
            return 0.0;
        }
        let sign = negative << 63;
        // The magnitude's highest set bit: below bit 53 it is exact, its bits a subnormal's or
        // (from bit 52) the least normal binade's.
        let high_bit = 64 * (top - 1) + 63 - magnitude[top - 1].leading_zeros() as usize;
        if high_bit < 53 {
            return f64::from_bits(sign + magnitude[0]);
        }
        // 53 significant bits above `shift`, then the round bit and the sticky bits below it: the
        // value is `significand · 2^(shift - 1074)`, biased exponent `shift + 1`, and a significand
        // rounded up to `2^53` carries into the exponent field.
        let shift = high_bit - 52;
        let mut significand = bits_from(&magnitude, shift);
        if bit_at(&magnitude, shift - 1)
            && (significand % 2 == 1 || any_below(&magnitude, shift - 1))
        {
            significand += 1;
        }
        if shift >= 2046 {
            return f64::from_bits(sign + INFINITY_BITS);
        }
        f64::from_bits(sign + ((shift as u64) << 52) + significand)
    }
}

/// `limbs` negated, as two's complement.
fn negate(limbs: &mut [u64; SUM_LIMBS]) {
    let mut carry = 1u64;
    let mut i = 0;
    while i < SUM_LIMBS {
        let w = (u64::MAX - limbs[i]).wrapping_add(carry);
        if carry == 1 {
            carry = u64::from(w == 0);
        }
        limbs[i] = w;
        i += 1;
    }
}

/// The bits of `limbs` from bit `from` up, as many as a `u64` holds (`from < 64 · SUM_LIMBS`): the
/// two limbs' parts are disjoint, so their sum is their union.
fn bits_from(limbs: &[u64; SUM_LIMBS], from: usize) -> u64 {
    let limb = from / 64;
    let offset = from % 64;
    let low = limbs[limb] >> offset;
    if offset == 0 || limb + 1 == SUM_LIMBS {
        low
    } else {
        low + (limbs[limb + 1] << (64 - offset))
    }
}

/// Bit `at` of `limbs` (`at < 64 · SUM_LIMBS`).
fn bit_at(limbs: &[u64; SUM_LIMBS], at: usize) -> bool {
    (limbs[at / 64] >> (at % 64)) % 2 == 1
}

/// Whether any bit of `limbs` below bit `at` is set (`at < 64 · SUM_LIMBS`).
fn any_below(limbs: &[u64; SUM_LIMBS], at: usize) -> bool {
    let limb = at / 64;
    let mut i = 0;
    while i < limb && limbs[i] == 0 {
        i += 1;
    }
    i < limb || !limbs[limb].is_multiple_of(1u64 << (at % 64))
}

/// A recorder standing in for an accumulator in Kani harnesses about who feeds it: `limbs[0]`
/// counts the summands and `limbs[1..]` keep their bits in order, so a harness reads the summands
/// an accumulator was fed without the model checker reasoning about the sum.
#[cfg(kani)]
impl ExactSum {
    pub fn kani_record(&mut self, x: f64) {
        let n = self.limbs[0] as usize;
        self.limbs[1 + n] = x.to_bits();
        self.limbs[0] += 1;
    }

    /// The recorder's count (`0`), then each summand's bits in order (`1..`).
    pub fn kani_recorded(&self, i: usize) -> u64 {
        self.limbs[i]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sum(values: &[f64]) -> f64 {
        let mut acc = ExactSum::new();
        for &v in values {
            acc.add(v);
        }
        acc.finish()
    }

    fn pow2(e: i32) -> f64 {
        f64::from_bits(((1023 + e) as u64) << 52)
    }

    #[test]
    fn sums_exactly_in_any_order_and_rounds_once_to_nearest_even() {
        // Cancellation across the whole range leaves the small terms exactly.
        let wide = [
            1e240, 1e200, 1e160, 1e120, 1e80, 1e40, 1.0, 1e-40, 1e-80, 1e-120, 1e-160, -1e240,
            -1e200, -1e160, -1e120, -1e80, -1e40,
        ];
        let mut reversed = wide;
        reversed.reverse();
        assert_eq!(sum(&wide), sum(&reversed));
        assert_eq!(sum(&wide), 1.0);
        // Past 2^1024 midway and back: no intermediate overflow.
        assert_eq!(sum(&[pow2(1023), pow2(1023), -pow2(1023)]), pow2(1023));
        assert_eq!(sum(&[f64::MAX, f64::MAX, -f64::MAX, -f64::MAX, 42.5]), 42.5);
        // Three halves of 2^-53 above 1: 1 + 1.5 ulp rounds to 1 + 2 ulp; one half ties to even 1.
        let half_ulp = pow2(-53);
        assert_eq!(
            sum(&[1.0, half_ulp, half_ulp, half_ulp]),
            1.0 + 2.0 * pow2(-52)
        );
        assert_eq!(sum(&[1.0, half_ulp]), 1.0);
        assert_eq!(sum(&[-1.0, -half_ulp]), -1.0);
        assert_eq!(
            sum(&[-1.0, -half_ulp, -half_ulp, -half_ulp]),
            -1.0 - 2.0 * pow2(-52)
        );
    }

    #[test]
    fn overflows_to_infinity_at_the_tie_and_keeps_subnormals_exact() {
        // M + b + c sits below the overflow tie (2^1024 - 2^970) in every order; + 2^864 ties to
        // the even infinity, of either sign.
        let (p970, p917, p864) = (pow2(970), pow2(917), pow2(864));
        let (b, c) = (p970 - p917, p917 - p864);
        for order in [[f64::MAX, b, c], [b, c, f64::MAX], [c, f64::MAX, b]] {
            assert_eq!(sum(&order), f64::MAX);
            assert_eq!(sum(&[order[0], order[1], order[2], p864]), f64::INFINITY);
            let negated = order.map(|v| -v);
            assert_eq!(sum(&negated), -f64::MAX);
            assert_eq!(
                sum(&[negated[0], negated[1], negated[2], -p864]),
                f64::NEG_INFINITY
            );
        }
        // Subnormals: a million of the least one, and a residue across f64::MAX.
        let least = f64::from_bits(1);
        let mut acc = ExactSum::new();
        for _ in 0..1_000_000 {
            acc.add(least);
        }
        assert_eq!(acc.finish().to_bits(), 1_000_000);
        assert_eq!(sum(&[f64::MAX, least, -f64::MAX]).to_bits(), 1);
        // The subnormals' top doubled is the least normal, exactly; the first rounding is in the
        // binade of 2^-1021 (quantum 2^-1073), where half a quantum ties to the even significand.
        let half_least_normal = f64::from_bits(1 << 51);
        assert_eq!(sum(&[half_least_normal, half_least_normal]), pow2(-1022));
        assert_eq!(sum(&[pow2(-1021), least]), pow2(-1021));
        assert_eq!(
            sum(&[pow2(-1021), least, least, least]),
            pow2(-1021) + 4.0 * least
        );
        assert_eq!(sum(&[-pow2(-1021), -least]), -pow2(-1021));
        assert_eq!(
            sum(&[-pow2(-1021), -least, -least, -least]),
            -pow2(-1021) - 4.0 * least
        );
    }

    #[test]
    fn scales_exactly_below_two_to_the_1024_and_overflows_from_there() {
        let scaled = |x: f64, t: usize| {
            let mut acc = ExactSum::new();
            acc.add_scaled(x, t);
            acc
        };
        // The least subnormal has one significant bit: 2^-1074 · 2^2046 is 2^972, and · 2^2097 the
        // largest power below 2^1024, both exact; · 2^2098 is 2^1024, an infinity of its sign.
        let least = f64::from_bits(1);
        assert_eq!(scaled(least, 2046).finish(), pow2(972));
        let top = scaled(least, 2097);
        assert!(top.is_finite());
        assert_eq!(top.finish(), pow2(1023));
        assert_eq!(scaled(least, 2098).finish(), f64::INFINITY);
        assert_eq!(scaled(-least, 2098).finish(), f64::NEG_INFINITY);
        // The largest subnormal has 52: (2^52 - 1) · 2^972 still fits, · 2^973 does not.
        let largest = f64::from_bits((1 << 52) - 1);
        assert_eq!(scaled(largest, 2046).finish(), largest * pow2(1023) * pow2(1023));
        assert_eq!(scaled(largest, 2047).finish(), f64::INFINITY);
        // A normal's 53 leave f64::MAX no room.
        assert_eq!(scaled(f64::MAX, 0).finish(), f64::MAX);
        assert_eq!(scaled(f64::MAX, 1).finish(), f64::INFINITY);
    }

    #[test]
    fn non_finite_summands_decide_and_zeros_finish_positive() {
        assert_eq!(sum(&[1.0, f64::INFINITY, -3.0]), f64::INFINITY);
        assert_eq!(
            sum(&[f64::NEG_INFINITY, f64::MAX, f64::MAX]),
            f64::NEG_INFINITY
        );
        assert_eq!(
            sum(&[f64::INFINITY, 2.0, f64::NEG_INFINITY]).to_bits(),
            QUIET_NAN_BITS
        );
        assert_eq!(sum(&[f64::NAN, f64::INFINITY]).to_bits(), QUIET_NAN_BITS);
        let signalling = f64::from_bits(0xfff4_0000_0000_0001);
        assert_eq!(sum(&[1.0, signalling]).to_bits(), QUIET_NAN_BITS);
        assert_eq!(sum(&[-0.0, -0.0]).to_bits(), 0.0f64.to_bits());
        assert_eq!(sum(&[]).to_bits(), 0.0f64.to_bits());
        assert_eq!(sum(&[-2.5, 2.5]).to_bits(), 0.0f64.to_bits());
        let mut acc = ExactSum::new();
        acc.add(f64::NAN);
        acc.add(1.0);
        acc.reset();
        acc.add(1.0);
        assert_eq!(acc.finish(), 1.0);
    }
}
