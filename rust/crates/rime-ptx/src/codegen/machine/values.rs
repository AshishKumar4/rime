//! What registers hold, over the lanes of a warp (`#![forbid(unsafe_code)]`).
//!
//! Loop counters, shared addresses and tensor data are the same in every lane, or in every lane that still
//! runs, so [`Regs`] keeps such a value once and an instruction on them costs one evaluation. Values that
//! differ are kept lane by lane in arrays the compiler can vectorize over. How a value is kept never changes
//! what an instruction computes: [`eval_val`] alone says that.

use crate::codegen::inst::ScalarOp;
use crate::codegen::semantics::{self, BF16, Comparison, E2M1, E4M3, E5M2, F16, F32, F64, Format, Rounding};

pub(super) const LANES: usize = 32;
pub(super) const ALL_LANES: u32 = u32::MAX;

/// The lanes of `mask`, lowest first.
pub(super) fn lanes(mask: u32) -> LaneIter {
    LaneIter(mask)
}

#[derive(Debug, Clone, Copy)]
pub(super) struct LaneIter(u32);

impl Iterator for LaneIter {
    type Item = usize;

    fn next(&mut self) -> Option<usize> {
        if self.0 == 0 {
            return None;
        }
        let lane = self.0.trailing_zeros() as usize;
        self.0 &= self.0 - 1;
        Some(lane)
    }
}

/// Which global load supplied each byte of a register, plus one. A packed
/// pair can transport a loaded half alongside a computed half, or halves
/// coming from two different packets. Arithmetic consumes its operands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Payload([u32; 8]);

impl Payload {
    pub(super) const EMPTY: Self = Self([0; 8]);

    pub(super) fn loaded(pc: usize, bytes: u32) -> Self {
        let mut payload = Self::EMPTY;
        payload.0[..bytes.min(8) as usize].fill(pc as u32 + 1);
        payload
    }

    pub(super) fn loads(self) -> impl Iterator<Item = usize> {
        self.0.into_iter().enumerate()
            .filter(move |&(at, origin)| origin != 0 && (at == 0 || self.0[at - 1] != origin))
            .map(|(_, origin)| origin as usize - 1)
    }

    pub(super) fn bytes(self, at: u32, count: u32) -> Self {
        let mut part = Self::EMPTY;
        part.insert(0, self, at, count);
        part
    }

    pub(super) fn insert(&mut self, at: u32, src: Self, start: u32, count: u32) {
        let (at, start, count) = (at as usize, start as usize, count as usize);
        self.0[at..at + count].copy_from_slice(&src.0[start..start + count]);
    }

    pub(super) fn replace(mut self, other: Self, touched: u8) -> Self {
        for (i, tag) in self.0.iter_mut().enumerate() {
            if touched & (1 << i) != 0 {
                *tag = other.0[i];
            }
        }
        self
    }

    fn converted(self, bytes: u32) -> Self {
        let mut result = Self::EMPTY;
        result.0[..bytes as usize].fill(self.0.into_iter().max().unwrap());
        result
    }
}

/// A register or memory value: its bits, or the statement that made it unknown.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Val {
    /// The value; for an unknown one, the range its low 32 bits lie in (`high << 32 | low`), which
    /// bounds the addresses that data-dependent indexing can reach.
    pub(super) bits: u64,
    /// 0 when known, else 1 + the statement the unknown came from.
    pub(super) by: u32,
    /// The value still represents a load payload, possibly repacked or
    /// converted. Arithmetic retains its diagnostic origin but ends staging.
    pub(super) payload: Payload,
}

/// The range of an unknown 32-bit value nothing bounds.
pub(super) const ANYTHING: u64 = (u32::MAX as u64) << 32;
/// `Val::by` of a value nothing ever wrote.
pub(super) const NOTHING: u32 = u32::MAX;

impl Val {
    pub(super) const NEVER_WRITTEN: Self = Self { bits: ANYTHING, by: NOTHING, payload: Payload::EMPTY };

    pub(super) const fn known(bits: u64) -> Self {
        Self { bits, by: 0, payload: Payload::EMPTY }
    }

    pub(super) const fn unknown(pc: usize) -> Self {
        Self { bits: ANYTHING, by: pc as u32 + 1, payload: Payload::EMPTY }
    }

    /// An unknown value from the same source as `by`, within `low..=high`.
    pub(super) const fn within(low: u64, high: u64, by: u32) -> Self {
        if high > u32::MAX as u64 {
            return Self { bits: ANYTHING, by, payload: Payload::EMPTY };
        }
        Self { bits: high << 32 | low, by, payload: Payload::EMPTY }
    }

    pub(super) const fn is_known(self) -> bool {
        self.by == 0
    }

    /// The range of the low 32 bits.
    pub(super) const fn bounds(self) -> (u64, u64) {
        let low = self.bits & 0xffff_ffff;
        if self.is_known() { (low, low) } else { (low, self.bits >> 32) }
    }
}

/// Two numbers of a narrower type side by side, the first of them in the higher bits.
const fn pair(to: Format, saturates: bool, high: u64, low: u64) -> u64 {
    let high = semantics::convert(F32, to, Rounding::Nearest, saturates, high);
    let low = semantics::convert(F32, to, Rounding::Nearest, saturates, low);
    semantics::joined(to.width(), high, low)
}

/// `op` on known operands, by [`semantics`]. `None` where a target only comes near to the result.
#[inline(always)]
pub(super) const fn eval_scalar(op: ScalarOp, s: [u64; 3]) -> Option<u64> {
    use Comparison::{Eq, Ge, Gt, Le, Lt, Ne};
    use Rounding::{Down, Nearest, Up, Zero};
    use semantics as sem;
    let [a, b, c] = s;
    // Of a register of 64 bits, those that one of 32 has.
    let (x, y, z) = (sem::low(32, a), sem::low(32, b), sem::low(32, c));
    Some(match op {
        ScalarOp::MovU64 | ScalarOp::MovB64 | ScalarOp::CvtaParamU64 | ScalarOp::CvtaGlobalU64 => a,
        ScalarOp::MovB32 | ScalarOp::MovF32 | ScalarOp::MovS32 | ScalarOp::MovU32 => x,
        ScalarOp::CvtS32U32 | ScalarOp::CvtU32S32 | ScalarOp::CvtU32U64 | ScalarOp::CvtU64U32 => x,
        ScalarOp::MovB16 | ScalarOp::MovU16 | ScalarOp::CvtU16U32 | ScalarOp::CvtU32U16 => sem::low(16, a),
        ScalarOp::CvtS64S32 => sem::extended(32, a),
        ScalarOp::MovPred => sem::low(1, a),
        ScalarOp::SelpF32 | ScalarOp::SelpU32 | ScalarOp::SelpB32 => sem::select(c != 0, x, y),
        ScalarOp::SelpU16 => sem::low(16, sem::select(c != 0, a, b)),
        ScalarOp::SelpB64 => sem::select(c != 0, a, b),

        ScalarOp::AndPred | ScalarOp::AndB64 => a & b,
        ScalarOp::OrPred | ScalarOp::OrB64 => a | b,
        ScalarOp::XorPred | ScalarOp::XorB64 => a ^ b,
        ScalarOp::NotPred => sem::not(1, a),
        ScalarOp::AndB32 => x & y,
        ScalarOp::OrB32 => x | y,
        ScalarOp::XorB32 => x ^ y,
        ScalarOp::NotB32 => sem::not(32, a),
        ScalarOp::NotB64 => sem::not(64, a),
        ScalarOp::ShlB32 => sem::shl(32, a, b),
        ScalarOp::ShlB64 => sem::shl(64, a, b),
        ScalarOp::ShrU32 => sem::shr(false, 32, a, b),
        ScalarOp::ShrU64 => sem::shr(false, 64, a, b),
        ScalarOp::ShrS32 => sem::shr(true, 32, a, b),
        ScalarOp::ShrS64 => sem::shr(true, 64, a, b),
        ScalarOp::ShfRB32 => sem::funnel(a, b, c),
        ScalarOp::PrmtB32 => sem::prmt(a, b, c),
        ScalarOp::ClzB32 => sem::clz(32, a),
        ScalarOp::ClzB64 => sem::clz(64, a),
        ScalarOp::PopcB32 => sem::popc(32, a),
        ScalarOp::PopcB64 => sem::popc(64, a),

        ScalarOp::AddU32 => sem::int_add(32, a, b),
        ScalarOp::AddU64 => sem::int_add(64, a, b),
        ScalarOp::SubU32 => sem::int_sub(32, a, b),
        ScalarOp::SubU64 => sem::int_sub(64, a, b),
        ScalarOp::NegS32 => sem::int_neg(32, a),
        ScalarOp::NegS64 => sem::int_neg(64, a),
        ScalarOp::AbsS32 => sem::int_abs(32, a),
        ScalarOp::AbsS64 => sem::int_abs(64, a),
        ScalarOp::MulLoU32 => sem::mul_lo(32, a, b),
        ScalarOp::MulLoU64 => sem::mul_lo(64, a, b),
        ScalarOp::MulHiU64 => sem::mul_hi(64, a, b),
        ScalarOp::MulWideU32 => sem::mul_wide(a, b),
        ScalarOp::MadWideU32 => sem::mul_wide(a, b).wrapping_add(c),
        ScalarOp::MadLoU32 => sem::mad_lo(32, a, b, c),
        ScalarOp::MadLoU64 => sem::mad_lo(64, a, b, c),
        ScalarOp::DivU32 => sem::int_div(false, 32, a, b),
        ScalarOp::DivU64 => sem::int_div(false, 64, a, b),
        ScalarOp::DivS32 => sem::int_div(true, 32, a, b),
        ScalarOp::DivS64 => sem::int_div(true, 64, a, b),
        ScalarOp::RemU32 => sem::int_rem(false, 32, a, b),
        ScalarOp::RemU64 => sem::int_rem(false, 64, a, b),
        ScalarOp::RemS32 => sem::int_rem(true, 32, a, b),
        ScalarOp::RemS64 => sem::int_rem(true, 64, a, b),
        ScalarOp::MaxU32 => sem::int_min_max(false, true, 32, a, b),
        ScalarOp::MaxU64 => sem::int_min_max(false, true, 64, a, b),
        ScalarOp::MaxS32 => sem::int_min_max(true, true, 32, a, b),
        ScalarOp::MaxS64 => sem::int_min_max(true, true, 64, a, b),
        ScalarOp::MinU32 => sem::int_min_max(false, false, 32, a, b),
        ScalarOp::MinU64 => sem::int_min_max(false, false, 64, a, b),
        ScalarOp::MinS32 => sem::int_min_max(true, false, 32, a, b),
        ScalarOp::MinS64 => sem::int_min_max(true, false, 64, a, b),
        ScalarOp::SetpEqS32 | ScalarOp::SetpEqU32 => sem::int_compare(Eq, false, 32, a, b) as u64,
        ScalarOp::SetpEqU64 => sem::int_compare(Eq, false, 64, a, b) as u64,
        ScalarOp::SetpNeU32 => sem::int_compare(Ne, false, 32, a, b) as u64,
        ScalarOp::SetpNeU64 => sem::int_compare(Ne, false, 64, a, b) as u64,
        ScalarOp::SetpLtU32 => sem::int_compare(Lt, false, 32, a, b) as u64,
        ScalarOp::SetpLtU64 => sem::int_compare(Lt, false, 64, a, b) as u64,
        ScalarOp::SetpLtS32 => sem::int_compare(Lt, true, 32, a, b) as u64,
        ScalarOp::SetpLtS64 => sem::int_compare(Lt, true, 64, a, b) as u64,
        ScalarOp::SetpLeU32 => sem::int_compare(Le, false, 32, a, b) as u64,
        ScalarOp::SetpLeU64 => sem::int_compare(Le, false, 64, a, b) as u64,
        ScalarOp::SetpLeS32 => sem::int_compare(Le, true, 32, a, b) as u64,
        ScalarOp::SetpLeS64 => sem::int_compare(Le, true, 64, a, b) as u64,
        ScalarOp::SetpGtU32 => sem::int_compare(Gt, false, 32, a, b) as u64,
        ScalarOp::SetpGtU64 => sem::int_compare(Gt, false, 64, a, b) as u64,
        ScalarOp::SetpGtS32 => sem::int_compare(Gt, true, 32, a, b) as u64,
        ScalarOp::SetpGtS64 => sem::int_compare(Gt, true, 64, a, b) as u64,
        ScalarOp::SetpGeU32 => sem::int_compare(Ge, false, 32, a, b) as u64,
        ScalarOp::SetpGeU64 => sem::int_compare(Ge, false, 64, a, b) as u64,
        ScalarOp::SetpGeS32 => sem::int_compare(Ge, true, 32, a, b) as u64,
        ScalarOp::SetpGeS64 => sem::int_compare(Ge, true, 64, a, b) as u64,

        ScalarOp::AbsF32 => sem::abs(F32, x),
        ScalarOp::AbsF64 => sem::abs(F64, a),
        ScalarOp::NegF32 => sem::neg(F32, x),
        ScalarOp::NegF64 => sem::neg(F64, a),
        ScalarOp::AddF32 | ScalarOp::AddRnF32 => sem::add(F32, Nearest, x, y),
        ScalarOp::AddF32x2 => {
            let high = sem::add(F32, Nearest, sem::low(32, a >> 32), sem::low(32, b >> 32));
            let low = sem::add(F32, Nearest, x, y);
            sem::joined(32, high, low)
        }
        ScalarOp::AddF64 => sem::add(F64, Nearest, a, b),
        ScalarOp::SubF32 | ScalarOp::SubRnF32 => sem::sub(F32, Nearest, x, y),
        ScalarOp::SubF64 => sem::sub(F64, Nearest, a, b),
        ScalarOp::MulF32 | ScalarOp::MulRnF32 => sem::mul(F32, Nearest, x, y),
        ScalarOp::MulRnF32x2 => {
            let high = sem::mul(F32, Nearest, sem::low(32, a >> 32), sem::low(32, b >> 32));
            let low = sem::mul(F32, Nearest, x, y);
            sem::joined(32, high, low)
        }
        ScalarOp::MulF64 => sem::mul(F64, Nearest, a, b),
        ScalarOp::FmaF32 => sem::fma(F32, Nearest, x, y, z),
        ScalarOp::FmaF32x2 => {
            let high = sem::fma(F32, Nearest, sem::low(32, a >> 32), sem::low(32, b >> 32), sem::low(32, c >> 32));
            let low = sem::fma(F32, Nearest, x, y, z);
            sem::joined(32, high, low)
        }
        // Each half its own BF16 `a * b + c`, rounded once; PTX keeps a subnormal operand as it is.
        ScalarOp::FmaBf16x2 => {
            let high = sem::fma(BF16, Nearest, sem::low(16, x >> 16), sem::low(16, y >> 16), sem::low(16, z >> 16));
            let low = sem::fma(BF16, Nearest, sem::low(16, x), sem::low(16, y), sem::low(16, z));
            sem::joined(16, high, low)
        }
        ScalarOp::FmaF64 => sem::fma(F64, Nearest, a, b, c),
        ScalarOp::DivF32 => sem::div(F32, Nearest, x, y),
        ScalarOp::DivF64 => sem::div(F64, Nearest, a, b),
        ScalarOp::SqrtApproxF32 | ScalarOp::SqrtF32 => sem::sqrt(F32, Nearest, x),
        ScalarOp::SqrtF64 => sem::sqrt(F64, Nearest, a),
        ScalarOp::MaxF32 => sem::min_max(F32, true, false, x, y),
        ScalarOp::MinF32 => sem::min_max(F32, false, false, x, y),
        ScalarOp::MaxNanF32 => sem::min_max(F32, true, true, x, y),
        ScalarOp::MinNanF32 => sem::min_max(F32, false, true, x, y),
        ScalarOp::SetpEqF32 => sem::compare(F32, Eq, false, x, y) as u64,
        ScalarOp::SetpEqF64 => sem::compare(F64, Eq, false, a, b) as u64,
        // False of what is no number, unlike `neu`.
        ScalarOp::SetpNeF32 => sem::compare(F32, Ne, false, x, y) as u64,
        ScalarOp::SetpNeuF32 => sem::compare(F32, Ne, true, x, y) as u64,
        ScalarOp::SetpNeuF64 => sem::compare(F64, Ne, true, a, b) as u64,
        ScalarOp::SetpLtF32 => sem::compare(F32, Lt, false, x, y) as u64,
        ScalarOp::SetpLtF64 => sem::compare(F64, Lt, false, a, b) as u64,
        ScalarOp::SetpLeF32 => sem::compare(F32, Le, false, x, y) as u64,
        ScalarOp::SetpLeF64 => sem::compare(F64, Le, false, a, b) as u64,
        ScalarOp::SetpGtF32 => sem::compare(F32, Gt, false, x, y) as u64,
        ScalarOp::SetpGtF64 => sem::compare(F64, Gt, false, a, b) as u64,
        ScalarOp::SetpGeF32 => sem::compare(F32, Ge, false, x, y) as u64,
        ScalarOp::SetpGeF64 => sem::compare(F64, Ge, false, a, b) as u64,
        ScalarOp::SetpNanF32 => (F32.is_nan(x) || F32.is_nan(y)) as u64,
        ScalarOp::RoundF32 => sem::whole(F32, Nearest, x),
        ScalarOp::RoundF64 => sem::whole(F64, Nearest, a),
        ScalarOp::FloorF32 => sem::whole(F32, Down, x),
        ScalarOp::FloorF64 => sem::whole(F64, Down, a),
        ScalarOp::CeilF32 => sem::whole(F32, Up, x),
        ScalarOp::CeilF64 => sem::whole(F64, Up, a),
        ScalarOp::TruncF32 => sem::whole(F32, Zero, x),
        ScalarOp::TruncF64 => sem::whole(F64, Zero, a),

        ScalarOp::CvtF64F32 => sem::convert(F32, F64, Nearest, false, x),
        ScalarOp::CvtF32F64 => sem::convert(F64, F32, Nearest, false, a),
        ScalarOp::CutF32F64 => sem::convert(F64, F32, Zero, false, a),
        ScalarOp::CvtF32U32 => sem::int_to_float(F32, Nearest, false, 32, a),
        ScalarOp::CvtF32S32 => sem::int_to_float(F32, Nearest, true, 32, a),
        ScalarOp::CvtF32U64 => sem::int_to_float(F32, Nearest, false, 64, a),
        ScalarOp::CvtF32S64 => sem::int_to_float(F32, Nearest, true, 64, a),
        ScalarOp::CutF32U32 => sem::int_to_float(F32, Zero, false, 32, a),
        ScalarOp::CutF32S32 => sem::int_to_float(F32, Zero, true, 32, a),
        ScalarOp::CutF32U64 => sem::int_to_float(F32, Zero, false, 64, a),
        ScalarOp::CutF32S64 => sem::int_to_float(F32, Zero, true, 64, a),
        ScalarOp::CvtF64U32 => sem::int_to_float(F64, Nearest, false, 32, a),
        ScalarOp::CvtF64S32 => sem::int_to_float(F64, Nearest, true, 32, a),
        ScalarOp::CvtF64U64 => sem::int_to_float(F64, Nearest, false, 64, a),
        ScalarOp::CvtF64S64 => sem::int_to_float(F64, Nearest, true, 64, a),
        ScalarOp::CvtU32F32 => sem::float_to_int(F32, Zero, false, 32, x),
        ScalarOp::CvtS32F32 => sem::float_to_int(F32, Zero, true, 32, x),
        ScalarOp::CvtU64F32 => sem::float_to_int(F32, Zero, false, 64, x),
        ScalarOp::CvtS64F32 => sem::float_to_int(F32, Zero, true, 64, x),
        ScalarOp::CvtU32F64 => sem::float_to_int(F64, Zero, false, 32, a),
        ScalarOp::CvtS32F64 => sem::float_to_int(F64, Zero, true, 32, a),
        ScalarOp::CvtU64F64 => sem::float_to_int(F64, Zero, false, 64, a),
        ScalarOp::CvtS64F64 => sem::float_to_int(F64, Zero, true, 64, a),

        ScalarOp::CvtF32Bf16 => sem::convert(BF16, F32, Nearest, false, sem::low(16, a)),
        ScalarOp::CvtF32F16 => sem::convert(F16, F32, Nearest, false, sem::low(16, a)),
        ScalarOp::CvtBf16F32 => sem::convert(F32, BF16, Nearest, false, x),
        ScalarOp::CvtF16F32 => sem::convert(F32, F16, Nearest, false, x),
        ScalarOp::CvtBf16x2F32 => pair(BF16, false, x, y),
        ScalarOp::CvtF16x2F32 => pair(F16, false, x, y),
        ScalarOp::CvtE4m3x2F32 => pair(E4M3, true, x, y),
        ScalarOp::CvtE5m2x2F32 => pair(E5M2, true, x, y),
        ScalarOp::CvtE2m1x2F32 => pair(E2M1, true, x, y),
        ScalarOp::CvtF16x2E2m1x2 => {
            let (high, low) = (sem::low(4, a / 16), sem::low(4, a));
            let [high, low] = [
                sem::convert(E2M1, F16, Nearest, false, high),
                sem::convert(E2M1, F16, Nearest, false, low),
            ];
            sem::joined(16, high, low)
        }
        ScalarOp::CvtF16x2E4m3x2 => {
            let (high, low) = (sem::low(8, a / 256), sem::low(8, a));
            let [high, low] = [
                sem::convert(E4M3, F16, Nearest, false, high),
                sem::convert(E4M3, F16, Nearest, false, low),
            ];
            sem::joined(16, high, low)
        }
        ScalarOp::CvtF16x2E5m2x2 => {
            let (high, low) = (sem::low(8, a / 256), sem::low(8, a));
            let [high, low] = [
                sem::convert(E5M2, F16, Nearest, false, high),
                sem::convert(E5M2, F16, Nearest, false, low),
            ];
            sem::joined(16, high, low)
        }

        ScalarOp::DivApproxF32
        | ScalarOp::DivFullF32
        | ScalarOp::Ex2F32
        | ScalarOp::Ex2FtzF32
        | ScalarOp::Lg2F32
        | ScalarOp::Lg2FtzF32
        | ScalarOp::RcpF32
        | ScalarOp::RcpFtzF32
        | ScalarOp::RsqrtF32
        | ScalarOp::RsqrtFtzF32
        | ScalarOp::TanhF32 => return None,
    })
}

/// Moves, conversions and byte-aligned repacks transport data. Selection
/// follows the chosen value in `eval_val`.
fn transported(op: ScalarOp, a: Val, b: Val) -> Payload {
    use ScalarOp::*;
    let (x, y) = (a.payload, b.payload);
    match op {
        MovB16 | MovU16 | CvtU16U32 | CvtU32U16 => x.bytes(0, 2),
        MovB32 | MovF32 | MovS32 | MovU32 | CvtS32U32 | CvtU32S32 | CvtU32U64 | CvtU64U32 => x.bytes(0, 4),
        MovB64 | MovU64 => x,
        ShlB32 | ShlB64 | ShrU32 | ShrU64 if b.is_known() && b.bits.is_multiple_of(8) => {
            let width = if matches!(op, ShlB32 | ShrU32) { 4 } else { 8 };
            let shift = (b.bits / 8).min(width) as u32;
            let count = width as u32 - shift;
            if matches!(op, ShlB32 | ShlB64) {
                let mut dst = Payload::EMPTY;
                dst.insert(shift, x, 0, count);
                dst
            } else {
                x.bytes(shift, count)
            }
        }
        AndB32 | AndB64 if a.is_known() || b.is_known() => {
            let (src, mask) = if a.is_known() { (y, a.bits) } else { (x, b.bits) };
            let mut dst = Payload::EMPTY;
            let width = if op == AndB32 { 4 } else { 8 };
            for i in 0..width {
                if mask >> (i * 8) & 255 == 255 {
                    dst.0[i] = src.0[i];
                }
            }
            dst
        }
        CvtF32Bf16 | CvtF32F16 => x.bytes(0, 2).converted(4),
        CvtBf16F32 | CvtF16F32 => x.converted(2),
        CvtBf16x2F32 | CvtF16x2F32 | CvtE4m3x2F32 | CvtE5m2x2F32 => {
            let n = if matches!(op, CvtBf16x2F32 | CvtF16x2F32) { 2 } else { 1 };
            let mut dst = y.converted(n);
            dst.insert(n, x.converted(n), 0, n);
            dst
        }
        CvtF16x2E4m3x2 | CvtF16x2E5m2x2 => {
            let mut dst = x.bytes(0, 1).converted(2);
            dst.insert(2, x.bytes(1, 1).converted(2), 0, 2);
            dst
        }
        CvtF16x2E2m1x2 => x.bytes(0, 1).converted(4),
        CvtE2m1x2F32 => Payload(std::array::from_fn(|i| x.0[i].max(y.0[i]))).converted(1),
        CvtF32F64 | CvtF32S32 | CvtF32S64 | CvtF32U32 | CvtF32U64 | CutF32F64 | CutF32S32 | CutF32S64
        | CutF32U32 | CutF32U64 | CvtS32F32 | CvtS32F64 | CvtU32F32 | CvtU32F64 => x.converted(4),
        CvtF64F32 | CvtF64S32 | CvtF64S64 | CvtF64U32 | CvtF64U64 | CvtS64F32 | CvtS64F64 | CvtU64F32
        | CvtU64F64 | CvtS64S32 => x.converted(8),
        _ => Payload::EMPTY,
    }
}

/// `op` on values, some unknown: known where the known operands or the unknowns' ranges alone
/// decide the result, else as tight a range as they give.
pub(super) fn eval_val(op: ScalarOp, s: [Val; 3], arity: usize, pc: usize) -> Val {
    let sources = &s[..arity];
    let Some(by) = sources.iter().filter(|v| !v.is_known()).map(|v| v.by).max() else {
        return match eval_scalar(op, s.map(|v| v.bits)) {
            Some(bits) => Val::known(bits),
            None => Val::unknown(pc),
        };
    };
    let has = |bits: u64| sources.contains(&Val::known(bits));
    let [a, b, c] = s;
    let ((a0, a1), (b0, b1)) = (a.bounds(), b.bounds());
    let payload = transported(op, a, b);
    let within = |low, high| Val { payload, ..Val::within(low, high, by) };
    let decided = |always: bool, never: bool| match (always, never) {
        (true, _) => Val::known(1),
        (_, true) => Val::known(0),
        _ => within(0, 1),
    };
    // Below 2^31 signed and unsigned order agree.
    let signless = a1 < 1 << 31 && b1 < 1 << 31;
    match op {
        ScalarOp::AndB32 => {
            let high = a1.min(b1);
            if high == 0 { Val::known(0) } else { within(0, high) }
        }
        ScalarOp::AndPred | ScalarOp::MulLoU64 | ScalarOp::MulWideU32 if has(0) => Val::known(0),
        ScalarOp::OrPred if has(1) => Val::known(1),
        ScalarOp::OrB32 | ScalarOp::XorB32 => within(0, (a1.max(b1) + 1).next_power_of_two() - 1),
        ScalarOp::AddU32 => within(a0 + b0, a1 + b1),
        ScalarOp::SubU32 if a0 >= b1 => within(a0 - b1, a1 - b0),
        ScalarOp::MulLoU32 if has(0) => Val::known(0),
        ScalarOp::MulLoU32 => within(a0 * b0, a1 * b1),
        ScalarOp::MadLoU32 => {
            let (c0, c1) = c.bounds();
            within((a0 * b0).saturating_add(c0), (a1 * b1).saturating_add(c1))
        }
        ScalarOp::ShlB32 if b1 < 32 => within(a0 << b0, a1 << b1),
        ScalarOp::ShrU32 if b1 < 32 => within(a0 >> b1, a1 >> b0),
        ScalarOp::DivU32 if b0 > 0 => within(a0 / b1, a1 / b0),
        ScalarOp::RemU32 if b0 > 0 => within(0, a1.min(b1 - 1)),
        ScalarOp::MinU32 => within(a0.min(b0), a1.min(b1)),
        ScalarOp::MaxU32 => within(a0.max(b0), a1.max(b1)),
        ScalarOp::MinS32 if signless => within(a0.min(b0), a1.min(b1)),
        ScalarOp::MaxS32 if signless => within(a0.max(b0), a1.max(b1)),
        // Clamping to a nonnegative bound removes every negative value.
        ScalarOp::MaxS32 if b1 < 1 << 31 => within(b0, i32::MAX as u64),
        ScalarOp::MaxS32 if a1 < 1 << 31 => within(a0, i32::MAX as u64),
        ScalarOp::PopcB32 => within(0, 32),
        ScalarOp::MovB32
        | ScalarOp::MovF32
        | ScalarOp::MovS32
        | ScalarOp::MovU32
        | ScalarOp::CvtS32U32
        | ScalarOp::CvtU32S32
        | ScalarOp::CvtU32U64
        | ScalarOp::CvtU64U32 => within(a0, a1),
        ScalarOp::MovB16 | ScalarOp::MovU16 | ScalarOp::CvtU16U32 | ScalarOp::CvtU32U16 => {
            if a1 <= 0xffff { within(a0, a1) } else { within(0, 0xffff) }
        }
        ScalarOp::SelpF32 | ScalarOp::SelpU16 | ScalarOp::SelpU32 | ScalarOp::SelpB32 | ScalarOp::SelpB64 => {
            match (c.is_known(), c.bits != 0) {
                (true, true) => a,
                (true, false) => b,
                (false, _) if a.is_known() && a == b => a,
                _ => within(a0.min(b0), a1.max(b1)),
            }
        }
        ScalarOp::SetpEqU32 => decided(false, a1 < b0 || b1 < a0),
        ScalarOp::SetpNeU32 => decided(a1 < b0 || b1 < a0, false),
        ScalarOp::SetpLtU32 => decided(a1 < b0, a0 >= b1),
        ScalarOp::SetpLeU32 => decided(a1 <= b0, a0 > b1),
        ScalarOp::SetpGtU32 => decided(a0 > b1, a1 <= b0),
        ScalarOp::SetpGeU32 => decided(a0 >= b1, a1 < b0),
        ScalarOp::SetpLtS32 if signless => decided(a1 < b0, a0 >= b1),
        ScalarOp::SetpGeS32 if signless => decided(a0 >= b1, a1 < b0),
        // What these make of tensor data is computed, no copy of what was loaded, which `note_fill` looks for.
        ScalarOp::Ex2F32
        | ScalarOp::Ex2FtzF32
        | ScalarOp::Lg2F32
        | ScalarOp::Lg2FtzF32
        | ScalarOp::TanhF32
        | ScalarOp::RcpF32
        | ScalarOp::RcpFtzF32
        | ScalarOp::RsqrtFtzF32
        | ScalarOp::SqrtApproxF32
        | ScalarOp::SqrtF32 => if by == NOTHING { Val::NEVER_WRITTEN } else { Val::unknown(pc) },
        _ => Val { bits: ANYTHING, by, payload },
    }
}

/// Whether `op` says something about its result even where an operand is unknown; the others only pass on
/// that it is, and where from.
const fn bounds_unknowns(op: ScalarOp) -> bool {
    use ScalarOp::*;
    matches!(
        op,
        Ex2F32 | Ex2FtzF32 | Lg2F32 | Lg2FtzF32 | TanhF32 | RcpF32 | RcpFtzF32 | RsqrtFtzF32 | SqrtApproxF32 | SqrtF32
            | AndB32 | AndPred | OrPred | OrB32 | XorB32 | AddU32 | SubU32 | MulLoU32 | MulLoU64 | MulWideU32
            | MadLoU32 | ShlB32 | ShrU32 | DivU32 | RemU32 | MinU32 | MaxU32 | MinS32 | MaxS32 | PopcB32
            | MovB32 | MovF32 | MovS32 | MovU32 | CvtS32U32 | CvtU32S32 | CvtU32U64 | CvtU64U32 | MovB16
            | MovU16 | CvtU16U32 | CvtU32U16 | SelpF32 | SelpU16 | SelpU32 | SelpB32 | SelpB64 | SetpEqU32 | SetpNeU32
            | SetpLtU32 | SetpLeU32 | SetpGtU32 | SetpGeU32 | SetpLtS32 | SetpGeS32
    )
}

// ------------------------------------------------------------------------------------------------
// Registers
// ------------------------------------------------------------------------------------------------

type Words = [u32; LANES];

/// The bit of each lane, so that a test of a mask vectorizes.
const BIT: Words = {
    let mut bits = [0; LANES];
    let mut lane = 0;
    while lane < LANES {
        bits[lane] = 1 << lane;
        lane += 1;
    }
    bits
};

/// A value for each lane.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Row {
    /// The low and high halves of [`Val::bits`].
    lo: Words,
    hi: Words,
    /// [`Val::by`].
    by: Words,
    /// Lanes whose value is known.
    known: u32,
    /// Lanes carrying a load payload.
    payload: [Payload; LANES],
}

impl Row {
    const fn of(val: Val) -> Self {
        Self {
            lo: [val.bits as u32; LANES],
            hi: [(val.bits >> 32) as u32; LANES],
            by: [val.by; LANES],
            known: if val.is_known() { ALL_LANES } else { 0 },
            payload: [val.payload; LANES],
        }
    }

    const fn get(&self, lane: usize) -> Val {
        Val { bits: (self.hi[lane] as u64) << 32 | self.lo[lane] as u64, by: self.by[lane],
              payload: self.payload[lane] }
    }

    const fn put(&mut self, lane: usize, val: Val) {
        self.lo[lane] = val.bits as u32;
        self.hi[lane] = (val.bits >> 32) as u32;
        self.by[lane] = val.by;
        let bit = 1 << lane;
        self.known = if val.is_known() { self.known | bit } else { self.known & !bit };
        self.payload[lane] = val.payload;
    }

    /// Takes `from`'s values in the lanes of `mask`.
    fn blend(&mut self, from: &Self, mask: u32) {
        for (lane, bit) in BIT.iter().enumerate() {
            let taken = mask & bit != 0;
            self.lo[lane] = if taken { from.lo[lane] } else { self.lo[lane] };
            self.hi[lane] = if taken { from.hi[lane] } else { self.hi[lane] };
            self.by[lane] = if taken { from.by[lane] } else { self.by[lane] };
            if taken { self.payload[lane] = from.payload[lane]; }
        }
        self.known = self.known & !mask | from.known & mask;
    }

    /// The value all lanes of `mask` hold, where they agree.
    fn agreed(&self, mask: u32) -> Option<Val> {
        let first = self.get(mask.trailing_zeros() as usize % LANES);
        lanes(mask).all(|lane| self.get(lane) == first).then_some(first)
    }
}

/// One register across the warp.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Reg {
    Same(Val),
    /// 0 or 1 in every lane: a predicate.
    Bits(u32),
    /// `val` in the lanes of `mask`, and `rest`'s values in the others.
    Part { mask: u32, val: Val, rest: Box<Row> },
    Each(Box<Row>),
}

impl Reg {
    /// Preserve the storage of vector registers across repeated evaluations.
    fn assign(&mut self, from: &Self) {
        match (self, from) {
            (Self::Each(into), Self::Each(value)) => into.clone_from(value),
            (slot, value) => slot.clone_from(value),
        }
    }

    fn same(&self, mask: u32) -> Option<Val> {
        match self {
            Self::Same(val) => Some(*val),
            Self::Bits(bits) if bits & mask == 0 => Some(Val::known(0)),
            Self::Bits(bits) if bits & mask == mask => Some(Val::known(1)),
            Self::Part { mask: part, val, .. } if mask & !part == 0 => Some(*val),
            _ => None,
        }
    }

    /// The register as a mask, where every lane holds 0 or 1 and is kept as one.
    const fn bits(&self) -> Option<u32> {
        match self {
            Self::Bits(bits) => Some(*bits),
            Self::Same(Val { bits: 0, by: 0, .. }) => Some(0),
            Self::Same(Val { bits: 1, by: 0, .. }) => Some(ALL_LANES),
            _ => None,
        }
    }

    /// The register as the lanes of `mask` see it, once [`Regs::ready`].
    fn source(&self, mask: u32) -> Source<'_> {
        if let Some(val) = self.same(mask) {
            return Source::Same(val);
        }
        match self {
            Self::Same(val) => Source::Same(*val),
            Self::Bits(bits) => Source::Bits(*bits),
            Self::Part { rest: row, .. } | Self::Each(row) => Source::Row(row),
        }
    }
}

/// What an instruction computed for the lanes that ran it, before it is written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Out {
    Same(Val),
    /// 0 or 1 per lane.
    Bits(u32),
    /// In [`Regs::out`].
    Row,
}

/// An operand over the lanes that read it.
#[derive(Clone, Copy)]
enum Source<'a> {
    Same(Val),
    Bits(u32),
    Row(&'a Row),
}

impl Source<'_> {

    /// Of the lanes of `mask`, those where it is known.
    const fn known(&self, mask: u32) -> u32 {
        match self {
            Self::Same(val) => if val.is_known() { mask } else { 0 },
            Self::Bits(_) => mask,
            Self::Row(row) => row.known & mask,
        }
    }

    const fn get(&self, lane: usize) -> Val {
        match self {
            Self::Same(val) => *val,
            Self::Bits(bits) => Val::known((*bits >> lane & 1) as u64),
            Self::Row(row) => row.get(lane),
        }
    }

    /// Whether every lane of `mask` has a known 32-bit value here that is still one once `by` is added.
    fn stays_narrow(&self, mask: u32, by: u64) -> bool {
        let (low, high) = match self {
            Self::Same(val) if val.is_known() && val.bits >> 32 == 0 => (val.bits as u32, val.bits as u32),
            Self::Bits(_) => (0, 1),
            Self::Row(row) if mask & !row.known == 0 => {
                let (mut low, mut high, mut above) = (u32::MAX, 0, 0);
                for (lane, bit) in BIT.iter().enumerate() {
                    let runs = mask & bit != 0;
                    low = low.min(if runs { row.lo[lane] } else { u32::MAX });
                    high = high.max(if runs { row.lo[lane] } else { 0 });
                    above |= if runs { row.hi[lane] } else { 0 };
                }
                if above != 0 {
                    return false;
                }
                (low, high)
            }
            _ => return false,
        };
        // Lanes in between move as far as the outermost two.
        [low, high].into_iter().all(|val| u32::try_from(u64::from(val).wrapping_add(by)).is_ok())
    }

    fn lo(&self) -> Words {
        match self {
            Self::Same(val) => [val.bits as u32; LANES],
            Self::Bits(bits) => std::array::from_fn(|lane| bits >> lane & 1),
            Self::Row(row) => row.lo,
        }
    }

    const fn hi(&self) -> Words {
        match self {
            Self::Same(val) => [(val.bits >> 32) as u32; LANES],
            Self::Bits(_) => [0; LANES],
            Self::Row(row) => row.hi,
        }
    }

    const fn by(&self) -> Words {
        match self {
            Self::Same(val) => [val.by; LANES],
            Self::Bits(_) => [0; LANES],
            Self::Row(row) => row.by,
        }
    }
}

/// An instruction's operands across a warp ([`Regs::operands`]): the value all lanes read of each, where they read one,
/// else what each lane reads.
pub(super) struct Operands {
    rows: [Row; 3],
    same: [Option<Val>; 3],
    arity: usize,
    /// What the moved operands make, kept to be written again.
    made: Row,
}

/// The registers of one warp, and the constants its instructions name, which are never written.
#[derive(Debug, Clone)]
pub(super) struct Regs {
    /// Registers that hold one value in all lanes although it is unknown.
    uniform: Vec<bool>,
    regs: Vec<Reg>,
    /// What the last [`Out::Row`] is about.
    out: Box<Row>,
    /// Rows no register uses, kept to be used again.
    spare: Option<Box<Row>>,
}

/// One completed evaluation of a register run in this warp. Keep the actual
/// contents including all lanes' unknown bounds and provenance.
#[derive(Default)]
pub(super) struct Saved {
    inputs: Vec<Reg>,
    outputs: Vec<Reg>,
}

impl Regs {
    fn save(&self, regs: &[u32], saved: &mut Vec<Reg>) {
        if saved.is_empty() {
            saved.extend(regs.iter().map(|&reg| self.regs[reg as usize].clone()));
        } else {
            for (&reg, value) in regs.iter().zip(saved) {
                value.assign(&self.regs[reg as usize]);
            }
        }
    }

    pub(super) fn remember(&self, run: &super::Arithmetic, saved: &mut Saved) {
        self.save(&run.outputs, &mut saved.outputs);
    }

    pub(super) fn restore(&mut self, run: &super::Arithmetic, saved: &mut Saved) -> bool {
        if saved.outputs.is_empty() || !run.inputs.iter().map(|&reg| &self.regs[reg as usize]).eq(&saved.inputs) {
            self.save(&run.inputs, &mut saved.inputs);
            return false;
        }
        for (&reg, value) in run.outputs.iter().zip(&saved.outputs) {
            self.regs[reg as usize].assign(value);
            self.uniform[reg as usize] = false;
        }
        true
    }

    /// `count` registers nothing wrote.
    pub(super) fn new(count: usize) -> Self {
        Self {
            uniform: vec![false; count],
            regs: vec![Reg::Same(Val::NEVER_WRITTEN); count],
            out: Box::new(Row::of(Val::NEVER_WRITTEN)),
            spare: None,
        }
    }

    pub(super) fn get(&self, reg: u32, lane: usize) -> Val {
        match &self.regs[reg as usize] {
            Reg::Same(val) => *val,
            Reg::Bits(bits) => Val::known((bits >> lane & 1).into()),
            Reg::Part { mask, val, .. } if mask >> lane & 1 == 1 => *val,
            Reg::Part { rest: row, .. } | Reg::Each(row) => row.get(lane),
        }
    }

    /// The value all lanes of `mask` hold, where that is plain without comparing them.
    pub(super) fn same(&self, reg: u32, mask: u32) -> Option<Val> {
        self.regs[reg as usize].same(mask)
    }

    /// Whether all lanes hold the same value in `reg`, known or not.
    pub(super) fn is_uniform(&self, reg: u32) -> bool {
        self.uniform[reg as usize] || self.same(reg, ALL_LANES).is_some_and(Val::is_known)
    }

    /// Notes that all lanes were just given the same value in `reg`.
    pub(super) fn note_uniform(&mut self, reg: u32) {
        self.uniform[reg as usize] = true;
    }

    /// Of the lanes of `mask`, those where a predicate holds, and those where it is unknown.
    pub(super) fn holds(&self, pred: u32, mask: u32) -> (u32, u32) {
        if let Reg::Bits(bits) = &self.regs[pred as usize] {
            return (bits & mask, 0);
        }
        if let Some(val) = self.same(pred, mask) {
            return match (val.is_known(), val.bits != 0) {
                (false, _) => (0, mask),
                (true, true) => (mask, 0),
                (true, false) => (0, 0),
            };
        }
        let (mut yes, mut unknown) = (0, 0);
        for lane in lanes(mask) {
            let val = self.get(pred, lane);
            if !val.is_known() {
                unknown |= 1 << lane;
            } else if val.bits != 0 {
                yes |= 1 << lane;
            }
        }
        (yes, unknown)
    }

    /// Each lane's value, where all lanes of `mask` know theirs; what other lanes get means nothing.
    pub(super) fn known_row(&self, reg: u32, mask: u32) -> Option<[u64; LANES]> {
        match &self.regs[reg as usize] {
            Reg::Same(val) => val.is_known().then_some([val.bits; LANES]),
            Reg::Each(row) => (mask & !row.known == 0).then(|| {
                std::array::from_fn(|lane| u64::from(row.hi[lane]) << 32 | u64::from(row.lo[lane]))
            }),
            _ => {
                let vals: [Val; LANES] = std::array::from_fn(|lane| self.get(reg, lane));
                lanes(mask).all(|lane| vals[lane].is_known()).then(|| vals.map(|val| val.bits))
            }
        }
    }

    pub(super) fn set(&mut self, reg: u32, lane: usize, val: Val) {
        self.fill(reg, 1 << lane, val);
    }

    /// Writes `val` in the lanes of `mask`.
    pub(super) fn fill(&mut self, reg: u32, mask: u32, val: Val) {
        self.uniform[reg as usize] = false;
        let slot = &mut self.regs[reg as usize];
        match slot {
            Reg::Same(old) if mask == ALL_LANES || *old == val => {
                *old = val;
                return;
            }
            Reg::Part { mask: part, val: old, .. } if *part == mask => {
                *old = val;
                return;
            }
            Reg::Each(row) if mask.is_power_of_two() => {
                row.put(mask.trailing_zeros() as usize, val);
                return;
            }
            _ => {}
        }
        if mask == ALL_LANES {
            let old = std::mem::replace(slot, Reg::Same(val));
            self.discard(old);
        } else if val.is_known() && val.bits <= 1 && slot.bits().is_some() {
            self.put_bits(reg, mask, if val.bits == 1 { mask } else { 0 });
        } else {
            let uniform = matches!(slot, Reg::Same(_));
            let mut rest = self.take(reg);
            self.regs[reg as usize] = if mask.is_power_of_two() && !uniform {
                rest.put(mask.trailing_zeros() as usize, val);
                Reg::Each(rest)
            } else {
                Reg::Part { mask, val, rest }
            };
        }
    }

    /// Writes what the lanes of `mask` computed.
    pub(super) fn put(&mut self, reg: u32, mask: u32, out: Out) {
        match out {
            Out::Same(val) => self.fill(reg, mask, val),
            Out::Bits(bits) => self.put_bits(reg, mask, bits),
            Out::Row => self.put_row(reg, mask),
        }
    }

    fn put_bits(&mut self, reg: u32, mask: u32, bits: u32) {
        self.uniform[reg as usize] = false;
        let old = if mask == ALL_LANES { Some(0) } else { self.regs[reg as usize].bits() };
        let Some(old) = old else {
            let mut row = self.take(reg);
            for lane in lanes(mask) {
                row.put(lane, Val::known((bits >> lane & 1).into()));
            }
            self.regs[reg as usize] = Reg::Each(row);
            return;
        };
        let new = match old & !mask | bits & mask {
            0 => Reg::Same(Val::known(0)),
            ALL_LANES => Reg::Same(Val::known(1)),
            bits => Reg::Bits(bits),
        };
        let old = std::mem::replace(&mut self.regs[reg as usize], new);
        self.discard(old);
    }

    fn put_row(&mut self, reg: u32, mask: u32) {
        self.uniform[reg as usize] = false;
        if let Some(val) = self.out.agreed(mask) {
            self.fill(reg, mask, val);
        } else if mask == ALL_LANES {
            if let Reg::Each(row) = &mut self.regs[reg as usize] {
                std::mem::swap(row, &mut self.out);
                return;
            }
            let spare = self.spare.take().unwrap_or_else(|| Box::new(Row::of(Val::NEVER_WRITTEN)));
            let row = std::mem::replace(&mut self.out, spare);
            let old = std::mem::replace(&mut self.regs[reg as usize], Reg::Each(row));
            self.discard(old);
        } else {
            let mut row = self.take(reg);
            row.blend(&self.out, mask);
            self.regs[reg as usize] = Reg::Each(row);
        }
    }

    /// What the lanes of `mask` read of `srcs`, as a warp that runs apart from this one sees it moved
    /// ([`Self::moved`]).
    pub(super) fn operands(&self, srcs: &[u32], mask: u32) -> Operands {
        let rows = std::array::from_fn(|_| Row::of(Val::known(0)));
        let mut operands = Operands { rows, same: [Some(Val::known(0)); 3], arity: srcs.len(), made: Row::of(Val::NEVER_WRITTEN) };
        for (nth, &src) in srcs.iter().enumerate() {
            operands.same[nth] = self.same(src, mask);
            if operands.same[nth].is_none() {
                for lane in lanes(mask) {
                    operands.rows[nth].put(lane, self.get(src, lane));
                }
            }
        }
        operands
    }

    /// How much more than `out`, which `op` made at `pc` in the lanes of `mask` of `operands`, it makes of them once
    /// each known one is `apart` more: one number in all those lanes, where that is so, and where both are known or
    /// neither is and they are the same. As the lanes compute it, so that a warp moved computes what this one would.
    pub(super) fn moved(&self, op: ScalarOp, (operands, apart): (&mut Operands, [u64; 3]), (mask, pc): (u32, usize), out: Out) -> Option<u64> {
        let Operands { rows, same, arity, made } = operands;
        // The rows are moved where they are, and moved back once computed.
        let shift = |rows: &mut [Row; 3], forth: bool| {
            for ((row, same), by) in rows.iter_mut().zip(*same).zip(apart) {
                let by = if forth { by } else { by.wrapping_neg() };
                if same.is_some() || by == 0 {
                    continue;
                }
                for (lane, bit) in BIT.iter().enumerate() {
                    let moves = if row.known & bit != 0 { by } else { 0 };
                    let whole = (u64::from(row.hi[lane]) << 32 | u64::from(row.lo[lane])).wrapping_add(moves);
                    (row.lo[lane], row.hi[lane]) = (whole as u32, (whole >> 32) as u32);
                }
            }
        };
        shift(rows, true);
        let moved = |nth: usize, val: Val| if val.is_known() { Val::known(val.bits.wrapping_add(apart[nth])) } else { val };
        let sources: [Source<'_>; 3] = std::array::from_fn(|nth| same[nth].map_or(Source::Row(&rows[nth]), |val| Source::Same(moved(nth, val))));
        let theirs = eval_sources(op, &sources, *arity, mask, pc, made);
        // Where both are one value in every lane, one lane says it.
        let lanes_of = if matches!((theirs, out), (Out::Same(_), Out::Same(_))) { mask.isolate_lowest_one() } else { mask };
        let (mut found, mut one) = (None, true);
        for lane in lanes(lanes_of) {
            let (ours, theirs) = (self.computed(out, lane), match theirs {
                Out::Same(val) => val,
                Out::Bits(bits) => Val::known((bits >> lane & 1).into()),
                Out::Row => made.get(lane),
            });
            one = if ours.is_known() && theirs.is_known() {
                let by = theirs.bits.wrapping_sub(ours.bits);
                *found.get_or_insert(by) == by
            } else {
                ours == theirs
            };
            if !one {
                break;
            }
        }
        shift(rows, false);
        one.then(|| found.unwrap_or(0))
    }

    /// What `lane` computed.
    pub(super) fn computed(&self, out: Out, lane: usize) -> Val {
        match out {
            Out::Same(val) => val,
            Out::Bits(bits) => Val::known((bits >> lane & 1).into()),
            Out::Row => self.out.get(lane),
        }
    }

    /// Whether every lane of `mask` computed a known value.
    pub(super) fn knows(&self, out: Out, mask: u32) -> bool {
        match out {
            Out::Same(val) => val.is_known(),
            Out::Bits(_) => true,
            Out::Row => mask & !self.out.known == 0,
        }
    }

    /// Whether every lane of `mask` computed a known 32-bit value that is still one once `by` is added.
    pub(super) fn stays_narrow(&self, out: Out, mask: u32, by: u64) -> bool {
        match out {
            Out::Same(val) => Source::Same(val),
            Out::Bits(bits) => Source::Bits(bits),
            Out::Row => Source::Row(&self.out),
        }
        .stays_narrow(mask, by)
    }

    /// [`Self::stays_narrow`] of what `reg` holds.
    pub(super) fn reg_stays_narrow(&self, reg: u32, mask: u32, by: u64) -> bool {
        match &self.regs[reg as usize] {
            Reg::Part { mask: part, .. } if mask & part != 0 && mask & !part != 0 => {
                lanes(mask).all(|lane| Source::Same(self.get(reg, lane)).stays_narrow(1, by))
            }
            reg => reg.source(mask).stays_narrow(mask, by),
        }
    }

    /// Whether every lane of `mask` holds something a statement wrote.
    pub(super) fn all_written(&self, reg: u32, mask: u32) -> bool {
        match self.same(reg, mask) {
            Some(val) => val.by != NOTHING,
            None => lanes(mask).all(|lane| self.get(reg, lane).by != NOTHING),
        }
    }

    /// Sets what `lane` computed, for instructions evaluated lane by lane, which end in [`Out::Row`].
    pub(super) fn compute(&mut self, lane: usize, val: Val) {
        self.out.put(lane, val);
    }

    fn discard(&mut self, reg: Reg) {
        if let Reg::Part { rest: row, .. } | Reg::Each(row) = reg {
            self.spare = Some(row);
        }
    }

    /// The register's values lane by lane, taken out of it.
    fn take(&mut self, reg: u32) -> Box<Row> {
        let old = std::mem::replace(&mut self.regs[reg as usize], Reg::Same(Val::NEVER_WRITTEN));
        let row = match old {
            Reg::Each(row) => return row,
            Reg::Part { mask, val, mut rest } => {
                rest.blend(&Row::of(val), mask);
                return rest;
            }
            Reg::Same(val) => Row::of(val),
            Reg::Bits(bits) => Row { lo: Source::Bits(bits).lo(), ..Row::of(Val::known(0)) },
        };
        match self.spare.take() {
            Some(mut spare) => {
                *spare = row;
                spare
            }
            None => Box::new(row),
        }
    }

    /// Makes `reg` readable as one [`Source`] by the lanes of `mask`.
    fn ready(&mut self, reg: u32, mask: u32) {
        if let Reg::Part { mask: part, .. } = &self.regs[reg as usize]
            && mask & part != 0
            && mask & !part != 0
        {
            let row = self.take(reg);
            self.regs[reg as usize] = Reg::Each(row);
        }
    }

    /// What the lanes of `mask` compute by `op` at `pc`: [`eval_val`] of each lane's operands.
    pub(super) fn eval(&mut self, op: ScalarOp, srcs: &[u32], mask: u32, pc: usize) -> Out {
        let mut uniform = [Val::known(0); 3];
        if srcs.iter().enumerate().all(|(nth, &src)| {
            let Reg::Same(value) = self.regs[src as usize] else { return false };
            uniform[nth] = value;
            true
        }) {
            return Out::Same(eval_val(op, uniform, srcs.len(), pc));
        }
        for &src in srcs {
            self.ready(src, mask);
        }
        let mut s = [Source::Same(Val::known(0)); 3];
        for (source, src) in s.iter_mut().zip(srcs) {
            *source = self.regs[*src as usize].source(mask);
        }
        eval_sources(op, &s, srcs.len(), mask, pc, &mut self.out)
    }
}

/// [`eval_val`] over `s`, the first `arity` of them operands, for the lanes of `mask`.
fn eval_sources(op: ScalarOp, s: &[Source<'_>; 3], arity: usize, mask: u32, pc: usize, out: &mut Row) -> Out {
    if let [Source::Same(a), Source::Same(b), Source::Same(c)] = *s {
        return Out::Same(eval_val(op, [a, b, c], arity, pc));
    }
    let known = s[..arity].iter().fold(mask, |known, source| known & source.known(mask));
    if matches!(op, ScalarOp::SelpF32 | ScalarOp::SelpU32) && s[2].known(mask) == mask {
        select(s, mask, out);
        return Out::Row;
    }
    if known == mask {
        if let Some(bits) = eval_logic(op, s).or_else(|| eval_test(op, s)) {
            return Out::Bits(bits);
        }
        if eval_row(op, s, out).is_some() {
            return Out::Row;
        }
    } else if known == 0 && !bounds_unknowns(op) && s[..arity].iter().all(|src| match src {
        Source::Same(val) => val.payload == Payload::EMPTY,
        Source::Bits(_) => true,
        Source::Row(row) => row.payload == [Payload::EMPTY; LANES],
    }) {
        // Known operands name no source, and 0 is less than any.
        let mut by = [0; LANES];
        for source in &s[..arity] {
            for (by, from) in by.iter_mut().zip(source.by()) {
                *by = (*by).max(from);
            }
        }
        *out = Row { by, ..Row::of(Val::NEVER_WRITTEN) };
        return Out::Row;
    }
    for lane in lanes(mask) {
        out.put(lane, eval_val(op, [s[0].get(lane), s[1].get(lane), s[2].get(lane)], arity, pc));
    }
    Out::Row
}

/// `selp` by a known predicate: the chosen operand as it is, or its 32-bit value where both are known.
fn select(s: &[Source<'_>; 3], mask: u32, out: &mut Row) {
    let chosen = match s[2] {
        Source::Same(val) => if val.bits != 0 { ALL_LANES } else { 0 },
        Source::Bits(bits) => bits,
        Source::Row(row) => lanes(mask).filter(|l| row.get(*l).bits != 0).fold(0, |m, l| m | 1 << l),
    };
    let (a_known, b_known) = (s[0].known(ALL_LANES), s[1].known(ALL_LANES));
    let (a_lo, a_hi, a_by) = (s[0].lo(), s[0].hi(), s[0].by());
    let (b_lo, b_hi, b_by) = (s[1].lo(), s[1].hi(), s[1].by());
    for (lane, bit) in BIT.iter().enumerate() {
        let first = chosen & bit != 0;
        let narrow = a_known & b_known & bit != 0;
        out.lo[lane] = if first { a_lo[lane] } else { b_lo[lane] };
        let hi = if first { a_hi[lane] } else { b_hi[lane] };
        out.hi[lane] = if narrow { 0 } else { hi };
        out.by[lane] = if first { a_by[lane] } else { b_by[lane] };
        out.payload[lane] = s[usize::from(!first)].get(lane).payload;
    }
    out.known = chosen & a_known | !chosen & b_known;
}

/// `$rows` of `$from` by each of these operations that `$op` may be, written into it, so that what [`eval_scalar`] makes
/// of that one alone is compiled into a loop. `None` for the operations too rare to be worth a loop of their own.
macro_rules! each {
    ($op:expr, $rows:ident($from:expr), $($known:ident)*) => {
        match $op {
            $(ScalarOp::$known => Some($rows($from, |s| eval_scalar(ScalarOp::$known, s).unwrap_or(0))),)*
            _ => None,
        }
    };
}

/// [`eval_scalar`] over operands known in all lanes that matter.
fn eval_row(op: ScalarOp, s: &[Source<'_>; 3], out: &mut Row) -> Option<()> {
    (out.lo, out.hi) = match eval_narrow(op, s) {
        Some(lo) => (lo, [0; LANES]),
        None => eval_wide(op, s)?,
    };
    (out.by, out.known, out.payload) = ([0; LANES], ALL_LANES, [Payload::EMPTY; LANES]);
    Some(())
}

/// Those of 32 bits, whose high halves are zero.
fn eval_narrow(op: ScalarOp, s: &[Source<'_>; 3]) -> Option<Words> {
    #[inline(always)]
    fn rows([a, b, c]: &[Source<'_>; 3], of: impl Fn([u64; 3]) -> u64) -> Words {
        let (a, b, c) = (a.lo(), b.lo(), c.lo());
        std::array::from_fn(|lane| of([a[lane].into(), b[lane].into(), c[lane].into()]) as u32)
    }
    each!(op, rows(s), AddU32 SubU32 MulLoU32 MadLoU32 AndB32 OrB32 XorB32 MinU32 MaxU32 MinS32 MaxS32 DivU32 RemU32
        ShlB32 ShrU32 MovB32 MovF32 MovS32 MovU32 CvtS32U32 CvtU32S32 CvtU32U64 CvtU64U32 MovB16 MovU16 CvtU16U32
        CvtU32U16)
}

/// Those of 64 bits, as low and high halves.
fn eval_wide(op: ScalarOp, s: &[Source<'_>; 3]) -> Option<(Words, Words)> {
    #[inline(always)]
    fn rows([a, b, c]: &[Source<'_>; 3], of: impl Fn([u64; 3]) -> u64) -> (Words, Words) {
        let (a_lo, a_hi, b_lo, b_hi, c_lo, c_hi) = (a.lo(), a.hi(), b.lo(), b.hi(), c.lo(), c.hi());
        let whole = |lo: u32, hi: u32| u64::from(hi) << 32 | u64::from(lo);
        let (mut lo, mut hi) = ([0; LANES], [0; LANES]);
        for lane in 0..LANES {
            let val = of([
                whole(a_lo[lane], a_hi[lane]),
                whole(b_lo[lane], b_hi[lane]),
                whole(c_lo[lane], c_hi[lane]),
            ]);
            (lo[lane], hi[lane]) = (val as u32, (val >> 32) as u32);
        }
        (lo, hi)
    }
    each!(op, rows(s), AddU64 SubU64 MulWideU32 MulLoU64 MadWideU32 MadLoU64 ShlB64 ShrU64 OrB64 MovU64 CvtaParamU64 CvtaGlobalU64)
}

/// The predicates of [`eval_scalar`] on integers, as a mask. Lanes that do not run get bits that mean nothing.
fn eval_test(op: ScalarOp, s: &[Source<'_>; 3]) -> Option<u32> {
    #[inline(always)]
    fn rows([a, b, _]: &[Source<'_>; 3], of: impl Fn([u64; 3]) -> u64) -> u32 {
        let (a, b) = (a.lo(), b.lo());
        let held: Words =
            std::array::from_fn(|lane| if of([a[lane].into(), b[lane].into(), 0]) != 0 { u32::MAX } else { 0 });
        held.iter().zip(BIT).fold(0, |bits, (held, bit)| bits | held & bit)
    }
    each!(op, rows(s), SetpEqS32 SetpEqU32 SetpNeU32 SetpGeU32 SetpGtU32 SetpLeU32 SetpLtU32 SetpGeS32 SetpLtS32)
}

/// The predicates of [`eval_scalar`] on predicates, from what each pair of truths gives.
fn eval_logic(op: ScalarOp, [a, b, _]: &[Source<'_>; 3]) -> Option<u32> {
    if !matches!(op, ScalarOp::AndPred | ScalarOp::OrPred | ScalarOp::NotPred | ScalarOp::MovPred) {
        return None;
    }
    // The lanes that hold 0, and those that hold 1.
    let truths = |source: &Source<'_>| match source {
        Source::Bits(bits) => Some([!bits, *bits]),
        Source::Same(Val { bits: 0, .. }) => Some([ALL_LANES, 0]),
        Source::Same(Val { bits: 1, .. }) => Some([0, ALL_LANES]),
        _ => None,
    };
    let (a, b) = (truths(a)?, truths(b)?);
    let given = [(0usize, 0usize), (0, 1), (1, 0), (1, 1)].into_iter();
    let held = given.filter(|(x, y)| eval_scalar(op, [*x as u64, *y as u64, 0]) == Some(1));
    Some(held.fold(0, |all, (x, y)| all | a[x] & b[y]))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// xorshift: values with small, large and equal lanes, some unknown.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, limit: usize) -> usize {
            (self.next() % limit as u64) as usize
        }

        fn val(&mut self) -> Val {
            let bits = match self.below(5) {
                0 => self.next() % 3,
                1 => self.next() % 200,
                2 => self.next() & 0xffff_ffff,
                3 => u64::from(u32::MAX) - self.next() % 3,
                _ => self.next(),
            };
            match self.below(6) {
                0 => {
                    let pc = self.below(9);
                    Val { payload: Payload::loaded(pc, 4), ..Val::unknown(pc) }
                }
                1 => Val::within(bits & 0xff, (bits & 0xff) + self.next() % 99, 1 + self.below(9) as u32),
                2 => Val::NEVER_WRITTEN,
                _ => Val::known(bits),
            }
        }

        fn mask(&mut self) -> u32 {
            match self.below(4) {
                0 | 1 => ALL_LANES,
                2 => (self.next() as u32).max(1),
                _ => 1 << self.below(LANES),
            }
        }
    }

    /// However a register came to be kept, every operation gives each lane the value `eval_val` does, and
    /// lanes that did not run keep theirs.
    #[test]
    fn registers_hold_what_each_lane_computes() {
        const REGS: usize = 6;
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let mut regs = Regs::new(REGS);
        let mut model = vec![[Val::NEVER_WRITTEN; LANES]; REGS];
        for step in 0..60_000 {
            let mask = rng.mask();
            let dst = rng.below(REGS);
            match rng.below(8) {
                0 => {
                    let val = rng.val();
                    regs.fill(dst as u32, mask, val);
                    lanes(mask).for_each(|lane| model[dst][lane] = val);
                }
                1 => {
                    let (base, by) = (rng.val(), rng.next() % 9);
                    for lane in lanes(mask) {
                        let moved = Val::known(base.bits.wrapping_add(by * lane as u64));
                        let val = if base.is_known() { moved } else { base };
                        regs.set(dst as u32, lane, val);
                        model[dst][lane] = val;
                    }
                }
                _ => {
                    let op = ScalarOp::ALL[rng.below(ScalarOp::ALL.len())];
                    let arity = op.typing().inputs.len();
                    let srcs: Vec<u32> = (0..arity).map(|_| rng.below(REGS) as u32).collect();
                    let of = |i: usize, lane: usize| {
                        srcs.get(i).map_or(Val::known(0), |reg| model[*reg as usize][lane])
                    };
                    let want: Vec<(usize, Val)> = lanes(mask)
                        .map(|l| (l, eval_val(op, [of(0, l), of(1, l), of(2, l)], arity, step)))
                        .collect();
                    let out = regs.eval(op, &srcs, mask, step);
                    for (lane, val) in &want {
                        assert_eq!(regs.computed(out, *lane), *val, "{op:?} in lane {lane}");
                    }
                    regs.put(dst as u32, mask, out);
                    want.into_iter().for_each(|(lane, val)| model[dst][lane] = val);
                }
            }
            for (lane, val) in model[dst].iter().enumerate() {
                assert_eq!(regs.get(dst as u32, lane), *val, "lane {lane} after step {step}");
            }
            if let Some(val) = regs.same(dst as u32, mask) {
                assert!(lanes(mask).all(|lane| model[dst][lane] == val));
            }
        }
    }

    /// What [`eval_scalar`] makes of operands that each hold no more bits than nvgpu-lean's checker types it with fits
    /// the type it gives the result, and depends on none past the operands it counts.
    #[test]
    fn eval_scalar_is_held_to_nvgpu_leans_typing() {
        let mut rng = Rng(0x2545_f491_4f6c_dd1d);
        let within = |bits: u32, raw: u64| if bits >= 64 { raw } else { raw & ((1 << bits) - 1) };
        for &op in ScalarOp::ALL {
            let typing = op.typing();
            for _ in 0..4_000 {
                let mut s = [0u64; 3];
                for (operand, ty) in s.iter_mut().zip(&typing.inputs) {
                    let raw = match rng.below(4) {
                        0 => rng.next() % 3,
                        1 => rng.next() % 200,
                        2 => u64::MAX - rng.next() % 3,
                        _ => rng.next(),
                    };
                    *operand = within(ty.bits, raw);
                }
                let Some(made) = eval_scalar(op, s) else { continue };
                assert_eq!(made, within(typing.result.bits, made), "{op:?} of {s:x?} makes {made:#x}: {:?}", typing.result);
                let mut past = s;
                past[typing.inputs.len()..].iter_mut().for_each(|operand| *operand = rng.next());
                assert_eq!(eval_scalar(op, past), Some(made), "{op:?} of {past:x?} reads past its {} operands", typing.inputs.len());
            }
        }
    }
}
