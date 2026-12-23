//! What registers hold, over the lanes of a warp (`#![forbid(unsafe_code)]`).
//!
//! Loop counters, shared addresses and tensor data are the same in every lane, or in every lane that still
//! runs, so [`Regs`] keeps such a value once and an instruction on them costs one evaluation. Values that
//! differ are kept lane by lane in arrays the compiler can vectorize over. How a value is kept never changes
//! what an instruction computes: [`eval_val`] alone says that.

use std::cmp::Ordering;

use crate::codegen::inst::ScalarOp;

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

/// A register or memory value: its bits, or the statement that made it unknown.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Val {
    /// The value; for an unknown one, the range its low 32 bits lie in (`high << 32 | low`), which
    /// bounds the addresses that data-dependent indexing can reach.
    pub(super) bits: u64,
    /// 0 when known, else 1 + the statement the unknown came from.
    pub(super) by: u32,
}

/// The range of an unknown 32-bit value nothing bounds.
pub(super) const ANYTHING: u64 = (u32::MAX as u64) << 32;
/// `Val::by` of a value nothing ever wrote.
pub(super) const NOTHING: u32 = u32::MAX;

impl Val {
    pub(super) const NEVER_WRITTEN: Self = Self { bits: ANYTHING, by: NOTHING };

    pub(super) const fn known(bits: u64) -> Self {
        Self { bits, by: 0 }
    }

    pub(super) const fn unknown(pc: usize) -> Self {
        Self { bits: ANYTHING, by: pc as u32 + 1 }
    }

    /// An unknown value from the same source as `by`, within `low..=high`.
    pub(super) const fn within(low: u64, high: u64, by: u32) -> Self {
        if high > u32::MAX as u64 {
            return Self { bits: ANYTHING, by };
        }
        Self { bits: high << 32 | low, by }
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

/// `op` on known operands; `None` where the result is only ever tensor data (narrow float
/// conversions and hardware approximations), which the audit keeps unknown.
pub(crate) fn eval_scalar(op: ScalarOp, s: [u64; 3]) -> Option<u64> {
    // The bits of `near`, the nearest float to a number, or of the one before it where it is `past` the number.
    let cut = |near: f32, past: &dyn Fn(f32) -> bool| u64::from(near.to_bits() - u32::from(past(near)));
    let cut_integer = |val: i128| cut(val as f32, &|near| (near as i128).unsigned_abs() > val.unsigned_abs());
    let [a, b, c] = s;
    let (a32, b32, c32) = (a as u32, b as u32, c as u32);
    let (fa, fb, fc) = (f32::from_bits(a32), f32::from_bits(b32), f32::from_bits(c32));
    let f = |v: f32| u64::from(v.to_bits());
    let (da, db, dc) = (f64::from_bits(a), f64::from_bits(b), f64::from_bits(c));
    let signed = |v: i32| u64::from(v as u32);
    Some(match op {
        ScalarOp::AbsF32 => f(fa.abs()),
        ScalarOp::AddF32 => f(fa + fb),
        ScalarOp::AddU32 => a32.wrapping_add(b32).into(),
        ScalarOp::AddU64 => a.wrapping_add(b),
        ScalarOp::AndB32 => (a32 & b32).into(),
        ScalarOp::AndPred => a & b,
        ScalarOp::CvtF32U32 => f(a32 as f32),
        ScalarOp::CvtS32U32 | ScalarOp::CvtU32S32 | ScalarOp::CvtU32U64 => a32.into(),
        ScalarOp::CvtU16U32 | ScalarOp::CvtU32U16 => a & 0xffff,
        ScalarOp::CvtU64U32 => a32.into(),
        ScalarOp::CvtaParamU64 | ScalarOp::CvtaGlobalU64 | ScalarOp::MovU64 => a,
        ScalarOp::DivF32 => f(fa / fb),
        ScalarOp::DivU32 => a32.checked_div(b32).unwrap_or(u32::MAX).into(),
        ScalarOp::FmaF32 => f(fa.mul_add(fb, fc)),
        ScalarOp::MadLoU32 => a32.wrapping_mul(b32).wrapping_add(c32).into(),
        ScalarOp::MaxF32 => f(fa.max(fb)),
        ScalarOp::MaxS32 => ((a32 as i32).max(b32 as i32) as u32).into(),
        ScalarOp::MaxU32 => a32.max(b32).into(),
        ScalarOp::MinF32 => f(fa.min(fb)),
        ScalarOp::MinS32 => ((a32 as i32).min(b32 as i32) as u32).into(),
        ScalarOp::MinU32 => a32.min(b32).into(),
        ScalarOp::MovB16 | ScalarOp::MovU16 => a & 0xffff,
        ScalarOp::MovB32 | ScalarOp::MovF32 | ScalarOp::MovS32 | ScalarOp::MovU32 => a32.into(),
        ScalarOp::MovPred => a & 1,
        ScalarOp::MulF32 | ScalarOp::MulRnF32 => f(fa * fb),
        ScalarOp::MulLoU32 => a32.wrapping_mul(b32).into(),
        ScalarOp::MulHiU64 => ((u128::from(a) * u128::from(b)) >> 64) as u64,
        ScalarOp::MulLoU64 => a.wrapping_mul(b),
        ScalarOp::MulWideU32 => u64::from(a32) * u64::from(b32),
        ScalarOp::NegF32 => f(-fa),
        ScalarOp::NotPred => a ^ 1,
        ScalarOp::OrB32 => (a32 | b32).into(),
        ScalarOp::OrB64 => a | b,
        ScalarOp::OrPred => a | b,
        ScalarOp::PopcB32 => a32.count_ones().into(),
        ScalarOp::RemU32 => a32.checked_rem(b32).unwrap_or(a32).into(),
        ScalarOp::SelpF32 | ScalarOp::SelpU32 | ScalarOp::SelpB32 => (if c != 0 { a32 } else { b32 }).into(),
        ScalarOp::SelpU16 => (if c != 0 { a } else { b }) & 0xffff,
        ScalarOp::SetpEqF32 => (fa == fb).into(),
        ScalarOp::SetpGeF32 => (fa >= fb).into(),
        ScalarOp::SetpGtF32 => (fa > fb).into(),
        ScalarOp::SetpLeF32 => (fa <= fb).into(),
        ScalarOp::SetpLtF32 => (fa < fb).into(),
        // False of what is no number, unlike `neu`.
        ScalarOp::SetpNeF32 => fa.partial_cmp(&fb).is_some_and(Ordering::is_ne).into(),
        ScalarOp::SetpNanF32 => (fa.is_nan() || fb.is_nan()).into(),
        ScalarOp::SetpEqS32 | ScalarOp::SetpEqU32 => (a32 == b32).into(),
        ScalarOp::SetpGeS32 => (a32 as i32 >= b32 as i32).into(),
        ScalarOp::SetpLtS32 => ((a32 as i32) < b32 as i32).into(),
        ScalarOp::SetpGeU32 => (a32 >= b32).into(),
        ScalarOp::SetpGtU32 => (a32 > b32).into(),
        ScalarOp::SetpLeU32 => (a32 <= b32).into(),
        ScalarOp::SetpLtU32 => (a32 < b32).into(),
        ScalarOp::SetpNeU32 => (a32 != b32).into(),
        ScalarOp::SetpEqU64 => (a == b).into(),
        ScalarOp::ShlB32 => a32.checked_shl(b32).unwrap_or(0).into(),
        ScalarOp::ShlB64 => a.checked_shl(b32).unwrap_or(0),
        ScalarOp::ShfRB32 => {
            let pair = u64::from(b32) << 32 | u64::from(a32);
            ((pair >> c32.min(32)) as u32).into()
        }
        ScalarOp::ShrU32 => a32.checked_shr(b32).unwrap_or(0).into(),
        ScalarOp::ShrU64 => a.checked_shr(b32).unwrap_or(0),
        ScalarOp::SqrtF32 => f(fa.sqrt()),
        ScalarOp::SubF32 => f(fa - fb),
        ScalarOp::SubU32 => a32.wrapping_sub(b32).into(),
        ScalarOp::SubU64 => a.wrapping_sub(b),
        ScalarOp::XorB32 => (a32 ^ b32).into(),
        ScalarOp::AbsF64 => da.abs().to_bits(),
        ScalarOp::AbsS32 => signed((a32 as i32).wrapping_abs()),
        ScalarOp::AbsS64 => (a as i64).wrapping_abs() as u64,
        ScalarOp::AddF64 => (da + db).to_bits(),
        ScalarOp::AndB64 => a & b,
        ScalarOp::ClzB32 => a32.leading_zeros().into(),
        ScalarOp::ClzB64 => a.leading_zeros().into(),
        ScalarOp::CvtF64F32 => f64::from(fa).to_bits(),
        ScalarOp::CvtF32F64 => f(da as f32),
        ScalarOp::CvtF32S32 => f(a32 as i32 as f32),
        ScalarOp::CvtF32S64 => f(a as i64 as f32),
        ScalarOp::CvtF32U64 => f(a as f32),
        ScalarOp::CutF32F64 => cut(da as f32, &|near| f64::from(near).abs() > da.abs()),
        ScalarOp::CutF32S32 => cut_integer((a32 as i32).into()),
        ScalarOp::CutF32S64 => cut_integer((a as i64).into()),
        ScalarOp::CutF32U32 => cut_integer(a32.into()),
        ScalarOp::CutF32U64 => cut_integer(a.into()),
        ScalarOp::CvtF64S32 => f64::from(a32 as i32).to_bits(),
        ScalarOp::CvtF64U32 => f64::from(a32).to_bits(),
        ScalarOp::CvtF64S64 => (a as i64 as f64).to_bits(),
        ScalarOp::CvtF64U64 => (a as f64).to_bits(),
        ScalarOp::CvtS32F32 => signed(fa as i32),
        ScalarOp::CvtU32F32 => u64::from(fa as u32),
        ScalarOp::CvtS64F32 => fa as i64 as u64,
        ScalarOp::CvtU64F32 => fa as u64,
        ScalarOp::CvtS32F64 => signed(da as i32),
        ScalarOp::CvtU32F64 => u64::from(da as u32),
        ScalarOp::CvtS64F64 => da as i64 as u64,
        ScalarOp::CvtU64F64 => da as u64,
        ScalarOp::RoundF32 => f(fa.round_ties_even()),
        ScalarOp::FloorF32 => f(fa.floor()),
        ScalarOp::CeilF32 => f(fa.ceil()),
        ScalarOp::TruncF32 => f(fa.trunc()),
        ScalarOp::RoundF64 => da.round_ties_even().to_bits(),
        ScalarOp::FloorF64 => da.floor().to_bits(),
        ScalarOp::CeilF64 => da.ceil().to_bits(),
        ScalarOp::TruncF64 => da.trunc().to_bits(),
        ScalarOp::CvtS64S32 => i64::from(a32 as i32) as u64,
        ScalarOp::DivF64 => (da / db).to_bits(),
        ScalarOp::DivS32 => signed(if b32 == 0 { -1 } else { (a32 as i32).wrapping_div(b32 as i32) }),
        ScalarOp::DivS64 => (if b == 0 { -1 } else { (a as i64).wrapping_div(b as i64) }) as u64,
        ScalarOp::DivU64 => a.checked_div(b).unwrap_or(u64::MAX),
        ScalarOp::FmaF64 => da.mul_add(db, dc).to_bits(),
        ScalarOp::MadLoU64 => a.wrapping_mul(b).wrapping_add(c),
        ScalarOp::MaxNanF32 => f(if fa.is_nan() || fb.is_nan() { f32::NAN } else { fa.max(fb) }),
        ScalarOp::MinNanF32 => f(if fa.is_nan() || fb.is_nan() { f32::NAN } else { fa.min(fb) }),
        ScalarOp::MaxS64 => (a as i64).max(b as i64) as u64,
        ScalarOp::MaxU64 => a.max(b),
        ScalarOp::MinS64 => (a as i64).min(b as i64) as u64,
        ScalarOp::MinU64 => a.min(b),
        ScalarOp::MovB64 => a,
        ScalarOp::MulF64 => (da * db).to_bits(),
        ScalarOp::NegF64 => (-da).to_bits(),
        ScalarOp::NegS32 => signed((a32 as i32).wrapping_neg()),
        ScalarOp::NegS64 => a.wrapping_neg(),
        ScalarOp::NotB32 => (!a32).into(),
        ScalarOp::NotB64 => !a,
        ScalarOp::PopcB64 => a.count_ones().into(),
        ScalarOp::RemS32 => signed(if b32 == 0 { a32 as i32 } else { (a32 as i32).wrapping_rem(b32 as i32) }),
        ScalarOp::RemS64 => (if b == 0 { a as i64 } else { (a as i64).wrapping_rem(b as i64) }) as u64,
        ScalarOp::RemU64 => a.checked_rem(b).unwrap_or(a),
        ScalarOp::SelpB64 => if c != 0 { a } else { b },
        ScalarOp::SetpEqF64 => (da == db).into(),
        ScalarOp::SetpGeF64 => (da >= db).into(),
        ScalarOp::SetpGtF64 => (da > db).into(),
        ScalarOp::SetpLeF64 => (da <= db).into(),
        ScalarOp::SetpLtF64 => (da < db).into(),
        ScalarOp::SetpNeuF32 => (fa != fb).into(),
        ScalarOp::SetpNeuF64 => (da != db).into(),
        ScalarOp::SetpGtS32 => (a32 as i32 > b32 as i32).into(),
        ScalarOp::SetpLeS32 => (a32 as i32 <= b32 as i32).into(),
        ScalarOp::SetpGeS64 => (a as i64 >= b as i64).into(),
        ScalarOp::SetpGtS64 => (a as i64 > b as i64).into(),
        ScalarOp::SetpLeS64 => (a as i64 <= b as i64).into(),
        ScalarOp::SetpLtS64 => ((a as i64) < b as i64).into(),
        ScalarOp::SetpGeU64 => (a >= b).into(),
        ScalarOp::SetpGtU64 => (a > b).into(),
        ScalarOp::SetpLeU64 => (a <= b).into(),
        ScalarOp::SetpLtU64 => (a < b).into(),
        ScalarOp::SetpNeU64 => (a != b).into(),
        ScalarOp::ShrS32 => signed(a32 as i32 >> b32.min(31)),
        ScalarOp::ShrS64 => (a as i64 >> b32.min(63)) as u64,
        ScalarOp::SqrtF64 => da.sqrt().to_bits(),
        ScalarOp::SubF64 => (da - db).to_bits(),
        ScalarOp::XorB64 => a ^ b,
        ScalarOp::XorPred => a ^ b,
        ScalarOp::CvtF32Bf16
        | ScalarOp::CvtF32F16
        | ScalarOp::CvtBf16F32
        | ScalarOp::CvtBf16x2F32
        | ScalarOp::CvtF16F32
        | ScalarOp::CvtF16x2E4m3x2
        | ScalarOp::CvtF16x2E5m2x2
        | ScalarOp::CvtF16x2F32
        | ScalarOp::CvtE2m1x2F32
        | ScalarOp::CvtE4m3x2F32
        | ScalarOp::CvtE5m2x2F32
        | ScalarOp::DivApproxF32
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
    let within = |low, high| Val::within(low, high, by);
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
        | ScalarOp::SqrtF32 => Val::unknown(pc),
        _ => Val { bits: ANYTHING, by },
    }
}

/// Whether `op` says something about its result even where an operand is unknown; the others only pass on
/// that it is, and where from.
const fn bounds_unknowns(op: ScalarOp) -> bool {
    use ScalarOp::*;
    matches!(
        op,
        Ex2F32 | Ex2FtzF32 | Lg2F32 | Lg2FtzF32 | TanhF32 | RcpF32 | RcpFtzF32 | RsqrtFtzF32 | SqrtF32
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
#[derive(Debug, Clone)]
struct Row {
    /// The low and high halves of [`Val::bits`].
    lo: Words,
    hi: Words,
    /// [`Val::by`].
    by: Words,
    /// Lanes whose value is known.
    known: u32,
}

impl Row {
    const fn of(val: Val) -> Self {
        Self {
            lo: [val.bits as u32; LANES],
            hi: [(val.bits >> 32) as u32; LANES],
            by: [val.by; LANES],
            known: if val.is_known() { ALL_LANES } else { 0 },
        }
    }

    const fn get(&self, lane: usize) -> Val {
        Val { bits: (self.hi[lane] as u64) << 32 | self.lo[lane] as u64, by: self.by[lane] }
    }

    const fn put(&mut self, lane: usize, val: Val) {
        self.lo[lane] = val.bits as u32;
        self.hi[lane] = (val.bits >> 32) as u32;
        self.by[lane] = val.by;
        let bit = 1 << lane;
        self.known = if val.is_known() { self.known | bit } else { self.known & !bit };
    }

    /// Takes `from`'s values in the lanes of `mask`.
    fn blend(&mut self, from: &Self, mask: u32) {
        for (lane, bit) in BIT.iter().enumerate() {
            let taken = mask & bit != 0;
            self.lo[lane] = if taken { from.lo[lane] } else { self.lo[lane] };
            self.hi[lane] = if taken { from.hi[lane] } else { self.hi[lane] };
            self.by[lane] = if taken { from.by[lane] } else { self.by[lane] };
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
#[derive(Debug, Clone)]
enum Reg {
    Same(Val),
    /// 0 or 1 in every lane: a predicate.
    Bits(u32),
    /// `val` in the lanes of `mask`, and `rest`'s values in the others.
    Part { mask: u32, val: Val, rest: Box<Row> },
    Each(Box<Row>),
}

impl Reg {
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
            Self::Same(Val { bits: 0, by: 0 }) => Some(0),
            Self::Same(Val { bits: 1, by: 0 }) => Some(ALL_LANES),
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

impl Regs {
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
        if let Some(bits) = eval_test(op, s) {
            return Out::Bits(bits);
        }
        if eval_row(op, s, out).is_some() {
            return Out::Row;
        }
    } else if known == 0 && !bounds_unknowns(op) {
        // Known operands name no source, and 0 is less than any.
        let mut by = [0; LANES];
        for source in &s[..arity] {
            for (by, from) in by.iter_mut().zip(source.by()) {
                *by = (*by).max(from);
            }
        }
        *out = Row { by, known: 0, ..Row::of(Val { bits: ANYTHING, by: NOTHING }) };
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
    }
    out.known = chosen & a_known | !chosen & b_known;
}

/// [`eval_scalar`] over operands known in all lanes that matter; `None` for the operations too rare to be
/// worth a loop of their own.
fn eval_row(op: ScalarOp, s: &[Source<'_>; 3], out: &mut Row) -> Option<()> {
    let [a, b, c] = s;
    let low = |v: u64| v & 0xffff_ffff;
    match op {
        ScalarOp::AddU64 => {
            let (a_lo, a_hi, b_lo, b_hi) = (a.lo(), a.hi(), b.lo(), b.hi());
            for lane in 0..LANES {
                let lo = a_lo[lane].wrapping_add(b_lo[lane]);
                let carry = u32::from(lo < a_lo[lane]);
                out.lo[lane] = lo;
                out.hi[lane] = a_hi[lane].wrapping_add(b_hi[lane]).wrapping_add(carry);
            }
        }
        ScalarOp::MulWideU32 => wide(a, b, out, |a, b| low(a) * low(b)),
        ScalarOp::SubU64 => wide(a, b, out, u64::wrapping_sub),
        ScalarOp::MulLoU64 => wide(a, b, out, u64::wrapping_mul),
        ScalarOp::ShlB64 => wide(a, b, out, |a, b| a.checked_shl(b as u32).unwrap_or(0)),
        ScalarOp::ShrU64 => wide(a, b, out, |a, b| a.checked_shr(b as u32).unwrap_or(0)),
        ScalarOp::OrB64 => wide(a, b, out, |a, b| a | b),
        ScalarOp::MovU64 | ScalarOp::CvtaParamU64 | ScalarOp::CvtaGlobalU64 => {
            (out.lo, out.hi) = (a.lo(), a.hi());
        }
        _ => (out.lo, out.hi) = (eval_narrow(op, a, b, c)?, [0; LANES]),
    }
    (out.by, out.known) = ([0; LANES], ALL_LANES);
    Some(())
}

#[inline(always)]
fn wide(a: &Source<'_>, b: &Source<'_>, out: &mut Row, f: impl Fn(u64, u64) -> u64) {
    let (a_lo, a_hi, b_lo, b_hi) = (a.lo(), a.hi(), b.lo(), b.hi());
    for lane in 0..LANES {
        let whole = |lo: u32, hi: u32| u64::from(hi) << 32 | u64::from(lo);
        let val = f(whole(a_lo[lane], a_hi[lane]), whole(b_lo[lane], b_hi[lane]));
        (out.lo[lane], out.hi[lane]) = (val as u32, (val >> 32) as u32);
    }
}

#[inline(always)]
fn pairs(a: &Source<'_>, b: &Source<'_>, f: impl Fn(u32, u32) -> u32) -> Words {
    let (mut a, b) = (a.lo(), b.lo());
    for (a, b) in a.iter_mut().zip(b) {
        *a = f(*a, b);
    }
    a
}

/// The 32-bit operations of [`eval_scalar`].
fn eval_narrow(op: ScalarOp, a: &Source<'_>, b: &Source<'_>, c: &Source<'_>) -> Option<Words> {
    // Shifts are by one amount almost always, which is a loop without a test in it.
    let by = match b {
        Source::Same(by) if (by.bits as u32) < u32::BITS => Some(by.bits as u32),
        _ => None,
    };
    Some(match op {
        ScalarOp::AddU32 => pairs(a, b, u32::wrapping_add),
        ScalarOp::SubU32 => pairs(a, b, u32::wrapping_sub),
        ScalarOp::MulLoU32 => pairs(a, b, u32::wrapping_mul),
        ScalarOp::MadLoU32 => {
            let mut sums = pairs(a, b, u32::wrapping_mul);
            for (sum, c) in sums.iter_mut().zip(c.lo()) {
                *sum = sum.wrapping_add(c);
            }
            sums
        }
        ScalarOp::AndB32 => pairs(a, b, |a, b| a & b),
        ScalarOp::OrB32 => pairs(a, b, |a, b| a | b),
        ScalarOp::XorB32 => pairs(a, b, |a, b| a ^ b),
        ScalarOp::MinU32 => pairs(a, b, u32::min),
        ScalarOp::MaxU32 => pairs(a, b, u32::max),
        ScalarOp::MinS32 => pairs(a, b, |a, b| (a as i32).min(b as i32) as u32),
        ScalarOp::MaxS32 => pairs(a, b, |a, b| (a as i32).max(b as i32) as u32),
        ScalarOp::DivU32 => pairs(a, b, |a, b| a.checked_div(b).unwrap_or(u32::MAX)),
        ScalarOp::RemU32 => pairs(a, b, |a, b| a.checked_rem(b).unwrap_or(a)),
        ScalarOp::ShlB32 => match by {
            Some(by) => a.lo().map(|a| a << by),
            None => pairs(a, b, |a, b| a.checked_shl(b).unwrap_or(0)),
        },
        ScalarOp::ShrU32 => match by {
            Some(by) => a.lo().map(|a| a >> by),
            None => pairs(a, b, |a, b| a.checked_shr(b).unwrap_or(0)),
        },
        ScalarOp::MovB32
        | ScalarOp::MovF32
        | ScalarOp::MovS32
        | ScalarOp::MovU32
        | ScalarOp::CvtS32U32
        | ScalarOp::CvtU32S32
        | ScalarOp::CvtU32U64
        | ScalarOp::CvtU64U32 => a.lo(),
        ScalarOp::MovB16 | ScalarOp::MovU16 | ScalarOp::CvtU16U32 | ScalarOp::CvtU32U16 => {
            a.lo().map(|a| a & 0xffff)
        }
        _ => return None,
    })
}

/// The predicates of [`eval_scalar`] on integers and on other predicates, as a mask. Lanes that do not run
/// get bits that mean nothing.
fn eval_test(op: ScalarOp, s: &[Source<'_>; 3]) -> Option<u32> {
    let [a, b, _] = s;
    let bits = |source: &Source<'_>| match source {
        Source::Bits(bits) => Some(*bits),
        Source::Same(Val { bits: 0, .. }) => Some(0),
        Source::Same(Val { bits: 1, .. }) => Some(ALL_LANES),
        _ => None,
    };
    Some(match op {
        ScalarOp::AndPred => bits(a)? & bits(b)?,
        ScalarOp::OrPred => bits(a)? | bits(b)?,
        ScalarOp::NotPred => !bits(a)?,
        ScalarOp::MovPred => bits(a)?,
        ScalarOp::SetpEqS32 | ScalarOp::SetpEqU32 => test(a, b, |a, b| a == b),
        ScalarOp::SetpNeU32 => test(a, b, |a, b| a != b),
        ScalarOp::SetpGeU32 => test(a, b, |a, b| a >= b),
        ScalarOp::SetpGtU32 => test(a, b, |a, b| a > b),
        ScalarOp::SetpLeU32 => test(a, b, |a, b| a <= b),
        ScalarOp::SetpLtU32 => test(a, b, |a, b| a < b),
        ScalarOp::SetpGeS32 => test(a, b, |a, b| a as i32 >= b as i32),
        ScalarOp::SetpLtS32 => test(a, b, |a, b| (a as i32) < b as i32),
        _ => return None,
    })
}

#[inline(always)]
fn test(a: &Source<'_>, b: &Source<'_>, f: impl Fn(u32, u32) -> bool) -> u32 {
    let held = pairs(a, b, |a, b| if f(a, b) { u32::MAX } else { 0 });
    held.iter().zip(BIT).fold(0, |bits, (held, bit)| bits | held & bit)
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
                0 => Val::unknown(self.below(9)),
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
                    let srcs: Vec<u32> = (0..op.arity()).map(|_| rng.below(REGS) as u32).collect();
                    let of = |i: usize, lane: usize| {
                        srcs.get(i).map_or(Val::known(0), |reg| model[*reg as usize][lane])
                    };
                    let want: Vec<(usize, Val)> = lanes(mask)
                        .map(|l| (l, eval_val(op, [of(0, l), of(1, l), of(2, l)], op.arity(), step)))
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
}
