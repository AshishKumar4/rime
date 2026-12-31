//! Rime's one prologue/epilogue IR (`#![forbid(unsafe_code)]`), re-exported from the shared
//! device-agnostic [`rime_schedule::hook_ir`] crate and extended with NVIDIA `FormalBufferSpec`
//! / `BufferDType` ABI projection helpers (`side_specs`, `buffer_dtype`).

pub mod emit;

pub use rime_schedule::hook_ir::{
    Axis, Binary, Bits, Compare, Convert, Coordinate, Dtype, HookError, Index, Kind, Logic, Node,
    Output, Program, Side, Unary, Value, Builder, operands,
};

use crate::codegen::abi::{DimConstraint, FormalBufferSpec, dtype_bit};
use crate::codegen::tma::BufferDType;

/// One of a family's extents as its own buffers state it: dimension `dim` of argument `arg`, scaled
/// by `mul / div` (e.g., `1 / 2` for a gated pair's halved output columns, or `2 / 1` for a plain
/// two-part B whose concatenated output has `2 * W.dims[1]` columns).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Extent {
    pub arg: u8,
    pub dim: u8,
    pub mul: u16,
    pub div: u16,
}

const fn reduce_extent_ratio(num: u16, den: u16) -> (u16, u16) {
    if num == 0 || den == 0 {
        return (num, den);
    }
    let (mut a, mut b) = (num, den);
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    (num / a, den / a)
}

impl Extent {
    pub const fn of(arg: u8, dim: u8) -> Self {
        Self { arg, dim, mul: 1, div: 1 }
    }

    pub const fn divided(arg: u8, dim: u8, div: u16) -> Self {
        Self { arg, dim, mul: 1, div }
    }

    pub const fn scaled(arg: u8, dim: u8, mul: u16, div: u16) -> Self {
        Self { arg, dim, mul, div }
    }

    pub const fn whole(self) -> DimConstraint {
        let (arg, dim) = (self.arg, self.dim);
        let (mul, div) = reduce_extent_ratio(self.mul, self.div);
        match (mul, div) {
            (1, 1) => DimConstraint::EqArgDim { arg, dim },
            (1, d) => DimConstraint::DivArgDim { arg, dim, div: d },
            (m, d) => DimConstraint::MulDivArgDim { arg, dim, mul: m, div: d },
        }
    }

    pub fn runs(self, span: u16) -> Option<DimConstraint> {
        if self.mul == 0 || self.div == 0 || span == 0 {
            return None;
        }
        let (arg, dim) = (self.arg, self.dim);
        if span == 1 {
            return Some(self.whole());
        }
        let den = self.div.checked_mul(span)?;
        let (mul, div) = reduce_extent_ratio(self.mul, den);
        if mul != 1 {
            return None;
        }
        Some(match div {
            1 => DimConstraint::EqArgDim { arg, dim },
            d => DimConstraint::CeilDivArgDim { arg, dim, div: d },
        })
    }

    pub const fn parts(self, count: u16) -> Option<DimConstraint> {
        if count == 0 || self.mul == 0 || self.div == 0 {
            return None;
        }
        let Some(num) = self.mul.checked_mul(count) else {
            return None;
        };
        let (mul, div) = reduce_extent_ratio(num, self.div);
        let (arg, dim) = (self.arg, self.dim);
        Some(match (mul, div) {
            (1, 1) => DimConstraint::EqArgDim { arg, dim },
            (1, d) => DimConstraint::DivArgDim { arg, dim, div: d },
            (m, d) => DimConstraint::MulDivArgDim { arg, dim, mul: m, div: d },
        })
    }
}

/// Maps a hook [`Dtype`] to its NVIDIA formal ABI [`BufferDType`].
pub const fn buffer_dtype(dtype: Dtype) -> BufferDType {
    match dtype {
        Dtype::F32 => BufferDType::F32,
        Dtype::Bf16 => BufferDType::Bf16,
        Dtype::F16 => BufferDType::F16,
        Dtype::F8E4M3 => BufferDType::F8E4M3Fn,
        Dtype::F8E5M2 => BufferDType::F8E5M2,
        Dtype::F8E8M0 => BufferDType::F8E8M0Fnu,
        Dtype::Pred | Dtype::U8 => BufferDType::U8,
        Dtype::U32 => BufferDType::U32,
    }
}

/// Each side operand's formal buffer, its dimensions the family's extents': the rows' and the
/// columns' where its own buffers state them (`Extent`), a group's as it states its groups' count;
/// none where a run of a side is one no ABI divisor states (`Extent::runs`).
pub fn side_specs(
    program: &Program,
    rows: Extent,
    cols: Extent,
    groups: DimConstraint,
) -> Option<Vec<FormalBufferSpec>> {
    program
        .sides()
        .iter()
        .map(|side| {
            let index = side.index;
            let mut spanned = Vec::with_capacity(3);
            if index.group {
                spanned.push(groups);
            }
            for (axis, extent) in [(index.row, rows), (index.col, cols)] {
                match axis {
                    Axis::Broadcast => {}
                    Axis::Block(span) => spanned.push(extent.runs(span)?),
                    Axis::Periodic(period) => {
                        spanned.push(DimConstraint::Fixed(u64::from(period)))
                    }
                    Axis::Member { span, count, .. } => {
                        spanned.push(extent.runs(span)?);
                        spanned.push(DimConstraint::Fixed(u64::from(count)));
                    }
                    Axis::Slot { count, .. } | Axis::Slots(count) => {
                        spanned.push(DimConstraint::Fixed(u64::from(count)))
                    }
                    Axis::Part { count, .. } | Axis::Parts(count) => spanned.push(extent.parts(count)?),
                }
            }
            if spanned.is_empty() {
                spanned.push(DimConstraint::Fixed(1));
            }
            let mut dims = [DimConstraint::AnyPos; 5];
            dims[..spanned.len()].copy_from_slice(&spanned);
            Some(FormalBufferSpec {
                dtype_mask: dtype_bit(buffer_dtype(side.dtype)),
                rank: Some(spanned.len() as u8),
                dims,
                same_dtype_as_arg: None,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_side_held_whole_is_read_by_its_entries_alone() {
        let mut b = Builder::new(1);
        let acc = b.lane(0).unwrap();
        let slots = b.declare(Dtype::F32, Index { group: false, row: Axis::EACH, col: Axis::Slots(4) }).unwrap();
        let plain = b.declare(Dtype::F32, Index::COL).unwrap();
        assert_eq!(b.read(slots), Err(HookError::NoSuchEntry));
        assert_eq!(b.entry(slots, 4), Err(HookError::NoSuchEntry));
        assert_eq!(b.entry(plain, 0), Err(HookError::NoSuchEntry));
        let whole = Index { group: false, row: Axis::EACH, col: Axis::Parts(2) };
        assert_eq!(b.side(Dtype::F32, whole), Err(HookError::NoSuchEntry));
        let both = Index { group: false, row: Axis::Slots(2), col: Axis::Parts(2) };
        assert_eq!(b.declare(Dtype::F32, both), Err(HookError::NoSuchEntry));
        let (first, last) = (b.entry(slots, 0).unwrap(), b.entry(slots, 3).unwrap());
        let bias = b.read(plain).unwrap();
        let sum = b.binary(Binary::Add, first, last).unwrap();
        let sum = b.binary(Binary::Add, sum, bias).unwrap();
        let out = b.binary(Binary::Add, acc, sum).unwrap();
        b.output(out, Dtype::F32).unwrap();
        let program = b.finish().unwrap();
        assert_eq!(Program::parse(&program.canonical()).unwrap(), program);
        assert_eq!(Axis::parse("#*/4"), Ok(Axis::Slots(4)));
        assert_eq!(Axis::parse("+*/4"), Ok(Axis::Parts(4)));
        assert_eq!(Axis::parse("#*/1"), Err(HookError::Unreadable));
        let rows = Extent::of(0, 0);
        let cols = Extent::of(1, 0);
        let specs = side_specs(&program, rows, cols, DimConstraint::AnyPos).unwrap();
        assert_eq!(specs[0].dims[..2], [DimConstraint::EqArgDim { arg: 0, dim: 0 }, DimConstraint::Fixed(4)]);
        let mut b = Builder::new(1);
        let acc = b.lane(0).unwrap();
        b.declare(Dtype::F32, Index { group: false, row: Axis::Broadcast, col: Axis::Parts(2) }).unwrap();
        b.output(acc, Dtype::F32).unwrap();
        assert_eq!(b.finish().map(|_| ()), Err(HookError::UnreadSide));
    }

    fn biased_silu() -> Program {
        let mut b = Builder::new(1);
        let acc = b.lane(0).unwrap();
        let bias = b.side(Dtype::F32, Index::COL).unwrap();
        let sum = b.binary(Binary::Add, acc, bias).unwrap();
        let rounded = b.round(Dtype::Bf16, sum).unwrap();
        let act = b.unary(Unary::Silu, rounded).unwrap();
        b.output(act, Dtype::Bf16).unwrap();
        b.output(sum, Dtype::F32).unwrap();
        b.finish().unwrap()
    }

    #[test]
    fn a_program_reads_back_from_its_canonical_text_as_itself() {
        let program = biased_silu();
        assert_eq!(Program::parse(&program.canonical()).unwrap(), program);
    }

    #[test]
    fn one_computation_is_one_node_and_an_unread_one_none() {
        let mut b = Builder::new(1);
        let acc = b.lane(0).unwrap();
        let two = b.constant(2.0).unwrap();
        let first = b.binary(Binary::Mul, acc, two).unwrap();
        let again = b.binary(Binary::Mul, acc, two).unwrap();
        b.unary(Unary::Exp, acc).unwrap();
        assert_eq!(first, again);
        b.output(first, Dtype::F32).unwrap();
        assert_eq!(b.finish().unwrap().nodes().len(), 3);
    }

    #[test]
    fn a_side_no_output_reads_and_a_predicate_stored_are_refused() {
        let mut b = Builder::new(1);
        let acc = b.lane(0).unwrap();
        b.side(Dtype::F32, Index::ROW).unwrap();
        b.output(acc, Dtype::F32).unwrap();
        assert_eq!(b.finish(), Err(HookError::UnreadSide));
        let mut b = Builder::new(1);
        let acc = b.lane(0).unwrap();
        let positive = b.compare(Compare::Gt, acc, acc).unwrap();
        assert_eq!(b.output(positive, Dtype::F32), Err(HookError::KindMismatch));
        assert_eq!(b.lane(1), Err(HookError::NoSuchLane));
        let empty = Index { group: false, row: Axis::Block(0), col: Axis::Broadcast };
        assert_eq!(b.side(Dtype::F32, empty), Err(HookError::Unreadable));
        assert_eq!(b.side(Dtype::F32, Index { col: Axis::Periodic(0), ..Index::ROW }), Err(HookError::Unreadable));
        assert_eq!(b.side(Dtype::F32, Index { col: Axis::Periodic(1), ..Index::ROW }), Err(HookError::Unreadable));
        let mut b = Builder::new(1);
        let acc = b.lane(0).unwrap();
        let group = b.index(Coordinate::Group).unwrap();
        let group = b.convert(Convert::ToF32, group).unwrap();
        let sum = b.binary(Binary::Add, acc, group).unwrap();
        b.output(sum, Dtype::F32).unwrap();
        assert!(b.finish().unwrap().reads_group());
    }

    #[test]
    fn a_lane_read_through_one_rounding_alone_stands_for_its_stored_rounding() {
        let program = biased_silu();
        assert!(!program.reads_lane_rounded_alone(0, Dtype::Bf16));
        let mut b = Builder::new(1);
        let acc = b.lane(0).unwrap();
        let rounded = b.round(Dtype::Bf16, acc).unwrap();
        let act = b.unary(Unary::Sigmoid, rounded).unwrap();
        b.output(act, Dtype::Bf16).unwrap();
        assert!(b.finish().unwrap().reads_lane_rounded_alone(0, Dtype::Bf16));
    }

    #[test]
    fn a_blocked_side_spans_its_extent_in_runs() {
        let mut b = Builder::new(1);
        let operand = b.lane(0).unwrap();
        let inv_rms = b
            .side(
                Dtype::F32,
                Index {
                    group: false,
                    row: Axis::EACH,
                    col: Axis::Block(2048),
                },
            )
            .unwrap();
        let weight = b.side(Dtype::Bf16, Index::COL).unwrap();
        let scaled = b.binary(Binary::Mul, operand, inv_rms).unwrap();
        let normed = b.binary(Binary::Mul, scaled, weight).unwrap();
        b.output(normed, Dtype::Bf16).unwrap();
        let program = b.finish().unwrap();
        let specs = side_specs(&program, Extent::of(0, 0), Extent::of(0, 1), DimConstraint::AnyPos).unwrap();
        assert_eq!(specs[0].rank, Some(2));
        assert_eq!(
            specs[0].dims[1],
            DimConstraint::CeilDivArgDim {
                arg: 0,
                dim: 1,
                div: 2048
            }
        );
        assert_eq!(specs[1].dims[0], DimConstraint::EqArgDim { arg: 0, dim: 1 });
        assert_eq!(Program::parse(&program.canonical()).unwrap(), program);
    }

    #[test]
    fn a_periodic_side_spans_its_period_and_a_mask_reads_as_a_predicate() {
        let mut b = Builder::new(1);
        let streams = b.lane(0).unwrap();
        let weight = b
            .side(
                Dtype::Bf16,
                Index {
                    group: false,
                    row: Axis::Broadcast,
                    col: Axis::Periodic(2048),
                },
            )
            .unwrap();
        let mask = b.side(Dtype::Pred, Index::ROW).unwrap();
        let zero = b.constant(0.0).unwrap();
        assert_eq!(
            b.binary(Binary::Mul, mask, weight),
            Err(HookError::KindMismatch)
        );
        let scaled = b.binary(Binary::Mul, streams, weight).unwrap();
        let kept = b.select(mask, scaled, zero).unwrap();
        b.output(kept, Dtype::Bf16).unwrap();
        let program = b.finish().unwrap();
        let specs = side_specs(&program, Extent::of(0, 0), Extent::of(0, 1), DimConstraint::AnyPos).unwrap();
        assert_eq!(
            (specs[0].rank, specs[0].dims[0]),
            (Some(1), DimConstraint::Fixed(2048))
        );
        assert_eq!(specs[1].dtype_mask, dtype_bit(BufferDType::U8));
        assert_eq!(Program::parse(&program.canonical()).unwrap(), program);
    }

    #[test]
    fn slot_and_part_axes_round_trip_and_derive_side_specs() {
        assert!(Axis::Slot { at: 0, count: 4 }.valid());
        assert!(Axis::Part { at: 3, count: 4 }.valid());
        assert!(!Axis::Slot { at: 4, count: 4 }.valid());
        assert!(!Axis::Slot { at: 0, count: 1 }.valid());
        assert!(!Axis::Part { at: 2, count: 2 }.valid());
        assert!(!Axis::Part { at: 0, count: 1 }.valid());
        assert_eq!(Axis::parse("#2/4"), Ok(Axis::Slot { at: 2, count: 4 }));
        assert_eq!(Axis::parse("+3/4"), Ok(Axis::Part { at: 3, count: 4 }));
        assert!(Axis::parse("#4/4").is_err());
        assert!(Axis::parse("+0/1").is_err());

        let mut b = Builder::new(0);
        let rate = b
            .side(
                Dtype::F32,
                Index {
                    group: false,
                    row: Axis::EACH,
                    col: Axis::Slot { at: 1, count: 4 },
                },
            )
            .unwrap();
        let stream = b
            .side(
                Dtype::Bf16,
                Index {
                    group: false,
                    row: Axis::EACH,
                    col: Axis::Part { at: 1, count: 4 },
                },
            )
            .unwrap();
        let prod = b.binary(Binary::Mul, rate, stream).unwrap();
        b.output(prod, Dtype::F32).unwrap();
        let program = b.finish().unwrap();
        assert_eq!(Program::parse(&program.canonical()).unwrap(), program);

        let specs = side_specs(&program, Extent::of(0, 0), Extent::of(1, 1), DimConstraint::AnyPos).unwrap();
        assert_eq!(specs.len(), 2);
        assert_eq!(specs[0].rank, Some(2));
        assert_eq!(specs[0].dims[0], DimConstraint::EqArgDim { arg: 0, dim: 0 });
        assert_eq!(specs[0].dims[1], DimConstraint::Fixed(4));
        assert_eq!(specs[1].rank, Some(2));
        assert_eq!(specs[1].dims[0], DimConstraint::EqArgDim { arg: 0, dim: 0 });
        assert_eq!(
            specs[1].dims[1],
            DimConstraint::MulDivArgDim {
                arg: 1,
                dim: 1,
                mul: 4,
                div: 1
            }
        );

        let specs_div = side_specs(&program, Extent::of(0, 0), Extent::divided(0, 1, 4), DimConstraint::AnyPos).unwrap();
        assert_eq!(specs_div[1].dims[1], DimConstraint::EqArgDim { arg: 0, dim: 1 });

        let mut e8 = Builder::new(1);
        let code = e8.lane(0).unwrap();
        let scale = e8
            .side(Dtype::F8E8M0, Index { group: false, row: Axis::EACH, col: Axis::Block(32) })
            .unwrap();
        assert_eq!(e8.round(Dtype::F8E8M0, code), Err(HookError::KindMismatch));
        assert_eq!(e8.output(code, Dtype::F8E8M0), Err(HookError::KindMismatch));
        let prod = e8.binary(Binary::Mul, code, scale).unwrap();
        e8.output(prod, Dtype::Bf16).unwrap();
        let e8_prog = e8.finish().unwrap();
        assert_eq!(Program::parse(&e8_prog.canonical()).unwrap(), e8_prog);
        let e8_specs = side_specs(&e8_prog, Extent::of(0, 0), Extent::of(0, 1), DimConstraint::AnyPos).unwrap();
        assert_eq!(e8_specs[0].dtype_mask, dtype_bit(BufferDType::F8E8M0Fnu));
    }

    #[test]
    fn is_e2m1_recognizes_negated_subnormal_and_packing_round_trips() {
        use crate::codegen::gemm::{Packing, Plane};

        let mut b = Builder::with_lanes(&[Kind::U32]).unwrap();
        let code = b.lane(0).unwrap();
        let one = b.integer(1).unwrap();
        let three = b.integer(3).unwrap();
        let c126 = b.integer(126).unwrap();
        let c22 = b.integer(22).unwrap();
        let c23 = b.integer(23).unwrap();
        let c31 = b.integer(31).unwrap();
        let zero = b.integer(0).unwrap();
        let half = b.constant(0.5).unwrap();
        let code_shr1 = b.bits(Bits::Shr, code, one).unwrap();
        let exp = b.bits(Bits::And, code_shr1, three).unwrap();
        let man = b.bits(Bits::And, code, one).unwrap();
        let code_shr3 = b.bits(Bits::Shr, code, three).unwrap();
        let sign = b.bits(Bits::Shl, code_shr3, c31).unwrap();
        let exp_bias = b.bits(Bits::Add, exp, c126).unwrap();
        let raised = b.bits(Bits::Shl, exp_bias, c23).unwrap();
        let sign_exp = b.bits(Bits::Or, sign, raised).unwrap();
        let man_shl = b.bits(Bits::Shl, man, c22).unwrap();
        let normal_bits = b.bits(Bits::Or, sign_exp, man_shl).unwrap();
        let normal = b.convert(Convert::FromBits, normal_bits).unwrap();
        let man_f32 = b.convert(Convert::ToF32, man).unwrap();
        let sub_pos = b.binary(Binary::Mul, man_f32, half).unwrap();
        let sub_neg = b.unary(Unary::Neg, sub_pos).unwrap();
        let is_neg = b.compare(Compare::Ne, sign, zero).unwrap();
        let sub = b.select(is_neg, sub_neg, sub_pos).unwrap();
        let is_sub = b.compare(Compare::Eq, exp, zero).unwrap();
        let val = b.select(is_sub, sub, normal).unwrap();
        b.output(val, Dtype::Bf16).unwrap();
        let prog = b.finish().unwrap();
        assert!(prog.is_e2m1(val, 0));

        let nvfp4 = Packing::from_planes(16, 2, &[Plane { bits: 4, words: 1, offset: 0 }]).unwrap();
        assert_eq!(nvfp4.format(), "g16 w2 p4.1.0");
        assert_eq!(Packing::parse(&nvfp4.format()), Some(nvfp4));
        assert!(Packing::from_planes(16, 2, &[Plane { bits: 4, words: 1, offset: 0 }, Plane { bits: 4, words: 1, offset: 1 }]).is_none());
    }
}
