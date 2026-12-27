//! Effective operands of StableHLO dot_general. Express the index
//! maps as reshapes and broadcasts, so pointwise fusion can address
//! the factors directly, without an index tensor or a gather.

use super::{Binary, Class, Compare, Dot, Element, Maker, Op, Shape, Value};

#[derive(Default)]
pub(crate) struct Operand {
    pub(crate) scaling: Option<Scaling>,
    pub(crate) sparse: Option<Sparse>,
}

pub(crate) struct Scaling {
    pub(crate) scale: Value,
    pub(crate) zero: Option<Value>,
    pub(crate) blocks: Vec<Block>,
    pub(crate) element: Element,
}

/// Each group interleaves `lanes` blocks of `size` elements by chunks
/// of `step`. A contiguous block has one lane and one chunk.
pub(crate) struct Block {
    pub(crate) count: u64,
    pub(crate) lanes: u64,
    pub(crate) size: u64,
    pub(crate) step: u64,
}

pub(crate) struct Sparse {
    pub(crate) positions: Value,
    pub(crate) dim: usize,
    pub(crate) width: u64,
    pub(crate) stride: u64,
}

impl Maker<'_> {
    pub(crate) fn effective(&mut self, value: Value, operand: &Operand, arithmetic: Option<Element>) -> Value {
        let mut value = value;
        if let Some(scaling) = &operand.scaling {
            let dims = self.shape(value).dims;
            value = self.as_number(value, scaling.element);
            if let Some(zero) = scaling.zero {
                let zero = self.factor(zero, scaling, &dims);
                value = self.binary(Binary::Subtract, value, zero);
            }
            let scale = self.factor(scaling.scale, scaling, &dims);
            value = self.binary(Binary::Multiply, value, scale);
        } else if let Some(ty) = arithmetic && self.values[value].element.is_integer() {
            // One-sided scaling leaves the integer peer unscaled, but
            // multiplication takes place in the dequantized domain.
            value = self.as_number(value, ty);
        }
        if let Some(sparse) = &operand.sparse {
            value = self.dense(value, sparse);
        }
        value
    }

    /// A scale or stored quantity in the arithmetic of dequantization.
    /// A UE8M0 byte is an IEEE exponent, except zero means 2^-127 and
    /// all ones denotes NaN. PJRT sub-byte integers occupy the low bits.
    fn as_number(&mut self, value: Value, into: Element) -> Value {
        let Shape { element, dims } = self.shape(value);
        let number = match element {
            Element::F8E8M0FNU => {
                let raw = self.bits(value, Element::U8);
                let word = self.convert(raw, Element::U32);
                let bits = self.by(Binary::ShiftLeft, word, 23);
                let zero = self.all(Element::U32, &dims, 0);
                let least = self.all(Element::U32, &dims, 0x0040_0000);
                let is_zero = self.compare(Compare::Eq, word, zero);
                let bits = self.select(is_zero, least, bits);
                let last = self.all(Element::U32, &dims, 255);
                let nan = self.all(Element::U32, &dims, 0x7fc0_0000);
                let is_nan = self.compare(Compare::Eq, word, last);
                let bits = self.select(is_nan, nan, bits);
                self.bits(bits, Element::F32)
            }
            Element::S2 | Element::S4 | Element::U2 | Element::U4 => {
                let signed = element.class() == Class::Signed;
                let byte = self.bits(value, if signed { Element::S8 } else { Element::U8 });
                let shift = i64::from(8 - element.width());
                let high = self.by(Binary::ShiftLeft, byte, shift);
                self.by(if signed { Binary::ShiftRightArithmetic } else { Binary::ShiftRightLogical }, high, shift)
            }
            _ => value,
        };
        self.convert(number, into)
    }

    /// In [group, chunk, lane, within chunk] coordinates only group
    /// and lane index the scale. Trim unused factors before broadcasting
    /// and trim a partial final contiguous block afterwards.
    fn factor(&mut self, mut value: Value, scaling: &Scaling, dims: &[u64]) -> Value {
        let (mut from, mut mapping, mut to, mut padded) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (axis, &Block { count, lanes, size, step }) in scaling.blocks.iter().enumerate() {
            value = self.slice(value, axis, (0, count));
            mapping.push(to.len());
            if lanes == 1 {
                let span = size.min(dims[axis]);
                from.push(count);
                to.extend([count, span]);
                padded.push(count * span);
            } else {
                mapping.push(to.len() + 2);
                from.extend([count / lanes, lanes]);
                to.extend([count / lanes, size / step, lanes, step]);
                padded.push(dims[axis]);
            }
        }
        value = self.as_number(value, scaling.element);
        value = self.reshape(value, &from);
        value = self.op(Op::Broadcast { dims: mapping }, &[value], scaling.element, &to);
        value = self.reshape(value, &padded);
        for (axis, &extent) in dims.iter().enumerate() {
            value = self.slice(value, axis, (0, extent));
        }
        value
    }

    /// Split the stored dimension into [group, lane] and insert the
    /// position within the group between them. Select *after* scaling so
    /// that pruned positions are zero regardless of the zero point.
    fn dense(&mut self, value: Value, sparse: &Sparse) -> Value {
        let Sparse { positions, dim, width, stride } = *sparse;
        let Shape { element, mut dims } = self.shape(value);
        let mut expanded = dims.clone();
        expanded.splice(dim..=dim, [dims[dim] / stride, width, stride]);
        let mut stored = expanded.clone();
        stored.remove(dim + 1);
        let spread = |maker: &mut Self, v: Value| {
            let element = maker.values[v].element;
            let v = maker.reshape(v, &stored);
            let axes = (0..expanded.len()).filter(|&i| i != dim + 1).collect();
            maker.op(Op::Broadcast { dims: axes }, &[v], element, &expanded)
        };
        let index = if width <= u64::from(u32::MAX) { Element::U32 } else { Element::U64 };
        let positions = self.as_number(positions, index);
        let positions = spread(self, positions);
        let at = self.iota(index, &expanded, dim + 1);
        let kept = self.compare(Compare::Eq, positions, at);
        let present = spread(self, value);
        let zero = self.all(element, &expanded, 0);
        let dense = self.select(kept, present, zero);
        dims[dim] *= width;
        self.reshape(dense, &dims)
    }
}

// --- products as an algorithm computes them -------------------------------------------------------

/// What the operands of a product are rounded to: a type, or TF32, which is no type of its own but the floats of 32 bits
/// that have no more than 10 bits of mantissa.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Rounded {
    To(Element),
    Tf32,
}

/// How a product rounds its operands and sums their products: StableHLO's `DotAlgorithm`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Arithmetic {
    /// Of each operand.
    pub(crate) rounded: [Rounded; 2],
    pub(crate) sum: Element,
    /// Shape of the grid of products of parts.
    pub(crate) components: [u32; 2],
    /// How many products of parts of the operands are summed.
    pub(crate) products: u32,
}

/// Product magnitudes decrease by diagonal of the component grid.
/// Prefer the central pairs on each diagonal, then the smaller left
/// index. Generate only diagonals contributing to the algorithm.
fn products_of_parts(arithmetic: &Arithmetic) -> Vec<(usize, usize)> {
    let [rows, cols] = arithmetic.components.map(|n| n as usize);
    let count = arithmetic.products as usize;
    let mut pairs = Vec::new();
    for diagonal in 0..rows + cols - 1 {
        let start = pairs.len();
        let first = (diagonal + 1).saturating_sub(cols);
        let end = rows.min(diagonal + 1);
        pairs.extend((first..end).map(|i| (i, diagonal - i)));
        pairs[start..].sort_by_key(|(i, j)| i.abs_diff(*j));
        if pairs.len() >= count {
            pairs.truncate(count);
            break;
        }
    }
    pairs
}

impl Maker<'_> {
    /// Has `result` be product `dot` of `a` and `b` as `arithmetic` says: each operand split into parts, each the rest of
    /// it rounded as it says, the largest first, and the products of parts it says summed in its type from the smallest,
    /// then rounded to the result's. One product of operands of the precision of their own is the product of them. An
    /// operand rounded to TF32 is rounded where it is split, whatever then computes the product: tensor cores, which
    /// round it again to no change, or loops, on whatever part of it a device has. The sum of the smaller products is zero where
    /// it is no number, before the largest is added, as an infinite operand times a part of zero is (XLA's
    /// `dot_algorithm_rewriter.cc`, `ReplaceNaNWithZeros`).
    pub(crate) fn product(&mut self, dot: &Dot, [a, b]: [Value; 2], arithmetic: &Arithmetic, result: Value) {
        let pairs = products_of_parts(arithmetic);
        let count = |side: fn(&(usize, usize)) -> usize| pairs.iter().map(side).max().map_or(1, |most| most + 1);
        let to = self.shape(result);
        let a_parts = self.split(a, arithmetic.rounded[0], count(|pair| pair.0));
        let b_parts = self.split(b, arithmetic.rounded[1], count(|pair| pair.1));
        let product = |maker: &mut Self, (i, j): (usize, usize)| {
            maker.op(Op::Dot(dot.clone()), &[a_parts[i], b_parts[j]], arithmetic.sum, &to.dims)
        };
        // The smallest first; there is one at least, the largest, which is added last.
        let mut pairs: Vec<(usize, usize)> = pairs.into_iter().rev().collect();
        let largest = pairs.pop().unwrap_or((0, 0));
        let mut smaller: Option<Value> = None;
        for pair in pairs {
            let next = product(self, pair);
            smaller = Some(smaller.map_or(next, |sum| self.binary(Binary::Add, sum, next)));
        }
        let mut sum = product(self, largest);
        if let Some(smaller) = smaller {
            let is_number = self.compare(Compare::Eq, smaller, smaller);
            let zero = self.all(arithmetic.sum, &to.dims, 0);
            let smaller = self.select(is_number, smaller, zero);
            sum = self.binary(Binary::Add, smaller, sum);
        }
        let found = self.convert(sum, to.element);
        self.becomes(found, result);
    }

    /// The `count` parts of `value` that are each the rest of it `rounded`, the largest first.
    fn split(&mut self, value: Value, rounded: Rounded, count: usize) -> Vec<Value> {
        let mut rest = value;
        if count > 1 && self.values[value].element != Element::F64 {
            rest = self.as_number(value, Element::F32);
        }
        let element = self.values[rest].element;
        let mut parts = Vec::with_capacity(count);
        for nth in 0..count {
            let part = match rounded {
                Rounded::To(narrow) => self.as_number(rest, narrow),
                Rounded::Tf32 => {
                    let wide = self.as_number(rest, Element::F32);
                    self.rounded(wide, (8, 10)).expect("TF32 rounds a binary32 operand")
                }
            };
            parts.push(part);
            if nth + 1 < count {
                let back = self.convert(part, element);
                rest = self.binary(Binary::Subtract, rest, back);
            }
        }
        parts
    }
}
