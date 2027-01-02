//! Operations that are others put together: bits taken for elements of another size, random bits, windows and
//! convolutions as a program is read, and sorts and scatters where a device has only loops to compute them with.
//!
//! What they become computes the same elements, so whatever is known of the others, how they are split over devices and
//! computed in loops, is known of these too.

pub(crate) mod chlo;
pub(crate) mod dot;
mod eigh;
mod orderly;
pub(crate) use orderly::ordered_fold;
mod qr;
pub(crate) use eigh::Eigen;

use std::collections::{BTreeMap, HashMap, HashSet};

use rime_ptx::codegen::rows::{DEFAULT_SCAN_THREADS, SCAN_ITEMS_PER_THREAD};
use rime_xla::loops::{BLOCK, Ty, sort_passes, sort_passes_for};
use rime_xla::schema::{COMPOSITE_CHUNKED_PREFIX_SCAN, COMPOSITE_VERSION};
use rime_xla::wire::DeviceTarget;

use crate::Error;
use crate::kernel::{admits_single_group_tgmm, kernel_order, on_tensor_cores, symmetric_dot_layout};
use crate::number::{Class, Element, Number};
use crate::program::{
    Along, Binary, Body, Compare, Composite, Dot, Function, Gather, Grouped, Literal, Node, Op, Origin, Param, Program,
    Scatter, Setting, Shape, Space, Unary, Value,
};

/// Elements processed per tile by Stage 4 `rime.chunked_prefix_scan` (`256 * 4 = 1024`).
const CHUNK_SCAN_TILE: u64 = (DEFAULT_SCAN_THREADS as u64) * (SCAN_ITEMS_PER_THREAD as u64);
/// Minimum scan axis length to route F32 `Add`/`Multiply` scans onto Stage 4 `rime.chunked_prefix_scan`.
const CHUNK_SCAN_MIN_LEN: u64 = 8;

/// Operations being added to a body.
pub(crate) struct Maker<'m> {
    pub(crate) values: &'m mut Vec<Shape>,
    pub(crate) bodies: &'m mut Vec<Body>,
    pub(crate) nodes: Vec<Node>,
}

impl Maker<'_> {
    fn shape(&self, value: Value) -> Shape {
        self.values[value].clone()
    }

    pub(crate) fn value(&mut self, element: Element, dims: &[u64]) -> Value {
        self.values.push(Shape { element, dims: dims.to_vec() });
        self.values.len() - 1
    }

    pub(crate) fn op(&mut self, op: Op, operands: &[Value], element: Element, dims: &[u64]) -> Value {
        let result = self.value(element, dims);
        self.nodes.push(Node { op, operands: operands.to_vec(), results: vec![result], captures: Vec::new() });
        result
    }

    /// An operation whose result is like its first operand.
    fn like(&mut self, op: Op, operands: &[Value]) -> Value {
        let Shape { element, dims } = self.shape(operands[0]);
        self.op(op, operands, element, &dims)
    }

    fn binary(&mut self, op: Binary, a: Value, b: Value) -> Value {
        self.like(Op::Binary(op), &[a, b])
    }

    /// The first operand and a constant like it.
    pub(crate) fn by(&mut self, op: Binary, a: Value, b: i64) -> Value {
        let Shape { element, dims } = self.shape(a);
        let b = self.all(element, &dims, b);
        self.binary(op, a, b)
    }

    pub(crate) fn compare(&mut self, op: Compare, a: Value, b: Value) -> Value {
        let dims = self.shape(a).dims;
        self.op(Op::Compare(op), &[a, b], Element::Pred, &dims)
    }

    /// Cache writes share the ordinary unique scatter lowering. The
    /// input and output cache have identical backing, while the update
    /// batch and its dynamic addresses have their own leading extent.
    pub(crate) fn cache_write(
        &mut self, rows: rime_graph::placement::CacheRows, cache: Value, updates: Value, result: Value,
    ) {
        let Shape { element, dims } = self.shape(cache);
        let batch = self.values[updates].dims[0];
        let field = crate::program::WorkField::Destinations(rows);
        let addresses = self.op(Op::Work(field), &[], Element::U32, &[batch]);
        let mut flat = vec![dims[0] * dims[1]];
        flat.extend_from_slice(&dims[2..]);
        let base = self.reshape(cache, &flat);
        let mut to = vec![Along { start: Some(0), at: None, size: 1 }];
        to.extend(flat.iter().enumerate().skip(1).map(|(i, &size)| Along { start: None, at: Some(i), size }));
        let scatter = Scatter { unique: true, to, starts: vec![Some(0)], by: None };
        let stored = self.op(Op::Scatter(scatter), &[base, addresses, updates], element, &flat);
        let output = self.reshape(stored, &dims);
        self.becomes(output, result);
    }

    /// Weak order puts all NaNs in one equivalence class above every number.
    /// Expand before sorting and fusion so the same predicates also run on Host.
    pub(crate) fn weak_compare(&mut self, op: Compare, a: Value, b: Value) -> Value {
        let plain = self.compare(op, a, b);
        let extra = match op {
            Compare::Le => self.compare(Compare::Ne, b, b),
            Compare::Ge => self.compare(Compare::Ne, a, a),
            Compare::Lt | Compare::Gt => {
                let (low, high) = if op == Compare::Lt { (a, b) } else { (b, a) };
                let number = self.compare(Compare::Eq, low, low);
                let nan = self.compare(Compare::Ne, high, high);
                self.binary(Binary::And, number, nan)
            }
            Compare::Eq | Compare::Ne => {
                let left = self.compare(Compare::Ne, a, a);
                let right = self.compare(Compare::Ne, b, b);
                let both = self.binary(Binary::And, left, right);
                if op == Compare::Ne {
                    return self.binary(Binary::Xor, plain, both);
                }
                both
            }
        };
        self.binary(Binary::Or, plain, extra)
    }

    fn select(&mut self, pred: Value, yes: Value, no: Value) -> Value {
        let Shape { element, dims } = self.shape(yes);
        self.op(Op::Select, &[pred, yes, no], element, &dims)
    }

    /// A tensor whose elements are all `val`.
    pub(crate) fn all(&mut self, element: Element, dims: &[u64], val: i64) -> Value {
        let mut bytes = vec![0; element.bytes()];
        Number::Int(val).write(element, &mut bytes);
        self.op(Op::Constant(Literal { bytes, splat: true }), &[], element, dims)
    }

    pub(crate) fn convert(&mut self, value: Value, element: Element) -> Value {
        let Shape { element: from, dims } = self.shape(value);
        if from == element { value } else { self.op(Op::Convert, &[value], element, &dims) }
    }

    fn bits(&mut self, value: Value, element: Element) -> Value {
        let Shape { element: from, dims } = self.shape(value);
        if from == element { value } else { self.op(Op::Bitcast, &[value], element, &dims) }
    }

    fn reshape(&mut self, value: Value, dims: &[u64]) -> Value {
        let Shape { element, dims: from } = self.shape(value);
        if from == dims { value } else { self.op(Op::Reshape, &[value], element, dims) }
    }

    fn transpose(&mut self, value: Value, order: Vec<usize>) -> Value {
        let Shape { element, dims } = self.shape(value);
        if order.is_sorted() {
            return value;
        }
        let to: Vec<u64> = order.iter().map(|dim| dims[*dim]).collect();
        self.op(Op::transpose(order, &dims), &[value], element, &to)
    }

    /// `value` with its dimension `dim` from `start` to `end`.
    fn slice(&mut self, value: Value, dim: usize, (start, end): (u64, u64)) -> Value {
        let Shape { element, mut dims } = self.shape(value);
        if (start, end) == (0, dims[dim]) {
            return value;
        }
        let mut starts = vec![0; dims.len()];
        starts[dim] = start;
        dims[dim] = end - start;
        let stride = vec![1; dims.len()];
        self.op(Op::Slice { start: starts, stride }, &[value], element, &dims)
    }

    fn concatenate(&mut self, values: &[Value], dim: usize) -> Value {
        let Shape { element, mut dims } = self.shape(values[0]);
        dims[dim] = values.iter().map(|value| self.values[*value].dims[dim]).sum();
        self.op(Op::Concatenate { dim }, values, element, &dims)
    }

    /// A scalar as a tensor of the extents `dims`.
    fn spread(&mut self, scalar: Value, dims: &[u64]) -> Value {
        let element = self.shape(scalar).element;
        self.op(Op::Broadcast { dims: Vec::new() }, &[scalar], element, dims)
    }

    fn iota(&mut self, element: Element, dims: &[u64], dim: usize) -> Value {
        self.op(Op::Iota { dim }, &[], element, dims)
    }

    /// Has `result`, a value there is, be what `value` is.
    pub(crate) fn becomes(&mut self, value: Value, result: Value) {
        self.nodes.push(Node { op: Op::Reshape, operands: vec![value], results: vec![result], captures: Vec::new() });
    }
}

// --- bits ---------------------------------------------------------------------------------------

/// The integers without a sign that have the bits of an `element`, if that is one number.
const fn unsigned(element: Element) -> Option<Element> {
    if matches!(element.class(), Class::Pred | Class::Complex) {
        return None;
    }
    match element.width() {
        2 => Some(Element::U2),
        4 => Some(Element::U4),
        8 => Some(Element::U8),
        16 => Some(Element::U16),
        32 => Some(Element::U32),
        64 => Some(Element::U64),
        _ => None,
    }
}

impl Maker<'_> {
    /// Has `result` be the bits of `value`, where several elements along the last dimension of one are one of the other,
    /// the first of them its lowest bits. Whether both are of single numbers.
    pub(crate) fn resized(&mut self, value: Value, result: Value) -> bool {
        let (of, to) = (self.shape(value), self.shape(result));
        let (Some(from), Some(into)) = (unsigned(of.element), unsigned(to.element)) else {
            return false;
        };
        // PJRT holds each sub-byte value in the low bits of a byte. Work on those bytes, masking each lane
        // before packing so that neither sign extension nor unused input bits reach its neighbour.
        let carrier = |ty: Element| if ty.width() < 8 { Element::U8 } else { ty };
        let bits = self.bits(value, carrier(from));
        let small = i64::from(from.width().min(into.width()));
        let count = i64::from(from.width().max(into.width())) / small;
        let lane = |maker: &mut Self, bits| {
            let part = maker.convert(bits, carrier(into));
            if small < 8 { maker.by(Binary::And, part, (1 << small) - 1) } else { part }
        };
        let found = if from.width() > into.width() {
            let own = [&of.dims[..], &[1]].concat();
            let part = |nth: i64| {
                let part = self.by(Binary::ShiftRightLogical, bits, nth * small);
                let part = lane(self, part);
                self.reshape(part, &own)
            };
            let parts: Vec<Value> = (0..count).map(part).collect();
            self.concatenate(&parts, of.dims.len())
        } else {
            let mut all = self.all(carrier(into), &to.dims, 0);
            for nth in 0..count {
                let part = self.slice(bits, to.dims.len(), (nth as u64, nth as u64 + 1));
                let part = self.reshape(part, &to.dims);
                let part = lane(self, part);
                let part = self.by(Binary::ShiftLeft, part, nth * small);
                all = self.binary(Binary::Or, all, part);
            }
            all
        };
        let found = self.bits(found, to.element);
        self.becomes(found, result);
        true
    }
}

impl Maker<'_> {
    /// Has `result` be the floats `value` with no more bits than so many for the `exponent` and the `mantissa`, as XLA has
    /// them (`EmitReducePrecisionIR` in its `elemental_ir_emitter.cc`): what is too large for them is infinite, and what is
    /// too small to be normal is zero. Whether they are floats that have either.
    pub(crate) fn cut(&mut self, value: Value, fields: (u32, u32), result: Value) -> bool {
        let Some(cut) = self.rounded(value, fields) else {
            return false;
        };
        self.becomes(cut, result);
        true
    }

    /// The floats `value` with no more bits than so many for the exponent and the mantissa, as [`Self::cut`] has them.
    fn rounded(&mut self, value: Value, (exponent, mantissa): (u32, u32)) -> Option<Value> {
        let Shape { element, dims } = self.shape(value);
        let (own_exponent, own_mantissa) = element.fields()?;
        if exponent >= own_exponent && mantissa >= own_mantissa {
            // JAX says so of what is kept for the way back, for compilers that calculate with more bits than a type has.
            return Some(value);
        }
        // What is cut rounds to infinities, of a type this crate calculates with.
        let integer = unsigned(element).filter(|_| exponent > 0 && element.has_infinities())?;
        let bits = self.bits(value, integer);
        let sign = self.by(Binary::And, bits, 1i64 << (element.width() - 1));
        let size = self.binary(Binary::Xor, bits, sign);
        let infinite = ((1i64 << own_exponent) - 1) << own_mantissa;
        let mut cut = size;
        if mantissa < own_mantissa {
            // To the nearest, and of two that are as near to the even one.
            let left = own_mantissa - mantissa;
            let last = self.by(Binary::ShiftRightLogical, size, left.into());
            let last = self.by(Binary::And, last, 1);
            cut = self.by(Binary::Add, size, (1 << (left - 1)) - 1);
            cut = self.binary(Binary::Add, cut, last);
            cut = self.by(Binary::And, cut, infinite | ((1 << own_mantissa) - (1 << left)));
        }
        if exponent < own_exponent {
            let (middle, reach) = ((1i64 << (own_exponent - 1)) - 1, (1i64 << (exponent - 1)) - 1);
            let least = self.all(integer, &dims, (middle - reach + 1) << own_mantissa);
            let end = self.all(integer, &dims, (middle + reach + 1) << own_mantissa);
            let (none, infinite) = (self.all(integer, &dims, 0), self.all(integer, &dims, infinite));
            let is_small = self.compare(Compare::Lt, cut, least);
            let is_large = self.compare(Compare::Ge, cut, end);
            cut = self.select(is_small, none, cut);
            cut = self.select(is_large, infinite, cut);
        }
        // What is no number stays as it is, however few bits are left (`transformation_helpers.h` in XLA's mhlo).
        let most = self.all(integer, &dims, infinite);
        let is_none = self.compare(Compare::Gt, size, most);
        cut = self.select(is_none, size, cut);
        let cut = self.binary(Binary::Or, cut, sign);
        Some(self.bits(cut, element))
    }
}

// --- floats of fewer than 16 bits -----------------------------------------------------------------

/// The byte floats that loops calculate from their fields. E2M1 has its own conversions in the loop emitter.
fn is_small_float(element: Element) -> bool {
    element.class() == Class::Float && element.width() == 8 && element.is_number()
}

/// Operand and result types after decoding byte floats on the device.
/// Pricing before partitioning and lowering after it use the same types.
pub(crate) fn device_dot_types(dot: &Dot, [a, b, to]: [Element; 3]) -> [Element; 3] {
    let operand = |ty| if is_small_float(ty) { Element::Bf16 } else { ty };
    let result = if is_small_float(to) && dot.accumulator.is_none() { Element::F32 } else { to };
    [operand(a), operand(b), result]
}

impl Maker<'_> {
    /// Whether `node` converts to or from small floats (`is_small_float`), and is then of their bits, as
    /// `number.rs` has them. They are decoded to floats of 32 bits, which hold every one of them, and encoded from floats
    /// of 32 bits that are what floats of no more bits are, or from floats of 64 bits that are what others are, so
    /// nothing is rounded twice before it is small: integers of more than 53 bits are, once, to a float far larger than
    /// any small one.
    fn small_floats(&mut self, node: &Node) -> bool {
        if let (Op::Dot(dot), [a, b], [result]) = (&node.op, &node.operands[..], &node.results[..]) {
            let types = [*a, *b, *result].map(|v| self.values[v].element);
            let device = device_dot_types(dot, types);
            if types == device { return false; }
            // Byte floats are already rounded. BF16 holds all E4M3
            // and E5M2 values exactly, so ordinary GEMM and vector
            // reductions can consume them without another rounding.
            let operands = [0, 1].map(|i| {
                let v = node.operands[i];
                if device[i] == types[i] { return v; }
                let decoded = self.decoded(v);
                self.convert(decoded, device[i])
            });
            let Shape { element, dims } = self.shape(*result);
            if device[2] != element {
                let wide = self.op(node.op.clone(), &operands, device[2], &dims);
                let value = self.encoded(wide, element);
                self.becomes(value, *result);
            } else {
                self.nodes.push(Node { operands: operands.to_vec(), ..node.clone() });
            }
            return true;
        }
        let (Op::Convert, [value], [result]) = (&node.op, &node.operands[..], &node.results[..]) else {
            return false;
        };
        let (from, into) = (self.values[*value].element, self.values[*result].element);
        if from == into || !is_small_float(from) && !is_small_float(into) {
            return false;
        }
        let wide = if is_small_float(from) { self.decoded(*value) } else { *value };
        let made = if is_small_float(into) {
            let exact = match self.values[wide].element {
                element if element.class() == Class::Float && element.width() <= 32 => Element::F32,
                _ => Element::F64,
            };
            let exact = self.convert(wide, exact);
            self.encoded(exact, into)
        } else {
            self.convert(wide, into)
        };
        self.becomes(made, *result);
        true
    }

    /// The floats of 32 bits that the small floats `value` are.
    fn decoded(&mut self, value: Value) -> Value {
        let Shape { element, dims } = self.shape(value);
        let (exponent, mantissa) = element.fields().expect("a small float has fields");
        let bias = (1i64 << (exponent - 1)) - 1;
        let bits = self.bits(value, unsigned(element).expect("a small float is of whole bits"));
        let bits = self.convert(bits, Element::U32);
        let sign = self.by(Binary::ShiftRightLogical, bits, (exponent + mantissa).into());
        let size = self.by(Binary::And, bits, (1 << (exponent + mantissa)) - 1);
        let power = self.by(Binary::ShiftRightLogical, size, mantissa.into());
        let fraction = self.by(Binary::And, size, (1 << mantissa) - 1);
        // A normal one's significand has a leading bit, and a power of two one more than the least for each step of its
        // exponent past its first.
        let [none, one] = [0, 1].map(|val| self.all(Element::U32, &dims, val));
        let is_normal = self.compare(Compare::Gt, power, none);
        let leading = self.all(Element::U32, &dims, 1 << mantissa);
        let leading = self.select(is_normal, leading, none);
        let significand = self.binary(Binary::Or, fraction, leading);
        let least = self.binary(Binary::Maximum, power, one);
        let scale = self.by(Binary::Add, least, 127 - bias - i64::from(mantissa));
        let scale = self.by(Binary::ShiftLeft, scale, 23);
        let scale = self.bits(scale, Element::F32);
        let found = self.convert(significand, Element::F32);
        let found = self.binary(Binary::Multiply, found, scale);
        let mut found = self.bits(found, Element::U32);
        // The largest exponent is of infinities and no numbers where the type has them, and otherwise only all ones is no
        // number.
        let top = self.all(Element::U32, &dims, (1 << exponent) - 1);
        let is_top = self.compare(Compare::Eq, power, top);
        let not_a_number = self.all(Element::U32, &dims, 0x7fc0_0000);
        if element.has_infinities() {
            let [is_whole, is_part] = [Compare::Eq, Compare::Ne].map(|op| self.compare(op, fraction, none));
            let is_infinite = self.binary(Binary::And, is_top, is_whole);
            let is_none = self.binary(Binary::And, is_top, is_part);
            let infinite = self.all(Element::U32, &dims, 0x7f80_0000);
            found = self.select(is_infinite, infinite, found);
            found = self.select(is_none, not_a_number, found);
        } else {
            let ones = self.all(Element::U32, &dims, (1 << (exponent + mantissa)) - 1);
            let is_none = self.compare(Compare::Eq, size, ones);
            found = self.select(is_none, not_a_number, found);
        }
        let sign = self.by(Binary::ShiftLeft, sign, 31);
        let found = self.binary(Binary::Or, found, sign);
        self.bits(found, Element::F32)
    }

    /// The small floats `into` nearest the floats `value`, of 32 or 64 bits, and the even one of two as near, as
    /// `Layout::encode` in `number.rs` has them: what is too large is infinite, or no number where `into` has no
    /// infinities.
    fn encoded(&mut self, value: Value, into: Element) -> Value {
        let Shape { element, dims } = self.shape(value);
        let ((own_exponent, own_mantissa), (exponent, mantissa)) =
            (element.fields().expect("a float has fields"), into.fields().expect("a small float has fields"));
        let integer = unsigned(element).expect("a float of 32 or 64 bits");
        let bits = self.bits(value, integer);
        let width = i64::from(element.width());
        let sign = self.by(Binary::ShiftRightLogical, bits, width - 1);
        let size = self.by(Binary::And, bits, i64::MAX >> (64 - width));
        let fraction = self.by(Binary::And, size, (1 << own_mantissa) - 1);
        let power = self.by(Binary::ShiftRightLogical, size, own_mantissa.into());
        let [none, one] = [0, 1].map(|val| self.all(integer, &dims, val));
        let is_normal = self.compare(Compare::Gt, power, none);
        let leading = self.all(integer, &dims, 1 << own_mantissa);
        let leading = self.select(is_normal, leading, none);
        let significand = self.binary(Binary::Or, fraction, leading);
        // Its exponent as `into` has it, which may be below its least.
        let [own_bias, bias] = [own_exponent, exponent].map(|exponent| (1i64 << (exponent - 1)) - 1);
        let power = self.convert(power, Element::S32);
        let power = self.by(Binary::Add, power, bias - own_bias);
        // Each step below the least exponent drops one more bit of the significand. Dropping two more than it has
        // leaves nothing, nor anything to round up.
        let [zero, first] = [0, 1].map(|val| self.all(Element::S32, &dims, val));
        let below = self.binary(Binary::Subtract, first, power);
        let below = self.binary(Binary::Maximum, below, zero);
        let drop = self.by(Binary::Add, below, i64::from(own_mantissa - mantissa));
        let most = self.all(Element::S32, &dims, i64::from(own_mantissa) + 2);
        let drop = self.binary(Binary::Minimum, drop, most);
        let drop = self.convert(drop, integer);
        let kept = self.binary(Binary::ShiftRightLogical, significand, drop);
        let past = self.binary(Binary::ShiftLeft, one, drop);
        let mask = self.binary(Binary::Subtract, past, one);
        let rest = self.binary(Binary::And, significand, mask);
        let shift = self.binary(Binary::Subtract, drop, one);
        let half = self.binary(Binary::ShiftLeft, one, shift);
        let odd = self.binary(Binary::And, kept, one);
        let is_odd = self.compare(Compare::Eq, odd, one);
        let is_over = self.compare(Compare::Gt, rest, half);
        let is_half = self.compare(Compare::Eq, rest, half);
        let is_tie = self.binary(Binary::And, is_half, is_odd);
        let is_up = self.binary(Binary::Or, is_over, is_tie);
        let up = self.select(is_up, one, none);
        // The significand's leading bit adds one to the exponent below it, and so does a carry out of it.
        let steps = self.binary(Binary::Maximum, power, first);
        let steps = self.binary(Binary::Subtract, steps, first);
        let steps = self.convert(steps, integer);
        let magnitude = self.by(Binary::ShiftLeft, steps, mantissa.into());
        let magnitude = self.binary(Binary::Add, magnitude, kept);
        let magnitude = self.binary(Binary::Add, magnitude, up);
        let ones = (1i64 << (exponent + mantissa)) - 1;
        let infinity = ones >> mantissa << mantissa;
        let (too_large, not_a_number) =
            if into.has_infinities() { (infinity, infinity | 1 << (mantissa - 1)) } else { (ones, ones) };
        let largest = self.all(integer, &dims, too_large - 1);
        let is_large = self.compare(Compare::Gt, magnitude, largest);
        let too_large = self.all(integer, &dims, too_large);
        let mut found = self.select(is_large, too_large, magnitude);
        let own_infinity = self.all(integer, &dims, ((1i64 << own_exponent) - 1) << own_mantissa);
        let is_none = self.compare(Compare::Gt, size, own_infinity);
        let not_a_number = self.all(integer, &dims, not_a_number);
        found = self.select(is_none, not_a_number, found);
        let sign = self.by(Binary::ShiftLeft, sign, (exponent + mantissa).into());
        let found = self.binary(Binary::Or, found, sign);
        let small = unsigned(into).expect("a small float is of whole bits");
        let found = self.convert(found, small);
        self.bits(found, into)
    }
}

// --- Fourier transforms -----------------------------------------------------------------------------

/// Which discrete Fourier transform, as StableHLO names them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Fourier {
    Fft,
    Ifft,
    Rfft,
    Irfft,
}

/// `e^{∓2πi·turns/whole}`, the sign that of the inverse, with whole turns taken away first so that floats of 64 bits
/// come as near as they do.
fn turn(turns: u128, whole: u128, inverse: bool) -> (f64, f64) {
    let angle = std::f64::consts::TAU * (turns % whole) as f64 / whole as f64 * if inverse { 1.0 } else { -1.0 };
    (angle.cos(), angle.sin())
}

/// The discrete Fourier transform of `x`, whose length is a power of two, in floats of 64 bits.
fn spectrum(x: &[(f64, f64)]) -> Vec<(f64, f64)> {
    let n = x.len();
    if n == 1 {
        return x.to_vec();
    }
    let even = spectrum(&x.iter().step_by(2).copied().collect::<Vec<_>>());
    let odd = spectrum(&x.iter().skip(1).step_by(2).copied().collect::<Vec<_>>());
    let mut found = vec![(0.0, 0.0); n];
    for k in 0..n / 2 {
        let ((cos, sin), (re, im)) = (turn(k as u128, n as u128, false), odd[k]);
        let turned = (re * cos - im * sin, re * sin + im * cos);
        found[k] = (even[k].0 + turned.0, even[k].1 + turned.1);
        found[k + n / 2] = (even[k].0 - turned.0, even[k].1 - turned.1);
    }
    found
}

impl Maker<'_> {
    /// A constant of complex numbers of type `complex` and dimensions `dims`, `entry(at)` at each place in order.
    fn complexes(&mut self, complex: Element, dims: &[u64], entry: impl Fn(u64) -> (f64, f64)) -> Value {
        let count: u64 = dims.iter().product();
        let mut bytes = vec![0; count as usize * complex.bytes()];
        for (at, place) in bytes.chunks_exact_mut(complex.bytes()).enumerate() {
            let (re, im) = entry(at as u64);
            Number::Complex(re, im).write(complex, place);
        }
        self.op(Op::Constant(Literal { bytes, splat: false }), &[], complex, dims)
    }

    /// Of complex `value`, the products along `dim` with the matrix of `to` columns whose entries are `entry(j, k)`.
    fn by_matrix(&mut self, value: Value, dim: usize, to: u64, entry: impl Fn(u64, u64) -> (f64, f64)) -> Value {
        let Shape { element, mut dims } = self.shape(value);
        let (from, rank) = (dims[dim], dims.len());
        let matrix = self.complexes(element, &[from, to], |at| entry(at / to, at % to));
        dims.remove(dim);
        dims.push(to);
        let product = self.op(Op::Dot(Dot { batch: Vec::new(), contract: vec![(dim, 0)], ..Dot::default() }), &[value, matrix], element, &dims);
        let mut order: Vec<usize> = (0..rank - 1).collect();
        order.insert(dim, rank - 1);
        self.transpose(product, order)
    }

    /// Of complex `value`, its discrete Fourier transform along `dim`, or the inverse but for the division by the
    /// length: by the stages of the Cooley–Tukey factorisation of the length, each a transform of a prime length, with
    /// the turns between them. One of a prime length is the product with its matrix, or where that takes more
    /// multiplications, Bluestein's convolution by transforms of a length that is a power of two.
    fn transform(&mut self, value: Value, dim: usize, inverse: bool) -> Value {
        let Shape { element, dims } = self.shape(value);
        let n = dims[dim];
        let Some(p) = (2..).take_while(|p| p * p <= n).find(|p| n % p == 0).or((n > 1).then_some(n)) else {
            return value;
        };
        if p == n {
            let m = (2 * n - 1).next_power_of_two();
            // Three transforms of m, of two multiplications for each element at each of its stages, and two products.
            let convolved = 3 * 2 * m * u64::from(m.trailing_zeros()) + 2 * m + 2 * n;
            return if n * n <= convolved {
                self.by_matrix(value, dim, n, |j, k| turn(u128::from(j * k), u128::from(n), inverse))
            } else {
                self.bluestein(value, dim, inverse)
            };
        }
        let rest = n / p;
        let mut split = dims.clone();
        split.splice(dim..=dim, [p, rest]);
        let split = self.reshape(value, &split);
        let firsts = self.by_matrix(split, dim, p, |j, k| turn(u128::from(j * k), u128::from(p), inverse));
        // What is at (k1, j2) turns by e^{∓2πi·k1·j2/n}.
        let turns = self.complexes(element, &[p, rest], |at| turn(u128::from((at / rest) * (at % rest)), u128::from(n), inverse));
        let inner = self.shape(firsts).dims;
        let turns = self.op(Op::Broadcast { dims: vec![dim, dim + 1] }, &[turns], element, &inner);
        let turned = self.binary(Binary::Multiply, firsts, turns);
        let seconds = self.transform(turned, dim + 1, inverse);
        // What is at (k1, k2) is the transform's k1 + p·k2.
        let mut order: Vec<usize> = (0..inner.len()).collect();
        order.swap(dim, dim + 1);
        let ordered = self.transpose(seconds, order);
        self.reshape(ordered, &dims)
    }

    /// Bluestein's transform along `dim` of length n: with c_j = e^{∓πi·j²/n}, it is c_k Σ_j x_j c_j conj(c_{k−j}), a
    /// convolution, which transforms of a length m ≥ 2n − 1 that is a power of two compute circularly.
    fn bluestein(&mut self, value: Value, dim: usize, inverse: bool) -> Value {
        let Shape { element, dims } = self.shape(value);
        let n = dims[dim];
        let m = (2 * n - 1).next_power_of_two();
        let chirp = |j: u64| turn(u128::from(j) * u128::from(j), 2 * u128::from(n), inverse);
        let along = |maker: &mut Self, of: Value, like: Value| {
            let dims = maker.shape(like).dims;
            maker.op(Op::Broadcast { dims: vec![dim] }, &[of], element, &dims)
        };
        let chirps = self.complexes(element, &[n], chirp);
        let chirps = along(self, chirps, value);
        let first = self.binary(Binary::Multiply, value, chirps);
        let mut rest = dims.clone();
        rest[dim] = m - n;
        let zeros = self.all(element, &rest, 0);
        let first = self.concatenate(&[first, zeros], dim);
        // What it is convolved with is known, and so is its transform.
        let other: Vec<(f64, f64)> = (0..m)
            .map(|j| {
                let at = if j < n { Some(j) } else { (m - j < n).then_some(m - j) };
                at.map_or((0.0, 0.0), |at| (chirp(at).0, -chirp(at).1))
            })
            .collect();
        let other = spectrum(&other);
        let other = self.complexes(element, &[m], |at| other[at as usize]);
        let first = self.transform(first, dim, false);
        let other = along(self, other, first);
        let both = self.binary(Binary::Multiply, first, other);
        let convolved = self.transform(both, dim, true);
        let convolved = self.slice(convolved, dim, (0, n));
        let last = self.complexes(element, &[n], |k| (chirp(k).0 / m as f64, chirp(k).1 / m as f64));
        let last = along(self, last, convolved);
        self.binary(Binary::Multiply, convolved, last)
    }

    /// Has `result` be the transform `kind` of `value` along its last dimensions, of `lengths`. A transform of real
    /// numbers makes only the first half and one of what it would, since the rest is those turned over and conjugated,
    /// and its inverse reads only those, and makes the rest so.
    pub(crate) fn fourier(&mut self, kind: Fourier, lengths: &[u64], value: Value, result: Value) {
        let complex = if kind == Fourier::Irfft { self.shape(value).element } else { self.shape(result).element };
        let inverse = matches!(kind, Fourier::Ifft | Fourier::Irfft);
        let mut found = self.convert(value, complex);
        let rank = self.shape(found).dims.len();
        let (n, last) = (lengths[lengths.len() - 1], rank - 1);
        let half = self.shape(found).dims[last];
        for dim in rank - lengths.len()..last {
            found = self.transform(found, dim, inverse);
        }
        // Each row along the last dimension is then of real numbers, and the rest of it what is had turned over and
        // conjugated.
        if kind == Fourier::Irfft && n > half {
            let tail = self.slice(found, rank - 1, (1, n - half + 1));
            let Shape { dims, .. } = self.shape(tail);
            let tail = self.op(Op::Reverse { dims: vec![rank - 1] }, &[tail], complex, &dims);
            let conjugate = self.conjugate(tail);
            found = self.concatenate(&[found, conjugate], rank - 1);
        }
        found = self.transform(found, last, inverse);
        let dims = self.shape(found).dims;
        if inverse {
            let whole: u64 = lengths.iter().product();
            let share = self.complexes(complex, &[], |_| (1.0 / whole as f64, 0.0));
            let share = self.spread(share, &dims);
            found = self.binary(Binary::Multiply, found, share);
        }
        found = match kind {
            Fourier::Rfft => self.slice(found, rank - 1, (0, n / 2 + 1)),
            Fourier::Irfft => {
                let Shape { element, dims } = self.shape(result);
                self.op(Op::Unary(Unary::Real), &[found], element, &dims)
            }
            _ => found,
        };
        self.becomes(found, result);
    }
}

// --- batch normalisation ----------------------------------------------------------------------------

/// Which of StableHLO's batch normalisations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Norm {
    Inference,
    Training,
    Grad,
}

impl Maker<'_> {
    /// Of `value`, the sums along every dimension but `feature`.
    fn sums(&mut self, value: Value, feature: usize) -> Value {
        let Shape { element, dims } = self.shape(value);
        let over: Vec<usize> = (0..dims.len()).filter(|dim| *dim != feature).collect();
        let zero = self.all(element, &[], 0);
        let adds = self.combiner(element, Binary::Add);
        self.op(Op::Reduce { dims: over, body: adds }, &[value, zero], element, &[dims[feature]])
    }

    /// Of `value`, the means along every dimension but `feature`, of `count` elements each.
    fn means(&mut self, value: Value, feature: usize, count: u64) -> Value {
        let sums = self.sums(value, feature);
        self.by_float(Binary::Divide, sums, count as f64)
    }

    fn by_float(&mut self, op: Binary, a: Value, b: f64) -> Value {
        let Shape { element, dims } = self.shape(a);
        let mut bytes = vec![0; element.bytes()];
        Number::Float(b).write(element, &mut bytes);
        let b = self.op(Op::Constant(Literal { bytes, splat: true }), &[], element, &dims);
        self.binary(op, a, b)
    }

    /// What has one element for each feature, spread along `feature` of `like`.
    fn per_feature(&mut self, value: Value, feature: usize, like: Value) -> Value {
        let Shape { element, dims } = self.shape(like);
        self.op(Op::Broadcast { dims: vec![feature] }, &[value], element, &dims)
    }

    /// Has `results` be the batch normalisation `norm` of `operands`, along dimension `feature` of the first, as the
    /// StableHLO specification defines each.
    pub(crate) fn normalized(&mut self, norm: Norm, operands: &[Value], results: &[Value], epsilon: f64, feature: usize) {
        // Narrower floats are summed and divided in floats of 32 bits, and only what comes out is of their type.
        let element = self.shape(operands[0]).element;
        let within = if element.bytes() < 4 { Element::F32 } else { element };
        let operands: Vec<Value> = operands.iter().map(|value| self.convert(*value, within)).collect();
        let x = operands[0];
        let Shape { dims, .. } = self.shape(x);
        let count: u64 = dims.iter().enumerate().filter(|(dim, _)| *dim != feature).map(|(_, size)| size).product();
        let (mean, variance) = match norm {
            Norm::Training => {
                let mean = self.means(x, feature, count);
                let spread = self.per_feature(mean, feature, x);
                let centered = self.binary(Binary::Subtract, x, spread);
                let squares = self.binary(Binary::Multiply, centered, centered);
                (mean, self.means(squares, feature, count))
            }
            _ => (operands[if norm == Norm::Grad { 2 } else { 3 }], operands[if norm == Norm::Grad { 3 } else { 4 }]),
        };
        let spread = self.per_feature(mean, feature, x);
        let centered = self.binary(Binary::Subtract, x, spread);
        let more = self.by_float(Binary::Add, variance, epsilon);
        let deviation = self.unary(Unary::Sqrt, more);
        let spread = self.per_feature(deviation, feature, x);
        let normal = self.binary(Binary::Divide, centered, spread);
        let scale = self.per_feature(operands[1], feature, x);
        if norm == Norm::Grad {
            let given = operands[4];
            let products = self.binary(Binary::Multiply, given, normal);
            let [offset, scales] = [given, products].map(|value| self.sums(value, feature));
            let means = [offset, scales].map(|sums| self.by_float(Binary::Divide, sums, count as f64));
            let [mean_given, mean_products] = means.map(|mean| self.per_feature(mean, feature, x));
            let less = self.binary(Binary::Subtract, given, mean_given);
            let along = self.binary(Binary::Multiply, normal, mean_products);
            let less = self.binary(Binary::Subtract, less, along);
            let per = self.binary(Binary::Divide, scale, spread);
            let operand = self.binary(Binary::Multiply, per, less);
            return self.all_become(&[operand, scales, offset], results);
        }
        let scaled = self.binary(Binary::Multiply, scale, normal);
        let offset = self.per_feature(operands[2], feature, x);
        let found = self.binary(Binary::Add, scaled, offset);
        self.all_become(&[found, mean, variance], results);
    }

    /// Has each of `results` be what is found for it, in its own type.
    fn all_become(&mut self, found: &[Value], results: &[Value]) {
        for (found, result) in found.iter().zip(results) {
            let element = self.shape(*result).element;
            let found = self.convert(*found, element);
            self.becomes(found, *result);
        }
    }
}

// --- complex numbers on devices ---------------------------------------------------------------------

impl Maker<'_> {
    /// Conjugation is the identity on real tensors.
    pub(crate) fn conjugate(&mut self, value: Value) -> Value {
        let Shape { element, dims } = self.shape(value);
        if element.class() != Class::Complex { return value; }
        let [real, imaginary] = [Unary::Real, Unary::Imag].map(|op| {
            self.op(Op::Unary(op), &[value], element.part(), &dims)
        });
        let imaginary = self.unary(Unary::Negate, imaginary);
        self.op(Op::Binary(Binary::Complex), &[real, imaginary], element, &dims)
    }

    /// The storage of a complex tensor, as adjacent real and imaginary components.
    fn components(&mut self, value: Value) -> Value {
        let Shape { element, mut dims } = self.shape(value);
        dims.push(2);
        self.op(Op::Reshape, &[value], element.part(), &dims)
    }

    fn parts(&mut self, value: Value) -> [Value; 2] {
        if self.values[value].element == Element::C128 {
            let dims = self.shape(value).dims;
            let pair = self.components(value);
            return [0, 1].map(|i| {
                let part = self.slice(pair, dims.len(), (i, i + 1));
                self.reshape(part, &dims)
            });
        }
        let bits = self.bits(value, Element::U64);
        let [low, high] = self.halves(bits);
        [self.bits(low, Element::F32), self.bits(high, Element::F32)]
    }

    /// Keep the single-word representation for C64. C128 is two F64
    /// lanes, which a loop can move without a 128-bit arithmetic type.
    fn of_parts(&mut self, [real, imaginary]: [Value; 2]) -> Value {
        if self.values[real].element == Element::F64 {
            let dims = self.shape(real).dims;
            let column = [&dims[..], &[1]].concat();
            let columns = [real, imaginary].map(|component| self.reshape(component, &column));
            let pair = self.concatenate(&columns, dims.len());
            return self.op(Op::Reshape, &[pair], Element::C128, &dims);
        }
        let halves = [self.bits(real, Element::U32), self.bits(imaginary, Element::U32)];
        let bits = self.whole(halves);
        self.bits(bits, Element::C64)
    }

    fn unary(&mut self, op: Unary, value: Value) -> Value {
        self.like(Op::Unary(op), &[value])
    }

    /// `|x + iy|`, without squares that are more than floats hold: the larger times the root of one and the square of
    /// the smaller over it.
    fn magnitude(&mut self, [x, y]: [Value; 2]) -> Value {
        let [x, y] = [self.unary(Unary::Abs, x), self.unary(Unary::Abs, y)];
        let (most, least) = (self.binary(Binary::Maximum, x, y), self.binary(Binary::Minimum, x, y));
        let ratio = self.binary(Binary::Divide, least, most);
        let square = self.binary(Binary::Multiply, ratio, ratio);
        let more = self.by(Binary::Add, square, 1);
        let root = self.unary(Unary::Sqrt, more);
        let found = self.binary(Binary::Multiply, most, root);
        // Of nothing it is nothing, and not nothing over nothing.
        let dims = self.values[most].dims.clone();
        let zero = self.all(self.values[most].element, &dims, 0);
        let is_zero = self.compare(Compare::Eq, most, zero);
        self.select(is_zero, zero, found)
    }

    /// A reduction body that combines two elements.
    fn combiner(&mut self, element: Element, by: Binary) -> usize {
        let args = [self.value(element, &[]), self.value(element, &[])];
        let mut inside = Maker { values: &mut *self.values, bodies: &mut *self.bodies, nodes: Vec::new() };
        let sum = inside.binary(by, args[0], args[1]);
        let nodes = inside.nodes;
        self.bodies.push(Body { args: args.to_vec(), nodes, results: vec![sum] });
        self.bodies.len() - 1
    }

    /// Compute complex operations in the real type of their components.
    fn complex(&mut self, node: &Node, origins: &mut Origins) -> bool {
        let is_complex = |maker: &Self, value: &Value| maker.values[*value].element.class() == Class::Complex;
        if !node.operands.iter().chain(&node.results).any(|value| is_complex(self, value)) {
            return false;
        }
        // Componentwise sums have the same rank order as their real
        // lanes. The extra minor dimension leaves all mesh axes intact.
        if let Op::Exchange(what) = &node.op {
            use crate::exchange::Kind;
            let componentwise = matches!(what.kind, Kind::AllReduce(Binary::Add)
                | Kind::ReduceScatter { by: Binary::Add, .. } | Kind::AllGather { .. }
                | Kind::AllToAll { .. } | Kind::Permute(_));
            if !componentwise { return false; }
            let mut exchange = node.clone();
            let mut made = Vec::new();
            for (input, output) in exchange.operands.iter_mut().zip(&mut exchange.results) {
                if !is_complex(self, input) { continue; }
                *input = self.components(*input);
                let Shape { element, mut dims } = self.shape(*output);
                dims.push(2);
                let pair = self.value(element.part(), &dims);
                made.push((pair, *output));
                *output = pair;
            }
            self.nodes.push(exchange);
            for (pair, result) in made { self.becomes(pair, result); }
            return true;
        }
        let [result] = node.results[..] else { return false };
        let component = self.values[result].element.part();
        let made = match (&node.op, &node.operands[..]) {
            (Op::Place(space), [value]) if self.values[*value].element == Element::C128 => {
                let pair = self.components(*value);
                self.like(Op::Place(*space), &[pair])
            }
            (Op::Binary(op @ (Binary::Add | Binary::Subtract | Binary::Multiply | Binary::Divide)), [a, b]) => {
                let ([a, c], [b, d]) = (self.parts(*a), self.parts(*b));
                let parts = match op {
                    Binary::Add | Binary::Subtract => [self.binary(*op, a, b), self.binary(*op, c, d)],
                    Binary::Multiply => {
                        let [ab, cd, ad, cb] = [(a, b), (c, d), (a, d), (c, b)].map(|(x, y)| self.binary(Binary::Multiply, x, y));
                        [self.binary(Binary::Subtract, ab, cd), self.binary(Binary::Add, ad, cb)]
                    }
                    _ => {
                        let [bb, dd, ab, cd, cb, ad] =
                            [(b, b), (d, d), (a, b), (c, d), (c, b), (a, d)].map(|(x, y)| self.binary(Binary::Multiply, x, y));
                        let size = self.binary(Binary::Add, bb, dd);
                        let [real, imaginary] = [self.binary(Binary::Add, ab, cd), self.binary(Binary::Subtract, cb, ad)];
                        [self.binary(Binary::Divide, real, size), self.binary(Binary::Divide, imaginary, size)]
                    }
                };
                self.of_parts(parts)
            }
            (Op::Binary(Binary::Complex), [real, imaginary]) => self.of_parts([*real, *imaginary]),
            (Op::Unary(Unary::Negate), [value]) => {
                let parts = self.parts(*value);
                let negated = [self.unary(Unary::Negate, parts[0]), self.unary(Unary::Negate, parts[1])];
                self.of_parts(negated)
            }
            (Op::Unary(Unary::Real), [value]) => self.parts(*value)[0],
            (Op::Unary(Unary::Imag), [value]) => self.parts(*value)[1],
            (Op::Unary(Unary::Abs), [value]) => {
                let parts = self.parts(*value);
                self.magnitude(parts)
            }
            (Op::Unary(Unary::Exp), [value]) => {
                let [x, y] = self.parts(*value);
                let size = self.unary(Unary::Exp, x);
                let [cos, sin] = [self.unary(Unary::Cosine, y), self.unary(Unary::Sine, y)];
                let parts = [self.binary(Binary::Multiply, size, cos), self.binary(Binary::Multiply, size, sin)];
                self.of_parts(parts)
            }
            (Op::Unary(Unary::Log), [value]) => {
                let parts = self.parts(*value);
                let size = self.magnitude(parts);
                let log = self.unary(Unary::Log, size);
                let angle = self.binary(Binary::Atan2, parts[1], parts[0]);
                self.of_parts([log, angle])
            }
            (Op::Convert, [value]) if is_complex(self, value) => {
                let [real, imag] = self.parts(*value);
                let real = self.convert(real, component);
                if is_complex(self, &result) {
                    let imag = self.convert(imag, component);
                    self.of_parts([real, imag])
                } else { real }
            }
            (Op::Convert, [value]) => {
                let real = self.convert(*value, component);
                let dims = self.values[real].dims.clone();
                let zero = self.all(component, &dims, 0);
                self.of_parts([real, zero])
            }
            (Op::Compare(op @ (Compare::Eq | Compare::Ne)), [a, b]) => {
                let ([a, c], [b, d]) = (self.parts(*a), self.parts(*b));
                let [real, imaginary] = [self.compare(*op, a, b), self.compare(*op, c, d)];
                self.binary(if *op == Compare::Eq { Binary::And } else { Binary::Or }, real, imaginary)
            }
            (Op::Dot(dot), [a, b]) => {
                let ([a, c], [b, d]) = (self.parts(*a), self.parts(*b));
                let dims = self.values[result].dims.clone();
                let [ab, cd, ad, cb] = [(a, b), (c, d), (a, d), (c, b)]
                    .map(|(x, y)| self.op(Op::Dot(dot.clone()), &[x, y], component, &dims));
                if let Some(origin) = origins.get(&result).cloned() {
                    for part in [ab, cd, ad, cb] {
                        origins.insert(part, origin.clone());
                    }
                }
                let parts = [self.binary(Binary::Subtract, ab, cd), self.binary(Binary::Add, ad, cb)];
                self.of_parts(parts)
            }
            (op, operands) if self.values[result].element == Element::C128
                && !matches!(op, Op::Reshape) && (op.is_move()
                || matches!(op, Op::Select | Op::Concatenate { .. } | Op::DynamicUpdateSlice | Op::Gather(_) | Op::Pad { .. })) =>
            {
                let dims = self.shape(result).dims;
                let pairs: Vec<_> = operands.iter().map(|&v| {
                    if is_complex(self, &v) { self.parts(v) } else { [v, v] }
                }).collect();
                let parts = [0, 1].map(|part| {
                    let args: Vec<_> = pairs.iter().map(|pair| pair[part]).collect();
                    self.op(op.clone(), &args, component, &dims)
                });
                self.of_parts(parts)
            }
            _ => return false,
        };
        self.becomes(made, result);
        true
    }

    /// Whether `node` sums complex numbers, and is then the sums of their parts. These come before all else
    /// that is of their parts, while what a sum adds with is still one addition of them.
    fn complex_sums(&mut self, node: &Node) -> bool {
        let (Op::Reduce { dims, body }, [value, start], [result]) = (&node.op, &node.operands[..], &node.results[..]) else {
            return false;
        };
        if self.values[*value].element.class() != Class::Complex || !self.is_add(*body) {
            return false;
        }
        let (parts, starts) = (self.parts(*value), self.parts(*start));
        let shape = self.values[*result].dims.clone();
        let component = self.values[*result].element.part();
        let sums = [0, 1].map(|nth| {
            let adds = self.combiner(component, Binary::Add);
            self.op(Op::Reduce { dims: dims.clone(), body: adds }, &[parts[nth], starts[nth]], component, &shape)
        });
        let found = self.of_parts(sums);
        self.becomes(found, *result);
        true
    }

    /// Whether `body` adds the two elements it is given, and does nothing else.
    fn is_add(&self, body: usize) -> bool {
        let Body { args, nodes, results } = &self.bodies[body];
        let [node] = &nodes[..] else { return false };
        matches!(node.op, Op::Binary(Binary::Add))
            && args.len() == 2
            && (node.operands == *args || node.operands == [args[1], args[0]])
            && node.results == *results
    }
}

// --- linear algebra -------------------------------------------------------------------------------

impl Maker<'_> {
    /// A batch or vector of scalars spread over the trailing dimensions.
    fn leading(&mut self, value: Value, dims: &[u64]) -> Value {
        let Shape { element, dims: from } = self.shape(value);
        self.op(Op::Broadcast { dims: (0..from.len()).collect() }, &[value], element, dims)
    }

    /// Reduce the trailing dimensions of a real, nonnegative tensor.
    fn reduce_tail(&mut self, a: Value, batch: usize, by: Binary) -> Value {
        let Shape { element, dims } = self.shape(a);
        let zero = self.all(element, &[], 0);
        let body = self.combiner(element, by);
        self.op(Op::Reduce { dims: (batch..dims.len()).collect(), body }, &[a, zero], element, &dims[..batch])
    }

    /// Divide a complex tensor by real scalars without squaring them.
    fn real_ratio(&mut self, a: Value, divisor: Value) -> Value {
        let Shape { element, dims } = self.shape(a);
        if element.class() != Class::Complex { return self.binary(Binary::Divide, a, divisor); }
        let parts = [Unary::Real, Unary::Imag].map(|part| {
            let lane = self.op(Op::Unary(part), &[a], element.part(), &dims);
            self.binary(Binary::Divide, lane, divisor)
        });
        self.op(Op::Binary(Binary::Complex), &parts, element, &dims)
    }

    /// Each matrix or column in its own units, so squaring entries for
    /// a norm does not overflow. Zero needs no change of units.
    fn scaled_by_max(&mut self, a: Value, batch: usize) -> (Value, Value) {
        let Shape { element, dims } = self.shape(a);
        let real = element.part();
        let magnitude = self.op(Op::Unary(Unary::Abs), &[a], real, &dims);
        let scale = self.reduce_tail(magnitude, batch, Binary::Maximum);
        let zero = self.all(real, &dims[..batch], 0);
        let one = self.all(real, &dims[..batch], 1);
        let empty = self.compare(Compare::Eq, scale, zero);
        let scale = self.select(empty, one, scale);
        let divisor = self.leading(scale, &dims);
        (self.real_ratio(a, divisor), scale)
    }

    /// Keep at least f32 while accumulating norms and applying rotations.
    fn factor_input(&mut self, value: Value) -> Value {
        if self.values[value].element.bytes() < 4 { self.convert(value, Element::F32) } else { value }
    }

    pub(crate) fn index_type(count: u64) -> Element {
        if i32::try_from(count).is_ok() { Element::S32 } else { Element::U64 }
    }

    /// What a loop of `count` turns ends with that starts as `state`: `turn` adds to the body of a turn what it makes of
    /// the count, from 0, and of the state, which it says.
    /// Execute a scalar region with control flow once for each input
    /// coordinate. The body may capture other values, so use the same
    /// loop construction and capture accounting as every counted loop.
    pub(crate) fn map_scalars(
        &mut self, operands: &[Value], result: Value, args: &[Value], body: Vec<Node>, returned: Value,
    ) {
        let shape = self.shape(result);
        let count = shape.count() as u64;
        let inputs: Vec<_> = operands.iter().map(|&v| self.reshape(v, &[count])).collect();
        let seed = self.all(shape.element, &[count], 0);
        let filled = self.counted(count, &[seed], |m, i, acc| {
            for (&input, &argument) in inputs.iter().zip(args) {
                let item = m.op(Op::DynamicSlice, &[input, i], m.values[input].element, &[1]);
                m.becomes(item, argument);
            }
            m.nodes.extend(body);
            let one = m.reshape(returned, &[1]);
            vec![m.like(Op::DynamicUpdateSlice, &[acc[0], one, i])]
        })[0];
        self.becomes(filled, result);
    }

    fn counted(&mut self, count: u64, state: &[Value], turn: impl FnOnce(&mut Maker<'_>, Value, &[Value]) -> Vec<Value>) -> Vec<Value> {
        self.while_counted(count, state, |_, more, _| more, turn)
    }

    /// Bounded iteration with an optional data-dependent stopping test
    /// inside the same device loop as the counter.
    fn while_counted(
        &mut self, count: u64, state: &[Value],
        condition_of: impl FnOnce(&mut Maker<'_>, Value, &[Value]) -> Value,
        turn: impl FnOnce(&mut Maker<'_>, Value, &[Value]) -> Vec<Value>,
    ) -> Vec<Value> {
        if count == 0 { return state.to_vec(); }
        let index = Self::index_type(count);
        let first = self.all(index, &[], 0);
        let inits: Vec<Value> = [first].into_iter().chain(state.iter().copied()).collect();
        let shapes: Vec<Shape> = inits.iter().map(|value| self.shape(*value)).collect();
        let first_body = self.bodies.len();
        let mut condition = Maker { values: &mut *self.values, bodies: &mut *self.bodies, nodes: Vec::new() };
        let args = condition.values_of(&shapes);
        let limit = condition.all(index, &[], count as i64);
        let more = condition.compare(Compare::Lt, args[0], limit);
        let more = condition_of(&mut condition, more, &args[1..]);
        let nodes = condition.nodes;
        self.bodies.push(Body { args, nodes, results: vec![more] });
        let condition = self.bodies.len() - 1;
        let mut inside = Maker { values: &mut *self.values, bodies: &mut *self.bodies, nodes: Vec::new() };
        let args = inside.values_of(&shapes);
        let left = turn(&mut inside, args[0], &args[1..]);
        let next = inside.by(Binary::Add, args[0], 1);
        let nodes = inside.nodes;
        self.bodies.push(Body { args, nodes, results: [next].into_iter().chain(left).collect() });
        let body = self.bodies.len() - 1;
        let ends = self.values_of(&shapes);
        let mut node = Node { op: Op::While { condition, body }, operands: inits, results: ends.clone(), captures: Vec::new() };
        crate::program::populate_captures(self.bodies, std::slice::from_mut(&mut node), first_body..body + 1);
        self.nodes.push(node);
        ends[1..].to_vec()
    }

    pub(crate) fn values_of(&mut self, shapes: &[Shape]) -> Vec<Value> {
        shapes.iter().map(|shape| self.value(shape.element, &shape.dims)).collect()
    }

    /// Row or column `at` of the matrices of `value`, whose last two dimensions they are: along `dim`, which is one of
    /// those, it takes one.
    pub(crate) fn line(&mut self, value: Value, dim: usize, at: Value) -> Value {
        let Shape { element, mut dims } = self.shape(value);
        let zero = self.all(self.values[at].element, &[], 0);
        let starts: Vec<Value> = (0..dims.len()).map(|nth| if nth == dim { at } else { zero }).collect();
        dims[dim] = 1;
        let line = self.op(Op::DynamicSlice, &[[value].as_slice(), &starts].concat(), element, &dims);
        dims.remove(dim);
        self.reshape(line, &dims)
    }

    /// `value` with its row or column `at` (along `dim`, as [`Self::line`] has it) being `line`.
    pub(crate) fn put_line(&mut self, value: Value, dim: usize, at: Value, line: Value) -> Value {
        let mut dims = self.shape(value).dims;
        dims[dim] = 1;
        let line = self.reshape(line, &dims);
        let zero = self.all(self.values[at].element, &[], 0);
        let starts: Vec<Value> = (0..dims.len()).map(|nth| if nth == dim { at } else { zero }).collect();
        self.like(Op::DynamicUpdateSlice, &[[value, line].as_slice(), &starts].concat())
    }

    /// Of matrices `a` and of `b` that has the same leading dimensions, the sums of products of each row of `a` with
    /// `b`'s last dimension, or its next to last where `b` has as many dimensions as `a`.
    fn products(&mut self, a: Value, b: Value) -> Value {
        let (a_dims, b_dims) = (self.shape(a).dims, self.shape(b).dims);
        let batch = a_dims.len() - 2;
        let pairs = (0..batch).map(|dim| (dim, dim)).collect();
        let along = if b_dims.len() == a_dims.len() { b_dims.len() - 2 } else { b_dims.len() - 1 };
        let mut dims = a_dims[..=batch].to_vec();
        dims.extend(b_dims[batch..].iter().enumerate().filter(|(dim, _)| batch + dim != along).map(|(_, size)| *size));
        let element = self.shape(a).element;
        self.op(Op::Dot(Dot { batch: pairs, contract: vec![(batch + 1, along)], ..Dot::default() }), &[a, b], element, &dims)
    }

    /// Has `result` be the factor `L` of each matrix `A` of `a` with `L Lᴴ = A`, which is zero above its diagonal, or
    /// that one turned over where it is to be the `upper` one: column by column, each of what `A` has there less the
    /// products of the rows of the columns before, over the root of its diagonal. Only the triangle of `A` that the
    /// factor is of is read. Where `A` is not positive definite it has numbers that are no numbers.
    pub(crate) fn cholesky(&mut self, a: Value, upper: bool, result: Value) {
        let Shape { element, dims } = self.shape(a);
        let rank = dims.len();
        let mut order: Vec<usize> = (0..rank).collect();
        if upper {
            order.swap(rank - 2, rank - 1);
        }
        // Form the lower-triangle problem from the adjoint for an upper factor.
        let a = self.transpose(a, order.clone());
        let a = if upper { self.conjugate(a) } else { a };
        let n = dims[rank - 1];
        let zeros = self.all(element, &dims, 0);
        let rows = self.iota(Self::index_type(n), &dims[..rank - 1], rank - 2);
        let factor = self.counted(n, &[zeros], |maker, j, state| {
            let low = state[0];
            let row = maker.line(low, rank - 2, j);
            let row = maker.conjugate(row);
            let column = maker.line(a, rank - 1, j);
            let sums = maker.products(low, row);
            let left = maker.binary(Binary::Subtract, column, sums);
            let on = maker.line(left, rank - 2, j);
            let on = maker.convert(on, element.part());
            let root = maker.unary(Unary::Sqrt, on);
            let dims = maker.shape(left).dims;
            let root = maker.leading(root, &dims);
            let column = maker.real_ratio(left, root);
            let from = maker.spread(j, &maker.shape(rows).dims);
            let column = if element.class() == Class::Complex {
                let diagonal = maker.compare(Compare::Eq, rows, from);
                let root = maker.convert(root, element);
                maker.select(diagonal, root, column)
            } else { column };
            let below = maker.compare(Compare::Ge, rows, from);
            let none = maker.all(element, &maker.shape(column).dims, 0);
            let column = maker.select(below, column, none);
            vec![maker.put_line(low, rank - 1, j, column)]
        });
        let factor = self.transpose(factor[0], order);
        let factor = if upper { self.conjugate(factor) } else { factor };
        self.becomes(factor, result);
    }

    /// Has `result` be `x` with `op(a) x = b`, or `x op(a) = b` where not `left`: `op(a)` is `a`, its transpose or adjoint, of
    /// which only the `lower` triangle counts, or the upper one, and the diagonal too, unless it is all ones (`unit`). Row
    /// by row, from the first or the last: each of `b` less what the rows found so far make with it, over the diagonal.
    pub(crate) fn triangular_solve(&mut self, [a, b]: [Value; 2], (left, lower, unit, turned): (bool, bool, bool, bool), result: Value) {
        let Shape { element, dims } = self.shape(b);
        let rank = dims.len();
        let swap = |maker: &mut Self, value: Value| {
            let mut order: Vec<usize> = (0..rank).collect();
            order.swap(rank - 2, rank - 1);
            maker.transpose(value, order)
        };
        // x a' = b where a'ᵀ xᵀ = bᵀ; and a' itself, of which the lower triangle is its transpose's upper one.
        let (b, turned) = if left { (b, turned) } else { (swap(self, b), !turned) };
        let (a, lower) = if turned { (swap(self, a), !lower) } else { (a, lower) };
        let m = self.shape(a).dims[rank - 1];
        let zeros = self.all(element, &self.shape(b).dims, 0);
        let columns = self.iota(Self::index_type(m), &self.shape(a).dims[..rank - 1], rank - 2);
        let found = self.counted(m, &[zeros], |maker, count, state| {
            let x = state[0];
            let i = if lower {
                count
            } else {
                let last = maker.all(maker.values[count].element, &[], (m - 1) as i64);
                maker.binary(Binary::Subtract, last, count)
            };
            let row = maker.line(a, rank - 2, i);
            // Only what lies on the side of the diagonal that counts, so that nothing of the other comes in, not even as
            // what is no number times nothing.
            let at = maker.spread(i, &maker.shape(columns).dims);
            let side = maker.compare(if lower { Compare::Lt } else { Compare::Gt }, columns, at);
            let none = maker.all(element, &maker.shape(row).dims, 0);
            let strict = maker.select(side, row, none);
            let sums = maker.products_row(strict, x);
            let given = maker.line(b, rank - 2, i);
            let mut rest = maker.binary(Binary::Subtract, given, sums);
            if !unit {
                let on = maker.line(row, rank - 2, i);
                let dims = maker.shape(rest).dims;
                let on = maker.leading(on, &dims);
                rest = maker.binary(Binary::Divide, rest, on);
            }
            vec![maker.put_line(x, rank - 2, i, rest)]
        });
        let x = if left { found[0] } else { swap(self, found[0]) };
        self.becomes(x, result);
    }

    /// Of rows `row` of matrices and of matrices `x` with the same leading dimensions, the sums of the products of each row
    /// with the columns of its matrix.
    fn products_row(&mut self, row: Value, x: Value) -> Value {
        let (row_dims, x_dims) = (self.shape(row).dims, self.shape(x).dims);
        let batch = row_dims.len() - 1;
        let pairs = (0..batch).map(|dim| (dim, dim)).collect();
        let mut dims = row_dims[..batch].to_vec();
        dims.push(x_dims[batch + 1]);
        let element = self.shape(row).element;
        self.op(Op::Dot(Dot { batch: pairs, contract: vec![(batch, batch)], ..Dot::default() }), &[row, x], element, &dims)
    }
}

// --- random bits --------------------------------------------------------------------------------

/// How random bits are made of a key and a counter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Algorithm {
    Philox,
    ThreeFry,
}

impl Maker<'_> {
    /// The low and the high half of integers of 64 bits.
    fn halves(&mut self, value: Value) -> [Value; 2] {
        let high = self.by(Binary::ShiftRightLogical, value, 32);
        [self.convert(value, Element::U32), self.convert(high, Element::U32)]
    }

    fn whole(&mut self, [low, high]: [Value; 2]) -> Value {
        let (low, high) = (self.convert(low, Element::U64), self.convert(high, Element::U64));
        let high = self.by(Binary::ShiftLeft, high, 32);
        self.binary(Binary::Or, low, high)
    }

    /// Element `nth` of `state`.
    fn word(&mut self, state: Value, nth: u64) -> Value {
        let word = self.slice(state, 0, (nth, nth + 1));
        self.reshape(word, &[])
    }

    /// Random bits as XLA makes them (`xla/hlo/builder/lib/prng.cc` and `rng_bit_generator_expander.cc`), so that a key
    /// gives the same numbers here. `results` are the state after it and the bits. Whether there are any of these types.
    pub(crate) fn random(&mut self, algorithm: Algorithm, state: Value, results: [Value; 2]) -> bool {
        let Shape { element, dims } = self.shape(results[1]);
        let words = &self.shape(state);
        let counts = match algorithm {
            Algorithm::Philox => matches!(words.dims[..], [2 | 3]),
            Algorithm::ThreeFry => words.dims == [2],
        };
        let bits = match element.bytes() {
            1 => Element::U8,
            2 => Element::U16,
            4 => Element::U32,
            _ => Element::U64,
        };
        if words.element != Element::U64 || !counts || !element.is_number() || element.bytes() > 8 || element == Element::Pred {
            return false;
        }
        let wide = bits == Element::U64;
        let key = self.word(state, 0);
        let (found, rest) = match algorithm {
            Algorithm::Philox => self.philox(state, key, &dims, wide),
            Algorithm::ThreeFry => self.three_fry(state, key, &dims, wide),
        };
        let found = self.convert(found, bits);
        let found = self.bits(found, element);
        self.becomes(found, results[1]);
        let mut after = vec![self.reshape(key, &[1])];
        for word in rest {
            after.push(self.reshape(word, &[1]));
        }
        let after = self.concatenate(&after, 0);
        self.becomes(after, results[0]);
        true
    }

    fn philox(&mut self, state: Value, key: Value, dims: &[u64], wide: bool) -> (Value, Vec<Value>) {
        let long = self.shape(state).dims[0] == 3;
        let (low, high) = (self.word(state, 1), if long { self.word(state, 2) } else { key });
        let count: u64 = dims.iter().product();
        // Four words at a time, each by a counter of its own.
        let steps = if wide { 2 * count } else { count }.div_ceil(4);
        let own = [steps];
        let one = self.by(Binary::Add, high, 1);
        let next = self.by(Binary::Add, low, steps as i64);
        let over = self.compare(Compare::Lt, next, low);
        let next_high = self.select(over, one, high);

        let (first, count_up) = (self.spread(low, &own), self.iota(Element::U64, &own, 0));
        let lows = self.binary(Binary::Add, first, count_up);
        let over = self.compare(Compare::Lt, lows, first);
        let (high, one) = (self.spread(high, &own), self.spread(one, &own));
        let highs = self.select(over, one, high);
        let ([a, b], [c, d]) = (self.halves(lows), self.halves(highs));
        let mut x = [a, b, c, d];
        let mut keys = self.halves(key);
        for round in 0..10 {
            if round > 0 {
                keys = [(keys[0], 0x9E37_79B9), (keys[1], 0xBB67_AE85)].map(|(key, by)| self.by(Binary::Add, key, by));
            }
            let mut product = |value: Value, by: i64| {
                let value = self.convert(value, Element::U64);
                let product = self.by(Binary::Multiply, value, by);
                self.halves(product)
            };
            let (first, second) = (product(x[0], 0xD251_1F53), product(x[2], 0xCD9E_8D57));
            let mut mixed = |high: Value, other: Value, key: Value| {
                let (key, high) = (self.spread(key, &own), self.binary(Binary::Xor, high, other));
                self.binary(Binary::Xor, high, key)
            };
            x = [mixed(second[1], x[1], keys[0]), second[0], mixed(first[1], x[3], keys[1]), first[0]];
        }
        let words = if wide { vec![self.whole([x[0], x[1]]), self.whole([x[2], x[3]])] } else { x.to_vec() };
        let columns: Vec<Value> = words.iter().map(|word| self.reshape(*word, &[steps, 1])).collect();
        let all = self.concatenate(&columns, 1);
        let all = self.reshape(all, &[steps * columns.len() as u64]);
        let all = self.slice(all, 0, (0, count));
        (self.reshape(all, dims), if long { vec![next, next_high] } else { vec![next] })
    }

    fn three_fry(&mut self, state: Value, key: Value, dims: &[u64], wide: bool) -> (Value, Vec<Value>) {
        // Two words at a time: of 64 bits each is one element, and else the two halves of a dimension.
        let split = dims.iter().position(|size| size % 2 == 0).unwrap_or_else(|| {
            let most = dims.iter().max().copied().unwrap_or(1);
            dims.iter().position(|size| *size == most).unwrap_or(0)
        });
        let mut half = if dims.is_empty() { vec![1] } else { dims.to_vec() };
        if !wide {
            half[split] = half[split].div_ceil(2);
        }
        let start = self.word(state, 1);
        let mut counter = self.spread(start, &half);
        let mut stride = 1;
        for dim in (0..half.len()).rev().filter(|dim| dims.len() > *dim) {
            if half[dim] > 1 {
                let own = self.iota(Element::U64, &half, dim);
                let own = self.by(Binary::Multiply, own, stride);
                counter = self.binary(Binary::Add, counter, own);
                stride *= half[dim] as i64;
            }
        }
        let next = self.by(Binary::Add, start, half.iter().product::<u64>() as i64);
        let [a, b] = self.halves(key);
        let c = self.binary(Binary::Xor, a, b);
        let keys = [a, b, self.by(Binary::Xor, c, 0x1BD1_1BDA)].map(|key| self.spread(key, &half));
        let mut x = self.halves(counter);
        x = [0, 1].map(|nth| self.binary(Binary::Add, x[nth], keys[nth]));
        for (four, rotations) in [[13, 15, 26, 6], [17, 29, 16, 24]].into_iter().cycle().take(5).enumerate() {
            for by in rotations {
                let sum = self.binary(Binary::Add, x[0], x[1]);
                let (left, right) = (self.by(Binary::ShiftLeft, x[1], by), self.by(Binary::ShiftRightLogical, x[1], 32 - by));
                let turned = self.binary(Binary::Or, left, right);
                x = [sum, self.binary(Binary::Xor, sum, turned)];
            }
            let round = four as i64 + 1;
            let second = self.binary(Binary::Add, x[1], keys[(four + 2) % 3]);
            x = [self.binary(Binary::Add, x[0], keys[(four + 1) % 3]), self.by(Binary::Add, second, round)];
        }
        if wide {
            let all = self.whole(x);
            return (self.reshape(all, dims), vec![next]);
        }
        if dims.is_empty() {
            return (self.reshape(x[0], &[]), vec![next]);
        }
        let mut apart = half.clone();
        apart.insert(split + 1, 1);
        let columns = x.map(|word| self.reshape(word, &apart));
        let all = self.concatenate(&columns, split + 1);
        half[split] *= 2;
        let all = self.reshape(all, &half);
        (self.slice(all, split, (0, dims[split])), vec![next])
    }
}

// --- windows ------------------------------------------------------------------------------------

/// Windows that move over a tensor, by dimension.
pub(crate) struct Windows {
    pub(crate) size: Vec<u64>,
    pub(crate) stride: Vec<u64>,
    /// How far elements that are next to each other are apart in the tensor, and in a window.
    pub(crate) spread: Vec<u64>,
    pub(crate) apart: Vec<u64>,
    pub(crate) low: Vec<i64>,
    pub(crate) high: Vec<i64>,
}

impl Windows {
    /// The extents of a tensor of `dims` between whose elements others are, and around it.
    fn padded(&self, dims: &[u64]) -> Option<Vec<u64>> {
        let sizes = dims.iter().enumerate().map(|(dim, size)| {
            let spread = if *size == 0 { 0 } else { (*size as i128 - 1) * i128::from(self.spread[dim]) + 1 };
            u64::try_from(spread + i128::from(self.low[dim]) + i128::from(self.high[dim])).ok()
        });
        sizes.collect()
    }

    /// How many windows there are along each dimension of a tensor of `dims`.
    pub(crate) fn count(&self, dims: &[u64]) -> Option<Vec<u64>> {
        let padded = self.padded(dims)?;
        let count = |dim: usize| -> Option<u64> {
            let whole = self.size[dim].checked_sub(1)?.checked_mul(self.apart[dim])?.checked_add(1)?;
            Some(if whole > padded[dim] { 0 } else { (padded[dim] - whole) / self.stride[dim] + 1 })
        };
        (0..dims.len()).map(count).collect()
    }

    /// The dimensions along which there is anything to do.
    fn moving(&self) -> Vec<usize> {
        (0..self.size.len()).filter(|dim| self.size[*dim] != 1 || self.stride[*dim] != 1).collect()
    }
}

impl Maker<'_> {
    /// `value` with `with` around and between its elements.
    fn padded(&mut self, value: Value, with: Value, windows: &Windows) -> Value {
        let Shape { element, dims } = self.shape(value);
        let plain = |dim: usize| windows.low[dim] == 0 && windows.high[dim] == 0 && windows.spread[dim] == 1;
        if (0..dims.len()).all(plain) {
            return value;
        }
        let to = windows.padded(&dims).unwrap_or_default();
        let interior = windows.spread.iter().map(|spread| spread - 1).collect();
        self.op(Op::Pad { low: windows.low.clone(), interior }, &[value, with], element, &to)
    }

    /// The elements of every window of `value`: its dimensions count windows, and then there is one for each of `moving`.
    fn windows(&mut self, value: Value, windows: &Windows, moving: &[usize], counts: &[u64]) -> Value {
        if moving.is_empty() {
            return value;
        }
        let Shape { element, dims } = self.shape(value);
        let sizes = moving.iter().map(|dim| windows.size[*dim]);
        let places: Vec<u64> = moving.iter().map(|dim| counts[*dim]).chain(sizes.clone()).collect();
        let last = [&places[..], &[1]].concat();
        let numbers: Vec<Value> = moving.iter().enumerate().map(|(nth, dim)| {
            let (window, inside) = (self.iota(Element::S64, &places, nth), self.iota(Element::S64, &places, moving.len() + nth));
            let window = self.by(Binary::Multiply, window, windows.stride[*dim] as i64);
            let inside = self.by(Binary::Multiply, inside, windows.apart[*dim] as i64);
            let at = self.binary(Binary::Add, window, inside);
            self.reshape(at, &last)
        }).collect();
        let starts = self.concatenate(&numbers, places.len());
        let from = (0..dims.len()).map(|dim| match moving.iter().position(|moving| *moving == dim) {
            Some(nth) => Along { start: Some(nth), at: None, size: 1 },
            None => Along { start: None, at: Some(dim), size: dims[dim] },
        });
        let own = moving.iter().copied().chain((0..moving.len()).map(|nth| dims.len() + nth)).map(Some).chain([None]);
        let gather = Gather { from: from.collect(), starts: own.collect() };
        let to: Vec<u64> = counts.iter().copied().chain(sizes).collect();
        self.op(Op::Gather(gather), &[value, starts], element, &to)
    }

    /// Runs Hillis-Steele doubling rounds up to span `limit` along `dim`.
    fn scan_doubling_up_to(
        &mut self,
        mut sums: Value,
        (dim, up, limit): (usize, bool, u64),
        by: Binary,
        init: Value,
    ) -> Value {
        let Shape { dims, element } = self.shape(sums);
        let mut done = 1;
        while done < limit {
            let kept = if up { (0, dims[dim] - done) } else { (done, dims[dim]) };
            let part = self.slice(sums, dim, kept);
            let mut low = vec![0; dims.len()];
            low[dim] = if up { done as i64 } else { 0 };
            let others = self.op(Op::Pad { low, interior: vec![0; dims.len()] }, &[part, init], element, &dims);
            sums = self.binary(by, sums, others);
            done *= 2;
        }
        sums
    }

    /// A prefix (or suffix) reduction via `O(log N)` Hillis-Steele doubling.
    fn scan_doubling(&mut self, sums: Value, dim: usize, up: bool, by: Binary, init: Value) -> Value {
        let len = self.shape(sums).dims[dim];
        self.scan_doubling_up_to(sums, (dim, up, len), by, init)
    }

    /// Exclusive prefix (or suffix) reduction: shifts by one element with `init` first, then runs
    /// doubling rounds up to `len - 1` (requiring zero binary ops when `len == 2`).
    fn scan_exclusive_doubling(&mut self, input: Value, dim: usize, up: bool, by: Binary, init: Value) -> Value {
        let Shape { dims, element } = self.shape(input);
        let len = dims[dim];
        if len <= 1 {
            return self.spread(init, &dims);
        }
        let kept = if up { (0, len - 1) } else { (1, len) };
        let part = self.slice(input, dim, kept);
        let mut low = vec![0; dims.len()];
        if up {
            low[dim] = 1;
        }
        let shifted = self.op(Op::Pad { low, interior: vec![0; dims.len()] }, &[part, init], element, &dims);
        self.scan_doubling_up_to(shifted, (dim, up, len - 1), by, init)
    }

    /// Stage 4 `rime.chunked_prefix_scan` attribute tag for 32-bit associative scans supported
    /// across `F32`/`S32`/`U32` and `Add`/`Multiply`/`Maximum`/`Minimum`.
    fn chunked_scan_op_tag(element: Element, by: Binary) -> Option<&'static str> {
        if !matches!(element, Element::F32 | Element::S32 | Element::U32) {
            return None;
        }
        Some(match by {
            Binary::Add => "add",
            Binary::Multiply => "mul",
            Binary::Maximum => "max",
            Binary::Minimum => "min",
            _ => return None,
        })
    }

    /// Emits a Stage 4 `rime.chunked_prefix_scan` composite for a 2-D `[rows, len]` or 3-D
    /// `[rows, len, channels]` 32-bit (`F32`/`S32`/`U32`) `Add`/`Multiply`/`Maximum`/`Minimum`
    /// scan along axis 1, together with a self-contained portable fallback body matching the exact
    /// chunking and reverse-tile contract for Host execution and `partition/composite.rs` `Role::Each`.
    fn chunked_scan_composite(
        &mut self,
        functions: &mut Vec<Function>,
        input: Value,
        (up, exclusive, emit_chunk_totals): (bool, bool, bool),
        by: Binary,
    ) -> Vec<Value> {
        let Shape { dims, element } = self.shape(input);
        let op_tag = Self::chunked_scan_op_tag(element, by).expect("supported chunked scan op");
        debug_assert!(matches!(dims.len(), 2 | 3));
        let len = dims[1];
        let ntiles = len.div_ceil(CHUNK_SCAN_TILE);
        let mut totals_dims = dims.clone();
        totals_dims[1] = ntiles;

        let arg = self.value(element, &dims);
        let mut body_maker = Maker { values: self.values, bodies: self.bodies, nodes: Vec::new() };
        let id_bytes = if (element, by) == (Element::F32, Binary::Add) {
            0.0f32.to_le_bytes().to_vec()
        } else {
            crate::program::nothing(element, by).expect("supported chunked scan identity")
        };
        let id_val = body_maker.op(
            Op::Constant(Literal { bytes: id_bytes, splat: true }),
            &[],
            element,
            &[],
        );
        let body_results = if !emit_chunk_totals {
            let out = if exclusive {
                body_maker.scan_exclusive_doubling(arg, 1, up, by, id_val)
            } else {
                body_maker.scan_doubling(arg, 1, up, by, id_val)
            };
            vec![out]
        } else {
            let logical = if up {
                arg
            } else {
                body_maker.op(Op::Reverse { dims: vec![1] }, &[arg], element, &dims)
            };
            let padded_len = ntiles * CHUNK_SCAN_TILE;
            let mut padded_dims = dims.clone();
            padded_dims[1] = padded_len;
            let padded = if padded_len > len {
                body_maker.op(
                    Op::Pad { low: vec![0; dims.len()], interior: vec![0; dims.len()] },
                    &[logical, id_val],
                    element,
                    &padded_dims,
                )
            } else {
                logical
            };
            let mut tile_dims = vec![dims[0], ntiles, CHUNK_SCAN_TILE];
            if dims.len() == 3 {
                tile_dims.push(dims[2]);
            }
            let tiled = body_maker.reshape(padded, &tile_dims);
            let tile_incl = body_maker.scan_doubling(tiled, 2, true, by, id_val);
            let last_slice = body_maker.slice(tile_incl, 2, (CHUNK_SCAN_TILE - 1, CHUNK_SCAN_TILE));
            let totals = body_maker.reshape(last_slice, &totals_dims);
            let tile_out = if exclusive {
                let shifted = body_maker.slice(tile_incl, 2, (0, CHUNK_SCAN_TILE - 1));
                let mut low = vec![0; tile_dims.len()];
                low[2] = 1;
                body_maker.op(
                    Op::Pad { low, interior: vec![0; tile_dims.len()] },
                    &[shifted, id_val],
                    element,
                    &tile_dims,
                )
            } else {
                tile_incl
            };
            let flat_out = body_maker.reshape(tile_out, &padded_dims);
            let trimmed = if padded_len > len {
                body_maker.slice(flat_out, 1, (0, len))
            } else {
                flat_out
            };
            let out = if up {
                trimmed
            } else {
                body_maker.op(Op::Reverse { dims: vec![1] }, &[trimmed], element, &dims)
            };
            vec![out, totals]
        };
        let body_nodes = body_maker.nodes;
        let body_id = self.bodies.len();
        self.bodies.push(Body { args: vec![arg], nodes: body_nodes, results: body_results });
        let n_res = 1 + usize::from(emit_chunk_totals);
        let func_id = functions.len();
        functions.push(Function {
            name: format!("__rime_chunked_prefix_scan_{func_id}"),
            body: body_id,
            params: vec![Param::default()],
            results: vec![None; n_res],
            spaces: vec![Space::Device; n_res],
        });
        let attrs = vec![
            ("op".to_owned(), Setting::Text(op_tag.to_owned())),
            ("exclusive".to_owned(), Setting::Bool(exclusive)),
            ("reverse".to_owned(), Setting::Bool(!up)),
            ("emit_chunk_totals".to_owned(), Setting::Bool(emit_chunk_totals)),
            ("has_carry_in".to_owned(), Setting::Bool(false)),
            ("threads_per_block".to_owned(), Setting::Integer(i64::from(DEFAULT_SCAN_THREADS))),
        ];
        let mut results = vec![self.value(element, &dims)];
        if emit_chunk_totals {
            results.push(self.value(element, &totals_dims));
        }
        self.nodes.push(Node {
            op: Op::Composite(Composite {
                name: COMPOSITE_CHUNKED_PREFIX_SCAN.to_owned(),
                version: COMPOSITE_VERSION,
                attrs,
                function: func_id,
            }),
            operands: vec![input],
            results: results.clone(),
            captures: Vec::new(),
        });
        results
    }

    /// Hierarchical `O(log_{1024} N)` prefix/suffix scan for 2-D `[rows, len]` or 3-D
    /// `[rows, len, channels]` 32-bit (`F32`/`S32`/`U32`) `Add`/`Multiply`/`Maximum`/`Minimum`
    /// tensors: 1 `rime.chunked_prefix_scan` launch for `len <= 1024`, 2 launches for `len <= 2048`,
    /// and 3 launches for `len <= 1,048,576`.
    fn scan_hierarchical(
        &mut self,
        functions: &mut Vec<Function>,
        input: Value,
        (up, exclusive): (bool, bool),
        by: Binary,
        init: Value,
    ) -> Value {
        let Shape { dims, element } = self.shape(input);
        let len = dims[1];
        // A 2-element exclusive scan is a single shifted pad (0 binary ops, fusible into the
        // broadcast add-carries loop); 3..=7 elements cannot fuse into the 1024x broadcast and
        // take 1..=3 doubling launches, so route them directly to 1 `chunked_prefix_scan` launch.
        let min_len = if exclusive { 3 } else { CHUNK_SCAN_MIN_LEN };
        if len < min_len {
            return if exclusive {
                self.scan_exclusive_doubling(input, 1, up, by, init)
            } else {
                self.scan_doubling(input, 1, up, by, init)
            };
        }
        if len <= CHUNK_SCAN_TILE {
            return self.chunked_scan_composite(functions, input, (up, exclusive, false), by)[0];
        }
        let pair = self.chunked_scan_composite(functions, input, (up, exclusive, true), by);
        let (chunk_out, chunk_totals) = (pair[0], pair[1]);
        let carries = self.scan_hierarchical(functions, chunk_totals, (true, true), by, init);
        let ntiles = len.div_ceil(CHUNK_SCAN_TILE);
        let padded_len = ntiles * CHUNK_SCAN_TILE;
        let (bcast_dims, tile_dims, padded_dims) = if dims.len() == 2 {
            (vec![0, 1], vec![dims[0], ntiles, CHUNK_SCAN_TILE], vec![dims[0], padded_len])
        } else {
            (
                vec![0, 1, 3],
                vec![dims[0], ntiles, CHUNK_SCAN_TILE, dims[2]],
                vec![dims[0], padded_len, dims[2]],
            )
        };
        let bcast = self.op(Op::Broadcast { dims: bcast_dims }, &[carries], element, &tile_dims);
        let flat = self.reshape(bcast, &padded_dims);
        let trimmed = if padded_len > len { self.slice(flat, 1, (0, len)) } else { flat };
        let aligned = if up {
            trimmed
        } else {
            self.op(Op::Reverse { dims: vec![1] }, &[trimmed], element, &dims)
        };
        self.binary(by, chunk_out, aligned)
    }

    /// A prefix (or suffix) reduction along `dim`, using Stage 4 `rime.chunked_prefix_scan` for
    /// 32-bit (`F32`/`S32`/`U32`) `Add`/`Multiply`/`Maximum`/`Minimum` scans of length
    /// `>= CHUNK_SCAN_MIN_LEN` when `functions` is provided and `O(log N)` Hillis-Steele doubling
    /// otherwise.
    fn scan(
        &mut self,
        functions: Option<&mut Vec<Function>>,
        sums: Value,
        dim: usize,
        up: bool,
        by: Binary,
        init: Value,
    ) -> Value {
        let Shape { dims, element } = self.shape(sums);
        let n = dims[dim];
        let prefix = dims[..dim].iter().try_fold(1u64, |a, &d| a.checked_mul(d));
        let suffix = dims[dim + 1..].iter().try_fold(1u64, |a, &d| a.checked_mul(d));
        if let Some(functions) = functions
            && Self::chunked_scan_op_tag(element, by).is_some()
            && (CHUNK_SCAN_MIN_LEN..=u64::from(u32::MAX)).contains(&n)
            && let Some(rows) = prefix.filter(|&r| (1..=u64::from(u32::MAX)).contains(&r))
            && let Some(channels) = suffix.filter(|&c| (1..=u64::from(u32::MAX)).contains(&c))
        {
            let flat_dims = if channels == 1 { vec![rows, n] } else { vec![rows, n, channels] };
            let flat_in = if flat_dims == dims { sums } else { self.reshape(sums, &flat_dims) };
            let flat_out = self.scan_hierarchical(functions, flat_in, (up, false), by, init);
            return if flat_dims == dims { flat_out } else { self.reshape(flat_out, &dims) };
        }
        self.scan_doubling(sums, dim, up, by, init)
    }

    /// Associative 1-input/1-carry `chlo.scan`: routes F32 `Add`/`Multiply` scans (`N >= 8`) via
    /// hierarchical `rime.chunked_prefix_scan`, and uses `O(log N)` Hillis-Steele doubling
    /// otherwise. Pads with `identity` so a non-identity `init` is combined exactly once.
    pub(crate) fn chlo_prefix_scan(
        &mut self,
        (x, init): (Value, Value),
        (dim, is_reverse, by): (usize, bool, Binary),
        (identity, init_is_identity, allow_chunked): (&[u8], bool, bool),
        [out, final_carry]: [Value; 2],
        functions: &mut Vec<Function>,
    ) {
        let Shape { element, dims } = self.shape(x);
        let n = dims[dim];
        let pad_identity = self.op(
            Op::Constant(Literal { bytes: identity.to_vec(), splat: true }),
            &[],
            element,
            &[],
        );
        let mut sums = self.scan(
            allow_chunked.then_some(functions),
            x,
            dim,
            !is_reverse,
            by,
            pad_identity,
        );
        if !init_is_identity {
            let bcast_dims: Vec<usize> = (0..dims.len()).filter(|&d| d != dim).collect();
            let init_bcast = self.op(Op::Broadcast { dims: bcast_dims }, &[init], element, &dims);
            sums = self.binary(by, init_bcast, sums);
        }
        self.becomes(sums, out);
        let last_idx = if is_reverse { 0 } else { n - 1 };
        let carry_slice = self.slice(sums, dim, (last_idx, last_idx + 1));
        let carry_dims = self.shape(final_carry).dims;
        let carry_val = self.reshape(carry_slice, &carry_dims);
        self.becomes(carry_val, final_carry);
    }

    /// What `body` combines the elements of every window of each of `inputs` to, from those of `inits` on. `by` is the
    /// operation that it combines them by where it is one that `inits` changes nothing for.
    pub(crate) fn window(
        &mut self,
        (inputs, inits): (&[Value], &[Value]),
        windows: &Windows,
        (body, by): (usize, Option<Binary>),
        results: &[Value],
        functions: &mut Vec<Function>,
        allow_chunked: bool,
    ) {
        let dims = self.shape(inputs[0]).dims;
        let moving = windows.moving();
        let edges = |dim: usize| (windows.low[dim], windows.high[dim]);
        // Whether each window ends or starts with an element, and has all before it or after it.
        let is_all = |dim: usize| {
            let last = dims[dim] as i64 - 1;
            windows.size[dim] == dims[dim]
                && (windows.stride[dim], windows.apart[dim]) == (1, 1)
                && windows.spread.iter().all(|spread| *spread == 1)
                && (0..dims.len()).all(|other| other == dim || edges(other) == (0, 0))
                && [(last, 0), (0, last)].contains(&edges(dim))
        };
        // Sums of all up to each: Stage 4 hierarchical chunked scan for F32 Add/Mul, else doubling.
        if let ([dim], Some(by), [input], [init]) = (&moving[..], by, inputs, inits)
            && is_all(*dim)
        {
            let sums = self.scan(
                allow_chunked.then_some(functions),
                *input,
                *dim,
                windows.high[*dim] == 0,
                by,
                *init,
            );
            self.becomes(sums, results[0]);
            return;
        }
        let counts = self.shape(results[0]).dims;
        let mut operands: Vec<Value> = inputs.iter().zip(inits).map(|(input, init)| {
            let padded = self.padded(*input, *init, windows);
            self.windows(padded, windows, &moving, &counts)
        }).collect();
        operands.extend(inits);
        let over = (dims.len()..dims.len() + moving.len()).collect();
        self.nodes.push(Node { op: Op::Reduce { dims: over, body }, operands, results: results.to_vec(), captures: Vec::new() });
    }
}

impl Maker<'_> {
    /// Has `result`, a tensor like `x`, be `init` and what is in `source` for each window of `x`, combined by `by` where the
    /// window's element is that comes before all others: of two that follow each other, the first stays if `keeps` is true.
    pub(crate) fn select_and_scatter(
        &mut self,
        [x, source, init]: [Value; 3],
        windows: &Windows,
        (keeps, by): (Compare, Binary),
        result: Value,
    ) {
        let Shape { element, dims } = self.shape(x);
        let (counts, moving) = (self.shape(source).dims, windows.moving());
        let count: u64 = dims.iter().product();
        let places = self.iota(Element::S64, &[count], 0);
        let places = self.reshape(places, &dims);
        // What is around the elements is at no place.
        let [zero, nowhere] = [self.all(element, &[], 0), self.all(Element::S64, &[], -1)];
        let [x, places] = [(x, zero), (places, nowhere)].map(|(of, with)| {
            let padded = self.padded(of, with, windows);
            self.windows(padded, windows, &moving, &counts)
        });
        let args = [element, Element::S64, element, Element::S64].map(|element| self.value(element, &[]));
        let [kept, at, next, next_at] = args;
        let mut inside = Maker { values: &mut *self.values, bodies: &mut *self.bodies, nodes: Vec::new() };
        let none = inside.all(Element::S64, &[], 0);
        let is_any = inside.compare(Compare::Ge, at, none);
        let is_last = inside.compare(Compare::Lt, next_at, none);
        let stays = inside.compare(keeps, kept, next);
        let stays = inside.binary(Binary::Or, stays, is_last);
        let stays = inside.binary(Binary::And, stays, is_any);
        let results = [inside.select(stays, kept, next), inside.select(stays, at, next_at)];
        let nodes = inside.nodes;
        self.bodies.push(Body { args: args.to_vec(), nodes, results: results.to_vec() });
        let found = [self.value(element, &counts), self.value(Element::S64, &counts)];
        let over = (dims.len()..dims.len() + moving.len()).collect();
        let op = Op::Reduce { dims: over, body: self.bodies.len() - 1 };
        self.nodes.push(Node { op, operands: vec![x, places, zero, nowhere], results: found.to_vec(), captures: Vec::new() });
        let given: u64 = counts.iter().product();
        let (starts, updates) = (self.reshape(found[1], &[given, 1]), self.reshape(source, &[given]));
        let into = self.spread(init, &[count]);
        let to = vec![Along { start: Some(0), at: None, size: 1 }];
        let sums = self.like(Op::Scatter(Scatter { unique: false, to, starts: vec![Some(0), None], by: Some(by) }), &[into, starts, updates]);
        self.becomes(sums, result);
    }
}

/// The dimensions of a convolution's tensors: that of batches, that of features, and those that windows move along. Of a
/// kernel they are that of the features that go in, that of those that come out, and those of a window.
pub(crate) struct Places {
    pub(crate) first: usize,
    pub(crate) second: usize,
    pub(crate) spatial: Vec<usize>,
}

pub(crate) struct Convolution {
    pub(crate) input: Places,
    pub(crate) kernel: Places,
    pub(crate) output: Places,
    /// By spatial dimension.
    pub(crate) windows: Windows,
    pub(crate) reversed: Vec<bool>,
    /// In how many groups features go in, each for some that come out, and in how many batches do.
    pub(crate) feature_groups: u64,
    pub(crate) batch_groups: u64,
    /// Whether its products may round floats of 32 bits to TF32 (`Dot::tf32`).
    pub(crate) tf32: bool,
}

impl Maker<'_> {
    /// Every window as a row of a matrix, and the kernel as its columns. Nothing where the shapes do not fit.
    pub(crate) fn convolution(&mut self, own: &Convolution, [x, kernel]: [Value; 2], result: Value) -> Option<()> {
        let count = own.windows.size.len();
        let (of, by, to) = (self.shape(x), self.shape(kernel), self.shape(result));
        let fits = [(&own.input, &of), (&own.kernel, &by), (&own.output, &to)].iter().all(|(places, shape)| {
            let mut all: Vec<usize> = [&[places.first, places.second][..], &places.spatial].concat();
            all.sort_unstable();
            all.into_iter().eq(0..shape.dims.len()) && places.spatial.len() == count && shape.element == to.element
        });
        let groups = own.feature_groups.checked_mul(own.batch_groups)?;
        let is_split = |size: u64| groups > 0 && size.is_multiple_of(groups);
        if !fits || own.feature_groups.min(own.batch_groups) != 1 || !is_split(by.dims[own.kernel.second]) {
            return None;
        }
        // Batches, then places, then features; and for the kernel, places, then features in, then features out.
        let x = self.transpose(x, [&[own.input.first][..], &own.input.spatial, &[own.input.second]].concat());
        let mut kernel = self.transpose(kernel, [&own.kernel.spatial[..], &[own.kernel.first, own.kernel.second]].concat());
        let turned: Vec<usize> = (0..count).filter(|dim| own.reversed[*dim]).collect();
        if !turned.is_empty() {
            kernel = self.like(Op::Reverse { dims: turned }, &[kernel]);
        }
        let (dims, kernel_dims) = (self.shape(x).dims, self.shape(kernel).dims);
        let around = |of: &[u64], other: u64| -> Vec<u64> { [&[other], of, &[other]].concat() };
        let edges = |of: &[i64]| -> Vec<i64> { [&[0], of, &[0]].concat() };
        let windows = Windows {
            size: around(&own.windows.size, 1),
            stride: around(&own.windows.stride, 1),
            spread: around(&own.windows.spread, 1),
            apart: around(&own.windows.apart, 1),
            low: edges(&own.windows.low),
            high: edges(&own.windows.high),
        };
        let counts = windows.count(&dims)?;
        let (batches, features) = (dims[0], dims[count + 1]);
        let (inside, outside) = (kernel_dims[count], kernel_dims[count + 1]);
        let batch = batches / own.batch_groups;
        let want = [&[batch], &counts[1..=count], &[outside]].concat();
        let order = [&[own.output.first][..], &own.output.spatial, &[own.output.second]].concat();
        let has: Vec<u64> = order.iter().map(|dim| to.dims[*dim]).collect();
        if has != want || inside * own.feature_groups != features || !batches.is_multiple_of(own.batch_groups) {
            return None;
        }
        let zero = self.all(of.element, &[], 0);
        let x = self.padded(x, zero, &windows);
        let moving = windows.moving();
        let x = self.windows(x, &windows, &moving, &counts);
        // Batches, places, features, and what is in a window: the groups are of the first or the third.
        let sizes: Vec<u64> = moving.iter().map(|dim| windows.size[*dim]).collect();
        let places = &counts[1..=count];
        let rank = count + 2 + sizes.len();
        let mut shape = [&[batches][..], places, &[features], &sizes].concat();
        shape[count + 1] = inside;
        shape[0] = batch;
        let (x, order) = if own.batch_groups > 1 {
            shape.insert(0, groups);
            (self.reshape(x, &shape), (0..=rank).collect::<Vec<_>>())
        } else {
            shape.insert(count + 1, groups);
            let order = [&[count + 1][..], &(0..=count).collect::<Vec<_>>(), &(count + 2..=rank).collect::<Vec<_>>()].concat();
            (self.reshape(x, &shape), order)
        };
        // Groups, batches, places, a window, and features.
        let mut order = order;
        let feature = order.remove(count + 2);
        order.push(feature);
        let x = self.transpose(x, order);
        let kernel = self.reshape(kernel, &[&sizes[..], &[inside, groups, outside / groups]].concat());
        let over = sizes.len() + 1;
        let contract: Vec<(usize, usize)> = (0..over).map(|nth| (count + 2 + nth, nth)).collect();
        let found = if groups == 1 {
            let x_dims = self.shape(x).dims;
            let x = self.reshape(x, &x_dims[1..]);
            let kernel = self.reshape(kernel, &[&sizes[..], &[inside, outside]].concat());
            let contract = contract.into_iter().map(|(a, b)| (a - 1, b)).collect();
            self.op(Op::Dot(Dot { batch: Vec::new(), contract, tf32: own.tf32, ..Dot::default() }), &[x, kernel], to.element, &want)
        } else {
            let dims = [&[groups, batch][..], places, &[outside / groups]].concat();
            let found = self.op(Op::Dot(Dot { batch: vec![(0, over)], contract, tf32: own.tf32, ..Dot::default() }), &[x, kernel], to.element, &dims);
            // The groups are next to the features that they are of.
            let order = [&(1..count + 2).collect::<Vec<_>>()[..], &[0, count + 2]].concat();
            let found = self.transpose(found, order);
            self.reshape(found, &want)
        };
        let mut back = vec![0; count + 2];
        [&[own.output.first][..], &own.output.spatial, &[own.output.second]].concat().into_iter().enumerate().for_each(
            |(nth, dim)| back[dim] = nth,
        );
        let found = self.transpose(found, back);
        self.becomes(found, result);
        Some(())
    }
}

impl Maker<'_> {
    /// CHLO gives group lengths, whereas the grouped kernels take adjacent
    /// row offsets. Each batch has its own partition. A weight gradient's
    /// group dimension precedes its batches in the CHLO result.
    pub(crate) fn grouped(&mut self, kind: Grouped, node: &Node, tf32: bool) {
        let [a, b, sizes] = node.operands[..] else { unreachable!() };
        let out = node.results[0];
        let Shape { element, dims } = self.shape(out);
        let lengths = self.shape(sizes).dims;
        let axis = lengths.len() - 1;
        let batches: u64 = lengths[..axis].iter().product();
        let groups = lengths[axis];
        let rows = self.values[a].dims[axis];
        if self.values[a].count() == 0 || self.values[b].count() == 0 || groups == 0 {
            let zero = self.all(element, &dims, 0);
            self.becomes(zero, out);
            return;
        }
        let sizes = self.convert(sizes, Element::S32);
        let zero = self.all(Element::S32, &[], 0);
        let ends = self.scan(None, sizes, axis, true, Binary::Add, zero);
        let batch = |maker: &mut Self, value: Value, nth| {
            if axis == 0 {
                return value;
            }
            let rest = maker.values[value].dims[axis..].to_vec();
            let bank = maker.reshape(value, &[&[batches][..], &rest].concat());
            let part = maker.slice(bank, 0, (nth, nth + 1));
            maker.reshape(part, &rest)
        };
        let mut products = Vec::new();
        for nth in 0..batches {
            let [a, b, ends] = [a, b, ends].map(|v| batch(self, v, nth));
            let mut shape = dims[dims.len() - 2..].to_vec();
            if kind == Grouped::Weight {
                shape.insert(0, groups);
            }
            let product = if self.values[a].element == Element::F32 && !tf32 {
                let raw = self.exact_grouped(kind, [a, b, ends], &shape);
                if kind == Grouped::Weight {
                    raw
                } else {
                    let end = self.slice(ends, 0, (groups - 1, groups));
                    let end = self.reshape(end, &[]);
                    let last = self.spread(end, &[rows]);
                    let row = self.iota(Element::S32, &[rows], 0);
                    let valid = self.compare(Compare::Lt, row, last);
                    let valid = self.op(Op::Broadcast { dims: vec![0] }, &[valid], Element::Pred, &shape);
                    let zeros = self.all(element, &shape, 0);
                    self.select(valid, raw, zeros)
                }
            } else {
                // Both `eval::grouped` and every GPU `rime.grouped_gmm` kernel
                // (`emit_gmm_unrouted_tail_fill`) leave unrouted tail rows `[ends[G-1]..rows)`
                // zeroed natively without wasting MMA tiles on padding or needing a trailing `Select`.
                let start = self.reshape(zero, &[1]);
                let offsets = self.concatenate(&[start, ends], 0);
                self.op(Op::Grouped(kind), &[a, b, offsets], element, &shape)
            };
            if batches == 1 {
                self.becomes(product, out);
                return;
            }
            shape.insert(0, 1);
            products.push(self.reshape(product, &shape));
        }
        let stacked = self.concatenate(&products, 0);
        let ordered = if kind == Grouped::Weight {
            self.transpose(stacked, vec![1, 0, 2, 3])
        } else {
            stacked
        };
        self.becomes(ordered, out);
    }

    /// An explicit full-width F32 request excludes TF32 tensor cores. Look
    /// up the expert of each token once. Its row reads only that expert's
    /// matrix, and its outer product contributes to only that gradient.
    fn exact_grouped(&mut self, kind: Grouped, [a, b, ends]: [Value; 3], result: &[u64]) -> Value {
        let (rows, groups) = (self.values[a].dims[0], self.values[ends].dims[0]);
        let token = self.iota(Element::S32, &[rows, groups], 0);
        let last = self.op(Op::Broadcast { dims: vec![1] }, &[ends], Element::S32, &[rows, groups]);
        let passed = self.compare(Compare::Ge, token, last);
        let passed = self.convert(passed, Element::S32);
        let group = self.sums(passed, 0);
        let starts = self.reshape(group, &[rows, 1]);
        let first = Along { start: Some(0), at: None, size: 1 };
        let each = |at, size| Along { start: None, at: Some(at), size };
        let index = vec![Some(0), None];
        if kind == Grouped::Weight {
            let dims = [rows, result[1], result[2]];
            let x = self.op(Op::Broadcast { dims: vec![0, 1] }, &[a], Element::F32, &dims);
            let y = self.op(Op::Broadcast { dims: vec![0, 2] }, &[b], Element::F32, &dims);
            let updates = self.binary(Binary::Multiply, x, y);
            let initial = self.all(Element::F32, result, 0);
            let to = vec![first, each(1, dims[1]), each(2, dims[2])];
            let scatter = Scatter { unique: false, to, starts: index, by: Some(Binary::Add) };
            self.op(Op::Scatter(scatter), &[initial, starts, updates], Element::F32, result)
        } else {
            let shape = &self.values[b].dims;
            let dims = [rows, shape[1], shape[2]];
            let from = vec![first, each(1, dims[1]), each(2, dims[2])];
            let matrices = self.op(Op::Gather(Gather { from, starts: index }), &[b, starts], Element::F32, &dims);
            let over = if kind == Grouped::Forward { 1 } else { 2 };
            let dot = Dot { batch: vec![(0, 0)], contract: vec![(1, over)], ..Dot::default() };
            self.op(Op::Dot(dot), &[a, matrices], Element::F32, result)
        }
    }
}

// --- for devices --------------------------------------------------------------------------------

/// Rewrites `f32` matrix products whose operands are lossless widenings (`Op::Convert`) from the
/// same 16-bit float (`bf16` or `f16`, optionally followed by layout-only `Reshape`/`Transpose`
/// views) directly onto those 16-bit operands with `f32` accumulation. Every `bf16 * bf16` or
/// `f16 * f16` product is exact in `f32`, so tensor-core accumulation is exact per product even
/// under `HIGHEST` precision while avoiding wide weight materialization and scalar fallback loops.
pub(crate) fn narrow_exact_dots(program: &mut Program) {
    #[derive(Clone)]
    enum Move {
        Reshape(Vec<u64>),
        Transpose(Vec<usize>, Vec<u64>),
    }

    fn peel(
        value: Value,
        defs: &HashMap<Value, &Node>,
        program: &Program,
    ) -> Option<(Value, Element, Vec<Move>)> {
        let mut moves = Vec::new();
        let mut cur = value;
        while let Some(node) = defs.get(&cur) {
            if program.is_no_fusion(node) {
                return None;
            }
            match (&node.op, &node.operands[..]) {
                (Op::Convert, &[src])
                    if matches!(program.values[src].element, Element::Bf16 | Element::F16)
                        && program.values[cur].element == Element::F32 =>
                {
                    moves.reverse();
                    return Some((src, program.values[src].element, moves));
                }
                (Op::Reshape, &[src]) => {
                    moves.push(Move::Reshape(program.values[cur].dims.clone()));
                    cur = src;
                }
                (Op::Transpose { dims }, &[src]) => {
                    moves.push(Move::Transpose(dims.clone(), program.values[cur].dims.clone()));
                    cur = src;
                }
                _ => return None,
            }
        }
        None
    }

    for body in 0..program.bodies.len() {
        let has_candidate = program.bodies[body].nodes.iter().any(|node| {
            !program.is_no_fusion(node)
                && matches!(
                    (&node.op, &node.operands[..], &node.results[..]),
                    (Op::Dot(dot), &[a, b], &[out])
                        if program.values[a].element == Element::F32
                            && program.values[b].element == Element::F32
                            && matches!(dot.accumulator, None | Some(Element::F32))
                            && matches!(program.values[out].element, Element::F32 | Element::Bf16 | Element::F16)
                )
        });
        if !has_candidate {
            continue;
        }
        let old = std::mem::take(&mut program.bodies[body].nodes);
        let defs: HashMap<Value, &Node> = old
            .iter()
            .filter_map(|node| match &node.results[..] {
                &[res] => Some((res, node)),
                _ => None,
            })
            .collect();
        let mut rewritten = Vec::with_capacity(old.len());
        for node in &old {
            if !program.is_no_fusion(node)
                && let (Op::Dot(dot), &[a, b], &[out]) = (&node.op, &node.operands[..], &node.results[..])
                && program.values[a].element == Element::F32
                && program.values[b].element == Element::F32
                && matches!(dot.accumulator, None | Some(Element::F32))
                && matches!(program.values[out].element, Element::F32 | Element::Bf16 | Element::F16)
                && let (Some((a_src, a_el, a_moves)), Some((b_src, b_el, b_moves))) =
                    (peel(a, &defs, program), peel(b, &defs, program))
                && a_el == b_el
            {
                let (rank_a, rank_b) = (program.values[a].dims.len(), program.values[b].dims.len());
                let mut replay = |mut v: Value, moves: Vec<Move>| -> Value {
                    for mv in moves {
                        let (op, dims) = match mv {
                            Move::Reshape(dims) => (Op::Reshape, dims),
                            Move::Transpose(perm, dims) => (Op::Transpose { dims: perm }, dims),
                        };
                        let res = program.values.len();
                        program.values.push(Shape { element: a_el, dims });
                        rewritten.push(Node {
                            op,
                            operands: vec![v],
                            results: vec![res],
                            captures: Vec::new(),
                        });
                        v = res;
                    }
                    v
                };
                let mut narrow_dot = Dot { accumulator: Some(Element::F32), ..dot.clone() };
                // Absorb any trailing transpose on `a` or `b` directly into `dot`'s batch/contract
                // axes when the free axes stay in ascending order, avoiding an intermediate transpose
                // kernel (for example `dot(convert(x), transpose(convert(w), [1, 0]))`).
                let absorb_tail = |moves: &mut Vec<Move>, dot: &mut Dot, is_rhs: bool| {
                    while let Some(Move::Transpose(perm, _)) = moves.last() {
                        let Some(remapped) = dot.absorb_transpose(rank_a, rank_b, is_rhs, perm) else {
                            break;
                        };
                        *dot = remapped;
                        moves.pop();
                    }
                };
                let (mut a_moves, mut b_moves) = (a_moves, b_moves);
                absorb_tail(&mut a_moves, &mut narrow_dot, false);
                absorb_tail(&mut b_moves, &mut narrow_dot, true);
                let a_narrow = replay(a_src, a_moves);
                let b_narrow = replay(b_src, b_moves);
                rewritten.push(Node {
                    op: Op::Dot(narrow_dot),
                    operands: vec![a_narrow, b_narrow],
                    results: node.results.clone(),
                    captures: node.captures.clone(),
                });
                continue;
            }
            rewritten.push(node.clone());
        }
        program.bodies[body].nodes = rewritten;
    }
}

/// Harvested from deleted `dew.algebra.xla_dots::_batch_summed` (`261b8db0111^`): folds a sole-use
/// `Op::Reduce(Add, zero)` over leading batch axes of an `Op::Dot` directly into the dot's
/// contracting axes, eliminating both the materialized batched intermediate and the reduction kernel
/// (for example transposed batched weight gradients `sum_b (A_b^T @ B_b)`). Reorders floating sums,
/// so floating dots fold only when `!deterministic`; integer sums fold unconditionally.
pub(crate) fn fold_batch_summed_dots(program: &mut Program, deterministic: bool) {
    let is_add_body = |body_id: usize, bodies: &[Body]| -> bool {
        let body = &bodies[body_id];
        body.args.len() == 2
            && body.results.len() == 1
            && body.nodes.len() == 1
            && matches!(
                (&body.nodes[0].op, &body.nodes[0].operands[..], &body.nodes[0].results[..]),
                (Op::Binary(Binary::Add), &[a, b], &[r])
                    if r == body.results[0]
                        && ((a == body.args[0] && b == body.args[1])
                            || (a == body.args[1] && b == body.args[0]))
            )
    };
    let is_zero_splat = |val: Value, constants: &HashMap<Value, &Literal>, values: &[Shape]| -> bool {
        let Some(lit) = constants.get(&val) else {
            return false;
        };
        if !lit.splat {
            return false;
        }
        let el = values[val].element;
        match Number::read(el, &lit.bytes) {
            Number::Int(0) => true,
            Number::Float(f) => f == 0.0,
            _ => false,
        }
    };

    // Global capture/use count so a Dot result captured by a nested body is never folded away.
    let mut global_uses: HashMap<Value, usize> = HashMap::new();
    for body in &program.bodies {
        for &r in &body.results {
            *global_uses.entry(r).or_default() += 1;
        }
        for node in &body.nodes {
            for &v in node.operands.iter().chain(&node.captures) {
                *global_uses.entry(v).or_default() += 1;
            }
        }
    }

    for body_idx in 0..program.bodies.len() {
        let has_dot = program.bodies[body_idx].nodes.iter().any(|node| {
            !program.is_no_fusion(node)
                && matches!(&node.op, Op::Dot(dot) if !dot.batch.is_empty())
        });
        if !has_dot {
            continue;
        }
        let old = std::mem::take(&mut program.bodies[body_idx].nodes);
        let mut constants: HashMap<Value, &Literal> = HashMap::new();
        let mut sole_reduce_of: HashMap<Value, usize> = HashMap::new();
        for (nth, node) in old.iter().enumerate() {
            if let (Op::Constant(lit), &[res]) = (&node.op, &node.results[..]) {
                constants.insert(res, lit);
            }
            if !program.is_no_fusion(node)
                && let (Op::Reduce { dims, body: red_body }, &[src, init], &[red_out]) =
                    (&node.op, &node.operands[..], &node.results[..])
                && !dims.is_empty()
                && global_uses.get(&src).copied() == Some(1)
                && program.values[src].element == program.values[red_out].element
                && program.values[init].element == program.values[src].element
                && is_add_body(*red_body, &program.bodies)
                && is_zero_splat(init, &constants, &program.values)
            {
                sole_reduce_of.insert(src, nth);
            }
        }
        let mut consumed_reduces: HashSet<usize> = HashSet::new();
        let mut rewritten = Vec::with_capacity(old.len());
        for (nth, node) in old.iter().enumerate() {
            if consumed_reduces.contains(&nth) {
                continue;
            }
            if !program.is_no_fusion(node)
                && let (Op::Dot(dot), &[a, b], &[dot_out]) = (&node.op, &node.operands[..], &node.results[..])
                && !dot.batch.is_empty()
                && let Some(&red_idx) = sole_reduce_of.get(&dot_out)
                && red_idx > nth
            {
                let el = program.values[dot_out].element;
                // Only fold when the dot's result dtype equals its accumulation precision (no
                // intermediate narrowing/overflow rounding boundary between batch slices).
                let allowed_order = match el.class() {
                    Class::Signed | Class::Unsigned => true,
                    Class::Float => {
                        !deterministic
                            && ((el == Element::F32 && matches!(dot.accumulator, None | Some(Element::F32)))
                                || (el == Element::F64 && matches!(dot.accumulator, None | Some(Element::F64))))
                    }
                    _ => false,
                };
                let Op::Reduce { dims, .. } = &old[red_idx].op else {
                    unreachable!();
                };
                if allowed_order && dims.iter().all(|&d| d < dot.batch.len()) {
                    let red_out = old[red_idx].results[0];
                    let mut sorted_dims = dims.clone();
                    sorted_dims.sort_unstable();
                    sorted_dims.dedup();
                    let mut new_batch = Vec::with_capacity(dot.batch.len() - sorted_dims.len());
                    let mut new_contract = dot.contract.clone();
                    for (bi, &pair) in dot.batch.iter().enumerate() {
                        if sorted_dims.binary_search(&bi).is_ok() {
                            new_contract.push(pair);
                        } else {
                            new_batch.push(pair);
                        }
                    }
                    new_contract.sort_by_key(|&(la, _)| la);
                    if !program.origins.contains_key(&red_out)
                        && let Some(origin) = program.origins.get(&dot_out).cloned()
                    {
                        program.origins.insert(red_out, origin);
                    }
                    consumed_reduces.insert(red_idx);
                    rewritten.push(Node {
                        op: Op::Dot(Dot { batch: new_batch, contract: new_contract, ..dot.clone() }),
                        operands: vec![a, b],
                        results: vec![red_out],
                        captures: node.captures.clone(),
                    });
                    continue;
                }
            }
            rewritten.push(node.clone());
        }
        program.bodies[body_idx].nodes = rewritten;
    }
}

/// Has `program`, which is flat, without the operations that kernels on `device` do not compute as they are but as others.
/// A sort that the device has too little memory for stays one. Where runs are to agree to the bit (`deterministic`), the
/// updates of a scatter that go to one place are combined in the order they are given (`orderly`).
/// Prepares tensor-core `Op::Dot` operations before `fusion::recognize`: promotes eligible
/// unbatched K-major `[K, M] × [K, N]` dots (`A^T @ B`) to 1-group
/// `Op::Grouped(Grouped::Weight)` (`rime.grouped_tgmm`) and swaps matrix-first off-order dots
/// whose sole consumer is an exact inverse fusible `Op::Transpose`. Returns `true` when any dot
/// was swapped so the caller can cancel the adjacent transposes via `simplify` before recognition.
pub(crate) fn prepare_dots_for_fusion(
    program: &mut Program,
    device: &DeviceTarget,
    deterministic: bool,
) -> Result<bool, Error> {
    let mut swapped_any = false;
    try_rewrite_if(
        program,
        true,
        |body, _| body.nodes.iter().any(|node| matches!(node.op, Op::Dot(_))),
        sole_transpose_consumers,
        |maker, sole_transpose, origins, node| {
            if let Some(info) = maker.off_order_dot(&node) {
                if maker.try_single_group_tgmm(&info, device, deterministic, origins)? {
                    return Ok(());
                }
                if maker.try_swap_canceling_transpose(&info, sole_transpose, origins) {
                    swapped_any = true;
                    return Ok(());
                }
            }
            maker.nodes.push(node);
            Ok(())
        },
    )?;
    Ok(swapped_any)
}

pub(crate) fn for_kernels(
    program: &mut Program,
    device: &DeviceTarget,
    deterministic: bool,
    protected: &HashSet<Value>,
) -> Result<(), Error> {
    // A device has no complex numbers: what they are of is computed of their parts.
    if program.values.iter().any(|shape| shape.element.class() == Class::Complex) {
        let has_complex_reduce = |body: &Body, values: &[Shape]| {
            body.nodes.iter().any(|node| {
                matches!(
                    (&node.op, &node.operands[..], &node.results[..]),
                    (Op::Reduce { .. }, [value, _], [_]) if values[*value].element.class() == Class::Complex
                )
            })
        };
        try_rewrite_if(program, false, has_complex_reduce, |_, _| (), |maker, (), _, node| {
            if !maker.complex_sums(&node) {
                maker.nodes.push(node);
            }
            Ok(())
        })?;
        let has_complex = |body: &Body, values: &[Shape]| {
            body.nodes.iter().any(|node| {
                node.operands
                    .iter()
                    .chain(&node.results)
                    .any(|&v| values[v].element.class() == Class::Complex)
            })
        };
        try_rewrite_if(program, false, has_complex, |_, _| (), |maker, (), origins, node| {
            if !maker.complex(&node, origins) {
                maker.nodes.push(node);
            }
            Ok(())
        })?;
    }
    // Convert byte floats through their bit fields.
    let has_small_float = |body: &Body, values: &[Shape]| {
        body.nodes.iter().any(|node| match (&node.op, &node.operands[..], &node.results[..]) {
            (Op::Dot(dot), [a, b], [result]) => {
                let types = [*a, *b, *result].map(|v| values[v].element);
                device_dot_types(dot, types) != types
            }
            (Op::Convert, [value], [result]) => {
                let (from, into) = (values[*value].element, values[*result].element);
                from != into && (is_small_float(from) || is_small_float(into))
            }
            _ => false,
        })
    };
    try_rewrite_if(program, false, has_small_float, |_, _| (), |maker, (), _, node| {
        if !maker.small_floats(&node) {
            maker.nodes.push(node);
        }
        Ok(())
    })?;
    // A product that tensor cores compute reads its operands in the order their kernels do.
    try_rewrite_if(
        program,
        true,
        |body, _| body.nodes.iter().any(|node| matches!(node.op, Op::Dot(_))),
        sole_transpose_consumers,
        |maker, sole_transpose, origins, node| {
            let is_protected = node.results.iter().any(|v| protected.contains(v));
            if is_protected || !maker.in_kernel_order(&node, sole_transpose, device, deterministic, origins)? {
                maker.nodes.push(node);
            }
            Ok(())
        },
    )?;
    if deterministic {
        try_rewrite_if(
            program,
            false,
            |body, _| body.nodes.iter().any(|node| matches!(node.op, Op::Scatter(_))),
            |_, _| (),
            |maker, (), _, node| {
                let is_made = match &node.op {
                    Op::Scatter(scatter) => maker.orderly(scatter, &node),
                    _ => false,
                };
                if !is_made {
                    maker.nodes.push(node);
                }
                Ok(())
            },
        )?;
    }
    // What a sort compares by becomes a part of it, and so comes first.
    try_rewrite_if(
        program,
        false,
        |body, _| body.nodes.iter().any(|node| matches!(node.op, Op::Order(_))),
        |_, _| (),
        |maker, (), _, node| {
            match node.op {
                Op::Order(op) => {
                    let keys = [node.operands[0], node.operands[1]].map(|value| maker.key(value));
                    let found = maker.compare(op, keys[0], keys[1]);
                    maker.becomes(found, node.results[0]);
                }
                _ => maker.nodes.push(node),
            }
            Ok(())
        },
    )?;
    try_rewrite_if(
        program,
        false,
        |body, _| body.nodes.iter().any(|node| matches!(node.op, Op::Sort { .. } | Op::Scatter(_))),
        |program, body| {
            let body = &program.bodies[body];
            if body.nodes.iter().any(|node| matches!(node.op, Op::Sort { .. })) {
                read_to(body, &program.values)
            } else {
                Ends::new()
            }
        },
        |maker, read, _, node| {
            let is_made = match &node.op {
                Op::Sort { dim, body } => maker.sort(*dim, *body, &node, read, device)?,
                Op::Scatter(scatter) => maker.scatter(scatter, &node, device).is_some(),
                _ => false,
            };
            if !is_made {
                maker.nodes.push(node);
            }
            Ok(())
        },
    )
}

/// Compact-bucket single-axis whole-slice geometry for a non-unique zero-seeded `Scatter(Add)`.
struct CompactRowGeometry {
    indexed_dim: usize,
    start_slot: usize,
    update_batch_dims: Vec<usize>,
    update_window_dims: Vec<usize>,
    v: u64,
    t: u64,
}

/// Matched single-use zero-seeded `Scatter(Add)` consumed by `Add(x, s)` in the same barrier region.
struct MatchedScatterAdd {
    scatter: Scatter,
    zero_val: Value,
    starts: Value,
    updates: Value,
    x: Value,
    s_on_left: bool,
    geometry: Option<CompactRowGeometry>,
}

/// Whether `op` has no barrier, ordering, collective, or nested-body boundary that blocks moving a
/// pure single-use `Scatter` to its sole `Add` consumer inside the same region.
const fn same_scatter_region_op(op: &Op) -> bool {
    !matches!(
        op,
        Op::Barrier
            | Op::After
            | Op::Exchange(_)
            | Op::Send { .. }
            | Op::Recv { .. }
            | Op::CustomCall(_)
            | Op::While { .. }
            | Op::Case { .. }
            | Op::Call { .. }
            | Op::Composite(_)
            | Op::Manual { .. }
            | Op::Constrain(_)
            | Op::PropagationBarrier { .. }
            | Op::Place(_)
            | Op::Unknown(_)
    )
}

/// Analyzes whether a non-unique `Scatter(Add)` into `into_shape` is a sparse whole-slice scatter
/// along a single indexed axis `indexed_dim` whose compact `O(T*D + V)` representation uses less
/// than half the memory of materializing the full `[V, D...]` zero-seeded scatter buffer.
fn compact_row_geometry(
    scatter: &Scatter,
    into_shape: &Shape,
    starts_shape: &Shape,
    updates_shape: &Shape,
) -> Option<CompactRowGeometry> {
    let mut indexed: Option<(usize, usize)> = None;
    let mut update_window_dims = Vec::new();
    for (dim, (along, &extent)) in scatter.to.iter().zip(&into_shape.dims).enumerate() {
        match (along.start, along.at) {
            (Some(slot), None) if along.size == 1 => {
                if indexed.is_some() {
                    return None;
                }
                indexed = Some((dim, slot));
            }
            (None, at) if along.size == extent => {
                if let Some(u_dim) = at {
                    update_window_dims.push(u_dim);
                }
            }
            _ => return None,
        }
    }
    let (indexed_dim, start_slot) = indexed?;
    let update_batch_dims: Vec<usize> = scatter.starts.iter().flatten().copied().collect();
    // Reject batched or overlapping dims: batch + window dims must partition `0..updates.rank()`.
    if update_batch_dims.len() + update_window_dims.len() != updates_shape.dims.len() {
        return None;
    }
    let mut seen = vec![false; updates_shape.dims.len()];
    for &d in update_batch_dims.iter().chain(&update_window_dims) {
        if d >= seen.len() || std::mem::replace(&mut seen[d], true) {
            return None;
        }
    }
    let v = into_shape.dims[indexed_dim];
    let t: u64 = update_batch_dims.iter().map(|&d| updates_shape.dims[d]).product();
    if v == 0 || t == 0 || v > i64::MAX as u64 {
        return None;
    }
    let idx_el = starts_shape.element;
    if !idx_el.represents(v as i128) && idx_el.width() >= 64 {
        return None;
    }
    if t > 1 {
        let key_el = if t <= i32::MAX as u64 { Element::S32 } else { Element::S64 };
        let window_elems: u64 = update_window_dims.iter().map(|&d| updates_shape.dims[d]).product();
        let compact_bytes = v
            .saturating_mul(key_el.bytes() as u64)
            .saturating_add(t.saturating_mul(window_elems).saturating_mul(into_shape.element.bytes() as u64));
        if compact_bytes.saturating_mul(2) >= into_shape.bytes() as u64 {
            return None;
        }
    }
    Some(CompactRowGeometry { indexed_dim, start_slot, update_batch_dims, update_window_dims, v, t })
}

/// Rewrites single-use zero-seeded `Add(x, Scatter_Add(0, starts, updates))` in each barrier region
/// so sparse scatters (such as tied-embedding gradients) never materialize a full `[V, D]` zero
/// buffer or add pass, while preserving exact IEEE-754 semantics and `deterministic` ordering.
pub(crate) fn compact_zero_scatter_adds(program: &mut Program) {
    if !program
        .bodies
        .iter()
        .any(|body| body.nodes.iter().any(|n| matches!(&n.op, Op::Scatter(s) if s.by == Some(Binary::Add))))
    {
        return;
    }
    let hosted = crate::spaces::pinned(program);
    let mut uses: HashMap<Value, usize> = HashMap::new();
    for body in &program.bodies {
        for &r in &body.results {
            *uses.entry(r).or_insert(0) += 2;
        }
        for node in &body.nodes {
            for &v in &node.captures {
                *uses.entry(v).or_insert(0) += 2;
            }
            for &v in &node.operands {
                *uses.entry(v).or_insert(0) += 1;
            }
        }
    }
    let mut zero_splats: HashSet<Value> = HashSet::new();
    for body in &program.bodies {
        for node in &body.nodes {
            if let (Op::Constant(lit), [dst]) = (&node.op, &node.results[..])
                && lit.splat
                && lit.bytes.iter().all(|&b| b == 0)
            {
                zero_splats.insert(*dst);
            }
        }
    }

    for body in 0..program.bodies.len() {
        let mut scatters: HashMap<Value, (usize, Value, Value, Value, Scatter)> = HashMap::new();
        let mut skip_scatters: HashSet<usize> = HashSet::new();
        let mut replace_adds: HashMap<usize, MatchedScatterAdd> = HashMap::new();
        {
            let nodes = &program.bodies[body].nodes;
            for (idx, node) in nodes.iter().enumerate() {
                if !same_scatter_region_op(&node.op) {
                    scatters.clear();
                    continue;
                }
                if let (Op::Scatter(scatter), [into, starts, updates], [s]) =
                    (&node.op, &node.operands[..], &node.results[..])
                    && scatter.by == Some(Binary::Add)
                    && uses.get(s) == Some(&1)
                    && zero_splats.contains(into)
                    && !hosted.contains(s)
                    && !hosted.contains(into)
                    && !hosted.contains(starts)
                    && !hosted.contains(updates)
                {
                    let el = program.values[*s].element;
                    let supported_el =
                        matches!(el, Element::F16 | Element::Bf16 | Element::F32 | Element::F64) || el.is_integer();
                    if supported_el && program.values[*s].count() > 0 && program.values[*updates].count() > 0 {
                        scatters.insert(*s, (idx, *into, *starts, *updates, scatter.clone()));
                    }
                    continue;
                }
                if let (Op::Binary(Binary::Add), [a, b], [y]) = (&node.op, &node.operands[..], &node.results[..])
                    && !hosted.contains(y)
                {
                    let hit = scatters
                        .get(a)
                        .map(|entry| (entry, *b, true))
                        .or_else(|| scatters.get(b).map(|entry| (entry, *a, false)));
                    if let Some(((s_idx, zero_val, starts, updates, scatter), x, s_on_left)) = hit
                        && !hosted.contains(&x)
                    {
                        let geometry = if scatter.unique {
                            let el = program.values[*y].element;
                            if !el.is_integer()
                                && program.values[*updates].bytes().saturating_mul(2)
                                    >= program.values[*y].bytes()
                            {
                                continue;
                            }
                            None
                        } else {
                            let Some(geom) = compact_row_geometry(
                                scatter,
                                &program.values[*y],
                                &program.values[*starts],
                                &program.values[*updates],
                            ) else {
                                continue;
                            };
                            Some(geom)
                        };
                        skip_scatters.insert(*s_idx);
                        replace_adds.insert(
                            idx,
                            MatchedScatterAdd {
                                scatter: scatter.clone(),
                                zero_val: *zero_val,
                                starts: *starts,
                                updates: *updates,
                                x,
                                s_on_left,
                                geometry,
                            },
                        );
                    }
                }
            }
        }
        if replace_adds.is_empty() {
            continue;
        }
        let nodes = std::mem::take(&mut program.bodies[body].nodes);
        let mut maker = Maker {
            values: &mut program.values,
            bodies: &mut program.bodies,
            nodes: Vec::with_capacity(nodes.len() + replace_adds.len() * 16),
        };
        for (idx, node) in nodes.into_iter().enumerate() {
            if skip_scatters.contains(&idx) {
                continue;
            }
            if let Some(matched) = replace_adds.remove(&idx) {
                maker.emit_compact_scatter_add(matched, node.results[0]);
            } else {
                maker.nodes.push(node);
            }
        }
        let written = maker.nodes;
        program.bodies[body].nodes = written;
    }
}

impl Maker<'_> {
    fn emit_compact_scatter_add(&mut self, matched: MatchedScatterAdd, y: Value) {
        let MatchedScatterAdd { scatter, zero_val, starts, updates, x, s_on_left, geometry } = matched;
        let el = self.shape(y).element;
        let is_int = el.is_integer();
        let add_ordered = |maker: &mut Self, x_val: Value, s_val: Value| {
            if s_on_left { maker.binary(Binary::Add, s_val, x_val) } else { maker.binary(Binary::Add, x_val, s_val) }
        };

        // Already unique (`scatter.unique`) or single row (`t == 1`): no leader/bucket/compact needed.
        if scatter.unique || geometry.as_ref().is_some_and(|g| g.t == 1) {
            if is_int {
                let put = Op::Scatter(Scatter { unique: true, by: Some(Binary::Add), ..scatter });
                let found = self.like(put, &[x, starts, updates]);
                self.becomes(found, y);
            } else {
                let base = add_ordered(self, x, zero_val);
                let upd_dims = self.shape(updates).dims;
                let there = self.op(
                    Op::Gather(Gather { from: scatter.to.clone(), starts: scatter.starts.clone() }),
                    &[x, starts],
                    el,
                    &upd_dims,
                );
                let zero_upd = self.all(el, &upd_dims, 0);
                let upd_z = self.binary(Binary::Add, zero_upd, updates);
                let new_upd = add_ordered(self, there, upd_z);
                let put = Op::Scatter(Scatter { unique: true, by: None, ..scatter });
                let found = self.like(put, &[base, starts, new_upd]);
                self.becomes(found, y);
            }
            return;
        }

        let CompactRowGeometry { indexed_dim, start_slot, update_batch_dims, update_window_dims, v, t } =
            geometry.expect("non-unique match carries compact row geometry");

        // 1. Flatten `starts` to `[T]` (extracting `start_slot` if an index-vector axis exists)
        //    and widen only when the original index dtype cannot represent the OOB sentinel `V`.
        let start_dims = self.shape(starts).dims;
        let vector = scatter.starts.iter().position(Option::is_none);
        let numbers = vector.map_or(1, |dim| start_dims[dim]);
        let start_order: Vec<usize> = (0..start_dims.len()).filter(|dim| Some(*dim) != vector).chain(vector).collect();
        let mut idx_flat = self.transpose(starts, start_order);
        if numbers > 1 {
            idx_flat = self.reshape(idx_flat, &[t, numbers]);
            idx_flat = self.slice(idx_flat, 1, (start_slot as u64, start_slot as u64 + 1));
        }
        idx_flat = self.reshape(idx_flat, &[t]);
        let mut idx_el = self.shape(idx_flat).element;
        if !idx_el.represents(v as i128) {
            idx_flat = self.convert(idx_flat, Element::S64);
            idx_el = Element::S64;
        }

        // 2. Flatten `updates` to `[T, window...]` in matching batch order.
        let upd_dims = self.shape(updates).dims;
        let window_dims: Vec<u64> = update_window_dims.iter().map(|&d| upd_dims[d]).collect();
        let compact_dims = [&[t][..], &window_dims[..]].concat();
        let upd_order = [&update_batch_dims[..], &update_window_dims[..]].concat();
        let upd_flat = self.transpose(updates, upd_order);
        let upd_flat = self.reshape(upd_flat, &compact_dims);

        // 3. `valid[t] = (0 <= idx[t] < V)` (avoiding signed check on unsigned index types).
        let v_const = self.all(idx_el, &[t], v as i64);
        let below = self.compare(Compare::Lt, idx_flat, v_const);
        let valid = if idx_el.is_signed() {
            let zero_i = self.all(idx_el, &[t], 0);
            let above = self.compare(Compare::Ge, idx_flat, zero_i);
            self.binary(Binary::And, above, below)
        } else {
            below
        };

        // 4. `leader[V] = Scatter(Max, zeros[V], idx, iota(T))` elects one unique compact slot per
        //    touched row in O(T + V) without sorting.
        let key_el = if t <= i32::MAX as u64 { Element::S32 } else { Element::S64 };
        let zero_leader = self.all(key_el, &[v], 0);
        let iota_t = self.iota(key_el, &[t], 0);
        let one_axis = vec![Along { start: Some(0), at: None, size: 1 }];
        let leader = self.like(
            Op::Scatter(Scatter { unique: false, to: one_axis.clone(), starts: vec![Some(0)], by: Some(Binary::Maximum) }),
            &[zero_leader, idx_flat, iota_t],
        );

        // 5. Map each valid update `t` to its row's leader slot (`bucket`), masking OOB to `T`,
        //    and keep `idx` only on the unique leader (`uniq_idx`), masking duplicates/OOB to `V`.
        let raw_bucket = self.op(
            Op::Gather(Gather { from: one_axis, starts: vec![Some(0)] }),
            &[leader, idx_flat],
            key_el,
            &[t],
        );
        let oob_t = self.all(key_el, &[t], t as i64);
        let bucket = self.select(valid, raw_bucket, oob_t);
        let is_own = self.compare(Compare::Eq, bucket, iota_t);
        let is_leader = self.binary(Binary::And, valid, is_own);
        let uniq_idx = self.select(is_leader, idx_flat, v_const);

        // 6. Accumulate duplicates into compact `zeros[T, window...]` with the original Scatter_Add
        //    policy (so `deterministic` runs `orderly` on `[T, window...]` automatically).
        let zero_compact = self.all(el, &compact_dims, 0);
        let mut compact_to = vec![Along { start: Some(0), at: None, size: 1 }];
        compact_to.extend(window_dims.iter().enumerate().map(|(k, &sz)| Along { start: None, at: Some(1 + k), size: sz }));
        let compact = self.like(
            Op::Scatter(Scatter { unique: false, to: compact_to, starts: vec![Some(0)], by: Some(Binary::Add) }),
            &[zero_compact, bucket, upd_flat],
        );

        // 7. Combine compact row sums with `x` and scatter uniquely into `base`.
        let into_dims = self.shape(y).dims;
        let mut put_to = Vec::with_capacity(into_dims.len());
        let mut win_k = 0usize;
        for (d, &sz) in into_dims.iter().enumerate() {
            if d == indexed_dim {
                put_to.push(Along { start: Some(0), at: None, size: 1 });
            } else if scatter.to[d].at.is_some() {
                put_to.push(Along { start: None, at: Some(1 + win_k), size: sz });
                win_k += 1;
            } else {
                put_to.push(Along { start: None, at: None, size: 1 });
            }
        }
        if is_int {
            let put = Op::Scatter(Scatter { unique: true, to: put_to, starts: vec![Some(0)], by: Some(Binary::Add) });
            let found = self.like(put, &[x, uniq_idx, compact]);
            self.becomes(found, y);
        } else {
            let base = add_ordered(self, x, zero_val);
            let there = self.op(
                Op::Gather(Gather { from: put_to.clone(), starts: vec![Some(0)] }),
                &[x, idx_flat],
                el,
                &compact_dims,
            );
            let new_upd = add_ordered(self, there, compact);
            let put = Op::Scatter(Scatter { unique: true, to: put_to, starts: vec![Some(0)], by: None });
            let found = self.like(put, &[base, uniq_idx, new_upd]);
            self.becomes(found, y);
        }
    }
}

/// Bytes that memory brings at least for one element.
const SECTOR: u64 = 32;

/// How far along each of its dimensions elements of a value are read.
type Ends = HashMap<Value, Vec<u64>>;

type Origins = BTreeMap<Value, Origin>;

/// Fallible body-by-body rewrite that skips bodies failing `matches` before preparing context or
/// taking/reallocating `body.nodes`.
fn try_rewrite_if<C>(
    program: &mut Program,
    skip_no_fusion: bool,
    matches: impl Fn(&Body, &[Shape]) -> bool,
    mut prepare: impl FnMut(&Program, usize) -> C,
    mut each: impl FnMut(&mut Maker<'_>, &C, &mut Origins, Node) -> Result<(), Error>,
) -> Result<(), Error> {
    for body in 0..program.bodies.len() {
        if !matches(&program.bodies[body], &program.values) {
            continue;
        }
        let ctx = prepare(program, body);
        let nodes = std::mem::take(&mut program.bodies[body].nodes);
        let mut maker = Maker {
            values: &mut program.values,
            bodies: &mut program.bodies,
            nodes: Vec::with_capacity(nodes.len()),
        };
        for node in nodes {
            let is_no_fusion =
                !program.no_fusion.is_empty() && node.results.iter().any(|v| program.no_fusion.contains(v));
            if skip_no_fusion && is_no_fusion {
                maker.nodes.push(node);
                continue;
            }
            let start_values = maker.values.len();
            each(&mut maker, &ctx, &mut program.origins, node)?;
            if is_no_fusion && maker.values.len() > start_values {
                program.no_fusion.extend(start_values..maker.values.len());
            }
        }
        program.bodies[body].nodes = maker.nodes;
    }
    Ok(())
}

/// Values in `body` that do not escape as results or captures and have a single consumer that is
/// a fusible `Op::Transpose`, mapped to that consumer's permutation so swapping a dot's operands
/// can cancel or compose with that transpose.
fn sole_transpose_consumers(program: &Program, body: usize) -> HashMap<Value, Vec<usize>> {
    let body = &program.bodies[body];
    let mut uses: HashMap<Value, usize> = HashMap::new();
    let mut transpose_user: HashMap<Value, Vec<usize>> = HashMap::new();
    for &value in &body.results {
        *uses.entry(value).or_insert(0) += 2;
    }
    for node in &body.nodes {
        for &value in &node.captures {
            *uses.entry(value).or_insert(0) += 2;
        }
        for &value in &node.operands {
            *uses.entry(value).or_insert(0) += 1;
        }
        if let (Op::Transpose { dims }, [operand]) = (&node.op, node.operands.as_slice())
            && !program.is_no_fusion(node)
        {
            transpose_user.insert(*operand, dims.clone());
        }
    }
    transpose_user
        .into_iter()
        .filter(|(value, _)| uses.get(value) == Some(&1))
        .collect()
}

/// Tensor-core-eligible `Op::Dot` whose operand axes are not already in kernel order.
struct OffOrderDot<'a> {
    dot: &'a Dot,
    a: Value,
    b: Value,
    result: Value,
    x: Shape,
    y: Shape,
    out: Shape,
    rows: Vec<usize>,
    columns: Vec<usize>,
    over: Vec<usize>,
    by: Vec<usize>,
    a_km_order: Vec<usize>,
    a_k_major: bool,
    b_kn_order: Vec<usize>,
    b_k_major: bool,
}

impl Maker<'_> {
    /// Parses a tensor-core-eligible off-order `Op::Dot` once so both single-group TGMM promotion
    /// and kernel-order transposition/swapping share the same eligibility and layout analysis.
    fn off_order_dot<'a>(&self, node: &'a Node) -> Option<OffOrderDot<'a>> {
        let (Op::Dot(dot), [a, b], [result]) = (&node.op, &node.operands[..], &node.results[..]) else {
            return None;
        };
        let (x, y, out) = (self.shape(*a), self.shape(*b), self.shape(*result));
        if !on_tensor_cores(dot, &x, &y, &out)
            || kernel_order(dot, x.dims.len(), y.dims.len()).is_some()
            || symmetric_dot_layout(dot, *a, *b, x.dims.len()).is_some()
        {
            return None;
        }
        let (rows, columns) = dot.free(x.dims.len(), y.dims.len());
        let (a_batch, b_batch): (Vec<usize>, Vec<usize>) = dot.batch.iter().copied().unzip();
        let (over, by): (Vec<usize>, Vec<usize>) = dot.contract.iter().copied().unzip();
        let a_km_order = [&a_batch[..], &over, &rows].concat();
        let a_k_major =
            !dot.batch.is_empty() && !matches!(Op::transpose(a_km_order.clone(), &x.dims), Op::Transpose { .. });
        let b_kn_order = [&b_batch[..], &by, &columns].concat();
        let b_k_major = !matches!(Op::transpose(b_kn_order.clone(), &y.dims), Op::Transpose { .. });
        Some(OffOrderDot {
            dot,
            a: *a,
            b: *b,
            result: *result,
            x,
            y,
            out,
            rows,
            columns,
            over,
            by,
            a_km_order,
            a_k_major,
            b_kn_order,
            b_k_major,
        })
    }

    /// Promotes an unbatched K-major `OffOrderDot` (`[K, M] × [K, N]`) to a 1-group
    /// `Grouped::Weight` (`rime.grouped_tgmm`) when admitted on `device`.
    fn try_single_group_tgmm(
        &mut self,
        info: &OffOrderDot<'_>,
        device: &DeviceTarget,
        deterministic: bool,
        origins: &mut Origins,
    ) -> Result<bool, Error> {
        if !crate::kernel::unbatched_k_major_dot(info.dot, &info.x, &info.y) {
            return Ok(false);
        }
        let extent = |shape: &Shape, dims: &[usize]| -> u64 { dims.iter().map(|&d| shape.dims[d]).product() };
        let (k, m, n) = (extent(&info.x, &info.over), extent(&info.x, &info.rows), extent(&info.y, &info.columns));
        if !admits_single_group_tgmm(device, deterministic, [k, m, n], [info.x.element, info.out.element])? {
            return Ok(false);
        }
        let mut offsets_bytes = Vec::with_capacity(8);
        offsets_bytes.extend_from_slice(&0i32.to_le_bytes());
        offsets_bytes.extend_from_slice(&(k as i32).to_le_bytes());
        let offsets = self.op(
            Op::Constant(Literal { bytes: offsets_bytes, splat: false }),
            &[],
            Element::S32,
            &[2],
        );
        let a_2d = self.reshape(info.a, &[k, m]);
        let b_2d = self.reshape(info.b, &[k, n]);
        let grouped = self.op(Op::Grouped(Grouped::Weight), &[a_2d, b_2d, offsets], info.out.element, &[1, m, n]);
        if let Some(origin) = origins.get(&info.result).cloned() {
            origins.insert(grouped, origin);
        }
        self.nodes.push(Node {
            op: Op::Reshape,
            operands: vec![grouped],
            results: vec![info.result],
            captures: Vec::new(),
        });
        Ok(true)
    }

    /// Returns `(swapped_dot, swapped_dims, output_perm)` when exchanging `(a, b) -> (b, a)` puts
    /// `info` directly into native kernel order (`kernel_order(...) == Some(...)`), where
    /// `output_perm` maps `swapped_dims` back to `info.out.dims`.
    fn swapped_dot_plan(info: &OffOrderDot<'_>) -> Option<(Dot, Vec<u64>, Vec<usize>)> {
        let swapped = Dot {
            batch: info.dot.batch.iter().map(|&(i, j)| (j, i)).collect(),
            contract: info.dot.contract.iter().map(|&(i, j)| (j, i)).collect(),
            tf32: info.dot.tf32,
            accumulator: info.dot.accumulator,
        };
        kernel_order(&swapped, info.y.dims.len(), info.x.dims.len())?;
        let nb = info.dot.batch.len();
        let (nr, nc) = (info.rows.len(), info.columns.len());
        let mut swapped_dims = Vec::with_capacity(nb + nc + nr);
        swapped_dims.extend(info.dot.batch.iter().map(|&(i, _)| info.x.dims[i]));
        swapped_dims.extend(info.columns.iter().map(|&j| info.y.dims[j]));
        swapped_dims.extend(info.rows.iter().map(|&i| info.x.dims[i]));
        let mut perm = Vec::with_capacity(nb + nr + nc);
        perm.extend(0..nb);
        perm.extend(nb + nc..nb + nc + nr);
        perm.extend(nb..nb + nc);
        Some((swapped, swapped_dims, perm))
    }

    fn emit_swapped_dot(
        &mut self,
        info: &OffOrderDot<'_>,
        swapped: Dot,
        swapped_dims: Vec<u64>,
        perm: Vec<usize>,
        origins: &mut Origins,
    ) {
        let swapped_out = self.op(Op::Dot(swapped), &[info.b, info.a], info.out.element, &swapped_dims);
        if let Some(origin) = origins.get(&info.result).cloned() {
            origins.insert(swapped_out, origin);
        }
        self.nodes.push(Node {
            op: Op::transpose(perm, &swapped_dims),
            operands: vec![swapped_out],
            results: vec![info.result],
            captures: Vec::new(),
        });
    }

    /// Swaps an off-order matrix-first `Op::Dot` before `fusion::recognize` when its sole consumer
    /// is an exact inverse fusible `Op::Transpose`, so `simplify` cancels both transposes and
    /// exposes the kernel-order dot to prologue and epilogue fusion.
    fn try_swap_canceling_transpose(
        &mut self,
        info: &OffOrderDot<'_>,
        sole_transpose: &HashMap<Value, Vec<usize>>,
        origins: &mut Origins,
    ) -> bool {
        let Some(consumer_perm) = sole_transpose.get(&info.result) else {
            return false;
        };
        let Some((swapped, swapped_dims, perm)) = Self::swapped_dot_plan(info) else {
            return false;
        };
        if !matches!(Op::transpose(perm.clone(), &swapped_dims), Op::Transpose { .. })
            || consumer_perm.len() != perm.len()
            || !consumer_perm.iter().enumerate().all(|(i, &d)| perm.get(d).copied() == Some(i))
        {
            return false;
        }
        self.emit_swapped_dot(info, swapped, swapped_dims, perm, origins);
        true
    }

    /// Whether `node` is a product that tensor cores compute (`kernel::on_tensor_cores`) of operands whose dimensions are
    /// not in the order their kernels read them (`kernel::kernel_order`); then it is lowered to 1-group `Grouped::Weight`
    /// (`rime.grouped_tgmm`) when both operands are K-major (`[K, M] × [K, N]`), swapped when that avoids transposes, or
    /// transposed into kernel order while preserving a K-major second operand (`b_kn`) whenever unbatched.
    fn in_kernel_order(
        &mut self,
        node: &Node,
        sole_transpose: &HashMap<Value, Vec<usize>>,
        device: &DeviceTarget,
        deterministic: bool,
        origins: &mut Origins,
    ) -> Result<bool, Error> {
        let Some(info) = self.off_order_dot(node) else {
            return Ok(false);
        };
        if self.try_single_group_tgmm(&info, device, deterministic, origins)? {
            return Ok(true);
        }
        let (a_batch, b_batch): (Vec<usize>, Vec<usize>) = info.dot.batch.iter().copied().unzip();
        let a_order = [&a_batch[..], &info.rows, &info.over].concat();
        let b_order = [&b_batch[..], &info.columns, &info.by].concat();
        let operand_tx_bytes = (if !info.a_k_major
            && matches!(Op::transpose(a_order.clone(), &info.x.dims), Op::Transpose { .. })
        {
            info.x.bytes()
        } else {
            0
        }) + (if !info.b_k_major
            && matches!(Op::transpose(b_order.clone(), &info.y.dims), Op::Transpose { .. })
        {
            info.y.bytes()
        } else {
            0
        });
        // Exchanging `(a, b) -> (b, a)` computes the transposed product without transposing a
        // matrix-first weight operand (for example `einsum("dv,bd->bv", w, x)`). Take the swap only
        // when a sole consumer transpose cancels/absorbs the output transpose or when transposing
        // the output moves no more bytes than transposing the operands.
        if let Some((swapped, swapped_dims, perm)) = Self::swapped_dot_plan(&info) {
            let out_tx_bytes = if matches!(Op::transpose(perm.clone(), &swapped_dims), Op::Transpose { .. }) {
                info.out.bytes()
            } else {
                0
            };
            if sole_transpose.contains_key(&info.result) || out_tx_bytes <= operand_tx_bytes {
                self.emit_swapped_dot(&info, swapped, swapped_dims, perm, origins);
                return Ok(true);
            }
        }
        let OffOrderDot { dot, a, b, rows, columns, over, a_km_order, a_k_major, b_kn_order, b_k_major, .. } = info;
        let count = dot.batch.len();
        let (a, a_c0) = if a_k_major {
            (self.transpose(a, a_km_order), count)
        } else {
            (self.transpose(a, a_order), count + rows.len())
        };
        let (b, b_c0) = if b_k_major {
            (self.transpose(b, b_kn_order), count)
        } else {
            (self.transpose(b, b_order), count + columns.len())
        };
        let contract = (0..over.len()).map(|nth| (a_c0 + nth, b_c0 + nth)).collect();
        let dot = Dot { batch: (0..count).map(|nth| (nth, nth)).collect(), contract, tf32: dot.tf32, accumulator: dot.accumulator };
        self.nodes.push(Node { op: Op::Dot(dot), operands: vec![a, b], ..node.clone() });
        Ok(true)
    }
}

/// The ends of what `body` reads: slices may leave out the last elements.
fn read_to(body: &Body, values: &[Shape]) -> Ends {
    let mut read = Ends::new();
    let mut note = |value: Value, ends: Vec<u64>| {
        let all = read.entry(value).or_insert_with(|| vec![0; ends.len()]);
        all.iter_mut().zip(ends).for_each(|(all, end)| *all = end.max(*all));
    };
    for node in &body.nodes {
        if let (Op::Slice { start, stride }, [of]) = (&node.op, &node.operands[..]) {
            let ends = values[node.results[0]].dims.iter().zip(start).zip(stride);
            note(*of, ends.map(|((size, start), by)| if *size == 0 { 0 } else { start + (size - 1) * by + 1 }).collect());
            continue;
        }
        node.operands.iter().chain(&node.captures).for_each(|value| note(*value, values[*value].dims.clone()));
    }
    body.results.iter().for_each(|value| note(*value, values[*value].dims.clone()));
    read
}

/// The integers as large as a float, the number of their last bit, and the largest of them.
const fn integers(float: Element) -> (Element, i64, i64) {
    match float.bytes() {
        1 => (Element::S8, 7, i8::MAX as i64),
        2 => (Element::S16, 15, i16::MAX as i64),
        4 => (Element::S32, 31, i32::MAX as i64),
        _ => (Element::S64, 63, i64::MAX),
    }
}

impl Maker<'_> {
    /// Integers that are in order as floats are where every one has its place: below all others those that are no number
    /// and below zero, then all from the least up, zero below zero before the other, and at last what is no number.
    fn key(&mut self, value: Value) -> Value {
        let element = self.shape(value).element;
        if element == Element::F8E8M0FNU {
            // It is an exponent, and never below zero.
            return self.bits(value, Element::U8);
        }
        let (integer, last, most) = integers(element);
        let bits = self.bits(value, integer);
        // The sign comes first, where a byte has more bits than the float.
        let unused = last + 1 - i64::from(element.width());
        let bits = if unused > 0 { self.by(Binary::ShiftLeft, bits, unused) } else { bits };
        self.flipped(bits, last, most)
    }

    /// Integers that are below zero with all bits but the first turned. Done twice, it changes nothing.
    fn flipped(&mut self, bits: Value, last: i64, most: i64) -> Value {
        let sign = self.by(Binary::ShiftRightArithmetic, bits, last);
        let turned = self.by(Binary::And, sign, most);
        self.binary(Binary::Xor, bits, turned)
    }

    /// Sorts what `node` does along `dim`, as `less`, a body, has it, by passes that each merge runs of the last. Whether
    /// `device` has the memory for that.
    ///
    /// Of the results only the first elements along `dim` that something reads are wanted, and they become little longer
    /// than that.
    fn sort(&mut self, dim: usize, less: usize, node: &Node, read: &Ends, device: &DeviceTarget) -> Result<bool, Error> {
        let mut dims = self.shape(node.operands[0]).dims;
        let (length, last) = (dims[dim], dims.len() - 1);
        if length <= 1 || dims.contains(&0) {
            node.operands.iter().zip(&node.results).for_each(|(value, result)| self.becomes(*value, *result));
            return Ok(true);
        }
        // Lines that a block's threads hold, an element each, are sorted in loops of that few steps, which are phases
        // of a launch with those before and after them, where a sort is a launch of its own.
        let lines: u64 = dims.iter().product::<u64>() / length;
        if lines.saturating_mul(length) <= BLOCK && self.ranked(dim, less, node, read) {
            return Ok(true);
        }
        let ends = node.results.iter().filter_map(|value| read.get(value));
        let wanted = ends.map(|ends| ends[dim]).max().unwrap_or(0);

        // Some say what comes first, and others only go along, if anything reads them.
        let Body { args, nodes, results } = self.bodies[less].clone();
        let used: Vec<Value> = nodes.iter().flat_map(|node| &node.operands).chain(&results).copied().collect();
        let says = |nth: &usize| args[2 * nth..][..2].iter().any(|arg| used.contains(arg));
        let (mut moved, along): (Vec<usize>, Vec<usize>) = (0..node.operands.len()).partition(says);
        let along: Vec<usize> = along.into_iter().filter(|nth| read.contains_key(&node.results[*nth])).collect();
        let place = if length <= i32::MAX as u64 { Element::S32 } else { Element::S64 };
        let bytes = |of: &[usize]| of.iter().map(|nth| self.shape(node.operands[*nth]).element.bytes() as u64).sum::<u64>();
        let moved_pairs: Vec<Value> = moved.iter().flat_map(|nth| &args[2 * nth..][..2]).copied().collect();
        let no_consts = HashMap::new();
        let comparator =
            crate::fuse::sort_comparator(self.values, self.bodies, &no_consts, &moved_pairs, &nodes, &results);
        let direct_of: Option<Vec<Ty>> = moved
            .iter()
            .chain(&along)
            .map(|nth| crate::fuse::stored(self.shape(node.operands[*nth]).element))
            .collect();
        let fetched_of: Option<Vec<Ty>> = moved
            .iter()
            .map(|nth| crate::fuse::stored(self.shape(node.operands[*nth]).element))
            .chain(std::iter::once(crate::fuse::stored(place)))
            .collect();
        let mut found = Vec::new();
        for (is_fetched, bytes, fetched, cand_of) in [
            (false, bytes(&moved) + bytes(&along), 0, direct_of.as_deref()),
            // Only where they were goes along. Then each is fetched from a place of its own, with all that lies around it.
            (true, bytes(&moved) + place.bytes() as u64, along.len() as u64 * SECTOR, fetched_of.as_deref()),
        ] {
            let passes = match (comparator.as_ref(), cand_of) {
                (Some(before), Some(of)) => sort_passes_for(length, wanted, of, before, device),
                _ => sort_passes(length, wanted, bytes, device),
            }
            .map_err(|why| Error::invalid(why.to_string()))?;
            found.extend(passes.map(|passes| (2 * passes.len() as u64 * bytes + fetched, is_fetched, passes)));
        }
        let Some((_, is_fetched, passes)) = found.into_iter().min_by_key(|(bytes, ..)| *bytes) else {
            return Ok(false);
        };
        if !is_fetched {
            moved.extend(&along);
        }

        let order: Vec<usize> = (0..=last).filter(|own| *own != dim).chain([dim]).collect();
        let back: Vec<usize> = (0..=last).map(|own| order.iter().position(|from| *from == own).unwrap_or(own)).collect();
        dims = order.iter().map(|own| dims[*own]).collect();
        let mut state: Vec<Value> = Vec::with_capacity(moved.len() + 1);
        let mut pairs = Vec::with_capacity(2 * state.capacity());
        for nth in &moved {
            state.push(self.transpose(node.operands[*nth], order.clone()));
            pairs.extend(&args[2 * nth..][..2]);
        }
        if is_fetched {
            state.push(self.iota(place, &dims, last));
            pairs.extend([(); 2].map(|()| self.value(place, &[])));
        }
        self.bodies.push(Body { args: pairs, nodes, results });
        let body = self.bodies.len() - 1;
        for pass in passes {
            dims[last] = pass.left(dims[last]);
            let results: Vec<Value> = state.iter().map(|value| self.value(self.shape(*value).element, &dims)).collect();
            let (op, operands) = (Op::Merge { body, pass }, std::mem::replace(&mut state, results.clone()));
            self.nodes.push(Node { op, operands, results, captures: Vec::new() });
        }
        for (nth, value) in moved.iter().zip(&state) {
            let value = self.transpose(*value, back.clone());
            self.values[node.results[*nth]].dims[dim] = dims[last];
            self.becomes(value, node.results[*nth]);
        }
        if is_fetched {
            let places = self.transpose(state[moved.len()], back);
            for nth in along {
                let value = self.along(node.operands[nth], dim, places);
                self.values[node.results[nth]].dims[dim] = dims[last];
                self.becomes(value, node.results[nth]);
            }
        }
        Ok(true)
    }

    /// The elements of `value` that `places` says along `dim`, each at its own place along all other dimensions.
    fn along(&mut self, value: Value, dim: usize, places: Value) -> Value {
        let (Shape { element, dims }, to) = (self.shape(value), self.shape(places).dims);
        // Every coordinate except the indexed one is a paired batch
        // dimension of the source and the index array. Its slice has
        // extent one even if the full tensor has many rows per device.
        let from = (0..dims.len()).map(|own| Along {
            start: (own == dim).then_some(0), at: (own != dim).then_some(own), size: 1,
        });
        let gather = Gather { from: from.collect(), starts: (0..to.len()).map(Some).collect() };
        self.op(Op::Gather(gather), &[value, places], element, &to)
    }

    /// Has `node`, a sort along `dim` by `less`, be where each element goes: as many as `less` puts before it, and those
    /// alike to it that come before it in its line, which keeps their order, as a stable sort does and any other may.
    /// Each result that something reads is then its operand at the place of what goes there. Where `less` does more
    /// than compare elements one by one, nothing.
    fn ranked(&mut self, dim: usize, less: usize, node: &Node, read: &Ends) -> bool {
        let Body { args, nodes, .. } = &self.bodies[less];
        let each = |node: &Node| {
            let op = &node.op;
            let ops = matches!(op, Op::Unary(_) | Op::Binary(_) | Op::Compare(_) | Op::Select | Op::Convert | Op::Bitcast);
            node.results.len() == 1 && node.captures.is_empty() && (ops || matches!(node.op, Op::Constant(_)))
        };
        if args.len() != 2 * node.operands.len() || !nodes.iter().all(each) {
            return false;
        }
        let dims = self.shape(node.operands[0]).dims;
        let length = dims[dim];
        // Pairs of an element `i`, along `dim`, and another `j`, along the one after it.
        let mut pairs = dims.clone();
        pairs.insert(dim + 1, length);
        let at = |from: usize| -> Vec<usize> { (0..dims.len()).map(|own| if own < from { own } else { own + 1 }).collect() };
        let (as_i, as_j) = (at(dim + 1), at(dim));
        let mut lhs_rhs = |of: &[usize], other: &[usize]| -> Vec<Value> {
            let values = node.operands.iter().flat_map(|value| [(*value, of), (*value, other)]);
            let values: Vec<(Value, &[usize])> = values.collect();
            values.into_iter().map(|(value, to)| {
                let element = self.shape(value).element;
                self.op(Op::Broadcast { dims: to.to_vec() }, &[value], element, &pairs)
            }).collect()
        };
        let (before, after) = (lhs_rhs(&as_j, &as_i), lhs_rhs(&as_i, &as_j));
        let [before, after] = [before, after].map(|operands| self.elementwise(less, &operands));
        let [i, j] = [dim, dim + 1].map(|along| self.iota(Element::S32, &pairs, along));
        let earlier = self.compare(Compare::Lt, j, i);
        let alike = self.binary(Binary::Or, before, after);
        let alike = self.unary(Unary::Not, alike);
        let alike_earlier = self.binary(Binary::And, alike, earlier);
        let goes = self.binary(Binary::Or, before, alike_earlier);
        let goes = self.convert(goes, Element::S32);
        let adds = self.combiner(Element::S32, Binary::Add);
        let zero = self.all(Element::S32, &[], 0);
        let place = self.op(Op::Reduce { dims: vec![dim + 1], body: adds }, &[goes, zero], Element::S32, &dims);
        // What goes to each place `p`, along `dim`, is the `i`, along the one after it, whose place it is.
        let placed = self.op(Op::Broadcast { dims: as_j }, &[place], Element::S32, &pairs);
        let [p, i] = [dim, dim + 1].map(|along| self.iota(Element::S32, &pairs, along));
        let there = self.compare(Compare::Eq, placed, p);
        let none = self.all(Element::S32, &pairs, 0);
        let from = self.select(there, i, none);
        let adds = self.combiner(Element::S32, Binary::Add);
        let from = self.op(Op::Reduce { dims: vec![dim + 1], body: adds }, &[from, zero], Element::S32, &dims);
        for (value, result) in node.operands.iter().zip(&node.results).filter(|(_, result)| read.contains_key(result)) {
            let sorted = self.along(*value, dim, from);
            self.becomes(sorted, *result);
        }
        true
    }

    /// What the scalar body `body` makes of each element of `operands`, which are of one shape: each of its operations
    /// on all of them at once.
    fn elementwise(&mut self, body: usize, operands: &[Value]) -> Value {
        let Body { args, nodes, results } = self.bodies[body].clone();
        let dims = self.shape(operands[0]).dims;
        let mut named: HashMap<Value, Value> = args.into_iter().zip(operands.iter().copied()).collect();
        for node in nodes {
            let element = self.values[node.results[0]].element;
            let made = if let Op::Constant(_) = node.op {
                let scalar = self.value(element, &[]);
                self.nodes.push(Node { op: node.op.clone(), operands: Vec::new(), results: vec![scalar], captures: Vec::new() });
                self.op(Op::Broadcast { dims: Vec::new() }, &[scalar], element, &dims)
            } else {
                let operands: Vec<Value> = node.operands.iter().map(|value| named[value]).collect();
                self.op(node.op.clone(), &operands, element, &dims)
            };
            named.insert(node.results[0], made);
        }
        named[&results[0]]
    }

    /// A scatter by operations that a device does on memory that others change at the same time. Nothing where it is one
    /// already, or cannot be made of those.
    fn scatter(&mut self, scatter: &Scatter, node: &Node, device: &DeviceTarget) -> Option<()> {
        // A unique update does its arithmetic in registers and needs no atomic widening.
        if scatter.unique {
            return None;
        }
        let [into, starts, updates] = node.operands[..] else {
            return None;
        };
        let by = scatter.by?;
        let element = self.shape(into).element;
        // Hopper/Blackwell (`sm_90+`) execute native vectorized `red.global.add.noftz.{bf16,f16}x2`
        // directly in half precision without widening destination buffers to F32.
        if device.sm_major >= 9
            && by == Binary::Add
            && matches!(element, Element::Bf16 | Element::F16)
        {
            return None;
        }
        let as_wide = match element {
            Element::F4E2M1FN | Element::F16 | Element::Bf16 => Element::F32,
            Element::S8 | Element::S16 => Element::S32,
            Element::Pred | Element::U8 | Element::U16 => Element::U32,
            element => element,
        };
        // Truth is 1, and 0 is not.
        let by = match (element, by) {
            (Element::Pred, Binary::Add | Binary::Or) => Binary::Maximum,
            (Element::Pred, Binary::Multiply | Binary::And) => Binary::Minimum,
            (_, by) => by,
        };
        let is_float = matches!(as_wide, Element::F32 | Element::F64);
        let compares = matches!(by, Binary::Maximum | Binary::Minimum);
        if as_wide == element && !(is_float && compares) {
            return None;
        }
        let mut wide = [into, updates].map(|value| self.convert(value, as_wide));
        let (integer, last, most) = integers(as_wide);
        if is_float && compares {
            // As integers in the same order, of which what is no number is the most, or the least.
            let mut none = [0; 8];
            Number::Float(f64::NAN).write(as_wide, &mut none);
            let none = Number::read(integer, &none).int();
            wide = wide.map(|value| {
                let Shape { dims, .. } = self.shape(value);
                let key = self.key(value);
                let end = if by == Binary::Maximum { none } else { !none };
                let none = self.compare(Compare::Ne, value, value);
                let end = self.all(integer, &dims, end);
                self.select(none, end, key)
            });
        }
        let op = Op::Scatter(Scatter { by: Some(by), ..scatter.clone() });
        let mut found = self.like(op, &[wide[0], starts, wide[1]]);
        if is_float && compares {
            let bits = self.flipped(found, last, most);
            found = self.bits(bits, as_wide);
        }
        let found = self.convert(found, element);
        self.becomes(found, node.results[0]);
        Some(())
    }
}
