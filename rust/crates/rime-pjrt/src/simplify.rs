//! What a program would compute more than once, or of constants alone, computed once, or before it runs.
//!
//! In each body, an operation alike to one before it, of the same operands, is that one: JAX writes the same indices
//! for a layer's keys and for its values, each its own. What constants alone make is a constant, where that holds no
//! more than they do: the parts of `floor_divide` or of a count that JAX writes as operations. Either is otherwise a
//! kernel of its own, launched every time the program runs.

use std::collections::{HashMap, HashSet, VecDeque};
use std::rc::Rc;

use crate::Error;
use crate::eval::{self, Alone, Bytes};
use crate::exchange::Exchange;
use crate::flat::rename;
use crate::number::{Class, Element, Number};
use crate::program::{
    Along, Binary, Compare, Dot, Gather, Grouped, Literal, Node, Op, Program, Scatter, Setting, Shape, Space, Unary,
    Value,
};
use crate::sharding::{Axis, Sharding};
use rime_xla::loops::Pass;

/// Compact structural ID for an interned [`BodyKey`] (avoids re-hashing/comparing sub-bodies on
/// every CSE table lookup and prevents exponential blowup on multi-level call DAGs).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct BodyKeyId(usize);

#[derive(Default)]
struct BodyInterner {
    by_body: HashMap<usize, BodyKeyId>,
    interned: HashMap<BodyKey, BodyKeyId>,
}

/// Structured CSE key replacing `format!("{op:?}")` string allocations.
#[derive(PartialEq, Eq, Hash)]
pub(crate) enum SettingKey {
    Bool(bool),
    Integer(i64),
    Float(u64),
    Text(String),
    Integers(Vec<i64>),
}

impl From<&Setting> for SettingKey {
    fn from(setting: &Setting) -> Self {
        match setting {
            Setting::Bool(v) => Self::Bool(*v),
            Setting::Integer(v) => Self::Integer(*v),
            Setting::Float(v) => Self::Float(v.to_bits()),
            Setting::Text(v) => Self::Text(v.clone()),
            Setting::Integers(v) => Self::Integers(v.clone()),
        }
    }
}

#[derive(PartialEq, Eq, Hash)]
enum BodyVal {
    Local(usize),
    Around(Value),
}

#[derive(PartialEq, Eq, Hash)]
struct BodyNodeKey {
    op: OpKey,
    reads: Vec<BodyVal>,
    result_shapes: Vec<Shape>,
    no_fusion: bool,
}

#[derive(PartialEq, Eq, Hash)]
struct BodyKey {
    arg_shapes: Vec<Shape>,
    nodes: Vec<BodyNodeKey>,
    results: Vec<BodyVal>,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum UnitOp {
    Select, Clamp, Fma, Convert, Bitcast, BitcastBytes, Reshape,
    DynamicSlice, DynamicUpdateSlice, PartitionId, ReplicaId, Same, Barrier, After,
}

#[derive(PartialEq, Eq, Hash)]
enum OpKey {
    Unit(UnitOp),
    Constant(Literal),
    Iota(usize),
    Unary(Unary),
    Binary(Binary),
    Compare(Compare),
    Order(Compare),
    Broadcast(Vec<usize>),
    Transpose(Vec<usize>),
    Slice(Vec<u64>, Vec<u64>),
    Concatenate(usize),
    Pad(Vec<i64>, Vec<u64>),
    Reverse(Vec<usize>),
    Gather(Gather),
    Scatter(Scatter),
    Sort(usize, BodyKeyId),
    Merge(Pass, BodyKeyId),
    Dot(Dot),
    Grouped(Grouped),
    Reduce(Vec<usize>, BodyKeyId),
    Composite {
        name: String,
        version: u32,
        attrs: Vec<(String, SettingKey)>,
        body: BodyKeyId,
    },
    While(usize, usize, BodyKeyId, BodyKeyId),
    Case(Vec<usize>, Vec<BodyKeyId>),
    Manual {
        body_id: usize,
        body: BodyKeyId,
        inputs: Vec<Sharding>,
        outputs: Vec<Sharding>,
        manual: Vec<Axis>,
    },
    Exchange(Exchange),
    CustomCall(Box<crate::program::CustomCall>),
    Place(Space),
    Constrain(Sharding),
    PropagationBarrier(bool, bool),
    Call(usize),
    Send(i64),
    Recv(i64),
    Unknown(String),
}

/// What makes two nodes of one body alike: what they do, their bodies by what those compute, of
/// what, and what they make.
#[derive(PartialEq, Eq, Hash)]
struct Key {
    op: OpKey,
    operands: Vec<Value>,
    captures: Vec<Value>,
    results: Vec<Shape>,
    no_fusion: bool,
}

/// A gather of whole slices only replicates and reorders dimensions.
/// Index clamping leaves just zero on each indexed axis. Batched axes
/// keep their output coordinates, and a collapsed axis has extent one.
pub(crate) fn projection(gather: &crate::program::Gather, from: &Shape, to: &Shape) -> Option<Vec<usize>> {
    // A pair of source axes indexed by one result coordinate extracts
    // a diagonal. A broadcast would map both axes to one mesh factor.
    let mut used = vec![false; to.dims.len()];
    let full = gather.from.iter().zip(&from.dims).all(|(part, &extent)| {
        (part.start.is_none() || part.size == extent) && match part.at {
            Some(dim) => to.dims[dim] == extent && !std::mem::replace(&mut used[dim], true),
            None => extent == 1,
        }
    });
    full.then(|| gather.from.iter().filter_map(|part| part.at).collect())
}

struct ConstGather {
    start: Vec<u64>,
    dims: Vec<u64>,
    window: Vec<usize>,
}

/// If `gather` reads a single constant clamped slice from `src` (because `starts` is a splat or a
/// single-tuple constant literal), returns its static slice start/dims and projection window so
/// `Op::Gather` lowers directly to static `Op::Slice` + [`project_gather`] (`Reshape`/`Broadcast`).
fn constant_gather_slice(
    gather: &Gather,
    src_shape: &Shape,
    starts_shape: &Shape,
    dst_shape: &Shape,
    lit: &Literal,
) -> Option<ConstGather> {
    if src_shape.count() == 0 || starts_shape.count() == 0 || dst_shape.count() == 0 {
        return None;
    }
    if !lit.splat
        && (gather.starts.iter().filter(|mapped| mapped.is_none()).count() > 1
            || gather
                .starts
                .iter()
                .zip(&starts_shape.dims)
                .any(|(mapped, &ext)| mapped.is_some() && ext != 1))
    {
        return None;
    }
    let mut used = vec![false; dst_shape.dims.len()];
    let mut window_dims = Vec::new();
    let mut slice_dims = Vec::with_capacity(src_shape.dims.len());
    for (part, &extent) in gather.from.iter().zip(&src_shape.dims) {
        if part.size > extent {
            return None;
        }
        match part.at {
            Some(dim) => {
                if dst_shape.dims.get(dim) != Some(&part.size) || std::mem::replace(&mut used[dim], true) {
                    return None;
                }
                window_dims.push(dim);
            }
            None => {
                if part.size != 1 {
                    return None;
                }
            }
        }
        slice_dims.push(part.size);
    }
    let el = starts_shape.element;
    let w = el.bytes();
    let next = if lit.splat {
        0
    } else {
        let mut stride = w;
        let mut found = 0;
        for (mapped, &ext) in gather.starts.iter().zip(&starts_shape.dims).rev() {
            if mapped.is_none() {
                found = stride;
            }
            stride = stride.checked_mul(usize::try_from(ext).ok()?)?;
        }
        found
    };
    let mut slice_start = Vec::with_capacity(src_shape.dims.len());
    for (part, &extent) in gather.from.iter().zip(&src_shape.dims) {
        let start = match part.start {
            None => 0,
            Some(nth) => {
                let bytes = if lit.splat {
                    &lit.bytes[..]
                } else {
                    let lo = nth.checked_mul(next)?;
                    lit.bytes.get(lo..lo.checked_add(w)?)?
                };
                let raw = Number::read(el, bytes).integer(el);
                raw.clamp(0, i128::from(extent - part.size)) as u64
            }
        };
        slice_start.push(start);
    }
    Some(ConstGather { start: slice_start, dims: slice_dims, window: window_dims })
}

fn splat_lit(element: Element, val: i64) -> Literal {
    let mut bytes = vec![0; element.bytes()];
    Number::Int(val).write(element, &mut bytes);
    Literal { bytes, splat: true }
}

/// Result of an exact algebraic identity rewrite on a single pure node.
enum IdentityRewrite {
    /// Forward the node's result directly to `keep`, fencing `discarded` if order-dependent.
    Forward(Value, Vec<Value>),
    /// Replace the node with `Op::Unary(Unary::Not)` on `operand`, fencing `discarded`.
    Not(Value, Vec<Value>),
    /// Replace the node with splat constant `lit`, fencing `discarded` if order-dependent.
    Const(Literal, Vec<Value>),
}

/// Reads the integer value of a splat constant `v` when known and integer-typed.
fn splat_int_val(program: &Program, known: &HashMap<Value, Literal>, v: Value) -> Option<i128> {
    let lit = known.get(&v)?;
    let el = program.values[v].element;
    (lit.splat && el.is_integer()).then(|| Number::read(el, &lit.bytes).integer(el))
}

/// Evaluates `x <op> rhs` when `x` is a provably non-negative signed integer (`x >= 0`).
const fn compare_nonneg(op: Compare, rhs: i128) -> Option<bool> {
    match op {
        Compare::Lt if rhs <= 0 => Some(false),
        Compare::Ge if rhs <= 0 => Some(true),
        Compare::Le if rhs < 0 => Some(false),
        Compare::Gt if rhs < 0 => Some(true),
        Compare::Eq if rhs < 0 => Some(false),
        Compare::Ne if rhs < 0 => Some(true),
        _ => None,
    }
}

/// Recognizes a pure single-result associative-commutative `Op::Reduce` combiner body
/// (`body(a0, a1) = Binary(op, a0, a1)` or `(a1, a0)`).
fn simple_reduce_binary(program: &Program, body_id: usize, dst_el: Element) -> Option<Binary> {
    let body = &program.bodies[body_id];
    let ([a0, a1], [res]) = (body.args.as_slice(), body.results.as_slice()) else {
        return None;
    };
    if program.values[*res].element != dst_el
        || !body.nodes.iter().all(|n| is_pure_value_op(&n.op) && n.captures.is_empty())
    {
        return None;
    }
    let def = body.nodes.iter().find(|n| n.results == [*res])?;
    let Op::Binary(by) = def.op else {
        return None;
    };
    let assoc_comm = matches!(
        by,
        Binary::Add | Binary::Multiply | Binary::And | Binary::Or | Binary::Xor | Binary::Maximum | Binary::Minimum
    );
    let pair_match = def.operands == [*a0, *a1] || def.operands == [*a1, *a0];
    (assoc_comm && pair_match).then_some(by)
}

/// Whether splat literal `lit` is an exact identity element for `Binary(by, init, x) == x` on
/// `dst_el` (bit-exact on integers/`Pred`, and value-exact on `!bit_observed` floats, requiring
/// `-0.0` for float `Add` so `-0.0 + (-0.0) == -0.0`).
fn is_neutral_reduce_init(dst_el: Element, by: Binary, lit: &Literal, bit_observed: bool) -> bool {
    if !lit.splat {
        return false;
    }
    if dst_el.is_integer() {
        let Some(max) = dst_el.most() else { return false };
        let min = if dst_el.is_signed() { -max - 1 } else { 0 };
        let all_ones = if dst_el.is_signed() { -1 } else { max };
        let val = Number::read(dst_el, &lit.bytes).integer(dst_el);
        return match by {
            Binary::Add | Binary::Or | Binary::Xor => val == 0,
            Binary::Multiply => val == 1,
            Binary::And => val == all_ones,
            Binary::Maximum => val == min,
            Binary::Minimum => val == max,
            _ => false,
        };
    }
    if dst_el == Element::Pred {
        let flag = lit.bytes[0] != 0;
        return match by {
            Binary::Add | Binary::Or | Binary::Xor | Binary::Maximum => !flag,
            Binary::Multiply | Binary::And | Binary::Minimum => flag,
            _ => false,
        };
    }
    if dst_el.class() == Class::Float && !bit_observed && dst_el.is_number() {
        let f = Number::read(dst_el, &lit.bytes).float();
        return match by {
            Binary::Add => f == 0.0 && f.is_sign_negative(),
            Binary::Multiply => f == 1.0,
            Binary::Maximum => dst_el.float_extremum_bytes(true).is_some_and(|b| b == lit.bytes),
            Binary::Minimum => dst_el.float_extremum_bytes(false).is_some_and(|b| b == lit.bytes),
            _ => false,
        };
    }
    false
}

const fn flip_compare(op: Compare) -> Compare {
    match op {
        Compare::Lt => Compare::Gt,
        Compare::Le => Compare::Ge,
        Compare::Gt => Compare::Lt,
        Compare::Ge => Compare::Le,
        Compare::Eq => Compare::Eq,
        Compare::Ne => Compare::Ne,
    }
}

/// Records signed-integer results of `node` that are mathematically guaranteed `>= 0`
/// (ignoring overflow-prone ops like `Add`/`Multiply`/`Abs` and divide-by-zero).
fn record_nonneg(
    program: &Program,
    node: &Node,
    known: &HashMap<Value, Literal>,
    nonneg: &mut HashSet<Value>,
) {
    if matches!(node.op, Op::Barrier) {
        for (&op, &res) in node.operands.iter().zip(&node.results) {
            if nonneg.contains(&op) {
                nonneg.insert(res);
            }
        }
        return;
    }
    let [dst] = node.results[..] else { return };
    let dst_shape = &program.values[dst];
    let dst_el = dst_shape.element;
    if !dst_el.is_signed() {
        return;
    }
    let Some(max_signed) = dst_el.most() else { return };
    let is_nonneg = match (&node.op, &node.operands[..]) {
        (Op::Constant(lit), []) => {
            lit.splat && Number::read(dst_el, &lit.bytes).integer(dst_el) >= 0
        }
        (Op::Iota { dim }, []) => {
            let ext = dst_shape.dims[*dim];
            ext == 0 || i128::from(ext - 1) <= max_signed
        }
        (
            Op::Reshape
            | Op::Broadcast { .. }
            | Op::Transpose { .. }
            | Op::Slice { .. }
            | Op::Reverse { .. }
            | Op::Place(_)
            | Op::Same,
            &[src],
        ) => program.values[src].element == dst_el && nonneg.contains(&src),
        (Op::Gather(_), &[src, _]) => program.values[src].element == dst_el && nonneg.contains(&src),
        (Op::DynamicSlice, [src, ..]) => program.values[*src].element == dst_el && nonneg.contains(src),
        (Op::Concatenate { .. }, ops) => ops
            .iter()
            .all(|v| program.values[*v].count() == 0 || nonneg.contains(v)),
        (Op::Pad { .. }, &[src, pad_val]) => nonneg.contains(&src) && nonneg.contains(&pad_val),
        (Op::Select, &[_, yes, no]) => nonneg.contains(&yes) && nonneg.contains(&no),
        (Op::DynamicUpdateSlice, [base, upd, ..]) => nonneg.contains(base) && nonneg.contains(upd),
        (Op::Scatter(s), &[base, _, upd]) => s.by.is_none() && nonneg.contains(&base) && nonneg.contains(&upd),
        (Op::Binary(Binary::Maximum | Binary::And), &[a, b]) => nonneg.contains(&a) || nonneg.contains(&b),
        (Op::Binary(Binary::Minimum | Binary::Or | Binary::Xor), &[a, b]) => {
            nonneg.contains(&a) && nonneg.contains(&b)
        }
        (Op::Binary(Binary::ShiftRightArithmetic), &[a, _]) => nonneg.contains(&a),
        (Op::Binary(Binary::ShiftRightLogical), &[a, b]) => {
            nonneg.contains(&a) || splat_int_val(program, known, b).is_some_and(|k| k >= 1)
        }
        (Op::Binary(Binary::Divide), &[a, b]) => {
            nonneg.contains(&a) && splat_int_val(program, known, b).is_some_and(|d| d > 0)
        }
        (Op::Binary(Binary::Remainder), &[a, _]) => nonneg.contains(&a),
        (Op::Unary(Unary::Popcnt | Unary::LeadingZeros), &[_]) => i128::from(dst_el.width()) <= max_signed,
        (Op::Unary(Unary::Sign), &[a]) => nonneg.contains(&a),
        (Op::Convert, &[src]) => {
            let src_el = program.values[src].element;
            src_el == Element::Pred || (dst_el.holds(src_el) && (!src_el.is_signed() || nonneg.contains(&src)))
        }
        _ => false,
    };
    if is_nonneg {
        nonneg.insert(dst);
    }
}

/// Read-only per-body facts consulted by [`algebraic_identity`].
struct IdentityCtx<'a> {
    known: &'a HashMap<Value, Literal>,
    unaries: &'a HashMap<Value, (Unary, Value)>,
    pred_converts: &'a HashMap<Value, Value>,
    nonneg: &'a HashSet<Value>,
    rems: &'a HashMap<Value, Value>,
    ne_preds: &'a HashMap<Value, (Value, i128)>,
    hosted: &'a HashSet<Value>,
    bit_observed: &'a HashSet<Value>,
}

/// Recognizes bit-exact integer/`Pred` algebraic identities, bit-exact unary involutions/
/// idempotences (`Not(Not)`, `Negate(Negate)`, `Abs(Abs)`), complement bitwise/boolean rules,
/// integer extrema & all-ones rules, `Pred` / `Convert(Pred -> Int)` constant comparisons,
/// signed non-negative comparisons, and value-exact (`!bit_observed`) floating-point identities.
fn algebraic_identity(
    program: &Program,
    node: &Node,
    ctx: &IdentityCtx<'_>,
) -> Option<IdentityRewrite> {
    let IdentityCtx { known, unaries, pred_converts, nonneg, rems, ne_preds, hosted, bit_observed } = *ctx;
    let [dst] = node.results[..] else { return None };
    let dst_el = program.values[dst].element;
    let same_space = |orig: Value| hosted.contains(&dst) == hosted.contains(&orig);
    let int_val = |v: Value| splat_int_val(program, known, v);
    let bool_val = |v: Value| {
        let lit = known.get(&v)?;
        (lit.splat && program.values[v].element == Element::Pred).then(|| lit.bytes[0] != 0)
    };
    let not_of = |operand: Value, discarded: Vec<Value>| {
        if let Some(&(Unary::Not, orig)) = unaries.get(&operand)
            && same_space(orig)
        {
            IdentityRewrite::Forward(orig, discarded)
        } else {
            IdentityRewrite::Not(operand, discarded)
        }
    };
    let compare_bool_const = |op: Compare, p: Value, rhs: i128, all_ops: [Value; 2], const_op: Value| {
        let holds = |lhs: i128| {
            matches!(
                (op, lhs.cmp(&rhs)),
                (Compare::Eq, std::cmp::Ordering::Equal)
                    | (Compare::Ne, std::cmp::Ordering::Less | std::cmp::Ordering::Greater)
                    | (Compare::Lt, std::cmp::Ordering::Less)
                    | (Compare::Le, std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
                    | (Compare::Gt, std::cmp::Ordering::Greater)
                    | (Compare::Ge, std::cmp::Ordering::Greater | std::cmp::Ordering::Equal)
            )
        };
        match (holds(0), holds(1)) {
            (false, false) => Some(IdentityRewrite::Const(splat_lit(Element::Pred, 0), all_ops.to_vec())),
            (true, true) => Some(IdentityRewrite::Const(splat_lit(Element::Pred, 1), all_ops.to_vec())),
            (false, true) if same_space(p) => Some(IdentityRewrite::Forward(p, vec![const_op])),
            (true, false) if same_space(p) => Some(not_of(p, vec![const_op])),
            _ => None,
        }
    };
    let float_is_one = |v: Value| {
        known.get(&v).is_some_and(|lit| {
            let el = program.values[v].element;
            lit.splat && el.class() == Class::Float && Number::read(el, &lit.bytes).float() == 1.0
        })
    };
    match (&node.op, &node.operands[..]) {
        (Op::Unary(Unary::Not), &[x]) if dst_el == Element::Pred || dst_el.is_integer() => {
            match unaries.get(&x) {
                Some(&(Unary::Not, orig)) if same_space(orig) => Some(IdentityRewrite::Forward(orig, Vec::new())),
                _ => None,
            }
        }
        (Op::Unary(Unary::Negate), &[x])
            if dst_el.is_integer() || (dst_el.class() == Class::Float && !bit_observed.contains(&dst)) =>
        {
            match unaries.get(&x) {
                Some(&(Unary::Negate, orig)) if same_space(orig) => Some(IdentityRewrite::Forward(orig, Vec::new())),
                _ => None,
            }
        }
        (Op::Unary(Unary::Abs), &[x])
            if dst_el.is_integer() || (dst_el.class() == Class::Float && !bit_observed.contains(&dst)) =>
        {
            match unaries.get(&x) {
                Some(&(Unary::Abs, _)) if same_space(x) => Some(IdentityRewrite::Forward(x, Vec::new())),
                _ => None,
            }
        }
        (Op::Select, &[p, yes, no])
            if dst_el == Element::Pred && program.values[p].dims == program.values[dst].dims =>
        {
            match (bool_val(yes), bool_val(no)) {
                (Some(true), Some(false)) if same_space(p) => Some(IdentityRewrite::Forward(p, vec![yes, no])),
                (Some(false), Some(true)) if same_space(p) => Some(not_of(p, vec![yes, no])),
                _ => None,
            }
        }
        (Op::Compare(op), &[a, b])
            if a == b
                && (program.values[a].element.is_integer() || program.values[a].element == Element::Pred) =>
        {
            let truth = matches!(op, Compare::Eq | Compare::Le | Compare::Ge);
            Some(IdentityRewrite::Const(splat_lit(Element::Pred, i64::from(truth)), vec![a]))
        }
        (Op::Compare(op), &[a, b]) if program.values[a].element == Element::Pred => {
            if let Some(flag) = bool_val(b) {
                compare_bool_const(*op, a, i128::from(flag), [a, b], b)
            } else if let Some(flag) = bool_val(a) {
                compare_bool_const(flip_compare(*op), b, i128::from(flag), [a, b], a)
            } else {
                None
            }
        }
        (Op::Compare(op), &[a, b]) if program.values[a].element.is_integer() => {
            if let Some(&p) = pred_converts.get(&a)
                && let Some(rhs) = int_val(b)
            {
                return compare_bool_const(*op, p, rhs, [a, b], b);
            }
            if let Some(&p) = pred_converts.get(&b)
                && let Some(lhs) = int_val(a)
            {
                return compare_bool_const(flip_compare(*op), p, lhs, [a, b], a);
            }
            if !program.values[a].element.is_signed() {
                return None;
            }
            let truth = if nonneg.contains(&a)
                && let Some(rhs) = int_val(b)
            {
                compare_nonneg(*op, rhs)
            } else if nonneg.contains(&b)
                && let Some(lhs) = int_val(a)
            {
                compare_nonneg(flip_compare(*op), lhs)
            } else {
                None
            };
            truth.map(|t| IdentityRewrite::Const(splat_lit(Element::Pred, i64::from(t)), vec![a, b]))
        }
        (Op::Binary(op), &[a, b]) if dst_el.is_integer() => {
            let max = dst_el.most()?;
            let min = if dst_el.is_signed() { -max - 1 } else { 0 };
            let all_ones = if dst_el.is_signed() { -1 } else { max };
            let is_not_pair = unaries.get(&b) == Some(&(Unary::Not, a)) || unaries.get(&a) == Some(&(Unary::Not, b));
            match op {
                Binary::Add | Binary::Or | Binary::Xor if int_val(b) == Some(0) => {
                    Some(IdentityRewrite::Forward(a, vec![b]))
                }
                Binary::Add | Binary::Or | Binary::Xor if int_val(a) == Some(0) => {
                    Some(IdentityRewrite::Forward(b, vec![a]))
                }
                Binary::Subtract | Binary::ShiftLeft | Binary::ShiftRightLogical | Binary::ShiftRightArithmetic
                    if int_val(b) == Some(0) =>
                {
                    Some(IdentityRewrite::Forward(a, vec![b]))
                }
                Binary::Multiply if int_val(b) == Some(1) => Some(IdentityRewrite::Forward(a, vec![b])),
                Binary::Multiply if int_val(a) == Some(1) => Some(IdentityRewrite::Forward(b, vec![a])),
                Binary::Divide if int_val(b) == Some(1) => Some(IdentityRewrite::Forward(a, vec![b])),
                Binary::Divide if int_val(a) == Some(0) && int_val(b).is_some_and(|d| d != 0) => {
                    Some(IdentityRewrite::Const(splat_lit(dst_el, 0), vec![a, b]))
                }
                Binary::Remainder if int_val(b) == Some(1) || int_val(a) == Some(0) => {
                    Some(IdentityRewrite::Const(splat_lit(dst_el, 0), vec![a, b]))
                }
                Binary::Multiply if int_val(a) == Some(0) || int_val(b) == Some(0) => {
                    Some(IdentityRewrite::Const(splat_lit(dst_el, 0), vec![a, b]))
                }
                Binary::And if int_val(a) == Some(0) || int_val(b) == Some(0) || is_not_pair => {
                    Some(IdentityRewrite::Const(splat_lit(dst_el, 0), vec![a, b]))
                }
                Binary::And if int_val(b) == Some(all_ones) => Some(IdentityRewrite::Forward(a, vec![b])),
                Binary::And if int_val(a) == Some(all_ones) => Some(IdentityRewrite::Forward(b, vec![a])),
                Binary::Or if int_val(a) == Some(all_ones) || int_val(b) == Some(all_ones) || is_not_pair => {
                    Some(IdentityRewrite::Const(splat_lit(dst_el, -1), vec![a, b]))
                }
                Binary::Xor if is_not_pair => Some(IdentityRewrite::Const(splat_lit(dst_el, -1), vec![a, b])),
                Binary::Xor if int_val(b) == Some(all_ones) => Some(not_of(a, vec![b])),
                Binary::Xor if int_val(a) == Some(all_ones) => Some(not_of(b, vec![a])),
                Binary::Maximum if int_val(b) == Some(min) => Some(IdentityRewrite::Forward(a, vec![b])),
                Binary::Maximum if int_val(a) == Some(min) => Some(IdentityRewrite::Forward(b, vec![a])),
                Binary::Maximum if int_val(a) == Some(max) || int_val(b) == Some(max) => {
                    Some(IdentityRewrite::Const(splat_lit(dst_el, max as i64), vec![a, b]))
                }
                Binary::Minimum if int_val(b) == Some(max) => Some(IdentityRewrite::Forward(a, vec![b])),
                Binary::Minimum if int_val(a) == Some(max) => Some(IdentityRewrite::Forward(b, vec![a])),
                Binary::Minimum if int_val(a) == Some(min) || int_val(b) == Some(min) => {
                    Some(IdentityRewrite::Const(splat_lit(dst_el, min as i64), vec![a, b]))
                }
                Binary::And | Binary::Or | Binary::Maximum | Binary::Minimum if a == b => {
                    Some(IdentityRewrite::Forward(a, Vec::new()))
                }
                Binary::Subtract | Binary::Xor | Binary::Remainder if a == b => {
                    Some(IdentityRewrite::Const(splat_lit(dst_el, 0), vec![a]))
                }
                _ => None,
            }
        }
        (Op::Binary(op), &[a, b]) if dst_el == Element::Pred => {
            let is_not_pair = unaries.get(&b) == Some(&(Unary::Not, a)) || unaries.get(&a) == Some(&(Unary::Not, b));
            match op {
                Binary::And | Binary::Minimum if bool_val(b) == Some(true) => {
                    Some(IdentityRewrite::Forward(a, vec![b]))
                }
                Binary::And | Binary::Minimum if bool_val(a) == Some(true) => {
                    Some(IdentityRewrite::Forward(b, vec![a]))
                }
                Binary::And | Binary::Minimum
                    if bool_val(a) == Some(false) || bool_val(b) == Some(false) || is_not_pair =>
                {
                    Some(IdentityRewrite::Const(splat_lit(Element::Pred, 0), vec![a, b]))
                }
                // For signed `x >= 0`, `Sign(x) != +1` holds iff `x == 0`, which implies both `x == 0`
                // and `Remainder(x, d) == 0`. Collapses JAX `floor_divide(nonneg, pos)` -> `Divide`
                // and `mod(nonneg, pos)` -> `Remainder` across KV-cache and MoE indexing.
                Binary::And if {
                    let is_zero_contradiction = |p: Value, q: Value| -> bool {
                        let Some(&(lhs_p, 1)) = ne_preds.get(&p) else { return false };
                        let Some(&(Unary::Sign, x)) = unaries.get(&lhs_p) else { return false };
                        if !nonneg.contains(&x) {
                            return false;
                        }
                        let Some(&(r, 0)) = ne_preds.get(&q) else { return false };
                        r == x || rems.get(&r) == Some(&x)
                    };
                    is_zero_contradiction(a, b) || is_zero_contradiction(b, a)
                } =>
                {
                    Some(IdentityRewrite::Const(splat_lit(Element::Pred, 0), vec![a, b]))
                }
                Binary::Or | Binary::Maximum | Binary::Xor if bool_val(b) == Some(false) => {
                    Some(IdentityRewrite::Forward(a, vec![b]))
                }
                Binary::Or | Binary::Maximum | Binary::Xor if bool_val(a) == Some(false) => {
                    Some(IdentityRewrite::Forward(b, vec![a]))
                }
                Binary::Or | Binary::Maximum
                    if bool_val(a) == Some(true) || bool_val(b) == Some(true) || is_not_pair =>
                {
                    Some(IdentityRewrite::Const(splat_lit(Element::Pred, 1), vec![a, b]))
                }
                Binary::Xor if is_not_pair => Some(IdentityRewrite::Const(splat_lit(Element::Pred, 1), vec![a, b])),
                Binary::Xor if bool_val(b) == Some(true) => Some(not_of(a, vec![b])),
                Binary::Xor if bool_val(a) == Some(true) => Some(not_of(b, vec![a])),
                Binary::And | Binary::Or | Binary::Maximum | Binary::Minimum if a == b => {
                    Some(IdentityRewrite::Forward(a, Vec::new()))
                }
                Binary::Xor if a == b => Some(IdentityRewrite::Const(splat_lit(Element::Pred, 0), vec![a])),
                _ => None,
            }
        }
        (Op::Binary(op), &[a, b])
            if dst_el.class() == Class::Float && !bit_observed.contains(&dst) =>
        {
            match op {
                Binary::Multiply if float_is_one(b) => Some(IdentityRewrite::Forward(a, vec![b])),
                Binary::Multiply if float_is_one(a) => Some(IdentityRewrite::Forward(b, vec![a])),
                Binary::Divide if float_is_one(b) => Some(IdentityRewrite::Forward(a, vec![b])),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Emits the reshape-then-broadcast sequence equivalent to `Op::Gather` when [`projection`] matched.
/// Pushes any rank-reducing `Op::Reshape` into `nodes` and returns `(final_op, final_operand)`.
pub(crate) fn project_gather(
    values: &mut Vec<Shape>,
    source: Value,
    target_dims: &[u64],
    dims: Vec<usize>,
    nodes: &mut Vec<Node>,
) -> (Op, Value) {
    let source_shape = values[source].clone();
    if dims.iter().copied().eq(0..target_dims.len()) {
        return (Op::Reshape, source);
    }
    let operand = if dims.len() != source_shape.dims.len() {
        let shape = Shape {
            element: source_shape.element,
            dims: dims.iter().map(|&d| target_dims[d]).collect(),
        };
        values.push(shape);
        let reduced = values.len() - 1;
        nodes.push(Node { op: Op::Reshape, operands: vec![source], results: vec![reduced], captures: Vec::new() });
        reduced
    } else {
        source
    };
    (Op::Broadcast { dims }, operand)
}

/// One pullback step for `Gather(val, starts)` through a same-region pure producer.
enum PullStep {
    Constant(Literal),
    Project(Value, Vec<usize>),
    Broadcast(Value, Gather),
    Pointwise(Node),
    Leaf,
}

type GatherMemo = HashMap<(Value, Gather, Value, Vec<u64>), (Value, bool)>;

/// Classifies whether `node` can be recorded for bit-exact `Gather` pullback within one barrier region.
fn is_gather_pullback_def(
    program: &Program,
    node: &Node,
    hosted: &HashSet<Value>,
    protected: &HashSet<Value>,
) -> bool {
    let [dst] = node.results[..] else { return false };
    if !node.captures.is_empty()
        || hosted.contains(&dst)
        || protected.contains(&dst)
        || program.is_no_fusion(node)
    {
        return false;
    }
    match &node.op {
        Op::Constant(lit) => lit.splat,
        Op::Broadcast { .. } => node.operands.len() == 1,
        op if is_pointwise(op) => {
            let dst_dims = &program.values[dst].dims;
            !node.operands.is_empty()
                && node
                    .operands
                    .iter()
                    .all(|&op| !hosted.contains(&op) && program.values[op].dims == *dst_dims)
        }
        _ => false,
    }
}

fn gather_pullback_step(
    val: Value,
    gather: &Gather,
    dst_shape: &Shape,
    values: &[Shape],
    defs: &HashMap<Value, Node>,
    hosted: &HashSet<Value>,
) -> PullStep {
    if let Some(dims) = projection(gather, &values[val], dst_shape) {
        return PullStep::Project(val, dims);
    }
    let Some(def) = defs.get(&val) else {
        return PullStep::Leaf;
    };
    match &def.op {
        Op::Constant(lit) => PullStep::Constant(lit.clone()),
        Op::Broadcast { dims } => {
            let inner = def.operands[0];
            let inner_shape = &values[inner];
            if hosted.contains(&inner) || inner_shape.count() == 0 {
                return PullStep::Leaf;
            }
            let mut next_from = Vec::with_capacity(inner_shape.dims.len());
            for (k, &dim) in dims.iter().enumerate() {
                if inner_shape.dims[k] == 1 {
                    next_from.push(Along { start: None, at: None, size: 1 });
                } else {
                    next_from.push(gather.from[dim]);
                }
            }
            let next_g = Gather { from: next_from, starts: gather.starts.clone() };
            if let Some(pdims) = projection(&next_g, inner_shape, dst_shape) {
                PullStep::Project(inner, pdims)
            } else {
                PullStep::Broadcast(inner, next_g)
            }
        }
        _ => PullStep::Pointwise(def.clone()),
    }
}

/// Whether lowering `gather` on `source` actually reads its `starts` operand (`fuse.rs:478-485`):
/// only axes with a dynamic start and a slice smaller than the source extent request an index.
fn gather_reads_starts(gather: &Gather, source: &Shape) -> bool {
    gather
        .from
        .iter()
        .zip(&source.dims)
        .any(|(part, &extent)| part.start.is_some() && part.size < extent)
}

/// Pulls a shrinking `Op::Gather(src, starts) -> dst` back through same-region pointwise ops,
/// `Broadcast`, and splat constants when the projected gather frontier reads at most half as many
/// bytes as `src`, OR pulls a non-shrinking `Op::Gather` back through a pure widening `Op::Convert`
/// chain (`inner.element.bytes() < src.element.bytes()`, strictly cutting gather read bytes and
/// avoiding a widened intermediate buffer), preserving exact operand order, element types, and
/// non-elidable `starts` edges.
#[allow(clippy::too_many_arguments)]
fn pull_back_gather(
    program: &mut Program,
    gather: &Gather,
    src: Value,
    starts: Value,
    dst: Value,
    defs: &HashMap<Value, Node>,
    hosted: &HashSet<Value>,
    order_dependent: &mut HashSet<Value>,
    known: &mut HashMap<Value, Literal>,
    memo: &mut GatherMemo,
    kept: &mut Vec<Node>,
) -> Option<Value> {
    if hosted.contains(&dst) || hosted.contains(&src) || hosted.contains(&starts) || !defs.contains_key(&src) {
        return None;
    }
    let src_shape = &program.values[src];
    let dst_shape = program.values[dst].clone();
    let (src_count, dst_count) = (src_shape.count(), dst_shape.count());
    if src_count == 0 || dst_count == 0 {
        return None;
    }
    let src_bytes = src_shape.bytes();
    let src_elem_bytes = src_shape.element.bytes();
    let dst_dims = dst_shape.dims.clone();
    let shrinking = dst_count < src_count;

    // Pass 1: iterative frontier walk to measure projected gather bytes and `starts` retention.
    // For non-shrinking gathers (`dst_count >= src_count`), only pure widening `Op::Convert`
    // chains (strictly reducing element byte width with zero multi-operand arithmetic duplication)
    // are pulled through.
    let mut visited: HashSet<(Value, Gather)> = HashSet::new();
    let mut stack: Vec<(Value, Gather)> = vec![(src, gather.clone())];
    let mut frontier_bytes = 0usize;
    let mut leaf_count = 0usize;
    let mut uses_starts = false;
    let mut pulled_any = false;
    while let Some((val, g)) = stack.pop() {
        if !visited.insert((val, g.clone())) {
            continue;
        }
        if let Some(&(_, used)) = memo.get(&(val, g.clone(), starts, dst_dims.clone())) {
            if !shrinking {
                return None;
            }
            uses_starts |= used;
            pulled_any = true;
            continue;
        }
        match gather_pullback_step(val, &g, &dst_shape, &program.values, defs, hosted) {
            PullStep::Constant(_) | PullStep::Project(_, _) => {
                if !shrinking {
                    return None;
                }
                pulled_any = true;
            }
            PullStep::Broadcast(inner, next_g) => {
                if !shrinking {
                    return None;
                }
                pulled_any = true;
                stack.push((inner, next_g));
            }
            PullStep::Pointwise(def) => {
                if !shrinking {
                    if !matches!(def.op, Op::Convert) || def.operands.len() != 1 {
                        return None;
                    }
                    let inner = def.operands[0];
                    if program.values[inner].element.bytes() >= program.values[val].element.bytes() {
                        return None;
                    }
                }
                pulled_any = true;
                for &op in &def.operands {
                    stack.push((op, g.clone()));
                }
            }
            PullStep::Leaf => {
                leaf_count += 1;
                uses_starts |= gather_reads_starts(&g, &program.values[val]);
                frontier_bytes =
                    frontier_bytes.saturating_add(dst_count.saturating_mul(program.values[val].element.bytes()));
            }
        }
    }
    if !pulled_any {
        return None;
    }
    if shrinking {
        if frontier_bytes.saturating_mul(2) > src_bytes {
            return None;
        }
    } else if leaf_count != 1 || frontier_bytes >= dst_count.saturating_mul(src_elem_bytes) {
        return None;
    }
    if !uses_starts && order_dependent.contains(&starts) {
        return None;
    }

    // Pass 2: post-order iterative emission sharing `memo` across the barrier region.
    let emitted_start = kept.len();
    let mut emit_stack: Vec<(Value, Gather, bool)> = vec![(src, gather.clone(), false)];
    while let Some((val, g, expanded)) = emit_stack.pop() {
        let mkey = (val, g.clone(), starts, dst_dims.clone());
        if memo.contains_key(&mkey) {
            continue;
        }
        if !expanded {
            match gather_pullback_step(val, &g, &dst_shape, &program.values, defs, hosted) {
                PullStep::Constant(lit) => {
                    let el = program.values[val].element;
                    program.values.push(Shape { element: el, dims: dst_dims.clone() });
                    let v = program.values.len() - 1;
                    known.insert(v, lit.clone());
                    kept.push(constant(v, lit));
                    memo.insert(mkey, (v, false));
                }
                PullStep::Project(inner, pdims) => {
                    let el = program.values[inner].element;
                    let (op, operand) = project_gather(&mut program.values, inner, &dst_dims, pdims, kept);
                    program.values.push(Shape { element: el, dims: dst_dims.clone() });
                    let v = program.values.len() - 1;
                    kept.push(Node { op, operands: vec![operand], results: vec![v], captures: Vec::new() });
                    memo.insert(mkey, (v, false));
                }
                PullStep::Leaf => {
                    let reads_starts = gather_reads_starts(&g, &program.values[val]);
                    let el = program.values[val].element;
                    program.values.push(Shape { element: el, dims: dst_dims.clone() });
                    let v = program.values.len() - 1;
                    kept.push(Node { op: Op::Gather(g), operands: vec![val, starts], results: vec![v], captures: Vec::new() });
                    memo.insert(mkey, (v, reads_starts));
                }
                PullStep::Broadcast(inner, next_g) => {
                    emit_stack.push((val, g, true));
                    emit_stack.push((inner, next_g, false));
                }
                PullStep::Pointwise(def) => {
                    emit_stack.push((val, g.clone(), true));
                    for &op in def.operands.iter().rev() {
                        emit_stack.push((op, g.clone(), false));
                    }
                }
            }
        } else {
            match gather_pullback_step(val, &g, &dst_shape, &program.values, defs, hosted) {
                PullStep::Broadcast(inner, next_g) => {
                    let &(inner_res, used) = &memo[&(inner, next_g, starts, dst_dims.clone())];
                    memo.insert(mkey, (inner_res, used));
                }
                PullStep::Pointwise(def) => {
                    let mut new_ops = Vec::with_capacity(def.operands.len());
                    let mut used = false;
                    for &op in &def.operands {
                        let &(op_res, op_used) = &memo[&(op, g.clone(), starts, dst_dims.clone())];
                        new_ops.push(op_res);
                        used |= op_used;
                    }
                    let el = program.values[val].element;
                    program.values.push(Shape { element: el, dims: dst_dims.clone() });
                    let v = program.values.len() - 1;
                    kept.push(Node { op: def.op, operands: new_ops, results: vec![v], captures: Vec::new() });
                    memo.insert(mkey, (v, used));
                }
                _ => unreachable!("only Broadcast and Pointwise push expanded frames"),
            }
        }
    }
    for emitted in &kept[emitted_start..] {
        mark_order_dependent(emitted, order_dependent);
    }
    let pulled = memo[&(src, gather.clone(), starts, dst_dims)].0;
    if order_dependent.contains(&dst) {
        order_dependent.insert(pulled);
    }
    Some(pulled)
}

/// Rewrites `Op::Gather(Op::Concatenate { dim: d, operands: [data, splat] }, starts)` (such as
/// sentinel-padded MoE gather tables `concat([X, zeros])[idx]`) into
/// `Select(idx_coord < data.dims[d], Gather(data, starts), splat)` when gathering a single slice
/// (`size == 1`) along `d`, preserving exact StableHLO clamping for negative and out-of-bounds
/// indices while eliminating the `[N + pad, ...]` concatenate copy and enabling downstream
/// widening-`Convert` pullback and predicated `@%p ld.global` loads.
#[allow(clippy::too_many_arguments)]
fn rewrite_gather_concat_splat(
    program: &mut Program,
    gather: &Gather,
    src: Value,
    starts: Value,
    dst: Value,
    concat_splats: &HashMap<Value, (usize, Value, Literal)>,
    gather_defs: &HashMap<Value, Node>,
    hosted: &HashSet<Value>,
    order_dependent: &mut HashSet<Value>,
    known: &mut HashMap<Value, Literal>,
    gather_memo: &mut GatherMemo,
    kept: &mut Vec<Node>,
) -> Option<Value> {
    if hosted.contains(&dst) || hosted.contains(&src) || hosted.contains(&starts) {
        return None;
    }
    let &(concat_dim, data_val, ref fill_lit) = concat_splats.get(&src)?;
    if hosted.contains(&data_val) {
        return None;
    }
    let part = gather.from.get(concat_dim)?;
    let coord_k = part.start?;
    if part.size != 1 {
        return None;
    }
    let data_dims = &program.values[data_val].dims;
    let a_ext = *data_dims.get(concat_dim)?;
    if a_ext == 0 {
        return None;
    }
    let starts_shape = program.values[starts].clone();
    let dst_shape = program.values[dst].clone();
    if starts_shape.count() == 0 || dst_shape.count() == 0 {
        return None;
    }
    let starts_el = starts_shape.element;
    let max_int = starts_el.most()?;
    let limit_i64 = i64::try_from(a_ext).ok()?;
    let fill_lit = fill_lit.clone();

    let mut iv_dim: Option<usize> = None;
    let mut mapped_dims: Vec<usize> = Vec::new();
    let mut seen_out: HashSet<usize> = HashSet::new();
    if gather.starts.len() > starts_shape.dims.len() {
        return None;
    }
    for (s_dim, mapped) in gather.starts.iter().enumerate() {
        match *mapped {
            None => {
                if iv_dim.is_some() || coord_k >= starts_shape.dims[s_dim] as usize {
                    return None;
                }
                iv_dim = Some(s_dim);
            }
            Some(out_dim) => {
                if !seen_out.insert(out_dim)
                    || dst_shape.dims.get(out_dim).copied() != Some(starts_shape.dims[s_dim])
                {
                    return None;
                }
                mapped_dims.push(out_dim);
            }
        }
    }
    if gather.starts.len() < starts_shape.dims.len() {
        if starts_shape.dims.len() == gather.starts.len() + 1
            && iv_dim.is_none()
            && starts_shape.dims[gather.starts.len()] == 1
            && coord_k == 0
        {
            iv_dim = Some(gather.starts.len());
        } else {
            return None;
        }
    }
    if iv_dim.is_none() && coord_k != 0 {
        return None;
    }

    let emitted_start = kept.len();
    // If every representable value of `starts_el` is strictly `< a_ext`, the trailing splat slice
    // is unreachable and `Gather(Concat([data, splat]), starts)` reduces to `Gather(data, starts)`.
    if i128::from(a_ext) > max_int {
        if !gather_reads_starts(gather, &program.values[data_val]) && order_dependent.contains(&starts) {
            return None;
        }
        if let Some(pulled) = pull_back_gather(
            program, gather, data_val, starts, dst, gather_defs, hosted, order_dependent, known, gather_memo, kept,
        ) {
            return Some(pulled);
        }
        program.values.push(dst_shape);
        let g_val = program.values.len() - 1;
        kept.push(Node {
            op: Op::Gather(gather.clone()),
            operands: vec![data_val, starts],
            results: vec![g_val],
            captures: Vec::new(),
        });
        for node in &kept[emitted_start..] {
            mark_order_dependent(node, order_dependent);
        }
        if order_dependent.contains(&dst) {
            order_dependent.insert(g_val);
        }
        return Some(g_val);
    }

    // 1. Extract the index coordinate `coord_k` from `starts` and broadcast to `dst`.
    let mut idx_val = starts;
    if let Some(iv) = iv_dim {
        if starts_shape.dims[iv] > 1 {
            let mut slice_start = vec![0u64; starts_shape.dims.len()];
            slice_start[iv] = coord_k as u64;
            let mut slice_dims = starts_shape.dims.clone();
            slice_dims[iv] = 1;
            program.values.push(Shape { element: starts_el, dims: slice_dims });
            let sl = program.values.len() - 1;
            kept.push(Node {
                op: Op::Slice { start: slice_start, stride: vec![1; starts_shape.dims.len()] },
                operands: vec![idx_val],
                results: vec![sl],
                captures: Vec::new(),
            });
            idx_val = sl;
        }
        let reshaped_dims: Vec<u64> = starts_shape
            .dims
            .iter()
            .enumerate()
            .filter_map(|(d, &ext)| (d != iv).then_some(ext))
            .collect();
        program.values.push(Shape { element: starts_el, dims: reshaped_dims });
        let rs = program.values.len() - 1;
        kept.push(Node { op: Op::Reshape, operands: vec![idx_val], results: vec![rs], captures: Vec::new() });
        idx_val = rs;
    }
    let needs_bcast = program.values[idx_val].dims != dst_shape.dims
        || !mapped_dims.iter().copied().eq(0..dst_shape.dims.len());
    let idx_bcast = if needs_bcast {
        program.values.push(Shape { element: starts_el, dims: dst_shape.dims.clone() });
        let bc = program.values.len() - 1;
        kept.push(Node {
            op: Op::Broadcast { dims: mapped_dims },
            operands: vec![idx_val],
            results: vec![bc],
            captures: Vec::new(),
        });
        bc
    } else {
        idx_val
    };

    // 2. Compare `idx_bcast < a_ext` (signed `<` keeps negative indices clamped to `data[0]`).
    let lim_lit = splat_lit(starts_el, limit_i64);
    program.values.push(Shape { element: starts_el, dims: dst_shape.dims.clone() });
    let lim_val = program.values.len() - 1;
    known.insert(lim_val, lim_lit.clone());
    kept.push(constant(lim_val, lim_lit));

    program.values.push(Shape { element: Element::Pred, dims: dst_shape.dims.clone() });
    let in_bounds = program.values.len() - 1;
    kept.push(Node {
        op: Op::Compare(Compare::Lt),
        operands: vec![idx_bcast, lim_val],
        results: vec![in_bounds],
        captures: Vec::new(),
    });

    // 3. Gather directly from `data_val` (immediately pulling through any widening `Convert`),
    //    then select `fill_lit` where `!(idx < a_ext)`.
    let gathered_a = if let Some(pulled) = pull_back_gather(
        program, gather, data_val, starts, dst, gather_defs, hosted, order_dependent, known, gather_memo, kept,
    ) {
        pulled
    } else {
        program.values.push(dst_shape.clone());
        let g_val = program.values.len() - 1;
        kept.push(Node {
            op: Op::Gather(gather.clone()),
            operands: vec![data_val, starts],
            results: vec![g_val],
            captures: Vec::new(),
        });
        g_val
    };

    program.values.push(dst_shape.clone());
    let fill_val = program.values.len() - 1;
    known.insert(fill_val, fill_lit.clone());
    kept.push(constant(fill_val, fill_lit));

    program.values.push(dst_shape);
    let out_val = program.values.len() - 1;
    kept.push(Node {
        op: Op::Select,
        operands: vec![in_bounds, gathered_a, fill_val],
        results: vec![out_val],
        captures: Vec::new(),
    });
    for node in &kept[emitted_start..] {
        mark_order_dependent(node, order_dependent);
    }
    if order_dependent.contains(&dst) {
        order_dependent.insert(out_val);
    }
    Some(out_val)
}

/// Values in `body` whose raw float NaN payload bits can be observed (through `Bitcast`,
/// `Order`, `body.results`, captures, barriers, control flow, or opaque/non-product ops).
/// Only provably payload-blind sinks (`Dot`, `Grouped`, product composites, `Compare`,
/// `IsFinite`) stop observation; every other value-producing op propagates it backward.
fn bit_observed_values(nodes: &[Node], results: &[Value]) -> HashSet<Value> {
    let mut observed: HashSet<Value> = results.iter().copied().collect();
    for node in nodes {
        observed.extend(&node.captures);
    }
    for node in nodes.iter().rev() {
        match &node.op {
            Op::Dot(_) | Op::Grouped(_) | Op::Compare(_) | Op::Unary(Unary::IsFinite) => continue,
            Op::Composite(_) if crate::kernel::product(&node.op) => continue,
            Op::Bitcast | Op::Order(_) => observed.extend(&node.operands),
            op if is_each(op)
                || matches!(op, Op::Same | Op::Gather(_) | Op::Concatenate { .. } | Op::Pad { .. }) =>
            {
                if node.results.iter().any(|r| observed.contains(r)) {
                    observed.extend(&node.operands);
                }
            }
            _ => observed.extend(&node.operands),
        }
    }
    observed
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SliceRelation {
    Disjoint,
    Contained,
    Partial,
}

/// Classifies a static `Slice(out_dims, start, stride)` against a constant-offset `DUS` update
/// at `u_start` of shape `upd_dims`.
fn slice_vs_update(
    out_dims: &[u64],
    start: &[u64],
    stride: &[u64],
    u_start: &[u64],
    upd_dims: &[u64],
) -> SliceRelation {
    if out_dims.contains(&0) {
        return SliceRelation::Partial;
    }
    if upd_dims.contains(&0) {
        return SliceRelation::Disjoint;
    }
    let mut contained = true;
    for d in 0..out_dims.len() {
        let Some(s_hi) = (out_dims[d] - 1)
            .checked_mul(stride[d])
            .and_then(|span| start[d].checked_add(span))
            .and_then(|last| last.checked_add(1))
        else {
            return SliceRelation::Partial;
        };
        let s_lo = start[d];
        let u_lo = u_start[d];
        let u_hi = u_lo + upd_dims[d];
        if s_hi <= u_lo || s_lo >= u_hi {
            return SliceRelation::Disjoint;
        }
        if s_lo < u_lo || s_hi > u_hi {
            contained = false;
        }
    }
    if contained { SliceRelation::Contained } else { SliceRelation::Partial }
}

/// Number of identical leading dimensions shared by an element-preserving `Op::Reshape`.
fn prefix_reshape_len(src: &Shape, dst: &Shape) -> usize {
    if src.element != dst.element {
        return 0;
    }
    src.dims.iter().zip(&dst.dims).take_while(|(a, b)| a == b).count()
}

type SliceSpec = (Vec<u64>, Vec<u64>, Vec<u64>);

enum SliceConsumer {
    Slice(SliceSpec),
    Reverse { dst: Value, dims: Vec<usize> },
    PrefixReshape { dst: Value, prefix: usize },
}

/// Lifts a static slice `(out_dims, start, stride)` backward through `Op::Reverse { dims: rev_dims }`
/// when every reversed dimension has unit slice extent (`out_dims[d] == 1`).
fn lift_slice_through_reverse(
    (out_dims, start, stride): (&[u64], &[u64], &[u64]),
    src_dims: &[u64],
    rev_dims: &[usize],
) -> Option<SliceSpec> {
    if rev_dims.iter().any(|&d| out_dims[d] != 1) {
        return None;
    }
    let mut next_start = start.to_vec();
    for &d in rev_dims {
        next_start[d] = src_dims[d].checked_sub(1)?.checked_sub(next_start[d])?;
    }
    Some((out_dims.to_vec(), next_start, stride.to_vec()))
}

/// Lifts a static slice `(out_dims, start, stride)` backward through an element-preserving
/// `Op::Reshape` whose first `k` dimensions match `src_dims`, when all trailing dimensions `k..`
/// are sliced in full with unit stride.
fn lift_slice_through_prefix_reshape(
    (out_dims, start, stride): (&[u64], &[u64], &[u64]),
    dst_dims: &[u64],
    src_dims: &[u64],
    k: usize,
) -> Option<SliceSpec> {
    if (k..dst_dims.len()).any(|d| start[d] != 0 || stride[d] != 1 || out_dims[d] != dst_dims[d]) {
        return None;
    }
    let mut next_dims = Vec::with_capacity(src_dims.len());
    next_dims.extend_from_slice(&out_dims[..k]);
    next_dims.extend_from_slice(&src_dims[k..]);
    let mut next_start = Vec::with_capacity(src_dims.len());
    next_start.extend_from_slice(&start[..k]);
    next_start.resize(src_dims.len(), 0);
    let mut next_stride = Vec::with_capacity(src_dims.len());
    next_stride.extend_from_slice(&stride[..k]);
    next_stride.resize(src_dims.len(), 1);
    Some((next_dims, next_start, next_stride))
}

/// Collects every leaf slice consumer of `val` (through `Op::Reverse` and prefix-preserving
/// `Op::Reshape`) transformed back into `val`'s coordinate space. Returns `false` if any use of
/// `val` or its wrappers escapes, is non-slice, slices across reshaped trailing dims, or reverses
/// a non-unit sliced dim.
fn all_leaf_slices(
    program: &Program,
    val: Value,
    consumers_of: &HashMap<Value, Vec<SliceConsumer>>,
    total_uses: &HashMap<Value, usize>,
    live_non_slice: &HashSet<Value>,
    leaves: &mut Vec<SliceSpec>,
) -> bool {
    if live_non_slice.contains(&val) {
        return false;
    }
    let uses = total_uses.get(&val).copied().unwrap_or(0);
    let Some(list) = consumers_of.get(&val) else {
        return uses == 0;
    };
    if list.len() != uses {
        return false;
    }
    let src_dims = &program.values[val].dims;
    for consumer in list {
        match consumer {
            SliceConsumer::Slice(spec) => leaves.push(spec.clone()),
            SliceConsumer::Reverse { dst, dims } => {
                let mut child = Vec::new();
                if !all_leaf_slices(program, *dst, consumers_of, total_uses, live_non_slice, &mut child) {
                    return false;
                }
                for (od, st, sr) in &child {
                    let Some(lifted) = lift_slice_through_reverse((od, st, sr), src_dims, dims) else {
                        return false;
                    };
                    leaves.push(lifted);
                }
            }
            SliceConsumer::PrefixReshape { dst, prefix } => {
                let dst_dims = &program.values[*dst].dims;
                let mut child = Vec::new();
                if !all_leaf_slices(program, *dst, consumers_of, total_uses, live_non_slice, &mut child) {
                    return false;
                }
                for (od, st, sr) in &child {
                    let Some(lifted) = lift_slice_through_prefix_reshape((od, st, sr), dst_dims, src_dims, *prefix)
                    else {
                        return false;
                    };
                    leaves.push(lifted);
                }
            }
        }
    }
    true
}

/// If `root` is a pure disjoint full-coverage dim-0 bank (`DynamicUpdateSlice` chain over an
/// order-independent seed, or dim-0 `Concatenate` of device slices with no order-dependent empty
/// operands), returns its constituent `(piece, start)` entries ordered by `start[0]`.
fn collect_full_coverage_bank(
    program: &Program,
    root: Value,
    duses: &HashMap<Value, (Value, Value, Vec<u64>)>,
    concats: &HashMap<Value, (usize, Vec<Value>)>,
    hosted: &HashSet<Value>,
    order_dependent: &HashSet<Value>,
) -> Option<Vec<(Value, Vec<u64>)>> {
    let bank_dims = &program.values[root].dims;
    if bank_dims.is_empty() || bank_dims.contains(&0) {
        return None;
    }
    if let Some((0, operands)) = concats.get(&root) {
        let mut pieces = Vec::with_capacity(operands.len());
        let mut offset = 0u64;
        for &op in operands {
            let op_dims = &program.values[op].dims;
            if op_dims.contains(&0) {
                if order_dependent.contains(&op) {
                    return None;
                }
                continue;
            }
            if hosted.contains(&op) || op_dims.len() != bank_dims.len() || op_dims[1..] != bank_dims[1..] {
                return None;
            }
            let mut start = vec![0u64; bank_dims.len()];
            start[0] = offset;
            offset = offset.checked_add(op_dims[0])?;
            pieces.push((op, start));
        }
        return (!pieces.is_empty() && offset == bank_dims[0]).then_some(pieces);
    }
    let mut cur = root;
    let mut pieces: Vec<(u64, u64, Value, Vec<u64>)> = Vec::new();
    while let Some((old, upd, u_start)) = duses.get(&cur) {
        let (old, upd) = (*old, *upd);
        let upd_dims = &program.values[upd].dims;
        if hosted.contains(&upd)
            || upd_dims.contains(&0)
            || upd_dims.len() != bank_dims.len()
            || upd_dims[1..] != bank_dims[1..]
            || u_start[1..].iter().any(|&s| s != 0)
        {
            return None;
        }
        let lo = u_start[0];
        let hi = lo.checked_add(upd_dims[0])?;
        pieces.push((lo, hi, upd, u_start.clone()));
        cur = old;
    }
    if pieces.is_empty() || order_dependent.contains(&cur) {
        return None;
    }
    pieces.sort_unstable_by_key(|&(lo, _, _, _)| lo);
    let mut next = 0u64;
    for &(lo, hi, _, _) in &pieces {
        if lo != next {
            return None;
        }
        next = hi;
    }
    if next != bank_dims[0] {
        return None;
    }
    Some(pieces.into_iter().map(|(_, _, upd, start)| (upd, start)).collect())
}

/// Folds and joins what `program`, which is as `flat` has it, computes.
pub(crate) fn simplify(program: &mut Program) -> Result<(), Error> {
    simplify_preserving(program, &HashSet::new())
}

fn is_scalar_index_or_pred(shape: &Shape) -> bool {
    shape.dims.is_empty() && (shape.element.is_integer() || shape.element == Element::Pred)
}

fn is_const_foldable_scalar_op(op: &Op) -> bool {
    matches!(
        op,
        Op::Unary(_) | Op::Binary(_) | Op::Compare(_) | Op::Select | Op::Convert | Op::Reshape
    )
}

fn eval_scalar_literal(
    program: &Program,
    node: &Node,
    known: &HashMap<Value, Literal>,
) -> Result<Option<(Value, Literal)>, Error> {
    if let (Op::Constant(lit), [dst]) = (&node.op, &node.results[..])
        && is_scalar_index_or_pred(&program.values[*dst])
    {
        return Ok(Some((*dst, lit.clone())));
    }
    if let [dst] = &node.results[..]
        && is_const_foldable_scalar_op(&node.op)
        && is_scalar_index_or_pred(&program.values[*dst])
        && node.operands.iter().all(|o| known.contains_key(o))
        && let Some(mut lits) = folded(program, node, known)?
        && lits.len() == 1
    {
        return Ok(Some((*dst, lits.remove(0))));
    }
    Ok(None)
}

fn while_condition_is_const_false(
    program: &Program,
    condition: usize,
    operands: &[Value],
    captures: &[Value],
    pre_known: &HashMap<Value, Literal>,
) -> Result<bool, Error> {
    let cond = &program.bodies[condition];
    if cond.args.len() != operands.len() || cond.results.len() != 1 {
        return Ok(false);
    }
    let has_effect = cond.nodes.iter().any(|n| {
        matches!(
            n.op,
            Op::Exchange(_)
                | Op::Send { .. }
                | Op::Recv { .. }
                | Op::CustomCall(_)
                | Op::While { .. }
                | Op::Case { .. }
                | Op::Call { .. }
                | Op::Manual { .. }
                | Op::Unknown(_)
        )
    });
    if has_effect {
        return Ok(false);
    }
    let mut local_known: HashMap<Value, Literal> = HashMap::new();
    for (&arg, &op) in cond.args.iter().zip(operands) {
        if let Some(lit) = pre_known.get(&op) {
            local_known.insert(arg, lit.clone());
        }
    }
    for &cap in captures {
        if let Some(lit) = pre_known.get(&cap) {
            local_known.insert(cap, lit.clone());
        }
    }
    for node in &cond.nodes {
        if let Some((dst, lit)) = eval_scalar_literal(program, node, &local_known)? {
            local_known.insert(dst, lit);
        }
    }
    let pred = cond.results[0];
    Ok(program.values[pred].element == Element::Pred
        && program.values[pred].dims.is_empty()
        && local_known.get(&pred).is_some_and(|lit| lit.bytes.first() == Some(&0)))
}

/// Folds statically decided `Op::Case` (1-arm or compile-time constant scalar selector, matching
/// `eval.rs` clamping semantics bit-for-bit) by inlining the chosen arm into the enclosing body
/// and eliminates compile-time-false `Op::While` loops, pruning dead branches, their workspace,
/// and any dead-arm `Control::Host` splits before fusion and placement.
fn fold_constant_control_flow(
    program: &mut Program,
    protected: &HashSet<Value>,
) -> Result<(), Error> {
    let has_control = program.bodies.iter().any(|b| {
        b.nodes
            .iter()
            .any(|n| matches!(n.op, Op::Case { .. } | Op::While { .. }))
    });
    if !has_control {
        return Ok(());
    }
    let mut pre_known: HashMap<Value, Literal> = HashMap::new();
    let mut same: HashMap<Value, Value> = HashMap::new();
    let mut copier: Option<crate::flat::Copier> = None;
    let mut any_folded = false;

    let mut body = 0usize;
    while body < program.bodies.len() {
        let mut pending: VecDeque<Node> = std::mem::take(&mut program.bodies[body].nodes).into();
        let mut kept: Vec<Node> = Vec::with_capacity(pending.len());
        while let Some(mut node) = pending.pop_front() {
            if !same.is_empty() {
                for v in node.operands.iter_mut().chain(&mut node.captures) {
                    *v = resolve_same(&same, *v);
                }
            }
            if let Some((dst, lit)) = eval_scalar_literal(program, &node, &pre_known)? {
                pre_known.insert(dst, lit);
            }
            let protect_hit = node.results.iter().any(|v| protected.contains(v));
            if !protect_hit
                && let Op::Case { ref bodies } = node.op
                && !bodies.is_empty()
            {
                let chosen_idx = if bodies.len() == 1 {
                    Some(0usize)
                } else if node.operands.len() == 1
                    && let Some(lit) = pre_known.get(&node.operands[0])
                {
                    let raw = Number::read(program.values[node.operands[0]].element, &lit.bytes).int();
                    let last = bodies.len() - 1;
                    Some(usize::try_from(raw).map_or(last, |i| i.min(last)))
                } else {
                    None
                };
                if let Some(idx) = chosen_idx {
                    let arm_body = bodies[idx];
                    let arm_ok = program.bodies[arm_body].args.is_empty()
                        && program.bodies[arm_body].results.len() == node.results.len();
                    if arm_ok {
                        let arm_nodes = program.bodies[arm_body].nodes.clone();
                        let arm_results = program.bodies[arm_body].results.clone();
                        let force_no_fusion = program.is_no_fusion(&node);
                        let c = copier.get_or_insert_with(|| crate::flat::Copier::new(program));
                        let copied = c.copy_with(program, &arm_nodes, same.clone(), force_no_fusion);
                        let mut copied_nodes = copied.nodes;
                        if !copied.bodies.is_empty() {
                            crate::program::populate_captures(program, &mut copied_nodes, &copied.bodies);
                        }
                        let mut results_ok = true;
                        let mut mappings: Vec<(Value, Value)> = Vec::with_capacity(node.results.len());
                        for (&outer_res, &arm_res) in node.results.iter().zip(&arm_results) {
                            let mapped = copied
                                .names
                                .get(&arm_res)
                                .copied()
                                .unwrap_or_else(|| resolve_same(&same, arm_res));
                            if program.values[outer_res] != program.values[mapped] {
                                results_ok = false;
                                break;
                            }
                            mappings.push((outer_res, mapped));
                        }
                        if results_ok {
                            for (outer_res, mapped) in mappings {
                                if program.no_fusion.contains(&outer_res) {
                                    program.no_fusion.insert(mapped);
                                }
                                same.insert(outer_res, mapped);
                            }
                            for inlined in copied_nodes.into_iter().rev() {
                                pending.push_front(inlined);
                            }
                            any_folded = true;
                            continue;
                        }
                    }
                }
            }
            if !protect_hit
                && let Op::While { condition, .. } = node.op
                && node.operands.len() == node.results.len()
                && while_condition_is_const_false(
                    program,
                    condition,
                    &node.operands,
                    &node.captures,
                    &pre_known,
                )?
            {
                for (&outer_res, &op_val) in node.results.iter().zip(&node.operands) {
                    if program.no_fusion.contains(&outer_res) {
                        program.no_fusion.insert(op_val);
                    }
                    same.insert(outer_res, op_val);
                }
                any_folded = true;
                continue;
            }
            kept.push(node);
        }
        program.bodies[body].nodes = kept;
        body += 1;
    }

    if any_folded {
        if !same.is_empty() {
            propagate_same_origins(program, &same);
            let all_bodies: Vec<usize> = (0..program.bodies.len()).collect();
            rename(program, &all_bodies, &same);
        }
        program.check_in_place()?;
    }
    Ok(())
}

pub(crate) fn simplify_preserving(program: &mut Program, protected: &HashSet<Value>) -> Result<(), Error> {
    fold_constant_control_flow(program, protected)?;
    let mut hosted = crate::spaces::pinned(program);
    let mut order_dependent = order_dependent_values(program);
    let mut same: HashMap<Value, Value> = HashMap::new();
    let mut known: HashMap<Value, Literal> = HashMap::new();
    let mut nonneg: HashSet<Value> = HashSet::new();
    let mut pre_known: HashMap<Value, Literal> = HashMap::new();
    let mut pure_operands: HashMap<Value, Vec<Value>> = HashMap::new();
    let mut barrier_peers: HashMap<Value, Vec<Value>> = HashMap::new();
    let mut transfers_cache: HashMap<usize, bool> = HashMap::new();
    for body in 0..program.bodies.len() {
        let nodes = std::mem::take(&mut program.bodies[body].nodes);
        // Pre-fold scalar integer and predicate expressions (e.g. `select(i < 0, i + n, i)`) so
        // constant-start `DynamicSlice`s are recognized as static slices before `live_non_slice`.
        for node in &nodes {
            if let Some((dst, lit)) = eval_scalar_literal(program, node, &pre_known)? {
                pre_known.insert(dst, lit);
            }
        }
        // Only resolve `Slice` through `DynamicUpdateSlice` chains (and slice-transparent
        // `Reverse` / prefix-preserving `Reshape` / `Op::Barrier` wrappers) whose results are
        // exclusively consumed by static slices, never escaping via `results`, captures, or
        // non-slice ops. Preserves donated in-place update chains and host-offloaded stacks.
        let mut live_non_slice: HashSet<Value> = program.bodies[body].results.iter().copied().collect();
        let mut total_uses: HashMap<Value, usize> = HashMap::new();
        for &r in &program.bodies[body].results {
            *total_uses.entry(r).or_insert(0) += 1;
        }
        let mut consumers_of: HashMap<Value, Vec<SliceConsumer>> = HashMap::new();
        for node in &nodes {
            for &v in node.operands.iter().chain(&node.captures) {
                *total_uses.entry(v).or_insert(0) += 1;
            }
            live_non_slice.extend(&node.captures);
            match &node.op {
                Op::Slice { start, stride } if node.operands.len() == 1 && node.results.len() == 1 => {
                    let src = node.operands[0];
                    let out_dims = program.values[node.results[0]].dims.clone();
                    consumers_of
                        .entry(src)
                        .or_default()
                        .push(SliceConsumer::Slice((out_dims, start.clone(), stride.clone())));
                }
                Op::DynamicSlice if !node.operands.is_empty() && node.results.len() == 1 => {
                    let src = node.operands[0];
                    let starts = &node.operands[1..];
                    live_non_slice.extend(starts.iter().copied());
                    let out_dims = program.values[node.results[0]].dims.clone();
                    if let Some(start) = clamped_starts(program, src, &out_dims, starts, &pre_known) {
                        let stride = vec![1; start.len()];
                        consumers_of
                            .entry(src)
                            .or_default()
                            .push(SliceConsumer::Slice((out_dims, start, stride)));
                    } else {
                        live_non_slice.insert(src);
                    }
                }
                Op::DynamicUpdateSlice => {
                    live_non_slice.extend(node.operands.iter().skip(1).copied());
                }
                Op::Reverse { dims } if node.operands.len() == 1 && node.results.len() == 1 => {
                    consumers_of
                        .entry(node.operands[0])
                        .or_default()
                        .push(SliceConsumer::Reverse { dst: node.results[0], dims: dims.clone() });
                }
                Op::Reshape if node.operands.len() == 1 && node.results.len() == 1 => {
                    let (src, dst) = (node.operands[0], node.results[0]);
                    let k = prefix_reshape_len(&program.values[src], &program.values[dst]);
                    if k >= 1 {
                        consumers_of
                            .entry(src)
                            .or_default()
                            .push(SliceConsumer::PrefixReshape { dst, prefix: k });
                    } else {
                        live_non_slice.insert(src);
                    }
                }
                Op::Barrier => {
                    let mut seen_bar = HashSet::new();
                    for &op in &node.operands {
                        if !seen_bar.insert(op) {
                            live_non_slice.insert(op);
                        }
                    }
                }
                _ => {
                    live_non_slice.extend(&node.operands);
                }
            }
        }
        for node in nodes.iter().rev() {
            match (&node.op, node.operands.as_slice(), node.results.as_slice()) {
                (Op::DynamicUpdateSlice, [old, ..], [dst]) if live_non_slice.contains(dst) => {
                    live_non_slice.insert(*old);
                }
                (Op::Reverse { .. } | Op::Reshape, [src], [dst]) if live_non_slice.contains(dst) => {
                    live_non_slice.insert(*src);
                }
                (Op::Barrier, operands, results) => {
                    for (&op, &res) in operands.iter().zip(results) {
                        if live_non_slice.contains(&res) {
                            live_non_slice.insert(op);
                        }
                    }
                }
                _ => {}
            }
        }
        let bit_observed = bit_observed_values(&nodes, &program.bodies[body].results);
        let mut kept = Vec::with_capacity(nodes.len());
        let mut seen: HashMap<Key, Vec<Value>> = HashMap::new();
        let mut bodies = BodyInterner::default();
        let mut transposes: HashMap<Value, (Value, Vec<usize>)> = HashMap::new();
        let mut broadcasts: HashMap<Value, (Value, Vec<usize>)> = HashMap::new();
        let mut unaries: HashMap<Value, (Unary, Value)> = HashMap::new();
        let mut pred_converts: HashMap<Value, Value> = HashMap::new();
        let mut selects: HashMap<Value, (Value, Value, Value)> = HashMap::new();
        let mut rems: HashMap<Value, Value> = HashMap::new();
        let mut ne_preds: HashMap<Value, (Value, i128)> = HashMap::new();
        let mut converts: HashMap<Value, Value> = HashMap::new();
        let mut same_bytes: HashMap<Value, Value> = HashMap::new();
        let mut concats: HashMap<Value, (usize, Vec<Value>)> = HashMap::new();
        let mut slices: HashMap<Value, (Value, Vec<u64>, Vec<u64>)> = HashMap::new();
        let mut pads: HashMap<Value, (Value, Value, Vec<i64>, Vec<u64>)> = HashMap::new();
        let mut duses: HashMap<Value, (Value, Value, Vec<u64>)> = HashMap::new();
        let mut reverses: HashMap<Value, (Value, Vec<usize>)> = HashMap::new();
        let mut rev_defs: HashMap<Value, (Value, Vec<usize>)> = HashMap::new();
        let mut prefix_reshapes: HashMap<Value, (Value, usize)> = HashMap::new();
        let mut fenced_banks: HashMap<Value, Vec<(Value, Vec<u64>)>> = HashMap::new();
        let mut gather_defs: HashMap<Value, Node> = HashMap::new();
        let mut concat_splats: HashMap<Value, (usize, Value, Literal)> = HashMap::new();
        let mut gather_memo: GatherMemo = HashMap::new();
        for mut node in nodes {
            for value in node.operands.iter_mut().chain(&mut node.captures) {
                while let Some(other) = same.get(value) {
                    *value = *other;
                }
            }
            if matches!(node.op, Op::Barrier) {
                seen.clear();
                transposes.clear();
                broadcasts.clear();
                unaries.clear();
                pred_converts.clear();
                selects.clear();
                converts.clear();
                same_bytes.clear();
                slices.clear();
                pads.clear();
                rev_defs.clear();
                gather_defs.clear();
                concat_splats.clear();
                gather_memo.clear();
                // Decompose any pure disjoint full-coverage dim-0 DUS or `Concatenate` bank fenced
                // by this `Op::Barrier` into its individual slices inside the exact same barrier
                // when every post-barrier consumer is provably a contained static slice, preserving
                // full barrier ordering while eliminating the monolithic bank.
                let mut op_counts: HashMap<Value, usize> = HashMap::new();
                for &op in &node.operands {
                    *op_counts.entry(op).or_insert(0) += 1;
                }
                let mut new_operands = Vec::with_capacity(node.operands.len());
                let mut new_results = Vec::with_capacity(node.results.len());
                let mut changed = false;
                for (&op, &res) in node.operands.iter().zip(&node.results) {
                    let mut leaves = Vec::new();
                    if op_counts.get(&op) == Some(&1)
                        && !hosted.contains(&op)
                        && !hosted.contains(&res)
                        && !live_non_slice.contains(&op)
                        && let Some(pieces) = collect_full_coverage_bank(
                            program,
                            op,
                            &duses,
                            &concats,
                            &hosted,
                            &order_dependent,
                        )
                        && all_leaf_slices(program, res, &consumers_of, &total_uses, &live_non_slice, &mut leaves)
                        && !leaves.is_empty()
                        && leaves.iter().all(|(od, st, sr)| {
                            pieces.iter().any(|(upd, u_start)| {
                                slice_vs_update(od, st, sr, u_start, &program.values[*upd].dims)
                                    == SliceRelation::Contained
                            })
                        })
                    {
                        let mut bank_labels: Vec<String> = Vec::new();
                        for src_val in [op, res] {
                            if let Some(o) = program.origins.get(&src_val) {
                                for label in &o.names {
                                    if !bank_labels.contains(label) {
                                        bank_labels.push(label.clone());
                                    }
                                }
                            }
                        }
                        let mut dedup: HashMap<Value, Value> = HashMap::new();
                        let mut pieces_bar = Vec::with_capacity(pieces.len());
                        for (upd, u_start) in pieces {
                            let bar_val = *dedup.entry(upd).or_insert_with(|| {
                                let shape = program.values[upd].clone();
                                program.values.push(shape);
                                let v = program.values.len() - 1;
                                let mut origin = program.origins.get(&upd).cloned().unwrap_or_default();
                                for label in &bank_labels {
                                    if !origin.names.contains(label) {
                                        origin.names.push(label.clone());
                                    }
                                }
                                if !origin.names.is_empty() || origin.name.is_some() || origin.source.is_some() {
                                    program.origins.insert(v, origin);
                                }
                                new_operands.push(upd);
                                new_results.push(v);
                                v
                            });
                            pieces_bar.push((bar_val, u_start));
                        }
                        fenced_banks.insert(res, pieces_bar);
                        changed = true;
                        continue;
                    }
                    new_operands.push(op);
                    new_results.push(res);
                }
                if changed {
                    node.operands = new_operands;
                    node.results = new_results;
                }
            }
            mark_order_dependent(&node, &mut order_dependent);
            record_order_edges(&node, program, &mut pure_operands, &mut barrier_peers);
            // Cancel identity casts (`T -> T`) and widening-then-narrowing round trips
            // (`T -> Wide -> T`, e.g. `bf16 -> f32 -> bf16`) so downstream fusion never wraps
            // hardware-TMA operands in no-op software-staged prologues. For IEEE floats whose
            // NaN payloads canonicalize on conversion (`!bit_round_trips_in`), cancel only when
            // raw NaN payload bits are provably unobservable (`!bit_observed`).
            if let (Op::Convert, &[src]) = (&node.op, &node.operands[..]) {
                let dst = node.results[0];
                let src_el = program.values[src].element;
                let dst_el = program.values[dst].element;
                if src_el == dst_el {
                    record_same(dst, src, &mut same, &mut order_dependent);
                    continue;
                }
                if let Some(&orig) = converts.get(&src)
                    && program.values[orig].element == dst_el
                    && (dst_el.bit_round_trips_in(src_el) || !bit_observed.contains(&dst))
                {
                    record_same(dst, orig, &mut same, &mut order_dependent);
                    continue;
                }
            }
            // Compose back-to-back transposes, canceling exact inverses (e.g. a swapped
            // matrix-first dot followed by its output transpose), while preserving `no_fusion`.
            if let (Op::Transpose { dims: outer }, &[mid]) = (&node.op, &node.operands[..])
                && !program.is_no_fusion(&node)
                && let Some((orig, inner)) = transposes.get(&mid).cloned()
            {
                let composed: Vec<usize> = outer.iter().map(|&d| inner[d]).collect();
                if composed.iter().enumerate().all(|(i, &d)| i == d) {
                    record_same(node.results[0], orig, &mut same, &mut order_dependent);
                    continue;
                }
                node.op = Op::transpose(composed, &program.values[orig].dims);
                node.operands[0] = orig;
            }
            // Fold `Transpose(Broadcast(orig, bdims), perm)` into one monotone `Broadcast` when
            // the permuted broadcast dimensions remain strictly increasing (or cancel to `orig`).
            if let (Op::Transpose { dims: outer }, &[mid], &[dst]) =
                (&node.op, &node.operands[..], &node.results[..])
                && let Some((orig, bdims)) = broadcasts.get(&mid).cloned()
                && hosted.contains(&dst) == hosted.contains(&orig)
            {
                let mut inv = vec![0usize; outer.len()];
                for (i, &d) in outer.iter().enumerate() {
                    inv[d] = i;
                }
                let new_bdims: Vec<usize> = bdims.iter().map(|&d| inv[d]).collect();
                if new_bdims.windows(2).all(|w| w[0] < w[1]) {
                    if program.values[orig].dims == program.values[dst].dims
                        && new_bdims.iter().copied().eq(0..program.values[orig].dims.len())
                    {
                        record_same(dst, orig, &mut same, &mut order_dependent);
                        continue;
                    }
                    node.op = Op::Broadcast { dims: new_bdims };
                    node.operands = vec![orig];
                    mark_order_dependent(&node, &mut order_dependent);
                    record_order_edges(&node, program, &mut pure_operands, &mut barrier_peers);
                }
            }
            // Simplify `Reverse`: drop size-0/1 axes, cancel/compose `Reverse(Reverse)` via axis
            // symmetric difference, and drop axes invariant under `Op::Broadcast`.
            if let (Op::Reverse { dims }, &[src], &[dst]) =
                (&node.op, &node.operands[..], &node.results[..])
            {
                let mut cur = src;
                let mut cur_dims: Vec<usize> = dims
                    .iter()
                    .copied()
                    .filter(|&d| program.values[dst].dims[d] > 1)
                    .collect();
                let mut changed = cur_dims.len() != dims.len();
                if let Some((orig, inner)) = rev_defs.get(&cur).cloned()
                    && hosted.contains(&dst) == hosted.contains(&orig)
                {
                    let mut merged: Vec<usize> = Vec::with_capacity(cur_dims.len() + inner.len());
                    for d in inner.into_iter().chain(cur_dims) {
                        if let Some(pos) = merged.iter().position(|&x| x == d) {
                            merged.swap_remove(pos);
                        } else if program.values[dst].dims[d] > 1 {
                            merged.push(d);
                        }
                    }
                    merged.sort_unstable();
                    cur = orig;
                    cur_dims = merged;
                    changed = true;
                }
                if let Some((orig, bdims)) = broadcasts.get(&cur)
                    && hosted.contains(&dst) == hosted.contains(orig)
                {
                    let before = cur_dims.len();
                    cur_dims.retain(|&d| {
                        bdims
                            .iter()
                            .enumerate()
                            .any(|(k, &bd)| bd == d && program.values[*orig].dims[k] > 1)
                    });
                    changed |= cur_dims.len() != before;
                }
                if cur_dims.is_empty() {
                    record_same(dst, cur, &mut same, &mut order_dependent);
                    continue;
                }
                if changed {
                    node.op = Op::Reverse { dims: cur_dims };
                    node.operands = vec![cur];
                    mark_order_dependent(&node, &mut order_dependent);
                    record_order_edges(&node, program, &mut pure_operands, &mut barrier_peers);
                }
            }
            // Fold explicit operand `Op::Transpose` directly into tensor-core `Op::Dot` when the
            // resulting contraction preserves output free-dimension order and lands natively in a
            // tensor-core kernel (`rime.gemm`, `rime.batched_gemm`, `rime.syrk`, or 1-group
            // `rime.grouped_tgmm`), independent of precision narrowing.
            if let (Op::Dot(dot), &[a, b], &[dst]) = (&node.op, &node.operands[..], &node.results[..])
                && !program.is_no_fusion(&node)
            {
                let (rank_a, rank_b) = (program.values[a].dims.len(), program.values[b].dims.len());
                let ta = transposes
                    .get(&a)
                    .filter(|(orig, _)| !hosted.contains(&a) && !hosted.contains(orig))
                    .cloned();
                let tb = transposes
                    .get(&b)
                    .filter(|(orig, _)| !hosted.contains(&b) && !hosted.contains(orig))
                    .cloned();
                if ta.is_some() || tb.is_some() {
                    let candidates = [
                        (ta.as_ref(), tb.as_ref()),
                        (ta.as_ref(), None),
                        (None, tb.as_ref()),
                    ];
                    for (ca, cb) in candidates {
                        if ca.is_none() && cb.is_none() {
                            continue;
                        }
                        let mut new_dot = dot.clone();
                        let new_a = match ca {
                            Some((orig, perm)) => {
                                let Some(remapped) = new_dot.absorb_transpose(rank_a, rank_b, false, perm) else {
                                    continue;
                                };
                                new_dot = remapped;
                                *orig
                            }
                            None => a,
                        };
                        let new_b = match cb {
                            Some((orig, perm)) => {
                                let Some(remapped) = new_dot.absorb_transpose(rank_a, rank_b, true, perm) else {
                                    continue;
                                };
                                new_dot = remapped;
                                *orig
                            }
                            None => b,
                        };
                        let (sa, sb, sd) = (&program.values[new_a], &program.values[new_b], &program.values[dst]);
                        if crate::kernel::direct_dot_order(&new_dot, new_a, new_b, sa, sb, sd) {
                            node.op = Op::Dot(new_dot);
                            node.operands = vec![new_a, new_b];
                            break;
                        }
                    }
                }
            }
            // Canonicalize `Select(Not(p), yes, no)` -> `Select(p, no, yes)` and prune nested
            // same-predicate selects (`Select(p, Select(p, a, _), c)` -> `Select(p, a, c)` and
            // symmetric), fencing any discarded order-dependent arms before constant/identical-arm
            // elimination and CSE.
            if let (Op::Select, [predicate, yes, no]) = (&node.op, &node.operands[..]) {
                let (mut p, mut y, mut n) = (*predicate, *yes, *no);
                let mut changed = false;
                if let Some(&(Unary::Not, orig_p)) = unaries.get(&p)
                    && hosted.contains(&p) == hosted.contains(&orig_p)
                {
                    (p, y, n) = (orig_p, n, y);
                    changed = true;
                }
                if let Some(&(p_inner, y_inner, y_drop)) = selects.get(&y)
                    && p_inner == p
                    && hosted.contains(&y) == hosted.contains(&y_inner)
                {
                    y = fence_discarded_order(
                        program,
                        &mut kept,
                        y_inner,
                        &[y_drop],
                        &mut hosted,
                        &mut order_dependent,
                        &pure_operands,
                        &mut barrier_peers,
                        &mut gather_memo,
                    );
                    changed = true;
                }
                if let Some(&(p_inner, n_drop, n_inner)) = selects.get(&n)
                    && p_inner == p
                    && hosted.contains(&n) == hosted.contains(&n_inner)
                {
                    n = fence_discarded_order(
                        program,
                        &mut kept,
                        n_inner,
                        &[n_drop],
                        &mut hosted,
                        &mut order_dependent,
                        &pure_operands,
                        &mut barrier_peers,
                        &mut gather_memo,
                    );
                    changed = true;
                }
                if changed {
                    node.operands = vec![p, y, n];
                    mark_order_dependent(&node, &mut order_dependent);
                    record_order_edges(&node, program, &mut pure_operands, &mut barrier_peers);
                }
            }
            // Fold degenerate single-result `Op::Reduce`: zero-extent reduced axis -> `Broadcast`
            // of `init`; all-extent-1 (or empty `dims`) with exact neutral `init` -> `Reshape` of
            // `src` (or direct forward when shapes match).
            if let (Op::Reduce { dims, body: red_body }, &[src, init], &[dst]) =
                (&node.op, &node.operands[..], &node.results[..])
                && node.captures.is_empty()
                && !hosted.contains(&dst)
                && program.values[src].element == program.values[dst].element
                && program.values[init].element == program.values[dst].element
            {
                let dst_el = program.values[dst].element;
                if dims.iter().any(|&d| program.values[src].dims[d] == 0) && !hosted.contains(&init) {
                    let fenced_init = fence_discarded_order(
                        program,
                        &mut kept,
                        init,
                        &[src],
                        &mut hosted,
                        &mut order_dependent,
                        &pure_operands,
                        &mut barrier_peers,
                        &mut gather_memo,
                    );
                    if program.values[dst].dims.is_empty() {
                        record_same(dst, fenced_init, &mut same, &mut order_dependent);
                        continue;
                    }
                    node.op = Op::Broadcast { dims: Vec::new() };
                    node.operands = vec![fenced_init];
                    mark_order_dependent(&node, &mut order_dependent);
                    record_order_edges(&node, program, &mut pure_operands, &mut barrier_peers);
                } else if dims.iter().all(|&d| program.values[src].dims[d] == 1)
                    && !hosted.contains(&src)
                    && let Some(by) = simple_reduce_binary(program, *red_body, dst_el)
                    && known
                        .get(&init)
                        .is_some_and(|lit| is_neutral_reduce_init(dst_el, by, lit, bit_observed.contains(&dst)))
                {
                    let fenced_src = fence_discarded_order(
                        program,
                        &mut kept,
                        src,
                        &[init],
                        &mut hosted,
                        &mut order_dependent,
                        &pure_operands,
                        &mut barrier_peers,
                        &mut gather_memo,
                    );
                    if program.values[fenced_src].dims == program.values[dst].dims {
                        record_same(dst, fenced_src, &mut same, &mut order_dependent);
                        continue;
                    }
                    node.op = Op::Reshape;
                    node.operands = vec![fenced_src];
                    mark_order_dependent(&node, &mut order_dependent);
                    record_order_edges(&node, program, &mut pure_operands, &mut barrier_peers);
                }
            }
            // Strip redundant `Negate` inside `Abs(Negate(x))` -> `Abs(x)` (bit-exact on integers,
            // value-exact on `!bit_observed` floats/complex) so `Abs(Negate(Abs(y)))` also folds.
            if let (Op::Unary(Unary::Abs), &[x], &[dst]) = (&node.op, &node.operands[..], &node.results[..])
                && (program.values[dst].element.is_integer()
                    || (program.values[dst].element.class() == Class::Float && !bit_observed.contains(&dst)))
                && let Some(&(Unary::Negate, orig)) = unaries.get(&x)
                && hosted.contains(&dst) == hosted.contains(&orig)
            {
                node.operands = vec![orig];
                mark_order_dependent(&node, &mut order_dependent);
                record_order_edges(&node, program, &mut pure_operands, &mut barrier_peers);
            }
            // Fold size-1 `Op::Iota { dim }` directly into splat zero (`0` / `+0.0`).
            if let (Op::Iota { dim }, [], &[dst]) = (&node.op, &node.operands[..], &node.results[..])
                && program.values[dst].dims[*dim] == 1
                && program.values[dst].count() > 0
            {
                let lit = Literal { bytes: vec![0; program.values[dst].element.bytes()], splat: true };
                node.op = Op::Constant(lit);
            }
            // An optimizer may select a whole parameter bank against its old value. A
            // uniform predicate or identical alternatives need no data from the other arm.
            // Resolve the name here, before donation and before the last-use analysis.
            if let (Op::Select, [predicate, yes, no]) = (&node.op, &node.operands[..]) {
                let selected = if yes == no {
                    Some((*yes, vec![*predicate]))
                } else {
                    known.get(predicate).filter(|literal| literal.splat).map(|literal| {
                        if literal.bytes[0] == 0 {
                            (*no, vec![*predicate, *yes])
                        } else {
                            (*yes, vec![*predicate, *no])
                        }
                    })
                };
                if let Some((value, discarded)) = selected {
                    let fenced = fence_discarded_order(
                        program,
                        &mut kept,
                        value,
                        &discarded,
                        &mut hosted,
                        &mut order_dependent,
                        &pure_operands,
                        &mut barrier_peers,
                        &mut gather_memo,
                    );
                    record_same(node.results[0], fenced, &mut same, &mut order_dependent);
                    continue;
                }
            }
            // Bit-exact integer/`Pred` identities and value-exact (`!bit_observed`) float identities.
            let id_ctx = IdentityCtx {
                known: &known,
                unaries: &unaries,
                pred_converts: &pred_converts,
                nonneg: &nonneg,
                rems: &rems,
                ne_preds: &ne_preds,
                hosted: &hosted,
                bit_observed: &bit_observed,
            };
            if let Some(rewrite) = algebraic_identity(program, &node, &id_ctx) {
                let dst = node.results[0];
                match rewrite {
                    IdentityRewrite::Forward(value, discarded) => {
                        let fenced = fence_discarded_order(
                            program, &mut kept, value, &discarded, &mut hosted, &mut order_dependent,
                            &pure_operands, &mut barrier_peers, &mut gather_memo,
                        );
                        record_same(dst, fenced, &mut same, &mut order_dependent);
                        continue;
                    }
                    IdentityRewrite::Not(operand, discarded) => {
                        let fenced = fence_discarded_order(
                            program, &mut kept, operand, &discarded, &mut hosted, &mut order_dependent,
                            &pure_operands, &mut barrier_peers, &mut gather_memo,
                        );
                        node.op = Op::Unary(Unary::Not);
                        node.operands = vec![fenced];
                        mark_order_dependent(&node, &mut order_dependent);
                        record_order_edges(&node, program, &mut pure_operands, &mut barrier_peers);
                    }
                    IdentityRewrite::Const(lit, discarded) if !hosted.contains(&dst) => {
                        if discarded.iter().any(|d| order_dependent.contains(d)) {
                            let c_val = program.values.len();
                            program.values.push(program.values[dst].clone());
                            known.insert(c_val, lit.clone());
                            kept.push(constant(c_val, lit));
                            let fenced = fence_discarded_order(
                                program, &mut kept, c_val, &discarded, &mut hosted, &mut order_dependent,
                                &pure_operands, &mut barrier_peers, &mut gather_memo,
                            );
                            record_same(dst, fenced, &mut same, &mut order_dependent);
                            continue;
                        }
                        node = constant(dst, lit);
                    }
                    IdentityRewrite::Const(..) => {}
                }
            }
            // Lower whole-slice / singleton-group `Op::Gather` directly to `Reshape`/`Broadcast`
            // (including post-partition 1-row tables where `dst_count >= src_count`), and lower
            // constant single-tuple or splat-indexed `Op::Gather` to static `Op::Slice` + projection.
            if let (Op::Gather(gather), [src, starts], [dst]) = (&node.op, &node.operands[..], &node.results[..])
                && !hosted.contains(dst)
                && !hosted.contains(src)
                && !order_dependent.contains(starts)
            {
                let (src, starts, dst) = (*src, *starts, *dst);
                let proj = projection(gather, &program.values[src], &program.values[dst]);
                let const_g = if proj.is_none() {
                    known.get(&starts).and_then(|lit| {
                        constant_gather_slice(
                            gather, &program.values[src], &program.values[starts], &program.values[dst], lit,
                        )
                    })
                } else {
                    None
                };
                if proj.is_some() || const_g.is_some() {
                    let dst_dims = program.values[dst].dims.clone();
                    if let Some(dims) = proj {
                        let (op, operand) = project_gather(&mut program.values, src, &dst_dims, dims, &mut kept);
                        if operand != src {
                            let reshaped = kept.last().expect("project_gather pushed reshape");
                            mark_order_dependent(reshaped, &mut order_dependent);
                            record_order_edges(reshaped, program, &mut pure_operands, &mut barrier_peers);
                        }
                        node.op = op;
                        node.operands = vec![operand];
                    } else if let Some(ConstGather { start, dims, window }) = const_g {
                        let stride = vec![1; start.len()];
                        if dims == dst_dims && window.iter().copied().eq(0..dst_dims.len()) {
                            node.op = Op::Slice { start, stride };
                            node.operands = vec![src];
                        } else {
                            let el = program.values[dst].element;
                            let sliced_val = program.values.len();
                            program.values.push(Shape { element: el, dims });
                            let sl_node = Node {
                                op: Op::Slice { start: start.clone(), stride: stride.clone() },
                                operands: vec![src],
                                results: vec![sliced_val],
                                captures: Vec::new(),
                            };
                            mark_order_dependent(&sl_node, &mut order_dependent);
                            record_order_edges(&sl_node, program, &mut pure_operands, &mut barrier_peers);
                            slices.insert(sliced_val, (src, start, stride));
                            kept.push(sl_node);
                            let (op, operand) =
                                project_gather(&mut program.values, sliced_val, &dst_dims, window, &mut kept);
                            if operand != sliced_val {
                                let reshaped = kept.last().expect("project_gather pushed reshape");
                                mark_order_dependent(reshaped, &mut order_dependent);
                                record_order_edges(reshaped, program, &mut pure_operands, &mut barrier_peers);
                            }
                            node.op = op;
                            node.operands = vec![operand];
                        }
                    }
                    mark_order_dependent(&node, &mut order_dependent);
                    record_order_edges(&node, program, &mut pure_operands, &mut barrier_peers);
                }
            }
            // Collapse `Reshape(Broadcast(scalar, []))` directly into `Broadcast(scalar, [])`
            // (or `scalar` when 0-D) so downstream broadcast rules still see the scalar source.
            if let (Op::Reshape, &[mid], &[dst]) = (&node.op, &node.operands[..], &node.results[..])
                && let Some((orig, bdims)) = broadcasts.get(&mid)
                && bdims.is_empty()
                && program.values[*orig].dims.is_empty()
                && hosted.contains(&dst) == hosted.contains(orig)
            {
                let orig = *orig;
                if program.values[dst].dims.is_empty() {
                    record_same(dst, orig, &mut same, &mut order_dependent);
                    continue;
                }
                node.op = Op::Broadcast { dims: Vec::new() };
                node.operands = vec![orig];
                mark_order_dependent(&node, &mut order_dependent);
                record_order_edges(&node, program, &mut pure_operands, &mut barrier_peers);
            }
            // Compose back-to-back `Op::Broadcast` into one direct broadcast.
            if let (Op::Broadcast { dims: outer }, &[mid], &[dst]) =
                (&node.op, &node.operands[..], &node.results[..])
                && let Some((orig, inner)) = broadcasts.get(&mid).cloned()
                && hosted.contains(&dst) == hosted.contains(&orig)
            {
                let composed: Vec<usize> = inner.iter().map(|&d| outer[d]).collect();
                node.op = Op::Broadcast { dims: composed };
                node.operands = vec![orig];
                mark_order_dependent(&node, &mut order_dependent);
                record_order_edges(&node, program, &mut pure_operands, &mut barrier_peers);
            }
            // Cancel byte-preserving shape round trips (`reshape` / unit-dim `broadcast`, e.g.
            // `slice -> reshape -> broadcast([1, ..])`) when the target shape matches an earlier
            // value with identical element order.
            if let (&[src], &[dst]) = (&node.operands[..], &node.results[..])
                && is_same_bytes(&node.op, &program.values[src], &program.values[dst])
            {
                let orig = same_bytes.get(&src).copied().unwrap_or(src);
                if program.values[orig] == program.values[dst] {
                    record_same(dst, orig, &mut same, &mut order_dependent);
                    continue;
                }
            }
            // Fold full-tensor or zero-sized `DynamicUpdateSlice`, full-tensor `DynamicSlice`, and
            // zero-width identity `Pad` directly to their live source (StableHLO clamps dynamic
            // starts to `[0, 0]` on full-tensor slices/updates), fencing discarded order-dependent
            // operands while keeping host-offloaded stacks intact.
            if let (Op::DynamicUpdateSlice, [old, upd, starts @ ..], [dst]) =
                (&node.op, &node.operands[..], &node.results[..])
                && !hosted.contains(dst)
            {
                let folded_dus = if program.values[*upd] == program.values[*dst] && !hosted.contains(upd) {
                    let mut discarded = Vec::with_capacity(1 + starts.len());
                    discarded.push(*old);
                    discarded.extend_from_slice(starts);
                    Some((*upd, discarded))
                } else if program.values[*upd].count() == 0 && !hosted.contains(old) {
                    let mut discarded = Vec::with_capacity(1 + starts.len());
                    discarded.push(*upd);
                    discarded.extend_from_slice(starts);
                    Some((*old, discarded))
                } else {
                    None
                };
                if let Some((val, discarded)) = folded_dus {
                    let fenced = fence_discarded_order(
                        program,
                        &mut kept,
                        val,
                        &discarded,
                        &mut hosted,
                        &mut order_dependent,
                        &pure_operands,
                        &mut barrier_peers,
                        &mut gather_memo,
                    );
                    record_same(*dst, fenced, &mut same, &mut order_dependent);
                    continue;
                }
            }
            if let (Op::DynamicSlice, [src, starts @ ..], [dst]) =
                (&node.op, &node.operands[..], &node.results[..])
                && !hosted.contains(dst)
                && !hosted.contains(src)
                && program.values[*src] == program.values[*dst]
            {
                let fenced = fence_discarded_order(
                    program,
                    &mut kept,
                    *src,
                    starts,
                    &mut hosted,
                    &mut order_dependent,
                    &pure_operands,
                    &mut barrier_peers,
                    &mut gather_memo,
                );
                record_same(*dst, fenced, &mut same, &mut order_dependent);
                continue;
            }
            if let (Op::Pad { low, interior }, &[src, pad_val], &[dst]) =
                (&node.op, &node.operands[..], &node.results[..])
                && !hosted.contains(&dst)
                && !hosted.contains(&src)
                && low.iter().all(|&l| l == 0)
                && interior.iter().all(|&i| i == 0)
                && program.values[src].dims == program.values[dst].dims
            {
                let fenced = fence_discarded_order(
                    program,
                    &mut kept,
                    src,
                    &[pad_val],
                    &mut hosted,
                    &mut order_dependent,
                    &pure_operands,
                    &mut barrier_peers,
                    &mut gather_memo,
                );
                record_same(dst, fenced, &mut same, &mut order_dependent);
                continue;
            }
            // Lower constant-start `DynamicSlice` to static `Slice` before slice/concat/DUS rules.
            node = sliced(program, node, &known);
            // Simplify static `Slice` through `DynamicUpdateSlice` (constant starts), decomposed
            // barrier banks, `Concatenate`, unit-slice `Reverse`, and prefix-preserving `Reshape`
            // when the slice lies inside one operand or skips disjoint updates, then cancel
            // identity full-tensor slices.
            if let Op::Slice { start, stride } = &mut node.op
                && node.operands.len() == 1
            {
                let dst = node.results[0];
                let orig_out_dims = program.values[dst].dims.clone();
                let mut cur = node.operands[0];
                let mut cur_dims = orig_out_dims.clone();
                let mut cur_start = start.clone();
                let mut cur_stride = stride.clone();
                let mut reshaped = false;
                let mut bank_hit = false;
                let mut pad_fill: Option<(Value, Value)> = None;
                let mut discarded = Vec::new();
                if !cur_dims.contains(&0) {
                    loop {
                        if let Some((base, s1, st1)) = slices.get(&cur)
                            && let Some(next_start) = s1
                                .iter()
                                .zip(&cur_start)
                                .zip(st1)
                                .map(|((&b, &c), &st)| c.checked_mul(st).and_then(|o| b.checked_add(o)))
                                .collect::<Option<Vec<u64>>>()
                            && let Some(next_stride) = st1
                                .iter()
                                .zip(&cur_stride)
                                .map(|(&a, &b)| a.checked_mul(b))
                                .collect::<Option<Vec<u64>>>()
                        {
                            cur = *base;
                            cur_start = next_start;
                            cur_stride = next_stride;
                            bank_hit = true;
                            continue;
                        }
                        if !hosted.contains(&dst)
                            && let Some((p_src, p_val, low, interior)) = pads.get(&cur).cloned()
                        {
                            let src_dims = &program.values[p_src].dims;
                            let mut all_pad = false;
                            let mut all_in = true;
                            let mut next_start = Vec::with_capacity(cur_dims.len());
                            let mut next_stride = Vec::with_capacity(cur_dims.len());
                            for d in 0..cur_dims.len() {
                                let Some(span) = (cur_dims[d] - 1).checked_mul(cur_stride[d]) else {
                                    all_in = false;
                                    break;
                                };
                                let s_lo = i128::from(cur_start[d]);
                                let s_hi = s_lo + i128::from(span);
                                let step = i128::from(interior[d]) + 1;
                                let in_lo = i128::from(low[d]);
                                if src_dims[d] == 0 {
                                    all_pad = true;
                                    break;
                                }
                                let in_hi = in_lo + i128::from(src_dims[d] - 1) * step;
                                let stride_aligned = cur_dims[d] == 1 || i128::from(cur_stride[d]) % step == 0;
                                let in_same_gap = step > 1
                                    && s_lo >= in_lo
                                    && s_hi <= in_hi
                                    && (s_lo - in_lo).rem_euclid(step) != 0
                                    && (s_lo - in_lo).div_euclid(step) == (s_hi - in_lo).div_euclid(step);
                                if s_hi < in_lo
                                    || s_lo > in_hi
                                    || in_same_gap
                                    || (step > 1 && stride_aligned && (s_lo - in_lo).rem_euclid(step) != 0)
                                {
                                    all_pad = true;
                                    break;
                                }
                                if s_lo >= in_lo
                                    && s_hi <= in_hi
                                    && stride_aligned
                                    && (s_lo - in_lo) % step == 0
                                    && let Ok(ns) = u64::try_from((s_lo - in_lo) / step)
                                    && let Ok(nst) = u64::try_from(if cur_dims[d] == 1 {
                                        1
                                    } else {
                                        i128::from(cur_stride[d]) / step
                                    })
                                {
                                    next_start.push(ns);
                                    next_stride.push(nst);
                                } else {
                                    all_in = false;
                                }
                            }
                            if all_pad {
                                pad_fill = Some((p_val, p_src));
                                break;
                            }
                            if all_in {
                                discarded.push(p_val);
                                cur = p_src;
                                cur_start = next_start;
                                cur_stride = next_stride;
                                bank_hit = true;
                                continue;
                            }
                        }
                        if let Some((old, upd, dus_start)) = duses.get(&cur).cloned() {
                            match slice_vs_update(
                                &cur_dims,
                                &cur_start,
                                &cur_stride,
                                &dus_start,
                                &program.values[upd].dims,
                            ) {
                                SliceRelation::Disjoint => {
                                    discarded.push(upd);
                                    cur = old;
                                    bank_hit = true;
                                    continue;
                                }
                                SliceRelation::Contained => {
                                    discarded.push(old);
                                    cur = upd;
                                    for d in 0..cur_start.len() {
                                        cur_start[d] -= dus_start[d];
                                    }
                                    bank_hit = true;
                                    continue;
                                }
                                SliceRelation::Partial => {}
                            }
                        }
                        if let Some(pieces) = fenced_banks.get(&cur)
                            && let Some((upd_bar, u_start)) = pieces.iter().find(|(upd_bar, u_start)| {
                                slice_vs_update(
                                    &cur_dims,
                                    &cur_start,
                                    &cur_stride,
                                    u_start,
                                    &program.values[*upd_bar].dims,
                                ) == SliceRelation::Contained
                            })
                        {
                            cur = *upd_bar;
                            for d in 0..cur_start.len() {
                                cur_start[d] -= u_start[d];
                            }
                            bank_hit = true;
                            continue;
                        }
                        if let Some((dim, operands)) = concats.get(&cur)
                            && let Some(span) = (cur_dims[*dim] - 1).checked_mul(cur_stride[*dim])
                            && let Some(last) = cur_start[*dim].checked_add(span)
                        {
                            let first = cur_start[*dim];
                            let mut offset = 0u64;
                            let mut matched = None;
                            for &op in operands {
                                let ext = program.values[op].dims[*dim];
                                if ext > 0 && offset <= first && last < offset + ext {
                                    matched = Some((op, offset));
                                    break;
                                }
                                offset += ext;
                            }
                            if let Some((op, off)) = matched {
                                discarded.extend(operands.iter().copied().filter(|&other| other != op));
                                cur = op;
                                cur_start[*dim] -= off;
                                bank_hit = true;
                                continue;
                            }
                        }
                        if let Some((src, rev_dims)) = reverses.get(&cur)
                            && let Some((next_dims, next_start, next_stride)) = lift_slice_through_reverse(
                                (&cur_dims, &cur_start, &cur_stride),
                                &program.values[*src].dims,
                                rev_dims,
                            )
                        {
                            cur = *src;
                            cur_dims = next_dims;
                            cur_start = next_start;
                            cur_stride = next_stride;
                            bank_hit = true;
                            continue;
                        }
                        if let Some(&(src, k)) = prefix_reshapes.get(&cur)
                            && let Some((next_dims, next_start, next_stride)) = lift_slice_through_prefix_reshape(
                                (&cur_dims, &cur_start, &cur_stride),
                                &program.values[cur].dims,
                                &program.values[src].dims,
                                k,
                            )
                        {
                            cur = src;
                            cur_dims = next_dims;
                            cur_start = next_start;
                            cur_stride = next_stride;
                            reshaped = true;
                            continue;
                        }
                        break;
                    }
                }
                if let Some((p_val, p_src)) = pad_fill {
                    discarded.push(p_src);
                    let fenced = fence_discarded_order(
                        program,
                        &mut kept,
                        p_val,
                        &discarded,
                        &mut hosted,
                        &mut order_dependent,
                        &pure_operands,
                        &mut barrier_peers,
                        &mut gather_memo,
                    );
                    if orig_out_dims.is_empty() {
                        record_same(dst, fenced, &mut same, &mut order_dependent);
                        continue;
                    }
                    node.op = Op::Broadcast { dims: Vec::new() };
                    node.operands = vec![fenced];
                    mark_order_dependent(&node, &mut order_dependent);
                    record_order_edges(&node, program, &mut pure_operands, &mut barrier_peers);
                } else if bank_hit {
                    if !discarded.is_empty() {
                        cur = fence_discarded_order(
                            program,
                            &mut kept,
                            cur,
                            &discarded,
                            &mut hosted,
                            &mut order_dependent,
                            &pure_operands,
                            &mut barrier_peers,
                            &mut gather_memo,
                        );
                    }
                    let full_match = cur_stride.iter().all(|&s| s == 1)
                        && cur_start.iter().all(|&s| s == 0)
                        && program.values[cur].dims == cur_dims;
                    if full_match {
                        if !reshaped || program.values[cur].dims == orig_out_dims {
                            record_same(dst, cur, &mut same, &mut order_dependent);
                            continue;
                        }
                        node.op = Op::Reshape;
                        node.operands = vec![cur];
                    } else if !reshaped {
                        node.op = Op::Slice { start: cur_start, stride: cur_stride };
                        node.operands = vec![cur];
                    } else {
                        let mid_el = program.values[dst].element;
                        program.values.push(Shape { element: mid_el, dims: cur_dims });
                        let mid = program.values.len() - 1;
                        let sl_node = Node {
                            op: Op::Slice { start: cur_start, stride: cur_stride },
                            operands: vec![cur],
                            results: vec![mid],
                            captures: Vec::new(),
                        };
                        mark_order_dependent(&sl_node, &mut order_dependent);
                        record_order_edges(&sl_node, program, &mut pure_operands, &mut barrier_peers);
                        kept.push(sl_node);
                        node.op = Op::Reshape;
                        node.operands = vec![mid];
                    }
                    mark_order_dependent(&node, &mut order_dependent);
                    record_order_edges(&node, program, &mut pure_operands, &mut barrier_peers);
                } else if stride.iter().all(|&s| s == 1)
                    && start.iter().all(|&s| s == 0)
                    && program.values[node.operands[0]].dims == orig_out_dims
                {
                    record_same(dst, node.operands[0], &mut same, &mut order_dependent);
                    continue;
                }
            }
            // Pull static `Slice` through `Op::Broadcast`: drop slicing on broadcast-added or
            // size-1 stretched dims, and slice the smaller base tensor before expanding.
            if let (Op::Slice { start, stride }, &[cur], &[dst]) =
                (&node.op, &node.operands[..], &node.results[..])
                && let Some((base, bdims)) = broadcasts.get(&cur).cloned()
                && !hosted.contains(&dst)
                && !hosted.contains(&cur)
                && !hosted.contains(&base)
                && !program.values[dst].dims.contains(&0)
            {
                let base_dims = program.values[base].dims.clone();
                let out_dims = program.values[dst].dims.clone();
                let mut base_start = Vec::with_capacity(base_dims.len());
                let mut base_stride = Vec::with_capacity(base_dims.len());
                let mut base_out = Vec::with_capacity(base_dims.len());
                for (k, &ext) in base_dims.iter().enumerate() {
                    if ext == 1 {
                        base_start.push(0);
                        base_stride.push(1);
                        base_out.push(1);
                    } else {
                        let od = bdims[k];
                        base_start.push(start[od]);
                        base_stride.push(stride[od]);
                        base_out.push(out_dims[od]);
                    }
                }
                let base_identity = base_start.iter().all(|&s| s == 0)
                    && base_stride.iter().all(|&s| s == 1)
                    && base_out == base_dims;
                if base_identity {
                    if out_dims == base_dims && bdims.iter().copied().eq(0..base_dims.len()) {
                        record_same(dst, base, &mut same, &mut order_dependent);
                        continue;
                    }
                    node.op = Op::Broadcast { dims: bdims };
                    node.operands = vec![base];
                    mark_order_dependent(&node, &mut order_dependent);
                    record_order_edges(&node, program, &mut pure_operands, &mut barrier_peers);
                } else if program.values[cur].count() > program.values[base].count() {
                    let el = program.values[dst].element;
                    let sliced_base = program.values.len();
                    program.values.push(Shape { element: el, dims: base_out });
                    let sl_node = Node {
                        op: Op::Slice { start: base_start.clone(), stride: base_stride.clone() },
                        operands: vec![base],
                        results: vec![sliced_base],
                        captures: Vec::new(),
                    };
                    mark_order_dependent(&sl_node, &mut order_dependent);
                    record_order_edges(&sl_node, program, &mut pure_operands, &mut barrier_peers);
                    slices.insert(sliced_base, (base, base_start, base_stride));
                    kept.push(sl_node);
                    node.op = Op::Broadcast { dims: bdims };
                    node.operands = vec![sliced_base];
                    mark_order_dependent(&node, &mut order_dependent);
                    record_order_edges(&node, program, &mut pure_operands, &mut barrier_peers);
                }
            }
            // Cancel single-operand `Concatenate` and `Concatenate` that reassembles contiguous
            // stride-1 slices of one source tensor back into that exact tensor.
            if let Op::Concatenate { dim } = node.op {
                let dst = node.results[0];
                let non_empty: Vec<Value> = node
                    .operands
                    .iter()
                    .copied()
                    .filter(|&op| program.values[op].count() > 0)
                    .collect();
                if let [only] = non_empty[..]
                    && program.values[only] == program.values[dst]
                {
                    let discarded: Vec<Value> = node.operands.iter().copied().filter(|&op| op != only).collect();
                    let fenced = fence_discarded_order(
                        program,
                        &mut kept,
                        only,
                        &discarded,
                        &mut hosted,
                        &mut order_dependent,
                        &pure_operands,
                        &mut barrier_peers,
                        &mut gather_memo,
                    );
                    record_same(dst, fenced, &mut same, &mut order_dependent);
                    continue;
                }
                if let Some(&first_op) = non_empty.first()
                    && let Some((base, _, _)) = slices.get(&first_op)
                    && program.values[*base] == program.values[dst]
                {
                    let base = *base;
                    let base_dims = program.values[base].dims.clone();
                    let mut expected = 0u64;
                    let contiguous = non_empty.iter().all(|&op| {
                        let Some((op_base, op_start, op_stride)) = slices.get(&op) else {
                            return false;
                        };
                        let op_dims = &program.values[op].dims;
                        if *op_base != base
                            || !op_stride.iter().all(|&s| s == 1)
                            || op_start[dim] != expected
                        {
                            return false;
                        }
                        let full_other = (0..base_dims.len())
                            .all(|d| d == dim || (op_start[d] == 0 && op_dims[d] == base_dims[d]));
                        if !full_other {
                            return false;
                        }
                        expected += op_dims[dim];
                        true
                    });
                    if contiguous && expected == base_dims[dim] {
                        let fenced = fence_discarded_order(
                            program,
                            &mut kept,
                            base,
                            &node.operands,
                            &mut hosted,
                            &mut order_dependent,
                            &pure_operands,
                            &mut barrier_peers,
                            &mut gather_memo,
                        );
                        record_same(dst, fenced, &mut same, &mut order_dependent);
                        continue;
                    }
                }
            }
            // Rewrite `Gather(Concatenate([data, splat]), starts)` -> `Select(idx < N, Gather(data), splat)`
            // before general gather pullback so padded MoE gather tables drop their `[N + 1, D]` copy
            // and immediately compose with widening `Convert` pullback and predicated `@%p ld.global`.
            // Never cross `rime_no_fusion` or winning `TileLoop` `protected` value boundaries.
            if let (Op::Gather(gather), [src, starts], [dst]) =
                (&node.op, &node.operands[..], &node.results[..])
                && !program.is_no_fusion(&node)
                && !protected.contains(dst)
                && let Some(rewritten) = rewrite_gather_concat_splat(
                    program,
                    gather,
                    *src,
                    *starts,
                    *dst,
                    &concat_splats,
                    &gather_defs,
                    &hosted,
                    &mut order_dependent,
                    &mut known,
                    &mut gather_memo,
                    &mut kept,
                )
            {
                record_same(*dst, rewritten, &mut same, &mut order_dependent);
                continue;
            }
            // Pull a shrinking `Op::Gather` back through same-region elementwise ops, `Broadcast`,
            // and splat constants when the projected frontier reads <= half of `src`'s bytes
            // (or pull any `Op::Gather` back through a pure widening `Op::Convert` chain),
            // preserving `rime_no_fusion` and `protected` TileLoop boundaries.
            if let (Op::Gather(gather), [src, starts], [dst]) =
                (&node.op, &node.operands[..], &node.results[..])
                && !program.is_no_fusion(&node)
                && !protected.contains(dst)
                && let Some(pulled) = pull_back_gather(
                    program,
                    gather,
                    *src,
                    *starts,
                    *dst,
                    &gather_defs,
                    &hosted,
                    &mut order_dependent,
                    &mut known,
                    &mut gather_memo,
                    &mut kept,
                )
            {
                record_same(*dst, pulled, &mut same, &mut order_dependent);
                continue;
            }
            let made = match folded(program, &node, &known)? {
                Some(literals) => node.results.iter().zip(literals).map(|(value, literal)| constant(*value, literal)).collect(),
                None => vec![node],
            };
            for node in made {
                if let Op::Constant(literal) = &node.op {
                    let v = node.results[0];
                    if is_scalar_index_or_pred(&program.values[v]) {
                        pre_known.insert(v, literal.clone());
                    }
                    known.insert(v, literal.clone());
                }
                record_nonneg(program, &node, &known, &mut nonneg);
                if let Some(key) = key(program, &node, &mut bodies, &mut transfers_cache)
                    && !node.results.iter().any(|v| protected.contains(v))
                {
                    if let Some(first) = seen.get(&key) {
                        for (&from, &to) in node.results.iter().zip(first.iter()) {
                            record_same(from, to, &mut same, &mut order_dependent);
                        }
                        continue;
                    }
                    seen.insert(key, node.results.clone());
                }
                if let (Op::Transpose { dims }, &[src]) = (&node.op, &node.operands[..])
                    && !program.is_no_fusion(&node)
                {
                    transposes.insert(node.results[0], (src, dims.clone()));
                }
                if let (Op::Broadcast { dims }, &[src]) = (&node.op, &node.operands[..]) {
                    broadcasts.insert(node.results[0], (src, dims.clone()));
                }
                if let (Op::Unary(op @ (Unary::Not | Unary::Negate | Unary::Abs | Unary::Sign)), &[src], &[dst]) =
                    (&node.op, &node.operands[..], &node.results[..])
                {
                    unaries.insert(dst, (*op, src));
                }
                if let (Op::Binary(Binary::Remainder), &[lhs, _], &[dst]) =
                    (&node.op, &node.operands[..], &node.results[..])
                    && program.values[dst].element.is_signed()
                {
                    rems.insert(dst, lhs);
                }
                if let (Op::Compare(Compare::Ne), &[lhs, rhs], &[dst]) =
                    (&node.op, &node.operands[..], &node.results[..])
                    && program.values[lhs].element.is_signed()
                {
                    if let Some(c) = splat_int_val(program, &known, rhs) {
                        ne_preds.insert(dst, (lhs, c));
                    } else if let Some(c) = splat_int_val(program, &known, lhs) {
                        ne_preds.insert(dst, (rhs, c));
                    }
                }
                if let (Op::Convert, &[src]) = (&node.op, &node.operands[..]) {
                    let dst = node.results[0];
                    if program.values[src].element == Element::Pred && program.values[dst].element.is_integer() {
                        pred_converts.insert(dst, src);
                    }
                    if program.values[src].element.value_round_trips_in(program.values[dst].element) {
                        converts.insert(dst, src);
                    }
                }
                if let (Op::Select, &[p, yes, no], &[dst]) =
                    (&node.op, &node.operands[..], &node.results[..])
                {
                    selects.insert(dst, (p, yes, no));
                }
                if let (&[src], &[dst]) = (&node.operands[..], &node.results[..])
                    && is_same_bytes(&node.op, &program.values[src], &program.values[dst])
                {
                    let orig = same_bytes.get(&src).copied().unwrap_or(src);
                    same_bytes.insert(dst, orig);
                }
                if let Op::Concatenate { dim } = node.op
                    && !hosted.contains(&node.results[0])
                {
                    concats.insert(node.results[0], (dim, node.operands.clone()));
                }
                if let (Op::Slice { start, stride }, &[src]) = (&node.op, &node.operands[..]) {
                    slices.insert(node.results[0], (src, start.clone(), stride.clone()));
                }
                if let (Op::Pad { low, interior, .. }, &[src, pad_val], &[dst]) =
                    (&node.op, &node.operands[..], &node.results[..])
                    && !hosted.contains(&dst)
                    && !hosted.contains(&src)
                    && !hosted.contains(&pad_val)
                {
                    pads.insert(dst, (src, pad_val, low.clone(), interior.clone()));
                }
                if let (Op::DynamicUpdateSlice, [old, upd, starts @ ..], [dst]) =
                    (&node.op, &node.operands[..], &node.results[..])
                    && !hosted.contains(dst)
                    && !live_non_slice.contains(dst)
                    && let Some(fixed) = clamped_starts(program, *old, &program.values[*upd].dims, starts, &known)
                {
                    duses.insert(*dst, (*old, *upd, fixed));
                }
                if let (Op::Reverse { dims }, &[src], &[dst]) =
                    (&node.op, &node.operands[..], &node.results[..])
                {
                    rev_defs.insert(dst, (src, dims.clone()));
                    if !hosted.contains(&dst) && !live_non_slice.contains(&dst) {
                        reverses.insert(dst, (src, dims.clone()));
                    }
                }
                if let (Op::Reshape, &[src], &[dst]) = (&node.op, &node.operands[..], &node.results[..])
                    && !hosted.contains(&dst)
                    && !live_non_slice.contains(&dst)
                {
                    let k = prefix_reshape_len(&program.values[src], &program.values[dst]);
                    if k >= 1 {
                        prefix_reshapes.insert(dst, (src, k));
                    }
                }
                if is_gather_pullback_def(program, &node, &hosted, protected) {
                    gather_defs.insert(node.results[0], node.clone());
                }
                if let (Op::Concatenate { dim }, &[data_op, pad_op], &[dst]) =
                    (&node.op, &node.operands[..], &node.results[..])
                    && !program.is_no_fusion(&node)
                    && !protected.contains(&dst)
                    && !protected.contains(&data_op)
                    && !hosted.contains(&dst)
                    && !hosted.contains(&data_op)
                    && program.values[data_op].count() > 0
                    && program.values[pad_op].count() > 0
                    && let Some(lit) = known.get(&pad_op).and_then(|l| {
                        if l.splat {
                            Some(l.clone())
                        } else if program.values[pad_op].count() == 1 {
                            Some(Literal { bytes: l.bytes.clone(), splat: true })
                        } else {
                            None
                        }
                    })
                {
                    concat_splats.insert(dst, (*dim, data_op, lit));
                }
                if let (Op::Pad { low, interior }, &[data_op, pad_op], &[dst]) =
                    (&node.op, &node.operands[..], &node.results[..])
                    && !program.is_no_fusion(&node)
                    && !protected.contains(&dst)
                    && !protected.contains(&data_op)
                    && !hosted.contains(&dst)
                    && !hosted.contains(&data_op)
                    && program.values[data_op].count() > 0
                    && low.iter().all(|&x| x == 0)
                    && interior.iter().all(|&x| x == 0)
                    && let Some(lit) = known.get(&pad_op).filter(|l| l.splat || program.values[pad_op].count() == 1)
                {
                    let data_dims = &program.values[data_op].dims;
                    let dst_dims = &program.values[dst].dims;
                    let mut pad_dim: Option<usize> = None;
                    let mut single_tail = true;
                    for (d, (&a, &b)) in data_dims.iter().zip(dst_dims).enumerate() {
                        if b > a {
                            if pad_dim.is_some() {
                                single_tail = false;
                                break;
                            }
                            pad_dim = Some(d);
                        } else if b != a {
                            single_tail = false;
                            break;
                        }
                    }
                    if single_tail && let Some(dim) = pad_dim {
                        concat_splats.insert(
                            dst,
                            (dim, data_op, Literal { bytes: lit.bytes.clone(), splat: true }),
                        );
                    }
                }
                kept.push(node);
            }
        }
        program.bodies[body].nodes = kept;
    }
    if !same.is_empty() {
        propagate_same_origins(program, &same);
        let bodies: Vec<usize> = (0..program.bodies.len()).collect();
        rename(program, &bodies, &same);
    }
    sweep_dead_pure_ops(program);
    Ok(())
}

/// Transfers `checkpoint_name` origin labels from every `same`-eliminated value to its canonical
/// root before `rename` or placement, covering identity converts, full slices, CSE, shape round
/// trips, constant full-tensor `DynamicUpdateSlice` folding, and `fuse`'s `views.same` aliases.
pub(crate) fn propagate_same_origins(program: &mut Program, same: &HashMap<Value, Value>) {
    let mut pairs: Vec<(Value, Value)> = same.iter().map(|(&from, &to)| (from, to)).collect();
    pairs.sort_unstable_by_key(|&(from, _)| from);
    for (from, mut root) in pairs {
        while let Some(&next) = same.get(&root) {
            if next == root {
                break;
            }
            root = next;
        }
        if root == from {
            continue;
        }
        let Some(names) = program.origins.get(&from).map(|o| o.names.clone()) else {
            continue;
        };
        if names.is_empty() {
            continue;
        }
        let entry = program.origins.entry(root).or_default();
        for name in names {
            if !entry.names.contains(&name) {
                entry.names.push(name);
            }
        }
    }
}

fn resolve_same(same: &HashMap<Value, Value>, mut value: Value) -> Value {
    while let Some(&next) = same.get(&value) {
        if next == value {
            break;
        }
        value = next;
    }
    value
}

fn record_same(
    from: Value,
    to: Value,
    same: &mut HashMap<Value, Value>,
    order_dependent: &mut HashSet<Value>,
) {
    if order_dependent.contains(&from) {
        order_dependent.insert(to);
    }
    same.insert(from, to);
}

/// Records O(1) immediate reverse edges for pure nodes (and non-zero sibling peers for zero-byte
/// `Op::Barrier` results) so `fence_discarded_order` can walk non-pure ordering roots lazily with
/// a visited set only at actual discard sites (`O(|IR|)` overall instead of eager transitive sets).
fn record_order_edges(
    node: &Node,
    program: &Program,
    pure_operands: &mut HashMap<Value, Vec<Value>>,
    barrier_peers: &mut HashMap<Value, Vec<Value>>,
) {
    if is_pure_value_op(&node.op) {
        let deps: Vec<Value> = node.operands.iter().chain(&node.captures).copied().collect();
        for &r in &node.results {
            pure_operands.insert(r, deps.clone());
        }
    } else if matches!(node.op, Op::Barrier)
        && node.results.iter().any(|&r| program.values[r].bytes() == 0)
    {
        let nonzero: Vec<Value> = node
            .results
            .iter()
            .copied()
            .filter(|&r| program.values[r].bytes() > 0)
            .collect();
        if !nonzero.is_empty() {
            for &r in &node.results {
                if program.values[r].bytes() == 0 {
                    barrier_peers.insert(r, nonzero.clone());
                }
            }
        }
    }
}

/// Lazily collects non-pure ordering roots reachable from `seeds` through `pure_operands` using a
/// visited set. Zero-byte `Op::Barrier` roots also include their non-zero sibling barrier results
/// so runtime lowering (`device.rs`, which skips 0-byte tensor handles) preserves the graph edge.
fn collect_order_roots(
    seeds: &[Value],
    order_dependent: &HashSet<Value>,
    pure_operands: &HashMap<Value, Vec<Value>>,
    barrier_peers: &HashMap<Value, Vec<Value>>,
) -> Vec<Value> {
    let mut stack: Vec<Value> = seeds
        .iter()
        .copied()
        .filter(|v| order_dependent.contains(v))
        .collect();
    let mut visited: HashSet<Value> = stack.iter().copied().collect();
    let mut roots = Vec::new();
    let mut seen_roots: HashSet<Value> = HashSet::new();
    while let Some(v) = stack.pop() {
        if let Some(deps) = pure_operands.get(&v) {
            for &dep in deps {
                if order_dependent.contains(&dep) && visited.insert(dep) {
                    stack.push(dep);
                }
            }
        } else {
            if seen_roots.insert(v) {
                roots.push(v);
            }
            if let Some(peers) = barrier_peers.get(&v) {
                for &p in peers {
                    if seen_roots.insert(p) {
                        roots.push(p);
                    }
                }
            }
        }
    }
    roots
}

/// Preserves ordering edges from `discarded` operands when forwarding/canceling a pure op directly
/// to `kept_val`: lazily resolves discarded operands to their non-pure ordering roots (including
/// zero-byte tokens and empty tensors, plus any non-zero barrier sibling peers), excludes roots
/// already carried by `kept_val`, and emits a zero-copy `Op::Barrier` over `(kept_val, missing...)`
/// so discarded intermediate banks (`DUS`/`Concatenate`) can still be dead-swept cleanly.
#[allow(clippy::too_many_arguments)]
fn fence_discarded_order(
    program: &mut Program,
    kept_nodes: &mut Vec<Node>,
    kept_val: Value,
    discarded: &[Value],
    hosted: &mut HashSet<Value>,
    order_dependent: &mut HashSet<Value>,
    pure_operands: &HashMap<Value, Vec<Value>>,
    barrier_peers: &mut HashMap<Value, Vec<Value>>,
    gather_memo: &mut GatherMemo,
) -> Value {
    if !discarded.iter().any(|d| order_dependent.contains(d)) {
        return kept_val;
    }
    let kept_roots: HashSet<Value> =
        collect_order_roots(&[kept_val], order_dependent, pure_operands, barrier_peers)
            .into_iter()
            .collect();
    let discarded_roots =
        collect_order_roots(discarded, order_dependent, pure_operands, barrier_peers);
    let mut missing = Vec::new();
    for r in discarded_roots {
        if r != kept_val && !kept_roots.contains(&r) {
            missing.push(r);
        }
    }
    if missing.is_empty() {
        return kept_val;
    }
    let mut operands = Vec::with_capacity(1 + missing.len());
    let mut results = Vec::with_capacity(1 + missing.len());
    operands.push(kept_val);
    let fenced_kept = program.values.len();
    program.values.push(program.values[kept_val].clone());
    if let Some(orig) = program.origins.get(&kept_val).cloned() {
        program.origins.insert(fenced_kept, orig);
    }
    if hosted.contains(&kept_val) {
        hosted.insert(fenced_kept);
    }
    results.push(fenced_kept);
    for r in missing {
        operands.push(r);
        let unused = program.values.len();
        program.values.push(program.values[r].clone());
        if hosted.contains(&r) {
            hosted.insert(unused);
        }
        results.push(unused);
    }
    for &res in &results {
        order_dependent.insert(res);
    }
    let barrier = Node { op: Op::Barrier, operands, results, captures: Vec::new() };
    record_order_edges(&barrier, program, &mut HashMap::new(), barrier_peers);
    kept_nodes.push(barrier);
    gather_memo.clear();
    fenced_kept
}

/// Records `node`'s results in `order_dependent` whenever `node` is non-pure (e.g. `Barrier`,
/// `After`, collectives, control flow) or depends on an already order-dependent operand/capture.
/// Returns whether any new value was added.
pub(crate) fn mark_order_dependent(node: &Node, order_dependent: &mut HashSet<Value>) -> bool {
    let mut changed = false;
    if !is_pure_value_op(&node.op)
        || node.operands.iter().chain(&node.captures).any(|v| order_dependent.contains(v))
    {
        for &r in &node.results {
            changed |= order_dependent.insert(r);
        }
    }
    changed
}

/// Computes the whole-program set of values carrying a non-pure ordering dependency across all
/// bodies, captures, calls, composites, and loop-carried arguments so neither `flat` nor `simplify`
/// drops an ordering edge (including captured outer barriers inside `Case`/`While`).
pub(crate) fn order_dependent_values(program: &Program) -> HashSet<Value> {
    let mut ordered = HashSet::new();
    let mut grew = true;
    while grew {
        grew = false;
        for body in &program.bodies {
            for node in &body.nodes {
                grew |= mark_order_dependent(node, &mut ordered);
                match &node.op {
                    Op::While { condition, body: turn } => {
                        for (&op, (&ca, &ba)) in node
                            .operands
                            .iter()
                            .zip(program.bodies[*condition].args.iter().zip(&program.bodies[*turn].args))
                        {
                            if ordered.contains(&op) {
                                grew |= ordered.insert(ca);
                                grew |= ordered.insert(ba);
                            }
                        }
                        for (&res, (&ca, &ba)) in program.bodies[*turn]
                            .results
                            .iter()
                            .zip(program.bodies[*condition].args.iter().zip(&program.bodies[*turn].args))
                        {
                            if ordered.contains(&res) {
                                grew |= ordered.insert(ca);
                                grew |= ordered.insert(ba);
                            }
                        }
                    }
                    Op::Call { function } | Op::Composite(crate::program::Composite { function, .. }) => {
                        let callee = &program.bodies[program.functions[*function].body];
                        for (&op, &arg) in node.operands.iter().zip(&callee.args) {
                            if ordered.contains(&op) {
                                grew |= ordered.insert(arg);
                            }
                        }
                    }
                    Op::Manual { body: inner, .. } => {
                        for (&op, &arg) in node.operands.iter().zip(&program.bodies[*inner].args) {
                            if ordered.contains(&op) {
                                grew |= ordered.insert(arg);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    ordered
}

/// Pure single-body value ops with no side effects, ordering semantics, or nested bodies.
const fn is_pure_value_op(op: &Op) -> bool {
    is_each(op)
        || matches!(
            op,
            Op::Constant(_)
                | Op::Iota { .. }
                | Op::BitcastBytes
                | Op::Concatenate { .. }
                | Op::Pad { .. }
                | Op::DynamicUpdateSlice
                | Op::Gather(_)
                | Op::Dot(_)
                | Op::Grouped(_)
                | Op::Same
                | Op::PartitionId
                | Op::ReplicaId
        )
}

/// Removes unreferenced pure single-body ops (such as intermediate broadcasts/reshapes left dead
/// after `same` forwarding) so downstream fusion never treats dead nodes as escaping consumers.
fn sweep_dead_pure_ops(program: &mut Program) {
    let mut live: HashSet<Value> = HashSet::new();
    for body in &program.bodies {
        live.extend(&body.results);
        for node in &body.nodes {
            if !is_pure_value_op(&node.op) {
                live.extend(&node.operands);
                live.extend(&node.captures);
            }
        }
    }
    let mut grew = true;
    while grew {
        grew = false;
        for body in program.bodies.iter().rev() {
            for node in body.nodes.iter().rev() {
                if !is_pure_value_op(&node.op) || node.results.iter().any(|r| live.contains(r)) {
                    for &v in node.operands.iter().chain(&node.captures) {
                        grew |= live.insert(v);
                    }
                }
            }
        }
    }
    for body in &mut program.bodies {
        body.nodes
            .retain(|node| !is_pure_value_op(&node.op) || node.results.iter().any(|r| live.contains(r)));
    }
}

fn constant(value: Value, literal: Literal) -> Node {
    Node { op: Op::Constant(literal), operands: Vec::new(), results: vec![value], captures: Vec::new() }
}

/// Whether `op` preserves exact contiguous element order without changing element type
/// (`Op::Reshape` or a unit-dimension `Op::Broadcast`).
pub(crate) fn is_same_bytes(op: &Op, src: &Shape, dst: &Shape) -> bool {
    if src.element != dst.element || src.count() != dst.count() {
        return false;
    }
    match op {
        Op::Reshape => true,
        Op::Broadcast { dims } => dims.is_sorted(),
        _ => false,
    }
}

/// What makes `node` alike to others, where it computes nothing but its results of its operands. An exchange is met by
/// other devices, and what goes on in a loop, a branch or a device's own part has values of its own.
fn key(
    program: &Program,
    node: &Node,
    bodies: &mut BodyInterner,
    transfers_cache: &mut HashMap<usize, bool>,
) -> Option<Key> {
    let own = matches!(
        node.op,
        Op::Exchange(_)
            | Op::While { .. }
            | Op::Case { .. }
            | Op::Manual { .. }
            | Op::Unknown(_)
            | Op::Barrier
            | Op::After
            | Op::Send { .. }
            | Op::Recv { .. }
            | Op::CustomCall(_)
    );
    if own {
        return None;
    }
    if let Op::Composite(c) = &node.op {
        let body = program.functions[c.function].body;
        let has_transfers = *transfers_cache
            .entry(body)
            .or_insert_with(|| crate::frames::transfers_in(program, &[body]));
        if has_transfers {
            return None;
        }
    }
    let results = node.results.iter().map(|value| program.values[*value].clone()).collect();
    let op = op_key(program, &node.op, bodies);
    let no_fusion = program.is_no_fusion(node);
    Some(Key { op, operands: node.operands.clone(), captures: node.captures.clone(), results, no_fusion })
}

/// Exhaustive, `format!`-free op key matching `what`/`body_text` equivalence while interning
/// sub-body structure into compact `BodyKeyId`s.
fn op_key(program: &Program, op: &Op, bodies: &mut BodyInterner) -> OpKey {
    match op {
        Op::Constant(literal) => OpKey::Constant(literal.clone()),
        Op::Iota { dim } => OpKey::Iota(*dim),
        Op::Unary(u) => OpKey::Unary(*u),
        Op::Binary(b) => OpKey::Binary(*b),
        Op::Compare(c) => OpKey::Compare(*c),
        Op::Order(c) => OpKey::Order(*c),
        Op::Select => OpKey::Unit(UnitOp::Select),
        Op::Clamp => OpKey::Unit(UnitOp::Clamp),
        Op::Fma => OpKey::Unit(UnitOp::Fma),
        Op::Convert => OpKey::Unit(UnitOp::Convert),
        Op::Bitcast => OpKey::Unit(UnitOp::Bitcast),
        Op::BitcastBytes => OpKey::Unit(UnitOp::BitcastBytes),
        Op::Broadcast { dims } => OpKey::Broadcast(dims.clone()),
        Op::Reshape => OpKey::Unit(UnitOp::Reshape),
        Op::Transpose { dims } => OpKey::Transpose(dims.clone()),
        Op::Slice { start, stride } => OpKey::Slice(start.clone(), stride.clone()),
        Op::Concatenate { dim } => OpKey::Concatenate(*dim),
        Op::Pad { low, interior } => OpKey::Pad(low.clone(), interior.clone()),
        Op::Reverse { dims } => OpKey::Reverse(dims.clone()),
        Op::DynamicSlice => OpKey::Unit(UnitOp::DynamicSlice),
        Op::DynamicUpdateSlice => OpKey::Unit(UnitOp::DynamicUpdateSlice),
        Op::Gather(g) => OpKey::Gather(g.clone()),
        Op::Scatter(s) => OpKey::Scatter(s.clone()),
        Op::Sort { dim, body } => OpKey::Sort(*dim, body_key(program, *body, bodies)),
        Op::Merge { body, pass } => OpKey::Merge(*pass, body_key(program, *body, bodies)),
        Op::Dot(d) => OpKey::Dot(d.clone()),
        Op::Grouped(g) => OpKey::Grouped(*g),
        Op::Reduce { dims, body } => OpKey::Reduce(dims.clone(), body_key(program, *body, bodies)),
        Op::While { condition, body } => OpKey::While(
            *condition,
            *body,
            body_key(program, *condition, bodies),
            body_key(program, *body, bodies),
        ),
        Op::Case { bodies: arms } => {
            let ids = arms.iter().map(|&b| body_key(program, b, bodies)).collect();
            OpKey::Case(arms.clone(), ids)
        }
        Op::Call { function } => OpKey::Call(*function),
        Op::Composite(c) => OpKey::Composite {
            name: c.name.clone(),
            version: c.version,
            attrs: c.attrs.iter().map(|(k, v)| (k.clone(), SettingKey::from(v))).collect(),
            body: body_key(program, program.functions[c.function].body, bodies),
        },
        Op::Same => OpKey::Unit(UnitOp::Same),
        Op::Barrier => OpKey::Unit(UnitOp::Barrier),
        Op::Place(space) => OpKey::Place(*space),
        Op::Constrain(sharding) => OpKey::Constrain(sharding.clone()),
        Op::PropagationBarrier { forward, backward } => OpKey::PropagationBarrier(*forward, *backward),
        Op::Manual { body, inputs, outputs, manual } => OpKey::Manual {
            body_id: *body,
            body: body_key(program, *body, bodies),
            inputs: inputs.clone(),
            outputs: outputs.clone(),
            manual: manual.clone(),
        },
        Op::Exchange(ex) => OpKey::Exchange(ex.clone()),
        Op::PartitionId => OpKey::Unit(UnitOp::PartitionId),
        Op::ReplicaId => OpKey::Unit(UnitOp::ReplicaId),
        Op::After => OpKey::Unit(UnitOp::After),
        Op::Send { channel } => OpKey::Send(*channel),
        Op::Recv { channel } => OpKey::Recv(*channel),
        Op::CustomCall(call) => OpKey::CustomCall(call.clone()),
        Op::Unknown(name) => OpKey::Unknown(name.clone()),
    }
}

/// Interns the structural key of `body_id` (values by local definition order, captured values by
/// ID) into a compact collision-checked [`BodyKeyId`].
fn body_key(program: &Program, body_id: usize, bodies: &mut BodyInterner) -> BodyKeyId {
    if let Some(&id) = bodies.by_body.get(&body_id) {
        return id;
    }
    let body = &program.bodies[body_id];
    let mut names: HashMap<Value, usize> = HashMap::with_capacity(body.args.len() + body.nodes.len());
    let mut arg_shapes = Vec::with_capacity(body.args.len());
    for &arg in &body.args {
        names.insert(arg, names.len());
        arg_shapes.push(program.values[arg].clone());
    }
    let mut nodes = Vec::with_capacity(body.nodes.len());
    for node in &body.nodes {
        let reads = node
            .operands
            .iter()
            .chain(&node.captures)
            .map(|&v| names.get(&v).copied().map_or(BodyVal::Around(v), BodyVal::Local))
            .collect();
        let op = op_key(program, &node.op, bodies);
        let mut result_shapes = Vec::with_capacity(node.results.len());
        for &result in &node.results {
            names.insert(result, names.len());
            result_shapes.push(program.values[result].clone());
        }
        nodes.push(BodyNodeKey { op, reads, result_shapes, no_fusion: program.is_no_fusion(node) });
    }
    let results = body
        .results
        .iter()
        .map(|&v| names.get(&v).copied().map_or(BodyVal::Around(v), BodyVal::Local))
        .collect();
    let built = BodyKey { arg_shapes, nodes, results };
    let next_id = BodyKeyId(bodies.interned.len());
    let id = *bodies.interned.entry(built).or_insert(next_id);
    bodies.by_body.insert(body_id, id);
    id
}

/// Whether `op` computes each output element purely from the same-coordinate elements of its operands.
const fn is_pointwise(op: &Op) -> bool {
    matches!(
        op,
        Op::Unary(_)
            | Op::Binary(_)
            | Op::Compare(_)
            | Op::Order(_)
            | Op::Select
            | Op::Clamp
            | Op::Fma
            | Op::Convert
            | Op::Bitcast
    )
}

/// Whether each element that `op` makes is of an element of each operand at one place, by itself: so of operands that
/// each hold one value everywhere, it makes one.
const fn is_each(op: &Op) -> bool {
    is_pointwise(op) || op.is_move()
}

/// Whether `node`'s op and element types are eligible for compile-time constant folding in [`folded`].
fn can_fold_op(program: &Program, node: &Node) -> bool {
    if matches!(node.op, Op::BitcastBytes)
        || (matches!(node.op, Op::Reshape)
            && program.values[node.operands[0]].element != program.values[node.results[0]].element)
    {
        // A repeated wide element need not have identical sub-elements or lanes.
        return false;
    }
    let computes = !matches!(
        node.op,
        Op::Constant(_)
            | Op::Exchange(_)
            | Op::While { .. }
            | Op::Case { .. }
            | Op::Call { .. }
            | Op::Composite(_)
            | Op::Manual { .. }
            | Op::PartitionId
            | Op::ReplicaId
            | Op::Constrain(_)
            | Op::PropagationBarrier { .. }
            | Op::Place(_)
            | Op::Barrier
            | Op::Unknown(_)
            | Op::After
            | Op::Send { .. }
            | Op::Recv { .. }
            | Op::CustomCall(_)
    );
    computes
        && node
            .operands
            .iter()
            .chain(&node.captures)
            .chain(&node.results)
            .all(|value| program.values[*value].element.is_number())
}

#[derive(Clone, Copy)]
enum FoldKind {
    SplatEach,
    WithinBudget,
}

/// Shared splat and byte-budget eligibility rule for [`folded`] and [`folds_to_literals`].
fn fold_eligibility(op: &Op, all_splat: bool, held: usize, made: usize) -> Option<FoldKind> {
    if all_splat && is_each(op) {
        Some(FoldKind::SplatEach)
    } else if made <= held {
        Some(FoldKind::WithinBudget)
    } else {
        None
    }
}

/// Abstract counterpart of [`folded`]: given `known` values with `(guaranteed_splat, min_held_bytes)`,
/// returns the sound `(guaranteed_splat, min_held_bytes)` lower bound of `node`'s results when
/// [`folded`] is guaranteed to fold `node` to compile-time literals (e.g. after loop-counter
/// substitution in `apart`), accounting for [`literal`] compressing multi-element all-equal outputs
/// to a single element.
pub(crate) fn folds_to_literals(
    program: &Program,
    node: &Node,
    known: &HashMap<Value, (bool, usize)>,
) -> Option<Vec<(bool, usize)>> {
    if !can_fold_op(program, node) {
        return None;
    }
    let inputs: Vec<(bool, usize)> = node
        .operands
        .iter()
        .chain(&node.captures)
        .map(|value| known.get(value).copied())
        .collect::<Option<_>>()?;
    let all_splat = inputs.iter().all(|(splat, _)| *splat);
    let min_held: usize = inputs.iter().map(|(_, bytes)| *bytes).sum();
    let made: usize = node.results.iter().map(|&r| program.values[r].bytes()).sum();
    match fold_eligibility(&node.op, all_splat, min_held, made)? {
        FoldKind::SplatEach => Some(
            node.results
                .iter()
                .map(|&r| (true, program.values[r].element.bytes()))
                .collect(),
        ),
        FoldKind::WithinBudget => Some(
            node.results
                .iter()
                .map(|&r| {
                    let s = &program.values[r];
                    (s.count() == 1, s.bytes().min(s.element.bytes()))
                })
                .collect(),
        ),
    }
}

/// The constants that `node` makes, where constants alone make it, the reference computes it, and what they hold is no
/// more than its operands hold: as many bytes, or one element where it makes one value everywhere.
fn folded(program: &Program, node: &Node, known: &HashMap<Value, Literal>) -> Result<Option<Vec<Literal>>, Error> {
    if !can_fold_op(program, node) {
        return Ok(None);
    }
    let read: Vec<Value> = node.operands.iter().chain(&node.captures).copied().collect();
    let Some(literals) = read.iter().map(|value| known.get(value)).collect::<Option<Vec<&Literal>>>() else {
        return Ok(None);
    };
    let shapes: Vec<&Shape> = read.iter().map(|value| &program.values[*value]).collect();
    let made: Vec<&Shape> = node.results.iter().map(|value| &program.values[*value]).collect();
    let all_splat = literals.iter().all(|literal| literal.splat);
    let held = literals.iter().map(|literal| literal.bytes.len()).sum::<usize>();
    let made_bytes = made.iter().map(|shape| shape.bytes()).sum::<usize>();
    if matches!(fold_eligibility(&node.op, all_splat, held, made_bytes), Some(FoldKind::SplatEach)) {
        let one = |shape: &Shape| Shape { element: shape.element, dims: Vec::new() };
        let bytes = if node.op.is_move() {
            literals[0].bytes.clone()
        } else {
            let (ones, made) = (shapes.iter().map(|shape| one(shape)).collect::<Vec<_>>(), one(made[0]));
            let ins: Vec<&[u8]> = literals.iter().map(|literal| &literal.bytes[..]).collect();
            let mut computed = eval::compute(program, &node.op, &ones.iter().collect::<Vec<_>>(), &ins, &[&made])?;
            computed.swap_remove(0)
        };
        return Ok(Some(vec![Literal { bytes, splat: true }]));
    }
    if matches!(node.op, Op::Concatenate { .. }) && made[0].count() > 0 {
        let mut non_empty = shapes.iter().zip(&literals).filter(|(s, _)| s.count() > 0);
        if let Some((_, first)) = non_empty.next()
            && first.splat
            && non_empty.all(|(_, lit)| lit.splat && lit.bytes == first.bytes)
        {
            return Ok(Some(vec![Literal { bytes: first.bytes.clone(), splat: true }]));
        }
    }
    if matches!(node.op, Op::Pad { .. })
        && made[0].count() > 0
        && literals[1].splat
        && (shapes[0].count() == 0 || (literals[0].splat && literals[0].bytes == literals[1].bytes))
    {
        return Ok(Some(vec![Literal { bytes: literals[1].bytes.clone(), splat: true }]));
    }
    if fold_eligibility(&node.op, false, held, made_bytes).is_none() {
        return Ok(None);
    }
    let ins: Vec<Bytes> = (literals.iter().zip(&shapes))
        .map(|(literal, shape)| eval::literal(literal, shape).map(Rc::new))
        .collect::<Result<_, _>>()?;
    let results = eval::node(program, node, ins, &Alone(0), None)?;
    Ok(Some(results.iter().zip(&made).map(|(bytes, shape)| literal(bytes, shape)).collect()))
}

/// Clamped constant starts for a `DynamicSlice` or `DynamicUpdateSlice` of `to` within `of`.
fn clamped_starts(
    program: &Program,
    of: Value,
    to: &[u64],
    starts: &[Value],
    known: &HashMap<Value, Literal>,
) -> Option<Vec<u64>> {
    let from = &program.values[of].dims;
    starts
        .iter()
        .zip(from.iter().zip(to))
        .map(|(start, (from, to))| {
            let element = program.values[*start].element;
            let at = Number::read(element, &known.get(start)?.bytes).integer(element);
            u64::try_from(at.clamp(0, i128::from(from - to))).ok()
        })
        .collect()
}

/// `node`, or where it is a dynamic slice at starts that are constants, the slice there: each start moved in as far as
/// the slice then fits, as a dynamic slice moves it. A layer of a scan written out turn by turn is so (`apart`).
fn sliced(program: &Program, node: Node, known: &HashMap<Value, Literal>) -> Node {
    let (Op::DynamicSlice, [of, starts @ ..]) = (&node.op, &node.operands[..]) else {
        return node;
    };
    let to = &program.values[node.results[0]].dims;
    match clamped_starts(program, *of, to, starts, known) {
        Some(start) => Node { op: Op::Slice { stride: vec![1; start.len()], start }, operands: vec![*of], ..node },
        None => node,
    }
}

/// `bytes` of `shape` as a literal: one element where there are some, all the same.
fn literal(bytes: &[u8], shape: &Shape) -> Literal {
    let size = shape.element.bytes();
    let mut elements = bytes.chunks_exact(size);
    match elements.next() {
        Some(first) if elements.all(|element| element == first) => Literal { bytes: first.to_vec(), splat: true },
        _ => Literal { bytes: bytes.to_vec(), splat: false },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two calls of one function on the same operand, as a decode's layers each ask for the places of their rows by a
    /// sum over a window, compute the same: once, and so does what is made of either.
    #[test]
    fn what_two_calls_compute_of_the_same_is_computed_once() {
        let (rows, floats) = ("tensor<64x1xi32>", "tensor<64x1xf32>");
        let module = format!(
            "\"builtin.module\"() ({{
               \"func.func\"() <{{sym_name = \"main\", function_type = ({rows}) -> ({floats}, {floats})}}> ({{
                 ^bb0(%x: {rows}):
                 %a = \"func.call\"(%x) <{{callee = @cumsum}}> : ({rows}) -> {rows}
                 %b = \"func.call\"(%x) <{{callee = @cumsum}}> : ({rows}) -> {rows}
                 %fa = \"stablehlo.convert\"(%a) : ({rows}) -> {floats}
                 %fb = \"stablehlo.convert\"(%b) : ({rows}) -> {floats}
                 %ca = \"stablehlo.cosine\"(%fa) : ({floats}) -> {floats}
                 %cb = \"stablehlo.cosine\"(%fb) : ({floats}) -> {floats}
                 \"func.return\"(%ca, %cb) : ({floats}, {floats}) -> ()
               }}) : () -> ()
               \"func.func\"() <{{sym_name = \"cumsum\", sym_visibility = \"private\", function_type = ({rows}) -> {rows}}}> ({{
                 ^bb0(%arg: {rows}):
                 %z = \"stablehlo.constant\"() <{{value = dense<0> : tensor<i32>}}> : () -> tensor<i32>
                 %w = \"stablehlo.reduce_window\"(%arg, %z) <{{window_dimensions = array<i64: 1, 1>}}> ({{
                   ^bb0(%l: tensor<i32>, %r: tensor<i32>):
                   %s = \"stablehlo.add\"(%l, %r) : (tensor<i32>, tensor<i32>) -> tensor<i32>
                   \"stablehlo.return\"(%s) : (tensor<i32>) -> ()
                 }}) : ({rows}, tensor<i32>) -> {rows}
                 \"func.return\"(%w) : ({rows}) -> ()
               }}) : () -> ()
             }}) : () -> ()"
        );
        let program = Program::read(module.as_bytes()).expect("a program");
        let mut program = crate::flat::flat(&program).expect("a flat program");
        simplify(&mut program).expect("simplified");
        let cosines = program.bodies.iter().flat_map(|body| &body.nodes);
        let cosines = cosines.filter(|node| matches!(node.op, Op::Unary(crate::program::Unary::Cosine))).count();
        assert_eq!(cosines, 1);
    }

    /// Calls of a function that calls another for the sums of all before each element, on one operand, as each of an
    /// expert layer's products asks for where its groups end, are one sum.
    #[test]
    fn calls_of_a_running_sum_on_one_operand_are_one() {
        let (counts, ends) = ("tensor<16xi32>", "tensor<17xi32>");
        let module = format!(
            "\"builtin.module\"() ({{
               \"func.func\"() <{{sym_name = \"main\", function_type = ({counts}) -> ({ends}, {ends}, {ends})}}> ({{
                 ^bb0(%x: {counts}):
                 %z = \"stablehlo.constant\"() <{{value = dense<0> : tensor<1xi32>}}> : () -> tensor<1xi32>
                 %a = \"func.call\"(%x) <{{callee = @outer}}> : ({counts}) -> {counts}
                 %b = \"func.call\"(%x) <{{callee = @outer}}> : ({counts}) -> {counts}
                 %c = \"func.call\"(%x) <{{callee = @outer}}> : ({counts}) -> {counts}
                 %ea = \"stablehlo.concatenate\"(%z, %a) <{{dimension = 0 : i64}}> : (tensor<1xi32>, {counts}) -> {ends}
                 %eb = \"stablehlo.concatenate\"(%z, %b) <{{dimension = 0 : i64}}> : (tensor<1xi32>, {counts}) -> {ends}
                 %ec = \"stablehlo.concatenate\"(%z, %c) <{{dimension = 0 : i64}}> : (tensor<1xi32>, {counts}) -> {ends}
                 \"func.return\"(%ea, %eb, %ec) : ({ends}, {ends}, {ends}) -> ()
               }}) : () -> ()
               \"func.func\"() <{{sym_name = \"outer\", sym_visibility = \"private\", function_type = ({counts}) -> {counts}}}> ({{
                 ^bb0(%arg: {counts}):
                 %s = \"func.call\"(%arg) <{{callee = @inner}}> : ({counts}) -> {counts}
                 \"func.return\"(%s) : ({counts}) -> ()
               }}) : () -> ()
               \"func.func\"() <{{sym_name = \"inner\", sym_visibility = \"private\", function_type = ({counts}) -> {counts}}}> ({{
                 ^bb0(%arg: {counts}):
                 %zero = \"stablehlo.constant\"() <{{value = dense<0> : tensor<i32>}}> : () -> tensor<i32>
                 %w = \"stablehlo.reduce_window\"(%arg, %zero) <{{padding = dense<[[15, 0]]> : tensor<1x2xi64>,
                   window_dimensions = array<i64: 16>}}> ({{
                   ^bb0(%l: tensor<i32>, %r: tensor<i32>):
                   %sum = \"stablehlo.add\"(%l, %r) : (tensor<i32>, tensor<i32>) -> tensor<i32>
                   \"stablehlo.return\"(%sum) : (tensor<i32>) -> ()
                 }}) : ({counts}, tensor<i32>) -> {counts}
                 \"func.return\"(%w) : ({counts}) -> ()
               }}) : () -> ()
             }}) : () -> ()"
        );
        let program = Program::read(module.as_bytes()).expect("a program");
        let mut program = crate::flat::flat(&program).expect("a flat program");
        simplify(&mut program).expect("simplified");
        let nodes = program.bodies.iter().flat_map(|body| &body.nodes);
        let joined = nodes.filter(|node| matches!(node.op, Op::Concatenate { .. })).count();
        assert_eq!(joined, 1, "{:?}", program.bodies[program.main().body].nodes);
    }

    /// A valid zero-result unary `stablehlo.if` (`Op::Case`) must simplify cleanly without
    /// assuming every unary operation produces a result.
    #[test]
    fn zero_result_case_simplifies_without_panic() {
        let module = "\"builtin.module\"() ({
           \"func.func\"() <{sym_name = \"main\", function_type = (tensor<i1>, tensor<4xf32>) -> tensor<4xf32>}> ({
             ^bb0(%p: tensor<i1>, %x: tensor<4xf32>):
             \"stablehlo.if\"(%p) ({
               \"stablehlo.return\"() : () -> ()
             }, {
               \"stablehlo.return\"() : () -> ()
             }) : (tensor<i1>) -> ()
             \"func.return\"(%x) : (tensor<4xf32>) -> ()
           }) : () -> ()
         }) : () -> ()";
        let program = Program::read(module.as_bytes()).expect("a program");
        let mut program = crate::flat::flat(&program).expect("a flat program");
        simplify(&mut program).expect("simplified");
    }

    #[test]
    fn singleton_and_constant_gather_slice_broadcast_and_algebraic_identities_match_host() {
        use crate::fuse::tests::Maker;

        let mut m = Maker::new(187790);
        let one_row = m.param(Element::F32, &[1, 4]);
        let table = m.param(Element::F32, &[4, 6]);
        let dyn_idx = m.param(Element::S32, &[3]);
        let iv = m.param(Element::S32, &[4]);
        let bv = m.param(Element::Pred, &[4]);
        let fv = m.param(Element::F32, &[4]);

        // 1. Singleton-group `Gather([1, 4], dyn_idx: [3]) -> [3, 4]` (expanding: dst > src!)
        //    must lower directly to `Broadcast`, eliminating `Op::Gather` inside `simplify()`.
        let g_single = Gather {
            from: vec![
                Along { start: Some(0), at: None, size: 1 },
                Along { start: None, at: Some(1), size: 4 },
            ],
            starts: vec![Some(0)],
        };
        let out_single = m.op(0, Op::Gather(g_single), &[one_row, dyn_idx], (Element::F32, &[3, 4]));

        // 2. Constant single-tuple & splat `Gather` with negative / OOB clamping -> static `Slice`.
        let g_splat_6 = Gather {
            from: vec![
                Along { start: Some(0), at: None, size: 1 },
                Along { start: None, at: Some(1), size: 6 },
            ],
            starts: vec![Some(0)],
        };
        let idx_oob = m.splat(0, Element::S32, &[3], 99);
        let out_splat_g = m.op(0, Op::Gather(g_splat_6), &[table, idx_oob], (Element::F32, &[3, 6]));
        let idx_neg = m.splat(0, Element::S32, &[], -7);
        let g_scalar = Gather {
            from: vec![
                Along { start: Some(0), at: None, size: 1 },
                Along { start: None, at: Some(0), size: 6 },
            ],
            starts: Vec::new(),
        };
        let out_scalar_g = m.op(0, Op::Gather(g_scalar), &[table, idx_neg], (Element::F32, &[6]));

        // 3. `Broadcast(Broadcast)` + `Slice(Broadcast)` (including size-1 stretched dim) + `Slice(Slice)`.
        let b1 = m.op(0, Op::Broadcast { dims: vec![0, 1] }, &[one_row], (Element::F32, &[6, 4]));
        let b2 = m.op(0, Op::Broadcast { dims: vec![1, 2] }, &[b1], (Element::F32, &[2, 6, 4]));
        let sb = m.op(
            0,
            Op::Slice { start: vec![1, 2, 1], stride: vec![1, 2, 1] },
            &[b2],
            (Element::F32, &[1, 2, 3]),
        );
        let s1 = m.op(
            0,
            Op::Slice { start: vec![1, 1], stride: vec![1, 1] },
            &[table],
            (Element::F32, &[3, 5]),
        );
        let out_ss = m.op(
            0,
            Op::Slice { start: vec![1, 2], stride: vec![1, 2] },
            &[s1],
            (Element::F32, &[2, 2]),
        );

        // 4. Integer & `Pred` algebraic identities + `!bit_observed` float `* 1.0` / `/ 1.0`
        //    (into `Compare`), while preserving `bit_observed` float `* 1.0` and `Add(-0.0, +0.0)`.
        let izero = m.splat(0, Element::S32, &[4], 0);
        let ione = m.splat(0, Element::S32, &[4], 1);
        let i1 = m.op(0, Op::Binary(Binary::Add), &[iv, izero], (Element::S32, &[4]));
        let i2 = m.op(0, Op::Binary(Binary::Multiply), &[i1, ione], (Element::S32, &[4]));
        let i3 = m.op(0, Op::Binary(Binary::Divide), &[i2, ione], (Element::S32, &[4]));
        let i4 = m.op(0, Op::Binary(Binary::Xor), &[i3, izero], (Element::S32, &[4]));
        let i5 = m.op(0, Op::Binary(Binary::And), &[i4, i4], (Element::S32, &[4]));
        let iz = m.op(0, Op::Binary(Binary::Multiply), &[iv, izero], (Element::S32, &[4]));
        let out_int = m.op(0, Op::Binary(Binary::Add), &[i5, iz], (Element::S32, &[4]));

        let ptrue = m.splat(0, Element::Pred, &[4], 1);
        let pfalse = m.splat(0, Element::Pred, &[4], 0);
        let bnot = m.op(0, Op::Unary(Unary::Not), &[bv], (Element::Pred, &[4]));
        let bnot2 = m.op(0, Op::Unary(Unary::Not), &[bnot], (Element::Pred, &[4]));
        let bsel = m.op(0, Op::Select, &[bnot2, ptrue, pfalse], (Element::Pred, &[4]));
        let bsame = m.op(0, Op::Compare(Compare::Eq), &[iv, iv], (Element::Pred, &[4]));
        let out_pred = m.op(0, Op::Binary(Binary::And), &[bsel, bsame], (Element::Pred, &[4]));

        let fone = m.op(
            0,
            Op::Constant(Literal { bytes: 1.0f32.to_le_bytes().to_vec(), splat: true }),
            &[],
            (Element::F32, &[4]),
        );
        let fzero = m.op(
            0,
            Op::Constant(Literal { bytes: 0.0f32.to_le_bytes().to_vec(), splat: true }),
            &[],
            (Element::F32, &[4]),
        );
        let fm1 = m.op(0, Op::Binary(Binary::Multiply), &[fv, fone], (Element::F32, &[4]));
        let fm1_div = m.op(0, Op::Binary(Binary::Divide), &[fm1, fone], (Element::F32, &[4]));
        let out_fm1_cmp = m.op(0, Op::Compare(Compare::Lt), &[fm1_div, fzero], (Element::Pred, &[4]));
        // Returned directly -> `bit_observed`: MUST NOT fold away `Multiply(fv, 1.0)`.
        let out_fm1_obs = m.op(0, Op::Binary(Binary::Multiply), &[fv, fone], (Element::F32, &[4]));
        // `Add(-0.0, +0.0)` MUST produce `+0.0` (must NOT be simplified away to `fv`).
        let out_fadd0 = m.op(0, Op::Binary(Binary::Add), &[fv, fzero], (Element::F32, &[4]));

        let orig = m.returns(&[
            out_single, out_splat_g, out_scalar_g, sb, out_ss, out_int, out_pred, out_fm1_cmp, out_fm1_obs, out_fadd0,
        ]);
        // Pass the already-flat graph directly to `simplify` (without `flat::flat`) so the
        // singleton-group `Op::Gather` exercises `simplify`'s own top-level projection path.
        let mut simp = orig.clone();
        simplify(&mut simp).expect("simplify");

        let nodes = &simp.body_of(simp.main).nodes;
        let ops: Vec<&Op> = nodes.iter().map(|n| &n.op).collect();
        assert!(!ops.iter().any(|op| matches!(op, Op::Gather(_))), "all 3 Gathers must simplify away: {ops:?}");
        assert!(
            !ops.iter().any(|op| matches!(op, Op::Unary(Unary::Not) | Op::Select | Op::Compare(Compare::Eq))),
            "Pred/Compare(Eq)/Select identities must simplify away: {ops:?}"
        );
        assert!(
            !ops.iter().any(|op| matches!(op, Op::Binary(Binary::Divide | Binary::Xor | Binary::And))),
            "integer/float div/xor/and identities must simplify away: {ops:?}"
        );
        assert_eq!(
            ops.iter().filter(|op| matches!(op, Op::Binary(Binary::Multiply))).count(),
            1,
            "non-bit-observed float/int multiplies must fold while bit-observed float * 1.0 stays: {ops:?}"
        );
        let cmp_node = nodes
            .iter()
            .find(|n| matches!(n.op, Op::Compare(Compare::Lt)))
            .expect("payload-blind Compare(Lt) preserved");
        assert_eq!(cmp_node.operands[0], fv, "Compare(Lt) must read fv directly after *1 /1 elision");
        let ss_node = nodes.iter().find(|n| n.results == [out_ss]).expect("composed Slice(Slice) present");
        assert_eq!(ss_node.operands, [table], "Slice(Slice) must compose directly onto table");
        let sb_node = nodes.iter().find(|n| n.results == [sb]).expect("pulled Slice(Broadcast) present");
        assert!(matches!(sb_node.op, Op::Broadcast { .. }), "Slice(Broadcast) must pull slice below broadcast");
        let sb_slice = nodes.iter().find(|n| n.results == sb_node.operands).expect("base slice present");
        assert_eq!(sb_slice.operands, [one_row], "pulled slice must read one_row directly");
        assert!(
            ops.iter().any(|op| matches!(op, Op::Binary(Binary::Add))),
            "float Add(fv, +0.0) must NOT be simplified away (preserves -0.0 + +0.0 = +0.0)"
        );

        let f32s = |xs: &[f32]| -> Vec<u8> { xs.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let i32s = |xs: &[i32]| -> Vec<u8> { xs.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let inputs = vec![vec![
            f32s(&[1.5, -2.25, 3.0, 4.5]),
            f32s(&(0..24).map(|i| (i as f32) * 0.5 - 3.0).collect::<Vec<_>>()),
            i32s(&[0, 5, -3]),
            i32s(&[-7, 0, 42, i32::MIN]),
            vec![0u8, 1, 0, 1],
            f32s(&[-0.0, -2.5, f32::NEG_INFINITY, f32::INFINITY]),
        ]];
        assert_simplified_matches_raw(
            &orig,
            simp,
            inputs,
            "simplified program must match raw unsimplified evaluator bit-for-bit",
        );
    }

    fn assert_simplified_matches_raw(orig: &Program, simp: Program, inputs: Vec<Vec<Vec<u8>>>, msg: &str) {
        use crate::compile::{Target, compile};
        use crate::fuse::tests::run;
        use crate::options::Options;

        let main_body = orig.body_of(orig.main);
        let call = Node {
            op: Op::Call { function: orig.main },
            operands: main_body.args.clone(),
            results: main_body.results.clone(),
            captures: Vec::new(),
        };
        let raw_ins: Vec<Rc<Vec<u8>>> = inputs[0].iter().cloned().map(Rc::new).collect();
        let want: Vec<Vec<u8>> = eval::node(orig, &call, raw_ins, &Alone(0), None)
            .expect("eval unsimplified")
            .into_iter()
            .map(|b| (*b).clone())
            .collect();
        let after = compile(simp, &Options::default(), &Target::default()).expect("compile simplified");
        let got = run(&after, &inputs);
        assert_eq!(got[0], want, "{msg}");
    }

    #[test]
    fn whole_graph_layout_and_pad_simplifications_match_unsimplified_eval() {
        use crate::fuse::tests::Maker;

        let mut m = Maker::new(71);
        let vec4 = m.param(Element::F32, &[4]);
        let mat = m.param(Element::F32, &[2, 4]);
        let pad_v = m.param(Element::F32, &[]);
        let pred = m.param(Element::Pred, &[4]);
        let alt_a = m.param(Element::F32, &[4]);
        let alt_b = m.param(Element::F32, &[4]);

        // 1. `Transpose(Broadcast(vec4, [1]), [0, 2, 1])` -> monotone `Broadcast(vec4, [2])`,
        //    plus negative control `Transpose(Broadcast(mat, [0, 2]), [2, 1, 0])` (`new_bdims = [2, 0]`,
        //    non-monotone) stays `Transpose`.
        let b_vec = m.op(0, Op::Broadcast { dims: vec![1] }, &[vec4], (Element::F32, &[2, 4, 3]));
        let out_tb = m.op(0, Op::Transpose { dims: vec![0, 2, 1] }, &[b_vec], (Element::F32, &[2, 3, 4]));
        let b_mat = m.op(0, Op::Broadcast { dims: vec![0, 2] }, &[mat], (Element::F32, &[2, 3, 4]));
        let out_tb_swap = m.op(0, Op::Transpose { dims: vec![2, 1, 0] }, &[b_mat], (Element::F32, &[4, 3, 2]));

        // 2. `Select(Not(pred), alt_a, alt_b)` -> `Select(pred, alt_b, alt_a)` (CSEs with direct
        //    `Select(pred, alt_b, alt_a)` and eliminates `Not`).
        let not_p = m.op(0, Op::Unary(Unary::Not), &[pred], (Element::Pred, &[4]));
        let out_sel_not = m.op(0, Op::Select, &[not_p, alt_a, alt_b], (Element::F32, &[4]));
        let out_sel_dir = m.op(0, Op::Select, &[pred, alt_b, alt_a], (Element::F32, &[4]));

        // 3. `Reshape(Broadcast(scalar, []))` -> `Broadcast(scalar, [])` directly on `pad_v`.
        let b_sc = m.op(0, Op::Broadcast { dims: vec![] }, &[pad_v], (Element::F32, &[2, 3]));
        let out_rb = m.op(0, Op::Reshape, &[b_sc], (Element::F32, &[6]));

        // 4. `Reverse`: double-reverse cancels (`[0, 1]` then `[1, 0]` -> `mat`), and reversing
        //    along a broadcast-added axis (`dim 0` of `Broadcast(vec4, [1])`) cancels to broadcast.
        let rev1 = m.op(0, Op::Reverse { dims: vec![0, 1] }, &[mat], (Element::F32, &[2, 4]));
        let out_rev_cancel = m.op(0, Op::Reverse { dims: vec![1, 0] }, &[rev1], (Element::F32, &[2, 4]));
        let b_rev = m.op(0, Op::Broadcast { dims: vec![1] }, &[vec4], (Element::F32, &[3, 4]));
        let out_rev_bcast = m.op(0, Op::Reverse { dims: vec![0] }, &[b_rev], (Element::F32, &[3, 4]));

        // 5. `Slice(Pad)` with negative `low` and `interior > 0`:
        //    - interior-aligned data slice pulls straight onto `mat` (drops `Pad`),
        //    - strictly-in-pad border slice and interior-gap slice fold to `Broadcast(pad_v)`,
        //    - partial slice overlapping both data and pad keeps `Pad`.
        //    `mat [2, 4]` padded with `low=[-1, 2], high=[2, 1], interior=[0, 1]` -> `[3, 10]`:
        //      dim 0: `src[1]` at `0`, high-pad at `1..=2`;
        //      dim 1: low-pad at `0..=1`, `src` at `2, 4, 6, 8`, interior-pad at `3, 5, 7`, high-pad at `9`.
        let padded = m.op(
            0,
            Op::Pad { low: vec![-1, 2], interior: vec![0, 1] },
            &[mat, pad_v],
            (Element::F32, &[3, 10]),
        );
        let out_pad_data = m.op(
            0,
            Op::Slice { start: vec![0, 2], stride: vec![1, 2] },
            &[padded],
            (Element::F32, &[1, 4]),
        );
        let out_pad_border = m.op(
            0,
            Op::Slice { start: vec![1, 0], stride: vec![1, 1] },
            &[padded],
            (Element::F32, &[2, 4]),
        );
        let out_pad_gap = m.op(
            0,
            Op::Slice { start: vec![0, 3], stride: vec![1, 2] },
            &[padded],
            (Element::F32, &[1, 3]),
        );
        let out_pad_mixed = m.op(
            0,
            Op::Slice { start: vec![0, 1], stride: vec![1, 1] },
            &[padded],
            (Element::F32, &[2, 4]),
        );

        let orig = m.returns(&[
            out_tb,
            out_tb_swap,
            out_sel_not,
            out_sel_dir,
            out_rb,
            out_rev_cancel,
            out_rev_bcast,
            out_pad_data,
            out_pad_border,
            out_pad_gap,
            out_pad_mixed,
        ]);
        let mut simp = orig.clone();
        simplify(&mut simp).expect("simplify");

        let body = simp.body_of(simp.main);
        let ops: Vec<&Op> = body.nodes.iter().map(|n| &n.op).collect();
        assert_eq!(
            ops.iter().filter(|op| matches!(op, Op::Transpose { .. })).count(),
            1,
            "monotone Transpose(Broadcast) must fold while non-monotone Transpose stays: {ops:?}"
        );
        assert!(!ops.iter().any(|op| matches!(op, Op::Unary(Unary::Not))), "Select(Not) must eliminate Not: {ops:?}");
        assert_eq!(
            ops.iter().filter(|op| matches!(op, Op::Select)).count(),
            1,
            "Select(Not(p), a, b) must canonicalize and CSE with Select(p, b, a): {ops:?}"
        );
        assert!(!ops.iter().any(|op| matches!(op, Op::Reshape)), "Reshape(Broadcast(scalar)) must fold: {ops:?}");
        assert!(!ops.iter().any(|op| matches!(op, Op::Reverse { .. })), "both Reverses must cancel: {ops:?}");
        assert_eq!(body.results[5], mat, "double reverse must forward directly to mat");
        let pad_data_node = body.nodes.iter().find(|n| n.results == [out_pad_data]).expect("pad data slice");
        assert_eq!(pad_data_node.operands, [mat], "interior-aligned Slice(Pad) must slice mat directly");
        for (name, res) in [("border", out_pad_border), ("gap", out_pad_gap)] {
            let n = body.nodes.iter().find(|n| n.results == [res]).expect(name);
            assert!(
                matches!(n.op, Op::Broadcast { ref dims } if dims.is_empty()) && n.operands == [pad_v],
                "{name} Slice(Pad) must fold to Broadcast(pad_v), got {n:?}"
            );
        }
        assert!(ops.iter().any(|op| matches!(op, Op::Pad { .. })), "partial mixed Slice(Pad) must retain Pad");

        let f32s = |xs: &[f32]| -> Vec<u8> { xs.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let inputs = vec![vec![
            f32s(&[1.25, -2.5, 3.75, -0.0]),
            f32s(&[10.0, 11.0, 12.0, 13.0, 20.0, 21.0, 22.0, 23.0]),
            f32s(&[-7.5]),
            vec![1u8, 0, 1, 0],
            f32s(&[1.0, 2.0, 3.0, 4.0]),
            f32s(&[5.0, 6.0, 7.0, 8.0]),
        ]];
        assert_simplified_matches_raw(
            &orig,
            simp,
            inputs,
            "layout/pad simplifications must match raw evaluator bit-for-bit",
        );

        // 6. Dynamic-start full-tensor DUS/DS, empty DUS, identity Pad, size-1 Iota, same-gap
        //    contiguous Slice(Pad), and unary involutions (`Not(Not)` on ints, `Negate(Negate)`,
        //    `Abs(Negate(Abs))`) all simplify cleanly and match raw eval bit-for-bit.
        let mut m2 = Maker::new(72);
        let a = m2.param(Element::S32, &[4]);
        let b = m2.param(Element::S32, &[4]);
        let dyn_start = m2.param(Element::S32, &[]);
        let pad_zero = m2.param(Element::S32, &[]);
        let fv = m2.param(Element::F32, &[4]);
        let empty = m2.param(Element::S32, &[0]);

        let out_full_dus = m2.op(0, Op::DynamicUpdateSlice, &[a, b, dyn_start], (Element::S32, &[4]));
        let out_empty_dus = m2.op(0, Op::DynamicUpdateSlice, &[a, empty, dyn_start], (Element::S32, &[4]));
        let out_full_ds = m2.op(0, Op::DynamicSlice, &[a, dyn_start], (Element::S32, &[4]));
        let out_id_pad = m2.op(
            0,
            Op::Pad { low: vec![0], interior: vec![0] },
            &[a, pad_zero],
            (Element::S32, &[4]),
        );
        let out_iota1 = m2.op(0, Op::Iota { dim: 0 }, &[], (Element::F32, &[1, 3]));
        let pad_gap3 = m2.op(
            0,
            Op::Pad { low: vec![0], interior: vec![3] },
            &[a, pad_zero],
            (Element::S32, &[13]),
        );
        let out_same_gap = m2.op(
            0,
            Op::Slice { start: vec![1], stride: vec![1] },
            &[pad_gap3],
            (Element::S32, &[3]),
        );
        let not1 = m2.op(0, Op::Unary(Unary::Not), &[a], (Element::S32, &[4]));
        let out_not2 = m2.op(0, Op::Unary(Unary::Not), &[not1], (Element::S32, &[4]));
        let neg1 = m2.op(0, Op::Unary(Unary::Negate), &[a], (Element::S32, &[4]));
        let out_neg2 = m2.op(0, Op::Unary(Unary::Negate), &[neg1], (Element::S32, &[4]));
        let abs1 = m2.op(0, Op::Unary(Unary::Abs), &[a], (Element::S32, &[4]));
        let neg_abs = m2.op(0, Op::Unary(Unary::Negate), &[abs1], (Element::S32, &[4]));
        let out_abs_chain = m2.op(0, Op::Unary(Unary::Abs), &[neg_abs], (Element::S32, &[4]));
        let fneg1 = m2.op(0, Op::Unary(Unary::Negate), &[fv], (Element::F32, &[4]));
        let fneg2 = m2.op(0, Op::Unary(Unary::Negate), &[fneg1], (Element::F32, &[4]));
        let zero_f = m2.splat(0, Element::F32, &[4], 0);
        let out_fneg_cmp = m2.op(0, Op::Compare(Compare::Gt), &[fneg2, zero_f], (Element::Pred, &[4]));

        let orig2 = m2.returns(&[
            out_full_dus,
            out_empty_dus,
            out_full_ds,
            out_id_pad,
            out_iota1,
            out_same_gap,
            out_not2,
            out_neg2,
            out_abs_chain,
            out_fneg_cmp,
        ]);
        let mut simp2 = orig2.clone();
        simplify(&mut simp2).expect("simplify2");
        let body2 = simp2.body_of(simp2.main);
        assert_eq!(body2.results[0], b, "full-tensor dynamic DUS -> upd");
        assert_eq!(body2.results[1], a, "zero-sized DUS -> old");
        assert_eq!(body2.results[2], a, "full-tensor dynamic DS -> src");
        assert_eq!(body2.results[3], a, "identity Pad -> src");
        assert_eq!(body2.results[6], a, "integer Not(Not(a)) -> a");
        assert_eq!(body2.results[7], a, "integer Negate(Negate(a)) -> a");
        assert_eq!(body2.results[8], abs1, "Abs(Negate(Abs(a))) -> Abs(a)");
        assert!(
            !body2.nodes.iter().any(|n| matches!(
                n.op,
                Op::DynamicUpdateSlice | Op::DynamicSlice | Op::Pad { .. } | Op::Iota { .. } | Op::Unary(Unary::Not | Unary::Negate)
            )),
            "all redundant DUS/DS/Pad/Iota/Not/Negate must be eliminated: {:?}",
            body2.nodes.iter().map(|n| &n.op).collect::<Vec<_>>()
        );

        let i32s = |xs: &[i32]| -> Vec<u8> { xs.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let inputs2 = vec![vec![
            i32s(&[i32::MIN, -7, 0, 42]),
            i32s(&[1, 2, 3, 4]),
            i32s(&[99]),
            i32s(&[-11]),
            f32s(&[-0.0, -2.5, 3.0, f32::NAN]),
            Vec::new(),
        ]];
        assert_simplified_matches_raw(
            &orig2,
            simp2,
            inputs2,
            "DUS/DS/Pad/Iota/unary simplifications must match raw eval bit-for-bit",
        );
    }

    #[test]
    fn signed_nonneg_dataflow_elides_negative_index_wraparound_and_respects_overflow_bounds() {
        use crate::fuse::tests::Maker;
        let mut m = Maker::new(95);
        let x = m.param(Element::S32, &[4]);
        let y = m.param(Element::S32, &[4]);
        let u16_in = m.param(Element::U16, &[4]);
        let pred_in = m.param(Element::Pred, &[4]);
        let zero = m.splat(0, Element::S32, &[4], 0);
        let neg_one = m.splat(0, Element::S32, &[4], -1);
        let mask = m.splat(0, Element::S32, &[4], 63);
        let four = m.splat(0, Element::S32, &[4], 4);
        let one = m.splat(0, Element::S32, &[4], 1);
        let dim_size = m.splat(0, Element::S32, &[4], 128);

        // Positive JAX wraparound pattern `select(idx < 0, idx + 128, idx)` on provably non-negative
        // producers (`Iota`, `Maximum(x, 0)`, `And(x, 63)`, `Remainder`, `Divide(.., 4)`,
        // `ShiftRightLogical(x, 1)`, `Convert(U16 -> S32)`, `Convert(Pred -> S32)`, `Popcnt`).
        let iota = m.op(0, Op::Iota { dim: 0 }, &[], (Element::S32, &[4]));
        let clamped = m.op(0, Op::Binary(Binary::Maximum), &[x, zero], (Element::S32, &[4]));
        let masked = m.op(0, Op::Binary(Binary::And), &[x, mask], (Element::S32, &[4]));
        let rem_v = m.op(0, Op::Binary(Binary::Remainder), &[clamped, y], (Element::S32, &[4]));
        let div_pos = m.op(0, Op::Binary(Binary::Divide), &[clamped, four], (Element::S32, &[4]));
        let srl_v = m.op(0, Op::Binary(Binary::ShiftRightLogical), &[x, one], (Element::S32, &[4]));
        let from_u16 = m.op(0, Op::Convert, &[u16_in], (Element::S32, &[4]));
        let from_pred = m.op(0, Op::Convert, &[pred_in], (Element::S32, &[4]));
        let pop_v = m.op(0, Op::Unary(Unary::Popcnt), &[x], (Element::S32, &[4]));
        let sel_nn = m.op(0, Op::Select, &[pred_in, iota, masked], (Element::S32, &[4]));
        let mut wrap = |v: Value| -> Value {
            let lt0 = m.op(0, Op::Compare(Compare::Lt), &[v, zero], (Element::Pred, &[4]));
            let shifted = m.op(0, Op::Binary(Binary::Add), &[v, dim_size], (Element::S32, &[4]));
            m.op(0, Op::Select, &[lt0, shifted, v], (Element::S32, &[4]))
        };
        let w_sel = wrap(sel_nn);
        let w_rem = wrap(rem_v);
        let w_div = wrap(div_pos);
        let w_srl = wrap(srl_v);
        let w_u16 = wrap(from_u16);
        let w_pred = wrap(from_pred);
        let w_pop = wrap(pop_v);
        let cmp_ge0 = m.op(0, Op::Compare(Compare::Ge), &[clamped, zero], (Element::Pred, &[4]));
        let cmp_ne_m1 = m.op(0, Op::Compare(Compare::Ne), &[clamped, neg_one], (Element::Pred, &[4]));
        let cmp_m1_lt = m.op(0, Op::Compare(Compare::Lt), &[neg_one, clamped], (Element::Pred, &[4]));

        // JAX `floor_divide(nonneg, 64)` -> `Divide(nonneg, 64)` and `mod(nonneg, 64)` ->
        // `Remainder(nonneg, 64)`, plus `Remainder(x, 1) -> 0`, `Remainder(x, x) -> 0`, and
        // `Divide(0, 64) -> 0`, while negative-divisor `floor_divide(nonneg, -4)` must NOT fold.
        let sixty_four = m.splat(0, Element::S32, &[4], 64);
        let neg_four = m.splat(0, Element::S32, &[4], -4);
        let q64 = m.op(0, Op::Binary(Binary::Divide), &[clamped, sixty_four], (Element::S32, &[4]));
        let s_cl = m.op(0, Op::Unary(Unary::Sign), &[clamped], (Element::S32, &[4]));
        let s_64 = m.op(0, Op::Unary(Unary::Sign), &[sixty_four], (Element::S32, &[4]));
        let ne_sign = m.op(0, Op::Compare(Compare::Ne), &[s_cl, s_64], (Element::Pred, &[4]));
        let r64 = m.op(0, Op::Binary(Binary::Remainder), &[clamped, sixty_four], (Element::S32, &[4]));
        let r64_nz = m.op(0, Op::Compare(Compare::Ne), &[r64, zero], (Element::Pred, &[4]));
        let fdiv_adj = m.op(0, Op::Binary(Binary::And), &[ne_sign, r64_nz], (Element::Pred, &[4]));
        let q64_m1 = m.op(0, Op::Binary(Binary::Subtract), &[q64, one], (Element::S32, &[4]));
        let out_fdiv = m.op(0, Op::Select, &[fdiv_adj, q64_m1, q64], (Element::S32, &[4]));

        let s_r64 = m.op(0, Op::Unary(Unary::Sign), &[r64], (Element::S32, &[4]));
        let mod_ne_sign = m.op(0, Op::Compare(Compare::Ne), &[s_r64, s_64], (Element::Pred, &[4]));
        let mod_adj = m.op(0, Op::Binary(Binary::And), &[r64_nz, mod_ne_sign], (Element::Pred, &[4]));
        let r64_p64 = m.op(0, Op::Binary(Binary::Add), &[r64, sixty_four], (Element::S32, &[4]));
        let out_mod = m.op(0, Op::Select, &[mod_adj, r64_p64, r64], (Element::S32, &[4]));

        let out_rem1 = m.op(0, Op::Binary(Binary::Remainder), &[x, one], (Element::S32, &[4]));
        let out_rem_self = m.op(0, Op::Binary(Binary::Remainder), &[y, y], (Element::S32, &[4]));
        let out_div0 = m.op(0, Op::Binary(Binary::Divide), &[zero, sixty_four], (Element::S32, &[4]));

        // Negative control: `floor_divide(clamped, -4)` (`sign(-4) == -1 != 1`) must NOT fold.
        let q_neg = m.op(0, Op::Binary(Binary::Divide), &[clamped, neg_four], (Element::S32, &[4]));
        let s_neg4 = m.op(0, Op::Unary(Unary::Sign), &[neg_four], (Element::S32, &[4]));
        let ne_sign_neg = m.op(0, Op::Compare(Compare::Ne), &[s_cl, s_neg4], (Element::Pred, &[4]));
        let r_neg = m.op(0, Op::Binary(Binary::Remainder), &[clamped, neg_four], (Element::S32, &[4]));
        let r_neg_nz = m.op(0, Op::Compare(Compare::Ne), &[r_neg, zero], (Element::Pred, &[4]));
        let fdiv_neg_adj = m.op(0, Op::Binary(Binary::And), &[ne_sign_neg, r_neg_nz], (Element::Pred, &[4]));
        let q_neg_m1 = m.op(0, Op::Binary(Binary::Subtract), &[q_neg, one], (Element::S32, &[4]));
        let out_fdiv_neg = m.op(0, Op::Select, &[fdiv_neg_adj, q_neg_m1, q_neg], (Element::S32, &[4]));

        // Soundness negative controls (MUST NOT fold):
        // - `Add(nonneg, nonneg)` can overflow negative (`i32::MAX + 1 == i32::MIN`),
        // - `Divide(nonneg, y)` can return `-1` when `y == 0` or negative when `y < 0`,
        // - `Abs(x)` is negative for `x == i32::MIN`,
        // - `Iota` on `S8` of length `200 > 127` wraps negative.
        let sum_ovf = m.op(0, Op::Binary(Binary::Add), &[clamped, clamped], (Element::S32, &[4]));
        let cmp_ovf = m.op(0, Op::Compare(Compare::Lt), &[sum_ovf, zero], (Element::Pred, &[4]));
        let div_unk = m.op(0, Op::Binary(Binary::Divide), &[clamped, y], (Element::S32, &[4]));
        let cmp_div_unk = m.op(0, Op::Compare(Compare::Lt), &[div_unk, zero], (Element::Pred, &[4]));
        let abs_v = m.op(0, Op::Unary(Unary::Abs), &[x], (Element::S32, &[4]));
        let cmp_abs = m.op(0, Op::Compare(Compare::Lt), &[abs_v, zero], (Element::Pred, &[4]));
        let iota_s8 = m.op(0, Op::Iota { dim: 0 }, &[], (Element::S8, &[200]));
        let zero_s8 = m.splat(0, Element::S8, &[200], 0);
        let cmp_s8 = m.op(0, Op::Compare(Compare::Lt), &[iota_s8, zero_s8], (Element::Pred, &[200]));

        let orig = m.returns(&[
            w_sel, w_rem, w_div, w_srl, w_u16, w_pred, w_pop, cmp_ge0, cmp_ne_m1, cmp_m1_lt,
            out_fdiv, out_mod, out_rem1, out_rem_self, out_div0, out_fdiv_neg,
            cmp_ovf, cmp_div_unk, cmp_abs, cmp_s8,
        ]);
        let mut simp = orig.clone();
        simplify(&mut simp).expect("simplify nonneg");

        let i32s = |xs: &[i32]| -> Vec<u8> { xs.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let u16s = |xs: &[u16]| -> Vec<u8> { xs.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let inputs = vec![vec![
            i32s(&[i32::MIN, -1, 0, i32::MAX]),
            i32s(&[0, -3, 5, -1]),
            u16s(&[0, 1, 32768, 65535]),
            vec![0, 1, 1, 0],
        ]];
        assert_simplified_matches_raw(
            &orig,
            simp,
            inputs,
            "signed nonneg simplification must match raw eval on MIN/MAX/0/-1",
        );
    }

    #[test]
    fn reduce_select_bool_and_int_extrema_simplifications_match_raw_eval() {
        use crate::fuse::tests::Maker;
        let mut m = Maker::new(97);
        let x_i32 = m.param(Element::S32, &[4]);
        let x_u64 = m.param(Element::U64, &[4]);
        let x_f32 = m.param(Element::F32, &[2, 1]);
        let x_empty = m.param(Element::F32, &[4, 0]);
        let p = m.param(Element::Pred, &[4]);
        let a_i32 = m.param(Element::S32, &[4]);
        let b_i32 = m.param(Element::S32, &[4]);
        let c_i32 = m.param(Element::S32, &[4]);

        let make_red_body = |m: &mut Maker, el: Element, op: Binary| {
            let s = m.value(el, &[]);
            let b = m.body(&[s, s]);
            let [u, v] = m.program.bodies[b].args[..] else { unreachable!() };
            let r = m.op(b, Op::Binary(op), &[u, v], (el, &[]));
            m.program.bodies[b].results = vec![r];
            b
        };
        let add_f32 = make_red_body(&mut m, Element::F32, Binary::Add);
        let max_f32 = make_red_body(&mut m, Element::F32, Binary::Maximum);
        let add_s32 = make_red_body(&mut m, Element::S32, Binary::Add);

        // 1. Degenerate `Op::Reduce`:
        //    - zero-extent reduced axis -> `Broadcast(init)`,
        //    - size-1 `-0.0` float `Add` & `-inf` float `Maximum` (unobserved bits via `Compare`) -> `Reshape`,
        //    - size-1 & empty-`dims` integer `Add` with `0` -> `Reshape` / direct forward,
        //    - negative controls: `+0.0` float `Add` (flips `-0.0`, even when unobserved),
        //      `Bitcast`-observed float `Maximum(-inf)`, and non-neutral `1` int `Add` MUST stay.
        let f32_const = |m: &mut Maker, v: f32| {
            m.op(
                0,
                Op::Constant(Literal { bytes: v.to_le_bytes().to_vec(), splat: true }),
                &[],
                (Element::F32, &[]),
            )
        };
        let init_7 = f32_const(&mut m, 7.0);
        let out_red_zero = m.op(0, Op::Reduce { dims: vec![1], body: add_f32 }, &[x_empty, init_7], (Element::F32, &[4]));
        let zero_f2 = m.splat(0, Element::F32, &[2], 0);
        let init_neg0 = f32_const(&mut m, -0.0);
        let red_neg0 = m.op(0, Op::Reduce { dims: vec![1], body: add_f32 }, &[x_f32, init_neg0], (Element::F32, &[2]));
        let out_red_neg0 = m.op(0, Op::Compare(Compare::Gt), &[red_neg0, zero_f2], (Element::Pred, &[2]));
        let init_pos0 = f32_const(&mut m, 0.0);
        let red_pos0 = m.op(0, Op::Reduce { dims: vec![1], body: add_f32 }, &[x_f32, init_pos0], (Element::F32, &[2]));
        let out_red_pos0 = m.op(0, Op::Compare(Compare::Gt), &[red_pos0, zero_f2], (Element::Pred, &[2]));
        let init_ninf = f32_const(&mut m, f32::NEG_INFINITY);
        let red_max = m.op(0, Op::Reduce { dims: vec![1], body: max_f32 }, &[x_f32, init_ninf], (Element::F32, &[2]));
        let out_red_max = m.op(0, Op::Compare(Compare::Gt), &[red_max, zero_f2], (Element::Pred, &[2]));
        let red_max_obs = m.op(0, Op::Reduce { dims: vec![1], body: max_f32 }, &[x_f32, init_ninf], (Element::F32, &[2]));
        let out_red_obs_bits = m.op(0, Op::Bitcast, &[red_max_obs], (Element::U32, &[2]));
        let x_i32_2d = m.op(0, Op::Reshape, &[x_i32], (Element::S32, &[4, 1]));
        let init_0i = m.splat(0, Element::S32, &[], 0);
        let init_1i = m.splat(0, Element::S32, &[], 1);
        let out_red_i0 = m.op(0, Op::Reduce { dims: vec![1], body: add_s32 }, &[x_i32_2d, init_0i], (Element::S32, &[4]));
        let out_red_empty_dims = m.op(0, Op::Reduce { dims: Vec::new(), body: add_s32 }, &[x_i32, init_0i], (Element::S32, &[4]));
        let out_red_i1 = m.op(0, Op::Reduce { dims: vec![1], body: add_s32 }, &[x_i32_2d, init_1i], (Element::S32, &[4]));

        // 2. Nested same-predicate `Select` pruning (including through `Select(Not(p), ...)` and
        //    collapsing `Select(p, Select(p, a, b), a) -> a`).
        let not_p = m.op(0, Op::Unary(Unary::Not), &[p], (Element::Pred, &[4]));
        let inner_y = m.op(0, Op::Select, &[not_p, b_i32, a_i32], (Element::S32, &[4]));
        let inner_n = m.op(0, Op::Select, &[p, b_i32, c_i32], (Element::S32, &[4]));
        let out_nested_sel = m.op(0, Op::Select, &[p, inner_y, inner_n], (Element::S32, &[4]));
        let out_collapse_sel = m.op(0, Op::Select, &[p, inner_y, a_i32], (Element::S32, &[4]));

        // 3. Boolean complements, `Compare(Pred, bool_const)`, and `Compare(Convert(Pred -> Int), c)`.
        let out_and_not = m.op(0, Op::Binary(Binary::And), &[p, not_p], (Element::Pred, &[4]));
        let out_or_not = m.op(0, Op::Binary(Binary::Or), &[p, not_p], (Element::Pred, &[4]));
        let out_xor_not = m.op(0, Op::Binary(Binary::Xor), &[p, not_p], (Element::Pred, &[4]));
        let p_true = m.splat(0, Element::Pred, &[4], 1);
        let p_false = m.splat(0, Element::Pred, &[4], 0);
        let out_cmp_eq_t = m.op(0, Op::Compare(Compare::Eq), &[p, p_true], (Element::Pred, &[4]));
        let out_cmp_eq_f = m.op(0, Op::Compare(Compare::Eq), &[not_p, p_false], (Element::Pred, &[4]));
        let p_i32 = m.op(0, Op::Convert, &[p], (Element::S32, &[4]));
        let zero_i32 = m.splat(0, Element::S32, &[4], 0);
        let one_i32 = m.splat(0, Element::S32, &[4], 1);
        let two_i32 = m.splat(0, Element::S32, &[4], 2);
        let out_p2i_ne0 = m.op(0, Op::Compare(Compare::Ne), &[p_i32, zero_i32], (Element::Pred, &[4]));
        let out_p2i_eq1 = m.op(0, Op::Compare(Compare::Eq), &[one_i32, p_i32], (Element::Pred, &[4]));
        let out_p2i_eq0 = m.op(0, Op::Compare(Compare::Eq), &[p_i32, zero_i32], (Element::Pred, &[4]));
        let out_p2i_ge2 = m.op(0, Op::Compare(Compare::Ge), &[p_i32, two_i32], (Element::Pred, &[4]));

        // 4. Integer all-ones bitwise + complement + extrema (`S32::MIN/MAX` and `U64::MAX`).
        let all1_i32 = m.splat(0, Element::S32, &[4], -1);
        let min_i32 = m.splat(0, Element::S32, &[4], i64::from(i32::MIN));
        let max_i32 = m.splat(0, Element::S32, &[4], i64::from(i32::MAX));
        let not_x = m.op(0, Op::Unary(Unary::Not), &[x_i32], (Element::S32, &[4]));
        let out_and_all1 = m.op(0, Op::Binary(Binary::And), &[x_i32, all1_i32], (Element::S32, &[4]));
        let out_or_all1 = m.op(0, Op::Binary(Binary::Or), &[x_i32, all1_i32], (Element::S32, &[4]));
        let out_xor_all1 = m.op(0, Op::Binary(Binary::Xor), &[not_x, all1_i32], (Element::S32, &[4]));
        let out_and_comp = m.op(0, Op::Binary(Binary::And), &[x_i32, not_x], (Element::S32, &[4]));
        let out_max_min = m.op(0, Op::Binary(Binary::Maximum), &[x_i32, min_i32], (Element::S32, &[4]));
        let out_min_max = m.op(0, Op::Binary(Binary::Minimum), &[x_i32, max_i32], (Element::S32, &[4]));
        let out_max_max = m.op(0, Op::Binary(Binary::Maximum), &[x_i32, max_i32], (Element::S32, &[4]));
        let max_u64 = m.splat(0, Element::U64, &[4], -1);
        let out_u64_and = m.op(0, Op::Binary(Binary::And), &[x_u64, max_u64], (Element::U64, &[4]));
        let out_u64_min = m.op(0, Op::Binary(Binary::Minimum), &[x_u64, max_u64], (Element::U64, &[4]));

        let orig = m.returns(&[
            out_red_zero, out_red_neg0, out_red_pos0, out_red_max, out_red_obs_bits,
            out_red_i0, out_red_empty_dims, out_red_i1,
            out_nested_sel, out_collapse_sel,
            out_and_not, out_or_not, out_xor_not, out_cmp_eq_t, out_cmp_eq_f,
            out_p2i_ne0, out_p2i_eq1, out_p2i_eq0, out_p2i_ge2,
            out_and_all1, out_or_all1, out_xor_all1, out_and_comp,
            out_max_min, out_min_max, out_max_max, out_u64_and, out_u64_min,
        ]);
        let mut simp = orig.clone();
        simplify(&mut simp).expect("simplify reduce/select/bool/extrema");

        let i32s = |xs: &[i32]| -> Vec<u8> { xs.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let u64s = |xs: &[u64]| -> Vec<u8> { xs.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let f32s = |xs: &[f32]| -> Vec<u8> { xs.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let inputs = vec![vec![
            i32s(&[i32::MIN, -1, 0, i32::MAX]),
            u64s(&[0, 1, u64::MAX - 1, u64::MAX]),
            f32s(&[-0.0, 3.25]),
            Vec::new(),
            vec![0, 1, 1, 0],
            i32s(&[10, 20, 30, 40]),
            i32s(&[11, 21, 31, 41]),
            i32s(&[12, 22, 32, 42]),
        ]];
        assert_simplified_matches_raw(
            &orig,
            simp,
            inputs,
            "reduce/select/bool/extrema simplifications must match raw eval bit-for-bit",
        );
    }

    /// Rewriting `Gather(Concatenate([Convert(data_bf16, f32), zeros_1_row]), starts)` eliminates
    /// both the `[N + 1, D]` `Concatenate` copy and the `[N, D]` widening `Convert` (even when
    /// `dst_count > src_count`), emitting `Select(starts < N, Convert(Gather(data_bf16), f32), 0)`
    /// while preserving exact StableHLO clamping for negative, in-bounds, sentinel, and OOB indices.
    #[test]
    fn gather_concat_splat_and_widening_convert_pullback_preserve_clamping() {
        use crate::fuse::tests::Maker;
        let mut m = Maker::new(98);
        let data = m.param(Element::Bf16, &[4, 8]);
        let starts = m.param(Element::S32, &[16]);
        let wide = m.op(0, Op::Convert, &[data], (Element::F32, &[4, 8]));
        let zeros = m.op(
            0,
            Op::Constant(Literal { bytes: 0.0f32.to_le_bytes().to_vec(), splat: true }),
            &[],
            (Element::F32, &[1, 8]),
        );
        let padded = m.op(0, Op::Concatenate { dim: 0 }, &[wide, zeros], (Element::F32, &[5, 8]));
        let gather = Gather {
            from: vec![
                Along { start: Some(0), at: None, size: 1 },
                Along { start: None, at: Some(1), size: 8 },
            ],
            starts: vec![Some(0)],
        };
        let out = m.op(0, Op::Gather(gather), &[padded, starts], (Element::F32, &[16, 8]));
        let orig = m.returns(&[out]);

        let mut simp = orig.clone();
        simplify(&mut simp).expect("simplify gather(concat([convert, zeros]))");
        let ops: Vec<&Op> = simp.bodies[0].nodes.iter().map(|n| &n.op).collect();
        assert!(
            !ops.iter().any(|op| matches!(op, Op::Concatenate { .. })),
            "Concatenate([Convert, zeros]) must be eliminated by gather_concat_splat: {ops:?}"
        );
        assert!(
            ops.iter().any(|op| matches!(op, Op::Select)),
            "rewritten gather must guard the sentinel branch via Select: {ops:?}"
        );
        // The remaining `Op::Gather` must read directly from the narrow `Bf16` parameter `data`!
        let gather_node = simp.bodies[0]
            .nodes
            .iter()
            .find(|n| matches!(n.op, Op::Gather(_)))
            .expect("narrow gather on data");
        assert_eq!(simp.values[gather_node.operands[0]].element, Element::Bf16);

        let bf16_bytes: Vec<u8> = (0..32u16)
            .flat_map(|i| {
                let f = ((i as i32 % 13) - 6) as f32 * 0.5;
                let bits = (f.to_bits() >> 16) as u16;
                bits.to_le_bytes()
            })
            .collect();
        // Covers negative (-3, -1 -> clamp to row 0), in-bounds (0..4), sentinel (4), and OOB (99).
        let idx: [i32; 16] = [-3, -1, 0, 1, 2, 3, 4, 5, 99, 0, 4, 2, -10, 3, 4, 1];
        let idx_bytes: Vec<u8> = idx.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_simplified_matches_raw(
            &orig,
            simp,
            vec![vec![bf16_bytes.clone(), idx_bytes.clone()]],
            "gather(concat([convert, zeros])) must match raw eval bit-for-bit across negative/sentinel/OOB indices",
        );

        // Equivalent tail-padding via `Op::Pad { low: [0, 0], interior: [0, 0] }` (`jnp.pad` pattern)
        // must also eliminate the padded copy and pull through widening `Convert`.
        let mut mp = Maker::new(99);
        let p_data = mp.param(Element::Bf16, &[4, 8]);
        let p_starts = mp.param(Element::S32, &[16]);
        let p_wide = mp.op(0, Op::Convert, &[p_data], (Element::F32, &[4, 8]));
        let p_zero = mp.op(
            0,
            Op::Constant(Literal { bytes: 0.0f32.to_le_bytes().to_vec(), splat: true }),
            &[],
            (Element::F32, &[]),
        );
        let p_padded = mp.op(
            0,
            Op::Pad { low: vec![0, 0], interior: vec![0, 0] },
            &[p_wide, p_zero],
            (Element::F32, &[5, 8]),
        );
        let p_out = mp.op(
            0,
            Op::Gather(Gather {
                from: vec![
                    Along { start: Some(0), at: None, size: 1 },
                    Along { start: None, at: Some(1), size: 8 },
                ],
                starts: vec![Some(0)],
            }),
            &[p_padded, p_starts],
            (Element::F32, &[16, 8]),
        );
        let p_orig = mp.returns(&[p_out]);
        let mut p_simp = p_orig.clone();
        simplify(&mut p_simp).expect("simplify gather(pad(convert, 0))");
        assert!(
            !p_simp.bodies[0].nodes.iter().any(|n| matches!(n.op, Op::Pad { .. })),
            "tail Pad([Convert, 0]) must be eliminated by gather_concat_splat"
        );
        let p_g = p_simp.bodies[0]
            .nodes
            .iter()
            .find(|n| matches!(n.op, Op::Gather(_)))
            .expect("narrow gather after pad rewrite");
        assert_eq!(p_simp.values[p_g.operands[0]].element, Element::Bf16);
        assert_simplified_matches_raw(
            &p_orig,
            p_simp,
            vec![vec![bf16_bytes, idx_bytes]],
            "gather(pad(convert, 0)) must match raw eval bit-for-bit",
        );

        // Forced-portable (`no_fusion`) and winning TileLoop (`protected`) boundaries must never
        // be replaced by fresh unmarked ops in either `rewrite_gather_concat_splat` or widening
        // `pull_back_gather`.
        for mode in ["no_fusion_gather", "no_fusion_concat", "no_fusion_convert", "protected_gather"] {
            let mut guarded = orig.clone();
            let mut prot = HashSet::new();
            match mode {
                "no_fusion_gather" => {
                    guarded.no_fusion.insert(out);
                }
                "no_fusion_concat" => {
                    guarded.no_fusion.insert(padded);
                }
                "no_fusion_convert" => {
                    guarded.no_fusion.insert(wide);
                }
                _ => {
                    prot.insert(out);
                }
            }
            simplify_preserving(&mut guarded, &prot).expect("simplify guarded gather");
            let has_concat = guarded.bodies[0].nodes.iter().any(|n| matches!(n.op, Op::Concatenate { .. }));
            let gather_src_el = guarded.bodies[0]
                .nodes
                .iter()
                .find(|n| matches!(n.op, Op::Gather(_)))
                .map(|n| guarded.values[n.operands[0]].element);
            match mode {
                "no_fusion_gather" | "no_fusion_concat" | "protected_gather" => {
                    assert!(has_concat, "{mode}: Concatenate must stay intact");
                    assert_eq!(gather_src_el, Some(Element::F32), "{mode}: Gather must stay intact");
                }
                "no_fusion_convert" => {
                    assert!(!has_concat, "{mode}: unmarked Concat may rewrite to Select");
                    assert_eq!(
                        gather_src_el,
                        Some(Element::F32),
                        "{mode}: Gather must not pull through no_fusion Convert"
                    );
                }
                _ => unreachable!(),
            }
        }
    }

    #[test]
    fn folds_constant_selector_cases_clamped_switch_and_zero_trip_while_with_exact_parity() {
        // 1. Nested constant-selector `stablehlo.if` (`0 == 0` true -> outer yes branch, then
        //    clamped 3-arm `stablehlo.case` with `-1` clamping to arm 2, plus a zero-trip `while`
        //    `5 < 5` false): every control-flow node must vanish, leaving pure straight-line ops
        //    matching raw `eval` bit-for-bit.
        let mlir = r#""builtin.module"() ({
          "func.func"() <{function_type = (tensor<4xf32>) -> tensor<4xf32>, sym_name = "main"}> ({
          ^bb0(%x: tensor<4xf32>):
            %c0 = "stablehlo.constant"() <{value = dense<0> : tensor<i32>}> : () -> tensor<i32>
            %cm1 = "stablehlo.constant"() <{value = dense<-1> : tensor<i32>}> : () -> tensor<i32>
            %c5 = "stablehlo.constant"() <{value = dense<5> : tensor<i32>}> : () -> tensor<i32>
            %is_zero = "stablehlo.compare"(%c0, %c0) <{comparison_direction = #stablehlo<comparison_direction EQ>}> : (tensor<i32>, tensor<i32>) -> tensor<i1>
            %branched = "stablehlo.if"(%is_zero) ({
              %sw = "stablehlo.case"(%cm1) ({
                %k1 = "stablehlo.constant"() <{value = dense<1.0> : tensor<4xf32>}> : () -> tensor<4xf32>
                %r0 = "stablehlo.add"(%x, %k1) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
                "stablehlo.return"(%r0) : (tensor<4xf32>) -> ()
              }, {
                %k2 = "stablehlo.constant"() <{value = dense<2.0> : tensor<4xf32>}> : () -> tensor<4xf32>
                %r1 = "stablehlo.add"(%x, %k2) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
                "stablehlo.return"(%r1) : (tensor<4xf32>) -> ()
              }, {
                %k3 = "stablehlo.constant"() <{value = dense<3.0> : tensor<4xf32>}> : () -> tensor<4xf32>
                %r2 = "stablehlo.multiply"(%x, %k3) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
                "stablehlo.return"(%r2) : (tensor<4xf32>) -> ()
              }) : (tensor<i32>) -> tensor<4xf32>
              "stablehlo.return"(%sw) : (tensor<4xf32>) -> ()
            }, {
              %dead = "stablehlo.constant"() <{value = dense<99.0> : tensor<4xf32>}> : () -> tensor<4xf32>
              "stablehlo.return"(%dead) : (tensor<4xf32>) -> ()
            }) : (tensor<i1>) -> tensor<4xf32>
            %done:2 = "stablehlo.while"(%c5, %branched) ({
            ^bb0(%i: tensor<i32>, %acc: tensor<4xf32>):
              %lt = "stablehlo.compare"(%i, %c5) <{comparison_direction = #stablehlo<comparison_direction LT>}> : (tensor<i32>, tensor<i32>) -> tensor<i1>
              "stablehlo.return"(%lt) : (tensor<i1>) -> ()
            }, {
            ^bb0(%i: tensor<i32>, %acc: tensor<4xf32>):
              %one = "stablehlo.constant"() <{value = dense<1> : tensor<i32>}> : () -> tensor<i32>
              %ni = "stablehlo.add"(%i, %one) : (tensor<i32>, tensor<i32>) -> tensor<i32>
              %bad = "stablehlo.negate"(%acc) : (tensor<4xf32>) -> tensor<4xf32>
              "stablehlo.return"(%ni, %bad) : (tensor<i32>, tensor<4xf32>) -> ()
            }) : (tensor<i32>, tensor<4xf32>) -> (tensor<i32>, tensor<4xf32>)
            "func.return"(%done#1) : (tensor<4xf32>) -> ()
          }) : () -> ()
        }) : () -> ()"#;
        let orig = Program::read(mlir.as_bytes()).expect("read const control mlir");
        let mut simp = orig.clone();
        simplify(&mut simp).expect("simplify const control");
        assert!(
            !simp.bodies[simp.main().body]
                .nodes
                .iter()
                .any(|n| matches!(n.op, Op::Case { .. } | Op::While { .. })),
            "all constant-selector Case and zero-trip While nodes must fold away: {:?}",
            simp.bodies[simp.main().body].nodes
        );
        let x_bytes: Vec<u8> = [1.5f32, -2.0, 4.0, 0.25]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        assert_simplified_matches_raw(
            &orig,
            simp,
            vec![vec![x_bytes]],
            "constant Case/While folding must match raw eval bit-for-bit",
        );
    }
}
