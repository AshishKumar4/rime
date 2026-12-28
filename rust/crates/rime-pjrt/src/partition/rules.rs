//! Which dimensions of an operation's operands and results go together.
//!
//! A factor is a range of indices that an operation goes through. A dimension of a tensor is one factor, or several of
//! which the last changes fastest, or none where a device needs all of it. Devices that each take a part of a factor
//! each compute a part of the results, or something that all of them together make results of. Where that is by adding
//! it up, it is shares of the results, and some operations can do with shares what they do with their sums.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::exchange::{Exchange, Kind, reduced_as};
use crate::number::{Class, Element, Number};
use crate::program::{Binary, Body, Composite, Gather, Node, Op, Program, Scatter, Shape, Unary, Value};

/// The factors of each dimension of a tensor.
pub(super) type Dims = Vec<Vec<usize>>;

#[derive(Clone, Debug, Default)]
pub(super) struct Rule {
    pub(super) factors: Vec<Factor>,
    pub(super) operands: Vec<Dims>,
    pub(super) results: Vec<Dims>,
    /// Of a composite that stays whole: the factor of each dimension of the values inside.
    pub(super) inside: HashMap<Value, Dims>,
    /// What makes each result of those of devices that each fold a part.
    pub(super) by: Vec<Binary>,
    /// Operands whose shares, with all of the others, make shares of the results: each choice of them ([`shares`]).
    pub(super) shares: Vec<Vec<usize>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Factor {
    pub(super) size: u64,
    pub(super) role: Role,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Role {
    /// Each device computes its part of every tensor that has the factor.
    Each,
    /// No result has it: those of all devices are combined, each result by the operation at its place in [`Rule::by`].
    Fold,
    /// Along it, an element is looked up in the one device that has it, and the others have zeros.
    Look,
    /// Along it, each device puts what is for its part there, and leaves out the rest.
    Keep,
}

impl Rule {
    fn factor(&mut self, size: u64, role: Role) -> usize {
        self.factors.push(Factor { size, role });
        self.factors.len() - 1
    }

    pub(super) fn tensors(&self) -> impl Iterator<Item = &Dims> {
        self.operands.iter().chain(&self.results)
    }
}

/// The operations by which the results of devices that each fold a part are combined.
fn combined_by(program: &Program, node: &Node) -> Vec<Binary> {
    match node.op {
        Op::Reduce { body, .. } => reducers(program, body).unwrap_or_default(),
        Op::Scatter(Scatter { by: Some(by), .. }) => vec![by],
        // The bits of what one device has with the zeros of the others.
        Op::Gather(_) => vec![Binary::Or],
        _ => vec![Binary::Add; node.results.len()],
    }
}

/// What a program does with floats, by which their sums may stay in shares.
#[derive(Debug, Default)]
pub(super) struct Floats {
    /// Those that are one number in all of a tensor.
    scales: HashMap<Value, f64>,
    /// Those that something else is done with than to add them to sums, after they were moved or scaled at most.
    apart: HashSet<Value>,
}

impl Floats {
    pub(super) fn of(program: &Program) -> Self {
        let live = super::live(program);
        let nodes = || live.iter().flat_map(|body| &program.bodies[*body].nodes);
        let mut found = Self::default();
        for node in nodes() {
            let val = match &node.op {
                Op::Constant(literal) if literal.splat => {
                    match Number::read(program.values[node.results[0]].element, &literal.bytes) {
                        Number::Float(val) => Some(val),
                        Number::Int(_) | Number::Complex(..) => None,
                    }
                }
                Op::Broadcast { .. } | Op::Reshape => found.scales.get(&node.operands[0]).copied(),
                _ => None,
            };
            found.scales.extend(val.map(|val| (node.results[0], val)));
        }
        let mut sums = HashSet::new();
        grow(&mut sums, |sums| {
            for node in nodes() {
                for (nth, result) in node.results.iter().enumerate() {
                    if found.is_sum(program, node, nth, sums) {
                        sums.insert(*result);
                    }
                }
            }
        });
        let accumulated = accumulations(program, &sums);
        let mut apart = live.iter().flat_map(|body| &program.bodies[*body].results).copied().collect();
        grow(&mut apart, |apart| {
            for node in nodes() {
                let is_kept = node.op.is_move() || found.scaled(node).next().is_some();
                let adds = matches!(node.op, Op::Binary(Binary::Add))
                    && (node.operands.iter().all(|of| sums.contains(of)) || accumulated.contains(&node.results[0]));
                if !adds && !(is_kept && !apart.contains(&node.results[0])) {
                    apart.extend(node.operands.iter().chain(&node.captures));
                }
            }
        });
        found.apart = apart;
        found
    }

    /// Whether result `nth` of `node` is a sum, where `sums` are: what a fold by adding, a scatter that adds, or a
    /// product that contracts makes, and what is made of sums by moving them, scaling them down, making them wider or
    /// adding them to each other. A zero is where a fold may start, and no sum of its own: adding it to a sum is no reason
    /// to leave that in shares.
    fn is_sum(&self, program: &Program, node: &Node, nth: usize, sums: &HashSet<Value>) -> bool {
        let of = |nth: usize| sums.contains(&node.operands[nth]);
        let starts = |nth: usize| of(nth) || self.scales.get(&node.operands[nth]) == Some(&0.0);
        match &node.op {
            Op::Reduce { body, .. } => {
                reducers(program, *body).is_some_and(|by| by[nth] == Binary::Add) && starts(node.results.len() + nth)
            }
            Op::Scatter(Scatter { by: Some(Binary::Add), .. }) => starts(0),
            Op::Dot(dot) => !dot.contract.is_empty(),
            Op::Grouped(_) => true,
            Op::Binary(Binary::Add) => of(0) && of(1),
            Op::Convert => of(0),
            op => op.is_move() && of(0) || self.scaled(node).any(of),
        }
    }

    /// The operands of `node` that it does nothing with but to scale them down.
    fn scaled(&self, node: &Node) -> impl Iterator<Item = usize> {
        let by = |nth: usize| node.operands.get(nth).and_then(|by| self.scales.get(by)).copied().unwrap_or(f64::NAN);
        let is_scaled = match node.op {
            Op::Binary(Binary::Multiply) => [1, 0].map(|with| 0.0 < by(with) && by(with) <= 1.0),
            Op::Binary(Binary::Divide) => [(1.0..f64::INFINITY).contains(&by(1)), false],
            _ => [false; 2],
        };
        (0..2).filter(move |nth| is_scaled[*nth])
    }
}

/// Has `pass` add to `set` until it adds nothing.
fn grow(set: &mut HashSet<Value>, mut pass: impl FnMut(&mut HashSet<Value>)) {
    loop {
        let before = set.len();
        pass(set);
        if set.len() == before {
            return;
        }
    }
}

/// The additions by which loops of `program` add one of `sums` to what they hold, turn by turn: a turn leaves in a place
/// what it was given there plus a sum, as it is or only moved from one place in a tensor to another, and nothing else
/// reads what it was given or what it leaves, the loop's condition neither. What a loop starts with is any, since it is
/// added once. That is what XLA's `while_loop_all_reduce_code_motion` takes out of loops.
fn accumulations(program: &Program, sums: &HashSet<Value>) -> HashSet<Value> {
    let live: Vec<&Body> = super::live(program).into_iter().map(|body| &program.bodies[body]).collect();
    let nodes = || live.iter().flat_map(|body| &body.nodes);
    let made: HashMap<Value, &Node> = nodes().flat_map(|node| node.results.iter().map(move |at| (*at, node))).collect();
    let mut uses: HashMap<Value, usize> = HashMap::new();
    for body in &live {
        let read = body.nodes.iter().flat_map(|node| node.operands.iter().chain(&node.captures));
        for value in read.chain(&body.results) {
            *uses.entry(*value).or_default() += 1;
        }
    }
    let once = |value: &Value| uses.get(value) == Some(&1);
    // What `value` is moved from, where every move is all that reads what it moves.
    let source = |mut value: Value| {
        let moves = |node: &&&Node| matches!(node.op, Op::Reshape | Op::Transpose { .. }) && once(&node.operands[0]);
        while let Some(node) = made.get(&value).filter(moves) {
            value = node.operands[0];
        }
        value
    };
    let mut found = HashSet::new();
    for node in nodes() {
        let Op::While { condition, body } = node.op else {
            continue;
        };
        let (condition, turn) = (&program.bodies[condition], &program.bodies[body]);
        for (nth, (arg, next)) in turn.args.iter().zip(&turn.results).enumerate() {
            let sum = source(*next);
            let Some(add) = made.get(&sum).filter(|add| matches!(add.op, Op::Binary(Binary::Add))) else {
                continue;
            };
            let adds = |to: usize| {
                let [held, more] = [add.operands[to], add.operands[1 - to]];
                once(&held) && source(held) == *arg && sums.contains(&more)
            };
            if once(next) && !uses.contains_key(&condition.args[nth]) && (adds(0) || adds(1)) {
                found.insert(sum);
            }
        }
    }
    found
}


/// The operands of `node` that may be shares together, so that what it makes of them is shares of what it makes of their
/// sums. By integers that is so of all that is linear. Of floats it is only where no share can go where the sum does not:
/// - A product may be more than there are numbers for though that of the sum is not, and of nothing with what is infinite
///   there is none. So floats are only scaled down, by a constant.
/// - So may be the sum of two shares, of a type that ends as early as F16, whose last numbers gradients reach when they
///   are scaled up. There such sums are whole too. Of others it would take numbers of 38 digits.
/// - The other sign of a sum that is zero is none of the sums of its shares with the other sign, and `1 / x` tells them
///   apart. So floats are not negated or subtracted.
/// - Shares of a wider type are not rounded to the narrower one when they are added up. That is so only where the wider
///   sum is added to other sums, or to what a loop adds sums to turn by turn, as gradients of 16 bits to those of 32. XLA
///   does the same there (`all_reduce_reassociate` with `xla_gpu_enable_reassociation_for_converted_ar`, and
///   `while_loop_all_reduce_code_motion`). What is added to anything else is rounded first.
pub(super) fn shares(program: &Program, node: &Node, by: &[Binary], floats: &Floats) -> Vec<Vec<usize>> {
    let element = |value: &Value| program.values[*value].element;
    let to = element(&node.results[0]);
    // What has no sum has no shares, and that of truths is none of numbers.
    if to == Element::Pred || reduced_as(to, Binary::Add).is_none() {
        return Vec::new();
    }
    let all = 0..node.operands.len();
    let adds = node.results.iter().map(element).all(|to| to.is_integer() || is_wide(to));
    match &node.op {
        op if op.is_move() => vec![vec![0]],
        Op::Pad { .. } | Op::DynamicUpdateSlice => vec![vec![0, 1]],
        Op::Concatenate { .. } => vec![all.collect()],
        Op::Select => vec![vec![1, 2]],
        Op::Convert if holds(to, element(&node.operands[0])) && !floats.apart.contains(&node.results[0]) => vec![vec![0]],
        Op::Binary(Binary::Add) if adds => vec![vec![0, 1]],
        // The starts of a fold count too, once.
        Op::Reduce { .. } if adds && !by.is_empty() && by.iter().all(|by| *by == Binary::Add) => vec![all.collect()],
        Op::Scatter(Scatter { by: Some(Binary::Add), .. }) if adds => vec![vec![0, 2]],
        Op::Unary(Unary::Negate) if to.is_integer() => vec![vec![0]],
        Op::Binary(Binary::Subtract) if to.is_integer() => vec![vec![0, 1]],
        Op::Binary(Binary::Multiply) | Op::Dot(_) | Op::Grouped(_) if to.is_integer() => vec![vec![0], vec![1]],
        Op::Fma if to.is_integer() => vec![vec![0, 2], vec![1, 2]],
        _ => floats.scaled(node).map(|nth| vec![nth]).collect(),
    }
}

/// Whether the floats `of` go as far as 32 bits of them do.
fn is_wide(of: Element) -> bool {
    let far = Number::Float(2f64.powi(127));
    let mut bytes = vec![0; of.bytes()];
    far.write(of, &mut bytes);
    of.class() == Class::Float && Number::read(of, &bytes) == far
}

/// Whether every number of the floats `from` is one of the floats `to`.
fn holds(to: Element, from: Element) -> bool {
    [to, from].iter().all(|element| element.class() == Class::Float) && to.bytes() >= 4 && to.bytes() > from.bytes()
}

/// The operation that `body` combines each of its pairs of elements by, if that is all it does, and any order will do.
pub(super) fn reducers(program: &Program, body: usize) -> Option<Vec<Binary>> {
    let body = &program.bodies[body];
    let count = body.results.len();
    let by = |(nth, result): (usize, &Value)| {
        let node = body.nodes.iter().find(|node| node.results == [*result])?;
        let pair = [body.args[nth], body.args[nth + count]];
        let fits = node.operands == pair || node.operands == [pair[1], pair[0]];
        let Op::Binary(by) = node.op else {
            return None;
        };
        let any_order = matches!(
            by,
            Binary::Add | Binary::And | Binary::Maximum | Binary::Minimum | Binary::Multiply | Binary::Or | Binary::Xor
        );
        // What devices can do among each other.
        let element = program.values[*result].element;
        (fits && any_order && reduced_as(element, by).is_some()).then_some(by)
    };
    body.results.iter().enumerate().map(by).collect()
}

/// The rule of `node`, which has no bodies, or only one that combines elements.
pub(super) fn rule(program: &Program, node: &Node) -> Rule {
    let shapes = |values: &[Value]| values.iter().map(|value| &program.values[*value]).collect::<Vec<_>>();
    let (ins, outs) = (shapes(&node.operands), shapes(&node.results));
    let mut rule = Rule::default();
    let none = |shape: &&Shape| vec![Vec::new(); shape.dims.len()];
    rule.operands = ins.iter().map(none).collect();
    rule.results = outs.iter().map(none).collect();
    // One index goes through all of a dimension of size 1, or none.
    let splits = |size: u64| size > 1;
    match &node.op {
        Op::Barrier => {
            for (nth, of) in ins.iter().enumerate() {
                for (dim, &size) in of.dims.iter().enumerate().filter(|(_, size)| splits(**size)) {
                    let factor = rule.factor(size, Role::Each);
                    rule.operands[nth][dim].push(factor);
                    rule.results[nth][dim].push(factor);
                }
            }
        }
        Op::BitcastBytes => {
            // A cross-width bitcast adds or removes a trailing packed axis that must stay whole on each device.
            let shared = ins[0].dims.len().min(outs[0].dims.len());
            for (dim, &size) in ins[0].dims[..shared].iter().enumerate().filter(|(_, size)| splits(**size)) {
                let factor = rule.factor(size, Role::Each);
                rule.operands[0][dim].push(factor);
                rule.results[0][dim].push(factor);
            }
        }
        Op::Unary(_) | Op::Binary(_) | Op::Compare(_) | Op::Order(_) | Op::Select | Op::Clamp | Op::Fma | Op::Convert
        | Op::Bitcast | Op::Constrain(_) | Op::Place(_) => {
            for (dim, size) in outs[0].dims.iter().enumerate().filter(|(_, size)| splits(**size)) {
                let factor = rule.factor(*size, Role::Each);
                // Some may be scalars.
                rule.operands.iter_mut().chain(&mut rule.results).filter(|dims| !dims.is_empty()).for_each(|dims| {
                    dims[dim].push(factor);
                });
            }
        }
        Op::Constant(literal) if literal.splat => all_apart(&mut rule, outs[0]),
        Op::Iota { .. } => all_apart(&mut rule, outs[0]),
        Op::Broadcast { dims } => {
            all_apart(&mut rule, outs[0]);
            for (from, to) in dims.iter().enumerate().filter(|(from, _)| splits(ins[0].dims[*from])) {
                rule.operands[0][from] = rule.results[0][*to].clone();
            }
        }
        Op::Reshape => reshape(&mut rule, ins[0], outs[0]),
        Op::Transpose { dims } => {
            all_apart(&mut rule, outs[0]);
            for (to, from) in dims.iter().enumerate() {
                rule.operands[0][*from] = rule.results[0][to].clone();
            }
        }
        // The dimensions that these leave as they are.
        Op::Slice { .. } | Op::Pad { .. } | Op::Reverse { .. } | Op::DynamicSlice | Op::DynamicUpdateSlice
        | Op::Concatenate { .. } => {
            let tensors = match &node.op {
                Op::Concatenate { .. } => ins.len(),
                Op::DynamicUpdateSlice => 2,
                _ => 1,
            };
            for (dim, size) in outs[0].dims.iter().enumerate().filter(|(_, size)| splits(**size)) {
                let same = ins[..tensors].iter().all(|shape| shape.dims[dim] == *size);
                let as_it_is = match &node.op {
                    Op::Slice { start, stride } => start[dim] == 0 && stride[dim] == 1,
                    Op::Pad { low, interior } => low[dim] == 0 && interior[dim] == 0,
                    Op::Reverse { dims } => !dims.contains(&dim),
                    Op::Concatenate { dim: along } => *along != dim,
                    _ => true,
                };
                if same && as_it_is {
                    let factor = rule.factor(*size, Role::Each);
                    rule.operands[..tensors].iter_mut().chain(&mut rule.results).for_each(|dims| dims[dim].push(factor));
                }
            }
        }
        Op::Gather(gather) => looks(&mut rule, gather, ins[0], ins[1], outs[0]),
        Op::Scatter(scatter) => puts(&mut rule, scatter, [ins[0], ins[1], ins[2]]),
        Op::Sort { dim: along, .. } => {
            for (dim, size) in outs[0].dims.iter().enumerate().filter(|(dim, size)| dim != along && splits(**size)) {
                let factor = rule.factor(*size, Role::Each);
                rule.operands.iter_mut().chain(&mut rule.results).for_each(|dims| dims[dim].push(factor));
            }
        }
        Op::Grouped(kind) => {
            use crate::program::Grouped;
            // Partition free feature dimensions (`Role::Each`) and contracting feature
            // dimensions (`Role::Fold`, e.g. TP-sharded `w_down` forward and `w_gate`/`w_up`
            // backward). Token rows and their group offsets stay together because a group may
            // straddle any row split.
            let axes = match kind {
                Grouped::Forward => &[(1, 2, 1)][..],
                Grouped::Input => &[(1, 1, 1)][..],
                Grouped::Weight => &[(0, 1, 1), (1, 1, 2)][..],
            };
            for &(input, dim, output) in axes {
                let size = ins[input].dims[dim];
                if splits(size) {
                    let factor = rule.factor(size, Role::Each);
                    rule.operands[input][dim].push(factor);
                    rule.results[0][output].push(factor);
                }
            }
            let contract = match kind {
                Grouped::Forward => Some((1, 1)),
                Grouped::Input => Some((1, 2)),
                Grouped::Weight => None,
            };
            if let Some((a_dim, b_dim)) = contract
                && reduced_as(outs[0].element, Binary::Add).is_some()
                && splits(ins[0].dims[a_dim])
            {
                let factor = rule.factor(ins[0].dims[a_dim], Role::Fold);
                rule.operands[0][a_dim].push(factor);
                rule.operands[1][b_dim].push(factor);
            }
        }
        Op::Dot(dot) => {
            let (a, b) = (&ins[0].dims, &ins[1].dims);
            let (rows, columns) = dot.free(a.len(), b.len());
            let pairs = dot.batch.iter().map(|(i, j)| (Some(*i), Some(*j)));
            let pairs = pairs.chain(rows.iter().map(|i| (Some(*i), None))).chain(columns.iter().map(|j| (None, Some(*j))));
            for (to, (i, j)) in pairs.enumerate() {
                let size = outs[0].dims[to];
                if splits(size) {
                    let factor = rule.factor(size, Role::Each);
                    rule.results[0][to].push(factor);
                    i.into_iter().for_each(|i| rule.operands[0][i].push(factor));
                    j.into_iter().for_each(|j| rule.operands[1][j].push(factor));
                }
            }
            let adds = reduced_as(outs[0].element, Binary::Add).is_some();
            for (i, j) in dot.contract.iter().filter(|(i, _)| adds && splits(a[*i])) {
                let factor = rule.factor(a[*i], Role::Fold);
                rule.operands[0][*i].push(factor);
                rule.operands[1][*j].push(factor);
            }
        }
        Op::Reduce { dims, body } => {
            let folds = reducers(program, *body).is_some();
            let mut to = 0;
            for (dim, size) in ins[0].dims.iter().enumerate() {
                let folded = dims.contains(&dim);
                if splits(*size) && (folds || !folded) {
                    let factor = rule.factor(*size, if folded { Role::Fold } else { Role::Each });
                    let inputs = outs.len();
                    rule.operands[..inputs].iter_mut().for_each(|dims| dims[dim].push(factor));
                    if !folded {
                        rule.results.iter_mut().for_each(|dims| dims[to].push(factor));
                    }
                }
                to += usize::from(!folded);
            }
        }
        // Rows move whole, where each device says, each with its other dimensions: those its rows, its output and its
        // result may have split alike over other axes. Where rows start and how many there are is all of it.
        Op::Exchange(Exchange { kind: Kind::RaggedAllToAll, .. }) => {
            for (dim, size) in ins[0].dims.iter().enumerate().skip(1).filter(|(_, size)| splits(**size)) {
                let factor = rule.factor(*size, Role::Each);
                rule.operands[0][dim].push(factor);
                rule.operands[1][dim].push(factor);
                rule.results[0][dim].push(factor);
            }
        }
        // Devices that do this among each other have the same part along any other axis.
        Op::Exchange(Exchange { kind, .. }) => {
            for (nth, shape) in ins.iter().enumerate() {
                for (dim, size) in shape.dims.iter().enumerate().filter(|(_, size)| splits(**size)) {
                    let changed = match kind {
                        Kind::AllReduce(_) | Kind::Permute(_) => false,
                        Kind::AllGather { dim: along } | Kind::ReduceScatter { dim: along, .. } => *along == dim,
                        Kind::AllToAll { split, concat } => [*split, *concat].contains(&dim),
                        Kind::RaggedAllToAll => true,
                    };
                    if !changed {
                        let factor = rule.factor(*size, Role::Each);
                        rule.operands[nth][dim].push(factor);
                        rule.results[nth][dim].push(factor);
                    }
                }
            }
        }
        Op::Composite(Composite { function, .. }) => composite(&mut rule, program, *function),
        _ => {}
    }
    rule.by = combined_by(program, node);
    rule
}

/// A factor for each dimension of the one result, which is of `shape`.
fn all_apart(rule: &mut Rule, shape: &Shape) {
    for (dim, size) in shape.dims.iter().enumerate().filter(|(_, size)| **size > 1) {
        let factor = rule.factor(*size, Role::Each);
        rule.results[0][dim].push(factor);
    }
}

/// The parts in which both shapes divide the elements they have in the same order. Where they do not divide each other's,
/// a device needs all.
fn reshape(rule: &mut Rule, from: &Shape, to: &Shape) {
    // After each dimension, how many of its indices there have been.
    let ends = |shape: &Shape| -> Vec<u64> {
        let ends = shape.dims.iter().scan(1, |count, size| {
            *count *= size;
            Some(*count)
        });
        ends.collect()
    };
    if from.count() == 0 {
        return;
    }
    let sides = [ends(from), ends(to)];
    let all: BTreeSet<u64> = sides.iter().flatten().copied().collect();
    let mut before = 1;
    for end in all.into_iter().filter(|end| *end > 1) {
        // One that starts and ends within a dimension on both sides.
        let start = before;
        before = end;
        if !end.is_multiple_of(start) {
            continue;
        }
        let holds = |ends: &Vec<u64>| {
            let dim = ends.iter().position(|last| *last >= end)?;
            let first = if dim == 0 { 1 } else { ends[dim - 1] };
            (first <= start && start.is_multiple_of(first) && ends[dim].is_multiple_of(end)).then_some(dim)
        };
        if let (Some(i), Some(j)) = (holds(&sides[0]), holds(&sides[1])) {
            let factor = rule.factor(end / start, Role::Each);
            rule.operands[0][i].push(factor);
            rule.results[0][j].push(factor);
        }
    }
    // A dimension of which only a part is known is not split, as what is missing may be its first, and neither is what it
    // is on the other side.
    let sizes: Vec<u64> = rule.factors.iter().map(|factor| factor.size).collect();
    loop {
        let of = |dims: &Dims| dims.iter().flatten().copied().collect::<BTreeSet<usize>>();
        let (inside, outside) = (of(&rule.operands[0]), of(&rule.results[0]));
        let mut broken = false;
        for (dims, shape) in [(&mut rule.operands[0], from), (&mut rule.results[0], to)] {
            for (factors, size) in dims.iter_mut().zip(&shape.dims).filter(|(factors, _)| !factors.is_empty()) {
                let known = factors.iter().map(|factor| sizes[*factor]).product::<u64>() == *size;
                if !known || !factors.iter().all(|factor| inside.contains(factor) && outside.contains(factor)) {
                    factors.clear();
                    broken = true;
                }
            }
        }
        if !broken {
            return;
        }
    }
}

fn looks(rule: &mut Rule, gather: &Gather, of: &Shape, starts: &Shape, to: &Shape) {
    let mut own: Vec<Option<usize>> = vec![None; to.dims.len()];
    // One index that is taken along two dimensions of the operand cannot be counted from the first here in both.
    let belongs = |at: usize| {
        gather.from.iter().filter(|along| along.start.is_none() && along.size == 1 && along.at == Some(at)).count()
    };
    for (dim, at) in gather.starts.iter().enumerate() {
        if let Some(at) = at.filter(|at| to.dims[*at] > 1 && belongs(*at) < 2) {
            let factor = rule.factor(to.dims[at], Role::Each);
            own[at] = Some(factor);
            rule.operands[1][dim].push(factor);
            rule.results[0][at].push(factor);
        }
    }
    // The bits of what is looked up are added up as integers, of which there are none larger.
    let folds = to.element.bytes() <= 8;
    for (dim, along) in gather.from.iter().enumerate().filter(|(dim, _)| of.dims[*dim] > 1) {
        match (along.start, along.at) {
            // The element that belongs to the start.
            (None, Some(at)) if along.size == 1 && own[at].is_some() => rule.operands[0][dim].extend(own[at]),
            // All of it.
            (None, Some(at)) if along.size == of.dims[dim] => {
                let factor = rule.factor(along.size, Role::Each);
                rule.operands[0][dim].push(factor);
                rule.results[0][at].push(factor);
            }
            // Its numbers are compared as signed ones.
            (Some(_), _) if along.size == 1 && folds && starts.element != Element::U64 => {
                let factor = rule.factor(of.dims[dim], Role::Look);
                rule.operands[0][dim].push(factor);
            }
            _ => {}
        }
    }
}

fn puts(rule: &mut Rule, scatter: &Scatter, [into, starts, updates]: [&Shape; 3]) {
    let mut own: Vec<Option<usize>> = vec![None; updates.dims.len()];
    let belongs = |at: usize| scatter.to.iter().filter(|along| along.start.is_none() && along.at == Some(at)).count();
    let reduced = scatter.by.is_some_and(|by| reduced_as(into.element, by).is_some());
    for (dim, at) in scatter.starts.iter().enumerate() {
        let Some(at) = at.filter(|at| updates.dims[*at] > 1) else {
            continue;
        };
        // Slices that are each for a row of its own are apart, and any others are combined, if there is a way to.
        let role = match belongs(at) {
            1 => Role::Each,
            0 if reduced => Role::Fold,
            _ => continue,
        };
        let factor = rule.factor(updates.dims[at], role);
        own[at] = Some(factor);
        rule.operands[1][dim].push(factor);
        rule.operands[2][at].push(factor);
    }
    for (dim, along) in scatter.to.iter().enumerate().filter(|(dim, _)| into.dims[*dim] > 1) {
        let whole = into.dims[dim];
        let factor = match (along.start, along.at) {
            (None, Some(at)) if own[at].is_some() => own[at],
            (None, Some(at)) if along.size == whole && belongs(at) == 1 => {
                let factor = rule.factor(whole, Role::Each);
                rule.operands[2][at].push(factor);
                Some(factor)
            }
            // Its numbers are counted from the first one here as signed ones.
            (Some(_), _) if along.size == 1 && starts.element != Element::U64 => Some(rule.factor(whole, Role::Keep)),
            _ => None,
        };
        rule.operands[0][dim].extend(factor);
        rule.results[0][dim].extend(factor);
    }
}

/// The dimensions of a composite's operands and results that its definition computes each element along by itself. Any
/// other of them would take it apart.
fn composite(rule: &mut Rule, program: &Program, function: usize) {
    let body = program.body_of(function);
    let mut groups = Groups::default();
    let mut values: Vec<Value> = body.args.clone();
    // What composites in it have inside, and where each of their factors is out here.
    let mut nested: Vec<(HashMap<Value, Dims>, Places)> = Vec::new();
    for node in &body.nodes {
        values.extend(&node.results);
        let own = self::rule(program, node);
        let known = node.op.bodies().is_empty() || matches!(node.op, Op::Reduce { .. } | Op::Sort { .. });
        // Bodies in it are computed as they are, with all of what they use from around them.
        for value in &node.captures {
            (0..program.values[*value].dims.len()).for_each(|dim| groups.bar((*value, dim)));
        }
        let tensors = || node.operands.iter().chain(&node.results).zip(own.tensors());
        let mut firsts = Places::new();
        for (value, dims) in tensors() {
            for (dim, factors) in dims.iter().enumerate() {
                let place = (*value, dim);
                match factors[..] {
                    [factor] if known => {
                        let first = *firsts.entry(factor).or_insert(place);
                        groups.join(first, place);
                        // Where it is counted, a device would have to know its part.
                        let counted = matches!(node.op, Op::Iota { dim: along } if along == dim);
                        if own.factors[factor].role != Role::Each || counted {
                            groups.bar(place);
                        }
                    }
                    _ if program.values[*value].dims[dim] > 1 => groups.bar(place),
                    _ => {}
                }
            }
        }
        if !own.inside.is_empty() {
            nested.push((own.inside, firsts));
        }
    }
    let mut factors: BTreeMap<(Value, usize), usize> = BTreeMap::new();
    let mut inside: HashMap<Value, Dims> = HashMap::new();
    // One that a tensor has twice cannot be split in both.
    for value in &values {
        let rank = program.values[*value].dims.len();
        let firsts: Vec<_> = (0..rank).map(|dim| groups.first((*value, dim))).collect();
        for (nth, first) in firsts.iter().enumerate() {
            if firsts[..nth].contains(first) {
                groups.bar(*first);
            }
        }
    }
    for value in values {
        let dims = program.values[value].dims.clone();
        let factors = dims.iter().enumerate().map(|(dim, size)| {
            let first = groups.first((value, dim));
            if *size == 1 || groups.barred.contains(&first) {
                return Vec::new();
            }
            vec![*factors.entry(first).or_insert_with(|| rule.factor(*size, Role::Each))]
        });
        inside.insert(value, factors.collect());
    }
    for (theirs, places) in nested {
        for (value, dims) in theirs {
            // A factor that is only in there is not divided.
            let here = |factor: &usize| places.get(factor).map(|(value, dim)| inside[value][*dim].clone()).unwrap_or_default();
            let dims = dims.iter().map(|factors| factors.iter().flat_map(here).collect()).collect();
            inside.insert(value, dims);
        }
    }
    rule.operands = body.args.iter().map(|value| inside[value].clone()).collect();
    rule.results = body.results.iter().map(|value| inside[value].clone()).collect();
    rule.inside = inside;
}

/// A dimension of a value for each factor.
type Places = BTreeMap<usize, (Value, usize)>;

/// Dimensions of values that go together, by the first of them.
#[derive(Default)]
struct Groups {
    before: BTreeMap<(Value, usize), (Value, usize)>,
    /// The first of those that cannot be split.
    barred: BTreeSet<(Value, usize)>,
}

impl Groups {
    fn first(&self, mut place: (Value, usize)) -> (Value, usize) {
        while let Some(before) = self.before.get(&place) {
            place = *before;
        }
        place
    }

    fn join(&mut self, a: (Value, usize), b: (Value, usize)) {
        let (a, b) = (self.first(a), self.first(b));
        if a != b {
            self.before.insert(b, a);
            if self.barred.remove(&b) {
                self.barred.insert(a);
            }
        }
    }

    fn bar(&mut self, place: (Value, usize)) {
        let first = self.first(place);
        self.barred.insert(first);
    }
}
